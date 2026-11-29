"""Lightweight local OpenAI-compatible VLM server for Distil Labs PEFT LoRA adapters on Apple Silicon (MPS).

Loads a HuggingFace vision-language base model (e.g. Qwen/Qwen3.5-4B) and applies the
Distil Labs `model-adapter/` LoRA weights (including vision tower + connector LoRA layers),
serving POST /v1/chat/completions for `eval_agent.py --backend openai --base-url http://127.0.0.1:8000/v1`.

Usage:
  uv run python serve_lora_mac.py --base-model Qwen/Qwen3.5-4B --adapter ./slm_smoke/model-adapter --port 8000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def decode_data_uri(uri: str) -> Image.Image:
    if "," in uri:
        uri = uri.split(",", 1)[1]
    raw = base64.b64decode(uri)
    return Image.open(io.BytesIO(raw)).convert("RGB")


class LocalLoRAEngine:
    def __init__(self, base_model: str, adapter_path: str | None, device: str = "mps") -> None:
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        self.dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
        print(f"Loading processor & base model '{base_model}' on {self.device} ({self.dtype})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            base_model,
            torch_dtype=self.dtype,
            trust_remote_code=True,
        )
        if adapter_path:
            adapter_dir = Path(adapter_path)
            print(f"Applying Distil Labs LoRA adapter from '{adapter_dir}'...", flush=True)
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            print("Merging LoRA weights into base model for fast inference...", flush=True)
            model = model.merge_and_unload()
        self.model = model.to(self.device)
        self.model.eval()
        print("Model ready!", flush=True)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        hf_messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                hf_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            elif isinstance(content, list):
                img_parts: list[dict[str, Any]] = []
                txt_parts: list[dict[str, Any]] = []
                for p in content:
                    ptype = p.get("type")
                    if ptype == "text":
                        txt_parts.append({"type": "text", "text": p["text"]})
                    elif ptype == "image_url":
                        url = p["image_url"]["url"]
                        images.append(decode_data_uri(url))
                        img_parts.append({"type": "image"})
                # Match Distil Labs SFT chat template order: image tokens BEFORE user text
                hf_messages.append({"role": role, "content": img_parts + txt_parts})

        # Qwen3.5 supports enable_thinking=False in chat template
        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            prompt = self.processor.apply_chat_template(
                hf_messages, enable_thinking=False, **template_kwargs
            )
        except TypeError:
            prompt = self.processor.apply_chat_template(hf_messages, **template_kwargs)

        inputs = self.processor(
            text=[prompt],
            images=images if images else None,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.01,
            "repetition_penalty": 1.08,
        }
        if temperature > 0.01:
            gen_kwargs["temperature"] = temperature

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        in_len = inputs["input_ids"].shape[1]
        new_tokens = out_ids[0, in_len:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap against memory exhaustion
MAX_GENERATION_TOKENS = 512        # Max valid tool JSON in train/test is 294 tokens; cap stops runaway loops
MAX_MESSAGES_PER_REQ = 64
MAX_IMAGES_PER_REQ = 4
Image.MAX_IMAGE_PIXELS = 4_000_000  # Cap decoded image pixels against decompression bombs


def make_handler(engine: LocalLoRAEngine, served_name: str):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30.0

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[server] {fmt % args}", flush=True)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.endswith("/models") or self.path == "/health":
                self._send_json(200, {"object": "list", "data": [{"id": served_name}]})
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if not self.path.endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Request body size {length} exceeds allowed limit ({MAX_BODY_BYTES} bytes)"})
                return
            raw_body = self.rfile.read(length)
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Malformed JSON payload"})
                return
            messages = req.get("messages")
            if not isinstance(messages, list) or not (1 <= len(messages) <= MAX_MESSAGES_PER_REQ):
                self._send_json(400, {"error": "Invalid messages list"})
                return
            try:
                max_tokens = max(1, min(int(req.get("max_tokens", 512)), MAX_GENERATION_TOKENS))
                temperature = max(0.0, min(float(req.get("temperature", 0.1)), 2.0))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "Invalid max_tokens or temperature"})
                return
            t0 = time.time()
            try:
                text = engine.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                resp = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", served_name),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                }
                self._send_json(200, resp)
                print(f"[server] generated {len(text)} chars in {time.time() - t0:.1f}s", flush=True)
            except Exception as e:
                self._send_json(500, {"error": str(e)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", default=None, help="Path to Distil Labs model-adapter/ directory")
    parser.add_argument("--served-name", default="model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = parser.parse_args()

    engine = LocalLoRAEngine(base_model=args.base_model, adapter_path=args.adapter, device=args.device)
    server = HTTPServer((args.host, args.port), make_handler(engine, args.served_name))
    print(f"Serving '{args.served_name}' on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
