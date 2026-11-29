"""Ultra-fast OpenAI-compatible Apple Silicon MLX-VLM server for quantized Distil Labs SLMs.

Serves 4-bit MLX-quantized Qwen3.5 VLM models (`slm_v3_4b_mlx4`, `slm_v3_2b_mlx4`) at
~110-180 tok/s on Apple Silicon with zero cloud calls, matching Distil Labs' exact
`[image, text]` chat template order and `enable_thinking=False`.

Usage:
  uv run python serve_mlx_mac.py --model-path ./slm_v3_4b_mlx4 --port 8000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from PIL import Image
from mlx_vlm import generate, load


MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap against memory exhaustion
MAX_GENERATION_TOKENS = 512        # Max valid tool JSON in train/test is 294 tokens
MAX_MESSAGES_PER_REQ = 64


def decode_data_uri(uri: str) -> Image.Image:
    if uri.startswith("data:"):
        _, b64 = uri.split(",", 1)
    else:
        b64 = uri
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


class LocalMLXEngine:
    def __init__(self, model_path: str, repetition_penalty: float = 1.08) -> None:
        self.model_path = model_path
        self.repetition_penalty = float(repetition_penalty)
        t0 = time.time()
        print(f"[serve_mlx] Loading MLX-VLM model from {model_path}...", flush=True)
        self.model, self.processor = load(model_path, trust_remote_code=True)
        print(f"[serve_mlx] Ready in {time.time() - t0:.2f}s!", flush=True)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> tuple[str, float, float]:
        hf_messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []

        for m in messages:
            role = m["role"]
            content = m["content"]
            if isinstance(content, str):
                hf_messages.append({"role": role, "content": content})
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

        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            prompt = self.processor.apply_chat_template(
                hf_messages, enable_thinking=False, **template_kwargs
            )
        except TypeError:
            prompt = self.processor.apply_chat_template(hf_messages, **template_kwargs)

        res = generate(
            self.model,
            self.processor,
            prompt,
            image=images if images else None,
            max_tokens=max_tokens,
            temperature=temperature,
            repetition_penalty=self.repetition_penalty,
            verbose=False,
        )
        return res.text.strip(), float(res.prompt_tps), float(res.generation_tps)


def make_handler(engine: LocalMLXEngine, served_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[mlx_server] {fmt % args}", flush=True)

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
                self._send_json(
                    413,
                    {"error": f"Request body size {length} exceeds allowed limit ({MAX_BODY_BYTES} bytes)"},
                )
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
            max_tokens = max(1, min(int(req.get("max_tokens", 512)), MAX_GENERATION_TOKENS))
            temperature = max(0.0, min(float(req.get("temperature", 0.1)), 2.0))
            t0 = time.time()
            try:
                text, ptps, gtps = engine.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return
            dt = time.time() - t0
            print(
                f"[mlx_server] {dt:.2f}s | prefill={ptps:.0f} t/s | gen={gtps:.0f} t/s | out={text[:90]!r}",
                flush=True,
            )
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-mlx-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": served_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible MLX-VLM server for Distil Labs SLMs")
    parser.add_argument("--model-path", required=True, help="Path to MLX quantized VLM folder")
    parser.add_argument("--served-name", default="mlx-vlm")
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    engine = LocalMLXEngine(args.model_path, repetition_penalty=args.repetition_penalty)
    server = HTTPServer((args.host, args.port), make_handler(engine, args.served_name))
    print(f"[mlx_server] Listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
