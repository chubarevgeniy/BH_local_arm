"""Flexible multi-worker collector & benchmark runner for MuJoCo tool-calling VLA tasks.

Supports:
  - Backends: openai (RTX 3090 llama-server / vLLM), anthropic (Sonnet / Opus), ollama
  - Task suites: simple (pick_cube, arrange_1), hard (stack_2, arrange_2, stack_3), or mixed
  - Parallel workers (--workers N) for fast API collection
  - Exact Anthropic token & USD cost accounting + hard --max-budget-usd guard
  - Resumable JSONL output storing both evaluation metrics (for ALL attempts) and
    Distil-Labs visual QA rows (for successful episodes only).

Usage examples:
  # Free RTX 3090 Inkling simple tasks:
  uv run python collect_multi.py --backend openai --base-url http://127.0.0.1:8081/v1 \
    --model inkling --suite simple --target-attempts 40 --start-seed 3100 \
    --workers 1 --out dataset_raw/inkling_3090_simple.jsonl

  # Parallel Claude Sonnet 5.5 mixed benchmark + collection:
  uv run python collect_multi.py --backend anthropic --model claude-sonnet-5-5 \
    --suite mixed --target-attempts 30 --start-seed 4000 --workers 4 \
    --max-budget-usd 5.0 --out dataset_raw/sonnet_mixed.jsonl

  # Parallel Claude Opus 5.5 hard benchmark + collection:
  uv run python collect_multi.py --backend anthropic --model claude-opus-5-5 \
    --suite hard --target-attempts 20 --start-seed 5000 --workers 4 \
    --max-budget-usd 12.0 --out dataset_raw/opus_hard.jsonl
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from collect_dataset import COLOR_MAP, apply_arrange_jitter
from eval_agent import ANTHROPIC_URL, OLLAMA_URL, SYSTEM_PROMPT, parse_json_response
from sim_tools import RobotToolEnv

# Unified system prompt compatible with BOTH simple and hard stacking/multi-cube tasks
UNIFIED_SYSTEM_PROMPT = SYSTEM_PROMPT

# Approximate Anthropic USD per 1M tokens (input, output) for live budget tracking
ANTHROPIC_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "opus": (15.0, 75.0),
    "sonnet": (3.0, 15.0),
    "haiku": (0.8, 4.0),
}

HELD_OUT_SEEDS = {101, 102, 103, 501, 502, 503}


def estimate_anthropic_usd(model: str, usage: dict[str, Any]) -> float:
    low = model.lower()
    in_p, out_p = (3.0, 15.0)
    for k, prices in ANTHROPIC_PRICING_PER_M.items():
        if k in low:
            in_p, out_p = prices
            break
    in_tok = int(usage.get("input_tokens", 0))
    cache_create = int(usage.get("cache_creation_input_tokens", 0))
    cache_read = int(usage.get("cache_read_input_tokens", 0))
    out_tok = int(usage.get("output_tokens", 0))
    cost = (
        (in_tok * in_p)
        + (cache_create * in_p * 1.25)
        + (cache_read * in_p * 0.10)
        + (out_tok * out_p)
    ) / 1_000_000.0
    return cost


def call_model_with_usage(
    backend: str,
    model: str,
    user_text: str,
    jpeg_bytes: bytes,
    base_url: str | None = None,
    num_predict: int = 1536,
    timeout: int = 180,
) -> tuple[str, float, dict[str, Any], float]:
    """Returns (content, latency_s, usage_dict, est_usd)."""
    img_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    t0 = time.time()

    if backend == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (check .env)")
        payload = {
            "model": model,
            "max_tokens": num_predict,
            "system": UNIFIED_SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": user_text},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            os.environ.get("ANTHROPIC_API_URL", ANTHROPIC_URL),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        text = "\n".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        usage = out.get("usage", {})
        return text, dt, usage, estimate_anthropic_usd(model, usage)

    if backend == "openai":
        url = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8081/v1").rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": num_predict,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        msg = out["choices"][0]["message"]
        return msg.get("content") or "", dt, out.get("usage", {}), 0.0

    if backend == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment/.env")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": UNIFIED_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
                        {"text": user_text},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": num_predict,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        cands = out.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
        meta = out.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount") or 0)
        out_tok = int(meta.get("candidatesTokenCount") or 0) + int(meta.get("thoughtsTokenCount") or 0)
        usage = {"input_tokens": in_tok, "output_tokens": out_tok}
        # Rough Gemini pricing (USD per 1M tokens)
        if "pro" in model.lower() or "carbon" in model.lower():
            in_p, out_p = 1.25, 10.0
        else:
            in_p, out_p = 0.30, 2.50
        usd = (in_tok / 1e6) * in_p + (out_tok / 1e6) * out_p
        return text, dt, usage, usd

    if backend == "ollama":
        payload = {
            "model": model,
            "stream": False,
            "think": "low",
            "format": "json",
            "options": {"temperature": 0.1, "num_predict": num_predict},
            "messages": [
                {"role": "system", "content": UNIFIED_SYSTEM_PROMPT},
                {"role": "user", "content": user_text, "images": [img_b64]},
            ],
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        msg = out.get("message", {})
        return msg.get("content") or "", dt, {}, 0.0

    raise ValueError(f"Unsupported backend: {backend}")


def _img_to_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def sample_task_spec(seed: int, suite: str) -> dict[str, Any]:
    rng = random.Random(seed)
    colors = [1, 2, 5]  # RED, BLUE, PURPLE (visually unambiguous)

    if suite == "simple":
        ttype = "pick_cube" if rng.random() < 0.25 else "arrange_1"
    elif suite == "hard":
        ttype = rng.choices(["stack_2", "arrange_2", "stack_3"], weights=[0.40, 0.35, 0.25], k=1)[0]
    elif suite == "mixed":
        ttype = rng.choices(
            ["pick_cube", "arrange_1", "stack_2", "arrange_2", "stack_3"],
            weights=[0.10, 0.15, 0.30, 0.25, 0.20],
            k=1,
        )[0]
    else:
        raise ValueError(f"Unknown suite: {suite}")

    if ttype == "pick_cube":
        return {
            "seed": seed,
            "task_type": "pick_cube",
            "scene": "pick",
            "jitter": False,
            "max_steps": 14,
            "instruction": (
                "Find the purple cube on the table, grasp it with the gripper, and lift it "
                "at least 12 cm above the table (z >= 0.14). Once lifted and holding it, call done."
            ),
            "meta": {"block": "block"},
        }

    if ttype == "arrange_1":
        src = rng.choice(colors)
        dst = src if rng.random() < 0.40 else rng.choice([c for c in colors if c != src])
        jitter = rng.random() < 0.50
        return {
            "seed": seed,
            "task_type": "arrange_1",
            "scene": "arrange",
            "jitter": jitter,
            "max_steps": 16,
            "instruction": (
                f"Pick up the {COLOR_MAP[src]} cube and place it onto the {COLOR_MAP[dst]} target pad "
                f"on the table, then open the gripper and lift the arm slightly. Once placed, call done."
            ),
            "meta": {"src": f"block{src}", "dst": f"target{dst}"},
        }

    if ttype == "stack_2":
        top_id, base_id = rng.sample(colors, 2)
        jitter = rng.random() < 0.50
        return {
            "seed": seed,
            "task_type": "stack_2",
            "scene": "arrange",
            "jitter": jitter,
            "max_steps": 20,
            "instruction": (
                f"Pick up the {COLOR_MAP[top_id]} cube and stack it stably directly on top of the "
                f"{COLOR_MAP[base_id]} cube (do not knock over the base cube). Open the gripper, "
                f"lift the arm clear (z >= 0.20), and call done."
            ),
            "meta": {"top": f"block{top_id}", "base": f"block{base_id}"},
        }

    if ttype == "arrange_2":
        c1, c2 = rng.sample(colors, 2)
        p1, p2 = rng.sample(colors, 2)
        jitter = rng.random() < 0.50
        return {
            "seed": seed,
            "task_type": "arrange_2",
            "scene": "arrange",
            "jitter": jitter,
            "max_steps": 28,
            "instruction": (
                f"Complete TWO placements in sequence: "
                f"(1) Pick up the {COLOR_MAP[c1]} cube and place it onto the {COLOR_MAP[p1]} target pad, AND "
                f"(2) Pick up the {COLOR_MAP[c2]} cube and place it onto the {COLOR_MAP[p2]} target pad. "
                f"Open the gripper, lift clear, and call done only when BOTH cubes are placed."
            ),
            "meta": {
                "c1": f"block{c1}",
                "p1": f"target{p1}",
                "c2": f"block{c2}",
                "p2": f"target{p2}",
            },
        }

    # stack_3
    base_id, mid_id, top_id = rng.sample(colors, 3)
    return {
        "seed": seed,
        "task_type": "stack_3",
        "scene": "arrange",
        "jitter": False,
        "max_steps": 32,
        "instruction": (
            f"Build a 3-cube vertical tower on top of the {COLOR_MAP[base_id]} cube: "
            f"(1) Stack the {COLOR_MAP[mid_id]} cube on top of the {COLOR_MAP[base_id]} cube, then "
            f"(2) Stack the {COLOR_MAP[top_id]} cube on top of the {COLOR_MAP[mid_id]} cube "
            f"({COLOR_MAP[base_id]} bottom, {COLOR_MAP[mid_id]} middle, {COLOR_MAP[top_id]} top). "
            f"Open the gripper, lift clear (z >= 0.24), and call done."
        ),
        "meta": {"base": f"block{base_id}", "mid": f"block{mid_id}", "top": f"block{top_id}"},
    }


def grade_spec(spec: dict[str, Any], env: RobotToolEnv, done_called: bool) -> tuple[bool, float, dict[str, Any]]:
    ttype = spec["task_type"]
    m = spec["meta"]
    ee = env.data.sensor("2f85/pinch_pos").data.copy()
    g_closed = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)
    released = bool(g_closed < 0.5 and float(ee[2]) >= 0.14)

    if ttype == "pick_cube":
        b = env.data.sensor("block_pos").data.copy()
        ok = bool(float(b[2]) >= 0.12 and done_called)
        score = 1.0 if ok else (0.5 if float(b[2]) >= 0.05 else 0.0)
        return ok, score, {"block_z_cm": round(float(b[2]) * 100, 1)}

    if ttype == "arrange_1":
        b = env.data.sensor(f"{m['src']}_pos").data.copy()
        t = env.data.sensor(f"{m['dst']}_pos").data.copy()
        dist = float(np.linalg.norm(b[:2] - t[:2]))
        ok = bool(dist < 0.055 and float(b[2]) < 0.045 and g_closed < 0.5 and done_called)
        score = 1.0 if ok else (0.5 if dist < 0.12 else 0.0)
        return ok, score, {"goal_dist_cm": round(dist * 100, 2)}

    if ttype == "stack_2":
        bt = env.data.sensor(f"{m['top']}_pos").data.copy()
        bb = env.data.sensor(f"{m['base']}_pos").data.copy()
        xy = float(np.linalg.norm(bt[:2] - bb[:2]))
        stacked = bool(xy < 0.032 and float(bt[2]) >= 0.052 and float(bb[2]) < 0.030)
        ok = bool(stacked and released and done_called)
        score = 1.0 if ok else (0.75 if stacked else (0.25 if xy < 0.08 else 0.0))
        return ok, score, {"xy_cm": round(xy * 100, 2), "top_z_cm": round(float(bt[2]) * 100, 1)}

    if ttype == "arrange_2":
        b1 = env.data.sensor(f"{m['c1']}_pos").data.copy()
        t1 = env.data.sensor(f"{m['p1']}_pos").data.copy()
        b2 = env.data.sensor(f"{m['c2']}_pos").data.copy()
        t2 = env.data.sensor(f"{m['p2']}_pos").data.copy()
        d1 = float(np.linalg.norm(b1[:2] - t1[:2]))
        d2 = float(np.linalg.norm(b2[:2] - t2[:2]))
        ok1 = bool(d1 < 0.055 and float(b1[2]) < 0.045)
        ok2 = bool(d2 < 0.055 and float(b2[2]) < 0.045)
        ok = bool(ok1 and ok2 and released and done_called)
        score = (0.5 if ok1 else 0.0) + (0.5 if (ok2 and released) else 0.0)
        return ok, score, {"d1_cm": round(d1 * 100, 2), "d2_cm": round(d2 * 100, 2), "ok1": ok1, "ok2": ok2}

    # stack_3
    bb = env.data.sensor(f"{m['base']}_pos").data.copy()
    bm = env.data.sensor(f"{m['mid']}_pos").data.copy()
    bt = env.data.sensor(f"{m['top']}_pos").data.copy()
    xy1 = float(np.linalg.norm(bm[:2] - bb[:2]))
    xy2 = float(np.linalg.norm(bt[:2] - bm[:2]))
    lvl2 = bool(xy1 < 0.035 and float(bm[2]) >= 0.052 and float(bb[2]) < 0.030)
    lvl3 = bool(lvl2 and xy2 < 0.035 and float(bt[2]) >= 0.090)
    ok = bool(lvl3 and released and done_called)
    score = 1.0 if ok else (0.5 if lvl2 else 0.0)
    return ok, score, {"xy1_cm": round(xy1 * 100, 2), "xy2_cm": round(xy2 * 100, 2), "lvl2": lvl2, "lvl3": lvl3}


def run_one_episode(
    spec: dict[str, Any],
    backend: str,
    model: str,
    base_url: str | None,
    num_predict: int,
) -> dict[str, Any]:
    seed = int(spec["seed"])
    np.random.seed(seed)
    env = RobotToolEnv(scene=spec["scene"], width=480, height=480, seed=seed)
    if spec["scene"] == "arrange" and spec["jitter"]:
        apply_arrange_jitter(env, seed)

    _, cur_img = env.look_at_scene()
    cur_view_name = "front"
    memory: dict[str, Any] = {}
    step_history: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    total_usd = 0.0
    total_in_tok = 0
    total_out_tok = 0
    done_called = False
    t0 = time.time()
    max_steps = int(spec["max_steps"])

    valid_tools = {
        "look_at_scene",
        "look_overhead",
        "look_wrist",
        "get_fk_state",
        "project_image_point",
        "move_to",
        "set_gripper",
        "done",
    }

    for step in range(1, max_steps + 1):
        fk = env.get_fk_state()
        env.history.pop()
        env._step_counter -= 1

        cam_fk = fk["front_camera_fk"] if cur_view_name == "front" else fk["wrist_camera_fk"]
        user_context = {
            "task": spec["instruction"],
            "step": f"{step}/{max_steps}",
            "current_image_camera": cur_view_name,
            "current_camera_fk": {
                "pos_xyz": cam_fk["pos_xyz"],
                "table_center_xy": cam_fk.get("table_center_xy"),
                "table_visible_bounds": cam_fk.get("table_visible_bounds"),
            },
            "robot_fk": {
                "ee_pos_xyz": fk["ee_pos_xyz"],
                "gripper_closed_ratio": fk["gripper_closed_ratio"],
                "workspace_bounds": fk["workspace_bounds"],
            },
            "your_memory": memory,
            "recent_history": step_history[-12:],
        }
        user_text = json.dumps(user_context, ensure_ascii=False)
        jpeg_bytes = _img_to_jpeg(cur_img, quality=90)

        try:
            content, _dt, usage, usd = call_model_with_usage(
                backend=backend,
                model=model,
                user_text=user_text,
                jpeg_bytes=jpeg_bytes,
                base_url=base_url,
                num_predict=num_predict,
            )
            total_usd += usd
            total_in_tok += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)))
            total_out_tok += int(usage.get("output_tokens", usage.get("completion_tokens", 0)))
        except Exception as e:
            step_history.append({"step": step, "error": str(e)})
            break

        parsed = parse_json_response(content)
        if not parsed or parsed.get("tool") not in valid_tools:
            step_history.append({"step": step, "error": "invalid_json_or_tool"})
            continue

        clean_assistant = json.dumps(
            {
                "memory": parsed.get("memory") if isinstance(parsed.get("memory"), dict) else {},
                "tool": parsed["tool"],
                "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
            },
            ensure_ascii=False,
        )
        data_uri = f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}"
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user_text, "images": [data_uri]},
                    {"role": "assistant", "content": clean_assistant},
                ]
            }
        )

        if isinstance(parsed.get("memory"), dict):
            memory = parsed["memory"]
        tool = parsed["tool"]
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}

        try:
            if tool == "look_at_scene":
                res, cur_img = env.look_at_scene()
                cur_view_name = "front"
                summary_out = {"view": "front", "ee_pos_xyz": res["ee_pos_xyz"]}
            elif tool == "look_overhead":
                res, cur_img = env.look_overhead(
                    x=float(args.get("x", 0.38)),
                    y=float(args.get("y", 0.0)),
                    z=float(args.get("z", 0.48)),
                )
                cur_view_name = "wrist"
                summary_out = {
                    "reached_xyz": res["reached_xyz"],
                    "visible_table": res["wrist_camera_fk"].get("table_visible_bounds"),
                }
            elif tool == "look_wrist":
                res, cur_img = env.look_wrist()
                cur_view_name = "wrist"
                summary_out = {
                    "ee_pos_xyz": res["ee_pos_xyz"],
                    "visible_table": res["camera_fk"].get("table_visible_bounds"),
                }
            elif tool == "get_fk_state":
                res = env.get_fk_state()
                summary_out = {
                    "ee_pos_xyz": res["ee_pos_xyz"],
                    "gripper_closed_ratio": res["gripper_closed_ratio"],
                }
            elif tool == "project_image_point":
                summary_out = env.project_image_point(
                    u=float(args.get("u", 0.5)),
                    v=float(args.get("v", 0.5)),
                    plane_z=float(args.get("plane_z", 0.02)),
                )
            elif tool == "move_to":
                res, cur_img = env.move_to(
                    x=float(args.get("x", fk["ee_pos_xyz"][0])),
                    y=float(args.get("y", fk["ee_pos_xyz"][1])),
                    z=float(args.get("z", fk["ee_pos_xyz"][2])),
                )
                cur_view_name = "wrist"
                summary_out = {"reached_xyz": res["reached_xyz"], "error_m": res["error_m"]}
            elif tool == "set_gripper":
                st = str(args.get("state", "open")).lower()
                if st not in ("open", "close"):
                    st = "close" if "clos" in st else "open"
                res, cur_img = env.set_gripper(state=st)  # type: ignore[arg-type]
                cur_view_name = "wrist"
                summary_out = {
                    "gripper_state": st,
                    "gripper_closed_ratio": res["gripper_closed_ratio"],
                    "ee_pos_xyz": res["ee_pos_xyz"],
                }
            elif tool == "done":
                done_called = True
                summary_out = {"done": True, "summary": str(args.get("summary", ""))}
            else:
                summary_out = {"error": f"unknown tool {tool}"}
        except Exception as e:
            summary_out = {"error": str(e)}

        step_history.append({"step": step, "tool": tool, "args": args, "result": summary_out})
        if done_called:
            break

    success, score, details = grade_spec(spec, env, done_called)
    env.close()

    return {
        "seed": seed,
        "split": "train",
        "source": f"{backend}:{model}",
        "task_type": spec["task_type"],
        "scene": spec["scene"],
        "jitter": spec["jitter"],
        "success": success,
        "score": round(score, 2),
        "steps": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "cost_usd": round(total_usd, 4),
        "input_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "details": details,
        "rows": rows if success else [],
    }


def _run_seed_task(args_tuple: tuple[int, str, str, str, str | None, int]) -> dict[str, Any]:
    seed, suite, backend, model, base_url, num_predict = args_tuple
    spec = sample_task_spec(seed, suite)
    return run_one_episode(spec, backend, model, base_url, num_predict)


def print_stats(out_path: Path, header: str = "STATS") -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_eps: list[dict[str, Any]] = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            all_eps.append(ep)
            by_type[ep["task_type"]].append(ep)

    tot_ok = sum(1 for e in all_eps if e["success"])
    tot_usd = sum(float(e.get("cost_usd", 0.0)) for e in all_eps)
    tot_rows = sum(len(e.get("rows", [])) for e in all_eps if e["success"])
    print(f"\n=== {header} ({out_path.name}) ===", flush=True)
    print(
        f"Overall: {tot_ok}/{len(all_eps)} ({100*tot_ok/max(1,len(all_eps)):.1f}%) | "
        f"rows={tot_rows} | cost=${tot_usd:.3f}",
        flush=True,
    )
    summary: dict[str, Any] = {
        "total_attempts": len(all_eps),
        "total_success": tot_ok,
        "success_rate_pct": round(100 * tot_ok / max(1, len(all_eps)), 1),
        "valid_rows": tot_rows,
        "total_cost_usd": round(tot_usd, 4),
        "by_task_type": {},
    }
    for tt in sorted(by_type):
        lst = by_type[tt]
        ok_n = sum(1 for e in lst if e["success"])
        avg_sc = float(np.mean([e["score"] for e in lst]))
        cost = sum(float(e.get("cost_usd", 0.0)) for e in lst)
        rows_n = sum(len(e.get("rows", [])) for e in lst if e["success"])
        print(
            f"  {tt:12s}: {ok_n:2d}/{len(lst):2d} ({100*ok_n/len(lst):5.1f}%) | "
            f"avg_score={avg_sc:.2f} | rows={rows_n:4d} | cost=${cost:.3f}",
            flush=True,
        )
        summary["by_task_type"][tt] = {
            "attempts": len(lst),
            "success": ok_n,
            "success_rate_pct": round(100 * ok_n / len(lst), 1),
            "avg_score": round(avg_sc, 3),
            "valid_rows": rows_n,
            "cost_usd": round(cost, 4),
        }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "anthropic", "openai", "gemini"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--suite", choices=["simple", "hard", "mixed"], default="mixed")
    parser.add_argument("--target-attempts", type=int, default=30, help="Total episode attempts to run (for clean benchmark %)")
    parser.add_argument("--start-seed", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--max-budget-usd", type=float, default=15.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_seeds: set[int] = set()
    spent_usd = 0.0
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            done_seeds.add(int(ep["seed"]))
            spent_usd += float(ep.get("cost_usd", 0.0))

    needed = max(0, args.target_attempts - len(done_seeds))
    print(
        f"Starting {args.backend}:{args.model} suite={args.suite} workers={args.workers} | "
        f"already_done={len(done_seeds)}/{args.target_attempts}, spent=${spent_usd:.3f}/{args.max_budget_usd:.2f}",
        flush=True,
    )
    if needed == 0:
        print_stats(args.out, "ALREADY COMPLETE")
        return

    # Build seed queue
    seeds: list[int] = []
    s = args.start_seed
    while len(seeds) < needed:
        if s not in done_seeds and s not in HELD_OUT_SEEDS:
            seeds.append(s)
        s += 1

    # Launch in waves of `workers` processes so macOS CGL OpenGL contexts stay isolated per process
    # and the budget cap is respected cleanly between waves.
    idx = 0
    while idx < len(seeds):
        if args.max_budget_usd > 0 and spent_usd >= args.max_budget_usd:
            print(f"BUDGET CAP REACHED (${spent_usd:.2f} >= ${args.max_budget_usd:.2f}), stopping.", flush=True)
            break
        wave = seeds[idx : idx + args.workers]
        idx += len(wave)
        payloads = [(sd, args.suite, args.backend, args.model, args.base_url, args.num_predict) for sd in wave]
        if args.workers == 1:
            results = [_run_seed_task(payloads[0])]
        else:
            with ProcessPoolExecutor(max_workers=len(wave)) as ex:
                futs = [ex.submit(_run_seed_task, pl) for pl in payloads]
                results = [f.result() for f in as_completed(futs)]
        for ep in results:
            if ep["steps"] == 0 and ep["cost_usd"] == 0.0:
                print(f"[{args.model:18s}] seed={ep['seed']} SKIPPED (0 steps, API error)", flush=True)
                stop_event_triggered = True
                continue
            spent_usd += float(ep["cost_usd"])
            with args.out.open("a") as f:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            try:
                from telemetry_ch import log_episode_live

                log_episode_live(ep, suite=f"collect_{args.suite}", source_file=str(args.out))
            except Exception:
                pass
            print(
                f"[{args.model:18s}] seed={ep['seed']} {ep['task_type']:10s} "
                f"ok={str(ep['success']):5s} sc={ep['score']:.2f} st={ep['steps']:2d} "
                f"dt={ep['elapsed_s']:5.1f}s ${ep['cost_usd']:.3f} (tot=${spent_usd:.2f}) {ep['details']}",
                flush=True,
            )
            print_stats(args.out, f"PROGRESS {args.model}") if len(wave) == 1 and idx % 5 == 0 else None
        if locals().get("stop_event_triggered"):
            print("Stopping wave loop due to 0-step API error.", flush=True)
            break

    print_stats(args.out, f"FINAL {args.model} ({args.suite})")


if __name__ == "__main__":
    main()
