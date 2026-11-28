"""Local Ollama VLM agent benchmark on MuJoCo RobotToolEnv.

Runs one or more local Ollama vision models on standardized tabletop tasks,
records quantitative scores + Distil-Labs-compatible traces (`openai_messages_with_images`),
and saves per-episode logs and final keyframes.

Usage:
  uv run python eval_agent.py --models gemma4:e4b-mlx inkling-2-mini:26b-a5b-nvfp4
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim_tools import RobotToolEnv

OLLAMA_URL = "http://localhost:11434/api/chat"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

ALLOWED_API_HOSTS: frozenset[str] = frozenset(
    {
        "127.0.0.1",
        "localhost",
        "api.anthropic.com",
        "api.openai.com",
        "openrouter.ai",
        "generativelanguage.googleapis.com",
    }
)
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")


def validate_model_id(model: str) -> str:
    if not _SAFE_MODEL_RE.match(model) or ".." in model:
        raise ValueError(f"Invalid model identifier: {model!r}")
    return model


def safe_http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 180,
) -> dict[str, Any]:
    """Perform an SSRF-safe JSON POST request strictly to allowlisted API hosts."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_API_HOSTS:
        raise ValueError(f"Blocked request to non-allowlisted host: {host!r}")
    if parsed.scheme == "http" and host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Plaintext HTTP is only permitted for localhost, got: {host!r}")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(payload).encode("utf-8")
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(host, port, timeout=timeout)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout)
    )
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {host}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()


@dataclass(frozen=True)
class TaskSpec:
    name: str
    scene: str
    seed: int
    instruction: str
    target_block: str  # "block" for pick; "block1" (red), "block2" (blue), etc. for arrange
    goal_target: str | None  # None for lift; "target1" (red), "target5" (purple), etc.


TASKS: dict[str, TaskSpec] = {
    "pick_cube": TaskSpec(
        name="pick_cube",
        scene="pick",
        seed=101,
        instruction=(
            "Find the purple cube on the table, grasp it with the gripper, and lift it "
            "at least 12 cm above the table (z >= 0.14). Once lifted and holding it, call done."
        ),
        target_block="block",
        goal_target=None,
    ),
    "red_to_red": TaskSpec(
        name="red_to_red",
        scene="arrange",
        seed=102,
        instruction=(
            "Pick up the RED cube and place it onto the RED target pad on the table, "
            "then open the gripper and lift the arm slightly. Once placed, call done."
        ),
        target_block="block1",
        goal_target="target1",
    ),
    "blue_to_purple": TaskSpec(
        name="blue_to_purple",
        scene="arrange",
        seed=103,
        instruction=(
            "Pick up the BLUE cube and place it onto the PURPLE target pad on the table, "
            "then open the gripper and lift the arm slightly. Once placed, call done."
        ),
        target_block="block2",
        goal_target="target5",
    ),
}

SYSTEM_PROMPT = """You are a robotic manipulation agent controlling a Franka Panda arm in MuJoCo via tools.
You receive ONE camera image per step plus exact forward kinematics (FK), your previous memory JSON, and recent tool history.

COORDINATE CONVENTIONS (IMPORTANT):
- World coordinates are in meters: x in [0.20, 0.60], y in [-0.50, 0.50] (or [-0.30, 0.30] in single-cube scene), z in [0.00, 0.50].
- Cubes are 4 cm wide (cube center z = 0.02 m). Target pads lie on the table at z = 0.00 m.
- To grasp a cube reliably:
  1) Ensure gripper is open: set_gripper(state="open").
  2) Move above the cube: move_to(x, y, z=0.14) and verify alignment in the wrist camera!
  3) Descend to cube height: move_to(x, y, z=0.025).
  4) Close gripper: set_gripper(state="close").
  5) Lift: move_to(x, y, z=0.20).
- To place a cube on a target pad:
  1) Move above target: move_to(tx, ty, z=0.20).
  2) Lower gently: move_to(tx, ty, z=0.045).
  3) Release: set_gripper(state="open").
  4) Lift clear: move_to(tx, ty, z=0.20) and call done.
- Camera axes:
  * In FRONT camera: left is -y, right is +y, farther/up is -x, closer/down is +x.
  * In WRIST camera (looking down): top is +x, bottom is -x, left is +y, right is -y.
  * You can ALWAYS call `project_image_point(u, v, plane_z)` with normalized pixel coordinates u in [0,1] (0=left, 1=right) and v in [0,1] (0=top, 1=bottom) on the CURRENT image to get exact world (x, y) via forward kinematics!

AVAILABLE TOOLS:
1. look_at_scene() -> {}
2. look_overhead(x, y, z) -> {"x": float, "y": float, "z": float}  (e.g. z=0.48 to scan table from above)
3. look_wrist() -> {}
4. get_fk_state() -> {}
5. project_image_point(u, v, plane_z) -> {"u": float, "v": float, "plane_z": float} (plane_z=0.02 for cubes, 0.0 for pads)
6. move_to(x, y, z) -> {"x": float, "y": float, "z": float}
7. set_gripper(state) -> {"state": "open" | "close"}
8. done(summary) -> {"summary": str}

OUTPUT FORMAT:
Return ONLY a single valid JSON object with exactly these keys:
{
  "memory": {"phase": "...", "coords": {}, "note": "..."},
  "tool": "<one of the 8 tool names>",
  "args": { ... }
}
No markdown fences, no extra prose outside JSON.

ADDITIONAL NOTES FOR STACKING & MULTI-STEP TASKS:
- Cubes are 4.0 cm tall (0.04 m). A cube resting on the table has center z = 0.02 m (top surface at z = 0.04 m).
- To stack a cube ON TOP of a 1-cube base (top at z = 0.04 m): hover at z = 0.16, lower to z = 0.068, open gripper, then lift straight up.
- To stack a 3rd cube ON TOP of a 2-cube tower (top at z = 0.08 m): hover at z = 0.20, lower to z = 0.108, open gripper, then lift straight up.
- If a target object is outside the overhead wrist view, call look_at_scene() to locate it cleanly.
- Before descending to grasp or stack, you may refine (x, y) using project_image_point from the wrist camera.
"""


def parse_json_response(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if not text:
        return None
    # Strip optional code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        # Fallback: try extracting first {...} block
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def call_ollama(
    model: str,
    user_text: str,
    img_png_bytes: bytes,
    think: Any = False,
    num_predict: int = 1024,
    timeout: int = 180,
) -> tuple[str, str, float]:
    img_b64 = base64.b64encode(img_png_bytes).decode("ascii")
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": think,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_predict": num_predict,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text, "images": [img_b64]},
        ],
    }
    t0 = time.time()
    out = safe_http_post_json(
        OLLAMA_URL,
        payload,
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    dt = time.time() - t0
    msg = out.get("message", {})
    return (msg.get("content") or "", msg.get("thinking") or "", dt)


def call_anthropic(
    model: str,
    user_text: str,
    img_bytes: bytes,
    media_type: str = "image/jpeg",
    num_predict: int = 1024,
    timeout: int = 180,
) -> tuple[str, str, float]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set")
    img_b64 = base64.b64encode(img_bytes).decode("ascii")
    payload = {
        "model": model,
        "max_tokens": num_predict,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": img_b64,
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    }
    t0 = time.time()
    out = safe_http_post_json(
        os.environ.get("ANTHROPIC_API_URL", ANTHROPIC_URL),
        payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        timeout=timeout,
    )
    dt = time.time() - t0
    text_parts = [b.get("text", "") for b in out.get("content", []) if b.get("type") == "text"]
    think_parts = [b.get("thinking", "") for b in out.get("content", []) if b.get("type") == "thinking"]
    return ("\n".join(text_parts), "\n".join(think_parts), dt)


def call_openai_compat(
    model: str,
    user_text: str,
    img_bytes: bytes,
    media_type: str = "image/jpeg",
    base_url: str | None = None,
    api_key: str | None = None,
    num_predict: int = 1024,
    timeout: int = 180,
) -> tuple[str, str, float]:
    url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "EMPTY"
    img_b64 = base64.b64encode(img_bytes).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": num_predict,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_b64}"}},
                ],
            },
        ],
    }
    t0 = time.time()
    out = safe_http_post_json(
        url,
        payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        timeout=timeout,
    )
    dt = time.time() - t0
    msg = out["choices"][0]["message"]
    return (msg.get("content") or "", msg.get("reasoning_content") or "", dt)


def call_gemini(
    model: str,
    user_text: str,
    img_bytes: bytes,
    media_type: str = "image/jpeg",
    num_predict: int = 1024,
    timeout: int = 180,
) -> tuple[str, str, float]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment/.env")
    safe_model = validate_model_id(model)
    img_b64 = base64.b64encode(img_bytes).decode("ascii")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
        f"?key={urllib.parse.quote(api_key, safe='')}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": media_type, "data": img_b64}},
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
    t0 = time.time()
    out = safe_http_post_json(
        url,
        payload,
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    dt = time.time() - t0
    cands = out.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
    return (text, "", dt)


def call_vlm(
    backend: str,
    model: str,
    user_text: str,
    img_bytes: bytes,
    media_type: str = "image/png",
    think: Any = False,
    num_predict: int = 1024,
    base_url: str | None = None,
) -> tuple[str, str, float]:
    if backend == "ollama":
        return call_ollama(model=model, user_text=user_text, img_png_bytes=img_bytes, think=think, num_predict=num_predict)
    if backend == "anthropic":
        return call_anthropic(model=model, user_text=user_text, img_bytes=img_bytes, media_type=media_type, num_predict=num_predict)
    if backend == "gemini":
        return call_gemini(model=model, user_text=user_text, img_bytes=img_bytes, media_type=media_type, num_predict=num_predict)
    if backend == "openai":
        return call_openai_compat(model=model, user_text=user_text, img_bytes=img_bytes, media_type=media_type, base_url=base_url, num_predict=num_predict)
    raise ValueError(f"Unknown backend: {backend}")


def _img_to_png_bytes(img: np.ndarray) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _get_block_pos(env: RobotToolEnv, name: str) -> np.ndarray:
    return env.data.sensor(f"{name}_pos").data.copy()


def _get_target_pos(env: RobotToolEnv, name: str) -> np.ndarray:
    return env.data.sensor(f"{name}_pos").data.copy()


def run_episode(
    model: str,
    task: TaskSpec,
    max_steps: int,
    think: Any,
    num_predict: int,
    out_dir: Path,
    backend: str = "ollama",
    base_url: str | None = None,
) -> dict[str, Any]:
    # Ensure identical board layout across all models
    np.random.seed(task.seed)
    env = RobotToolEnv(scene=task.scene, width=480, height=480, seed=task.seed)

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    ep_dir = out_dir / f"{safe_model}__think-{think}__{task.name}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Initial observation: front camera
    cam_meta, cur_img = env.look_at_scene()
    cur_view_name = "front"
    env.save_image(cur_img, ep_dir / "step_00_front.png")

    init_block_pos = _get_block_pos(env, task.target_block)
    goal_pos = _get_target_pos(env, task.goal_target) if task.goal_target else None

    # Tracking metrics across the episode
    min_xy_dist = float("inf")
    approached_6cm = False
    descended_and_closed = False
    max_block_z = float(init_block_pos[2])
    lifted_block = False
    brought_near_goal = False
    valid_json_steps = 0
    total_llm_steps = 0
    latencies: list[float] = []

    memory: dict[str, Any] = {}
    step_history: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    done_called = False
    done_summary = ""

    for step in range(1, max_steps + 1):
        fk = env.get_fk_state()
        # Don't pollute history with internal state reads
        env.history.pop()
        env._step_counter -= 1

        cam_fk = fk["front_camera_fk"] if cur_view_name == "front" else fk["wrist_camera_fk"]
        user_context = {
            "task": task.instruction,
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
            "recent_history": step_history[-10:],
        }
        user_text = json.dumps(user_context, ensure_ascii=False)
        img_bytes = _img_to_png_bytes(cur_img)

        total_llm_steps += 1
        try:
            content, thinking, dt = call_vlm(
                backend=backend,
                model=model,
                user_text=user_text,
                img_bytes=img_bytes,
                media_type="image/png",
                think=think,
                num_predict=num_predict,
                base_url=base_url,
            )
        except Exception as e:
            content, thinking, dt = "", "", 0.0
            step_history.append({"step": step, "error": f"{backend}_error: {e}"})
            break

        latencies.append(dt)
        parsed = parse_json_response(content)

        # Save Distil-Labs compatible trace row
        data_uri = f"data:image/png;base64,{base64.b64encode(img_bytes).decode('ascii')}"
        traces.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": data_uri}},
                        ],
                    },
                    {"role": "assistant", "content": content},
                ],
                "meta": {"step": step, "latency_s": round(dt, 2), "thinking_chars": len(thinking)},
            }
        )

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
        if not parsed or parsed.get("tool") not in valid_tools:
            step_history.append(
                {
                    "step": step,
                    "error": "invalid_json_or_tool",
                    "raw_preview": content[:160],
                }
            )
            print(f"    step {step:02d} ({dt:.1f}s): INVALID JSON/TOOL -> {content[:100]!r}", flush=True)
            continue

        valid_json_steps += 1
        if isinstance(parsed.get("memory"), dict):
            memory = parsed["memory"]
        tool = parsed["tool"]
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}

        # Execute tool
        try:
            if tool == "look_at_scene":
                res, cur_img = env.look_at_scene()
                cur_view_name = "front"
                summary_out = {"view": "front", "ee_pos_xyz": res["ee_pos_xyz"]}
            elif tool == "look_overhead":
                x = float(args.get("x", 0.38))
                y = float(args.get("y", 0.0))
                z = float(args.get("z", 0.48))
                res, cur_img = env.look_overhead(x=x, y=y, z=z)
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
                    "wrist_table_bounds": res["wrist_camera_fk"].get("table_visible_bounds"),
                }
            elif tool == "project_image_point":
                u = float(args.get("u", 0.5))
                v = float(args.get("v", 0.5))
                plane_z = float(args.get("plane_z", 0.02))
                res = env.project_image_point(u=u, v=v, plane_z=plane_z)
                summary_out = res
            elif tool == "move_to":
                x = float(args.get("x", fk["ee_pos_xyz"][0]))
                y = float(args.get("y", fk["ee_pos_xyz"][1]))
                z = float(args.get("z", fk["ee_pos_xyz"][2]))
                res, cur_img = env.move_to(x=x, y=y, z=z)
                cur_view_name = "wrist"
                summary_out = {
                    "reached_xyz": res["reached_xyz"],
                    "error_m": res["error_m"],
                    "visible_table": res["wrist_camera_fk"].get("table_visible_bounds"),
                }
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
                done_summary = str(args.get("summary", ""))
                summary_out = {"done": True, "summary": done_summary}
            else:
                summary_out = {"error": f"unhandled tool {tool}"}
        except Exception as e:
            summary_out = {"error": f"tool_exec_error: {e}"}

        step_history.append({"step": step, "tool": tool, "args": args, "result": summary_out})

        # Update physics progress metrics
        ee_pos = env.data.sensor("2f85/pinch_pos").data.copy()
        blk_pos = _get_block_pos(env, task.target_block)
        gripper_closed = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)
        xy_dist = float(np.linalg.norm(ee_pos[:2] - blk_pos[:2]))
        if xy_dist < min_xy_dist:
            min_xy_dist = xy_dist
        if xy_dist < 0.06:
            approached_6cm = True
        if xy_dist < 0.035 and ee_pos[2] <= 0.055 and gripper_closed > 0.5:
            descended_and_closed = True
        if blk_pos[2] > max_block_z:
            max_block_z = float(blk_pos[2])
        if blk_pos[2] >= 0.05:
            lifted_block = True
        if goal_pos is not None:
            g_dist = float(np.linalg.norm(blk_pos[:2] - goal_pos[:2]))
            if g_dist < 0.10:
                brought_near_goal = True

        print(
            f"    step {step:02d} ({dt:.1f}s): {tool}({args}) -> ee={[round(v,3) for v in ee_pos]}, "
            f"blk={[round(v,3) for v in blk_pos]}",
            flush=True,
        )

        if done_called:
            break

    # Save final front scene snapshot
    _, final_front = env.look_at_scene()
    env.save_image(final_front, ep_dir / "final_front.png")

    final_blk = _get_block_pos(env, task.target_block)
    gripper_closed_end = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)

    # Compute final success & partial score (0.0 .. 1.0)
    if task.goal_target is None:
        # Lift task
        success = bool(final_blk[2] >= 0.12 or max_block_z >= 0.12)
        score = (
            (0.25 if approached_6cm else 0.0)
            + (0.25 if descended_and_closed else 0.0)
            + (0.25 if lifted_block else 0.0)
            + (0.25 if success else 0.0)
        )
        final_goal_dist_cm = None
    else:
        if goal_pos is None:
            raise RuntimeError("goal_pos must be initialized for placement tasks")
        final_goal_dist = float(np.linalg.norm(final_blk[:2] - goal_pos[:2]))
        final_goal_dist_cm = round(final_goal_dist * 100.0, 1)
        moved_block = bool(lifted_block or np.linalg.norm(final_blk[:2] - init_block_pos[:2]) > 0.04)
        success = bool(final_goal_dist < 0.055 and final_blk[2] < 0.045 and gripper_closed_end < 0.5)
        score = (
            (0.25 if approached_6cm else 0.0)
            + (0.25 if moved_block else 0.0)
            + (0.25 if brought_near_goal else 0.0)
            + (0.25 if success else 0.0)
        )

    result = {
        "model": model,
        "think": think,
        "task": task.name,
        "success": success,
        "score": round(score, 2),
        "steps": total_llm_steps,
        "json_valid_pct": round(100.0 * valid_json_steps / max(1, total_llm_steps), 1),
        "min_xy_dist_cm": round(min_xy_dist * 100.0, 1),
        "max_block_z_cm": round(max_block_z * 100.0, 1),
        "final_goal_dist_cm": final_goal_dist_cm,
        "avg_latency_s": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "done_called": done_called,
        "init_block_xyz": [round(float(v), 3) for v in init_block_pos],
        "final_block_xyz": [round(float(v), 3) for v in final_blk],
        "goal_xyz": [round(float(v), 3) for v in goal_pos] if goal_pos is not None else None,
        "history": step_history,
    }

    (ep_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    try:
        from telemetry_ch import log_episode_live

        log_episode_live({**result, "backend": backend}, suite="eval_simple", source_file=str(ep_dir / "result.json"))
    except Exception:
        pass
    with (ep_dir / "traces.jsonl").open("w") as f:
        for row in traces:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    env.close()
    return result


def parse_think_arg(val: str) -> Any:
    low = val.lower()
    if low == "false":
        return False
    if low == "true":
        return True
    return val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specs: either 'model_name' or 'model_name@think' (e.g. inkling-2-mini:26b-a5b-nvfp4@low)",
    )
    parser.add_argument("--backend", choices=["ollama", "anthropic", "openai", "gemini"], default="ollama")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL (for vLLM/OpenRouter/Distil Labs)")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS.keys()), choices=list(TASKS.keys()))
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--out", type=Path, default=Path("eval_results"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []

    for spec in args.models:
        if "@" in spec:
            model_name, think_raw = spec.rsplit("@", 1)
            think_val = parse_think_arg(think_raw)
        else:
            model_name = spec
            think_val = False

        print(f"\n================ MODEL: {model_name} (backend={args.backend}, think={think_val}) ================", flush=True)
        for task_name in args.tasks:
            task = TASKS[task_name]
            print(f"\n--- Task: {task.name} (seed={task.seed}) ---", flush=True)
            res = run_episode(
                model=model_name,
                task=task,
                max_steps=args.max_steps,
                think=think_val,
                num_predict=args.num_predict,
                out_dir=args.out,
                backend=args.backend,
                base_url=args.base_url,
            )
            all_results.append(res)
            print(
                f"  => RESULT: success={res['success']} score={res['score']:.2f} "
                f"min_xy={res['min_xy_dist_cm']}cm max_z={res['max_block_z_cm']}cm "
                f"goal_dist={res['final_goal_dist_cm']}cm json={res['json_valid_pct']}% "
                f"steps={res['steps']} avg_lat={res['avg_latency_s']}s",
                flush=True,
            )

    summary_path = args.out / "summary.json"
    # Merge with existing summary if present
    existing: list[dict[str, Any]] = []
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text())
        except Exception:
            existing = []
    by_key = {(r["model"], str(r["think"]), r["task"]): r for r in existing}
    for r in all_results:
        by_key[(r["model"], str(r["think"]), r["task"])] = {k: v for k, v in r.items() if k != "history"}
    merged = list(by_key.values())
    summary_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

    print("\n================ SUMMARY TABLE ================")
    print(f"{'Model':34s} {'Think':6s} {'Task':15s} {'Succ':5s} {'Score':5s} {'MinXY':6s} {'GoalD':6s} {'JSON%':6s} {'Steps':5s} {'Sec/st':6s}")
    for r in all_results:
        gd = f"{r['final_goal_dist_cm']}cm" if r["final_goal_dist_cm"] is not None else "-"
        print(
            f"{r['model']:34s} {str(r['think']):6s} {r['task']:15s} "
            f"{str(r['success']):5s} {r['score']:5.2f} {r['min_xy_dist_cm']:5.1f}cm "
            f"{gd:6s} {r['json_valid_pct']:5.1f}% {r['steps']:5d} {r['avg_latency_s']:5.1f}s"
        )


if __name__ == "__main__":
    main()
