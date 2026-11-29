"""Full Simple / Hard / OOD benchmark & verification suite for NormaCore ElRobot (7+1 DOF).

Supports:
  - `--test-oracle`: Scripted pick-and-place physics & camera verification (zero API calls).
  - `--suite simple|hard|ood|all`: Run any VLM (`--backend gemini|anthropic|openai|ollama`)
    on standardized ElRobot tabletop tasks (3.0 cm cubes, Logitech C270 front + Innomaker U20CAM wrist).

Usage:
  uv run python -m elrobot_sim.eval_elrobot --test-oracle
  uv run python -m elrobot_sim.eval_elrobot --backend gemini --model gemini-4-hydrogen --label gemini_4_hydrogen --suite all
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import collect_multi
from eval_agent import parse_json_response

from .sim_tools import CUBE_HALF_M, ElRobotToolEnv


ELROBOT_SYSTEM_PROMPT = """You are a robotic manipulation agent controlling a 7+1 DOF NormaCore ElRobot arm in MuJoCo via tools.
You receive ONE camera image per step (640x480) plus exact forward kinematics (FK), your previous memory JSON, and recent tool history.

COORDINATE CONVENTIONS (IMPORTANT):
- World coordinates are in meters relative to robot base (0, 0, 0): x in [0.13, 0.34], y in [-0.17, 0.17], z in [0.012, 0.22].
- Cubes are 3.0 cm wide (table cube center z = 0.015 m; 2nd-level stacked cube center z = 0.045 m; 3rd-level cube center z = 0.075 m).
- Target pads lie flat on the table at z = 0.00 m (5.6 cm square).
- To grasp a cube reliably (NOTE: cubes may be rotated randomly on the table!):
  1) Ensure gripper is open: set_gripper(state="open").
  2) Move above the cube: move_to(x, y, z=0.11) and inspect its orientation in the wrist camera!
  3) If the cube's sides are angled/rotated relative to the parallel jaws (jaws open left-right in the wrist view), call `rotate_gripper(yaw_deg)` (`yaw_deg` in [-90, +90], CCW viewed from above) to align the jaws flat against two parallel faces of the cube (NOT across diagonal corners!). The chosen `yaw_deg` persists across subsequent `move_to()` calls.
  4) Descend to cube height: move_to(x, y, z=0.017) for a table cube, OR z=0.047 for a 2nd-level stacked cube!
  5) Close gripper: set_gripper(state="close").
  6) Lift clear: move_to(x, y, z=0.14).
  7) Optionally call `rotate_gripper(yaw_deg=0)` (or match the base cube's yaw) before placing/stacking cleanly!
- To place a cube on a target pad or table spot:
  1) Move above target: move_to(tx, ty, z=0.14).
  2) Lower gently: move_to(tx, ty, z=0.024).
  3) Release: set_gripper(state="open").
  4) Lift clear: move_to(tx, ty, z=0.15).
- To STACK a cube stably on top of another cube (level 2):
  1) Move above base cube: move_to(bx, by, z=0.14).
  2) Lower directly over base cube: move_to(bx, by, z=0.052).
  3) Release: set_gripper(state="open").
  4) Lift straight up: move_to(bx, by, z=0.17).
- To STACK a 3rd cube on top of a 2-cube tower (level 3):
  1) Move above tower: move_to(bx, by, z=0.17).
  2) Lower directly over tower: move_to(bx, by, z=0.082).
  3) Release: set_gripper(state="open").
  4) Lift straight up: move_to(bx, by, z=0.20).
- Camera axes:
  * In FRONT camera (Logitech C270, height 30 cm, 50 cm from base, 45 deg down): left is -y, right is +y, up/far is -x (toward robot base), down/close is +x.
  * In WRIST camera (Innomaker U20CAM-1080P between the parallel jaws): top is +x, bottom is -x, left is +y, right is -y.
  * ALWAYS call `project_image_point(u, v, plane_z)` with normalized pixel coordinates u in [0,1] (0=left, 1=right) and v in [0,1] (0=top, 1=bottom) on the CURRENT image to get exact world (x, y) via forward kinematics!

AVAILABLE TOOLS:
1. look_at_scene() -> {}
2. look_overhead(x, y, z) -> {"x": float, "y": float, "z": float}
3. look_wrist() -> {}
4. get_fk_state() -> {}
5. project_image_point(u, v, plane_z) -> {"u": float, "v": float, "plane_z": float}
6. move_to(x, y, z) -> {"x": float, "y": float, "z": float}
7. rotate_gripper(yaw_deg) -> {"yaw_deg": float}  # vertical-axis wrist yaw in [-90, +90] deg (CCW from above)
8. set_gripper(state) -> {"state": "open" | "close"}
9. done(reason) -> {"reason": str}

RESPONSE FORMAT:
Output ONLY a single valid JSON object (no markdown fences, no extra text):
{
  "thought": "brief reasoning about what you see and next subgoal",
  "memory": {"note": "concise state and known world coords (<= 30 words)"},
  "tool": "one of the 9 tool names above",
  "args": { ... }
}
"""


@dataclass(frozen=True)
class ElTaskSpec:
    suite: str  # "simple" | "hard" | "ood"
    name: str
    scene: str  # "pick" | "arrange" | "hard" | "ood"
    seed: int
    max_steps: int
    instruction: str


EL_TASKS: list[ElTaskSpec] = [
    # --- SIMPLE ---
    ElTaskSpec(
        suite="simple",
        name="pick_cube",
        scene="pick",
        seed=101,
        max_steps=16,
        instruction=(
            "Find the RED cube on the table, grasp it with the parallel gripper, and lift it "
            "at least 8 cm above the table (z >= 0.11). Once lifted and holding it, call done."
        ),
    ),
    ElTaskSpec(
        suite="simple",
        name="red_to_red",
        scene="arrange",
        seed=102,
        max_steps=20,
        instruction=(
            "Pick up the RED cube and place it onto the RED target pad on the table, "
            "then open the gripper, lift the arm clear (z >= 0.14), and call done."
        ),
    ),
    ElTaskSpec(
        suite="simple",
        name="blue_to_purple",
        scene="arrange",
        seed=103,
        max_steps=20,
        instruction=(
            "Pick up the BLUE cube and place it onto the PURPLE target pad on the table, "
            "then open the gripper, lift the arm clear (z >= 0.14), and call done."
        ),
    ),
    # --- HARD ---
    ElTaskSpec(
        suite="hard",
        name="stack_red_on_blue",
        scene="arrange",
        seed=501,
        max_steps=24,
        instruction=(
            "Pick up the RED cube and stack it stably directly ON TOP of the BLUE cube "
            "(release at z = 0.052). Open the gripper, lift clear (z >= 0.16), and call done."
        ),
    ),
    ElTaskSpec(
        suite="hard",
        name="arrange_two_cubes",
        scene="arrange",
        seed=503,
        max_steps=32,
        instruction=(
            "Place BOTH cubes onto their target pads: "
            "(1) Put the RED cube onto the RED target pad, and "
            "(2) Put the BLUE cube onto the PURPLE target pad. "
            "Open the gripper, lift clear (z >= 0.14), and call done."
        ),
    ),
    ElTaskSpec(
        suite="hard",
        name="stack_tower_3",
        scene="hard",
        seed=502,
        max_steps=34,
        instruction=(
            "Build a 3-cube vertical tower on top of the BLUE cube: "
            "(1) Stack the RED cube on top of the BLUE cube (release at z = 0.052), then "
            "(2) Stack the PURPLE cube on top of the RED cube (release at z = 0.082) "
            "(BLUE bottom, RED middle, PURPLE top). Open the gripper, lift clear (z >= 0.19), and call done."
        ),
    ),
    # --- OOD ---
    ElTaskSpec(
        suite="ood",
        name="unblock_and_pick",
        scene="hard",
        seed=801,
        max_steps=32,
        instruction=(
            "The RED cube is blocked because the PURPLE cube is resting directly on top of it (at z ≈ 0.045 m). "
            "First pick up the PURPLE cube from the top (descend to z = 0.047!) and place it aside on the PURPLE "
            "target pad (or clear area on the table). Then pick up the RED cube underneath it (at z = 0.017) "
            "and place it onto the RED target pad. Open the gripper, lift clear (z >= 0.14), and call done."
        ),
    ),
    ElTaskSpec(
        suite="ood",
        name="stack_on_green_pad",
        scene="ood",
        seed=802,
        max_steps=32,
        instruction=(
            "Build a 2-cube tower directly ON TOP of the DARK GREEN target pad: "
            "(1) Pick up the BLUE cube and place it onto the DARK GREEN target pad, then "
            "(2) Pick up the RED cube and stack it stably directly on top of the BLUE cube (release at z = 0.052). "
            "Open the gripper, lift clear (z >= 0.16), and call done."
        ),
    ),
    ElTaskSpec(
        suite="ood",
        name="swap_in_place",
        scene="ood",
        seed=803,
        max_steps=38,
        instruction=(
            "Swap the exact starting positions of the RED cube and the BLUE cube on the table using a temporary spot: "
            "(1) Pick up the RED cube and place it on an empty temporary spot (for example onto the DARK GREEN pad), "
            "(2) Pick up the BLUE cube and place it at the RED cube's original position, "
            "(3) Pick up the RED cube from the temporary spot and place it at the BLUE cube's original position. "
            "Open the gripper, lift clear (z >= 0.14), and call done."
        ),
    ),
]


def setup_elrobot_task(task: ElTaskSpec, use_real_calibration: bool = True) -> tuple[ElRobotToolEnv, dict[str, Any]]:
    env = ElRobotToolEnv(
        scene=task.scene,  # type: ignore[arg-type]
        width=640,
        height=480,
        seed=task.seed,
        front_cam_height_m=0.30,
        front_cam_dist_m=0.50,
        front_cam_pitch_deg=45.0,
        front_cam_fovy_deg=38.0,
        wrist_cam_fovy_deg=76.0,
        use_real_calibration=use_real_calibration,
    )

    if task.name == "unblock_and_pick":
        # Place PURPLE cube directly on top of RED cube and let physics settle
        red_pos = env.data.sensor("block_red_pos").data.copy()
        env._set_free_body("block_purple", (float(red_pos[0]), float(red_pos[1]), 0.046), yaw_rad=env._sample_cube_yaw())
        # Hide blue cube off-table so scene matches Panda unblock_and_pick cleanly
        env._set_free_body("block_blue", (2.0, 2.0, CUBE_HALF_M))
        mujoco.mj_forward(env.model, env.data)
        for _ in range(50):
            mujoco.mj_step(env.model, env.data)
        mujoco.mj_forward(env.model, env.data)

    init_state = {
        "red_init": env.data.sensor("block_red_pos").data.copy(),
        "blue_init": env.data.sensor("block_blue_pos").data.copy(),
        "purple_init": env.data.sensor("block_purple_pos").data.copy(),
    }
    return env, init_state


def grade_elrobot_task(
    task: ElTaskSpec, env: ElRobotToolEnv, init_state: dict[str, Any]
) -> tuple[bool, float, dict[str, Any]]:
    mujoco.mj_forward(env.model, env.data)
    b_red = env.data.sensor("block_red_pos").data.copy()
    b_blue = env.data.sensor("block_blue_pos").data.copy()
    b_purple = env.data.sensor("block_purple_pos").data.copy()
    p_red = env.data.sensor("pad_red_pos").data.copy()
    p_purple = env.data.sensor("pad_purple_pos").data.copy()
    p_green = env.data.sensor("pad_green_pos").data.copy()
    ee = env.data.sensor("pinch_pos").data.copy()
    jaw_r = float(env.data.qpos[env._jaw_r_qpos_adr])
    released = bool(jaw_r < 0.008 and float(ee[2]) >= 0.10)

    if task.name == "pick_cube":
        ok = bool(float(b_red[2]) >= 0.075)
        score = 1.0 if ok else (0.5 if float(b_red[2]) >= 0.035 else 0.0)
        return ok, score, {"red_z_cm": round(float(b_red[2]) * 100, 2)}

    if task.name == "red_to_red":
        d = float(np.linalg.norm(b_red[:2] - p_red[:2]))
        ok = bool(d < 0.035 and float(b_red[2]) < 0.030 and released)
        score = 1.0 if ok else (0.5 if d < 0.055 else 0.0)
        return ok, score, {"goal_dist_cm": round(d * 100, 2), "released": released}

    if task.name == "blue_to_purple":
        d = float(np.linalg.norm(b_blue[:2] - p_purple[:2]))
        ok = bool(d < 0.035 and float(b_blue[2]) < 0.030 and released)
        score = 1.0 if ok else (0.5 if d < 0.055 else 0.0)
        return ok, score, {"goal_dist_cm": round(d * 100, 2), "released": released}

    if task.name == "stack_red_on_blue":
        xy = float(np.linalg.norm(b_red[:2] - b_blue[:2]))
        stacked = bool(xy < 0.028 and float(b_red[2]) >= 0.039 and float(b_blue[2]) < 0.025)
        ok = bool(stacked and released)
        score = 1.0 if ok else (0.5 if stacked else 0.0)
        return ok, score, {"xy_cm": round(xy * 100, 2), "red_z_cm": round(float(b_red[2]) * 100, 2), "released": released}

    if task.name == "arrange_two_cubes":
        d1 = float(np.linalg.norm(b_red[:2] - p_red[:2]))
        d2 = float(np.linalg.norm(b_blue[:2] - p_purple[:2]))
        ok1 = bool(d1 < 0.035 and float(b_red[2]) < 0.030)
        ok2 = bool(d2 < 0.035 and float(b_blue[2]) < 0.030)
        ok = bool(ok1 and ok2 and released)
        score = (0.5 if ok1 else 0.0) + (0.5 if ok2 else 0.0)
        if not released and ok1 and ok2:
            score = 0.75
        return ok, score, {"d1_cm": round(d1 * 100, 2), "d2_cm": round(d2 * 100, 2), "ok1": ok1, "ok2": ok2, "released": released}

    if task.name == "stack_tower_3":
        xy_rb = float(np.linalg.norm(b_red[:2] - b_blue[:2]))
        xy_pr = float(np.linalg.norm(b_purple[:2] - b_red[:2]))
        lvl2 = bool(xy_rb < 0.028 and float(b_red[2]) >= 0.039 and float(b_blue[2]) < 0.025)
        lvl3 = bool(lvl2 and xy_pr < 0.028 and float(b_purple[2]) >= 0.068)
        ok = bool(lvl3 and released)
        score = (0.5 if lvl2 else 0.0) + (0.5 if ok else 0.0)
        return ok, score, {
            "xy_rb_cm": round(xy_rb * 100, 2),
            "xy_pr_cm": round(xy_pr * 100, 2),
            "lvl2": lvl2,
            "lvl3": lvl3,
            "released": released,
        }

    if task.name == "unblock_and_pick":
        d_red_pad = float(np.linalg.norm(b_red[:2] - p_red[:2]))
        d_purple_off = float(np.linalg.norm(b_purple[:2] - init_state["red_init"][:2]))
        unblocked = bool(d_purple_off > 0.055 and float(b_purple[2]) < 0.030)
        red_placed = bool(d_red_pad < 0.035 and float(b_red[2]) < 0.030)
        ok = bool(unblocked and red_placed and released)
        score = (0.5 if unblocked else 0.0) + (0.5 if (red_placed and released) else 0.0)
        return ok, score, {
            "unblocked": unblocked,
            "purple_moved_cm": round(d_purple_off * 100, 2),
            "red_to_red_pad_cm": round(d_red_pad * 100, 2),
            "released": released,
        }

    if task.name == "stack_on_green_pad":
        d_blue_pad = float(np.linalg.norm(b_blue[:2] - p_green[:2]))
        xy_rb = float(np.linalg.norm(b_red[:2] - b_blue[:2]))
        blue_on_pad = bool(d_blue_pad < 0.035 and float(b_blue[2]) < 0.028)
        red_on_blue = bool(blue_on_pad and xy_rb < 0.028 and float(b_red[2]) >= 0.039)
        ok = bool(red_on_blue and released)
        score = (0.5 if blue_on_pad else 0.0) + (0.5 if ok else 0.0)
        return ok, score, {
            "blue_to_green_pad_cm": round(d_blue_pad * 100, 2),
            "xy_rb_cm": round(xy_rb * 100, 2),
            "blue_on_pad": blue_on_pad,
            "red_on_blue": red_on_blue,
            "released": released,
        }

    if task.name == "swap_in_place":
        d_blue_to_old_red = float(np.linalg.norm(b_blue[:2] - init_state["red_init"][:2]))
        d_red_to_old_blue = float(np.linalg.norm(b_red[:2] - init_state["blue_init"][:2]))
        blue_ok = bool(d_blue_to_old_red < 0.035 and float(b_blue[2]) < 0.030)
        red_ok = bool(d_red_to_old_blue < 0.035 and float(b_red[2]) < 0.030)
        ok = bool(blue_ok and red_ok and released)
        score = (0.5 if blue_ok else 0.0) + (0.5 if red_ok else 0.0)
        if not released and blue_ok and red_ok:
            score = 0.75
        return ok, score, {
            "blue_to_old_red_cm": round(d_blue_to_old_red * 100, 2),
            "red_to_old_blue_cm": round(d_red_to_old_blue * 100, 2),
            "blue_ok": blue_ok,
            "red_ok": red_ok,
            "released": released,
        }

    raise ValueError(f"Unknown task: {task.name}")


def _img_to_jpeg_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 24) -> Path | None:
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    if proc.stdin is None:
        raise RuntimeError("Failed to open ffmpeg stdin pipe")
    try:
        # Hold initial frame 0.5s and final frame 1.0s for clean viewing
        for _ in range(fps // 2):
            proc.stdin.write(frames[0].tobytes())
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        for _ in range(fps):
            proc.stdin.write(frames[-1].tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    return out_path if proc.returncode == 0 else None


def run_vlm_task(
    task: ElTaskSpec,
    backend: str,
    model: str,
    label: str,
    out_dir: Path,
    base_url: str | None = None,
    use_real_calibration: bool = True,
    record_video: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    collect_multi.UNIFIED_SYSTEM_PROMPT = ELROBOT_SYSTEM_PROMPT
    env, init_state = setup_elrobot_task(task, use_real_calibration=use_real_calibration)
    if record_video:
        env.start_video_recording(stride=12)
    meta, img = env.look_at_scene()
    memory: dict[str, Any] = {"note": "starting task"}
    recent: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_cost = 0.0
    valid_json = 0
    done_called = False

    print(f"\n=== [ElRobot | {task.suite.upper()}] {label} :: {task.name} (seed={task.seed}) ===", flush=True)

    for step in range(1, task.max_steps + 1):
        fk = env.get_fk_state()
        user_payload = {
            "step": step,
            "max_steps": task.max_steps,
            "task": task.instruction,
            "robot_fk": {
                "ee_pos_xyz": fk["ee_pos_xyz"],
                "gripper_yaw_deg": fk["gripper_yaw_deg"],
                "gripper_closed_ratio": fk["gripper_closed_ratio"],
                "workspace_bounds": fk["workspace_bounds"],
            },
            "last_view": meta,
            "memory": memory,
            "recent_steps": recent[-6:],
        }
        try:
            raw_text, dt, _usage, step_cost = collect_multi.call_model_with_usage(
                backend=backend,
                model=model,
                user_text=json.dumps(user_payload, ensure_ascii=False),
                jpeg_bytes=_img_to_jpeg_bytes(img),
                base_url=base_url,
            )
        except Exception as exc:
            print(f"  step {step:02d} API ERROR: {exc}", flush=True)
            history.append({"step": step, "error": str(exc)})
            break
        latencies.append(dt)
        total_cost += float(step_cost)

        action = parse_json_response(raw_text)
        if not action or "tool" not in action:
            print(f"  step {step:02d} ({dt:.2f}s) INVALID JSON -> {raw_text[:100]!r}", flush=True)
            history.append({"step": step, "error": "invalid_json", "raw": raw_text[:200]})
            recent.append({"step": step, "error": "invalid_json"})
            continue

        valid_json += 1
        tool = str(action["tool"])
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        thought = str(action.get("thought") or "")
        if isinstance(action.get("memory"), dict):
            memory = action["memory"]

        if tool == "done":
            done_called = True
            print(f"  step {step:02d} ({dt:.2f}s) done({args}) | {thought[:80]}", flush=True)
            history.append({
                "step": step,
                "tool": "done",
                "args": args,
                "thought": thought,
                "memory": dict(memory),
                "latency_s": round(dt, 3),
                "result": {"done": True},
            })
            break

        try:
            if tool == "look_at_scene":
                meta, img = env.look_at_scene()
                res: dict[str, Any] = {"view": "front_scene"}
            elif tool == "look_wrist":
                meta, img = env.look_wrist()
                res = {"view": "wrist_cam", "table_center_xy": meta["camera_fk"].get("table_center_xy")}
            elif tool == "look_overhead":
                meta, img = env.look_overhead(
                    x=float(args.get("x", 0.21)),
                    y=float(args.get("y", 0.0)),
                    z=float(args.get("z", 0.17)),
                )
                res = {"reached_xyz": meta["reached_xyz"], "view": "overhead_wrist"}
            elif tool == "get_fk_state":
                res = env.get_fk_state()
            elif tool == "project_image_point":
                res = env.project_image_point(
                    u=float(args["u"]),
                    v=float(args["v"]),
                    plane_z=float(args.get("plane_z", CUBE_HALF_M)),
                )
            elif tool == "move_to":
                meta, img = env.move_to(
                    x=float(args["x"]),
                    y=float(args["y"]),
                    z=float(args["z"]),
                )
                res = {"reached_xyz": meta["reached_xyz"], "error_m": meta["error_m"]}
            elif tool == "rotate_gripper":
                meta, img = env.rotate_gripper(yaw_deg=float(args.get("yaw_deg", 0.0)))
                res = {"requested_yaw_deg": meta["requested_yaw_deg"], "actual_yaw_deg": meta["actual_yaw_deg"]}
            elif tool == "set_gripper":
                state = "close" if str(args.get("state", "open")).lower() == "close" else "open"
                meta, img = env.set_gripper(state)
                res = {"gripper_state": state, "gripper_closed_ratio": meta["gripper_closed_ratio"]}
            else:
                res = {"error": f"Unknown tool: {tool}"}
        except Exception as exc:
            res = {"error": f"Tool execution failed: {exc}"}

        print(f"  step {step:02d} ({dt:.2f}s) {tool}({args}) -> {res}", flush=True)
        history.append({
            "step": step,
            "tool": tool,
            "args": args,
            "thought": thought,
            "memory": dict(memory),
            "latency_s": round(dt, 3),
            "result": res,
        })
        recent.append({"step": step, "tool": tool, "args": args, "result": res})

    ok, score, details = grade_elrobot_task(task, env, init_state)
    _, final_front = env.look_at_scene()
    task_dir = out_dir / label / f"{task.suite}__{task.name}"
    task_dir.mkdir(parents=True, exist_ok=True)
    env.save_image(final_front, task_dir / "final_front.png")
    video_path_str: str | None = None
    if record_video:
        frames = env.stop_video_recording()
        vid_out = Path("elrobot_sim/renders/videos") / f"{label}__{task.suite}__{task.name}.mp4"
        saved = _write_mp4(frames, vid_out, fps=24)
        if saved:
            video_path_str = str(saved)
            print(f"  => VIDEO saved ({len(frames)} frames) -> {saved}", flush=True)

    result = {
        "robot": "normacore_elrobot_7dof",
        "suite": f"elrobot_{task.suite}",
        "task": task.name,
        "seed": task.seed,
        "backend": backend,
        "model": model,
        "label": label,
        "success": ok,
        "score": round(score, 3),
        "steps": len(history),
        "done_called": done_called,
        "json_valid_pct": round(100.0 * valid_json / max(1, len(history)), 1),
        "avg_latency_s": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "cost_usd": round(total_cost, 4),
        "details": details,
        "history": history,
    }
    (task_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(
        f"  => RESULT {task.name}: success={ok} score={score:.2f} steps={len(history)} "
        f"lat={result['avg_latency_s']}s cost=${total_cost:.4f} details={details}",
        flush=True,
    )
    env.close()
    return result, final_front


def make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 2) -> Path:
    w, h = images[0][1].shape[1], images[0][1].shape[0]
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(images):
        r, c = divmod(idx, cols)
        canvas.paste(Image.fromarray(arr), (c * w, r * h))
        draw.rectangle([c * w + 8, r * h + 8, c * w + min(w - 16, 460), r * h + 34], fill=(10, 14, 20))
        draw.text((c * w + 16, r * h + 14), label, fill=(250, 220, 40))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def run_oracle_verification(out_dir: Path, use_real_calibration: bool = True) -> dict[str, Any]:
    env = ElRobotToolEnv(
        scene="arrange",
        seed=102,
        width=640,
        height=480,
        front_cam_height_m=0.30,
        front_cam_dist_m=0.50,
        front_cam_pitch_deg=45.0,
        front_cam_fovy_deg=38.0,
        wrist_cam_fovy_deg=76.0,
        use_real_calibration=use_real_calibration,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    fk0 = env.get_fk_state()
    front_meta, front_img = env.look_at_scene()
    proj_center = env.project_image_point(0.5, 0.5, plane_z=0.0)
    wrist_meta, wrist_img = env.look_wrist()
    side_img = env._render_camera("side_debug")

    env.save_image(front_img, out_dir / "front_initial.png")
    env.save_image(wrist_img, out_dir / "wrist_initial.png")
    env.save_image(side_img, out_dir / "side_initial.png")

    gt_before = env.get_ground_truth_debug()
    rx, ry, _ = gt_before["blocks"]["block_red"]
    px, py, _ = gt_before["pads"]["pad_red"]

    m_above, _ = env.move_to(rx, ry, 0.11)
    m_grasp, _ = env.move_to(rx, ry, CUBE_HALF_M + 0.002)
    env.set_gripper("close")
    env.move_to(rx, ry, 0.13)
    gt_lifted = env.get_ground_truth_debug()
    lifted_z_mm = round(gt_lifted["blocks"]["block_red"][2] * 1000.0, 1)

    env.move_to(px, py, 0.13)
    env.move_to(px, py, CUBE_HALF_M + 0.005)
    env.set_gripper("open")
    env.move_to(px, py, 0.15)

    _, front_after = env.look_at_scene()
    side_after = env._render_camera("side_debug")
    env.save_image(front_after, out_dir / "front_after.png")
    env.save_image(side_after, out_dir / "side_after.png")

    gt_after = env.get_ground_truth_debug()
    fx, fy, fz = gt_after["blocks"]["block_red"]
    err_mm = round(float(np.hypot(fx - px, fy - py)) * 1000.0, 1)

    sheet = make_contact_sheet(
        [
            ("Front Cam: Logitech C270 (h=30cm, d=50cm, 45deg)", front_img),
            ("Wrist Cam: Innomaker U20CAM-1080P (76deg VFOV)", wrist_img),
            (f"Side View (7+1 DOF ElRobot) | Center={proj_center['world_xyz'][:2]}", side_img),
            (f"Front After Pick&Place (lifted={lifted_z_mm}mm, err={err_mm}mm)", front_after),
        ],
        out_dir / "elrobot_verify_sheet.png",
    )

    summary = {
        "front_camera_fk": front_meta["camera_fk"],
        "wrist_camera_fk": wrist_meta["camera_fk"],
        "center_ray_table_hit_xyz": proj_center["world_xyz"],
        "ik_err_above_mm": round(m_above["error_m"] * 1000.0, 2),
        "ik_err_grasp_mm": round(m_grasp["error_m"] * 1000.0, 2),
        "lifted_cube_z_mm": lifted_z_mm,
        "placement_err_mm": err_mm,
        "grasp_success": lifted_z_mm > 80.0,
        "place_success": err_mm < 20.0 and fz < 0.030,
        "contact_sheet": str(sheet),
        "fk_init_ee": fk0["ee_pos_xyz"],
    }
    env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NormaCore ElRobot MuJoCo benchmark & verification")
    parser.add_argument("--test-oracle", action="store_true", help="Run scripted pick-and-place verification")
    parser.add_argument("--no-real-calib", action="store_true", help="Disable real calibration files and use default BOM preset")
    parser.add_argument("--suite", choices=["simple", "hard", "ood", "all"], default="all")
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task names to run")
    parser.add_argument("--record-video", action="store_true", help="Save side-by-side Front+Wrist H.264 MP4 per episode ($0 extra API cost)")
    parser.add_argument("--backend", choices=["gemini", "anthropic", "openai", "ollama"], default="gemini")
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--label", default="gemini_4_hydrogen")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("elrobot_sim/eval_results"))
    args = parser.parse_args()

    if args.test_oracle:
        res = run_oracle_verification(Path("elrobot_sim/renders"), use_real_calibration=not args.no_real_calib)
        print(json.dumps(res, indent=2))
        return

    selected = [
        t for t in EL_TASKS
        if (args.tasks is not None and t.name in args.tasks)
        or (args.tasks is None and (args.suite == "all" or t.suite == args.suite))
    ]
    results: list[dict[str, Any]] = []
    frames: list[tuple[str, np.ndarray]] = []
    for t in selected:
        r, frame = run_vlm_task(
            task=t,
            backend=args.backend,
            model=args.model,
            label=args.label,
            out_dir=args.out_dir,
            base_url=args.base_url,
            use_real_calibration=not args.no_real_calib,
            record_video=args.record_video,
        )
        results.append(r)
        tag = "PASS" if r["success"] else f"FAIL ({r['score']:.2f})"
        frames.append((f"[{t.suite.upper()}] {t.name}: {tag} ({r['steps']} steps)", frame))

    sheet_path = Path("elrobot_sim/renders") / f"elrobot_{args.label}_{args.suite}_grid.png"
    make_contact_sheet(frames, sheet_path, cols=3 if len(frames) >= 6 else 2)

    print("\n=== ELROBOT BENCHMARK SUMMARY ===", flush=True)
    for suite_name in ("simple", "hard", "ood"):
        sub = [r for r in results if r["suite"] == f"elrobot_{suite_name}"]
        if not sub:
            continue
        passed = sum(1 for r in sub if r["success"])
        avg_sc = float(np.mean([r["score"] for r in sub]))
        cost = sum(r["cost_usd"] for r in sub)
        lat = float(np.mean([r["avg_latency_s"] for r in sub]))
        print(
            f"  {suite_name.upper():6s}: {passed}/{len(sub)} passed | avg_score={avg_sc:.2f} "
            f"| avg_lat={lat:.2f}s | cost=${cost:.4f}",
            flush=True,
        )
    tot_ok = sum(1 for r in results if r["success"])
    tot_cost = sum(r["cost_usd"] for r in results)
    print(f"  TOTAL : {tot_ok}/{len(results)} passed | total_cost=${tot_cost:.4f} | grid={sheet_path}", flush=True)


if __name__ == "__main__":
    main()
