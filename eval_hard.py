"""Hard multi-step manipulation benchmark: Inkling-2-Mini vs Claude Sonnet 5.5.

Tasks (all using ONLY front + wrist cameras and pure FK, zero ground-truth leakage):
  1. stack_red_on_blue  — Stack the RED cube cleanly on top of the BLUE cube (z >= 0.052m).
  2. arrange_two_cubes  — Swap-place: RED cube -> BLUE pad AND BLUE cube -> RED pad (jittered).
  3. stack_tower_3      — Build a 3-cube tower: BLUE (bottom) <- RED (middle) <- PURPLE (top).

Usage:
  uv run python eval_hard.py --backend openai --base-url http://127.0.0.1:8081/v1 --model inkling --label inkling_3090
  uv run python eval_hard.py --backend anthropic --model claude-sonnet-5-5 --label claude_sonnet_55
"""

from __future__ import annotations

import argparse
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from collect_dataset import apply_arrange_jitter
from collect_multi import UNIFIED_SYSTEM_PROMPT as HARD_SYSTEM_PROMPT
from eval_agent import call_vlm, parse_json_response
from sim_tools import RobotToolEnv


@dataclass(frozen=True)
class HardTask:
    name: str
    seed: int
    jitter: bool
    max_steps: int
    instruction: str


HARD_TASKS: dict[str, HardTask] = {
    "stack_red_on_blue": HardTask(
        name="stack_red_on_blue",
        seed=501,
        jitter=True,
        max_steps=20,
        instruction=(
            "Pick up the RED cube and stack it stably directly on top of the BLUE cube "
            "(do not knock over the blue cube). Open the gripper, lift the arm clear (z >= 0.20), and call done."
        ),
    ),
    "arrange_two_cubes": HardTask(
        name="arrange_two_cubes",
        seed=503,
        jitter=True,
        max_steps=28,
        instruction=(
            "Complete TWO placements in sequence: "
            "(1) Pick up the RED cube and place it onto the BLUE target pad, AND "
            "(2) Pick up the BLUE cube and place it onto the RED target pad. "
            "Open the gripper, lift clear, and call done only when BOTH cubes are placed."
        ),
    ),
    "stack_tower_3": HardTask(
        name="stack_tower_3",
        seed=502,
        jitter=False,
        max_steps=32,
        instruction=(
            "Build a 3-cube vertical tower on top of the BLUE cube: "
            "(1) Stack the RED cube on top of the BLUE cube, then "
            "(2) Stack the PURPLE cube on top of the RED cube (BLUE bottom, RED middle, PURPLE top). "
            "Open the gripper, lift clear (z >= 0.24), and call done."
        ),
    ),
}


def _img_to_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def grade_hard_task(task: HardTask, env: RobotToolEnv, done_called: bool) -> dict[str, Any]:
    b1 = env.data.sensor("block1_pos").data.copy()  # RED
    b2 = env.data.sensor("block2_pos").data.copy()  # BLUE
    b5 = env.data.sensor("block5_pos").data.copy()  # PURPLE
    t1 = env.data.sensor("target1_pos").data.copy()  # RED pad
    t2 = env.data.sensor("target2_pos").data.copy()  # BLUE pad
    ee = env.data.sensor("2f85/pinch_pos").data.copy()
    gripper_closed = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)
    released = bool(gripper_closed < 0.5 and float(ee[2]) >= 0.14)

    if task.name == "stack_red_on_blue":
        xy_rb = float(np.linalg.norm(b1[:2] - b2[:2]))
        red_on_blue = bool(xy_rb < 0.032 and b1[2] >= 0.052 and b2[2] < 0.030)
        success = bool(red_on_blue and released)
        score = 0.0
        if xy_rb < 0.08:
            score += 0.25
        if xy_rb < 0.04:
            score += 0.25
        if red_on_blue:
            score += 0.25
        if success:
            score += 0.25
        return {
            "success": success,
            "score": round(score, 2),
            "details": {
                "red_xyz": [round(float(v), 3) for v in b1],
                "blue_xyz": [round(float(v), 3) for v in b2],
                "xy_red_to_blue_cm": round(xy_rb * 100, 2),
                "released": released,
            },
        }

    if task.name == "arrange_two_cubes":
        d_red = float(np.linalg.norm(b1[:2] - t2[:2]))
        d_blue = float(np.linalg.norm(b2[:2] - t1[:2]))
        red_ok = bool(d_red < 0.055 and b1[2] < 0.045)
        blue_ok = bool(d_blue < 0.055 and b2[2] < 0.045)
        success = bool(red_ok and blue_ok and released)
        score = 0.0
        if d_red < 0.12:
            score += 0.25
        if red_ok:
            score += 0.25
        if d_blue < 0.12:
            score += 0.25
        if blue_ok and released:
            score += 0.25
        return {
            "success": success,
            "score": round(score, 2),
            "details": {
                "red_to_blue_pad_cm": round(d_red * 100, 2),
                "blue_to_red_pad_cm": round(d_blue * 100, 2),
                "red_ok": red_ok,
                "blue_ok": blue_ok,
                "released": released,
            },
        }

    if task.name == "stack_tower_3":
        xy_rb = float(np.linalg.norm(b1[:2] - b2[:2]))
        xy_pr = float(np.linalg.norm(b5[:2] - b1[:2]))
        lvl2 = bool(xy_rb < 0.035 and b1[2] >= 0.052 and b2[2] < 0.030)
        lvl3 = bool(lvl2 and xy_pr < 0.035 and b5[2] >= 0.090)
        success = bool(lvl3 and released)
        score = 0.0
        if xy_rb < 0.06:
            score += 0.25
        if lvl2:
            score += 0.25
        if lvl2 and xy_pr < 0.06:
            score += 0.25
        if success:
            score += 0.25
        return {
            "success": success,
            "score": round(score, 2),
            "details": {
                "blue_xyz": [round(float(v), 3) for v in b2],
                "red_xyz": [round(float(v), 3) for v in b1],
                "purple_xyz": [round(float(v), 3) for v in b5],
                "xy_rb_cm": round(xy_rb * 100, 2),
                "xy_pr_cm": round(xy_pr * 100, 2),
                "lvl2": lvl2,
                "lvl3": lvl3,
                "released": released,
            },
        }

    raise ValueError(task.name)


def run_hard_episode(
    task: HardTask,
    backend: str,
    model: str,
    base_url: str | None,
    label: str,
    out_dir: Path,
) -> dict[str, Any]:
    import eval_agent

    # Temporarily extend system prompt with stacking height notes
    orig_sys = eval_agent.SYSTEM_PROMPT
    eval_agent.SYSTEM_PROMPT = HARD_SYSTEM_PROMPT
    try:
        np.random.seed(task.seed)
        env = RobotToolEnv(scene="arrange", width=480, height=480, seed=task.seed)
        if task.jitter:
            apply_arrange_jitter(env, task.seed)

        ep_dir = out_dir / f"{label}__{task.name}"
        ep_dir.mkdir(parents=True, exist_ok=True)

        _, cur_img = env.look_at_scene()
        cur_view_name = "front"
        env.save_image(cur_img, ep_dir / "step_00_front.png")

        memory: dict[str, Any] = {}
        step_history: list[dict[str, Any]] = []
        latencies: list[float] = []
        valid_steps = 0
        done_called = False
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

        for step in range(1, task.max_steps + 1):
            fk = env.get_fk_state()
            env.history.pop()
            env._step_counter -= 1

            cam_fk = fk["front_camera_fk"] if cur_view_name == "front" else fk["wrist_camera_fk"]
            user_context = {
                "task": task.instruction,
                "step": f"{step}/{task.max_steps}",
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
            img_bytes = _img_to_jpeg_bytes(cur_img, quality=90)

            try:
                content, _thinking, dt = call_vlm(
                    backend=backend,
                    model=model,
                    user_text=user_text,
                    img_bytes=img_bytes,
                    media_type="image/jpeg",
                    think=False,
                    num_predict=1536,
                    base_url=base_url,
                )
            except Exception as e:
                print(f"    step {step:02d}: ERROR {e}", flush=True)
                step_history.append({"step": step, "error": str(e)})
                break

            latencies.append(dt)
            parsed = parse_json_response(content)
            if not parsed or parsed.get("tool") not in valid_tools:
                step_history.append({"step": step, "error": "invalid_json", "preview": content[:120]})
                print(f"    step {step:02d} ({dt:.1f}s): INVALID JSON -> {content[:80]!r}", flush=True)
                continue

            valid_steps += 1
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
                    summary_out = {
                        "reached_xyz": res["reached_xyz"],
                        "error_m": res["error_m"],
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
                    summary_out = {"done": True, "summary": str(args.get("summary", ""))}
                else:
                    summary_out = {"error": f"unknown tool {tool}"}
            except Exception as e:
                summary_out = {"error": str(e)}

            step_history.append({"step": step, "tool": tool, "args": args, "result": summary_out})
            print(f"    step {step:02d} ({dt:.1f}s): {tool}({args})", flush=True)
            if done_called:
                break

        _, final_front = env.look_at_scene()
        env.save_image(final_front, ep_dir / "final_front.png")
        grade = grade_hard_task(task, env, done_called)
        env.close()

        res_obj = {
            "label": label,
            "model": model,
            "backend": backend,
            "task": task.name,
            "success": grade["success"],
            "score": grade["score"],
            "steps": len(latencies),
            "json_valid_pct": round(100.0 * valid_steps / max(1, len(latencies)), 1),
            "avg_latency_s": round(float(np.mean(latencies)) if latencies else 0.0, 2),
            "done_called": done_called,
            "details": grade["details"],
            "history": step_history,
        }
        (ep_dir / "result.json").write_text(json.dumps(res_obj, indent=2, ensure_ascii=False))
        try:
            from telemetry_ch import log_episode_live

            log_episode_live(res_obj, suite="eval_hard", source_file=str(ep_dir / "result.json"))
        except Exception:
            pass
        return res_obj
    finally:
        eval_agent.SYSTEM_PROMPT = orig_sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "anthropic", "openai", "gemini"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tasks", nargs="+", default=list(HARD_TASKS.keys()), choices=list(HARD_TASKS.keys()))
    parser.add_argument("--out", type=Path, default=Path("eval_results_hard"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"\n================ HARD BENCHMARK: {args.label} ({args.model}) ================", flush=True)
    for tname in args.tasks:
        task = HARD_TASKS[tname]
        print(f"\n--- Task: {task.name} (max_steps={task.max_steps}) ---", flush=True)
        r = run_hard_episode(task, args.backend, args.model, args.base_url, args.label, args.out)
        results.append(r)
        print(
            f"  => RESULT: success={r['success']} score={r['score']:.2f} "
            f"steps={r['steps']} avg_lat={r['avg_latency_s']}s details={r['details']}",
            flush=True,
        )

    print("\n================ HARD SUMMARY ================")
    for r in results:
        print(
            f"{r['label']:20s} {r['task']:20s} succ={str(r['success']):5s} "
            f"score={r['score']:.2f} steps={r['steps']:2d} lat={r['avg_latency_s']:4.1f}s {r['details']}"
        )


if __name__ == "__main__":
    main()
