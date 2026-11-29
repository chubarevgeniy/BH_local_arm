"""Out-Of-Distribution (OOD) Compositional Generalization Benchmark for MuJoCo VLA agents.

Contains 4 hard tasks NEVER seen in v2 training (`distil_data_v2_no_stack3`):
  1. stack_tower_3       — 3-cube vertical tower (excluded from v2 train)
  2. unblock_and_pick    — PURPLE cube starts ON TOP of RED cube; remove PURPLE first, then place RED on RED pad
  3. stack_on_green_pad  — New composition + unseen target color: place BLUE on DARK GREEN pad, then stack RED on BLUE
  4. swap_in_place       — 3-step swap of RED and BLUE cubes' exact original positions using a temporary buffer spot

Usage:
  uv run python eval_ood.py --preview-only
  uv run python eval_ood.py --backend anthropic --model claude-sonnet-5-5 --label claude_sonnet_55
  uv run python eval_ood.py --backend openai --base-url http://127.0.0.1:8000/v1 --model model --label qwen35_4b_v2
"""

from __future__ import annotations

import argparse
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from collect_multi import UNIFIED_SYSTEM_PROMPT, call_model_with_usage
from eval_agent import parse_json_response
from sim_tools import RobotToolEnv


@dataclass(frozen=True)
class OODTask:
    name: str
    seed: int
    max_steps: int
    instruction: str


OOD_TASKS: dict[str, OODTask] = {
    "stack_tower_3": OODTask(
        name="stack_tower_3",
        seed=502,
        max_steps=32,
        instruction=(
            "Build a 3-cube vertical tower on top of the BLUE cube: "
            "(1) Stack the RED cube on top of the BLUE cube, then "
            "(2) Stack the PURPLE cube on top of the RED cube (BLUE bottom, RED middle, PURPLE top). "
            "Open the gripper, lift clear (z >= 0.24), and call done."
        ),
    ),
    "unblock_and_pick": OODTask(
        name="unblock_and_pick",
        seed=801,
        max_steps=30,
        instruction=(
            "The RED cube is blocked because the PURPLE cube is resting directly on top of it (at z ≈ 0.06 m). "
            "First pick up the PURPLE cube from the top (descend to z = 0.065 to grasp the top cube!) and place it "
            "aside on the PURPLE target pad (or clear area on the table). Then pick up the RED cube underneath it "
            "(at z = 0.025) and place it onto the RED target pad. Open the gripper, lift clear (z >= 0.20), and call done."
        ),
    ),
    "stack_on_green_pad": OODTask(
        name="stack_on_green_pad",
        seed=802,
        max_steps=30,
        instruction=(
            "Build a 2-cube tower directly ON TOP of the DARK GREEN target pad (the middle pad): "
            "(1) Pick up the BLUE cube and place it onto the DARK GREEN target pad, then "
            "(2) Pick up the RED cube and stack it stably directly on top of the BLUE cube (release at z = 0.068). "
            "Open the gripper, lift clear (z >= 0.22), and call done."
        ),
    ),
    "swap_in_place": OODTask(
        name="swap_in_place",
        seed=803,
        max_steps=36,
        instruction=(
            "Swap the exact starting positions of the RED cube and the BLUE cube on the table using a temporary spot: "
            "(1) Pick up the RED cube and place it on an empty temporary spot (for example onto the middle DARK GREEN pad), "
            "(2) Pick up the BLUE cube and place it at the RED cube's original position, "
            "(3) Pick up the RED cube from the temporary spot and place it at the BLUE cube's original position. "
            "Open the gripper, lift clear (z >= 0.20), and call done."
        ),
    ),
}


def setup_ood_env(task: OODTask) -> tuple[RobotToolEnv, dict[str, Any]]:
    np.random.seed(task.seed)
    env = RobotToolEnv(scene="arrange", width=480, height=480, seed=task.seed)

    if task.name == "unblock_and_pick":
        # Place PURPLE (block5) directly on top of RED (block1) and let physics settle
        red_pos = env.data.joint("block1").qpos[:3].copy()
        env.data.joint("block5").qpos[:3] = [red_pos[0], red_pos[1], 0.061]
        env.data.joint("block5").qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        for _ in range(40):
            mujoco.mj_step(env.model, env.data)

    init_state = {
        "red_init": env.data.sensor("block1_pos").data.copy(),
        "blue_init": env.data.sensor("block2_pos").data.copy(),
        "purple_init": env.data.sensor("block5_pos").data.copy(),
    }
    return env, init_state


def grade_ood(task: OODTask, env: RobotToolEnv, init_state: dict[str, Any], done_called: bool) -> tuple[bool, float, dict[str, Any]]:
    b_red = env.data.sensor("block1_pos").data.copy()
    b_blue = env.data.sensor("block2_pos").data.copy()
    b_purple = env.data.sensor("block5_pos").data.copy()
    t_red = env.data.sensor("target1_pos").data.copy()
    t_dgreen = env.data.sensor("target3_pos").data.copy()
    ee = env.data.sensor("2f85/pinch_pos").data.copy()
    g_closed = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)
    released = bool(g_closed < 0.5 and float(ee[2]) >= 0.14)

    if task.name == "stack_tower_3":
        xy_rb = float(np.linalg.norm(b_red[:2] - b_blue[:2]))
        xy_pr = float(np.linalg.norm(b_purple[:2] - b_red[:2]))
        lvl2 = bool(xy_rb < 0.035 and float(b_red[2]) >= 0.052 and float(b_blue[2]) < 0.030)
        lvl3 = bool(lvl2 and xy_pr < 0.035 and float(b_purple[2]) >= 0.090)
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
        d_red_pad = float(np.linalg.norm(b_red[:2] - t_red[:2]))
        d_purple_off = float(np.linalg.norm(b_purple[:2] - init_state["red_init"][:2]))
        unblocked = bool(d_purple_off > 0.08 and float(b_purple[2]) < 0.04)
        red_placed = bool(d_red_pad < 0.055 and float(b_red[2]) < 0.045)
        ok = bool(unblocked and red_placed and released)
        score = (0.5 if unblocked else 0.0) + (0.5 if (red_placed and released) else 0.0)
        return ok, score, {
            "unblocked": unblocked,
            "purple_moved_cm": round(d_purple_off * 100, 2),
            "red_to_red_pad_cm": round(d_red_pad * 100, 2),
            "red_placed": red_placed,
            "released": released,
        }

    if task.name == "stack_on_green_pad":
        d_blue_pad = float(np.linalg.norm(b_blue[:2] - t_dgreen[:2]))
        xy_rb = float(np.linalg.norm(b_red[:2] - b_blue[:2]))
        blue_on_pad = bool(d_blue_pad < 0.055 and float(b_blue[2]) < 0.035)
        red_on_blue = bool(blue_on_pad and xy_rb < 0.035 and float(b_red[2]) >= 0.052)
        ok = bool(red_on_blue and released)
        score = (0.5 if blue_on_pad else 0.0) + (0.5 if ok else 0.0)
        return ok, score, {
            "blue_to_green_pad_cm": round(d_blue_pad * 100, 2),
            "xy_red_to_blue_cm": round(xy_rb * 100, 2),
            "blue_on_pad": blue_on_pad,
            "red_on_blue": red_on_blue,
            "released": released,
        }

    if task.name == "swap_in_place":
        d_red_to_old_blue = float(np.linalg.norm(b_red[:2] - init_state["blue_init"][:2]))
        d_blue_to_old_red = float(np.linalg.norm(b_blue[:2] - init_state["red_init"][:2]))
        blue_ok = bool(d_blue_to_old_red < 0.06 and float(b_blue[2]) < 0.04)
        red_ok = bool(d_red_to_old_blue < 0.06 and float(b_red[2]) < 0.04)
        ok = bool(blue_ok and red_ok and released)
        score = (0.5 if blue_ok else 0.0) + (0.5 if (red_ok and released) else 0.0)
        return ok, score, {
            "blue_to_old_red_cm": round(d_blue_to_old_red * 100, 2),
            "red_to_old_blue_cm": round(d_red_to_old_blue * 100, 2),
            "blue_ok": blue_ok,
            "red_ok": red_ok,
            "released": released,
        }

    raise ValueError(task.name)


def _img_to_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _safe_path_component(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid path component: {name!r}")
    return cleaned


def run_ood_episode(
    task: OODTask,
    backend: str,
    model: str,
    base_url: str | None,
    label: str,
    out_dir: Path,
    narrator: Any | None = None,
) -> dict[str, Any]:
    env, init_state = setup_ood_env(task)
    base_out = out_dir.resolve()
    safe_label = _safe_path_component(label)
    safe_task = _safe_path_component(task.name)
    ep_dir = (base_out / f"{safe_label}__{safe_task}").resolve()
    if not ep_dir.is_relative_to(base_out):
        raise ValueError(f"Refusing path outside output directory: {ep_dir}")
    ep_dir.mkdir(parents=True, exist_ok=True)
    if narrator is not None:
        narrator.announce_start(task.name.replace("_", " "))

    _, cur_img = env.look_at_scene()
    cur_view_name = "front"
    env.save_image(cur_img, ep_dir / "step_00_front.png")

    memory: dict[str, Any] = {}
    step_history: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_usd = 0.0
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
        jpeg_bytes = _img_to_jpeg(cur_img, quality=90)

        try:
            content, dt, _usage, usd = call_model_with_usage(
                backend=backend,
                model=model,
                user_text=user_text,
                jpeg_bytes=jpeg_bytes,
                base_url=base_url,
                num_predict=1536,
            )
            total_usd += usd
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
                summary_out = {"ee_pos_xyz": res["ee_pos_xyz"]}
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
        print(f"    step {step:02d} ({dt:.1f}s): {tool}({args})", flush=True)
        if narrator is not None:
            narrator.on_step(tool, args)
        if done_called:
            break

    _, final_front = env.look_at_scene()
    env.save_image(final_front, ep_dir / "final_front.png")
    ok, score, details = grade_ood(task, env, init_state, done_called)
    if narrator is not None:
        narrator.announce_finish(success=ok)
    env.close()

    res_obj = {
        "label": label,
        "model": model,
        "backend": backend,
        "task": task.name,
        "success": ok,
        "score": round(score, 2),
        "steps": len(latencies),
        "json_valid_pct": round(100.0 * valid_steps / max(1, len(latencies)), 1),
        "avg_latency_s": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "cost_usd": round(total_usd, 4),
        "done_called": done_called,
        "details": details,
        "history": step_history,
    }
    (ep_dir / "result.json").write_text(json.dumps(res_obj, indent=2, ensure_ascii=False))
    try:
        from telemetry_ch import log_episode_live

        log_episode_live(res_obj, suite="eval_ood", source_file=str(ep_dir / "result.json"))
    except Exception:
        pass
    return res_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="Render initial scene PNGs of all OOD tasks and exit")
    parser.add_argument("--backend", choices=["ollama", "anthropic", "openai", "gemini"], default="openai")
    parser.add_argument("--model", default="model")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--label", default="model")
    parser.add_argument("--tasks", nargs="+", default=list(OOD_TASKS.keys()), choices=list(OOD_TASKS.keys()))
    parser.add_argument("--out", type=Path, default=Path("eval_results_ood"))
    parser.add_argument("--voice", action="store_true", help="Enable offline Gradium Phonon 31M voice narration")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    resolved_out = args.out.resolve()
    if not resolved_out.is_relative_to(cwd):
        raise ValueError(f"Refusing output directory outside workspace: {args.out}")
    args.out = resolved_out
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview_only:
        for tname in args.tasks:
            t = OOD_TASKS[tname]
            env, st = setup_ood_env(t)
            _, img = env.look_at_scene()
            safe_t = _safe_path_component(tname)
            p = env.save_image(img, args.out / f"preview_{safe_t}.png")
            print(
                f"{tname:20s}: red={np.round(st['red_init'],3).tolist()} "
                f"blue={np.round(st['blue_init'],3).tolist()} "
                f"purple={np.round(st['purple_init'],3).tolist()} -> {p}"
            )
            env.close()
        return

    narrator = None
    if args.voice:
        from voice_gradium import GradiumRobotNarrator

        narrator = GradiumRobotNarrator(play_audio=True, blocking=False)

    print(f"\n================ OOD BENCHMARK: {args.label} ({args.model}) ================", flush=True)
    results = []
    for tname in args.tasks:
        t = OOD_TASKS[tname]
        print(f"\n--- OOD Task: {t.name} (max_steps={t.max_steps}) ---", flush=True)
        r = run_ood_episode(t, args.backend, args.model, args.base_url, args.label, args.out, narrator=narrator)
        results.append(r)
        print(
            f"  => RESULT: success={r['success']} score={r['score']:.2f} "
            f"steps={r['steps']} cost=${r['cost_usd']:.3f} details={r['details']}",
            flush=True,
        )

    print("\n================ OOD SUMMARY ================")
    for r in results:
        print(
            f"{r['label']:20s} {r['task']:20s} succ={str(r['success']):5s} "
            f"score={r['score']:.2f} steps={r['steps']:2d} lat={r['avg_latency_s']:4.1f}s {r['details']}"
        )


if __name__ == "__main__":
    main()
