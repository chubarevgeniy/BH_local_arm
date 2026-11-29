"""Parallel, budget-capped training data collector for NormaCore ElRobot (7+1 DOF) v4.

Collects verified successful trajectories on randomly rotated 3.0 cm cubes using
the exact `ELROBOT_SYSTEM_PROMPT` and tool interface (including `rotate_gripper`)
from `elrobot_sim/eval_elrobot.py`.

Strictly excludes:
  - Held-out evaluation seeds {101, 102, 103, 501, 502, 503, 801, 802, 803}
  - All OOD tasks (unblock_and_pick, stack_on_green_pad, swap_in_place)
  - Gemini backend (benchmark/eval only; never used to train student models)

Usage:
  uv run python -u -m elrobot_sim.collect_elrobot_dataset \
    --model claude-haiku-5-5 --budget-usd 13.0 --workers 4 \
    --out elrobot_sim/dataset_v4/haiku_elrobot_v4.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import collect_multi
from eval_agent import parse_json_response

from .eval_elrobot import (
    EL_TASKS,
    ELROBOT_SYSTEM_PROMPT,
    ElTaskSpec,
    _img_to_jpeg_bytes,
    grade_elrobot_task,
    setup_elrobot_task,
)
from .sim_tools import CUBE_HALF_M

HELD_OUT_SEEDS = frozenset({101, 102, 103, 501, 502, 503, 801, 802, 803})
OOD_TASK_NAMES = frozenset({"unblock_and_pick", "stack_on_green_pad", "swap_in_place"})
VALID_TOOLS = frozenset(
    {
        "look_at_scene",
        "look_overhead",
        "look_wrist",
        "get_fk_state",
        "project_image_point",
        "move_to",
        "rotate_gripper",
        "set_gripper",
        "done",
    }
)

DEFAULT_TARGETS: dict[str, int] = {
    "pick_cube": 16,
    "red_to_red": 18,
    "blue_to_purple": 18,
    "stack_red_on_blue": 26,
    "arrange_two_cubes": 24,
    "stack_tower_3": 24,
}


def _task_template(name: str) -> ElTaskSpec:
    for t in EL_TASKS:
        if t.name == name:
            return t
    raise ValueError(f"Unknown ElRobot task: {name!r}")


def collect_one_episode(
    task_name: str,
    seed: int,
    backend: str,
    model: str,
    base_url: str | None = None,
) -> dict[str, Any]:
    if seed in HELD_OUT_SEEDS:
        raise ValueError(f"Refusing to collect held-out eval seed {seed}")
    if task_name in OOD_TASK_NAMES:
        raise ValueError(f"Refusing to collect OOD task {task_name!r} for training")

    tmpl = _task_template(task_name)
    task = ElTaskSpec(
        suite=tmpl.suite,
        name=tmpl.name,
        scene=tmpl.scene,
        seed=seed,
        max_steps=tmpl.max_steps,
        instruction=tmpl.instruction,
    )

    collect_multi.UNIFIED_SYSTEM_PROMPT = ELROBOT_SYSTEM_PROMPT
    env, init_state = setup_elrobot_task(task, use_real_calibration=True)
    meta, img = env.look_at_scene()
    memory: dict[str, Any] = {"note": "starting task"}
    recent: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_usd = 0.0
    used_rotate = False
    t_ep = time.time()

    try:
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
            user_text = json.dumps(user_payload, ensure_ascii=False)
            jpeg_bytes = _img_to_jpeg_bytes(img)
            try:
                raw_text, dt, _usage, usd = collect_multi.call_model_with_usage(
                    backend=backend,
                    model=model,
                    user_text=user_text,
                    jpeg_bytes=jpeg_bytes,
                    base_url=base_url,
                )
            except Exception as exc:
                recent.append({"step": step, "error": str(exc)[:120]})
                break

            latencies.append(dt)
            total_usd += float(usd)

            action = parse_json_response(raw_text)
            if not action or action.get("tool") not in VALID_TOOLS:
                recent.append({"step": step, "error": "invalid_json"})
                continue

            tool = str(action["tool"])
            args = action.get("args") if isinstance(action.get("args"), dict) else {}
            mem_out = action.get("memory") if isinstance(action.get("memory"), dict) else {}
            clean_assistant = json.dumps(
                {"memory": mem_out, "tool": tool, "args": args},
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

            if mem_out:
                memory = mem_out

            if tool == "done":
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
                    used_rotate = True
                    meta, img = env.rotate_gripper(yaw_deg=float(args.get("yaw_deg", 0.0)))
                    res = {
                        "requested_yaw_deg": meta["requested_yaw_deg"],
                        "actual_yaw_deg": meta["actual_yaw_deg"],
                    }
                elif tool == "set_gripper":
                    state = "close" if str(args.get("state", "open")).lower() == "close" else "open"
                    meta, img = env.set_gripper(state)
                    res = {"gripper_state": state, "gripper_closed_ratio": meta["gripper_closed_ratio"]}
                else:
                    res = {"error": f"Unknown tool: {tool}"}
            except Exception as exc:
                res = {"error": f"Tool execution failed: {exc}"}

            recent.append({"step": step, "tool": tool, "args": args, "result": res})

        ok, score, details = grade_elrobot_task(task, env, init_state)
    finally:
        env.close()

    return {
        "robot": "normacore_elrobot_7dof",
        "task_type": task_name,
        "suite": task.suite,
        "seed": seed,
        "backend": backend,
        "model": model,
        "success": ok,
        "score": round(score, 3),
        "steps": len(rows),
        "used_rotate_gripper": used_rotate,
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
        "wall_s": round(time.time() - t_ep, 1),
        "cost_usd": round(total_usd, 4),
        "details": details,
        "rows": rows if ok else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect verified ElRobot v4 training episodes")
    parser.add_argument("--backend", choices=["anthropic"], default="anthropic")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--budget-usd", type=float, default=12.5, help="Hard USD budget cap")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=2000)
    parser.add_argument(
        "--targets",
        default=",".join(f"{k}={v}" for k, v in DEFAULT_TARGETS.items()),
        help="Comma-separated task=target_successes pairs",
    )
    parser.add_argument("--out", type=Path, default=Path("elrobot_sim/dataset_v4/claude_elrobot_v4.jsonl"))
    args = parser.parse_args()

    targets: dict[str, int] = {}
    for pair in args.targets.split(","):
        pair = pair.strip()
        if not pair:
            continue
        k, v = pair.split("=", 1)
        targets[k.strip()] = int(v.strip())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_seeds: set[int] = set()
    ok_counts: Counter[str] = Counter()
    spent_usd = 0.0
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            done_seeds.add(int(ep["seed"]))
            spent_usd += float(ep.get("cost_usd", 0.0))
            if ep.get("success"):
                ok_counts[str(ep["task_type"])] += 1

    print(
        f"=== ElRobot v4 Collector | model={args.model} | budget=${args.budget_usd:.2f} "
        f"(already spent=${spent_usd:.2f}) | existing_ok={dict(ok_counts)} ===",
        flush=True,
    )

    lock = threading.Lock()
    next_seed = args.seed_start
    stop_flag = threading.Event()
    in_flight_counts: Counter[str] = Counter()

    def pick_next_job() -> tuple[str, int] | None:
        nonlocal next_seed
        with lock:
            if stop_flag.is_set() or spent_usd >= args.budget_usd:
                return None
            # Round-robin pick the task furthest behind its target fraction
            best_task: str | None = None
            best_ratio = 2.0
            for tname, tgt in targets.items():
                if tgt <= 0:
                    continue
                cur = ok_counts[tname]
                if cur >= tgt:
                    continue
                # Don't over-schedule more than needed + 2 retries
                if cur + in_flight_counts[tname] >= tgt + 2:
                    continue
                ratio = (cur + 0.5 * in_flight_counts[tname]) / tgt
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_task = tname
            if best_task is None:
                return None
            while next_seed in done_seeds or next_seed in HELD_OUT_SEEDS:
                next_seed += 1
            s = next_seed
            next_seed += 1
            done_seeds.add(s)
            in_flight_counts[best_task] += 1
            return best_task, s

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures: dict[Any, tuple[str, int]] = {}
        for _ in range(args.workers):
            job = pick_next_job()
            if job is not None:
                fut = pool.submit(collect_one_episode, job[0], job[1], args.backend, args.model)
                futures[fut] = job

        while futures:
            done_futs = []
            for fut in as_completed(list(futures.keys())):
                done_futs.append(fut)
                break
            for fut in done_futs:
                tname, seed = futures.pop(fut)
                try:
                    ep = fut.result()
                except Exception as exc:
                    print(f"  [ERR] {tname} seed={seed}: {exc}", flush=True)
                    with lock:
                        in_flight_counts[tname] -= 1
                    continue

                with lock:
                    in_flight_counts[tname] -= 1
                    spent_usd += float(ep["cost_usd"])
                    if ep["success"]:
                        ok_counts[tname] += 1
                    with args.out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                    tot_ok = sum(ok_counts.values())
                    tot_tgt = sum(targets.values())
                    rot_tag = " [YAW]" if ep["used_rotate_gripper"] else ""
                    print(
                        f"  [{'PASS' if ep['success'] else 'FAIL'}] {tname:18s} seed={seed} "
                        f"steps={ep['steps']:2d} cost=${ep['cost_usd']:.3f} (cum=${spent_usd:.2f}/${args.budget_usd:.2f}) "
                        f"ok={ok_counts[tname]}/{targets[tname]} total={tot_ok}/{tot_tgt}{rot_tag}",
                        flush=True,
                    )
                    if spent_usd >= args.budget_usd:
                        stop_flag.set()

                if not stop_flag.is_set():
                    nxt = pick_next_job()
                    if nxt is not None:
                        nf = pool.submit(collect_one_episode, nxt[0], nxt[1], args.backend, args.model)
                        futures[nf] = nxt

    print(
        f"\n=== COLLECTION COMPLETE | spent=${spent_usd:.2f} | ok_counts={dict(ok_counts)} | out={args.out} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
