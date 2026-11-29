"""Collect simulator-verified visual agent trajectories from local Inkling teacher.

Produces a ready-to-upload Distil Labs visual QA dataset in ./distil_data/:
  - config.yaml
  - job_description.json
  - train.jsonl  (episodes from seeds 1000+)
  - test.jsonl   (episodes from seeds 2000+)

And raw resumable episode logs in ./dataset_raw/episodes.jsonl.

Usage:
  uv run python collect_dataset.py --train-episodes 45 --test-episodes 10 --think low
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from eval_agent import SYSTEM_PROMPT, call_vlm, parse_json_response, validate_model_id
from sim_tools import RobotToolEnv

COLOR_MAP = {
    1: "RED",
    2: "BLUE",
    3: "DARK GREEN",
    4: "BRIGHT GREEN",
    5: "PURPLE",
}

JUDGE_INSTRUCTIONS = (
    "You are evaluating a single step of a robotic manipulation agent controlling a Franka Panda arm. "
    "The user message provides the task, current step, FK camera/robot state, memory, recent history, "
    "and an attached camera image. The assistant must output a single valid JSON object with keys "
    "'memory', 'tool', and 'args' (no markdown fences). "
    "Score the prediction against the image, FK state, and reference answer on a 0 to 1 scale inside <score>...</score>: "
    "1.0 if valid JSON choosing the right tool and sensible coordinates/arguments (within ~2.5 cm for move_to or ~0.04 for u,v) "
    "to make progress on the task; "
    "0.5 if valid JSON with a reasonable alternative inspection/approach tool or slightly imprecise coordinates; "
    "0.0 if invalid JSON, wrong tool/color, dangerous/out-of-bounds action, or premature done when task is unfinished."
)


def _img_to_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def sample_episode_spec(seed: int) -> dict[str, Any]:
    """Deterministically generate a diverse manipulation task from seed."""
    rng = random.Random(seed)
    # 25% pick_cube, 75% arrange (half jittered, half standard)
    if rng.random() < 0.25:
        return {
            "seed": seed,
            "scene": "pick",
            "jitter": False,
            "target_block": "block",
            "goal_target": None,
            "instruction": (
                "Find the purple cube on the table, grasp it with the gripper, and lift it "
                "at least 12 cm above the table (z >= 0.14). Once lifted and holding it, call done."
            ),
            "tag": "pick_cube",
        }

    # Use visually unambiguous colors (RED, BLUE, PURPLE); both green cubes stay on table as distractors
    unambiguous_ids = [1, 2, 5]
    src_id = rng.choice(unambiguous_ids)
    # 40% same-color, 60% cross-color
    if rng.random() < 0.40:
        dst_id = src_id
    else:
        dst_id = rng.choice([i for i in unambiguous_ids if i != src_id])

    src_color = COLOR_MAP[src_id]
    dst_color = COLOR_MAP[dst_id]
    jitter = rng.random() < 0.50

    return {
        "seed": seed,
        "scene": "arrange",
        "jitter": jitter,
        "target_block": f"block{src_id}",
        "goal_target": f"target{dst_id}",
        "instruction": (
            f"Pick up the {src_color} cube and place it onto the {dst_color} target pad on the table, "
            f"then open the gripper and lift the arm slightly. Once placed, call done."
        ),
        "tag": f"{src_color.lower().replace(' ', '_')}_to_{dst_color.lower().replace(' ', '_')}"
        + ("_jit" if jitter else ""),
    }


def apply_arrange_jitter(env: RobotToolEnv, seed: int) -> None:
    """Apply mild random XY jitter to blocks in arrange scene so student learns visual grounding."""
    rng = np.random.RandomState(seed + 7777)
    for i in range(1, env.env.no_blocks + 1):
        jnt = env.data.joint(f"block{i}")
        dx = float(rng.uniform(-0.03, 0.06))
        dy = float(rng.uniform(-0.025, 0.025))
        jnt.qpos[0] = float(np.clip(jnt.qpos[0] + dx, 0.25, 0.39))
        jnt.qpos[1] = float(np.clip(jnt.qpos[1] + dy, -0.34, 0.34))
    mujoco.mj_forward(env.model, env.data)


def collect_one_episode(
    spec: dict[str, Any],
    model: str,
    think: Any,
    max_steps: int,
    num_predict: int,
    backend: str = "ollama",
    base_url: str | None = None,
) -> dict[str, Any]:
    seed = int(spec["seed"])
    np.random.seed(seed)
    env = RobotToolEnv(scene=spec["scene"], width=480, height=480, seed=seed)

    if spec["scene"] == "arrange" and spec["jitter"]:
        apply_arrange_jitter(env, seed)

    _, cur_img = env.look_at_scene()
    cur_view_name = "front"

    target_block = spec["target_block"]
    goal_target = spec["goal_target"]
    init_blk = env.data.sensor(f"{target_block}_pos").data.copy()
    goal_pos = env.data.sensor(f"{goal_target}_pos").data.copy() if goal_target else None

    memory: dict[str, Any] = {}
    step_history: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    max_blk_z = float(init_blk[2])
    done_called = False
    t_ep0 = time.time()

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
            "recent_history": step_history[-10:],
        }
        user_text = json.dumps(user_context, ensure_ascii=False)
        jpeg_bytes = _img_to_jpeg_bytes(cur_img, quality=90)

        try:
            content, _thinking, dt = call_vlm(
                backend=backend,
                model=model,
                user_text=user_text,
                img_bytes=jpeg_bytes,
                media_type="image/jpeg",
                think=think,
                num_predict=num_predict,
                base_url=base_url,
            )
        except Exception as e:
            print(f"    [seed {seed}] step {step} {backend} error: {e}", flush=True)
            break

        parsed = parse_json_response(content)
        if not parsed or parsed.get("tool") not in valid_tools:
            # Don't include invalid step in training rows; let model retry once
            step_history.append({"step": step, "error": "invalid_json_or_tool"})
            continue

        # Normalize assistant JSON cleanly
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
                    {
                        "role": "user",
                        "content": user_text,
                        "images": [data_uri],
                    },
                    {
                        "role": "assistant",
                        "content": clean_assistant,
                    },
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
                    "wrist_table_bounds": res["wrist_camera_fk"].get("table_visible_bounds"),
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
                summary_out = {"done": True, "summary": str(args.get("summary", ""))}
            else:
                summary_out = {"error": f"unhandled tool {tool}"}
        except Exception as e:
            summary_out = {"error": f"tool_exec_error: {e}"}

        step_history.append({"step": step, "tool": tool, "args": args, "result": summary_out})

        blk_now = env.data.sensor(f"{target_block}_pos").data.copy()
        if blk_now[2] > max_blk_z:
            max_blk_z = float(blk_now[2])

        if done_called:
            break

    final_blk = env.data.sensor(f"{target_block}_pos").data.copy()
    gripper_closed_end = float(env.data.ctrl[env.env._gripper_ctrl_id] / 255.0)
    elapsed = time.time() - t_ep0

    if goal_pos is None:
        # Must actually hold & lift the cube and finish cleanly
        success = bool(final_blk[2] >= 0.12 and done_called)
        goal_dist_cm = None
    else:
        goal_dist = float(np.linalg.norm(final_blk[:2] - goal_pos[:2]))
        goal_dist_cm = round(goal_dist * 100.0, 2)
        success = bool(
            goal_dist < 0.055 and final_blk[2] < 0.045 and gripper_closed_end < 0.5 and done_called
        )

    env.close()
    return {
        "seed": seed,
        "tag": spec["tag"],
        "scene": spec["scene"],
        "jitter": spec["jitter"],
        "success": success,
        "done_called": done_called,
        "steps": len(rows),
        "elapsed_s": round(elapsed, 1),
        "max_blk_z_cm": round(max_blk_z * 100.0, 1),
        "goal_dist_cm": goal_dist_cm,
        "rows": rows if success else [],
    }


def write_distil_bundle(raw_path: Path, distil_dir: Path, student_model: str) -> tuple[int, int]:
    """Export all successful episodes into Distil Labs visual QA directory with zero train/test overlap."""
    distil_dir.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    seen_train_keys: set[tuple[str, str]] = set()
    seen_test_keys: set[tuple[str, str]] = set()

    if raw_path.exists():
        with raw_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                ep = json.loads(line)
                if not ep.get("success"):
                    continue
                split = ep["split"]
                for row in ep.get("rows", []):
                    key = (row["messages"][0]["content"], row["messages"][1]["content"])
                    if split == "train":
                        if key not in seen_train_keys:
                            seen_train_keys.add(key)
                            train_rows.append(row)
                    else:
                        if key not in seen_test_keys:
                            seen_test_keys.add(key)
                            test_rows.append(row)

    # Enforce strict zero text+answer overlap between train and test (visual-tasks.md § Identical rows)
    test_rows = [
        r for r in test_rows
        if (r["messages"][0]["content"], r["messages"][1]["content"]) not in seen_train_keys
    ]

    with (distil_dir / "train.jsonl").open("w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (distil_dir / "test.jsonl").open("w") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    safe_student = validate_model_id(student_model)
    config_yaml = f"""base:
  task: question-answering
  visual_task: true
  enable_thinking: false
  variable_system_prompt: false
  student_model_name: {safe_student}
  teacher_model_name: zai.glm-5.3-flash-low-thinking
  random_seed: 123

evaluation:
  llm_as_a_judge_model_name: zai.glm-5.3-flash-low-thinking

trace_processing:
  teacher_model_name: zai.glm-5.3-flash-low-thinking
  observation_format: openai_messages_with_images

synthgen:
  output_is_json: true
  teacher_temperature: 0.6

tuning:
  num_train_epochs: 4
  max_completion_length: 1024
  rlvr_dataset_size: 0.0
"""
    (distil_dir / "config.yaml").write_text(config_yaml)

    job_desc = {
        "task_description": SYSTEM_PROMPT,
        "llm_as_a_judge_instructions": JUDGE_INSTRUCTIONS,
    }
    (distil_dir / "job_description.json").write_text(
        json.dumps(job_desc, indent=2, ensure_ascii=False) + "\n"
    )
    return len(train_rows), len(test_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    parser.add_argument("--model", default="inkling-2-mini:26b-a5b-nvfp4")
    parser.add_argument("--think", default="low")
    parser.add_argument("--train-episodes", type=int, default=45)
    parser.add_argument("--test-episodes", type=int, default=10)
    parser.add_argument("--start-train-seed", type=int, default=1000)
    parser.add_argument("--start-test-seed", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--student", default="Qwen3.5-4B")
    parser.add_argument("--raw-path", type=Path, default=Path("dataset_raw/episodes.jsonl"))
    parser.add_argument("--distil-dir", type=Path, default=Path("distil_data"))
    args = parser.parse_args()

    if not (1 <= args.max_steps <= 100):
        raise ValueError(f"max_steps must be in [1, 100], got {args.max_steps}")
    if not (0 <= args.train_episodes <= 10000) or not (0 <= args.test_episodes <= 10000):
        raise ValueError("Episode counts must be in [0, 10000]")
    if not (64 <= args.num_predict <= 8192):
        raise ValueError(f"num_predict must be in [64, 8192], got {args.num_predict}")
    if not (0 <= args.start_train_seed <= 10_000_000) or not (0 <= args.start_test_seed <= 10_000_000):
        raise ValueError("Start seeds must be in [0, 10000000]")
    args.model = validate_model_id(args.model)
    args.student = validate_model_id(args.student)
    cwd = Path.cwd().resolve()
    raw_resolved = args.raw_path.resolve()
    distil_resolved = args.distil_dir.resolve()
    if not raw_resolved.is_relative_to(cwd) or not distil_resolved.is_relative_to(cwd):
        raise ValueError("raw_path and distil_dir must stay within the current workspace directory")
    args.raw_path = raw_resolved
    args.distil_dir = distil_resolved

    think_val: Any = args.think
    if args.think.lower() == "false":
        think_val = False
    elif args.think.lower() == "true":
        think_val = True

    args.raw_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume from existing raw episodes if present
    done_seeds: set[int] = set()
    train_ok = 0
    test_ok = 0
    if args.raw_path.exists():
        with args.raw_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                ep = json.loads(line)
                done_seeds.add(int(ep["seed"]))
                if ep.get("success"):
                    if ep["split"] == "train":
                        train_ok += 1
                    else:
                        test_ok += 1

    print(
        f"Resuming collection: already have train_ok={train_ok}/{args.train_episodes}, "
        f"test_ok={test_ok}/{args.test_episodes} (done_seeds={len(done_seeds)})",
        flush=True,
    )

    def run_split(split_name: str, target_ok: int, start_seed: int, current_ok: int) -> int:
        seed = start_seed
        attempts = 0
        while current_ok < target_ok:
            while seed in done_seeds or seed in (101, 102, 103):
                seed += 1
            spec = sample_episode_spec(seed)
            attempts += 1
            ep = collect_one_episode(
                spec=spec,
                model=args.model,
                think=think_val,
                max_steps=args.max_steps,
                num_predict=args.num_predict,
                backend=args.backend,
                base_url=args.base_url,
            )
            ep["split"] = split_name
            done_seeds.add(seed)
            with args.raw_path.open("a") as f:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")

            if ep["success"]:
                current_ok += 1
            n_tr, n_te = write_distil_bundle(args.raw_path, args.distil_dir, args.student)
            print(
                f"[{split_name:5s}] seed={seed} tag={ep['tag']:28s} "
                f"ok={str(ep['success']):5s} steps={ep['steps']:2d} "
                f"goal={ep['goal_dist_cm']}cm dt={ep['elapsed_s']:5.1f}s | "
                f"progress: {current_ok}/{target_ok} eps (rows: train={n_tr}, test={n_te})",
                flush=True,
            )
            seed += 1
        return current_ok

    # Collect test first so we quickly verify everything end-to-end
    test_ok = run_split("test", args.test_episodes, args.start_test_seed, test_ok)
    train_ok = run_split("train", args.train_episodes, args.start_train_seed, train_ok)

    n_tr, n_te = write_distil_bundle(args.raw_path, args.distil_dir, args.student)
    print(f"\nDONE! Saved Distil Labs bundle to {args.distil_dir}: train={n_tr} rows, test={n_te} rows.", flush=True)


if __name__ == "__main__":
    main()
