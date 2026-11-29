"""Build a Distil Labs multimodal visual QA bundle (`distil_data_v4/`) for NormaCore ElRobot v4.

Reads one or more JSONL files produced by `collect_elrobot_dataset.py`, performs a
stratified episode-level train/test split (zero cross-episode leakage), and emits
`train.jsonl`, `test.jsonl`, `job_description.json`, `config_4b.yaml`, and `config_2b.yaml`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .eval_elrobot import ELROBOT_SYSTEM_PROMPT

ELROBOT_JUDGE_INSTRUCTIONS = """Evaluate whether the predicted JSON tool call is an accurate, valid, and productive next manipulation step for the 7+1 DOF NormaCore ElRobot arm given the camera image, forward kinematics, and task instruction.

Score 1.0 if:
- Output is valid JSON with keys `memory`, `tool`, and `args` (no extra prose or markdown fences).
- The chosen tool is valid (look_at_scene, look_overhead, look_wrist, get_fk_state, project_image_point, move_to, rotate_gripper, set_gripper, done) and advances the exact subgoal cleanly.
- Coordinates (x, y, z), pixel coordinates (u, v, plane_z), or gripper rotation (`yaw_deg` in [-90, +90]) closely match the ground truth (within ~2 cm in world XY, ~1 cm in Z, ~0.05 in normalized u/v, or ~15 deg in yaw_deg), OR a valid equivalent visual verification / refinement step is chosen.
- For `set_gripper` and `done`, the state/completion matches the physical state in the image and history.

Score 0.0 if:
- Invalid JSON, unknown tool name, wrong gripper open/close state, premature `done`, wrong target object/pad, or coordinates off by more than ~4 cm.
"""


def _write_config(path: Path, student: str, epochs: int = 3, lr: str = "8e-5") -> None:
    cfg = f"""base:
  task: question-answering
  visual_task: true
  enable_thinking: false
  variable_system_prompt: false
  student_model_name: {student}
  teacher_model_name: zai.glm-5.3-flash-low-thinking
  random_seed: 123
  llm_num_parallel_requests: 16

evaluation:
  llm_as_a_judge_model_name: zai.glm-5.3-flash-low-thinking

trace_processing:
  teacher_model_name: zai.glm-5.3-flash-low-thinking
  observation_format: openai_messages_with_images

synthgen:
  output_is_json: true
  teacher_temperature: 0.6

tuning:
  num_train_epochs: {epochs}
  per_device_train_batch_size: 4
  learning_rate: {lr}
  lora_r: 32
  save_steps: 1.0
  enable_trainer_internal_eval: false
  max_completion_length: 1024
  rlvr_dataset_size: 0.0
"""
    path.write_text(cfg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Distil Labs v4 bundle for ElRobot")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--test-frac", type=float, default=0.14)
    parser.add_argument("--out", type=Path, default=Path("distil_data_v4"))
    args = parser.parse_args()

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_seeds: set[tuple[str, int]] = set()
    for p in args.inputs:
        if not p.exists():
            print(f"Skipping missing: {p}")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if not ep.get("success") or not ep.get("rows"):
                continue
            key = (str(ep["task_type"]), int(ep["seed"]))
            if key in seen_seeds:
                continue
            seen_seeds.add(key)
            by_type[str(ep["task_type"])].append(ep)

    rng = random.Random(42)
    train_eps: list[dict[str, Any]] = []
    test_eps: list[dict[str, Any]] = []
    for tname, eps in sorted(by_type.items()):
        rng.shuffle(eps)
        n_test = max(1, int(round(len(eps) * args.test_frac))) if len(eps) >= 4 else 0
        test_eps.extend(eps[:n_test])
        train_eps.extend(eps[n_test:])

    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for ep in train_eps:
        train_rows.extend(ep["rows"])
    for ep in test_eps:
        test_rows.extend(ep["rows"])

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    (args.out / "job_description.json").write_text(
        json.dumps(
            {
                "task_description": ELROBOT_SYSTEM_PROMPT,
                "llm_as_a_judge_instructions": ELROBOT_JUDGE_INSTRUCTIONS,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_config(args.out / "config.yaml", student="Qwen3.5-4B", epochs=3, lr="8e-5")
    _write_config(args.out / "config_4b.yaml", student="Qwen3.5-4B", epochs=3, lr="8e-5")
    _write_config(args.out / "config_2b.yaml", student="Qwen3.5-2B", epochs=3, lr="8e-5")

    tr_c = Counter(e["task_type"] for e in train_eps)
    te_c = Counter(e["task_type"] for e in test_eps)
    rot_eps = sum(1 for e in train_eps + test_eps if e.get("used_rotate_gripper"))
    print(f"Built Distil Labs ElRobot v4 bundle at {args.out}:")
    print(f"  train: {len(train_eps)} eps, {len(train_rows)} rows | types={dict(tr_c)}")
    print(f"  test : {len(test_eps)} eps, {len(test_rows)} rows | types={dict(te_c)}")
    print(f"  episodes using rotate_gripper: {rot_eps}/{len(train_eps) + len(test_eps)}")


if __name__ == "__main__":
    main()
