"""Flexibly merge any subset of collected JSONL datasets into a Distil Labs visual QA bundle.

Examples:
  # Open-weight only (Inkling v1 + new RTX 3090 Inkling simple):
  uv run python build_distil_dataset.py --out distil_data_v2 \
    --train dataset_raw/merged_v1.jsonl dataset_raw/inkling_3090_simple.jsonl \
    --test-from dataset_raw/merged_v1.jsonl

  # Full hybrid (Inkling + Sonnet + Opus hard tasks):
  uv run python build_distil_dataset.py --out distil_data_v2_hybrid \
    --train dataset_raw/merged_v1.jsonl dataset_raw/inkling_3090_simple.jsonl \
            dataset_raw/sonnet_mixed.jsonl dataset_raw/opus_hard.jsonl \
    --test-from dataset_raw/merged_v1.jsonl --extra-test-frac 0.15
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from collect_dataset import JUDGE_INSTRUCTIONS
from collect_multi import UNIFIED_SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", type=Path, required=True, help="JSONL episode files to pull train episodes from")
    parser.add_argument("--test-from", nargs="*", type=Path, default=[], help="JSONL files with split=='test' episodes")
    parser.add_argument("--extra-test-frac", type=float, default=0.0, help="Optional fraction of new hard/mixed episodes to hold out into test split")
    parser.add_argument("--exclude-task-types", nargs="*", default=[], help="Task types to exclude from train (e.g. stack_3 for zero-shot OOD eval)")
    parser.add_argument("--student", default="Qwen3.5-4B")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    train_eps: list[dict[str, Any]] = []
    test_eps: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()

    # 1. Explicit test episodes first
    for p in args.test_from:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("split") == "test" and ep.get("success") and ep.get("rows"):
                s = int(ep["seed"])
                if s not in seen_seeds:
                    seen_seeds.add(s)
                    test_eps.append(ep)

    # 2. Train episodes (optionally holding out a fraction of hard tasks for test eval)
    rng = random.Random(123)
    for p in args.train:
        if not p.exists():
            print(f"Skipping missing file: {p}")
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if not ep.get("success") or not ep.get("rows"):
                continue
            if ep.get("split") == "test":
                continue
            if ep.get("task_type") in set(args.exclude_task_types):
                continue
            s = int(ep["seed"])
            if s in seen_seeds:
                continue
            seen_seeds.add(s)
            if args.extra_test_frac > 0 and ep.get("task_type") in ("stack_2", "stack_3", "arrange_2") and rng.random() < args.extra_test_frac:
                test_eps.append(ep)
            else:
                train_eps.append(ep)

    # Flatten rows with strict zero train/test overlap
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    seen_train: set[tuple[str, str]] = set()
    seen_test: set[tuple[str, str]] = set()

    for ep in train_eps:
        for r in ep["rows"]:
            k = (r["messages"][0]["content"], r["messages"][1]["content"])
            if k not in seen_train:
                seen_train.add(k)
                train_rows.append(r)

    for ep in test_eps:
        for r in ep["rows"]:
            k = (r["messages"][0]["content"], r["messages"][1]["content"])
            if k not in seen_train and k not in seen_test:
                seen_test.add(k)
                test_rows.append(r)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out / "test.jsonl").open("w") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    config_yaml = f"""base:
  task: question-answering
  visual_task: true
  enable_thinking: false
  variable_system_prompt: false
  student_model_name: {args.student}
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
  num_train_epochs: {args.epochs}
  max_completion_length: 1024
  rlvr_dataset_size: 0.0
"""
    (args.out / "config.yaml").write_text(config_yaml)
    (args.out / "job_description.json").write_text(
        json.dumps(
            {
                "task_description": UNIFIED_SYSTEM_PROMPT,
                "llm_as_a_judge_instructions": JUDGE_INSTRUCTIONS,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    tr_types = Counter(e.get("task_type", e.get("scene", "?")) for e in train_eps)
    te_types = Counter(e.get("task_type", e.get("scene", "?")) for e in test_eps)
    print(f"Built Distil Labs bundle at {args.out}:")
    print(f"  train: {len(train_eps)} eps, {len(train_rows)} rows | types={dict(tr_types)}")
    print(f"  test:  {len(test_eps)} eps, {len(test_rows)} rows | types={dict(te_types)}")


if __name__ == "__main__":
    main()
