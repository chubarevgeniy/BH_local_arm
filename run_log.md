# Distil Labs Run Log — MuJoCo Tool-Calling Visual Agent

- **Backend:** `distil` CLI (`0.43.0`)
- **Account:** `jekaven2014@gmail.com`
- **Starting Balance:** `$200.00`
- **Spent So Far:** `$16.21` (cancelled 9B & Gemma4 not billed; `$181.82` before Iter 3 → `~$172.52` after Iter 3)

## Baseline Local Eval (Held-out seeds 101, 102, 103)

| Model | Think | `pick_cube` | `red_to_red` | `blue_to_purple` | Avg Score |
|---|---|---:|---:|---:|---:|
| `inkling-2-mini:26b-a5b-nvfp4` | `low` | 1.00 | 1.00 | 1.00 | **1.00** |
| `qwen3.5:4b` | `false` | 0.00 | 0.25 | 0.50 | **0.25** |
| `gemma4:e4b-mlx` | `false` | 0.25 | 0.25 | 0.00 | **0.17** |
| `gemma4:e4b-mlx` | `true` | 0.00 | 0.25 | 0.00 | **0.08** |
| `qwen3.5:2b` | `false` | 0.00 | 0.00 | 0.00 | **0.00** |
| **`Qwen3.5-4B` Distilled v1** (`582fc1cc`) | `false` | **1.00** | 0.00 | **1.00** | **0.67** |
| `claude-sonnet-5-5` | — | **1.00** | **1.00** | **1.00** | **1.00** |

## Hard & OOD Baselines

- **Hard 3 tasks (`eval_hard.py`, seeds 501–503):**
  - `claude-opus-5-5`: **3/3 (1.00)** (`stack_2` 1.0 mm, `arrange_2` 4.8/16.6 mm, `stack_3` 3.1/0.4 mm)
  - `claude-sonnet-5-5`: **2/3 (0.67)** (`stack_2` 1.00, `stack_3` 1.00, `arrange_2` 0.00)
  - `Qwen3.5-4B` v1 (zero-shot, trained only on 1-cube tasks): **0/3 (0.17)** (`arrange_2` 0.50 — 5.1 mm placement!)
- **Bulk Multi-Task Collection (`collect_multi.py`):**
  - `claude-sonnet-5-5` (`sonnet_mixed.jsonl`, `$12.96`): **40/48 (83.3%)**, 798 verified rows (`pick_cube` 4/4, `arrange_1` 4/5, `stack_2` 12/15, `arrange_2` 8/12, **`stack_3` 12/12 = 100%**)
  - `claude-opus-5-5` (`opus_hard.jsonl`, `$7.37`): **6/6 (100%)**, 105 verified rows (`stack_2` 4/4, `arrange_2` 2/2)
- **OOD 4-Task Benchmark (`eval_ood.py`, seeds 502, 801–803):**
  - `claude-sonnet-5-5` (`$1.41`): **4/4 (1.00)** — `stack_tower_3` (3.4/5.0 mm), `unblock_and_pick` (2.3 mm), `stack_on_green_pad` (15.1/4.3 mm), `swap_in_place` (1.6/0.3 mm)

## Entities & Ledger

| Step | Entity | ID | Details | Cost | Dashboard |
|---|---|---|---|---:|---|
| Smoke dataset | Dataset (`direct_upload`) | `7b5be6a2-75aa-40d8-b1d4-1642dba27a0b` | 33 train / 22 test rows (3+2 Inkling eps), `Qwen3.5-4B`, `visual_task: true` | `$0.00` | https://app.distillabs.ai/datasets/7b5be6a2-75aa-40d8-b1d4-1642dba27a0b |
| E2E smoke SFT | SLM (`Qwen3.5-4B`) | `0ba0e939-f824-4339-8721-0bf42aef4518` | 4 epochs, 315,688 SFT tokens (`medium` tier); `JOB_SUCCESS`; rouge `0.780 -> 0.946`, binary `0.00 -> 0.182` | `$0.08` | https://app.distillabs.ai/slms/0ba0e939-f824-4339-8721-0bf42aef4518 |
| Dataset v1 | Dataset (`direct_upload`) | `d2ecab8c-b4d1-45fd-bd44-492a9f649312` | 467 train / 108 test rows (54 Inkling eps merged from Mac + RTX 3090) | `$0.00` | https://app.distillabs.ai/datasets/d2ecab8c-b4d1-45fd-bd44-492a9f649312 |
| Iter 1 full SFT | SLM (`Qwen3.5-4B`) | `582fc1cc-1ee7-49a6-97df-020e228fe42e` | 4 epochs, 4,727,560 SFT tokens (`medium` tier); `JOB_SUCCESS`; rouge `0.696 -> 0.883`, binary `0.000 -> 0.259`, judge `0.764 -> 0.917`, judge-rf `0.815 -> 0.958` | `$1.19` | https://app.distillabs.ai/slms/582fc1cc-1ee7-49a6-97df-020e228fe42e |
| Dataset v2 (no `stack_3`) | Dataset (`direct_upload`) | `627de2bf-94b8-4d68-b494-fab4e2714d15` | 85 train eps (1,093 rows: simple + `stack_2` + `arrange_2`, ZERO `stack_3`) / 19 test eps (264 rows) | `$0.00` | https://app.distillabs.ai/datasets/627de2bf-94b8-4d68-b494-fab4e2714d15 |
| Iter 2 sweep — 2B | SLM (`Qwen3.5-2B`) | `3a410ad6-c9b0-4f6d-87de-c1158d9963bc` | 4 epochs, 11.28M SFT tokens (`medium`); `JOB_SUCCESS`; rouge `0.540 -> 0.780`, binary `0.000 -> 0.076`, **judge `0.428 -> 0.924`**, **judge-rf `0.504 -> 0.968`** | `$2.82` | https://app.distillabs.ai/slms/3a410ad6-c9b0-4f6d-87de-c1158d9963bc |
| Iter 2 sweep — 4B | SLM (`Qwen3.5-4B`) | `72914000-84ef-4aa7-bc5d-a747407f40d8` | 4 epochs, 11.28M SFT tokens (`medium`); `JOB_SUCCESS`; rouge `0.633 -> 0.784`, binary `0.000 -> 0.083`, **judge `0.777 -> 0.938`**, **judge-rf `0.828 -> 0.989`** | `$2.82` | https://app.distillabs.ai/slms/72914000-84ef-4aa7-bc5d-a747407f40d8 |
| Iter 2 sweep — 9B | SLM (`Qwen3.5-9B`) | `14a22a00-05e5-41e0-bab2-708a4064b554` | Cancelled from `high`-tier queue (focusing on fast 2B/4B edge models) | cancelled | https://app.distillabs.ai/slms/14a22a00-05e5-41e0-bab2-708a4064b554 |
| Iter 2 sweep — Gemma4 | SLM (`gemma-4-E4B-it`) | `903e7cb4-60d4-4d96-802a-eb1ed9150177` | Cancelled from `high`-tier queue (focusing on fast 2B/4B edge models) | cancelled | https://app.distillabs.ai/slms/903e7cb4-60d4-4d96-802a-eb1ed9150177 |
| Dataset v3 (80% hard + `stack_3`) | Dataset (`direct_upload`) | `29126221-3f8d-4416-9394-e8b355713878` | 112 train eps (2,017 rows: 32 `stack_2`, 27 `arrange_2`, 15 `stack_3`, 24 `arrange_1`, 14 `pick_cube`; 0 OOD) / 16 hard test eps (340 rows) | `$0.00` | https://app.distillabs.ai/datasets/29126221-3f8d-4416-9394-e8b355713878 |
| Iter 3 — 2B | SLM (`Qwen3.5-2B`) | `aa32ca07-2667-41dd-9ff5-d626ce960c4e` | 4 epochs, 18.56M SFT tokens (`medium`), training | `$4.65` | https://app.distillabs.ai/slms/aa32ca07-2667-41dd-9ff5-d626ce960c4e |
| Iter 3 — 4B | SLM (`Qwen3.5-4B`) | `0e3f3d79-85d2-406f-88ee-4c639cdeb3ca` | 4 epochs, 18.56M SFT tokens (`medium`), training | `$4.65` | https://app.distillabs.ai/slms/0e3f3d79-85d2-406f-88ee-4c639cdeb3ca |
