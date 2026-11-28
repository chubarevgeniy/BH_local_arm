# RoboHack — Offline Distilled Tool-Calling VLA Agent in MuJoCo

An end-to-end robotics distillation & observability platform built at **BIG BERLIN HACK 2026** (*Going Offline* track by **Distil Labs**). We distill frontier vision-language models (`Claude Sonnet 5.5`, `Claude Opus 5.5`, `Inkling-2-Mini`) into compact **2B–9B 100% offline local models** (`Qwen3.5-2B/4B/9B`, `Gemma-4-E4B-it`) that control a 7-DOF Franka Panda arm in MuJoCo using strictly real-world transferable sensors.

## Partner Technologies Used

| Partner | Role in RoboHack | Offline Mode |
|---|---|---|
| **Distil Labs** *(Main Track)* | Fine-tunes compact visual tool-calling SLMs (`visual_task: true`) from verified teacher rollouts; downloaded LoRA adapters run locally on Apple Silicon | **100% Offline** |
| **ClickHouse (`chdb`)** | Embedded real-time telemetry database (`ReplacingMergeTree` tables `robohack.episodes` & `robohack.steps`). Every runner streams episodes & tool calls live into ClickHouse, powering SQL leaderboards, placement-error quantiles (mm), active-learning failure queues, and a standalone HTML dashboard | **100% Offline** |
| **Gradium (`Phonon 31M` / `ptts`)** | On-device neural TTS (`hf://gradium/phonon-31m-en`, ~65 MB, Apache 2.0, Metal-accelerated, ~0.3 s latency) providing concise safety warnings and milestone voice narration without spamming micro-steps | **100% Offline** |
| **Google DeepMind (Gemini)** | Native multimodal API backend (`--backend gemini`) integrated across all eval and collection runners for live frontier comparison & observability in ClickHouse | Optional Cloud Benchmark |
| **Aikido Security** | Automated SAST, dependency (`uv.lock`), and secret scanning of the public repository to maintain a clean 0-vulnerability build | DevSecOps |

## Core Architecture: Realistic Sensors, Zero Simulation Cheating

No ground-truth object poses or simulator state are ever exposed to the agent. Every perception and actuation primitive transfers directly to a real 2-camera desktop arm (e.g., NormaCore ElRobot):

- **2 RGB cameras only:** static calibrated `front` camera + wrist-mounted `handcam_rgb` (`480×480`).
- **Forward Kinematics + Pinhole Ray Projection:** `project_image_point(u, v, plane_z)` projects any `(u, v)` pixel through the calibrated camera extrinsics (position + orientation/tilt) and pinhole intrinsics onto a horizontal plane `z = plane_z`.
- **Single-turn Markov Tool Protocol:**
  - Perception & Kinematics: `look_at_scene`, `look_overhead(x, y, z)`, `look_wrist`, `get_fk_state`, `project_image_point(u, v, plane_z)`
  - Control: `move_to(x, y, z)`, `set_gripper("open" | "close")`, `done(summary)`
  - Input: `{task, step, current_image_camera, current_camera_fk, robot_fk, your_memory, recent_history}` + JPEG frame → Output: `{memory, tool, args}`.

## Current Benchmark Results (Aggregated in ClickHouse)

### 1. Simple Benchmark (Held-out seeds 101, 102, 103)

| Model | Deployment | `pick_cube` | `red_to_red` | `blue_to_purple` | Avg Score |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-2B` (base) | Local | 0.00 | 0.00 | 0.00 | **0.00** |
| `Gemma-4-E4B` (base) | Local | 0.25 | 0.25 | 0.00 | **0.17** |
| `Qwen3.5-4B` (base) | Local | 0.00 | 0.25 | 0.50 | **0.25** |
| **`Qwen3.5-4B` Distilled v1** (44 eps, `$1.19`) | **Local (Apple Silicon)** | **1.00** | 0.00 | **1.00** | **0.67** |
| **`Qwen3.5-4B` Distilled v2** (85 eps, `$2.82`) | **Local (Apple Silicon)** | **1.00** | **1.00** (12 mm) | **1.00** (4 mm) | **1.00 (3/3)** |
| `Inkling-2-Mini 26B` | Local (RTX 3090 / Mac) | 1.00 | 1.00 | 1.00 | **1.00** |
| `Claude Sonnet 5.5` | Cloud | 1.00 | 1.00 | 1.00 | **1.00** |

### 2. Hard & OOD Compositional Benchmarks (Held-out seeds 501–503, 801–803)

- **Hard 3 tasks (`stack_2`, `arrange_2`, `stack_3`):**
  - `Claude Opus 5.5`: **3/3 (1.00)** — median placement error **1.4 mm**
  - `Claude Sonnet 5.5`: **2/3 (0.67)** — bulk multi-task **40/48 (83.3%)**, `stack_3` **12/12 (100%)**
  - `Inkling-2-Mini 26B` (Mac Ollama `nvfp4` bulk hard): **8/15 (53.3%)** (`stack_2` 83.3%, `stack_3` 50.0%)
- **OOD 4 unseen compositional tasks (`stack_tower_3`, `unblock_and_pick`, `stack_on_green_pad`, `swap_in_place`):**
  - `Claude Sonnet 5.5`: **4/4 (1.00)** — median placement error **3.2 mm** (`0.3 mm` on `swap_in_place`!)
  - `Inkling-2-Mini 26B` (local Mac): **1/4 (avg 0.50)** — `stack_tower_3` **1.00**, `unblock_and_pick` 0.50, `stack_on_green_pad` 0.50
  - **`Qwen3.5-4B` Distilled v2** (0 `stack_3` in train, 0 green-pad targets in train): **judge-rf `0.989`**, **zero-shot `0.50` on unseen DARK GREEN pad (`stack_on_green_pad`, 10.6 mm — tying 26B Inkling!)**, plus **3/3 (1.00)** on Simple held-out tasks!

## Repository Layout

```text
robohack/
├── sim_tools.py             # MuJoCo gym-hil environment + realistic camera/FK/pinhole tools
├── demo.py                  # Headless & interactive mjpython verification script
├── collect_multi.py         # Multi-process collector & benchmark runner (with live ClickHouse logging)
├── collect_dataset.py       # Legacy single-worker simple-task collector
├── build_distil_dataset.py  # Dataset mixer with strict train/test disjointness & task filtering
├── serve_lora_mac.py        # Local OpenAI-compatible HTTP server for HF base + Distil Labs LoRA
├── eval_agent.py            # 3-task simple benchmark (seeds 101–103) + ClickHouse live telemetry
├── eval_hard.py             # 3-task hard benchmark (seeds 501–503) + ClickHouse live telemetry
├── eval_ood.py              # 4-task OOD benchmark (502, 801–803) + ClickHouse + Gradium --voice
├── telemetry_ch.py          # Offline ClickHouse (chDB) schema, live logger, SQL reports & HTML dashboard
├── voice_gradium.py         # Offline Gradium Phonon 31M (ptts) safety & milestone robot narrator
├── render_grid_video.py     # Deterministic 24 fps 3×3 MuJoCo comparison video renderer
├── sweep_v2/                # Distil Labs v2 sweep configs (2B / 4B / 9B / Gemma-4-E4B)
├── media/                   # Comparison videos, snapshots, and offline ClickHouse HTML dashboard
└── run_log.md               # Distil Labs entity ledger, metrics, and cost log
```

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. (Optional) Configure cloud API keys for frontier baselines
cp .env.example .env

# 3. Serve a Distil Labs LoRA adapter locally on Apple Silicon (100% offline)
uv run python serve_lora_mac.py \
  --base-model Qwen/Qwen3.5-4B \
  --adapter ./slm_v2_4b/model-adapter \
  --port 8000

# 4. Run benchmarks (auto-logs every episode & tool step live into ClickHouse chDB)
uv run python eval_agent.py --backend openai --base-url http://127.0.0.1:8000/v1 --models model
uv run python eval_hard.py  --backend openai --base-url http://127.0.0.1:8000/v1 --model model --label qwen35_4b_v2
uv run python eval_ood.py   --backend openai --base-url http://127.0.0.1:8000/v1 --model model --label qwen35_4b_v2 --voice

# 5. Run Google Gemini frontier baseline (logs straight to ClickHouse)
uv run python eval_ood.py --backend gemini --model gemini-2.5-pro --label gemini_25_pro

# 6. ClickHouse SQL analytics & standalone offline HTML dashboard
uv run python telemetry_ch.py ingest
uv run python telemetry_ch.py report
uv run python telemetry_ch.py dashboard --out media/clickhouse_dashboard.html
open media/clickhouse_dashboard.html

# 7. Test 100% offline Gradium Phonon 31M robot voice narration
uv run python voice_gradium.py --narrate-result eval_results_ood/claude_sonnet_55__stack_tower_3/result.json --play
```
