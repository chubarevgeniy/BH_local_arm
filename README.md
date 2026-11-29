# OfflineArm — 100% Offline Distilled Tool-Calling VLA Agent (Sim-to-Real)

An end-to-end robotics distillation, calibration, and observability platform built at **BIG BERLIN HACK 2026** (*Going Offline* track by **Distil Labs**). We distill frontier visual tool-calling policies into compact **100% offline 4B local models (`2.8–4.8 GB` on Apple Silicon)** that control a calibrated **7+1 DOF NormaCore ElRobot** arm (and a **7-DOF Franka Panda** arm) using strictly real-world transferable sensors — **zero simulator state cheating**.

> **Headline Result:** On our primary **NormaCore ElRobot** 9-task rotated-cube benchmark (3 Simple + 3 Hard + 3 unseen OOD tasks with random `±45°` cube yaw and a new `rotate_gripper` wrist-yaw tool), our **4.8 GB 8-bit MLX distilled `Qwen3.5-4B` v4** achieves **`8/9 PASS (88.9%, avg score 0.94)`** — **tying `Claude Sonnet 5.5` (8/9, `$2.96`) and `Gemini 4 Hydrogen` (8/9, `$1.10`)**, while running **100% offline at `3.50 s/step` for `$0.00`** and outperforming a **20 GB 26B local baseline (`Inkling-2-Mini 26B`) by 4× (`8/9` vs `2/9`)**!

- **Live Offline ClickHouse Dashboard:** [`media/clickhouse_dashboard.html`](./media/clickhouse_dashboard.html) ([GitHub Pages](https://chubarevgeniy.github.io/BH_local_arm/))
- **OOD 2×2 Showdown Video (with 100% Offline Gradium Phonon 31M Voice):** [`media/elrobot_ood_showdown_2x2.mp4`](./media/elrobot_ood_showdown_2x2.mp4) (`Qwen3.5-4B Base` vs `Inkling 26B` vs `Claude Sonnet 5.5` vs `Qwen3.5-4B v4 MLX 8-bit`, uniform `5.0×` real-time clock with thinking pauses, `1.0×` voice)
- **Real-Hardware & Calibration Guide:** [`elrobot_sim/README.md`](./elrobot_sim/README.md)

---

## Primary Results: NormaCore ElRobot (7+1 DOF, Rotated Cubes + `rotate_gripper`)

Every episode runs in MuJoCo built directly from the official `norma-core/norma-core` URDF + STL meshes, matched to our real-hardware ChArUco intrinsics and hand-eye extrinsics (`640×480` front + wrist RGB cameras, matte-black arm on wood-grain tabletop). Cubes spawn with random yaw in **`[-45°, +45°]`**, requiring the agent to align the parallel jaw via **`rotate_gripper(yaw_deg)`** before grasping.

**Held-out 9-task suite (strictly unseen seeds, ZERO OOD tasks in training):**
- **Simple (3 tasks, seeds 101–103):** `pick_cube`, `red_to_red`, `blue_to_purple`
- **Hard (3 tasks, seeds 501–503):** `stack_red_on_blue`, `arrange_two_cubes`, `stack_tower_3` (3-cube rotated tower)
- **OOD (3 unseen compositional tasks, seeds 801–803):** `unblock_and_pick` (purple cube stacked on red), `stack_on_green_pad` (unseen dark-green target pad), `swap_in_place` (swap red & blue cubes in place)

| # | Model | Deployment / Footprint | Simple (3) | Hard (3) | OOD (3) | Total Pass | Avg Score | Avg Latency | Eval Cost |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`Qwen3.5-4B` Distilled v4 (`MLX 8-bit`)** | **100% Offline (4.8 GB, Mac)** | **3/3 (100%)** | **3/3 (100%)** | **2/3 (66.7%)** | **8/9 (88.9%)** | **0.94** | **3.50 s** | **\$0.00** |
| 2 | `Claude Sonnet 5.5` | Cloud Frontier | 3/3 (100%) | 3/3 (100%) | 2/3 (66.7%) | **8/9 (88.9%)** | **0.94** | 3.96 s | \$2.96 |
| **3** | **`Qwen3.5-4B` Distilled v4 (`FP16 MPS`)** | **100% Offline (8.4 GB, Mac)** | **3/3 (100%)** | **3/3 (100%)** | **2/3 (66.7%)** | **8/9 (88.9%)** | **0.89** | 5.72 s | **\$0.00** |
| 4 | `Gemini 4 Hydrogen` | Cloud Frontier *(Verifier)* | 3/3 (100%) | 3/3 (100%) | 2/3 (66.7%) | **8/9 (88.9%)** | **0.89** | 8.19 s | \$1.10 |
| **5** | **`Qwen3.5-4B` Distilled v4 (`MLX 4-bit`)** | **100% Offline (2.8 GB, Mac)** | **3/3 (100%)** | **3/3 (100%)** | 1/3 (33.3%) | **7/9 (77.8%)** | **0.78** | **2.78 s** | **\$0.00** |
| 6 | `Qwen3.5-2B` Distilled v4 (`MLX 4-bit / 8-bit / FP16`) | 100% Offline (1.6–4.2 GB) | 2/3 (66.7%) | 0/3 (0%) | 0/3 (0%) | 2/9 (22.2%) | 0.28 | **1.39–2.70 s** | \$0.00 |
| 7 | `Qwen3.5-4B` v3 *(Panda-only, Zero-Shot Transfer)* | 100% Offline (2.8 GB, MLX4) | **2/3 (66.7%)** | 0/3 (0%) | 0/3 (0%) | 2/9 (22.2%) | 0.22 | 2.73 s | \$0.00 |
| 8 | `Inkling-2-Mini 26B` (`nvfp4`) | 100% Offline (20 GB, Ollama) | 2/3 (66.7%) | 0/3 (0%) | 0/3 (0%) | 2/9 (22.2%) | 0.22 | 12.62 s | \$0.00 |
| 9 | `Qwen3.5-4B` (Base, Untrained) | 100% Offline (Ollama) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 0/9 (0.0%) | 0.00 | 2.65 s | \$0.00 |

![NormaCore ElRobot 3×3 benchmark grid — Qwen3.5-4B Distilled v4 MLX 8-bit (8/9 PASS)](./media/elrobot_qwen35_4b_v4_mlx8_grid.png)

### Key Engineering & Quantitative Insights
1. **Sub-millimeter visual-servo precision from a 4B local model:**
   - `Qwen3.5-4B` v4 (`MLX 8-bit`): `blue_to_purple` **`0.8 mm`**, `red_to_red` **`1.5 mm`**, `arrange_two_cubes` **`2.5 / 5.8 mm`**, `stack_on_green_pad` (unseen OOD color!) **`3.6 / 6.6 mm`**, `unblock_and_pick` (OOD) **`11.9 mm`**, plus **`0.50`** partial credit on `swap_in_place` (`5.4 mm` on the blue swap).
   - `Qwen3.5-4B` v4 (`FP16`): **`stack_tower_3` (3-cube rotated tower) with `1.6 mm` & `0.7 mm` XY alignment error**, `arrange_two_cubes` **`1.0 / 7.1 mm`**, and **`stack_on_green_pad` (`3.0 / 2.6 mm`)** — passing an OOD task where `Claude Sonnet 5.5` missed (`33.6 mm`).
2. **Quantization Sweet Spot (`MLX 8-bit` vs `4-bit` vs `FP16`):**
   - Keeping the **vision tower unquantized** (`mlx_vlm convert` quantizes only the 249 LM linear layers; `visual_quantized = 0`) makes **8-bit MLX (4.8 GB)** **`1.6×` faster than FP16** (`3.50 s` vs `5.72 s`) with **zero accuracy loss** (`8/9 PASS`, `avg_score 0.94` vs `0.89`) and **0% invalid JSON**.
   - **4-bit MLX (2.8 GB)** runs **`2.1×` faster than FP16** (`2.78 s/step` — **4.5× faster than 26B Inkling**) and still clears **`100%` of Simple + Hard (6/6)** plus OOD `stack_on_green_pad` (`2.0 / 5.9 mm`), dropping only 1 OOD task (`unblock_and_pick`).
3. **2B vs 4B Scaling Threshold:** With `640×480` frames and multi-step spatial reasoning + yaw alignment, `Qwen3.5-2B` v4 hits a capacity ceiling (`2/9`, though at `1.39 s/step` — 9× faster than 26B Inkling), whereas **`Qwen3.5-4B` v4 unlocks full Hard + OOD generalization (`8/9`, 4× jump)**.
4. **Statistical Robustness:** Across all 3 precision tiers of `Qwen3.5-4B` v4 (`N = 27` held-out episodes), the distilled model passes **`23/27 (85.2%)`** overall and **`18/18 (100%)`** on Simple + Hard vs `0/9` untrained base (`p < 0.0001`), backed by **`331` held-out test steps** in Distil Labs (`LLM-as-a-Judge 0.689 → 0.967`, `Judge-RF 0.816 → 0.982`, `ROUGE 0.344 → 0.805`).

### Real Physical NormaCore ElRobot Demos (**Zero-Shot Sim-to-Real · 0 Real Training Episodes!**)

Without a single real-robot training episode, our **4.8 GB 100% offline `Qwen3.5-4B` Distilled v4 (`MLX 8-bit`)** transfers zero-shot onto the physical NormaCore ElRobot arm over calibrated USB cameras (`0.13–0.20 px` RMS):

| Real-World Demo | Video (Side-by-Side Front + Wrist) | What Happened (Zero-Shot Sim-to-Real) |
|---|---|---|
| **Demo 1 — OOD 2-Cube Tower on Green Pad** | [`media/real_demo_01_tower_green_pad.mp4`](./media/real_demo_01_tower_green_pad.mp4) *(2.5× speed)* | Picked up the blue cube, placed it onto the green pad, grasped the orange cube and stacked it dead-center on top of the blue cube, then lifted clear and verified via `look_at_scene()`. |
| **Demo 2 — Unseen Deformable Trash + Live Offline Voice 🔊** | [`media/real_demo_02_trash_blue_voice.mp4`](./media/real_demo_02_trash_blue_voice.mp4) *(1.0× real-time + audio)* | Picked up a **crumpled wrapper never seen in simulation** and placed it onto the blue target zone in **13 steps**, while local `Qwen3.5-2B` translated `4B`'s internal thoughts into live **Gradium Phonon 31M** speech! |

> **Watch all 4 videos (2 real-robot + 2 simulation) alongside the live ClickHouse SQL leaderboards on our standalone HTML report:** **[https://chubarevgeniy.github.io/BH_local_arm/](https://chubarevgeniy.github.io/BH_local_arm/)** (`media/clickhouse_dashboard.html`).

---

## Secondary Benchmark: Franka Panda (7-DOF) & Cross-Embodiment Transfer

Before building the NormaCore ElRobot simulator, we developed and benchmarked the same sensor-honest tool protocol on a **7-DOF Franka Panda** (`gym-hil` MuJoCo, 10 held-out tasks: 3 Simple + 3 Hard + 4 OOD):

| Model | Deployment | OOD (4) | Hard (3+) | Simple (3+) | Avg Latency |
|---|---|---:|---:|---:|---:|
| **`Gemini 4 Hydrogen`** | **Cloud Frontier** | **100% (4/4)** | **100% (25/25)** | **100% (11/11)** | 5.02 s |
| `Claude Sonnet 5.5` | Cloud Frontier | 100% (4/4) | 79.6% (78/98) | 91.7% (11/12) | 3.14 s |
| **`Qwen3.5-4B` Distilled v3 (`FP16`)** | **100% Offline (Mac)** | **75.0% (3/4)** | 33.3% (1/3) | 66.7% (2/3) | 7.23 s |
| `Qwen3.5-4B` Distilled v3 (`MLX 4-bit`) | 100% Offline (2.8 GB) | 25.0% (1/4) | 66.7% (2/3) | 66.7% (2/3) | 3.56 s |
| `Qwen3.5-4B` Distilled v3 (`MLX 8-bit`) | 100% Offline (4.8 GB) | 25.0% (1/4) | 33.3% (1/3) | 66.7% (2/3) | 3.64 s |
| `Inkling-2-Mini 26B` (`nvfp4`) | 100% Offline (20 GB) | 25.0% (1/4) | 20.8% (10/48) | 54.8% (91/166) | 6.38 s |
| `Qwen3.5-4B` (Base, Untrained) | 100% Offline (Ollama) | — | — | 0% (0/3) | 1.81 s |

**Cross-Embodiment Zero-Shot Transfer (`Panda → ElRobot`):**
- Because our tool protocol (`project_image_point`, `move_to`, `set_gripper`) operates in calibrated world coordinates rather than raw joint angles, **`Qwen3.5-4B` v3 trained *exclusively* on Franka Panda transfers zero-shot to the NormaCore ElRobot simulator**, solving **`2/3 (66.7%)` Simple rotated-cube tasks** (`pick_cube` + `red_to_red` at `3.0 mm`!) and even invoking the brand-new **`rotate_gripper(-15° / +10°)`** tool solely from the system prompt!
- Fine-tuning directly on ElRobot (`v4`) then lifts performance from **`2/9` → `8/9 (88.9%)`** (4× improvement).

---

## Distil Labs v4 Training Config & Methodology

All v4 student models were trained on **Distil Labs** (`visual_task: true`) using a strictly seed-disjoint dataset of **154 verified successful ElRobot episodes** (**2,128 train rows / 331 test rows**, `147.87 MB`, **106/154 episodes using `rotate_gripper`**, **ZERO OOD tasks and ZERO held-out benchmark seeds** in training).

### Key Distil Labs Config Changes (`v3` → `v4`)
To handle native calibrated `640×480` frames (~620 visual tokens/frame vs ~350 on Panda `480×360`) and rotated-cube wrist alignment without OOM or overfitting, we customized [`slm_v4_4b/config.yaml`](./run_log.md):

| Parameter | v3 (Franka Panda) | v4 (NormaCore ElRobot) | Why We Changed It |
|---|---|---|---|
| `lora_r` | default (`16`) | **`32`** | Higher adapter rank across 692 LoRA tensors (including 196 `visual/merger` tensors) for precise pixel→3D grounding + cube yaw estimation |
| `learning_rate` | default | **`8e-05`** | Smooth convergence across 16.5M visual+tool tokens (`final train_loss = 0.1585`, `mean_token_accuracy = 96.91%`) |
| `num_train_epochs` | `4` | **`3`** | Avoids overfitting on 2,128 high-res multi-step traces while cutting H100 runtime & cost (`$3.69`) |
| `per_device_train_batch_size` | default (`4`) | **`1`** | `640×480` image sequences overflowed 80 GB H100 VRAM by 174 MiB at `bs=4`; `bs=1` ran cleanly to epoch `3.0` |
| `enable_trainer_internal_eval` | default | **`false`** | Eliminates mid-epoch validation stalls; full held-out vLLM + LLM-as-a-Judge eval runs at end of training |
| `enable_thinking` / `output_is_json` | `false` / `true` | **`false` / `true`** | Deterministic single-turn `{memory, tool, args}` JSON with compact `memory: {"note": "..."}` → **0% invalid JSON** at eval time |

### Distil Labs Held-Out Evaluation Metrics (`331` Unseen Test Steps)

| Distilled Model | Distil Labs SLM ID | Cost | ROUGE (Base → Tuned) | LLM-as-a-Judge | Judge Reference-Free |
|---|---|---:|---:|---:|---:|
| **`Qwen3.5-4B` v4** | [`4c1784c4`](https://app.distillabs.ai/slms/4c1784c4-3d52-400a-9caa-e203b72f1033) | \$3.69 | `0.344 → 0.805` | **`0.689 → 0.967`** | **`0.816 → 0.982`** |
| **`Qwen3.5-2B` v4** | [`6e303b39`](https://app.distillabs.ai/slms/6e303b39-2706-4882-b73f-1ea88b9a10a0) | \$3.69 | `0.304 → 0.747` | **`0.275 → 0.885`** | **`0.347 → 0.906`** |

---

## Partner Technologies & Google DeepMind Usage

| Partner | Role in RoboHack | Offline Mode |
|---|---|---|
| **Distil Labs** *(Main Track)* | Fine-tunes compact visual tool-calling SLMs (`visual_task: true`, `lora_r: 32`) from verified rollouts; adapters are merged & MLX-quantized for 100% offline Apple Silicon inference | **100% Offline** |
| **Google DeepMind (Gemini & Antigravity)** | **(1) Agentic Coding & System Engineering:** Built with Google Antigravity / Gemini (ElRobot URDF→MuJoCo pipeline, 7-DOF DLS IK with high-Z pitch transition & yaw control, ChArUco/Hand-Eye calibration, NormaCore Station WebSocket bridge, MLX-VLM server, ClickHouse analytics). **(2) Independent Frontier Verification & Real-Hardware Testing (`gemini-4-hydrogen`):** Native `--backend gemini` integrated across all sim & real-robot runners; achieved **100% on Franka Panda** and **88.9% on ElRobot** (including OOD `swap_in_place` at `4.4/4.3 mm`) and verified real-hardware manipulation (`real_elrobot.py`). *Strictly excluded from student training data.* | Cloud Verifier + Dev |
| **ClickHouse (`chDB`)** | Embedded real-time analytics database (`ReplacingMergeTree` tables `robohack.episodes` & `robohack.steps`; **754 episodes / 10,728 tool steps / 27 models**). Powers dual-sim SQL leaderboards, placement-error quantiles (mm), active-learning failure queues, and a standalone offline HTML dashboard | **100% Offline** |
| **Gradium (`Phonon 31M` / `ptts`)** | On-device neural TTS (`hf://gradium/phonon-31m-en`, ~65 MB, Apache 2.0, Metal-accelerated, ~0.3 s latency) providing concise safety warnings and milestone voice narration during autonomous manipulation | **100% Offline** |
| **Aikido Security** | Automated SAST, dependency (`uv.lock`), and secret scanning on the public repository (zero bare `assert`, strict HTTP allowlists & CSP, zero tracked secrets/data) | DevSecOps |

---

## Core Architecture: Realistic Sensors, Zero Simulation Cheating

No ground-truth object poses or simulator state are ever exposed to the agent. Every perception and actuation primitive transfers directly between MuJoCo and the real desktop arm:

- **2 Calibrated RGB Cameras Only:** static `front` camera (`top`) + wrist-mounted `handcam_rgb` (`640×480` on ElRobot, matched to real ChArUco intrinsics & hand-eye extrinsics).
- **Forward Kinematics + Undistorted Pinhole Ray Projection:** `project_image_point(u, v, plane_z)` projects any normalized `(u, v)` pixel through calibrated camera extrinsics and pinhole intrinsics onto horizontal plane `z = plane_z`.
- **Single-Turn Markov Tool Protocol:**
  - *Perception & Kinematics:* `look_at_scene`, `look_overhead(x, y, z)`, `look_wrist`, `get_fk_state`, `project_image_point(u, v, plane_z)`
  - *Control:* `move_to(x, y, z)`, **`rotate_gripper(yaw_deg)`** (`-90°..+90°` vertical-axis jaw alignment), `set_gripper("open" | "close")`, `done(reason)`
  - *I/O Contract:* `{task, step, current_image_camera, current_camera_fk, robot_fk, your_memory, recent_history}` + JPEG frame → `{memory: {"note": "..."}, tool, args}`.

---

## How to Reproduce

### 1. Environment Setup
```bash
# Install core dependencies (MuJoCo, MLX-VLM, ClickHouse chDB, Gradium TTS)
uv sync

# (Optional) Configure cloud API keys for frontier verification baselines
cp .env.example .env
```

### 2. Run NormaCore ElRobot MuJoCo Simulation & Benchmarks
```bash
# Verify physics, IK (<1 mm grasp error), and rotated-cube pick-and-place oracle
uv run python -m elrobot_sim.eval_elrobot --test-oracle

# Serve a distilled MLX 8-bit model locally on Apple Silicon (100% offline, ~3.5 s/step)
uv run python serve_mlx_mac.py --model-path ./slm_v4_4b_mlx8 --port 8011

# Run full 9-task rotated-cube benchmark (Simple + Hard + OOD) with side-by-side MP4 recording
uv run python -m elrobot_sim.eval_elrobot \
  --backend openai --base-url http://127.0.0.1:8011/v1 \
  --model model --label qwen35_4b_v4_mlx8 \
  --suite all --out-dir elrobot_sim/eval_results_v4 --record-video

# (Optional) Run Gemini 4 Hydrogen frontier verifier on the exact same suite
uv run python -m elrobot_sim.eval_elrobot \
  --backend gemini --model gemini-4-hydrogen --label gemini_4_hydrogen \
  --suite all --out-dir elrobot_sim/eval_results_v4 --record-video
```

### 3. NormaCore Station, Real Camera Calibration & Physical Hardware
Full step-by-step instructions live in [`elrobot_sim/README.md`](./elrobot_sim/README.md):
```bash
# 1. Start NormaCore Station (ST3215 servos + USB UVC cameras -> ws://localhost:8889/api)
cd elrobot_sim
cp station.yaml.example station.yaml   # edit serial port / camera IDs for your machine
./station/station --config station.yaml --web

# 2. Calibrate camera intrinsics & hand-eye extrinsics (printable boards in camera_calibration/boards/)
cd camera_calibration && uv sync
uv run python calibrate.py list
uv run python calibrate.py intrinsics --camera top --source station
uv run python calibrate.py intrinsics --camera wrist --source station
uv run python calibrate.py handeye --wrist-camera wrist --top-camera top

# 3. Verify HOME pose & run an autonomous manipulation task on the real physical ElRobot arm
elrobot_sim/camera_calibration/.venv/bin/python -u elrobot_sim/real_elrobot.py --home-only
elrobot_sim/camera_calibration/.venv/bin/python -u elrobot_sim/real_elrobot.py \
  --model gemini-4-hydrogen --max-steps 24 \
  --task "Pick up the orange cube and stack it on top of the blue cube, then lift clear." \
  --video-out elrobot_sim/renders/videos/real_stack.mp4
```
*(Machine-specific calibration results and `station.yaml` are gitignored so the repository stays clean and data-free; printable ChArUco `7×5` & chessboard `8×6` boards are tracked in `elrobot_sim/camera_calibration/boards/`.)*

### 4. Distil Labs Distillation & MLX 8-Bit / 4-Bit Quantization
```bash
# Build strict seed-disjoint Distil Labs v4 dataset & train on Distil Labs
uv run python -m elrobot_sim.build_elrobot_distil
distil dataset upload --path ./distil_data_v4
distil slm create --dataset-id <DATASET_ID> --config ./distil_data_v4/config_4b_clean.yaml

# Download trained adapter, merge LoRA into Qwen/Qwen3.5-4B, and quantize to MLX 8-bit / 4-bit
distil slm download <SLM_ID> --destination slm_v4_4b && tar -xf slm_v4_4b/model.tar -C slm_v4_4b
# (Merge via PeftModel.merge_and_unload() into /tmp/merged_4b_v4, then:)
uv run python -m mlx_vlm convert --hf-path /tmp/merged_4b_v4 --mlx-path ./slm_v4_4b_mlx8 -q --q-bits 8
uv run python -m mlx_vlm convert --hf-path /tmp/merged_4b_v4 --mlx-path ./slm_v4_4b_mlx4 -q --q-bits 4

# Serve FP16 LoRA directly (PyTorch MPS) OR quantized MLX (8-bit / 4-bit)
uv run python serve_lora_mac.py --base-model Qwen/Qwen3.5-4B --adapter ./slm_v4_4b/model-adapter --port 8010
uv run python serve_mlx_mac.py --model-path ./slm_v4_4b_mlx8 --port 8011
```

### 5. ClickHouse Telemetry Dashboard & Gradium Offline Voice
```bash
# Re-ingest all Panda + ElRobot runs into embedded ClickHouse (chDB) & export standalone HTML
uv run python telemetry_ch.py ingest
uv run python telemetry_ch.py report
uv run python telemetry_ch.py dashboard --out media/clickhouse_dashboard.html
open media/clickhouse_dashboard.html

# Test 100% offline Gradium Phonon 31M neural robot voice narration
uv run python voice_gradium.py --narrate-result elrobot_sim/eval_results_v4/qwen35_4b_v4_mlx8__stack_tower_3/result.json --play
```

---

## Repository Layout

```text
robohack/
├── elrobot_sim/                       # PRIMARY: NormaCore ElRobot (7+1 DOF) sim-to-real suite
│   ├── assets/                        # Official URDF/STL meshes, matte-black MuJoCo XML, oak table texture
│   ├── sim_tools.py                   # MuJoCo ElRobot env, 7-DOF DLS IK, rotate_gripper, pinhole projection
│   ├── eval_elrobot.py                # 9-task rotated-cube benchmark (Simple/Hard/OOD) + MP4 recording
│   ├── real_elrobot.py                # Real physical arm controller via NormaCore Station WebSocket API
│   ├── collect_elrobot_dataset.py     # Multi-process verified episode collector for Distil Labs v4
│   ├── build_elrobot_distil.py        # Seed-disjoint Distil Labs v4 dataset builder (0 OOD leakage)
│   ├── station.yaml.example           # NormaCore Station hardware config template
│   ├── camera_calibration/            # ChArUco/Hand-Eye calibration CLI + printable boards/
│   └── README.md                      # Detailed NormaCore Station, calibration & hardware setup guide
├── sim_tools.py                       # SECONDARY: Franka Panda 7-DOF MuJoCo gym-hil environment
├── eval_agent.py / eval_hard.py / eval_ood.py  # Franka Panda Simple/Hard/OOD benchmarks + --voice
├── collect_multi.py                   # Multi-backend (Anthropic/Gemini/OpenAI/Ollama) runner
├── build_distil_dataset.py            # Franka Panda dataset mixer
├── serve_mlx_mac.py                   # 100% offline Apple Silicon MLX-VLM server (8-bit / 4-bit)
├── serve_lora_mac.py                  # 100% offline Apple Silicon PyTorch MPS + LoRA server (FP16)
├── telemetry_ch.py                    # Embedded ClickHouse (chDB) ingestion, SQL reports & HTML dashboard
├── voice_gradium.py                   # 100% offline Gradium Phonon 31M (ptts) voice narrator
├── render_grid_video.py               # Deterministic 24 fps 3×3 MuJoCo comparison video renderer
├── media/                             # Offline ClickHouse HTML dashboard, comparison grids & demo videos
└── run_log.md                         # Complete Distil Labs entity ledger, metrics & cost history
```
