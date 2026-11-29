# NormaCore ElRobot (7+1 DOF) — MuJoCo Sim, Station & Real Camera Calibration (`elrobot_sim/`)

Self-contained sim-to-real workspace for the **NormaCore ElRobot (7+1 DOF)** Follower arm:
- **MuJoCo Simulation** built from the official `norma-core/norma-core` URDF + STL meshes (`assets/elrobot/`), exposing the exact zero-leakage tool interface (`look_at_scene`, `look_overhead`, `look_wrist`, `get_fk_state`, `project_image_point`, `move_to`, `set_gripper`, `done`).
- **NormaCore Station Config** (`station.yaml`) + installation guide for live hardware streaming (ST3215 servos + USB UVC cameras over WebSocket `ws://localhost:8889/api`).
- **Real-Hardware Camera Intrinsics & Hand-Eye Calibration** (`camera_calibration/`) with already-calibrated `640×480` intrinsics & SE(3) Park hand-eye extrinsics (`camera_calibration/results/`).

---

## 1. Installing & Running NormaCore Station

Precompiled binaries (`station`, `dataset-generator`, `dataset-mp4`) are distributed on the official GitHub Releases page (tested with **`v0.1.0-beta.11`**). Binaries and runtime `station_data/` are gitignored (`elrobot_sim/station/`, `elrobot_sim/station_data/`).

### Option A — Download Precompiled Binary (macOS Apple Silicon / Linux)

```bash
cd elrobot_sim
# Download latest release zip (replace asset name for Linux/x86_64 if needed):
curl -L -o station-macos-arm64.zip \
  https://github.com/norma-core/norma-core/releases/download/v0.1.0-beta.11/station-macos-arm64.zip
mkdir -p station
unzip -o station-macos-arm64.zip -d station
rm station-macos-arm64.zip
chmod +x station/station
```

### Option B — Build from Source (Go)

```bash
brew install go   # or install Go >= 1.22
git clone https://github.com/norma-core/norma-core.git /tmp/norma-core
cd /tmp/norma-core
go build -o /path/to/robohack/elrobot_sim/station/station ./software/station/bin/station
```

### Launch Station with `elrobot_sim/station.yaml`

```bash
cd elrobot_sim
./station/station --config station.yaml --data-dir station_data
```

Station exposes:
- **Web UI:** `http://localhost:8889`
- **WebSocket API (used by `station_bridge.py`):** `ws://localhost:8889/api` (streams `st3215/inference` + `usbvideo/*` at `640×480` VP8/JPEG).

---

## 2. Camera Intrinsics & Hand-Eye Calibration (`camera_calibration/`)

All calibration tools live in [`camera_calibration/`](./camera_calibration):
- `generate_board.py` — generates printable ChArUco (`7×5`) and chessboard (`8×6`) targets (`boards/`).
- `station_bridge.py` — async WebSocket client for NormaCore Station (decodes VP8/JPEG frames + live ST3215 motor states).
- `elrobot_fk.py` — pure-NumPy forward kinematics matching NormaCore `elrobot-ik-api` conventions.
- `calibrate.py` — interactive `list`, `intrinsics`, and `handeye` calibration CLI.

### Setup & Run Calibration

```bash
cd elrobot_sim/camera_calibration
uv sync

# 1. Inspect connected ST3215 bus & cameras (saves previews)
uv run python calibrate.py list

# 2. Calibrate intrinsics (ChArUco 7x5, 26.71 mm squares)
uv run python calibrate.py intrinsics --camera top --source station
uv run python calibrate.py intrinsics --camera wrist --source station

# 3. Calibrate wrist (eye-in-hand) & top (eye-to-hand) extrinsics
uv run python calibrate.py handeye --wrist-camera wrist --top-camera top
```

### Included Real-Hardware Calibration Results (`camera_calibration/results/`)

| Camera | Calibration File | Resolution | FOV (`H × V`) | RMS / Std | Calibrated Pose |
|---|---|---|---:|---:|---|
| **`top` (front)** | `intrinsics_top_640x480.yaml`, `extrinsics.yaml` | `640 × 480` | `93.44° × 77.10°` | `0.20 px` / `0.13 mm` | `x = 451.9 mm`, `y = -24.3 mm`, `z = 385.4 mm`, pitch **`47.2°` down** (`45.0°` rel. to tablet plane) |
| **`wrist`** | `intrinsics_wrist_640x480.yaml`, `extrinsics.yaml` | `640 × 480` | `93.17° × 76.86°` | `0.13 px` / `7.55 mm` | In `Gripper_Base`: `(5.6, 30.6, 69.7) mm`, pitch **`26.0°` down toward jaws** |

---

## 3. Running MuJoCo Simulation & Benchmarks

### Oracle Physics & Camera Verification

```bash
# Default BOM preset (Logitech C270 front h=30cm, d=50cm, 45deg + Innomaker wrist)
uv run python -m elrobot_sim.eval_elrobot --test-oracle

# Exact Real-Hardware Calibrated Rig (loads camera_calibration/results/*.yaml directly!)
uv run python -m elrobot_sim.eval_elrobot --test-oracle --use-real-calib
```

### VLM Benchmark Suite (Simple / Hard / OOD — 9 Tasks)

```bash
uv run python -m elrobot_sim.eval_elrobot \
  --backend gemini --model gemini-4-hydrogen --label gemini_4_hydrogen --suite all
```

- Verified `gemini-4-hydrogen`: **`8/9` (`100%` Simple 3/3, `100%` OOD 3/3, Hard 2/3, avg score `0.94`, `$0.88`)**.
- Zero-shot cross-embodiment transfer from Panda-trained `Qwen3.5-2B` v2: physically grasped, lifted, and placed 3 cm cube (`blue_to_purple` `score=0.50`, `4.7 cm`).
