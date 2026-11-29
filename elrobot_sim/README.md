# NormaCore ElRobot (7+1 DOF) — MuJoCo Sim, Station & Real Camera Calibration (`elrobot_sim/`)

Self-contained sim-to-real workspace for the **NormaCore ElRobot (7+1 DOF)** Follower arm:
- **MuJoCo Simulation** built from the official `norma-core/norma-core` URDF + STL meshes (`assets/elrobot/`), styled matte-black on a wood-grain tabletop, exposing the exact zero-leakage tool interface (`look_at_scene`, `look_overhead`, `look_wrist`, `get_fk_state`, `project_image_point`, `move_to`, `rotate_gripper`, `set_gripper`, `done`) with random cube yaw rotation (`[-45°, +45°]`).
- **Real-Hardware Controller** (`real_elrobot.py`) speaking directly to NormaCore Station (`ws://localhost:8889/api`) with calibrated undistorted pinhole projection, 7-DOF DLS IK (`rotate_gripper` vertical yaw + sub-mm grasp accuracy), workspace geofence, gentle ST3215 servo interpolation, and dual-camera MP4 recording.
- **NormaCore Station Config Template** (`station.yaml.example`) + installation guide for live hardware streaming (ST3215 servos + USB UVC cameras over WebSocket `ws://localhost:8889/api`).
- **Real-Hardware Camera Intrinsics & Hand-Eye Calibration** (`camera_calibration/`) including printable ChArUco (`7×5`) & chessboard (`8×6`) boards (`camera_calibration/boards/`). Local machine configs (`station.yaml`, `camera_calibration/results/`, `camera_calibration/previews/`) are gitignored so the repository stays data-free.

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
cp station.yaml.example station.yaml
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

### 4. Running on Real Physical ElRobot Hardware (`real_elrobot.py`)

With NormaCore Station running (`ws://localhost:8889/api`) and calibrated `camera_calibration/results/*.yaml` on disk:

```bash
# Move smoothly to HOME pose (verifies all 8 calibrated ST3215 servos)
elrobot_sim/camera_calibration/.venv/bin/python -u elrobot_sim/real_elrobot.py --home-only

# Run Gemini 4 Hydrogen on a real manipulation task with dual-camera MP4 recording
elrobot_sim/camera_calibration/.venv/bin/python -u elrobot_sim/real_elrobot.py \
  --model gemini-4-hydrogen \
  --max-steps 24 \
  --task "Pick up the orange cube and stack it on top of the blue cube, then lift clear and verify with look_at_scene()." \
  --video-out elrobot_sim/renders/videos/real_stack.mp4
```

### 5. Running MuJoCo Simulation & Benchmarks

```bash
# Oracle physics & camera verification (auto-uses camera_calibration/results/ if present, else BOM preset)
uv run python -m elrobot_sim.eval_elrobot --test-oracle

# Full 9-task rotated-cube benchmark (Simple 3 + Hard 3 + OOD 3)
uv run python -m elrobot_sim.eval_elrobot \
  --backend gemini --model gemini-4-hydrogen --label gemini_4_hydrogen --suite all --record-video
```
