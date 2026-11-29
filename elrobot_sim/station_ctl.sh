#!/usr/bin/env bash
# Helper to launch NormaCore Station and check or run ElRobot camera/hand-eye calibration.
#
# Usage:
#   ./elrobot_sim/station_ctl.sh start                  # Start NormaCore Station on :8889
#   ./elrobot_sim/station_ctl.sh check                  # Check Station, saved calibration YAMLs & live cameras/servos
#   ./elrobot_sim/station_ctl.sh handeye                # Re-run interactive hand-eye (top + wrist) calibration
#   ./elrobot_sim/station_ctl.sh intrinsics [top|wrist] # Re-run interactive camera intrinsics calibration
#   ./elrobot_sim/station_ctl.sh home                   # Move real ElRobot arm smoothly to HOME pose

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CALIB_DIR="${SCRIPT_DIR}/camera_calibration"
CALIB_PY="${CALIB_DIR}/.venv/bin/python"
RESULTS_DIR="${CALIB_DIR}/results"

ensure_venv() {
  if [ ! -x "${CALIB_PY}" ]; then
    echo "[station_ctl] Setting up camera_calibration .venv via uv sync..."
    (cd "${CALIB_DIR}" && uv sync)
  fi
}

check_station_port() {
  if ! nc -z 127.0.0.1 8889 2>/dev/null; then
    echo "[station_ctl] ERROR: NormaCore Station is NOT listening on localhost:8889."
    echo "  Start it in another terminal first:"
    echo "    ./elrobot_sim/station_ctl.sh start"
    exit 1
  fi
}

cmd="${1:-help}"
shift || true

case "${cmd}" in
  start)
    cd "${SCRIPT_DIR}"
    if [ ! -x "./station/station" ]; then
      echo "[station_ctl] ERROR: ./elrobot_sim/station/station binary not found."
      echo "  See elrobot_sim/README.md for download/build instructions."
      exit 1
    fi
    if [ ! -f "./station.yaml" ]; then
      echo "[station_ctl] station.yaml not found; copying from station.yaml.example..."
      cp ./station.yaml.example ./station.yaml
    fi
    echo "[station_ctl] Starting NormaCore Station (UI: http://localhost:8889 | WS: ws://localhost:8889/api)..."
    exec ./station/station --config station.yaml --web
    ;;

  check)
    ensure_venv
    echo "=== 1. Saved Calibration Files (${RESULTS_DIR}) ==="
    for f in intrinsics_top_640x480.yaml intrinsics_wrist_640x480.yaml extrinsics.yaml; do
      if [ -f "${RESULTS_DIR}/${f}" ]; then
        echo "  [OK]      ${f} ($(stat -f '%Sm' -t '%Y-%m-%d %H:%M' "${RESULTS_DIR}/${f}"))"
      else
        echo "  [MISSING] ${f}"
      fi
    done

    echo ""
    echo "=== 2. Saved Extrinsics Summary ==="
    if [ -f "${RESULTS_DIR}/extrinsics.yaml" ]; then
      "${CALIB_PY}" - "${RESULTS_DIR}/extrinsics.yaml" <<'PYEOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
for k in ("top", "wrist"):
    if k in d:
        info = d[k]
        print(f"  {k:5s}: pos_m={info.get('t_m') or info.get('translation_m')} | rpy_deg={info.get('rpy_deg')} | rms={info.get('reproj_rms_px') or info.get('rms_mm')}")
PYEOF
    fi

    echo ""
    echo "=== 3. Live NormaCore Station Check (ST3215 servos + top/wrist cameras) ==="
    check_station_port
    (cd "${CALIB_DIR}" && "${CALIB_PY}" calibrate.py list)
    echo ""
    echo "[station_ctl] Fresh camera previews saved under elrobot_sim/camera_calibration/previews/"
    ;;

  handeye)
    ensure_venv
    check_station_port
    WRIST_ID="$("${CALIB_PY}" - "${RESULTS_DIR}/extrinsics.yaml" <<'PYEOF'
import sys, yaml
from pathlib import Path
p = Path(sys.argv[1])
print(yaml.safe_load(p.read_text()).get("wrist_camera_id", "1") if p.exists() else "1")
PYEOF
)"
    TOP_ID="$("${CALIB_PY}" - "${RESULTS_DIR}/extrinsics.yaml" <<'PYEOF'
import sys, yaml
from pathlib import Path
p = Path(sys.argv[1])
print(yaml.safe_load(p.read_text()).get("top_camera_id", "0") if p.exists() else "0")
PYEOF
)"
    echo "[station_ctl] Launching interactive Hand-Eye calibration (wrist=${WRIST_ID}, top=${TOP_ID})..."
    cd "${CALIB_DIR}"
    exec "${CALIB_PY}" calibrate.py handeye \
      --wrist "${WRIST_ID}" \
      --top "${TOP_ID}" \
      --wrist-intrinsics results/intrinsics_wrist_640x480.yaml \
      --top-intrinsics results/intrinsics_top_640x480.yaml \
      "$@"
    ;;

  intrinsics)
    ensure_venv
    check_station_port
    cam_name="${1:-top}"
    shift || true
    CAM_ID="$("${CALIB_PY}" - "${RESULTS_DIR}/extrinsics.yaml" "${cam_name}" <<'PYEOF'
import sys, yaml
from pathlib import Path
p = Path(sys.argv[1])
name = sys.argv[2]
if p.exists():
    d = yaml.safe_load(p.read_text())
    key = "top_camera_id" if name == "top" else "wrist_camera_id"
    print(d.get(key, "0" if name == "top" else "1"))
else:
    print("0" if name == "top" else "1")
PYEOF
)"
    echo "[station_ctl] Launching interactive Intrinsics calibration for '${cam_name}' (cam=${CAM_ID})..."
    cd "${CALIB_DIR}"
    exec "${CALIB_PY}" calibrate.py intrinsics --source station --camera "${CAM_ID}" --name "${cam_name}" "$@"
    ;;

  home)
    ensure_venv
    check_station_port
    echo "[station_ctl] Moving real ElRobot arm smoothly to HOME pose..."
    cd "${REPO_ROOT}"
    exec "${CALIB_PY}" -u elrobot_sim/real_elrobot.py --home-only "$@"
    ;;

  *)
    cat <<'USAGE'
NormaCore Station & ElRobot Calibration Control

Usage:
  ./elrobot_sim/station_ctl.sh start                  Start NormaCore Station on ws://localhost:8889/api
  ./elrobot_sim/station_ctl.sh check                  Verify saved calibration YAMLs + live servos & cameras
  ./elrobot_sim/station_ctl.sh handeye                Re-run interactive hand-eye calibration (top + wrist)
  ./elrobot_sim/station_ctl.sh intrinsics [top|wrist] Re-run interactive camera intrinsics calibration
  ./elrobot_sim/station_ctl.sh home                   Smoothly lift arm to HOME pose (motor check)
USAGE
    ;;
esac
