"""Real-hardware Gemini visual tool-calling agent for NormaCore ElRobot (7+1 DOF).

Connects to a live NormaCore Station (`ws://localhost:8889/api`), streams both
calibrated 640x480 cameras (top + wrist) and live ST3215 servo telemetry,
projects pixels via exact calibrated intrinsics/extrinsics (`cv2.undistortPoints`),
solves 7-DOF Damped Least-Squares IK directly on `ElRobotFK`, and moves the real
arm smoothly with strict physical safety limits and side-by-side MP4 recording.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from websockets.asyncio.client import connect

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CALIB_DIR = Path(__file__).resolve().parent / "camera_calibration"
FALLBACK_CALIB_DIR = Path("/Users/evgeniichubar/ws/normatest/camera_calibration")
CALIB_PKG_DIR = LOCAL_CALIB_DIR if (LOCAL_CALIB_DIR / "station_bridge.py").exists() else FALLBACK_CALIB_DIR
if str(CALIB_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(CALIB_PKG_DIR))

from elrobot_fk import (  # noqa: E402
    ELROBOT_MOTOR_IDS,
    JOINT_DIRECTIONS,
    STEPS_PER_REV,
    BusSnapshot,
    ElRobotFK,
    arc_length,
)
from proto_gen import commands_pb2, drivers_pb2, normfs_pb2, st3215_pb2  # noqa: E402
from station_bridge import StationBridge  # noqa: E402

# Safety workspace bounds (meters, World frame: origin on joint-1 yaw axis at table level)
# Strictly inside the black desk surface, well clear of table edge and jam jar.
SAFE_BOUNDS_LO = np.array([0.13, -0.14, 0.014], dtype=np.float64)
SAFE_BOUNDS_HI = np.array([0.30, 0.14, 0.18], dtype=np.float64)

# Gentle ST3215 motion profile
DEFAULT_ACC = 24
DEFAULT_SPEED_STEPS_S = 450
GRIPPER_TORQUE_LIMIT = 520  # ~52% of max (1000) for safe firm cube grasp
INTERP_MAX_STEP_RAD = 0.07  # max joint delta per interpolation tick
INTERP_HZ = 20.0

# Gripper joint-8 target angles (URDF range [0.0, 2.20] rad, JOINT_DIRECTIONS[7] = -1)
# Verified on real hardware: higher steps -> angle->0.0 -> OPEN; lower steps -> angle->2.20 -> CLOSED
GRIPPER_OPEN_RAD = 0.15
GRIPPER_CLOSE_RAD = 2.05

# Natural upright posture for 7-DOF null-space regularization (sub-mm across z=0.014..0.18m)
Q_NOM = np.array([0.0, 0.15, -0.15, 0.10, 0.0, 1.35, 0.0], dtype=np.float64)

# Safe API allowlists (Aikido SSRF protection)
ALLOWED_API_HOSTS = frozenset({"generativelanguage.googleapis.com"})
ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")

# Exact ElRobot v4 prompt matching Distil Labs fine-tuned Qwen3.5-4B v4 (MLX 8-bit / 4-bit / FP16)
DISTIL_ELROBOT_SYSTEM_PROMPT = """You are a robotic manipulation agent controlling a 7+1 DOF NormaCore ElRobot arm in MuJoCo via tools.
You receive ONE camera image per step (640x480) plus exact forward kinematics (FK), your previous memory JSON, and recent tool history.

COORDINATE CONVENTIONS (IMPORTANT):
- World coordinates are in meters relative to robot base (0, 0, 0): x in [0.13, 0.34], y in [-0.17, 0.17], z in [0.012, 0.22].
- Cubes are 3.0 cm wide (table cube center z = 0.015 m; 2nd-level stacked cube center z = 0.045 m; 3rd-level cube center z = 0.075 m).
- Target pads lie flat on the table at z = 0.00 m (5.6 cm square).
- To grasp a cube reliably (NOTE: cubes may be rotated randomly on the table!):
  1) Ensure gripper is open: set_gripper(state="open").
  2) Move above the cube: move_to(x, y, z=0.11) and inspect its orientation in the wrist camera!
  3) If the cube's sides are angled/rotated relative to the parallel jaws (jaws open left-right in the wrist view), call `rotate_gripper(yaw_deg)` (`yaw_deg` in [-90, +90], CCW viewed from above) to align the jaws flat against two parallel faces of the cube (NOT across diagonal corners!). The chosen `yaw_deg` persists across subsequent `move_to()` calls.
  4) Descend to cube height: move_to(x, y, z=0.017) for a table cube, OR z=0.047 for a 2nd-level stacked cube!
  5) Close gripper: set_gripper(state="close").
  6) Lift clear: move_to(x, y, z=0.14).
  7) Optionally call `rotate_gripper(yaw_deg=0)` (or match the base cube's yaw) before placing/stacking cleanly!
- To place a cube on a target pad or table spot:
  1) Move above target: move_to(tx, ty, z=0.14).
  2) Lower gently: move_to(tx, ty, z=0.024).
  3) Release: set_gripper(state="open").
  4) Lift clear: move_to(tx, ty, z=0.15).
- To STACK a cube stably on top of another cube (level 2):
  1) Move above base cube: move_to(bx, by, z=0.14).
  2) Lower directly over base cube: move_to(bx, by, z=0.052).
  3) Release: set_gripper(state="open").
  4) Lift straight up: move_to(bx, by, z=0.17).
- To STACK a 3rd cube on top of a 2-cube tower (level 3):
  1) Move above tower: move_to(bx, by, z=0.17).
  2) Lower directly over tower: move_to(bx, by, z=0.082).
  3) Release: set_gripper(state="open").
  4) Lift straight up: move_to(bx, by, z=0.20).
- Camera axes:
  * In FRONT camera (Logitech C270, height 30 cm, 50 cm from base, 45 deg down): left is -y, right is +y, up/far is -x (toward robot base), down/close is +x.
  * In WRIST camera (Innomaker U20CAM-1080P between the parallel jaws): top is +x, bottom is -x, left is +y, right is -y.
  * ALWAYS call `project_image_point(u, v, plane_z)` with normalized pixel coordinates u in [0,1] (0=left, 1=right) and v in [0,1] (0=top, 1=bottom) on the CURRENT image to get exact world (x, y) via forward kinematics!

AVAILABLE TOOLS:
1. look_at_scene() -> {}
2. look_overhead(x, y, z) -> {"x": float, "y": float, "z": float}
3. look_wrist() -> {}
4. get_fk_state() -> {}
5. project_image_point(u, v, plane_z) -> {"u": float, "v": float, "plane_z": float}
6. move_to(x, y, z) -> {"x": float, "y": float, "z": float}
7. rotate_gripper(yaw_deg) -> {"yaw_deg": float}  # vertical-axis wrist yaw in [-90, +90] deg (CCW from above)
8. set_gripper(state) -> {"state": "open" | "close"}
9. done(reason) -> {"reason": str}

RESPONSE FORMAT:
Output ONLY a single valid JSON object (no markdown fences, no extra text):
{
  "thought": "brief reasoning about what you see and next subgoal",
  "memory": {"note": "concise state and known world coords (<= 30 words)"},
  "tool": "one of the 9 tool names above",
  "args": {}
}"""

SYSTEM_PROMPT = """You are an expert vision-based robotic manipulation agent controlling a REAL physical 7-DOF NormaCore ElRobot arm with a parallel-jaw gripper and two calibrated 640x480 cameras:
1. A fixed top/front table camera (`look_at_scene`).
2. A gripper-mounted wrist camera (`look_wrist`, `look_overhead`).

Respond with ONLY a single valid JSON object (no markdown fences, no extra prose):
{"thought": "...", "tool": "<tool_name>", "args": {...}}

Available tools:
- look_at_scene(): Capture the fixed top table camera (640x480).
- look_wrist(): Capture the gripper wrist camera (640x480).
- look_overhead(x, y, z): Move wrist above (x, y, z) (z in [0.12, 0.17]) and capture a close top-down wrist view.
- get_fk_state(): Return live TCP position [x, y, z] in meters, gripper state, and safe workspace bounds.
- project_image_point(u, v, plane_z): Project normalized pixel (u, v) in [0, 1] x [0, 1] from the MOST RECENTLY VIEWED camera onto horizontal plane z=plane_z (meters). u=0 is left, u=1 is right; v=0 is top, v=1 is bottom.
- move_to(x, y, z): Smoothly move the gripper jaw tips (TCP) to (x, y, z) meters. Safe bounds: x in [0.13, 0.30], y in [-0.14, 0.14], z in [0.014, 0.18].
- rotate_gripper(yaw_deg): Rotate the gripper around the vertical axis to `yaw_deg` in [-90, +90] degrees (CCW viewed from above) to align the parallel jaws flat with a rotated cube! Persists across subsequent `move_to()` calls and returns a fresh wrist camera image.
- set_gripper(state): "open" or "close".
- done(summary): Call ONLY after visually verifying the task is complete!

CRITICAL REAL-ROBOT TIPS:
- The cubes on the black table are ~3.0 cm tall (`cube_half = 0.015 m`) and may be rotated at any angle!
- ALWAYS locate the target cube first using `look_at_scene()` -> `project_image_point(u, v, plane_z=0.015)` (aim at the visual center of the cube, slightly below the top face center so it hits the cube body center at z=0.015m).
- BEFORE descending to grasp, ALWAYS:
  1. `set_gripper(state="open")`
  2. `move_to(x, y, z=0.11)` directly above the projected cube coordinates
  3. `look_wrist()` to visually refine the exact cube center and check if the cube is rotated!
  4. If the cube edges are angled relative to the jaws, call `rotate_gripper(yaw_deg)` until the jaws align flat with two opposite faces of the cube!
  5. Re-project from the wrist image with `project_image_point(u, v, plane_z=0.015)` for millimeter alignment.
  6. Descend smoothly to `move_to(x, y, z=0.018)` (safe grasp height around cube midpoint).
  7. `set_gripper(state="close")`.
  8. Lift smoothly to `move_to(x, y, z=0.12)` and call `look_at_scene()` to VERIFY before calling `done()`!
- If the cube was missed, open gripper, lift to z=0.14, re-check with `look_wrist()`, and re-grasp cleanly.
"""


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _safe_gemini_post(model: str, payload: dict[str, Any], api_key: str, timeout: int = 120) -> dict[str, Any]:
    if not _SAFE_MODEL_RE.match(model) or ".." in model:
        raise ValueError(f"Invalid model identifier: {model!r}")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_API_HOSTS:
        raise ValueError(f"Blocked non-allowlisted host: {parsed.hostname!r}")
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
        return json.loads(resp.read().decode("utf-8"))


def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            raise ValueError(f"No JSON object found in response: {text[:300]!r}")
        return json.loads(m.group(0))


def _angle_to_steps(idx: int, angle_rad: float, lower: float, upper: float, rmin: int, rmax: int) -> int:
    a = float(np.clip(angle_rad, lower, upper))
    span = upper - lower
    p = (upper - a) / span if JOINT_DIRECTIONS[idx] < 0 else (a - lower) / span
    p = float(np.clip(p, 0.0, 1.0))
    length = arc_length(rmin, rmax)
    return int(round((rmin + p * length) % STEPS_PER_REV))


class StationCommandSender:
    """Dedicated persistent WebSocket writer to NormaCore Station `commands` queue."""

    def __init__(self, url: str = "ws://localhost:8889/api") -> None:
        self.url = url
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ws: Any = None
        self._write_id = 1
        self._connected = False
        self._run_coro(self._connect())

    def _run_coro(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=10.0)

    async def _connect(self) -> None:
        self._ws = await connect(self.url, max_size=32 * 1024 * 1024)
        req = normfs_pb2.ClientRequest()
        req.setup.version = 1
        await self._ws.send(req.SerializeToString())
        while True:
            resp = normfs_pb2.ServerResponse.FromString(await asyncio.wait_for(self._ws.recv(), 5.0))
            if resp.HasField("setup"):
                break
        self._connected = True

    async def _send_st3215_async(self, st_cmd: st3215_pb2.Command) -> int:
        if self._ws is None:
            await self._connect()
        pack = commands_pb2.StationCommandsPack()
        pack.pack_id = uuid.uuid4().bytes
        dc = pack.commands.add()
        dc.command_id = uuid.uuid4().bytes
        dc.type = drivers_pb2.STC_ST3215_COMMAND
        dc.body = st_cmd.SerializeToString()

        wid = self._write_id
        self._write_id += 1
        req = normfs_pb2.ClientRequest()
        req.write.write_id = wid
        req.write.queue_id = "commands"
        req.write.packets.append(pack.SerializeToString())
        await self._ws.send(req.SerializeToString())
        while True:
            resp = normfs_pb2.ServerResponse.FromString(await asyncio.wait_for(self._ws.recv(), 5.0))
            if resp.HasField("write") and resp.write.write_id == wid:
                return int(resp.write.result)

    def sync_write(self, bus_serial: str, address: int, motor_values: list[tuple[int, bytes]]) -> int:
        cmd = st3215_pb2.Command(target_bus_serial=bus_serial)
        cmd.sync_write.address = address
        for mid, val in motor_values:
            mw = cmd.sync_write.motors.add()
            mw.motor_id = mid
            mw.value = val
        return int(self._run_coro(self._send_st3215_async(cmd)))

    def write_single(self, bus_serial: str, motor_id: int, address: int, value: bytes) -> int:
        cmd = st3215_pb2.Command(target_bus_serial=bus_serial)
        cmd.write.motor_id = motor_id
        cmd.write.address = address
        cmd.write.value = value
        return int(self._run_coro(self._send_st3215_async(cmd)))

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._run_coro(self._ws.close())
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=2.0)


class RealElRobotEnv:
    """Calibrated real-hardware tool environment for NormaCore ElRobot."""

    def __init__(
        self,
        station_url: str = "ws://localhost:8889/api",
        calib_dir: Path | None = None,
        dry_run: bool = False,
        record_video: bool = True,
    ) -> None:
        self.station_url = station_url
        self.dry_run = dry_run
        self.calib_dir = calib_dir or (CALIB_PKG_DIR / "results")
        self.fk = ElRobotFK(CALIB_PKG_DIR / "elrobot_follower.urdf")

        # Load calibrated intrinsics & extrinsics
        ext = yaml.safe_load((self.calib_dir / "extrinsics.yaml").read_text(encoding="utf-8"))
        top_intr = yaml.safe_load((self.calib_dir / "intrinsics_top_640x480.yaml").read_text(encoding="utf-8"))
        wrist_intr = yaml.safe_load((self.calib_dir / "intrinsics_wrist_640x480.yaml").read_text(encoding="utf-8"))

        self.top_cam_uid = str(ext["top_camera_id"])
        self.wrist_cam_uid = str(ext["wrist_camera_id"])
        self.T_world_to_top = np.asarray(ext["top_camera"]["T_world_to_cam"], dtype=np.float64)
        self.T_grip_to_wrist = np.asarray(ext["wrist_camera"]["T_gripper_base_to_cam"], dtype=np.float64)

        self.K_top = np.asarray(top_intr["camera_matrix"], dtype=np.float64)
        self.dist_top = np.asarray(top_intr["dist_coeffs"], dtype=np.float64)
        self.K_wrist = np.asarray(wrist_intr["camera_matrix"], dtype=np.float64)
        self.dist_wrist = np.asarray(wrist_intr["dist_coeffs"], dtype=np.float64)

        # Start telemetry + camera bridge
        self.bridge = StationBridge(url=station_url, subscribe_cameras=True)
        self.bridge.start()
        if not self.bridge.wait_connected(timeout=6.0):
            raise RuntimeError(f"Could not connect to NormaCore Station at {station_url}")

        # Wait for motors and both cameras (auto-remaps MacBook Thunderbolt hub prefix 0x1.. vs 0x2..)
        def _resolve_uid(saved_uid: str, live_uids: set[str]) -> str | None:
            if saved_uid in live_uids:
                return saved_uid
            # Match by hub-port + USB VID/PID suffix (drops top hex nibble that changes per MacBook USB-C port)
            suffix = saved_uid[4:] if saved_uid.startswith("0x") and len(saved_uid) > 6 else saved_uid
            matches = [u for u in live_uids if u.endswith(suffix)]
            return matches[0] if len(matches) == 1 else None

        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            buses, _ = self.bridge.get_buses()
            cams = self.bridge.get_cameras()
            uids = {c.unique_id for c in cams.values()}
            r_top = _resolve_uid(self.top_cam_uid, uids)
            r_wrist = _resolve_uid(self.wrist_cam_uid, uids)
            if buses and r_top and r_wrist:
                if r_top != self.top_cam_uid or r_wrist != self.wrist_cam_uid:
                    print(f"[RealElRobot] Auto-remapped USB camera port: top={r_top}, wrist={r_wrist}", flush=True)
                self.top_cam_uid = r_top
                self.wrist_cam_uid = r_wrist
                break
            time.sleep(0.1)

        buses, _ = self.bridge.get_buses()
        if not buses:
            raise RuntimeError("No ST3215 motor bus received from Station")
        self.bus_serial = buses[0].serial
        uncal = self.fk.uncalibrated_motors(buses[0])
        if uncal:
            raise RuntimeError(f"Uncalibrated motors on bus {self.bus_serial}: {uncal}")

        self.sender = None if dry_run else StationCommandSender(station_url)
        self._last_camera = "top"
        self._last_image_bgr: np.ndarray | None = None
        self._gripper_state = "open"
        self._gripper_yaw_deg = 0.0
        self._overlay_text = "INIT"

        # Background video capture thread (12 fps) + synchronized live Gradium audio events
        self._video_fps: int = 12
        self._video_frames: list[np.ndarray] = []
        self._audio_events: list[tuple[float, Path, str]] = []
        self._voice_banner: str = ""
        self._voice_banner_until: float = 0.0
        self._video_stop = threading.Event()
        self._video_thread: threading.Thread | None = None
        if record_video:
            self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
            self._video_thread.start()

    def record_audio_event(self, wav_path: Path, spoken_text: str) -> None:
        """Record a live Gradium TTS clip synced to the exact current video frame timestamp."""
        t_vid = len(self._video_frames) / float(self._video_fps)
        self._audio_events.append((t_vid, Path(wav_path), spoken_text))
        self._voice_banner = spoken_text
        self._voice_banner_until = time.monotonic() + 4.5

    def _video_loop(self) -> None:
        while not self._video_stop.is_set():
            top = self._get_cam_frame(self.top_cam_uid)
            wrist = self._get_cam_frame(self.wrist_cam_uid)
            if top is not None and wrist is not None:
                if top.shape[:2] != (480, 640):
                    top = cv2.resize(top, (640, 480))
                if wrist.shape[:2] != (480, 640):
                    wrist = cv2.resize(wrist, (640, 480))
                canvas = np.ascontiguousarray(np.concatenate([top, wrist], axis=1), dtype=np.uint8)
                cv2.rectangle(canvas, (0, 0), (1280, 32), (18, 18, 18), -1)
                cv2.putText(
                    canvas,
                    f"REAL ELROBOT (7+1 DOF) | {self._overlay_text}",
                    (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                if self._voice_banner and time.monotonic() < self._voice_banner_until:
                    cv2.rectangle(canvas, (0, 444), (1280, 480), (12, 42, 62), -1)
                    cv2.putText(
                        canvas,
                        f"VOICE (2B + Gradium 31M): {self._voice_banner[:105]}",
                        (14, 468),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (210, 245, 255),
                        1,
                        cv2.LINE_AA,
                    )
                self._video_frames.append(canvas)
            self._video_stop.wait(1.0 / float(self._video_fps))

    def _mix_audio_events(self, total_video_s: float) -> Path | None:
        if not self._audio_events:
            return None
        from scipy.io import wavfile

        sr_out = 24000
        loaded: list[tuple[float, np.ndarray, int]] = []
        for t_s, wp, _txt in self._audio_events:
            if not wp.exists():
                continue
            sr, samples = wavfile.read(wp)
            sr_out = int(sr)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            if samples.dtype == np.int16:
                f = samples.astype(np.float32) / 32768.0
            elif samples.dtype == np.int32:
                f = samples.astype(np.float32) / 2147483648.0
            else:
                f = samples.astype(np.float32)
            loaded.append((t_s, f, sr_out))
        if not loaded:
            return None
        total_samples = int(math.ceil((total_video_s + 3.0) * sr_out))
        mix = np.zeros(total_samples, dtype=np.float32)
        cursor = 0.0
        for desired_t, audio, sr in loaded:
            start_s = max(desired_t, cursor)
            i0 = int(start_s * sr)
            i1 = min(total_samples, i0 + len(audio))
            if i0 < total_samples:
                mix[i0:i1] += audio[: i1 - i0]
                cursor = start_s + len(audio) / float(sr) + 0.15
        peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak > 0.92:
            mix = mix * (0.92 / peak)
        pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
        wav_out = Path("/tmp") / f"real_elrobot_voice_{int(time.time())}.wav"
        wavfile.write(wav_out, sr_out, pcm)
        return wav_out

    def save_video(self, out_path: Path, fps: int = 12) -> Path | None:
        self._video_stop.set()
        if self._video_thread is not None:
            self._video_thread.join(timeout=2.0)
        if not self._video_frames:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = self._video_frames[0].shape[:2]
        total_video_s = len(self._video_frames) / float(fps)
        mixed_wav = self._mix_audio_events(total_video_s)
        silent_path = out_path.with_name(out_path.stem + "_silent.mp4") if mixed_wav else out_path
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "22", "-movflags", "+faststart", str(silent_path),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if proc.stdin is None:
                raise RuntimeError("Failed to open ffmpeg stdin")
            for frame in self._video_frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            proc.stdin.close()
            rc = proc.wait(timeout=120)
            if rc != 0:
                err_txt = (proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else "")[-300:]
                raise RuntimeError(f"ffmpeg rc={rc}: {err_txt}")
        except Exception as exc:
            print(f"[save_video] ffmpeg failed ({exc}); falling back to OpenCV VideoWriter...", flush=True)
            vw = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            for frame in self._video_frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                vw.write(frame)
            vw.release()

        if mixed_wav is not None and mixed_wav.exists():
            mux_cmd = [
                "ffmpeg", "-y", "-i", str(silent_path), "-i", str(mixed_wav),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                "-movflags", "+faststart", str(out_path),
            ]
            subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            silent_path.unlink(missing_ok=True)
            mixed_wav.unlink(missing_ok=True)
            print(f"[save_video] Muxed {len(self._audio_events)} live Gradium Phonon 31M voice clips into MP4!", flush=True)
        return out_path

    def close(self) -> None:
        self._video_stop.set()
        if self._video_thread is not None:
            self._video_thread.join(timeout=2.0)
        if self.sender is not None:
            self.sender.close()
        self.bridge.stop()

    def _get_bus(self) -> BusSnapshot:
        buses, _ = self.bridge.get_buses()
        for b in buses:
            if b.serial == self.bus_serial:
                return b
        raise RuntimeError(f"Bus {self.bus_serial} not found")

    def _get_cam_frame(self, target_uid: str) -> np.ndarray | None:
        cams = self.bridge.get_cameras()
        for f in cams.values():
            if f.unique_id == target_uid:
                return f.image_bgr.copy()
        return None

    def get_live_angles(self) -> np.ndarray:
        return np.asarray(self.fk.bus_to_angles(self._get_bus()), dtype=np.float64)

    def enable_torque(self, enable: bool = True) -> None:
        if self.dry_run or self.sender is None:
            return
        bus = self._get_bus()
        if enable:
            # First set GoalPosition = PresentPosition so enabling torque causes ZERO jump!
            hold_vals = [
                (m.id, struct.pack("<BHHH", DEFAULT_ACC, m.steps, 0, DEFAULT_SPEED_STEPS_S))
                for m in bus.motors
            ]
            self.sender.sync_write(self.bus_serial, 0x29, hold_vals)
            # Gentle torque limit on gripper (motor 8)
            self.sender.write_single(self.bus_serial, 8, 0x30, struct.pack("<H", GRIPPER_TORQUE_LIMIT))
        vals = [(mid, bytes([1 if enable else 0])) for mid in ELROBOT_MOTOR_IDS]
        self.sender.sync_write(self.bus_serial, 0x28, vals)
        time.sleep(0.15)

    def _send_arm_and_gripper(self, q8: np.ndarray, speed: int = DEFAULT_SPEED_STEPS_S) -> None:
        if self.dry_run or self.sender is None:
            return
        bus = self._get_bus()
        motor_vals: list[tuple[int, bytes]] = []
        for idx, mid in enumerate(ELROBOT_MOTOR_IDS):
            m = bus.motor(mid)
            if m is None:
                continue
            lo, hi = self.fk.limits[idx]
            steps = _angle_to_steps(idx, float(q8[idx]), lo, hi, m.range_min, m.range_max)
            motor_vals.append((mid, struct.pack("<BHHH", DEFAULT_ACC, steps, 0, speed)))
        self.sender.sync_write(self.bus_serial, 0x29, motor_vals)

    def move_joints_smooth(self, target_q7: np.ndarray, gripper_rad: float | None = None, speed: int = DEFAULT_SPEED_STEPS_S) -> None:
        q_cur = self.get_live_angles()
        q_goal = q_cur.copy()
        q_goal[:7] = np.asarray(target_q7, dtype=np.float64)
        if gripper_rad is not None:
            q_goal[7] = float(gripper_rad)

        if self.dry_run:
            tcp = self.fk.fk_tcp_world(q_goal)[:3, 3]
            print(f"  [DRY-RUN] move_joints_smooth -> TCP={[round(x, 4) for x in tcp]} q_deg={[round(math.degrees(a), 1) for a in q_goal]}")
            return

        max_delta = float(np.max(np.abs(q_goal - q_cur)))
        n_steps = max(1, int(math.ceil(max_delta / INTERP_MAX_STEP_RAD)))
        dt = 1.0 / INTERP_HZ
        for i in range(1, n_steps + 1):
            alpha = i / n_steps
            # Smooth cosine ease-in-out
            s = 0.5 * (1.0 - math.cos(math.pi * alpha))
            q_interp = q_cur + s * (q_goal - q_cur)
            self._send_arm_and_gripper(q_interp, speed=speed)
            time.sleep(dt)
        # Wait for servos to settle cleanly
        t_settle = time.monotonic()
        while time.monotonic() - t_settle < 3.0:
            live = self.get_live_angles()
            if float(np.max(np.abs(live[:7] - q_goal[:7]))) < 0.028:
                break
            time.sleep(0.05)
        time.sleep(0.25)

    # ------------------------------------------------------------------
    # Pure-NumPy 7-DOF Damped Least-Squares IK on exact ElRobotFK
    # ------------------------------------------------------------------

    def solve_ik(
        self,
        target_xyz: np.ndarray,
        q_init: np.ndarray | None = None,
        yaw_deg: float | None = None,
        max_iters: int = 160,
        damping: float = 0.030,
    ) -> tuple[np.ndarray, float, float]:
        lo = np.array([self.fk.limits[i][0] for i in range(7)], dtype=np.float64)
        hi = np.array([self.fk.limits[i][1] for i in range(7)], dtype=np.float64)
        target_xyz = np.asarray(target_xyz, dtype=np.float64)

        az = math.atan2(target_xyz[1], max(0.05, target_xyz[0]))
        q_pref = Q_NOM.copy()
        q_pref[0] = float(np.clip(az, lo[0], hi[0]))

        # Vertical (0 deg) for grasps/placements <= 8cm; smoothly pitch forward above 8cm
        # so rev_motor_06 (+101 deg limit) stays well inside limits while lifting cleanly.
        des_pitch_deg = 0.0 if target_xyz[2] <= 0.08 else min(36.0, (target_xyz[2] - 0.08) * 400.0)
        th = math.radians(des_pitch_deg)
        f_des = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), -math.cos(th)])

        # Align wrist camera +Z side along world yaw_deg (CCW from above), projected orthogonal to f_des
        yaw_c = float(np.clip(self._gripper_yaw_deg if yaw_deg is None else yaw_deg, -90.0, 90.0))
        yaw_rad = math.radians(yaw_c)
        c_world = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
        c_des = c_world - float(np.dot(c_world, f_des)) * f_des
        c_norm = float(np.linalg.norm(c_des))
        if c_norm > 1e-6:
            c_des = c_des / c_norm
        else:
            c_des = np.array([math.cos(th) * math.cos(az), math.cos(th) * math.sin(az), math.sin(th)])
        w_ori = 0.22 if target_xyz[2] <= 0.08 else 0.10

        seeds = [q_pref.copy()]
        if q_init is not None:
            seeds.insert(0, np.clip(np.asarray(q_init[:7], dtype=np.float64).copy(), lo, hi))

        eps = 1e-4
        best_q = q_pref.copy()
        best_cost = 1e9
        best_pos_err = 1e9
        best_tilt_deg = 180.0

        for seed in seeds:
            q = seed.copy()
            q8 = np.zeros(8, dtype=np.float64)
            for _ in range(max_iters):
                q8[:7] = q
                T = self.fk.fk_tcp_world(q8)
                pos = T[:3, 3]
                R = T[:3, :3]

                err_pos = target_xyz - pos
                err_down = np.cross(R[:, 1], f_des)
                err_yaw = np.cross(R[:, 2], c_des)
                err_ori = err_down + 0.55 * err_yaw

                if float(np.linalg.norm(err_pos)) < 1.0e-3 and float(np.linalg.norm(err_down)) < 0.025 and float(np.linalg.norm(err_yaw)) < 0.03:
                    break

                jp = np.zeros((3, 7), dtype=np.float64)
                jr = np.zeros((3, 7), dtype=np.float64)
                for j in range(7):
                    q_pert = q8.copy()
                    q_pert[j] += eps
                    Tp = self.fk.fk_tcp_world(q_pert)
                    jp[:, j] = (Tp[:3, 3] - pos) / eps
                    dR = Tp[:3, :3] @ R.T
                    jr[:, j] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2.0 * eps)

                J = np.vstack([jp, w_ori * jr])
                e = np.concatenate([err_pos, w_ori * err_ori])
                j_pinv = J.T @ np.linalg.inv(J @ J.T + (damping**2) * np.eye(6))
                null_proj = np.eye(7) - j_pinv @ J
                q_pref_iter = q_pref.copy()
                q_pref_iter[6] = q[6]
                dq = j_pinv @ e + 0.05 * (null_proj @ (q_pref_iter - q))
                dq = np.clip(dq, -0.25, 0.25)
                q = np.clip(q + dq, lo, hi)

            q8[:7] = q
            T = self.fk.fk_tcp_world(q8)
            pos_err = float(np.linalg.norm(target_xyz - T[:3, 3]))
            cos_err = float(np.clip(np.dot(T[:3, 1], f_des), -1.0, 1.0))
            ori_err_deg = math.degrees(math.acos(cos_err))
            posture_pen = float(np.linalg.norm(q - q_pref))
            cost = pos_err * 100.0 + ori_err_deg * 0.1 + posture_pen * 0.05
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()
                best_pos_err = pos_err
                best_tilt_deg = ori_err_deg

        return best_q, best_pos_err, best_tilt_deg

    def move_to_home(self) -> dict[str, Any]:
        """Bring the real arm safely up to clean home pose above the cubes."""
        self._overlay_text = "Moving to HOME pose"
        return self.move_to(0.18, 0.0, 0.14, open_first=True)

    # ------------------------------------------------------------------
    # Agent Tools (identical semantics to MuJoCo sim_tools)
    # ------------------------------------------------------------------

    def _bgr_to_png_bytes(self, img_bgr: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:
            raise RuntimeError("Failed to PNG-encode camera frame")
        return bytes(buf)

    def _bgr_to_jpg_bytes(self, img_bgr: np.ndarray, quality: int = 85) -> bytes:
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode camera frame")
        return bytes(buf)

    def look_at_scene(self) -> tuple[dict[str, Any], bytes]:
        self._overlay_text = "look_at_scene()"
        time.sleep(0.15)
        frame = self._get_cam_frame(self.top_cam_uid)
        if frame is None:
            raise RuntimeError("Top camera frame unavailable")
        self._last_camera = "top"
        self._last_image_bgr = frame
        return {"camera": "top", "width": frame.shape[1], "height": frame.shape[0]}, self._bgr_to_png_bytes(frame)

    def look_wrist(self) -> tuple[dict[str, Any], bytes]:
        self._overlay_text = "look_wrist()"
        time.sleep(0.15)
        frame = self._get_cam_frame(self.wrist_cam_uid)
        if frame is None:
            raise RuntimeError("Wrist camera frame unavailable")
        self._last_camera = "wrist"
        self._last_image_bgr = frame
        return {"camera": "wrist", "width": frame.shape[1], "height": frame.shape[0]}, self._bgr_to_png_bytes(frame)

    def look_overhead(self, x: float = 0.18, y: float = 0.0, z: float = 0.14) -> tuple[dict[str, Any], bytes]:
        z_safe = float(np.clip(z, 0.12, SAFE_BOUNDS_HI[2]))
        self._overlay_text = f"look_overhead({x:.3f}, {y:.3f}, {z_safe:.3f})"
        self.move_to(x, y, z_safe)
        res, img = self.look_wrist()
        res["tcp_xyz"] = self.get_fk_state()["tcp_xyz"]
        return res, img

    def get_fk_state(self) -> dict[str, Any]:
        q = self.get_live_angles()
        T_tcp = self.fk.fk_tcp_world(q)
        tcp = T_tcp[:3, 3]
        return {
            "tcp_xyz": [round(float(v), 4) for v in tcp],
            "gripper_yaw_deg": round(float(self._gripper_yaw_deg), 1),
            "joint_deg": [round(math.degrees(float(a)), 1) for a in q],
            "gripper_state": self._gripper_state,
            "workspace_lo": [round(float(v), 3) for v in SAFE_BOUNDS_LO],
            "workspace_hi": [round(float(v), 3) for v in SAFE_BOUNDS_HI],
        }

    def project_image_point(self, u: float, v: float, plane_z: float = 0.015) -> dict[str, Any]:
        """Undistorted calibrated pinhole ray-plane intersection using live FK."""
        u_c = float(np.clip(u, 0.0, 1.0))
        v_c = float(np.clip(v, 0.0, 1.0))
        px = u_c * 640.0
        py = v_c * 480.0

        if self._last_camera == "top":
            K, dist = self.K_top, self.dist_top
            T_world_cam = self.T_world_to_top
        else:
            K, dist = self.K_wrist, self.dist_wrist
            q_live = self.get_live_angles()
            T_world_cam = self.fk.fk_gripper_base_world(q_live) @ self.T_grip_to_wrist

        pts = np.array([[[px, py]]], dtype=np.float64)
        undist = cv2.undistortPoints(pts, K, dist)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        ray_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        ray_world = T_world_cam[:3, :3] @ ray_cam
        cam_pos = T_world_cam[:3, 3]

        if ray_world[2] >= -1e-4:
            return {"camera": self._last_camera, "error": "Ray does not intersect table plane"}

        t = (float(plane_z) - cam_pos[2]) / ray_world[2]
        pt = cam_pos + t * ray_world
        res = {
            "camera": self._last_camera,
            "u": round(u_c, 3),
            "v": round(v_c, 3),
            "plane_z": round(float(plane_z), 3),
            "world_xyz": [round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)],
        }
        self._overlay_text = f"project({self._last_camera} {u_c:.2f},{v_c:.2f}) -> [{pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f}]"
        return res

    def move_to(self, x: float, y: float, z: float, open_first: bool = False) -> dict[str, Any]:
        target = np.clip(np.array([float(x), float(y), float(z)], dtype=np.float64), SAFE_BOUNDS_LO, SAFE_BOUNDS_HI)
        self._overlay_text = f"move_to({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})"
        q_live = self.get_live_angles()
        q_sol, pos_err, tilt_deg = self.solve_ik(target, q_init=q_live)
        if pos_err > 0.015 or tilt_deg > 18.0:
            return {
                "error": f"IK rejected for safety: pos_err={pos_err*1000:.1f}mm tilt={tilt_deg:.1f}deg",
                "requested_xyz": [round(float(v), 4) for v in target],
            }
        grip_rad = GRIPPER_OPEN_RAD if open_first else None
        if open_first:
            self._gripper_state = "open"
        self.move_joints_smooth(q_sol, gripper_rad=grip_rad)
        fk = self.get_fk_state()
        fk["ik_err_mm"] = round(pos_err * 1000.0, 2)
        fk["tilt_deg"] = round(tilt_deg, 1)
        return fk

    def rotate_gripper(self, yaw_deg: float) -> tuple[dict[str, Any], bytes]:
        """Rotate gripper around vertical axis to `yaw_deg` in [-90, +90] (CCW from above) and return wrist view."""
        target_yaw = float(np.clip(float(yaw_deg), -90.0, 90.0))
        self._gripper_yaw_deg = target_yaw
        self._overlay_text = f"rotate_gripper({target_yaw:+.1f} deg)"
        q_live = self.get_live_angles()
        cur_tcp = self.fk.fk_tcp_world(q_live)[:3, 3]
        target = np.clip(cur_tcp, SAFE_BOUNDS_LO, SAFE_BOUNDS_HI)
        q_sol, pos_err, tilt_deg = self.solve_ik(target, q_init=q_live, yaw_deg=target_yaw)
        if pos_err > 0.015 or tilt_deg > 18.0:
            res, img = self.look_wrist()
            res["error"] = f"IK rejected for yaw={target_yaw:.1f}deg: pos_err={pos_err*1000:.1f}mm"
            return res, img
        self.move_joints_smooth(q_sol)
        res, img = self.look_wrist()
        T_now = self.fk.fk_tcp_world(self.get_live_angles())
        actual_yaw = math.degrees(math.atan2(float(T_now[1, 2]), float(T_now[0, 2])))
        res["requested_yaw_deg"] = round(target_yaw, 1)
        res["actual_yaw_deg"] = round(actual_yaw, 1)
        res["tcp_xyz"] = [round(float(v), 4) for v in T_now[:3, 3]]
        return res, img

    def set_gripper(self, state: str) -> dict[str, Any]:
        st = state.strip().lower()
        if st not in ("open", "close"):
            return {"error": f"Invalid gripper state: {state!r}"}
        self._gripper_state = st
        self._overlay_text = f"set_gripper({st})"
        target_rad = GRIPPER_OPEN_RAD if st == "open" else GRIPPER_CLOSE_RAD
        if not self.dry_run:
            q_live = self.get_live_angles()
            self.move_joints_smooth(q_live[:7], gripper_rad=target_rad, speed=320)
            time.sleep(0.3)
        else:
            print(f"  [DRY-RUN] set_gripper({st}) -> rad={target_rad:.2f}")
        return {
            "gripper_state": st,
            "gripper_angle_deg": round(math.degrees(float(self.get_live_angles()[7])), 1),
            "object_between_jaws": bool(st == "close" and math.degrees(float(self.get_live_angles()[7])) < 95.0),
            "tcp_xyz": self.get_fk_state()["tcp_xyz"],
        }


def run_gemini_episode(
    env: RealElRobotEnv,
    task: str,
    model: str = "gemini-4-hydrogen",
    max_steps: int = 16,
) -> dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

    # Start from clean top-down observation
    obs_res, obs_png = env.look_at_scene()
    fk = env.get_fk_state()
    history_lines: list[str] = [
        f"TASK: {task}",
        f"INITIAL_FK: {json.dumps(fk)}",
        f"INITIAL_OBS: {json.dumps(obs_res)} (attached image is top table camera)",
    ]
    current_png = obs_png
    steps_log: list[dict[str, Any]] = []
    done_summary: str | None = None

    for step in range(1, max_steps + 1):
        user_text = "\n".join(history_lines[-14:]) + f"\n\nStep {step}/{max_steps}: Output your next JSON tool call."
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(current_png).decode("ascii")}},
                        {"text": user_text},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 16384,
                "responseMimeType": "application/json",
            },
        }
        t0 = time.monotonic()
        raw_text = ""
        for _attempt in range(3):
            resp = _safe_gemini_post(model, payload, api_key)
            parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            raw_text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
            if raw_text:
                break
            time.sleep(1.0)
        lat = time.monotonic() - t0
        action = _extract_json(raw_text)
        tool = str(action.get("tool", "")).strip()
        args = action.get("args") or {}
        thought = str(action.get("thought", ""))
        print(f"  step {step:02d} ({lat:.1f}s) [{tool}]({args}) | {thought[:100]}")

        if tool == "look_at_scene":
            res, current_png = env.look_at_scene()
        elif tool == "look_wrist":
            res, current_png = env.look_wrist()
        elif tool == "look_overhead":
            res, current_png = env.look_overhead(
                float(args.get("x", 0.20)), float(args.get("y", 0.0)), float(args.get("z", 0.18))
            )
        elif tool == "get_fk_state":
            res = env.get_fk_state()
        elif tool == "project_image_point":
            res = env.project_image_point(
                float(args["u"]), float(args["v"]), float(args.get("plane_z", 0.015))
            )
        elif tool == "move_to":
            res = env.move_to(float(args["x"]), float(args["y"]), float(args["z"]))
        elif tool == "rotate_gripper":
            res, current_png = env.rotate_gripper(float(args.get("yaw_deg", 0.0)))
        elif tool == "set_gripper":
            res = env.set_gripper(str(args["state"]))
        elif tool == "done":
            done_summary = str(args.get("summary", "done"))
            res = {"status": "done", "summary": done_summary}
            steps_log.append({"step": step, "tool": tool, "args": args, "result": res, "lat_s": round(lat, 2)})
            break
        else:
            res = {"error": f"Unknown tool: {tool}"}

        print(f"      -> {res}")
        history_lines.append(f"Step {step} CALL: {tool}({json.dumps(args)}) -> {json.dumps(res)}")
        steps_log.append({"step": step, "tool": tool, "args": args, "result": res, "lat_s": round(lat, 2)})

    return {"task": task, "model": model, "steps": len(steps_log), "done_summary": done_summary, "log": steps_log}


def _safe_local_openai_post(base_url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(f"Blocked non-local OpenAI base_url host: {parsed.hostname!r}")
    req = urllib.request.Request(
        parsed.geturl(),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_openai_episode(
    env: RealElRobotEnv,
    task: str,
    base_url: str = "http://127.0.0.1:8011/v1",
    model: str = "model",
    max_steps: int = 28,
    use_voice: bool = False,
    narrator_model: str = "qwen3.5:2b",
) -> dict[str, Any]:
    """Run a local distilled MLX / LoRA model (1-to-1 protocol match with ElRobot v4 MuJoCo sim)."""
    narrator = None
    if use_voice:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from voice_gradium import GradiumRobotNarrator

        narrator = GradiumRobotNarrator(play_audio=True, blocking=False)
        narrator.reset_episode()

    obs_res, _ = env.look_at_scene()
    cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
    meta: dict[str, Any] = {"camera": "front", "width": obs_res["width"], "height": obs_res["height"]}
    memory: dict[str, Any] = {"note": "starting task"}
    prev_mem_note = ""
    recent: list[dict[str, Any]] = []
    steps_log: list[dict[str, Any]] = []
    done_summary: str | None = None

    for step in range(1, max_steps + 1):
        fk = env.get_fk_state()
        grip_deg = float(fk["joint_deg"][7]) if len(fk.get("joint_deg", [])) >= 8 else 0.0
        closed_ratio = round(float(np.clip((grip_deg - 10.0) / 110.0, 0.0, 1.0)), 3)
        user_payload = {
            "step": step,
            "max_steps": max_steps,
            "task": task,
            "robot_fk": {
                "ee_pos_xyz": fk["tcp_xyz"],
                "gripper_yaw_deg": fk["gripper_yaw_deg"],
                "gripper_closed_ratio": closed_ratio,
                "workspace_bounds": {
                    "x": [round(float(SAFE_BOUNDS_LO[0]), 3), round(float(SAFE_BOUNDS_HI[0]), 3)],
                    "y": [round(float(SAFE_BOUNDS_LO[1]), 3), round(float(SAFE_BOUNDS_HI[1]), 3)],
                    "z": [round(float(SAFE_BOUNDS_LO[2]), 3), round(float(SAFE_BOUNDS_HI[2]), 3)],
                },
            },
            "last_view": meta,
            "memory": memory,
            "recent_steps": recent[-6:],
        }
        b64_jpg = base64.b64encode(cur_jpg).decode("ascii")
        req_payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": DISTIL_ELROBOT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpg}"}},
                        {"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)},
                    ],
                },
            ],
        }
        t0 = time.monotonic()
        resp = _safe_local_openai_post(base_url, req_payload)
        lat = time.monotonic() - t0
        raw_text = str(resp["choices"][0]["message"]["content"]).strip()
        action = _extract_json(raw_text)
        tool = str(action.get("tool", "")).strip()
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        thought = str(action.get("thought") or "")
        if isinstance(action.get("memory"), dict):
            memory = action["memory"]
        cur_note = str(memory.get("note") or thought)

        print(f"  step {step:02d} ({lat:.2f}s) [{tool}]({args}) | note={cur_note[:100]}", flush=True)

        if narrator is not None:
            spoken = narrator.rephrase_thought_local(
                step=step,
                new_note=cur_note,
                prev_note=prev_mem_note,
                narrator_model=narrator_model,
            )
            if spoken:
                wav_path = narrator.speak(spoken)
                env.record_audio_event(wav_path, spoken)
                print(f"      [VOICE {narrator_model}->Gradium] {spoken}", flush=True)
        prev_mem_note = cur_note

        if tool == "done":
            done_summary = str(args.get("reason") or args.get("summary") or "done")
            res: dict[str, Any] = {"done": True, "reason": done_summary}
            steps_log.append({"step": step, "tool": tool, "args": args, "memory": dict(memory), "result": res, "lat_s": round(lat, 2)})
            break

        try:
            if tool == "look_at_scene":
                r_cam, _ = env.look_at_scene()
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "front", "width": r_cam["width"], "height": r_cam["height"]}
                res = {"view": "front_scene"}
            elif tool == "look_wrist":
                r_cam, _ = env.look_wrist()
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "handcam_rgb", "width": r_cam["width"], "height": r_cam["height"]}
                res = {"view": "wrist_cam"}
            elif tool == "look_overhead":
                r_cam, _ = env.look_overhead(
                    float(args.get("x", 0.20)), float(args.get("y", 0.0)), float(args.get("z", 0.16))
                )
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "handcam_rgb", "width": r_cam["width"], "height": r_cam["height"]}
                res = {"reached_xyz": r_cam["tcp_xyz"], "view": "overhead_wrist"}
            elif tool == "get_fk_state":
                res = env.get_fk_state()
            elif tool == "project_image_point":
                res = env.project_image_point(
                    float(args["u"]), float(args["v"]), float(args.get("plane_z", 0.015))
                )
                res["camera"] = "front" if res.get("camera") == "top" else "handcam_rgb"
            elif tool == "move_to":
                fk_m = env.move_to(float(args["x"]), float(args["y"]), float(args["z"]))
                r_cam, _ = env.look_wrist()
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "handcam_rgb", "width": r_cam["width"], "height": r_cam["height"]}
                if "error" in fk_m:
                    res = fk_m
                else:
                    res = {"reached_xyz": fk_m["tcp_xyz"], "error_m": round(float(fk_m["ik_err_mm"]) / 1000.0, 4)}
            elif tool == "rotate_gripper":
                r_rot, _ = env.rotate_gripper(float(args.get("yaw_deg", 0.0)))
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "handcam_rgb", "width": r_rot["width"], "height": r_rot["height"]}
                res = {
                    "requested_yaw_deg": r_rot.get("requested_yaw_deg"),
                    "actual_yaw_deg": r_rot.get("actual_yaw_deg"),
                }
                if "error" in r_rot:
                    res["error"] = r_rot["error"]
            elif tool == "set_gripper":
                r_g = env.set_gripper(str(args.get("state", "open")))
                r_cam, _ = env.look_wrist()
                cur_jpg = env._bgr_to_jpg_bytes(env._last_image_bgr)
                meta = {"camera": "handcam_rgb", "width": r_cam["width"], "height": r_cam["height"]}
                g_deg = float(r_g.get("gripper_angle_deg", 0.0))
                res = {
                    "gripper_state": r_g.get("gripper_state"),
                    "gripper_closed_ratio": round(float(np.clip((g_deg - 10.0) / 110.0, 0.0, 1.0)), 3),
                }
            else:
                res = {"error": f"Unknown tool: {tool}"}
        except Exception as exc:
            res = {"error": f"Tool execution failed: {exc}"}

        print(f"      -> {res}", flush=True)
        steps_log.append({"step": step, "tool": tool, "args": args, "memory": dict(memory), "result": res, "lat_s": round(lat, 2)})
        recent.append({"step": step, "tool": tool, "args": args, "result": res})

    if narrator is not None:
        narrator.wait()
    return {"task": task, "model": model, "base_url": base_url, "steps": len(steps_log), "done_summary": done_summary, "log": steps_log}


def main() -> None:
    _load_dotenv(REPO_ROOT / ".env")
    ap = argparse.ArgumentParser(description="Run visual tool-calling agent (local MLX or Gemini) on REAL NormaCore ElRobot")
    ap.add_argument(
        "--task",
        default="Pick up the BLUE cube and place it onto the YELLOW target pad, then pick up the ORANGE cube and stack it on top of the BLUE cube. Open the gripper, lift clear (z >= 0.14), and call done.",
    )
    ap.add_argument("--backend", choices=["openai", "gemini"], default="openai")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011/v1", help="Local MLX/LoRA OpenAI-compatible server URL")
    ap.add_argument("--model", default="model")
    ap.add_argument("--max-steps", type=int, default=28)
    ap.add_argument("--voice", action="store_true", help="Enable offline local LLM -> Gradium Phonon 31M voice narration")
    ap.add_argument("--narrator-model", default="qwen3.5:2b", help="Local Ollama model for live thought narration")
    ap.add_argument("--dry-run", action="store_true", help="Do not send motion commands to motors")
    ap.add_argument("--home-only", action="store_true", help="Only smoothly raise arm to HOME pose and exit")
    ap.add_argument("--keep-torque", action="store_true", help="Keep servo torque enabled after completion")
    ap.add_argument("--video-out", default="", help="Output MP4 path")
    args = ap.parse_args()

    env = RealElRobotEnv(dry_run=args.dry_run, record_video=not args.home_only)

    def _on_sigint(_sig: int, _frame: Any) -> None:
        print("\n[!] SIGINT received — exiting cleanly.")
        env.close()
        sys.exit(130)

    signal.signal(signal.SIGINT, _on_sigint)

    ts = time.strftime("%Y%m%d_%H%M%S")
    if args.video_out:
        p = Path(args.video_out)
        # Always append timestamp so consecutive runs never overwrite previous recordings
        out_video = p.with_name(f"{p.stem}_{ts}{p.suffix or '.mp4'}")
    else:
        out_video = REPO_ROOT / "elrobot_sim" / "renders" / "videos" / f"real_elrobot_{args.backend}_{ts}.mp4"
    try:
        print(f"Connected to ElRobot bus {env.bus_serial} | backend={args.backend} | dry_run={args.dry_run}")
        print(f"Initial FK: {env.get_fk_state()}")
        if not args.dry_run:
            env.enable_torque(True)
            print("Moving smoothly to HOME pose (0.18, 0.0, 0.14)...")
            home_fk = env.move_to_home()
            print(f"HOME FK: {home_fk}")

        if args.home_only:
            return

        if args.backend == "openai":
            result = run_openai_episode(
                env,
                task=args.task,
                base_url=args.base_url,
                model=args.model,
                max_steps=args.max_steps,
                use_voice=args.voice,
                narrator_model=args.narrator_model,
            )
        else:
            gem_model = "gemini-4-hydrogen" if args.model == "model" else args.model
            result = run_gemini_episode(env, task=args.task, model=gem_model, max_steps=args.max_steps)
        print(f"\n=== EPISODE DONE: steps={result['steps']} summary={result['done_summary']} ===")
    finally:
        if not args.home_only:
            saved = env.save_video(out_video)
            if saved:
                print(f"Saved real dual-camera video: {saved}")
        env.close()


if __name__ == "__main__":
    main()
