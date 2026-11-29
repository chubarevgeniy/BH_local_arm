"""Async bridge to NormaCore Station WebSocket (`ws://localhost:8889/api`).

Reads live ST3215 motor states (`st3215/inference`) and live USB camera frames
(`usbvideo/*`, supporting both VP8 keyframe chains and JPEG).
"""
from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from dataclasses import dataclass
from typing import Any

import av
import cv2
import numpy as np
from websockets.asyncio.client import connect

from elrobot_fk import (
    BusSnapshot,
    MotorSnapshot,
    parse_present_position,
    parse_torque_enabled,
    parse_voltage_v,
)
from proto_gen import drivers_pb2, inference_pb2, normfs_pb2, st3215_pb2
from proto_gen.usbvideo import frame_pb2, usbvideo_pb2

PROTOCOL_VERSION = 1
INFERENCE_QUEUE = "st3215/inference"
INFERENCE_STATES_QUEUE = "inference-states"
FF_JPEG = frame_pb2.FF_JPEG
FF_VP8 = frame_pb2.FF_VP8


@dataclass
class DecodedCameraFrame:
    queue_id: str
    short_id: str
    unique_id: str
    name: str
    image_bgr: np.ndarray
    width: int
    height: int
    stamp_ns: int
    received_at: float


def _parse_buses(raw: bytes) -> list[BusSnapshot]:
    state = st3215_pb2.InferenceState.FromString(raw)
    buses: list[BusSnapshot] = []
    for bs in state.buses:
        motors = tuple(
            MotorSnapshot(
                id=m.id,
                steps=parse_present_position(m.state),
                range_min=m.range_min,
                range_max=m.range_max,
                range_frozen=m.range_freezed,
                voltage_v=parse_voltage_v(m.state),
                torque_enabled=parse_torque_enabled(m.state),
            )
            for m in sorted(bs.motors, key=lambda x: x.id)
        )
        buses.append(BusSnapshot(serial=bs.bus.serial_number, motors=motors))
    return buses


class _VP8StreamDecoder:
    def __init__(self) -> None:
        self.codec: Any = None
        self.synced = False

    def decode(self, payload: bytes, is_keyframe: bool) -> np.ndarray | None:
        if is_keyframe or self.codec is None:
            if not is_keyframe and not self.synced:
                return None
            if is_keyframe:
                self.codec = av.CodecContext.create("vp8", "r")
                self.synced = True
        if not self.synced or self.codec is None:
            return None
        try:
            packet = av.Packet(payload)
            frames = self.codec.decode(packet)
            if frames:
                return frames[-1].to_ndarray(format="bgr24")
        except Exception:
            self.synced = False
            self.codec = None
        return None


class StationBridge:
    """Thread-safe background client for NormaCore Station (arm + cameras)."""

    def __init__(self, url: str = "ws://localhost:8889/api", subscribe_cameras: bool = True):
        self.url = url
        self.subscribe_cameras = subscribe_cameras
        self._lock = threading.Lock()
        self._buses: list[BusSnapshot] = []
        self._buses_at: float = 0.0
        self._cameras: dict[str, DecodedCameraFrame] = {}
        self._camera_meta: dict[str, tuple[str, str, list[tuple[int, int, float]]]] = {}
        self._camera_queues: dict[str, str] = {}  # short_id -> full queue name
        self._connected = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def wait_connected(self, timeout: float = 5.0) -> bool:
        return self._connected.wait(timeout=timeout)

    def get_buses(self) -> tuple[list[BusSnapshot], float]:
        with self._lock:
            return list(self._buses), self._buses_at

    def get_cameras(self) -> dict[str, DecodedCameraFrame]:
        with self._lock:
            return dict(self._cameras)

    def get_camera_queues(self) -> dict[str, str]:
        with self._lock:
            return dict(self._camera_queues)

    def get_camera_meta(self) -> dict[str, tuple[str, str, list[tuple[int, int, float]]]]:
        with self._lock:
            return dict(self._camera_meta)

    def _run_thread(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        task = self._loop.create_task(self._main_loop())
        try:
            self._loop.run_forever()
        finally:
            task.cancel()
            with contextlib.suppress(Exception):
                self._loop.run_until_complete(task)
            self._loop.close()

    async def _main_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                async with connect(self.url, max_size=32 * 1024 * 1024) as ws:
                    # 1. Handshake
                    req = normfs_pb2.ClientRequest()
                    req.setup.version = PROTOCOL_VERSION
                    await ws.send(req.SerializeToString())
                    while True:
                        resp = normfs_pb2.ServerResponse.FromString(await asyncio.wait_for(ws.recv(), 10))
                        if resp.HasField("setup"):
                            break

                    self._connected.set()

                    # 2. Follow st3215/inference (read_id = 1)
                    await self._send_follow(ws, 1, INFERENCE_QUEUE)

                    # 3. Follow inference-states (read_id = 2) to discover usbvideo queues
                    if self.subscribe_cameras:
                        await self._send_follow(ws, 2, INFERENCE_STATES_QUEUE)

                    next_read_id = 10
                    subscribed_queues: set[str] = set()
                    read_id_to_queue: dict[int, str] = {}
                    decoders: dict[str, _VP8StreamDecoder] = {}

                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        resp = normfs_pb2.ServerResponse.FromString(raw)
                        if not resp.HasField("read"):
                            continue
                        r = resp.read
                        if r.result != normfs_pb2.ReadResponse.RR_ENTRY:
                            continue

                        if r.read_id == 1:
                            buses = _parse_buses(bytes(r.data))
                            with self._lock:
                                self._buses = buses
                                self._buses_at = time.monotonic()

                        elif r.read_id == 2:
                            rx = inference_pb2.InferenceRx.FromString(bytes(r.data))
                            for entry in rx.entries:
                                if entry.type == drivers_pb2.QDT_USB_VIDEO_FRAMES:
                                    qname = entry.queue
                                    # Strip leading /<station_id>/ if needed, or keep as station expects
                                    # Check both full queue and relative queue
                                    if qname not in subscribed_queues:
                                        subscribed_queues.add(qname)
                                        short_id = qname.rstrip("/").rsplit("/", 1)[-1]
                                        with self._lock:
                                            self._camera_queues[short_id] = qname
                                        rid = next_read_id
                                        next_read_id += 1
                                        read_id_to_queue[rid] = qname
                                        decoders[qname] = _VP8StreamDecoder()
                                        # Station accepts queue_id without /<instance_id>/ prefix
                                        parts = qname.strip("/").split("/")
                                        rel_q = "/".join(parts[1:]) if len(parts) >= 3 else qname.lstrip("/")
                                        await self._send_follow(ws, rid, rel_q)

                        elif r.read_id in read_id_to_queue:
                            qname = read_id_to_queue[r.read_id]
                            self._handle_video_entry(qname, bytes(r.data), decoders[qname])

            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.5)

    async def _send_follow(self, ws, read_id: int, queue_id: str) -> None:
        req = normfs_pb2.ClientRequest()
        req.read.read_id = read_id
        req.read.queue_id = queue_id
        req.read.step = 1
        req.read.limit = 0
        req.read.offset.id.raw = b"\x00"
        req.read.offset.type = normfs_pb2.OT_SHIFT_FROM_TAIL
        await ws.send(req.SerializeToString())

    def _handle_video_entry(self, qname: str, raw: bytes, decoder: _VP8StreamDecoder) -> None:
        env = usbvideo_pb2.RxEnvelope.FromString(raw)
        short_id = qname.rstrip("/").rsplit("/", 1)[-1]
        if env.HasField("camera") and (env.camera.unique_id or env.camera.product):
            fmts = [(f.width, f.height, round(f.frames_per_second, 1)) for f in env.formats]
            with self._lock:
                prev = self._camera_meta.get(short_id)
                uid = env.camera.unique_id or (prev[0] if prev else short_id)
                name = env.camera.product or (prev[1] if prev else short_id)
                all_fmts = fmts if fmts else (prev[2] if prev else [])
                self._camera_meta[short_id] = (uid, name, all_fmts)

        if env.type != usbvideo_pb2.ET_FRAMES or not env.frames.frames_data:
            return
        frames = env.frames
        kind = frames.format.kind
        frame_bytes = bytes(frames.frames_data[-1])
        img: np.ndarray | None = None
        if kind == FF_JPEG:
            arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif kind == FF_VP8:
            is_kf = bool(frames.keyframe)
            img = decoder.decode(frame_bytes, is_kf)
        if img is None:
            return
        with self._lock:
            meta = self._camera_meta.get(short_id)
        cam_uid = meta[0] if meta else short_id
        cam_name = meta[1] if meta else short_id
        stamp_ns = frames.stamps[-1].monotonic_stamp_ns if frames.stamps else 0
        frame = DecodedCameraFrame(
            queue_id=qname,
            short_id=short_id,
            unique_id=cam_uid,
            name=cam_name,
            image_bgr=img,
            width=img.shape[1],
            height=img.shape[0],
            stamp_ns=stamp_ns,
            received_at=time.monotonic(),
        )
        with self._lock:
            self._cameras[short_id] = frame
