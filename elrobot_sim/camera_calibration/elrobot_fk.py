"""Pure-NumPy Forward Kinematics and motor-to-URDF mapper for ElRobot follower.

Matches NormaCore's `elrobot-ik-api` conventions exactly:
- URDF: `hardware/elrobot/simulation/elrobot_follower.urdf`
- Motor directions: +1 for motors 1-7, -1 for motor 8 (gripper)
- World frame: origin on joint 1 yaw axis at table level, X forward, Y left, Z up
- TCP frame: Gripper_Base_v1_1 + (0.0018, 0.104, 0.0003) in URDF link coords
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

STEPS_PER_REV = 4096
MAX_STEP = STEPS_PER_REV - 1
_SIGN_BIT = 0x8000

ADDR_TORQUE_ENABLE = 0x28
ADDR_PRESENT_POSITION = 0x38
ADDR_PRESENT_VOLTAGE = 0x3E
ADDR_STATUS = 0x40
SNAPSHOT_SIZE = 0x47

ELROBOT_MOTOR_IDS = (1, 2, 3, 4, 5, 6, 7, 8)
MOTOR_JOINTS = [f"rev_motor_0{i}" for i in range(1, 9)]
JOINT_DIRECTIONS = (1, 1, 1, 1, 1, 1, 1, -1)
MIN_CALIBRATED_RANGE = 100

GRIPPER_LINK = "Gripper_Base_v1_1"
TCP_OFFSET_IN_GRIPPER = np.array([0.0018, 0.104, 0.0003], dtype=float)
BASE_YAW_AXIS_URDF_Y = 0.042489


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def rotation_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    sy = max(-1.0, min(1.0, float(-R[2, 0])))
    pitch = math.asin(sy)
    if abs(sy) < 1.0 - 1e-9:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-R[0, 1]), float(R[1, 1]))
    return (roll, pitch, yaw)


def axis_angle_to_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3)
    ux, uy, uz = a / n
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + ux * ux * C, ux * uy * C - uz * s, ux * uz * C + uy * s],
        [uy * ux * C + uz * s, c + uy * uy * C, uy * uz * C - ux * s],
        [uz * ux * C - uy * s, uz * uy * C + ux * s, c + uz * uz * C],
    ])


def make_transform(R: np.ndarray, p: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


_R_WORLD_URDF = rpy_to_rotation(0.0, 0.0, -math.pi / 2.0)
T_WORLD_URDF = make_transform(_R_WORLD_URDF, _R_WORLD_URDF @ np.array([0.0, -BASE_YAW_AXIS_URDF_Y, 0.0]))
T_URDF_WORLD = np.linalg.inv(T_WORLD_URDF)


def normalize_position(raw: int) -> int:
    if raw & _SIGN_BIT:
        magnitude = raw & MAX_STEP
        return (MAX_STEP + 1 - magnitude) & MAX_STEP
    return raw & MAX_STEP


def parse_present_position(state: bytes) -> int:
    if len(state) < ADDR_PRESENT_POSITION + 2:
        return 0
    raw = int.from_bytes(state[ADDR_PRESENT_POSITION : ADDR_PRESENT_POSITION + 2], "little")
    return normalize_position(raw)


def parse_voltage_v(state: bytes) -> float:
    return state[ADDR_PRESENT_VOLTAGE] * 0.1 if len(state) > ADDR_PRESENT_VOLTAGE else 0.0


def parse_torque_enabled(state: bytes) -> bool:
    return state[ADDR_TORQUE_ENABLE] != 0 if len(state) > ADDR_TORQUE_ENABLE else False


def arc_length(range_min: int, range_max: int) -> int:
    if range_min <= range_max:
        return range_max - range_min
    return (STEPS_PER_REV - range_min) + range_max


def arc_fraction(steps: int, range_min: int, range_max: int) -> float:
    length = arc_length(range_min, range_max)
    if length == 0:
        return 0.0
    offset = (steps - range_min) % STEPS_PER_REV
    if offset > length:
        past_max = offset - length
        before_min = STEPS_PER_REV - offset
        return -before_min / length if before_min < past_max else 1.0 + past_max / length
    return offset / length


@dataclass(frozen=True)
class MotorSnapshot:
    id: int
    steps: int
    range_min: int
    range_max: int
    range_frozen: bool
    voltage_v: float
    torque_enabled: bool


@dataclass(frozen=True)
class BusSnapshot:
    serial: str
    motors: tuple[MotorSnapshot, ...]

    def motor(self, motor_id: int) -> MotorSnapshot | None:
        for m in self.motors:
            if m.id == motor_id:
                return m
        return None


@dataclass(frozen=True)
class URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray | None
    lower: float | None
    upper: float | None


class ElRobotFK:
    """Exact Forward Kinematics for ElRobot follower parsed straight from URDF."""

    def __init__(self, urdf_path: Path | str | None = None):
        if urdf_path is None:
            urdf_path = Path(__file__).parent / "elrobot_follower.urdf"
        self.urdf_path = Path(urdf_path)
        self.joints_by_child: dict[str, URDFJoint] = {}
        self.joints_by_name: dict[str, URDFJoint] = {}
        self._parse_urdf()
        self.chain_to_gripper = self._build_chain("base_link", GRIPPER_LINK)
        self.limits: list[tuple[float, float]] = []
        for name in MOTOR_JOINTS:
            j = self.joints_by_name[name]
            assert j.lower is not None and j.upper is not None
            self.limits.append((j.lower, j.upper))

    def _parse_urdf(self) -> None:
        root = ET.parse(self.urdf_path).getroot()
        for el in root.findall("joint"):
            name = el.attrib["name"]
            jtype = el.attrib["type"]
            parent = el.find("parent").attrib["link"]
            child = el.find("child").attrib["link"]
            orig = el.find("origin")
            xyz = np.fromstring(orig.attrib.get("xyz", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            rpy = np.fromstring(orig.attrib.get("rpy", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            ax_el = el.find("axis")
            axis = np.fromstring(ax_el.attrib["xyz"], sep=" ") if ax_el is not None else None
            lim_el = el.find("limit")
            lower = float(lim_el.attrib["lower"]) if (lim_el is not None and "lower" in lim_el.attrib) else None
            upper = float(lim_el.attrib["upper"]) if (lim_el is not None and "upper" in lim_el.attrib) else None
            j = URDFJoint(name, jtype, parent, child, xyz, rpy, axis, lower, upper)
            self.joints_by_child[child] = j
            self.joints_by_name[name] = j

    def _build_chain(self, root_link: str, target_link: str) -> list[URDFJoint]:
        chain: list[URDFJoint] = []
        cur = target_link
        while cur != root_link:
            j = self.joints_by_child[cur]
            chain.append(j)
            cur = j.parent
        chain.reverse()
        return chain

    def uncalibrated_motors(self, bus: BusSnapshot) -> list[int]:
        bad: list[int] = []
        for mid in ELROBOT_MOTOR_IDS:
            m = bus.motor(mid)
            if m is None or not m.range_frozen or arc_length(m.range_min, m.range_max) < MIN_CALIBRATED_RANGE:
                bad.append(mid)
        return bad

    def bus_to_angles(self, bus: BusSnapshot) -> list[float]:
        angles: list[float] = []
        for idx, mid in enumerate(ELROBOT_MOTOR_IDS):
            m = bus.motor(mid)
            if m is None:
                raise ValueError(f"Motor {mid} missing from bus {bus.serial}")
            lower, upper = self.limits[idx]
            span = upper - lower
            p = arc_fraction(m.steps, m.range_min, m.range_max)
            a = upper - p * span if JOINT_DIRECTIONS[idx] < 0 else lower + p * span
            angles.append(a)
        return angles

    def fk_gripper_base_urdf(self, angles: Sequence[float]) -> np.ndarray:
        """4x4 transform T_urdf_gripperBase (from base_link to Gripper_Base_v1_1)."""
        q = {name: float(val) for name, val in zip(MOTOR_JOINTS, angles)}
        T = np.eye(4, dtype=float)
        for j in self.chain_to_gripper:
            R_orig = rpy_to_rotation(float(j.rpy[0]), float(j.rpy[1]), float(j.rpy[2]))
            T = T @ make_transform(R_orig, j.xyz)
            if j.joint_type == "revolute" and j.axis is not None:
                R_q = axis_angle_to_rotation(j.axis, q.get(j.name, 0.0))
                T = T @ make_transform(R_q, np.zeros(3))
        return T

    def fk_gripper_base_world(self, angles: Sequence[float]) -> np.ndarray:
        """4x4 transform T_world_gripperBase (World: X fwd, Y left, Z up)."""
        return T_WORLD_URDF @ self.fk_gripper_base_urdf(angles)

    def fk_tcp_world(self, angles: Sequence[float]) -> np.ndarray:
        """4x4 transform T_world_tcp (origin at closed jaw tips, orientation = Gripper_Base_v1_1)."""
        T_grip = self.fk_gripper_base_world(angles)
        T_grip_tcp = make_transform(np.eye(3), TCP_OFFSET_IN_GRIPPER)
        return T_grip @ T_grip_tcp
