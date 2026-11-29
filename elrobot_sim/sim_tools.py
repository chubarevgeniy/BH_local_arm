"""MuJoCo tool-based robot environment wrapper for NormaCore ElRobot (7+1 DOF).

Mirrors the exact zero-leakage tool interface of root `sim_tools.py` (Franka Panda):
- `look_at_scene()`      -> Calibrated front table camera (NormaCore BOM Logitech C270:
                            30 cm height, 50 cm from base, 45 deg down, fovy=38 deg @ 640x480)
- `look_overhead(x,y,z)` -> Move wrist camera high above tabletop & capture top-down view
- `look_wrist()`         -> Capture gripper-mounted Innomaker U20CAM-1080P (`handcam_rgb`, fovy=76 deg)
- `get_fk_state()`       -> Exact 7-DOF joint angles, pinch pose, gripper ratio, workspace bounds, camera FKs
- `project_image_point(u, v, plane_z)` -> Pure FK + pinhole ray-plane intersection (zero GT leakage)
- `move_to(x, y, z)`     -> 7-DOF Damped Least-Squares Jacobian IK keeping gripper straight down (-Z)
- `set_gripper(state)`   -> Synchronized symmetric parallel-jaw gripper open/close
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import yaml
from PIL import Image


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SCENE_XML = ASSETS_DIR / "elrobot_scene.xml"
DEFAULT_CALIB_DIR = Path(__file__).resolve().parent / "camera_calibration" / "results"
# Joint-1 yaw axis offset from base_link origin along world +X (matches elrobot_fk.py)
BASE_YAW_AXIS_OFFSET_X = 0.042489

# ElRobot (430 mm reach, 7+1 DOF) safe tabletop manipulation bounds (meters from base)
WORKSPACE_BOUNDS_LO = np.array([0.13, -0.17, 0.012], dtype=np.float64)
WORKSPACE_BOUNDS_HI = np.array([0.34, 0.17, 0.22], dtype=np.float64)

# Symmetric parallel-jaw stroke (0.0 = 50 mm open, +/-0.023 = closed)
JAW_OPEN_M = 0.0
JAW_CLOSE_M = 0.018
GEAR_OPEN_RAD = 0.0
GEAR_CLOSE_RAD = 1.65

CUBE_SIZE_M = 0.030
CUBE_HALF_M = CUBE_SIZE_M / 2.0


def _array_to_png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _array_to_data_uri(img: np.ndarray) -> str:
    b64 = base64.b64encode(_array_to_png_bytes(img)).decode("ascii")
    return f"data:image/png;base64,{b64}"


@dataclass
class StepRecord:
    step: int
    tool: str
    args: dict[str, Any]
    summary: dict[str, Any]


class ElRobotToolEnv:
    """Tool-oriented MuJoCo environment for the NormaCore ElRobot 7+1 DOF Follower arm."""

    def __init__(
        self,
        scene: Literal["arrange", "pick", "hard", "ood"] = "arrange",
        width: int = 640,
        height: int = 480,
        seed: int = 42,
        front_cam_height_m: float = 0.30,
        front_cam_dist_m: float = 0.50,
        front_cam_pitch_deg: float = 45.0,
        front_cam_fovy_deg: float = 38.0,  # Logitech C270 fallback if no calibration files
        wrist_cam_fovy_deg: float = 76.0,  # Innomaker fallback if no calibration files
        use_real_calibration: bool = True,
        calibration_dir: Path | None = None,
        random_cube_yaw: bool = True,
    ) -> None:
        self.scene = scene
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.random_cube_yaw = bool(random_cube_yaw)
        self.rng = np.random.default_rng(seed)

        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        calib_path = calibration_dir or DEFAULT_CALIB_DIR
        if use_real_calibration and (calib_path / "extrinsics.yaml").exists():
            self._apply_real_calibration(calib_path)
        else:
            self._configure_cameras(
                front_height=front_cam_height_m,
                front_dist=front_cam_dist_m,
                front_pitch_deg=front_cam_pitch_deg,
                front_fovy=front_cam_fovy_deg,
                wrist_fovy=wrist_cam_fovy_deg,
            )

        # 7 arm DOFs (rev_motor_01 .. rev_motor_07)
        self._arm_joint_names = [f"rev_motor_0{i}" for i in range(1, 8)]
        self._arm_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in self._arm_joint_names
        ]
        self._arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self._arm_jnt_ids], dtype=int)
        self._arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self._arm_jnt_ids], dtype=int)
        self._arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_motor_0{i}") for i in range(1, 8)],
            dtype=int,
        )
        self._arm_lo = self.model.jnt_range[self._arm_jnt_ids, 0].copy()
        self._arm_hi = self.model.jnt_range[self._arm_jnt_ids, 1].copy()

        # Parallel-jaw gripper joints & actuators
        self._gear_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rev_motor_08")
        self._jaw_l_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rev_motor_08_1")
        self._jaw_r_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rev_motor_08_2")
        self._gear_qpos_adr = int(self.model.jnt_qposadr[self._gear_jnt_id])
        self._jaw_l_qpos_adr = int(self.model.jnt_qposadr[self._jaw_l_jnt_id])
        self._jaw_r_qpos_adr = int(self.model.jnt_qposadr[self._jaw_r_jnt_id])
        self._gear_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper_gear")
        self._jaw_l_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_jaw_left")
        self._jaw_r_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_jaw_right")

        self._pinch_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        self._gripper_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Gripper_Base_v1_1")

        # Natural elbow-up reference posture for null-space regularization (7 DOFs)
        self._q_nom = np.array([0.0, -0.25, 0.35, 0.55, 0.0, 0.85, 0.0], dtype=np.float64)

        self.history: list[StepRecord] = []
        self._step_counter = 0
        self._last_camera: str = "front"
        self._gripper_yaw_deg: float = 0.0
        self._active_blocks: list[str] = []
        self._active_pads: list[str] = []
        self._video_frames: list[np.ndarray] = []
        self._record_video: bool = False
        self._video_stride: int = 12
        self._sim_substep: int = 0

        self.reset(seed=seed)

    def start_video_recording(self, stride: int = 12) -> None:
        self._video_frames.clear()
        self._record_video = True
        self._video_stride = max(1, int(stride))
        self._sim_substep = 0
        self._capture_video_frame()

    def stop_video_recording(self) -> list[np.ndarray]:
        self._capture_video_frame()
        self._record_video = False
        return list(self._video_frames)

    def _capture_video_frame(self) -> None:
        if not self._record_video:
            return
        front_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "handcam_rgb")
        self._renderer.update_scene(self.data, camera=front_id)
        f_img = self._renderer.render().copy()
        self._renderer.update_scene(self.data, camera=wrist_id)
        w_img = self._renderer.render().copy()
        self._video_frames.append(np.concatenate([f_img, w_img], axis=1))

    def _step_physics(self) -> None:
        mujoco.mj_step(self.model, self.data)
        if self._record_video:
            self._sim_substep += 1
            if self._sim_substep % self._video_stride == 0:
                self._capture_video_frame()

    def _configure_cameras(
        self,
        front_height: float,
        front_dist: float,
        front_pitch_deg: float,
        front_fovy: float,
        wrist_fovy: float,
    ) -> None:
        front_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "handcam_rgb")

        self.model.cam_pos[front_id] = np.array([front_dist, 0.0, front_height], dtype=np.float64)
        pitch = math.radians(front_pitch_deg)
        right = np.array([0.0, 1.0, 0.0])
        forward = np.array([-math.cos(pitch), 0.0, -math.sin(pitch)])
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)
        rot = np.column_stack([right, up, -forward])
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        self.model.cam_quat[front_id] = quat
        self.model.cam_fovy[front_id] = float(front_fovy)
        self.model.cam_fovy[wrist_id] = float(wrist_fovy)

    def _apply_real_calibration(self, calib_dir: Path) -> None:
        """Apply real-hardware calibrated intrinsics & hand-eye extrinsics directly to MuJoCo cameras."""
        ext_path = calib_dir / "extrinsics.yaml"
        top_int_path = calib_dir / "intrinsics_top_640x480.yaml"
        wrist_int_path = calib_dir / "intrinsics_wrist_640x480.yaml"

        ext = yaml.safe_load(ext_path.read_text())
        top_int = yaml.safe_load(top_int_path.read_text())
        wrist_int = yaml.safe_load(wrist_int_path.read_text())

        # OpenCV (+X right, +Y down, +Z forward) -> MuJoCo (+X right, +Y up, +Z -forward)
        cv_to_mj = np.diag([1.0, -1.0, -1.0])

        front_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        T_w_top = np.asarray(ext["top_camera"]["T_world_to_cam"], dtype=np.float64)
        pos_top = T_w_top[:3, 3].copy()
        pos_top[0] += BASE_YAW_AXIS_OFFSET_X  # align Joint-1 yaw origin with base_link origin
        R_top_mj = T_w_top[:3, :3] @ cv_to_mj
        q_top = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_top, R_top_mj.flatten())
        self.model.cam_pos[front_id] = pos_top
        self.model.cam_quat[front_id] = q_top
        self.model.cam_fovy[front_id] = float(top_int["fov_vertical_deg"])

        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "handcam_rgb")
        T_gb_w = np.asarray(ext["wrist_camera"]["T_gripper_base_to_cam"], dtype=np.float64)
        R_w_mj = T_gb_w[:3, :3] @ cv_to_mj
        q_w = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_w, R_w_mj.flatten())
        self.model.cam_pos[wrist_id] = T_gb_w[:3, 3]
        self.model.cam_quat[wrist_id] = q_w
        self.model.cam_fovy[wrist_id] = float(wrist_int["fov_vertical_deg"])

    def _set_free_body(self, body_name: str, xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        jnt_id = int(self.model.body_jntadr[bid])
        qadr = int(self.model.jnt_qposadr[jnt_id])
        vadr = int(self.model.jnt_dofadr[jnt_id])
        self.data.qpos[qadr : qadr + 3] = xyz
        half = 0.5 * float(yaw_rad)
        self.data.qpos[qadr + 3 : qadr + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
        self.data.qvel[vadr : vadr + 6] = 0.0

    def _sample_cube_yaw(self) -> float:
        if not self.random_cube_yaw:
            return 0.0
        return float(self.rng.uniform(-math.pi / 4.0, math.pi / 4.0))

    def _set_mocap_body(self, body_name: str, xyz: tuple[float, float, float]) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        mid = int(self.model.body_mocapid[bid])
        self.data.mocap_pos[mid] = xyz
        self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    def _sample_non_overlapping_xy(
        self,
        count: int,
        x_range: tuple[float, float] = (0.16, 0.28),
        y_range: tuple[float, float] = (-0.11, 0.11),
        min_dist: float = 0.065,
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for _ in range(500):
            if len(pts) >= count:
                break
            x = float(self.rng.uniform(*x_range))
            y = float(self.rng.uniform(*y_range))
            if all(math.hypot(x - px, y - py) >= min_dist for px, py in pts):
                pts.append((round(x, 4), round(y, 4)))
        if len(pts) < count:
            fallback = [(0.20, -0.07), (0.20, 0.07), (0.27, 0.0), (0.26, -0.09), (0.26, 0.09)]
            pts = fallback[:count]
        return pts

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)
        self.history.clear()
        self._step_counter = 0
        self._gripper_yaw_deg = 0.0

        for b in ("block_red", "block_blue", "block_purple"):
            self._set_free_body(b, (2.0, 2.0, CUBE_HALF_M))
        for p in ("pad_red", "pad_purple", "pad_green"):
            self._set_mocap_body(p, (2.0, 2.0, -1.0))

        if self.scene == "pick":
            (rx, ry), = self._sample_non_overlapping_xy(1, x_range=(0.17, 0.27), y_range=(-0.09, 0.09))
            self._set_free_body("block_red", (rx, ry, CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._active_blocks = ["block_red"]
            self._active_pads = []
        elif self.scene == "arrange":
            pts = self._sample_non_overlapping_xy(4, x_range=(0.16, 0.28), y_range=(-0.11, 0.11), min_dist=0.065)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_mocap_body("pad_red", (pts[2][0], pts[2][1], 0.001))
            self._set_mocap_body("pad_purple", (pts[3][0], pts[3][1], 0.001))
            self._active_blocks = ["block_red", "block_blue"]
            self._active_pads = ["pad_red", "pad_purple"]
        elif self.scene == "hard":
            pts = self._sample_non_overlapping_xy(5, x_range=(0.16, 0.29), y_range=(-0.12, 0.12), min_dist=0.060)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_free_body("block_purple", (pts[2][0], pts[2][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_mocap_body("pad_red", (pts[3][0], pts[3][1], 0.001))
            self._set_mocap_body("pad_purple", (pts[4][0], pts[4][1], 0.001))
            self._active_blocks = ["block_red", "block_blue", "block_purple"]
            self._active_pads = ["pad_red", "pad_purple"]
        elif self.scene == "ood":
            pts = self._sample_non_overlapping_xy(4, x_range=(0.16, 0.28), y_range=(-0.11, 0.11), min_dist=0.065)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M), yaw_rad=self._sample_cube_yaw())
            self._set_mocap_body("pad_red", (pts[2][0], pts[2][1], 0.001))
            self._set_mocap_body("pad_green", (pts[3][0], pts[3][1], 0.001))
            self._active_blocks = ["block_red", "block_blue"]
            self._active_pads = ["pad_red", "pad_green"]
        else:
            raise ValueError(f"Unknown scene: {self.scene}")

        # Set clean elbow-up home pose above workspace with jaws open
        home_q = self._solve_ik(np.array([0.21, 0.0, 0.16]), q_init=self._q_nom.copy())
        self.data.qpos[self._arm_qpos_adr] = home_q
        self.data.qpos[self._gear_qpos_adr] = GEAR_OPEN_RAD
        self.data.qpos[self._jaw_l_qpos_adr] = -JAW_OPEN_M
        self.data.qpos[self._jaw_r_qpos_adr] = JAW_OPEN_M
        self.data.ctrl[self._arm_act_ids] = home_q
        self.data.ctrl[self._gear_act_id] = GEAR_OPEN_RAD
        self.data.ctrl[self._jaw_l_act_id] = -JAW_OPEN_M
        self.data.ctrl[self._jaw_r_act_id] = JAW_OPEN_M
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        return self.get_fk_state()

    def close(self) -> None:
        self._renderer.close()

    # ------------------------------------------------------------------
    # 7-DOF Damped Least-Squares IK (Gripper local +Y pointing straight down -Z)
    # ------------------------------------------------------------------

    def _solve_ik(
        self,
        target_xyz: np.ndarray,
        q_init: np.ndarray | None = None,
        yaw_deg: float | None = None,
        max_iters: int = 160,
        damping: float = 0.035,
        tol: float = 1.2e-3,
    ) -> np.ndarray:
        """Solve 7-DOF ElRobot IK placing `pinch_site` at `target_xyz` with jaws pointing straight down (-Z)
        and rotated around world +Z by `yaw_deg` (CCW viewed from above, clamped to [-90, +90])."""
        q = (
            self.data.qpos[self._arm_qpos_adr].copy()
            if q_init is None
            else np.asarray(q_init, dtype=np.float64).copy()
        )
        # Seed base yaw rev_motor_01 toward atan2(y, x)
        if q_init is not None:
            q[0] = float(np.clip(math.atan2(target_xyz[1], max(0.05, target_xyz[0])), self._arm_lo[0], self._arm_hi[0]))

        yaw_c = float(np.clip(self._gripper_yaw_deg if yaw_deg is None else yaw_deg, -90.0, 90.0))
        yaw_rad = math.radians(yaw_c)

        self._ik_data.qpos[:] = self.data.qpos[:]
        az = math.atan2(target_xyz[1], max(0.05, target_xyz[0]))
        # Vertical (0 deg) for grasps/placements <= 8.5cm; gently pitch forward at higher Z
        # so rev_motor_06 (+101 deg limit) never saturates while lifting or hovering.
        des_pitch_deg = 0.0 if target_xyz[2] <= 0.085 else min(34.0, (target_xyz[2] - 0.085) * 320.0)
        th = math.radians(des_pitch_deg)
        f_des = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), -math.cos(th)], dtype=np.float64)
        c_world = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
        c_des = c_world - float(np.dot(c_world, f_des)) * f_des
        c_norm = float(np.linalg.norm(c_des))
        target_cam_fwd = (c_des / c_norm) if c_norm > 1e-6 else np.array([math.cos(th) * math.cos(az), math.cos(th) * math.sin(az), math.sin(th)])
        w_ori = 0.22 if target_xyz[2] <= 0.085 else 0.12

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(max_iters):
            self._ik_data.qpos[self._arm_qpos_adr] = q
            mujoco.mj_fwdPosition(self.model, self._ik_data)

            pos = self._ik_data.site_xpos[self._pinch_site_id]
            rot_g = self._ik_data.xmat[self._gripper_body_id].reshape(3, 3)

            err_pos = target_xyz - pos
            # Gripper fingers extend along Gripper_Base local +Y -> align with f_des
            err_down = np.cross(rot_g[:, 1], f_des)
            # Rotate wrist camera side (local +Z) by yaw_deg CCW around world +Z
            err_yaw = np.cross(rot_g[:, 2], target_cam_fwd)
            err_ori = err_down + 0.55 * err_yaw

            if np.linalg.norm(err_pos) < tol and np.linalg.norm(err_down) < 0.02 and np.linalg.norm(err_yaw) < 0.03:
                break

            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._pinch_site_id)
            jp = jacp[:, self._arm_dof_adr]  # (3, 7)
            jr = jacr[:, self._arm_dof_adr]  # (3, 7)

            J = np.vstack([jp, w_ori * jr])
            e = np.concatenate([err_pos, w_ori * err_ori])

            jjt = J @ J.T + (damping**2) * np.eye(J.shape[0])
            j_pinv = J.T @ np.linalg.inv(jjt)
            # Null-space posture pull keeps 7-DOF arm cleanly elbow-up without fighting wrist yaw (q[6])
            null_proj = np.eye(7) - j_pinv @ J
            q_pref = self._q_nom.copy()
            q_pref[0] = float(np.clip(math.atan2(target_xyz[1], max(0.05, target_xyz[0])), self._arm_lo[0], self._arm_hi[0]))
            q_pref[6] = q[6]
            dq = j_pinv @ e + 0.08 * (null_proj @ (q_pref - q))
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, self._arm_lo, self._arm_hi)

        return q

    # ------------------------------------------------------------------
    # Camera rendering & Forward Kinematics
    # ------------------------------------------------------------------

    def _render_camera(self, camera_name: str) -> np.ndarray:
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found")
        if camera_name in ("front", "handcam_rgb"):
            self._last_camera = camera_name
        self._renderer.update_scene(self.data, camera=cam_id)
        return self._renderer.render().copy()

    def project_image_point(self, u: float, v: float, plane_z: float = CUBE_HALF_M) -> dict[str, Any]:
        """Tool (pure FK + pinhole): Project normalized pixel (u, v) in [0,1]x[0,1] onto z=plane_z."""
        mujoco.mj_kinematics(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self._last_camera)
        pos = self.data.cam_xpos[cam_id].copy()
        rot = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        right = rot[:, 0]
        up = rot[:, 1]
        forward = -rot[:, 2]
        fovy_deg = float(self.model.cam_fovy[cam_id])
        aspect = self.width / self.height

        half_h = math.tan(math.radians(fovy_deg / 2.0))
        half_w = half_h * aspect
        sx = (2.0 * float(np.clip(u, 0.0, 1.0))) - 1.0
        sy = 1.0 - (2.0 * float(np.clip(v, 0.0, 1.0)))
        ray = forward + sx * half_w * right + sy * half_h * up

        if ray[2] >= -1e-4:
            res = {"camera": self._last_camera, "error": "Ray does not intersect table plane"}
        else:
            t = (plane_z - pos[2]) / ray[2]
            pt = pos + t * ray
            res = {
                "camera": self._last_camera,
                "u": round(float(u), 3),
                "v": round(float(v), 3),
                "plane_z": round(float(plane_z), 3),
                "world_xyz": [round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)],
            }
        self._record("project_image_point", {"u": u, "v": v, "plane_z": plane_z}, res)
        return res

    def _camera_fk(self, camera_name: str) -> dict[str, Any]:
        mujoco.mj_kinematics(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        pos = self.data.cam_xpos[cam_id].copy()
        rot = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        right = rot[:, 0]
        up = rot[:, 1]
        forward = -rot[:, 2]
        fovy_deg = float(self.model.cam_fovy[cam_id])
        aspect = self.width / self.height
        half_h = math.tan(math.radians(fovy_deg / 2.0))
        half_w = half_h * aspect
        fovx_deg = math.degrees(2.0 * math.atan(half_w))
        dfov_deg = math.degrees(2.0 * math.atan(math.hypot(half_w, half_h)))

        info: dict[str, Any] = {
            "camera": camera_name,
            "resolution": [self.width, self.height],
            "pos_xyz": [round(float(v), 4) for v in pos],
            "forward_xyz": [round(float(v), 4) for v in forward],
            "right_xyz": [round(float(v), 4) for v in right],
            "up_xyz": [round(float(v), 4) for v in up],
            "fovy_deg": round(fovy_deg, 2),
            "fovx_deg": round(fovx_deg, 2),
            "dfov_deg": round(dfov_deg, 2),
        }

        if forward[2] < -0.15 and pos[2] > 0.01:
            t_center = -pos[2] / forward[2]
            center_xy = pos[:2] + t_center * forward[:2]
            info["table_center_xy"] = [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)]
            corners_xy = []
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    ray = forward + sx * half_w * right + sy * half_h * up
                    if ray[2] < -1e-3:
                        t = -pos[2] / ray[2]
                        pt = pos + t * ray
                        corners_xy.append(pt[:2])
            if len(corners_xy) == 4:
                pts = np.asarray(corners_xy)
                info["table_visible_bounds"] = {
                    "x_min": round(float(pts[:, 0].min()), 3),
                    "x_max": round(float(pts[:, 0].max()), 3),
                    "y_min": round(float(pts[:, 1].min()), 3),
                    "y_max": round(float(pts[:, 1].max()), 3),
                }
        return info

    def _record(self, tool: str, args: dict[str, Any], summary: dict[str, Any]) -> None:
        self._step_counter += 1
        self.history.append(StepRecord(step=self._step_counter, tool=tool, args=args, summary=summary))

    # ------------------------------------------------------------------
    # Agent Tools (exact parity with root sim_tools.py)
    # ------------------------------------------------------------------

    def get_fk_state(self) -> dict[str, Any]:
        mujoco.mj_kinematics(self.model, self.data)
        tcp_pos = self.data.sensor("pinch_pos").data.copy()
        tcp_quat = self.data.sensor("pinch_quat").data.copy()
        qpos = self.data.qpos[self._arm_qpos_adr].copy()
        jaw_r = float(self.data.qpos[self._jaw_r_qpos_adr])
        closed_ratio = float(np.clip(jaw_r / max(1e-6, JAW_CLOSE_M), 0.0, 1.0))

        result = {
            "robot": "normacore_elrobot_7dof",
            "ee_pos_xyz": [round(float(v), 4) for v in tcp_pos],
            "ee_quat_wxyz": [round(float(v), 4) for v in tcp_quat],
            "gripper_yaw_deg": round(float(self._gripper_yaw_deg), 1),
            "gripper_closed_ratio": round(closed_ratio, 3),
            "joint_angles_rad": [round(float(v), 3) for v in qpos],
            "workspace_bounds": {
                "x": [float(WORKSPACE_BOUNDS_LO[0]), float(WORKSPACE_BOUNDS_HI[0])],
                "y": [float(WORKSPACE_BOUNDS_LO[1]), float(WORKSPACE_BOUNDS_HI[1])],
                "z": [float(WORKSPACE_BOUNDS_LO[2]), float(WORKSPACE_BOUNDS_HI[2])],
            },
            "wrist_camera_fk": self._camera_fk("handcam_rgb"),
            "front_camera_fk": self._camera_fk("front"),
        }
        self._record("get_fk_state", {}, {"ee_pos_xyz": result["ee_pos_xyz"]})
        return result

    def look_at_scene(self) -> tuple[dict[str, Any], np.ndarray]:
        img = self._render_camera("front")
        meta = {
            "view": "front_scene",
            "camera_fk": self._camera_fk("front"),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("pinch_pos").data],
        }
        self._record("look_at_scene", {}, meta)
        return meta, img

    def look_wrist(self) -> tuple[dict[str, Any], np.ndarray]:
        img = self._render_camera("handcam_rgb")
        meta = {
            "view": "wrist_cam",
            "camera_fk": self._camera_fk("handcam_rgb"),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("pinch_pos").data],
        }
        self._record("look_wrist", {}, {"table_center_xy": meta["camera_fk"].get("table_center_xy")})
        return meta, img

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        interp_steps: int = 160,
        settle_steps: int = 50,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Move ElRobot parallel-jaw pinch point smoothly to (x, y, z) keeping jaws vertical."""
        target = np.clip(np.array([x, y, z], dtype=np.float64), WORKSPACE_BOUNDS_LO, WORKSPACE_BOUNDS_HI)
        start_xyz = self.data.sensor("pinch_pos").data.copy()
        dist = float(np.linalg.norm(target - start_xyz))
        n_waypoints = max(4, int(math.ceil(dist / 0.015)))
        substeps_per_wp = max(8, interp_steps // n_waypoints)

        q_curr = self.data.qpos[self._arm_qpos_adr].copy()
        for wp_idx in range(1, n_waypoints + 1):
            alpha = wp_idx / n_waypoints
            wp_xyz = (1.0 - alpha) * start_xyz + alpha * target
            q_next = self._solve_ik(wp_xyz, q_init=q_curr)
            for s in range(1, substeps_per_wp + 1):
                beta = s / substeps_per_wp
                self.data.ctrl[self._arm_act_ids] = (1.0 - beta) * q_curr + beta * q_next
                self._step_physics()
            q_curr = q_next

        self.data.ctrl[self._arm_act_ids] = q_curr
        for _ in range(settle_steps):
            self._step_physics()
        mujoco.mj_forward(self.model, self.data)

        final_tcp = self.data.sensor("pinch_pos").data.copy()
        img = self._render_camera("handcam_rgb")
        meta = {
            "requested_xyz": [round(float(x), 4), round(float(y), 4), round(float(z), 4)],
            "reached_xyz": [round(float(v), 4) for v in final_tcp],
            "error_m": round(float(np.linalg.norm(target - final_tcp)), 4),
            "wrist_camera_fk": self._camera_fk("handcam_rgb"),
        }
        self._record("move_to", {"x": x, "y": y, "z": z}, {"reached_xyz": meta["reached_xyz"]})
        return meta, img

    def rotate_gripper(
        self,
        yaw_deg: float,
        interp_steps: int = 90,
        settle_steps: int = 40,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Rotate gripper around vertical world +Z axis to `yaw_deg` in [-90, +90] (CCW from above).
        Persists across subsequent `move_to()` calls so jaws stay aligned with rotated cubes."""
        start_yaw = float(self._gripper_yaw_deg)
        target_yaw = float(np.clip(float(yaw_deg), -90.0, 90.0))
        self._gripper_yaw_deg = target_yaw
        hold_xyz = self.data.sensor("pinch_pos").data.copy()

        n_waypoints = max(3, int(math.ceil(abs(target_yaw - start_yaw) / 10.0)))
        substeps_per_wp = max(8, interp_steps // n_waypoints)
        q_curr = self.data.qpos[self._arm_qpos_adr].copy()
        for wp_idx in range(1, n_waypoints + 1):
            alpha = wp_idx / n_waypoints
            wp_yaw = start_yaw + alpha * (target_yaw - start_yaw)
            q_next = self._solve_ik(hold_xyz, q_init=q_curr, yaw_deg=wp_yaw)
            for s in range(1, substeps_per_wp + 1):
                beta = s / substeps_per_wp
                self.data.ctrl[self._arm_act_ids] = (1.0 - beta) * q_curr + beta * q_next
                self._step_physics()
            q_curr = q_next

        self.data.ctrl[self._arm_act_ids] = q_curr
        for _ in range(settle_steps):
            self._step_physics()
        mujoco.mj_forward(self.model, self.data)

        rot_g = self.data.xmat[self._gripper_body_id].reshape(3, 3)
        actual_yaw_deg = math.degrees(math.atan2(float(rot_g[1, 2]), float(rot_g[0, 2])))
        img = self._render_camera("handcam_rgb")
        meta = {
            "requested_yaw_deg": round(target_yaw, 1),
            "actual_yaw_deg": round(actual_yaw_deg, 1),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("pinch_pos").data],
            "wrist_camera_fk": self._camera_fk("handcam_rgb"),
        }
        self._record("rotate_gripper", {"yaw_deg": target_yaw}, {"actual_yaw_deg": meta["actual_yaw_deg"]})
        return meta, img

    def look_overhead(
        self,
        x: float = 0.21,
        y: float = 0.0,
        z: float = 0.17,
    ) -> tuple[dict[str, Any], np.ndarray]:
        meta, img = self.move_to(x=x, y=y, z=z)
        meta["view"] = "overhead_wrist"
        return meta, img

    def set_gripper(
        self,
        state: Literal["open", "close"],
        settle_steps: int = 120,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Symmetrically open or close ElRobot's parallel jaws."""
        l0 = float(self.data.ctrl[self._jaw_l_act_id])
        r0 = float(self.data.ctrl[self._jaw_r_act_id])
        g0 = float(self.data.ctrl[self._gear_act_id])
        l1 = -JAW_CLOSE_M if state == "close" else -JAW_OPEN_M
        r1 = JAW_CLOSE_M if state == "close" else JAW_OPEN_M
        g1 = GEAR_CLOSE_RAD if state == "close" else GEAR_OPEN_RAD

        ramp = 60
        for s in range(1, ramp + 1):
            a = s / ramp
            self.data.ctrl[self._jaw_l_act_id] = l0 + (l1 - l0) * a
            self.data.ctrl[self._jaw_r_act_id] = r0 + (r1 - r0) * a
            self.data.ctrl[self._gear_act_id] = g0 + (g1 - g0) * a
            self._step_physics()
        self.data.ctrl[self._jaw_l_act_id] = l1
        self.data.ctrl[self._jaw_r_act_id] = r1
        self.data.ctrl[self._gear_act_id] = g1
        for _ in range(settle_steps):
            self._step_physics()
        mujoco.mj_forward(self.model, self.data)

        jaw_r = float(self.data.qpos[self._jaw_r_qpos_adr])
        closed_ratio = float(np.clip(jaw_r / max(1e-6, JAW_CLOSE_M), 0.0, 1.0))
        img = self._render_camera("handcam_rgb")
        meta = {
            "gripper_state": state,
            "gripper_closed_ratio": round(closed_ratio, 3),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("pinch_pos").data],
        }
        self._record("set_gripper", {"state": state}, {"gripper_closed_ratio": meta["gripper_closed_ratio"]})
        return meta, img

    def get_ground_truth_debug(self) -> dict[str, Any]:
        """Oracle/eval helper (NOT exposed to the agent): object and pad poses."""
        mujoco.mj_forward(self.model, self.data)
        blocks = {
            b: [round(float(v), 4) for v in self.data.sensor(f"{b}_pos").data]
            for b in self._active_blocks
        }
        pads = {
            p: [round(float(v), 4) for v in self.data.sensor(f"{p}_pos").data]
            for p in self._active_pads
        }
        return {"blocks": blocks, "pads": pads}

    @staticmethod
    def encode_image_data_uri(img: np.ndarray) -> str:
        return _array_to_data_uri(img)

    @staticmethod
    def save_image(img: np.ndarray, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out)
        return out
