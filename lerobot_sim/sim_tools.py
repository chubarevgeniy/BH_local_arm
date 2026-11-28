"""MuJoCo tool-based robot environment wrapper for LeRobot SO-101 Follower arm.

Mirrors the exact zero-leakage tool interface of root `sim_tools.py` (Panda):
- `look_at_scene()`      -> Calibrated front camera (default: 30 cm height, 50 cm from base, 45 deg down, OV9732 optics @ 640x480)
- `look_overhead(x,y,z)` -> Move wrist camera high above tabletop & capture top-down view
- `look_wrist()`         -> Capture wrist-mounted OV9732 camera (`handcam_rgb`, 70 deg VFOV / ~100 deg DFOV)
- `get_fk_state()`       -> Exact joint angles, pinch pose, gripper ratio, workspace bounds, camera FKs
- `project_image_point(u, v, plane_z)` -> Pure FK + pinhole ray-plane intersection (zero GT leakage)
- `move_to(x, y, z)`     -> Damped Least-Squares Jacobian IK keeping gripper vertical (-Z) + smooth servo tracking
- `set_gripper(state)`   -> Open / close SO-101 moving jaw with STS3215 torque control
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
from PIL import Image


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SCENE_XML = ASSETS_DIR / "so101_scene.xml"

# SO-101 safe top-down manipulation bounds (meters, relative to robot base at 0,0,0)
WORKSPACE_BOUNDS_LO = np.array([0.13, -0.18, 0.012], dtype=np.float64)
WORKSPACE_BOUNDS_HI = np.array([0.34, 0.18, 0.18], dtype=np.float64)

GRIPPER_OPEN_RAD = 0.88   # ~6.5 cm jaw opening (comfortably clears 3.0 cm cubes)
GRIPPER_CLOSE_RAD = -0.08  # firm clamp around 3.0 cm cubes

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


class LeRobotToolEnv:
    """Tool-oriented MuJoCo environment for the LeRobot SO-101 Follower arm."""

    def __init__(
        self,
        scene: Literal["arrange", "pick", "hard", "ood"] = "arrange",
        width: int = 640,
        height: int = 480,
        seed: int = 42,
        front_cam_height_m: float = 0.30,
        front_cam_dist_m: float = 0.50,
        front_cam_pitch_deg: float = 45.0,
        front_cam_fovy_deg: float = 65.0,
        wrist_cam_fovy_deg: float = 70.0,
    ) -> None:
        self.scene = scene
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        # Apply configurable camera rig geometry & LeRobot OV9732 optics
        self._configure_cameras(
            front_height=front_cam_height_m,
            front_dist=front_cam_dist_m,
            front_pitch_deg=front_cam_pitch_deg,
            front_fovy=front_cam_fovy_deg,
            wrist_fovy=wrist_cam_fovy_deg,
        )

        # Joint & site IDs for SO-101
        self._arm_joint_names = [
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        ]
        self._arm_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in self._arm_joint_names
        ]
        self._arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self._arm_jnt_ids], dtype=int)
        self._arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self._arm_jnt_ids], dtype=int)
        self._arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self._arm_joint_names],
            dtype=int,
        )
        self._arm_lo = self.model.jnt_range[self._arm_jnt_ids, 0].copy()
        self._arm_hi = self.model.jnt_range[self._arm_jnt_ids, 1].copy()

        self._gripper_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        self._gripper_qpos_adr = int(self.model.jnt_qposadr[self._gripper_jnt_id])
        self._gripper_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")

        self._pinch_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        self._gripper_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

        self.history: list[StepRecord] = []
        self._step_counter = 0
        self._last_camera: str = "front"
        self._active_blocks: list[str] = []
        self._active_pads: list[str] = []

        self.reset(seed=seed)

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

        # Front camera sits at (front_dist, 0, front_height), looking toward -X tilted down by front_pitch_deg
        self.model.cam_pos[front_id] = np.array([front_dist, 0.0, front_height], dtype=np.float64)
        pitch = math.radians(front_pitch_deg)
        right = np.array([0.0, 1.0, 0.0])
        forward = np.array([-math.cos(pitch), 0.0, -math.sin(pitch)])
        # MuJoCo camera frame: +X=right, +Y=up, +Z=-forward -> up = (-forward) x right = right x forward
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)
        rot = np.column_stack([right, up, -forward])
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        self.model.cam_quat[front_id] = quat
        self.model.cam_fovy[front_id] = float(front_fovy)
        self.model.cam_fovy[wrist_id] = float(wrist_fovy)

    def _set_free_body(self, body_name: str, xyz: tuple[float, float, float]) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        jnt_id = int(self.model.body_jntadr[bid])
        qadr = int(self.model.jnt_qposadr[jnt_id])
        vadr = int(self.model.jnt_dofadr[jnt_id])
        self.data.qpos[qadr : qadr + 3] = xyz
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[vadr : vadr + 6] = 0.0

    def _set_mocap_body(self, body_name: str, xyz: tuple[float, float, float]) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        mid = int(self.model.body_mocapid[bid])
        self.data.mocap_pos[mid] = xyz
        self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    def _sample_non_overlapping_xy(
        self,
        count: int,
        x_range: tuple[float, float] = (0.17, 0.29),
        y_range: tuple[float, float] = (-0.12, 0.12),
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
            fallback = [(0.21, -0.07), (0.21, 0.07), (0.27, 0.0), (0.26, -0.09), (0.26, 0.09)]
            pts = fallback[:count]
        return pts

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)
        self.history.clear()
        self._step_counter = 0

        # Hide all objects off-table first
        for b in ("block_red", "block_blue", "block_purple"):
            self._set_free_body(b, (2.0, 2.0, CUBE_HALF_M))
        for p in ("pad_red", "pad_purple", "pad_green"):
            self._set_mocap_body(p, (2.0, 2.0, -1.0))

        # Place scene-specific cubes & target pads inside SO-101 workspace
        if self.scene == "pick":
            (rx, ry), = self._sample_non_overlapping_xy(1, x_range=(0.18, 0.28), y_range=(-0.09, 0.09))
            self._set_free_body("block_red", (rx, ry, CUBE_HALF_M))
            self._active_blocks = ["block_red"]
            self._active_pads = []
        elif self.scene == "arrange":
            pts = self._sample_non_overlapping_xy(4, x_range=(0.17, 0.29), y_range=(-0.12, 0.12), min_dist=0.068)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M))
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M))
            self._set_mocap_body("pad_red", (pts[2][0], pts[2][1], 0.001))
            self._set_mocap_body("pad_purple", (pts[3][0], pts[3][1], 0.001))
            self._active_blocks = ["block_red", "block_blue"]
            self._active_pads = ["pad_red", "pad_purple"]
        elif self.scene == "hard":
            pts = self._sample_non_overlapping_xy(5, x_range=(0.17, 0.30), y_range=(-0.13, 0.13), min_dist=0.062)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M))
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M))
            self._set_free_body("block_purple", (pts[2][0], pts[2][1], CUBE_HALF_M))
            self._set_mocap_body("pad_red", (pts[3][0], pts[3][1], 0.001))
            self._set_mocap_body("pad_purple", (pts[4][0], pts[4][1], 0.001))
            self._active_blocks = ["block_red", "block_blue", "block_purple"]
            self._active_pads = ["pad_red", "pad_purple"]
        elif self.scene == "ood":
            pts = self._sample_non_overlapping_xy(4, x_range=(0.17, 0.29), y_range=(-0.12, 0.12), min_dist=0.065)
            self._set_free_body("block_red", (pts[0][0], pts[0][1], CUBE_HALF_M))
            self._set_free_body("block_blue", (pts[1][0], pts[1][1], CUBE_HALF_M))
            self._set_mocap_body("pad_red", (pts[2][0], pts[2][1], 0.001))
            self._set_mocap_body("pad_green", (pts[3][0], pts[3][1], 0.001))
            self._active_blocks = ["block_red", "block_blue"]
            self._active_pads = ["pad_red", "pad_green"]
        else:
            raise ValueError(f"Unknown scene: {self.scene}")

        # Move arm to clean ready home pose above workspace center (gripper open & pointing straight down)
        home_q = self._solve_ik(np.array([0.22, 0.0, 0.13]), q_init=np.array([0.0, -0.55, 0.65, 1.35, 0.0]))
        self.data.qpos[self._arm_qpos_adr] = home_q
        self.data.qpos[self._gripper_qpos_adr] = GRIPPER_OPEN_RAD
        self.data.ctrl[self._arm_act_ids] = home_q
        self.data.ctrl[self._gripper_act_id] = GRIPPER_OPEN_RAD
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        return self.get_fk_state()

    def close(self) -> None:
        self._renderer.close()

    # ------------------------------------------------------------------
    # Inverse Kinematics (Damped Least-Squares for vertical top-down SO-101)
    # ------------------------------------------------------------------

    def _solve_ik(
        self,
        target_xyz: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iters: int = 120,
        damping: float = 0.035,
        tol: float = 1.5e-3,
    ) -> np.ndarray:
        """Solve 5-DOF SO-101 IK placing `pinch_site` at `target_xyz` with gripper pointing straight down (-Z)."""
        q = (
            self.data.qpos[self._arm_qpos_adr].copy()
            if q_init is None
            else np.asarray(q_init, dtype=np.float64).copy()
        )
        # Seed shoulder_pan directly toward atan2(y, x) for fast convergence without local minima
        pan_guess = float(np.clip(-math.atan2(target_xyz[1], max(0.05, target_xyz[0])), self._arm_lo[0], self._arm_hi[0]))
        if q_init is not None:
            q[0] = pan_guess

        self._ik_data.qpos[:] = self.data.qpos[:]
        z_world_up = np.array([0.0, 0.0, 1.0])
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(max_iters):
            self._ik_data.qpos[self._arm_qpos_adr] = q
            mujoco.mj_fwdPosition(self.model, self._ik_data)

            pos = self._ik_data.site_xpos[self._pinch_site_id]
            rot_g = self._ik_data.xmat[self._gripper_body_id].reshape(3, 3)

            err_pos = target_xyz - pos
            # Align gripper local +Z with world +Z so fingers (-Z) point straight down
            err_down = np.cross(rot_g[:, 2], z_world_up)
            # Keep wrist_roll near 0 so wrist camera stays cleanly aligned
            err_roll = np.array([-q[4]])

            if np.linalg.norm(err_pos) < tol and np.linalg.norm(err_down) < 0.025:
                break

            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._pinch_site_id)
            jp = jacp[:, self._arm_dof_adr]  # (3, 5)
            jr = jacr[:, self._arm_dof_adr]  # (3, 5)

            # Stack weighted position (3) + downward orientation (3) + wrist_roll reg (1)
            # Relax vertical constraint slightly at high z (>0.12m) so wrist_flex never saturates
            w_ori = 0.22 if target_xyz[2] <= 0.11 else 0.08
            w_roll = 0.06
            j_roll = np.zeros((1, 5), dtype=np.float64)
            j_roll[0, 4] = 1.0

            J = np.vstack([jp, w_ori * jr, w_roll * j_roll])
            e = np.concatenate([err_pos, w_ori * err_down, w_roll * err_roll])

            # Damped least squares: dq = J^T (J J^T + lam^2 I)^-1 e
            jjt = J @ J.T + (damping**2) * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(jjt, e)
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
        """Tool (pure FK + pinhole): Project normalized image pixel (u, v) in [0,1]x[0,1] onto z=plane_z."""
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

        info: dict[str, Any] = {
            "camera": camera_name,
            "resolution": [self.width, self.height],
            "pos_xyz": [round(float(v), 4) for v in pos],
            "forward_xyz": [round(float(v), 4) for v in forward],
            "right_xyz": [round(float(v), 4) for v in right],
            "up_xyz": [round(float(v), 4) for v in up],
            "fovy_deg": round(fovy_deg, 2),
            "fovx_deg": round(fovx_deg, 2),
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
        qpos = np.concatenate([self.data.qpos[self._arm_qpos_adr], [self.data.qpos[self._gripper_qpos_adr]]])
        # Normalized closed ratio: 0.0 = open, 1.0 = closed
        g_q = float(self.data.qpos[self._gripper_qpos_adr])
        closed_ratio = float(np.clip((GRIPPER_OPEN_RAD - g_q) / (GRIPPER_OPEN_RAD - GRIPPER_CLOSE_RAD), 0.0, 1.0))

        result = {
            "robot": "lerobot_so101",
            "ee_pos_xyz": [round(float(v), 4) for v in tcp_pos],
            "ee_quat_wxyz": [round(float(v), 4) for v in tcp_quat],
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
        """Tool: Move SO-101 gripper pinch point smoothly to world (x, y, z) keeping fingers vertical."""
        target = np.clip(np.array([x, y, z], dtype=np.float64), WORKSPACE_BOUNDS_LO, WORKSPACE_BOUNDS_HI)
        start_xyz = self.data.sensor("pinch_pos").data.copy()
        dist = float(np.linalg.norm(target - start_xyz))
        n_waypoints = max(4, int(math.ceil(dist / 0.015)))
        substeps_per_wp = max(8, interp_steps // n_waypoints)

        # Cartesian linear waypoints solved sequentially via warm-started IK (prevents sweeping into cubes)
        q_curr = self.data.qpos[self._arm_qpos_adr].copy()
        for wp_idx in range(1, n_waypoints + 1):
            alpha = wp_idx / n_waypoints
            wp_xyz = (1.0 - alpha) * start_xyz + alpha * target
            q_next = self._solve_ik(wp_xyz, q_init=q_curr)
            for s in range(1, substeps_per_wp + 1):
                beta = s / substeps_per_wp
                self.data.ctrl[self._arm_act_ids] = (1.0 - beta) * q_curr + beta * q_next
                mujoco.mj_step(self.model, self.data)
            q_curr = q_next

        # Final settle
        self.data.ctrl[self._arm_act_ids] = q_curr
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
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

    def look_overhead(
        self,
        x: float = 0.22,
        y: float = 0.0,
        z: float = 0.14,
    ) -> tuple[dict[str, Any], np.ndarray]:
        meta, img = self.move_to(x=x, y=y, z=z)
        meta["view"] = "overhead_wrist"
        return meta, img

    def set_gripper(
        self,
        state: Literal["open", "close"],
        settle_steps: int = 120,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Open or close the SO-101 moving jaw smoothly."""
        q_start = float(self.data.ctrl[self._gripper_act_id])
        q_target = GRIPPER_CLOSE_RAD if state == "close" else GRIPPER_OPEN_RAD
        ramp = 60
        for s in range(1, ramp + 1):
            self.data.ctrl[self._gripper_act_id] = q_start + (q_target - q_start) * (s / ramp)
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[self._gripper_act_id] = q_target
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        g_q = float(self.data.qpos[self._gripper_qpos_adr])
        closed_ratio = float(np.clip((GRIPPER_OPEN_RAD - g_q) / (GRIPPER_OPEN_RAD - GRIPPER_CLOSE_RAD), 0.0, 1.0))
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
