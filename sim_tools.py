"""Lightweight MuJoCo tool-based robot environment wrapper over gym-hil (Franka Panda).

Designed for tool-calling VLM / local agent experiments:
- Scene & wrist cameras (offscreen RGB renders, base64-ready for VLM APIs / Distil Labs)
- Forward kinematics (end-effector pose, joint angles, wrist camera pose & tabletop projection)
- Motion primitives via operational space control (move_to, look_overhead, set_gripper)
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from PIL import Image

from gym_hil.envs.panda_arrange_boxes_gym_env import PandaArrangeBoxesGymEnv
from gym_hil.envs.panda_pick_gym_env import PandaPickCubeGymEnv
from gym_hil.mujoco_gym_env import GymRenderingSpec, MAX_GRIPPER_COMMAND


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


class RobotToolEnv:
    """Tool-oriented interface around MuJoCo Franka Panda tabletop scenes."""

    def __init__(
        self,
        scene: Literal["arrange", "pick"] = "arrange",
        width: int = 480,
        height: int = 480,
        seed: int = 42,
    ) -> None:
        spec = GymRenderingSpec(height=height, width=width)
        if scene == "arrange":
            self.env = PandaArrangeBoxesGymEnv(
                seed=seed,
                render_spec=spec,
                image_obs=False,
                reward_type="sparse",
            )
        elif scene == "pick":
            self.env = PandaPickCubeGymEnv(
                seed=seed,
                render_spec=spec,
                image_obs=False,
                reward_type="sparse",
                random_block_position=True,
            )
        else:
            raise ValueError(f"Unknown scene: {scene}")

        self.scene = scene
        self.width = width
        self.height = height
        self.history: list[StepRecord] = []
        self._step_counter = 0
        self._last_camera: str = "front"

        self.env.reset(seed=seed)

    @property
    def model(self) -> mujoco.MjModel:
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.env.data

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        self.env.reset(seed=seed)
        self.history.clear()
        self._step_counter = 0
        return self.get_fk_state()

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------------
    # Camera rendering & Forward Kinematics
    # ------------------------------------------------------------------

    def _render_camera(self, camera_name: str) -> np.ndarray:
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found")
        self._last_camera = camera_name
        self.env._viewer.update_scene(self.data, camera=cam_id)
        return self.env._viewer.render().copy()

    def project_image_point(self, u: float, v: float, plane_z: float = 0.02) -> dict[str, Any]:
        """Tool (pure FK + pinhole): Project normalized image pixel (u, v) in [0,1]x[0,1] onto horizontal plane z=plane_z.
        u=0 is left edge, u=1 is right edge; v=0 is top edge, v=1 is bottom edge.
        """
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
        # u in [0,1] -> sx in [-1, 1]; v in [0,1] (top->bottom) -> sy in [1, -1]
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
        """Compute camera world pose and tabletop (z=0) ground projection via MuJoCo FK."""
        mujoco.mj_kinematics(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        pos = self.data.cam_xpos[cam_id].copy()
        rot = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        # MuJoCo camera looks along -Z, +X right, +Y up
        right = rot[:, 0]
        up = rot[:, 1]
        forward = -rot[:, 2]
        fovy_deg = float(self.model.cam_fovy[cam_id])
        aspect = self.width / self.height

        info: dict[str, Any] = {
            "camera": camera_name,
            "pos_xyz": [round(float(v), 4) for v in pos],
            "forward_xyz": [round(float(v), 4) for v in forward],
            "right_xyz": [round(float(v), 4) for v in right],
            "up_xyz": [round(float(v), 4) for v in up],
            "fovy_deg": round(fovy_deg, 2),
        }

        # Project center ray & 4 image corners onto the table plane (z = 0) if looking downward
        if forward[2] < -0.15 and pos[2] > 0.01:
            t_center = -pos[2] / forward[2]
            center_xy = pos[:2] + t_center * forward[:2]
            info["table_center_xy"] = [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)]

            half_h = math.tan(math.radians(fovy_deg / 2.0))
            half_w = half_h * aspect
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
        self.history.append(
            StepRecord(step=self._step_counter, tool=tool, args=args, summary=summary)
        )

    # ------------------------------------------------------------------
    # Agent Tools
    # ------------------------------------------------------------------

    def get_fk_state(self) -> dict[str, Any]:
        """Tool: Read robot forward kinematics, gripper state, workspace bounds, and camera FK."""
        mujoco.mj_kinematics(self.model, self.data)
        tcp_pos = self.data.sensor("2f85/pinch_pos").data.copy()
        tcp_quat = self.data.sensor("2f85/pinch_quat").data.copy()
        qpos = self.data.qpos[self.env._panda_dof_ids].copy()
        gripper_closed = float(self.data.ctrl[self.env._gripper_ctrl_id] / MAX_GRIPPER_COMMAND)

        bounds_lo, bounds_hi = self.env._cartesian_bounds
        result = {
            "ee_pos_xyz": [round(float(v), 4) for v in tcp_pos],
            "ee_quat_wxyz": [round(float(v), 4) for v in tcp_quat],
            "gripper_closed_ratio": round(gripper_closed, 3),
            "joint_angles_rad": [round(float(v), 3) for v in qpos],
            "workspace_bounds": {
                "x": [float(bounds_lo[0]), float(bounds_hi[0])],
                "y": [float(bounds_lo[1]), float(bounds_hi[1])],
                "z": [float(bounds_lo[2]), float(bounds_hi[2])],
            },
            "wrist_camera_fk": self._camera_fk("handcam_rgb"),
            "front_camera_fk": self._camera_fk("front"),
        }
        self._record("get_fk_state", {}, {"ee_pos_xyz": result["ee_pos_xyz"]})
        return result

    def look_at_scene(self) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Capture wide view of the whole tabletop scene from the front camera."""
        img = self._render_camera("front")
        meta = {
            "view": "front_scene",
            "camera_fk": self._camera_fk("front"),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("2f85/pinch_pos").data],
        }
        self._record("look_at_scene", {}, meta)
        return meta, img

    def look_wrist(self) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Capture current wrist-camera view with exact FK pose and tabletop footprint."""
        img = self._render_camera("handcam_rgb")
        meta = {
            "view": "wrist_cam",
            "camera_fk": self._camera_fk("handcam_rgb"),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("2f85/pinch_pos").data],
        }
        self._record("look_wrist", {}, {"table_center_xy": meta["camera_fk"].get("table_center_xy")})
        return meta, img

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        max_steps: int = 30,
        tol: float = 0.008,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Move end-effector to target (x, y, z) using operational space control."""
        lo, hi = self.env._cartesian_bounds
        target = np.clip(np.array([x, y, z], dtype=np.float64), lo, hi)

        steps_taken = 0
        for _ in range(max_steps):
            tcp = self.data.sensor("2f85/pinch_pos").data
            err = target - tcp
            if np.linalg.norm(err) < tol:
                break
            # Limit per-step mocap delta for smooth tracking
            step_delta = np.clip(err, -0.04, 0.04)
            action = np.array([step_delta[0], step_delta[1], step_delta[2], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            # Align mocap to current desired target incrementally
            self.data.mocap_pos[0] = np.clip(tcp + step_delta, lo, hi)
            self.env.apply_action(np.zeros(7, dtype=np.float32))
            steps_taken += 1

        # Settle a couple of control steps at final target
        self.data.mocap_pos[0] = target
        for _ in range(4):
            self.env.apply_action(np.zeros(7, dtype=np.float32))

        final_tcp = self.data.sensor("2f85/pinch_pos").data
        img = self._render_camera("handcam_rgb")
        meta = {
            "requested_xyz": [round(float(x), 4), round(float(y), 4), round(float(z), 4)],
            "reached_xyz": [round(float(v), 4) for v in final_tcp],
            "error_m": round(float(np.linalg.norm(target - final_tcp)), 4),
            "control_steps": steps_taken,
            "wrist_camera_fk": self._camera_fk("handcam_rgb"),
        }
        self._record("move_to", {"x": x, "y": y, "z": z}, {"reached_xyz": meta["reached_xyz"]})
        return meta, img

    def look_overhead(
        self,
        x: float = 0.40,
        y: float = 0.0,
        z: float = 0.46,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Move wrist camera high above (x, y) to inspect tabletop objects top-down."""
        meta, img = self.move_to(x=x, y=y, z=z)
        meta["view"] = "overhead_wrist"
        return meta, img

    def set_gripper(
        self,
        state: Literal["open", "close"],
        settle_steps: int = 8,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Tool: Open or close the gripper and let contacts settle."""
        cmd = 1.0 if state == "close" else -1.0
        for _ in range(settle_steps):
            self.env.apply_action(np.array([0, 0, 0, 0, 0, 0, cmd], dtype=np.float32))
        ratio = float(self.data.ctrl[self.env._gripper_ctrl_id] / MAX_GRIPPER_COMMAND)
        img = self._render_camera("handcam_rgb")
        meta = {
            "gripper_state": state,
            "gripper_closed_ratio": round(ratio, 3),
            "ee_pos_xyz": [round(float(v), 4) for v in self.data.sensor("2f85/pinch_pos").data],
        }
        self._record("set_gripper", {"state": state}, {"gripper_closed_ratio": meta["gripper_closed_ratio"]})
        return meta, img

    def get_ground_truth_debug(self) -> dict[str, Any]:
        """Oracle/eval helper (NOT exposed to the agent): object and target poses."""
        if self.scene == "pick":
            return {
                "block": [round(float(v), 4) for v in self.data.sensor("block_pos").data],
                "success": bool(self.env._is_success()),
            }
        blocks = {
            f"block{i}": [round(float(v), 4) for v in self.data.sensor(f"block{i}_pos").data]
            for i in range(1, self.env.no_blocks + 1)
        }
        targets = {
            f"target{i}": [round(float(v), 4) for v in self.data.sensor(f"target{i}_pos").data]
            for i in range(1, self.env.no_blocks + 1)
        }
        return {"blocks": blocks, "targets": targets, "success": bool(self.env._is_success())}

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        """Tool catalog for prompting a VLM / agent."""
        return [
            {
                "name": "look_at_scene",
                "description": "Capture a wide front-camera image of the entire tabletop and robot.",
                "parameters": {},
            },
            {
                "name": "look_overhead",
                "description": "Move the wrist camera above (x, y, z) to inspect the table from directly above and return the top-down image plus exact visible ground bounds.",
                "parameters": {"x": "float [0.2..0.6]", "y": "float [-0.5..0.5]", "z": "float [0.25..0.5]"},
            },
            {
                "name": "look_wrist",
                "description": "Capture an image from the wrist camera at the current arm pose without moving.",
                "parameters": {},
            },
            {
                "name": "get_fk_state",
                "description": "Return forward kinematics: end-effector (x,y,z), joint angles, gripper state, and camera world poses.",
                "parameters": {},
            },
            {
                "name": "project_image_point",
                "description": "Pure FK pinhole projection: convert normalized pixel (u, v) in [0,1]x[0,1] on the LAST shown image (u=0 left, u=1 right, v=0 top, v=1 bottom) to world (x, y, plane_z) meters on the table.",
                "parameters": {"u": "float [0..1]", "v": "float [0..1]", "plane_z": "float (default 0.02 for cube center, 0.0 for table)"},
            },
            {
                "name": "move_to",
                "description": "Move the gripper pinch point to world coordinates (x, y, z) in meters and return a new wrist camera image.",
                "parameters": {"x": "float", "y": "float", "z": "float"},
            },
            {
                "name": "set_gripper",
                "description": "Open or close the parallel gripper fingers.",
                "parameters": {"state": "'open' | 'close'"},
            },
        ]

    @staticmethod
    def encode_image_data_uri(img: np.ndarray) -> str:
        """Encode RGB array as base64 PNG data URI (ready for VLM APIs / Distil Labs traces)."""
        return _array_to_data_uri(img)

    @staticmethod
    def save_image(img: np.ndarray, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(out)
        return out
