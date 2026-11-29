"""Interactive Camera Intrinsics & Hand-Eye (Extrinsics) Calibration for NormaCore Station + ElRobot.

Subcommands:
  list        Show live arm calibration status, camera IDs/resolutions, and save preview snapshots
  intrinsics  Calibrate camera intrinsics (K, distortion, FOV) with ChArUco or Chessboard
  handeye     Calibrate wrist camera (eye-in-hand) & top camera (eye-to-hand) poses + tilt angles
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from elrobot_fk import ElRobotFK, TCP_OFFSET_IN_GRIPPER, make_transform, rotation_to_rpy
from generate_board import DEFAULT_SQUARES_X, DEFAULT_SQUARES_Y, make_charuco_board
from station_bridge import DecodedCameraFrame, StationBridge

RESULTS_DIR = Path(__file__).parent / "results"
DEFAULT_SQUARE_MM = 187.0 / 7.0  # 26.714285... mm (187 mm across 7 squares)


# ---------------------------------------------------------------------------
# Board detection (ChArUco default, Chessboard optional)
# ---------------------------------------------------------------------------

class BoardDetector:
    def __init__(
        self,
        board_type: str = "charuco",
        squares_x: int = DEFAULT_SQUARES_X,
        squares_y: int = DEFAULT_SQUARES_Y,
        square_mm: float = 30.0,
    ):
        self.board_type = board_type
        self.squares_x = squares_x
        self.squares_y = squares_y
        self.square_m = square_mm / 1000.0
        if board_type == "charuco":
            self.board, self.aruco_dict = make_charuco_board(squares_x, squares_y, self.square_m)
            self.charuco_detector = cv2.aruco.CharucoDetector(self.board)
            self.all_obj_points = self.board.getChessboardCorners()  # (N, 3) float32
        else:
            self.pattern_size = (squares_x - 1, squares_y - 1)
            objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0 : self.pattern_size[0], 0 : self.pattern_size[1]].T.reshape(-1, 2)
            objp *= self.square_m
            self.all_obj_points = objp

    def detect(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return (obj_pts (N,3), img_pts (N,1,2), corner_ids (N,1) or None)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if self.board_type == "charuco":
            charuco_corners, charuco_ids, marker_corners, marker_ids = self.charuco_detector.detectBoard(gray)
            if charuco_corners is None or charuco_ids is None or len(charuco_ids) < 6:
                return None, None, None
            # Refine subpixel corners
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            cv2.cornerSubPix(gray, charuco_corners, (5, 5), (-1, -1), criteria)
            ids_flat = charuco_ids.flatten()
            obj_pts = self.all_obj_points[ids_flat].astype(np.float32)
            return obj_pts, charuco_corners.astype(np.float32), charuco_ids
        else:
            flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
            ok, corners = cv2.findChessboardCornersSB(gray, self.pattern_size, flags=flags)
            if not ok or corners is None:
                return None, None, None
            return self.all_obj_points.copy(), corners.astype(np.float32), None

    def estimate_pose(
        self,
        obj_pts: np.ndarray,
        img_pts: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Estimate T_cam_board (4x4), returning (R, t_3x1, reproj_rms_px)."""
        if len(obj_pts) < 6:
            return None
        # Check non-collinearity of 3D points on board plane
        xy = obj_pts[:, :2]
        if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
            return None
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        # Refine with LM
        rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist, rvec, tvec)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))
        R, _ = cv2.Rodrigues(rvec)
        return R, tvec.reshape(3), err


# ---------------------------------------------------------------------------
# Camera frame provider (Station or direct OpenCV)
# ---------------------------------------------------------------------------

CAMERA_ALIASES = {
    "wrist": "08c4fb1a",  # 0x21100002c7f4a60
    "top": "b2a5d91e",    # 0x21300002c7f4a60
}


def resolve_station_camera(cams: dict[str, DecodedCameraFrame], selector: str) -> DecodedCameraFrame | None:
    if not cams:
        return None
    sel = CAMERA_ALIASES.get(selector.lower(), selector)
    if sel.isdigit():
        idx = int(sel)
        keys = sorted(cams.keys())
        if 0 <= idx < len(keys):
            return cams[keys[idx]]
        return None
    if sel in cams:
        return cams[sel]
    for sid, cf in cams.items():
        if sid.startswith(sel) or cf.unique_id == sel or (len(sel) >= 3 and cf.unique_id.startswith(sel)):
            return cf
    return None


def scale_intrinsics(K: np.ndarray, cal_wh: tuple[int, int], cur_wh: tuple[int, int]) -> np.ndarray:
    if cal_wh == cur_wh:
        return K.copy()
    sx = cur_wh[0] / cal_wh[0]
    sy = cur_wh[1] / cal_wh[1]
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    data = yaml.safe_load(path.read_text())
    K = np.array(data["camera_matrix"], dtype=float)
    dist = np.array(data["dist_coeffs"], dtype=float).reshape(-1)
    wh = (int(data["image_width"]), int(data["image_height"]))
    return K, dist, wh


def resize_for_display(img: np.ndarray, min_width: int = 720) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if w >= min_width:
        return img.copy(), 1.0
    scale = min_width / w
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR), scale


# ---------------------------------------------------------------------------
# Geometry & angle reporting helpers
# ---------------------------------------------------------------------------

def describe_wrist_camera_in_gripper(T_grip_cam: np.ndarray) -> dict[str, Any]:
    """Human-readable position & tilt angles of wrist camera in Gripper_Base_v1_1 frame.

    In ElRobot URDF `Gripper_Base_v1_1`:
      +Y_gripper = forward along gripper jaws (toward TCP at +104 mm)
      +Z_gripper = up (perpendicular to jaws plane)
      +X_gripper = right

    In OpenCV camera frame:
      +Z_cam = optical axis (forward out of lens)
      +X_cam = image right
      +Y_cam = image down
    """
    R = T_grip_cam[:3, :3]
    t = T_grip_cam[:3, 3]
    z_cam = R[:, 2]  # optical axis in gripper coords
    x_cam = R[:, 0]  # image right in gripper coords
    y_cam = R[:, 1]  # image down in gripper coords

    # Pitch down toward jaws (-Z_gripper) relative to gripper forward axis (+Y_gripper)
    pitch_down_deg = math.degrees(math.atan2(-z_cam[2], math.hypot(z_cam[1], z_cam[0])))
    # Angle between optical axis and gripper forward axis (+Y_gripper)
    angle_from_gripper_fwd_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(z_cam[1])))))
    # Horizontal yaw right (+X_gripper) relative to gripper forward (+Y_gripper)
    yaw_right_deg = math.degrees(math.atan2(z_cam[0], z_cam[1]))
    # Image horizon roll: angle of image-right (+X_cam) relative to horizontal plane in gripper frame
    # Nominal image-right is +X_gripper, nominal image-down is -Z_gripper
    roll_deg = math.degrees(math.atan2(-x_cam[2], math.hypot(x_cam[0], x_cam[1])))
    # Also report whether camera is mounted upside-down (image-down pointing +Z_gripper)
    upside_down = bool(y_cam[2] > 0.5)

    T_tcp_cam = np.linalg.inv(make_transform(np.eye(3), TCP_OFFSET_IN_GRIPPER)) @ T_grip_cam
    t_tcp = T_tcp_cam[:3, 3]

    return {
        "position_in_gripper_base_mm": {
            "right_x": round(float(t[0] * 1000), 2),
            "forward_y": round(float(t[1] * 1000), 2),
            "up_z": round(float(t[2] * 1000), 2),
        },
        "position_in_tcp_mm": {
            "right_x": round(float(t_tcp[0] * 1000), 2),
            "forward_y": round(float(t_tcp[1] * 1000), 2),
            "up_z": round(float(t_tcp[2] * 1000), 2),
        },
        "angles_deg": {
            "tilt_down_toward_jaws_pitch": round(pitch_down_deg, 2),
            "total_angle_from_gripper_forward_axis": round(angle_from_gripper_fwd_deg, 2),
            "horizontal_yaw_right": round(yaw_right_deg, 2),
            "horizon_roll": round(roll_deg, 2),
            "image_upside_down": upside_down,
        },
        "optical_axis_in_gripper_xyz": [round(float(v), 4) for v in z_cam],
        "T_gripper_base_to_cam": np.round(T_grip_cam, 6).tolist(),
        "T_tcp_to_cam": np.round(T_tcp_cam, 6).tolist(),
    }


def describe_top_camera_in_world(T_world_cam: np.ndarray) -> dict[str, Any]:
    """Human-readable position & tilt angles of top camera in ElRobot world frame.

    World frame: origin on robot base yaw axis (joint 1) at table level:
      +X = forward, +Y = left, +Z = up
    """
    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    z_cam = R[:, 2]  # optical axis in world coords
    x_cam = R[:, 0]  # image right in world coords

    # Tilt down from horizontal: 0 deg = horizontal, 90 deg = straight down (-Z)
    tilt_down_from_horizontal_deg = math.degrees(math.atan2(-z_cam[2], math.hypot(z_cam[0], z_cam[1])))
    # Angle from straight down (-Z): 0 deg = straight top-down
    angle_from_vertical_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-z_cam[2])))))
    # Azimuth / yaw in XY plane (0 = pointing +X forward, 90 = +Y left, 180 = -X toward robot base)
    azimuth_deg = math.degrees(math.atan2(z_cam[1], z_cam[0]))
    roll_deg = math.degrees(math.atan2(x_cam[2], math.hypot(x_cam[0], x_cam[1])))

    return {
        "position_in_robot_base_mm": {
            "forward_x": round(float(t[0] * 1000), 2),
            "left_y": round(float(t[1] * 1000), 2),
            "height_z": round(float(t[2] * 1000), 2),
        },
        "angles_deg": {
            "tilt_down_from_horizontal": round(tilt_down_from_horizontal_deg, 2),
            "angle_from_straight_down": round(angle_from_vertical_deg, 2),
            "azimuth_xy": round(azimuth_deg, 2),
            "horizon_roll": round(roll_deg, 2),
        },
        "optical_axis_in_world_xyz": [round(float(v), 4) for v in z_cam],
        "T_world_to_cam": np.round(T_world_cam, 6).tolist(),
    }


def describe_camera_relative_to_board(T_cam_board: np.ndarray) -> dict[str, Any]:
    """Direct camera tilt & height relative to the flat tablet/board plane (needs only 1 view!)."""
    T_board_cam = np.linalg.inv(T_cam_board)
    R_bc = T_board_cam[:3, :3]
    t_bc = T_board_cam[:3, 3]
    z_cam_in_board = R_bc[:, 2]
    # Board Z-axis is normal to tablet; height = |t_bc[2]|
    height_mm = abs(float(t_bc[2]) * 1000.0)
    dist_mm = float(np.linalg.norm(t_bc) * 1000.0)
    # Optical axis angle from board normal (0 = looking straight perpendicular at tablet)
    angle_from_normal_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(z_cam_in_board[2]))))))
    tilt_from_table_plane_deg = 90.0 - angle_from_normal_deg
    return {
        "height_above_tablet_mm": round(height_mm, 1),
        "distance_to_board_origin_mm": round(dist_mm, 1),
        "tilt_down_from_horizontal_deg": round(tilt_from_table_plane_deg, 2),
        "angle_from_straight_down_deg": round(angle_from_normal_deg, 2),
    }


def average_transforms(Ts: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Average SE(3) transforms; return (T_avg, pos_std_mm, rot_std_deg)."""
    ts = np.array([T[:3, 3] for T in Ts])
    t_mean = ts.mean(axis=0)
    pos_std_mm = float(np.sqrt(np.mean(np.sum((ts - t_mean) ** 2, axis=1))) * 1000.0)

    rots = Rotation.from_matrix([T[:3, :3] for T in Ts])
    R_mean = rots.mean().as_matrix()
    rot_errs = [
        math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_mean.T @ T[:3, :3])) - 1.0) / 2.0))))
        for T in Ts
    ]
    rot_std_deg = float(np.sqrt(np.mean(np.square(rot_errs))))
    return make_transform(R_mean, t_mean), pos_std_mm, rot_std_deg


def solve_handeye_with_refinement(
    T_world_grippers: list[np.ndarray],
    T_cam_boards: list[np.ndarray],
    obj_pts_list: list[np.ndarray],
    img_pts_list: list[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve AX=XB via OpenCV methods, then refine T_grip_cam & T_world_board via reprojection LM."""
    R_g2b = [T[:3, :3] for T in T_world_grippers]
    t_g2b = [T[:3, 3].reshape(3, 1) for T in T_world_grippers]
    R_t2c = [T[:3, :3] for T in T_cam_boards]
    t_t2c = [T[:3, 3].reshape(3, 1) for T in T_cam_boards]

    methods = [
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
        ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS),
    ]

    best_name = ""
    best_T_gc = None
    best_T_wb = None
    best_score = float("inf")
    method_stats: dict[str, Any] = {}

    for name, method in methods:
        try:
            R_gc, t_gc = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
            T_gc = make_transform(R_gc, t_gc.reshape(3))
            # Check consistency of T_world_board = T_world_grip @ T_grip_cam @ T_cam_board
            T_wbs = [Twg @ T_gc @ Tcb for Twg, Tcb in zip(T_world_grippers, T_cam_boards)]
            T_wb_mean, pos_std_mm, rot_std_deg = average_transforms(T_wbs)
            score = pos_std_mm + 2.0 * rot_std_deg
            method_stats[name] = {
                "board_pos_std_mm": round(pos_std_mm, 2),
                "board_rot_std_deg": round(rot_std_deg, 2),
            }
            if score < best_score:
                best_score = score
                best_name = name
                best_T_gc = T_gc
                best_T_wb = T_wb_mean
        except Exception as e:
            method_stats[name] = {"error": str(e)}

    assert best_T_gc is not None and best_T_wb is not None, "All OpenCV hand-eye solvers failed"

    # Automatic outlier rejection (>2.5x median pos or rot error, min threshold 12mm / 4deg)
    inliers = list(range(len(T_world_grippers)))
    if len(inliers) >= 10:
        T_wbs_init = [Twg @ best_T_gc @ Tcb for Twg, Tcb in zip(T_world_grippers, T_cam_boards)]
        pos_errs = np.array([np.linalg.norm(T[:3, 3] - best_T_wb[:3, 3]) * 1000.0 for T in T_wbs_init])
        rot_errs = np.array([
            math.degrees(Rotation.from_matrix(best_T_wb[:3, :3].T @ T[:3, :3]).magnitude())
            for T in T_wbs_init
        ])
        pos_thr = max(12.0, 2.2 * float(np.median(pos_errs)))
        rot_thr = max(4.0, 2.2 * float(np.median(rot_errs)))
        kept = [i for i in inliers if pos_errs[i] <= pos_thr and rot_errs[i] <= rot_thr]
        if len(kept) >= 8 and len(kept) < len(inliers):
            inliers = kept
            # Re-solve best initial method on inliers
            R_g2b_in = [R_g2b[i] for i in inliers]
            t_g2b_in = [t_g2b[i] for i in inliers]
            R_t2c_in = [R_t2c[i] for i in inliers]
            t_t2c_in = [t_t2c[i] for i in inliers]
            R_gc, t_gc = cv2.calibrateHandEye(R_g2b_in, t_g2b_in, R_t2c_in, t_t2c_in, method=cv2.CALIB_HAND_EYE_PARK)
            best_T_gc = make_transform(R_gc, t_gc.reshape(3))
            T_wbs_in = [T_world_grippers[i] @ best_T_gc @ T_cam_boards[i] for i in inliers]
            best_T_wb, _, _ = average_transforms(T_wbs_in)

    # Joint robust nonlinear refinement over (T_grip_cam, T_world_board) on inliers
    # Minimizes SE(3) pose consistency of stationary board + robust pixel reprojection
    r_gc0 = Rotation.from_matrix(best_T_gc[:3, :3]).as_rotvec()
    t_gc0 = best_T_gc[:3, 3]
    r_wb0 = Rotation.from_matrix(best_T_wb[:3, :3]).as_rotvec()
    t_wb0 = best_T_wb[:3, 3]
    x0 = np.concatenate([r_gc0, t_gc0, r_wb0, t_wb0])

    def residuals(x: np.ndarray) -> np.ndarray:
        T_gc = make_transform(Rotation.from_rotvec(x[0:3]).as_matrix(), x[3:6])
        T_wb = make_transform(Rotation.from_rotvec(x[6:9]).as_matrix(), x[9:12])
        T_cg = np.linalg.inv(T_gc)
        errs = []
        for i in inliers:
            Twg = T_world_grippers[i]
            obj_p = obj_pts_list[i]
            img_p = img_pts_list[i]
            T_cb = T_cg @ np.linalg.inv(Twg) @ T_wb
            rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
            tvec = T_cb[:3, 3].reshape(3, 1)
            proj, _ = cv2.projectPoints(obj_p, rvec, tvec, K, dist)
            # Weight each pose equally regardless of corner count
            w_pose = 1.0 / math.sqrt(max(1, len(obj_p)))
            errs.append((proj.reshape(-1, 2) - img_p.reshape(-1, 2)).reshape(-1) * w_pose)
        return np.concatenate(errs)

    res = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=2.0, max_nfev=300)
    T_gc_opt = make_transform(Rotation.from_rotvec(res.x[0:3]).as_matrix(), res.x[3:6])
    T_wb_opt = make_transform(Rotation.from_rotvec(res.x[6:9]).as_matrix(), res.x[9:12])

    # Compute unweighted pixel RMS and board consistency on inliers
    raw_px_errs = []
    T_cg_opt = np.linalg.inv(T_gc_opt)
    for i in inliers:
        T_cb = T_cg_opt @ np.linalg.inv(T_world_grippers[i]) @ T_wb_opt
        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        proj, _ = cv2.projectPoints(obj_pts_list[i], rvec, T_cb[:3, 3].reshape(3, 1), K, dist)
        raw_px_errs.append(proj.reshape(-1, 2) - img_pts_list[i].reshape(-1, 2))
    all_px = np.vstack(raw_px_errs)
    reproj_rms_px = float(np.sqrt(np.mean(np.sum(all_px ** 2, axis=1))))

    T_wbs_opt = [T_world_grippers[i] @ T_gc_opt @ T_cam_boards[i] for i in inliers]
    T_wb_mean_opt, pos_std_mm, rot_std_deg = average_transforms(T_wbs_opt)

    # Guardrail: if reprojection refinement worsened 3D board consistency noticeably, prefer clean PARK on inliers
    T_wbs_init_in = [T_world_grippers[i] @ best_T_gc @ T_cam_boards[i] for i in inliers]
    _, init_pos_std, init_rot_std = average_transforms(T_wbs_init_in)
    used_mode = "soft_l1_reproj"
    if pos_std_mm > init_pos_std * 1.25 and rot_std_deg > init_rot_std * 1.15:
        T_gc_opt = best_T_gc
        T_wb_opt = best_T_wb
        pos_std_mm, rot_std_deg = init_pos_std, init_rot_std
        used_mode = "park_inliers"

    dropped = [i for i in range(len(T_world_grippers)) if i not in inliers]
    stats = {
        "best_initial_solver": best_name,
        "selected_solution": used_mode,
        "initial_solvers": method_stats,
        "refined_reproj_rms_px": round(reproj_rms_px, 3),
        "refined_board_pos_std_mm": round(pos_std_mm, 2),
        "refined_board_rot_std_deg": round(rot_std_deg, 2),
        "num_poses_total": len(T_world_grippers),
        "num_poses_inliers": len(inliers),
        "dropped_outlier_indices": dropped,
    }
    return T_gc_opt, T_wb_opt, stats


# ---------------------------------------------------------------------------
# Subcommand: list
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> None:
    fk = ElRobotFK()
    bridge = StationBridge(args.station_url)
    bridge.start()
    if not bridge.wait_connected(5.0):
        print(f"ERROR: Could not connect to Station at {args.station_url}")
        bridge.stop()
        return

    print(f"Connected to Station: {args.station_url}. Waiting 2.5s for arm & cameras...")
    time.sleep(2.5)

    buses, _ = bridge.get_buses()
    print(f"\n=== ROBOT ARMS ({len(buses)}) ===")
    for b in buses:
        uncal = fk.uncalibrated_motors(b)
        print(f"Bus serial: {b.serial} | motors: {len(b.motors)} | uncalibrated: {uncal}")
        if not uncal:
            ang = fk.bus_to_angles(b)
            T_g = fk.fk_gripper_base_world(ang)
            T_t = fk.fk_tcp_world(ang)
            print(f"  Joint angles (deg): {[round(math.degrees(a), 1) for a in ang]}")
            print(f"  Gripper base (mm):  {np.round(T_g[:3, 3] * 1000, 1).tolist()}")
            print(f"  TCP tips     (mm):  {np.round(T_t[:3, 3] * 1000, 1).tolist()}")

    cams = bridge.get_cameras()
    meta = bridge.get_camera_meta()
    prev_dir = Path(__file__).parent / "previews"
    prev_dir.mkdir(exist_ok=True)
    print(f"\n=== STATION CAMERAS ({len(cams)}) ===")
    for idx, sid in enumerate(sorted(cams.keys())):
        cf = cams[sid]
        fmts = meta.get(sid, ("", "", []))[2]
        out_img = prev_dir / f"cam_{idx}_{sid[:8]}.jpg"
        cv2.imwrite(str(out_img), cf.image_bgr)
        print(f"[{idx}] short_id={sid[:12]}...  unique_id={cf.unique_id}  name={cf.name}  live={cf.width}x{cf.height}")
        if fmts:
            print(f"    supported formats: {fmts}")
        print(f"    saved preview -> {out_img}")

    bridge.stop()


# ---------------------------------------------------------------------------
# Subcommand: intrinsics
# ---------------------------------------------------------------------------

def cmd_intrinsics(args: argparse.Namespace) -> None:
    detector = BoardDetector(args.board, args.squares_x, args.squares_y, args.square_mm)

    bridge: StationBridge | None = None
    cap: cv2.VideoCapture | None = None
    cam_label = args.name
    cam_uid = ""

    if args.source == "station":
        bridge = StationBridge(args.station_url)
        bridge.start()
        if not bridge.wait_connected(5.0):
            raise RuntimeError(f"Cannot connect to Station at {args.station_url}")
        print("Waiting for Station camera streams...")
        time.sleep(1.5)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            if resolve_station_camera(bridge.get_cameras(), args.camera) is not None:
                break
            time.sleep(0.1)
    else:
        cap = cv2.VideoCapture(int(args.camera))
        if args.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        if args.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCV camera {args.camera}")

    obj_samples: list[np.ndarray] = []
    img_samples: list[np.ndarray] = []
    auto_capture = False
    last_capture_t = 0.0
    last_center: np.ndarray | None = None
    calibrated: tuple[np.ndarray, np.ndarray, float] | None = None
    show_undist = False
    img_wh: tuple[int, int] | None = None

    win = f"Intrinsics Calibration [{cam_label}]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("\nControls: [SPACE]=capture  [a]=auto-capture  [u]=undo  [c]=calibrate & save  [d]=toggle undistort  [q]=quit")

    try:
        while True:
            if bridge is not None:
                cf = resolve_station_camera(bridge.get_cameras(), args.camera)
                if cf is None:
                    time.sleep(0.05)
                    continue
                frame = cf.image_bgr.copy()
                cam_uid = cf.unique_id
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    continue
                cam_uid = f"cv2:{args.camera}"

            h, w = frame.shape[:2]
            img_wh = (w, h)
            obj_pts, img_pts, ids = detector.detect(frame)

            vis = frame.copy()
            if show_undist and calibrated is not None:
                K, dist, _ = calibrated
                vis = cv2.undistort(vis, K, dist)

            # Draw coverage dots from previous captures
            for pts in img_samples:
                for pt in pts.reshape(-1, 2):
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 2, (255, 180, 0), -1)

            if img_pts is not None:
                for pt in img_pts.reshape(-1, 2):
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)

            # Auto-capture when board moves sufficiently
            now = time.monotonic()
            if auto_capture and img_pts is not None and len(img_pts) >= 8 and (now - last_capture_t) > 1.2:
                center = img_pts.reshape(-1, 2).mean(axis=0)
                if last_center is None or float(np.linalg.norm(center - last_center)) > 0.04 * w:
                    obj_samples.append(obj_pts)
                    img_samples.append(img_pts)
                    last_capture_t = now
                    last_center = center
                    print(f"Auto-captured sample #{len(obj_samples)} ({len(img_pts)} corners)")

            disp, _ = resize_for_display(vis, min_width=800)
            status = (
                f"Cam: {cam_label} ({w}x{h}) | Samples: {len(obj_samples)} | "
                f"Detected: {0 if img_pts is None else len(img_pts)} corners | "
                f"Auto: {'ON' if auto_capture else 'OFF'}"
            )
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 62), (20, 20, 20), -1)
            cv2.putText(disp, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            hint = "[SPACE] capture  [a] auto  [u] undo  [c] calibrate  [d] undistort  [q] quit"
            if calibrated is not None:
                hint = f"CALIBRATED! RMS={calibrated[2]:.3f} px | [d] undistort={'ON' if show_undist else 'OFF'} | [q] quit"
            cv2.putText(disp, hint, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 255, 160), 1)
            cv2.imshow(win, disp)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                if obj_pts is not None and img_pts is not None and len(img_pts) >= 6:
                    obj_samples.append(obj_pts)
                    img_samples.append(img_pts)
                    last_capture_t = now
                    last_center = img_pts.reshape(-1, 2).mean(axis=0)
                    print(f"Captured sample #{len(obj_samples)} ({len(img_pts)} corners)")
                else:
                    print("Board not detected cleanly (need >= 6 corners)!")
            elif key == ord("a"):
                auto_capture = not auto_capture
                print(f"Auto-capture: {'ON' if auto_capture else 'OFF'}")
            elif key == ord("u") and obj_samples:
                obj_samples.pop()
                img_samples.pop()
                print(f"Undid last capture. Total: {len(obj_samples)}")
            elif key == ord("d") and calibrated is not None:
                show_undist = not show_undist
            elif key == ord("c"):
                if len(obj_samples) < 8:
                    print(f"Need at least 8 diverse samples (currently {len(obj_samples)})!")
                    continue
                assert img_wh is not None
                rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                    obj_samples, img_samples, img_wh, None, None
                )
                calibrated = (K, dist, float(rms))
                show_undist = True
                fov_x = math.degrees(2.0 * math.atan(img_wh[0] / (2.0 * K[0, 0])))
                fov_y = math.degrees(2.0 * math.atan(img_wh[1] / (2.0 * K[1, 1])))

                RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                out_path = RESULTS_DIR / f"intrinsics_{cam_label}.yaml"
                payload = {
                    "camera_name": cam_label,
                    "camera_unique_id": cam_uid,
                    "source": args.source,
                    "image_width": img_wh[0],
                    "image_height": img_wh[1],
                    "num_samples": len(obj_samples),
                    "reprojection_rms_px": round(float(rms), 4),
                    "fx": round(float(K[0, 0]), 3),
                    "fy": round(float(K[1, 1]), 3),
                    "cx": round(float(K[0, 2]), 3),
                    "cy": round(float(K[1, 2]), 3),
                    "fov_horizontal_deg": round(fov_x, 2),
                    "fov_vertical_deg": round(fov_y, 2),
                    "camera_matrix": np.round(K, 6).tolist(),
                    "dist_coeffs": np.round(dist.reshape(-1), 6).tolist(),
                }
                out_path.write_text(yaml.safe_dump(payload, sort_keys=False))
                print("\n=== INTRINSICS CALIBRATION RESULT ===")
                print(yaml.safe_dump(payload, sort_keys=False))
                print(f"Saved -> {out_path}")
    finally:
        cv2.destroyAllWindows()
        if bridge is not None:
            bridge.stop()
        if cap is not None:
            cap.release()


# ---------------------------------------------------------------------------
# Subcommand: handeye
# ---------------------------------------------------------------------------

def cmd_handeye(args: argparse.Namespace) -> None:
    fk = ElRobotFK()
    detector = BoardDetector(args.board, args.squares_x, args.squares_y, args.square_mm)

    wrist_intr_path = Path(args.wrist_intrinsics)
    K_w_raw, dist_w, wh_w = load_intrinsics(wrist_intr_path)
    print(f"Loaded wrist intrinsics from {wrist_intr_path} ({wh_w[0]}x{wh_w[1]})")

    K_t_raw = dist_t = wh_t = None
    if args.top is not None and args.top_intrinsics:
        top_intr_path = Path(args.top_intrinsics)
        if top_intr_path.is_file():
            K_t_raw, dist_t, wh_t = load_intrinsics(top_intr_path)
            print(f"Loaded top intrinsics from {top_intr_path} ({wh_t[0]}x{wh_t[1]})")

    bridge = StationBridge(args.station_url)
    bridge.start()
    if not bridge.wait_connected(5.0):
        raise RuntimeError(f"Cannot connect to Station at {args.station_url}")

    print("Waiting for Station arm + cameras...")
    time.sleep(2.0)

    T_world_grippers: list[np.ndarray] = []
    T_wrist_boards: list[np.ndarray] = []
    obj_pts_list: list[np.ndarray] = []
    img_pts_list: list[np.ndarray] = []
    joint_angles_list: list[list[float]] = []

    top_board_samples: list[np.ndarray] = []
    prev_angles: np.ndarray | None = None
    prev_angles_t = time.monotonic()

    win = "Hand-Eye Calibration (Wrist + Top)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print(
        "\n=== HAND-EYE WORKFLOW ===\n"
        "1. Place tablet FLAT & STATIONARY on the table where both cameras can see it.\n"
        "2. Move arm aside slightly and press [t] to capture TOP camera view of the tablet (repeat 3-5x).\n"
        "3. WITHOUT moving the tablet, move the arm by hand (torque OFF) to 15-25 diverse poses\n"
        "   (vary XYZ position AND wrist tilt/roll/yaw!) and press [SPACE] at each still pose.\n"
        "4. Press [c] to compute & save wrist camera pose (relative to gripper) + top camera pose (relative to base)!\n"
    )

    try:
        while True:
            buses, _ = bridge.get_buses()
            bus = buses[0] if buses else None
            cams = bridge.get_cameras()
            cf_w = resolve_station_camera(cams, args.wrist)
            cf_t = resolve_station_camera(cams, args.top) if args.top is not None else None

            if cf_w is None:
                time.sleep(0.05)
                continue

            # Arm FK
            arm_ok = False
            arm_still = False
            T_wg = np.eye(4)
            angles: list[float] = []
            arm_msg = "No arm"
            if bus is not None:
                uncal = fk.uncalibrated_motors(bus)
                if uncal:
                    arm_msg = f"Uncalibrated motors: {uncal}"
                else:
                    angles = fk.bus_to_angles(bus)
                    T_wg = fk.fk_gripper_base_world(angles)
                    arm_ok = True
                    now = time.monotonic()
                    ang_arr = np.array(angles)
                    if prev_angles is not None and (now - prev_angles_t) > 0.02:
                        vel = float(np.max(np.abs(ang_arr - prev_angles)) / (now - prev_angles_t))
                        arm_still = vel < 0.08  # rad/s
                    prev_angles = ang_arr
                    prev_angles_t = now
                    xyz_mm = T_wg[:3, 3] * 1000.0
                    rpy_deg = [math.degrees(x) for x in rotation_to_rpy(T_wg[:3, :3])]
                    arm_msg = (
                        f"Gripper: ({xyz_mm[0]:.0f},{xyz_mm[1]:.0f},{xyz_mm[2]:.0f})mm "
                        f"RPY:({rpy_deg[0]:.0f},{rpy_deg[1]:.0f},{rpy_deg[2]:.0f})deg "
                        f"{'[STILL]' if arm_still else '[MOVING]'}"
                    )

            # Detect board in WRIST
            frame_w = cf_w.image_bgr.copy()
            K_w = scale_intrinsics(K_w_raw, wh_w, (cf_w.width, cf_w.height))
            obj_w, img_w, _ = detector.detect(frame_w)
            pose_w = detector.estimate_pose(obj_w, img_w, K_w, dist_w) if (obj_w is not None and img_w is not None) else None
            if pose_w is not None:
                Rw, tw, err_w = pose_w
                rvec_w, _ = cv2.Rodrigues(Rw)
                cv2.drawFrameAxes(frame_w, K_w, dist_w, rvec_w, tw.reshape(3, 1), detector.square_m * 2.0)
                for pt in img_w.reshape(-1, 2):
                    cv2.circle(frame_w, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)

            disp_w, _ = resize_for_display(frame_w, min_width=640)
            cv2.rectangle(disp_w, (0, 0), (disp_w.shape[1], 56), (20, 20, 20), -1)
            w_stat = f"WRIST ({cf_w.width}x{cf_w.height}) | Poses: {len(T_world_grippers)} | "
            w_stat += f"Board OK (err={pose_w[2]:.2f}px)" if pose_w is not None else "No board"
            cv2.putText(disp_w, w_stat, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160) if pose_w else (80, 120, 255), 2)
            cv2.putText(disp_w, arm_msg, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

            # Detect board in TOP (if provided)
            pose_t = None
            if cf_t is not None and K_t_raw is not None and dist_t is not None and wh_t is not None:
                frame_t = cf_t.image_bgr.copy()
                K_t = scale_intrinsics(K_t_raw, wh_t, (cf_t.width, cf_t.height))
                obj_t, img_t, _ = detector.detect(frame_t)
                pose_t = detector.estimate_pose(obj_t, img_t, K_t, dist_t) if (obj_t is not None and img_t is not None) else None
                if pose_t is not None:
                    Rt, tt, _ = pose_t
                    rvec_t, _ = cv2.Rodrigues(Rt)
                    cv2.drawFrameAxes(frame_t, K_t, dist_t, rvec_t, tt.reshape(3, 1), detector.square_m * 2.0)
                    for pt in img_t.reshape(-1, 2):
                        cv2.circle(frame_t, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
                disp_t, _ = resize_for_display(frame_t, min_width=640)
                if disp_t.shape[0] != disp_w.shape[0]:
                    disp_t = cv2.resize(disp_t, (int(disp_t.shape[1] * disp_w.shape[0] / disp_t.shape[0]), disp_w.shape[0]))
                cv2.rectangle(disp_t, (0, 0), (disp_t.shape[1], 56), (20, 20, 20), -1)
                t_stat = f"TOP ({cf_t.width}x{cf_t.height}) | Captures: {len(top_board_samples)} | "
                if len(top_board_samples) == 0:
                    t_stat += "PRESS [t] FIRST! "
                t_stat += f"Board OK (err={pose_t[2]:.2f}px)" if pose_t is not None else "No board"
                t_col = (0, 220, 255) if (len(top_board_samples) == 0 and pose_t is not None) else ((0, 255, 160) if pose_t else (80, 120, 255))
                cv2.putText(disp_t, t_stat, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, t_col, 2)
                cv2.putText(disp_t, "[t] capture TOP  [SPACE] capture WRIST+ARM  [u] undo  [c] solve  [q] quit", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
                combined = np.hstack([disp_w, disp_t])
            else:
                combined = disp_w

            cv2.imshow(win, combined)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("t"):
                if pose_t is not None:
                    T_tb = make_transform(pose_t[0], pose_t[1])
                    top_board_samples.append(T_tb)
                    rel = describe_camera_relative_to_board(T_tb)
                    print(
                        f"Captured TOP view #{len(top_board_samples)} (err={pose_t[2]:.2f}px) -> "
                        f"height_above_tablet={rel['height_above_tablet_mm']}mm, "
                        f"tilt_down={rel['tilt_down_from_horizontal_deg']}deg "
                        f"(from_vertical={rel['angle_from_straight_down_deg']}deg)"
                    )
                else:
                    print("TOP camera does not see the board cleanly (or top intrinsics not loaded)!")
            elif key == ord(" "):
                if not arm_ok:
                    print(f"Arm not ready: {arm_msg}")
                elif pose_w is None or obj_w is None or img_w is None:
                    print("WRIST camera does not see the board cleanly!")
                else:
                    if not arm_still:
                        print("Note: arm was moving slightly — holding still gives higher accuracy.")
                    T_wb_cam = make_transform(pose_w[0], pose_w[1])
                    T_world_grippers.append(T_wg.copy())
                    T_wrist_boards.append(T_wb_cam)
                    obj_pts_list.append(obj_w.copy())
                    img_pts_list.append(img_w.copy())
                    joint_angles_list.append(list(angles))
                    print(
                        f"Captured WRIST+ARM pose #{len(T_world_grippers)} "
                        f"(corners={len(obj_w)}, pnp_err={pose_w[2]:.2f}px, "
                        f"gripper_xyz={np.round(T_wg[:3, 3]*1000, 1).tolist()}mm)"
                    )
            elif key == ord("u") and T_world_grippers:
                T_world_grippers.pop()
                T_wrist_boards.pop()
                obj_pts_list.pop()
                img_pts_list.pop()
                joint_angles_list.pop()
                print(f"Undid last wrist pose. Total: {len(T_world_grippers)}")
            elif key == ord("c"):
                if len(T_world_grippers) < 6:
                    print(f"Need at least 6 diverse arm poses (recommended 15-25; currently {len(T_world_grippers)})!")
                    continue
                print("\nSolving Hand-Eye calibration (AX = XB + nonlinear reprojection refinement)...")
                K_w_cur = scale_intrinsics(K_w_raw, wh_w, (cf_w.width, cf_w.height))
                T_gc, T_wb, stats = solve_handeye_with_refinement(
                    T_world_grippers, T_wrist_boards, obj_pts_list, img_pts_list, K_w_cur, dist_w
                )
                wrist_report = describe_wrist_camera_in_gripper(T_gc)
                result: dict[str, Any] = {
                    "square_mm": args.square_mm,
                    "board_type": args.board,
                    "wrist_camera_id": cf_w.unique_id,
                    "solver_stats": stats,
                    "wrist_camera": wrist_report,
                    "stationary_board_in_world": {
                        "position_mm": np.round(T_wb[:3, 3] * 1000, 2).tolist(),
                        "T_world_to_board": np.round(T_wb, 6).tolist(),
                    },
                }

                if top_board_samples:
                    T_top_board_avg, top_pos_std, top_rot_std = average_transforms(top_board_samples)
                    T_world_top = T_wb @ np.linalg.inv(T_top_board_avg)
                    top_report = describe_top_camera_in_world(T_world_top)
                    top_report["relative_to_tablet_plane"] = describe_camera_relative_to_board(T_top_board_avg)
                    top_report["num_top_captures"] = len(top_board_samples)
                    top_report["top_capture_std_mm"] = round(top_pos_std, 2)
                    top_report["top_capture_std_deg"] = round(top_rot_std, 2)
                    if cf_t is not None:
                        result["top_camera_id"] = cf_t.unique_id
                    result["top_camera"] = top_report

                RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                out_yaml = RESULTS_DIR / "extrinsics.yaml"
                out_yaml.write_text(yaml.safe_dump(result, sort_keys=False))
                np.savez(
                    RESULTS_DIR / "handeye_samples.npz",
                    T_world_grippers=np.array(T_world_grippers),
                    T_wrist_boards=np.array(T_wrist_boards),
                    joint_angles=np.array(joint_angles_list),
                    top_board_samples=np.array(top_board_samples) if top_board_samples else np.empty((0, 4, 4)),
                )
                print("\n================ EXTRINSICS RESULT ================")
                print(yaml.safe_dump(result, sort_keys=False))
                print(f"Saved -> {out_yaml}")
    finally:
        cv2.destroyAllWindows()
        bridge.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Camera intrinsics & hand-eye calibration for NormaCore Station + ElRobot")
    p.add_argument("--station-url", default="ws://localhost:8889/api")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List live arm status & Station cameras (and save preview images)")

    pi = sub.add_parser("intrinsics", help="Calibrate camera intrinsics")
    pi.add_argument("--source", choices=["station", "cv2"], default="station")
    pi.add_argument("--camera", required=True, help="Station camera index/ID (0, 1, or prefix) or OpenCV index")
    pi.add_argument("--name", required=True, help="Label for saving (e.g. wrist or top)")
    pi.add_argument("--board", choices=["charuco", "chessboard"], default="charuco")
    pi.add_argument("--squares-x", type=int, default=DEFAULT_SQUARES_X)
    pi.add_argument("--squares-y", type=int, default=DEFAULT_SQUARES_Y)
    pi.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM, help="Physical square size on tablet in mm (default: 187/7)")
    pi.add_argument("--width", type=int, default=0, help="OpenCV capture width (cv2 source only)")
    pi.add_argument("--height", type=int, default=0, help="OpenCV capture height (cv2 source only)")

    ph = sub.add_parser("handeye", help="Calibrate wrist (eye-in-hand) & top (eye-to-hand) extrinsics")
    ph.add_argument("--wrist", required=True, help="Station camera index/ID for wrist camera")
    ph.add_argument("--top", default=None, help="Station camera index/ID for top camera (optional)")
    ph.add_argument("--wrist-intrinsics", default=str(RESULTS_DIR / "intrinsics_wrist.yaml"))
    ph.add_argument("--top-intrinsics", default=str(RESULTS_DIR / "intrinsics_top.yaml"))
    ph.add_argument("--board", choices=["charuco", "chessboard"], default="charuco")
    ph.add_argument("--squares-x", type=int, default=DEFAULT_SQUARES_X)
    ph.add_argument("--squares-y", type=int, default=DEFAULT_SQUARES_Y)
    ph.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM, help="Measured physical square size on tablet in mm (default: 187/7)")

    args = p.parse_args()
    if args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "intrinsics":
        cmd_intrinsics(args)
    elif args.cmd == "handeye":
        cmd_handeye(args)


if __name__ == "__main__":
    main()
