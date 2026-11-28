"""Verification, visual snapshot, and scripted pick-and-place test for NormaCore ElRobot (7+1 DOF).

Usage:
  uv run python -m elrobot_sim.eval_elrobot --test-oracle
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .sim_tools import CUBE_HALF_M, ElRobotToolEnv


def make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path) -> Path:
    w, h = images[0][1].shape[1], images[0][1].shape[0]
    cols = 2
    rows = (len(images) + 1) // 2
    canvas = Image.new("RGB", (cols * w, rows * h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(images):
        r, c = divmod(idx, cols)
        canvas.paste(Image.fromarray(arr), (c * w, r * h))
        draw.rectangle([c * w + 8, r * h + 8, c * w + 430, r * h + 34], fill=(10, 14, 20))
        draw.text((c * w + 16, r * h + 14), label, fill=(250, 220, 40))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def run_oracle_verification(out_dir: Path) -> dict:
    env = ElRobotToolEnv(
        scene="arrange",
        seed=102,
        width=640,
        height=480,
        front_cam_height_m=0.30,
        front_cam_dist_m=0.50,
        front_cam_pitch_deg=45.0,
        front_cam_fovy_deg=38.0,
        wrist_cam_fovy_deg=76.0,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    fk0 = env.get_fk_state()
    front_meta, front_img = env.look_at_scene()
    proj_center = env.project_image_point(0.5, 0.5, plane_z=0.0)
    wrist_meta, wrist_img = env.look_wrist()
    side_img = env._render_camera("side_debug")

    env.save_image(front_img, out_dir / "front_initial.png")
    env.save_image(wrist_img, out_dir / "wrist_initial.png")
    env.save_image(side_img, out_dir / "side_initial.png")

    gt_before = env.get_ground_truth_debug()
    rx, ry, _ = gt_before["blocks"]["block_red"]
    px, py, _ = gt_before["pads"]["pad_red"]

    m_above, _ = env.move_to(rx, ry, 0.11)
    m_grasp, _ = env.move_to(rx, ry, CUBE_HALF_M + 0.002)
    env.set_gripper("close")
    env.move_to(rx, ry, 0.13)
    gt_lifted = env.get_ground_truth_debug()
    lifted_z_mm = round(gt_lifted["blocks"]["block_red"][2] * 1000.0, 1)

    env.move_to(px, py, 0.13)
    env.move_to(px, py, CUBE_HALF_M + 0.005)
    env.set_gripper("open")
    env.move_to(px, py, 0.15)

    _, front_after = env.look_at_scene()
    side_after = env._render_camera("side_debug")
    env.save_image(front_after, out_dir / "front_after.png")
    env.save_image(side_after, out_dir / "side_after.png")

    gt_after = env.get_ground_truth_debug()
    fx, fy, fz = gt_after["blocks"]["block_red"]
    err_mm = round(float(np.hypot(fx - px, fy - py)) * 1000.0, 1)

    sheet = make_contact_sheet(
        [
            ("Front Cam: Logitech C270 (h=30cm, d=50cm, 45deg)", front_img),
            ("Wrist Cam: Innomaker U20CAM-1080P (76deg VFOV)", wrist_img),
            (f"Side View (7+1 DOF ElRobot) | Center={proj_center['world_xyz'][:2]}", side_img),
            (f"Front After Pick&Place (lifted={lifted_z_mm}mm, err={err_mm}mm)", front_after),
        ],
        out_dir / "elrobot_verify_sheet.png",
    )

    summary = {
        "front_camera_fk": front_meta["camera_fk"],
        "wrist_camera_fk": wrist_meta["camera_fk"],
        "center_ray_table_hit_xyz": proj_center["world_xyz"],
        "ik_err_above_mm": round(m_above["error_m"] * 1000.0, 2),
        "ik_err_grasp_mm": round(m_grasp["error_m"] * 1000.0, 2),
        "lifted_cube_z_mm": lifted_z_mm,
        "placement_err_mm": err_mm,
        "grasp_success": lifted_z_mm > 80.0,
        "place_success": err_mm < 20.0 and fz < 0.030,
        "contact_sheet": str(sheet),
        "fk_init_ee": fk0["ee_pos_xyz"],
    }
    env.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NormaCore ElRobot MuJoCo verification harness")
    parser.add_argument("--test-oracle", action="store_true", help="Run scripted pick-and-place verification")
    parser.add_argument("--out-dir", type=Path, default=Path("elrobot_sim/renders"))
    args = parser.parse_args()

    if args.test_oracle:
        res = run_oracle_verification(args.out_dir)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
