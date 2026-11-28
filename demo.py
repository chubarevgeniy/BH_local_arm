"""Run a quick tool-based simulation demo (headless or with interactive MuJoCo viewer).

Usage:
  Headless (renders camera images to ./renders and prints FK + step trace):
    uv run python demo.py --scene arrange

  Interactive 3D viewer on macOS (must use mjpython for GUI thread):
    uv run mjpython demo.py --scene arrange --viewer
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from sim_tools import RobotToolEnv


def run_headless_demo(scene: str, out_dir: Path) -> None:
    env = RobotToolEnv(scene=scene, width=480, height=480, seed=42)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Scene: {scene} ===")
    gt = env.get_ground_truth_debug()
    print("Ground truth (eval only):", json.dumps(gt, indent=2))

    # 1. Inspect whole scene from front camera
    meta, img = env.look_at_scene()
    p = env.save_image(img, out_dir / "01_front_scene.png")
    print(f"\n[1] look_at_scene -> saved {p.name}, cam_pos={meta['camera_fk']['pos_xyz']}")

    # 2. Check forward kinematics
    fk = env.get_fk_state()
    print(
        f"[2] get_fk_state -> ee={fk['ee_pos_xyz']}, "
        f"wrist_cam={fk['wrist_camera_fk']['pos_xyz']}, "
        f"visible_table={fk['wrist_camera_fk'].get('table_visible_bounds')}"
    )

    # 3. Move wrist camera overhead to scan the tabletop
    meta, img = env.look_overhead(x=0.38, y=0.0, z=0.48)
    p = env.save_image(img, out_dir / "02_overhead_table.png")
    print(
        f"[3] look_overhead(0.38, 0.0, 0.48) -> saved {p.name}, "
        f"reached={meta['reached_xyz']}, visible_table={meta['wrist_camera_fk'].get('table_visible_bounds')}"
    )

    # 4. Pick the first block (red block1 in arrange, or block in pick) using tool calls
    if scene == "arrange":
        bx, by, bz = gt["blocks"]["block1"]
        tx, ty, _ = gt["targets"]["target1"]
    else:
        bx, by, bz = gt["block"]
        tx, ty = 0.45, 0.12

    env.set_gripper("open")
    meta, img = env.move_to(bx, by, 0.18)
    p = env.save_image(img, out_dir / "03_above_block.png")
    print(f"[4] move_to above block ({bx:.3f}, {by:.3f}, 0.18) -> saved {p.name}, err={meta['error_m']}m")

    meta, _ = env.move_to(bx, by, bz + 0.005)
    print(f"[5] descend to grasp ({bx:.3f}, {by:.3f}, {bz+0.005:.3f}) -> reached={meta['reached_xyz']}")

    gmeta, img = env.set_gripper("close")
    p = env.save_image(img, out_dir / "04_grasped.png")
    print(f"[6] set_gripper('close') -> saved {p.name}, ratio={gmeta['gripper_closed_ratio']}")

    meta, _ = env.move_to(bx, by, 0.22)
    print(f"[7] lift -> reached={meta['reached_xyz']}")

    meta, img = env.move_to(tx, ty, 0.22)
    p = env.save_image(img, out_dir / "05_above_target.png")
    print(f"[8] move above target ({tx:.3f}, {ty:.3f}, 0.22) -> saved {p.name}")

    env.move_to(tx, ty, 0.05)
    env.set_gripper("open")
    env.move_to(tx, ty, 0.22)

    meta, img = env.look_at_scene()
    p = env.save_image(img, out_dir / "06_after_place_scene.png")
    print(f"[9] final look_at_scene -> saved {p.name}")

    gt_after = env.get_ground_truth_debug()
    print("\nGround truth AFTER:", json.dumps(gt_after, indent=2))
    print(f"Total tool calls logged: {len(env.history)}")
    env.close()


def run_interactive_viewer(scene: str) -> None:
    env = RobotToolEnv(scene=scene, width=480, height=480, seed=42)
    print("Launching interactive MuJoCo viewer... Close the window to exit.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # Cycle between overhead inspection and home-ish poses while user inspects
        waypoints = [
            (0.38, 0.0, 0.48),
            (0.35, -0.20, 0.25),
            (0.35, 0.20, 0.25),
            (0.45, 0.0, 0.35),
        ]
        wp_idx = 0
        last_switch = time.time()
        while viewer.is_running():
            if time.time() - last_switch > 2.5:
                x, y, z = waypoints[wp_idx % len(waypoints)]
                env.data.mocap_pos[0] = [x, y, z]
                wp_idx += 1
                last_switch = time.time()
            env.env.apply_action([0, 0, 0, 0, 0, 0, 0])
            viewer.sync()
            time.sleep(0.02)
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["arrange", "pick"], default="arrange")
    parser.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo viewer (use with mjpython on macOS)")
    parser.add_argument("--out", type=Path, default=Path("renders"))
    args = parser.parse_args()

    if args.viewer:
        run_interactive_viewer(args.scene)
    else:
        run_headless_demo(args.scene, args.out)


if __name__ == "__main__":
    main()
