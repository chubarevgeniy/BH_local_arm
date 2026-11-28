# NormaCore ElRobot (7+1 DOF) MuJoCo Simulation (`elrobot_sim/`)

Self-contained MuJoCo tabletop manipulation environment built from the official **NormaCore ElRobot Follower** URDF + STL meshes (`github.com/norma-core/norma-core`, `hardware/elrobot/simulation/`), exposing the exact same zero-leakage tool interface as the Franka Panda environment (`sim_tools.py`).

## Hardware & Camera Geometry (Official NormaCore BOM)

| Camera | Hardware (NormaCore BOM) | Placement | Resolution | Optics |
|---|---|---|---|---|
| **`front`** | **Logitech C270** (`B003PAOAWG`) | `x = 0.50 m` from robot base `(0,0,0)`, `y = 0.0 m`, height **`z = 0.30 m`**, pitched **`45°` downward** (optical center hits tabletop at `x = 0.20 m, y = 0.0 m`) | `640 × 480` (4:3) | `fovy = 38°` (`fovx ≈ 49.4°`, `DFOV ≈ 60.0°`) |
| **`handcam_rgb`** | **Innomaker U20CAM-1080P** (`B0CNCSFQC1`) | Snap-on gripper mount on `Gripper_Base_v1_1` looking down toward the parallel jaws | `640 × 480` (4:3) | `fovy = 76°` (`fovx ≈ 92.3°`, `DFOV ≈ 108°`) |

All camera parameters (`front_cam_height_m`, `front_cam_dist_m`, `front_cam_pitch_deg`, `front_cam_fovy_deg`, `wrist_cam_fovy_deg`) are exposed in `ElRobotToolEnv(...)` so they can be tweaked to match any desk rig.

## Robot & Control
- **Kinematics:** 7-DOF revolute arm (`rev_motor_01`..`rev_motor_07`, 430 mm reach, ST3215 servos) + symmetric parallel-jaw gear-driven gripper (`50 mm` opening stroke).
- **Control:** 7-DOF Damped Least-Squares Jacobian IK with null-space elbow-up posture regularization, keeping the parallel jaws vertical (`-Z`) and wrist camera upright.
- **Objects:** `3.0 cm` graspable cubes (red, blue, purple) + `5.6 cm` target pads (red, purple, dark green OOD).

## Quick Verification

```bash
uv run python -m elrobot_sim.eval_elrobot --test-oracle
```

Verifies camera FK, pinhole projection, 7-DOF IK accuracy, physical grasping, lifting, and placement, saving a 2×2 visual diagnostic sheet to `elrobot_sim/renders/elrobot_verify_sheet.png`.
