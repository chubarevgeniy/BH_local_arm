# LeRobot SO-101 MuJoCo Simulation (`lerobot_sim/`)

Self-contained MuJoCo tabletop manipulation environment using the official **TheRobotStudio SO-101 Follower** arm + 32×32mm UVC wrist camera mount, exposing the exact same zero-leakage tool interface as the Franka Panda environment (`sim_tools.py`).

## Hardware & Camera Geometry

| Camera | Placement | Resolution | Optics (OV9732 / LeRobot USB Kit) |
|---|---|---|---|
| **`front`** | `x = 0.50 m` from robot base `(0,0,0)`, `y = 0.0 m`, height **`z = 0.30 m`**, pitched **`45°` downward** (optical center hits tabletop at `x = 0.20 m, y = 0.0 m`) | `640 × 480` (4:3) | `fovy = 65°` (`fovx ≈ 81.2°`, `DFOV ≈ 95.3°`) |
| **`handcam_rgb`** | Mounted directly on the official SO-101 `wrist_camera` CAD bracket looking toward the jaw tips | `640 × 480` (4:3) | `fovy = 70°` (`fovx ≈ 86.2°`, `DFOV ≈ 100.3°`) |

All camera parameters (`front_cam_height_m`, `front_cam_dist_m`, `front_cam_pitch_deg`, `front_cam_fovy_deg`, `wrist_cam_fovy_deg`) can be overridden via `LeRobotToolEnv(...)` constructor arguments to match any physical desk rig.

## Workspace & Objects
- **Robot base:** `(0.0, 0.0, 0.0)` facing `+X`.
- **Safe top-down workspace:** `x ∈ [0.13, 0.34] m`, `y ∈ [-0.18, 0.18] m`, `z ∈ [0.012, 0.25] m`.
- **Objects:** `3.0 cm` graspable cubes (red, blue, purple) + `5.6 cm` target pads (red, purple, dark green OOD), matching the SO-101 `~6.5 cm` max jaw opening.
- **Control:** 5-DOF Damped Least-Squares Jacobian IK keeping the gripper pointing straight downward (`-Z`) with smooth Cartesian waypoint interpolation and STS3215 servo PD tracking.

## Quick Verification

```bash
uv run python -m lerobot_sim.eval_lerobot --test-oracle
```

Renders front/wrist/side views and a 2×2 contact sheet to `lerobot_sim/renders/so101_verify_sheet.png`, verifying IK accuracy, pinhole projection, physical grasping, lifting, and placement.
