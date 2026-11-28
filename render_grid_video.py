"""Render a smooth 3x3 comparison MP4 grid replaying saved MuJoCo agent trajectories.

Rows (tasks):
  0: pick_cube       (seed=101)
  1: red_to_red      (seed=102)
  2: blue_to_purple  (seed=103)

Columns (models):
  0: Base Qwen3.5-4B (before distillation)
  1: Distilled Qwen3.5-4B v1 ($1.19)
  2: Claude Sonnet 5.5 (frontier reference)

Usage:
  uv run python render_grid_video.py --out comparison_3x3.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_agent import TASKS
from sim_tools import RobotToolEnv

CELL = 360
GAP = 6
HEADER_H = 56
COL_H = 38
FPS = 24


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(22, bold=True)
FONT_COL = _load_font(16, bold=True)
FONT_BADGE = _load_font(14, bold=True)
FONT_BAR = _load_font(13, bold=False)


def _format_tool_label(step: int, total: int, tool: str, args: dict[str, Any]) -> str:
    if tool in ("move_to", "look_overhead"):
        x = float(args.get("x", 0.0))
        y = float(args.get("y", 0.0))
        z = float(args.get("z", 0.0))
        return f"Step {step}/{total}: {tool}({x:.2f}, {y:.2f}, {z:.2f})"
    if tool == "project_image_point":
        u = float(args.get("u", 0.5))
        v = float(args.get("v", 0.5))
        pz = float(args.get("plane_z", 0.02))
        return f"Step {step}/{total}: project_fk(u={u:.2f}, v={v:.2f}, z={pz:.2f})"
    if tool == "set_gripper":
        return f"Step {step}/{total}: gripper({args.get('state', 'open')})"
    if tool == "done":
        return f"Step {step}/{total}: done()"
    return f"Step {step}/{total}: {tool}()"


def _decorate_cell(
    rgb: np.ndarray,
    task_label: str,
    status_text: str,
    finished: bool,
    success: bool,
    score: float,
) -> np.ndarray:
    im = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left task pill
    draw.rounded_rectangle([8, 8, 146, 32], radius=6, fill=(15, 23, 42, 195))
    draw.text((16, 12), task_label, fill=(226, 232, 240, 255), font=FONT_BADGE)

    # Top-right badge once finished
    if finished:
        if success:
            bg = (22, 163, 74, 230)
            txt = f"SUCCESS {score:.2f}"
            border = (34, 197, 94, 255)
        else:
            bg = (220, 38, 38, 225) if score == 0 else (217, 119, 6, 225)
            txt = f"FAIL {score:.2f}"
            border = (239, 68, 68, 255) if score == 0 else (245, 158, 11, 255)
        draw.rounded_rectangle([CELL - 128, 8, CELL - 8, 32], radius=6, fill=bg)
        draw.text((CELL - 120, 12), txt, fill=(255, 255, 255, 255), font=FONT_BADGE)
        draw.rectangle([0, 0, CELL - 1, CELL - 1], outline=border, width=4)

    # Bottom status bar
    draw.rectangle([0, CELL - 30, CELL, CELL], fill=(15, 23, 42, 210))
    draw.text((10, CELL - 23), status_text[:46], fill=(241, 245, 249, 255), font=FONT_BAR)

    out = Image.alpha_composite(im, overlay).convert("RGB")
    return np.asarray(out)


def replay_episode_frames(
    result_path: Path,
    task_name: str,
    task_label: str,
) -> list[np.ndarray]:
    res = json.loads(result_path.read_text())
    task = TASKS[task_name]
    history = res.get("history", [])
    success = bool(res.get("success", False))
    score = float(res.get("score", 0.0))
    total_steps = max(1, len(history))

    np.random.seed(task.seed)
    env = RobotToolEnv(scene=task.scene, width=CELL, height=CELL, seed=task.seed)
    lo, hi = env.env._cartesian_bounds

    frames: list[np.ndarray] = []

    def snap(text: str, finished: bool = False) -> np.ndarray:
        rgb = env._render_camera("front")
        return _decorate_cell(rgb, task_label, text, finished, success, score)

    # Initial pose hold (~0.4s)
    init_f = snap("Start (initial scene)")
    frames.extend([init_f] * 8)

    last_sig = None
    repeat_count = 0

    for item in history:
        step = int(item.get("step", 0))
        tool = item.get("tool")
        args = item.get("args") or {}
        if not tool:
            f = snap(f"Step {step}/{total_steps}: invalid output")
            frames.extend([f] * 4)
            continue

        label = _format_tool_label(step, total_steps, tool, args)
        sig = (tool, json.dumps(args, sort_keys=True))
        if sig == last_sig:
            repeat_count += 1
        else:
            last_sig = sig
            repeat_count = 0

        if tool in ("move_to", "look_overhead"):
            if tool == "look_overhead":
                tx = float(args.get("x", 0.38))
                ty = float(args.get("y", 0.0))
                tz = float(args.get("z", 0.48))
            else:
                ee_now = env.data.sensor("2f85/pinch_pos").data
                tx = float(args.get("x", ee_now[0]))
                ty = float(args.get("y", ee_now[1]))
                tz = float(args.get("z", ee_now[2]))
            target = np.clip(np.array([tx, ty, tz], dtype=np.float64), lo, hi)
            moved = False
            for _ in range(30):
                tcp = env.data.sensor("2f85/pinch_pos").data
                err = target - tcp
                if np.linalg.norm(err) < 0.008:
                    break
                step_delta = np.clip(err, -0.04, 0.04)
                env.data.mocap_pos[0] = np.clip(tcp + step_delta, lo, hi)
                env.env.apply_action(np.zeros(7, dtype=np.float32))
                frames.append(snap(label))
                moved = True
            env.data.mocap_pos[0] = target
            for _ in range(4):
                env.env.apply_action(np.zeros(7, dtype=np.float32))
            frames.append(snap(label))
            if not moved:
                frames.extend([snap(label)] * (2 if repeat_count > 2 else 4))

        elif tool == "set_gripper":
            st = str(args.get("state", "open")).lower()
            if st not in ("open", "close"):
                st = "close" if "clos" in st else "open"
            cmd = 1.0 if st == "close" else -1.0
            for _ in range(8):
                env.env.apply_action(np.array([0, 0, 0, 0, 0, 0, cmd], dtype=np.float32))
                frames.append(snap(label))

        elif tool == "done":
            done_f = snap(label, finished=True)
            frames.extend([done_f] * 10)
            break

        else:
            # Pure perception / FK call
            hold = 2 if repeat_count >= 3 else 6
            frames.extend([snap(label)] * hold)

    final_label = (
        f"Done in {total_steps} steps | score={score:.2f}"
        if res.get("done_called")
        else f"Max steps ({total_steps}) | score={score:.2f}"
    )
    final_frame = snap(final_label, finished=True)
    frames.append(final_frame)
    env.close()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("comparison_3x3.mp4"))
    args = parser.parse_args()

    rows = [
        ("pick_cube", "1. Pick Cube"),
        ("red_to_red", "2. Red -> Red"),
        ("blue_to_purple", "3. Blue -> Purple"),
    ]
    cols = [
        ("Base Qwen3.5-4B (Before)", "eval_results/qwen3.5_4b__think-False__{task}/result.json"),
        ("Distilled Qwen3.5-4B v1 ($1.19)", "eval_results_v1/qwen35_4b_v1__think-False__{task}/result.json"),
        ("Claude Sonnet 5.5 (Frontier)", "eval_results_sonnet/claude-sonnet-5-5__think-False__{task}/result.json"),
    ]

    # Replay all 9 cells
    grid_frames: list[list[list[np.ndarray]]] = []
    col_scores: list[list[float]] = [[] for _ in cols]
    col_succ: list[list[bool]] = [[] for _ in cols]

    for r_idx, (task_name, task_label) in enumerate(rows):
        row_list = []
        for c_idx, (_col_title, tmpl) in enumerate(cols):
            p = Path(tmpl.format(task=task_name))
            if not p.exists():
                raise FileNotFoundError(f"Missing result file: {p}")
            meta = json.loads(p.read_text())
            col_scores[c_idx].append(float(meta["score"]))
            col_succ[c_idx].append(bool(meta["success"]))
            print(f"Replaying [{r_idx},{c_idx}] {p} (succ={meta['success']}, score={meta['score']})...", flush=True)
            row_list.append(replay_episode_frames(p, task_name, task_label))
        grid_frames.append(row_list)

    max_len = max(len(cell) for row in grid_frames for cell in row)
    # Add 2.5s final hold so viewers can read the final 3x3 board clearly
    total_out_frames = max_len + FPS * 2 + 12

    # Canvas dimensions divisible by 16 for clean H.264 encoding
    raw_w = 3 * CELL + 4 * GAP
    raw_h = HEADER_H + COL_H + 3 * CELL + 4 * GAP
    W = ((raw_w + 15) // 16) * 16
    H = ((raw_h + 15) // 16) * 16
    pad_x = (W - raw_w) // 2

    # Pre-render static header canvas
    base_canvas = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(base_canvas)
    draw.text(
        (pad_x + GAP, 16),
        "MuJoCo Tool-Calling VLA Distillation: Base vs Distilled Qwen3.5-4B vs Claude Sonnet 5.5",
        fill=(248, 250, 252),
        font=FONT_TITLE,
    )
    for c_idx, (col_title, _) in enumerate(cols):
        x0 = pad_x + GAP + c_idx * (CELL + GAP)
        avg = float(np.mean(col_scores[c_idx]))
        n_ok = sum(col_succ[c_idx])
        sub = f"{col_title}  [{n_ok}/3, {avg:.2f}]"
        color = (148, 163, 184) if c_idx == 0 else ((74, 222, 128) if c_idx == 1 else (96, 165, 250))
        draw.text((x0 + 4, HEADER_H + 8), sub, fill=color, font=FONT_COL)
    base_arr = np.asarray(base_canvas)

    print(f"Encoding {total_out_frames} frames ({total_out_frames/FPS:.1f}s) at {W}x{H} -> {args.out}...", flush=True)
    writer = imageio.get_writer(
        str(args.out),
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
    )
    last_frame = None
    for t in range(total_out_frames):
        canvas = base_arr.copy()
        for r_idx in range(3):
            y0 = HEADER_H + COL_H + GAP + r_idx * (CELL + GAP)
            for c_idx in range(3):
                x0 = pad_x + GAP + c_idx * (CELL + GAP)
                seq = grid_frames[r_idx][c_idx]
                fr = seq[min(t, len(seq) - 1)]
                canvas[y0 : y0 + CELL, x0 : x0 + CELL] = fr
        writer.append_data(canvas)
        last_frame = canvas
    writer.close()

    if last_frame is not None:
        preview_path = args.out.with_suffix(".png")
        Image.fromarray(last_frame).save(preview_path)
        print(f"Saved final frame preview: {preview_path}", flush=True)
    print(f"DONE: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
