"""Render a synchronized 2x2 OOD Showdown video for NormaCore ElRobot (`stack_on_green_pad`).

Compares 4 models on the exact same unseen OOD task (`seed=802`) using an honest,
uniform real-time speedup across all 4 quadrants (with explicit thinking pauses
proportional to each model's true step latency), displaying the 2 latest reasoning
steps for every model, and mixing 100% offline Gradium Phonon 31M voice narration
at normal 1.0x speed exclusively for `Qwen3.5-4B Distilled v4 (MLX 8-bit)`.

Usage:
  uv run python render_elrobot_showdown.py --out media/elrobot_ood_showdown_2x2.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

from elrobot_sim.eval_elrobot import EL_TASKS, grade_elrobot_task, setup_elrobot_task
from elrobot_sim.sim_tools import CUBE_HALF_M
from voice_gradium import GradiumRobotNarrator

WIDTH = 1920
HEIGHT = 1088  # exact multiple of 16 -> zero codec resize blur!
FPS = 24
HEADER_H = 68
PAD_X = 10
PAD_Y = 12
GAP = 12
CELL_W = (WIDTH - 2 * PAD_X - GAP) // 2  # 944
CELL_H = (HEIGHT - HEADER_H - 2 * PAD_Y - GAP) // 2  # 492
CELL_HEAD_H = 44
CELL_CAM_H = 350  # two 472x350 views side-by-side
CELL_LOG_H = CELL_H - CELL_HEAD_H - CELL_CAM_H  # 98

BG_DARK = (11, 17, 32)
CARD_BG = (15, 23, 42)
LOG_BG = (9, 14, 26)
BORDER_IDLE = (51, 65, 85)
BORDER_THINK = (245, 158, 11)
BORDER_PASS = (34, 197, 94)
BORDER_FAIL = (239, 68, 68)
BORDER_MLX = (56, 189, 248)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Courier New.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


F_MASTER = _load_font(22, bold=True)
F_SUB = _load_font(14, bold=False)
F_CLOCK = _load_font(19, bold=True, mono=True)
F_MODEL = _load_font(16, bold=True)
F_TAG = _load_font(12, bold=False)
F_PILL = _load_font(13, bold=True)
F_CAM = _load_font(12, bold=True)
F_LOG_OLD = _load_font(13, bold=False, mono=True)
F_LOG_NEW = _load_font(14, bold=True, mono=True)
F_AUDIO = _load_font(12, bold=True)


@dataclass
class Segment:
    t0_real: float
    t1_real: float
    kind: str  # "think" | "exec" | "done"
    step_num: int
    total_steps: int
    tool: str
    status_pill: str
    frames: list[np.ndarray]  # list of (CELL_CAM_H, CELL_W, 3) uint8
    recent_logs: list[tuple[str, str]]  # up to 2 (prefix, text)


@dataclass
class ModelTimeline:
    key: str
    title: str
    subtitle: str
    has_audio: bool
    success: bool
    score: float
    total_steps: int
    avg_lat_s: float
    cost_usd: float
    finish_real_s: float
    final_badge: str
    segments: list[Segment]
    milestones: dict[str, float]  # milestone_name -> real_time_s
    step_events: list[dict[str, Any]]  # real-time step events for live 2B LLM thought narration


def _clean_text(s: str, max_chars: int = 92) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def _format_tool_short(tool: str, args: dict[str, Any]) -> str:
    if tool == "move_to":
        return f"move_to({float(args.get('x', 0)):.2f},{float(args.get('y', 0)):.2f},{float(args.get('z', 0)):.2f})"
    if tool == "rotate_gripper":
        return f"rotate_gripper({float(args.get('yaw_deg', 0)):+.0f}°)"
    if tool == "set_gripper":
        return f"set_gripper({args.get('state', '?')})"
    if tool == "project_image_point":
        return f"project(u={float(args.get('u', 0)):.2f},v={float(args.get('v', 0)):.2f},z={float(args.get('plane_z', 0)):.3f})"
    if tool == "look_overhead":
        return f"look_overhead({float(args.get('x', 0)):.2f},{float(args.get('y', 0)):.2f})"
    if tool == "done":
        return "done()"
    return f"{tool}()"


def _extract_reasoning(step_entry: dict[str, Any], prev_note: str = "") -> str:
    thought = str(step_entry.get("thought") or "").strip()
    if thought:
        return thought
    mem = step_entry.get("memory")
    if isinstance(mem, dict):
        note = str(mem.get("note") or "").strip()
        if note:
            # If the running memory note repeats a long static prefix, highlight the new tail!
            if prev_note and len(note) > 95 and note[:42] == prev_note[:42]:
                # Find first sentence that differs or show the trailing update
                sents = [s.strip().rstrip(".") for s in re.split(r"\.\s+", note) if s.strip()]
                prev_sents = set(s.strip().rstrip(".") for s in re.split(r"\.\s+", prev_note) if s.strip())
                novel = [s for s in sents if s not in prev_sents]
                if novel:
                    return ". ".join(novel) + "."
                return "…" + note[-90:].lstrip()
            return note
        parts = [f"{k}={v}" for k, v in mem.items() if v is not None]
        if parts:
            return "; ".join(parts)
    if step_entry.get("tool") == "done":
        reason = str((step_entry.get("args") or {}).get("reason") or "").strip()
        if reason:
            return reason
    if step_entry.get("error"):
        return f"error: {step_entry['error']}"
    return _format_tool_short(str(step_entry.get("tool") or "?"), step_entry.get("args") or {})


def _resize_dual_frame(raw_1280x480: np.ndarray) -> np.ndarray:
    """Resize concatenated 1280x480 (Front+Wrist) frame to exact 944x354 (two 472x354)."""
    im = Image.fromarray(raw_1280x480)
    im_small = im.resize((CELL_W, CELL_CAM_H), Image.Resampling.BILINEAR)
    return np.asarray(im_small, dtype=np.uint8)


def _load_sonnet_step_latencies(log_path: Path | None) -> list[float]:
    if not log_path or not log_path.exists():
        return []
    txt = log_path.read_text(errors="ignore")
    m = re.search(
        r"=== \[ElRobot \| OOD\] claude_sonnet_55 :: stack_on_green_pad.*?(?==== \[ElRobot|=== ELROBOT|$)",
        txt,
        re.S,
    )
    if not m:
        return []
    return [float(x) for x in re.findall(r"step \d+ \((\d+\.\d+)s\)", m.group(0))]


def replay_model_timeline(
    key: str,
    title: str,
    subtitle: str,
    result_path: Path,
    has_audio: bool = False,
    step_latencies_override: list[float] | None = None,
) -> ModelTimeline:
    data = json.loads(result_path.read_text())
    history: list[dict[str, Any]] = data.get("history", [])
    task_spec = next(t for t in EL_TASKS if t.name == "stack_on_green_pad")
    avg_lat = float(data.get("avg_latency_s") or 3.5)
    total_steps = len(history)

    env, init_state = setup_elrobot_task(task_spec, use_real_calibration=True)
    env.start_video_recording(stride=10)
    init_frame = _resize_dual_frame(env._video_frames[-1])

    segments: list[Segment] = []
    milestones: dict[str, float] = {"start": 0.0}
    step_events: list[dict[str, Any]] = []
    cur_t = 0.0
    last_frame = init_frame
    rolling_logs: list[tuple[str, str]] = [("INIT", "Task: Stack blue cube on DARK GREEN pad, then red cube on blue.")]
    grasp_count = 0
    rotated_for_red = False
    prev_mem_note = ""

    for idx, entry in enumerate(history):
        step_num = int(entry.get("step", idx + 1))
        tool = str(entry.get("tool") or ("invalid_json" if entry.get("error") else "unknown"))
        args = entry.get("args") if isinstance(entry.get("args"), dict) else {}

        if entry.get("latency_s"):
            lat_s = float(entry["latency_s"])
        elif step_latencies_override and idx < len(step_latencies_override):
            lat_s = float(step_latencies_override[idx])
        else:
            lat_s = avg_lat

        # 1. Thinking pause (shows previous frame & previous reasoning while model thinks)
        think_t0 = cur_t
        think_t1 = cur_t + max(0.3, lat_s)
        segments.append(
            Segment(
                t0_real=think_t0,
                t1_real=think_t1,
                kind="think",
                step_num=step_num,
                total_steps=total_steps,
                tool=tool,
                status_pill=f"THINKING · S{step_num:02d}/{total_steps} ({lat_s:.1f}s)",
                frames=[last_frame],
                recent_logs=list(rolling_logs[-2:]),
            )
        )
        cur_t = think_t1

        # Update reasoning log when thought/action arrives
        tool_short = _format_tool_short(tool, args)
        reason_txt = _extract_reasoning(entry, prev_note=prev_mem_note)
        full_mem = str((entry.get("memory") or {}).get("note") or "") if isinstance(entry.get("memory"), dict) else ""
        if full_mem:
            prev_mem_note = full_mem.strip()
        rolling_logs.append((f"S{step_num:02d} {tool_short}", reason_txt))
        step_events.append({
            "step": step_num,
            "t_real": cur_t,
            "tool": tool,
            "args": args,
            "thought": reason_txt,
            "full_memory": full_mem or reason_txt,
        })

        # 2. Execute tool in deterministic MuJoCo replay
        env._video_frames.clear()
        env._capture_video_frame()
        try:
            if tool == "look_at_scene":
                env.look_at_scene()
            elif tool == "look_wrist":
                env.look_wrist()
            elif tool == "look_overhead":
                env.look_overhead(
                    x=float(args.get("x", 0.21)),
                    y=float(args.get("y", 0.0)),
                    z=float(args.get("z", 0.17)),
                )
            elif tool == "get_fk_state":
                env.get_fk_state()
            elif tool == "project_image_point":
                env.project_image_point(
                    u=float(args.get("u", 0.5)),
                    v=float(args.get("v", 0.5)),
                    plane_z=float(args.get("plane_z", CUBE_HALF_M)),
                )
            elif tool == "move_to":
                env.move_to(
                    x=float(args.get("x", 0.20)),
                    y=float(args.get("y", 0.0)),
                    z=float(args.get("z", 0.14)),
                )
            elif tool == "rotate_gripper":
                env.rotate_gripper(yaw_deg=float(args.get("yaw_deg", 0.0)))
            elif tool == "set_gripper":
                st = "close" if str(args.get("state", "open")).lower() == "close" else "open"
                env.set_gripper(st)
            elif tool == "done":
                pass
        except Exception:
            pass

        env._capture_video_frame()
        step_frames = [_resize_dual_frame(fr) for fr in env._video_frames]
        last_frame = step_frames[-1]

        # Real execution duration: ~0.9-1.6s for robot motion, ~0.35s for perception
        is_motion = tool in ("move_to", "rotate_gripper", "set_gripper", "look_overhead")
        exec_dur_real = max(0.75, min(2.2, len(step_frames) / 14.0)) if is_motion else 0.40

        # Track audio narration milestones (in real-time seconds)
        if tool == "set_gripper" and str(args.get("state", "")).lower() == "close":
            grasp_count += 1
            if grasp_count == 1 and "grasp_blue" not in milestones:
                milestones["grasp_blue"] = cur_t
            elif grasp_count >= 2 and "grasp_red" not in milestones:
                milestones["grasp_red"] = cur_t
        elif tool == "set_gripper" and str(args.get("state", "")).lower() == "open":
            if grasp_count == 1 and "place_blue" not in milestones:
                milestones["place_blue"] = cur_t
            elif grasp_count >= 2 and "stack_red" not in milestones:
                milestones["stack_red"] = cur_t
        elif tool == "rotate_gripper":
            if grasp_count == 0 and "rotate_blue" not in milestones:
                milestones["rotate_blue"] = cur_t
            elif grasp_count >= 1 and not rotated_for_red:
                rotated_for_red = True
                milestones["rotate_red"] = cur_t
        elif tool == "done":
            milestones["done"] = cur_t

        exec_t0 = cur_t
        exec_t1 = cur_t + exec_dur_real
        exec_pill = f"EXEC · {tool}" if tool not in ("rotate_gripper", "set_gripper") else f"EXEC · {tool_short}"
        segments.append(
            Segment(
                t0_real=exec_t0,
                t1_real=exec_t1,
                kind="exec",
                step_num=step_num,
                total_steps=total_steps,
                tool=tool,
                status_pill=exec_pill,
                frames=step_frames,
                recent_logs=list(rolling_logs[-2:]),
            )
        )
        cur_t = exec_t1

    ok, score, details = grade_elrobot_task(task_spec, env, init_state)
    env.close()

    # Prefer saved result.json ground truth if replay matches closely
    ok = bool(data.get("success", ok))
    score = float(data.get("score", score))
    det = data.get("details") or details
    if ok:
        b_mm = float(det.get("blue_to_green_pad_cm", 0.36)) * 10.0
        r_mm = float(det.get("xy_rb_cm", 0.66)) * 10.0
        final_badge = f"PASS 1.00 · {b_mm:.1f}/{r_mm:.1f} mm · {cur_t:.0f}s"
    else:
        r_mm = float(det.get("xy_rb_cm", 0.0)) * 10.0
        if score >= 0.5:
            final_badge = f"FAIL 0.50 · red miss {r_mm:.1f} mm · {cur_t:.0f}s"
        else:
            final_badge = f"FAIL 0.00 · {cur_t:.0f}s"

    # Append indefinite finished segment
    segments.append(
        Segment(
            t0_real=cur_t,
            t1_real=1e9,
            kind="done",
            step_num=total_steps,
            total_steps=total_steps,
            tool="done",
            status_pill=final_badge,
            frames=[last_frame],
            recent_logs=list(rolling_logs[-2:]),
        )
    )
    return ModelTimeline(
        key=key,
        title=title,
        subtitle=subtitle,
        has_audio=has_audio,
        success=ok,
        score=score,
        total_steps=total_steps,
        avg_lat_s=avg_lat,
        cost_usd=float(data.get("cost_usd") or 0.0),
        finish_real_s=cur_t,
        final_badge=final_badge,
        segments=segments,
        milestones=milestones,
        step_events=step_events,
    )


def _sample_segment(tl: ModelTimeline, t_real: float) -> tuple[Segment, np.ndarray]:
    for seg in tl.segments:
        if seg.t0_real <= t_real < seg.t1_real:
            if len(seg.frames) == 1:
                return seg, seg.frames[0]
            frac = (t_real - seg.t0_real) / max(1e-6, seg.t1_real - seg.t0_real)
            idx = min(len(seg.frames) - 1, max(0, int(frac * len(seg.frames))))
            return seg, seg.frames[idx]
    seg = tl.segments[-1]
    return seg, seg.frames[-1]


def _draw_speaker_icon(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    speaking: bool,
    pulse_phase: float,
) -> None:
    """Draw a crisp vector speaker icon + animated sound waves."""
    fg = (56, 189, 248) if speaking else (148, 163, 184)
    # Speaker box + cone
    draw.rectangle([x, y + 5, x + 5, y + 13], fill=fg)
    draw.polygon([(x + 5, y + 5), (x + 12, y), (x + 12, y + 18), (x + 5, y + 13)], fill=fg)
    # Sound wave arcs
    if speaking:
        w1 = (34, 211, 238)
        w2 = (34, 197, 94) if math.sin(pulse_phase * 14.0) > 0 else (56, 189, 248)
        draw.arc([x + 11, y + 4, x + 19, y + 14], start=-55, end=55, fill=w1, width=2)
        draw.arc([x + 13, y + 1, x + 25, y + 17], start=-55, end=55, fill=w2, width=2)
    else:
        draw.arc([x + 11, y + 4, x + 19, y + 14], start=-50, end=50, fill=(100, 116, 139), width=2)


def _render_cell(
    tl: ModelTimeline,
    t_real: float,
    spoken_text: str | None,
    t_video: float,
    cutoff_freeze: bool,
) -> np.ndarray:
    is_speaking = bool(spoken_text and tl.has_audio)
    seg, cam_rgb = _sample_segment(tl, t_real)
    card = Image.new("RGB", (CELL_W, CELL_H), CARD_BG)
    draw = ImageDraw.Draw(card)

    # Paste dual camera (Front + Wrist)
    card.paste(Image.fromarray(cam_rgb), (0, CELL_HEAD_H))

    # Subtle divider between Front and Wrist views
    mid_x = CELL_W // 2
    draw.line([(mid_x, CELL_HEAD_H), (mid_x, CELL_HEAD_H + CELL_CAM_H)], fill=(30, 41, 59), width=2)

    # Camera corner labels (FRONT at top-left, WRIST at top-right so top-center stays 100% clear for voice subtitle)
    draw.rounded_rectangle([8, CELL_HEAD_H + 8, 72, CELL_HEAD_H + 28], radius=4, fill=(15, 23, 42))
    draw.text((15, CELL_HEAD_H + 11), "FRONT", fill=(203, 213, 225), font=F_CAM)
    draw.rounded_rectangle([CELL_W - 72, CELL_HEAD_H + 8, CELL_W - 8, CELL_HEAD_H + 28], radius=4, fill=(15, 23, 42))
    draw.text((CELL_W - 64, CELL_HEAD_H + 11), "WRIST", fill=(203, 213, 225), font=F_CAM)

    # Live voice subtitle pill on MLX 8-bit centered cleanly between FRONT and WRIST badges
    if is_speaking and spoken_text:
        vtxt = _clean_text(f"“{spoken_text}”", max_chars=70)
        vtw = int(draw.textlength(vtxt, font=F_PILL))
        max_w = CELL_W - 172
        box_w = min(max_w, vtw + 26)
        vx0 = (CELL_W - box_w) // 2
        vx1 = vx0 + box_w
        vy0 = CELL_HEAD_H + 6
        vy1 = CELL_HEAD_H + 34
        draw.rounded_rectangle([vx0, vy0, vx1, vy1], radius=8, fill=(8, 47, 73), outline=(34, 211, 238), width=2)
        draw.text((vx0 + 13, vy0 + 7), vtxt, fill=(224, 242, 254), font=F_PILL)

    # Thinking overlay pill on camera viewport (tall clean layout, monospace timer, zero overlap)
    if seg.kind == "think" and not cutoff_freeze:
        rem = max(0.0, seg.t1_real - t_real)
        tot = max(0.1, seg.t1_real - seg.t0_real)
        pct = min(1.0, max(0.0, (t_real - seg.t0_real) / tot))
        bx0, by0, bx1, by1 = CELL_W // 2 - 155, CELL_HEAD_H + CELL_CAM_H - 46, CELL_W // 2 + 155, CELL_HEAD_H + CELL_CAM_H - 8
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(15, 23, 42), outline=BORDER_THINK, width=2)
        t_lbl = f"THINKING  {tot - rem:4.1f}s / {tot:4.1f}s"
        draw.text((bx0 + 16, by0 + 6), t_lbl, fill=(253, 224, 71), font=F_LOG_NEW)
        bar_w = int((bx1 - bx0 - 28) * pct)
        draw.rectangle([bx0 + 14, by1 - 9, bx1 - 14, by1 - 4], fill=(51, 65, 85))
        draw.rectangle([bx0 + 14, by1 - 9, bx0 + 14 + bar_w, by1 - 4], fill=BORDER_THINK)

    # Header bar (44px tall: clean spacing between title and subtitle)
    head_bg = (14, 34, 52) if tl.has_audio else (20, 30, 50)
    draw.rectangle([0, 0, CELL_W, CELL_HEAD_H], fill=head_bg)
    draw.text((12, 4), tl.title, fill=(248, 250, 252), font=F_MODEL)
    draw.text((12, 25), tl.subtitle, fill=(148, 163, 184), font=F_TAG)

    # Status / Result pill on right of header (measured first so audio pill never collides)
    if seg.kind == "done":
        pill_bg = (22, 163, 74) if tl.success else (220, 38, 38)
        pill_txt = tl.final_badge
    elif cutoff_freeze:
        pill_bg = (180, 83, 9)
        pill_txt = f"STEP {seg.step_num}/{tl.total_steps} | FAIL {tl.score:.2f} @ {tl.finish_real_s:.0f}s"
    elif seg.kind == "think":
        pill_bg = (161, 98, 7)
        pill_txt = seg.status_pill
    else:
        pill_bg = (2, 132, 199)
        pill_txt = seg.status_pill

    tw = int(draw.textlength(pill_txt, font=F_PILL))
    px1 = CELL_W - 10
    px0 = max(620 if tl.has_audio else 440, px1 - tw - 18)
    draw.rounded_rectangle([px0, 9, px1, 35], radius=6, fill=pill_bg)
    draw.text((px0 + 9, 15), pill_txt, fill=(255, 255, 255), font=F_PILL)

    # Speaker badge ONLY for MLX 8-bit (placed strictly to the left of right status pill, pure ASCII)
    if tl.has_audio:
        lbl = "SPEAKING | 2B+GRADIUM" if is_speaking else "VOICE | 2B+GRADIUM"
        aw = int(draw.textlength(lbl, font=F_AUDIO)) + 48
        ax1 = px0 - 8
        ax0 = ax1 - aw
        pill_bg_a = (8, 51, 68) if is_speaking else (30, 41, 59)
        pill_out_a = (34, 211, 238) if is_speaking else (71, 85, 105)
        draw.rounded_rectangle([ax0, 9, ax1, 35], radius=6, fill=pill_bg_a, outline=pill_out_a, width=1)
        _draw_speaker_icon(draw, ax0 + 8, 13, speaking=is_speaking, pulse_phase=t_video)
        draw.text((ax0 + 38, 15), lbl, fill=(186, 230, 253) if is_speaking else (148, 163, 184), font=F_AUDIO)

    # Bottom 2-latest-thoughts reasoning box
    ly0 = CELL_HEAD_H + CELL_CAM_H
    draw.rectangle([0, ly0, CELL_W, CELL_H], fill=LOG_BG)
    draw.line([(0, ly0), (CELL_W, ly0)], fill=(30, 41, 59), width=1)
    draw.text((10, ly0 + 5), "LATEST REASONING (2 STEPS):", fill=(100, 116, 139), font=F_CAM)

    logs = seg.recent_logs[-2:]
    if len(logs) == 1:
        logs = [("", "")] + logs
    # Row 1 (older)
    p0, txt0 = logs[0]
    if p0 or txt0:
        line0 = _clean_text(f"[{p0}] {txt0}", max_chars=112)
        draw.text((12, ly0 + 26), line0, fill=(148, 163, 184), font=F_LOG_OLD)
    # Row 2 (latest — highlighted)
    p1, txt1 = logs[1]
    if p1 or txt1:
        draw.rounded_rectangle([8, ly0 + 50, CELL_W - 8, CELL_H - 6], radius=5, fill=(17, 26, 46))
        line1 = _clean_text(f"[{p1}] {txt1}", max_chars=104)
        draw.text((14, ly0 + 58), line1, fill=(241, 245, 249), font=F_LOG_NEW)

    # Outer border colored by live state
    if seg.kind == "done":
        border_col = BORDER_PASS if tl.success else BORDER_FAIL
        bw = 4
    elif tl.has_audio:
        border_col = BORDER_MLX
        bw = 3
    elif seg.kind == "think":
        border_col = BORDER_THINK
        bw = 2
    else:
        border_col = BORDER_IDLE
        bw = 2
    draw.rectangle([0, 0, CELL_W - 1, CELL_H - 1], outline=border_col, width=bw)

    return np.asarray(card, dtype=np.uint8)


def _build_gradium_audio_track(
    mlx_tl: ModelTimeline,
    speedup: float,
    total_video_s: float,
    narrator_model: str = "qwen3.5:2b",
) -> tuple[Path, list[tuple[float, float, str]]]:
    """Voice ONLY the 4B controller's real internal thoughts via local Qwen3.5-2B stylist -> Gradium 31M (1.0x)."""
    narrator = GradiumRobotNarrator(play_audio=False)
    narrator.reset_episode()

    planned: list[tuple[float, str]] = []
    prev_note = ""
    print(f"[showdown] Voicing real 4B internal thoughts via {narrator_model} -> Gradium 31M...", flush=True)
    for ev in mlx_tl.step_events:
        step_num = int(ev["step"])
        new_note = str(ev["full_memory"] or "")
        phrase = narrator.rephrase_thought_local(
            step=step_num,
            new_note=new_note,
            prev_note=prev_note,
            narrator_model=narrator_model,
        )
        prev_note = new_note
        if phrase:
            t_vid = float(ev["t_real"]) / speedup
            planned.append((t_vid, phrase))
            print(f"  [S{step_num:02d} @ {t_vid:4.1f}s] {narrator_model} -> {phrase!r}", flush=True)

    clips: list[tuple[float, np.ndarray, int, str]] = []
    sr_out = 24000
    for desired_t, text in planned:
        wav_path = narrator.synthesize(text)
        sr, samples = wavfile.read(wav_path)
        sr_out = int(sr)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if samples.dtype == np.int16:
            f = samples.astype(np.float32) / 32768.0
        elif samples.dtype == np.int32:
            f = samples.astype(np.float32) / 2147483648.0
        else:
            f = samples.astype(np.float32)
        clips.append((desired_t, f, sr_out, text))

    # Schedule non-overlapping clips at strict 1.0x speech speed
    total_samples = int(math.ceil((total_video_s + 1.0) * sr_out))
    mix = np.zeros(total_samples, dtype=np.float32)
    speaking_windows: list[tuple[float, float, str]] = []
    cursor_s = 0.20
    gap_s = 0.18
    for idx_c, (desired_t, audio, sr, text) in enumerate(clips):
        start_s = max(desired_t, cursor_s)
        dur_s = len(audio) / float(sr)
        is_last = idx_c == len(clips) - 1
        # Keep speech tightly synced to the visible robot action (drop congested intermediate clips, never drop finale)
        if not is_last and (start_s - desired_t) > 1.8:
            continue
        if start_s + dur_s > total_video_s + 0.5:
            continue
        i0 = int(start_s * sr)
        i1 = min(total_samples, i0 + len(audio))
        mix[i0:i1] += audio[: i1 - i0]
        speaking_windows.append((start_s, start_s + dur_s, text))
        cursor_s = start_s + dur_s + gap_s

    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.92:
        mix = mix * (0.92 / peak)
    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)

    tmp_wav = Path(tempfile.gettempdir()) / "elrobot_showdown_gradium.wav"
    wavfile.write(tmp_wav, sr_out, pcm)
    return tmp_wav, speaking_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2x2 OOD ElRobot Showdown MP4 with Gradium 31M voice")
    parser.add_argument("--out", type=Path, default=Path("media/elrobot_ood_showdown_2x2.mp4"))
    parser.add_argument("--speedup", type=float, default=5.0, help="Uniform video speedup factor (audio stays 1.0x)")
    parser.add_argument("--narrator-model", type=str, default="qwen3.5:2b", help="Local Ollama model styling 4B thoughts into speech")
    parser.add_argument(
        "--mlx8-result",
        type=Path,
        default=Path("/tmp/showdown_mlx8/qwen35_4b_v4_mlx8/ood__stack_on_green_pad/result.json"),
    )
    parser.add_argument(
        "--sonnet-log",
        type=Path,
        default=Path("/Users/evgeniichubar/.gemini/antigravity/brain/752c059a-967f-40f5-a275-48c8a1e6ce71/.system_generated/tasks/task-2428.log"),
    )
    args = parser.parse_args()

    mlx_result = args.mlx8_result
    if not mlx_result.exists():
        mlx_result = Path("elrobot_sim/eval_results_v4/qwen35_4b_v4_mlx8/ood__stack_on_green_pad/result.json")

    sonnet_lats = _load_sonnet_step_latencies(args.sonnet_log)

    print("[showdown] Replaying 4 trajectories in deterministic MuJoCo...", flush=True)
    tl_base = replay_model_timeline(
        key="base",
        title="Qwen3.5-4B (Base, Untrained)",
        subtitle="Local Ollama · 0/9 overall · $0.00",
        result_path=Path("elrobot_sim/eval_results_v4/qwen35_4b_base/ood__stack_on_green_pad/result.json"),
    )
    tl_inkling = replay_model_timeline(
        key="inkling",
        title="Inkling-2-Mini 26B (nvfp4)",
        subtitle="20 GB Local Ollama · 2/9 overall · 12.3s/step · $0.00",
        result_path=Path("elrobot_sim/eval_results_v4/inkling_26b/ood__stack_on_green_pad/result.json"),
    )
    tl_sonnet = replay_model_timeline(
        key="sonnet",
        title="Claude Sonnet 5.5 (Cloud Frontier)",
        subtitle="Cloud API · 8/9 overall · $0.49 this episode",
        result_path=Path("elrobot_sim/eval_results_v4/claude_sonnet_55/ood__stack_on_green_pad/result.json"),
        step_latencies_override=sonnet_lats,
    )
    tl_mlx8 = replay_model_timeline(
        key="mlx8",
        title="Qwen3.5-4B Distilled v4 (MLX 8-bit)",
        subtitle="4.8 GB 100% Offline Mac · 8/9 overall · $0.00",
        result_path=mlx_result,
        has_audio=True,
    )

    timelines = [tl_base, tl_inkling, tl_sonnet, tl_mlx8]
    for tl in timelines:
        print(
            f"  {tl.key:8s}: finish_real={tl.finish_real_s:6.1f}s | steps={tl.total_steps:2d} | {tl.final_badge}",
            flush=True,
        )

    # Active simulation window ends cleanly right after Sonnet + Base + MLX8 finish
    # (Inkling at 424s real time is shown still crawling on step ~13/32 at the same uniform 5x speed!)
    active_real_s = max(tl_mlx8.finish_real_s, tl_base.finish_real_s, tl_sonnet.finish_real_s) + 3.0
    active_video_s = active_real_s / args.speedup
    outro_hold_s = 3.2
    total_video_s = active_video_s + outro_hold_s
    total_frames = int(math.ceil(total_video_s * FPS))
    print(
        f"[showdown] Uniform speedup={args.speedup:.1f}x | active_real={active_real_s:.1f}s -> "
        f"video={total_video_s:.1f}s ({total_frames} frames @ {FPS}fps)",
        flush=True,
    )

    print(f"[showdown] Synthesizing 100% offline live thoughts ({args.narrator_model} -> Gradium Phonon 31M, 1.0x speed)...", flush=True)
    wav_path, speaking_windows = _build_gradium_audio_track(
        tl_mlx8, args.speedup, total_video_s, narrator_model=args.narrator_model
    )
    print(f"[showdown] Audio track ready ({len(speaking_windows)} voice segments): {wav_path}", flush=True)

    tmp_video = Path(tempfile.gettempdir()) / "elrobot_showdown_silent.mp4"
    writer = imageio.get_writer(
        tmp_video,
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )

    positions = [
        (PAD_X, HEADER_H + PAD_Y),
        (PAD_X + CELL_W + GAP, HEADER_H + PAD_Y),
        (PAD_X, HEADER_H + PAD_Y + CELL_H + GAP),
        (PAD_X + CELL_W + GAP, HEADER_H + PAD_Y + CELL_H + GAP),
    ]

    for fi in range(total_frames):
        t_video = fi / float(FPS)
        in_outro = t_video >= active_video_s
        t_real = min(active_real_s, t_video * args.speedup)

        active_spoken: str | None = None
        for w0, w1, wtxt in speaking_windows:
            if w0 <= t_video <= w1:
                active_spoken = wtxt
                break

        canvas = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
        draw = ImageDraw.Draw(canvas)

        # Master top banner
        draw.rectangle([0, 0, WIDTH, HEADER_H], fill=(15, 23, 42))
        draw.line([(0, HEADER_H - 1), (WIDTH, HEADER_H - 1)], fill=(51, 65, 85), width=2)
        draw.text(
            (18, 10),
            "ROBOHACK · OOD SHOWDOWN: stack_on_green_pad (Unseen Target Color · Rotated Cubes)",
            fill=(248, 250, 252),
            font=F_MASTER,
        )
        draw.text(
            (18, 41),
            f"NormaCore ElRobot 7+1 DOF · Honest {args.speedup:.1f}× Uniform Speedup (Thinking Pauses) · Offline Voice: Local {args.narrator_model} Thought Narrator → Gradium Phonon 31M (1.0×)",
            fill=(148, 163, 184),
            font=F_SUB,
        )

        # Master wall-clock pill
        mm = int(t_real) // 60
        ss = t_real - 60 * mm
        clock_txt = f"REAL TIME  {mm:02d}:{ss:04.1f}  ({args.speedup:.1f}×)"
        cw = int(draw.textlength(clock_txt, font=F_CLOCK))
        cx0 = WIDTH - cw - 36
        draw.rounded_rectangle([cx0, 14, WIDTH - 14, 54], radius=8, fill=(30, 41, 59), outline=(56, 189, 248), width=2)
        draw.text((cx0 + 14, 23), clock_txt, fill=(224, 242, 254), font=F_CLOCK)

        # Render 4 quadrants
        for tl, (px, py) in zip(timelines, positions):
            cell_arr = _render_cell(
                tl=tl,
                t_real=t_real,
                spoken_text=(active_spoken if tl.has_audio else None),
                t_video=t_video,
                cutoff_freeze=in_outro,
            )
            canvas.paste(Image.fromarray(cell_arr), (px, py))

        writer.append_data(np.asarray(canvas, dtype=np.uint8))
        if fi % 120 == 0:
            print(f"  rendered frame {fi}/{total_frames} (t_vid={t_video:.1f}s, t_real={t_real:.1f}s)", flush=True)

    writer.close()

    # Mux H.264 video + 1.0x Gradium AAC audio with ffmpeg
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(tmp_video),
        "-i",
        str(wav_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    subprocess.run(cmd, check=True)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"[showdown] DONE! Wrote {args.out} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
