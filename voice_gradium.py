"""100% Offline Robot Voice Narrator powered by Gradium Phonon 31M (`ptts`).

Provides concise, non-repetitive safety & milestone voice callouts for robotic
manipulation episodes (start safety warning, workspace scan, target lock,
grasp/release milestones, and completion safety clearance) without reading raw
JSON or spamming intermediate motion hops.

Runs 100% offline on Apple Silicon via `hf://gradium/phonon-31m-en` (~65 MB,
Apache 2.0, Metal-accelerated, ~0.3s synthesis latency) with disk WAV caching.

Usage:
  uv run python voice_gradium.py --demo --play
  uv run python voice_gradium.py --say "Caution. Robot arm active. Please clear the workspace." --play
  uv run python voice_gradium.py --narrate-result eval_results_ood/claude_sonnet_55__stack_tower_3/result.json --play
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


class GradiumRobotNarrator:
    """Concise, stateful robot narrator using local offline Gradium Phonon 31M."""

    def __init__(
        self,
        model_id: str = "hf://gradium/phonon-31m-en",
        lang: str = "en",
        quant: str = "q8",
        voice: str | None = None,
        cache_dir: Path = Path("voice_cache"),
        play_audio: bool = True,
        blocking: bool = False,
    ) -> None:
        self.model_id = model_id
        self.lang = lang
        self.quant = quant
        self.voice = voice
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.play_audio = play_audio
        self.blocking = blocking
        self._tts = None
        self._last_proc: subprocess.Popen[bytes] | None = None
        self.reset_episode()

    def _ensure_loaded(self) -> Any:
        if self._tts is None:
            import ptts

            self._tts = ptts.TTS(self.model_id, lang=self.lang, quant=self.quant)
        return self._tts

    def reset_episode(self) -> None:
        self._scanned = False
        self._localized_in_phase = False
        self._holding = False
        self._grasp_count = 0
        self._completed = False
        self._spoken_history: list[str] = []

    def rephrase_thought_local(
        self,
        step: int,
        tool: str,
        args: dict[str, Any] | None,
        thought: str,
        narrator_model: str = "qwen3.5:2b",
        ollama_host: str = "http://127.0.0.1:11434",
        min_gap_steps: int = 4,
        last_spoken_step: int = -99,
    ) -> str | None:
        """Use a tiny local Ollama LLM (e.g. qwen3.5:2b) to turn raw robot memory/tool
        steps into lively, natural 1-sentence first-person speech — or SILENT for micro-hops."""
        args = args or {}
        # Trigger live LLM narration only on meaningful robot actions, not repetitive move_to hops
        is_key_event = step == 1 or tool in ("rotate_gripper", "set_gripper", "done")
        if not is_key_event:
            return None

        action_hint = {
            "project_image_point": "measuring the 3D position of an object from the camera",
            "look_at_scene": "inspecting the table from the front camera",
            "look_overhead": "scanning the workspace from above",
            "rotate_gripper": f"rotating the wrist by {args.get('yaw_deg', 0)} degrees to match the cube angle",
            "set_gripper": (
                "closing the gripper jaws to pick up a cube"
                if str(args.get("state", "")).lower() == "close"
                else "opening the gripper jaws to release the cube in place"
            ),
            "done": "finishing the task and lifting the arm clear",
        }.get(tool, f"executing {tool}")

        system_prompt = (
            "You are the lively, concise first-person voice of an autonomous desktop robot arm. "
            "Turn the robot's current action and raw controller note into ONE natural spoken English sentence "
            "(7 to 14 words) explaining what you are doing right now to a human watching.\n"
            "Strict rules:\n"
            "- Describe ONLY what is happening in THIS exact action — never claim you already grasped or finished unless the action says so.\n"
            "- Never say raw coordinates, decimals, pixel values, or tool names.\n"
            "- Never repeat a phrase you already said.\n"
            "- Output ONLY the single spoken sentence (no quotes, no prefix, no markdown)."
        )
        prev_txt = " | ".join(self._spoken_history[-4:]) if self._spoken_history else "(none yet)"
        user_prompt = (
            f"Current action: {action_hint}\n"
            f"Controller note: {thought or '(none)'}\n"
            f"Previously spoken (do NOT repeat): {prev_txt}\n"
            "One lively first-person sentence:"
        )
        payload = {
            "model": narrator_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.45, "num_predict": 48},
        }
        req = urllib.request.Request(
            f"{ollama_host.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

        text = str((body.get("message") or {}).get("content") or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        text = text.strip("\"'` \n")
        if not text or text.upper().startswith("SILENT"):
            return None
        text = re.sub(r"\s+", " ", text)
        if len(text) > 115:
            text = text[:112].rsplit(" ", 1)[0] + "."
        self._spoken_history.append(text)
        return text

    def on_step_llm(
        self,
        step: int,
        tool: str,
        args: dict[str, Any] | None,
        thought: str,
        narrator_model: str = "qwen3.5:2b",
    ) -> str | None:
        """Live real-robot helper: rephrase controller thought with local 2B LLM and speak via Gradium."""
        phrase = self.rephrase_thought_local(
            step=step,
            tool=tool,
            args=args,
            thought=thought,
            narrator_model=narrator_model,
        )
        if phrase:
            self.speak(phrase)
        return phrase

    def synthesize(self, text: str) -> Path:
        key = hashlib.sha1(f"{self.model_id}|{self.quant}|{self.voice}|{text}".encode("utf-8")).hexdigest()[:12]
        wav_path = self.cache_dir / f"phonon_{key}.wav"
        if not wav_path.exists():
            tts = self._ensure_loaded()
            if self.voice:
                tts.save(str(wav_path), text, voice=self.voice)
            else:
                tts.save(str(wav_path), text)
        return wav_path

    def speak(self, text: str, force_blocking: bool | None = None) -> Path:
        wav_path = self.synthesize(text)
        if not self.play_audio:
            return wav_path
        # Wait briefly for any previous utterance so phrases don't overlap
        if self._last_proc is not None and self._last_proc.poll() is None:
            try:
                self._last_proc.wait(timeout=8)
            except Exception:
                pass
        do_block = self.blocking if force_blocking is None else force_blocking
        if do_block:
            subprocess.run(["afplay", str(wav_path)], check=False)
        else:
            self._last_proc = subprocess.Popen(["afplay", str(wav_path)])
        return wav_path

    def wait(self) -> None:
        if self._last_proc is not None and self._last_proc.poll() is None:
            self._last_proc.wait()

    def announce_start(self, short_task: str | None = None) -> Path:
        self.reset_episode()
        if short_task:
            msg = f"Caution. Robot arm active. Please clear the workspace. Starting {short_task}."
        else:
            msg = "Caution. Robot arm active. Please clear the workspace."
        return self.speak(msg)

    def on_step(self, tool: str, args: dict[str, Any] | None = None) -> str | None:
        """Return and speak a concise milestone callout only on meaningful transitions."""
        args = args or {}
        phrase: str | None = None

        if tool == "look_overhead" and not self._scanned:
            self._scanned = True
            phrase = "Scanning workspace from above."
        elif tool == "project_image_point" and not self._localized_in_phase:
            self._localized_in_phase = True
            phrase = "Target coordinates locked."
        elif tool == "set_gripper":
            state = str(args.get("state", "")).lower()
            if state == "close" and not self._holding:
                self._holding = True
                self._grasp_count += 1
                self._localized_in_phase = False
                if self._grasp_count == 1:
                    phrase = "Grasping cube."
                elif self._grasp_count == 2:
                    phrase = "Grasping second cube."
                else:
                    phrase = "Grasping next cube."
            elif state == "open" and self._holding:
                self._holding = False
                self._localized_in_phase = False
                phrase = "Releasing cube in position."
        elif tool == "done" and not self._completed:
            self._completed = True
            phrase = "Task complete. Robot arm clear. Workspace is safe."

        if phrase:
            self.speak(phrase)
        return phrase

    def announce_finish(self, success: bool | None = None) -> Path:
        if self._completed:
            self.wait()
            return self.synthesize("Task complete. Robot arm clear. Workspace is safe.")
        self._completed = True
        if success is False:
            return self.speak("Episode finished. Returning to safe position. Workspace is safe.", force_blocking=True)
        return self.speak("Task complete. Robot arm clear. Workspace is safe.", force_blocking=True)


def extract_episode_narration(result_path: Path) -> list[tuple[int, str]]:
    """Extract concise milestone narration script from any saved result.json."""
    data = json.loads(result_path.read_text())
    task_name = str(data.get("task", "manipulation task")).replace("_", " ")
    narrator = GradiumRobotNarrator(play_audio=False)
    cues: list[tuple[int, str]] = [
        (0, f"Caution. Robot arm active. Please clear the workspace. Starting {task_name}.")
    ]
    for h in data.get("history") or []:
        step = int(h.get("step", 0))
        tool = str(h.get("tool", ""))
        args = h.get("args") if isinstance(h.get("args"), dict) else {}
        phrase = narrator.on_step(tool, args)
        if phrase:
            cues.append((step, phrase))
    if not narrator._completed:
        cues.append((int(data.get("steps", 0)), "Episode finished. Workspace is safe."))
    return cues


def main() -> None:
    parser = argparse.ArgumentParser(description="100% Offline Gradium Phonon 31M Robot Narrator")
    parser.add_argument("--say", type=str, default=None, help="Synthesize a custom phrase")
    parser.add_argument("--demo", action="store_true", help="Pre-synthesize standard robot safety & milestone phrases")
    parser.add_argument("--narrate-result", type=Path, default=None, help="Narrate milestones of a saved result.json")
    parser.add_argument("--play", action="store_true", help="Play synthesized WAVs via macOS afplay")
    args = parser.parse_args()

    narrator = GradiumRobotNarrator(play_audio=args.play, blocking=True)

    if args.say:
        p = narrator.speak(args.say)
        print(f"Synthesized -> {p}")
        return

    if args.narrate_result:
        cues = extract_episode_narration(args.narrate_result)
        print(f"Milestone narration for {args.narrate_result}:")
        for step, phrase in cues:
            p = narrator.speak(phrase)
            print(f"  [step {step:02d}] {phrase} -> {p.name}")
        return

    # Default / --demo: pre-cache all standard phrases
    phrases = [
        "Caution. Robot arm active. Please clear the workspace.",
        "Scanning workspace from above.",
        "Target coordinates locked.",
        "Grasping cube.",
        "Releasing cube in position.",
        "Grasping second cube.",
        "Task complete. Robot arm clear. Workspace is safe.",
    ]
    for ph in phrases:
        p = narrator.speak(ph)
        print(f"Cached: {ph!r} -> {p}")


if __name__ == "__main__":
    main()
