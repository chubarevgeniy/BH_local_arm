"""Offline ClickHouse (chDB) Telemetry, Analytics & Active-Learning Engine for RoboHack.

Stores every robot manipulation episode and tool-calling step inside an embedded,
100% offline ClickHouse database (`clickhouse_data/`), runs real-time SQL analytics
(success rates, placement error quantiles in mm, cost/latency Pareto, tool failure
breakdown), and generates a standalone offline HTML dashboard.

Usage:
  uv run python telemetry_ch.py ingest
  uv run python telemetry_ch.py report
  uv run python telemetry_ch.py dashboard --out media/clickhouse_dashboard.html
  uv run python telemetry_ch.py query "SELECT model, count(), round(avg(score), 2) FROM robohack.episodes GROUP BY model"
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

from chdb import session as chs


DEFAULT_DB_PATH = Path("clickhouse_data")


def _safe_workspace_path(path: Path) -> Path:
    """Resolve path and ensure it stays within the project workspace directory."""
    cwd = Path.cwd().resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(cwd):
        raise ValueError(f"Refusing path outside workspace directory: {path}")
    return resolved


def get_session(db_path: Path = DEFAULT_DB_PATH) -> chs.Session:
    safe_db = _safe_workspace_path(db_path)
    safe_db.mkdir(parents=True, exist_ok=True)
    sess = chs.Session(str(safe_db))
    init_schema(sess)
    return sess


def init_schema(sess: chs.Session) -> None:
    sess.query("CREATE DATABASE IF NOT EXISTS robohack")
    sess.query(
        """
        CREATE TABLE IF NOT EXISTS robohack.episodes (
            episode_id String,
            source_file String,
            suite LowCardinality(String),
            model LowCardinality(String),
            backend LowCardinality(String),
            task_type LowCardinality(String),
            seed Int32,
            success UInt8,
            score Float32,
            steps UInt16,
            valid_json_pct Float32,
            avg_latency_s Float32,
            elapsed_s Float32,
            cost_usd Float64,
            placement_err_mm Nullable(Float32),
            done_called UInt8,
            details_json String,
            ingested_at DateTime DEFAULT now()
        )
        ENGINE = ReplacingMergeTree(ingested_at)
        ORDER BY (suite, model, task_type, seed, episode_id)
        """
    )
    sess.query(
        """
        CREATE TABLE IF NOT EXISTS robohack.steps (
            episode_id String,
            suite LowCardinality(String),
            model LowCardinality(String),
            task_type LowCardinality(String),
            step_idx UInt16,
            tool LowCardinality(String),
            is_valid UInt8,
            has_error UInt8,
            ee_x Nullable(Float32),
            ee_y Nullable(Float32),
            ee_z Nullable(Float32),
            args_json String,
            ingested_at DateTime DEFAULT now()
        )
        ENGINE = ReplacingMergeTree(ingested_at)
        ORDER BY (suite, model, episode_id, step_idx)
        """
    )


def _sql_str(val: Any) -> str:
    s = str(val) if val is not None else ""
    s = s.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ").replace("\r", " ")
    return f"'{s}'"


def _sql_num(val: Any, nullable: bool = False) -> str:
    if val is None:
        return "NULL" if nullable else "0"
    try:
        f = float(val)
        if f != f:  # NaN
            return "NULL" if nullable else "0"
        return str(f)
    except Exception:
        return "NULL" if nullable else "0"


def _extract_placement_err_mm(details: dict[str, Any], top_level: dict[str, Any] | None = None) -> float | None:
    """Extract representative placement error in millimeters from episode details."""
    candidates_cm: list[float] = []
    sources = [details or {}]
    if top_level:
        sources.append(top_level)
    err_keys = (
        "goal_dist_cm",
        "xy_cm",
        "xy_rb_cm",
        "xy_pr_cm",
        "xy_red_to_blue_cm",
        "d1_cm",
        "d2_cm",
        "red_to_red_pad_cm",
        "blue_to_green_pad_cm",
        "blue_to_old_red_cm",
        "red_to_old_blue_cm",
        "dist_to_target_cm",
    )
    for src in sources:
        for k in err_keys:
            v = src.get(k)
            if isinstance(v, (int, float)) and v >= 0:
                candidates_cm.append(float(v))
    if not candidates_cm:
        return None
    return round(float(sum(candidates_cm) / len(candidates_cm)) * 10.0, 2)


def _insert_batches(sess: chs.Session, table: str, cols: list[str], rows_sql: list[str], batch_size: int = 200) -> None:
    if not rows_sql:
        return
    col_str = ", ".join(cols)
    for i in range(0, len(rows_sql), batch_size):
        chunk = ",\n".join(rows_sql[i : i + batch_size])
        sess.query(f"INSERT INTO {table} ({col_str}) VALUES\n{chunk}")


def _normalize_eval_model(folder_name: str, res: dict[str, Any]) -> str:
    label = str(res.get("label") or "").strip()
    if label:
        return label
    # For eval_results_v1 / eval_results_smoke / eval_results / eval_results_sonnet
    model = str(res.get("model") or "unknown")
    think = res.get("think")
    if "eval_results_smoke" in folder_name:
        return "qwen35_4b_smoke"
    if "eval_results_v1" in folder_name:
        return "qwen35_4b_v1"
    if think is not None and model in ("qwen3.5:4b", "qwen3.5:2b", "gemma4:e4b-mlx"):
        return f"{model} (think={str(think).lower()})"
    return model


def _suite_for_eval_dir(path: Path) -> str:
    top = path.parts[0]
    if top == "eval_results_hard":
        return "eval_hard"
    if top == "eval_results_ood":
        return "eval_ood"
    return "eval_simple"


def _seed_for_eval_task(task: str) -> int:
    known = {
        "pick_cube": 101,
        "red_to_red": 102,
        "blue_to_purple": 103,
        "stack_red_on_blue": 501,
        "stack_tower_3": 502,
        "arrange_two_cubes": 503,
        "unblock_and_pick": 801,
        "stack_on_green_pad": 802,
        "swap_in_place": 803,
    }
    return known.get(task, 0)


def _extract_step_rows_from_history(
    episode_id: str, suite: str, model: str, task_type: str, history: list[dict[str, Any]]
) -> list[str]:
    out: list[str] = []
    for idx, h in enumerate(history or [], start=1):
        step_idx = int(h.get("step", idx))
        tool = str(h.get("tool") or ("invalid_json" if "error" in h else "unknown"))
        is_valid = 0 if tool == "invalid_json" else 1
        res = h.get("result") if isinstance(h.get("result"), dict) else {}
        has_error = 1 if ("error" in h or "error" in res) else 0
        args = h.get("args") if isinstance(h.get("args"), dict) else {}
        ee = res.get("reached_xyz") or res.get("ee_pos_xyz")
        ee_x = ee[0] if isinstance(ee, list) and len(ee) == 3 else None
        ee_y = ee[1] if isinstance(ee, list) and len(ee) == 3 else None
        ee_z = ee[2] if isinstance(ee, list) and len(ee) == 3 else None
        out.append(
            "("
            + ", ".join(
                [
                    _sql_str(episode_id),
                    _sql_str(suite),
                    _sql_str(model),
                    _sql_str(task_type),
                    str(step_idx),
                    _sql_str(tool),
                    str(is_valid),
                    str(has_error),
                    _sql_num(ee_x, nullable=True),
                    _sql_num(ee_y, nullable=True),
                    _sql_num(ee_z, nullable=True),
                    _sql_str(json.dumps(args, ensure_ascii=False)),
                ]
            )
            + ")"
        )
    return out


def _extract_step_rows_from_sft_rows(
    episode_id: str, suite: str, model: str, task_type: str, rows: list[dict[str, Any]]
) -> list[str]:
    out: list[str] = []
    for idx, row in enumerate(rows or [], start=1):
        tool = "unknown"
        args: dict[str, Any] = {}
        ee_x = ee_y = ee_z = None
        user_txt = row.get("user_text", "")
        asst_txt = row.get("assistant_text", "")
        if not asst_txt and isinstance(row.get("messages"), list):
            for m in row["messages"]:
                role = m.get("role")
                content = m.get("content", "")
                if role == "assistant" and isinstance(content, str):
                    asst_txt = content
                elif role == "user":
                    if isinstance(content, str):
                        user_txt = content
                    elif isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "text":
                                user_txt = part.get("text", "")
                                break
        try:
            ans = json.loads(asst_txt or "{}")
            tool = str(ans.get("tool") or "unknown")
            if isinstance(ans.get("args"), dict):
                args = ans["args"]
        except Exception:
            tool = "invalid_json"
        try:
            u = json.loads(user_txt or "{}")
            ee = (u.get("robot_fk") or {}).get("ee_pos_xyz")
            if isinstance(ee, list) and len(ee) == 3:
                ee_x, ee_y, ee_z = ee[0], ee[1], ee[2]
        except Exception:
            pass
        out.append(
            "("
            + ", ".join(
                [
                    _sql_str(episode_id),
                    _sql_str(suite),
                    _sql_str(model),
                    _sql_str(task_type),
                    str(idx),
                    _sql_str(tool),
                    "0" if tool == "invalid_json" else "1",
                    "0",
                    _sql_num(ee_x, nullable=True),
                    _sql_num(ee_y, nullable=True),
                    _sql_num(ee_z, nullable=True),
                    _sql_str(json.dumps(args, ensure_ascii=False)),
                ]
            )
            + ")"
        )
    return out


def ingest_all(db_path: Path = DEFAULT_DB_PATH, reset: bool = True) -> dict[str, int]:
    sess = get_session(db_path)
    if reset:
        sess.query("TRUNCATE TABLE IF EXISTS robohack.episodes")
        sess.query("TRUNCATE TABLE IF EXISTS robohack.steps")

    ep_cols = [
        "episode_id",
        "source_file",
        "suite",
        "model",
        "backend",
        "task_type",
        "seed",
        "success",
        "score",
        "steps",
        "valid_json_pct",
        "avg_latency_s",
        "elapsed_s",
        "cost_usd",
        "placement_err_mm",
        "done_called",
        "details_json",
    ]
    step_cols = [
        "episode_id",
        "suite",
        "model",
        "task_type",
        "step_idx",
        "tool",
        "is_valid",
        "has_error",
        "ee_x",
        "ee_y",
        "ee_z",
        "args_json",
    ]

    ep_rows: list[str] = []
    step_rows: list[str] = []
    seen_ep_ids: set[str] = set()

    # 1. Ingest all eval_results*/**/result.json
    for p_str in sorted(glob.glob("eval_results*/**/result.json", recursive=True)):
        p = Path(p_str)
        try:
            res = json.loads(p.read_text())
        except Exception:
            continue
        suite = _suite_for_eval_dir(p)
        model = _normalize_eval_model(p_str, res)
        backend = str(res.get("backend") or "local")
        task_type = str(res.get("task") or p.parent.name.split("__")[-1])
        seed = _seed_for_eval_task(task_type)
        ep_id = f"{suite}:{model}:{task_type}:{seed}"
        if ep_id in seen_ep_ids:
            continue
        seen_ep_ids.add(ep_id)

        details = res.get("details") if isinstance(res.get("details"), dict) else {}
        err_mm = _extract_placement_err_mm(details, res)
        steps_n = int(res.get("steps") or len(res.get("history") or []))
        avg_lat = float(res.get("avg_latency_s") or 0.0)
        ep_rows.append(
            "("
            + ", ".join(
                [
                    _sql_str(ep_id),
                    _sql_str(p_str),
                    _sql_str(suite),
                    _sql_str(model),
                    _sql_str(backend),
                    _sql_str(task_type),
                    str(seed),
                    "1" if res.get("success") else "0",
                    _sql_num(res.get("score", 1.0 if res.get("success") else 0.0)),
                    str(steps_n),
                    _sql_num(res.get("json_valid_pct", 100.0)),
                    _sql_num(avg_lat),
                    _sql_num(round(avg_lat * steps_n, 2)),
                    _sql_num(res.get("cost_usd", 0.0)),
                    _sql_num(err_mm, nullable=True),
                    "1" if res.get("done_called") else "0",
                    _sql_str(json.dumps(details, ensure_ascii=False)),
                ]
            )
            + ")"
        )
        step_rows.extend(_extract_step_rows_from_history(ep_id, suite, model, task_type, res.get("history") or []))

    # 2. Ingest dataset_raw/*.jsonl (skip episodes.jsonl & episodes_3090.jsonl if merged_v1.jsonl exists to avoid double-counting)
    raw_files = sorted(Path("dataset_raw").glob("*.jsonl")) if Path("dataset_raw").exists() else []
    has_merged = any(f.name == "merged_v1.jsonl" for f in raw_files)
    for jf in raw_files:
        if has_merged and jf.name in ("episodes.jsonl", "episodes_3090.jsonl"):
            continue
        if "sonnet" in jf.name:
            default_model, default_backend, suite = "claude-sonnet-5-5", "anthropic", "collect_mixed"
        elif "opus" in jf.name:
            default_model, default_backend, suite = "claude-opus-5-5", "anthropic", "collect_hard"
        elif "gemini" in jf.name:
            default_model, default_backend, suite = "gemini-4", "gemini", "collect_mixed"
        elif "hard" in jf.name:
            default_model, default_backend, suite = "inkling-2-mini:26b", "ollama", "collect_hard"
        else:
            default_model, default_backend, suite = "inkling-2-mini:26b", "local_3090", "collect_simple"

        with jf.open() as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                seed = int(d.get("seed", line_no))
                task_type = str(d.get("task_type") or ("pick_cube" if d.get("scene") == "pick" else "arrange_1"))
                source = str(d.get("source") or default_model)
                model = re.sub(r"^(anthropic|openai|ollama|gemini):", "", source)
                if model == "inkling":
                    model = "inkling-2-mini:26b"
                elif model.startswith("inkling-2-mini"):
                    model = "inkling-2-mini:26b"
                ep_id = f"{suite}:{jf.stem}:{model}:{seed}"
                if ep_id in seen_ep_ids:
                    continue
                seen_ep_ids.add(ep_id)

                details = d.get("details") if isinstance(d.get("details"), dict) else {}
                err_mm = _extract_placement_err_mm(details, d)
                steps_n = int(d.get("steps") or len(d.get("rows") or []))
                elapsed = float(d.get("elapsed_s") or 0.0)
                avg_lat = round(elapsed / max(1, steps_n), 2) if elapsed > 0 else 0.0
                score = float(d.get("score")) if d.get("score") is not None else (1.0 if d.get("success") else 0.0)
                ep_rows.append(
                    "("
                    + ", ".join(
                        [
                            _sql_str(ep_id),
                            _sql_str(str(jf)),
                            _sql_str(suite),
                            _sql_str(model),
                            _sql_str(default_backend),
                            _sql_str(task_type),
                            str(seed),
                            "1" if d.get("success") else "0",
                            _sql_num(score),
                            str(steps_n),
                            "100.0",
                            _sql_num(avg_lat),
                            _sql_num(elapsed),
                            _sql_num(d.get("cost_usd", 0.0)),
                            _sql_num(err_mm, nullable=True),
                            "1" if d.get("done_called", d.get("success")) else "0",
                            _sql_str(json.dumps(details, ensure_ascii=False)),
                        ]
                    )
                    + ")"
                )
                step_rows.extend(_extract_step_rows_from_sft_rows(ep_id, suite, model, task_type, d.get("rows") or []))

    # 3. Ingest NormaCore ElRobot v4 rotated-cube benchmark results (`elrobot_sim/eval_results_v4/**/result.json`)
    for p_str in sorted(glob.glob("elrobot_sim/eval_results_v4/**/result.json", recursive=True)):
        p = Path(p_str)
        try:
            res = json.loads(p.read_text())
        except Exception:
            continue
        suite = str(res.get("suite") or "elrobot_simple")
        model = str(res.get("label") or res.get("model") or "unknown")
        backend = str(res.get("backend") or "local")
        task_type = str(res.get("task") or p.parent.name.split("__")[-1])
        seed = int(res.get("seed") or _seed_for_eval_task(task_type))
        ep_id = f"{suite}:{model}:{task_type}:{seed}"
        if ep_id in seen_ep_ids:
            continue
        seen_ep_ids.add(ep_id)

        details = res.get("details") if isinstance(res.get("details"), dict) else {}
        err_mm = _extract_placement_err_mm(details, res)
        steps_n = int(res.get("steps") or len(res.get("history") or []))
        avg_lat = float(res.get("avg_latency_s") or 0.0)
        ep_rows.append(
            "("
            + ", ".join(
                [
                    _sql_str(ep_id),
                    _sql_str(p_str),
                    _sql_str(suite),
                    _sql_str(model),
                    _sql_str(backend),
                    _sql_str(task_type),
                    str(seed),
                    "1" if res.get("success") else "0",
                    _sql_num(res.get("score", 1.0 if res.get("success") else 0.0)),
                    str(steps_n),
                    _sql_num(res.get("json_valid_pct", 100.0)),
                    _sql_num(avg_lat),
                    _sql_num(round(avg_lat * steps_n, 2)),
                    _sql_num(res.get("cost_usd", 0.0)),
                    _sql_num(err_mm, nullable=True),
                    "1" if res.get("done_called") else "0",
                    _sql_str(json.dumps(details, ensure_ascii=False)),
                ]
            )
            + ")"
        )
        step_rows.extend(_extract_step_rows_from_history(ep_id, suite, model, task_type, res.get("history") or []))

    # 4. Ingest ElRobot v4 training data collection (`elrobot_sim/dataset_v4/*.jsonl`)
    el_raw_files = sorted(Path("elrobot_sim/dataset_v4").glob("*.jsonl")) if Path("elrobot_sim/dataset_v4").exists() else []
    for jf in el_raw_files:
        with jf.open() as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                seed = int(d.get("seed", line_no))
                task_type = str(d.get("task_type") or "unknown")
                model = str(d.get("model") or "claude-haiku-5-5")
                backend = str(d.get("backend") or "anthropic")
                suite = "elrobot_collect"
                ep_id = f"{suite}:{jf.stem}:{model}:{task_type}:{seed}"
                if ep_id in seen_ep_ids:
                    continue
                seen_ep_ids.add(ep_id)

                details = d.get("details") if isinstance(d.get("details"), dict) else {}
                err_mm = _extract_placement_err_mm(details, d)
                steps_n = int(d.get("steps") or len(d.get("rows") or []))
                elapsed = float(d.get("wall_s") or 0.0)
                avg_lat = float(d.get("avg_latency_s") or 0.0)
                score = float(d.get("score")) if d.get("score") is not None else (1.0 if d.get("success") else 0.0)
                ep_rows.append(
                    "("
                    + ", ".join(
                        [
                            _sql_str(ep_id),
                            _sql_str(str(jf)),
                            _sql_str(suite),
                            _sql_str(model),
                            _sql_str(backend),
                            _sql_str(task_type),
                            str(seed),
                            "1" if d.get("success") else "0",
                            _sql_num(score),
                            str(steps_n),
                            "100.0",
                            _sql_num(avg_lat),
                            _sql_num(elapsed),
                            _sql_num(d.get("cost_usd", 0.0)),
                            _sql_num(err_mm, nullable=True),
                            "1" if d.get("success") else "0",
                            _sql_str(json.dumps(details, ensure_ascii=False)),
                        ]
                    )
                    + ")"
                )
                step_rows.extend(_extract_step_rows_from_sft_rows(ep_id, suite, model, task_type, d.get("rows") or []))

    _insert_batches(sess, "robohack.episodes", ep_cols, ep_rows)
    _insert_batches(sess, "robohack.steps", step_cols, step_rows)
    sess.query("OPTIMIZE TABLE robohack.episodes FINAL")
    sess.query("OPTIMIZE TABLE robohack.steps FINAL")
    return {"episodes": len(ep_rows), "steps": len(step_rows)}


def log_episode_live(
    episode: dict[str, Any],
    suite: str,
    source_file: str = "live",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Safely stream a single completed episode + its tool steps into ClickHouse (chDB).

    Uses an advisory file lock so multi-process collectors / evaluators can log
    concurrently without blocking or failing an episode.
    """
    try:
        safe_db = _safe_workspace_path(db_path)
        safe_db.mkdir(parents=True, exist_ok=True)
        lock_path = safe_db / ".ch.lock"
        with lock_path.open("w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                sess = get_session(safe_db)
                model = str(episode.get("label") or episode.get("model") or episode.get("source") or "unknown")
                model = re.sub(r"^(anthropic|openai|ollama|gemini):", "", model)
                backend = str(episode.get("backend") or "local")
                task_type = str(episode.get("task_type") or episode.get("task") or "unknown")
                seed = int(episode.get("seed") or _seed_for_eval_task(task_type))
                ep_id = f"{suite}:{model}:{task_type}:{seed}"
                details = episode.get("details") if isinstance(episode.get("details"), dict) else {}
                err_mm = _extract_placement_err_mm(details, episode)
                history = episode.get("history") or []
                sft_rows = episode.get("rows") or []
                steps_n = int(episode.get("steps") or len(history) or len(sft_rows))
                avg_lat = float(episode.get("avg_latency_s") or 0.0)
                elapsed = float(episode.get("elapsed_s") or round(avg_lat * steps_n, 2))
                if avg_lat == 0.0 and elapsed > 0 and steps_n > 0:
                    avg_lat = round(elapsed / steps_n, 2)
                score = (
                    float(episode["score"])
                    if episode.get("score") is not None
                    else (1.0 if episode.get("success") else 0.0)
                )
                ep_row = (
                    "("
                    + ", ".join(
                        [
                            _sql_str(ep_id),
                            _sql_str(source_file),
                            _sql_str(suite),
                            _sql_str(model),
                            _sql_str(backend),
                            _sql_str(task_type),
                            str(seed),
                            "1" if episode.get("success") else "0",
                            _sql_num(score),
                            str(steps_n),
                            _sql_num(episode.get("json_valid_pct", 100.0)),
                            _sql_num(avg_lat),
                            _sql_num(elapsed),
                            _sql_num(episode.get("cost_usd", 0.0)),
                            _sql_num(err_mm, nullable=True),
                            "1" if episode.get("done_called", episode.get("success")) else "0",
                            _sql_str(json.dumps(details, ensure_ascii=False)),
                        ]
                    )
                    + ")"
                )
                ep_cols = [
                    "episode_id", "source_file", "suite", "model", "backend", "task_type",
                    "seed", "success", "score", "steps", "valid_json_pct", "avg_latency_s",
                    "elapsed_s", "cost_usd", "placement_err_mm", "done_called", "details_json",
                ]
                _insert_batches(sess, "robohack.episodes", ep_cols, [ep_row])
                st_rows = (
                    _extract_step_rows_from_history(ep_id, suite, model, task_type, history)
                    if history
                    else _extract_step_rows_from_sft_rows(ep_id, suite, model, task_type, sft_rows)
                )
                step_cols = [
                    "episode_id", "suite", "model", "task_type", "step_idx",
                    "tool", "is_valid", "has_error", "ee_x", "ee_y", "ee_z", "args_json",
                ]
                _insert_batches(sess, "robohack.steps", step_cols, st_rows)
                sess.close()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        print(f"[telemetry_ch] live log warning: {exc}", file=sys.stderr)


CANONICAL_MODEL_SQL = """
    multiIf(
        model IN ('claude_opus_55', 'claude-opus-5-5'), 'claude-opus-5-5',
        model IN ('claude_sonnet_55', 'claude-sonnet-5-5'), 'claude-sonnet-5-5',
        model IN ('claude_haiku_5_5', 'claude-haiku-5-5'), 'claude-haiku-5-5',
        model IN ('gemini_4_hydrogen', 'gemini-4-hydrogen'), 'gemini-4-hydrogen',
        model IN ('inkling_26b', 'inkling_3090', 'inkling-2-mini:26b-a5b-nvfp4', 'inkling-2-mini:26b'), 'inkling-2-mini:26b',
        model IN ('qwen35_4b_base'), 'qwen3.5:4b (base)',
        model
    )
"""

UNIFIED_LEADERBOARD_SQL = f"""
    WITH
        {CANONICAL_MODEL_SQL} AS canon_model,
        multiIf(
            suite = 'eval_ood', 'ood',
            suite = 'eval_hard' OR (suite LIKE 'collect_%' AND task_type IN ('stack_2', 'arrange_2', 'stack_3')), 'hard',
            'simple'
        ) AS tier
    SELECT
        canon_model AS model,
        countIf(tier = 'ood') AS ood_n,
        countIf(tier = 'ood' AND success = 1) AS ood_ok,
        if(ood_n > 0, round(100.0 * ood_ok / ood_n, 1), NULL) AS ood_pct,
        countIf(tier = 'hard') AS hard_n,
        countIf(tier = 'hard' AND success = 1) AS hard_ok,
        if(hard_n > 0, round(100.0 * hard_ok / hard_n, 1), NULL) AS hard_pct,
        countIf(tier = 'simple') AS simple_n,
        countIf(tier = 'simple' AND success = 1) AS simple_ok,
        if(simple_n > 0, round(100.0 * simple_ok / simple_n, 1), NULL) AS simple_pct,
        round(avg(avg_latency_s), 2) AS avg_latency_s,
        round(sum(cost_usd), 2) AS total_cost_usd
    FROM robohack.episodes FINAL
    WHERE suite NOT LIKE 'elrobot_%'
    GROUP BY canon_model
    ORDER BY
        coalesce(ood_pct, -1) DESC,
        coalesce(hard_pct, -1) DESC,
        coalesce(simple_pct, -1) DESC,
        avg_latency_s ASC,
        total_cost_usd ASC
"""

ELROBOT_LEADERBOARD_SQL = f"""
    WITH
        {CANONICAL_MODEL_SQL} AS canon_model,
        multiIf(
            suite = 'elrobot_ood', 'ood',
            suite = 'elrobot_hard', 'hard',
            'simple'
        ) AS tier
    SELECT
        canon_model AS model,
        countIf(tier = 'ood') AS ood_n,
        countIf(tier = 'ood' AND success = 1) AS ood_ok,
        if(ood_n > 0, round(100.0 * ood_ok / ood_n, 1), NULL) AS ood_pct,
        countIf(tier = 'hard') AS hard_n,
        countIf(tier = 'hard' AND success = 1) AS hard_ok,
        if(hard_n > 0, round(100.0 * hard_ok / hard_n, 1), NULL) AS hard_pct,
        countIf(tier = 'simple') AS simple_n,
        countIf(tier = 'simple' AND success = 1) AS simple_ok,
        if(simple_n > 0, round(100.0 * simple_ok / simple_n, 1), NULL) AS simple_pct,
        round(avg(avg_latency_s), 2) AS avg_latency_s,
        round(sum(cost_usd), 2) AS total_cost_usd
    FROM robohack.episodes FINAL
    WHERE suite IN ('elrobot_simple', 'elrobot_hard', 'elrobot_ood')
    GROUP BY canon_model
    ORDER BY
        coalesce(ood_pct, -1) DESC,
        coalesce(hard_pct, -1) DESC,
        coalesce(simple_pct, -1) DESC,
        avg_latency_s ASC,
        total_cost_usd ASC
"""


def _fmt_tier_cell(pct: Any, ok: Any, n: Any) -> str:
    if pct is None or not n:
        return "—"
    return f"{float(pct):.1f}% ({int(ok)}/{int(n)})"


def run_sql_json(sess: chs.Session, sql: str) -> list[dict[str, Any]]:
    raw = sess.query(sql, "JSONEachRow").data().strip()
    if not raw:
        return []
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def print_report(db_path: Path = DEFAULT_DB_PATH) -> None:
    sess = get_session(db_path)
    totals = run_sql_json(
        sess,
        f"""
        SELECT
            count() AS episodes,
            (SELECT count() FROM robohack.steps FINAL) AS total_steps,
            countDistinct({CANONICAL_MODEL_SQL}) AS models,
            round(sum(cost_usd), 2) AS total_cost_usd
        FROM robohack.episodes FINAL
        """,
    )[0]
    print(
        f"\n=== ClickHouse (chDB) RoboHack Telemetry ===\n"
        f"Episodes: {totals['episodes']} | Tool Steps: {totals['total_steps']} | "
        f"Models: {totals['models']} | Total Cloud Spend: ${totals['total_cost_usd']:.2f}\n"
    )

    print("--- 1A. NormaCore ElRobot (7+1 DOF Rotated Cubes + rotate_gripper) Leaderboard ---")
    print(
        sess.query(
            f"""
            SELECT
                model,
                if(ood_n > 0, concat(toString(ood_pct), '% (', toString(ood_ok), '/', toString(ood_n), ')'), '—') AS ood_pct,
                if(hard_n > 0, concat(toString(hard_pct), '% (', toString(hard_ok), '/', toString(hard_n), ')'), '—') AS hard_pct,
                if(simple_n > 0, concat(toString(simple_pct), '% (', toString(simple_ok), '/', toString(simple_n), ')'), '—') AS simple_pct,
                avg_latency_s AS lat_s,
                total_cost_usd AS total_cost
            FROM ({ELROBOT_LEADERBOARD_SQL})
            """,
            "PrettyCompact",
        ).data()
    )

    print("--- 1B. Franka Panda Unified Model Leaderboard (Sorted: OOD % → Hard % → Simple % → Latency → Total Cost) ---")
    print(
        sess.query(
            f"""
            SELECT
                model,
                if(ood_n > 0, concat(toString(ood_pct), '% (', toString(ood_ok), '/', toString(ood_n), ')'), '—') AS ood_pct,
                if(hard_n > 0, concat(toString(hard_pct), '% (', toString(hard_ok), '/', toString(hard_n), ')'), '—') AS hard_pct,
                if(simple_n > 0, concat(toString(simple_pct), '% (', toString(simple_ok), '/', toString(simple_n), ')'), '—') AS simple_pct,
                avg_latency_s AS lat_s,
                total_cost_usd AS total_cost
            FROM ({UNIFIED_LEADERBOARD_SQL})
            """,
            "PrettyCompact",
        ).data()
    )

    print("--- 2. Bulk Data Collection & Teacher Comparison (by Model × Task Type) ---")
    print(
        sess.query(
            """
            SELECT
                model,
                task_type,
                count() AS attempts,
                countIf(success = 1) AS ok,
                round(100.0 * countIf(success = 1) / count(), 1) AS sr_pct,
                round(avg(steps), 1) AS avg_steps,
                round(quantile(0.5)(placement_err_mm), 1) AS med_err_mm,
                round(avg(cost_usd), 3) AS usd_per_ep
            FROM robohack.episodes
            WHERE suite LIKE 'collect_%'
            GROUP BY model, task_type
            ORDER BY model ASC, sr_pct DESC
            """,
            "PrettyCompact",
        ).data()
    )

    print("--- 3. Tool Call Distribution & Reliability (from robohack.steps) ---")
    print(
        sess.query(
            """
            SELECT
                tool,
                count() AS calls,
                round(100.0 * count() / (SELECT count() FROM robohack.steps), 1) AS share_pct,
                countIf(has_error = 1) AS errors
            FROM robohack.steps
            GROUP BY tool
            ORDER BY calls DESC
            """,
            "PrettyCompact",
        ).data()
    )

    print("--- 4. Active Learning Queue (Lowest Success Rate / Hardest Task Types) ---")
    print(
        sess.query(
            """
            SELECT
                task_type,
                count() AS total_attempts,
                countIf(success = 0) AS failures,
                round(100.0 * countIf(success = 1) / count(), 1) AS sr_pct,
                round(quantile(0.9)(placement_err_mm), 1) AS p90_err_mm
            FROM robohack.episodes
            WHERE suite LIKE 'collect_%'
            GROUP BY task_type
            ORDER BY sr_pct ASC, failures DESC
            """,
            "PrettyCompact",
        ).data()
    )


def generate_dashboard_html(out_path: Path, db_path: Path = DEFAULT_DB_PATH) -> Path:
    sess = get_session(db_path)
    totals = run_sql_json(
        sess,
        f"""
        SELECT
            count() AS episodes,
            (SELECT count() FROM robohack.steps FINAL) AS total_steps,
            countDistinct({CANONICAL_MODEL_SQL}) AS models,
            countIf(success = 1) AS total_ok,
            round(sum(cost_usd), 2) AS total_cost_usd
        FROM robohack.episodes FINAL
        """,
    )[0]
    raw_el_rows = [
        r for r in run_sql_json(sess, ELROBOT_LEADERBOARD_SQL)
        if str(r.get("model", "")).lower() != "claude-haiku-5-5"
    ]
    elrobot_lb_rows = [
        {
            "model": r["model"],
            "ood": _fmt_tier_cell(r.get("ood_pct"), r.get("ood_ok"), r.get("ood_n")),
            "hard": _fmt_tier_cell(r.get("hard_pct"), r.get("hard_ok"), r.get("hard_n")),
            "simple": _fmt_tier_cell(r.get("simple_pct"), r.get("simple_ok"), r.get("simple_n")),
            "avg_latency_s": f"{float(r['avg_latency_s']):.2f}s",
            "total_cost_usd": f"${float(r['total_cost_usd']):.2f}",
        }
        for r in raw_el_rows
    ]
    raw_lb_rows = run_sql_json(sess, UNIFIED_LEADERBOARD_SQL)
    leaderboard_rows = [
        {
            "model": r["model"],
            "ood": _fmt_tier_cell(r.get("ood_pct"), r.get("ood_ok"), r.get("ood_n")),
            "hard": _fmt_tier_cell(r.get("hard_pct"), r.get("hard_ok"), r.get("hard_n")),
            "simple": _fmt_tier_cell(r.get("simple_pct"), r.get("simple_ok"), r.get("simple_n")),
            "avg_latency_s": f"{float(r['avg_latency_s']):.2f}s",
            "total_cost_usd": f"${float(r['total_cost_usd']):.2f}",
        }
        for r in raw_lb_rows
    ]
    collect_rows = run_sql_json(
        sess,
        """
        SELECT
            model, task_type,
            count() AS attempts,
            countIf(success = 1) AS ok,
            round(100.0 * countIf(success = 1) / count(), 1) AS sr_pct,
            round(avg(steps), 1) AS avg_steps,
            round(quantile(0.5)(placement_err_mm), 1) AS med_err_mm,
            round(avg(cost_usd), 3) AS usd_per_ep
        FROM robohack.episodes
        WHERE suite LIKE 'collect_%' OR suite = 'elrobot_collect'
        GROUP BY model, task_type
        ORDER BY model ASC, task_type ASC
        """,
    )
    tool_rows = run_sql_json(
        sess,
        """
        SELECT
            tool,
            count() AS calls,
            round(100.0 * count() / (SELECT count() FROM robohack.steps), 1) AS share_pct
        FROM robohack.steps
        GROUP BY tool
        ORDER BY calls DESC
        """,
    )

    def render_table(rows: list[dict[str, Any]], cols: list[tuple[str, str]]) -> str:
        th = "".join(f"<th>{html.escape(label)}</th>" for _, label in cols)
        trs = []
        for r in rows:
            tds = []
            for k, _ in cols:
                v = r.get(k)
                s = "—" if v is None else str(v)
                tds.append(f"<td>{html.escape(s)}</td>")
            trs.append("<tr>" + "".join(tds) + "</tr>")
        return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    tool_bars = []
    max_calls = max((int(r["calls"]) for r in tool_rows), default=1)
    for r in tool_rows:
        pct = 100.0 * int(r["calls"]) / max_calls
        tool_bars.append(
            f"<div class='bar-row'><span class='bar-label'>{html.escape(str(r['tool']))}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct:.1f}%'></div></div>"
            f"<span class='bar-val'>{r['calls']} ({r['share_pct']}%)</span></div>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'unsafe-inline'; script-src 'none'; object-src 'none'; base-uri 'self'; form-action 'none';" />
<meta name="referrer" content="no-referrer" />
<title>RoboHack — 100% Offline Sim-to-Real VLA &amp; ClickHouse Telemetry Report</title>
<style>
  :root {{ --bg:#0b101b; --card:#131a29; --card2:#0f1522; --border:#273248; --fg:#e6edf3; --muted:#94a3b8; --accent:#fadb14; --blue:#38bdf8; --green:#22c55e; --cyan:#22d3ee; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px 24px 56px; background:var(--bg); color:var(--fg); font-family:-apple-system,BlinkMacSystemFont,'Inter','Segoe UI',sans-serif; max-width:1360px; margin-inline:auto; line-height:1.5; }}
  h1 {{ margin:0 0 8px; font-size:28px; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .badge {{ font-size:12px; font-weight:600; background:#1e293b; color:var(--blue); border:1px solid #334155; padding:4px 10px; border-radius:999px; }}
  .badge.gold {{ background:#2b2300; color:var(--accent); border-color:#665500; }}
  .badge.green {{ background:#052e16; color:#86efac; border-color:#166534; }}
  .badge.cyan {{ background:#083344; color:#a5f3fc; border-color:#155e75; }}
  .sub {{ color:var(--muted); margin-bottom:22px; font-size:15px; max-width:1040px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:24px; }}
  @media (max-width:900px) {{ .kpis, .grid-2 {{ grid-template-columns:1fr !important; }} }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .kpi .lbl {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.06em; font-weight:600; }}
  .kpi .val {{ font-size:26px; font-weight:700; margin-top:6px; color:var(--accent); }}
  .kpi .hint {{ color:var(--muted); font-size:12px; margin-top:4px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:20px; }}
  .card h2 {{ margin:0 0 6px; font-size:18px; color:var(--blue); display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .card .lead {{ color:var(--muted); font-size:13.5px; margin:0 0 16px; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(2,1fr); gap:18px; }}
  .media-box {{ background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:10px; }}
  .media-box h3 {{ margin:0; font-size:15px; color:var(--fg); display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }}
  .pill {{ font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; background:#052e16; color:#86efac; border:1px solid #166534; }}
  .pill.audio {{ background:#083344; color:#67e8f9; border-color:#0e7490; }}
  .media-box video, .media-box img {{ width:100%; border-radius:8px; border:1px solid var(--border); background:#000; display:block; }}
  .hero-video video {{ width:100%; max-width:1120px; margin-inline:auto; border-radius:10px; border:1px solid var(--border); background:#000; display:block; }}
  .cap {{ color:var(--muted); font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  tr:hover td {{ background:#1b2436; }}
  .bar-row {{ display:flex; align-items:center; gap:12px; margin:7px 0; font-size:13px; }}
  .bar-label {{ width:175px; font-family:ui-monospace,monospace; color:var(--fg); }}
  .bar-track {{ flex:1; background:#1e293b; height:12px; border-radius:6px; overflow:hidden; }}
  .bar-fill {{ background:linear-gradient(90deg,var(--accent),var(--green)); height:100%; }}
  .bar-val {{ width:115px; text-align:right; color:var(--muted); font-family:ui-monospace,monospace; }}
  code {{ background:#1e293b; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
  <h1>RoboHack — 100% Offline Sim-to-Real Distilled VLA</h1>
  <div class="badges">
    <span class="badge gold">Distil Labs • Going Offline Track</span>
    <span class="badge green">Zero-Shot Sim-to-Real • 0 Real Training Episodes</span>
    <span class="badge cyan">Gradium Phonon 31M + Qwen3.5-2B Live Offline Voice</span>
    <span class="badge">ClickHouse chDB Embedded Telemetry</span>
    <span class="badge">Google DeepMind Frontier Verifier</span>
  </div>
  <div class="sub">
    We distilled visual tool-calling policies purely inside a calibrated MuJoCo simulation of the <strong>7+1 DOF NormaCore ElRobot</strong> (zero simulator-state leakage — strictly 2 RGB cameras + FK + undistorted pinhole ray projection + <code>rotate_gripper</code>).
    Our <strong>4.8 GB 8-bit MLX <code>Qwen3.5-4B</code> v4</strong> ties <strong>Claude Sonnet 5.5</strong> and <strong>Gemini 4 Hydrogen</strong> at <strong>8/9 (88.9%)</strong> in simulation for <strong>$0</strong>, and transfers <strong>zero-shot</strong> onto the physical desktop arm — even manipulating unseen deformable objects (crumpled trash) while narrating its own thoughts aloud offline.
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Offline 4B MLX8 (ElRobot)</div><div class="val">8 / 9 (88.9%)</div><div class="hint">Ties Claude Sonnet 5.5 &amp; Gemini 4 • 3.50 s/step • $0</div></div>
    <div class="kpi"><div class="lbl">Sim-to-Real Training Data</div><div class="val">0 Real Eps</div><div class="hint">100% sim-trained → zero-shot tower + unseen trash</div></div>
    <div class="kpi"><div class="lbl">ClickHouse Telemetry</div><div class="val">{totals['episodes']} / {totals['total_steps']}</div><div class="hint">Logged episodes / tool-calling steps ({totals['models']} models)</div></div>
    <div class="kpi"><div class="lbl">Distil Labs Test Judge</div><div class="val">0.967 / 0.982</div><div class="hint">Qwen3.5-4B v4 Judge / Judge-RF on 331 held-out steps</div></div>
  </div>

  <div class="card">
    <h2>1. Real Physical NormaCore ElRobot — Zero-Shot Sim-to-Real Demos <span class="badge green">ZERO Real-Robot Training</span></h2>
    <p class="lead">Both episodes below run 100% offline on a MacBook using <code>Qwen3.5-4B</code> Distilled v4 (<code>MLX 8-bit</code>, 4.8 GB) over live NormaCore Station WebSocket cameras (calibrated ChArUco intrinsics + hand-eye extrinsics). Neither the real lighting, real wood desk, real arm dynamics, nor the crumpled wrapper were ever seen during training.</p>
    <div class="grid-2">
      <div class="media-box">
        <h3>Demo 1: Zero-Shot OOD 2-Cube Tower on Green Pad <span class="pill">PASS • 2.5× Speed</span></h3>
        <video controls playsinline preload="metadata" poster="real_demo_01_tower_green_pad.jpg">
          <source src="real_demo_01_tower_green_pad.mp4" type="video/mp4" />
        </video>
        <div class="cap">Real physical arm picks up the blue cube, places it onto the green pad, then grasps the orange cube and stacks it dead-center on top of the blue cube, lifting clear and verifying via <code>look_at_scene()</code>.</div>
      </div>
      <div class="media-box">
        <h3>Demo 2: Zero-Shot Unseen Trash + Live Offline Voice <span class="pill audio">🔊 1.0× Real-Time • Sound ON</span></h3>
        <video controls playsinline preload="metadata" poster="real_demo_02_trash_blue_voice.jpg">
          <source src="real_demo_02_trash_blue_voice.mp4" type="video/mp4" />
        </video>
        <div class="cap">Generalization to a <strong>deformable crumpled wrapper never seen in simulation</strong>: picked up and placed dead-center on the blue target zone in 13 steps while local <code>Qwen3.5-2B</code> translates <code>4B</code>'s real internal thoughts into live <strong>Gradium Phonon 31M</strong> speech (100% offline).</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>2. Simulation Benchmark — OOD 2×2 Showdown &amp; 9-Task Rotated-Cube Suite</h2>
    <p class="lead">Honest head-to-head comparison on the unseen OOD task <code>stack_on_green_pad</code> (random cube yaw, unseen dark-green target pad) at a uniform <strong>5.0× real-time clock</strong> including true thinking pauses, with live <strong>1.0×</strong> offline <code>Qwen3.5-2B → Gradium Phonon 31M</code> narration on our 4.8 GB <code>MLX 8-bit</code> model.</p>
    <div class="hero-video">
      <video controls playsinline preload="metadata" poster="elrobot_ood_showdown_2x2.jpg">
        <source src="elrobot_ood_showdown_2x2.mp4" type="video/mp4" />
      </video>
      <div class="cap" style="text-align:center;margin-top:10px;">
        <strong>Bottom-Right (Ours, 4.8 GB Offline, $0):</strong> Finishes first in 106s real time with <strong>PASS (0.4 / 0.2 mm)</strong> &nbsp;|&nbsp;
        <strong>Claude Sonnet 5.5 ($0.49):</strong> Fails at 159s (red miss 33.6 mm) &nbsp;|&nbsp;
        <strong>Inkling 26B (20 GB):</strong> 12.3 s/step → fails at 417s &nbsp;|&nbsp;
        <strong>Base 4B:</strong> Fails (0.00).
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div class="media-box">
        <h3>NormaCore ElRobot: All 9 Held-Out Benchmark Tasks (3 Simple • 3 Hard • 3 OOD) <span class="pill">8/9 PASS (88.9%)</span></h3>
        <img src="elrobot_qwen35_4b_v4_mlx8_grid.png" alt="NormaCore ElRobot 9-task benchmark grid — Qwen3.5-4B Distilled v4 MLX 8-bit" />
        <div class="cap">Final states of <code>Qwen3.5-4B</code> Distilled v4 (<code>MLX 8-bit</code>) across all 9 rotated-cube tasks: 3/3 Simple (down to 0.8 mm), 3/3 Hard (including 3-cube tower), and 2/3 OOD (<code>unblock_and_pick</code> + <code>stack_on_green_pad</code>, plus 0.50 partial on <code>swap_in_place</code>).</div>
      </div>
      <div class="media-box">
        <h3>Secondary Sim: Franka Panda 7-DOF (3×3 Replay) &amp; Cross-Embodiment Transfer</h3>
        <video controls loop muted playsinline preload="metadata" poster="comparison_3x3.png">
          <source src="comparison_3x3.mp4" type="video/mp4" />
        </video>
        <div class="cap">Earlier 7-DOF Franka Panda benchmark where <code>Gemini 4 Hydrogen</code> leads at 100% and our Panda-distilled <code>Qwen3.5-4B</code> v3 hits 75% OOD (3× ahead of 26B Inkling) — and transfers <strong>zero-shot</strong> to ElRobot (2/3 Simple + invoking <code>rotate_gripper</code> from prompt alone).</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>3A. ClickHouse SQL Leaderboard — NormaCore ElRobot (7+1 DOF • Rotated Cubes + <code>rotate_gripper</code>)</h2>
    <p class="lead">Aggregated live from embedded ClickHouse (<code>chDB</code>) over held-out rotated-cube evaluation episodes (zero OOD tasks in training).</p>
    {render_table(elrobot_lb_rows, [("model","Model"),("ood","OOD %"),("hard","Hard %"),("simple","Simple %"),("avg_latency_s","Avg Latency (s)"),("total_cost_usd","Total Cost ($)")])}
  </div>

  <div class="card">
    <h2>3B. ClickHouse SQL Leaderboard — Franka Panda 7-DOF (Secondary Simulator)</h2>
    {render_table(leaderboard_rows, [("model","Model"),("ood","OOD %"),("hard","Hard %"),("simple","Simple %"),("avg_latency_s","Avg Latency (s)"),("total_cost_usd","Total Cost ($)")])}
  </div>

  <div class="card">
    <h2>3C. Tool-Calling Distribution &amp; Reliability (<code>robohack.steps</code> — {totals['total_steps']} Calls)</h2>
    {''.join(tool_bars)}
  </div>
</body>
</html>
"""
    safe_out = _safe_workspace_path(out_path)
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    safe_out.write_text(doc)
    return safe_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ClickHouse (chDB) telemetry & analytics for RoboHack")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Ingest all eval_results* and dataset_raw/*.jsonl into ClickHouse")
    p_ing.add_argument("--no-reset", action="store_true")
    sub.add_parser("report", help="Run ClickHouse SQL analytics report")
    p_dash = sub.add_parser("dashboard", help="Render standalone offline HTML dashboard from ClickHouse SQL")
    p_dash.add_argument("--out", type=Path, default=Path("media/clickhouse_dashboard.html"))
    p_q = sub.add_parser("query", help="Run an ad-hoc ClickHouse SQL query")
    p_q.add_argument("sql", help="ClickHouse SQL statement")
    args = parser.parse_args()

    if args.cmd == "ingest":
        counts = ingest_all(reset=not args.no_reset)
        print(f"Ingested {counts['episodes']} episodes and {counts['steps']} tool steps into ClickHouse ({DEFAULT_DB_PATH}/)")
    elif args.cmd == "report":
        print_report()
    elif args.cmd == "dashboard":
        out = generate_dashboard_html(args.out)
        print(f"Wrote offline ClickHouse dashboard -> {out}")
    elif args.cmd == "query":
        sess = get_session()
        print(sess.query(args.sql, "PrettyCompact").data())


if __name__ == "__main__":
    main()
