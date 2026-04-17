"""
Global Serper/LLM result cache (by dedup key) and per-input CSV row checkpoint.

Resume: authoritative skip set is ``completed_row_numbers`` in
``<stem>_last_processed_row.json`` (same directory as the input CSV). That file may also
include ``last_checkpoint_max_row`` for logging only (not a contiguous skip).

``processed_records.jsonl`` is optional audit only; restart does not read it, except a
one-time bootstrap when the checkpoint file has no ``completed_row_numbers`` key (legacy
installs that only had ``last_processed_row_id``).
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any


def _atomic_write_json(path: str, obj: Any) -> None:
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp", prefix=".cache_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def global_serper_cache_path(script_dir: str | None = None) -> str:
    base = script_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "global_serper_cache.json")


def load_global_serper_cache(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def save_global_serper_cache(path: str, cache: dict[str, dict]) -> None:
    try:
        json.dumps(cache)
    except (TypeError, ValueError):
        safe = {}
        for k, v in cache.items():
            try:
                json.dumps(v)
                safe[k] = v
            except (TypeError, ValueError):
                continue
        cache = safe
    _atomic_write_json(path, cache)


def last_processed_row_path(input_csv_abspath: str) -> str:
    d = os.path.dirname(os.path.abspath(input_csv_abspath)) or "."
    stem = os.path.splitext(os.path.basename(input_csv_abspath))[0]
    return os.path.join(d, f"{stem}_last_processed_row.json")


def load_last_processed_row(path: str) -> int:
    if not os.path.exists(path):
        return 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        n = data.get("last_processed_row_id") or data.get("last_processed_row") or 0
        return max(0, int(n))
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return 0


def save_last_processed_row(path: str, last_row_id: int) -> None:
    _atomic_write_json(path, {"last_processed_row_id": int(last_row_id)})


CSV_ROW_CHECKPOINT_VERSION = 1


def load_csv_row_checkpoint(
    checkpoint_path: str,
    jsonl_bootstrap_path: str | None = None,
    source_basename: str | None = None,
) -> tuple[set[int], bool]:
    """
    Load the set of completed CSV row numbers (1-based) for restart.

    Returns ``(completed_rows, bootstrapped_from_jsonl)``. When ``bootstrapped_from_jsonl``
    is True, callers should persist the checkpoint immediately so the next run does not
    depend on JSONL.

    If the checkpoint file contains ``completed_row_numbers``, that list is authoritative.
    If the key is missing (legacy file with only ``last_processed_row_id``), row ids are
    loaded once from ``processed_records.jsonl`` when paths are provided.
    """
    bootstrapped = False

    def _from_jsonl() -> set[int]:
        if not jsonl_bootstrap_path or not source_basename:
            return set()
        return load_done_row_numbers_for_source(jsonl_bootstrap_path, source_basename)

    if not os.path.exists(checkpoint_path):
        s = _from_jsonl()
        return s, bool(s)

    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, TypeError):
        return set(), False

    if not isinstance(data, dict):
        return set(), False

    if "completed_row_numbers" in data:
        raw = data.get("completed_row_numbers") or []
        if not isinstance(raw, list):
            raw = []
        out: set[int] = set()
        for x in raw:
            try:
                out.add(int(x))
            except (TypeError, ValueError):
                continue
        return out, False

    s = _from_jsonl()
    return s, bool(s)


def save_csv_row_checkpoint(
    checkpoint_path: str,
    completed_rows: set[int],
    last_batch_max_row: int | None = None,
) -> None:
    """Persist completed row numbers and optional max row from the last flush (display only)."""
    mx = 0
    if last_batch_max_row is not None:
        try:
            mx = max(0, int(last_batch_max_row))
        except (TypeError, ValueError):
            mx = 0
    payload = {
        "checkpoint_version": CSV_ROW_CHECKPOINT_VERSION,
        "completed_row_numbers": sorted(completed_rows),
        "last_checkpoint_max_row": mx,
    }
    _atomic_write_json(checkpoint_path, payload)


def load_done_row_numbers_for_source(
    jsonl_path: str,
    source_basename: str,
) -> set[int]:
    """
    Row numbers (1-based) already present in JSONL for this input file basename.
    """
    done: set[int] = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("source_csv") != source_basename:
                continue
            rn = rec.get("row_number")
            if rn is None:
                continue
            try:
                done.add(int(rn))
            except (TypeError, ValueError):
                continue
    return done


def output_line_id(rec: dict, row_number: int, source_basename: str) -> str:
    """JSONL ``id``: credential when usable, else ``<stem>:<row_number>``."""
    stem = os.path.splitext(os.path.basename(source_basename))[0]
    raw = rec.get("Credential Number", None)
    if raw is not None:
        try:
            import pandas as pd

            if pd.isna(raw):
                raw = None
        except Exception:
            if isinstance(raw, float) and raw != raw:
                raw = None
        if raw is not None:
            s = str(raw).strip().lower()
            if s and s not in ("nan", "none", "unknown", "nat"):
                if isinstance(raw, float) and raw == int(raw):
                    return str(int(raw))
                if isinstance(raw, int):
                    return str(raw)
                return str(raw).strip()
    return f"{stem}:{row_number}"


def serper_cache_entry_is_complete(entry: dict) -> bool:
    """True if we can replay without Serper/LLM (no pipeline_error, LLM done when URL needed)."""
    if entry.get("pipeline_error"):
        return False
    if entry.get("classification") == "Error" and entry.get("source") == "error":
        return False
    url = entry.get("url") or ""
    if not url or url == "Not Found":
        return True
    return "llm_result" in entry
