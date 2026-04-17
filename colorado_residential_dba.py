"""
Colorado preset residential broker DBAs.

If a CSV row's DBA matches (after normalization), classify as Residential before
Serper and LLM. Data lives in colorado_residential_dbas.txt (one DBA per line).
"""

from __future__ import annotations

from pathlib import Path


def normalize_colorado_dba(s: str) -> str:
    """Lowercase, collapse whitespace — matches build_dedup_key-style name handling."""
    return " ".join(str(s).strip().lower().split())


def _load_lines() -> tuple[str, ...]:
    path = Path(__file__).resolve().parent / "colorado_residential_dbas.txt"
    if not path.is_file():
        return ()
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.lower() == "dba":
            continue
        lines.append(t)
    return tuple(lines)


_COLORADO_RESIDENTIAL_DBA_LINES = _load_lines()

COLORADO_PRESET_RESIDENTIAL_DBAS: frozenset[str] = frozenset(
    normalize_colorado_dba(line) for line in _COLORADO_RESIDENTIAL_DBA_LINES
)


def any_dba_in_colorado_preset(records: list[dict]) -> bool:
    """True if any row's DBA (normalized) is in the Colorado preset list."""
    for rec in records:
        dba = rec.get("DBA", "")
        if dba is None:
            continue
        s = str(dba).strip()
        if not s or s.lower() in ("nan", "none", "nat"):
            continue
        if normalize_colorado_dba(s) in COLORADO_PRESET_RESIDENTIAL_DBAS:
            return True
    return False


def preset_colorado_residential_search_result(key: str, query: dict) -> dict:
    """Synthetic Serper+LLM result: Residential, no URL, no API calls."""
    search_name = (query.get("dba") or "").strip() or (query.get("entity_name") or "").strip()
    return {
        "key": key,
        "search_name": search_name,
        "url": "Not Found",
        "all_urls": [],
        "filtered_out": [],
        "snippets": [],
        "classification": "Residential",
        "source": "colorado_preset_dba",
        "google_business_classification": "",
        "google_business_url": None,
        "contact_state": "",
        # output_csv_bucket routes residential CSV via llm_classification
        "llm_result": {
            "classification": "residential",
            "confidence": "high",
            "reasoning": "Matched Colorado preset residential DBA list (no Serper/LLM).",
        },
    }
