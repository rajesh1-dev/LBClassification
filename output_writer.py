"""
Append pipeline results to processed_records.jsonl and bucket CSVs
(commercial, low_confidence_commercial, residential, none, both).
"""

import csv
import json
import os
from collections import defaultdict

from cache_io import output_line_id
from url_helper import get_base_url

__all__ = [
    "append_csv_rows_to_bucket_files",
    "flush_batch_to_disk",
    "load_existing_results",
    "output_csv_bucket",
]


def output_csv_bucket(csv_row: dict) -> str:
    """
    Pick exactly one output bucket.

    - llm_classification commercial → commercial
    - llm_classification residential → residential
    - llm_classification both → both
    - If snippet_classification or google_business_classification indicates commercial,
      and llm is not commercial/residential/both → low_confidence_commercial
      (includes llm none + weak commercial signal)
    - llm_classification none (and no weak commercial path above) → none
    - Else → none
    """
    llm = str(csv_row.get("llm_classification", "")).strip().lower()
    snippet_cls = str(csv_row.get("snippet_classification", "")).strip().lower()
    google_cls = str(csv_row.get("google_business_classification", "")).lower()

    weak_commercial = snippet_cls == "commercial" or "commercial" in google_cls

    if llm == "commercial":
        return "commercial"
    if llm == "residential":
        return "residential"
    if llm == "both":
        return "both"
    if weak_commercial and llm not in ("commercial", "residential", "both"):
        return "low_confidence_commercial"
    if llm == "none":
        return "none"
    return "none"


def load_existing_results(filepath: str) -> set[str]:
    """Load already-processed credential numbers for resume capability."""
    done: set[str] = set()
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line.strip())
                    if "id" in rec:
                        done.add(str(rec["id"]))
                except json.JSONDecodeError:
                    continue
    return done


def _sanitize_json_scalar(v):
    if v is None:
        return None
    try:
        import pandas as pd

        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, float) and v != v:
        return None
    return v


def _jsonl_record_dict(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k] = v
        else:
            out[k] = _sanitize_json_scalar(v)
    return out


def flush_batch_to_disk(
    batch_keys: list,
    key_to_records: dict,
    search_results: dict,
    output_file: str,
    input_columns: list,
    stats: defaultdict,
    source_basename: str,
) -> tuple[list, int]:
    """
    Append JSONL lines for all records under batch_keys. Update stats in place.
    Returns (csv_rows for this batch, dedup_reuse count in this batch).
    """
    csv_rows: list = []
    dedup_reused = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for key in batch_keys:
            search = search_results.get(key, {"url": "Not Found", "classification": "Error"})
            all_urls = search.get("all_urls", [])
            classification = search.get("classification", "Unknown")
            source = search.get("source", "unknown")
            recs = key_to_records[key]
            is_first = True
            for rec in recs:
                row_number = rec.get("_row_number")
                if row_number is None:
                    raise ValueError("record missing _row_number (set when reading CSV)")
                line_id = output_line_id(rec, int(row_number), source_basename)
                is_dedup_reused = not is_first
                if is_dedup_reused:
                    dedup_reused += 1
                    print(
                        f"  [DEDUP-REUSE] id={line_id} → using cached result from dedup key: {key} | {search.get('url', 'N/A')}"
                    )
                is_first = False

                output = {
                    "id": line_id,
                    "source_csv": os.path.basename(source_basename),
                    "row_number": int(row_number),
                    "entity_name": rec.get("Entity Name", ""),
                    "dba": rec.get("DBA", ""),
                    "city": rec.get("City", ""),
                    "state": rec.get("State", ""),
                    "url": search.get("url", "Not Found"),
                    "all_urls": all_urls,
                    "filtered_out": search.get("filtered_out", []),
                    "snippet": " | ".join(search.get("snippets", []))[:500],
                    "classification": classification,
                    "source": source,
                    "contact_state": search.get("contact_state", ""),
                    "dedup_key": key,
                    "dedup_reused": bool(is_dedup_reused),
                }
                err = search.get("pipeline_error")
                if err:
                    output["pipeline_error"] = err
                llm = search.get("llm_result") or {}
                for tk in ("llm_input_tokens", "llm_output_tokens", "llm_total_tokens"):
                    if tk in llm and llm.get(tk) is not None:
                        output[tk] = llm.get(tk)
                f.write(json.dumps(_jsonl_record_dict(output), ensure_ascii=False) + "\n")
                stats[classification] += 1

                csv_row = {col: rec.get(col, "") for col in input_columns}
                csv_row["source"] = source
                csv_row["contact_page_state"] = search.get("contact_state", "")
                csv_row["google_business_url"] = search.get("google_business_url", "")
                csv_row["dedup_reused"] = bool(is_dedup_reused)

                u1 = all_urls[0] if len(all_urls) > 0 else ""
                u2 = all_urls[1] if len(all_urls) > 1 else ""
                u3 = all_urls[2] if len(all_urls) > 2 else ""
                if not search.get("google_business_url"):
                    csv_row["url_1"] = u1
                    csv_row["base_url_1"] = get_base_url(u1)
                    csv_row["url_2"] = get_base_url(u2)
                    csv_row["url_3"] = get_base_url(u3)
                    csv_row["snippet_classification"] = classification
                else:
                    csv_row["url_1"] = ""
                    csv_row["base_url_1"] = ""
                    csv_row["url_2"] = ""
                    csv_row["url_3"] = ""
                    csv_row["snippet_classification"] = ""

                csv_row["google_business_classification"] = search.get("google_business_classification", "")
                llm = search.get("llm_result") or {}
                csv_row["llm_classification"] = llm.get("classification", "")
                csv_row["llm_confidence"] = llm.get("confidence", "")
                csv_row["llm_reasoning"] = llm.get("reasoning", "")
                csv_row["llm_input_tokens"] = llm.get("llm_input_tokens", "")
                csv_row["llm_output_tokens"] = llm.get("llm_output_tokens", "")
                csv_row["llm_total_tokens"] = llm.get("llm_total_tokens", "")
                csv_rows.append(csv_row)

    return csv_rows, dedup_reused


def append_csv_rows_to_bucket_files(
    csv_rows: list,
    csv_columns: list,
    csv_paths: dict[str, str],
) -> None:
    """Append rows to bucket CSVs (headers on first write per file)."""
    if not csv_rows:
        return
    bucket_rows: dict[str, list] = defaultdict(list)
    for row in csv_rows:
        bucket_rows[output_csv_bucket(row)].append(row)
    for bucket in (
        "commercial",
        "low_confidence_commercial",
        "residential",
        "none",
        "both",
    ):
        path = csv_paths[bucket]
        rows = bucket_rows[bucket]
        if not rows:
            continue
        need_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_columns, extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerows(rows)


