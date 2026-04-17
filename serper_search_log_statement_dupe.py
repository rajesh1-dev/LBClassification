"""
Serper Search + Quick Classification (Async)
Searches entities via Serper, does keyword-based classification on snippets,
marks ambiguous results for LLM classification later.

Features:
  - DBA-based deduplication (search once per unique entity)
  - National CRE brand preset (national_commercial_cre_brands.py) — Commercial, before Serper/LLM
  - National residential franchise preset (national_residential_brands.py) — after commercial check
  - Colorado residential DBA preset (colorado_residential_dba.py) — exact normalized DBA list
  - global_serper_cache.json — reuse Serper+LLM payload by dedup key across files/runs
  - <input_stem>_last_processed_row.json — completed_row_numbers (set); restart authority (same dir as CSV)
  - processed_records.jsonl — audit trail only; not read for resume (one-time JSONL bootstrap if checkpoint legacy)
  - Checkpoint JSONL + bucket CSVs every SAVE_BATCH_SIZE unique keys (env SAVE_BATCH_SIZE, default 10)
  - On Serper or LLM exception: flush, persist caches, then stop

Usage:
    pip install aiohttp pandas
    export SERPER_API_KEY="your-key-here"
    python serper_search.py
"""

import asyncio
import aiohttp
import copy
import pandas as pd
import os
import sys
import re
from collections import defaultdict

from cache_io import (
    global_serper_cache_path,
    last_processed_row_path,
    load_csv_row_checkpoint,
    load_global_serper_cache,
    save_csv_row_checkpoint,
    save_global_serper_cache,
    serper_cache_entry_is_complete,
)
from scrape_about_us import scrape_about_us, scrape_contact_page
from statename_helper import parse_state_from_contact_text
from output_writer import (
    append_csv_rows_to_bucket_files,
    flush_batch_to_disk,
    output_csv_bucket,
)
from url_helper import classify_from_urls, filter_urls, get_base_url
from llm import classify_openai, classify_gemini
from colorado_residential_dba import (
    COLORADO_PRESET_RESIDENTIAL_DBAS,
    any_dba_in_colorado_preset,
    preset_colorado_residential_search_result,
)
from national_commercial_cre_brands import (
    NATIONAL_COMMERCIAL_BRAND_MATCHERS,
    match_national_commercial_brand,
    preset_national_commercial_search_result,
)
from national_residential_brands import (
    NATIONAL_RESIDENTIAL_BRAND_MATCHERS,
    match_national_residential_brand,
    preset_national_residential_search_result,
)

# --- CONFIGURATION ---
#API_KEY = "5709f65b618c13ab74340b49e54faa99428b6de1"
API_KEY = "7d1c022732a2510df5b614d3609b537a03e36f26"
#FILE_TO_PROCESS = "/Users/rajeshparekh/Desktop/LightBox/test/colorado/Active_responsible_brkr_colorado_all.csv"
FILE_TO_PROCESS = "/Users/rajeshparekh/Desktop/LightBox/test/colorado/results/active_individual_proprietors/Active_Individual_Proprietors.csv"
# Append-only audit log (not used for resume; see *_last_processed_row.json).
OUTPUT_FILE = "processed_records.jsonl"
CONCURRENCY_LIMIT = 5
try:
    SAVE_BATCH_SIZE = int(os.environ.get("SAVE_BATCH_SIZE", "10"))
except ValueError:
    SAVE_BATCH_SIZE = 10

if not API_KEY:
    print("ERROR: Set SERPER_API_KEY environment variable")
    sys.exit(1)

# --- KEYWORD LOGIC ---
COMMERCIAL_WORDS = [
    'commercial real estate', 'commercial property', 'commercial brokerage',
    'industrial', 'office leasing', 'office space', 'tenant rep', 'tenant representation',
    'warehouse', 'retail property', 'retail space', 'investment property', 'investment sales',
    'capital markets', 'asset management', 'institutional', 'corporate real estate',
    'net lease', 'multifamily investment', 'cre ', '1031 exchange',
    'nnn', 'cap rate', 'commercial mortgage', 'commercial lending',
]

RESIDENTIAL_WORDS = [
    'residential real estate', 'residential brokerage',
    'homes for sale', 'home for sale', 'houses for sale', 'single family',
    'realtor', 'real estate agent', 'buying a home', 'selling a home',
    'home buyers', 'home sellers', 'buyers and sellers',
    'apartment for rent', 'rental homes', 'dream home',
    'mls listing', 'open house', 'home search', 'property search',
    'first time home', 'mortgage', 'home value', 'neighborhood',
    'condo', 'townhome', 'housing market',
]


def quick_classify(snippets: list, urls: list | None = None) -> tuple[str, str]:
    """Classify based on keyword matching across all snippets,
    with URL fallback if snippets yield no result.
    
    Returns (classification, source) where source is 'snippet', 'url', or 'none'.
    """
    combined = " ".join(snippets).lower()

    comm_hits = sum(1 for w in COMMERCIAL_WORDS if w in combined)
    res_hits = sum(1 for w in RESIDENTIAL_WORDS if w in combined)

    if comm_hits > 0 and res_hits == 0:
        return "Commercial", "snippet"
    if res_hits > 0 and comm_hits == 0:
        return "Residential", "snippet"
    if comm_hits > 0 and res_hits > 0:
        return "Both", "snippet"

    # Fallback: check URLs before giving up
    if urls:
        url_result = classify_from_urls(urls)
        if url_result != "None":
            print(f"  [URL-FALLBACK] Snippet had no signal, classified from URL: {url_result}")
            return url_result, "url"

    return "None", "none"


def build_dedup_key(record: dict) -> str:
    """Build deduplication key from DBA (or Entity Name) + City + State."""
    dba = str(record.get("DBA", "")).strip()
    entity = str(record.get("Entity Name", "")).strip()
    city = str(record.get("City", "")).strip()
    state = str(record.get("State", "")).strip()
    name = dba if dba and dba != "nan" else entity
    if not name:
        return ""
    return f"{name.lower()}|{city.lower()}|{state.lower()}"


def normalize_name(name: str) -> str:
    # Lowercase
    name = name.lower().strip()
    # Remove punctuation
    name = re.sub(r"[^\w\s]", "", name)
    # Remove legal suffixes
    suffixes = r"\b(llc|ltd|inc|corp|co|lp|llp|pllc)\b"
    name = re.sub(suffixes, "", name)
    # Collapse extra whitespace
    name = re.sub(r"\s+", " ", name).strip()
    return name

# --- ASYNC ENGINE ---
async def search_entity(session: aiohttp.ClientSession, key: str,
                        record_info: dict, semaphore: asyncio.Semaphore) -> dict:
    """Search a single unique entity via Serper — /places first, /search as fallback."""
    async with semaphore:
        name = record_info["entity_name"]
        dba = record_info["dba"]
        city = record_info["city"]
        state = record_info["state"]

        # Prefer DBA (public-facing brand) over entity name (legal/holding name)
        # Fall back to entity name only when no DBA exists
        search_name = dba if dba else name

        headers = {"X-API-KEY": API_KEY, "Content-Type": "application/json"}
        base_payload = {
            "q": f"{search_name} {city} {state}",
            "gl": "us",
            "location": f"{city}, {state}, United States"
        }
        places_payload = {**base_payload, "num": 1}
        print(f"\n\nBase Payload: {base_payload}\n")
        print(f"\n\nPlaces Payload: {places_payload}\n")

        # ── Pass 1: /places — best for local businesses ──
        google_official_url = None
        google_category = None
        async with session.post(
            "https://google.serper.dev/places", json=places_payload, headers=headers
        ) as resp:
            resp.raise_for_status()
            places_data = await resp.json()
            places = places_data.get("places", [])
            print(f"\n\nPlaces results: {places}\n")

            if places:
                top_place = places[0]
                name_match = normalize_name(search_name) == normalize_name(top_place.get("title", ""))
                print(
                    f"\n\nName match: {name_match} | search: '{normalize_name(search_name)}' | place: '{normalize_name(top_place.get('title', ''))}'\n"
                )
                if name_match:
                    google_official_url = top_place.get("website")
                    google_category = top_place.get("category")
                    google_official_url = get_base_url(google_official_url)
                    print(f"\n\nPlaces URL found: {google_official_url}\n")
                    print(f"Places category: {google_category}\n")

        # ── Early return if /places gave us a website ──
        if google_official_url:
            return {
                "key": key,
                "search_name": search_name,
                "url": google_official_url,
                "all_urls": [google_official_url],
                "filtered_out": [],
                "snippets": [],
                "classification": "",
                "source": "google places",
                "google_business_classification": google_category,
                "google_business_url": google_official_url,
            }

        # ── Pass 2: /search — fallback if /places failed ──
        print(f"\n\nNo places URL found, falling back to /search\n")
        search_payload = {**base_payload, "num": 3}
        async with session.post(
            "https://google.serper.dev/search", json=search_payload, headers=headers
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
            organic = data.get("organic", [])

            clean = filter_urls(organic, city, state)
            print(f"\n\nClean URLs from filter_urls: {clean}\n")

            top_result = organic[0] if organic else {}
            has_sitelinks = bool(top_result.get("sitelinks"))

            if has_sitelinks:
                best_url = top_result.get("link", "Not Found")
            elif clean:
                best_url = clean[0].get("link", "Not Found")
            else:
                best_url = "Not Found"

            all_results = clean if clean else filter_urls(organic, city, state)
            snippets = [r.get("snippet", "") for r in all_results[:3]]
            titles = [r.get("title", "") for r in all_results[:3]]
            urls = [r.get("link", "") for r in all_results[:3]]
            print(f"\n\nAll URLs: {urls}\n")

            kg = data.get("knowledgeGraph", {})
            kg_type = kg.get("type", "")
            if kg_type:
                print(f"\n\nKG type: {kg_type}\n")
                snippets.append(f"Google Knowledge Graph type: {kg_type}")

            classification, source = quick_classify(snippets + titles, urls)

            original_urls = [r.get("link", "") for r in organic[:3]]
            filtered_out = [u for u in original_urls if u not in urls]
            print(f"\n\nOriginal URLs: {original_urls}\n")
            print(f"\n\nFiltered out URLs: {filtered_out}\n")

            return {
                "key": key,
                "search_name": search_name,
                "url": best_url,
                "all_urls": urls,
                "filtered_out": filtered_out,
                "snippets": snippets,
                "classification": classification,
                "source": source,
                "google_business_classification": kg_type,
                "google_business_url": None,
            }


async def main():
    # Load data
    print(f"Loading data from {FILE_TO_PROCESS}")
    df = pd.read_csv(FILE_TO_PROCESS)
    records = df.to_dict("records")
    print(f"Loaded {len(records)} records from {FILE_TO_PROCESS}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    global_cache_path = global_serper_cache_path(script_dir)
    global_cache = load_global_serper_cache(global_cache_path)
    print(f"Global Serper cache: {len(global_cache)} key(s) loaded from {global_cache_path}")
    print(
        f"Colorado preset residential DBAs: {len(COLORADO_PRESET_RESIDENTIAL_DBAS)} normalized name(s) "
        f"(matches before Serper/LLM)"
    )
    print(
        f"National CRE brand rules: {len(NATIONAL_COMMERCIAL_BRAND_MATCHERS)} matcher(s) "
        f"(DBA + Entity Name, substring/token; before Serper/LLM)"
    )
    print(
        f"National residential brand rules: {len(NATIONAL_RESIDENTIAL_BRAND_MATCHERS)} matcher(s)"
    )

    source_basename = os.path.basename(FILE_TO_PROCESS)
    input_abs = os.path.abspath(FILE_TO_PROCESS)
    checkpoint_path = last_processed_row_path(input_abs)
    completed_rows, checkpoint_bootstrapped = load_csv_row_checkpoint(
        checkpoint_path, OUTPUT_FILE, source_basename
    )
    if checkpoint_bootstrapped and completed_rows:
        save_csv_row_checkpoint(
            checkpoint_path, completed_rows, max(completed_rows) if completed_rows else 0
        )
        print(
            f"  [CHECKPOINT-MIGRATE] Seeded completed_row_numbers from JSONL audit file → {checkpoint_path} "
            f"({len(completed_rows)} row(s)); future restarts use checkpoint only."
        )
    if completed_rows:
        print(
            f"Resume: {len(completed_rows)} completed row(s) in checkpoint for {source_basename!r} "
            f"({checkpoint_path})"
        )

    # Deduplicate by DBA (dedup key = Serper query identity)
    key_to_records = defaultdict(list)
    key_to_query = {}

    for i, rec in enumerate(records):
        row_number = i + 1
        if row_number in completed_rows:
            continue

        key = build_dedup_key(rec)
        if not key:
            continue

        rec["_row_number"] = row_number
        key_to_records[key].append(rec)
        if len(key_to_records[key]) > 1:
            print(f"  [DEDUP] duplicate key encountered: {key!r} | row_number={row_number}")
        if key not in key_to_query:
            dba = str(rec.get("DBA", "")).strip()
            entity = str(rec.get("Entity Name", "")).strip()
            city = str(rec.get("City", "")).strip()
            state = str(rec.get("State", "")).strip()
            name = dba if dba and dba != "nan" else entity
            key_to_query[key] = {
                "entity_name": entity,
                "dba": dba if dba != "nan" else "",
                "city": city,
                "state": state,
            }

    unique_keys = list(key_to_query.keys())
    total_remaining = sum(len(v) for v in key_to_records.values())
    print(f"Remaining: {total_remaining} records → {len(unique_keys)} unique searches")
    print(f"Dedup savings: {total_remaining - len(unique_keys)} searches avoided\n")

    # Log dedup groups that have more than 1 record
    dedup_reuse_count = 0
    for key, recs in key_to_records.items():
        if len(recs) > 1:
            dedup_reuse_count += 1
            rnums = [str(r.get("_row_number", "?")) for r in recs]
            print(f"  [DEDUP] {key} → {len(recs)} records sharing 1 search: rows {', '.join(rnums)}")
    if dedup_reuse_count:
        print(f"  [DEDUP] {dedup_reuse_count} groups will reuse cached search results\n")

    if not unique_keys:
        print("Nothing to process!")
        return

    batch_sz = max(1, SAVE_BATCH_SIZE)
    print(f"Checkpoint every {batch_sz} unique search key(s) → {OUTPUT_FILE} + bucket CSVs\n")

    input_columns = df.columns.tolist()
    csv_columns = input_columns + [
        "source",
        "contact_page_state",
        "google_business_url",
        "dedup_reused",
        "url_1",
        "base_url_1",
        "url_2",
        "url_3",
        "snippet_classification",
        "google_business_classification",
        "llm_classification",
        "llm_confidence",
        "llm_reasoning",
        "llm_input_tokens",
        "llm_output_tokens",
        "llm_total_tokens",
    ]
    input_dir = os.path.dirname(os.path.abspath(FILE_TO_PROCESS))
    out_dir = input_dir if input_dir else "."
    input_stem = os.path.splitext(os.path.basename(FILE_TO_PROCESS))[0]
    csv_paths = {
        bucket: os.path.join(out_dir, f"{input_stem}_{bucket}.csv")
        for bucket in (
            "commercial",
            "low_confidence_commercial",
            "residential",
            "none",
            "both",
        )
    }

    stats = defaultdict(int)
    bucket_totals = defaultdict(int)
    dedup_reused_total = 0
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    system_prompt_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.txt")

    def persist_caches_and_checkpoint(keys_flushed: list, search_results: dict) -> None:
        nonlocal global_cache, completed_rows
        for k in keys_flushed:
            r = search_results.get(k)
            if r and serper_cache_entry_is_complete(r):
                global_cache[k] = copy.deepcopy(r)
        save_global_serper_cache(global_cache_path, global_cache)
        if keys_flushed:
            for k in keys_flushed:
                for rec in key_to_records[k]:
                    completed_rows.add(int(rec["_row_number"]))
            mx = max(rec["_row_number"] for k in keys_flushed for rec in key_to_records[k])
            save_csv_row_checkpoint(checkpoint_path, completed_rows, mx)
            print(
                f"  [ROW-CHECKPOINT] {len(completed_rows)} row(s) in completed_row_numbers; "
                f"last_batch_max_row={mx} → {checkpoint_path}"
            )

    def _flush_partial(keys_to_flush: list, search_results: dict) -> None:
        nonlocal dedup_reused_total
        if not keys_to_flush:
            return
        rows, batch_dedup = flush_batch_to_disk(
            keys_to_flush,
            key_to_records,
            search_results,
            OUTPUT_FILE,
            input_columns,
            stats,
            input_abs,
        )
        dedup_reused_total += batch_dedup
        append_csv_rows_to_bucket_files(rows, csv_columns, csv_paths)
        for row in rows:
            bucket_totals[output_csv_bucket(row)] += 1
        persist_caches_and_checkpoint(keys_to_flush, search_results)

    serper_calls_this_run = 0
    serper_cache_hits = 0

    async with aiohttp.ClientSession() as session:
        for batch_start in range(0, len(unique_keys), batch_sz):
            batch_keys = unique_keys[batch_start : batch_start + batch_sz]
            search_results: dict = {}
            for key in batch_keys:
                try:
                    if key in global_cache and serper_cache_entry_is_complete(global_cache[key]):
                        result = copy.deepcopy(global_cache[key])
                        result["key"] = key
                        search_results[key] = result
                        serper_cache_hits += 1
                        print(f"  [SERPER-CACHE] hit (no Serper/LLM API): {key[:72]!r}...")
                        continue

                    brand_id = match_national_commercial_brand(key_to_records[key])
                    if brand_id:
                        search_results[key] = preset_national_commercial_search_result(
                            key, key_to_query[key], brand_id
                        )
                        print(
                            f"  [NATIONAL-CRE-BRAND] commercial {brand_id!r} (no Serper/LLM): "
                            f"{key[:72]!r}..."
                        )
                        continue

                    res_brand = match_national_residential_brand(key_to_records[key])
                    if res_brand:
                        search_results[key] = preset_national_residential_search_result(
                            key, key_to_query[key], res_brand
                        )
                        print(
                            f"  [NATIONAL-RESIDENTIAL-BRAND] {res_brand!r} (no Serper/LLM): "
                            f"{key[:72]!r}..."
                        )
                        continue

                    if any_dba_in_colorado_preset(key_to_records[key]):
                        search_results[key] = preset_colorado_residential_search_result(
                            key, key_to_query[key]
                        )
                        print(f"  [COLORADO-PRESET] residential (no Serper/LLM): {key[:72]!r}...")
                        continue

                    result = await search_entity(session, key, key_to_query[key], semaphore)
                    search_results[key] = result
                    serper_calls_this_run += 1
                    if serper_calls_this_run % 100 == 0 or serper_calls_this_run <= 5:
                        print(
                            f"  Serper {serper_calls_this_run}/{len(unique_keys)} keys: {result.get('classification', '?')} | {result.get('url', 'N/A')}"
                        )

                    best_url = result.get("url")
                    if best_url and best_url != "Not Found":
                        about_result = scrape_about_us(best_url)
                        print("about_result = \n" + str(about_result))
                        if not result.get("google_business_url"):
                            contact_result = scrape_contact_page(best_url)
                            print("contact_result = \n" + str(contact_result))
                            result["contact_state"] = parse_state_from_contact_text(
                                contact_result.get("contact_text", "")
                            )
                        else:
                            result["contact_state"] = ""
                        about_text = about_result.get("text", "")
                        snippet_text = " | ".join(result.get("snippets", []))
                        llm_result = classify_openai(about_text.strip(), snippet_text, system_prompt_file)
                        # llm_result = classify_gemini(about_text.strip(), snippet_text, system_prompt_file)
                        print("llm result = " + str(llm_result))
                        result["llm_result"] = llm_result

                except Exception as e:
                    err = repr(e)
                    if key not in search_results:
                        serper_calls_this_run += 1
                        search_results[key] = {
                            "key": key,
                            "classification": "Error",
                            "url": "Not Found",
                            "all_urls": [],
                            "snippets": [],
                            "filtered_out": [],
                            "source": "error",
                        }
                    search_results[key]["pipeline_error"] = err
                    search_results[key]["classification"] = search_results[key].get("classification") or "Error"
                    keys_flush = list(search_results.keys())
                    print(f"\n  [ERROR] {err}\n  Flushing {len(keys_flush)} key(s) from partial batch, then stopping.\n")
                    _flush_partial(keys_flush, search_results)
                    print(
                        f"  Resume later with the same CSV; checkpoint {checkpoint_path} "
                        f"(audit trail may still append to {OUTPUT_FILE}).\n"
                    )
                    return

            batch_csv_rows, batch_dedup = flush_batch_to_disk(
                batch_keys,
                key_to_records,
                search_results,
                OUTPUT_FILE,
                input_columns,
                stats,
                input_abs,
            )
            dedup_reused_total += batch_dedup
            append_csv_rows_to_bucket_files(batch_csv_rows, csv_columns, csv_paths)
            for row in batch_csv_rows:
                bucket_totals[output_csv_bucket(row)] += 1
            persist_caches_and_checkpoint(batch_keys, search_results)

            n_out = sum(len(key_to_records[k]) for k in batch_keys)
            print(
                f"  [CHECKPOINT] keys {batch_start + 1}-{batch_start + len(batch_keys)} / {len(unique_keys)} "
                f"→ {n_out} JSONL line(s) + bucket CSV rows appended\n"
            )

    # Summary
    total = sum(stats.values())
    print(f"\n{'='*50}")
    print(f"  COMPLETE: {total} records written to {OUTPUT_FILE}")
    print(f"  CSV outputs (by classification routing, this run):")
    for bucket in (
        "commercial",
        "low_confidence_commercial",
        "residential",
        "none",
        "both",
    ):
        n = bucket_totals[bucket]
        print(f"    {n:>5} → {csv_paths[bucket]}")
    print(f"  Serper API calls (this run): {serper_calls_this_run}")
    print(f"  Global Serper cache hits (no API): {serper_cache_hits}")
    print(f"  Dedup reuses: {dedup_reused_total} records used cached results")
    print(f"  Estimated Serper cost: ${serper_calls_this_run * 1.0 / 1000:.2f}")
    print(f"{'='*50}")
    print(f"  CLASSIFICATION BREAKDOWN")
    for cls, count in sorted(stats.items(), key=lambda x: -x[1]):
        pct = count / max(total, 1) * 100
        print(f"    {cls:<15} {count:>8,}  ({pct:.1f}%)")
    ambiguous = stats.get("Ambiguous", 0)
    print(f"{'='*50}")
    print(f"  Ambiguous (needs LLM): {ambiguous:,} records")
    print(f"  Estimated LLM cost:    ${ambiguous * 1075 * 0.15 / 1_000_000:.2f} (GPT-4o-mini)")
    print(f"{'='*50}")


if __name__ == "__main__":
    asyncio.run(main())