"""
Serper Search + Quick Classification (Async)
Searches entities via Serper, does keyword-based classification on snippets,
marks ambiguous results for LLM classification later.

Features:
  - DBA-based deduplication (search once per unique entity)
  - Resume capability (skips already-processed IDs)
  - Expanded keyword matching
  - Environment variable for API key

Usage:
    pip install aiohttp pandas
    export SERPER_API_KEY="your-key-here"
    python serper_search.py
"""

import asyncio
import aiohttp
import csv
import pandas as pd
import json
import os
import sys
import re
from collections import defaultdict

from scrape_about_us import scrape_about_us, scrape_contact_page
from statename_helper import parse_state_from_contact_text
from url_helper import classify_from_urls, filter_urls, get_base_url
from llm import classify_openai, classify_gemini

# --- CONFIGURATION ---
API_KEY = "5709f65b618c13ab74340b49e54faa99428b6de1"
#FILE_TO_PROCESS = "/Users/rajeshparekh/Downloads/rerun_commercial.csv"
FILE_TO_PROCESS = "/Users/rajeshparekh/Desktop/LightBox/test/colorado/Active_responsible_brkr_colorado_all.csv"
#FILE_TO_PROCESS = "/Users/rajeshparekh/Desktop/LightBox/test/LB_active_brkr_260.csv"
# JSONL is opened in append mode so each run adds lines without dropping prior processed records.
OUTPUT_FILE = "processed_records.jsonl"
CONCURRENCY_LIMIT = 5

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


def output_csv_bucket(csv_row: dict) -> str:
    """
    Pick exactly one output bucket: commercial, residential, none, or both.

    Commercial if llm_classification or snippet_classification is Commercial, OR
    google_business_classification contains the substring 'commercial' (case-insensitive).

    Otherwise: residential / none / both from llm_classification only; unmatched → none.
    """
    llm = str(csv_row.get("llm_classification", "")).strip().lower()
    snippet_cls = str(csv_row.get("snippet_classification", "")).strip().lower()
    google_cls = str(csv_row.get("google_business_classification", "")).lower()

    if (
        llm == "commercial"
        or snippet_cls == "commercial"
        or "commercial" in google_cls
    ):
        return "commercial"
    if llm == "residential":
        return "residential"
    if llm == "none":
        return "none"
    if llm == "both":
        return "both"
    return "none"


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


def load_existing_results(filepath: str) -> set:
    """Load already-processed credential numbers for resume capability."""
    done = set()
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            for line in f:
                try:
                    rec = json.loads(line.strip())
                    if "id" in rec:
                        done.add(str(rec["id"]))
                except json.JSONDecodeError:
                    continue
    return done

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

        try:
            # ── Pass 1: /places — best for local businesses ──
            google_official_url = None
            google_category = None
            async with session.post("https://google.serper.dev/places",
                                    json=places_payload, headers=headers) as resp:
                places_data = await resp.json()
                places = places_data.get("places", [])
                print(f"\n\nPlaces results: {places}\n")

                if places:
                    top_place = places[0]
                    name_match = normalize_name(search_name) == normalize_name(top_place.get("title", ""))
                    print(f"\n\nName match: {name_match} | search: '{normalize_name(search_name)}' | place: '{normalize_name(top_place.get('title', ''))}'\n")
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
            async with session.post("https://google.serper.dev/search",
                                    json=search_payload, headers=headers) as resp:
                data = await resp.json()
                organic = data.get("organic", [])

                # Filter noise domains + geo-score results
                clean = filter_urls(organic, city, state)
                print(f"\n\nClean URLs from filter_urls: {clean}\n")

                # Sitelinks on rank 1 = strong homepage signal
                top_result = organic[0] if organic else {}
                has_sitelinks = bool(top_result.get("sitelinks"))

                # Best URL priority: sitelinks > clean organic
                if has_sitelinks:
                    best_url = top_result.get("link", "Not Found")
                elif clean:
                    best_url = clean[0].get("link", "Not Found")
                else:
                    best_url = "Not Found"

                # Collect snippets + titles for classification
                all_results = clean if clean else filter_urls(organic, city, state)
                snippets = [r.get("snippet", "") for r in all_results[:3]]
                titles = [r.get("title", "") for r in all_results[:3]]
                urls = [r.get("link", "") for r in all_results[:3]]
                print(f"\n\nAll URLs: {urls}\n")

                # KG — rarely present for local businesses but keep as signal
                kg = data.get("knowledgeGraph", {})
                kg_type = kg.get("type", "")
                if kg_type:
                    print(f"\n\nKG type: {kg_type}\n")
                    snippets.append(f"Google Knowledge Graph type: {kg_type}")

                classification, source = quick_classify(snippets + titles, urls)

                # Track what was filtered for debugging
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

        except Exception as e:
            return {"key": key, "error": str(e), "classification": "Error"}


async def main():
    # Load data
    print(f"Loading data from {FILE_TO_PROCESS}")
    df = pd.read_csv(FILE_TO_PROCESS)
    records = df.to_dict("records")
    print(f"Loaded {len(records)} records from {FILE_TO_PROCESS}")

    # Load already-processed IDs for resume
    done_ids = load_existing_results(OUTPUT_FILE)
    if done_ids:
        print(f"Resuming: {len(done_ids)} records already processed")

    # Deduplicate by DBA
    key_to_records = defaultdict(list)
    key_to_query = {}

    for rec in records:
        cred = str(rec.get("Credential Number", "unknown"))
        if cred in done_ids:
            continue

        key = build_dedup_key(rec)
        if not key:
            continue

        key_to_records[key].append(rec)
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
            cred_ids = [str(r.get("Credential Number", "?")) for r in recs]
            print(f"  [DEDUP] {key} → {len(recs)} records sharing 1 search: {', '.join(cred_ids)}")
    if dedup_reuse_count:
        print(f"  [DEDUP] {dedup_reuse_count} groups will reuse cached search results\n")

    if not unique_keys:
        print("Nothing to process!")
        return

    # Run async searches
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    search_results = {}

    async with aiohttp.ClientSession() as session:
        # Await each search in turn (do not pre-build a dict of coroutines): if later
        # steps raise (e.g. LLM), Python would otherwise warn that remaining coroutines
        # were never awaited.
        completed = 0
        for key in unique_keys:
            result = await search_entity(session, key, key_to_query[key], semaphore)
            search_results[key] = result
            completed += 1
            if completed % 100 == 0 or completed <= 5:
                print(f"  Searched {completed}/{len(unique_keys)}: {result.get('classification', '?')} | {result.get('url', 'N/A')}")

            best_url = result.get("url")
            if best_url and best_url != "Not Found":
                about_result = scrape_about_us(best_url)
                print("about_result = \n" + str(about_result))
                # Contact-page state only when Google Places did not provide a business URL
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
                system_prompt_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompt.txt")
                llm_result = classify_openai(about_text.strip(), snippet_text, system_prompt_file)
                #llm_result = classify_gemini(about_text.strip(), snippet_text, system_prompt_file)
                print("llm result = " + str(llm_result))
                result["llm_result"] = llm_result

    # Map results back to all records and write JSONL
    stats = defaultdict(int)
    dedup_reused_total = 0
    csv_rows = []
    input_columns = df.columns.tolist()

    csv_columns = input_columns + [
        "source", "contact_page_state", "google_business_url", "url_1", "base_url_1","url_2",
        "url_3", "snippet_classification", "google_business_classification", "llm_classification", "llm_confidence",
        "llm_reasoning",
    ]
    with open(OUTPUT_FILE, "a") as f:  # append mode for resume
        for key, recs in key_to_records.items():
            search = search_results.get(key, {"url": "Not Found", "classification": "Error"})
            all_urls = search.get("all_urls", [])
            classification = search.get("classification", "Unknown")
            source = search.get("source", "unknown")

            is_first = True
            for rec in recs:
                cred = rec.get("Credential Number", "unknown")

                if is_first:
                    is_first = False
                else:
                    dedup_reused_total += 1
                    print(f"  [DEDUP-REUSE] {cred} → using cached result from dedup key: {key} | {search.get('url', 'N/A')}")

                output = {
                    "id": cred,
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
                }
                f.write(json.dumps(output) + "\n")
                stats[classification] += 1

                # Build CSV row: all input data + base_url + 3 urls (each with its base) + classification + LLM response
                csv_row = {col: rec.get(col, "") for col in input_columns}
                csv_row["source"] = source
                csv_row["contact_page_state"] = search.get("contact_state", "")
                csv_row["google_business_url"] = search.get("google_business_url", "")
                
                u1 = all_urls[0] if len(all_urls) > 0 else ""
                u2 = all_urls[1] if len(all_urls) > 1 else ""
                u3 = all_urls[2] if len(all_urls) > 2 else ""
                # Snippet-based URL + classification only for organic /search path (no Google Places URL)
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
                csv_rows.append(csv_row)

    # Split rows into 4 CSVs: <input_basename>_<commercial|residential|none|both>.csv
    input_dir = os.path.dirname(os.path.abspath(FILE_TO_PROCESS))
    out_dir = input_dir if input_dir else "."
    input_stem = os.path.splitext(os.path.basename(FILE_TO_PROCESS))[0]
    bucket_rows: dict[str, list] = defaultdict(list)
    for row in csv_rows:
        bucket_rows[output_csv_bucket(row)].append(row)

    csv_paths = {}
    for bucket in ("commercial", "residential", "none", "both"):
        csv_paths[bucket] = os.path.join(out_dir, f"{input_stem}_{bucket}.csv")
        path = csv_paths[bucket]
        # One open per bucket per run (not per row). Append so prior runs keep their rows.
        need_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_columns, extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerows(bucket_rows[bucket])

    # Summary
    total = sum(stats.values())
    print(f"\n{'='*50}")
    print(f"  COMPLETE: {total} records written to {OUTPUT_FILE}")
    print(f"  CSV outputs (by classification routing):")
    for bucket in ("commercial", "residential", "none", "both"):
        n = len(bucket_rows[bucket])
        print(f"    {n:>5} → {csv_paths[bucket]}")
    print(f"  Serper API calls made: {len(unique_keys)}")
    print(f"  Dedup reuses: {dedup_reused_total} records used cached results")
    print(f"  Estimated Serper cost: ${len(unique_keys) * 1.0 / 1000:.2f}")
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