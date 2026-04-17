"""
National / franchise commercial CRE brand hints.

DBA and Entity Name rarely match a canonical string exactly. We normalize (lowercase,
punctuation → spaces, collapse whitespace) and match using:

- **Distinctive substrings** padded with spaces so short tokens like ``nai`` are whole-word.
- **Aliases** (e.g. JLL ↔ jones + lasalle, SVN ↔ sperry van ness).
- **Multi-token brands** require every listed token to appear (order-independent).

Check **DBA** and **Entity Name** from all rows in a dedup group. Plug in **before**
Serper/LLM (same idea as ``colorado_residential_dba``), after global cache.

Order in the pipeline: cache → **this module** → national residential brands → Colorado list → Serper.
"""

from __future__ import annotations

import re
from typing import Callable

# --- normalization ---


def _clean_scalar(s: object) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    if not t or t.lower() in ("nan", "none", "nat"):
        return ""
    return t


def normalize_for_brand_match(s: str) -> str:
    """Lowercase; non-alphanumeric (except &) → space; & → space; collapse whitespace."""
    t = _clean_scalar(s).lower()
    t = re.sub(r"[^\w\s&]", " ", t)
    t = t.replace("&", " ")
    return " ".join(t.split())


def _haystack_from_records(records: list[dict]) -> str:
    parts: list[str] = []
    for rec in records:
        for key in ("DBA", "Entity Name"):
            parts.append(normalize_for_brand_match(rec.get(key, "") or ""))
    return " ".join(p for p in parts if p).strip()


def _padded(h: str) -> str:
    """Whole-word-ish substring checks for short acronyms."""
    if not h:
        return ""
    return f" {h} "


# --- rules: (brand_id, matcher) ---


def _all_tokens_present(h: str, tokens: tuple[str, ...]) -> bool:
    ts = set(h.split())
    return all(t in ts for t in tokens)


def _all_substrings_present(ph: str, subs: tuple[str, ...]) -> bool:
    return all(f" {s} " in ph for s in subs)


def _build_matchers() -> tuple[tuple[str, Callable[[str, str], bool]], ...]:
    """
    Each matcher(haystack, padded) returns True if this brand matches.
    ``haystack`` is normalized; ``padded`` is ``_padded(haystack)``.
    """

    def m(
        fn: Callable[[str, str], bool],
    ) -> Callable[[str, str], bool]:
        return fn

    return (
        ("cbre", m(lambda h, ph: _all_substrings_present(ph, ("cbre",)))),
        (
            "jll",
            m(
                lambda h, ph: _all_substrings_present(ph, ("jll",))
                or (_all_tokens_present(h, ("jones", "lasalle")))
                or (_all_tokens_present(h, ("jones", "lang", "lasalle")))
            ),
        ),
        (
            "cushman_wakefield",
            m(lambda h, ph: _all_tokens_present(h, ("cushman", "wakefield"))),
        ),
        ("colliers", m(lambda h, ph: "colliers" in h)),
        ("newmark", m(lambda h, ph: "newmark" in h)),
        ("savills", m(lambda h, ph: "savills" in h)),
        (
            "knight_frank",
            m(lambda h, ph: _all_tokens_present(h, ("knight", "frank"))),
        ),
        (
            "avison_young",
            m(lambda h, ph: _all_tokens_present(h, ("avison", "young"))),
        ),
        (
            "nai_global",
            m(lambda h, ph: _all_tokens_present(h, ("nai", "global"))),
        ),
        (
            "eastdil_secured",
            m(lambda h, ph: _all_tokens_present(h, ("eastdil", "secured"))),
        ),
        (
            "marcus_millichap",
            m(lambda h, ph: _all_tokens_present(h, ("marcus", "millichap"))),
        ),
        ("berkadia", m(lambda h, ph: "berkadia" in h)),
        ("transwestern", m(lambda h, ph: "transwestern" in h)),
        (
            "lee_associates",
            m(
                lambda h, ph: _all_tokens_present(h, ("lee", "associates"))
                and (
                    "commercial" in h
                    or "cre" in h.split()
                    or _all_tokens_present(h, ("real", "estate"))
                    or "realty" in h
                    or "properties" in h
                )
            ),
        ),
        (
            "kidder_mathews",
            m(lambda h, ph: _all_tokens_present(h, ("kidder", "mathews"))),
        ),
        (
            "svn",
            m(
                lambda h, ph: _all_substrings_present(ph, ("svn",))
                or _all_tokens_present(h, ("sperry", "van", "ness"))
            ),
        ),
        (
            "kw_commercial",
            m(
                lambda h, ph: (
                    _all_tokens_present(h, ("keller", "williams"))
                    and ("commercial" in h)
                )
                or (_all_tokens_present(h, ("kw", "commercial")))
            ),
        ),
        (
            "coldwell_banker_commercial",
            m(
                lambda h, ph: _all_tokens_present(h, ("coldwell", "banker"))
                and ("commercial" in h)
            ),
        ),
        (
            "cbc_advisors",
            m(lambda h, ph: _all_tokens_present(h, ("cbc", "advisors"))),
        ),
        (
            "exp_commercial",
            m(
                lambda h, ph: "exp" in set(h.split())
                and ("commercial" in h)
            ),
        ),
        (
            "stream_realty_partners",
            m(
                lambda h, ph: "stream" in h
                and "realty" in h
                and "partners" in h
            ),
        ),
        (
            "edge_realty_partners",
            m(
                lambda h, ph: "edge" in h
                and "realty" in h
                and "partners" in h
            ),
        ),
        ("voit", m(lambda h, ph: "voit" in h)),
        (
            "klabin",
            m(lambda h, ph: "klabin" in h),
        ),
        (
            "mid_america_real_estate",
            m(
                lambda h, ph: _all_tokens_present(h, ("mid", "america"))
                and (
                    _all_tokens_present(h, ("real", "estate"))
                    or "realty" in h
                )
            ),
        ),
        (
            "ripco",
            m(lambda h, ph: "ripco" in h),
        ),
        (
            "meridian_capital",
            m(
                lambda h, ph: "meridian" in h
                and ("capital" in h or "mortgage" in h)
            ),
        ),
        # Bare "NAI" only with a CRE-ish cue (avoid random "NAI" tokens).
        (
            "nai",
            m(
                lambda h, ph: _all_substrings_present(ph, ("nai",))
                and (
                    "commercial" in h
                    or "capital" in h
                    or "properties" in h
                    or "partners" in h
                    or _all_tokens_present(h, ("real", "estate"))
                    or "realty" in h
                )
            ),
        ),
    )


NATIONAL_COMMERCIAL_BRAND_MATCHERS: tuple[tuple[str, Callable[[str, str], bool]], ...] = (
    _build_matchers()
)


def match_national_commercial_brand(records: list[dict]) -> str | None:
    """
    If DBA/Entity Name text matches a known national CRE brand (fuzzy rules above),
    return the brand id; else None.
    """
    h = _haystack_from_records(records)
    if not h:
        return None
    ph = _padded(h)
    for brand_id, fn in NATIONAL_COMMERCIAL_BRAND_MATCHERS:
        try:
            if fn(h, ph):
                return brand_id
        except Exception:
            continue
    return None


def any_national_commercial_brand(records: list[dict]) -> bool:
    return match_national_commercial_brand(records) is not None


def preset_national_commercial_search_result(key: str, query: dict, brand_id: str) -> dict:
    """Synthetic Serper+LLM result: Commercial, no URL, no API calls."""
    search_name = (query.get("dba") or "").strip() or (query.get("entity_name") or "").strip()
    return {
        "key": key,
        "search_name": search_name,
        "url": "Not Found",
        "all_urls": [],
        "filtered_out": [],
        "snippets": [],
        "classification": "Commercial",
        "source": f"national_cre_brand:{brand_id}",
        "google_business_classification": "",
        "google_business_url": None,
        "contact_state": "",
        "llm_result": {
            "classification": "commercial",
            "confidence": "high",
            "reasoning": f"Matched national CRE brand preset ({brand_id}); no Serper/LLM.",
        },
    }
