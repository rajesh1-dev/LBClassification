"""
National / franchise residential brokerage brand hints.

Same normalization as ``national_commercial_cre_brands`` (DBA + Entity Name). Uses
substring/token rules so names need not match character-for-character.

Pipeline order: global cache → **national commercial** → **this module** → Colorado
residential list → Serper. That way ``Coldwell Banker Commercial`` and
``Keller Williams Commercial`` stay commercial; plain ``Coldwell Banker`` / ``Keller Williams``
can match here.

Every national residential match requires **no whole-word ``commercial``** in the combined
DBA/Entity haystack (token-based, so ``noncommercial`` does not count as commercial).
"""

from __future__ import annotations

from typing import Callable

from national_commercial_cre_brands import normalize_for_brand_match


def _haystack_from_records(records: list[dict]) -> str:
    parts: list[str] = []
    for rec in records:
        for key in ("DBA", "Entity Name"):
            parts.append(normalize_for_brand_match(rec.get(key, "") or ""))
    return " ".join(p for p in parts if p).strip()


def _padded(h: str) -> str:
    if not h:
        return ""
    return f" {h} "


def _all_tokens_present(h: str, tokens: tuple[str, ...]) -> bool:
    ts = set(h.split())
    return all(t in ts for t in tokens)


def _no_commercial_word(h: str) -> bool:
    """
    True if haystack should allow national *residential* franchise matching.
    Uses the word token ``commercial`` (not substring ``in h``), so ``noncommercial``
    is not treated as commercial.
    """
    return "commercial" not in set(h.split())


def _re_max_style(h: str) -> bool:
    """
    RE/MAX franchise spellings after ``normalize_for_brand_match``:

    - **REMAX** / **Remax** → single token ``remax``
    - **Re/Max** / **RE/MAX** → ``/`` becomes a space → tokens ``re``, ``max`` (spaces
      stripped, so ``re max`` also yields contiguous ``remax`` in the compact form)
    """
    if not h:
        return False
    ts = set(h.split())
    if "remax" in ts:
        return True
    compact = h.replace(" ", "")
    if "remax" in compact:
        return True
    return _all_tokens_present(h, ("re", "max"))


def _has_real_estate_cue(h: str) -> bool:
    if "realty" in h or "realtor" in h or "realtors" in h:
        return True
    if "brokerage" in h or "properties" in h or "homes" in h:
        return True
    if _all_tokens_present(h, ("real", "estate")):
        return True
    return False


def _build_matchers() -> tuple[tuple[str, Callable[[str, str], bool]], ...]:
    def m(
        fn: Callable[[str, str], bool],
    ) -> Callable[[str, str], bool]:
        return fn

    return (
        (
            "keller_williams",
            m(
                lambda h, ph: _all_tokens_present(h, ("keller", "williams"))
            ),
        ),
        ("remax", m(lambda h, ph: _re_max_style(h))),
        (
            "coldwell_banker",
            m(
                lambda h, ph: _all_tokens_present(h, ("coldwell", "banker"))
            ),
        ),
        (
            "berkshire_hathaway_homeservices",
            m(
                lambda h, ph: _all_tokens_present(h, ("berkshire", "hathaway"))
                and (
                    "homeservices" in h.replace(" ", "")
                    or _all_tokens_present(h, ("home", "services"))
                )
            ),
        ),
        (
            "century_21",
            m(
                lambda h, ph: _all_tokens_present(h, ("century", "21"))
                or "century21" in h.replace(" ", "")
            ),
        ),
        (
            "exp_realty",
            m(
                lambda h, ph: "exp" in set(h.split())
                and _has_real_estate_cue(h)
            ),
        ),
        (
            "compass",
            m(
                lambda h, ph: "compass" in set(h.split()) and _has_real_estate_cue(h)
            ),
        ),
        (
            "douglas_elliman",
            m(lambda h, ph: _all_tokens_present(h, ("douglas", "elliman"))),
        ),
        (
            "sothebys",
            m(
                lambda h, ph: "sotheby" in h
                and (
                    "international" in h
                    or "realty" in h
                    or "realtor" in h
                    or _all_tokens_present(h, ("real", "estate"))
                )
            ),
        ),
        (
            "corcoran",
            m(
                lambda h, ph: "corcoran" in h
                and (
                    "group" in h
                    or _has_real_estate_cue(h)
                )
            ),
        ),
        (
            "christies",
            m(
                lambda h, ph: ("christie" in h or "christies" in h)
                and (
                    "international" in h
                    or _has_real_estate_cue(h)
                )
            ),
        ),
        ("redfin", m(lambda h, ph: "redfin" in h)),
        ("opendoor", m(lambda h, ph: "opendoor" in h)),
        (
            "zillow",
            m(
                lambda h, ph: "zillow" in h
                and (
                    "premier" in h
                    or "agent" in h
                    or _has_real_estate_cue(h)
                )
            ),
        ),
        (
            "side",
            m(
                lambda h, ph: ("side" in set(h.split()))
                and _has_real_estate_cue(h)
            ),
        ),
        (
            "real_brokerage",
            m(
                lambda h, ph: (" real brokerage " in ph)
                or _all_tokens_present(h, ("the", "real", "brokerage"))
                or "therealbrokerage" in h.replace(" ", "")
            ),
        ),
        (
            "long_foster",
            m(lambda h, ph: _all_tokens_present(h, ("long", "foster"))),
        ),
        (
            "howard_hanna",
            m(lambda h, ph: _all_tokens_present(h, ("howard", "hanna"))),
        ),
        ("weichert", m(lambda h, ph: "weichert" in h)),
        (
            "john_l_scott",
            m(
                lambda h, ph: _all_tokens_present(h, ("john", "scott"))
                and _has_real_estate_cue(h)
            ),
        ),
        (
            "ebby_halliday",
            m(lambda h, ph: _all_tokens_present(h, ("ebby", "halliday"))),
        ),
    )


NATIONAL_RESIDENTIAL_BRAND_MATCHERS: tuple[
    tuple[str, Callable[[str, str], bool]], ...
] = _build_matchers()


def match_national_residential_brand(records: list[dict]) -> str | None:
    h = _haystack_from_records(records)
    if not h:
        return None
    if not _no_commercial_word(h):
        return None
    ph = _padded(h)
    for brand_id, fn in NATIONAL_RESIDENTIAL_BRAND_MATCHERS:
        try:
            if fn(h, ph):
                return brand_id
        except Exception:
            continue
    return None


def any_national_residential_brand(records: list[dict]) -> bool:
    return match_national_residential_brand(records) is not None


def preset_national_residential_search_result(key: str, query: dict, brand_id: str) -> dict:
    search_name = (query.get("dba") or "").strip() or (query.get("entity_name") or "").strip()
    return {
        "key": key,
        "search_name": search_name,
        "url": "Not Found",
        "all_urls": [],
        "filtered_out": [],
        "snippets": [],
        "classification": "Residential",
        "source": f"national_residential_brand:{brand_id}",
        "google_business_classification": "",
        "google_business_url": None,
        "contact_state": "",
        "llm_result": {
            "classification": "residential",
            "confidence": "high",
            "reasoning": f"Matched national residential brand preset ({brand_id}); no Serper/LLM.",
        },
    }
