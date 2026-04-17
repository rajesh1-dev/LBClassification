"""Parse U.S. state from contact-page text (full names, comma+ZIP patterns, safe abbrevs)."""

import re

US_ABBREV_TO_FULL = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia",
}

_US_FULL_NAMES = sorted(set(US_ABBREV_TO_FULL.values()), key=len, reverse=True)

_STANDALONE_ABBREV_DENY = frozenset({
    "IN", "OR", "ME", "OK", "HI", "IT", "IS", "AS", "AT", "IF", "OF", "NO", "SO",
    "TO", "DO", "GO", "ON", "BY", "MY", "HE", "WE", "US", "AM", "PM", "BE", "UP",
    "ID", "LA",
})


def parse_state_from_contact_text(text: str) -> str:
    """Return canonical U.S. state name if found in contact-page text; else empty string.

    Uses address-like patterns first; then full state names (case-insensitive); then
    standalone 2-letter codes like \\bGA\\b (case-insensitive), but not ambiguous words
    like "in" -> IN (Indiana).
    """
    if not text or not str(text).strip():
        return ""
    t = str(text)
    upper = re.sub(r"\s+", " ", t.upper())

    zip_hits = re.findall(r"\b([A-Z]{2})\s+\d{5}\b", upper)
    if zip_hits:
        abbr = zip_hits[-1]
        if abbr in US_ABBREV_TO_FULL:
            return US_ABBREV_TO_FULL[abbr]

    comma_hits = re.findall(r",\s*([A-Z]{2})\b", upper)
    if comma_hits:
        abbr = comma_hits[-1]
        if abbr in US_ABBREV_TO_FULL:
            return US_ABBREV_TO_FULL[abbr]

    for name in _US_FULL_NAMES:
        if re.search(r"\b" + re.escape(name) + r"\b", t, re.IGNORECASE):
            return name

    standalone_hits = re.findall(r"\b([A-Z]{2})\b", upper)
    safe = [
        a for a in standalone_hits
        if a in US_ABBREV_TO_FULL and a not in _STANDALONE_ABBREV_DENY
    ]
    if safe:
        abbr = safe[-1]
        return US_ABBREV_TO_FULL[abbr]

    return ""
