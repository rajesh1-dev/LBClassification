"""URL helpers: noise filtering, geo scoring, base URL, URL-keyword classification."""

from urllib.parse import urlparse

NOISE_DOMAINS = [
    "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "zillow.com", "realtor.com", "redfin.com", "trulia.com", "apartments.com",
    "yelp.com", "bbb.org", "yellowpages.com", "mapquest.com",
    "bloomberg.com", "crunchbase.com", "glassdoor.com", "indeed.com",
    "youtube.com", "tiktok.com", "pinterest.com",
    "loopnet.com", "crexi.com", "costar.com",
    "wikipedia.org", "reddit.com", "quora.com",
    "google.com", "apple.com", "bing.com",
    "nextdoor.com", "angieslist.com", "homeadvisor.com",
    "manta.com", "dnb.com", "buzzfile.com", "coloproperty.com",
]

COMMERCIAL_URL_WORDS = [
    "commercial", "industrial", "office", "retail",
    "investment", "capital", "warehouse", "logistics",
]

RESIDENTIAL_URL_WORDS = [
    "residential", "homes", "house", "realty", "realtor",
    "housing", "condo", "townhome", "apartment",
]


def classify_from_urls(urls: list) -> str:
    """Fallback classification by checking URL strings for keywords."""
    combined = " ".join(urls).lower()

    comm_hits = sum(1 for w in COMMERCIAL_URL_WORDS if w in combined)
    res_hits = sum(1 for w in RESIDENTIAL_URL_WORDS if w in combined)

    if comm_hits > 0 and res_hits == 0:
        return "Commercial"
    if res_hits > 0 and comm_hits == 0:
        return "Residential"
    if comm_hits > 0 and res_hits > 0:
        return "Both"
    return "None"


def is_noise_url(url: str) -> bool:
    """Check if a URL belongs to a noise domain."""
    url_lower = url.lower()
    return any(domain in url_lower for domain in NOISE_DOMAINS)


def filter_urls(organic_results: list, city: str = "", state: str = "") -> list:
    """
    Remove noise domains, geo-score remaining results by city/state
    presence in snippet + title, and return sorted by geo relevance
    (preserving Google rank order within ties).
    """
    print(f"\n\nOrganic results urls before filtering: {organic_results}\n")
    scored = []
    for r in organic_results:
        link = r.get("link", "")
        if is_noise_url(link):
            continue

        text = (r.get("snippet", "") + " " + r.get("title", "")).lower()
        geo_score = 0
        if city and city.lower() in text:
            geo_score += 2
        if state and state.lower() in text:
            geo_score += 1

        scored.append((geo_score, r))

    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored]


def get_base_url(url: str) -> str:
    """Extract scheme + netloc (origin) from a URL."""
    if not url or not url.strip():
        return ""
    p = urlparse(url.strip())
    scheme = p.scheme or "https"
    netloc = p.netloc or ""
    return f"{scheme}://{netloc}" if netloc else ""
