"""
About Us Page Scraper
Takes a URL, finds the About Us page, and extracts visible text.

Usage:
    pip install requests beautifulsoup4
    python scrape_about.py https://homesmart.com
    python scrape_about.py https://www.cbre.com --max-chars 3000
"""

import sys
import re
import argparse
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse


# Common About Us URL patterns to try
ABOUT_PATTERNS = [
    "/about",
    "/about-us",
    "/about-us/",
    "/about/",
    "/about.html",
    "/about-us.html",
    "/company",
    "/company/",
    "/who-we-are",
    "/who-we-are/",
    "/our-story",
    "/our-company",
]

# Common Contact page URL patterns to try
CONTACT_PATTERNS = [
    "/contact",
    "/contact/",
    "/contact-us",
    "/contact-us/",
    "/contact.html",
    "/contact-us.html",
    "/get-in-touch",
    "/reach-us",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def fetch_page(url: str, timeout: int = 15) -> tuple:
    """Fetch a page and return (soup, final_url) or (None, error)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code >= 400:
            return None, f"HTTP {resp.status_code}"
        soup = BeautifulSoup(resp.text, "html.parser")
        return soup, resp.url
    except requests.exceptions.RequestException as e:
        return None, str(e)


def extract_text(soup: BeautifulSoup, max_chars: int = 1500) -> str:
    """Extract visible text from a page, cleaned up."""
    # Remove script, style, nav, footer, header tags
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)

    # Clean up whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text[:max_chars]


def find_about_link(soup: BeautifulSoup, base_url: str) -> str | None:
    """Search the page for an About Us link."""
    about_keywords = ["about us", "about", "who we are", "our story", "our company", "company"]

    for link in soup.find_all("a", href=True):
        link_text = link.get_text(strip=True).lower()
        href_attr = str(link.get("href") or "")
        href = href_attr.lower()

        # Check link text
        for keyword in about_keywords:
            if keyword in link_text:
                return urljoin(base_url, href_attr)

        # Check href path
        for keyword in ["about", "who-we-are", "our-story", "our-company", "company"]:
            if keyword in href and "contact" not in href:
                return urljoin(base_url, href_attr)

    return None


def find_contact_link(soup: BeautifulSoup, base_url: str) -> str | None:
    """Search the page for a Contact link."""
    contact_keywords = [
        "contact us",
        "contact",
        "get in touch",
        "reach us",
        "locations",
    ]

    for link in soup.find_all("a", href=True):
        link_text = link.get_text(strip=True).lower()
        href_attr = str(link.get("href") or "")
        href = href_attr.lower()

        for keyword in contact_keywords:
            if keyword in link_text:
                return urljoin(base_url, href_attr)

        for keyword in ["contact", "get-in-touch", "reach-us", "location"]:
            if keyword in href and "about" not in href:
                return urljoin(base_url, href_attr)

    return None


def scrape_contact_page(url: str, max_chars: int = 1000) -> dict:
    """
    Find and scrape the site's Contact page; return up to max_chars (default 1000).

    Strategy:
      1. Fetch homepage
      2. Look for a Contact link
      3. If not found, try common /contact URL patterns
      4. If still not found, return empty contact_text with error note
    """
    parsed = urlparse(url)
    if not parsed.scheme:
        url = "https://" + url

    result = {
        "input_url": url,
        "contact_url": None,
        "method": None,
        "contact_text": "",
        "error": None,
    }

    print(f"  Fetching homepage for contact scrape: {url}")
    homepage_soup, final_url = fetch_page(url)
    if not homepage_soup:
        result["error"] = f"Could not fetch homepage: {final_url}"
        print(f"  ✗ {result['error']}")
        return result

    base_url = f"{urlparse(final_url).scheme}://{urlparse(final_url).netloc}"

    print(f"  Scanning homepage for Contact link...")
    contact_link = find_contact_link(homepage_soup, base_url)

    if contact_link:
        print(f"  Found contact link: {contact_link}")
        contact_soup, contact_final = fetch_page(contact_link)
        if contact_soup:
            contact_text = extract_text(contact_soup, max_chars)
            if contact_text:
                result["contact_url"] = contact_link
                result["method"] = "link_found"
                result["contact_text"] = contact_text
                print(f"  ✓ Scraped Contact page ({len(contact_text)} chars)")
                return result
            print(f"  ⚠ Contact page empty: {contact_final}")
        else:
            print(f"  ⚠ Could not fetch Contact link: {contact_final}")

    print(f"  Trying common Contact URL patterns...")
    for pattern in CONTACT_PATTERNS:
        test_url = base_url + pattern
        contact_soup, contact_final = fetch_page(test_url, timeout=10)
        if contact_soup:
            contact_text = extract_text(contact_soup, max_chars)
            if contact_text:
                result["contact_url"] = test_url
                result["method"] = f"pattern:{pattern}"
                result["contact_text"] = contact_text
                print(f"  ✓ Found Contact at {pattern} ({len(contact_text)} chars)")
                return result

    result["error"] = "No contact page found"
    print(f"  ⚠ No Contact page found")
    return result


def scrape_about_us(url: str, max_chars: int = 1500) -> dict:
    """
    Main function: find and scrape the About Us page for a given URL.

    Strategy:
      1. Fetch the homepage and extract its text
      2. Look for an About Us link in the page
      3. If found, fetch and extract that page
      4. If not found, try common URL patterns
      5. Return homepage text always + about text if found
    """
    # Normalize URL
    parsed = urlparse(url)
    if not parsed.scheme:
        url = "https://" + url
    base_url = f"{parsed.scheme or 'https'}://{parsed.netloc or url.split('/')[0]}"

    result = {
        "input_url": url,
        "about_url": None,
        "method": None,
        "homepage_text": "",
        "about_text": "",
        "text": "",
        "error": None,
    }

    # Step 1: Fetch homepage
    print(f"  Fetching homepage: {url}")
    homepage_soup, final_url = fetch_page(url)
    if not homepage_soup:
        result["error"] = f"Could not fetch homepage: {final_url}"
        print(f"  ✗ {result['error']}")
        return result

    base_url = f"{urlparse(final_url).scheme}://{urlparse(final_url).netloc}"

    # Always extract homepage text
    homepage_text = extract_text(homepage_soup, max_chars)
    result["homepage_text"] = homepage_text
    print(f"  ✓ Homepage text extracted ({len(homepage_text)} chars)")

    # Step 2: Look for About Us link in homepage
    print(f"  Scanning homepage for About Us link...")
    about_link = find_about_link(homepage_soup, base_url)

    if about_link:
        print(f"  Found link: {about_link}")
        about_soup, about_final = fetch_page(about_link)
        if about_soup:
            about_text = extract_text(about_soup, max_chars)
            if len(about_text) > 100:
                result["about_url"] = about_link
                result["method"] = "link_found"
                result["about_text"] = about_text
                result["text"] = f"HOMEPAGE:\n{homepage_text}\n\nABOUT PAGE:\n{about_text}"
                print(f"  ✓ Scraped About Us via link ({len(about_text)} chars)")
                return result
            else:
                print(f"  ⚠ About page too short ({len(about_text)} chars), trying patterns...")
        else:
            print(f"  ⚠ Could not fetch About link: {about_final}")

    # Step 3: Try common URL patterns
    print(f"  Trying common About Us URL patterns...")
    for pattern in ABOUT_PATTERNS:
        test_url = base_url + pattern
        about_soup, about_final = fetch_page(test_url, timeout=10)
        if about_soup:
            about_text = extract_text(about_soup, max_chars)
            if len(about_text) > 100:
                result["about_url"] = test_url
                result["method"] = f"pattern:{pattern}"
                result["about_text"] = about_text
                result["text"] = f"HOMEPAGE:\n{homepage_text}\n\nABOUT PAGE:\n{about_text}"
                print(f"  ✓ Found About Us at {pattern} ({len(about_text)} chars)")
                return result

    # Step 4: Fallback to homepage text only
    print(f"  ⚠ No About Us page found, using homepage text only")
    result["about_url"] = url
    result["method"] = "homepage_only"
    result["text"] = f"HOMEPAGE:\n{homepage_text}"
    print(f"  ✓ Using homepage text ({len(homepage_text)} chars)")
    return result


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Scrape About Us page from a URL")
    parser.add_argument("url", help="Website URL to scrape")
    parser.add_argument("--max-chars", type=int, default=2000, help="Max characters to extract")
    args = parser.parse_args()

    print(f"\n🔍 Scraping About Us for: {args.url}\n")
    result = scrape_about_us(args.url, max_chars=args.max_chars)

    print(f"\n{'='*60}")
    print(f"  URL:    {result['input_url']}")
    print(f"  About:  {result['about_url']}")
    print(f"  Method: {result['method']}")
    print(f"  Error:  {result['error']}")
    print(f"  Text:   {len(result['text'])} chars")
    print(f"{'='*60}")
    print(f"\n--- Extracted Text ---\n")
    print(result["text"])
    print()


if __name__ == "__main__":
    main()
