
import time
import requests
import pandas as pd
import xml.etree.ElementTree as ET

from pathlib import Path
from urllib.parse import urlsplit, urljoin

from src.prepare_v3 import make_group


SOURCES = {
    "Python Docs": "https://docs.python.org",
    "GitHub Docs": "https://docs.github.com",
    "MDN Web Docs": "https://developer.mozilla.org",
    "Microsoft Learn": "https://learn.microsoft.com",
    "NASA": "https://www.nasa.gov",
    "W3C": "https://www.w3.org",
    "Kubernetes Docs": "https://kubernetes.io",
    "PostgreSQL Docs": "https://www.postgresql.org",
}

OUTPUT_DIR = Path("data/candidate_v4")
OUTPUT_FILE = OUTPUT_DIR / "collected_urls_pending_review.csv"
EXISTING_DATASET = Path("data/prepared_v3/grouped_dataset.csv")

HEADERS = {
    "User-Agent": "AcademicResearchURLDataset/1.0"
}

TIMEOUT = 20
MAX_PAGES_PER_SOURCE = 300
MAX_SITEMAPS_PER_SOURCE = 100

EXCLUDED_PATH_PATTERNS = [
    "/previous-versions/",
    "/archive/",
]

def is_valid_page_url(url):
    parsed = urlsplit(url)

    if parsed.scheme.lower() != "https":
        return False

    if not parsed.hostname:
        return False

    path = parsed.path.lower()

    if path.endswith((".xml", ".xml.gz")):
        return False

    if any(pattern in path for pattern in EXCLUDED_PATH_PATTERNS):
        return False

    return True


def get_sitemap_locations(base_url, session):
    robots_url = urljoin(base_url, "/robots.txt")

    sitemap_urls = []

    # First, discover sitemap URLs through robots.txt.
    try:
        response = session.get(
            robots_url,
            timeout=TIMEOUT
        )
        response.raise_for_status()

        for line in response.text.splitlines():
            if line.lower().strip().startswith("sitemap:"):
                sitemap_url = line.split(":", 1)[1].strip()

                if sitemap_url:
                    sitemap_urls.append(sitemap_url)

    except requests.RequestException as error:
        print(f"Could not read robots.txt: {error}")

    # Try common sitemap locations if robots.txt does not list them.
    fallback_paths = [
        "/sitemap.xml",
        "/sitemap_index.xml",
        "/sitemap-index.xml",
        "/wp-sitemap.xml",
        "/sitemap/sitemap-index.xml",
    ]

    for path in fallback_paths:
        sitemap_urls.append(urljoin(base_url, path))

    # Remove duplicate sitemap addresses.
    return list(dict.fromkeys(sitemap_urls))


def read_sitemap(sitemap_url, session, visited, pages, source):
    if sitemap_url in visited:
        return

    if len(visited) >= MAX_SITEMAPS_PER_SOURCE:
        return

    visited.add(sitemap_url)

    try:
        response = session.get(
            sitemap_url,
            timeout=TIMEOUT
        )
        response.raise_for_status()

        root = ET.fromstring(response.content)

        root_type = root.tag.split("}")[-1].lower()

        locations = [
            element.text.strip()
            for element in root.iter()
            if element.tag.split("}")[-1].lower() == "loc"
            and element.text
        ]

        if root_type == "sitemapindex":
            for child_sitemap in locations:
                read_sitemap(
                    child_sitemap,
                    session,
                    visited,
                    pages,
                    source
                )

                if len(pages) >= MAX_PAGES_PER_SOURCE:
                    break

        elif root_type == "urlset":
            for url in locations:
                if is_valid_page_url(url):
                    pages.add(url)

                if len(pages) >= MAX_PAGES_PER_SOURCE:
                    break

    except Exception as error:
        print(f"Could not read sitemap {sitemap_url}: {error}")


def collect_source(source, base_url, session):
    print(f"\nDiscovering sitemaps: {source}")

    pages = set()
    visited = set()

    try:
        sitemap_urls = get_sitemap_locations(
            base_url,
            session
        )

        if not sitemap_urls:
            print("No sitemap directive found in robots.txt.")
            return []

        for sitemap_url in sitemap_urls:
            read_sitemap(
                sitemap_url,
                session,
                visited,
                pages,
                source
            )

            if len(pages) >= MAX_PAGES_PER_SOURCE:
                break

    except Exception as error:
        print(f"Source failed: {error}")

    print("Sitemaps visited:", len(visited))
    print("Actual page URLs collected:", len(pages))

    return [
        {
            "URL": url,
            "source": source,
            "review_status": "pending_review"
        }
        for url in sorted(pages)
    ]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original dataset groups...")

    existing = pd.read_csv(
        EXISTING_DATASET,
        usecols=["group"]
    )

    existing_groups = set(existing["group"].dropna())

    print("Existing groups:", len(existing_groups))

    session = requests.Session()
    session.headers.update(HEADERS)

    collected = []

    for source, base_url in SOURCES.items():
        collected.extend(
            collect_source(source, base_url, session)
        )
        time.sleep(1)

    if not collected:
        print("\nNo page URLs collected.")
        return

    df = pd.DataFrame(collected)
    df = df.drop_duplicates(subset=["URL"]).copy()

    print("\nGenerating group identifiers...")
    df["group"] = df["URL"].map(make_group)

    df["overlap_with_original"] = df["group"].isin(
        existing_groups
    )

    # Labels remain empty until manual verification.
    df["label"] = pd.NA

    print("\n--- FINAL COLLECTION SUMMARY ---")
    print("Actual page URLs:", len(df))
    print("Unique groups:", df["group"].nunique())

    print(
        "URLs in existing groups:",
        df["overlap_with_original"].sum()
    )

    print(
        "URLs in new groups:",
        (~df["overlap_with_original"]).sum()
    )

    print("\nNew domain groups:")
    print(
        df.loc[
            ~df["overlap_with_original"], "group"
        ].drop_duplicates().head(30).to_string(index=False)
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)
    print("All labels remain unassigned.")


if __name__ == "__main__":
    main()
