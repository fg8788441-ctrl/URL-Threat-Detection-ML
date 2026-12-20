
import ipaddress
import re
import os
from html import unescape
from urllib.parse import urlsplit, parse_qs

import pandas as pd
import tldextract


DATASET_PATH = "data/phiusiil_dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_DIR = "data/prepared_v3"

RANDOM_STATE = 42

# Offline Public Suffix List extraction.
extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

# Platforms where different tenants may share one registered domain.
MULTI_TENANT_DOMAINS = {
    # Existing domains — keep these
    "aliyuncs.com",
    "fleek.co",
    "godaddysites.com",
    "myportfolio.com",
    "myqcloud.com",
    "webwave.dev",
    "weebly.com",
    "weeblysite.com",
    "windows.net",
    "xsph.ru",

    # Newly identified tenant-based domains
    "tw1.ru",
    "regruhosting.ru",
    "nowurl.fun",
    "start.page",
    "cannca.shop",
    "fbcode.co",
    "fburl.fun",
    "boxmode.io",
    "swtest.ru",
}
# URL shortener platforms.
SHORTENER_DOMAINS = {
    "tinyurl.com",
    "www.tinyurl.com",
    "bit.ly",
    "www.bit.ly",
    "is.gd",
    "www.is.gd",
}


def get_ipfs_id(host, path):
    # Path-based IPFS URLs.
    match = re.search(
        r"(?:^|/)ipfs/([^/]+)",
        path,
        re.IGNORECASE
    )

    if match:
        return match.group(1)

    # Subdomain-based IPFS URLs.
    host_parts = host.lower().split(".")

    if "ipfs" in host_parts:
        index = host_parts.index("ipfs")

        if index > 0:
            return host_parts[index - 1]

    return None


def get_google_resource_id(host, path):
    host = host.lower()

    if host != "docs.google.com" and host != "drive.google.com":
        return None

    # Google Forms.
    match = re.search(
        r"/forms/d/(?:e/)?([^/]+)",
        path,
        re.IGNORECASE
    )

    if match:
        return "GOOGLE_FORM:" + match.group(1)

    # Google Docs, Sheets, Slides and Drive files.
    match = re.search(
        r"/(file|document|spreadsheets|presentation)/d/(?:e/)?([^/]+)",
        path,
        re.IGNORECASE
    )

    if match:
        resource_type = match.group(1).lower()
        resource_id = match.group(2)

        return f"GOOGLE_RESOURCE:{resource_type}:{resource_id}"

    return None

def get_google_destination(host, parsed):
    """
    Extract the actual destination from Google redirect
    and account sign-in URLs.
    """

    host = host.lower()
    params = parse_qs(parsed.query, keep_blank_values=True)

    if host == "accounts.google.com":
        keys = ["continue", "followup"]

    elif host in {"google.com", "www.google.com"}:
        if parsed.path.lower() == "/url":
            keys = ["q", "url"]
        else:
            return None

    else:
        return None

    for key in keys:
        values = params.get(key, [])

        for value in values:
            destination = unescape(value).strip()

            try:
                destination_parsed = urlsplit(destination)

                if (
                    destination_parsed.scheme.lower() in {"http", "https"}
                    and destination_parsed.hostname
                ):
                    return destination

            except ValueError:
                continue

    return None


def get_google_site_group(host, path):
    """
    Group Google Sites URLs by their individual site identifiers.
    """

    if host not in {"sites.google.com", "www.sites.google.com"}:
        return None

    parts = [part for part in path.strip("/").split("/") if part]

    if len(parts) >= 2:
        # Standard Google Sites formats:
        # /view/site-id/
        # /site/site-id/
        if parts[0].lower() in {"view", "site"}:
            return "GOOGLE_SITE:" + parts[1].lower()

        # Custom Google Sites format:
        # /custom-domain/site-name/
        return "GOOGLE_SITE:" + parts[0].lower() + "/" + parts[1].lower()

    return None


def get_google_search_group(parsed):
    """
    Keep Google Search URLs separate from external destinations.
    """

    params = parse_qs(parsed.query, keep_blank_values=True)
    query = params.get("q", [""])[0].strip().lower()

    if query:
        return "GOOGLE_SEARCH:" + query

    return "GOOGLE_SEARCH:EMPTY"


def make_group(url, depth=0):
    url = str(url).strip()

    try:
        url = unescape(url)
        parsed = urlsplit(url)

        host = (parsed.hostname or "").lower()
        path = parsed.path or ""

        if not host:
            return "UNRESOLVED:" + url

        # Prevent excessive nested redirect processing.
        if depth > 5:
            return "UNRESOLVED:" + url

        # 1. Google redirect and account URLs.
        if host in {
            "google.com",
            "www.google.com",
            "accounts.google.com"
        }:
            destination = get_google_destination(host, parsed)

            if destination:
                return make_group(destination, depth + 1)

            # Google Search URLs without external destinations.
            if (
                host in {"google.com", "www.google.com"}
                and path.lower() == "/search"
            ):
                return get_google_search_group(parsed)

            return "GOOGLE_WRAPPER:" + host + ":" + path.lower()

        # 2. IPFS: path and subdomain formats.
        ipfs_id = get_ipfs_id(host, path)

        if ipfs_id:
            return "IPFS:" + ipfs_id

        # 3. Google Forms, Docs, Sheets and Drive resources.
        google_resource = get_google_resource_id(host, path)

        if google_resource:
            return google_resource

        # 4. Google Sites: group by individual site.
        google_site = get_google_site_group(host, path)

        if google_site:
            return google_site

        # 5. Google Cloud Storage: group by bucket.
        if host == "storage.cloud.google.com":
            bucket = path.strip("/").split("/")[0]

            if bucket:
                return "GCS_BUCKET:" + bucket.lower()

        # 6. Fleek storage: group by bucket identifier.
        if host in {"storageapi.fleek.co", "storageapi-stg.fleek.co"}:
            match = re.match(
                r"^/([0-9a-f-]+-bucket)(?:/|$)",
                path,
                re.IGNORECASE
            )

            if match:
                return "FLEEK_BUCKET:" + match.group(1).lower()

        # 7. URL shorteners: group by individual short-link code.
        if host in SHORTENER_DOMAINS:
            short_code = path.strip("/").split("/")[0]

            if short_code:
                return f"SHORTLINK:{host}:{short_code.lower()}"

        # 8. Amazon S3 path-style bucket grouping.
        if host == "s3.amazonaws.com":
            bucket = path.strip("/").split("/")[0]

            if bucket:
                return "S3_BUCKET:" + bucket.lower()

        # 9. IP addresses.
        try:
            ipaddress.ip_address(host)
            return "IP:" + host
        except ValueError:
            pass

        # 10. Registered domain extraction.
        result = extract_domain(url)
        registered_domain = result.top_domain_under_public_suffix

        # 11. Multi-tenant platforms: separate tenants by canonical hostname.
        if registered_domain in MULTI_TENANT_DOMAINS:
            tenant_host = host

            # Treat www.tenant.example and tenant.example as the same tenant.
            if tenant_host.startswith("www."):
                tenant_host = tenant_host[4:]

            return "HOST:" + tenant_host

        # 12. Hosting services without a registrable tenant domain.
        if not result.domain and result.suffix:
            return "HOST:" + host

        # 13. Ordinary websites.
        if registered_domain:
            return "DOMAIN:" + registered_domain

        return "UNRESOLVED:" + url

    except Exception:
        return "UNRESOLVED:" + url


def main():
    print("Loading dataset...")

    df = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "label"]
    ).drop_duplicates(subset="URL").copy()

    df = df.dropna(subset=["URL", "label"]).copy()

    # Keep original UCI labels in this preparation file:
    # 0 = Phishing, 1 = Legitimate.
    df["label"] = df["label"].astype(int)

    print("Dataset records:", len(df))

    print("\nGenerating group identifiers...")
    df["group"] = df["URL"].map(make_group)

    print("Unique groups:", df["group"].nunique())

    # Check groups containing both classes.
    group_label_counts = df.groupby("group")["label"].nunique()
    mixed_groups = group_label_counts[group_label_counts > 1]

    print("\n--- MIXED-LABEL GROUPS ---")
    print("Number of mixed-label groups:", len(mixed_groups))

    if len(mixed_groups):
        print(
            df[df["group"].isin(mixed_groups.index)]
            .groupby(["group", "label"])
            .size()
            .to_string()
        )

    # Show group sizes.
    group_sizes = df.groupby("group").size().sort_values(ascending=False)

    print("\n--- LARGEST GROUPS ---")
    print(group_sizes.head(15).to_string())

    print("\n--- LABEL DISTRIBUTION ---")
    print(df["label"].value_counts().sort_index().to_string())

    # Save grouping diagnostics before splitting.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df.to_csv(
        f"{OUTPUT_DIR}/grouped_dataset.csv",
        index=False
    )

    mixed_groups_df = df[df["group"].isin(mixed_groups.index)]

    mixed_groups_df.to_csv(
        f"{OUTPUT_DIR}/mixed_label_groups.csv",
        index=False
    )

    group_sizes.rename("url_count").to_csv(
        f"{OUTPUT_DIR}/group_sizes.csv"
    )

    print("\nGrouping diagnostics saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
