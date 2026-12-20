
import ipaddress
import math
from collections import Counter
from urllib.parse import urlsplit, unquote


SUSPICIOUS_WORDS = [
    "login", "verify", "account", "secure",
    "update", "banking", "password", "signin",
    "confirm", "wallet", "suspend", "paypal"
]

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "dot_count",
    "hyphen_count",
    "at_count",
    "question_count",
    "equal_count",
    "ampersand_count",
    "digit_count",
    "subdomain_count",
    "https_used",
    "ip_address_used",
    "suspicious_word_count",
    "percent_count",
    "hostname_entropy",
]


def calculate_entropy(text):
    if not text:
        return 0.0

    counts = Counter(text)
    length = len(text)

    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def extract_features(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    url = url.strip()

    parsed = urlsplit(
        url if "://" in url else "//" + url
    )

    try:
        hostname = parsed.hostname or ""
    except ValueError:
        raise ValueError("Invalid URL hostname.")

    if not hostname:
        raise ValueError("URL must contain a hostname.")

    decoded_url = unquote(url).lower()

    try:
        ipaddress.ip_address(hostname)
        ip_address_used = 1
    except ValueError:
        ip_address_used = 0

    hostname_parts = hostname.lower().split(".")

    # Ignore the conventional www prefix.
    if hostname_parts[0] == "www":
        hostname_parts = hostname_parts[1:]

    suspicious_word_count = sum(
        decoded_url.count(word) for word in SUSPICIOUS_WORDS
    )

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(parsed.path),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "at_count": url.count("@"),
        "question_count": url.count("?"),
        "equal_count": url.count("="),
        "ampersand_count": url.count("&"),
        "digit_count": sum(c.isdigit() for c in url),
        "subdomain_count": max(0, len(hostname_parts) - 2),
        "https_used": int(parsed.scheme.lower() == "https"),
        "ip_address_used": ip_address_used,
        "suspicious_word_count": suspicious_word_count,
        "percent_count": url.count("%"),
        "hostname_entropy": calculate_entropy(hostname),
    }

    return features
