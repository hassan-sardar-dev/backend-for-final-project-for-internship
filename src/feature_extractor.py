
import math
import re

from collections import Counter
from urllib.parse import urlparse


TRUSTED = {
    "com", "org", "net", "edu",
    "gov", "mil", "int"
}


def extract_features(url):

    url = url.strip()

    p = urlparse(
        url if "://" in url else "//" + url
    )

    host = (p.hostname or "").lower()

    labels = host.split(".") if host else []

    tld = labels[-1] if labels else ""

    path = p.path or ""
    query = p.query or ""

    counts = Counter(url)
    n = len(url)

    entropy = (
        -sum(
            (c / n) * math.log2(c / n)
            for c in counts.values()
        )
        if n else 0
    )

    return [
        len(url),
        url.count("-"),
        sum(c.isdigit() for c in url),
        max(0, len(labels) - 2),
        1 if tld in TRUSTED else 0,
        1 if "://" in url else 0,
        sum(1 for c in url if not c.isalnum()),
        entropy,
        len([s for s in path.split("/") if s]),
        len(host),
        1 if re.match(
            r"^(\d{1,3}\.){3}\d{1,3}$", host
        ) else 0,
        1 if "@" in url else 0,
        1 if "//" in path else 0,
        len(tld),
        len([q for q in query.split("&") if q]) if query else 0,
        len(path)
    ]
