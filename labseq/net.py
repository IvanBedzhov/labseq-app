"""HTTPS from the app. The packaged app has no system certificate store (macOS Python builds look for
OpenSSL's own, which is empty), so every download verifies servers against certifi's CA bundle."""

from __future__ import annotations

import os
import ssl
import urllib.request
from functools import lru_cache

USER_AGENT = "IBlabSeq (bioinformatics desktop app)"


def ca_file() -> str | None:
    try:
        import certifi

        return certifi.where()
    except Exception:  # noqa: BLE001 - fall back to the system store
        return None


@lru_cache(maxsize=1)
def context() -> ssl.SSLContext:
    """An SSL context that trusts certifi's CA bundle (and the system's, where there is one)."""
    ctx = ssl.create_default_context()
    f = ca_file()
    if f and os.path.exists(f):
        ctx.load_verify_locations(cafile=f)
    return ctx


def use_certifi_everywhere() -> None:
    """Point OpenSSL-based libraries (urllib, requests, Rust/C extensions reading SSL_CERT_FILE) at certifi."""
    f = ca_file()
    if not f or not os.path.exists(f):
        return
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        cur = os.environ.get(var)
        if not cur or not os.path.exists(cur):
            os.environ[var] = f


def urlopen(url_or_request, timeout: float = 30):
    """``urllib.request.urlopen`` with the certifi context."""
    if isinstance(url_or_request, str):
        url_or_request = urllib.request.Request(url_or_request, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(url_or_request, timeout=timeout, context=context())  # noqa: S310
