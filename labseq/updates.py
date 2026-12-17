"""Tell the user when a newer IBlabSeq is on GitHub. Checked at most once a day in the background (2 s timeout);
nothing but the public releases list is requested. Off with Settings > "Check for updates"."""

from __future__ import annotations

import os
import re
import threading
import time

from labseq import settings, version_tuple

REPO = "IvanBedzhov/labseq-app"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
API_ALL = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
PAGE = f"https://github.com/{REPO}/releases/latest"
PAGE_ALL = f"https://github.com/{REPO}/releases"
DAY = 24 * 3600
_lock = threading.Lock()


def parse(v: str) -> tuple[int, ...]:
    """'v0.2.0' -> (0, 2, 0); 'v0.2.0-beta.57' -> (0, 2, 0, 57)."""
    nums = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in nums[:4]) if nums else ()


def newer(latest: str, current: str | tuple[int, ...] | None = None) -> bool:
    """Is release ``latest`` newer than this app (version + build number)? A stable tag (no build number) is
    compared on the version only."""
    a = parse(latest)
    b = parse(current) if isinstance(current, str) else (current or version_tuple())
    if not a or not b:
        return False
    if len(a) <= 3:
        return a > b[:3]
    return a > (b + (0,))[:4]


def _fetch() -> None:
    try:
        import requests

        beta = settings.load().get("update_channel", "stable") == "beta"
        r = requests.get(API_ALL if beta else API, timeout=2,
                         headers={"Accept": "application/vnd.github+json", "User-Agent": "IBlabSeq update check"})
        tag = ""
        if r.ok:
            js = r.json()
            if beta:  # newest of all releases, pre-releases (beta builds) included
                tags = [x.get("tag_name", "") for x in js if not x.get("draft")]
                tag = max(tags, key=lambda t: parse(t) + (0,) * (4 - len(parse(t))), default="")
            else:
                tag = js.get("tag_name", "")
        settings.save(update_checked=time.time(), update_latest=tag)
    except Exception:  # noqa: BLE001 - offline: try again tomorrow
        settings.save(update_checked=time.time())


def check_in_background(force: bool = False) -> None:
    if os.environ.get("LABSEQ_STRICT") and not force:  # tests: no network
        return
    s = settings.load()
    if not s.get("check_updates", True) and not force:
        return
    if not force and time.time() - float(s.get("update_checked", 0) or 0) < DAY:
        return
    if _lock.acquire(blocking=False):
        def run():
            try:
                _fetch()
            finally:
                _lock.release()

        threading.Thread(target=run, daemon=True).start()


def available() -> str:
    """The newer version's tag, or ''."""
    s = settings.load()
    tag = s.get("update_latest", "")
    if not s.get("check_updates", True) or not tag or tag == s.get("update_dismissed"):
        return ""
    return tag if newer(tag) else ""
