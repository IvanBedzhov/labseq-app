"""Tell the user when a newer IBlabSeq is on GitHub. Checked at most once a day in the background (2 s timeout);
nothing but the public releases list is requested. Off with Settings > "Check for updates"."""

from __future__ import annotations

import os
import re
import threading
import time

from labseq import __version__, settings

REPO = "IvanBedzhov/labseq-app"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
DAY = 24 * 3600
_lock = threading.Lock()


def parse(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in nums[:3]) if nums else ()


def newer(latest: str, current: str = __version__) -> bool:
    a, b = parse(latest), parse(current)
    return bool(a) and bool(b) and a > b


def _fetch() -> None:
    try:
        import requests

        r = requests.get(API, timeout=2, headers={"Accept": "application/vnd.github+json",
                                                   "User-Agent": "IBlabSeq update check"})
        tag = r.json().get("tag_name", "") if r.ok else ""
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
