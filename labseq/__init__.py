"""IBlabSeq: point-and-click analysis of processed sequencing data."""

__version__ = "0.10.1"

# Filled in by the build (packaging/stamp_build.py writes labseq/_build.py); empty when run from source.
try:
    from labseq._build import BUILD as _BUILD  # type: ignore[import-not-found]
except ImportError:  # running from a source checkout
    _BUILD = {}

BUILD: dict = {"number": 0, "date": "", "commit": "", "channel": "source", **_BUILD}


def version_label(short: bool = False) -> str:
    """'0.2.0 build 57 · 16 Dec 2026 · a1b2c3d' (or '0.2.0 (from source)')."""
    if not BUILD.get("number"):
        return f"{__version__} (from source)" if not short else __version__
    if short:
        return f"{__version__} build {BUILD['number']}"
    parts = [f"{__version__} build {BUILD['number']}", BUILD.get("date", ""), BUILD.get("commit", "")]
    if BUILD.get("channel") == "beta":
        parts.append("beta")
    return " · ".join(p for p in parts if p)


def version_tuple() -> tuple[int, ...]:
    """(major, minor, patch, build) for comparing with releases."""
    import re

    nums = tuple(int(x) for x in re.findall(r"\d+", __version__)[:3])
    return nums + (int(BUILD.get("number") or 0),)
