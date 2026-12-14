"""File locations that work both from source and from a PyInstaller bundle."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def package_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "labseq"
    return Path(__file__).resolve().parent


def data_dir() -> Path:
    return package_dir() / "data"


def user_dir() -> Path:
    """Per-user folder for caches (downloaded gene sets) and settings."""
    base = os.environ.get("LABSEQ_HOME")
    p = Path(base) if base else Path.home() / ".labseq"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(name: str) -> Path:
    p = user_dir() / "cache" / name
    p.mkdir(parents=True, exist_ok=True)
    return p
