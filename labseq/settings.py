"""Personal app settings kept between sessions (``~/.labseq/settings.json``): the colour theme."""

from __future__ import annotations

import json
from typing import Any

from labseq.paths import user_dir

APP_NAME = "IBlabSeq"
DEFAULTS: dict[str, Any] = {"theme": "panelduo"}  # = style.DEFAULT_THEME


def _file():
    return user_dir() / "settings.json"


def load() -> dict[str, Any]:
    try:
        data = json.loads(_file().read_text())
        return {**DEFAULTS, **(data if isinstance(data, dict) else {})}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save(**changes: Any) -> dict[str, Any]:
    data = {**load(), **changes}
    try:
        _file().write_text(json.dumps(data, indent=1))
    except OSError:
        pass
    return data
