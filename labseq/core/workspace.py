"""Everything the user has loaded or computed in the current session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from labseq.core.io import CountData
from labseq.style import FigureStyle


@dataclass
class ReportItem:
    section: str
    title: str
    figure: Any = None  # plotly Figure
    static: Callable[[], Any] | None = None  # returns a matplotlib Figure
    table: pd.DataFrame | None = None
    text: str = ""
    added: datetime = field(default_factory=datetime.now)


@dataclass
class Workspace:
    """Shared state. Modules read inputs from here and write results back.

    Result stores are plain dicts keyed by a human-readable name so any module
    (including third-party plugins) can discover what is available.
    """

    project_name: str = "My analysis"
    counts: CountData | None = None
    samples: pd.DataFrame | None = None
    results: dict[str, dict[str, Any]] = field(default_factory=dict)  # kind -> name -> object
    report: dict[str, ReportItem] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    style: FigureStyle = field(default_factory=FigureStyle)

    # ------------------------------------------------------------- data kinds
    def has(self, kind: str) -> bool:
        if kind == "counts":
            return self.counts is not None
        if kind == "samples":
            return self.samples is not None and self.samples.shape[1] > 0
        return bool(self.results.get(kind))

    def store(self, kind: str) -> dict[str, Any]:
        return self.results.setdefault(kind, {})

    def put(self, kind: str, name: str, obj: Any) -> None:
        self.store(kind)[name] = obj
        self.note(f"{kind}: {name}")

    def note(self, msg: str) -> None:
        self.log.append(f"{datetime.now():%Y-%m-%d %H:%M} {msg}")

    def set_data(self, counts: CountData | None, samples: pd.DataFrame | None) -> None:
        """New input data invalidates every downstream result."""
        self.counts = counts
        self.samples = samples
        saved_lists = self.results.get("genelists", {})
        self.results.clear()
        if saved_lists:  # typed / pasted gene lists are still useful with new data
            self.results["genelists"] = saved_lists
        self.cache.clear()
        self.report.clear()
        if counts is not None:
            self.note(f"loaded counts: {counts.source} ({counts.counts.shape[0]} genes x {counts.counts.shape[1]} samples)")

    def set_samples(self, samples: pd.DataFrame) -> None:
        self.samples = samples
        for k in [k for k in self.cache if k.startswith("qc")]:
            del self.cache[k]

    def add_to_report(self, key: str, item: ReportItem) -> None:
        self.report[key] = item

    def factor_levels(self) -> list[str]:
        """All group levels in the sample sheet, column by column (used to fix colours per group)."""
        out: list[str] = []
        for c in self.factor_columns():
            out += sorted(v for v in self.samples[c].astype(str).unique() if v not in ("", "nan"))
        return out

    def factor_columns(self) -> list[str]:
        """Sample-sheet columns with 2+ distinct non-empty values."""
        if self.samples is None:
            return []
        out = []
        for c in self.samples.columns:
            v = self.samples[c].astype(str)
            v = v[(v != "") & (v != "nan")]
            if v.nunique() >= 2:
                out.append(c)
        return out
