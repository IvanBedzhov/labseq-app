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
    kind: str = ""  # plot kind (labseq.style.PLOT_KINDS), for its appearance settings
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
    excluded: set[str] = field(default_factory=set)  # samples left out of QC and new analyses
    ui: dict[str, Any] = field(default_factory=dict)  # page state worth keeping (e.g. the open figure)
    chrom: dict[str, Any] = field(default_factory=dict)  # assay (chip / cutrun / atac) -> ChromData
    assay: str = "rna"  # the assay the pages show: rna / chip / cutrun / atac

    # ------------------------------------------------------------- chromatin
    def chrom_data(self, assay: str | None = None):
        return self.chrom.get(assay or self.assay)

    def chrom_kind(self, kind: str, assay: str | None = None) -> str:
        """Result-store name for a chromatin result kind of one assay (e.g. ``cde@atac``)."""
        return f"{kind}@{assay or self.assay}"

    def set_chrom(self, assay: str, data) -> None:
        """New chromatin data for one assay: its earlier results are dropped, other assays are kept."""
        self.chrom[assay] = data
        for k in [k for k in self.results if k.endswith(f"@{assay}")]:
            del self.results[k]
        for k in [k for k in self.cache if k.startswith(f"chrom_{assay}_")]:
            del self.cache[k]
        for k in [k for k, v in self.report.items() if k.startswith(f"chrom_{assay}")]:
            del self.report[k]
        self.note(f"loaded {assay} data: {getattr(data, 'source', '')}")

    # ------------------------------------------------------------- data kinds
    def has(self, kind: str) -> bool:
        if kind == "counts":
            return self.counts is not None
        if kind == "samples":
            return self.samples is not None and self.samples.shape[1] > 0
        cd = self.chrom.get(self.assay)
        if kind == "chrom":
            return cd is not None
        if kind == "chrom_counts":
            return cd is not None and cd.counts is not None
        if kind == "chrom_bigwig":
            return cd is not None and bool(cd.bigwigs)
        if kind == "chrom_genes":
            return cd is not None and cd.genes is not None
        if kind in ("cde", "peaksets", "motifs", "great"):
            return bool(self.results.get(self.chrom_kind(kind)))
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
        self.excluded = set()
        # chromatin results (kind@assay) and typed / pasted gene lists are still useful with new data
        keep = {k: v for k, v in self.results.items() if k == "genelists" or "@" in k}
        self.results.clear()
        self.results.update(keep)
        for k in [k for k in self.cache if not k.startswith("chrom_")]:
            del self.cache[k]
        for k in [k for k in self.report if not k.startswith("chrom_")]:
            del self.report[k]
        if counts is not None:
            self.note(f"loaded counts: {counts.source} ({counts.counts.shape[0]} genes x {counts.counts.shape[1]} samples)")

    def set_samples(self, samples: pd.DataFrame) -> None:
        self.samples = samples
        for k in [k for k in self.cache if k.startswith("qc")]:
            del self.cache[k]

    # ------------------------------------------------------------ samples in use
    def active_counts(self) -> pd.DataFrame | None:
        """Counts without the excluded samples."""
        if self.counts is None:
            return None
        keep = [c for c in self.counts.counts.columns if c not in self.excluded]
        return self.counts.counts[keep]

    def active_samples(self) -> pd.DataFrame | None:
        if self.samples is None:
            return None
        return self.samples.loc[[i for i in self.samples.index if i not in self.excluded]]

    def set_excluded(self, samples: set[str]) -> None:
        """Leave samples out of QC and of comparisons run from now on (earlier results are kept)."""
        if set(samples) == self.excluded:
            return
        self.excluded = set(samples)
        for k in [k for k in self.cache if k.startswith(("qc", "norm"))]:
            del self.cache[k]
        self.note("excluded samples: " + (", ".join(sorted(samples)) or "none"))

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
