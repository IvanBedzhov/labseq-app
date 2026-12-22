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
    chrom: dict[str, Any] = field(default_factory=dict)  # dataset id (atac, atac-2, chip, ...) -> ChromData
    assay: str = "rna"  # the assay the pages show: rna / chip / cutrun / atac
    active: dict[str, str] = field(default_factory=dict)  # assay -> dataset id shown for it
    history: list[dict] = field(default_factory=list)  # every analysis run, with its settings (labseq.history)
    raw_counts: Any = None  # the counts before batch correction (CountData), to undo it
    rna_tracks: Any = None  # RNA-seq coverage / reads / junctions for the genome browser (labseq.core.rnatracks)
    te: dict[str, Any] = field(default_factory=dict)  # transposable elements: repeats source, TE counts (labseq.teui)

    # ------------------------------------------------------------- chromatin
    def datasets(self, assay: str | None = None) -> list[str]:
        """Dataset ids of one assay (all chromatin and methylation datasets when ``assay`` is "all"; single-cell data have no
        genome regions, so they are not among them)."""
        a = assay or self.assay
        if a == "all":
            return [k for k, v in self.chrom.items() if getattr(v, "assay", "") != "scrna"]
        return [k for k, v in self.chrom.items() if getattr(v, "assay", k.split("-")[0]) == a]

    def dataset_id(self, assay: str | None = None) -> str:
        """The dataset shown for an assay (its first one unless another was picked)."""
        a = assay or self.assay
        d = self.active.get(a)
        if d in self.chrom:
            return d
        ids = self.datasets(a)
        return ids[0] if ids else a

    def new_dataset_id(self, assay: str) -> str:
        if assay not in self.chrom:
            return assay
        n = 2
        while f"{assay}-{n}" in self.chrom:
            n += 1
        return f"{assay}-{n}"

    @staticmethod
    def describe(cd) -> str:
        """What a dataset holds, for its name: the user's name (or the example's), the groups compared, the marks
        (methylation) and 'example' for the bundled data, e.g. 'WGBS, liver vs forebrain (example)'."""
        from labseq.core.chromatin import ASSAY_SHORT

        a = getattr(cd, "assay", "")
        name = (getattr(cd, "label", "") or "").strip()
        if name and getattr(cd, "user_named", False):  # renamed by the user: their name only
            return name
        if name and ASSAY_SHORT.get(a, "").lower().startswith(name.lower()):
            name = ""
        smp = getattr(cd, "samples", None)
        groups = []
        if smp is not None and "group" in getattr(smp, "columns", []):
            groups = list(dict.fromkeys(smp["group"].astype(str)))
        ref, tgt = getattr(cd, "reference", None), getattr(cd, "target", None)
        if a == "scrna" and ref in groups and tgt in groups:  # as everywhere on the pages: the changed one first
            groups = [tgt, ref, *[g for g in groups if g not in (ref, tgt)]]
        what = " vs ".join(groups[:3]) + (f" + {len(groups) - 3} more" if len(groups) > 3 else "") if groups else ""
        if a == "meth" and smp is not None and "mark" in smp:
            marks = {"total": "5mC+5hmC", "5hmC": "5hmC", "5mC": "5mC"}
            mk = ", ".join(marks.get(m, m) for m in dict.fromkeys(smp["mark"].astype(str)))
            what = f"{what} ({mk})" if what else mk
        parts = [x for x in (name, what) if x]
        text = ", ".join(parts) or (str(getattr(cd, "source", "")) or "")[:40]
        if str(getattr(cd, "source", "")).startswith("Example"):
            text += " · example"
        return text

    def dataset_label(self, dsid: str) -> str:
        from labseq.core.chromatin import ASSAY_SHORT

        cd = self.chrom.get(dsid)
        a = getattr(cd, "assay", dsid.split("-")[0])
        text = self.describe(cd) if cd is not None else ""
        label = f"{ASSAY_SHORT.get(a, a)}: {text}" if text else ASSAY_SHORT.get(a, a)
        same = [d for d in self.datasets(a) if d != dsid and d in self.chrom
                and self.describe(self.chrom[d]) == text]
        if same:  # two datasets that read the same: number them so they can be told apart
            label += f" #{self.datasets(a).index(dsid) + 1}"
        return label

    @staticmethod
    def _fingerprint(data) -> tuple:
        smp = getattr(data, "samples", None)
        n = int(getattr(data, "n_cells", 0))
        for attr in ("cpg", "consensus", "counts"):
            v = getattr(data, attr, None)
            if v is not None and hasattr(v, "shape"):
                n = int(v.shape[0])
                break
        return (getattr(data, "assay", ""), str(getattr(data, "source", "")),
                tuple(map(str, smp.index)) if smp is not None else (), n)

    def same_data(self, data) -> str | None:
        """The dataset id that already holds the same data (same assay, source, samples and size), if any."""
        fp = self._fingerprint(data)
        for d, v in self.chrom.items():
            if self._fingerprint(v) == fp:
                return d
        return None

    def place(self, data, add: bool) -> tuple[str, bool]:
        """Store new chromatin / methylation data: as another dataset (``add``) or in place of the shown one.
        Loading the same data twice replaces the copy instead of adding it again. Returns (dataset id, was it
        already loaded)."""
        a = getattr(data, "assay", "")
        dup = self.same_data(data)
        if dup is not None:
            dsid = dup
            old = self.chrom[dup]
            if getattr(old, "user_named", False):  # keep the name the user gave it
                data.label, data.user_named = old.label, True
        elif add and self.datasets(a):
            dsid = self.new_dataset_id(a)
        else:
            dsid = self.dataset_id(a) if self.datasets(a) else a
        self.set_chrom(dsid, data)
        return dsid, dup is not None

    def rename_dataset(self, dsid: str, name: str) -> None:
        if dsid in self.chrom and name.strip():
            self.chrom[dsid].label = name.strip()
            self.chrom[dsid].user_named = True

    def chrom_data(self, dsid: str | None = None):
        return self.chrom.get(dsid or self.dataset_id())

    def chrom_kind(self, kind: str, dsid: str | None = None) -> str:
        """Result-store name for a chromatin result kind of one dataset (e.g. ``cde@atac``)."""
        return f"{kind}@{dsid or self.dataset_id()}"

    def set_chrom(self, dsid: str, data) -> None:
        """New chromatin data for one dataset: its earlier results are dropped, other datasets are kept."""
        self.chrom[dsid] = data
        a = getattr(data, "assay", dsid.split("-")[0])
        self.active[a] = dsid
        for k in [k for k in self.results if k.endswith(f"@{dsid}")]:
            del self.results[k]
        for k in [k for k in self.cache if k.startswith(f"chrom_{dsid}_")]:
            del self.cache[k]
        for k in [k for k, v in self.report.items() if k.startswith(f"chrom_{dsid}_")]:
            del self.report[k]
        self.note(f"loaded {dsid} data: {getattr(data, 'source', '')}")

    def drop_chrom(self, dsid: str) -> None:
        self.chrom.pop(dsid, None)
        for k in [k for k in self.results if k.endswith(f"@{dsid}")]:
            del self.results[k]
        for k in [k for k in self.cache if k.startswith(f"chrom_{dsid}_")]:
            del self.cache[k]

    # ------------------------------------------------------------- data kinds
    def has(self, kind: str) -> bool:
        if kind == "counts":
            return self.counts is not None
        if kind == "samples":
            return self.samples is not None and self.samples.shape[1] > 0
        cd = self.chrom_data()
        if kind == "sc":
            return getattr(cd, "assay", "") == "scrna"
        if kind == "chrom":
            return cd is not None
        if kind == "chrom_counts":
            return cd is not None and cd.counts is not None
        if kind == "chrom_bigwig":
            return cd is not None and bool(cd.bigwigs)
        if kind == "chrom_genes":
            return cd is not None and cd.genes is not None
        if kind == "meth":
            return cd is not None and getattr(cd, "assay", "") == "meth"
        if kind in ("cde", "peaksets", "motifs", "great", "scde", "scscore"):
            return bool(self.results.get(self.chrom_kind(kind)))
        return bool(self.results.get(kind))

    def store(self, kind: str) -> dict[str, Any]:
        return self.results.setdefault(kind, {})

    def put(self, kind: str, name: str, obj: Any, settings: dict | None = None) -> None:
        """Store a result and log it in the history (``settings``: what was chosen on the page, for results that
        do not carry their own)."""
        from labseq import history

        self.store(kind)[name] = obj
        self.note(f"{kind}: {name}")
        history.record(self, kind, name, obj, settings=settings)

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

    def test_counts(self) -> pd.DataFrame | None:
        """Counts for statistical tests, without the excluded samples: the original ones when a batch correction is
        in use. Corrected counts look less variable than they are, which gives too small p-values; the batch goes
        into the model instead (*Account for*)."""
        src = self.raw_counts if self.raw_counts is not None else self.counts
        if src is None:
            return None
        return src.counts[[c for c in src.counts.columns if c not in self.excluded]]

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
