"""Module (plugin) system.

A module is a subclass of :class:`Module` that declares which data it needs and
renders its own page. Built-in modules live in :mod:`labseq.modules`; external
packages can add modules by exposing an entry point::

    [project.entry-points."labseq.modules"]
    my_analysis = "my_package.module:MODULE"

where ``MODULE`` is a ``Module`` instance. The app picks it up on the next start.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from importlib.metadata import entry_points

from labseq.core.workspace import Workspace

# Navigation sections, in display order.
CATEGORIES = ["Home", "Data", "Bulk RNA-seq", "Gene sets & pathways", "Output"]

DATA_KINDS = {
    "counts": "a count matrix (Import data)",
    "samples": "a sample sheet with groups (Import data)",
    "de": "a differential expression result (Differential expression)",
    "genelists": "a saved gene list (Gene lists, or save one from any plot)",
    "chrom": "peaks or bigWig signal for this assay (Import peaks & signal)",
    "chrom_counts": "a consensus peak count table (Import peaks & signal, or build one from the bigWigs)",
    "chrom_bigwig": "bigWig signal files (Import peaks & signal)",
    "chrom_genes": "gene models from a GTF file (Import peaks & signal)",
    "cde": "a differential peak result (Differential peaks)",
    "meth": "methylation calls (Import methylation)",
    "sc": "a single-cell file (Open .h5ad)",
    "scde": "a WT vs KO test per cell type (WT vs KO genes)",
    "mde": "a differential methylation result (Differential methylation)",
}

ALL_ASSAYS = ("rna", "chip", "cutrun", "atac", "meth", "scrna")
CHROM_ASSAYS = ("chip", "cutrun", "atac")


@dataclass
class Module:
    id: str
    name: str
    category: str
    description: str
    icon: str = ":material/science:"
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    order: int = 100
    builtin: bool = True
    assays: tuple[str, ...] = ("rna",)  # assays whose navigation shows this page (see ALL_ASSAYS)

    def missing(self, ws: Workspace) -> list[str]:
        return [k for k in self.requires if not ws.has(k)]

    def render(self, ws: Workspace) -> None:  # pragma: no cover - UI
        raise NotImplementedError


def discover_modules() -> list[Module]:
    import labseq.modules as pkg

    found: dict[str, Module] = {}
    names = list(pkg.BUILTIN) + [i.name for i in pkgutil.iter_modules(pkg.__path__) if i.name not in pkg.BUILTIN]
    for name in names:
        mod = importlib.import_module(f"{pkg.__name__}.{name}")
        m = getattr(mod, "MODULE", None)
        if isinstance(m, Module):
            found[m.id] = m
    for ep in entry_points(group="labseq.modules"):
        try:
            m = ep.load()
            if isinstance(m, Module):
                m.builtin = False
                found.setdefault(m.id, m)
        except Exception as e:  # noqa: BLE001 - a broken plugin must not break the app
            print(f"[labseq] could not load plugin {ep.name}: {e}")
    cat_rank = {c: i for i, c in enumerate(CATEGORIES)}
    return sorted(found.values(), key=lambda m: (cat_rank.get(m.category, 99), m.order, m.name))
