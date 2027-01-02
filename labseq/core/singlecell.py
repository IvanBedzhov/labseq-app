"""Processed single-cell RNA-seq files (.h5ad): what is in them, and fast access to their values.

The file is only read. Cell types, UMAPs, samples and values are used as the file has them; nothing is filtered,
corrected or clustered again. The matrices of an .h5ad are stored cell by cell, but the pages ask gene by gene, so
:func:`load` rewrites each matrix once, gene by gene, into the app's cache folder. Genes are then read from disk one at
a time, so a file with 500,000 cells does not have to fit in memory.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

CHUNK = 20_000_000  # stored values handled at once
KEEP = 4  # files kept in the cache
SCALE = 1e4  # counts per cell after normalising in the app

ROLES = {"celltype": "cell type", "condition": "condition (for example WT / KO or young / old)", "sample": "replicate (animal or embryo)"}
KIND_TEXT = {
    "counts": "raw counts (whole numbers)",
    "log": "normalised, log scale",
    "norm": "normalised, not on a log scale",
    "fraction": "not whole numbers and not on a log scale (for example counts corrected for ambient RNA)",
    "scaled": "scaled values (some below zero)",
}
_COUNTS = re.compile(r"count|soup|bender|decont|ambient|umi", re.I)
# files keep the phase and scores under these names (Scanpy, Seurat)
PHASE = re.compile(r"^(phase|cell_?cycle_?phase|cc_?phase)$", re.I)
_NAME = {
    "celltype": (r"^cell_?types?$", r"cell_?type", r"cell_?label", r"annotation", r"celltypes?_.*", r"cluster_?name", r"lineage", r"cell_?ident",
                 r"labels?$", r"leiden", r"louvain", r"clusters?$", r"seurat_clusters"),
    "condition": (r"^condition", r"genotype", r"^group$", r"treatment", r"^status", r"^geno", r"^ko", r"^age", r"^stage",
                  r"diagnosis", r"^disease$", r"^development_stage$"),
    "sample": (r"^sample", r"^replicate", r"^embryo", r"^mouse", r"^animal", r"^donor", r"^orig\.?ident", r"^rep$",
               r"^library", r"sample", r"^batch"),
}
IDENTS = "active_ident"  # the active identities of a Seurat object, when its table does not have them (sc_readers)
_NUMBERED = re.compile(r"(?:clusters?|c)?[\s_.-]*\d+(?:[._]\d+)*", re.I)
_CLUSTERS = re.compile(r"leiden|louvain|cluster|_res\.\d", re.I)
SYMBOL_COLS = ("gene_symbols", "gene_symbol", "symbol", "gene_name", "gene_names", "feature_name", "gene_short_name",
               "Symbol", "SYMBOL", "features")


class SingleCellError(ValueError):
    """A plain-language reason why a file cannot be used."""


@dataclass
class Slot:
    """One matrix of the file."""

    key: str  # where it is in the file: X, raw/X, layers/counts
    shape: tuple[int, int]
    kind: str  # see KIND_TEXT
    genes: pd.Series  # gene ID -> symbol, in the order of the matrix
    maximum: float = 0.0
    dir: str = ""  # folder with the gene-wise copy

    @property
    def label(self) -> str:
        name = {"X": "main matrix (X)", "raw/X": "raw matrix (raw)"}.get(self.key, f"layer '{self.key.split('/')[-1]}'")
        return f"{name}: {KIND_TEXT[self.kind]}, {self.shape[1]:,} genes"


@dataclass
class SCData:
    path: str
    obs: pd.DataFrame  # one row per cell, every column of the file
    slots: dict[str, Slot]
    values: str  # the matrix shown on plots
    counts_key: str | None  # the matrix with raw counts, if there is one
    embeddings: dict[str, np.ndarray]  # name in the file -> cells x dimensions
    roles: dict[str, str | None] = field(default_factory=dict)  # celltype / condition / sample -> column of obs
    samples: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per replicate; "group" = condition
    organism: str = "mouse"
    colors: dict[str, dict[str, str]] = field(default_factory=dict)  # column -> level -> colour, from the file
    order: dict[str, list[str]] = field(default_factory=dict)  # column -> levels in the order to show
    notes: list[str] = field(default_factory=list)  # what the file says about earlier processing
    label: str = ""
    source: str = ""
    user_named: bool = False
    reference: str = ""  # the control condition
    target: str = ""
    assay: str = "scrna"
    # fields of the other assays' data that shared code looks at
    consensus: Any = None
    counts: Any = None
    genes: Any = None
    bigwigs: dict = field(default_factory=dict)
    peaks: dict = field(default_factory=dict)
    genome_build: str = ""
    lib: np.ndarray | None = None  # raw counts per cell
    barcodes: pd.Series | None = None
    variance: np.ndarray | None = None  # share of variance of each PC, when the file has it
    ko_gene: str = ""  # the gene that is knocked out, if the user named it
    own_groups: bool = False  # no condition in the file: every sample is its own group
    version: int = 0  # counts up when samples, roles or conditions change (saved calculations are then done again)

    # ----------------------------------------------------------------- cells
    @property
    def n_cells(self) -> int:
        return len(self.obs)

    def __getstate__(self) -> dict:
        d = self.__dict__.copy()
        d.pop("_open", None)  # files on disk are opened again when needed
        return d

    def holds(self, c: str) -> str:
        """What a column of the file holds (see :func:`looks_like`), looked at once."""
        known = self.__dict__.setdefault("_holds", {})
        if c not in known:
            known[c] = looks_like(self.obs, c)
        return known[c]

    def groups(self) -> pd.Series:
        return self.samples["group"].astype(str) if "group" in self.samples else pd.Series(dtype=str)

    def column(self, role: str) -> pd.Series | None:
        """Text values of a role (celltype, condition, sample) or of any obs column, one per cell ('' = missing)."""
        if role == "condition" and "sample" in self.roles and self.roles.get("sample") and "group" in self.samples:
            if not self.groups().ne("").any():
                return None  # the sample table has no condition yet: the same as a file without one
            s = self.column("sample")
            return s.map(self.samples["group"].astype(str)).fillna("")
        col = self.roles.get(role, role) if role in ROLES else role
        if not col or col not in self.obs:
            return None
        return text(self.obs[col])

    def levels(self, role: str) -> list[str]:
        """The values of a column in the order to show them."""
        v = self.column(role)
        if v is None:
            return []
        have = [x for x in pd.unique(v) if x != ""]
        want = self.order.get(role) or []
        if not want:
            col = self.roles.get(role, role) if role in ROLES else role
            c = self.obs[col] if col in self.obs else None
            if role == "condition":
                want = [x for x in (self.reference, self.target) if x]
            elif c is not None and isinstance(c.dtype, pd.CategoricalDtype):
                want = [str(x) for x in c.cat.categories]
        out = [x for x in want if x in have]
        return out + sorted((x for x in have if x not in out), key=natural)

    # ----------------------------------------------------------------- genes
    @property
    def gene_names(self) -> pd.Series:
        return self.slots[self.values].genes

    @property
    def computed(self) -> bool:
        """The values shown are raw counts that the app normalises for display."""
        return self.slots[self.values].kind in ("counts", "norm", "fraction")

    @property
    def unit(self) -> str:
        return "Expression (log, normalised)"

    def _arrays(self, key: str):
        cache = self.__dict__.setdefault("_open", {})
        if key not in cache:
            d = Path(self.slots[key].dir)
            if not (d / "done").exists():
                restore(self)
                d = Path(self.slots[key].dir)
            cache[key] = tuple(np.load(d / f"{n}.npy", mmap_mode="r") for n in ("data", "indices", "indptr"))
            (d.parent / "used").touch()
        return cache[key]

    def block(self, key: str, start: int, stop: int):
        """Stored values of genes start..stop: (values, cell numbers, number of values per gene)."""
        data, indices, indptr = self._arrays(key)
        a, b = int(indptr[start]), int(indptr[stop])
        return np.asarray(data[a:b]), np.asarray(indices[a:b]), np.diff(np.asarray(indptr[start:stop + 1]))

    def shown(self, x: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Stored values as they are plotted: as in the file when it is on a log scale, else normalised here."""
        kind = self.slots[self.values].kind
        if kind in ("counts", "fraction"):
            return np.log1p(x / np.maximum(self.lib[cells], 1.0) * SCALE).astype(np.float32)
        if kind == "norm":
            return np.log1p(x).astype(np.float32)
        return x

    def expr(self, gene: str, key: str | None = None) -> np.ndarray:
        """One gene in every cell, as plotted (``key``: another matrix of the file, unchanged)."""
        k = key or self.values
        i = self.slots[k].genes.index.get_loc(gene)
        x, cells, _ = self.block(k, i, i + 1)
        out = np.zeros(self.n_cells, dtype=np.float32)
        out[cells] = x if key else self.shown(x, cells)
        return out

    def blocks(self, key: str, budget: int = CHUNK):
        """Gene ranges that hold at most about ``budget`` stored values each."""
        indptr = np.asarray(self._arrays(key)[2])
        n, a = len(indptr) - 1, 0
        while a < n:
            b = int(np.searchsorted(indptr, indptr[a] + budget, side="right")) - 1
            b = min(max(b, a + 1), n)
            yield a, b
            a = b


def text(s: pd.Series) -> pd.Series:
    """A column as text with '' for missing; whole numbers without '.0'."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = {c: ("" if c is None or str(c) in ("nan", "None") else _num(c)) for c in s.cat.categories}
        return s.map(cats).astype(object).where(s.notna(), "").astype(str)
    return s.map(_num).where(s.notna(), "").astype(str).replace({"nan": "", "None": ""})


def _num(v) -> str:
    return str(int(v)) if isinstance(v, (float, np.floating)) and np.isfinite(v) and v == int(v) else str(v)


def filter_cells(sd: SCData, rules: dict[str, dict] | None) -> tuple[np.ndarray, str]:
    """Which cells fit every rule, and the rules in words. ``rules`` holds plain values, so that a saved comparison can be run again:
    columns {column or role: levels to keep}, numbers {column: (at least, at most)}, genes {gene ID: (more than, at most)}; None = no limit."""
    mask, text_ = np.ones(sd.n_cells, dtype=bool), []
    rules = rules or {}
    for c, lv in (rules.get("columns") or {}).items():
        v = sd.column(c)
        if v is None:
            raise SingleCellError(f"The column '{c}' of the cell filter is not in this file.")
        mask &= v.isin(lv).to_numpy()
        text_.append((f"{c}: " if c not in ROLES else "") + ", ".join(lv[:3]) + (f" +{len(lv) - 3}" if len(lv) > 3 else ""))
    for c, (lo, hi) in (rules.get("numbers") or {}).items():
        if c not in sd.obs:
            raise SingleCellError(f"The column '{c}' of the cell filter is not in this file.")
        x = pd.to_numeric(sd.obs[c], errors="coerce").to_numpy(dtype=float)
        mask &= (x >= (-np.inf if lo is None else lo)) & (x <= (np.inf if hi is None else hi))
        text_.append(" and ".join([f"{c} {w} {v:g}" for w, v in (("at least", lo), ("at most", hi)) if v is not None]))
    for g, (lo, hi) in (rules.get("genes") or {}).items():
        if g not in sd.gene_names.index:
            raise SingleCellError(f"The gene '{g}' of the cell filter is not in this file.")
        x = sd.expr(g)
        mask &= (x > (-np.inf if lo is None else lo)) & (x <= (np.inf if hi is None else hi))
        text_.append(" and ".join([f"{sd.gene_names[g]} {w} {v:g}" for w, v in (("more than", lo), ("at most", hi)) if v is not None]))
    return mask, "; ".join(t for t in text_ if t)


def natural(x: str) -> list:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in re.split(r"(\d+)", str(x)) if p]


# ------------------------------------------------------------------------- reading


def cache_root() -> Path:
    from labseq.paths import cache_dir

    return cache_dir("singlecell")


def _hash(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def _shape(node) -> tuple[int, int]:
    import h5py

    if isinstance(node, h5py.Dataset):
        return tuple(int(x) for x in node.shape)
    s = node.attrs.get("shape", node.attrs.get("h5sparse_shape"))
    return int(s[0]), int(s[1])


def _format(node) -> str:
    import h5py

    if isinstance(node, h5py.Dataset):
        return "dense"
    e = node.attrs.get("encoding-type", node.attrs.get("h5sparse_format", "csr"))
    e = e.decode() if isinstance(e, bytes) else str(e)
    return "csc" if "csc" in e else "csr"


def matrix_kind(x: np.ndarray, sums: np.ndarray | None = None) -> str:
    """What a sample of stored values is: see KIND_TEXT."""
    x = x[np.isfinite(x)]
    if not len(x):
        return "counts"
    if x.min() < 0:
        return "scaled"
    if np.all(x == np.round(x)):
        return "counts"
    if x.max() < 25:  # log(1 + counts per million) stays below 14, log2 below 20
        return "log"
    if sums is not None and len(sums) > 2 and np.std(sums) < 0.02 * np.mean(sums):
        return "norm"
    return "fraction"


def _peek(node, n: int = 300_000) -> tuple[np.ndarray, np.ndarray | None]:
    """Values from the start, middle and end of a matrix, and the sums of some cells."""
    fmt = _format(node)
    if fmt == "dense":
        r = min(node.shape[0], max(1, n // max(node.shape[1], 1)))
        at = sorted({0, max(0, node.shape[0] // 2 - r), max(0, node.shape[0] - r)})
        parts = [np.asarray(node[a:a + r]) for a in at]
        return np.concatenate([p.ravel() for p in parts]), np.concatenate([p.sum(axis=1) for p in parts])
    d = node["data"]
    at = sorted({0, max(0, len(d) // 2), max(0, len(d) - n)})
    x = np.concatenate([np.asarray(d[a:a + n]) for a in at]) if len(d) else np.zeros(0)
    sums = None
    if fmt == "csr" and len(d):
        ptr = np.asarray(node["indptr"][:min(201, node["indptr"].shape[0])])
        v = np.asarray(d[:int(ptr[-1])], dtype=float)
        sums = np.array([v[a:b].sum() for a, b in zip(ptr[:-1], ptr[1:], strict=True)])
    return x, sums


def _var(f, where: str) -> pd.Series:
    """Gene ID -> symbol. IDs are made unique."""
    from anndata.io import read_elem

    v = read_elem(f[where])
    if not isinstance(v, pd.DataFrame):
        v = pd.DataFrame(v)
    ids = pd.Index([str(x) for x in v.index])
    col = next((c for c in SYMBOL_COLS if c in v.columns), None)
    names = [str(x) for x in v[col]] if col else list(ids)
    names = [i if n in ("nan", "", "None") else n for i, n in zip(ids, names, strict=True)]
    if ids.has_duplicates:
        seen: dict[str, int] = {}
        new = []
        for i in ids:
            seen[i] = seen.get(i, 0) + 1
            new.append(i if seen[i] == 1 else f"{i}-{seen[i] - 1}")
        ids = pd.Index(new)
    return pd.Series(names, index=ids, name="gene_name")


@dataclass
class Scan:
    path: Path
    obs: pd.DataFrame
    slots: dict[str, Slot]
    embeddings: dict[str, np.ndarray]
    colors: dict[str, dict[str, str]]
    notes: list[str]
    values: str
    counts_key: str | None
    organism: str
    barcodes: pd.Series
    variance: np.ndarray | None = None


def scan(path: str | Path) -> Scan:
    """Read everything except the big matrices, and say what each matrix holds."""
    import h5py
    from anndata.io import read_elem

    p = Path(str(path)).expanduser()
    if not p.exists():
        raise SingleCellError(f"There is no file at {p}.")
    if p.is_dir() or p.suffix.lower() in (".rds", ".rdata", ".h5seurat", ".loom", ".mtx", ".h5mu"):
        raise SingleCellError("This page opens .h5ad files. Ask the facility for the .h5ad export of the same data (Seurat "
                              "objects can be exported too).")
    try:
        f = h5py.File(p, "r")
    except OSError as e:
        raise SingleCellError("The file could not be opened as .h5ad. It may be incomplete (a download or copy that stopped), "
                              "or another type of file with this name.") from e
    with f:
        if "obs" not in f or "var" not in f or "X" not in f and "raw" not in f and "layers" not in f:
            raise SingleCellError("This .h5 file is not an .h5ad (it has no table of cells and genes). A 10x "
                                  "'filtered_feature_bc_matrix.h5' holds counts only: ask for the processed .h5ad.")
        obs = read_elem(f["obs"])
        if not isinstance(obs, pd.DataFrame):
            obs = pd.DataFrame(obs)
        barcodes = pd.Series([str(x) for x in obs.index])
        obs = obs.reset_index(drop=True)  # merged files repeat cell names
        obs.columns = [str(c) for c in obs.columns]
        n = len(obs)
        if n < 10:
            raise SingleCellError(f"The file has only {n} cells.")
        var, raw_var = _var(f, "var"), None
        if "raw" in f and "var" in f["raw"]:
            raw_var = _var(f, "raw/var")
        found = [k for k in ("X", "raw/X") if k in f] + [f"layers/{k}" for k in f.get("layers", {})]
        slots = {}
        for k in found:
            node = f[k]
            if getattr(node, "shape", 0) is None:  # an empty X
                continue
            g = raw_var if k == "raw/X" else var
            shape = _shape(node)
            if g is None or shape != (n, len(g)):
                continue
            x, sums = _peek(node)
            slots[k] = Slot(k, shape, matrix_kind(x, sums), g, float(np.nanmax(x)) if len(x) else 0.0)
        emb, colors, notes = {}, {}, []
        for k in f.get("obsm", {}):
            try:
                a = read_elem(f["obsm"][k])
                a = np.asarray(a.to_numpy() if isinstance(a, pd.DataFrame) else a.toarray() if sp.issparse(a) else a)
            except Exception:  # noqa: BLE001 - an embedding in a form that is not a table
                continue
            if a.ndim == 2 and len(a) == n and a.shape[1] >= 2 and np.issubdtype(a.dtype, np.number):
                emb[k] = a[:, :50].astype(np.float32)
        uns = f.get("uns", {})
        for k in uns:
            if k.endswith("_colors") and k[:-7] in obs and isinstance(obs[k[:-7]].dtype, pd.CategoricalDtype):
                try:
                    v = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(uns[k]).ravel()]
                except Exception:  # noqa: BLE001 - colours are optional
                    continue
                cats = [_num(c) for c in obs[k[:-7]].cat.categories]
                if len(v) >= len(cats) and all(re.fullmatch(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", c) for c in v):
                    colors[k[:-7]] = {a: b[:7] for a, b in zip(cats, v, strict=False)}
        var_ratio = None
        if "pca" in uns and isinstance(uns["pca"], h5py.Group) and "variance_ratio" in uns["pca"]:
            var_ratio = np.asarray(uns["pca"]["variance_ratio"], dtype=float).ravel()
        notes = processing_notes(list(uns), list(emb), list(f.get("layers", {})))
    if not slots:
        raise SingleCellError("The file has no expression matrix that fits its table of cells and genes.")
    values, counts = choose(slots)
    from labseq.analysis.orthologs import guess_organism

    names = slots[values].genes
    ens = names.index[:200].astype(str)
    org = ("mouse" if ens.str.startswith("ENSMUSG").mean() > 0.5 else "human" if ens.str.startswith("ENSG").mean() > 0.5
           else guess_organism(list(names)))
    return Scan(p, obs, slots, emb, colors, notes, values, counts, org, barcodes, var_ratio)


def choose(slots: dict[str, Slot]) -> tuple[str, str | None]:
    """The matrix to plot (log-normalised with the most genes, X first) and the one with raw counts."""
    counts = [s for s in slots.values() if s.kind == "counts" and s.maximum > 1]
    counts.sort(key=lambda s: (-s.shape[1], "count" not in s.key.lower(), s.key != "raw/X"))
    logs = [s for s in slots.values() if s.kind == "log"]
    logs.sort(key=lambda s: (-s.shape[1], s.key != "X", s.key))
    # counts corrected for ambient RNA have decimals: only trusted when the file calls them counts
    near = [s for s in slots.values() if s.kind == "fraction" and _COUNTS.search(s.key)]
    ckey = counts[0].key if counts else near[0].key if near else None
    other = [s for s in slots.values() if s.kind in ("norm", "fraction") and s.key != ckey]
    if logs:
        return logs[0].key, ckey
    if other:
        return other[0].key, ckey
    if ckey:
        return ckey, ckey
    raise SingleCellError("Every matrix in this file is scaled (values below zero) or holds only zeros and ones. Plots and "
                          "tests need normalised values or raw counts: ask for a file that also keeps them (usually in "
                          "'raw' or a layer called 'counts').")


def decimals(slots: dict[str, Slot], counts_key: str | None) -> str:
    """A note when the counts are not whole numbers, else ''."""
    if not counts_key or slots[counts_key].kind != "fraction":
        return ""
    return (f"The counts ({slots[counts_key].label.split(':')[0]}) have decimals, as after a correction for ambient RNA. They are added up per "
            "replicate and rounded for the test of single genes. This is right only if they are corrected counts, not normalised values: ask the "
            "facility if you are not sure.")


def processing_notes(uns: list[str], obsm: list[str], layers: list[str]) -> list[str]:
    """What the file's own records say about corrections (only what can be seen in it)."""
    out, low = [], " ".join([*uns, *obsm, *layers]).lower()
    for pat, msg in (("harmony", "Batches were lined up with Harmony. This moves cells on the UMAP; it does not change the "
                                 "expression values."),
                     ("scvi|scanvi", "An scVI model was used to line up batches (UMAP and clusters)."),
                     ("scanorama|mnn|bbknn", "Batches were lined up (Scanorama, MNN or BBKNN)."),
                     ("soupx|cellbender|decontx|ambient|decontam", "Ambient (leaked) RNA was corrected."),
                     ("scrublet|doublet", "Doublets were scored."),
                     ("combat|regress", "Expression values were corrected (ComBat or regression).")):
        if re.search(pat, low):
            out.append(msg)
    return out


def guess_roles(obs: pd.DataFrame) -> dict[str, str | None]:
    """The columns that look like cell type, condition and replicate: by name, then checked by their values."""
    n = len(obs)
    size = {c: obs[c].nunique(dropna=True) for c in obs}
    cat = {c for c in obs if size[c] >= 1 and size[c] <= 200 and size[c] < n / 3
           and not (pd.api.types.is_float_dtype(obs[c]) and size[c] > 30) and not PHASE.match(c)
           and not is_code(c)}
    # scores such as 'cell_type_whole_Keratinocyte' are numbers; only clusters may be numbered
    named = {c for c in cat if not pd.api.types.is_float_dtype(obs[c]) and not pd.api.types.is_bool_dtype(obs[c])}

    words = {c for c in named if size[c] >= 2 and has_names(obs[c])}

    def pick(role: str, ok) -> str | None:
        for pat in _NAME[role]:
            for c in obs:
                if c in cat and re.search(pat, c, re.I) and ok(c):
                    return c
        return None

    out: dict[str, str | None] = {}
    # a column with names goes before one with cluster numbers, whatever the columns are called
    out["celltype"] = pick("celltype", lambda c: c in words) or (IDENTS if IDENTS in words else None)
    if not out["celltype"]:
        out["celltype"] = names_of_clusters(obs, [c for c in obs if c in words], [c for c in obs if c in cat and c not in words]) or pick(
            "celltype", lambda c: size[c] >= 2 and (c in named or bool(_CLUSTERS.search(c))))
    out["condition"] = pick("condition", lambda c: 2 <= size[c] <= 12 and c != out["celltype"])
    cond = out["condition"]

    def rep(c: str) -> bool:
        if c in (out["celltype"], cond) or size[c] < 2:
            return False
        return cond is None or nested(obs, c, cond) and size[c] >= size[cond]

    out["sample"] = pick("sample", rep)
    return out


def has_names(v: pd.Series) -> bool:
    """Some of the values are names, not only cluster numbers (0, 1, 2 or c1, cluster 2)."""
    t = pd.Series(text(v).unique())
    return not t[t != ""].map(lambda x: bool(_NUMBERED.fullmatch(x.strip()))).all()


def names_of_clusters(obs: pd.DataFrame, words: list[str], numbered: list[str]) -> str | None:
    """The column that gives every cluster number one name, when its own name does not say that it holds cell types."""
    other = re.compile("|".join(_NAME["condition"] + _NAME["sample"]), re.I)
    for k in numbered:
        if _CLUSTERS.search(k) and obs[k].nunique() >= 2:
            for c in words:
                if not other.search(c) and nested(obs, k, c):
                    return c
    return None


def nested(obs: pd.DataFrame, inner: str, outer: str) -> bool:
    """Every value of ``inner`` occurs with one value of ``outer`` only (a mouse has one genotype)."""
    t = obs[[inner, outer]].dropna().astype(str).drop_duplicates()
    return not t[inner].duplicated().any()


def looks_like(obs: pd.DataFrame, c: str) -> str:
    """One word for the table of columns."""
    v = obs[c]
    k = v.nunique(dropna=True)
    if PHASE.match(c):
        return "cell-cycle phase"
    if pd.api.types.is_bool_dtype(v):
        return "yes / no"
    if pd.api.types.is_numeric_dtype(v) and k > 30:
        return "number per cell"
    if k > max(200, len(v) / 3):
        return "name of each cell"
    return "one value" if k == 1 else "groups"


# ------------------------------------------------------------------------- gene-wise copy


def _rows(node, n: int):
    """Row blocks of a matrix as CSR."""
    fmt = _format(node)
    if fmt == "dense":
        step = max(1, CHUNK // max(node.shape[1], 1))
        for a in range(0, n, step):
            yield a, sp.csr_matrix(np.asarray(node[a:a + step], dtype=np.float32))
        return
    ptr = np.asarray(node["indptr"], dtype=np.int64)
    m = _shape(node)[1]
    a = 0
    while a < n:
        b = min(max(int(np.searchsorted(ptr, ptr[a] + CHUNK, side="right")) - 1, a + 1), n)
        lo, hi = int(ptr[a]), int(ptr[b])
        yield a, sp.csr_matrix((np.asarray(node["data"][lo:hi], dtype=np.float32), np.asarray(node["indices"][lo:hi]),
                                ptr[a:b + 1] - lo), shape=(b - a, m))
        a = b


def write_genewise(node, out: Path, progress=None, text: str = "") -> None:
    """Write a matrix gene by gene (compressed sparse columns) without loading it whole."""
    out.mkdir(parents=True, exist_ok=True)
    n, m = _shape(node)

    def tell(f: float) -> None:
        if progress is not None:
            progress(f, text)

    if _format(node) == "csc":
        ptr = np.asarray(node["indptr"], dtype=np.int64)
    else:
        nnz = np.zeros(m, dtype=np.int64)
        if _format(node) == "csr":
            idx = node["indices"]
            for a in range(0, len(idx), CHUNK):
                nnz += np.bincount(np.asarray(idx[a:a + CHUNK]), minlength=m)
                tell(0.2 * min(1.0, (a + CHUNK) / max(len(idx), 1)))
        else:
            for _, c in _rows(node, n):
                nnz += np.bincount(c.indices, minlength=m)
        ptr = np.r_[0, np.cumsum(nnz)]
    total = int(ptr[-1])
    free = shutil.disk_usage(out).free
    if total * 8 > free * 0.95:
        raise SingleCellError(f"There is not enough free disk space: this file needs {total * 8 / 1e9:.1f} GB in the app's "
                              f"cache folder and {free / 1e9:.1f} GB are free.")
    np.save(out / "indptr.npy", ptr)
    data = np.lib.format.open_memmap(out / "data.npy", mode="w+", dtype=np.float32, shape=(total,))
    cells = np.lib.format.open_memmap(out / "indices.npy", mode="w+", dtype=np.int32, shape=(total,))
    if _format(node) == "csc":
        for a in range(0, total, CHUNK):
            data[a:a + CHUNK] = np.asarray(node["data"][a:a + CHUNK], dtype=np.float32)
            cells[a:a + CHUNK] = np.asarray(node["indices"][a:a + CHUNK], dtype=np.int32)
            tell(min(1.0, (a + CHUNK) / max(total, 1)))
    else:
        pos = ptr[:-1].copy()
        for a, block in _rows(node, n):
            c = block.tocsc()
            k = np.diff(c.indptr)
            at = np.arange(c.nnz, dtype=np.int64) + np.repeat(pos - c.indptr[:-1], k)
            data[at], cells[at] = c.data, c.indices + a
            pos += k
            tell(0.2 + 0.8 * (a + block.shape[0]) / n)
    data.flush()
    cells.flush()
    (out / "done").write_text("1")


def _prune(keep: str) -> None:
    root = cache_root()
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name not in (keep, "converted")),  # converted: files read from 10x, BD, .rds
                  key=lambda d: -((d / "used").stat().st_mtime if (d / "used").exists() else d.stat().st_mtime))
    for d in dirs[KEEP - 1:]:
        shutil.rmtree(d, ignore_errors=True)


def _build(path: Path, slots: dict[str, Slot], keys: list[str], progress=None) -> None:
    import h5py

    name = _hash(path)
    root = cache_root() / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "used").touch()
    _prune(name)
    (root / "source.json").write_text(json.dumps({"path": str(path), "time": time.time()}))
    with h5py.File(path, "r") as f:
        for i, k in enumerate(keys):
            d = root / re.sub(r"[^A-Za-z0-9]+", "_", k)
            slots[k].dir = str(d)
            if (d / "done").exists():
                continue

            def part(frac: float, txt: str, i=i) -> None:
                if progress is not None:
                    progress(0.05 + 0.85 * (i + frac) / len(keys), txt)

            write_genewise(f[k], d, part, "sorting the counts by gene" if slots[k].kind == "counts" else
                           "sorting the values by gene")


def restore(sd: SCData) -> None:
    """Make the gene-wise copy again (a saved project was opened, or the cache was emptied)."""
    p = Path(sd.path)
    if not p.exists():
        raise SingleCellError(f"The .h5ad file is no longer at {p}. Projects keep the results, but the cells are read from your "
                              "file: put it back there, or open it again on the Open data page.")
    import h5py

    with h5py.File(p, "r") as f:
        if any(k not in f or _shape(f[k]) != tuple(s.shape) for k, s in sd.slots.items()):
            raise SingleCellError(f"The file at {p} is not the one this project was made with (another number of cells or genes). Open it "
                                  "as a new dataset.")
    sd.__dict__.pop("_open", None)
    _build(p, sd.slots, list(dict.fromkeys(k for k in (sd.values, sd.counts_key) if k)))


def ready(slot: Slot) -> bool:
    return bool(slot.dir) and (Path(slot.dir) / "done").exists()


def load(sc: Scan, roles: dict[str, str | None] | None = None, values: str | None = None, progress=None) -> SCData:
    """Open a scanned file for the pages. Nothing in it is changed."""
    vals = values or sc.values
    keys = list(dict.fromkeys(k for k in (vals, sc.counts_key) if k))
    _build(sc.path, sc.slots, keys, progress)
    sd = SCData(str(sc.path), sc.obs, sc.slots, vals, sc.counts_key, sc.embeddings, dict(roles or guess_roles(sc.obs)),
                organism=sc.organism, colors=sc.colors, notes=sc.notes, source=sc.path.name,
                label=sc.path.stem, barcodes=sc.barcodes, variance=sc.variance)
    if not sd.roles.get("celltype"):
        sd.obs = sd.obs.assign(all_cells="All cells")
        sd.roles["celltype"] = "all_cells"
    lib = np.zeros(sd.n_cells)
    lk = sc.counts_key or vals
    if lk:
        for a, b in sd.blocks(lk):
            x, cells, _ = sd.block(lk, a, b)
            lib += np.bincount(cells, weights=x, minlength=sd.n_cells)
    if sc.counts_key is None and sc.slots[vals].kind == "log":
        lib = np.zeros(0)  # the sum of log values says nothing about the depth
    sd.lib = lib
    set_samples(sd)
    if progress is not None:
        progress(1.0, "done")
    return sd


# ------------------------------------------------------------------------- samples


def barcode_ending(idx: pd.Series) -> pd.Series | None:
    """The part of the cell names that differs between samples in merged files (AAAC-1, AAAC-2 or WT1_AAAC)."""
    for pat in (r"[ACGTN]{8,}(?:-\d+)?[-_](.+)$", r"^(.+?)[-_:#][ACGTN]{8,}", r"[ACGTN]{8,}-(\d+)$"):
        m = idx.str.extract(pat, expand=False)
        if m.notna().mean() > 0.95 and 2 <= m.nunique() <= 100:
            return m.fillna("").astype(str)
    return None


def sample_table(sd: SCData) -> pd.DataFrame:
    """One row per replicate: its condition, number of cells, and every obs column with one value per replicate."""
    s = sd.column("sample")
    if s is None:
        return pd.DataFrame()
    s = s[s != ""]
    order = sorted(pd.unique(s), key=natural)
    out = pd.DataFrame(index=pd.Index(order, name="sample"))
    ccol = sd.roles.get("condition")
    cols = {}
    for c in sd.obs:
        if c == sd.roles.get("sample") or c == sd.roles.get("celltype") or sd.holds(c) not in ("groups", "yes / no") or is_code(c):
            continue
        t = pd.DataFrame({"s": s, "v": text(sd.obs[c]).reindex(s.index)}).drop_duplicates()
        if not t["s"].duplicated().any():
            cols[c] = t.set_index("s")["v"].reindex(order)
    if ccol is not None and ccol == sd.roles.get("sample"):  # one sample per condition, told apart by the same column
        out["group"] = order
    else:
        out["group"] = cols.pop(ccol).to_numpy() if ccol in cols else conditions_from_names(order) or "" if ccol is None else ""
    out["cells"] = s.value_counts().reindex(order).to_numpy()
    for c, v in cols.items():
        if c not in out:
            out[c] = v.to_numpy()
    return out


def samples_as_groups(sd: SCData) -> None:
    """Every sample becomes its own group, to compare samples with each other when the file has no condition."""
    t = sd.samples.copy()
    t["group"] = list(t.index.astype(str))
    set_samples(sd, t)


WHOLE = "sample_from_groups"


def groups_as_samples(sd: SCData) -> None:
    """A file without a replicate column: the cells of each condition (or all cells) count as one sample."""
    c = sd.column("condition")
    sd.obs[WHOLE] = c.replace("", pd.NA).to_numpy() if c is not None else "all cells"
    sd.roles["sample"] = WHOLE
    set_samples(sd)


def is_code(c: str) -> bool:
    """Columns that CELLxGENE adds for computers: codes next to the column with the words, and flags."""
    return c.lower().endswith("ontology_term_id") or c in ("is_primary_data", "observation_joinid")


def conditions_from_names(samples) -> list[str]:
    """'WT' and 'KO' from sample names such as WT1, WT2, KO1, KO2, when no column says it; [] when the names do not show it."""
    m = [re.fullmatch(r"(.*?[A-Za-z+\-/)])[\s_.-]*(?:rep|r|n|m|#)?[\s_.-]*\d+", str(x).strip()) for x in samples]
    if not all(m):
        return []
    g = [x.group(1).rstrip(" _.-") if not x.group(1).endswith("/-") else x.group(1) for x in m]
    n = pd.Series(g).value_counts()
    return g if 2 <= len(n) <= 6 and n.max() >= 2 else []


def control_first(levels: list[str]) -> int:
    """Index of the control: WT, control and so on; else normal, healthy or young; else the youngest age."""
    from labseq.modules.rnaseq_de import guess_reference

    i = guess_reference(levels)
    if i or not levels or re.search(r"wt|wild|control|ctrl|untreated|vehicle|dmso", levels[0], re.I):
        return i
    for j, x in enumerate(levels):
        if re.fullmatch(r"(normal|healthy|young|adult young|young adult)", x.strip(), re.I):
            return j
    ages = [re.fullmatch(r"\D{0,4}(\d+(?:\.\d+)?)[\s_-]*(?:m|w|d|mo|months?|weeks?|days?)\b.*", x.strip(), re.I) for x in levels]
    return int(np.argmin([float(a.group(1)) for a in ages])) if all(ages) else i


_KO = r"(?:c?ko|null|mutant|mut|knock-?out|del|-/-)"


def guess_ko(conditions, gene_names) -> str:
    """The knocked-out gene, when a condition is named after it (Eomes_KO, KO Eomes, Eomes-/-) and the file has that gene."""
    have = {str(g).upper(): str(g) for g in gene_names}
    for c in conditions:
        c = str(c).strip()
        m = re.fullmatch(rf"(.+?)[\s_.-]*{_KO}", c, re.I) or re.fullmatch(rf"{_KO}[\s_.-]+(.+)", c, re.I)
        if m and m.group(1).upper() in have:
            return have[m.group(1).upper()]
    return ""


def set_samples(sd: SCData, table: pd.DataFrame | None = None) -> None:
    """Store the sample table (from the file, or as edited) and pick the control and the test condition."""
    sd.version += 1
    sd.samples = sample_table(sd) if table is None else table
    if table is None and len(sd.samples) == 2 and not (sd.samples["group"].astype(str) != "").any():
        sd.samples["group"] = list(sd.samples.index.astype(str))  # two samples and no condition: the samples are what there is to compare
    g = sd.samples["group"].astype(str) if "group" in sd.samples else pd.Series(dtype=str)
    sd.own_groups = len(g) > 1 and (g == g.index.astype(str)).all()
    if "group" in sd.samples:
        lv = [x for x in dict.fromkeys(sd.samples["group"].astype(str)) if x]
    else:
        c = sd.column("condition")
        lv = [x for x in pd.unique(c) if x != ""] if c is not None else []
    if lv and (sd.reference not in lv or sd.target not in lv or sd.reference == sd.target):
        i = control_first(lv)
        sd.reference = lv[i]
        sd.target = next((x for x in lv if x != sd.reference), "")
