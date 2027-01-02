"""Single-cell files other than .h5ad: 10x Genomics, BD Rhapsody, Seurat (.rds), MuData (.h5mu) and loom.

Each is read once and written as an .h5ad into the app's cache folder; the pages then use it like any .h5ad
(:func:`labseq.core.singlecell.scan`). The user's file is only read, never changed. R is not needed for Seurat files:
they are parsed with rds2py (or rdata as a fallback) and converted here.

``detect`` says what a path holds (and why not, in plain words); ``convert`` writes the .h5ad.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from labseq.core.singlecell import IDENTS, SingleCellError, cache_root, text

KIND_LABEL = {
    "h5ad": "AnnData (.h5ad)",
    "10x_h5": "10x Genomics counts (.h5)",
    "10x_mtx": "10x Genomics counts (matrix folder)",
    "10x_multi": "10x Genomics counts, one folder per sample",
    "bd_mex": "BD Rhapsody counts (MolsPerCell MEX folder)",
    "h5mu": "MuData (.h5mu)",
    "seurat": "Seurat object (.rds)",
    "loom": "Loom file (.loom)",
}
RNA_MODS = ("rna", "gex", "RNA", "GEX", "Gene Expression", "prot_rna")
MIN_UMI_RAW = 20  # an unfiltered matrix never keeps barcodes with fewer counts than this
EXPECTED_CELLS = 3000


@dataclass
class Sample:
    name: str
    path: Path
    tags: Path | None = None  # BD Sample_Tag_Calls.csv


@dataclass
class Detected:
    kind: str
    path: Path
    samples: list[Sample] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return KIND_LABEL[self.kind]


# ----------------------------------------------------------------------------- what is it


def _mtx_files(d: Path) -> tuple[Path, Path, Path] | None:
    """matrix, features/genes, barcodes of a 10x / BD matrix folder, or None."""
    def one(*names):
        for n in names:
            for ext in ("", ".gz"):
                p = d / f"{n}{ext}"
                if p.exists():
                    return p
        return None

    m, f, b = one("matrix.mtx"), one("features.tsv", "genes.tsv"), one("barcodes.tsv")
    if m is None:  # BD names its files after the run
        ms = sorted(d.glob("*matrix.mtx*"))
        fs = sorted(d.glob("*features.tsv*")) or sorted(d.glob("*genes.tsv*"))
        bs = sorted(d.glob("*barcodes.tsv*"))
        m, f, b = (ms[0] if ms else None), (fs[0] if fs else None), (bs[0] if bs else None)
    return (m, f, b) if m and f and b else None


def _sample_dirs(d: Path) -> list[Sample]:
    """Sub-folders that each hold one sample's matrix (Cell Ranger outs, multi per_sample_outs, or plain folders)."""
    out = []
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        for cand in (sub / "outs" / "filtered_feature_bc_matrix.h5", sub / "filtered_feature_bc_matrix.h5",
                     sub / "count" / "sample_filtered_feature_bc_matrix.h5",
                     sub / "outs" / "filtered_feature_bc_matrix", sub / "filtered_feature_bc_matrix",
                     sub / "count" / "sample_filtered_feature_bc_matrix", sub):
            if cand.suffix == ".h5" and cand.exists() or cand.is_dir() and _mtx_files(cand):
                out.append(Sample(sub.name, cand))
                break
    return out


def _bd_tags(d: Path) -> Path | None:
    for base in (d, d.parent):
        t = sorted(base.glob("*Sample_Tag_Calls.csv"))
        if t:
            return t[0]
    return None


def detect(path: str | Path) -> Detected:
    """What the path holds. Raises SingleCellError with a plain reason when it is not something the app can open."""
    p = Path(str(path)).expanduser()
    if not p.exists():
        raise SingleCellError(f"There is nothing at {p}.")
    if p.is_dir():
        if (p / "per_sample_outs").is_dir():
            p = p / "per_sample_outs"
        if _mtx_files(p):
            if "MolsPerCell" in p.name or "RSEC" in p.name or _bd_tags(p):
                tags = _bd_tags(p)
                notes = [] if tags else ["No Sample_Tag_Calls.csv was found next to the folder, so all cells count as one sample."]
                return Detected("bd_mex", p, [Sample(p.name, p, tags)], notes)
            return Detected("10x_mtx", p, [Sample(p.parent.name if p.name.startswith("filtered") else p.name, p)])
        for cand in (p / "outs" / "filtered_feature_bc_matrix.h5", p / "filtered_feature_bc_matrix.h5"):
            if cand.exists():
                return Detected("10x_h5", cand, [Sample(p.name, cand)])
        samples = _sample_dirs(p)
        if samples:
            return Detected("10x_multi", p, samples)
        raise SingleCellError("This folder has no single-cell counts that the app knows: no matrix.mtx with features and barcodes, "
                              "no filtered_feature_bc_matrix.h5, and no sub-folders with one of these.")
    suf = "".join(p.suffixes[-2:]).lower() if p.suffix.lower() == ".gz" else p.suffix.lower()
    if suf == ".h5ad":
        return Detected("h5ad", p)
    if suf in (".rds", ".rdata", ".rda"):
        return Detected("seurat", p)
    if suf == ".h5mu":
        return Detected("h5mu", p)
    if suf == ".loom":
        return Detected("loom", p)
    if suf == ".h5seurat":
        raise SingleCellError("This is an .h5Seurat file. Open the .rds of the same Seurat object instead, or in R use "
                              "SeuratDisk::Convert(file, dest = \"h5ad\") and open the .h5ad.")
    if suf in (".h5", ".hdf5"):
        import h5py

        try:
            with h5py.File(p, "r") as f:
                keys = set(f)
                tenx = "matrix" in keys or any(isinstance(f[k], h5py.Group) and "barcodes" in f[k] for k in keys)
                if "obs" in keys and "var" in keys:
                    return Detected("h5ad", p)
        except OSError as e:
            raise SingleCellError("The file could not be opened. It may be incomplete (a download or copy that stopped).") from e
        if tenx:
            return Detected("10x_h5", p, [Sample(_sample_name(p), p)])
        raise SingleCellError("This .h5 file is not a 10x Genomics counts file or an .h5ad.")
    if suf in (".mtx", ".mtx.gz"):
        return detect(p.parent)
    raise SingleCellError(f"Files ending in {p.suffix} can't be opened here. The app opens .h5ad, .h5 (10x), .h5mu, .rds (Seurat), "
                          ".loom and folders of 10x or BD Rhapsody counts.")


def _sample_name(p: Path) -> str:
    stem = re.sub(r"[._-]?(raw|filtered)?_?feature_bc_matrix$", "", p.stem)
    if stem in ("", "outs"):
        stem = p.parent.parent.name if p.parent.name == "outs" else p.parent.name
    return stem


# ----------------------------------------------------------------------------- readers -> (counts cells x genes, var, obs, obsm)


def _open_text(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)  # noqa: SIM115


def _read_mtx(d: Path):
    from scipy.io import mmread

    m, f, b = _mtx_files(d)
    with (gzip.open(m, "rb") if m.suffix == ".gz" else open(m, "rb")) as fh:
        x = sp.csr_matrix(mmread(fh).T, dtype=np.float32)  # files are genes x cells
    feats = pd.read_csv(f, sep="\t", header=None, dtype=str)
    bars = pd.read_csv(b, sep="\t", header=None, dtype=str)[0].to_numpy()
    if x.shape != (len(bars), len(feats)):
        raise SingleCellError(f"In {d.name} the matrix has {x.shape[1]:,} cells x {x.shape[0]:,} genes but the barcode and gene "
                              f"lists have {len(bars):,} and {len(feats):,} entries.")
    ids = feats[0].to_numpy()
    names = feats[1].to_numpy() if feats.shape[1] > 1 else ids
    ftype = feats[2].to_numpy() if feats.shape[1] > 2 else np.array(["Gene Expression"] * len(ids))
    return x, bars, ids, names, ftype


def _read_10x_h5(p: Path):
    import h5py

    with h5py.File(p, "r") as f:
        g = f["matrix"] if "matrix" in f else f[next(k for k in f if isinstance(f[k], h5py.Group) and "barcodes" in f[k])]
        shape = tuple(g["shape"][()])
        x = sp.csc_matrix((g["data"][()].astype(np.float32), g["indices"][()], g["indptr"][()]), shape=shape).T.tocsr()
        bars = np.array([b.decode() for b in g["barcodes"][()]])
        if "features" in g:
            ft = g["features"]
            ids = np.array([s.decode() for s in ft["id"][()]])
            names = np.array([s.decode() for s in ft["name"][()]])
            ftype = np.array([s.decode() for s in ft["feature_type"][()]]) if "feature_type" in ft else np.array(["Gene Expression"] * len(ids))
        else:  # Cell Ranger 2
            ids = np.array([s.decode() for s in g["genes"][()]])
            names = np.array([s.decode() for s in g["gene_names"][()]])
            ftype = np.array(["Gene Expression"] * len(ids))
    return x, bars, ids, names, ftype


SOUP_MAX = 100  # droplets with at most this many counts are taken as empty (SoupX's default range, Young & Behjati 2020)


def _soup(x, umi: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Counts per gene in the empty droplets (1..SOUP_MAX counts): what floats in the liquid."""
    empty = (umi > 0) & (umi <= SOUP_MAX)
    if empty.sum() < 1000:
        return None
    return np.asarray(x[empty].sum(0), dtype=np.float64).ravel(), int(empty.sum())


def _raw_sibling(p: Path) -> Path | None:
    """The unfiltered matrix next to a filtered one (Cell Ranger writes both)."""
    if "filtered" not in p.name:
        return None
    cands = [p.with_name(p.name.replace("sample_filtered", "raw").replace("filtered", "raw"))]
    if p.parent.name == "count" and p.parent.parent.parent.name == "per_sample_outs":  # Cell Ranger multi: outs/multi/count
        m = p.parent.parent.parent.parent / "multi" / "count"
        cands += [m / "raw_feature_bc_matrix.h5", m / "raw_feature_bc_matrix"]
    return next((q for q in cands if q != p and q.exists()), None)


def _counts_part(sample: Sample, reader, notes: list[str]):
    x, bars, ids, names, ftype = reader(sample.path)
    gex = ftype == "Gene Expression"
    other = sorted(set(ftype[~gex]))
    if other:
        notes.append(f"{sample.name}: {int((~gex).sum())} other features ({', '.join(other)}) are kept aside; the pages use the "
                     f"{int(gex.sum()):,} genes.")
    x, ids, names = x[:, gex], ids[gex], names[gex]
    umi = np.asarray(x.sum(1)).ravel()
    soup = None
    if len(bars) > 100_000 and np.median(umi) < 50:
        soup = _soup(x, umi)
        # Cell Ranger 2 rule: a cell has at least a tenth of the counts of the 99th-percentile barcode among the top N
        top = np.sort(umi)[::-1][:EXPECTED_CELLS]
        cut = max(MIN_UMI_RAW, 0.1 * np.percentile(top, 99))
        keep = umi >= cut
        notes.append(f"{sample.name}: this is the unfiltered matrix ({len(bars):,} barcodes, most of them empty droplets). "
                     f"{int(keep.sum()):,} barcodes with at least {cut:,.0f} counts are kept as cells (the rule Cell Ranger 2 used). "
                     "Use the filtered matrix from Cell Ranger if you have it.")
        x, bars = x[keep], bars[keep]
    else:
        raw = _raw_sibling(sample.path)
        if raw is not None:
            try:
                rx, _, rids, _, rft = (_read_10x_h5 if raw.suffix == ".h5" else _read_mtx)(raw)
                rg = rft == "Gene Expression"
                rx, rids = rx[:, rg], rids[rg]
                got = _soup(rx, np.asarray(rx.sum(1)).ravel())
                if got is not None:
                    pos = pd.Index(rids).get_indexer(ids)
                    soup = (np.where(pos >= 0, got[0][np.maximum(pos, 0)], 0.0), got[1])
                    notes.append(f"{sample.name}: the empty droplets of {raw.name} are used to estimate ambient RNA (Quality control).")
            except Exception:  # noqa: BLE001 - the soup is optional; the cells are read anyway
                soup = None
    return x, bars, ids, names, soup


def _bd_tags_table(tags: Path, bars: np.ndarray, notes: list[str]) -> pd.Series:
    t = pd.read_csv(tags, comment="#", dtype=str)
    t.columns = [c.strip() for c in t.columns]
    idc = next((c for c in t.columns if c.lower() in ("cell_index", "cell_id", "cell")), t.columns[0])
    name = next((c for c in ("Sample_Name", "Sample_Tag") if c in t.columns), t.columns[-1])
    tag = t.set_index(idc)[name]
    out = pd.Series(bars).map(tag)
    bad = out.isna() | out.str.contains("multiplet|undetermined", case=False, na=True)
    n_multi = int(out.str.contains("multiplet", case=False, na=False).sum())
    notes.append(f"Sample Tags split the cells into {out[~bad].nunique()} samples. {n_multi:,} multiplets (two tags) and "
                 f"{int(bad.sum()) - n_multi:,} undetermined cells are left out.")
    return out.where(~bad)


def _stack(parts: list[tuple], notes: list[str]):
    """Join samples on their shared genes (by gene ID)."""
    ids = parts[0][2]
    if any(len(p[2]) != len(ids) or (p[2] != ids).any() for p in parts[1:]):
        common = set(ids)
        for p in parts[1:]:
            common &= set(p[2])
        order = list(dict.fromkeys(i for i in ids if i in common))
        lost = max(len(p[2]) for p in parts) - len(order)
        notes.append(f"The samples list different genes; the {len(order):,} genes found in all of them are used ({lost:,} left out).")
        fixed = []
        for x, bars, gid, gname, s in parts:
            first = ~pd.Index(gid).duplicated()
            pos = np.flatnonzero(first)[pd.Index(gid[first]).get_indexer(order)]
            fixed.append((x[:, pos], bars, np.array(order), gname[pos], s))
        parts = fixed
    x = sp.vstack([p[0] for p in parts]).tocsr()
    obs = pd.DataFrame({"sample": np.concatenate([[p[4]] * p[0].shape[0] for p in parts])})
    obs.index = [f"{b}_{s}" if len(parts) > 1 else b for p in parts for b, s in zip(p[1], [p[4]] * len(p[1]), strict=True)]
    return x, obs, parts[0][2], parts[0][3]


def _tables(det: Detected, progress=None):
    """counts (cells x genes, CSR), obs, var, obsm, notes for every kind except h5ad."""
    notes = list(det.notes)
    obsm: dict = {}
    soups: dict[str, tuple[pd.Series, int]] = {}
    tell = progress or (lambda f, t: None)
    if det.kind in ("10x_h5", "10x_mtx", "10x_multi", "bd_mex"):
        parts = []
        for i, s in enumerate(det.samples):
            tell(0.1 + 0.6 * i / len(det.samples), f"reading {s.name}")
            reader = _read_10x_h5 if s.path.suffix == ".h5" else _read_mtx
            x, bars, ids, names, soup = _counts_part(s, reader, notes)
            if det.kind == "bd_mex" and s.tags is not None:
                tag = _bd_tags_table(s.tags, bars, notes)
                keep = tag.notna().to_numpy()
                for t in sorted(tag[keep].unique()):
                    sel = keep & (tag == t).to_numpy()
                    parts.append((x[sel], bars[sel], ids, names, t))
                    if soup is not None:
                        soups[t] = (pd.Series(soup[0], index=ids), soup[1])
                continue
            parts.append((x, bars, ids, names, s.name))
            if soup is not None:
                soups[s.name] = (pd.Series(soup[0], index=ids), soup[1])
        x, obs, ids, names = _stack(parts, notes)
        var = pd.DataFrame({"gene_symbols": names}, index=pd.Index(ids, name="gene_ids"))
        if soups:
            first = {k: ~v[0].index.duplicated() for k, v in soups.items()}
            obsm["__soup__"] = {k: (v[0][first[k]].reindex(ids).fillna(0).to_numpy(), v[1]) for k, v in soups.items()}
        return x, obs, var, obsm, notes
    if det.kind == "seurat":
        tell(0.1, "reading the Seurat object")
        return read_seurat(det.path, notes)
    if det.kind == "h5mu":
        return _read_h5mu(det.path, notes)
    if det.kind == "loom":
        return _read_loom(det.path, notes)
    raise SingleCellError(f"No reader for {det.kind}.")


def _read_h5mu(p: Path, notes: list[str]):
    import h5py
    from anndata.io import read_elem

    with h5py.File(p, "r") as f:
        if "mod" not in f:
            raise SingleCellError("This .h5mu file has no parts (modalities) in it.")
        mods = list(f["mod"])
        rna = next((m for m in RNA_MODS if m in mods), None)
        if rna is None:
            raise SingleCellError(f"This .h5mu file has no RNA part. It has: {', '.join(mods)}.")
        a = read_elem(f["mod"][rna])
    others = [m for m in mods if m != rna]
    if others:
        notes.append(f"The file also holds {', '.join(others)}; the pages use the RNA part ({rna}). The rest is kept in your file "
                     "for later (scATAC and multiome pages).")
    if "counts" in a.layers:
        x, var = a.layers["counts"], a.var
    elif a.raw is not None:
        x, var = a.raw.X, a.raw.var
    else:
        x, var = a.X, a.var
    obsm = {k: np.asarray(v) for k, v in a.obsm.items() if getattr(v, "ndim", 0) == 2}
    return sp.csr_matrix(x, dtype=np.float32), a.obs.copy(), var.copy(), obsm, notes


def _read_loom(p: Path, notes: list[str]):
    import h5py

    with h5py.File(p, "r") as f:
        x = f["matrix"]
        m = sp.csr_matrix(x[()].T.astype(np.float32)) if x.shape[0] * x.shape[1] < 4e8 else None
        if m is None:
            raise SingleCellError("This loom file is too large to read here. Convert it to .h5ad with Scanpy (sc.read_loom) first.")
        ra, ca = f["row_attrs"], f["col_attrs"]
        dec = lambda a: np.array([s.decode() if isinstance(s, bytes) else str(s) for s in a[()]])  # noqa: E731
        genes = dec(ra["Gene"]) if "Gene" in ra else np.array([f"gene{i}" for i in range(m.shape[1])])
        ids = dec(ra["Accession"]) if "Accession" in ra else genes
        cells = dec(ca["CellID"]) if "CellID" in ca else np.array([f"cell{i}" for i in range(m.shape[0])])
        obs = pd.DataFrame({k: (dec(ca[k]) if ca[k].dtype.kind in "SOU" else ca[k][()]) for k in ca if k != "CellID" and ca[k].ndim == 1},
                           index=cells)
    return m, obs, pd.DataFrame({"gene_symbols": genes}, index=pd.Index(ids, name="gene_ids")), {}, notes


# ----------------------------------------------------------------------------- Seurat (.rds) without R


def _rds(path: Path) -> dict:
    try:
        import warnings

        with warnings.catch_warnings():  # rds2py lists the Bioconductor helpers it could use; none are needed here
            warnings.simplefilter("ignore")
            import rds2py

            return rds2py.read_rds(str(path))
    except Exception:  # noqa: BLE001 - some objects only the second parser reads
        try:
            return _rdata(path)
        except Exception as e:  # noqa: BLE001
            raise SingleCellError("This .rds file could not be read. If it is a Seurat object, save it again in R with saveRDS(), "
                                  "or export it as .h5ad.") from e


def _rdata(path: Path) -> dict:
    """The rdata parse tree as the same nested dicts rds2py makes."""
    import rdata

    def sym(t):
        if t is None:
            return None
        if t.info.type.name == "REF":
            t = t.referenced_object
        if t.info.type.name == "SYM":
            t = t.value
        v = t.value
        return v.decode() if isinstance(v, bytes) else v

    def pairs(a):
        out = []
        while a is not None and a.info.type.name == "LIST":
            out.append((sym(a.tag), a.value[0]))
            a = a.value[1]
        return out

    def conv(o):
        if o.info.type.name == "REF":
            o = o.referenced_object
        t = o.info.type.name
        attrs = {k: conv(v) for k, v in pairs(o.attributes)} if o.attributes is not None else {}
        if t == "S4":
            cls = attrs.pop("class", None)
            return {"type": "S4", "class_name": cls["data"][0] if cls else None, "attributes": attrs}
        if t == "STR":
            d = {"type": "string", "data": [None if x.value is None else x.value.decode("utf-8", "replace") for x in o.value]}
        elif t in ("INT", "LGL"):
            d = {"type": "integer" if t == "INT" else "boolean", "data": np.asarray(o.value)}
        elif t == "REAL":
            d = {"type": "double", "data": np.asarray(o.value)}
        elif t in ("VEC", "EXPR"):
            d = {"type": "vector", "data": [conv(x) for x in o.value]}
        elif t == "LIST":
            pr = pairs(o)
            d = {"type": "vector", "data": [conv(v) for _, v in pr]}
            attrs.setdefault("names", {"type": "string", "data": [k for k, _ in pr]})
        else:
            d = {"type": t.lower(), "data": None}
        if attrs:
            d["attributes"] = attrs
        return d

    return conv(rdata.parser.parse_file(str(path)).object)


def _a(x: dict | None, k: str):
    return ((x or {}).get("attributes") or {}).get(k)


def _vec(x: dict | None):
    if x is None:
        return None
    d, lv = x.get("data"), _a(x, "levels")
    if lv is not None:  # factor
        codes = np.ma.filled(np.ma.asarray(d).astype(float), np.nan)
        codes = np.where(np.isnan(codes) | (codes < 1) | (codes > 1e9), 0, codes).astype(int) - 1
        return pd.Categorical.from_codes(codes, list(lv["data"]))
    if x.get("type") == "integer" and d is not None:
        a = np.asarray(d)
        return np.where(a == -2147483648, np.nan, a) if (a == -2147483648).any() else a
    return np.asarray(d) if not isinstance(d, list) else d


def _names(x: dict | None) -> list[str]:
    n = _a(x, "names")
    return list(n["data"]) if n else []


def _rlist(x: dict | None) -> dict:
    return dict(zip(_names(x), (x or {}).get("data") or [], strict=False))


def _dimnames(x: dict):
    dn = _a(x, "Dimnames") or _a(x, "dimnames")
    if dn is None:
        return None, None
    a, b = dn["data"]
    get = lambda v: list(v["data"]) if v and v.get("data") is not None else None  # noqa: E731
    return get(a), get(b)


def _mat(x: dict):
    if x.get("type") == "S4" and _a(x, "i") is not None:  # dgCMatrix, features x cells
        i, pp, v, dim = (np.asarray(_a(x, k)["data"]) for k in ("i", "p", "x", "Dim"))
        r, c = _dimnames(x)
        return sp.csc_matrix((v.astype(np.float32), i, pp), shape=tuple(dim)), r, c
    if x.get("type") == "S4":
        raise SingleCellError(f"The counts are stored as '{x.get('class_name')}'. Counts kept in a separate folder on disk "
                              "(BPCells) can only be read with R: open the object in R, and save it as .h5ad.")
    d = np.asarray(x["data"])
    dim = _a(x, "dim")["data"]
    r, c = _dimnames(x)
    return d.reshape(tuple(dim), order="F"), r, c


def _frame(x: dict) -> pd.DataFrame:
    rn = _a(x, "row.names")
    idx = list(rn["data"]) if rn and rn.get("type") == "string" else None
    cols = {}
    for k, v in _rlist(x).items():
        val = _vec(v)
        if isinstance(val, (list, np.ndarray, pd.Categorical)) and len(val) == (len(idx) if idx else len(val)):
            cols[k] = val
    return pd.DataFrame(cols, index=idx)


def read_seurat(path: Path, notes: list[str] | None = None, assay: str | None = None):
    """counts (cells x genes), obs, var, obsm and notes of a Seurat object, read without R."""
    notes = notes if notes is not None else []
    o = _rds(path)
    if o.get("class_name") != "Seurat":
        cn = o.get("class_name") or o.get("type")
        if cn in ("SingleCellExperiment", "SummarizedExperiment"):
            raise SingleCellError("This .rds holds a SingleCellExperiment, not a Seurat object. In R, save it with "
                                  "zellkonverter::writeH5AD(sce, \"file.h5ad\") and open the .h5ad.")
        if cn == "seurat":
            raise SingleCellError("This is an old Seurat 2 object. In R, update it (UpdateSeuratObject) and save it again.")
        raise SingleCellError(f"This .rds file holds '{cn}', not a Seurat object.")
    obs = _frame(_a(o, "meta.data"))
    assays = _rlist(_a(o, "assays"))
    default = _vec(_a(o, "active.assay"))[0]

    def has_counts(a: dict) -> bool:
        if a["class_name"] == "Assay5":
            return any(k == "counts" or k.startswith("counts.") for k in _rlist(_a(a, "layers")))
        d = _a(_a(a, "counts"), "Dim")
        return d is not None and int(np.prod(np.asarray(d["data"]))) > 0

    if assay is None:
        assay = "RNA" if "RNA" in assays and has_counts(assays["RNA"]) else default
    a = assays[assay]
    if a["class_name"] == "Assay5":
        layers = _rlist(_a(a, "layers"))
        feats_map, cells_map = (_logmap(_a(a, k)) for k in ("features", "cells"))
        feats, cells = list(feats_map.index), list(cells_map.index)
        kind = "counts" if any(k == "counts" or k.startswith("counts.") for k in layers) else "data"
        parts = [k for k in layers if k == kind or k.startswith(kind + ".")]
        full = sp.lil_matrix((len(cells), len(feats)), dtype=np.float32) if len(parts) > 1 else None
        x = None
        for k in parts:
            m, _, _ = _mat(layers[k])
            m = sp.csr_matrix(m.T)
            if full is None:
                x = m
            else:
                ci, fi = np.where(cells_map[k].to_numpy())[0], np.where(feats_map[k].to_numpy())[0]
                full[np.ix_(ci, fi)] = m
        if full is not None:
            x = full.tocsr()
            notes.append(f"The object was split into {len(parts)} parts (layers); they are joined again.")
        extra = [k for k in layers if not (k.startswith("counts") or k.startswith("data") or k.startswith("scale.data"))]
        if extra:
            notes.append(f"Other layers in the object ({', '.join(extra)}) are not used.")
    else:
        kind = "counts" if has_counts(a) else "data"
        m, feats, cells = _mat(_a(a, kind))
        if feats is None:
            _, feats, cells = _mat(_a(a, "data"))
        x = sp.csr_matrix(m.T)
    if kind != "counts":
        notes.append(f"The '{assay}' part has no raw counts, only normalised values: plots work, tests between groups of animals "
                     "need the raw counts.")
    if assay != default:
        notes.append(f"The object's active part was '{default}'; the raw counts of '{assay}' are used instead.")
    others = [k for k in assays if k != assay]
    if others:
        notes.append(f"Other parts of the object ({', '.join(others)}) are not used.")
    if obs.index is not None and len(obs) == len(cells):
        obs = obs.loc[cells]
    _add_idents(obs, _a(o, "active.ident"), notes)
    obsm = {}
    for k, r in _rlist(_a(o, "reductions")).items():
        try:
            e, rn, _ = _mat(_a(r, "cell.embeddings"))
            obsm["X_" + k.lower()] = pd.DataFrame(e, index=rn).loc[cells].to_numpy(np.float32)
        except Exception:  # noqa: BLE001 - an embedding in a form that is not a table
            continue
    for c in obs.columns:  # dates and other classed numbers come across as plain numbers
        if isinstance(obs[c].dtype, pd.CategoricalDtype):
            obs[c] = obs[c].cat.remove_unused_categories()
    var = pd.DataFrame({"gene_symbols": feats}, index=pd.Index(feats, name="gene_ids"))
    return x.astype(np.float32), obs, var, obsm, notes


def _add_idents(obs: pd.DataFrame, x: dict | None, notes: list[str]) -> None:
    """The active identities (Idents in R) as a column. RenameIdents() writes the names of the cell types only there, not in the table."""
    v = _vec(x)
    if v is None:
        return
    if _names(x) and obs.index.is_unique:
        s = pd.Series(v, index=_names(x))
        s = s[~s.index.duplicated()].reindex(obs.index)
    elif len(v) == len(obs):
        s = pd.Series(v, index=obs.index)
    else:
        return
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.cat.remove_unused_categories()
    t = text(s)
    if t[t != ""].nunique() < 2 or any((text(obs[c]) == t).all() for c in obs):
        return  # one value, or already in the table
    name = IDENTS if IDENTS not in obs else IDENTS + "_r"
    obs[name] = s
    notes.append(f"The active identities of the object (Idents in R) are not in its table of cells; they are in the column '{name}'.")


def _logmap(x: dict) -> pd.DataFrame:
    m, r, c = _mat(x)
    return pd.DataFrame(np.asarray(m).astype(bool), index=r, columns=c)


# ----------------------------------------------------------------------------- write the .h5ad


def _key(det: Detected) -> str:
    h = hashlib.sha1(b"3")  # 2: converted files also keep the empty droplets; 3: and the active identities of Seurat
    for p in [det.path] + [s.path for s in det.samples] + [s.tags for s in det.samples if s.tags]:
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def converted_path(det: Detected) -> Path:
    return cache_root() / "converted" / f"{_key(det)}.h5ad"


def convert(det: Detected, progress=None) -> tuple[Path, list[str], bool]:
    """The .h5ad the pages open, its notes, and whether the file is raw (no UMAP yet, so QC and clustering come first)."""
    if det.kind == "h5ad":
        return det.path, [], False
    out = converted_path(det)
    meta = out.with_suffix(".json")
    if out.exists() and meta.exists():
        m = json.loads(meta.read_text())
        return out, m["notes"], m["raw"]
    import anndata as ad

    x, obs, var, obsm, notes = _tables(det, progress)
    soup = obsm.pop("__soup__", None)
    if x.shape[0] < 10:
        raise SingleCellError(f"Only {x.shape[0]} cells were found.")
    obs = obs.copy()
    obs.index = obs.index.astype(str)
    if not obs.index.is_unique:
        obs.index = pd.Index([f"{a}-{i}" for i, a in enumerate(obs.index)])
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str).astype("category")
    var = var.copy()
    var.index = var.index.astype(str)
    if not var.index.is_unique:
        var.index = pd.Index(pd.Series(var.index).where(~pd.Series(var.index).duplicated(), pd.Series(var.index) + "-dup").to_numpy())
    raw = not any(k.lower().endswith(("umap", "tsne")) for k in obsm)
    g = ad.AnnData(X=sp.csr_matrix(x), obs=obs, var=var, obsm={k: v for k, v in obsm.items() if len(v) == x.shape[0]})
    g.uns["labseq_source"] = json.dumps({"kind": det.kind, "path": str(det.path), "raw": raw})
    out.parent.mkdir(parents=True, exist_ok=True)
    if progress is not None:
        progress(0.85, "saving a copy the app can read")
    tmp = out.with_suffix(".part")
    g.write_h5ad(tmp)
    tmp.replace(out)
    if soup:
        names_ = list(soup)
        np.savez(soup_path(out), samples=np.array(names_, dtype="U"), counts=np.vstack([soup[k][0] for k in names_]),
                 empty=np.array([soup[k][1] for k in names_]), genes=var.index.to_numpy().astype("U"))
    meta.write_text(json.dumps({"notes": notes, "raw": raw, "kind": det.kind, "source": str(det.path)}))
    return out, notes, raw


def soup_path(h5ad: str | Path) -> Path:
    """Where the counts of the empty droplets of a converted file are kept (genes in the order of the file)."""
    p = Path(h5ad)
    return p.with_name(p.stem + ".soup.npz")


def scan_any(path: str | Path, progress=None):
    """:func:`labseq.core.singlecell.scan` for every file type the app opens (others are converted to .h5ad first)."""
    from labseq.core import singlecell as C

    det = detect(path)
    if det.kind == "h5ad":
        return C.scan(det.path)
    out, notes, raw = convert(det, progress)
    sc = C.scan(out)
    sc.notes = [f"Read from {KIND_LABEL.get(det.kind, det.kind)}: {Path(path).name} (the original is unchanged)."] + list(notes) + list(sc.notes)
    sc.__dict__["original"] = str(Path(path).expanduser())
    sc.__dict__["raw"] = raw
    return sc
