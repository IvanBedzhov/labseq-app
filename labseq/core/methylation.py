"""DNA methylation data (EM-seq, E5hmC-seq, WGBS, TAB-seq, oxBS…): per-CpG calls, samples, QC and regions.

Starts from methylation calls, the way RNA-seq starts from counts (no alignment). Readers:

* Bismark coverage files (``*.bismark.cov.gz``: chrom, start, end, %, methylated, unmethylated)
* Bismark CpG / cytosine reports (``*.CpG_report.txt.gz``, ``*.CX_report.txt.gz``: chrom, pos, strand, meth,
  unmeth, context, trinucleotide); CHH calls in a cytosine report give the conversion rate
* MethylDackel bedGraphs (``*_CpG.bedGraph``: track line, chrom, start, end, %, meth, unmeth)
* bedMethyl: ENCODE WGBS (11 columns: …, coverage, %) and modkit / nanopore (18 columns, mod code m / h)
* Biscuit ``vcf2bed`` beta values (chrom, start, end, beta, coverage)

Both strands of a CpG are merged into one site (at the C of the + strand). Spike-in contigs (unmethylated lambda,
methylated pUC19, chrL / chrP / J02459 / L09137) are taken out of the genome and kept for the conversion QC.

Marks: ``total`` = 5mC + 5hmC (EM-seq, WGBS and other bisulfite / enzymatic methods read both as methylated),
``5hmC`` (E5hmC-seq, TAB-seq, ACE-seq), ``5mC`` (oxBS-seq, or derived: total minus 5hmC of the same DNA).
"""

from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labseq.core.chromatin import ChromData
from labseq.core.io import InputError

MARKS = {"total": "5mC + 5hmC (EM-seq / WGBS)", "5hmC": "5hmC (E5hmC-seq / TAB-seq)", "5mC": "5mC only"}
MARK_SHORT = {"total": "5mC+5hmC", "5hmC": "5hmC", "5mC": "5mC"}
METH_EXT = (".cov", ".cov.gz", ".bedgraph", ".bedgraph.gz", ".bed", ".bed.gz", ".txt", ".txt.gz", ".tsv",
            ".tsv.gz", ".bedmethyl", ".bedmethyl.gz")
SPIKES = {  # name -> (pattern of contig names, expected methylation)
    "lambda": (re.compile(r"lambda|J02459|NC_001416|^chrL$|^L$", re.I), "unmethylated"),
    "pUC19": (re.compile(r"puc19|L09137|^chrP$", re.I), "CpG-methylated"),
}
_NAME_SUFFIX = re.compile(r"(\.gz|\.cov|\.bismark|\.deduplicated|\.bedGraph|\.bedgraph|\.bedMethyl|\.bedmethyl|"
                          r"\.bed|\.txt|\.tsv|_CpG|\.CpG_report|\.CX_report|_report|\.CpG|_val_1|_trimmed|_bismark_bt2"
                          r"|_pe|_se|\.sorted|\.markdup|_markdup|\.dedup)+$", re.I)


def sample_from_file(name: str) -> str:
    base = Path(str(name)).name
    for _ in range(4):
        new = _NAME_SUFFIX.sub("", base)
        if new == base:
            break
        base = new
    return base


@dataclass
class Calls:
    """One sample's CpG calls: + strand C position (0-based), methylated and total reads."""

    chrom: pd.Categorical
    pos: np.ndarray  # int64
    meth: np.ndarray  # int32
    cov: np.ndarray  # int32
    fmt: str = ""
    spikes: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> (meth, cov) of its CpGs
    chh: tuple[int, int] | None = None  # (meth, cov) of CHH calls, when the file had them


@dataclass
class MethData(ChromData):
    """Methylation of several samples on the CpGs covered in any of them.

    ``cpg`` has one row per CpG (chrom, pos); ``meth`` / ``cov`` are CpG x sample read counts (0 = not covered).
    ``consensus`` (regions used for the comparisons) and ``genes`` follow :class:`ChromData`, so the
    Integrate page, the gene card and the genome browser treat a methylation dataset like a chromatin one.
    """

    cpg: pd.DataFrame | None = None
    meth: np.ndarray | None = None
    cov: np.ndarray | None = None
    qc: pd.DataFrame | None = None  # per sample: format, CpGs, coverage, global %, spike-ins, CHH, conversion
    mbias: dict[str, pd.DataFrame] = field(default_factory=dict)  # sample -> Bismark M-bias (CpG, read 1/2)
    files: dict[str, str] = field(default_factory=dict)
    region_sets: dict[str, pd.DataFrame] = field(default_factory=dict)  # name -> chrom, start, end, name

    @property
    def name(self) -> str:
        return "DNA methylation"

    def marks(self) -> list[str]:
        """Marks present, with 5mC derived when total and 5hmC samples can be paired."""
        have = list(dict.fromkeys(self.samples["mark"].astype(str)))
        out = [m for m in ("total", "5hmC", "5mC") if m in have]
        if "total" in have and "5hmC" in have and "5mC" not in have and pairs(self):
            out.append("5mC")
        return out

    def chrom_sizes(self) -> dict[str, int]:
        if self.cpg is None or self.cpg.empty:
            return {}
        return {str(c): int(v) + 1 for c, v in self.cpg.groupby("chrom", sort=False, observed=True)["pos"].max().items()}


# --------------------------------------------------------------------------- reading


def _open_binary(src):
    """The uncompressed bytes of a path or an uploaded file, as a stream."""
    if isinstance(src, (str, Path)):
        with open(src, "rb") as f:
            magic = f.read(2)
        return gzip.open(src, "rb") if magic == b"\x1f\x8b" else open(src, "rb")  # noqa: SIM115
    if hasattr(src, "seek"):
        src.seek(0)
    raw = io.BytesIO(src.getvalue() if hasattr(src, "getvalue") else src.read() if hasattr(src, "read") else bytes(src))
    magic = raw.read(2)
    raw.seek(0)
    return gzip.open(raw, "rb") if magic == b"\x1f\x8b" else raw


def _open_text(src) -> io.TextIOBase:
    return io.TextIOWrapper(_open_binary(src), encoding="utf-8", errors="replace")


def _first_data_line(lines: list[str]) -> list[str] | None:
    for ln in lines:
        if ln.startswith(("track", "#", "browser")) or not ln.strip():
            continue
        return ln.rstrip("\n").split("\t") if "\t" in ln else ln.split()
    return None


def detect_format(lines: list[str]) -> str:
    """bismark_cov / cpg_report / methyldackel / bedmethyl_encode / bedmethyl_modkit / biscuit, or ''."""
    if any(ln.startswith("track") and "methyl" in ln.lower() for ln in lines[:3]):
        return "methyldackel"
    f = _first_data_line(lines)
    if f is None:
        return ""
    n = len(f)

    def num(i):
        try:
            float(f[i])
            return True
        except (ValueError, IndexError):
            return False

    if n >= 7 and f[2] in ("+", "-") and num(3) and num(4) and f[5] in ("CG", "CHG", "CHH"):
        return "cpg_report"
    if n >= 18 and num(9) and num(10) and num(11):
        return "bedmethyl_modkit"
    if n >= 11 and f[5] in ("+", "-", ".") and num(9) and num(10):
        return "bedmethyl_encode"
    if n == 6 and all(num(i) for i in (1, 2, 3, 4, 5)):
        return "bismark_cov" if int(float(f[1])) == int(float(f[2])) else "methyldackel"
    if n == 5 and all(num(i) for i in (1, 2, 3, 4)) and float(f[3]) <= 1.0:
        return "biscuit"
    return ""


FORMAT_NAMES = {"bismark_cov": "Bismark coverage", "cpg_report": "Bismark CpG / cytosine report",
                "methyldackel": "MethylDackel bedGraph", "bedmethyl_encode": "bedMethyl (ENCODE)",
                "bedmethyl_modkit": "bedMethyl (modkit)", "biscuit": "Biscuit beta values"}


# column of each value per format: position, strand, context or modification code, and the numbers
_COLUMNS = {"bismark_cov": (1, None, None, (4, 5)), "cpg_report": (1, 2, 5, (3, 4)),
            "methyldackel": (1, None, None, (4, 5)), "bedmethyl_encode": (1, 5, None, (9, 10)),
            "bedmethyl_modkit": (1, 5, 3, (9, 11)), "biscuit": (1, None, None, (3, 4))}


def _blocks(src, fmt: str, skip: int, tabs: bool):
    """The file in blocks of a few hundred thousand lines: chromosome (codes, names), position, strand is −, context
    (codes, names) and the two number columns. A whole genome has over 40 million lines (both strands of 20 million
    CpGs), far too many to hold as text."""
    pos, strand, ctx, nums = _COLUMNS[fmt]
    text = [c for c in (0, strand, ctx) if c is not None]

    def out(codes, names, get):
        minus = None
        if strand is not None:
            k, u = get(strand)
            minus = np.isin(k, [i for i, x in enumerate(u) if x == "-"])
        return (codes, names, np.asarray(get(pos)), minus, get(ctx) if ctx is not None else None,
                *(np.asarray(get(c)) for c in nums))

    if tabs:
        import pyarrow as pa
        import pyarrow.csv as pc

        words = pa.dictionary(pa.int32(), pa.string())
        types = {f"f{c}": words for c in text} | {f"f{pos}": pa.int64()} | {f"f{c}": pa.float64() for c in nums}
        started = False
        try:
            with _open_binary(src) as f:
                r = pc.open_csv(f, pc.ReadOptions(autogenerate_column_names=True, skip_rows=skip, block_size=1 << 24),
                                pc.ParseOptions(delimiter="\t", quote_char=False),
                                pc.ConvertOptions(include_columns=list(types), column_types=types))
                for t in r:
                    def get(c, t=t):
                        x = t.column(f"f{c}")
                        if c in text:
                            return x.indices.to_numpy(zero_copy_only=False), x.dictionary.to_pylist()
                        return x.to_numpy(zero_copy_only=False)
                    codes, names = get(0)
                    started = True
                    yield out(codes, names, get)
            return
        except pa.ArrowInvalid:
            if started:  # a line of another shape far into the file
                raise InputError("A line of this file does not fit its format (is the file complete?).") from None
    with _open_binary(src) as f:
        for d in pd.read_csv(f, sep="\t" if tabs else r"\s+", header=None, comment="#", skiprows=skip,
                             usecols=[*text, pos, *nums], dtype=dict.fromkeys(text, str), chunksize=500_000):
            def get(c, d=d):
                return pd.factorize(d[c]) if c in text else d[c].to_numpy(float)
            codes, names = get(0)
            yield out(codes, names, get)


def read_calls(src, name: str = "", mark: str = "total") -> Calls:
    """Read one sample's methylation calls (format detected from the content)."""
    with _open_text(src) as fh:
        head = [fh.readline() for _ in range(5)]
        fmt = detect_format([h for h in head if h])
        if not fmt:
            raise InputError(f"{name or 'This file'} doesn't look like methylation calls. Expected a Bismark "
                             "coverage or CpG report, a MethylDackel bedGraph, a bedMethyl or a Biscuit file.")
    skip = sum(1 for h in head if h.startswith(("track", "#", "browser")))
    contigs: dict[str, int] = {}
    parts, chh = [], [0, 0]
    for codes, names, pos, minus, ctx, x, y in _blocks(src, fmt, skip, "\t" in head[skip]):
        lut = np.array([contigs.setdefault(str(n), len(contigs)) for n in names] or [0], dtype=np.int64)
        code = lut[codes]
        keep = np.ones(len(pos), dtype=bool)
        kind = np.zeros(len(pos), dtype=np.int8)
        if fmt in ("bismark_cov", "methyldackel"):
            meth, cov = x, x + y
        elif fmt == "cpg_report":
            meth, cov = x, x + y
            k, u = ctx
            h = np.isin(k, [i for i, v in enumerate(u) if v == "CHH"])
            chh = [chh[0] + int(meth[h].sum()), chh[1] + int(cov[h].sum())]
            keep = np.isin(k, [i for i, v in enumerate(u) if v == "CG"])
        elif fmt == "bedmethyl_encode":
            cov, meth = x, np.rint(x * y / 100)
        elif fmt == "bedmethyl_modkit":
            cov, meth = x, y
            k, u = ctx
            kind = np.array([{"m": 1, "h": 2}.get(v, 0) for v in u] or [0], dtype=np.int8)[k]
        else:  # biscuit
            cov, meth = y, np.rint(y * x)
        pos = pos.astype(np.int64) - (1 if fmt in ("bismark_cov", "cpg_report") else 0)
        if minus is not None:  # the G of a CpG on the - strand is one base after the + C
            pos = np.where(minus, pos - 1, pos)
        keep &= cov > 0
        parts.append((code[keep] << 32 | pos[keep], meth[keep].astype(np.int32), cov[keep].astype(np.int32), kind[keep],
                      minus[keep] if fmt == "bedmethyl_modkit" and minus is not None else None))
    if not parts:
        raise InputError(f"{name or 'This file'} is empty.")
    key, meth, cov, kind = (np.concatenate([p[i] for p in parts]) for i in range(4))
    minus = np.concatenate([p[4] for p in parts]) if parts[0][4] is not None else None
    del parts
    if fmt == "bedmethyl_modkit" and kind.any():
        want = {"5hmC": (2,), "5mC": (1,)}.get(mark, (1, 2))  # total: 5mC and 5hmC rows of the same reads
        if np.isin(want, kind).any():
            k = np.isin(kind, want)
            key, meth, cov, minus = key[k], meth[k], cov[k], minus[k]
        if len(want) == 2:
            order = np.lexsort((minus, key))
            key, meth, cov, minus = key[order], meth[order], cov[order], minus[order]
            st = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (minus[1:] != minus[:-1])]) if len(key) else []
            if len(st):
                key, meth, cov = key[st], np.add.reduceat(meth, st), np.maximum.reduceat(cov, st)
    # spike-in contigs out of the genome, into the QC; chromosomes in natural order (chr1, chr2 … chr10)
    spikes, code = {}, key >> 32
    drop = np.zeros(len(key), dtype=bool)
    for sp, (pat, _exp) in SPIKES.items():
        hit = [i for c, i in contigs.items() if pat.search(c)]
        if hit:
            m = np.isin(code, hit)
            if m.any():
                spikes[sp] = (int(meth[m].sum()), int(cov[m].sum()))
                drop |= m
    if drop.any():
        key, meth, cov, code = key[~drop], meth[~drop], cov[~drop], code[~drop]
    present = np.flatnonzero(np.bincount(code, minlength=len(contigs))) if len(code) else []
    by_code = {i: c for c, i in contigs.items()}
    cats = sorted((by_code[int(i)] for i in present), key=_chrom_key)
    lut = np.zeros(len(contigs), dtype=np.int64)
    for i, c in enumerate(cats):
        lut[contigs[c]] = i
    key = lut[code] << 32 | (key & 0xFFFFFFFF)
    key, meth, cov = _merge_strands(key, meth, cov, stranded=_COLUMNS[fmt][1] is not None)
    chrom = pd.Categorical.from_codes((key >> 32).astype(np.int16), categories=cats)
    return Calls(chrom, key & 0xFFFFFFFF, meth, cov, fmt, spikes, tuple(chh) if chh[1] else None)


def _merge_strands(key: np.ndarray, meth: np.ndarray, cov: np.ndarray, stranded: bool):
    """One site per CpG (``key``: chromosome code and position in one number). Unstranded files list the two Cs of a
    CpG at p and p+1: pair them left to right."""
    if len(key) < 2:
        return key, meth, cov
    if (key[1:] < key[:-1]).any():
        order = np.argsort(key, kind="stable")
        key, meth, cov = key[order], meth[order], cov[order]
    if not stranded:
        # in a run of positions one apart, every second one is the other strand of the site before it
        idx = np.arange(len(key))
        first = np.r_[True, key[1:] != key[:-1] + 1]
        second = (idx - np.maximum.accumulate(np.where(first, idx, 0))) % 2 == 1
        key = np.where(second, key - 1, key)
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    if len(st) < len(key):
        key, meth, cov = key[st], np.add.reduceat(meth, st), np.add.reduceat(cov, st)
    return key, meth, cov


def read_mbias(src) -> pd.DataFrame | None:
    """Bismark M-bias report: CpG methylation % by position in read 1 (and read 2)."""
    with _open_text(src) as fh:
        text = fh.read()
    rows = []
    for block in re.split(r"\n(?=C\w+ context \()", "\n" + text):
        m = re.match(r"\s*CpG context \((R\d)\)", block)
        if not m:
            continue
        for ln in block.splitlines()[3:]:
            f = ln.split("\t")
            if len(f) >= 4 and f[0].strip().isdigit():
                rows.append((m.group(1), int(f[0]), float(f[3])))
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["read", "position", "pct"])


def combine(calls: dict[str, Calls]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """CpGs covered in any sample, and CpG x sample methylated / total read matrices."""
    chroms = {s: c.chrom if isinstance(c.chrom, pd.Categorical) else pd.Categorical(c.chrom) for s, c in calls.items()}
    cats = sorted({str(x) for c in chroms.values() for x in c.categories}, key=_chrom_key)
    where = {c: i for i, c in enumerate(cats)}

    def keys(s: str) -> np.ndarray:
        lut = np.array([where[str(x)] for x in chroms[s].categories] or [0], dtype=np.int64)
        return lut[chroms[s].codes] << 32 | calls[s].pos

    allk = np.array([], dtype=np.int64)
    for s in calls:
        k = keys(s)
        both = np.concatenate([allk, k])
        both.sort(kind="stable")  # two sorted runs: merged in one pass
        allk = both[np.r_[True, both[1:] != both[:-1]]]
    M = np.zeros((len(allk), len(calls)), dtype=np.int32)
    N = np.zeros((len(allk), len(calls)), dtype=np.int32)
    for j, (s, c) in enumerate(calls.items()):
        idx = np.searchsorted(allk, keys(s))
        M[idx, j] = c.meth
        N[idx, j] = c.cov
    cpg = pd.DataFrame({"chrom": pd.Categorical.from_codes((allk >> 32).astype(np.int16), categories=cats),
                        "pos": allk & 0xFFFFFFFF})
    return cpg, M, N


def _chrom_key(c: str):
    s = re.sub(r"^chr", "", str(c), flags=re.I)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def qc_table(calls: dict[str, Calls], samples: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for s, c in calls.items():
        r = {"format": FORMAT_NAMES.get(c.fmt, c.fmt), "mark": str(samples.loc[s, "mark"]) if s in samples.index
             else "total", "CpGs": len(c.pos), "mean coverage": float(c.cov.mean()) if len(c.cov) else 0.0,
             "CpGs ≥ 5x (%)": float((c.cov >= 5).mean() * 100) if len(c.cov) else 0.0,
             "global methylation (%)": float(c.meth.sum() / max(c.cov.sum(), 1) * 100)}
        lam = c.spikes.get("lambda")
        puc = c.spikes.get("pUC19")
        r["lambda methylation (%)"] = lam[0] / lam[1] * 100 if lam and lam[1] else np.nan
        r["pUC19 methylation (%)"] = puc[0] / puc[1] * 100 if puc and puc[1] else np.nan
        r["CHH methylation (%)"] = c.chh[0] / c.chh[1] * 100 if c.chh and c.chh[1] else np.nan
        # conversion: unmethylated lambda (best), else CHH (nearly unmethylated in most mammalian cells)
        ref = r["lambda methylation (%)"] if not np.isnan(r["lambda methylation (%)"]) else r["CHH methylation (%)"]
        r["conversion (%)"] = 100 - ref if not np.isnan(ref) else np.nan
        r["conversion from"] = ("lambda spike-in" if not np.isnan(r["lambda methylation (%)"]) else
                                "CHH calls" if not np.isnan(r["CHH methylation (%)"]) else "")
        rows[s] = r
    return pd.DataFrame(rows).T.infer_objects()


def qc_from_counts(md: MethData) -> pd.DataFrame:
    """QC table from the count matrices alone (no spike-in or CHH information), for data built without files."""
    rows = {}
    for j, s in enumerate(md.samples.index):
        n = md.cov[:, j]
        m = md.meth[:, j]
        seen = n > 0
        rows[s] = {"format": "counts", "mark": str(md.samples.loc[s, "mark"]), "CpGs": int(seen.sum()),
                   "mean coverage": float(n[seen].mean()) if seen.any() else 0.0,
                   "CpGs ≥ 5x (%)": float((n[seen] >= 5).mean() * 100) if seen.any() else 0.0,
                   "global methylation (%)": float(m.sum() / max(n.sum(), 1) * 100),
                   "lambda methylation (%)": np.nan, "pUC19 methylation (%)": np.nan,
                   "CHH methylation (%)": np.nan, "conversion (%)": np.nan, "conversion from": ""}
    return pd.DataFrame(rows).T.infer_objects()


# --------------------------------------------------------------------------- samples


def default_samples(names: list[str]) -> pd.DataFrame:
    """Guess group / replicate / mark from file names like WT_1_5hmC, KO-rep2-EMseq."""
    rows = {}
    for n in names:
        low = n.lower()
        mark = "5hmC" if re.search(r"5hmc|hmc|e5hmc|tab|ace", low) else "total"
        rest = re.sub(r"[_\-.]?(e?5hmc|hmc|em-?seq|emseq|wgbs|5mc|tab-?seq|ace-?seq)", "", n, flags=re.I)
        m = re.match(r"(.+?)[_\-.]?(?:rep|r)?(\d+)$", rest, re.I)
        group, rep = (m.group(1), m.group(2)) if m else (rest, "1")
        rows[n] = {"group": group.strip("_-.") or n, "replicate": rep, "mark": mark}
    df = pd.DataFrame(rows).T
    df.index.name = "sample"
    df["pair"] = df["group"].astype(str) + "_" + df["replicate"].astype(str)
    return df


def check_samples(samples: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    s = samples.copy()
    s.index = s.index.astype(str)
    missing = [n for n in names if n not in s.index]
    if missing:
        raise InputError("These files have no row in the sample sheet: " + ", ".join(missing[:6]))
    s = s.loc[names]
    if "group" not in s.columns:
        raise InputError("The sample sheet needs a 'group' column (e.g. WT / KO).")
    if "replicate" not in s.columns:
        s["replicate"] = s.groupby("group").cumcount() + 1
    if "mark" not in s.columns:
        s["mark"] = "total"
    s["mark"] = s["mark"].astype(str).map(_norm_mark)
    if "pair" not in s.columns or s["pair"].astype(str).isin(["", "nan"]).all():
        s["pair"] = s["group"].astype(str) + "_" + s["replicate"].astype(str)
    return s


def _norm_mark(v: str) -> str:
    low = str(v).strip().lower().replace(" ", "")
    if "hmc" in low or low in ("e5hmc", "e5hmc-seq", "tab", "tab-seq", "ace"):
        return "5hmC"
    if low in ("5mc", "oxbs", "oxbs-seq", "5mconly", "true5mc"):
        return "5mC"
    return "total"


def pairs(md: MethData) -> list[tuple[str, str]]:
    """(total sample, 5hmC sample) of the same DNA (same 'pair' value)."""
    s = md.samples
    out = []
    for _p, g in s.groupby(s["pair"].astype(str)):
        t = list(g.index[g["mark"] == "total"])
        h = list(g.index[g["mark"] == "5hmC"])
        if t and h:
            out.append((t[0], h[0]))
    return out


def load(files: dict[str, object], samples: pd.DataFrame | None = None, mbias: dict[str, object] | None = None,
         progress=None) -> MethData:
    """Read every sample's calls and combine them (``files``: sample -> path or uploaded file)."""
    if not files:
        raise InputError("No methylation files were given.")
    names = list(files)
    samples = check_samples(samples, names) if samples is not None else default_samples(names)
    calls = {}
    for i, (s, src) in enumerate(files.items()):
        if progress is not None:
            progress(i / len(files) * 0.9, f"Reading {s}")
        calls[s] = read_calls(src, s, str(samples.loc[s, "mark"]))
        if not len(calls[s].pos):
            raise InputError(f"{s}: no CpG calls with reads in this file.")
    cpg, M, N = combine(calls)
    md = MethData(assay="meth", samples=samples, cpg=cpg, meth=M, cov=N, qc=qc_table(calls, samples),
                  files={s: str(v) for s, v in files.items() if isinstance(v, (str, Path))})
    for s, src in (mbias or {}).items():
        try:
            mb = read_mbias(src)
            if mb is not None:
                md.mbias[s] = mb
        except Exception:  # noqa: BLE001 - optional QC file
            continue
    fmts = sorted(set(md.qc["format"]))
    md.log.append(f"{len(names)} samples ({', '.join(fmts)}), {len(cpg):,} CpGs covered in at least one sample; "
                  "both strands of each CpG merged.")
    if progress is not None:
        progress(1.0, "Done")
    return md


def scan_folder(folder: str | Path) -> tuple[dict[str, str], dict[str, str]]:
    """Methylation call files and Bismark M-bias reports in a folder (e.g. nf-core/methylseq results)."""
    root = Path(folder)
    if not root.is_dir():
        raise InputError(f"Folder not found: {folder}")
    calls: dict[str, str] = {}
    mbias: dict[str, str] = {}
    pref = ("cov.gz", ".cov", "cpg_report", "bedgraph", "bedmethyl", ".bed")
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if "m-bias" in low or "mbias" in low:
            if low.endswith(".txt"):
                mbias[sample_from_file(p.name.split(".M-bias")[0].split("_M-bias")[0])] = str(p)
            continue
        if "splitting_report" in low or "chh" in low and "cx_report" not in low or "chg" in low:
            continue
        if any(k in low for k in pref) and low.endswith(METH_EXT):
            s = sample_from_file(p.name)
            # one file per sample: prefer a CpG report (has strands), then coverage, then others
            rank = 0 if "cpg_report" in low else 1 if "cov" in low else 2
            old = calls.get(s)
            if old is None or rank < (0 if "cpg_report" in old.lower() else 1 if "cov" in old.lower() else 2):
                calls[s] = str(p)
    return calls, mbias


# --------------------------------------------------------------------------- regions


def site_index(md: MethData, chrom: str) -> tuple[int, int]:
    """Rows of ``md.cpg`` on one chromosome (rows are sorted by chromosome, then position)."""
    codes = md.cpg["chrom"].cat.codes.to_numpy()
    try:
        k = list(md.cpg["chrom"].cat.categories).index(chrom)
    except ValueError:
        return 0, 0
    return int(np.searchsorted(codes, k, "left")), int(np.searchsorted(codes, k, "right"))


def region_sums(md: MethData, regions: pd.DataFrame, cols: list[int] | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Methylated reads, total reads (regions x samples) and CpGs per region (sites covered in any sample)."""
    cols = list(range(md.meth.shape[1])) if cols is None else cols
    nr = len(regions)
    Mr = np.zeros((nr, len(cols)), dtype=np.int64)
    Nr = np.zeros((nr, len(cols)), dtype=np.int64)
    ncpg = np.zeros(nr, dtype=np.int64)
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    rchrom = regions["chrom"].astype(str).to_numpy()
    rs = regions["start"].to_numpy(np.int64)
    re_ = regions["end"].to_numpy(np.int64)
    for c in pd.unique(rchrom):
        a, b = site_index(md, c)
        sel = np.flatnonzero(rchrom == c)
        if b <= a:
            continue
        pos = pos_all[a:b]
        cm = np.vstack([np.zeros((1, len(cols)), np.int64), np.cumsum(md.meth[a:b][:, cols], axis=0, dtype=np.int64)])
        cn = np.vstack([np.zeros((1, len(cols)), np.int64), np.cumsum(md.cov[a:b][:, cols], axis=0, dtype=np.int64)])
        lo = np.searchsorted(pos, rs[sel], "left")
        hi = np.searchsorted(pos, re_[sel], "left")
        Mr[sel] = cm[hi] - cm[lo]
        Nr[sel] = cn[hi] - cn[lo]
        ncpg[sel] = hi - lo
    return Mr, Nr, ncpg


def measured_windows(md: MethData, samples: list[str], min_frac: float = 0.5, min_cov: int = 5) -> pd.DataFrame:
    """1 kb windows with at least ``min_cov`` reads on CpGs in ``min_frac`` of ``samples``: elsewhere the
    methylation is unknown, not low. Same windows as the methylated ones of the import."""
    tl = tiles(md, 1000, 3)
    cols = [i for i, s in enumerate(md.samples.index) if s in set(samples)]
    if not cols or tl.empty:
        return tl.iloc[:0][["chrom", "start", "end"]]
    _, N, _ = region_sums(md, tl, cols)
    need = max(1, int(np.ceil(min_frac * len(cols))))
    return tl.loc[(N >= min_cov).sum(axis=1) >= need, ["chrom", "start", "end"]]


def tiles(md: MethData, size: int = 1000, min_cpg: int = 3) -> pd.DataFrame:
    """Windows of ``size`` bp along the covered genome with at least ``min_cpg`` CpGs."""
    b = md.cpg["pos"].to_numpy(np.int64) // size
    c = md.cpg["chrom"].cat.codes.to_numpy()
    st = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (c[1:] != c[:-1])]) if len(b) else np.array([], int)
    st = st[np.diff(np.r_[st, len(b)]) >= min_cpg]  # the rows are sorted, so a window is one run of them
    out = pd.DataFrame({"chrom": md.cpg["chrom"].cat.categories.astype(str).to_numpy()[c[st]], "start": b[st] * size})
    out["end"] = out["start"] + size
    out.index = out["chrom"] + ":" + out["start"].astype(str) + "-" + out["end"].astype(str)
    return out


def cpg_islands(md: MethData, window: int = 200, min_density: float = 0.07, min_len: int = 300) -> pd.DataFrame:
    """CpG island-like regions from CpG density (no genome sequence needed): runs where 200 bp windows have
    at least 7 CpGs per 100 bp (the genome average is about 1), merged and at least 300 bp long."""
    rows = []
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    for c in md.cpg["chrom"].cat.categories:
        a, b = site_index(md, c)
        if b - a < 3:
            continue
        pos = pos_all[a:b]
        n_in = np.searchsorted(pos, pos + window, "left") - np.arange(len(pos))
        dense = n_in >= min_density * window
        if not dense.any():
            continue
        st = pos[dense]
        en = pos[dense] + window
        # merge overlapping windows
        brk = np.flatnonzero(st[1:] > en[:-1]) + 1
        for s_, e_ in zip(np.split(st, brk), np.split(en, brk), strict=True):
            if e_.max() - s_.min() >= min_len:
                rows.append((str(c), int(s_.min()), int(e_.max())))
    out = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    out.index = "CGI_" + out["chrom"] + ":" + out["start"].astype(str)
    return out


def shores(cgi: pd.DataFrame, width: int = 2000) -> pd.DataFrame:
    left = pd.DataFrame({"chrom": cgi["chrom"], "start": (cgi["start"] - width).clip(lower=0), "end": cgi["start"]})
    right = pd.DataFrame({"chrom": cgi["chrom"], "start": cgi["end"], "end": cgi["end"] + width})
    out = pd.concat([left, right])
    out.index = "shore_" + out["chrom"] + ":" + out["start"].astype(str)
    return out[~out.index.duplicated()]


def promoters(genes: pd.DataFrame, up: int = 1000, down: int = 500, coding_only: bool = True) -> pd.DataFrame:
    g = genes
    if coding_only and "biotype" in g and (g["biotype"] == "protein_coding").any():
        g = g[g["biotype"] == "protein_coding"]
    tss = np.where(g["strand"] == "-", g["end"], g["start"]).astype(np.int64)
    plus = (g["strand"] != "-").to_numpy()
    start = np.where(plus, tss - up, tss - down)
    end = np.where(plus, tss + down, tss + up)
    out = pd.DataFrame({"chrom": g["chrom"].astype(str).to_numpy(), "start": np.maximum(start, 0), "end": end,
                        "gene_name": g["gene_name"].astype(str).to_numpy()}, index="prom_" + g.index.astype(str))
    return out


def gene_bodies(genes: pd.DataFrame, coding_only: bool = True) -> pd.DataFrame:
    g = genes
    if coding_only and "biotype" in g and (g["biotype"] == "protein_coding").any():
        g = g[g["biotype"] == "protein_coding"]
    out = pd.DataFrame({"chrom": g["chrom"].astype(str), "start": g["start"].astype(np.int64),
                        "end": g["end"].astype(np.int64), "gene_name": g["gene_name"].astype(str)})
    out.index = "body_" + g.index.astype(str)
    return out


REGION_KINDS = {
    "promoters": "Promoters (TSS −1 kb to +0.5 kb)",
    "cgi": "CpG islands (from CpG density)",
    "shores": "CpG island shores (± 2 kb)",
    "shelves": "CpG island shelves (2-4 kb)",
    "bodies": "Gene bodies",
    "tiles": "1 kb windows (genome-wide)",
}


def build_regions(md: MethData, kind: str) -> pd.DataFrame:
    """A region set by name (built-in kinds, or one added from a BED / a chromatin dataset)."""
    if kind in md.region_sets:
        return md.region_sets[kind]
    if kind == "tiles":
        r = tiles(md)
    elif kind == "cgi":
        r = cpg_islands(md)
    elif kind == "shores":
        r = shores(build_regions(md, "cgi"))
    elif kind == "shelves":
        from labseq.analysis.methylation import shelves

        r = shelves(build_regions(md, "cgi"))
    elif kind in ("promoters", "bodies"):
        if md.genes is None:
            raise InputError("Promoters and gene bodies need gene models: pick a genome on the Import page.")
        r = promoters(md.genes.genes) if kind == "promoters" else gene_bodies(md.genes.genes)
        have = set(md.cpg["chrom"].cat.categories)
        r = r[r["chrom"].isin(have)]
    else:
        raise InputError(f"Unknown region set: {kind}")
    md.region_sets[kind] = r
    return r


def read_bed_regions(src, name: str = "") -> pd.DataFrame:
    with _open_text(src) as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith(("track", "#", "browser"))]
    if not lines:
        raise InputError(f"{name or 'The BED file'} is empty.")
    df = pd.read_csv(io.StringIO("".join(lines)), sep="\t", header=None, dtype={0: str})
    if df.shape[1] < 3:
        raise InputError("A BED file needs at least 3 columns: chromosome, start, end.")
    out = pd.DataFrame({"chrom": df[0].astype(str), "start": df[1].astype(np.int64), "end": df[2].astype(np.int64)})
    if df.shape[1] >= 4:
        out["name"] = df[3].astype(str)
    out.index = out["chrom"] + ":" + out["start"].astype(str) + "-" + out["end"].astype(str)
    return out[~out.index.duplicated()]


# --------------------------------------------------------------------------- views


def beta(md: MethData, min_cov: int = 1) -> pd.DataFrame:
    """Methylation fraction per CpG and sample (NaN where coverage < min_cov)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        b = md.meth / md.cov
    b[md.cov < min_cov] = np.nan
    return pd.DataFrame(b, columns=md.samples.index)


def mark_counts(md: MethData, mark: str, M: np.ndarray, N: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Counts of one mark (rows x samples) from all-sample matrices ``M`` / ``N`` (columns = md.samples).

    ``5mC`` without 5mC samples is derived per pair: (total − 5hmC) fraction × total coverage, floored at 0.
    Returns (meth, cov, sample names); sample names of derived 5mC are the total samples'."""
    s = md.samples
    idx = {n: i for i, n in enumerate(s.index)}
    direct = [n for n in s.index if s.loc[n, "mark"] == mark]
    if direct:
        cols = [idx[n] for n in direct]
        return M[:, cols], N[:, cols], direct
    if mark != "5mC":
        return M[:, :0], N[:, :0], []
    pr = pairs(md)
    if not pr:
        return M[:, :0], N[:, :0], []
    mm, nn, names = [], [], []
    for t, h in pr:
        it, ih = idx[t], idx[h]
        with np.errstate(invalid="ignore", divide="ignore"):
            bt = M[:, it] / N[:, it]
            bh = M[:, ih] / N[:, ih]
        ok = (N[:, it] > 0) & (N[:, ih] > 0)
        b5 = np.clip(np.where(ok, bt - bh, 0.0), 0, 1)
        nn.append(np.where(ok, N[:, it], 0))
        mm.append(np.rint(b5 * nn[-1]).astype(np.int64))
        names.append(t)
    return np.column_stack(mm), np.column_stack(nn), names


def write_tracks(md: MethData, min_cov: int = 3, folder: Path | None = None) -> dict[str, str]:
    """Methylation % per CpG as one bigWig per sample (and derived 5mC per pair), for the genome browser and
    profile plots. Files are cached by content."""
    import hashlib

    import pybigtools

    from labseq.paths import cache_dir

    folder = folder or cache_dir("meth_tracks")
    sizes = md.chrom_sizes()
    out: dict[str, str] = {}
    chrom = md.cpg["chrom"].astype(str).to_numpy()
    pos = md.cpg["pos"].to_numpy(np.int64)
    tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for j, s in enumerate(md.samples.index):
        tracks[str(s)] = (md.meth[:, j], md.cov[:, j])
    if "5mC" in md.marks() and not (md.samples["mark"] == "5mC").any():
        m5, n5, names = mark_counts(md, "5mC", md.meth, md.cov)
        for j, t in enumerate(names):
            tracks[f"{t} (5mC)"] = (m5[:, j], n5[:, j])
    for name, (m, n) in tracks.items():
        sig = hashlib.md5(name.encode() + m.tobytes()[:1 << 20] + n.tobytes()[:1 << 20]
                          + str((len(m), int(m.sum()), int(n.sum()), min_cov)).encode()).hexdigest()[:16]
        path = folder / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}_{sig}.bigWig"
        if not path.exists():
            keep = n >= min_cov
            vals = np.round(m[keep] / n[keep] * 100, 1)
            ch, ps = chrom[keep], pos[keep]

            def entries(ch=ch, ps=ps, vals=vals):
                for c, p, v in zip(ch, ps, vals, strict=True):
                    yield str(c), int(p), int(p) + 2, float(v)

            tmp = path.with_name(path.stem + ".part.bigWig")
            w = pybigtools.open(str(tmp), "w")
            w.write({c: int(v) + 2 for c, v in sizes.items()}, entries())
            tmp.replace(path)
        out[name] = str(path)
    return out
