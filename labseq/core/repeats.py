"""Transposable elements (TEs) from RepeatMasker: read, cache and query.

Sources, in this order:

* a file the user gives: UCSC ``rmsk.txt`` (17 columns), RepeatMasker ``.out``, a BED whose name is
  ``subfamily:family:class`` (TEtranscripts' GTF-like naming) or a BED with extra name / family / class columns;
* the built-in download for mm10 / mm39 / hg38 (the UCSC RepeatMasker tables that igv.js serves), fetched once and
  kept in ~/.labseq/cache/repeats as a compact table;
* the example (mouse chr11) in the example data folder.

Only interspersed repeats are kept: LINE, SINE, LTR (ERVs), DNA transposons and SVA-like retroposons. Satellites,
simple repeats, rRNA and low-complexity sequence are left out.

Columns: chrom, start (0-based), end, strand, name (subfamily, e.g. IAPEz-int, L1Md_T), family (ERVK, L1, B2…),
cls (LTR, LINE, SINE, DNA…), div (% divergence from the consensus: lower = younger), cons_frac (fraction of the
consensus the element covers; 1 = full-length).
"""

from __future__ import annotations

import gzip
import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labseq import net
from labseq.paths import cache_dir

TE_CLASSES = ("LINE", "SINE", "LTR", "DNA", "Retroposon")
URLS = {b: f"https://s3.amazonaws.com/igv.org.genomes/{b}/rmsk.txt.gz" for b in ("mm10", "mm39", "hg38")}
COLS = ["chrom", "start", "end", "strand", "name", "family", "cls", "div", "cons_frac"]
LEVELS = {"name": "Subfamily", "family": "Family", "cls": "Class"}
PLURALS = {"name": "subfamilies", "family": "families", "cls": "classes"}


def plural(level: str) -> str:
    """'families', not 'familys'."""
    return PLURALS.get(level, LEVELS.get(level, level).lower() + "s")
# Groups people ask for by name (mouse first): shown first in pickers and used for the "young vs old" views.
FEATURED = ("L1Md_T", "L1Md_A", "L1Md_Gf", "L1Md_F", "IAPEz-int", "IAPLTR1_Mm", "MMERVK10C-int", "ETnERV-int",
            "MusD-int", "MERVL-int", "MT2_Mm", "RLTR10", "B1_Mm", "B2_Mm1a", "L1HS", "L1PA2", "AluY", "SVA_F",
            "HERVK-int", "HERVH-int")


class RepeatError(ValueError):
    pass


@dataclass
class Repeats:
    table: pd.DataFrame  # COLS, sorted by chrom and start
    source: str = ""
    build: str = ""
    _idx: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._index()

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_idx"] = {}
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._index()

    def _index(self) -> None:
        t = self.table
        self._idx = {}
        for c, sub in t.groupby("chrom", observed=True, sort=False):
            pos = sub.index.to_numpy()
            s = sub["start"].to_numpy()
            self._idx[str(c)] = (pos, s, sub["end"].to_numpy(), int((sub["end"] - sub["start"]).max()))

    def __len__(self) -> int:
        return len(self.table)

    @property
    def chroms(self) -> list[str]:
        return list(self._idx)

    def overlaps(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Row positions (into ``table``) of the elements overlapping [start, end)."""
        got = self._idx.get(chrom)
        if got is None:
            return np.array([], dtype=int)
        pos, s, e, maxlen = got
        a = np.searchsorted(s, start - maxlen, "left")
        b = np.searchsorted(s, end, "left")
        k = np.arange(a, b)
        k = k[e[k] > start]
        return pos[k]

    def assign(self, regions: pd.DataFrame, level: str = "name") -> pd.Series:
        """For each region, the TE (at ``level``) that covers most of it, or "" (no TE). Index = regions' index."""
        out = np.full(len(regions), "", dtype=object)
        lab = self.table[level].astype(str).to_numpy()
        ts, te = self.table["start"].to_numpy(), self.table["end"].to_numpy()
        for i, (c, a, b) in enumerate(zip(regions["chrom"].astype(str), regions["start"].astype(int),
                                          regions["end"].astype(int), strict=True)):
            k = self.overlaps(c, a, b)
            if len(k):
                ov = np.minimum(te[k], b) - np.maximum(ts[k], a)
                out[i] = lab[k[int(np.argmax(ov))]]
        return pd.Series(out, index=regions.index)

    def subset(self, mask) -> Repeats:
        return Repeats(self.table[mask].reset_index(drop=True), self.source, self.build)

    def groups(self, level: str = "name", min_n: int = 1) -> pd.Series:
        """Number of elements per subfamily / family / class, featured names first, then by count."""
        n = self.table[level].astype(str).value_counts()
        n = n[n >= min_n]
        first = [x for x in FEATURED if x in n.index]
        return pd.concat([n[first], n.drop(first).sort_values(ascending=False)])

    def genome_fraction(self, level: str, sizes: dict[str, int] | None = None) -> pd.Series:
        """Fraction of the genome (or of the chromosomes present) covered by each group."""
        t = self.table
        bp = (t["end"] - t["start"]).groupby(t[level].astype(str)).sum()
        total = sum(sizes.values()) if sizes else sum(int(e.max()) for _p, _s, e, _m in self._idx.values())
        return bp / max(total, 1)


# --------------------------------------------------------------------------- reading


def _cons_frac(strand, rs, re_, rl) -> np.ndarray:
    """Fraction of the consensus covered, from UCSC repStart / repEnd / repLeft (minus strand stores them swapped)."""
    rs, re_, rl = (np.asarray(x, dtype=float) for x in (rs, re_, rl))
    plus = np.asarray(strand) == "+"
    cov = np.where(plus, re_ - rs + 1, re_ - rl + 1)
    cons = np.where(plus, re_ + np.abs(rl), re_ + np.abs(rs))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(cons > 0, cov / cons, np.nan)
    return np.clip(f, 0, 1)


def _from_ucsc(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"chrom": df[5], "start": df[6], "end": df[7], "strand": df[9], "name": df[10],
                         "family": df[12], "cls": df[11], "div": df[2] / 10.0,
                         "cons_frac": _cons_frac(df[9], df[13], df[14], df[15])})


def _from_out(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 14 or not p[0].isdigit():
            continue
        cf = p[10].split("/")
        strand = "-" if p[8] == "C" else "+"
        rs, re_, rl = (p[11], p[12], p[13]) if strand == "+" else (p[13], p[12], p[11])

        def num(x):
            return float(x.strip("()"))

        rs, re_, rl = num(rs), num(re_), num(rl)
        if strand == "+":
            rl = -rl
        else:
            rs = -rs
        rows.append((p[4], int(p[5]) - 1, int(p[6]), strand, p[9], cf[1] if len(cf) > 1 else cf[0], cf[0],
                     float(p[1]), rs, re_, rl))
    if not rows:
        raise RepeatError("No RepeatMasker rows found in this .out file.")
    d = pd.DataFrame(rows, columns=["chrom", "start", "end", "strand", "name", "family", "cls", "div", "rs", "re",
                                    "rl"])
    d["cons_frac"] = _cons_frac(d["strand"], d["rs"], d["re"], d["rl"])
    return d[COLS]


def _from_bed(df: pd.DataFrame) -> pd.DataFrame:
    name = df[3].astype(str)
    if name.str.count(":").ge(2).mean() > 0.8:  # subfamily:family:class (TEtranscripts style)
        parts = name.str.split(":", expand=True)
        sub, fam, cls = parts[0], parts[1], parts[2]
    elif df.shape[1] >= 8:  # chrom start end name score strand family class
        sub, fam, cls = name, df[6].astype(str), df[7].astype(str)
    else:
        raise RepeatError("This BED file does not say which family and class each repeat belongs to. Use the "
                          "RepeatMasker table (rmsk.txt or .out) or names like L1Md_T:L1:LINE.")
    strand = df[5].astype(str) if df.shape[1] > 5 else "+"
    return pd.DataFrame({"chrom": df[0], "start": df[1], "end": df[2], "strand": strand, "name": sub,
                         "family": fam, "cls": cls, "div": np.nan, "cons_frac": np.nan})


def _gunzip(raw: bytes) -> bytes:
    """gzip / BGZF with many members, in linear time (gzip.decompress copies the rest of the input per member)."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        return f.read()


def read(path: str | Path) -> pd.DataFrame:
    """Read a RepeatMasker table in any of the formats above; returns COLS (all repeat classes)."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = _gunzip(raw)
    head = raw[:4000].decode(errors="replace")
    first = next((ln for ln in head.splitlines() if ln.strip()), "")
    if first.startswith("chrom\t") and "cls" in first:  # our own compact table
        return pd.read_csv(io.BytesIO(raw), sep="\t")[COLS]
    if "SW" in first and "perc" in first or first.strip().startswith("SW score"):
        return _from_out(raw.decode(errors="replace"))
    df = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, comment="#", low_memory=False)
    if df.shape[1] >= 16 and str(df.iloc[0, 5]).startswith(("chr", "Chr")) or (
            df.shape[1] >= 16 and pd.api.types.is_integer_dtype(df[6])):
        return _from_ucsc(df)
    if df.shape[1] >= 4:
        return _from_bed(df)
    raise RepeatError(f"{p.name}: not a RepeatMasker table (rmsk.txt, .out) or a BED of repeats.")


def tidy(t: pd.DataFrame, classes=TE_CLASSES) -> pd.DataFrame:
    """Keep interspersed repeats, clean the class names (LTR?, DNA? -> LTR, DNA), sort, use compact types."""
    t = t.copy()
    t["cls"] = t["cls"].astype(str).str.rstrip("?")
    t["family"] = t["family"].astype(str).str.rstrip("?")
    t = t[t["cls"].isin(classes)]
    t = t.sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)
    for c in ("chrom", "strand", "name", "family", "cls"):
        t[c] = t[c].astype("category")
    t["start"] = t["start"].astype(np.int64)
    t["end"] = t["end"].astype(np.int64)
    t["div"] = t["div"].astype(np.float32)
    t["cons_frac"] = t["cons_frac"].astype(np.float32)
    return t


def from_file(path: str | Path, build: str = "") -> Repeats:
    t = tidy(read(path))
    if t.empty:
        raise RepeatError("No transposable elements (LINE, SINE, LTR, DNA) in this file.")
    return Repeats(t, source=Path(path).name, build=build)


def cached(build: str) -> Path:
    return cache_dir("repeats") / f"{build}.pkl"


def have(build: str) -> bool:
    return cached(build).exists()


def builtin(build: str, progress=None) -> Repeats:
    """RepeatMasker for a built-in genome: from the cache, else downloaded once (about 140 MB for mouse)."""
    out = cached(build)
    if out.exists():
        with open(out, "rb") as f:
            return pickle.load(f)  # noqa: S301 - our own cache
    url = URLS.get(build)
    if url is None:
        raise RepeatError(f"There is no built-in RepeatMasker table for {build or 'this genome'}. Load the "
                          "RepeatMasker file of your genome (rmsk.txt from UCSC, or RepeatMasker's .out).")
    if progress:
        progress(0.05, f"Downloading the RepeatMasker table for {build} (once)")
    tmp = out.with_suffix(".download")
    with net.urlopen(url, timeout=900) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if progress and total:
                progress(0.05 + 0.7 * got / total, f"Downloading RepeatMasker ({got >> 20} of {total >> 20} MB)")
    if progress:
        progress(0.8, "Reading the table")
    try:
        if tmp.read_bytes()[:2] != b"\x1f\x8b":  # a proxy / error page instead of the gzipped table
            raise RepeatError("The download did not return the RepeatMasker table (a network filter or proxy may "
                              "have answered instead).")
        t = read(tmp)  # gzip is recognised from the content (the temporary file has no .gz ending)
        rep = Repeats(tidy(t), source=f"RepeatMasker ({build}, UCSC)", build=build)
    except (ValueError, OSError, EOFError, KeyError, IndexError) as e:
        tmp.unlink(missing_ok=True)
        if isinstance(e, RepeatError):
            raise
        raise RepeatError(f"The downloaded RepeatMasker table could not be read ({e}). Try again, or load the "
                          "file itself (rmsk.txt.gz from UCSC).") from e
    if rep.table.empty:
        tmp.unlink(missing_ok=True)
        raise RepeatError("The downloaded RepeatMasker table has no transposable elements.")
    with open(out, "wb") as f:
        pickle.dump(rep, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.unlink(missing_ok=True)
    return rep


def example() -> Repeats | None:
    from labseq import examples

    root = examples.path("example_integration")
    f = root / "repeats" / "rmsk_mm10_chr11.tsv.gz" if root else None
    if f is None or not f.exists():
        return None
    return Repeats(tidy(read(f)), source="RepeatMasker (mm10, chromosome 11; example)", build="mm10")


def write_compact(t: pd.DataFrame, path: Path) -> None:
    t = t.copy()
    t["div"] = t["div"].round(1)
    t["cons_frac"] = t["cons_frac"].round(3)
    t[COLS].to_csv(path, sep="\t", index=False, compression={"method": "gzip", "compresslevel": 9})
