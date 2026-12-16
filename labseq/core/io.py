"""Readers for count matrices and sample sheets.

Supported count inputs
----------------------
* featureCounts raw output (``#`` comment line, ``Geneid Chr Start End Strand Length`` + samples)
* nf-core/rnaseq merged matrices (``gene_id``/``Geneid`` + ``gene_name`` + samples),
  from featureCounts or Salmon (``salmon.merged.gene_counts.tsv``)
* Salmon ``quant.sf`` / ``quant.genes.sf`` files, one per sample (``NumReads`` column)
* Any table with gene IDs in the first column and one numeric column per sample
  (CSV, TSV or Excel)
"""

from __future__ import annotations

import gzip
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

FEATURECOUNTS_ANNOT = ["Chr", "Start", "End", "Strand", "Length"]
ID_COLUMNS = ["gene_id", "geneid", "gene", "id", "ensembl_gene_id", "ensembl", "name", "feature"]
NAME_COLUMNS = ["gene_name", "gene_symbol", "symbol", "external_gene_name", "genename"]

# Files nf-core/rnaseq writes, best first.
NFCORE_COUNT_FILES = [
    "star_salmon/salmon.merged.gene_counts.tsv",
    "salmon/salmon.merged.gene_counts.tsv",
    "star_rsem/rsem.merged.gene_counts.tsv",
    "hisat2/featurecounts/merged_gene_counts.tsv",
    "star_salmon/featurecounts/merged_gene_counts.tsv",
    "salmon.merged.gene_counts.tsv",
    "rsem.merged.gene_counts.tsv",
    "merged_gene_counts.tsv",
]


class InputError(ValueError):
    """Raised with a message meant for the user when an input cannot be read."""


@dataclass
class CountData:
    """Gene x sample integer count matrix plus optional gene symbols."""

    counts: pd.DataFrame
    gene_names: pd.Series = field(default_factory=lambda: pd.Series(dtype=str))
    source: str = ""

    def __post_init__(self) -> None:
        self.counts.index = self.counts.index.astype(str)
        self.counts.columns = [str(c) for c in self.counts.columns]
        if self.gene_names.empty:
            self.gene_names = pd.Series(self.counts.index, index=self.counts.index)
        self.gene_names = self.gene_names.reindex(self.counts.index)
        self.gene_names = self.gene_names.fillna(pd.Series(self.counts.index, index=self.counts.index))
        self.gene_names = self.gene_names.astype(str)

    @property
    def samples(self) -> list[str]:
        return list(self.counts.columns)

    @property
    def has_symbols(self) -> bool:
        return bool((self.gene_names != self.gene_names.index).any())

    def subset(self, samples: Iterable[str]) -> CountData:
        samples = list(samples)
        return CountData(self.counts[samples].copy(), self.gene_names.copy(), self.source)


# --------------------------------------------------------------------------- helpers

def _read_bytes(src: str | Path | IO[bytes] | bytes) -> tuple[bytes, str]:
    if isinstance(src, bytes):
        return src, ""
    if isinstance(src, (str, Path)):
        p = Path(src)
        return p.read_bytes(), p.name
    name = getattr(src, "name", "")
    data = src.read()
    if isinstance(data, str):
        data = data.encode()
    return data, name


def _maybe_gunzip(data: bytes) -> bytes:
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    return data


def read_table(src: str | Path | IO[bytes] | bytes, name: str | None = None) -> pd.DataFrame:
    """Read CSV/TSV/TXT (optionally gzipped) or Excel into a DataFrame with string headers."""
    data, guessed = _read_bytes(src)
    name = (name or guessed or "").lower()
    if name.endswith((".xlsx", ".xls")) or data[:4] == b"PK\x03\x04":
        return pd.read_excel(io.BytesIO(data))
    text = _maybe_gunzip(data).decode("utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise InputError("The file is empty.")
    # featureCounts writes a "# Program:featureCounts ..." line first.
    body_lines = [ln for ln in lines if not ln.startswith("#")]
    header = body_lines[0]
    counts = {"\t": header.count("\t"), ",": header.count(","), ";": header.count(";")}
    sep = max(counts, key=lambda k: (counts[k], k == "\t"))
    if counts[sep] == 0:
        sep = r"\s+"
    # European Excel writes "1;2,5;3": semicolon-separated with decimal commas
    decimal = "," if sep == ";" else "."
    return pd.read_csv(io.StringIO("\n".join(body_lines)), sep=sep, decimal=decimal,
                       engine="python" if sep == r"\s+" else "c")


def _clean_sample_name(col: str) -> str:
    """featureCounts headers are often BAM paths: '/x/y/Sample1.sorted.bam' -> 'Sample1'."""
    name = Path(str(col)).name
    name = re.sub(r"(\.markdup)?(\.sorted)?(\.Aligned\.sortedByCoord\.out)?\.bam$", "", name)
    name = re.sub(r"\.(sorted|markdup|dedup)$", "", name)
    return name


def counts_from_table(df: pd.DataFrame, source: str = "") -> CountData:
    """Turn a generic table into CountData (gene IDs, optional symbols, numeric sample columns)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    id_col = next((lower[c] for c in ID_COLUMNS if c in lower), None)
    if id_col is None:
        id_col = df.columns[0]
        if pd.api.types.is_numeric_dtype(df[id_col]) and not str(id_col).startswith("Unnamed"):
            raise InputError(
                "Could not find a gene ID column. The first column should contain gene IDs or names."
            )
    name_col = next((lower[c] for c in NAME_COLUMNS if c in lower and lower[c] != id_col), None)

    drop = {id_col}
    if name_col:
        drop.add(name_col)
    drop.update(c for c in df.columns if c in FEATURECOUNTS_ANNOT)

    sample_cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    if not sample_cols:
        raise InputError("No numeric sample columns were found in the count table.")

    ids = df[id_col].astype(str)
    counts = df[sample_cols].copy()
    counts.index = ids
    names = pd.Series(df[name_col].astype(str).values, index=ids) if name_col else pd.Series(dtype=str)

    # Collapse duplicated IDs (e.g. a symbol-indexed table) by summing.
    if counts.index.duplicated().any():
        if not names.empty:
            names = names[~names.index.duplicated()]
        counts = counts.groupby(level=0, sort=False).sum()

    if counts.isna().any().any():
        counts = counts.fillna(0)
    if (counts < 0).any().any():
        raise InputError("The count table contains negative values. Raw counts are required.")
    frac = (counts.values % 1 != 0).mean()
    if frac > 0.5 and counts.values.max() < 50:
        raise InputError(
            "These look like normalised values (TPM/FPKM/log), not raw counts. "
            "Differential expression needs raw or estimated counts (e.g. NumReads, featureCounts)."
        )
    counts = counts.round().astype(np.int64)
    counts.columns = [_clean_sample_name(c) for c in counts.columns]
    if pd.Index(counts.columns).duplicated().any():
        raise InputError("Two samples have the same name after cleaning file paths. Please rename them.")
    return CountData(counts, names, source)


def read_counts(src: str | Path | IO[bytes] | bytes, name: str | None = None) -> CountData:
    """Read a count matrix in any supported single-file format."""
    data, guessed = _read_bytes(src)
    name = name or guessed or "counts"
    df = read_table(data, name)
    cols = {c.lower() for c in map(str, df.columns)}
    if {"name", "numreads"} <= cols:
        return read_salmon_quants({_sample_from_quant_name(name): data})
    return counts_from_table(df, source=name)


def _sample_from_quant_name(name: str) -> str:
    p = Path(name)
    if p.name.startswith("quant") and p.parent.name:
        return p.parent.name
    return re.sub(r"(\.quant)?(\.genes)?\.sf(\.gz)?$", "", p.name)


def read_salmon_quants(files: dict[str, str | Path | bytes | IO[bytes]]) -> CountData:
    """Combine per-sample Salmon quant.sf / quant.genes.sf files using NumReads."""
    cols = {}
    for sample, src in files.items():
        df = read_table(src, "quant.sf")
        lower = {c.lower(): c for c in df.columns}
        if "name" not in lower or "numreads" not in lower:
            raise InputError(f"{sample}: not a Salmon quant file (needs Name and NumReads columns).")
        cols[sample] = df.set_index(lower["name"])[lower["numreads"]]
    counts = pd.DataFrame(cols).fillna(0).round().astype(np.int64)
    return CountData(counts, source="salmon quant files")


def find_nfcore_counts(folder: str | Path) -> Path | None:
    """Find the gene count matrix inside an nf-core/rnaseq results folder."""
    folder = Path(folder)
    for rel in NFCORE_COUNT_FILES:
        p = folder / rel
        if p.is_file():
            return p
    for pattern in ("**/salmon.merged.gene_counts.tsv", "**/merged_gene_counts.tsv", "**/*gene_counts*.tsv"):
        hits = sorted(folder.glob(pattern))
        if hits:
            return hits[0]
    return None


def read_path(path: str | Path) -> CountData:
    """Read counts from a local file or folder (nf-core results or Salmon sample folders)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise InputError(f"Path not found: {p}")
    if p.is_file():
        return read_counts(p)
    hit = find_nfcore_counts(p)
    if hit is not None:
        cd = read_counts(hit)
        cd.source = str(hit)
        return cd
    quants = sorted(p.glob("*/quant.genes.sf")) or sorted(p.glob("*/quant.sf"))
    if quants:
        cd = read_salmon_quants({q.parent.name: q for q in quants})
        cd.source = str(p)
        return cd
    raise InputError(
        "No count matrix found in this folder. Point to an nf-core/rnaseq results folder, "
        "a folder of Salmon outputs, or a count file."
    )


def read_samples(src: str | Path | IO[bytes] | bytes, name: str | None = None,
                 count_samples: Iterable[str] | None = None) -> pd.DataFrame:
    """Read a sample sheet; returns a DataFrame indexed by sample name (strings everywhere)."""
    df = read_table(src, name).dropna(how="all")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.astype(str).apply(lambda s: s.str.strip())
    return index_samples(df, count_samples)


def index_samples(df: pd.DataFrame, count_samples: Iterable[str] | None = None) -> pd.DataFrame:
    """Pick the column whose values match the count-matrix sample names and use it as index."""
    df = df.copy()
    wanted = set(count_samples or [])
    best, best_hits = None, -1
    for c in df.columns:
        hits = len(wanted & set(df[c].astype(str))) if wanted else 0
        if hits > best_hits:
            best, best_hits = c, hits
    if not wanted or best_hits <= 0:
        lower = {c.lower(): c for c in df.columns}
        best = next((lower[c] for c in ("sample", "sample_id", "samplename", "name", "id") if c in lower),
                    df.columns[0])
    df = df.set_index(best)
    df.index = df.index.astype(str)
    df.index.name = "sample"
    if df.index.duplicated().any():
        raise InputError("The sample sheet lists the same sample twice.")
    return df


def match_samples(counts: CountData, samples: pd.DataFrame) -> tuple[CountData, pd.DataFrame, list[str]]:
    """Keep samples present in both; return warnings for any that were dropped."""
    common = [s for s in counts.samples if s in samples.index]
    warnings = []
    only_counts = [s for s in counts.samples if s not in samples.index]
    only_sheet = [s for s in samples.index if s not in counts.samples]
    if only_counts:
        warnings.append(f"{len(only_counts)} sample(s) in the counts are not in the sample sheet: "
                        + ", ".join(only_counts[:10]))
    if only_sheet:
        warnings.append(f"{len(only_sheet)} sample(s) in the sample sheet have no counts: "
                        + ", ".join(only_sheet[:10]))
    if len(common) < 2:
        raise InputError("Fewer than two samples match between the count table and the sample sheet. "
                         "Check that sample names are spelled the same in both.")
    return counts.subset(common), samples.loc[common].copy(), warnings


def blank_sample_sheet(counts: CountData) -> pd.DataFrame:
    """A starting sample sheet the user can fill in inside the app."""
    df = pd.DataFrame({"condition": [""] * len(counts.samples)}, index=pd.Index(counts.samples, name="sample"))
    # Guess a condition from names like "WT_1", "KO-rep2".
    guesses = [re.sub(r"([_\-. ]?(rep|r)?\d+)$", "", s, flags=re.I) for s in counts.samples]
    if 1 < len(set(guesses)) < len(guesses):
        df["condition"] = guesses
    return df


def read_gmt(src: str | Path | IO[bytes] | bytes) -> dict[str, list[str]]:
    data, _ = _read_bytes(src)
    sets = {}
    for line in _maybe_gunzip(data).decode("utf-8", errors="replace").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            sets[parts[0]] = [g for g in parts[2:] if g]
    if not sets:
        raise InputError("No gene sets found. A GMT file has one set per line: name, description, genes (tab-separated).")
    return sets


def example_dataset() -> tuple[CountData, pd.DataFrame]:
    """The bundled public example (mouse, 24 samples, nf-core featureCounts output)."""
    from labseq.paths import data_dir

    d = data_dir() / "example"
    counts = read_counts(d / "counts.featurecounts.tsv.gz")
    counts.source = "Example: mouse WT/KO x Control/Treated (nf-core test data)"
    samples = read_samples(d / "samples.csv", count_samples=counts.samples)
    return counts, samples


def strip_version(ids: Iterable[str]) -> list[str]:
    """ENSG00000141510.17 -> ENSG00000141510 (leaves other IDs alone)."""
    return [re.sub(r"^(ENS[A-Z]*G\d+)\.\d+$", r"\1", str(i)) for i in ids]


def read_gene_map(src: str | Path | IO[bytes] | bytes, name: str | None = None) -> pd.Series:
    """Gene ID -> symbol from a GTF/GFF (gene_id + gene_name attributes) or a two-column table."""
    data, guessed = _read_bytes(src)
    name = (name or guessed or "").lower()
    raw = _maybe_gunzip(data)
    head = raw[:5000].decode("utf-8", errors="replace")
    if name.endswith((".gtf", ".gtf.gz", ".gff", ".gff3", ".gff.gz", ".gff3.gz")) or 'gene_id "' in head:
        mapping: dict[str, str] = {}
        rx_id = re.compile(r'gene_id[ =]"?([^";]+)"?')
        rx_name = re.compile(r'gene_name[ =]"?([^";]+)"?')
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if line.startswith("#"):
                continue
            m = rx_id.search(line)
            if not m or m.group(1) in mapping:
                continue
            n = rx_name.search(line)
            if n:
                mapping[m.group(1)] = n.group(1)
        if not mapping:
            raise InputError("No gene_id / gene_name pairs found in this annotation file.")
        s = pd.Series(mapping)
    else:
        df = read_table(raw, name)
        if df.shape[1] < 2:
            raise InputError("The gene table needs two columns: gene ID and gene symbol.")
        s = pd.Series(df.iloc[:, 1].astype(str).values, index=df.iloc[:, 0].astype(str).values)
    s.index = strip_version(s.index)
    return s[~s.index.duplicated()]


def apply_gene_map(counts: CountData, mapping: pd.Series) -> tuple[CountData, int]:
    """Fill gene symbols from ``mapping``; returns the updated data and number of genes matched."""
    keys = pd.Index(strip_version(counts.counts.index))
    mapped = pd.Series(mapping.reindex(keys).values, index=counts.counts.index)
    n = int(mapped.notna().sum())
    names = mapped.fillna(counts.gene_names)
    return CountData(counts.counts, names, counts.source), n
