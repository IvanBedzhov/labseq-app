"""Built-in reference genomes (gene models, chromosome sizes, bands) so the app works without a GTF, and
helpers for chromosome names (Roman numerals shown as 1, 2, 3...)."""

from __future__ import annotations

import gzip
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BUILTIN = {
    "hg38": "Human (GRCh38 / hg38)",
    "mm10": "Mouse (GRCm38 / mm10)",
    "mm39": "Mouse (GRCm39 / mm39)",
    "sacCer3": "Yeast (S. cerevisiae R64 / sacCer3)",
}
# NCBI / Ensembl / UCSC names for link-outs
UCSC_DB = {"hg38": "hg38", "mm10": "mm10", "mm39": "mm39", "sacCer3": "sacCer3"}
ENSEMBL = {"hg38": "Homo_sapiens", "mm39": "Mus_musculus", "mm10": "Mus_musculus", "sacCer3": "Saccharomyces_cerevisiae"}
# Builds Ensembl no longer serves coordinates for (its GRCm38 archive was retired and now redirects to a help
# page): link to the gene in the current Ensembl instead (gene IDs and names carry over).
ENSEMBL_NO_COORDS = {"mm10"}
ORGANISM = {"hg38": "Human", "mm10": "Mouse", "mm39": "Mouse", "sacCer3": "Yeast"}


def folder(gid: str) -> Path:
    from labseq.paths import data_dir

    return data_dir() / "genomes" / gid


def files(gid: str) -> dict[str, Path]:
    f = folder(gid)
    out = {k: f / n for k, n in (("genes", "genes.bed.gz"), ("sizes", "chrom.sizes"), ("cytoband", "cytoband.txt.gz"),
                                ("alias", "alias.tab"))}
    return {k: p for k, p in out.items() if p.exists()}


@lru_cache(maxsize=4)
def sizes(gid: str) -> dict[str, int]:
    p = files(gid).get("sizes")
    if p is None:
        return {}
    return {c: int(n) for c, n in (ln.split("\t")[:2] for ln in p.read_text().splitlines() if ln.strip())}


@lru_cache(maxsize=4)
def genes(gid: str):
    """Gene models of a built-in genome as :class:`labseq.core.chromatin.Genes` (one transcript per gene)."""
    from labseq.core.chromatin import Genes

    rows, exons = [], []
    with gzip.open(files(gid)["genes"], "rt") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            chrom, s, e, name, strand = c[0], int(c[1]), int(c[2]), c[3], c[5]
            rows.append((name, name, chrom, s, e, strand, "protein_coding" if int(c[6]) < int(c[7]) else "non_coding"))
            for size, off in zip(c[10].strip(",").split(","), c[11].strip(",").split(","), strict=True):
                a = s + int(off)
                exons.append((name, name, chrom, a, a + int(size), strand))
    g = pd.DataFrame(rows, columns=["gene_id", "gene_name", "chrom", "start", "end", "strand", "biotype"])
    g = g.drop_duplicates("gene_id").set_index("gene_id")
    g["tss"] = np.where(g["strand"] == "-", g["end"] - 1, g["start"])
    ex = pd.DataFrame(exons, columns=["gene_id", "transcript_id", "chrom", "start", "end", "strand"])
    return Genes(g, ex, source=f"built-in {BUILTIN[gid]} (RefSeq)")


# --------------------------------------------------------------------------- chromosome names

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}
_ROMAN_RE = re.compile(r"^(chr)?([IVXL]+)$")


def _roman(s: str) -> int | None:
    total, prev = 0, 0
    for ch in reversed(s):
        v = _ROMAN.get(ch)
        if v is None:
            return None
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def display_names(names) -> dict[str, str]:
    """Chromosome name -> name to show. Roman numerals (yeast chrI, II, ...) become Arabic numbers; other names
    stay. Only done when the genome really uses Roman numerals (so human chrX stays chrX)."""
    names = [str(n) for n in names]
    roman = [n for n in names if _ROMAN_RE.match(n)]
    if not any(_ROMAN_RE.match(n).group(2) == "II" for n in roman) or len(roman) < 3:
        return {n: n for n in names}
    out = {}
    for n in names:
        m = _ROMAN_RE.match(n)
        out[n] = f"{m.group(1) or ''}{_roman(m.group(2))}" if m else n
    return out


def natural_key(name: str):
    """Sort chromosomes 1, 2, ..., 10, ..., X, Y, M (with or without "chr")."""
    n = str(name)
    n = n[3:] if n.lower().startswith("chr") else n
    if n.isdigit():
        return (0, int(n), "")
    return (1, {"X": 0, "Y": 1, "M": 3, "MT": 3}.get(n, 2), n)


def _norm(name: str) -> str:
    n = str(name)
    n = n[3:] if n.lower().startswith("chr") else n
    m = _ROMAN_RE.match(n)
    if m and n not in ("X",):
        r = _roman(m.group(2))
        n = str(r) if r else n
    return {"MT": "M", "Mito": "M"}.get(n, n)


def detect_build(chrom_sizes: dict[str, int]) -> str:
    """The built-in genome whose chromosome sizes match these (bigWig headers), or ""."""
    if not chrom_sizes:
        return ""
    have = {_norm(c): int(n) for c, n in chrom_sizes.items()}
    best, score = "", 0
    for gid in BUILTIN:
        ref = {_norm(c): n for c, n in sizes(gid).items()}
        shared = [c for c in have if c in ref and c not in ("M",)]
        hits = sum(1 for c in shared if abs(have[c] - ref[c]) <= max(10, ref[c] * 1e-6))
        if hits >= max(1, len(shared) * 0.8) and hits > score:
            best, score = gid, hits
    return best


def rename_to(ref_names, data_names) -> dict[str, str]:
    """Map data chromosome names (e.g. Ensembl "1", "I") to the reference's names ("chr1", "chrI")."""
    ref = {_norm(c): c for c in ref_names}
    return {d: ref.get(_norm(d), d) for d in data_names}
