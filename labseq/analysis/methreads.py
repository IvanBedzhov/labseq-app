"""Read-level methylation from BAM files: Bismark / Bismark-like ``XM`` tags (bisulfite, EM-seq) and ``MM`` / ``ML``
modification tags (nanopore, PacBio, modkit). For the locus views (reads as rows of methylated / unmethylated CpGs),
read-level heterogeneity (discordant reads) and allele-specific methylation at heterozygous SNPs.

Positions are 0-based and given as the C of the CpG on the + strand (calls on the − strand are moved one base left),
so both strands line up with the CpG table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from labseq.analysis.bam import Bam
from labseq.core.io import InputError

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _ref_positions(pos: int, cigar: list[tuple[int, int]], n: int) -> np.ndarray:
    """Reference position (or -1 for insertions / soft clips) of each base of the stored read sequence."""
    out = np.full(n, -1, dtype=np.int64)
    q, r = 0, pos
    for op, ln in cigar:
        if op in (0, 7, 8):  # M = X
            out[q:q + ln] = np.arange(r, r + ln)
            q += ln
            r += ln
        elif op in (1, 4):  # I S
            q += ln
        elif op in (2, 3):  # D N
            r += ln
    return out


def _xm_calls(a: dict) -> list[tuple[int, bool, str]]:
    xm = a["tags"].get("XM")
    if not isinstance(xm, str):
        return []
    ref = _ref_positions(a["pos"], a["cigar"], len(xm))
    minus = a["tags"].get("XG", "CT") == "GA"  # C on the − strand of the genome
    out = []
    for i, ch in enumerate(xm):
        if ch in "Zz" and ref[i] >= 0:
            out.append((int(ref[i]) - (1 if minus else 0), ch == "Z", "total"))
    return out


def _mm_calls(a: dict, min_prob: float = 0.5) -> list[tuple[int, bool, str]]:
    mm = a["tags"].get("MM") or a["tags"].get("Mm")
    ml = a["tags"].get("ML") or a["tags"].get("Ml")
    if not isinstance(mm, str) or ml is None:
        return []
    seq = a["seq"]
    rev = bool(a["flag"] & 0x10)
    orig = seq.translate(_COMP)[::-1] if rev else seq
    ref = _ref_positions(a["pos"], a["cigar"], len(seq))
    out, k = [], 0
    for part in mm.rstrip(";").split(";"):
        if not part:
            continue
        fields = part.split(",")
        head, skips = fields[0], [int(x) for x in fields[1:] if x]
        base, mods = head[0], head[2:].rstrip("?.")
        mark = {"m": "total", "h": "5hmC"}.get(mods[:1], "")
        idx = [i for i, b in enumerate(orig) if b == base]
        j = -1
        for sk in skips:
            j += sk + 1
            if j >= len(idx):
                break
            i = idx[j]
            p = ml[k] / 255 if k < len(ml) else 0.0
            k += 1
            if not mark or base != "C" or i + 1 >= len(orig) or orig[i + 1] != "G":
                continue
            si = len(seq) - 1 - i if rev else i
            rp = ref[si]
            if rp < 0:
                continue
            out.append((int(rp) - (1 if rev else 0), p >= min_prob, mark))
    return out


def calls(path: str, chrom: str, start: int, end: int, min_mapq: int = 10, max_reads: int = 2000
          ) -> pd.DataFrame:
    """Per read and CpG: read, start, end, pos, methylated, mark (rows only for CpGs in [start, end))."""
    rows = []
    with Bam(path) as b:
        for a in b.alignments(chrom, start, end, min_mapq=min_mapq, max_reads=max_reads):
            cl = _xm_calls(a) or _mm_calls(a)
            for p, m, mark in cl:
                if start <= p < end:
                    rows.append((a["name"], a["pos"], a["end"], p, m, mark))
    df = pd.DataFrame(rows, columns=["read", "start", "end", "pos", "methylated", "mark"])
    return df


def has_calls(path: str, chrom: str, start: int, end: int) -> bool:
    with Bam(path) as b:
        for a in b.alignments(chrom, start, end, max_reads=50):
            if "XM" in a["tags"] or "MM" in a["tags"] or "Mm" in a["tags"]:
                return True
    return False


def read_matrix(df: pd.DataFrame, max_reads: int = 200) -> pd.DataFrame:
    """Reads x CpG positions: 1 methylated, 0 unmethylated, NaN not covered; reads sorted by start (paired mates
    with the same name are merged)."""
    if df.empty:
        return pd.DataFrame()
    m = df.pivot_table(index="read", columns="pos", values="methylated", aggfunc="max").astype(float)
    first = df.groupby("read")["start"].min()
    m = m.loc[first.reindex(m.index).sort_values().index]
    if len(m) > max_reads:
        m = m.iloc[np.linspace(0, len(m) - 1, max_reads).astype(int)]
    return m


def discordance(df: pd.DataFrame, min_cpg: int = 4) -> dict:
    """Proportion of discordant reads (PDR, Landan et al. 2012): reads with ≥ ``min_cpg`` CpGs that carry both
    methylated and unmethylated CpGs. Also the mean methylation of the same reads."""
    if df.empty:
        return {"reads": 0, "pdr": np.nan, "meth": np.nan}
    g = df.groupby("read")["methylated"].agg(["size", "sum"])
    g = g[g["size"] >= min_cpg]
    if g.empty:
        return {"reads": 0, "pdr": np.nan, "meth": np.nan}
    disc = ((g["sum"] > 0) & (g["sum"] < g["size"])).mean()
    return {"reads": int(len(g)), "pdr": float(disc * 100), "meth": float(g["sum"].sum() / g["size"].sum() * 100)}


# --------------------------------------------------------------------------- allele-specific methylation


def _bases_at(path: str, chrom: str, start: int, end: int, min_mapq: int = 10, max_reads: int = 5000
              ) -> pd.DataFrame:
    rows = []
    with Bam(path) as b:
        for a in b.alignments(chrom, start, end, min_mapq=min_mapq, max_reads=max_reads):
            ref = _ref_positions(a["pos"], a["cigar"], len(a["seq"]))
            ok = (ref >= start) & (ref < end)
            for i in np.flatnonzero(ok):
                rows.append((a["name"], int(ref[i]), a["seq"][i], a["tags"].get("XG", "")))
    return pd.DataFrame(rows, columns=["read", "pos", "base", "xg"])


def het_snps(path: str, chrom: str, start: int, end: int, min_reads: int = 6, min_af: float = 0.2) -> pd.DataFrame:
    """Candidate heterozygous SNPs in the window from the reads themselves. Bisulfite / EM-seq turns unmethylated C
    into T (G into A on the other strand), so C/T and G/A differences are ignored."""
    bases = _bases_at(path, chrom, start, end)
    if bases.empty:
        return pd.DataFrame(columns=["pos", "allele1", "allele2", "reads", "af"])
    out = []
    for p, sub in bases.groupby("pos"):
        n = sub["base"].value_counts()
        n = n[n.index.isin(list("ACGT"))]
        if n.sum() < min_reads or len(n) < 2:
            continue
        a1, a2 = n.index[0], n.index[1]
        if {a1, a2} in ({"C", "T"}, {"G", "A"}):
            continue
        af = n.iloc[1] / n.sum()
        if af >= min_af:
            out.append({"pos": int(p), "allele1": a1, "allele2": a2, "reads": int(n.sum()), "af": float(af)})
    return pd.DataFrame(out)


def allele_methylation(path: str, chrom: str, snp_pos: int, a1: str, a2: str, flank: int = 300) -> dict:
    """Methylation of the CpGs on reads carrying each allele of a SNP, with Fisher's exact test."""
    bases = _bases_at(path, chrom, snp_pos, snp_pos + 1)
    if bases.empty:
        raise InputError("No reads cover this position.")
    allele = bases.drop_duplicates("read").set_index("read")["base"]
    c = calls(path, chrom, snp_pos - flank, snp_pos + flank)
    c = c[c["mark"] == "total"]
    c["allele"] = c["read"].map(allele)
    res = {}
    for al in (a1, a2):
        s = c[c["allele"] == al]
        res[al] = (int(s["methylated"].sum()), int(len(s)), int(s["read"].nunique()))
    (m1, n1, r1), (m2, n2, r2) = res[a1], res[a2]
    p = stats.fisher_exact([[m1, n1 - m1], [m2, n2 - m2]])[1] if n1 and n2 else np.nan
    return {"pos": snp_pos, "allele1": a1, "allele2": a2, "reads1": r1, "reads2": r2,
            "meth1": m1 / n1 * 100 if n1 else np.nan, "meth2": m2 / n2 * 100 if n2 else np.nan,
            "delta": (m1 / n1 - m2 / n2) * 100 if n1 and n2 else np.nan, "pvalue": float(p),
            "calls": c[c["allele"].isin([a1, a2])]}


def asm_scan(path: str, chrom: str, start: int, end: int, flank: int = 300) -> pd.DataFrame:
    """Allele-specific methylation at every candidate heterozygous SNP of the window."""
    snps = het_snps(path, chrom, start, end)
    rows = []
    for _, r in snps.iterrows():
        try:
            a = allele_methylation(path, chrom, int(r["pos"]), r["allele1"], r["allele2"], flank)
        except InputError:
            continue
        a.pop("calls")
        rows.append(a)
    out = pd.DataFrame(rows)
    if len(out):
        from labseq.analysis.methylation import bh

        out["padj"] = bh(out["pvalue"].fillna(1).to_numpy())
    return out
