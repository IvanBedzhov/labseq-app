"""Build the transposable-element (TE) part of the MOUSE example (chromosome 11, mm10).

* ``repeats/rmsk_mm10_chr11.tsv.gz``: RepeatMasker (UCSC, as served by igv.js) LINE / SINE / LTR / DNA elements of
  chr11, in the app's compact table.
* ``rna/te_counts.tsv.gz``: reads per TE subfamily for the RNA-seq example samples, in TEtranscripts' layout
  (``subfamily:family:class`` rows). ENCODE has no TE counts and its BAMs are large, so they are estimated from
  ENCODE's "signal of all reads" bigWigs (which include multi-mapping reads, as TEtranscripts' multi mode does):
  the signal over every element of a subfamily is summed and turned into reads with a per-sample factor learned
  from the gene counts of the same sample (signal over each gene's exons vs its RSEM count).

    uv run python packaging/examples/make_te_example.py
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from labseq.core import genomes as GN  # noqa: E402
from labseq.core import repeats as R  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from make_mouse_examples import local  # noqa: E402  (downloads once: reading a remote bigWig is slow)

OUT = ROOT / "labseq" / "data" / "example_integration"
RMSK = "https://s3.amazonaws.com/igv.org.genomes/mm10/rmsk.txt.gz"
S3 = "https://encode-public.s3.amazonaws.com/"
SIGNAL = {  # ENCODE long RNA-seq, "signal of all reads" (GENCODE M21 processing), E16.5
    "liver_rep1": "2021/03/15/539a6508-bb7e-4989-b562-756f77e8190e/ENCFF164DKB.bigWig",
    "liver_rep2": "2021/03/15/9a2e4426-4477-469d-8ef4-00ea448689c9/ENCFF547BVJ.bigWig",
    "forebrain_rep1": "2021/03/15/2bddbc8b-bccf-4f91-8f77-35311383b150/ENCFF807KVS.bigWig",
    "forebrain_rep2": "2021/03/15/51c73606-11fd-41e4-822a-9dc709838479/ENCFF062DIN.bigWig",
}
CHROM = "chr11"


def integral(url: str) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoints and the running integral of the signal along chr11 (F(x) = signal summed over [0, x))."""
    import pybigtools

    bw = pybigtools.open(url)
    rec = np.array(list(bw.records(CHROM)), dtype=float)
    s, e, v = rec[:, 0], rec[:, 1], rec[:, 2]
    cum = np.concatenate([[0.0], np.cumsum((e - s) * v)])
    return np.concatenate([s, [e[-1]]]), cum, (s, e, v)


def summed(F, starts, ends) -> np.ndarray:
    bp, cum, (s, e, v) = F

    def at(x):
        i = np.searchsorted(s, x, "right") - 1  # interval holding x (or the last before it)
        i = np.clip(i, 0, len(s) - 1)
        inside = np.clip(np.minimum(x, e[i]) - s[i], 0, None)
        before = cum[i]
        return np.where(x <= s[0], 0.0, before + inside * v[i])

    return at(np.asarray(ends, float)) - at(np.asarray(starts, float))


def main() -> None:
    rep = R.tidy(R.read(RMSK)) if not (OUT / "repeats" / "rmsk_mm10_chr11.tsv.gz").exists() else \
        R.tidy(R.read(OUT / "repeats" / "rmsk_mm10_chr11.tsv.gz"))
    rep = rep[rep["chrom"] == CHROM].reset_index(drop=True)
    (OUT / "repeats").mkdir(exist_ok=True)
    R.write_compact(rep, OUT / "repeats" / "rmsk_mm10_chr11.tsv.gz")
    print("repeats", len(rep))

    counts = pd.read_csv(OUT / "rna" / "counts.tsv.gz", sep="\t")
    genes = GN.genes("mm10")
    ex = genes.exons[genes.exons["chrom"] == CHROM]
    ex = ex.drop_duplicates(["gene_id", "start", "end"])
    sym = counts.set_index("gene_name")
    keys = rep["name"].astype(str) + ":" + rep["family"].astype(str) + ":" + rep["cls"].astype(str)
    out = {}
    for sample, rel in SIGNAL.items():
        F = integral(local(S3 + rel))
        g = pd.Series(summed(F, ex["start"].to_numpy(), ex["end"].to_numpy()), index=ex.index).groupby(
            ex["gene_id"]).sum()
        both = pd.DataFrame({"signal": g, "count": sym[sample].groupby(level=0).sum().reindex(g.index)}).dropna()
        both = both[(both["count"] > 200) & (both["signal"] > 0)]
        k = float(np.median(both["count"] / both["signal"]))
        te = summed(F, rep["start"].to_numpy(), rep["end"].to_numpy()) * k
        out[sample] = pd.Series(te).groupby(keys.to_numpy()).sum().round().astype(int)
        print(sample, "factor", round(k, 4), "genes", len(both), "TE reads", int(out[sample].sum()))
    df = pd.DataFrame(out)
    df.index.name = "gene/TE"
    df = df[df.sum(axis=1) > 0]
    with gzip.open(OUT / "rna" / "te_counts.tsv.gz", "wt", compresslevel=9) as f:
        df.to_csv(f, sep="\t")
    print("subfamilies", len(df))


if __name__ == "__main__":
    main()
