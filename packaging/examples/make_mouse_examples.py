"""Build the bundled MOUSE examples: matched RNA-seq, ATAC-seq and H3K27ac ChIP-seq of embryonic mouse liver and
forebrain (ENCODE, mm10), two replicates each, cut to one chromosome (chr11).

The same ATAC-seq and H3K27ac folders are the ATAC-seq and ChIP-seq examples of the chromatin pages; all three
together are the integration example.

Files come from ENCODE's public bucket (encode-public.s3.amazonaws.com). The ENCODE portal (with the biosample
metadata) could not be reached from the build machine, so tissue identity was checked on the data: liver
samples are high at Alb / Afp, forebrain samples at Foxg1 / Neurod6; the H3K27ac experiments were told apart from
other histone marks by their peak profile (about 50,000 peaks, 20-30 % at promoters, no peaks at silent
developmental promoters such as Pax6 in liver). Run from the repository root:

    uv run python packaging/examples/make_mouse_examples.py

Writes labseq/data/example_integration/{rna,atac,h3k27ac}."""

from __future__ import annotations

import gzip
import io
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CHROM = "chr11"
BIN = 100  # bp per bigWig value (keeps files small)
FLOOR = 1.5  # fold change below this (background) is left out
S3 = "https://encode-public.s3.amazonaws.com/"
FASTA = "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/mm10/mm10.fa"  # 50 bases per line
FASTA_ORDER = ["chr1", "chr10", "chr11"]  # chromosomes before chr11 in that file
GENCODE = S3 + "2019/06/04/2db3b447-2a33-46f9-b76c-1b38ae0927da/gencode.vM21.primary_assembly.annotation_UCSC_names.gtf.gz"

RNA = {  # RSEM gene quantifications per replicate: ENCSR826HIQ (liver), ENCSR752RGN (forebrain)
    "liver": ["2021/03/15/41e18020-9c4b-4e35-8f40-5b7aff3d8c42/ENCFF620ZGA.tsv",
              "2021/03/15/9193d11e-3268-4105-b966-dc96791a5c54/ENCFF760EZS.tsv"],
    "forebrain": ["2021/03/15/e1e8a05d-0089-4400-a061-fd9f5fb4d670/ENCFF080PBH.tsv",
                  "2021/03/15/c30e4277-456a-4f87-937a-ebfb99f66883/ENCFF890FJF.tsv"],
}
ATAC = {  # fold change over control per replicate: ENCSR609OHJ (liver), ENCSR836PUC (forebrain)
    "liver": ["2020/08/18/9d207e5d-c091-48e0-b33b-adfc75e9ad31/ENCFF654QPP.bigWig",
              "2020/08/18/c40083c1-7f62-4654-80bc-4cef312e28a2/ENCFF304JEB.bigWig"],
    "forebrain": ["2020/08/17/1d809437-1c8b-49a7-bf7a-c09b6c1c3b62/ENCFF365KJF.bigWig",
                  "2020/08/17/29e762af-970d-4cc5-98f8-fd1fa5a9da83/ENCFF807OVL.bigWig"],
}
ATAC_PEAKS = {"liver": "2020/08/18/4f1e294d-0797-4196-864f-0103f2732f17/ENCFF563ZWH.bed.gz",
              "forebrain": "2020/08/17/bd6eff06-28cf-46af-8163-d8a49c1de0e1/ENCFF349HIZ.bed.gz"}
K27AC = {  # ENCSR616TJM (liver), ENCSR428OEK (forebrain)
    "liver": ["2020/10/09/c2517c6d-6503-40fb-b3a2-3c0e1ed9ade7/ENCFF251RDF.bigWig",
              "2020/10/09/7f554400-297a-491b-a5b4-29ace8d5279d/ENCFF071WXC.bigWig"],
    "forebrain": ["2020/10/10/669f688e-5c3a-4deb-b7e7-40fb57cae9c6/ENCFF711SVJ.bigWig",
                  "2020/10/10/ce2cee9f-5036-4e50-8c11-601da670b3e2/ENCFF115QZV.bigWig"],
}
K27AC_PEAKS = {"liver": "2020/10/09/30d1010d-dd95-4058-9ea9-58e573d348b6/ENCFF458DFX.bed.gz",
               "forebrain": "2020/10/10/37cc03c5-46cf-4ef2-bd2b-7fb730ceca83/ENCFF975DYX.bed.gz"}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 - fixed public hosts
        return r.read()


CACHE = Path(os.environ.get("ENCODE_CACHE", Path(tempfile.gettempdir()) / "encode_cache"))


def local(url: str) -> str:
    """Download once into ENCODE_CACHE (reading a remote bigWig block by block is far slower)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / url.rsplit("/", 1)[1]
    if not out.exists():
        tmp = out.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f, 1 << 22)
        tmp.rename(out)
    return str(out)


def bigwig_chrom(url: str, out: Path, size: int) -> None:
    import pybigtools

    bw = pybigtools.open(local(url))
    n = size // BIN
    v = np.asarray(bw.values(CHROM, 0, n * BIN, bins=n, summary="mean", exact=False, fillna=0), dtype=float)
    v = np.nan_to_num(v)
    v = np.where(v < FLOOR, 0.0, np.round(v * 2) / 2)  # half-unit steps: smaller files, same picture

    def runs():
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[j + 1] == v[i]:
                j += 1
            if v[i] > 0:
                yield CHROM, i * BIN, (j + 1) * BIN, float(v[i])
            i = j + 1

    w = pybigtools.open(str(out), "w")
    w.write({CHROM: size}, runs())


def peaks_chrom(url: str) -> pd.DataFrame:
    raw = gzip.decompress(Path(local(url)).read_bytes()).decode()
    d = pd.read_csv(io.StringIO(raw), sep="\t", header=None)
    return d[d[0] == CHROM].sort_values(1)


def sequences(root: Path, size: int, flank: int = 100, max_width: int = 2000, seed: int = 1) -> None:
    """DNA of all peaks (+ flank, at most ``max_width``) and as many random chr19 regions of the same widths, for the
    motif steps (the app reads such 'region FASTA' files when the whole genome is not given)."""
    from labseq.core import genomes as GN

    sizes = GN.sizes("mm10")
    off = 0
    for c in FASTA_ORDER[:-1]:  # the file has no public index: work out where chr11 starts (50 bases per line)
        off += len(c) + 2 + sizes[c] + (sizes[c] + 49) // 50
    off += len(CHROM) + 2
    n = sizes[CHROM]
    last = off + n + (n + 49) // 50
    req = urllib.request.Request(FASTA, headers={"Range": f"bytes={off}-{last}"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310
        seq = r.read().decode().replace("\n", "").upper()[:n]
    assert len(seq) == n, (len(seq), n)
    regions = []
    for f in sorted(root.glob("*/peaks/*_rep1_peaks.narrowPeak")):
        for line in f.read_text().splitlines():
            c, a, b = line.split("\t")[:3]
            a, b = int(a), int(b)
            if b - a > max_width:
                m = (a + b) // 2
                a, b = m - max_width // 2, m + max_width // 2
            regions.append((max(0, a - flank), min(size, b + flank)))
    regions = sorted(set(regions))
    rng = np.random.default_rng(seed)
    bg = []
    for a, b in regions:
        w = b - a
        for _ in range(20):
            s0 = int(rng.integers(0, size - w))
            if seq[s0:s0 + w].count("N") < w // 10:
                bg.append((s0, s0 + w))
                break
    with gzip.open(root / "sequences.fa.gz", "wt", compresslevel=9) as out:
        for a, b in sorted(set(regions + bg)):
            out.write(f">{CHROM}:{a}-{b}\n{seq[a:b]}\n")
    print("sequences", len(regions), "peaks +", len(bg), "background")


def gene_names() -> dict[str, str]:
    """GENCODE vM21 gene ID (no version) -> symbol, for the genes on CHROM."""
    out = {}
    with gzip.open(local(GENCODE), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.split("\t")
            if c[2] != "gene" or c[0] != CHROM:
                continue
            attrs = dict(x.strip().split(" ", 1) for x in c[8].strip().rstrip(";").split(";") if x.strip())
            gid = attrs["gene_id"].strip('"').split(".")[0]
            if attrs.get("gene_type", "").strip('"') in ("protein_coding", "lncRNA", "lincRNA"):
                out[gid] = attrs["gene_name"].strip('"')
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2] / "labseq" / "data" / "example_integration"
    if root.exists():
        shutil.rmtree(root)
    sys.path.insert(0, str(root.parents[2]))
    from labseq.core import genomes as GN

    size = GN.sizes("mm10")[CHROM]
    # ---------------------------------------------------------------- RNA
    names = gene_names()
    cols = {}
    for cond, files in RNA.items():
        for i, f in enumerate(files, 1):
            d = pd.read_csv(local(S3 + f), sep="\t", usecols=["gene_id", "expected_count"])
            d["gene_id"] = d["gene_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
            cols[f"{cond}_rep{i}"] = d.set_index("gene_id")["expected_count"]
    counts = pd.DataFrame(cols).fillna(0).round().astype(int)
    counts = counts.loc[counts.index.isin(names)]
    counts.insert(0, "gene_name", [names[g] for g in counts.index])
    counts.index.name = "Geneid"
    (root / "rna").mkdir(parents=True)
    counts.to_csv(root / "rna" / "counts.tsv.gz", sep="\t")
    pd.DataFrame({"sample": list(cols), "tissue": [c.split("_")[0] for c in cols],
                  "replicate": [c[-1] for c in cols]}).to_csv(root / "rna" / "samples.csv", index=False)
    print("RNA", counts.shape, flush=True)
    # ---------------------------------------------------------------- chromatin
    for name, bws, peaks in (("atac", ATAC, ATAC_PEAKS), ("h3k27ac", K27AC, K27AC_PEAKS)):
        d = root / name
        (d / "bigwig").mkdir(parents=True)
        (d / "peaks").mkdir()
        sheet = []
        for cond, files in bws.items():
            p = peaks_chrom(S3 + peaks[cond])
            for i, f in enumerate(files, 1):
                s = f"{cond}_rep{i}"
                bigwig_chrom(S3 + f, d / "bigwig" / f"{s}.bigWig", size)
                # ENCODE gives replicated peaks per experiment: each replicate of a condition gets that set
                p.to_csv(d / "peaks" / f"{s}_peaks.narrowPeak", sep="\t", header=False, index=False)
                sheet.append({"sample": s, "group": cond, "replicate": i, "control": ""})
                print(name, s, (d / "bigwig" / f"{s}.bigWig").stat().st_size // 1000, "kB,", len(p), "peaks", flush=True)
        pd.DataFrame(sheet).to_csv(d / "samplesheet.csv", index=False)
    sequences(root, size)
    (root / "README.md").write_text(
        "Mouse example: embryonic liver vs forebrain, ENCODE (mm10), chromosome 11 only.\n\n"
        "- RNA-seq gene quantifications (RSEM expected counts): ENCSR826HIQ (liver), ENCSR752RGN (forebrain)\n"
        "- ATAC-seq fold-change bigWigs and replicated peaks: ENCSR609OHJ (liver), ENCSR836PUC (forebrain)\n"
        "- H3K27ac ChIP-seq fold-change bigWigs and replicated peaks: ENCSR616TJM (liver), ENCSR428OEK (forebrain)\n\n"
        "Tissue identity was checked on the data (liver: Alb, Afp; forebrain: Foxg1, Neurod6). bigWigs averaged to "
        f"{BIN} bp, fold change below {FLOOR} left out. Each replicate carries its experiment's replicated peaks. "
        "Peak counts are\ncomputed from the signal. Gene symbols: GENCODE vM21. ENCODE data are free to use (cite "
        "the ENCODE Consortium).\nBuilt by packaging/examples/make_mouse_examples.py.\n")


if __name__ == "__main__":
    main()
