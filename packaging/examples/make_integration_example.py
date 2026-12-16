"""Build the bundled integration example: matched RNA-seq, ATAC-seq and H3K27ac ChIP-seq of K562 and HepG2 cells
(ENCODE, GRCh38), two replicates each, cut to one chromosome.

Files are read straight from ENCODE's public bucket (encode-public.s3.amazonaws.com); only one chromosome of each
bigWig is streamed. Gene symbols come from HGNC. Run from the repository root:

    uv run python packaging/examples/make_integration_example.py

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

CHROM = "chr19"
BIN = 100  # bp per bigWig value (keeps files small)
FLOOR = 1.5  # fold change below this (background) is left out
S3 = "https://encode-public.s3.amazonaws.com/"
FASTA = "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/hg38/hg38.fa"
HGNC = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"

# condition -> replicate files. Cell identity was checked on the data (ALB / APOA2 high in HepG2, HBG2 / GATA1 in
# K562) because the ENCODE portal is not reachable from the build machine.
RNA = {  # gene quantifications (RSEM), ENCSR000AEM (K562) and ENCSR000CPE (HepG2)
    "K562": ["2021/06/01/2b15702d-3d44-4f05-8dc5-9e55d9d5fd72/ENCFF222UVT.tsv",
             "2021/06/01/6fed2178-7210-40f4-9dee-3ea8036a5e59/ENCFF742CVV.tsv"],
    "HepG2": ["2021/04/17/8f4f33eb-f8b9-4b87-a4aa-dc0530007351/ENCFF168QKW.tsv",
              "2021/04/17/0f708342-13b6-4374-ba7a-c39fce0333d4/ENCFF831QQF.tsv"],
}
ATAC = {  # fold change over control, per replicate: ENCSR483RKN (K562), ENCSR042AWH (HepG2)
    "K562": ["2021/02/24/b9f2e4b0-d302-4c14-adb3-d659ae21cf42/ENCFF496GRF.bigWig",
             "2021/02/24/8a7c45b6-a1a8-40f3-b209-e038313fc913/ENCFF451IKJ.bigWig"],
    "HepG2": ["2021/02/24/e0439bd3-42ec-4a32-a9f9-a27496c957f4/ENCFF029XKY.bigWig",
              "2021/02/24/3b34029b-15c5-478d-b05e-3e720a2b2288/ENCFF782GKX.bigWig"],
}
ATAC_PEAKS = {"K562": "2021/02/24/033ce437-3755-4499-94bf-362d1ec487d5/ENCFF091NSB.bed.gz",
              "HepG2": "2021/02/24/f433df51-18f1-47ee-a595-6ef350f4b636/ENCFF263JJA.bed.gz"}
K27AC = {  # ENCSR000AKP (K562), ENCSR000AMO (HepG2)
    "K562": ["2022/06/14/37574e28-7347-4636-9dd9-11bb87f1b965/ENCFF177JXC.bigWig",
             "2022/06/14/f774d0cc-aa31-4a00-8dd1-c153c9459962/ENCFF289IVJ.bigWig"],
    "HepG2": ["2022/06/14/13425080-bb7d-4e4c-bac4-181184b3ed4d/ENCFF084DIM.bigWig",
              "2020/09/30/491e73c5-cfca-493a-9fe7-f0a5f7a8d1f4/ENCFF401PIF.bigWig"],
}
K27AC_PEAKS = {"K562": "2022/06/14/2b4826f0-39f0-4ffd-91be-520cf780a424/ENCFF532MMV.bed.gz",
               "HepG2": "2020/09/30/95cc27b5-30d6-4382-8f84-af26677db362/ENCFF012ADZ.bed.gz"}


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
    fai = fetch(FASTA + ".fai").decode().splitlines()
    row = next(r.split("\t") for r in fai if r.split("\t")[0] == CHROM)
    n, off, per_line, per_bytes = int(row[1]), int(row[2]), int(row[3]), int(row[4])
    last = off + (n // per_line) * per_bytes + n % per_line
    req = urllib.request.Request(FASTA, headers={"Range": f"bytes={off}-{last}"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310
        seq = r.read().decode().replace("\n", "").upper()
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


def main() -> None:
    root = Path(__file__).resolve().parents[2] / "labseq" / "data" / "example_integration"
    if root.exists():
        shutil.rmtree(root)
    sys.path.insert(0, str(root.parents[2]))
    from labseq.core import genomes as GN

    size = GN.sizes("hg38")[CHROM]
    # ---------------------------------------------------------------- RNA
    hg = pd.read_csv(io.BytesIO(fetch(HGNC)), sep="\t", usecols=["symbol", "ensembl_gene_id", "location"],
                     dtype=str).dropna(subset=["ensembl_gene_id"])
    on = hg[hg["location"].fillna("").str.match(r"^19[pq]")]
    names = dict(zip(on["ensembl_gene_id"], on["symbol"], strict=True))
    cols = {}
    for cond, files in RNA.items():
        for i, f in enumerate(files, 1):
            d = pd.read_csv(io.BytesIO(fetch(S3 + f)), sep="\t", usecols=["gene_id", "expected_count"])
            d["gene_id"] = d["gene_id"].str.replace(r"\.\d+$", "", regex=True)
            cols[f"{cond}_rep{i}"] = d.set_index("gene_id")["expected_count"]
    counts = pd.DataFrame(cols).round().astype(int)
    counts = counts.loc[counts.index.isin(names)]
    counts.insert(0, "gene_name", [names[g] for g in counts.index])
    counts.index.name = "Geneid"
    (root / "rna").mkdir(parents=True)
    counts.to_csv(root / "rna" / "counts.tsv.gz", sep="\t")
    pd.DataFrame({"sample": list(cols), "cell": [c.split("_")[0] for c in cols],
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
        "Integration example: K562 vs HepG2 cells, ENCODE (GRCh38), chromosome 19 only.\n\n"
        "- RNA-seq gene quantifications (RSEM expected counts): ENCSR000AEM (K562), ENCSR000CPE (HepG2)\n"
        "- ATAC-seq fold-change bigWigs and replicated peaks: ENCSR483RKN (K562), ENCSR042AWH (HepG2)\n"
        "- H3K27ac ChIP-seq fold-change bigWigs and replicated peaks: ENCSR000AKP (K562), ENCSR000AMO (HepG2)\n\n"
        f"bigWigs averaged to {BIN} bp, fold change below {FLOOR} left out. Each replicate carries its experiment's replicated peaks. Peak counts are\n"
        "computed from the signal. Gene symbols: HGNC. ENCODE data are free to use (cite the ENCODE Consortium).\n"
        "Built by packaging/examples/make_integration_example.py.\n")


if __name__ == "__main__":
    main()
