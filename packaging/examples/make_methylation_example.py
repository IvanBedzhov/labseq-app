"""Build the bundled MOUSE methylation example: ENCODE whole-genome bisulfite sequencing (WGBS) of embryonic day
16.5 liver (ENCSR129SBE) and forebrain (ENCSR430SAY), mm10, two replicates each, matching the RNA-seq / ATAC-seq /
H3K27ac examples (embryonic liver vs forebrain, chr11).

WGBS reads 5mC and 5hmC as methylated, like EM-seq, so these samples are mark "total" (5mC + 5hmC). ENCODE has no
mouse 5hmC data, so the example has no 5hmC samples. Kept: chr11:90-106 Mb (Col1a1, Igf2bp1, the Hoxb cluster,
Erbb2, Top2a, the keratin cluster, Stat3 / Stat5, Brca1…), written as Bismark coverage files (the format most
EM-seq pipelines give), both strands merged. Files: ENCODE's public bucket (bedMethyl, "methylation state at CpG").

    uv run python packaging/examples/make_methylation_example.py

Writes labseq/data/example_integration/methylation/."""

from __future__ import annotations

import gzip
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from labseq.core import methylation as ME  # noqa: E402

S3 = "https://encode-public.s3.amazonaws.com/"
FILES = {  # bedMethyl CpG calls per replicate
    "liver_1": "2016/12/09/714f82af-0c19-47e3-bfcc-07277599000c/ENCFF243ELJ.bed.gz",
    "liver_2": "2016/12/09/6f6e33cf-6e0d-4f73-afa0-50cf75f81dc8/ENCFF363NVM.bed.gz",
    "forebrain_1": "2017/01/06/b04feb7c-83e3-425e-a3ff-4d26bbcbedfd/ENCFF098QRE.bed.gz",
    "forebrain_2": "2017/01/06/57e4bf04-a0e1-45b2-b274-b278ef50d59a/ENCFF592SYK.bed.gz",
}
CHROM, START, END = "chr11", 90_000_000, 106_000_000
OUT = ROOT / "labseq" / "data" / "example_integration" / "methylation"
CACHE = Path("/tmp/enc")


def chr11(name: str, rel: str) -> Path:
    """The chromosome-11 rows of one ENCODE file (streamed; the full files are about 500 MB)."""
    out = CACHE / (Path(rel).name.replace(".bed.gz", ".chr11.bed.gz"))
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(S3 + rel, timeout=600) as r, gzip.open(r) as g, gzip.open(out, "wt") as w:  # noqa: S310
        for line in g:
            if line.startswith(b"chr11\t"):
                w.write(line.decode())
    return out


FASTA = "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/mm10/mm10.fa"  # 50 bases per line, no .fai


def genome_piece() -> None:
    """The DNA of chr11:90-106 Mb as one 'region FASTA' record (CpG o/e, promoter classes, motifs in DMRs)."""
    from labseq.core import genomes as GN

    sizes = GN.sizes("mm10")
    off = 0
    for c in ("chr1", "chr10"):  # chromosomes before chr11 in that file
        off += len(c) + 2 + sizes[c] + (sizes[c] + 49) // 50
    off += len(CHROM) + 2
    a = off + START + START // 50
    b = off + END + END // 50
    req = urllib.request.Request(FASTA, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310
        seq = r.read().decode().replace("\n", "").upper()[:END - START]
    assert len(seq) == END - START, len(seq)
    with gzip.open(OUT / "genome_chr11_90-106Mb.fa.gz", "wt", compresslevel=9) as f:
        f.write(f">{CHROM}:{START}-{END}\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i:i + 80] + "\n")
    print("genome piece", len(seq), "bp; CG", seq.count("CG"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    genome_piece()
    for name, rel in FILES.items():
        c = ME.read_calls(chr11(name, rel), name)
        keep = (c.chrom == CHROM) & (c.pos >= START) & (c.pos < END)
        with gzip.open(OUT / f"{name}.bismark.cov.gz", "wt", compresslevel=9) as f:
            for p, m, n in zip(c.pos[keep], c.meth[keep], c.cov[keep], strict=True):
                f.write(f"{CHROM}\t{p + 1}\t{p + 1}\t{m / n * 100:.4g}\t{m}\t{n - m}\n")
        print(name, int(keep.sum()), "CpGs")
    (OUT / "samplesheet.csv").write_text(
        "sample,group,replicate,mark,pair,encode\n"
        "liver_1,liver,1,total,liver_1,ENCSR129SBE\nliver_2,liver,2,total,liver_2,ENCSR129SBE\n"
        "forebrain_1,forebrain,1,total,forebrain_1,ENCSR430SAY\nforebrain_2,forebrain,2,total,forebrain_2,ENCSR430SAY\n")


if __name__ == "__main__":
    main()
