"""Build the small built-in references in labseq/data/genomes/ (run once by a developer).

For each genome: genes.bed.gz (BED12, one transcript per gene: the longest RefSeq NM_/NR_ model, main
chromosomes only), chrom.sizes, and when available cytoband.txt.gz and alias.tab. Sources are the public
UCSC-derived files mirrored by the igv.js team on Amazon S3 (igv.org.genomes).

    python packaging/genomes/make_builtin_genomes.py /tmp/ref labseq/data/genomes
"""

from __future__ import annotations

import gzip
import re
import sys
import urllib.request
from pathlib import Path

S3 = "https://s3.amazonaws.com/igv.org.genomes"
SRC = {
    "hg38": {"genes": f"{S3}/hg38/ncbiRefSeq.txt.gz", "cytoband": f"{S3}/hg38/annotations/cytoBandIdeo.txt.gz",
             "alias": f"{S3}/hg38/hg38_alias.tab",
             "fai": "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/hg38/hg38.fa.fai"},
    "mm39": {"genes": f"{S3}/mm39/ncbiRefSeq.txt.gz", "cytoband": f"{S3}/mm39/cytoBandIdeo.txt.gz",
             "alias": f"{S3}/mm39/mm39_alias.tab", "fai": f"{S3}/mm39/mm39.fa.fai"},
    "mm10": {"genes": f"{S3}/mm10/ncbiRefSeq.txt.gz",
             # GRCm38 bands from the ideogram npm package (CC0): igv's own mm10 cytoband file is not public
             "ideogram_bands": ("https://registry.npmjs.org/ideogram/-/ideogram-1.53.0.tgz",
                                "package/dist/data/bands/native/mus-musculus-GCF_000001635.20.json")},
    "sacCer3": {"genes": f"{S3}/sacCer3/ncbiRefGene.txt.gz", "alias": f"{S3}/sacCer3/sacCer3_alias.tab",
                "fai": f"{S3}/sacCer3/sacCer3.fa.fai"},
}
MAIN = re.compile(r"^chr([0-9]+|[XYM]|[IVX]+|Mito)$")


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def build(gid: str, work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    src = SRC[gid]
    best: dict[str, tuple] = {}
    with gzip.open(fetch(src["genes"], work / f"{gid}_genes.txt.gz"), "rt") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            name, chrom, strand, s, e = c[1], c[2], c[3], int(c[4]), int(c[5])
            if not MAIN.match(chrom):
                continue
            starts = [int(x) for x in c[9].strip(",").split(",")]
            ends = [int(x) for x in c[10].strip(",").split(",")]
            gene = c[12]
            rank = (name.startswith("NM_"), name.startswith("NR_"), e - s)
            if gene not in best or rank > best[gene][0]:
                best[gene] = (rank, chrom, s, e, strand, starts, ends, int(c[6]), int(c[7]))
    rows = []
    for gene, (_r, chrom, s, e, strand, starts, ends, cs, ce) in best.items():
        sizes = ",".join(str(b - a) for a, b in zip(starts, ends, strict=True))
        offs = ",".join(str(a - s) for a in starts)
        rows.append((chrom, s, e, gene, strand, cs, ce, len(starts), sizes, offs))
    rows.sort(key=lambda r: (r[0], r[1]))
    with gzip.open(out / "genes.bed.gz", "wt", compresslevel=9) as f:
        for chrom, s, e, gene, strand, cs, ce, n, sizes, offs in rows:
            f.write(f"{chrom}\t{s}\t{e}\t{gene}\t0\t{strand}\t{cs}\t{ce}\t0\t{n}\t{sizes}\t{offs}\n")
    if "fai" in src:
        fai = fetch(src["fai"], work / f"{gid}.fai").read_text().splitlines()
        sizes = [ln.split("\t")[:2] for ln in fai if MAIN.match(ln.split("\t")[0])]
        (out / "chrom.sizes").write_text("".join(f"{c}\t{n}\n" for c, n in sizes))
    if "cytoband" in src:
        with gzip.open(fetch(src["cytoband"], work / f"{gid}_cyto.txt.gz"), "rt") as f:
            keep = [ln for ln in f if MAIN.match(ln.split("\t")[0])]
        with gzip.open(out / "cytoband.txt.gz", "wt") as f:
            f.writelines(keep)
    if "ideogram_bands" in src:
        import json
        import tarfile

        url, member = src["ideogram_bands"]
        with tarfile.open(fetch(url, work / "ideogram.tgz")) as tf:
            bands = json.load(tf.extractfile(member))["chrBands"]
        with gzip.open(out / "cytoband.txt.gz", "wt") as f:
            for b in bands:  # "1 q A1 1 18 2 8840440 gpos 100": chrom arm band iscn_start iscn_end bp_start bp_end stain
                x = b.split()
                c, arm, name, s_, e_ = x[0], x[1], x[2], int(x[5]), x[6]
                stain = "".join(x[7:9])
                f.write(f"chr{c}\t{max(0, s_ - 1)}\t{e_}\t{arm + name if name == 'ter' else name}\t{stain}\n")
    if "alias" in src:
        lines = fetch(src["alias"], work / f"{gid}_alias.tab").read_text().splitlines()
        (out / "alias.tab").write_text("".join(ln + "\n" for ln in lines if MAIN.match(ln.split("\t")[0])))
    print(gid, len(rows), "genes")


if __name__ == "__main__":
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    for g in SRC:
        build(g, work, out / g)
