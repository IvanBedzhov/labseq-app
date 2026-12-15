"""Build the bundled ChIP-seq, CUT&RUN and ATAC-seq example data from the nf-core test reads.

Not part of the app: run once by a developer (needs bowtie2, samtools, bedtools, macs3, featureCounts and
bedGraphToBigWig on PATH, e.g. from bioconda). Writes small nf-core-like result folders to
``labseq/data/example_chromatin/<assay>/``:

    bigwig/<sample>.bigWig                      coverage, scaled to 1 million fragments (like nf-core)
    peaks/<sample>_peaks.narrowPeak|broadPeak   MACS3 peaks
    consensus/consensus_peaks.featureCounts.txt fragments per consensus peak (featureCounts)
    qc/<sample>.FRiP_mqc.tsv, <sample>.insert_sizes.tsv
    genes.gtf.gz                                gene models
    sequences.fa.gz                             DNA of the consensus peaks and of random background regions
    samplesheet.csv

Usage:  python make_chromatin_examples.py RAW_DIR OUT_DIR
RAW_DIR holds the files downloaded from https://github.com/nf-core/test-datasets (branches atacseq,
chipseq and cutandrun), see README in the output folder.
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

THREADS = "4"


def sh(cmd: str) -> None:
    print("+", cmd[:200], flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def align(raw: Path, work: Path, index: str, name: str, r1: str, r2: str) -> Path:
    bam = work / f"{name}.bam"
    if bam.exists():
        return bam
    # local alignment soft-clips Nextera/TruSeq adapters, so no separate trimming step is needed
    sh(f"bowtie2 --very-sensitive --local -X 2000 --no-mixed --no-discordant -p {THREADS} -x {index} "
       f"-1 {raw / r1} -2 {raw / r2} 2> {work / name}.bt2.log | samtools view -b -q 20 -f 2 - "
       f"| samtools collate -O - | samtools fixmate -m - - | samtools sort -@ {THREADS} - "
       f"| samtools markdup -r - {bam}")
    sh(f"samtools index {bam}")
    return bam


def chrom_sizes(fasta: Path, out: Path) -> Path:
    sh(f"samtools faidx {fasta} && cut -f1,2 {fasta}.fai > {out}")
    return out


def bigwig(bam: Path, sizes: Path, out: Path, binsize: int) -> None:
    """Fragment coverage per 1 million fragments, averaged in ``binsize`` bins (keeps the files small)."""
    n = int(subprocess.run(f"samtools view -c -f 64 {bam}", shell=True, capture_output=True, text=True).stdout)
    scale = 1e6 / max(n, 1)
    bg = out.with_suffix(".bedGraph")
    sh(f"samtools sort -n {bam} | bedtools bamtobed -bedpe -i - | awk -v OFS='\\t' '$1==$4{{s=($2<$5?$2:$5); "
       f"e=($3>$6?$3:$6); print $1,s,e}}' | sort -k1,1 -k2,2n > {bam}.frag.bed")
    sh(f"bedtools genomecov -bg -i {bam}.frag.bed -g {sizes} -scale {scale} > {bg}.raw")
    # average into fixed bins
    sh(f"bedtools makewindows -g {sizes} -w {binsize} > {out.parent}/win.bed")
    sh(f"bedtools map -a {out.parent}/win.bed -b {bg}.raw -c 4 -o mean -null 0 "
       f"| awk -v OFS='\\t' '$4>0{{printf \"%s\\t%d\\t%d\\t%.3f\\n\", $1,$2,$3,$4}}' > {bg}")
    sh(f"bedGraphToBigWig {bg} {sizes} {out}")
    for f in (bg, Path(str(bg) + ".raw"), out.parent / "win.bed"):
        f.unlink()


def insert_sizes(bam: Path, out: Path) -> None:
    sh(f"samtools view -f 64 {bam} | awk '{{t=$9<0?-$9:$9; if(t>0 && t<1000) c[t]++}} END{{print \"insert_size"
       f"\\tcount\"; for(k in c) print k\"\\t\"c[k]}}' | sort -k1,1n > {out}")


def frip(bam: Path, peaks: Path, out: Path, name: str) -> None:
    total = int(subprocess.run(f"samtools view -c -f 64 {bam}", shell=True, capture_output=True,
                               text=True).stdout)
    inp = int(subprocess.run(f"cut -f1-3 {peaks} | sort -k1,1 -k2,2n | bedtools merge -i - "
                             f"| bedtools intersect -u -a {bam}.frag.bed -b - | wc -l", shell=True,
                             capture_output=True, text=True).stdout)
    out.write_text(f"Sample\tFRiP\tfragments\tfragments_in_peaks\n{name}\t{inp / max(total, 1):.4f}\t{total}\t{inp}\n")


def consensus(peak_files: list[Path], out_dir: Path, bams: list[Path], names: list[str]) -> Path:
    bed = out_dir / "consensus_peaks.bed"
    sh(f"cat {' '.join(map(str, peak_files))} | cut -f1-3 | sort -k1,1 -k2,2n | bedtools merge -i - "
       f"| awk -v OFS='\\t' '{{print $1,$2,$3,\"peak_\"NR}}' > {bed}")
    saf = out_dir / "consensus_peaks.saf"
    sh(f"awk -v OFS='\\t' 'BEGIN{{print \"GeneID\",\"Chr\",\"Start\",\"End\",\"Strand\"}} {{print $4,$1,$2+1,$3,"
       f"\"+\"}}' {bed} > {saf}")
    fc = out_dir / "consensus_peaks.featureCounts.txt"
    sh(f"featureCounts -F SAF -O --fracOverlap 0.2 -p --countReadPairs -T {THREADS} -a {saf} -o {fc} "
       + " ".join(map(str, bams)))
    # sample names instead of BAM paths in the header (as nf-core does)
    lines = fc.read_text().splitlines()
    hdr = lines[1].split("\t")
    hdr[6:] = names
    lines[1] = "\t".join(hdr)
    fc.write_text("\n".join(lines) + "\n")
    saf.unlink()
    return bed


def sequences(fasta: Path, bed: Path, out: Path, n_background: int = 3, flank: int = 100, seed: int = 1) -> None:
    """Consensus peaks (+ flank) and random background regions of the same widths, for motif analysis."""
    rng = np.random.default_rng(seed)
    sizes = {}
    for line in Path(f"{fasta}.fai").read_text().splitlines():
        c, n = line.split("\t")[:2]
        sizes[c] = int(n)
    regions = []
    for line in bed.read_text().splitlines():
        c, s, e = line.split("\t")[:3]
        s, e = max(0, int(s) - flank), min(sizes[c], int(e) + flank)
        regions.append((c, s, e))
    chroms = [c for c in sizes if sizes[c] > 5000]
    w = np.array([sizes[c] for c in chroms], float)
    bg = []
    for _c0, s0, e0 in regions:
        for _ in range(n_background):
            c = chroms[rng.choice(len(chroms), p=w / w.sum())]
            width = e0 - s0
            s = int(rng.integers(0, max(1, sizes[c] - width)))
            bg.append((c, s, s + width))
    tmp = out.with_suffix(".regions.bed")
    allr = sorted(set(regions + bg))
    tmp.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in allr))
    merged = out.with_suffix(".merged.bed")
    sh(f"sort -k1,1 -k2,2n {tmp} | bedtools merge -i - > {merged}")
    fa = out.with_suffix("")
    sh(f"bedtools getfasta -fi {fasta} -bed {merged} -fo {fa}")
    with open(fa, "rb") as fi, gzip.open(out, "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)
    for f in (tmp, merged, fa):
        f.unlink()


ASSAYS = {
    "atac": dict(
        genome="yeast", binsize=20, peak_mode="narrow", gsize="1.2e7",
        samples=[("T0_rep1", "T0", "1", "SRR1822153_1.fastq.gz", "SRR1822153_2.fastq.gz", ""),
                 ("T0_rep2", "T0", "2", "SRR1822154_1.fastq.gz", "SRR1822154_2.fastq.gz", ""),
                 ("T15_rep1", "T15", "1", "SRR1822157_1.fastq.gz", "SRR1822157_2.fastq.gz", ""),
                 ("T15_rep2", "T15", "2", "SRR1822158_1.fastq.gz", "SRR1822158_2.fastq.gz", "")],
        controls={},
    ),
    "chip": dict(
        genome="yeast", binsize=20, peak_mode="narrow", gsize="1.2e7",
        samples=[("SPT5_T0_rep1", "T0", "1", "SRR1822153_1.fastq.gz", "SRR1822153_2.fastq.gz", "INPUT_rep1"),
                 ("SPT5_T0_rep2", "T0", "2", "SRR1822154_1.fastq.gz", "SRR1822154_2.fastq.gz", "INPUT_rep2"),
                 ("SPT5_T15_rep1", "T15", "1", "SRR1822157_1.fastq.gz", "SRR1822157_2.fastq.gz", "INPUT_rep1"),
                 ("SPT5_T15_rep2", "T15", "2", "SRR1822158_1.fastq.gz", "SRR1822158_2.fastq.gz", "INPUT_rep2")],
        controls={"INPUT_rep1": ("SRR5204809_Spt5-ChIP_Input1_R1.fastq.gz", "SRR5204809_Spt5-ChIP_Input1_R2.fastq.gz"),
                  "INPUT_rep2": ("SRR5204810_Spt5-ChIP_Input2_R1.fastq.gz", "SRR5204810_Spt5-ChIP_Input2_R2.fastq.gz")},
    ),
    "cutrun": dict(
        genome="hg38chr20", binsize=50, peak_mode="mixed", gsize="6.4e7",
        samples=[("H3K4me3_rep1", "H3K4me3", "1", "h3k4me3_rep1_r1.fastq.gz", "h3k4me3_rep1_r2.fastq.gz", "IgG_rep1"),
                 ("H3K4me3_rep2", "H3K4me3", "2", "h3k4me3_rep2_r1.fastq.gz", "h3k4me3_rep2_r2.fastq.gz", "IgG_rep2"),
                 ("H3K27me3_rep1", "H3K27me3", "1", "h3k27me3_rep1_r1.fastq.gz", "h3k27me3_rep1_r2.fastq.gz",
                  "IgG_rep1"),
                 ("H3K27me3_rep2", "H3K27me3", "2", "h3k27me3_rep2_r1.fastq.gz", "h3k27me3_rep2_r2.fastq.gz",
                  "IgG_rep2")],
        controls={"IgG_rep1": ("igg_rep1_r1.fastq.gz", "igg_rep1_r2.fastq.gz"),
                  "IgG_rep2": ("igg_rep2_r1.fastq.gz", "igg_rep2_r2.fastq.gz")},
    ),
}


def genome(raw: Path, work: Path, name: str) -> tuple[str, Path, Path]:
    """bowtie2 index prefix, FASTA and gzipped GTF."""
    if name == "yeast":
        fa = work / "yeast.fa"
        if not fa.exists():
            shutil.copy(raw / "yeast.fa", fa)
            sh(f"bowtie2-build --threads {THREADS} -q {fa} {work}/yeast")
        gtf = work / "yeast.gtf.gz"
        if not gtf.exists():
            sh(f"gzip -9c {raw / 'yeast.gtf'} > {gtf}")
        return str(work / "yeast"), fa, gtf
    fa = work / "hg38-chr20.fa"
    if not fa.exists():
        sh(f"gunzip -c {raw / 'hg38-chr20.fa.gz'} > {fa}")
        sh(f"mkdir -p {work}/hgidx && tar -xzf {raw / 'hg38idx.tar.gz'} -C {work}/hgidx")
    idx = next((work / "hgidx").rglob("*.1.bt2")).with_suffix("").with_suffix("")
    return str(idx), fa, raw / "hg38-chr20-genes.gtf.gz"


def build(assay: str, raw: Path, out_root: Path, work_root: Path) -> None:
    cfg = ASSAYS[assay]
    work = work_root / cfg["genome"]
    work.mkdir(parents=True, exist_ok=True)
    index, fasta, gtf = genome(raw, work, cfg["genome"])
    out = out_root / assay
    if out.exists():
        shutil.rmtree(out)
    for d in ("bigwig", "peaks", "consensus", "qc"):
        (out / d).mkdir(parents=True)
    sizes = chrom_sizes(fasta, work / "chrom.sizes")
    bams = {}
    for name, (r1, r2) in cfg["controls"].items():
        bams[name] = align(raw, work, index, f"{assay}_{name}", r1, r2)
    peak_files = []
    for name, _group, _rep, r1, r2, ctrl in cfg["samples"]:
        bam = align(raw, work, index, name if assay != "chip" else f"chip_{name}", r1, r2)
        bams[name] = bam
        broad = cfg["peak_mode"] == "broad" or (cfg["peak_mode"] == "mixed" and "K27" in name)
        args = f"-t {bam} -f BAMPE -g {cfg['gsize']} -n {name} --outdir {work}/macs_{assay} --keep-dup all -q 0.05"
        if ctrl:
            args += f" -c {bams[ctrl]}"
        if broad:
            args += " --broad --broad-cutoff 0.1"
        sh(f"macs3 callpeak {args} 2> {work}/macs_{assay}_{name}.log")
        src = Path(f"{work}/macs_{assay}/{name}_peaks.{'broadPeak' if broad else 'narrowPeak'}")
        dst = out / "peaks" / src.name
        shutil.copy(src, dst)
        peak_files.append(dst)
    for name in [s[0] for s in cfg["samples"]] + list(cfg["controls"]):
        bw = out / "bigwig" / f"{name}.bigWig"
        if not Path(f"{bams[name]}.frag.bed").exists() or not bw.exists():
            bigwig(bams[name], sizes, bw, cfg["binsize"])
        insert_sizes(bams[name], out / "qc" / f"{name}.insert_sizes.tsv")
    names = [s[0] for s in cfg["samples"]]
    bed = consensus(peak_files, out / "consensus", [bams[n] for n in names], names)
    for name, pf in zip(names, peak_files, strict=True):
        frip(bams[name], pf, out / "qc" / f"{name}.FRiP_mqc.tsv", name)
    sequences(fasta, bed, out / "sequences.fa.gz")
    shutil.copy(gtf, out / "genes.gtf.gz")
    rows = ["sample,group,replicate,control"] + [f"{n},{g},{r},{c}" for n, g, r, _a, _b, c in cfg["samples"]]
    (out / "samplesheet.csv").write_text("\n".join(rows) + "\n")
    (out / "consensus" / "consensus_peaks.bed").unlink()


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    which = sys.argv[3:] or list(ASSAYS)
    for a in which:
        build(a, raw, out, raw.parent / "work")
