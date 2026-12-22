"""Build the bundled MOUSE examples: matched RNA-seq, ATAC-seq and H3K27ac ChIP-seq of embryonic mouse liver and
forebrain (ENCODE, mm10), two replicates each, cut to one chromosome (chr11).

The same ATAC-seq and H3K27ac folders are the ATAC-seq and ChIP-seq examples of the chromatin pages; all three
together are the integration example.

Files come from ENCODE's public bucket (encode-public.s3.amazonaws.com); stages and tissues were read from the
ENCODE portal. Run from the repository root:

    uv run python packaging/examples/make_mouse_examples.py

Writes labseq/data/example_integration/{rna,atac,h3k27ac}; run make_te_example.py afterwards (TE counts)."""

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
FLOOR = 1.5  # fold change below this is background: kept, but coarser away from the peaks
COARSE = 10  # bins averaged there
S3 = "https://encode-public.s3.amazonaws.com/"
FASTA = "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/mm10/mm10.fa"  # 50 bases per line
FASTA_ORDER = ["chr1", "chr10", "chr11"]  # chromosomes before chr11 in that file
GENCODE = S3 + "2019/06/04/2db3b447-2a33-46f9-b76c-1b38ae0927da/gencode.vM21.primary_assembly.annotation_UCSC_names.gtf.gz"

# All samples are embryonic day 16.5 (E16.5), like the methylation example; stages read from the ENCODE portal.
RNA = {  # RSEM gene quantifications per replicate: ENCSR826HIQ (liver), ENCSR080EVZ (forebrain)
    "liver": ["2021/03/15/41e18020-9c4b-4e35-8f40-5b7aff3d8c42/ENCFF620ZGA.tsv",
              "2021/03/15/9193d11e-3268-4105-b966-dc96791a5c54/ENCFF760EZS.tsv"],
    "forebrain": ["2021/03/15/6cdb0dab-be65-40c8-a5bb-8ce450f19d15/ENCFF029UVS.tsv",
                  "2021/03/15/69fcc90c-fd10-4ad7-8535-760485efda00/ENCFF719ADL.tsv"],
}
ATAC = {  # fold change over control per replicate: ENCSR255XTC (liver), ENCSR836PUC (forebrain)
    "liver": ["2020/08/18/fcd914b5-8b36-4943-98e6-809525486099/ENCFF495CJT.bigWig",
              "2020/08/18/da814b65-4262-4305-8c7a-c37ab4f2c219/ENCFF874GXD.bigWig"],
    "forebrain": ["2020/08/17/1d809437-1c8b-49a7-bf7a-c09b6c1c3b62/ENCFF365KJF.bigWig",
                  "2020/08/17/29e762af-970d-4cc5-98f8-fd1fa5a9da83/ENCFF807OVL.bigWig"],
}
ATAC_PEAKS = {  # pseudoreplicated peaks: each replicate has its own peak calls
    "liver": ["2020/08/18/6a9f3986-829d-4fbe-a1a9-6cdc23654d0c/ENCFF213RCP.bed.gz",
              "2020/08/18/cf43ac8a-5875-46be-a459-4e431fff4b63/ENCFF945URL.bed.gz"],
    "forebrain": ["2020/08/17/1924fbd2-9aa6-46a9-a952-88801ec2a887/ENCFF395QSH.bed.gz",
                  "2020/08/17/c8095eeb-3121-423a-adfb-97c1ac31aba4/ENCFF752ECD.bed.gz"],
}
ATAC_BAM = {  # filtered alignments, for the fragment lengths
    "liver": ["2020/08/18/4324918c-5a7e-40e0-8aa2-a05a644f8b31/ENCFF458BLU.bam",
              "2020/08/18/05beec07-003a-4a23-8c00-fd3fb18f856c/ENCFF850ETL.bam"],
    "forebrain": ["2020/08/17/d1507fa8-ebdb-4b82-8138-034ba3be0d60/ENCFF410SFZ.bam",
                  "2020/08/17/6a3af567-f929-4621-9574-4aaa4763daf5/ENCFF636LET.bam"],
}
K27AC = {  # ENCSR802RET (liver), ENCSR428OEK (forebrain)
    "liver": ["2020/10/12/4a8cf9c1-8b18-4f65-a9d2-ba302437e51e/ENCFF224YQG.bigWig",
              "2020/10/12/c39c7c4f-2f26-4156-bed5-b86e444192fc/ENCFF404BIW.bigWig"],
    "forebrain": ["2020/10/10/669f688e-5c3a-4deb-b7e7-40fb57cae9c6/ENCFF711SVJ.bigWig",
                  "2020/10/10/ce2cee9f-5036-4e50-8c11-601da670b3e2/ENCFF115QZV.bigWig"],
}
K27AC_PEAKS = {
    "liver": ["2020/10/12/01e15d99-d873-4e7e-a0ae-8f5146e60696/ENCFF967OTI.bed.gz",
              "2020/10/12/4be66e36-4ee5-4795-80ef-5cb2e9b401a5/ENCFF551NEV.bed.gz"],
    "forebrain": ["2020/10/10/973c49fb-90c0-4d81-8582-ed344c282676/ENCFF933KCN.bed.gz",
                  "2020/10/10/d35fa556-5413-4bd6-ba90-feeaf29a1679/ENCFF836AFZ.bed.gz"],
}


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


def bigwig_chrom(url: str, out: Path, size: int, regions: pd.DataFrame) -> None:
    """Signal of CHROM as a small bigWig. The background is part of the data: without it a peak of one tissue has 0
    reads in the other, and its fold change is arbitrary. It is kept in full in ``regions`` (the peaks of all
    samples, 500 bp around them) and averaged over 1 kb elsewhere."""
    import pybigtools

    bw = pybigtools.open(local(url))
    n = size // BIN
    v = np.asarray(bw.values(CHROM, 0, n * BIN, bins=n, summary="mean", exact=False, fillna=0), dtype=float)
    v = np.nan_to_num(v)
    near = np.zeros(n, bool)
    for a, b in regions[[1, 2]].itertuples(index=False):
        near[max(0, a // BIN - 5):b // BIN + 6] = True
    m = n // COARSE * COARSE
    mean = v.copy()
    mean[:m] = np.repeat(v[:m].reshape(-1, COARSE).mean(axis=1), COARSE)
    low = np.round(np.where(near, v, np.minimum(mean, FLOOR)) * 5) / 5
    v = np.where(v < FLOOR, low, np.round(v * 2) / 2)  # half-unit steps: smaller files, same picture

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


def fragment_lengths(url: str, max_len: int = 1000) -> pd.Series:
    """Read pairs per fragment length on CHROM, streamed from a sorted BAM (reading stops after CHROM)."""
    import struct
    import zlib

    counts: dict[int, int] = {}
    buf, raw, p, want, seen = b"", bytearray(), 0, None, False
    with urllib.request.urlopen(url, timeout=600) as r:  # noqa: S310
        while chunk := r.read(8 << 20):
            buf += chunk
            q = 0
            while q + 18 <= len(buf):  # BGZF blocks
                size = struct.unpack_from("<H", buf, q + 16)[0] + 1
                if q + size > len(buf):
                    break
                raw += zlib.decompress(buf[q + 18:q + size - 8], -15)
                q += size
            buf = buf[q:]
            if want is None:  # header: chromosome names
                p = 8 + struct.unpack_from("<i", raw, 4)[0]
                refs = []
                n = struct.unpack_from("<i", raw, p)[0]
                p += 4
                for _ in range(n):
                    ln = struct.unpack_from("<i", raw, p)[0]
                    refs.append(raw[p + 4:p + 3 + ln].decode())
                    p += 8 + ln
                want = refs.index(CHROM)
            while p + 4 <= len(raw):
                size = struct.unpack_from("<i", raw, p)[0]
                if p + 4 + size > len(raw):
                    break
                ref, flag, tlen = (struct.unpack_from(f, raw, p + 4 + o)[0] for f, o in (("<i", 0), ("<H", 14), ("<i", 28)))
                mapq = raw[p + 13]
                p += 4 + size
                if ref == want:
                    seen = True
                    # one count per properly paired fragment (first mates)
                    if flag & 0x2 and flag & 0x40 and not flag & 0x904 and mapq >= 10 and 0 < abs(tlen) <= max_len:
                        counts[abs(tlen)] = counts.get(abs(tlen), 0) + 1
                elif seen:
                    return pd.Series(counts).sort_index()
            del raw[:p]
            p = 0
    return pd.Series(counts).sort_index()


def sequences(root: Path, size: int, flank: int = 100, max_width: int = 2000, seed: int = 1) -> None:
    """DNA of all peaks (+ flank) and as many random regions of similar widths (at most ``max_width``), for the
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
    spans = []
    for f in root.glob("*/peaks/*_peaks.narrowPeak"):
        d = pd.read_csv(f, sep="\t", header=None, usecols=[1, 2])
        spans += [(max(0, a - flank), min(size, b + flank)) for a, b in d.itertuples(index=False)]
    regions = []  # overlapping peaks of all samples and both assays become one piece
    for a, b in sorted(set(spans)):
        if regions and a <= regions[-1][1]:
            regions[-1] = (regions[-1][0], max(b, regions[-1][1]))
        else:
            regions.append((a, b))
    rng = np.random.default_rng(seed)
    bg = []
    for a, b in regions:
        w = min(b - a, max_width)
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
    for part in ("rna", "atac", "h3k27ac"):  # the methylation and repeats folders come from the other scripts
        shutil.rmtree(root / part, ignore_errors=True)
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
        every = pd.concat([peaks_chrom(S3 + f) for v in peaks.values() for f in v])
        sheet = []
        for cond, files in bws.items():
            for i, f in enumerate(files, 1):
                s = f"{cond}_rep{i}"
                bigwig_chrom(S3 + f, d / "bigwig" / f"{s}.bigWig", size, every)
                p = peaks_chrom(S3 + peaks[cond][i - 1])
                p.to_csv(d / "peaks" / f"{s}_peaks.narrowPeak", sep="\t", header=False, index=False)
                sheet.append({"sample": s, "group": cond, "replicate": i, "control": ""})
                print(name, s, (d / "bigwig" / f"{s}.bigWig").stat().st_size // 1000, "kB,", len(p), "peaks", flush=True)
        pd.DataFrame(sheet).to_csv(d / "samplesheet.csv", index=False)
    (root / "atac" / "qc").mkdir()
    for cond, files in ATAC_BAM.items():
        for i, f in enumerate(files, 1):
            n = fragment_lengths(S3 + f)
            n.to_csv(root / "atac" / "qc" / f"{cond}_rep{i}.insert_sizes.tsv", sep="\t", header=False)
            print("fragment lengths", cond, i, int(n.sum()), "pairs", flush=True)
    sequences(root, size)
    (root / "README.md").write_text(
        "Mouse example: liver vs forebrain at embryonic day 16.5, ENCODE (mm10), chromosome 11 only.\n\n"
        "- RNA-seq gene quantifications (RSEM expected counts): ENCSR826HIQ (liver), ENCSR080EVZ (forebrain)\n"
        "- ATAC-seq fold-change bigWigs, peaks of each replicate (pseudoreplicated) and fragment lengths (read pairs on "
        "chr11): ENCSR255XTC (liver), ENCSR836PUC (forebrain)\n"
        "- H3K27ac ChIP-seq fold-change bigWigs and peaks of each replicate: ENCSR802RET (liver), ENCSR428OEK "
        "(forebrain)\n\n"
        f"bigWigs averaged to {BIN} bp (background away from peaks: {BIN * COARSE} bp). Peak counts are computed "
        "from the signal. Gene symbols: GENCODE vM21.\nENCODE data are free to use (cite the ENCODE Consortium). Built by "
        "packaging/examples/make_mouse_examples.py.\n")


if __name__ == "__main__":
    main()
