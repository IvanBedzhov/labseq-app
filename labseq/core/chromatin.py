"""Chromatin data (ChIP-seq, CUT&RUN, ATAC-seq): peaks, bigWig signal, consensus peak counts and gene models.

Readers for processed outputs only (no alignment):

* peaks: MACS2/3 ``narrowPeak`` / ``broadPeak``, SEACR ``.bed``, any BED (3+ columns)
* signal: ``bigWig`` files (one per sample, e.g. nf-core ``bigwig/`` folder)
* counts: a consensus-peak count table (featureCounts output as written by nf-core/atacseq and
  nf-core/chipseq, or any table with peak IDs/coordinates and one column per sample). Without a count
  table, counts are estimated from the bigWigs over consensus peaks.
* nf-core/chipseq, nf-core/atacseq and nf-core/cutandrun result folders: :func:`scan_folder` finds all of
  the above, plus FRiP and fragment-size reports.
* gene models from a GTF (for annotation, TSS plots, GREAT and the genome browser)
"""

from __future__ import annotations

import gzip
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labseq.core.io import InputError, _maybe_gunzip, _read_bytes

ASSAYS = {"chip": "ChIP-seq", "cutrun": "CUT&RUN / CUT&Tag", "atac": "ATAC-seq"}
ASSAY_SHORT = {"rna": "RNA-seq", "chip": "ChIP-seq", "cutrun": "CUT&RUN", "atac": "ATAC-seq", "meth": "Methylation", "scrna": "scRNA-seq"}
PEAK_COLS = ["chrom", "start", "end", "name", "score", "strand", "signal", "pvalue", "qvalue", "summit"]
BIGWIG_EXT = (".bigwig", ".bw")
PEAK_EXT = (".narrowpeak", ".broadpeak", ".bed", ".narrowpeak.gz", ".broadpeak.gz", ".bed.gz")
# suffixes nf-core and peak callers add to sample names (_R1 stays: nf-core/cutandrun numbers replicates GROUP_R1)
_SUFFIXES = re.compile(
    r"(\.bam|\.mLb\.clN|\.mRp\.clN|\.mLb|\.clN|_peaks|\.peaks|\.seacr|[._]macs[23]?|\.stringent|\.relaxed|\.target|\.spikein|\.sorted|"
    r"\.bigWig|\.bigwig|\.bw|\.narrowPeak|\.broadPeak|\.bed|\.gz|\.markdup|\.filtered|\.dedup|\.FRiP_mqc|"
    r"\.CollectMultipleMetrics|\.insert_size_metrics|\.insert_sizes|_mqc|\.tsv|\.txt)+$", re.I)


def sample_from_file(name: str) -> str:
    base = Path(str(name)).name
    for _ in range(4):
        new = _SUFFIXES.sub("", base)
        if new == base:
            break
        base = new
    return base


# --------------------------------------------------------------------------- data


@dataclass
class Genes:
    """Gene models from a GTF: one row per gene (TSS = start on + strand, end on - strand) plus exons."""

    genes: pd.DataFrame  # index gene_id: gene_name, chrom, start, end, strand, biotype, tss
    exons: pd.DataFrame  # gene_id, transcript_id, chrom, start, end, strand
    source: str = ""

    def tss(self, protein_coding_only: bool = False) -> pd.DataFrame:
        g = self.genes
        if protein_coding_only and (g["biotype"] == "protein_coding").any():
            g = g[g["biotype"] == "protein_coding"]
        return g


@dataclass
class ChromData:
    """Everything loaded for one chromatin assay."""

    assay: str  # chip / cutrun / atac
    samples: pd.DataFrame  # index = sample; columns group, replicate, control, ...
    peaks: dict[str, pd.DataFrame] = field(default_factory=dict)  # sample -> PEAK_COLS table
    peak_format: dict[str, str] = field(default_factory=dict)  # sample -> narrowPeak / broadPeak / bed
    bigwigs: dict[str, str] = field(default_factory=dict)  # sample (incl. controls) -> path
    counts: pd.DataFrame | None = None  # consensus peaks x samples (integers)
    consensus: pd.DataFrame | None = None  # index peak_id: chrom, start, end, n_samples, groups
    counts_source: str = ""
    frip: pd.Series | None = None  # sample -> fraction of fragments in peaks (from the pipeline)
    insert_sizes: dict[str, pd.Series] = field(default_factory=dict)  # sample -> counts by fragment length
    genes: Genes | None = None
    genome_fasta: str = ""  # FASTA with the genome (or the peak regions) for motif analysis
    genome_name: str = ""
    source: str = ""
    log: list[str] = field(default_factory=list)
    label: str = ""  # the user's name for this dataset (e.g. "H3K27ac KO vs WT")
    genome_build: str = ""  # built-in reference used (hg38 / mm10 / mm39 / sacCer3), "" = from the user's files
    spikein: pd.Series | None = None  # sample -> spike-in reads (CUT&RUN; E. coli / yeast / Drosophila)
    use_spikein: bool = False  # scale counts and signal by the spike-in instead of library size
    extra_tracks: list[dict] = field(default_factory=list)  # browser tracks added from files or URLs
    library: pd.Series | None = None  # sample -> aligned reads of the target genome (for spike-in scaling)
    peak_variants: dict[str, dict[str, str]] = field(default_factory=dict)  # sample -> {stringent/relaxed: file}
    peak_variant: str = ""  # which peak set is loaded (PEAK_KINDS)
    fragment: int = 200  # fragment length for counts estimated from bigWigs
    bams: dict[str, str] = field(default_factory=dict)  # sample -> indexed BAM (optional: TF footprints, sashimi)

    def __setstate__(self, state):  # projects saved by older versions lack the newer fields
        import dataclasses

        for f in dataclasses.fields(self):
            if f.name not in state:
                state[f.name] = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        self.__dict__.update(state)

    @property
    def name(self) -> str:
        return ASSAYS.get(self.assay, self.assay)

    @property
    def sample_names(self) -> list[str]:
        return list(self.samples.index)

    def groups(self, col: str = "group") -> pd.Series:
        if col in self.samples.columns:
            return self.samples[col].astype(str)
        return pd.Series(self.samples.index, index=self.samples.index)

    def factor_columns(self) -> list[str]:
        out = []
        for c in self.samples.columns:
            v = self.samples[c].astype(str)
            v = v[(v != "") & (v != "nan")]
            if v.nunique() >= 2 and c not in ("control", "fastq_1", "fastq_2"):
                out.append(c)
        return out

    def peak_labels(self) -> pd.Series:
        """Readable peak names: nearest gene when annotated, else chr:start-end."""
        c = self.consensus
        if c is None:
            return pd.Series(dtype=str)
        loc = c["chrom"].astype(str) + ":" + c["start"].astype(str) + "-" + c["end"].astype(str)
        if "nearest_gene" in c.columns:
            g = c["nearest_gene"].fillna("").astype(str)
            return pd.Series(np.where(g != "", g + " (" + c.index.astype(str) + ")", loc), index=c.index)
        return loc


# --------------------------------------------------------------------------- readers


def _text(src) -> str:
    data, _ = _read_bytes(src)
    return _maybe_gunzip(data).decode("utf-8", errors="replace")


def read_peaks(src, name: str | None = None) -> tuple[pd.DataFrame, str]:
    """A peak file as a table with :data:`PEAK_COLS`. Returns (table, format)."""
    _, fname = _read_bytes(src) if not isinstance(src, (str, Path)) else (b"", str(src))
    fname = name or fname or ""
    rows = [ln for ln in _text(src).splitlines() if ln and not ln.startswith(("#", "track", "browser"))]
    if not rows:
        return pd.DataFrame(columns=PEAK_COLS), "bed"
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", header=None, low_memory=False)
    if df.shape[1] < 3 or not pd.api.types.is_numeric_dtype(df[1]):
        raise InputError(f"{Path(fname).name}: not a peak/BED file (needs chrom, start, end in the first columns).")
    low = fname.lower()
    fmt = "narrowPeak" if "narrowpeak" in low else "broadPeak" if "broadpeak" in low else "bed"
    out = pd.DataFrame({"chrom": df[0].astype(str), "start": df[1].astype(int), "end": df[2].astype(int)})
    out["name"] = df[3].astype(str) if df.shape[1] > 3 else [f"peak_{i + 1}" for i in range(len(df))]
    if fmt in ("narrowPeak", "broadPeak") and df.shape[1] >= 9:
        out["score"] = pd.to_numeric(df[4], errors="coerce")
        out["strand"] = df[5].astype(str)
        out["signal"] = pd.to_numeric(df[6], errors="coerce")
        out["pvalue"] = pd.to_numeric(df[7], errors="coerce")
        out["qvalue"] = pd.to_numeric(df[8], errors="coerce")
        out["summit"] = (pd.to_numeric(df[9], errors="coerce") if fmt == "narrowPeak" and df.shape[1] > 9
                         else np.nan)
    else:  # SEACR: chr start end total_signal max_signal region; plain BED: score in column 5
        sig = df[3] if "seacr" in low and df.shape[1] > 3 else (df[4] if df.shape[1] > 4 else np.nan)
        out["score"] = pd.to_numeric(sig, errors="coerce") if not np.isscalar(sig) else np.nan
        out["strand"] = "."
        out["signal"] = out["score"]
        out["pvalue"] = np.nan
        out["qvalue"] = np.nan
        out["summit"] = np.nan
        if "seacr" in low:
            fmt = "SEACR"
    out.loc[out["summit"].isna() | (out["summit"] < 0), "summit"] = np.nan
    return out[PEAK_COLS], fmt


def read_count_summary(path: str, samples: list[str]) -> pd.Series | None:
    """Mapped fragments per sample from featureCounts' ``.summary`` file (all rows but the unmapped)."""
    if not Path(path).is_file():
        return None
    try:
        t = pd.read_csv(path, sep="\t", index_col=0)
        lib = t.drop(index=[i for i in t.index if "unmapped" in str(i).lower()]).sum()
    except Exception:  # noqa: BLE001 - optional file
        return None
    lib.index = [sample_from_file(c) for c in lib.index]
    lib = lib[~lib.index.duplicated()].reindex(samples).astype(float)
    return lib if (lib > 0).all() else None


def read_count_table(src, name: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A consensus-peak count table: (counts peaks x samples, coordinates chrom/start/end by peak ID).

    featureCounts (``Geneid Chr Start End Strand Length`` + samples, as nf-core writes it), or a table whose
    first columns are a peak ID and/or chrom, start, end followed by one integer column per sample.
    """
    text = _text(src)
    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    sep = "\t" if "\t" in (lines[0] if lines else "") else ","
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, low_memory=False)
    low = {c.lower(): c for c in df.columns}
    if "geneid" in low and "chr" in low:  # featureCounts
        coords = pd.DataFrame({"chrom": df[low["chr"]].astype(str).str.split(";").str[0],
                               "start": df[low["start"]].astype(str).str.split(";").str[0].astype(int) - 1,
                               "end": df[low["end"]].astype(str).str.split(";").str[-1].astype(int)})
        coords.index = df[low["geneid"]].astype(str)
        sample_cols = [c for c in df.columns if c.lower() not in ("geneid", "chr", "start", "end", "strand",
                                                                   "length")]
    else:
        idc = next((low[k] for k in ("peak_id", "peak", "interval_id", "id", "name", "geneid", "region") if k in low),
                   None)
        if idc is None and not pd.api.types.is_numeric_dtype(df[df.columns[0]]):
            idc = df.columns[0]
        cc = next((low[k] for k in ("chrom", "chr", "seqnames", "#chrom") if k in low), None)
        sc = next((low[k] for k in ("start", "chromstart") if k in low), None)
        ec = next((low[k] for k in ("end", "chromend") if k in low), None)
        if cc is None and idc is not None:
            parsed = df[idc].astype(str).str.extract(r"^(.+?)[:_](\d+)[-_](\d+)$")
            if parsed.notna().all().all():
                df["_c"], df["_s"], df["_e"] = parsed[0], parsed[1].astype(int), parsed[2].astype(int)
                cc, sc, ec = "_c", "_s", "_e"
        if cc is None or sc is None or ec is None:
            raise InputError("The count table needs peak coordinates: chrom, start, end columns or IDs like "
                             "chr1:100-600 (featureCounts output from nf-core works as is).")
        ids = df[idc].astype(str) if idc else (df[cc].astype(str) + ":" + df[sc].astype(str) + "-"
                                                + df[ec].astype(str))
        coords = pd.DataFrame({"chrom": df[cc].astype(str), "start": df[sc].astype(int), "end": df[ec].astype(int)})
        coords.index = ids
        used = {idc, cc, sc, ec, "_c", "_s", "_e"}
        sample_cols = [c for c in df.columns if c not in used and pd.api.types.is_numeric_dtype(df[c])
                       and c.lower() not in ("strand", "length", "score")]
    if not sample_cols:
        raise InputError("No sample columns with counts found in the count table.")
    counts = df[sample_cols].copy()
    counts.index = coords.index
    counts.columns = [sample_from_file(c) for c in counts.columns]
    counts = counts.fillna(0).round().astype(int)
    coords.index.name = counts.index.name = "peak_id"
    return counts, coords


def read_gtf(src, name: str | None = None) -> Genes:
    """Genes and exons from a GTF (or GFF3)."""
    text = _text(src)
    genes, exons = [], []
    tx_extent: dict[str, list] = {}
    attr_re = re.compile(r'(\w+)[ =]"?([^";]*)"?')
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) < 9:
            continue
        feat = p[2]
        if feat not in ("gene", "exon", "transcript", "mRNA"):
            continue
        a = dict(attr_re.findall(p[8]))
        gid = a.get("gene_id") or a.get("ID", "").replace("gene:", "") or a.get("Parent", "")
        if not gid:
            continue
        chrom, s, e, strand = p[0], int(p[3]) - 1, int(p[4]), p[6]
        gname = a.get("gene_name") or a.get("Name") or a.get("gene") or gid
        bt = a.get("gene_biotype") or a.get("gene_type") or a.get("biotype") or ""
        if feat == "gene":
            genes.append((gid, gname, chrom, s, e, strand, bt))
        elif feat == "exon":
            exons.append((gid, a.get("transcript_id", ""), chrom, s, e, strand))
            ext = tx_extent.setdefault(gid, [gname, chrom, s, e, strand, bt])
            ext[2], ext[3] = min(ext[2], s), max(ext[3], e)
    if not genes and tx_extent:  # GTFs without gene lines (e.g. UCSC)
        genes = [(g, *v) for g, v in tx_extent.items()]
    if not genes:
        raise InputError("No genes found in the GTF/GFF file.")
    g = pd.DataFrame(genes, columns=["gene_id", "gene_name", "chrom", "start", "end", "strand", "biotype"])
    g = g.drop_duplicates("gene_id").set_index("gene_id")
    g["tss"] = np.where(g["strand"] == "-", g["end"] - 1, g["start"])
    ex = pd.DataFrame(exons, columns=["gene_id", "transcript_id", "chrom", "start", "end", "strand"])
    return Genes(g, ex, source=Path(str(name or "")).name)


def read_samplesheet(src, name: str | None = None) -> pd.DataFrame:
    """nf-core samplesheet (sample/group, replicate, control...) or any table with a sample column."""
    text = _text(src)
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str).fillna("")
    low = {c.lower(): c for c in df.columns}
    if "sample" not in low and "group" in low and "replicate" in low:  # nf-core chipseq/atacseq/cutandrun v2
        df["sample"] = df[low["group"]] + "_REP" + df[low["replicate"]]
        low["sample"] = "sample"
    scol = low.get("sample") or low.get("id") or df.columns[0]
    if "group" not in low:
        for k in ("condition", "antibody"):
            if k in low:
                df["group"] = df[low[k]]
                break
    df = df.drop(columns=[c for c in df.columns if c.lower() in ("fastq_1", "fastq_2")])
    df = df.drop_duplicates(scol).set_index(scol)
    df.index = df.index.astype(str)
    df.index.name = "sample"
    return df


def guess_samples(names: Iterable[str]) -> pd.DataFrame:
    """A sample sheet from names like KO_rep1 / WT_R2 / T0_REP1: group = name without the replicate."""
    rows = []
    for n in names:
        m = re.match(r"^(.*?)[_.-]?(?:rep|r|replicate)?[_.-]?(\d+)$", n, re.I)
        grp, rep = (m.group(1), m.group(2)) if m and m.group(1) else (n, "1")
        rows.append((n, grp.rstrip("_.-") or n, rep))
    return pd.DataFrame(rows, columns=["sample", "group", "replicate"]).set_index("sample")


def read_insert_sizes(src) -> pd.Series:
    """Fragment-length histogram: Picard insert_size_metrics or a two-column table (size, count)."""
    text = _text(src)
    if "## HISTOGRAM" in text:
        text = text.split("## HISTOGRAM", 1)[1].split("\n", 1)[1]
    rows = []
    for ln in text.splitlines():
        p = re.split(r"[\t,]", ln.strip())
        if len(p) >= 2 and p[0].isdigit():
            try:
                rows.append((int(p[0]), float(p[1])))
            except ValueError:
                continue
    s = pd.Series(dict(rows), dtype=float).sort_index()
    return s


def read_frip(src) -> dict[str, float]:
    """nf-core ``*.FRiP_mqc.tsv`` (sample<TAB>FRiP) -> {sample: fraction}."""
    out = {}
    for ln in _text(src).splitlines():
        p = ln.strip().split("\t")
        if len(p) >= 2:
            try:
                out[sample_from_file(p[0])] = float(p[1])
            except ValueError:
                continue
    return out


# --------------------------------------------------------------------------- folder scan


@dataclass
class FolderScan:
    root: str
    pipeline: str = ""  # nf-core/chipseq, nf-core/atacseq, nf-core/cutandrun or ""
    assay: str = ""
    peaks: dict[str, str] = field(default_factory=dict)
    bigwigs: dict[str, str] = field(default_factory=dict)
    counts: str = ""
    samplesheet: str = ""
    frip: list[str] = field(default_factory=list)
    insert_sizes: dict[str, str] = field(default_factory=dict)
    gtf: str = ""
    fasta: str = ""
    spikein: dict[str, str] = field(default_factory=dict)  # sample -> bowtie2 log of the spike-in alignment
    target_logs: dict[str, str] = field(default_factory=dict)  # sample -> bowtie2 log of the target alignment
    variants: dict[str, dict[str, str]] = field(default_factory=dict)  # sample -> {kind (PEAK_KINDS): peaks}
    peak_kind: str = ""  # the kind that is loaded
    bams: dict[str, str] = field(default_factory=dict)  # sample -> indexed BAM

    def summary(self) -> list[str]:
        out = []
        if self.pipeline:
            out.append(f"Looks like **{self.pipeline}** output.")
        out.append(f"{len(self.peaks)} peak files, {len(self.bigwigs)} bigWig files"
                   + (", a consensus count table" if self.counts else ", no consensus count table")
                   + (", a sample sheet" if self.samplesheet else "")
                   + (", gene models (GTF)" if self.gtf else "") + (", a genome FASTA" if self.fasta else ""))
        if self.bams:
            out.append(f"Indexed BAM files for {len(self.bams)} samples (used for TF footprints).")
        if self.spikein:
            out.append(f"Spike-in alignment reports for {len(self.spikein)} samples (for spike-in scaling).")
        if any(len(v) > 1 for v in self.variants.values()):
            kinds = [KIND_NAMES[k] for k in PEAK_KINDS if any(k in v for v in self.variants.values())]
            out.append(f"Several peak sets per sample ({', '.join(kinds)}): {KIND_NAMES[self.peak_kind]} peaks are "
                       "loaded, switch on the Import page.")
        return out


# peak sets of one sample, the one to load first
PEAK_KINDS = ("stringent", "MACS", "MACS broad", "relaxed", "other")
KIND_NAMES = {"stringent": "SEACR stringent", "relaxed": "SEACR relaxed", "MACS": "MACS", "MACS broad": "MACS broad",
              "other": "Other"}

_SKIP_DIRS = ("work", ".nextflow", "pipeline_info", "multiqc_data", "fastqc", "trimgalore", "igv", "deeptools")


def scan_folder(folder: str | Path, max_files: int = 20000) -> FolderScan:
    """Find peaks, bigWigs, consensus counts and reports in an nf-core (or any) results folder."""
    root = Path(str(folder)).expanduser()
    if not root.is_dir():
        raise InputError(f"Folder not found: {root}")
    scan = FolderScan(str(root))
    files = []
    for i, p in enumerate(sorted(root.rglob("*"))):  # the same order on every computer
        if i > max_files:
            break
        if any(part in _SKIP_DIRS for part in p.relative_to(root).parts[:-1]):
            continue
        if p.is_file():
            files.append(p)
    rel = [str(p.relative_to(root)).replace("\\", "/") for p in files]
    joined = "\n".join(rel).lower()
    if "03_peak_calling" in joined or "seacr" in joined:
        scan.pipeline, scan.assay = "nf-core/cutandrun", "cutrun"
    elif "mlb.cln" in joined or "merged_library" in joined or "mergedlibrary" in joined:
        if "merged_replicate" in joined or "mergedreplicate" in joined or "ataqv" in joined:
            scan.pipeline, scan.assay = "nf-core/atacseq", "atac"
        elif "phantompeakqualtools" in joined or "spp" in joined or "antibody" in joined:
            scan.pipeline, scan.assay = "nf-core/chipseq", "chip"
        else:
            scan.pipeline, scan.assay = "nf-core (ChIP-seq or ATAC-seq)", ""
    for p, r in zip(files, rel, strict=True):
        low = r.lower()
        n = p.name.lower()
        # replicate-merged and control files are skipped for per-sample peaks
        if "merged_replicate" in low or "mergedreplicate" in low:
            continue
        if n.endswith(BIGWIG_EXT):
            scan.bigwigs.setdefault(sample_from_file(p.name), str(p))
        elif n.endswith(".bam") and (p.with_name(p.name + ".bai").exists() or p.with_suffix(".bai").exists()):
            s = sample_from_file(p.name)
            if s not in scan.bams or ".clN" in p.name:  # nf-core: prefer the filtered library BAM
                scan.bams[s] = str(p)
        elif n.endswith((".narrowpeak", ".broadpeak", ".narrowpeak.gz", ".broadpeak.gz")) or (
                n.endswith((".bed", ".bed.gz")) and ("seacr" in n or "peak" in n) and "consensus" not in n
                and "/consensus" not in low):
            if "consensus" in n:
                continue
            s = sample_from_file(p.name)
            kind = ("relaxed" if "relaxed" in n else "stringent") if "seacr" in n or "stringent" in n or "relaxed" in n \
                else "MACS broad" if "broadpeak" in n else "MACS" if "narrowpeak" in n or "macs" in low else "other"
            scan.variants.setdefault(s, {}).setdefault(kind, str(p))
        elif "consensus" in low and "featurecounts" in n and n.endswith(".txt") and not n.endswith("summary"):
            scan.counts = scan.counts or str(p)
        elif n.endswith(".bowtie2.log") or (n.endswith(".log") and "bowtie2" in low):
            (scan.spikein if "spikein" in low or "spike_in" in low else scan.target_logs)[
                sample_from_file(p.name.replace(".bowtie2", "").replace(".log", ""))] = str(p)
        elif n.endswith("frip_mqc.tsv"):
            scan.frip.append(str(p))
        elif "insert_size" in n and (n.endswith("metrics") or n.endswith(".tsv") or n.endswith(".txt")):
            scan.insert_sizes[sample_from_file(p.name)] = str(p)
        elif n.endswith((".gtf", ".gtf.gz", ".gff3", ".gff3.gz")):
            scan.gtf = scan.gtf or str(p)
        elif n.endswith((".fa", ".fasta", ".fa.gz", ".fasta.gz", ".fna")) and "multiqc" not in low:
            scan.fasta = scan.fasta or str(p)
        elif n in ("samplesheet.csv", "samplesheet.valid.csv", "design.csv") or (
                n.endswith(".csv") and "samplesheet" in n):
            scan.samplesheet = scan.samplesheet or str(p)
    if scan.variants:  # one kind of peaks for all samples: the first that most samples have
        have = {k: sum(k in v for v in scan.variants.values()) for k in PEAK_KINDS}
        order = sorted(PEAK_KINDS, key=lambda k: (-have[k], PEAK_KINDS.index(k)))
        scan.peaks = {s: next(v[k] for k in order if k in v) for s, v in scan.variants.items()}
        scan.peak_kind = order[0]
    if not scan.peaks and not scan.bigwigs and not scan.counts:
        raise InputError("No peak files, bigWig files or consensus count table found in this folder.")
    return scan


def load_scan(scan: FolderScan, assay: str, samples: pd.DataFrame | None = None) -> ChromData:
    """Read everything a :class:`FolderScan` found."""
    peaks, fmts = {}, {}
    for s, f in scan.peaks.items():
        peaks[s], fmts[s] = read_peaks(f)
    counts = coords = None
    if scan.counts:
        counts, coords = read_count_table(scan.counts)
    if samples is None and scan.samplesheet:
        try:
            samples = read_samplesheet(scan.samplesheet)
        except Exception:  # noqa: BLE001 - fall back to guessed groups
            samples = None
    names = list(counts.columns) if counts is not None else list(peaks) or list(scan.bigwigs)
    if samples is None or not set(names) & set(samples.index):
        samples = _match_sheet(samples, names)
    else:
        samples = samples.loc[[n for n in samples.index if n in set(names)]]
    frip: dict[str, float] = {}
    for f in scan.frip:
        frip.update(read_frip(f))
    ins = {}
    for s, f in scan.insert_sizes.items():
        try:
            ins[s] = read_insert_sizes(f)
        except Exception:  # noqa: BLE001
            pass
    cd = ChromData(assay=assay, samples=samples, peaks=peaks, peak_format=fmts, bigwigs=dict(scan.bigwigs),
                   frip=pd.Series(frip, dtype=float) if frip else None, insert_sizes=ins, source=scan.root,
                   genome_fasta=scan.fasta, bams=dict(scan.bams))
    if counts is not None:
        keep = [c for c in counts.columns if c in samples.index]
        cd.counts = counts[keep]
        cd.consensus = coords
        cd.counts_source = Path(scan.counts).name
        cd.library = read_count_summary(scan.counts + ".summary", keep)
    cd.peak_variants = {k: v for k, v in scan.variants.items() if k in peaks}
    cd.peak_variant = scan.peak_kind if cd.peak_variants else ""
    if not any(len(v) > 1 for v in cd.peak_variants.values()):
        cd.peak_variants, cd.peak_variant = {}, ""
    extra = [b for b in cd.bigwigs if b not in samples.index]
    if extra:
        cd.log.append(f"bigWig files that belong to no sample (controls such as IgG?): {', '.join(extra)}. They are "
                      "shown as tracks and left out of the tests.")
    if scan.spikein:
        sp = {s: bowtie2_aligned(f) for s, f in scan.spikein.items()}
        sp = {s: v for s, v in sp.items() if v and s in samples.index}
        if sp:
            cd.spikein = pd.Series(sp, dtype=float)
    if scan.target_logs:
        lib = {s: bowtie2_aligned(f) for s, f in scan.target_logs.items()}
        lib = {s: v for s, v in lib.items() if v and s in samples.index}
        if lib and (cd.library is None or len(lib) >= len(cd.library)):
            cd.library = pd.Series(lib, dtype=float)
    if scan.gtf:
        try:
            cd.genes = read_gtf(scan.gtf, scan.gtf)
        except InputError as e:
            cd.log.append(str(e))
    return cd


def bowtie2_aligned(path) -> float:
    """Aligned reads (pairs) from a bowtie2 log: concordant exactly once + more than once (or unpaired)."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return float("nan")
    n = 0
    for pat in (r"(\d+) \([\d.]+%\) aligned concordantly exactly 1 time",
                r"(\d+) \([\d.]+%\) aligned concordantly >1 times"):
        m = re.search(pat, text)
        if m:
            n += int(m.group(1))
    if n == 0:
        for pat in (r"(\d+) \([\d.]+%\) aligned exactly 1 time", r"(\d+) \([\d.]+%\) aligned >1 times"):
            m = re.search(pat, text)
            if m:
                n += int(m.group(1))
    return float(n) if n else float("nan")


def spikein_size_factors(cd: ChromData) -> pd.Series | None:
    """DESeq2 size factors from spike-in reads (proportional to the spike-in reads of each sample)."""
    if cd.spikein is None or cd.counts is None:
        return None
    sp = cd.spikein.reindex(cd.counts.columns)
    if sp.isna().any() or (sp <= 0).any():
        return None
    return sp / np.exp(np.log(sp).mean())


def library_size_factors(cd: ChromData) -> pd.Series | None:
    """Size factors from the mapped reads of each sample; None unless every sample's number is known."""
    if cd.library is None or cd.counts is None:
        return None
    lib = cd.library.reindex(cd.counts.columns).astype(float)
    if lib.isna().any() or (lib <= 0).any():
        return None
    return lib / np.exp(np.log(lib).mean())


def norm_choices(cd: ChromData) -> list[str]:
    """Normalisations possible for the peak counts of this dataset, the recommended one first."""
    out = ["peaks"] + (["library"] if library_size_factors(cd) is not None else [])
    if spikein_size_factors(cd) is not None:
        out = ["spikein", *out] if cd.use_spikein else [*out, "spikein"]
    return out


def norm_of(cd: ChromData, norm: str = "") -> str:
    """The normalisation a comparison used: results of older versions ("") followed the dataset's switch."""
    return norm or ("spikein" if cd.use_spikein and spikein_size_factors(cd) is not None else "peaks")


def size_factors(cd: ChromData, norm: str = "") -> pd.Series | None:
    """External size factors for a differential test of peaks (None = DESeq2's own, from the reads in peaks)."""
    norm = norm_of(cd, norm)
    return {"library": library_size_factors, "spikein": spikein_size_factors}.get(norm, lambda _: None)(cd)


def global_shift(cd: ChromData, a: list[str], b: list[str]) -> float | None:
    """log2 difference between two groups of samples (b over a) in the reads of a typical peak per mapped read:
    what normalising by reads in peaks removes. None when library sizes are unknown, or when the replicates of a
    group differ about as much as the groups."""
    lib = library_size_factors(cd)
    a, b = [s for s in a if s in cd.counts], [s for s in b if s in cd.counts]
    if lib is None or not a or not b:
        return None
    c = cd.counts[a + b]
    c = c[(c > 0).all(axis=1)]
    if len(c) < 50:
        return None
    lg = np.log2(c)
    mor = lg.sub(lg.mean(axis=1), axis=0).median()  # median of ratios, as DESeq2
    r = mor - np.log2(lib[a + b])
    d = float(r[b].mean() - r[a].mean())
    spread = max((float(r[g].max() - r[g].min()) for g in (a, b) if len(g) > 1), default=0.0)
    return d if abs(d) > spread else None


def signal_scale(cd: ChromData) -> dict[str, float]:
    """Factor per sample that turns library-normalised (CPM) bigWig signal into spike-in-normalised signal:
    (library / spike-in), relative to the mean. Library sizes come from the alignment reports, or else the
    reads counted in peaks."""
    if cd.spikein is None:
        return {}
    lib = cd.library if cd.library is not None else (cd.counts.sum() if cd.counts is not None else None)
    if lib is None:
        return {}
    r = (lib.reindex(cd.spikein.index) / cd.spikein).dropna()
    r = r[np.isfinite(r) & (r > 0)]
    if not len(r):
        return {}
    return (r / r.mean()).to_dict()


def use_peak_variant(cd: ChromData, variant: str) -> None:
    """Switch every sample to another of its peak sets (SEACR stringent / relaxed, MACS) and rebuild the consensus
    peaks. A sample without that set keeps the peaks it has."""
    peaks, fmts = {}, {}
    for s, v in cd.peak_variants.items():
        if variant in v:
            peaks[s], fmts[s] = read_peaks(v[variant])
    cd.peaks.update(peaks)
    cd.peak_format.update(fmts)
    cd.peak_variant = variant
    prepare(cd, rebuild=True)
    cd.log.append(f"{KIND_NAMES.get(variant, variant)} peaks loaded; consensus peaks rebuilt.")


def _match_sheet(sheet: pd.DataFrame | None, names: list[str]) -> pd.DataFrame:
    """nf-core names samples GROUP_REP1; sheets may use other spellings. Fall back to guessed groups."""
    if sheet is not None:
        def key(s):  # KO_REP1, KO-rep1 and KO_R1 are the same sample
            return re.sub(r"rep(licate)?(?=\d+$)", "r", re.sub(r"[^a-z0-9]", "", s.lower()))

        norm = {key(s): s for s in sheet.index}
        hit = {n: norm.get(key(n)) for n in names}
        if all(hit.values()):
            out = sheet.loc[[hit[n] for n in names]].copy()
            out.index = names
            out.index.name = "sample"
            return out
    return guess_samples(names)


EXAMPLE_SOURCE = {
    "atac": "Example: mouse E16.5 liver vs forebrain ATAC-seq, chromosome 11 (ENCODE ENCSR255XTC, ENCSR836PUC)",
    "chip": "Example: mouse E16.5 liver vs forebrain H3K27ac ChIP-seq, chromosome 11 (ENCODE ENCSR802RET, "
            "ENCSR428OEK)",
    "cutrun": "Example: mouse E16.5 liver vs forebrain H3K27ac, chromosome 11 (ENCODE ChIP-seq used as a "
              "stand-in: there is no public mouse CUT&RUN in ENCODE)",
}


def example_chromatin(assay: str) -> ChromData:
    """The bundled mouse example for an assay (ENCODE E16.5 liver vs forebrain, mm10 chromosome 11; built by
    packaging/examples/make_mouse_examples.py). Counts are estimated from the fold-change bigWigs."""
    from labseq import examples

    try:
        root = examples.ensure("example_integration")
    except FileNotFoundError as e:
        raise InputError(str(e)) from None
    d = root / ("atac" if assay == "atac" else "h3k27ac")
    if assay not in EXAMPLE_SOURCE or not d.is_dir():
        raise InputError(f"No example data for {ASSAYS.get(assay, assay)} in this build.")
    cd = load_scan(scan_folder(d), assay, read_samplesheet(d / "samplesheet.csv"))
    if (root / "sequences.fa.gz").exists():
        cd.genome_fasta = str(root / "sequences.fa.gz")
    cd.genome_name = "Mouse mm10, chromosome 11"
    cd.source = EXAMPLE_SOURCE[assay]
    use_builtin_genome(cd, "mm10")
    # ENCODE gives fold-change signal, not reads: peak counts are estimated from it, scaled to read-like numbers
    return prepare(cd, fragment=20)


def gzip_bytes(b: bytes) -> bytes:
    return gzip.compress(b)


def data_chroms(cd: ChromData) -> dict[str, int]:
    """Chromosome name -> size as the data name them (bigWig headers, else peaks / gene models)."""
    from labseq.analysis import signal as SG

    sizes: dict[str, int] = {}
    for p in cd.bigwigs.values():
        try:
            for c, n in SG.chroms(p).items():
                sizes[c] = max(sizes.get(c, 0), int(n))
        except Exception:  # noqa: BLE001 - unreadable file: skip
            continue
    if not sizes:
        for df in [cd.consensus, *cd.peaks.values()]:
            if df is not None and len(df):
                for c, n in df.groupby(df["chrom"].astype(str))["end"].max().items():
                    sizes[c] = max(sizes.get(c, 0), int(n))
    return sizes


def use_builtin_genome(cd: ChromData, gid: str, genes: bool = True) -> None:
    """Use a built-in reference (gene models, chromosome sizes, bands): chromosome names follow the data."""
    from labseq.core import genomes as GN

    cd.genome_build = gid
    if not gid:
        return
    if genes and (cd.genes is None or cd.genes.source.startswith("built-in")):
        g = GN.genes(gid)
        names = list(data_chroms(cd)) or list(GN.sizes(gid))
        to_data = {v: k for k, v in GN.rename_to(list(g.genes["chrom"].unique()), names).items()}
        gg, ex = g.genes.copy(), g.exons.copy()
        gg["chrom"] = gg["chrom"].map(lambda c: to_data.get(c, c))
        ex["chrom"] = ex["chrom"].map(lambda c: to_data.get(c, c))
        cd.genes = Genes(gg, ex, source=g.source)
        cd.log.append(f"Gene models: {g.source}.")


def drop_broken_bigwigs(cd: ChromData) -> None:
    """Leave out bigWig files that can't be opened (empty or cut off while copying) and say which."""
    from labseq.analysis.signal import chroms

    bad = []
    for s, p in list(cd.bigwigs.items()):
        if not Path(p).exists():  # moved or an unplugged drive: the pages say so, and it may come back
            continue
        try:
            chroms(p)
        except Exception:  # noqa: BLE001 - whatever the reader raises: the file is not usable
            bad.append(Path(p).name)
            del cd.bigwigs[s]
    if bad:
        cd.log.append(f"Could not read these bigWig files, so they are left out: {', '.join(bad)}. They may be empty "
                      "or not fully copied: copy them again from the server.")


def prepare(cd: ChromData, min_samples: int = 1, rebuild: bool = False, fragment: int | None = None,
            min_in_group: int = 2) -> ChromData:
    """Make sure there are consensus peaks (merged from the samples' peaks when no count table was given),
    counts on them (estimated from bigWigs when needed) and an annotation (nearest gene) when genes are known."""
    from labseq.analysis import peaks as PK
    from labseq.analysis import signal as SG

    cd.fragment = fragment = fragment or cd.fragment
    drop_broken_bigwigs(cd)
    if (cd.consensus is None or rebuild) and cd.peaks:
        cd.consensus = PK.consensus_peaks(cd.peaks, cd.samples, min_samples=min_samples, min_in_group=min_in_group)
        rule = f"at least {min_in_group} replicates of one group" if min_in_group > 1 else (
            f"at least {min_samples} samples" if min_samples > 1 else "any sample")
        cd.log.append(f"{len(cd.consensus):,} consensus peaks merged from {len(cd.peaks)} peak files "
                      f"(found in {rule}).")
        # rebuilt peaks are numbered anew: counts of the old ones would sit on the wrong peaks
        if cd.counts is not None and (rebuild or not set(cd.consensus.index) <= set(cd.counts.index)):
            cd.counts = None
    if cd.consensus is not None and cd.peaks and "n_samples" not in cd.consensus.columns:
        pres = PK.presence(cd.consensus, cd.peaks)
        cd.consensus["n_samples"] = pres.sum(axis=1)
    if cd.counts is None and cd.consensus is not None:
        bws = {s: p for s, p in cd.bigwigs.items() if s in cd.samples.index}
        if bws:
            cd.counts = SG.counts_from_bigwig(bws, cd.consensus, fragment=fragment, scale_to={s: 1.0 for s in bws})
            cd.counts_source = "estimated from the bigWig signal (no count table)"
            cd.log.append("No count table: fragments per consensus peak estimated from the bigWig coverage. Load "
                          "the featureCounts table from nf-core for exact counts.")
    if cd.counts is not None:
        cd.counts = cd.counts[[s for s in cd.samples.index if s in cd.counts.columns]]
    if not cd.genome_build and cd.bigwigs:  # recognise the genome from the chromosome sizes
        from labseq.core import genomes as GN

        gid = GN.detect_build(data_chroms(cd))
        if gid:
            use_builtin_genome(cd, gid, genes=cd.genes is None)
            cd.log.append(f"Genome recognised from the bigWigs: {GN.BUILTIN[gid]}.")
    if cd.consensus is not None and cd.genes is not None:
        ann = PK.annotate(cd.consensus, cd.genes)
        for c in ann.columns:
            cd.consensus[c] = ann[c]
    # keep sample order of the sheet everywhere (controls such as input / IgG after the samples)
    cd.bigwigs = {s: cd.bigwigs[s] for s in [*cd.samples.index, *sorted(x for x in cd.bigwigs
                                                                         if x not in cd.samples.index)]
                  if s in cd.bigwigs}
    cd.peaks = {s: cd.peaks[s] for s in [*cd.samples.index, *[x for x in cd.peaks if x not in cd.samples.index]]
                if s in cd.peaks}
    return cd
