"""Public tracks for the genome browser: ENCODE search (bigWig / bigBed files streamed by igv.js, only the
region in view is fetched) and a few standard annotation tracks. Needs internet; everything else in the app
works offline."""

from __future__ import annotations

import gzip
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from labseq.paths import cache_dir

ENCODE = "https://www.encodeproject.org"
ASSEMBLY = {"hg38": "GRCh38", "mm10": "mm10", "hg19": "hg19"}
UCSC = "https://hgdownload.soe.ucsc.edu"
ASSAYS = {
    "Histone ChIP-seq": "Histone ChIP-seq",
    "TF ChIP-seq": "TF ChIP-seq",
    "ATAC-seq": "ATAC-seq",
    "DNase-seq": "DNase-seq",
    "CTCF / cohesin (TF ChIP-seq)": "TF ChIP-seq",
}
OUTPUT = {"signal": "fold change over control", "peaks": "pseudoreplicated peaks"}


class OfflineError(RuntimeError):
    pass


def _get(url: str, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "IBlabSeq"})
    try:
        from labseq import net

        with net.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception as e:  # noqa: BLE001 - shown as a plain note
        raise OfflineError(f"Could not reach {urllib.parse.urlparse(url).netloc} ({e}). Public tracks need an "
                           "internet connection; everything else works offline.") from e


def search(build: str, assay: str = "Histone ChIP-seq", target: str = "", biosample: str = "", kind: str = "signal",
           limit: int = 60) -> pd.DataFrame:
    """ENCODE files for a genome build: one row per file with a streamable URL."""
    asm = ASSEMBLY.get(build)
    if not asm:
        raise ValueError(f"ENCODE has no files for {build or 'this genome'} (only human GRCh38/hg19 and mouse mm10).")
    q = [("type", "File"), ("status", "released"), ("assembly", asm), ("assay_title", ASSAYS.get(assay, assay)),
         ("file_format", "bigWig" if kind == "signal" else "bigBed"), ("limit", str(limit)), ("format", "json")]
    if kind == "signal":
        q.append(("output_type", "fold change over control" if "ChIP" in assay else "signal p-value"))
    if target:
        q.append(("target.label", target.strip()))
    if biosample:
        q.append(("searchTerm", biosample.strip()))
    for f in ("accession", "href", "cloud_metadata.url", "output_type", "biosample_ontology.term_name",
              "target.label", "assay_title", "file_format", "file_type", "dataset", "biological_replicates"):
        q.append(("field", f))
    data = json.loads(_get(f"{ENCODE}/search/?{urllib.parse.urlencode(q)}"))
    rows = []
    for f in data.get("@graph", []):
        url = (f.get("cloud_metadata") or {}).get("url") or (ENCODE + f.get("href", ""))
        tgt = f.get("target") or {}
        bio = f.get("biosample_ontology") or {}
        rows.append({"name": " ".join(x for x in [bio.get("term_name", ""), tgt.get("label", "") if isinstance(tgt, dict)
                                                  else "", f.get("assay_title", "")] if x),
                     "biosample": bio.get("term_name", ""), "target": tgt.get("label", "") if isinstance(tgt, dict) else "",
                     "assay": f.get("assay_title", ""), "output": f.get("output_type", ""),
                     "replicates": ",".join(str(x) for x in f.get("biological_replicates", [])),
                     "accession": f.get("accession", ""), "format": f.get("file_format", ""), "url": url})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- standard annotation tracks

PRESETS = {
    "ENCODE candidate cis-regulatory elements (cCREs)": {
        "hg38": f"{UCSC}/gbdb/hg38/encode3/ccre/encodeCcreCombined.bb",
        "mm10": f"{UCSC}/gbdb/mm10/encode3/ccre/encodeCcreCombined.bb",
    },
    "CpG islands": {g: f"{UCSC}/goldenPath/{g}/database/cpgIslandExt.txt.gz" for g in ("hg38", "mm10", "mm39")},
}


def preset_track(name: str, build: str) -> dict:
    """igv.js track config for a standard annotation; CpG islands are downloaded once and kept as BED."""
    url = PRESETS[name].get(build)
    if not url:
        raise ValueError(f"'{name}' is available for {', '.join(PRESETS[name])} only.")
    if url.endswith(".bb"):
        return {"name": name, "type": "annotation", "format": "bigbed", "url": url, "displayMode": "COLLAPSED"}
    out = cache_dir("tracks") / f"cpg_{build}.bed"
    if not out.exists():
        raw = gzip.decompress(_get(url, timeout=120))
        df = pd.read_csv(io.BytesIO(raw), sep="\t", header=None)
        df[[1, 2, 3, 4]].to_csv(out, sep="\t", header=False, index=False)
    return {"name": name, "type": "annotation", "format": "bed", "path": str(out), "color": "#2e7d32",
            "displayMode": "COLLAPSED"}


def is_remote(path_or_url: str) -> bool:
    return str(path_or_url).startswith(("http://", "https://"))


def guess_format(name: str) -> tuple[str, str]:
    """(igv format, kind) from a file name. kind: signal / peaks / alignment / junctions / annotation."""
    n = Path(urllib.parse.urlparse(name).path).name.lower()
    for ext in (".gz",):
        if n.endswith(ext) and not n.endswith((".bed.gz", ".gtf.gz", ".gff3.gz", ".vcf.gz")):
            n = n[: -len(ext)]
    if n.endswith((".bigwig", ".bw")):
        return "bigwig", "signal"
    if n.endswith((".bedgraph", ".bdg", ".bedgraph.gz")):
        return "bedgraph", "signal"
    if n.endswith((".bigbed", ".bb")):
        return "bigbed", "annotation"
    if n.endswith((".bam", ".cram")):
        return n.rsplit(".", 1)[1], "alignment"
    if "sj.out.tab" in n or "junction" in n:
        return "bed", "junctions"
    if n.endswith((".narrowpeak", ".narrowpeak.gz")):
        return "narrowpeak", "peaks"
    if n.endswith((".broadpeak", ".broadpeak.gz")):
        return "broadpeak", "peaks"
    if n.endswith((".gtf", ".gtf.gz")):
        return "gtf", "annotation"
    if n.endswith((".gff", ".gff3", ".gff3.gz")):
        return "gff3", "annotation"
    if n.endswith((".vcf", ".vcf.gz")):
        return "vcf", "variant"
    return "bed", "peaks"
