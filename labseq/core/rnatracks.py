"""RNA-seq reads for the genome browser: coverage (bigWig), alignments (BAM) and splice junctions (STAR SJ.out.tab)
of the RNA-seq samples, usually straight from an nf-core/rnaseq results folder.

They are kept as a :class:`~labseq.core.chromatin.ChromData` with ``assay="rna"`` (``ws.rna_tracks``), so the
genome browser, sashimi plots and track figures work on them exactly as on ChIP / ATAC signal.

nf-core/rnaseq writes (STAR-Salmon; HISAT2 alike):
``star_salmon/bigwig/<sample>.forward.bigWig`` + ``.reverse.bigWig`` (one per strand),
``star_salmon/<sample>.markdup.sorted.bam`` (+ ``.bai``) and ``star_salmon/log/<sample>.SJ.out.tab``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from labseq.core.chromatin import ChromData

BIN = 25  # bp per value when the two strands of a sample are added up into one coverage track


def get(ws) -> ChromData | None:
    return getattr(ws, "rna_tracks", None)


def ensure(ws) -> ChromData:
    """The RNA-seq track set, created from the loaded sample sheet (groups = the first factor column)."""
    cd = get(ws)
    samples = _sample_sheet(ws)
    if cd is None:
        cd = ChromData(assay="rna", samples=samples, label="RNA-seq")
        ws.rna_tracks = cd
    elif samples is not None and len(samples) and set(samples.index) != set(cd.samples.index):
        cd.samples = samples
    return cd


def _sample_sheet(ws) -> pd.DataFrame:
    s = getattr(ws, "samples", None)
    if s is None or not len(s):
        return pd.DataFrame({"group": []}, index=pd.Index([], name="sample"))
    cols = ws.factor_columns() if hasattr(ws, "factor_columns") else []
    g = s[cols[0]].astype(str) if cols else pd.Series("all", index=s.index)
    out = pd.DataFrame({"group": g.values}, index=pd.Index([str(i) for i in s.index], name="sample"))
    for c in cols[1:]:
        out[c] = s[c].astype(str).values
    return out


def set_groups(cd: ChromData, ws, column: str) -> None:
    """Colour and average the tracks by another column of the sample sheet."""
    s = ws.samples
    if s is not None and column in s.columns:
        cd.samples["group"] = s[column].astype(str).reindex(cd.samples.index).fillna("other").values


# --------------------------------------------------------------------------- finding the files

_STRAND = re.compile(r"[._-](forward|fwd|plus|pos|reverse|rev|minus|neg|str1|str2)$", re.I)


def _stem(name: str) -> str:
    n = re.sub(r"\.(bigwig|bw|bam|cram)$", "", name, flags=re.I)
    n = re.sub(r"\.SJ\.out\.tab$|\.SJ\.out$|SJ\.out\.tab$", "", n, flags=re.I)
    return n


def match_sample(name: str, samples: list[str]) -> str | None:
    """The sample a file belongs to: its name starts with (or contains) the sample's name; the longest wins, so
    WT_1 and WT_10 are told apart."""
    stem = _STRAND.sub("", _stem(name))
    hits = []
    for s in samples:
        if stem == s:
            return s
        if stem.startswith(s) and (len(stem) == len(s) or not stem[len(s)].isalnum()):
            hits.append((2, len(s), s))
        elif re.search(rf"(^|[^A-Za-z0-9]){re.escape(s)}([^A-Za-z0-9]|$)", stem):
            hits.append((1, len(s), s))
    return max(hits)[2] if hits else None


def strand_of(name: str) -> str:
    m = _STRAND.search(_stem(name))
    if not m:
        return ""
    return "+" if m.group(1).lower() in ("forward", "fwd", "plus", "pos", "str1") else "-"


def scan(folder: str | Path, samples: list[str]) -> dict:
    """bigWigs (per strand when split), BAMs with an index and STAR junction files in ``folder`` (searched
    recursively, e.g. an nf-core/rnaseq results folder), assigned to ``samples`` by file name."""
    root = Path(folder).expanduser()
    out: dict = {"bigwig": {}, "bam": {}, "junctions": {}, "unmatched": []}
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*"))[:20000]:
        if not f.is_file():
            continue
        n = f.name
        low = n.lower()
        kind = ("bigwig" if low.endswith((".bigwig", ".bw")) else "bam" if low.endswith(".bam")
                else "junctions" if low.endswith("sj.out.tab") else None)
        if kind is None:
            continue
        s = match_sample(n, samples)
        if s is None:
            out["unmatched"].append(str(f))
            continue
        if kind == "bigwig":
            out["bigwig"].setdefault(s, {})[strand_of(n) or "."] = str(f)
        elif kind == "bam":
            idx = next((c for c in (Path(str(f) + ".bai"), f.with_suffix(".bai"), Path(str(f) + ".csi"))
                        if c.exists()), None)
            # several BAMs per sample (sorted, markdup...): keep the deduplicated / shortest-named one
            old = out["bam"].get(s)
            if idx is not None and (old is None or ("markdup" in n and "markdup" not in Path(old[0]).name)
                                    or len(n) < len(Path(old[0]).name) and "markdup" not in Path(old[0]).name):
                out["bam"][s] = (str(f), str(idx))
        else:
            out["junctions"][s] = str(f)
    return out


def coverage_track(strands: dict[str, str], sample: str, progress: Callable | None = None) -> str:
    """One coverage bigWig for a sample: the file itself, or both strands added up (written once, then reused)."""
    from labseq.analysis import signal as SG
    from labseq.analysis import tracks as TR

    if len(strands) == 1:
        return next(iter(strands.values()))
    sizes: dict[str, int] = {}
    for p in strands.values():
        for c, n in SG.chroms(p).items():
            sizes[c] = max(sizes.get(c, 0), int(n))
    paths = {k: v for k, v in strands.items()}
    return str(TR.combined_bigwig(paths, {k: 1.0 for k in paths}, sizes, f"rna_cov_{sample}", bin_size=BIN,
                                  progress=progress))


def add(cd: ChromData, found: dict, progress: Callable | None = None, use_bams: bool = True,
        junctions: bool = True) -> list[str]:
    """Put what :func:`scan` found into the track set. Returns notes for the user."""
    notes = []
    n = max(1, len(found["bigwig"]))
    for i, (s, strands) in enumerate(sorted(found["bigwig"].items())):
        def prog(f, t, i=i):
            if progress is not None:
                progress((i + f) / n, f"{s}: {t}")

        cd.bigwigs[s] = coverage_track(strands, s, prog)
    if any(len(v) > 1 for v in found["bigwig"].values()):
        notes.append(f"Forward and reverse strand bigWigs were added up into one coverage track per sample "
                     f"({BIN} bp resolution).")
    if use_bams:
        cd.bams.update({s: p for s, (p, _i) in found["bam"].items()})
        for s, (p, ix) in sorted(found["bam"].items()):
            _put(cd, {"name": f"{s} reads", "format": "bam", "type": "alignment", "path": p, "index_path": ix,
                      "kind": "alignment", "height": 250, "showCoverage": True, "show": False, "sample": s})
    if junctions:
        for s, p in sorted(found["junctions"].items()):
            _put(cd, {"name": f"{s} junctions", "format": "bed", "type": "junction", "path": p, "kind": "junctions",
                      "height": 60, "show": False, "sample": s})
        notes += group_junctions(cd)
    if not cd.genome_build:
        from labseq.analysis import signal as SG
        from labseq.core import chromatin as C
        from labseq.core import genomes as GN

        sizes: dict[str, int] = {}
        for p in cd.bigwigs.values():
            sizes.update(SG.chroms(p))
        gid = GN.detect_build(sizes)
        if gid:
            C.use_builtin_genome(cd, gid)
            notes.append(f"Genome recognised from the bigWigs: {gid} (gene models built in).")
    return notes


def _put(cd: ChromData, cfg: dict) -> None:
    cd.extra_tracks = [t for t in cd.extra_tracks if t.get("name") != cfg["name"]]
    cd.extra_tracks.append(cfg)


def group_junctions(cd: ChromData, min_reads: int = 3) -> list[str]:
    """One junction track per group: the reads of its samples added up (shown by default)."""
    from labseq.analysis import tracks as TR

    files = {t["sample"]: t["path"] for t in cd.extra_tracks
             if t.get("kind") == "junctions" and t.get("sample") and Path(t["path"]).exists()}
    if not files:
        return []
    groups = cd.groups().to_dict()
    by: dict[str, list[pd.DataFrame]] = {}
    for s, p in files.items():
        by.setdefault(str(groups.get(s, s)), []).append(TR.read_junctions(p))
    for g, parts in by.items():
        j = pd.concat(parts).groupby(["chrom", "start", "end", "strand"], as_index=False)["reads"].sum()
        path = TR.junction_bed(j, min_reads)
        _put(cd, {"name": f"Splice junctions: {g}", "format": "bed", "type": "junction", "path": str(path),
                  "kind": "annotation", "height": 70, "show": True, "group": g, "converted": True})
    return [f"Splice junctions added up per group ({', '.join(by)}); junctions with fewer than {min_reads} reads "
            "are hidden."]
