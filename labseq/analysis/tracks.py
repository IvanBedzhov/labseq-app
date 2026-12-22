"""Files for the genome browser: peaks and genes as BED, group-average and difference bigWigs, chromosome
sizes, bands and name aliases. Everything is written once into the app's cache and reused."""

from __future__ import annotations

import gzip
import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from labseq.paths import cache_dir


def _cached(kind: str, key: str, suffix: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()[:20]
    return cache_dir("tracks") / f"{kind}_{h}{suffix}"


def _rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4)) if len(h) >= 6 else "0,0,0"


def bed(regions: pd.DataFrame, names: pd.Series | None = None, colors: pd.Series | None = None,
        scores: pd.Series | None = None, kind: str = "peaks") -> Path:
    """BED9 of regions (chrom, start, end) with optional names, per-region colours and scores."""
    r = regions[["chrom", "start", "end"]].copy()
    r["chrom"] = r["chrom"].astype(str)
    r["name"] = (names.reindex(r.index) if names is not None else pd.Series(r.index, index=r.index)).astype(str)
    r["score"] = (scores.reindex(r.index).fillna(0).clip(0, 1000).astype(int) if scores is not None else 0)
    r["strand"] = "."
    r["ts"], r["te"] = r["start"].astype(int), r["end"].astype(int)
    r["rgb"] = colors.reindex(r.index).fillna("#333333").map(_rgb) if colors is not None else "51,51,51"
    r = r.sort_values(["chrom", "start"])
    text = r.to_csv(sep="\t", header=False, index=False)
    out = _cached(kind, text, ".bed")
    if not out.exists():
        out.write_text(text)
    return out


def genes_bed(genes, name_map: Mapping[str, str] | None = None) -> Path:
    """Gene models as BED12 (one line per gene, exons as blocks), searchable by gene name in igv.js."""
    g = genes.genes
    key = f"{genes.source}|{len(g)}|{int(g['start'].sum())}|{len(genes.exons)}"
    out = _cached("genes", key, ".bed")
    if out.exists():
        return out
    ex = genes.exons
    blocks = {gid: e[["start", "end"]].drop_duplicates().sort_values("start").to_numpy()
              for gid, e in ex.groupby("gene_id")} if len(ex) else {}
    lines = []
    for gid, r in g.sort_values(["chrom", "start"]).iterrows():
        s, e = int(r["start"]), int(r["end"])
        b = blocks.get(gid)
        if b is None or not len(b):
            b = np.array([[s, e]])
        b = _merge(b)
        b = b[(b[:, 1] > s) & (b[:, 0] < e)]
        b[:, 0], b[:, 1] = np.clip(b[:, 0], s, e), np.clip(b[:, 1], s, e)
        if not len(b):
            b = np.array([[s, e]])
        sizes = ",".join(str(int(y - x)) for x, y in b)
        offs = ",".join(str(int(x - s)) for x, _ in b)
        name = str(r.get("gene_name") or gid)
        lines.append(f"{r['chrom']}\t{s}\t{e}\t{name}\t0\t{r['strand'] if r['strand'] in '+-' else '.'}\t{s}\t{e}"
                     f"\t0\t{len(b)}\t{sizes}\t{offs}\n")
    out.write_text("".join(lines))
    return out


def _merge(b: np.ndarray) -> np.ndarray:
    b = b[np.argsort(b[:, 0])]
    out = [list(b[0])]
    for s, e in b[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out, dtype=np.int64)


def chrom_sizes_file(sizes: Mapping[str, int]) -> Path:
    text = "".join(f"{c}\t{int(n)}\n" for c, n in sizes.items())
    out = _cached("sizes", text, ".chrom.sizes")
    if not out.exists():
        out.write_text(text)
    return out


def cytoband_file(sizes: Mapping[str, int], builtin: Path | None = None) -> Path:
    """Chromosome bands for the ideogram: the built-in ones when available, else one plain band per
    chromosome (igv.js then draws a simple bar)."""
    if builtin is not None and builtin.exists():
        with gzip.open(builtin, "rt") as f:
            lines = [ln for ln in f if ln.split("\t")[0] in sizes]
        if lines:
            text = "".join(lines)
            out = _cached("cyto", text, ".txt")
            if not out.exists():
                out.write_text(text)
            return out
    text = "".join(f"{c}\t0\t{int(n)}\t\tgneg\n" for c, n in sizes.items())
    out = _cached("cyto", text, ".txt")
    if not out.exists():
        out.write_text(text)
    return out


def alias_file(display: Mapping[str, str], extra: Mapping[str, list[str]] | None = None) -> Path:
    """igv.js alias table: the name shown first, then the names files may use."""
    rows = []
    for name, shown in display.items():
        al = [name, *(extra or {}).get(name, [])]
        rows.append("\t".join(dict.fromkeys([shown, *al])) + "\n")
    text = "".join(rows)
    out = _cached("alias", text, ".tab")
    if not out.exists():
        out.write_text(text)
    return out


def combined_bigwig(paths: Mapping[str, str], weights: Mapping[str, float], sizes: Mapping[str, int], kind: str,
                    bin_size: int | None = None, progress: Callable[[float, str], None] | None = None) -> Path:
    """sum_i w_i * signal_i over the genome as a bigWig (group mean: equal weights; difference: + and -)."""
    import pybigtools

    total = sum(int(n) for n in sizes.values())
    bs = int(bin_size or max(20, total // 25_000_000))
    stamp = "|".join(f"{p}:{Path(p).stat().st_mtime_ns}:{weights[s]:.6g}" for s, p in sorted(paths.items()))
    out = _cached(kind, f"{stamp}|{bs}", ".bigWig")
    if out.exists():
        return out
    tmp = out.with_name(out.stem + ".part.bigWig")
    readers = {s: pybigtools.open(p) for s, p in paths.items()}
    chroms = {c: int(n) for c, n in sizes.items()}

    def entries():
        done = 0
        for c, n in chroms.items():
            nb = max(1, n // bs)
            acc = np.zeros(nb, dtype=np.float64)
            for s, r in readers.items():
                if c in r.chroms():
                    acc += weights[s] * np.asarray(r.values(c, 0, nb * bs, bins=nb, summary="mean", exact=False,
                                                            fillna=0.0, uncovered=0.0), dtype=np.float64)
            acc = np.round(acc, 4)
            idx = np.flatnonzero(acc != 0)
            if len(idx):
                # runs of equal values become one entry
                brk = np.flatnonzero((np.diff(idx) != 1) | (np.diff(acc[idx]) != 0)) + 1
                for run in np.split(idx, brk):
                    yield c, int(run[0] * bs), int((run[-1] + 1) * bs), float(acc[run[0]])
            done += n
            if progress is not None:
                progress(done / total, f"{kind}: {c}")

    w = pybigtools.open(str(tmp), "w")
    w.write(chroms, entries())
    for r in readers.values():
        r.close()
    tmp.replace(out)
    return out


# --------------------------------------------------------------------------- genome sequence


def is_region_fasta(path: str | Path) -> bool:
    """True for a FASTA of peak regions (headers chr:start-end), which cannot serve as the genome sequence."""
    import re

    opener = gzip.open if str(path).endswith(".gz") else open
    try:
        with opener(path, "rt") as f:
            for line in f:
                if line.startswith(">"):
                    return bool(re.match(r"^>\S+:\d+-\d+", line))
    except OSError:
        return True
    return True


def fasta_for_browser(path: str | Path, progress: Callable[[float, str], None] | None = None) -> tuple[Path, Path]:
    """(plain FASTA, .fai index) for igv.js. A gzipped FASTA is unpacked once into the cache; an index is
    written when there is none next to the file."""
    p = Path(path).expanduser()
    if p.suffix == ".gz":
        st = p.stat()
        plain = _cached("fasta", f"{p}|{st.st_mtime_ns}|{st.st_size}", ".fa")
        if not plain.exists():
            tmp = plain.with_suffix(".part")
            done, total = 0, max(1, st.st_size * 3)  # about 3x larger unpacked
            with gzip.open(p, "rb") as src, open(tmp, "wb") as dst:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    dst.write(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(min(0.95, done / total), "unpacking the genome")
            tmp.replace(plain)
        p = plain
    fai = Path(str(p) + ".fai")
    if not fai.exists():
        fai = _cached("fai", f"{p}|{p.stat().st_mtime_ns}", ".fai")
        if not fai.exists():
            fai.write_text(_faidx(p))
    return p, fai


def _faidx(path: Path) -> str:
    """samtools-style .fai (name, length, offset, bases per line, bytes per line)."""
    out, name, length, offset, lb, lw = [], None, 0, 0, 0, 0
    pos = 0
    with open(path, "rb") as f:
        for line in f:
            n = len(line)
            if line.startswith(b">"):
                if name is not None:
                    out.append(f"{name}\t{length}\t{offset}\t{lb}\t{lw}\n")
                name = line[1:].split()[0].decode()
                length, offset, lb, lw = 0, pos + n, 0, 0
            else:
                bases = len(line.rstrip(b"\r\n"))
                if lb == 0:
                    lb, lw = bases, n
                length += bases
            pos += n
    if name is not None:
        out.append(f"{name}\t{length}\t{offset}\t{lb}\t{lw}\n")
    return "".join(out)


def renamed_fai(fai: Path, display: Mapping[str, str]) -> Path:
    """Copy of a .fai with the chromosome names shown in the browser (offsets unchanged)."""
    lines = []
    for ln in fai.read_text().splitlines():
        c = ln.split("\t")
        c[0] = display.get(c[0], c[0])
        lines.append("\t".join(c) + "\n")
    text = "".join(lines)
    if text == fai.read_text():
        return fai
    out = _cached("fai", text, ".fai")
    if not out.exists():
        out.write_text(text)
    return out


# --------------------------------------------------------------------------- splice junctions (sashimi)


def read_junctions(src, name: str = "") -> pd.DataFrame:
    """Splice junctions from STAR ``SJ.out.tab`` (nf-core/rnaseq) or a junctions BED: chrom, start, end
    (intron), strand, reads."""
    import io

    text = src.decode() if isinstance(src, bytes) else Path(src).read_text() if not hasattr(src, "read") else src.read()
    first = next((ln for ln in text.splitlines() if ln and not ln.startswith(("#", "track"))), "")
    cols = first.split("\t")
    if len(cols) >= 9 and cols[3] in "012" and cols[6].isdigit():  # STAR SJ.out.tab (1-based intron)
        df = pd.read_csv(io.StringIO(text), sep="\t", header=None)
        return pd.DataFrame({"chrom": df[0].astype(str), "start": df[1] - 1, "end": df[2],
                             "strand": df[3].map({0: ".", 1: "+", 2: "-"}), "reads": df[6] + df[7]})
    df = pd.read_csv(io.StringIO(text), sep="\t", header=None, comment="#")
    df = df[~df[0].astype(str).str.startswith("track")]
    if df.shape[1] >= 12:  # TopHat / regtools junction BED: blocks are the flanks
        sizes = df[10].astype(str).str.split(",", expand=True)
        offs = df[11].astype(str).str.split(",", expand=True)
        s = df[1].astype(int) + sizes[0].astype(int)
        e = df[1].astype(int) + offs[1].astype(int)
        return pd.DataFrame({"chrom": df[0].astype(str), "start": s, "end": e, "strand": df[5],
                             "reads": df[4].astype(float)})
    return pd.DataFrame({"chrom": df[0].astype(str), "start": df[1].astype(int), "end": df[2].astype(int),
                         "strand": df[5] if df.shape[1] > 5 else ".",
                         "reads": df[4].astype(float) if df.shape[1] > 4 else 1.0})


def junction_bed(j: pd.DataFrame, min_reads: int = 2) -> Path:
    """Junctions as the BED igv.js draws as arcs (score = reads, blocks = 1 bp flanks)."""
    j = j[j["reads"] >= min_reads].sort_values(["chrom", "start"])
    lines = [f"{r.chrom}\t{int(r.start) - 1}\t{int(r.end) + 1}\tJUNC{i}\t{int(r.reads)}\t{r.strand if r.strand in '+-' else '+'}"
             f"\t{int(r.start) - 1}\t{int(r.end) + 1}\t0\t2\t1,1\t0,{int(r.end) - int(r.start) + 1}\n"
             for i, r in enumerate(j.itertuples())]
    text = "".join(lines)
    out = _cached("junctions", text, ".bed")
    if not out.exists():
        out.write_text(text)
    return out
