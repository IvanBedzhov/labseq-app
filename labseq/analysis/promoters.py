"""Promoter sequences of genes and cisTarget-style motif enrichment on the promoters of up / down genes.

Which TF motifs are over-represented around the transcription start sites of the genes that go up (or down),
compared with genes that did not change? Unlike CollecTRI (known targets), this needs no curated network and
can point to factors without known targets. It is a hypothesis generator: a motif shared by a TF family cannot
tell family members apart, and promoters are only part of the regulation (enhancers are not included).

Sequences come from a genome FASTA on this computer when given, otherwise from the public UCSC/IGV genome
copy on Amazon S3: only the promoter bases are downloaded (once; cached)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from labseq.paths import cache_dir

# indexed genome FASTAs readable with range requests (the igv.js team's public copies of the UCSC genomes)
REMOTE = {"hg38": "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/hg38/hg38.fa",
          "mm39": "https://s3.amazonaws.com/igv.org.genomes/mm39/mm39.fa",
          "sacCer3": "https://s3.amazonaws.com/igv.org.genomes/sacCer3/sacCer3.fa"}
# promoters do not depend on the assembly version: mouse uses mm39, whose sequence is online with an index
ORGANISM_BUILD = {"mouse": "mm39", "human": "hg38", "yeast": "sacCer3"}
TAX = {"mm10": "vertebrates", "mm39": "vertebrates", "hg38": "vertebrates", "sacCer3": "fungi"}


def build_for(organism: str) -> str | None:
    return ORGANISM_BUILD.get(str(organism).lower().split()[0]) if organism else None


def guess_organism(gene_ids) -> str | None:
    ids = [str(g) for g in list(gene_ids)[:500]]
    if sum(i.startswith("ENSMUSG") for i in ids) > len(ids) / 3:
        return "mouse"
    if sum(i.startswith("ENSG") for i in ids) > len(ids) / 3:
        return "human"
    if sum(i[:1] == "Y" and len(i) >= 7 and i[1:3].isalpha() for i in ids) > len(ids) / 3:
        return "yeast"
    return None


def tss_table(build: str) -> pd.DataFrame:
    """Gene symbol -> chrom, tss, strand from the built-in genome (one transcript per gene)."""
    from labseq.core import genomes as GN

    g = GN.genes(build).genes
    return g.reset_index()[["gene_name", "chrom", "tss", "strand"]].drop_duplicates("gene_name").set_index(
        "gene_name")


class _Remote:
    """Reads bases from a remote, indexed (.fai) FASTA with HTTP range requests."""

    def __init__(self, url: str):
        import urllib.request

        self.url = url
        with urllib.request.urlopen(url + ".fai", timeout=30) as r:  # noqa: S310 - fixed public host
            rows = [ln.split("\t") for ln in r.read().decode().splitlines() if ln.strip()]
        self.fai = {c[0]: (int(c[1]), int(c[2]), int(c[3]), int(c[4])) for c in rows}

    def fetch(self, chrom: str, start: int, end: int) -> str | None:
        import urllib.request

        if chrom not in self.fai:
            return None
        n, off, per_line, per_bytes = self.fai[chrom]
        start, end = max(0, start), min(n, end)
        if end <= start:
            return None

        def pos(i):
            return off + (i // per_line) * per_bytes + i % per_line

        req = urllib.request.Request(self.url, headers={"Range": f"bytes={pos(start)}-{pos(end - 1)}"})
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
            return r.read().decode().replace("\n", "").replace("\r", "").upper()


def _cache_file(build: str, up: int, down: int) -> Path:
    return cache_dir("promoters") / f"{build}_{up}_{down}.json"


def promoter_sequences(genes: list[str], build: str, up: int = 500, down: int = 100, fasta: str | None = None,
                       progress=None, threads: int = 12) -> dict[str, str]:
    """Promoter (TSS - up .. TSS + down, on the gene's strand) of each gene symbol that the genome knows."""
    from labseq.analysis.motifs import Sequences

    tss = tss_table(build)
    want = [g for g in dict.fromkeys(genes) if g in tss.index]
    cf = _cache_file(build, up, down)
    cache: dict[str, str] = json.loads(cf.read_text()) if cf.exists() and not fasta else {}
    todo = [g for g in want if g not in cache]
    if todo:
        if fasta:
            src = Sequences(fasta)
            fetch = src.fetch
        else:
            if build not in REMOTE:
                raise ValueError(f"No online sequence for {build}: give a genome FASTA file instead.")
            remote = _Remote(REMOTE[build])
            fetch = remote.fetch

        def one(g):
            r = tss.loc[g]
            t = int(r["tss"])
            a, b = (t - up, t + down + 1) if r["strand"] != "-" else (t - down, t + up + 1)
            try:
                s = fetch(str(r["chrom"]), a, b)
            except Exception:  # noqa: BLE001 - a failed read leaves the gene out
                s = None
            if s and r["strand"] == "-":
                s = s[::-1].translate(str.maketrans("ACGTN", "TGCAN"))
            return g, s

        done = 0
        with ThreadPoolExecutor(1 if fasta else threads) as ex:
            for g, s in ex.map(one, todo):
                done += 1
                if s:
                    cache[g] = s.upper()
                if progress is not None and done % 100 == 0:
                    progress(0.5 * done / len(todo), f"promoter sequences: {done:,} of {len(todo):,}")
        if not fasta:
            cf.write_text(json.dumps(cache))
    return {g: cache[g] for g in want if g in cache}


@dataclass
class PromoterMotifResult:
    name: str
    table: pd.DataFrame
    n_target: int
    n_background: int
    settings: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


def promoter_motifs(target: list[str], background: list[str], build: str, motifs, up: int = 500, down: int = 100,
                    fasta: str | None = None, min_rel: float = 0.85, max_background: int = 3000, seed: int = 0,
                    name: str = "", progress=None) -> PromoterMotifResult:
    """Fisher test per motif: more target-gene promoters with a match than background-gene promoters."""
    from labseq.analysis import motifs as MO

    rng = np.random.default_rng(seed)
    bg = [g for g in dict.fromkeys(background) if g not in set(target)]
    if len(bg) > max_background:
        bg = list(rng.choice(bg, max_background, replace=False))
    seqs = promoter_sequences(list(target) + bg, build, up, down, fasta, progress)
    fg_s = [seqs[g] for g in target if g in seqs]
    bg_s = [seqs[g] for g in bg if g in seqs]
    log = [f"{len(fg_s)} of {len(set(target))} target genes and {len(bg_s)} background genes have a promoter in "
           f"the {build} genome ({up} bp upstream to {down} bp downstream of the TSS)."]
    if len(fg_s) < 5 or len(bg_s) < 20:
        raise ValueError("Too few promoters to test (check the organism, or that the genes have symbols).")

    def prog(f, t):
        if progress is not None:
            progress(0.5 + 0.5 * f, t)

    hits = MO.best_hits(fg_s + bg_s, motifs, min_rel, progress=prog)
    t = MO.enrichment(hits[:len(fg_s)], hits[len(fg_s):], motifs)
    return PromoterMotifResult(name, t, len(fg_s), len(bg_s),
                               {"up": up, "down": down, "build": build, "min_rel": min_rel, "motifs": len(motifs)},
                               log)


def tf_expression(table: pd.DataFrame, de_table: pd.DataFrame) -> pd.DataFrame:
    """Add the motif's own TF fold change (when the TF gene was tested) - a motif whose TF also changes is a
    stronger candidate."""
    names = de_table.assign(_u=de_table["gene_name"].astype(str).str.upper()).drop_duplicates("_u").set_index("_u")
    out = table.copy()
    tf = out["motif"].astype(str).str.split("::").str[0].str.upper()
    out["TF_log2FC"] = tf.map(names["log2FoldChange"]).values
    out["TF_padj"] = tf.map(names["padj"]).values
    return out
