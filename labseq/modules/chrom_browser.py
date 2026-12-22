"""Built-in genome browser (igv.js, offline). igv.js reads the files themselves through a small local server, so
the whole genome can be browsed and searched: bigWig signal (replicates, group averages, a difference
track), peaks and differential peaks, gene models (from the GTF or a built-in genome), the DNA sequence,
an ideogram, tracks added from files or the web (ENCODE), bookmarks, links to UCSC / Ensembl, a sashimi plot
for RNA-seq splicing and publication figures of any view."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import fileserver as FS
from labseq import ui
from labseq.analysis import encode as EN
from labseq.analysis import signal as SG
from labseq.analysis import tracks as TR
from labseq.core import genomes as GN
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Genome browser"
UP, DOWN = "#c0392b", "#2c6fbb"
SCALES = ["Same scale for all tracks", "Same scale within each group", "Each track its own scale", "Fixed range"]
SHOW = ["Replicates", "Group averages", "Both"]


@lru_cache(maxsize=1)
def _component():
    import streamlit.components.v1 as components

    from labseq.paths import data_dir

    return components.declare_component("iblabseq_igv", path=str(data_dir() / "igv"))


# --------------------------------------------------------------------------- genome


def chrom_sizes(cd) -> dict[str, int]:
    """Chromosome sizes in the data's own names (bigWigs, else the built-in genome, else genes / peaks)."""
    from labseq.core import chromatin as C

    sizes = {}
    for p in cd.bigwigs.values():
        try:
            for c, n in SG.chroms(p).items():
                sizes[c] = max(sizes.get(c, 0), int(n))
        except Exception:  # noqa: BLE001 - unreadable file: skip
            continue
    if not sizes and cd.genome_build:
        ref = GN.sizes(cd.genome_build)
        names = list(C.data_chroms(cd)) or list(ref)
        m = GN.rename_to(list(ref), names)
        sizes = {d: ref[r] for d, r in m.items() if r in ref}
    if not sizes and cd.genes is not None:
        sizes = cd.genes.genes.groupby("chrom")["end"].max().astype(int).to_dict()
    if cd.consensus is not None:
        for c, n in cd.consensus.groupby("chrom")["end"].max().items():
            sizes[str(c)] = max(sizes.get(str(c), 0), int(n) + 1000)
    if cd.genome_build and sizes:  # the whole genome, also where the data has nothing (chromosome list, search)
        ref = GN.sizes(cd.genome_build)
        covered = set(GN.rename_to(list(ref), list(sizes)).values())
        chr_style = any(str(c).lower().startswith("chr") for c in sizes)
        for r, n in ref.items():
            if r in covered or "_" in r or r.lower().startswith(("chrun", "un")):
                continue
            d = r if chr_style or not r.lower().startswith("chr") else r[3:]
            if not chr_style and d == "M":
                d = "MT"
            sizes.setdefault(d, int(n))
    show = GN.display_names(list(sizes))
    return dict(sorted(sizes.items(), key=lambda kv: GN.natural_key(show[kv[0]])))


class Genome:
    """Names and reference files for igv.js. ``show`` maps data names to the names shown (1, 2, 3 for
    Roman-numbered chromosomes); igv.js reads the data's own names through an alias table."""

    def __init__(self, cd, sizes: dict[str, int], fasta: tuple[Path, Path] | None = None):
        self.cd, self.sizes = cd, sizes
        self.show = GN.display_names(list(sizes))
        self.back = {v: k for k, v in self.show.items()}
        build = cd.genome_build
        extra = {}
        if build:  # names the built-in reference uses (chr1 / chrI) also map to the data
            ref = GN.rename_to(list(GN.sizes(build)) or list(sizes), list(sizes))
            extra = {d: [r] for d, r in ref.items() if r != d}
        self.alias = TR.alias_file(self.show, extra)
        cyto = GN.files(build).get("cytoband") if build else None
        if cyto is not None:  # built-in bands use the reference's names: translate to the data's
            ref = GN.rename_to(list(sizes), list(GN.sizes(build)))
            import gzip

            with gzip.open(cyto, "rt") as f:
                lines = [ln.split("\t") for ln in f]
            text = "".join("\t".join([self.show.get(ref.get(c[0], c[0]), c[0]), *c[1:]]) for c in lines
                           if ref.get(c[0], c[0]) in sizes)
            self.cytoband = TR._cached("cyto", text, ".txt")
            if not self.cytoband.exists():
                self.cytoband.write_text(text)
        else:
            self.cytoband = TR.cytoband_file({self.show[c]: n for c, n in sizes.items()})
        self.fasta = fasta
        name = GN.BUILTIN.get(build, cd.genome_name or "genome")
        if fasta is not None:
            fa, fai = fasta
            self.reference = {"id": build or "genome", "name": name, "fastaURL": FS.url(fa),
                              "indexURL": FS.url(TR.renamed_fai(fai, self.show)), "aliasURL": FS.url(self.alias),
                              "cytobandURL": FS.url(self.cytoband)}
        else:
            sizes_file = TR.chrom_sizes_file({self.show[c]: n for c, n in sizes.items()})
            self.reference = {"id": build or "genome", "name": name, "format": "chromsizes",
                              "fastaURL": FS.url(sizes_file), "aliasURL": FS.url(self.alias),
                              "cytobandURL": FS.url(self.cytoband)}

    def shown(self, chrom: str, start: int, end: int) -> str:
        return f"{self.show.get(chrom, chrom)}:{start + 1}-{end}"


GO_SEP = "  ·  "


def data_chroms(cd) -> list[str]:
    """Chromosomes the loaded data covers (bigWigs, peaks), in the data's names."""
    from labseq.core import chromatin as C

    try:
        have = list(C.data_chroms(cd))
    except Exception:  # noqa: BLE001
        have = []
    return sorted(have, key=GN.natural_key)


def centre_gene(cd, chrom: str, start: int, end: int) -> str | None:
    """Name of the gene in the middle of the view (overlapping the centre, else the nearest TSS)."""
    if cd.genes is None:
        return None
    g = cd.genes.genes
    g = g[g["chrom"].astype(str) == str(chrom)]
    if g.empty:
        return None
    mid = (start + end) / 2
    over = g[(g["start"] <= mid) & (g["end"] >= mid)]
    pick = over if not over.empty else g
    tss = pick["tss"] if "tss" in pick else pick["start"]
    i = (tss - mid).abs().idxmin()
    name = pick.loc[i, "gene_name"] if "gene_name" in pick else i
    return str(name) if pd.notna(name) else str(i)


def ensembl_gene_url(gene: str, species: str) -> str:
    """The gene's page in the current Ensembl: stable ID directly, a name through Ensembl's search."""
    from urllib.parse import quote

    gene = str(gene).split(".")[0] if str(gene).upper().startswith("ENS") else str(gene)
    if gene.upper().startswith("ENS"):
        return f"https://www.ensembl.org/id/{gene}"
    return f"https://www.ensembl.org/{species}/Search/Results?q={quote(gene)};site=ensembl;facet_species=" \
           f"{quote(species.replace('_', ' '))}"


def go_options(cd, genome, have: list[str], only: bool) -> list[str]:
    """Gene names for the Go to box ('Sox9  ·  11'), genes on chromosomes with data first."""
    if cd.genes is None:
        return []
    g = cd.genes.genes[["gene_name", "chrom"]].dropna().astype(str).drop_duplicates("gene_name")
    on = g["chrom"].isin(set(have)) if have else pd.Series(True, index=g.index)
    if only:
        g, on = g[on], on[on]
    g = g.assign(_on=~on.to_numpy()).sort_values(["_on", "gene_name"])
    return [f"{n}{GO_SEP}{genome.show.get(c, c)}" for n, c in zip(g["gene_name"], g["chrom"], strict=True)]


def parse_locus(text: str, cd, sizes: dict[str, int], back: dict[str, str] | None = None) -> tuple[str, int, int] | None:
    """chr:start-end (data or shown names), a gene name / id, or a peak id -> (chrom, start, end) in data names."""
    t = str(text).strip().replace(",", "")
    back = back or {}
    m = re.match(r"^([^:\s]+):(\d+)-(\d+)$", t)
    if m:
        c = back.get(m.group(1), m.group(1))
        if c in sizes:
            a, b = int(m.group(2)), int(m.group(3))
            return c, max(0, min(a, b) - 1), max(a, b)
    m = re.match(r"^([^:\s]+)$", t)
    if m and back.get(t, t) in sizes:
        c = back.get(t, t)
        return c, 0, sizes[c]
    if cd.consensus is not None and t in cd.consensus.index:
        r = cd.consensus.loc[t]
        pad = max(2000, int(r["end"] - r["start"]))
        return str(r["chrom"]), max(0, int(r["start"]) - pad), int(r["end"]) + pad
    if cd.genes is not None:
        g = cd.genes.genes
        hit = g[(g["gene_name"].astype(str).str.upper() == t.upper()) | (g.index.astype(str).str.upper() == t.upper())]
        if len(hit):
            r = hit.iloc[0]
            pad = max(3000, int((r["end"] - r["start"]) * 0.3))
            return str(r["chrom"]), max(0, int(r["start"]) - pad), int(r["end"]) + pad
    return None


# --------------------------------------------------------------------------- tracks


def _fasta(ws, cd, k: str, prepare: bool) -> tuple[Path, Path] | None:
    """The genome sequence for the browser, when a whole-genome FASTA is loaded (unpacked/indexed once)."""
    fa = cd.genome_fasta
    if not fa or not Path(fa).is_file() or TR.is_region_fasta(fa):
        return None
    cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_fasta", {})
    if fa in cache:
        return cache[fa]
    needs_work = fa.endswith(".gz") or not Path(fa + ".fai").exists()
    if needs_work and not prepare:
        return None
    res = ui.long_task("Preparing the genome sequence (only the first time)…", TR.fasta_for_browser, fa,
                       estimate=60) if needs_work else TR.fasta_for_browser(fa)
    cache[fa] = res
    return res


def _signal_tracks(ws, cd, samples, groups, colors, show, scale, rng, diff_pair, sizes) -> list[dict]:
    tracks = []

    def scale_of(t: dict, group: str) -> dict:
        if scale == SCALES[0]:
            t["autoscaleGroup"] = "all"
        elif scale == SCALES[1]:
            t["autoscaleGroup"] = f"g_{group}"
        elif scale == SCALES[3]:
            t.update({"autoscale": False, "min": float(rng[0]), "max": float(rng[1])})
        else:
            t["autoscale"] = True
        return t

    if show in ("Replicates", "Both"):
        for s in samples:
            g = groups.get(s, "")
            tracks.append(scale_of({"name": s + (f" ({g})" if g and g not in s else ""), "type": "wig",
                                    "format": "bigwig", "url": FS.url(cd.bigwigs[s]), "color": colors.get(s),
                                    "height": 50}, g))
    if show in ("Group averages", "Both"):
        for g, members in _members(samples, groups).items():
            p = _combined(ws, cd, {s: 1 / len(members) for s in members}, sizes, f"mean_{g}")
            if p is not None:
                tracks.append(scale_of({"name": f"{g} (mean of {len(members)})", "type": "wig", "format": "bigwig",
                                        "url": FS.url(p), "color": colors.get(members[0]), "height": 60}, g))
    if diff_pair:
        a, b = diff_pair
        mem = _members(list(cd.bigwigs), groups)
        if a in mem and b in mem:
            w = {s: 1 / len(mem[b]) for s in mem[b]} | {s: -1 / len(mem[a]) for s in mem[a]}
            p = _combined(ws, cd, w, sizes, f"diff_{b}_{a}")
            if p is not None:
                tracks.append({"name": f"Difference: {b} minus {a}", "type": "wig", "format": "bigwig",
                               "url": FS.url(p), "color": UP, "altColor": DOWN, "height": 60, "autoscale": True})
    return tracks


def _members(samples, groups) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in samples:
        out.setdefault(str(groups.get(s, s)), []).append(s)
    return out


def _combined(ws, cd, weights: dict[str, float], sizes, kind) -> Path | None:
    """Group average / difference bigWig over the whole genome (written once, then reused)."""
    paths = {s: cd.bigwigs[s] for s in weights if s in cd.bigwigs}
    if not paths:
        return None
    cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_combined", {})
    key = (kind, tuple(sorted(weights.items())))
    if key not in cache or not Path(cache[key]).exists():
        scale = _spike_scale(cd)
        w = {s: weights[s] * scale.get(s, 1.0) for s in paths}
        cache[key] = ui.long_task(f"Building the {kind.replace('_', ' ')} track for the whole genome (once)…",
                                  TR.combined_bigwig, paths, w, sizes, kind,
                                  25 if getattr(cd, "assay", "") == "rna" else None, estimate=20)
    return cache[key]


def _spike_scale(cd) -> dict[str, float]:
    from labseq.core import chromatin as C

    return C.signal_scale(cd) if getattr(cd, "use_spikein", False) else {}


def _feature_tracks(ws, cd, sets: dict[str, pd.DataFrame], diff, genome: Genome) -> list[dict]:
    tracks = []
    if diff is not None:
        t = diff.table
        sig = t[(t["padj"] < diff.settings.alpha) & (t["log2FoldChange"].abs() >= diff.settings.lfc_threshold)]
        reg = cd.consensus.reindex(sig.index).dropna(subset=["chrom"])
        if len(reg):
            lfc = sig["log2FoldChange"].reindex(reg.index)
            names = pd.Series([f"{i} {v:+.1f}" for i, v in lfc.items()], index=reg.index)
            cols = pd.Series(np.where(lfc > 0, UP, DOWN), index=reg.index)
            tracks.append({"name": f"Differential: {diff.label} (red up, blue down)", "type": "annotation",
                           "format": "bed", "url": FS.url(TR.bed(reg, names, cols, kind="diff")),
                           "displayMode": "EXPANDED", "height": 40, "autoHeight": True, "maxHeight": 400})
    for name, reg in sets.items():
        if len(reg):
            tracks.append({"name": name, "type": "annotation", "format": "bed", "url": FS.url(TR.bed(reg)),
                           "displayMode": "COLLAPSED", "color": "#333333", "height": 28})
    if cd.genes is not None:
        tracks.append({"name": "Genes", "type": "annotation", "format": "bed", "url": FS.url(TR.genes_bed(cd.genes)),
                       "displayMode": "EXPANDED", "color": "#1f3a93", "height": 70, "autoHeight": True, "maxHeight": 600, "order": 1e9})
    return tracks


def _extra_tracks(cd) -> tuple[list[dict], list[str]]:
    """Tracks the user added from files or the web. Returns (igv configs, notes about missing files)."""
    out, notes = [], []
    for t in getattr(cd, "extra_tracks", []):
        if not t.get("show", True):
            continue
        cfg = {k: v for k, v in t.items() if k not in ("path", "index_path", "kind", "show", "added")}
        if t.get("path"):
            p = Path(t["path"])
            if not p.exists():
                notes.append(f"'{t['name']}': file not found ({p}). Was it moved?")
                continue
            if t.get("kind") == "junctions" and not t.get("converted"):
                try:
                    cfg["url"] = FS.url(TR.junction_bed(TR.read_junctions(str(p))))
                except Exception as e:  # noqa: BLE001
                    notes.append(f"'{t['name']}' could not be read as splice junctions ({e}).")
                    continue
                cfg.update({"type": "junction", "format": "bed"})
            else:
                cfg["url"] = FS.url(p)
            if t.get("index_path"):
                ip = Path(t["index_path"])
                if ip.exists():
                    cfg["indexURL"] = FS.url(ip)
                else:
                    notes.append(f"'{t['name']}': index file not found ({ip}).")
                    continue
        out.append(cfg)
    return out, notes


_INDEX: dict[tuple, dict] = {}


def search_index(cd, genome: Genome) -> dict[str, tuple[str, int, int]]:
    """Every gene (name and ID) and peak ID -> place, in the names igv.js shows. Used by igv.js's search box
    through the local file server, so a search covers all chromosomes and answers at once (also offline)."""
    g = cd.genes.genes if cd.genes is not None else None
    key = (id(cd), 0 if g is None else len(g), 0 if cd.consensus is None else len(cd.consensus),
           tuple(sorted(genome.show.items()))[:5])
    if key in _INDEX:
        return _INDEX[key]
    idx: dict[str, tuple[str, int, int]] = {}
    if cd.consensus is not None and len(cd.consensus):
        c = cd.consensus
        for pid, ch, a, b in zip(c.index.astype(str), c["chrom"].astype(str), c["start"].astype(int),
                                 c["end"].astype(int), strict=False):
            idx[pid.upper()] = (genome.show.get(ch, ch), max(0, a - 2000), b + 2000)
    if g is not None and len(g):
        for gid, r in zip(g.index.astype(str), g[["chrom", "start", "end", "gene_name"]].itertuples(index=False),
                          strict=False):
            ch = genome.show.get(str(r.chrom), str(r.chrom))
            pad = max(1000, (int(r.end) - int(r.start)) // 10)
            loc = (ch, max(0, int(r.start) - pad), int(r.end) + pad)
            idx[gid.upper()] = loc
            idx[gid.split(".")[0].upper()] = loc
            if isinstance(r.gene_name, str) and r.gene_name:
                idx.setdefault(r.gene_name.upper(), loc)
    if len(_INDEX) > 8:
        _INDEX.clear()
    _INDEX[key] = idx
    return idx


def _no_methylation(cd, chrom: str, start: int, end: int) -> str:
    """Why the methylation tracks are empty in this window ("" when there are CpGs, or for other data)."""
    cpg = getattr(cd, "cpg", None)
    if cpg is None or not len(cpg):
        return ""
    pos = cpg.loc[cpg["chrom"].astype(str) == chrom, "pos"].to_numpy()
    if len(pos) and ((pos >= start) & (pos <= end)).any():
        return ""
    if not len(pos):
        have = list(dict.fromkeys(cpg["chrom"].astype(str)))
        return f"No methylation data on {chrom}: the files cover {', '.join(have[:6])}{'…' if len(have) > 6 else ''}."
    lo, hi = int(pos.min()), int(pos.max())
    if end < lo or start > hi:
        return (f"No methylation data here: the files cover {chrom}:{lo:,}-{hi:,}. The tracks are empty because "
                "nothing was measured, not because the DNA is unmethylated.")
    return "No CpG with reads in this window, so the methylation tracks are empty here."


def build_spec(ws, cd, genome: Genome, samples, sets, diff, show, scale, rng, diff_pair, roi) -> dict:
    groups = cd.groups().to_dict()
    colors = CP._colors(list(cd.bigwigs), groups)
    tracks = _signal_tracks(ws, cd, samples, groups, colors, show, scale, rng, diff_pair, genome.sizes)
    extra, _ = _extra_tracks(cd)
    tracks += [t for t in extra if t.get("type") in ("wig", "junction", "alignment")]
    tracks += _feature_tracks(ws, cd, sets, diff, genome)
    tracks += [t for t in extra if t.get("type") not in ("wig", "junction", "alignment")]
    spec = {"reference": genome.reference, "tracks": tracks,
            "options": {"search": {"url": FS.search_url(search_index(cd, genome)), "coords": 0}}}
    if roi:
        spec["roi"] = roi
    return spec


# --------------------------------------------------------------------------- page


class ChromBrowser(Module):
    rna = False  # the RNA-seq browser (labseq.modules.rna_browser) has no peaks

    def render(self, ws: Workspace) -> None:
        st.title(f"Genome browser: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        self._show(ws, cd)

    def _show(self, ws: Workspace, cd) -> None:
        sizes = chrom_sizes(cd)
        if not sizes:
            ui.note("The genome browser needs bigWigs, peaks, gene models or a built-in genome (Import page) to "
                    "know the chromosomes.")
            return
        k = CU.key(ws, "gb")
        seq_on = st.session_state.get(f"{k}_seq", False)
        fasta = _fasta(ws, cd, k, prepare=seq_on)
        genome = Genome(cd, sizes, fasta)
        cur = self._navigation(ws, cd, k, genome)
        chrom, start, end = cur
        opts = self._track_options(ws, cd, k, genome)
        if opts is None:
            return
        samples, sets, diff, show, scale, rng, diff_pair, roi = opts
        # Progress bars of slow track builds go in a fixed slot, so the viewer keeps its place on the page
        # (otherwise Streamlit treats it as a new element and the viewer can disappear).
        with st.container(key=f"{k}_work"):
            try:
                spec = build_spec(ws, cd, genome, samples, sets, diff, show, scale, rng, diff_pair, roi)
                if getattr(self, "_rna_extra", None):
                    n_sig = sum(1 for t in spec["tracks"] if t.get("type") == "wig")
                    spec["tracks"][n_sig:n_sig] = self._rna_extra
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what="The tracks could not be prepared")
                return
        nav = st.session_state[f"{k}_nav"]
        value = _component()(spec=spec, nav=nav, key=f"{k}_igv", default=None)
        self._from_igv(value, k, cd, genome)
        _, notes = _extra_tracks(cd)
        for n in notes:
            st.caption(f":material/info: {n}")
        gap = _no_methylation(cd, chrom, start, end)
        if gap:
            st.info(gap, icon=":material/info:")
        st.caption("Drag to move, scroll or + / − to zoom, type a gene in igv's search box (all chromosomes), "
                   "choose **All** for the whole genome. Click a feature for details; the camera icon saves SVG/PNG.")
        self._tools(ws, cd, k, genome, chrom, start, end, samples, sets, diff, show, scale)
        self._context(ws, cd, chrom, start, end, diff)

    # ------------------------------------------------------------------ navigation
    def _navigation(self, ws, cd, k, genome: Genome) -> tuple[str, int, int]:
        cur_key, nav_key = f"{k}_cur", f"{k}_nav"
        sizes = genome.sizes
        if cur_key not in st.session_state:
            st.session_state[cur_key] = parse_locus(self._default_locus(cd, sizes, ws), cd, sizes)
        goto = st.session_state.pop("gb_goto", None)
        if goto:
            p = parse_locus(goto, cd, sizes, genome.back)
            if p:
                self._jump(k, p, genome)
        if nav_key not in st.session_state:
            self._jump(k, st.session_state[cur_key], genome)

        def go():
            t = st.session_state.get(f"{k}_go")
            if not t:
                return
            name = str(t).split(GO_SEP)[0].strip()
            p = parse_locus(name, cd, sizes, genome.back)
            if p is None:
                st.session_state[f"{k}_notfound"] = name
            else:
                self._jump(k, p, genome)
            st.session_state[f"{k}_go"] = None

        def shift(f: float, zoom: float = 1.0):
            c, s, e = st.session_state[cur_key]
            w = e - s
            mid = (s + e) / 2 + f * w
            nw = max(50, w * zoom)
            self._jump(k, (c, max(0, int(mid - nw / 2)), min(sizes.get(c, int(mid + nw)), int(mid + nw / 2))), genome)

        have = data_chroms(cd)
        partial = cd.genes is not None and bool(have) and len(have) < len(sizes)
        only = bool(st.session_state.get(f"{k}_only_data", True)) if partial else False
        c = st.columns([5, 0.7, 0.7, 1, 1, 1], vertical_alignment="bottom")
        c[0].selectbox("Go to: gene, peak, chromosome or chr:start-end", go_options(cd, genome, have, only),
                       index=None, key=f"{k}_go", on_change=go, accept_new_options=True,
                       placeholder="Type a gene, a peak ID, a chromosome (11) or 11:1,000,000-1,200,000",
                       help="Pick a gene from the list or type anything and press Enter: a gene name or ID (all "
                            "chromosomes), a peak ID (peak_12), a chromosome (2) or coordinates (2:10,000-20,000). "
                            "The chromosome list and search box inside the viewer work too.")
        c[1].button("◀", key=f"{k}_left", on_click=shift, args=(-0.5,), width="stretch", help="Move left")
        c[2].button("▶", key=f"{k}_right", on_click=shift, args=(0.5,), width="stretch", help="Move right")
        c[3].button("Zoom out", key=f"{k}_out", on_click=shift, args=(0, 3.0), width="stretch")
        chrom, start, end = st.session_state[cur_key]
        build = cd.genome_build
        if build in GN.UCSC_DB:
            ucsc_c = GN.rename_to(list(GN.sizes(build)), [chrom]).get(chrom, chrom)
            c[4].link_button("UCSC", f"https://genome.ucsc.edu/cgi-bin/hgTracks?db={GN.UCSC_DB[build]}&position="
                                     f"{ucsc_c}:{start + 1}-{end}", width="stretch", help="This place in the UCSC "
                                     "Genome Browser (opens a web page)")
            ens_c = re.sub(r"^chr", "", chrom)
            ens_c = {"M": "MT", "Mito": "Mito"}.get(ens_c, ens_c)
            if build in GN.ENSEMBL_NO_COORDS:
                g = centre_gene(cd, chrom, start, end)
                c[5].link_button("Ensembl", ensembl_gene_url(g, GN.ENSEMBL[build]) if g else
                                 f"https://www.ensembl.org/{GN.ENSEMBL[build]}/Info/Index", width="stretch",
                                 help=(f"{g} in Ensembl. " if g else "") + f"Ensembl no longer shows {build} "
                                 "coordinates, so this opens the gene in the middle of the view in the current "
                                 "Ensembl (opens a web page).")
            else:
                c[5].link_button("Ensembl", f"https://www.ensembl.org/{GN.ENSEMBL[build]}/Location/View?r="
                                            f"{ens_c}:{start + 1}-{end}", width="stretch",
                                 help="This place in Ensembl (opens a web page)")
        info = st.columns([3, 2], vertical_alignment="center")
        info[0].caption(f"Showing **{genome.shown(chrom, start, end)}** ({(end - start) / 1000:,.1f} kb)")
        if partial:
            shown = ", ".join(genome.show.get(x, x) for x in have[:6]) + ("…" if len(have) > 6 else "")
            info[1].toggle(f"List genes on {shown} only", True, key=f"{k}_only_data",
                           help="Your data covers only part of the genome. Genes elsewhere can still be typed: the "
                                "viewer moves there, but there is no data to show.")
            if chrom not in have:
                st.info(f"Your data has nothing on {genome.show.get(chrom, chrom)}: it covers {shown}. The genome "
                        "and gene models are shown, the tracks are empty here.", icon=":material/info:")
        nf = st.session_state.pop(f"{k}_notfound", None)
        if nf:
            st.warning(f"'{nf}' was not found. Use a gene name, a peak ID, a chromosome or chr:start-end.",
                       icon=":material/info:")
        return chrom, start, end

    @staticmethod
    def _jump(k: str, p: tuple[str, int, int], genome: Genome) -> None:
        st.session_state[f"{k}_cur"] = p
        nav = st.session_state.get(f"{k}_nav", {"n": 0})
        st.session_state[f"{k}_nav"] = {"locus": genome.shown(*p), "n": int(nav["n"]) + 1}

    @staticmethod
    def _from_igv(value, k: str, cd, genome: Genome) -> None:
        """igv.js reports where the view is: keep it for the tables, bookmarks and figures below."""
        if not isinstance(value, dict) or not value.get("locus"):
            return
        if value.get("locus") == st.session_state.get(f"{k}_seen"):
            return
        st.session_state[f"{k}_seen"] = value["locus"]
        if str(value["locus"]).lower() == "all":
            return
        p = parse_locus(value["locus"], cd, genome.sizes, genome.back)
        if p and p != st.session_state.get(f"{k}_cur"):
            st.session_state[f"{k}_cur"] = p
            st.session_state[f"{k}_nav"]["locus"] = value["locus"]
            st.rerun()

    @staticmethod
    def _default_locus(cd, sizes, ws=None) -> str:
        if cd.consensus is not None and len(cd.consensus):
            r = cd.consensus.iloc[len(cd.consensus) // 3]
            return f"{r['chrom']}:{max(1, int(r['start']) - 5000)}-{int(r['end']) + 5000}"
        # no peaks (RNA-seq): open where the data are, at the most changed gene there if there is a comparison
        data: list[str] = []
        for p in list(cd.bigwigs.values())[:1]:
            try:
                data = [c for c in SG.chroms(p) if c in sizes]
            except Exception:  # noqa: BLE001
                data = []
        if data and cd.genes is not None:
            g = cd.genes.genes
            g = g[g["chrom"].isin(data)]
            if len(g):
                pick = g.iloc[0]
                if ws is not None:
                    for res in ws.store("de").values():
                        t = res.table.dropna(subset=["padj"]).sort_values("padj")
                        names = set(g["gene_name"].astype(str))
                        hit = next((n for n in t.get("gene_name", t.index).astype(str) if n in names), None)
                        if hit:
                            pick = g[g["gene_name"].astype(str) == hit].iloc[0]
                            break
                pad = max(2000, int((pick["end"] - pick["start"]) * 0.2))
                return f"{pick['chrom']}:{max(1, int(pick['start']) - pad)}-{int(pick['end']) + pad}"
        if data:
            return f"{data[0]}:1-{min(sizes[data[0]], 20000)}"
        c, n = next(iter(sizes.items()))
        return f"{c}:1-{min(n, 20000)}"

    # ------------------------------------------------------------------ track options
    def _track_options(self, ws, cd, k, genome: Genome):
        groups = cd.groups().to_dict()
        with st.expander("Tracks and scale", icon=":material/tune:"):
            c = st.columns([3, 2])
            samples = c[0].multiselect("Signal (bigWigs)", list(cd.bigwigs), default=list(cd.bigwigs)[:8],
                                       key=f"{k}_samples")
            show = c[1].segmented_control("Show", SHOW, default="Replicates", key=f"{k}_show",
                                          help="Group averages: one mean track per group (built once for the whole "
                                               "genome); Both: averages and replicates.") or "Replicates"
            c = st.columns([2, 1, 1, 2])
            scale = c[0].selectbox("Y-axis scale", SCALES, key=f"{k}_scale",
                                   help="Conditions are only comparable when their tracks share the y-axis.")
            rng = (0.0, 10.0)
            if scale == SCALES[3]:
                rng = (c[1].number_input("min", value=0.0, key=f"{k}_ymin"),
                       c[2].number_input("max", value=10.0, key=f"{k}_ymax"))
            levels = list(dict.fromkeys(str(groups.get(s, s)) for s in cd.bigwigs if s in groups))
            pairs = ["None"] + [f"{b} minus {a}" for a in levels for b in levels if a != b]
            dp = c[3].selectbox("Difference track", pairs, key=f"{k}_diff",
                                help="Mean of one group minus mean of the other, red above zero and blue below.")
            diff_pair = None
            if dp != "None":
                b, a = dp.split(" minus ")
                diff_pair = (a, b)
            sets_all = {} if self.rna else CU.peak_sets(ws)
            diff, show_sets = None, []
            if not self.rna:
                dflt = [n for n in sets_all if n.startswith("Peaks of ")][:4] or [CU.ALL_PEAKS]
                c = st.columns([3, 2])
                show_sets = c[0].multiselect("Peak tracks", list(sets_all),
                                             default=[d for d in dflt if d in sets_all], key=f"{k}_sets")
                de_store = CU.store(ws, "cde")
                de_name = c[1].selectbox("Differential peaks", ["None", *de_store], index=1 if de_store else 0,
                                         key=f"{k}_de")
                diff = de_store.get(de_name) if de_name != "None" else None
            rna_extra = self._rna_options(ws, cd, k)
            seq_ok = bool(cd.genome_fasta) and Path(cd.genome_fasta).is_file() and not TR.is_region_fasta(
                cd.genome_fasta)
            st.toggle("DNA sequence (from the genome FASTA)", key=f"{k}_seq", disabled=not seq_ok,
                      help="Shows the bases when zoomed in. Needs the genome FASTA (Import page); a .gz file is "
                           "unpacked once." if seq_ok else "Add the whole-genome FASTA on the Import page to see "
                                                               "the DNA sequence.")
        roi = self._highlights(ws, cd, k, diff, genome)
        self._rna_extra = rna_extra
        return samples, {n: sets_all[n] for n in show_sets}, diff, show, scale, rng, diff_pair, roi

    def _rna_options(self, ws, cd, k) -> list[dict]:
        """On ChIP / ATAC browsers: RNA-seq coverage of the same genome as extra tracks (group means)."""
        from labseq.core import rnatracks as RT

        rt = RT.get(ws)
        if self.rna or rt is None or not rt.bigwigs:
            return []
        if rt.genome_build and cd.genome_build and rt.genome_build != cd.genome_build:
            st.caption(f"RNA-seq tracks are on {rt.genome_build}, this data on {cd.genome_build}: not shown.")
            return []
        mode = st.segmented_control("RNA-seq coverage", ["Off", "Group means", "Samples"], default="Off",
                                    key=f"{k}_rna", help="The RNA-seq bigWigs (Genome browser of RNA-seq) drawn "
                                                         "under this signal.") or "Off"
        if mode == "Off":
            return []
        groups = rt.groups().to_dict()
        colors = CP._colors(list(rt.bigwigs), groups)
        out = []
        if mode == "Samples":
            for s_, p in rt.bigwigs.items():
                out.append({"name": f"RNA {s_}", "type": "wig", "format": "bigwig", "url": FS.url(p),
                            "color": colors.get(s_), "height": 45, "autoscaleGroup": "rna"})
        else:
            for g, members in _members(list(rt.bigwigs), groups).items():
                paths = {s_: rt.bigwigs[s_] for s_ in members}
                cache = ws.cache.setdefault("rna_combined", {})
                key = (g, tuple(sorted(paths.items())))
                if key not in cache or not Path(cache[key]).exists():
                    sizes = chrom_sizes(rt)
                    cache[key] = ui.long_task(f"Building the RNA-seq mean track of {g} (once)…", TR.combined_bigwig,
                                              paths, {s_: 1 / len(paths) for s_ in paths}, sizes, f"rna_mean_{g}",
                                              25, estimate=30)
                out.append({"name": f"RNA {g} (mean of {len(members)})", "type": "wig", "format": "bigwig",
                            "url": FS.url(cache[key]), "color": colors.get(members[0]), "height": 55,
                            "autoscaleGroup": "rna"})
        return out

    def _highlights(self, ws, cd, k, diff, genome: Genome) -> list[dict]:
        roi: list[dict] = []
        with st.expander("Highlights", icon=":material/highlight:"):
            c = st.columns(3)
            if c[0].toggle("Shade differential peaks", key=f"{k}_hl_diff", disabled=diff is None):
                t = diff.table
                sig = t[(t["padj"] < diff.settings.alpha) & (t["log2FoldChange"].abs() >= diff.settings.lfc_threshold)]
                reg = cd.consensus.reindex(sig.index).dropna(subset=["chrom"])
                for color, sub in ((UP, reg[sig["log2FoldChange"].reindex(reg.index) > 0]),
                                   (DOWN, reg[sig["log2FoldChange"].reindex(reg.index) < 0])):
                    if len(sub):
                        roi.append({"name": "Differential peaks", "color": color + "33",
                                    "features": [{"chr": genome.show.get(str(r.chrom), str(r.chrom)),
                                                  "start": int(r.start), "end": int(r.end)}
                                                 for r in sub.head(5000).itertuples()]})
            motif = self._motif_choice(ws, cd, c[1], k)
            if motif is not None:
                sites = self._motif_sites(ws, cd, motif)
                if len(sites):
                    roi.append({"name": f"{motif.label} sites", "color": "#8e44ad55",
                                "features": [{"chr": genome.show.get(r.chrom, r.chrom), "start": int(r.start),
                                              "end": int(r.end)} for r in sites.head(20000).itertuples()]})
                    c[1].caption(f"{len(sites):,} sites in the consensus peaks.")
            custom = c[2].text_area("Your regions (one chr:start-end per line)", key=f"{k}_hl_custom", height=80)
            feats = []
            for ln in custom.splitlines():
                p = parse_locus(ln, cd, genome.sizes, genome.back) if ln.strip() else None
                if p:
                    feats.append({"chr": genome.show.get(p[0], p[0]), "start": p[1], "end": p[2]})
            if feats:
                roi.append({"name": "My regions", "color": "#f1c40f55", "features": feats})
        return roi

    @staticmethod
    def _motif_choice(ws, cd, col, k):
        from labseq.analysis import motifs as MO

        if not cd.genome_fasta or cd.consensus is None:
            col.caption("Motif sites need a genome FASTA (Import page).")
            return None
        tax = "fungi" if (cd.genome_build == "sacCer3") else "vertebrates" if cd.genome_build else None
        ms = MO.motifs_for(tax) if tax else MO.motifs_for()
        names = {m.label: m for m in ms}
        pick = col.selectbox("Shade sites of a motif", ["None", *sorted(names)], key=f"{k}_hl_motif")
        return names.get(pick)

    @staticmethod
    def _motif_sites(ws, cd, motif):
        from labseq.analysis import motifs as MO

        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_sites", {})
        if motif.id not in cache:
            src = ws.cache.get(f"chrom_{CU.dsid(ws)}_seqsrc")
            if src is None or getattr(src, "path", None) != cd.genome_fasta:
                src = MO.Sequences(cd.genome_fasta)
                ws.cache[f"chrom_{CU.dsid(ws)}_seqsrc"] = src
            cache[motif.id] = MO.motif_sites(src, cd.consensus, motif, 0.85, width=None)
        return cache[motif.id]

    # ------------------------------------------------------------------ tools below the browser
    def _tools(self, ws, cd, k, genome, chrom, start, end, samples, sets, diff, show, scale) -> None:
        names = ["Add tracks", "Bookmarks", "Figure of this view", "Sashimi (RNA splicing)"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Add tracks"], ui.guarded("Add tracks"):
            self._add_tracks(ws, cd, k, genome)
        with tabs["Bookmarks"], ui.guarded("Bookmarks"):
            self._bookmarks(ws, cd, k, genome, chrom, start, end, samples, sets, show)
        with tabs["Figure of this view"], ui.guarded("Figure of this view"):
            self._figure(ws, cd, k, chrom, start, end, samples, sets, diff, show, scale)
        with tabs["Sashimi (RNA splicing)"], ui.guarded("Sashimi"):
            self._sashimi(ws, cd, k, chrom, start, end)

    def _add_tracks(self, ws, cd, k, genome) -> None:
        st.caption("Add any downloaded file as an extra track: bigWig / bedGraph signal, BED / narrowPeak / "
                   "broadPeak peaks, BAM (with its .bai index) reads, STAR SJ.out.tab splice junctions, GTF / GFF "
                   "genes, VCF variants. Files are read where they are and saved with the project.")
        src = st.segmented_control("Source", ["File on this computer", "Upload", "Web address", "ENCODE",
                                              "Standard annotations"], default="File on this computer",
                                   key=f"{k}_add_src")
        if src == "File on this computer":
            c = st.columns([4, 1])
            path = c[0].text_input("Path to the file", key=f"{k}_add_path",
                                   placeholder="/Users/me/Downloads/H3K27ac_K562.bigWig")
            from labseq.project import can_pick_folder, pick_file

            def browse():
                p = pick_file()
                if p:
                    st.session_state[f"{k}_add_path"] = p

            c[1].button("Browse…", key=f"{k}_add_browse", on_click=browse, disabled=not can_pick_folder(),
                        width="stretch")
            if path and st.button("Add track", key=f"{k}_add_go", type="primary", icon=":material/add:"):
                self._add_file(ws, cd, path.strip().strip('"'))
        elif src == "Upload":
            st.caption("For small files (peaks, junctions, bedGraph). Large bigWig or BAM files: use *File on this "
                       "computer*, so they are not copied.")
            up = st.file_uploader("File", key=f"{k}_add_up")
            if up is not None and st.button("Add track", key=f"{k}_add_up_go", type="primary"):
                from labseq.paths import user_dir

                d = user_dir() / "tracks"
                d.mkdir(parents=True, exist_ok=True)
                dest = d / up.name
                dest.write_bytes(up.getvalue())
                self._add_file(ws, cd, str(dest))
        elif src == "Web address":
            url = st.text_input("Address of a bigWig, bigBed, BAM, BED… (GEO, ChIP-Atlas, a collaborator, a track "
                                "hub file)", key=f"{k}_add_url")
            idx = st.text_input("Index address (only for BAM / indexed files)", key=f"{k}_add_url_idx")
            if url and st.button("Add track", key=f"{k}_add_url_go", type="primary"):
                fmt, kind = EN.guess_format(url)
                cfg = self._cfg(Path(url.split("?")[0]).name, fmt, kind)
                cfg["url"] = url.strip()
                if idx:
                    cfg["indexURL"] = idx.strip()
                self._store_track(cd, cfg)
        elif src == "ENCODE":
            self._encode(ws, cd, k)
        else:
            build = cd.genome_build
            for name, per in EN.PRESETS.items():
                c = st.columns([4, 1])
                c[0].markdown(f"**{name}**" + ("" if build in per else f" · for {', '.join(per)} only"))
                if c[1].button("Add", key=f"{k}_preset_{ui.slug(name)}", disabled=build not in per, width="stretch"):
                    try:
                        with st.spinner("Downloading…"):
                            cfg = EN.preset_track(name, build)
                        self._store_track(cd, cfg)
                    except (EN.OfflineError, ValueError) as e:
                        ui.problem(str(e), what=f"'{name}' could not be added")
            if not build:
                st.caption("Choose the genome (Import page) to use standard annotations.")
        self._track_list(cd, k)

    @staticmethod
    def _cfg(name: str, fmt: str, kind: str) -> dict:
        base = {"name": name, "format": fmt}
        if kind == "signal":
            return base | {"type": "wig", "color": "#555555", "height": 50, "autoscale": True}
        if kind == "alignment":
            return base | {"type": "alignment", "height": 300, "showCoverage": True}
        if kind == "junctions":
            return base | {"type": "junction", "height": 60}
        if kind == "variant":
            return base | {"type": "variant", "height": 40}
        return base | {"type": "annotation", "displayMode": "COLLAPSED", "height": 35}

    def _add_file(self, ws, cd, path: str) -> None:
        p = Path(path).expanduser()
        if not p.is_file():
            st.warning(f"File not found: {p}", icon=":material/info:")
            return
        fmt, kind = EN.guess_format(p.name)
        cfg = self._cfg(p.name, fmt, kind) | {"path": str(p), "kind": kind}
        if kind == "alignment":
            for cand in (Path(str(p) + ".bai"), p.with_suffix(".bai"), Path(str(p) + ".crai")):
                if cand.exists():
                    cfg["index_path"] = str(cand)
                    break
            else:
                st.warning("A BAM file needs its index (.bam.bai) next to it. Create it with `samtools index`.",
                           icon=":material/info:")
                return
        self._store_track(cd, cfg)

    @staticmethod
    def _store_track(cd, cfg: dict) -> None:
        cfg.setdefault("show", True)
        names = {t["name"] for t in cd.extra_tracks}
        base, n = cfg["name"], 2
        while cfg["name"] in names:
            cfg["name"] = f"{base} ({n})"
            n += 1
        cd.extra_tracks.append(cfg)
        st.toast(f"Added '{cfg['name']}'.", icon=":material/check:")

    @staticmethod
    def _track_list(cd, k) -> None:
        if not cd.extra_tracks:
            return
        st.markdown("**Added tracks**")
        for i, t in enumerate(list(cd.extra_tracks)):
            c = st.columns([4, 1, 1])
            where = t.get("path") or t.get("url", "")
            c[0].markdown(f"{t['name']}  \n:gray[{where[:90]}]")
            t["show"] = c[1].toggle("Show", t.get("show", True), key=f"{k}_xt_show_{i}")
            if c[2].button("Remove", key=f"{k}_xt_rm_{i}", width="stretch"):
                cd.extra_tracks.pop(i)
                st.rerun()

    def _encode(self, ws, cd, k) -> None:
        build = cd.genome_build
        if build not in EN.ASSEMBLY:
            ui.note("ENCODE has human (hg38) and mouse (mm10) data. Choose one of those genomes on the Import page "
                    "to search it.")
            return
        c = st.columns([2, 2, 2, 1])
        assay = c[0].selectbox("Assay", list(EN.ASSAYS), key=f"{k}_enc_assay")
        target = c[1].text_input("Mark or factor", "H3K27ac" if "Histone" in assay else ("CTCF" if "CTCF" in assay
                                                                                           else ""),
                                 key=f"{k}_enc_target")
        bio = c[2].text_input("Cell type or tissue", key=f"{k}_enc_bio", placeholder="e.g. K562, liver, HepG2")
        kind = c[3].selectbox("Files", ["signal", "peaks"], key=f"{k}_enc_kind")
        if st.button("Search ENCODE", key=f"{k}_enc_go", icon=":material/search:"):
            try:
                with st.spinner("Searching ENCODE…"):
                    st.session_state[f"{k}_enc_res"] = EN.search(build, assay, target, bio, kind)
            except (EN.OfflineError, ValueError) as e:
                ui.problem(str(e), what="ENCODE could not be searched")
        res = st.session_state.get(f"{k}_enc_res")
        if res is None:
            return
        if not len(res):
            st.info("Nothing found. Try another cell type spelling, or leave a box empty.", icon=":material/info:")
            return
        ev = st.dataframe(res.drop(columns=["url"]), hide_index=True, on_select="rerun", selection_mode="multi-row",
                          key=f"{k}_enc_tbl", width="stretch")
        rows = ev.selection.rows if ev and ev.selection else []
        if rows and st.button(f"Add {len(rows)} track(s)", key=f"{k}_enc_add", type="primary"):
            for r in rows:
                row = res.iloc[r]
                fmt, kd = ("bigwig", "signal") if row["format"].lower() == "bigwig" else ("bigbed", "annotation")
                cfg = self._cfg(f"ENCODE {row['name']} {row['accession']}", fmt, kd)
                cfg["url"] = row["url"]
                self._store_track(cd, cfg)

    # ------------------------------------------------------------------ bookmarks
    def _bookmarks(self, ws, cd, k, genome, chrom, start, end, samples, sets, show) -> None:
        marks = CU.store(ws, "bookmarks")
        c = st.columns([3, 1])
        here = f"{chrom}:{start + 1:,}-{end:,}"
        name = c[0].text_input("Name", key=f"{k}_bm_name", placeholder=here)
        if c[1].button("Save this place", key=f"{k}_bm_add", icon=":material/bookmark_add:", width="stretch"):
            marks[name.strip() or here] = (chrom, start, end)
            st.rerun()
        if not marks:
            st.caption("Save interesting places to come back to them and export them together as one figure.")
            return
        for i, (n, (c_, s_, e_)) in enumerate(list(marks.items())):
            cc = st.columns([4, 1, 1])
            cc[0].markdown(f"**{n}** · {genome.show.get(c_, c_)}:{s_ + 1:,}-{e_:,}")
            if cc[1].button("Go", key=f"{k}_bm_go_{i}", width="stretch"):
                self._jump(k, (c_, s_, e_), genome)
                st.rerun()
            if cc[2].button("Remove", key=f"{k}_bm_rm_{i}", width="stretch"):
                marks.pop(n)
                st.rerun()
        if samples:
            groups = cd.groups().to_dict()
            panels = []
            for n, (c_, s_, e_) in marks.items():
                win = self._signal_window(ws, cd, samples, c_, s_, e_, show, groups)
                panels.append((n, c_, s_, e_, win))
            pk = {n: r for n, r in sets.items()}
            ui.figure(ws, f"{k}_bm_fig", CP.track_panels(panels, pk, cd.genes, groups, genome.show),
                      lambda: CP.s_track_panels(panels, pk, cd.genes, groups, genome.show),
                      section=SECTION, title="Bookmarked regions")

    # ------------------------------------------------------------------ figure
    @staticmethod
    def _signal_window(ws, cd, samples, chrom, start, end, show, groups, bins: int = 600) -> pd.DataFrame:
        scale = _spike_scale(cd)
        win = SG.window({s: cd.bigwigs[s] for s in samples}, chrom, start, end, bins)
        for s in win.columns:
            win[s] = win[s] * scale.get(s, 1.0)
        if show == "Replicates":
            return win
        means = pd.DataFrame({g: win[m].mean(axis=1) for g, m in _members(samples, groups).items()})
        means.columns = [f"{g} (mean)" for g in means.columns]
        return means if show == "Group averages" else pd.concat([win, means], axis=1)

    def _figure(self, ws, cd, k, chrom, start, end, samples, sets, diff, show, scale) -> None:
        if not samples:
            st.caption("Pick signal tracks above to draw a figure.")
            return
        groups = cd.groups().to_dict()
        win = self._signal_window(ws, cd, samples, chrom, start, end, show, groups)
        g2 = dict(groups) | {c: c.replace(" (mean)", "") for c in win.columns if c.endswith(" (mean)")}
        pk = dict(sets)
        hl = []
        if diff is not None:
            t = diff.table
            sig = t[(t["padj"] < diff.settings.alpha) & (t["log2FoldChange"].abs() >= diff.settings.lfc_threshold)]
            reg = cd.consensus.reindex(sig.index).dropna(subset=["chrom"])
            reg = reg[(reg["chrom"].astype(str) == chrom) & (reg["end"] > start) & (reg["start"] < end)]
            hl = [(int(r.start), int(r.end), UP if sig.loc[i, "log2FoldChange"] > 0 else DOWN)
                  for i, r in zip(reg.index, reg.itertuples(), strict=True)]
        c = st.columns(3)
        shared = c[0].toggle("Same y-scale", scale != SCALES[2], key=f"{k}_fig_shared")
        bar = c[1].toggle("Scale bar instead of axis", True, key=f"{k}_fig_bar")
        shade = c[2].toggle("Shade differential peaks", bool(hl), key=f"{k}_fig_hl", disabled=not hl)
        title = f"{GN.display_names([chrom]).get(chrom, chrom)}:{start + 1:,}-{end:,}"
        args = dict(peaks=pk, genes=cd.genes, groups=g2, shared_scale=shared, title=title,
                    highlights=hl if shade else None, scale_bar=bar)
        ui.figure(ws, f"{k}_fig", CP.tracks(win, chrom, start, end, **args),
                  lambda: CP.s_tracks(win, chrom, start, end, **args), section=SECTION, title=f"Tracks {title}")
        st.caption("Sizes, fonts and journal widths: open this figure in the Figure studio.")

    # ------------------------------------------------------------------ sashimi
    def _sashimi(self, ws, cd, k, chrom, start, end) -> None:
        junc = [t for t in cd.extra_tracks if t.get("kind") == "junctions" and t.get("path")]
        cov = [t for t in cd.extra_tracks if t.get("kind") == "signal" and t.get("path")]
        if self.rna:  # the RNA-seq samples' own coverage, in the junction files' order
            own = [{"name": s_, "path": p} for s_, p in cd.bigwigs.items()]
            by_sample = {t.get("sample"): t for t in junc}
            cov = [next(c for c in own if c["name"] == s_) for s_ in by_sample if s_ in cd.bigwigs] + \
                [c for c in own if c["name"] not in by_sample] + cov
        if not junc:
            st.info("Add RNA-seq splice junctions: STAR `*.SJ.out.tab` files from nf-core/rnaseq (star_salmon/log/), "
                    "on the RNA-seq Genome browser (*RNA-seq tracks*) or under *Add tracks*.", icon=":material/info:")
            return
        c = st.columns(3)
        jsel = c[0].multiselect("Junction files", [t["name"] for t in junc], default=[t["name"] for t in junc][:4],
                                key=f"{k}_sj")
        csel = c[1].multiselect("Coverage (bigWig, same order)", [t["name"] for t in cov],
                                default=[t["name"] for t in cov][:len(jsel)], key=f"{k}_sjcov")
        minr = c[2].number_input("Hide junctions with fewer reads than", 1, 1000, 3, key=f"{k}_sjmin")
        rows = []
        for i, jn in enumerate(jsel):
            jt = next(t for t in junc if t["name"] == jn)
            j = TR.read_junctions(jt["path"])
            j = j[(j["chrom"] == chrom) & (j["start"] >= start) & (j["end"] <= end) & (j["reads"] >= minr)]
            covp = next((t["path"] for t in cov if t["name"] == csel[i]), None) if i < len(csel) else None
            cv = SG.window({jn: covp}, chrom, start, end, 600)[jn] if covp else None
            rows.append((jn, cv, j))
        if rows:
            ui.figure(ws, f"{k}_sashimi", CP.sashimi(rows, chrom, start, end, cd.genes),
                      lambda: CP.s_sashimi(rows, chrom, start, end, cd.genes), section=SECTION,
                      title=f"Sashimi {chrom}:{start + 1:,}-{end:,}")

    # ------------------------------------------------------------------ context
    @staticmethod
    def _context(ws, cd, chrom, start, end, diff) -> None:
        """Genes in view with their RNA-seq change, peaks in view with their differential result."""
        cols = st.columns(2)
        if cd.genes is not None:
            g = cd.genes.genes
            gsub = g[(g["chrom"] == chrom) & (g["end"] > start) & (g["start"] < end)]
            if len(gsub):
                rows = []
                for _gid, r in gsub.head(15).iterrows():
                    row = {"gene": r["gene_name"], "strand": r["strand"]}
                    for name, res in list(ws.store("de").items())[:3]:  # RNA-seq results, matched by symbol
                        t = res.table
                        hit = t[t["gene_name"].astype(str).str.upper() == str(r["gene_name"]).upper()]
                        if len(hit):
                            row[f"RNA log2FC {name}"] = round(float(hit["log2FoldChange"].iloc[0]), 2)
                    rows.append(row)
                cols[0].markdown("**Genes in view**")
                cols[0].dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if cd.consensus is not None:
            c = cd.consensus
            psub = c[(c["chrom"].astype(str) == chrom) & (c["end"] > start) & (c["start"] < end)]
            if len(psub):
                t = psub[["start", "end"] + [x for x in ("nearest_gene", "feature") if x in psub]].copy()
                if diff is not None:
                    t["log2FC"] = diff.table["log2FoldChange"].reindex(t.index).round(2)
                    t["padj"] = diff.table["padj"].reindex(t.index)
                cols[1].markdown(f"**Peaks in view** ({len(psub)})")
                cols[1].dataframe(t.head(30), width="stretch", column_config={
                    "padj": st.column_config.NumberColumn(format="%.2e")})
        if not ws.store("de"):
            st.caption("Load RNA-seq data and run a comparison to see each gene's expression change here.")


MODULE = ChromBrowser(
    id="chrom_browser",
    name="Genome browser",
    category="Annotation & signal",
    description="igv.js genome browser (offline): whole-genome bigWig tracks by group, averages, differences, "
                "peaks, genes, sequence, your own and ENCODE tracks, bookmarks, sashimi.",
    icon=":material/genetics:",
    requires=("chrom",),
    order=60,
    assays=(*CHROM_ASSAYS, "meth"),
)
