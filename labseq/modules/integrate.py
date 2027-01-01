"""Integrate: combine 2-3 datasets (RNA-seq and/or chromatin: ATAC, ChIP marks, CUT&RUN) of one experiment.

Setup in three steps (choose datasets, checks, settings), then: Overlaps, FC vs FC, Profiles, Gene cards, Summary,
TF network, Activator / repressor (BETA), Enhancer-gene links and Chromatin states."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import integrate_plots as IP
from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq import ui
from labseq.analysis import integrate as IG
from labseq.core import genomes as GN
from labseq.core import methylation as ME
from labseq.core.chromatin import ASSAY_SHORT
from labseq.core.registry import ALL_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Integration"
MAX_PICKS = 4  # e.g. RNA-seq + ATAC-seq + a ChIP-seq mark + DNA methylation


# --------------------------------------------------------------------------- data sources


@dataclass
class Source:
    key: str  # "rna" or a chromatin dataset id
    kind: str  # "rna" or the assay
    label: str
    results: dict  # comparison name -> DEResult
    cd: Any = None
    n_samples: int = 0
    genome: str = ""  # organism / build shown on the card


def sources(ws: Workspace) -> dict[str, Source]:
    out: dict[str, Source] = {}
    if ws.counts is not None or ws.store("de"):
        org = IG.organism_of_genes(ws.counts.counts.index if ws.counts is not None else [])
        out["rna"] = Source("rna", "rna", "RNA-seq", dict(ws.store("de")), None,
                            ws.counts.counts.shape[1] if ws.counts is not None else 0, org)
    for dsid in ws.datasets("all"):
        cd = ws.chrom.get(dsid)
        if cd is None:
            continue
        b = cd.genome_build
        gen = f"{GN.ORGANISM.get(b, '')} ({b})" if b else (cd.genome_name or "from your files")
        out[dsid] = Source(dsid, cd.assay, ws.dataset_label(dsid), dict(ws.results.get(f"cde@{dsid}", {})), cd,
                           len(cd.samples), gen)
    return out


def available(ws: Workspace) -> bool:
    """Shown once at least two datasets with comparisons exist, one of them chromatin."""
    src = [s for s in sources(ws).values() if s.results]
    return len(src) >= 2 and any(s.kind != "rna" for s in src)


# well-studied genes offered first in gene pickers (mouse chr11 example and common markers)
WELL_KNOWN = ["SOX9", "TRP53", "STAT3", "STAT5A", "NF1", "COL1A1", "IGF2BP1", "HOXB4", "HOXB13", "BRCA1", "ERBB2",
              "TOP2A", "KRT14", "GFAP", "NEUROD2", "MPO", "CCL2", "TNS4", "ALB", "AFP", "FOXG1", "APOA1", "GATA1",
              "MYC", "HBA-A1", "SERPINF1", "SERPINF2", "SOCS3", "EGFR", "IKZF1", "CDK12", "HOXB9", "WNT3", "TBX2"]


def _anonymous(name: str) -> bool:
    """Predicted or unnamed genes (Gm12345, 1700001C19Rik, LOC…, Olfr…) are poor defaults."""
    import re

    return bool(re.match(r"^(Gm\d|LOC\d|Olfr\d|\d+[A-Za-z]\d+Rik|A\d{6}|AC\d|AL\d)", name, re.I) or name.endswith("Rik"))


def load_example(ws: Workspace, progress=None) -> list[str]:
    """Load the bundled ENCODE mouse example (E16.5 liver vs forebrain: RNA-seq, ATAC-seq, H3K27ac ChIP-seq,
    whole-genome bisulfite methylation, mm10 chromosome 11) and run the comparisons (liver vs forebrain)."""
    from labseq import examples
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.core import chromatin as C
    from labseq.core import io as lio

    try:
        root = examples.ensure("example_integration")
    except FileNotFoundError as e:
        raise C.InputError(str(e)) from None

    def step(f, t):
        if progress is not None:
            progress(f, t)

    step(0.05, "RNA-seq")
    counts = lio.read_counts(root / "rna" / "counts.tsv.gz")
    counts.source = "Example: mouse E16.5 liver vs forebrain RNA-seq, chromosome 11 (ENCODE)"
    samples = lio.read_samples(root / "rna" / "samples.csv", count_samples=counts.samples)
    ws.set_data(counts, samples)
    s = DESettings("tissue", "forebrain", "liver", alpha=0.05, lfc_threshold=1.0)
    res = run_de(counts.counts, samples, s, counts.gene_names)
    ws.put("de", res.name, res)
    picks, comps = ["rna"], {"rna": res.name}
    for i, (folder, assay, label) in enumerate((("atac", "atac", "ATAC"), ("h3k27ac", "chip", "H3K27ac"))):
        step(0.3 + 0.3 * i, label)
        d = root / folder
        cd = C.load_scan(C.scan_folder(d), assay, C.read_samplesheet(d / "samplesheet.csv"))
        cd.label = label
        cd.genome_name = "Mouse mm10, chromosome 11"
        cd.source = f"Example: mouse E16.5 liver vs forebrain {label}, chromosome 11 (ENCODE)"
        if (root / "sequences.fa.gz").exists():
            cd.genome_fasta = str(root / "sequences.fa.gz")
        C.use_builtin_genome(cd, "mm10")
        # ENCODE gives fold-change signal, not reads: peak counts are estimated from it, scaled to read-like numbers
        cd = C.prepare(cd, fragment=20)
        dsid, _dup = ws.place(cd, True)
        r = run_de(cd.counts, cd.samples, DESettings("group", "forebrain", "liver", alpha=0.05, lfc_threshold=1.0),
                   cd.peak_labels())
        r.label = "liver vs forebrain"
        ws.results.setdefault(f"cde@{dsid}", {})[r.name] = r
        picks.append(dsid)
        comps[dsid] = r.name
    step(0.9, "DNA methylation")
    if (root / "methylation").is_dir():
        from labseq.modules import meth_import as MI

        dsid, r = MI.load_example_into(ws, root / "methylation")
        picks.append(dsid)
        comps[dsid] = r.name
    # the setup starts with the example's three datasets and comparisons (not ones loaded earlier)
    ws.store("integration")["setup"] = {"picks": picks, "comparisons": comps, "done": False}
    return picks


def _organism(src: Source) -> str:
    if src.kind == "rna":
        return src.genome.rstrip("?")
    return GN.ORGANISM.get(src.cd.genome_build, "") if src.cd is not None else ""


# --------------------------------------------------------------------------- combined data


@dataclass
class Pick:
    key: str
    kind: str
    label: str  # short name used in plots
    comparison: str
    res: Any
    cd: Any
    alpha: float
    lfc: float
    mark: str = ""
    test: str = ""
    ref: str = ""


@dataclass
class Combined:
    picks: list[Pick]
    genes: pd.DataFrame | None
    gene_model: Any
    links: dict[str, pd.DataFrame] = field(default_factory=dict)
    gene_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    table: pd.DataFrame | None = None  # one row per gene (upper-case symbol)
    conds: tuple[str, str] = ("test", "reference")
    gene_res: dict[str, Any] = field(default_factory=dict)  # per dataset: the test on all peaks of a gene together
    how: str = "sum"  # which peaks speak for a gene, see IG.PEAK_CHOICES
    turned: list[str] = field(default_factory=list)  # labels of the datasets whose comparison was turned round

    @property
    def chrom(self) -> list[Pick]:
        return [p for p in self.picks if p.kind != "rna"]

    @property
    def rna(self) -> Pick | None:
        return next((p for p in self.picks if p.kind == "rna"), None)


def _unit(p) -> str:
    """Axis title of a dataset's change."""
    return f"Δ methylation (%) {p.label}" if p.kind == "meth" else f"log2FC {p.label}"


def _short_labels(srcs: dict[str, Source], keys: list[str]) -> dict[str, str]:
    out = {}
    for k in keys:
        s = srcs[k]
        lab = "RNA" if s.kind == "rna" else (s.cd.label or ("Methylation" if s.kind == "meth" else
                                                            ASSAY_SHORT.get(s.kind, s.kind))) if s.cd else s.label
        while lab in out.values():
            lab += "'"
        out[k] = lab
    return out


def gene_table(comb: Combined, p: Pick, how: str) -> pd.DataFrame:
    """One row per gene for a chromatin or methylation dataset (see IG.gene_changes)."""
    links = comb.links[p.key]
    g = IG.gene_changes(p.res.table, links, p.alpha, p.lfc, how)
    if how != "sum":
        return g
    if p.key not in comb.gene_res:
        comb.gene_res[p.key] = IG.gene_test(p.res, p.cd, links)
    r = comb.gene_res[p.key]
    if r is not None:
        t = r.table.reindex(g.index)
        g["lfc"], g["padj"] = t["log2FoldChange"], t["padj"]
    return g[g["lfc"].notna()]


def combine(ws: Workspace, setup: dict) -> Combined:
    srcs = sources(ws)
    keys = [k for k in setup["picks"] if k in srcs and setup["comparisons"].get(k) in srcs[k].results]
    labels = _short_labels(srcs, keys)
    picks, turned = [], []
    first = srcs[keys[0]].results[setup["comparisons"][keys[0]]] if keys else None
    for k in keys:
        s = srcs[k]
        res = s.results[setup["comparisons"][k]]
        if IG.is_opposite(first, res):
            res = IG.flipped(res)
            turned.append(labels[k])
        a, lf = setup["cuts"].get(k, (res.settings.alpha, res.settings.lfc_threshold))
        picks.append(Pick(k, s.kind, labels[k], setup["comparisons"][k], res, s.cd, float(a), float(lf),
                          setup.get("marks", {}).get(k, ""), str(res.settings.target), str(res.settings.reference)))
    model = next((p.cd.genes for p in picks if p.cd is not None and p.cd.genes is not None), None)
    genes = model.genes if model is not None else None
    comb = Combined(picks, genes, model, conds=tuple(setup.get("conds", ("test", "reference"))),
                    how=setup.get("how", "sum"), turned=turned)
    if genes is None:
        return comb
    mode = setup.get("link", "nearest")
    for p in comb.chrom:
        reg = p.cd.consensus
        if reg is None:
            continue
        comb.links[p.key] = IG.peak_gene_links(reg.loc[reg.index.intersection(p.res.table.index)], genes, mode)
        if comb.how == "sum":
            comb.gene_res[p.key] = IG.gene_test(p.res, p.cd, comb.links[p.key])
        comb.gene_tables[p.key] = gene_table(comb, p, comb.how)
    cols = {}
    names = pd.Series(dtype=str)
    if comb.rna is not None:
        r = IG.rna_by_symbol(comb.rna.res.table)
        names = r["gene_name"]
        cols[f"{comb.rna.label} log2FC"] = r["log2FoldChange"]
        cols[f"{comb.rna.label} padj"] = r["padj"]
        cols[f"{comb.rna.label} call"] = IG.call(r["log2FoldChange"], r["padj"].fillna(1), comb.rna.alpha,
                                                 comb.rna.lfc)
    for p in comb.chrom:
        g = comb.gene_tables.get(p.key)
        if g is None or g.empty:
            continue
        names = names.combine_first(g["gene_name"])
        cols[f"{p.label} log2FC"] = g["lfc"]
        cols[f"{p.label} padj"] = g["padj"]
        cols[f"{p.label} call"] = IG.call(g["lfc"], g["padj"].fillna(1), p.alpha, p.lfc)
        cols[f"{p.label} peaks"] = g["n_peaks"]
        cols[f"{p.label} peaks up / down"] = g["n_up"].astype(int).astype(str) + " / " + g["n_down"].astype(int).astype(str)
    t = pd.DataFrame(cols)
    t.insert(0, "gene_name", names.reindex(t.index))
    calls = [c for c in t.columns if c.endswith(" call")]
    t[calls] = t[calls].fillna("")
    t["changed in"] = (t[calls] != "").sum(axis=1)
    comb.table = t.sort_values("changed in", ascending=False)
    return comb


def _cached(ws: Workspace, setup: dict) -> Combined:
    sig = hashlib.md5(repr(sorted((k, repr(v)) for k, v in setup.items())).encode()).hexdigest()
    # a comparison that was run again keeps its name
    srcs_sig = tuple((k, tuple((n, id(r), repr(r.settings)) for n, r in s.results.items()))
                     for k, s in sources(ws).items())
    cache = ws.cache.setdefault("integration", {})
    key = (sig, srcs_sig)
    if key not in cache:
        cache.clear()
        cache[key] = ui.long_task("Combining the datasets", combine, ws, setup, estimate=10)
    return cache[key]


# --------------------------------------------------------------------------- page


class Integrate(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Integrate datasets")
        srcs = sources(ws)
        usable = {k: s for k, s in srcs.items() if s.results}
        if len(usable) < 2 or not any(s.kind != "rna" for s in usable.values()):
            self._example_button(ws)
            ui.problem("Integration combines 2 or 3 datasets of one experiment, at least one of them chromatin "
                       "(ATAC-seq, ChIP-seq or CUT&RUN) or DNA methylation, e.g. RNA-seq + ATAC-seq + H3K27ac "
                       "ChIP-seq + methylation. Load each dataset and run a comparison (Differential expression / "
                       "Differential peaks / Differential methylation) on each. "
                       f"Ready now: {', '.join(s.label for s in usable.values()) or 'none'}.",
                       what="Not enough datasets yet")
            return
        store = ws.store("integration")
        setup = store.get("setup")
        if setup is None or not setup.get("done"):
            self._setup(ws, usable, setup or {})
            with st.expander("Or try the example data", icon=":material/science:"):
                self._example_button(ws)
            return
        if any(k not in usable for k in setup["picks"]):
            st.info("A dataset of the saved selection is gone or has no comparison any more: pick again.",
                    icon=":material/info:")
            setup["done"] = False
            self._setup(ws, usable, setup)
            return
        comb = _cached(ws, setup)
        with st.container(border=True):
            c = st.columns([5, 1])
            c[0].markdown("**Combined:** " + " · ".join(f"{p.label} ({p.comparison})" for p in comb.picks))
            c[0].caption(f"Peak-gene link: {IG.LINK_MODES.get(setup.get('link'), '')}. Conditions: "
                         f"{comb.conds[0]} vs {comb.conds[1]}. "
                         f"A gene's peaks: {IG.PEAK_CHOICES[comb.how].lower()}."
                         + (f" Turned round to match: {', '.join(comb.turned)}." if comb.turned else ""))
            if c[1].button("Edit selection", icon=":material/edit:", key="ig_edit", width="stretch"):
                setup["done"] = False
                st.rerun()
        if comb.genes is None:
            ui.problem("None of the chromatin datasets has gene models, so peaks can't be linked to genes. Add a GTF "
                       "or pick a built-in genome on the chromatin Import page.")
        names = ["Summary", "Overlaps", "FC vs FC", "Profiles", "Gene cards", "TF network", "Activator / repressor",
                 "Enhancer-gene links", "Chromatin states"]
        tabs = dict(zip(names, ui.tabs(names, key="ig_tabs"), strict=True))
        for n, fn in (("Overlaps", self._overlaps), ("FC vs FC", self._fc), ("Profiles", self._profiles),
                      ("Gene cards", self._gene_cards), ("Summary", self._summary), ("TF network", self._network),
                      ("Activator / repressor", self._beta), ("Enhancer-gene links", self._abc),
                      ("Chromatin states", self._states)):
            with tabs[n], ui.guarded(n):
                fn(ws, comb, setup)

    @staticmethod
    def _link_look(ws: Workspace) -> dict:
        """Colours, width and opacity of the enhancer-gene arcs (kept with the project)."""
        sty = ws.style
        look = ws.ui.setdefault("ig_link_look", {"mode": "lfc", "width": 1.0, "opacity": 0.9})
        with st.popover("Link colours and lines", icon=":material/palette:"):
            c = st.columns(3)
            look["mode"] = c[0].selectbox("Colour links by", list(IP.LINK_COLOR_MODES), format_func=IP.LINK_COLOR_MODES.get,
                                          index=list(IP.LINK_COLOR_MODES).index(look.get("mode", "lfc")),
                                          key="ig_link_mode")
            look["width"] = c[1].slider("Line width", 0.3, 3.0, float(look.get("width", 1.0)), 0.1, key="ig_link_w")
            look["opacity"] = c[2].slider("Opacity", 0.2, 1.0, float(look.get("opacity", 0.9)), 0.05,
                                          key="ig_link_op")
            c = st.columns(3)
            if look["mode"] == "lfc":
                look["up"] = c[0].color_picker("Up", look.get("up", sty.up), key="ig_link_up")
                look["down"] = c[1].color_picker("Down", look.get("down", sty.down), key="ig_link_down")
                c[2].caption("No change is drawn mid grey, so every link stays visible on light and dark "
                             "backgrounds.")
            elif look["mode"] == "kind":
                look["distal"] = c[0].color_picker("Distal", look.get("distal", "#2a9d8f"), key="ig_link_dist")
                look["promoter"] = c[1].color_picker("Promoter", look.get("promoter", "#7b52ab"), key="ig_link_prom")
            else:
                look["color"] = c[0].color_picker("Colour", look.get("color", "#d19a1f"), key="ig_link_one")
        return dict(look)

    @staticmethod
    def _example_button(ws: Workspace) -> None:
        with st.container(border=True):
            st.markdown("**Try it with example data:** mouse liver vs forebrain at embryonic day 16.5, RNA-seq + ATAC-seq + H3K27ac "
                        "ChIP-seq, two replicates each, mouse chromosome 11 (ENCODE).")
            if ws.counts is not None or ws.chrom:
                st.caption("Loading it replaces the RNA-seq data and adds two chromatin datasets.")
            if st.button("Load the integration example", key="ig_example", icon=":material/play_arrow:"):
                try:
                    ui.long_task("Loading the example and running the comparisons", load_example, ws, estimate=60)
                    # fresh widget keys, so the choice starts from the example's datasets (deleting the old keys
                    # is not enough: the browser can send the old ticks back)
                    st.session_state["ig_gen"] = st.session_state.get("ig_gen", 0) + 1
                    st.rerun()
                except (OSError, ValueError) as e:
                    ui.problem(e)

    # ------------------------------------------------------------------ setup
    def _setup(self, ws: Workspace, srcs: dict[str, Source], saved: dict) -> None:
        st.markdown("Combine 2 or 3 datasets of the **same experiment** (same conditions, same genome). "
                    "Three steps, then **Combine**.")
        st.subheader("1 · Choose the datasets")
        keys = list(srcs)
        prev = saved.get("picks", [])
        gen = st.session_state.get("ig_gen", 0)
        cols = st.columns(min(len(keys), 3))
        for i, k in enumerate(keys):
            s = srcs[k]
            with cols[i % len(cols)].container(border=True):
                st.markdown(f"**{s.label}**")
                st.caption(f"{ASSAY_SHORT.get(s.kind, 'RNA-seq') if s.kind != 'rna' else 'RNA-seq'} · "
                           f"{s.genome or 'genome unknown'} · {s.n_samples} samples")
                uk, ck = f"ig_use_{gen}_{k}", f"ig_cmp_{gen}_{k}"
                if uk not in st.session_state:
                    st.session_state[uk] = k in prev if prev else i < MAX_PICKS
                st.checkbox("Use", key=uk)
                comps = list(s.results)
                if st.session_state.get(ck) not in comps:
                    pc = saved.get("comparisons", {}).get(k)
                    st.session_state[ck] = pc if pc in comps else comps[-1]
                st.selectbox("Comparison", comps, key=ck, disabled=not st.session_state[uk])
        picks = [k for k in keys if st.session_state.get(f"ig_use_{gen}_{k}")]
        if len(picks) < 2:
            ui.problem("Choose at least 2 datasets.", what="Not ready")
            return
        if len(picks) > MAX_PICKS:
            ui.problem(f"Choose at most {MAX_PICKS} datasets: more makes the plots unreadable.", what="Too many")
            return
        if not any(srcs[k].kind != "rna" for k in picks):
            ui.problem("Choose at least one chromatin or methylation dataset.", what="Not ready")
            return
        comps = {k: st.session_state[f"ig_cmp_{gen}_{k}"] for k in picks}
        res = {k: srcs[k].results[comps[k]] for k in picks}

        st.subheader("2 · Checks")
        ok = True
        orgs = {k: _organism(srcs[k]) for k in picks}
        known = {v for v in orgs.values() if v}
        with st.container(border=True):
            if len(known) > 1:
                st.markdown(":red[●] **Genome:** different organisms (" + ", ".join(f"{srcs[k].label}: {v}" for k, v
                                                                                     in orgs.items() if v) + ").")
                ok = False
            elif len(known) == 1 and all(orgs.values()):
                builds = {srcs[k].cd.genome_build for k in picks if srcs[k].cd is not None and srcs[k].cd.genome_build}
                if len(builds) > 1:
                    st.markdown(":orange[●] **Genome:** same organism but different builds (" + ", ".join(builds) +
                                "): region overlaps will be wrong unless the coordinates were converted.")
                else:
                    st.markdown(f":green[●] **Genome:** all {next(iter(known))}" +
                                (f" ({next(iter(builds))})" if builds else "") + ".")
            else:
                st.markdown(":orange[●] **Genome:** could not be checked for every dataset "
                            "(own GTF or gene IDs without a known prefix). Make sure they are the same.")
            turn = [k for k in picks if IG.is_opposite(res[picks[0]], res[k])]
            res = {k: IG.flipped(r) if k in turn else r for k, r in res.items()}
            tests = {k: str(r.settings.target) for k, r in res.items()}
            refs = {k: str(r.settings.reference) for k, r in res.items()}
            same = len({v.lower() for v in tests.values()}) == 1 and len({v.lower() for v in refs.values()}) == 1
            if same:
                st.markdown(f":green[●] **Conditions:** every comparison is **{next(iter(tests.values()))} vs "
                            f"{next(iter(refs.values()))}**.")
                conds = (next(iter(tests.values())), next(iter(refs.values())))
                if turn:
                    st.markdown(":green[●] **Direction:** " + ", ".join(srcs[k].label for k in turn) + " was compared "
                                f"the other way round ({conds[1]} vs {conds[0]}). It is turned round here, so that up "
                                f"means more in {conds[0]} everywhere.")
            else:
                st.markdown(":orange[●] **Conditions:** the comparisons use different names. Check they mean the "
                            "same and give the shared names:")
                ed = pd.DataFrame({"dataset": [srcs[k].label for k in picks], "test": [tests[k] for k in picks],
                                   "reference": [refs[k] for k in picks]})
                st.dataframe(ed, hide_index=True, width="stretch")
                c = st.columns(3)
                t_name = c[0].text_input("Shared name of the test condition", tests[picks[0]], key="ig_tname")
                r_name = c[1].text_input("Shared name of the reference", refs[picks[0]], key="ig_rname")
                agree = c[2].checkbox("These are the same two conditions", key="ig_agree")
                if not agree:
                    ok = False
                conds = (t_name, r_name)
            pairs = self._pairing(ws, srcs, picks, res)
            most = max((sum(x.startswith(f"{k}|") for x in pairs) for k in picks), default=0)
            if pairs:
                st.markdown(f":green[●] **Samples:** {len(pairs)} paired samples (same replicate in each dataset) "
                            "found by condition and replicate number."
                            + (" Used for enhancer-gene correlation." if most >= IG.MIN_PAIRS else
                               f" Too few for enhancer-gene correlation, which needs {IG.MIN_PAIRS}."))
                use_pairs = st.toggle("These samples come from the same biological replicates", value=bool(
                    saved.get("pairs")), key="ig_pairs")
            else:
                st.markdown(":orange[●] **Samples:** no pairing (optional). Everything works on the comparisons; "
                            "only the enhancer-gene correlation needs paired samples.")
                use_pairs = False

        st.subheader("3 · Settings")
        with st.container(border=True):
            modes = list(IG.LINK_MODES)
            link = st.radio("Link peaks to genes by", modes, format_func=IG.LINK_MODES.get, horizontal=True,
                            index=modes.index(saved.get("link", "nearest")), key="ig_link")
            hows = list(IG.PEAK_CHOICES)
            how = st.selectbox("When a gene has several peaks, use", hows, format_func=IG.PEAK_CHOICES.get,
                               index=hows.index(saved.get("how", "sum")), key="ig_how",
                               help="Added together: the reads of all linked peaks are summed and tested as one, so "
                                    "many small changes count and a weak peak cannot speak for the gene. The other "
                                    "choices let one peak stand for the gene.")
            cuts, marks = {}, {}
            cols = st.columns(len(picks))
            for c, k in zip(cols, picks, strict=True):
                r = res[k]
                c.markdown(f"**{srcs[k].label}**")
                a0, l0 = saved.get("cuts", {}).get(k, (r.settings.alpha, r.settings.lfc_threshold))
                a = c.number_input("Adjusted p below", 0.0001, 0.5, float(a0), format="%.4f", key=f"ig_a_{k}")
                if srcs[k].kind == "meth":  # methylation changes are in percentage points
                    lf = c.number_input("|Δ methylation| at least (%)", 0.0, 100.0, float(l0), 5.0, key=f"ig_l_{k}")
                else:
                    lf = c.number_input("|log2FC| at least", 0.0, 10.0, float(l0), 0.25, key=f"ig_l_{k}")
                cuts[k] = (a, lf)
                if srcs[k].kind != "rna":
                    cd = srcs[k].cd
                    g = IG.MARKS[0] if cd.assay == "atac" else "DNA methylation" if cd.assay == "meth" else \
                        IG.guess_mark(f"{cd.label} {ws.dataset_label(k)} " + " ".join(map(str, cd.samples.index)))
                    m0 = saved.get("marks", {}).get(k, g)
                    marks[k] = c.selectbox("What it measures", IG.MARKS, index=IG.MARKS.index(m0) if m0 in IG.MARKS
                                           else len(IG.MARKS) - 1, key=f"ig_m_{k}",
                                           help="Used to name chromatin states (e.g. H3K4me3 + H3K27ac = active "
                                                "promoter).")
        if st.button("Combine", type="primary", icon=":material/merge_type:", disabled=not ok, key="ig_go"):
            ws.store("integration")["setup"] = {"picks": picks, "comparisons": comps, "cuts": cuts, "marks": marks,
                                                "link": link, "how": how, "conds": conds, "pairs": pairs if use_pairs else {},
                                                "done": True}
            ws.ui["visited_integrate"] = True
            st.rerun()
        if not ok:
            st.caption("Fix the red or amber checks above to combine.")

    @staticmethod
    def _pairing(ws, srcs, picks, res) -> dict:
        """Pairs chromatin sample -> RNA sample by condition and replicate order (only with RNA in the picks)."""
        if "rna" not in picks or ws.counts is None:
            return {}
        rres = res["rna"]
        f = rres.settings.factor
        rs = rres.samples
        out = {}
        for k in picks:
            if k == "rna":
                continue
            cd = srcs[k].cd
            cg = cd.groups()
            for cond in (rres.settings.target, rres.settings.reference):
                a = sorted(s for s in rs.index if str(rs.loc[s, f]) == str(cond))
                b = sorted(s for s in cg.index if cg[s].lower() == str(cond).lower())
                for x, y in zip(b, a, strict=False):
                    out[f"{k}|{x}"] = y
        return out if len(out) >= 3 else {}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _sig_regions(p: Pick, direction: str = "both") -> pd.DataFrame:
        t = p.res.table
        c = IG.call(t["log2FoldChange"], t["padj"].fillna(1), p.alpha, p.lfc)
        ids = c[(c != "") if direction == "both" else (c == direction)].index
        reg = p.cd.consensus
        return reg.loc[reg.index.intersection(ids)]

    @staticmethod
    def _save_genes(ws, name: str, syms, comb: Combined, key: str) -> None:
        from labseq.analysis.genelists import GeneList

        rna = comb.rna
        if rna is not None:
            r = IG.rna_by_symbol(rna.res.table)
            ids = [r.loc[s_, "gene_id"] for s_ in syms if s_ in r.index]
        else:
            ids = list(comb.table.loc[comb.table.index.intersection(list(syms)), "gene_name"])
        ws.store("genelists")[name] = GeneList(name, [str(i) for i in ids], "Integration")
        st.toast(f"Saved '{name}' to Gene lists ({len(ids)} genes).", icon=":material/bookmark_added:")

    @staticmethod
    def _save_peaks(ws, p: Pick, name: str, regions: pd.DataFrame) -> None:
        from labseq.chromui import PeakSet

        ws.store(f"peaksets@{p.key}")[name] = PeakSet(name, regions.copy(), "Integration")
        st.toast(f"Saved '{name}' as a peak set of {p.label} ({len(regions)} regions).",
                 icon=":material/bookmark_added:")

    # ------------------------------------------------------------------ Overlaps
    @staticmethod
    def _set_name(p: Pick, d: str) -> str:
        """Name of one set of changes: up / down, for methylation hyper / hypo."""
        return f"{p.label} " + ({"up": "hyper", "down": "hypo"}[d] if p.kind == "meth" else d)

    @staticmethod
    def _set_colors(comb: Combined, names: list[str]) -> dict[str, str]:
        """One colour per dataset (assay), full shade for up, light shade for down."""
        style = ST.get()
        labels = [p.label for p in comb.picks]
        out = {}
        for n in names:
            lab, _, d = n.rpartition(" ")
            i = labels.index(lab) if lab in labels else len(labels)
            base = style.colors[i % len(style.colors)]
            out[n] = base if d in ("up", "hyper") else IP._mix(base, "#ffffff", 0.55)
        return out

    def _overlaps(self, ws, comb: Combined, setup) -> None:
        from labseq.analysis.compare import intersections

        if len(comb.chrom) >= 2:
            sets = {self._set_name(p, d): self._sig_regions(p, d) for p in comb.chrom for d in ("up", "down")}
            sets = {k: v for k, v in sets.items() if len(v)}
            if len(sets) < 2:
                ui.problem("Fewer than two sets of changed regions: loosen the cut-offs in the setup.")
            else:
                union, member = IG.changed_union(sets)
                inter = ui.upset_controls("ig_up_reg", intersections(member, 1, 500))
                sizes = {k: len(v) for k, v in member.items()}
                cols = self._set_colors(comb, list(sizes))
                tt = "Changed regions shared between datasets"
                ev = ui.figure(ws, "ig_upset_regions", P.upset(inter, sizes, tt, "regions", cols),
                               lambda: S.upset(inter, sizes, tt, "regions", cols), section=SECTION, title=tt,
                               select=True,
                               caption="Regions of all datasets are merged where they overlap; each bar counts merged "
                                       "regions changed in exactly that combination (dark = up, light = down; for "
                                       "methylation hyper = more, hypo = less methylated). "
                                       "Click a bar to list its regions.")
                self._save_intersection(ws, inter, union, comb, "regions", ev)
                self._chance(IG.region_calls({
                    p.label: (p.cd.consensus.loc[p.cd.consensus.index.intersection(p.res.table.index)],
                              IG.call(p.res.table["log2FoldChange"], p.res.table["padj"].fillna(1), p.alpha, p.lfc))
                    for p in comb.chrom}), "regions", "ig_ch_reg")
        if comb.table is not None and len(comb.table):
            calls = [c for c in comb.table.columns if c.endswith(" call")]
            sets = {}
            by_label = {p.label: p for p in comb.picks}
            for c in calls:
                for d in ("up", "down"):
                    s_ = set(comb.table.index[comb.table[c] == d])
                    if s_:
                        p = by_label.get(c[:-5])
                        sets[self._set_name(p, d) if p else f"{c[:-5]} {d}"] = s_
            if len(sets) >= 2:
                inter = ui.upset_controls("ig_up_gen", intersections(sets, 1, 500))
                sizes = {k: len(v) for k, v in sets.items()}
                cols = self._set_colors(comb, list(sizes))
                tt = "Changed genes shared between datasets"
                ev = ui.figure(ws, "ig_upset_genes", P.upset(inter, sizes, tt, "genes", cols),
                               lambda: S.upset(inter, sizes, tt, "genes", cols), section=SECTION, title=tt,
                               select=True,
                               caption="Chromatin datasets count the genes linked to a changed peak. Click a bar to "
                                       "list its genes.")
                self._save_intersection(ws, inter, None, comb, "genes", ev)
                self._chance(self._call_table(comb), "genes", "ig_ch_gen")
            else:
                ui.problem("Fewer than two sets of changed genes with these cut-offs.")

    def _save_intersection(self, ws, inter: pd.DataFrame, union, comb: Combined, what: str, ev=None) -> None:
        if inter.empty:
            return
        names = [c for c in inter.columns if c not in ("size", "genes", "degree", "label")]
        labels = [" + ".join(n for n in names if r[n]) + f" ({r['size']})" for _, r in inter.iterrows()]
        key = f"ig_int_{what}"
        clicked = P.selected_gene_ids(ev)
        if clicked and clicked[0] in set(inter["label"]):
            st.session_state[key] = int(inter.index[inter["label"] == clicked[0]][0])
        if st.session_state.get(key) not in range(len(labels)):
            st.session_state[key] = 0
        c = st.columns([4, 1])
        i = c[0].selectbox("Combination", range(len(labels)), format_func=lambda j: labels[j], key=key)
        items = list(inter.iloc[i]["genes"])
        nm = labels[i].rsplit(" (", 1)[0]
        if c[1].button("Save", key=f"ig_int_save_{what}", icon=":material/bookmark_add:", width="stretch",
                       help="Save as a peak set (regions) or a gene list (genes)."):
            if what == "regions":
                self._save_peaks(ws, comb.chrom[0], nm, union.loc[union.index.intersection(items)])
            else:
                self._save_genes(ws, nm, items, comb, what)
        if what == "regions":
            reg = union.loc[union.index.intersection(items), ["chrom", "start", "end"]].copy()
            if comb.genes is not None and len(reg):
                lk = IG.peak_gene_links(reg, comb.genes, "nearest", 100_000)
                near = lk.groupby("peak").agg(gene=("gene_name", "first"), distance=("distance", "first"))
                reg = reg.join(near)
                reg["gene"] = reg["gene"].fillna("no gene within 100 kb")
            reg.insert(0, "locus", [f"{r.chrom}:{int(r.start):,}-{int(r.end):,}" for r in reg.itertuples()])
            tab = reg.reset_index(drop=True)
        else:
            tab = comb.table.loc[comb.table.index.intersection(items)]
            keep = [c for c in tab.columns if c == "gene_name" or c.endswith(" lfc") or c.endswith(" call")]
            tab = tab[keep] if keep else tab
        with st.expander(f"{len(items):,} {what} in {nm}", expanded=bool(clicked)):
            ev2 = st.dataframe(tab, hide_index=True, height=min(360, 38 + 35 * len(tab)), key=f"ig_int_tab_{what}",
                               on_select="rerun", selection_mode="single-row")
            ui.table_download(tab, f"{ui.slug(nm)}_{what}", f"ig_int_dl_{what}", index=False)
            if what == "regions" and comb.chrom:
                rows = list(getattr(getattr(ev2, "selection", None), "rows", []) or [])
                cc = st.columns([2, 1], vertical_alignment="bottom")
                opts = [p.key for p in comb.chrom]
                lab = {p.key: p.label for p in comb.chrom}
                ds = cc[0].selectbox("Show in the genome browser of", opts, format_func=lambda x: lab.get(x, x),
                                     key=f"ig_int_gb_{what}")
                r = tab.iloc[rows[0]] if rows else (tab.iloc[0] if len(tab) else None)
                if cc[1].button("Open the browser", key=f"ig_int_go_{what}", icon=":material/arrow_forward:",
                                disabled=r is None, width="stretch",
                                help="Opens the picked row (or the first one) in the genome browser."):
                    p = next(p for p in comb.chrom if p.key == ds)
                    locus = f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}"
                    CU.open_dataset_browser(ws, p.cd.assay, p.key, locus, str(r.get("gene", locus)))

    # ------------------------------------------------------------------ FC vs FC
    def _fc(self, ws, comb: Combined, setup) -> None:
        opts = [(a, b) for i, a in enumerate(comb.picks) for b in comb.picks[i + 1:]]
        lab = [f"{a.label} vs {b.label}" for a, b in opts]
        j = st.selectbox("Compare", range(len(opts)), format_func=lambda x: lab[x], key="ig_fc_pair")
        a, b = opts[j]
        if a.kind == "rna" or b.kind == "rna":
            a, b = (a, b) if a.kind == "rna" else (b, a)
            g = comb.gene_tables.get(b.key)
            if g is None or g.empty:
                ui.problem(f"No genes are linked to {b.label} peaks with this link setting.")
                return
            r = IG.rna_by_symbol(a.res.table)
            m = pd.DataFrame({"gene_name": r["gene_name"], "lfc_a": r["log2FoldChange"], "padj_a": r["padj"]}).join(
                g[["lfc", "padj", "peak"]].rename(columns={"lfc": "lfc_b", "padj": "padj_b"}), how="inner")
            what = "genes"
        else:
            m = IG.shared_regions(a.res.table, a.cd.consensus, b.res.table, b.cd.consensus)
            if m.empty:
                ui.problem(f"No {a.label} peak overlaps a {b.label} peak.")
                return
            labels = a.cd.peak_labels()
            m["gene_name"] = labels.reindex(m.index).fillna(pd.Series(m.index, index=m.index))
            what = "regions"
        sa = (m["padj_a"] < a.alpha) & (m["lfc_a"].abs() >= a.lfc)
        sb = (m["padj_b"] < b.alpha) & (m["lfc_b"].abs() >= b.lfc)
        m["category"] = np.select([sa & sb, sa, sb], ["Both", "First only", "Second only"], "Neither")
        m["quadrant"] = IG.quadrants(m, "a", "b", a.alpha, a.lfc, b.alpha, b.lfc, (a.label, b.label))
        r_all = m[["lfc_a", "lfc_b"]].corr().iloc[0, 1]
        c = st.columns(4)
        c[0].metric("Shared " + what, f"{len(m):,}")
        c[1].metric("Changed in both", f"{int((m['category'] == 'Both').sum()):,}")
        c[2].metric("Same direction", f"{int(((m['category'] == 'Both') & (np.sign(m['lfc_a']) == np.sign(m['lfc_b']))).sum()):,}")
        c[3].metric("Correlation", f"{r_all:.2f}")
        c = st.columns([1, 2])
        n_lab = c[0].slider("Label the top", 0, 40, 10, key="ig_fc_lab")
        ui.label_box("ig_fc_names", "Label your genes (type or paste)", c[1])
        mine = ui.parse_list(st.session_state.get("ig_fc_names", ""))
        ax = {"xlab": _unit(a), "ylab": _unit(b)}
        ev = ui.figure(ws, "ig_fc", P.fc_scatter(m, a.label, b.label, n_lab, mine, **ax),
                       lambda: S.fc_scatter(m, a.label, b.label, n_lab, mine, **ax), section=SECTION,
                       title=f"{a.label} vs {b.label}", select=True,
                       caption=" ".join(x for x in ("Lasso or click points to save them; or save a whole quadrant "
                                                    "below.", P.extreme_fc_note(m["lfc_b"], what), P.extreme_fc_note(
                                                        m["lfc_a"], what)) if x))
        picked = P.selected_gene_ids(ev)
        quads = [q for q in m["quadrant"].value_counts().index if q != "neither"]
        c = st.columns([3, 1])
        q = c[0].selectbox("Quadrant / group", (["Points I selected"] if picked else []) + quads, key="ig_fc_q")
        sel = picked if q == "Points I selected" else list(m.index[m["quadrant"] == q])
        if c[1].button(f"Save ({len(sel)})", key="ig_fc_save", icon=":material/bookmark_add:", width="stretch",
                       disabled=not sel):
            nm = f"{q} ({a.label} vs {b.label})" if q != "Points I selected" else f"Selected: {a.label} vs {b.label}"
            if what == "genes":
                self._save_genes(ws, nm, sel, comb, "fc")
            else:
                self._save_peaks(ws, a, nm, a.cd.consensus.loc[a.cd.consensus.index.intersection(sel)])
        with st.expander(f"Table ({len(m):,} {what})"):
            show = m.drop(columns=[c_ for c_ in ("category",) if c_ in m.columns])
            st.dataframe(show, width="stretch", height=300)
            ui.table_download(show, f"FC vs FC {a.label} {b.label}", "ig_fc_tbl")

    # ------------------------------------------------------------------ Profiles
    def _profiles(self, ws, comb: Combined, setup) -> None:
        from labseq.analysis import signal as SG

        src = st.selectbox("Regions from", [p.label for p in comb.chrom], key="ig_prof_src")
        p0 = next(p for p in comb.chrom if p.label == src)
        sets = {f"{p0.label} up": self._sig_regions(p0, "up"), f"{p0.label} down": self._sig_regions(p0, "down")}
        if len(comb.chrom) >= 2:
            other = [p for p in comb.chrom if p is not p0]
            both = IG.overlaps(self._sig_regions(p0), self._sig_regions(other[0]))
            sets[f"changed in {p0.label} and {other[0].label}"] = p0.cd.consensus.loc[both["a"].unique()] \
                if len(both) else p0.cd.consensus.iloc[:0]
        c = st.columns([3, 1])
        name = c[0].selectbox("Region set", list(sets), key="ig_prof_set")
        flank = c[1].number_input("± bp", 500, 10000, 2000, 500, key="ig_prof_flank")
        regions = sets[name]
        if not len(regions):
            ui.problem("No region passes the current cut-offs in this set. Pick another region set, or loosen the cut-offs in the setup above.")
            return
        with_bw = [p for p in comb.chrom if p.cd.bigwigs]
        if not with_bw:
            ui.problem("Profiles need bigWig signal files; none of the chromatin datasets has them.")
            return
        cache = ws.cache.setdefault("ig_profiles", {})
        cols = st.columns(len(with_bw))
        for col, p in zip(cols, with_bw, strict=True):
            ck = (p.key, name, int(flank), len(regions))
            with col:
                st.markdown(f"**{p.label}**")
                if ck not in cache:
                    bws = {s_: f for s_, f in p.cd.bigwigs.items() if s_ in p.cd.samples.index}
                    # methylation is only known at CpGs: other positions are missing, not 0 %
                    cache[ck] = SG.compute_matrix(bws, regions, int(flank), int(flank), max(10, int(flank) // 50),
                                                  "center", max_regions=2000,
                                                  missing=np.nan if p.kind == "meth" else 0.0)
                sm = cache[ck]
                groups = dict(p.cd.groups())
                yl = "% methylation (mean)" if getattr(p.cd, "assay", "") == "meth" else "Mean signal (CPM)"
                ui.figure(ws, f"ig_prof_{p.key}", CP.profile_plot(sm, list(sm.values), None, groups, True,
                                                                  f"{p.label} at {name}", ylab=yl),
                          lambda sm=sm, groups=groups, p=p, yl=yl: CP.s_profile_plot(
                              sm, list(sm.values), None, groups, True, f"{p.label} at {name}", ylab=yl),
                          section=SECTION, title=f"{p.label} at {name}")
        st.caption(f"{len(regions):,} regions (at most 2,000 drawn). Each panel: that dataset's signal, mean per group, "
                   "on the same regions.")

    # ------------------------------------------------------------------ Gene cards
    def _gene_cards(self, ws, comb: Combined, setup) -> None:
        t = comb.table
        if t is None or t.empty:
            ui.problem("No genes to show: the datasets could not be linked to genes.")
            return
        opts = list(t.index[:3000])
        nxt = st.session_state.pop("ig_gene_next", None)  # a gene clicked in the TF network
        if nxt in t.index:
            if nxt not in opts:
                opts.append(nxt)
            st.session_state["ig_gene"] = nxt
        if st.session_state.get("ig_gene") not in opts:
            st.session_state["ig_gene"] = opts[0]
        sym = st.selectbox("Explain this gene", opts,
                           format_func=lambda s_: f"{t.loc[s_, 'gene_name']}  (changed in {t.loc[s_, 'changed in']})",
                           key="ig_gene", help="Genes changed in most datasets come first. Type to search.")
        self.gene_card(ws, comb, sym)

    def gene_card(self, ws, comb: Combined, sym: str) -> None:
        t = comb.table
        name = str(t.loc[sym, "gene_name"])
        info = self._card_info(comb, sym)
        st.markdown(f"### {name}")
        st.info(self._summary_line(comb, sym, name, info), icon=":material/lightbulb:")
        pair = f"{comb.conds[0]} vs {comb.conds[1]}"
        rows = pd.DataFrame(info)
        panels = self._card_panels(comb, sym, info)
        c = st.columns(2)
        with c[0]:
            t1 = f"{name}: {pair}"
            ui.figure(ws, "ig_card_arrows", IP.gene_arrows(rows, name, t1), lambda: IP.s_gene_arrows(rows, name, t1),
                      section=SECTION, title=f"{name} in every dataset",
                      caption="Right (red) = more in " + comb.conds[0] + ". Peaks and methylation: "
                              f"{IG.PEAK_CHOICES[comb.how].lower()}. * p < 0.05, ** p < 0.01, *** p < 0.001 (adjusted). Bars stop "
                              "at log2FC 6; the number is the real value.")
        with c[1]:
            if panels:
                t2 = f"{name} in every sample"
                ui.figure(ws, "ig_card_expr", IP.gene_samples(panels, name, t2),
                          lambda: IP.s_gene_samples(panels, name, t2), section=SECTION, title=t2,
                          caption="Points: samples; line: mean of the group. Reads are normalised for sequencing "
                                  "depth.")
            else:
                st.caption("No values per sample for this gene.")
        # nearby peaks per chromatin dataset
        peaks_rows = []
        for p in comb.chrom:
            lk = comb.links.get(p.key)
            if lk is None:
                continue
            sub = lk[lk["sym"] == sym]
            tt = p.res.table
            for r_ in sub.itertuples(index=False):
                if r_.peak in tt.index:
                    v, q = tt.loc[r_.peak, "log2FoldChange"], tt.loc[r_.peak, "padj"]
                    arrow = "▲" if (q < p.alpha and v >= p.lfc) else "▼" if (q < p.alpha and v <= -p.lfc) else "·"
                    chg = (f"{arrow} {tt.loc[r_.peak, 'meth_ref']:.0f} → {tt.loc[r_.peak, 'meth_test']:.0f} % "
                           f"({v:+.0f})") if p.kind == "meth" else f"{arrow} {v:+.2f}"
                    peaks_rows.append({"dataset": p.label, "peak": r_.peak, "distance to TSS": int(r_.distance),
                                       "change": chg, "padj": q})
        st.markdown("**Nearby regions**")
        if peaks_rows:
            pr = pd.DataFrame(peaks_rows)
            st.dataframe(pr, hide_index=True, width="stretch",
                         column_config={"padj": st.column_config.NumberColumn(format="%.2e")})
            self._card_motifs(ws, comb, pr)
        else:
            st.caption("No peaks linked to this gene with the current link setting.")
        states = ws.cache.get("ig_states")
        if states is None and len(comb.chrom) >= 2:
            st.caption("Promoter chromatin state: open the Chromatin states tab once to call the states; it then "
                       "shows here.")
        if states is not None and comb.genes is not None:
            g = comb.genes[comb.genes["gene_name"].astype(str).str.upper() == sym]
            if len(g):
                tss = IG.tss_table(g).iloc[0]
                st_ = states[(states["chrom"] == tss["chrom"]) & (states["start"] <= tss["tss"] + 2000)
                             & (states["end"] >= tss["tss"] - 2000)]
                if len(st_):
                    conds = [c_[6:] for c_ in states.columns if c_.startswith("state ")]
                    st.markdown("**Promoter chromatin state:** " + " → ".join(
                        f"{c_}: {st_.iloc[0][f'state {c_}']}" for c_ in conds))
        self._mini_browser(ws, comb, sym, name)
        c = st.columns(3)
        if c[0].button("Add to a gene list", key="ig_card_list", icon=":material/playlist_add:", width="stretch"):
            self._save_genes(ws, "Explained genes", list(ws.store("genelists").get("Explained genes").genes
                                                          if ws.store("genelists").get("Explained genes") else [])
                             + [sym], comb, "card")
        if comb.genes is not None and c[1].button("Open in the genome browser", key="ig_card_gb",
                                                   icon=":material/genetics:", width="stretch"):
            p = comb.chrom[0]
            CU.open_dataset_browser(ws, p.cd.assay, p.key, name, name)
        from labseq.core import rnatracks as RT

        rt = RT.get(ws)
        if rt is not None and rt.bigwigs:
            if c[2].button("RNA-seq reads in the browser", key="ig_card_rgb", icon=":material/genetics:",
                           width="stretch"):
                from labseq.modules.rna_browser import open_gene

                open_gene(name)
        else:
            c[2].caption("Add RNA-seq bigWigs / BAMs on the RNA-seq Genome browser to see the reads here too.")

    @staticmethod
    def _card_info(comb: Combined, sym: str) -> list[dict]:
        """One dict per dataset for the gene card: value, adjusted p, the peak behind it, the groups' means, and the
        reason when there is no value."""
        t = comb.table
        out = []
        for p in comb.picks:
            col = f"{p.label} log2FC"
            v = float(t.loc[sym, col]) if col in t.columns and pd.notna(t.loc[sym, col]) else np.nan
            d = dict(dataset=p.label, kind=p.kind, lfc=v, padj=np.nan, call="", note="", missing="", peak=None,
                     n_peaks=0, mixed=False,
                     distance=np.nan, ref_mean=np.nan, test_mean=np.nan,
                     unit="% methylation" if p.kind == "meth" else "log2FC")
            out.append(d)
            if np.isnan(v):
                d["missing"] = Integrate._why_missing(comb, p, sym)
                continue
            d["padj"], d["call"] = float(t.loc[sym, f"{p.label} padj"]), str(t.loc[sym, f"{p.label} call"])
            if p.kind == "rna":
                row = IG.rna_by_symbol(p.res.table).loc[sym, "gene_id"]
            else:
                g = comb.gene_tables[p.key].loc[sym]
                row = d["peak"] = g["peak"]
                d["distance"] = float(g["distance"])
                d["n_peaks"], d["mixed"] = int(g["n_peaks"]), bool(g["n_up"] and g["n_down"])
            norm, smp = p.res.normalized, p.res.samples
            if comb.gene_res.get(p.key) is not None and comb.how == "sum":
                row, norm = sym, comb.gene_res[p.key].normalized
            if norm is not None and row in norm.index and p.res.settings.factor in smp:
                grp = smp[p.res.settings.factor].astype(str).reindex(norm.columns)
                d["ref_mean"] = float(norm.loc[row, (grp == p.ref).to_numpy()].mean())
                d["test_mean"] = float(norm.loc[row, (grp == p.test).to_numpy()].mean())
            if p.kind != "meth":
                w = IG.fold_words(v, d["ref_mean"], d["test_mean"], p.ref, p.test)
                d["note"] = w if "only" in w else "few reads" if "few" in w else ""
        return out

    @staticmethod
    def _why_missing(comb: Combined, p: Pick, sym: str) -> str:
        if p.kind == "rna":
            return "not in the RNA-seq results (too few reads, or another gene name)"
        g = comb.genes[comb.genes["gene_name"].astype(str).str.upper() == sym] if comb.genes is not None else None
        if g is None or g.empty:
            return "gene position unknown"
        chrom, a, b = str(g.iloc[0]["chrom"]), int(g.iloc[0]["start"]), int(g.iloc[0]["end"])
        if p.kind == "meth" and getattr(p.cd, "cpg", None) is not None:
            pos = p.cd.cpg.loc[p.cd.cpg["chrom"].astype(str) == chrom, "pos"]
            if not len(pos):
                return f"no methylation data on {chrom}"
            if b < pos.min() or a > pos.max():
                return f"data cover only {chrom}:{pos.min() / 1e6:.0f}-{pos.max() / 1e6:.0f} Mb"
            return "no tested region linked to it"
        reg = p.cd.consensus
        if reg is not None and chrom not in set(reg["chrom"].astype(str)):
            return f"no peaks on {chrom}"
        return "no peak linked to it"

    @staticmethod
    def _card_panels(comb: Combined, sym: str, info: list[dict]) -> list[dict]:
        """Values per sample: RNA, the linked peak of each ChIP / ATAC dataset, and % methylation of the promoter
        and the gene body."""
        out = []
        for p, d in zip(comb.picks, info, strict=True):
            f = p.res.settings.factor
            if p.kind == "meth":
                g = comb.genes[comb.genes["gene_name"].astype(str).str.upper() == sym] if comb.genes is not None \
                    else pd.DataFrame()
                if g.empty:
                    continue
                tss = IG.tss_table(g).iloc[0]
                reg = pd.DataFrame({"chrom": str(tss["chrom"]), "start": [int(tss["tss"]) - 1000, int(g.iloc[0]["start"])],
                                    "end": [int(tss["tss"]) + 1000, int(g.iloc[0]["end"])]},
                                   index=["promoter", "gene body"])
                M, N, _ncpg = ME.region_sums(p.cd, reg)
                Mm, Nm, names = ME.mark_counts(p.cd, p.mark or p.cd.marks()[0], M, N)
                grp = p.cd.samples.loc[names, "group"].astype(str)
                order = [*grp.index[grp == p.ref], *grp.index[grp == p.test]]
                for i, part in enumerate(reg.index):
                    ok = np.asarray(Nm[i]) >= 10
                    if ok.sum() >= 2:
                        v = pd.Series(np.asarray(Mm[i], float) / np.maximum(Nm[i], 1) * 100, index=names)[ok]
                        v = v[[x for x in order if x in v.index]]
                        out.append(dict(title=f"{p.label} {part}", unit="% methylation", values=v, groups=grp[v.index],
                                        percent=True))
                continue
            row = IG.rna_by_symbol(p.res.table)["gene_id"].get(sym) if p.kind == "rna" else d["peak"]
            norm = p.res.normalized
            added = p.kind != "rna" and comb.how == "sum" and comb.gene_res.get(p.key) is not None
            if added:
                row, norm = (sym if d["peak"] is not None else None), comb.gene_res[p.key].normalized
            if row is None or norm is None or row not in norm.index or f not in p.res.samples:
                continue
            grp = p.res.samples[f].astype(str).reindex(norm.columns)
            v = norm.loc[row][[*grp.index[grp == p.ref], *grp.index[grp == p.test]]]
            out.append(dict(title=p.label if p.kind == "rna" else f"{p.label} " + (
                "peaks" if added and d["n_peaks"] > 1 else "peak"), unit="normalised reads", values=v,
                            groups=grp[v.index]))
        return out

    def _summary_line(self, comb: Combined, sym: str, name: str, info: list[dict] | None = None) -> str:
        info = info or self._card_info(comb, sym)
        by = {d["dataset"]: d for d in info}
        bits = []
        for p in comb.picks:
            d = by[p.label]
            v, call = d["lfc"], d["call"]
            at = "" if d["peak"] is None else f", {self._from(comb, d)}"
            if np.isnan(v):
                bits.append(f"{p.label}: no data ({d['missing']})")
            elif call and p.kind == "meth":
                bits.append(f"{p.label}: {'more' if call == 'up' else 'less'} methylated ({v:+.0f} percentage "
                            f"points{at})")
            elif call:
                what = "expression" if p.kind == "rna" else "signal"
                bits.append(f"{p.label} {what} {IG.fold_words(v, d['ref_mean'], d['test_mean'], p.ref, p.test)}"
                            + (f" ({at[2:]})" if at else ""))
            else:
                bits.append(f"{p.label} not significantly changed")
        rna = by[comb.rna.label] if comb.rna is not None else None
        chrom = [d for d in info if d["kind"] not in ("rna", "meth") and d["call"]]
        meth = next((d for d in info if d["kind"] == "meth" and d["call"]), None)
        end = ""
        if rna is not None and rna["call"] and chrom:
            word = {"up": "more", "down": "less"}
            against = [d for d in chrom if d["call"] != rna["call"]]
            if not against:
                end = (" Chromatin and expression point the same way, as expected for a gene "
                       + ("activated" if rna["call"] == "up" else "repressed") + " through its regulatory regions.")
            else:
                who = "; ".join(f"the {d['dataset']} peak {self._where(d['distance'])} has {word[d['call']]} signal" if comb.how != "sum" or d["n_peaks"] < 2
                                else f"the {d['dataset']} peaks nearby have {word[d['call']]} signal together"
                                for d in against)
                end = f" They do not all agree: expression goes {rna['call']}, but {who}."
                alone = comb.how not in ("sum", "mean")
                far = [d for d in against if abs(d["distance"]) > 10_000 and (alone or d["n_peaks"] < 2)]
                weak = [d for d in against if max(np.nan_to_num(d["ref_mean"]), np.nan_to_num(d["test_mean"])) < 10]
                if len(far) == len(against):
                    end += " A peak that far away may belong to another gene, so this is weak evidence."
                elif weak:
                    end += " It rests on few reads, so this is weak evidence."
        if meth is not None and rna is not None and rna["call"]:
            if meth["call"] != rna["call"]:
                end += (" Methylation and expression move in opposite directions, as expected when methylation "
                        "silences a gene.")
            else:
                end += " Methylation and expression change in the same direction (common in gene bodies)."
        return f"**{name}**, {comb.conds[0]} compared with {comb.conds[1]}: " + "; ".join(bits) + "." + end

    @classmethod
    def _from(cls, comb: Combined, d: dict) -> str:
        """Which region(s) the value of a dataset comes from, in words."""
        if comb.how in ("sum", "mean") and d["n_peaks"] > 1:
            return f"{d['n_peaks']} nearby regions together" + (", some up and some down" if d["mixed"] else "")
        return cls._where(d["distance"])

    @staticmethod
    def _where(distance: float) -> str:
        if abs(distance) <= 1000:
            return "at the TSS"
        side = "upstream" if distance < 0 else "downstream"
        return f"{abs(distance) / 1000:.0f} kb {side} of the TSS"

    def _card_motifs(self, ws, comb: Combined, pr: pd.DataFrame) -> None:
        from labseq.analysis import motifs as MO
        from labseq.modules.chrom_motifs import default_tax

        p = next((x for x in comb.chrom if x.cd.genome_fasta), None)
        if p is None:
            st.caption("Motifs: add the genome FASTA on the chromatin Import page to see which TF motifs these "
                       "regions contain.")
            return
        sub = pr[pr["dataset"] == p.label].head(6)
        if sub.empty:
            return
        try:
            from labseq.modules.chrom_motifs import _sequences

            seqs = _sequences(p.cd.genome_fasta)
            reg = p.cd.consensus.loc[p.cd.consensus.index.intersection(sub["peak"])]
            s_, idx = MO.region_sequences(seqs, reg, None)
            motifs = MO.motifs_for(default_tax(p.cd))
            hits = MO.best_hits(s_, motifs)
        except (OSError, ValueError) as e:
            st.caption(f"Motifs could not be scanned ({e}).")
            return
        enriched = set()
        for r in ws.results.get(f"motifs@{p.key}", {}).values():
            enriched |= set(r.table.index[(r.table["padj"] < 0.05) & (r.table["fold"] > 1)])
        found = [(motifs[j].label, motifs[j].label in enriched) for j in np.flatnonzero(hits.any(axis=0))]
        found.sort(key=lambda x: (not x[1], x[0]))
        if found:
            st.markdown(f"**Motifs in the {p.label} regions:** " + ", ".join(
                (f"**{lab.rsplit(' (', 1)[0]}** ★" if e else lab.rsplit(" (", 1)[0]) for lab, e in found[:20]) +
                (" …" if len(found) > 20 else ""))
            if enriched:
                st.caption("★ also enriched in a motif search of this dataset (Motifs page).")

    def _mini_browser(self, ws, comb: Combined, sym: str, name: str) -> None:
        from labseq.analysis import signal as SG

        if comb.genes is None:
            return
        g = comb.genes[comb.genes["gene_name"].astype(str).str.upper() == sym]
        if g.empty:
            return
        g = g.iloc[0]
        pad = st.select_slider("Window around the gene", [5_000, 20_000, 50_000, 100_000], 20_000, key="ig_card_pad",
                               format_func=lambda v: f"± {v // 1000} kb")
        chrom, start, end = str(g["chrom"]), max(0, int(g["start"]) - pad), int(g["end"]) + pad
        frames, groups, peaks = [], {}, {}
        for p in comb.chrom:
            bws = {s_: f for s_, f in p.cd.bigwigs.items() if s_ in p.cd.samples.index}
            if not bws:
                continue
            try:
                w = SG.window(bws, chrom, start, end, 400)
            except Exception:  # noqa: BLE001 - chromosome missing in this file
                continue
            gr = p.cd.groups()
            mean = w.T.groupby(gr.reindex(w.columns).to_numpy()).mean().T
            mean.columns = [f"{p.label} {c_}" for c_ in mean.columns]
            for c_ in mean.columns:
                groups[c_] = c_.rsplit(" ", 1)[1]
            frames.append(mean)
            peaks[f"{p.label} changed"] = self._sig_regions(p)
        from labseq.core import rnatracks as RT

        rt = RT.get(ws)
        if rt is not None and rt.bigwigs:  # RNA-seq coverage (Genome browser of RNA-seq), group means
            try:
                w = SG.window(dict(rt.bigwigs), chrom, start, end, 400)
                gr = rt.groups()
                mean = w.T.groupby(gr.reindex(w.columns).fillna("other").to_numpy()).mean().T
                mean.columns = [f"RNA-seq {c_}" for c_ in mean.columns]
                for c_ in mean.columns:
                    groups[c_] = c_.rsplit(" ", 1)[1]
                frames.append(mean)
            except Exception:  # noqa: BLE001 - other chromosome names or genome: leave RNA out
                st.caption("The RNA-seq coverage does not cover this region (other genome or chromosome names?).")
        if not frames:
            st.caption("No bigWig signal to draw around this gene.")
            return
        win = pd.concat(frames, axis=1).fillna(0)
        ui.figure(ws, "ig_card_tracks", CP.tracks(win, chrom, start, end, peaks, comb.gene_model, groups, False,
                                                  f"{name} region"),
                  lambda: CP.s_tracks(win, chrom, start, end, peaks, comb.gene_model, groups, False, f"{name} region"),
                  section=SECTION, title=f"{name}: tracks")

    # ------------------------------------------------------------------ Summary
    def _summary(self, ws, comb: Combined, setup) -> None:
        t = comb.table
        if t is None or t.empty:
            ui.problem("No combined gene table.")
            return
        n = len(comb.picks)
        c = st.columns(n + 1)
        for col, p in zip(c, comb.picks, strict=False):
            calls = t[f"{p.label} call"] if f"{p.label} call" in t.columns else pd.Series(dtype=str)
            col.metric(p.label, f"{int((calls == 'up').sum())} ↑ / {int((calls == 'down').sum())} ↓")
        tab, meas = IG.chance_overlap(self._call_table(comb))
        both = tab[tab["datasets"] == n]
        c[-1].metric("Changed in all", f"{int(both['observed'].sum()):,} of {meas:,}",
                     help="Of the genes measured in every dataset, those that change in all of them.")
        if meas:
            st.caption(f"{meas:,} genes are measured in every dataset. {int(both['observed'].sum()):,} of them change in "
                       f"all {n}; {both['expected'].sum():.0f} would by chance, if the datasets had nothing to do with "
                       "each other.")
        mixed = {p.label: int(((g["n_up"] > 0) & (g["n_down"] > 0)).sum()) for p in comb.chrom
                 if (g := comb.gene_tables.get(p.key)) is not None and len(g)}
        if any(mixed.values()):
            st.caption("Genes with regions going up and others going down: " + ", ".join(
                f"{k} {v:,}" for k, v in mixed.items()) + ". Their column 'peaks up / down' in the table shows both.")
        with ui.guarded("Changes across datasets"):
            self._change_heat(ws, comb)
        st.dataframe(t, width="stretch", height=320)
        ui.table_download(t, "integrated genes", "ig_sum_tbl")
        st.markdown("**Motifs in regions changing in all chromatin datasets**")
        self._both_motifs(ws, comb)

    @staticmethod
    def _call_table(comb: Combined) -> pd.DataFrame:
        """Genes x datasets: 'up', 'down' or '', missing where a dataset has no value for the gene."""
        t = comb.table
        return pd.DataFrame({p.label: t[f"{p.label} call"].where(t[f"{p.label} log2FC"].notna()) for p in comb.picks
                             if f"{p.label} call" in t})

    @staticmethod
    def _chance(calls: pd.DataFrame, what: str, key: str) -> None:
        """Observed overlaps next to the number expected by chance."""
        tab, n = IG.chance_overlap(calls)
        tab = tab[tab["datasets"] >= 2]
        with st.expander(f"More than by chance? ({n:,} {what} measured in every dataset)", icon=":material/casino:"):
            if tab.empty:
                st.caption(f"No {what} changed in two or more datasets among those measured in every dataset.")
                return
            st.caption(f"Only {what} measured in every dataset count here, so the numbers are smaller than in the plot. "
                       "Each row is exactly that combination, with no change in the other datasets. Expected: how many "
                       "there would be if the datasets changed independently of each other. A ratio near 1 means the "
                       "overlap says nothing.")
            st.dataframe(tab, hide_index=True, width="stretch",
                         column_config={"expected": st.column_config.NumberColumn(format="%.1f"),
                                        "ratio": st.column_config.NumberColumn("times chance", format="%.1f")})
            ui.table_download(tab, f"overlap against chance {what}", key, index=False)

    # ---------------------------------------------------------- heatmap of the changes across datasets
    HEAT_GENES = {"top": "Changed in most datasets", "list": "A saved gene list", "set": "A pathway / GO term", "pattern": "A pattern of change"}
    HEAT_GROUPS = {"none": "None", "agree": "Datasets agree / disagree", "pattern": "Pattern of change"}
    WANT = {"any": "any", "up": "up", "down": "down", "changed": "changed", "same": "not changed"}

    @staticmethod
    def _word(p: Pick, d: str) -> str:
        return {"up": "more", "down": "less"}.get(d, d) + " methylated" if p.kind == "meth" and d in ("up", "down") \
            else d

    def _gene_changes(self, comb: Combined, how: str) -> dict[str, pd.DataFrame]:
        """Per dataset: lfc, padj and a line about the peak behind it, by upper-case symbol."""
        out = {}
        for p in comb.picks:
            if p.kind == "rna":
                r = IG.rna_by_symbol(p.res.table)
                base = r["baseMean"] if "baseMean" in r else pd.Series(np.nan, index=r.index)
                out[p.label] = pd.DataFrame({"lfc": r["log2FoldChange"], "padj": r["padj"],
                                             "note": [f"mean count {b:,.0f}" if pd.notna(b) else "" for b in base]})
                continue
            links = comb.links.get(p.key)
            if links is None or links.empty:
                continue
            g = comb.gene_tables[p.key] if how == comb.how else gene_table(comb, p, how)
            reg = p.cd.consensus
            what = "region" if p.kind == "meth" else "peak"
            notes = []
            for pk, dist, k, u, w in zip(g["peak"], g["distance"], g["n_peaks"], g["n_up"], g["n_down"], strict=True):
                if how in ("mean", "sum") and k > 1:
                    notes.append(f"{'mean' if how == 'mean' else 'sum'} of {int(k)} {what}s: {int(u)} up, {int(w)} down")
                    continue
                at = f"{reg.at[pk, 'chrom']}:{int(reg.at[pk, 'start']):,}-{int(reg.at[pk, 'end']):,}" \
                    if pk in reg.index else str(pk)
                notes.append(f"{what} {at}, {abs(dist) / 1000:.1f} kb from the TSS"
                             + (f" (1 of {int(k)})" if k > 1 else ""))
            out[p.label] = pd.DataFrame({"lfc": g["lfc"], "padj": g["padj"], "note": notes}, index=g.index)
        return out

    def _heat_symbols(self, ws, comb: Combined, calls: pd.DataFrame, mode: str) -> tuple[list[str], str] | None:
        """The genes the person asked for (upper-case symbols) and a name for them; None after a message."""
        by = {p.label: p for p in comb.picks}
        if mode == "list":
            store = ws.store("genelists")
            if not store:
                ui.note("No saved gene lists yet. Save one from a plot, a table or the Gene lists page.")
                return None
            from labseq.analysis.genelists import to_symbols

            nm = st.selectbox("Gene list", list(store), key="ig_sum_list")
            names = ws.counts.gene_names if ws.counts is not None else pd.Series(dtype=str)
            return [g.upper() for g in to_symbols(store[nm].genes, names)], nm
        if mode == "set":
            got = ui.gene_set_picker("ig_sum_gs", ws)
            if got is None:
                return None
            sets = got[1]
            here = {n: sum(str(g).upper() in calls.index for g in v) for n, v in sets.items()}
            opts = sorted((n for n in sets if here[n]), key=str.casefold)
            if not opts:
                ui.problem("None of these gene sets has a gene in your data. Check the organism.")
                return None
            nm = st.selectbox("Pathway / term", opts, key="ig_sum_term",
                              format_func=lambda n: f"{n} ({here[n]} of {len(sets[n])} genes in the data)")
            return [str(g).upper() for g in sets[nm]], nm
        if mode == "pattern":
            c = st.columns(max(2, len(calls.columns)))
            ok = pd.Series(True, index=calls.index)
            said = []
            for col, lab in zip(c, calls.columns, strict=False):
                w = col.selectbox(lab, list(self.WANT), key=f"ig_sum_pat_{by[lab].key}",
                                  format_func=lambda d, p_=by[lab]: self._word(p_, self.WANT[d]))
                if w == "any":
                    continue
                ok &= {"up": calls[lab] == "up", "down": calls[lab] == "down", "changed": calls[lab] != "",
                       "same": calls[lab] == ""}[w]
                said.append(f"{lab} {self._word(by[lab], self.WANT[w])}")
            if not said:
                st.info("Choose what each dataset should do, for example RNA-seq up and methylation less methylated.",
                        icon=":material/tune:")
                return None
            return list(calls.index[ok]), ", ".join(said)
        return list(calls.index), "changed genes"

    def _change_heat(self, ws, comb: Combined) -> None:
        by = {p.label: p for p in comb.picks if p.kind == "rna" or p.key in comb.gene_tables}
        meth = [p for p in by.values() if p.kind == "meth"]
        first = next((p for p in by.values() if p.kind != "meth"), next(iter(by.values())))
        # gene ID (the symbol for genes without RNA data) -> upper-case symbol
        every = pd.Series(comb.table.index, index=comb.table.index)
        if comb.rna is not None:
            r = IG.rna_by_symbol(comb.rna.res.table)
            every = pd.concat([pd.Series(r.index, index=r["gene_id"].astype(str)), every[~every.index.isin(r.index)]])
        own_ids = ui.paste_genes(ws, "ig_sum", every,
                                 help="Symbols or Ensembl IDs, separated by commas, spaces or new lines. The heatmap "
                                      "then shows exactly these genes, changed or not.", note=ui.ONLY_YOURS, save=False)
        mine = list(dict.fromkeys(every.loc[own_ids])) if own_ids else []
        c = st.columns([2.2, 1.6, 1.8, 1.2])
        mode = c[0].selectbox("Genes", list(self.HEAT_GENES),
                              format_func=self.HEAT_GENES.get, key="ig_sum_mode", disabled=bool(mine))
        show = c[1].selectbox("In the cells", ["stars", "values", "none"], key="ig_sum_show",
                              format_func={"stars": "Stars (adjusted p)", "values": "Values and stars",
                                           "none": "Nothing"}.get,
                              help="* p < 0.05, ** p < 0.01, *** p < 0.001, all adjusted for multiple testing.")
        group = c[2].selectbox("Group genes by", list(self.HEAT_GROUPS), format_func=self.HEAT_GROUPS.get,
                               key="ig_sum_group", help="Agree: every changed dataset points the same way. Less "
                                                        "methylation counts as pointing up, because it usually goes "
                                                        "with a more active gene.")
        k = c[3].number_input("At most genes", 5, 300, 40, 5, key="ig_sum_n", disabled=bool(mine))
        with st.expander("More settings", icon=":material/tune:"):
            c = st.columns([3, 2.4, 1.4])
            use = c[0].multiselect("Datasets, in this order", list(by), default=list(by), key="ig_sum_sets")
            how = c[1].selectbox("For ATAC, ChIP and methylation use", list(IG.PEAK_CHOICES),
                                 format_func=IG.PEAK_CHOICES.get, key="ig_sum_peak",
                                 index=list(IG.PEAK_CHOICES).index(comb.how),
                                 help="A gene can have several linked peaks or regions. Hover a cell to see which one "
                                      "is shown and how far it is from the gene.")
            own = c[2].selectbox("Colour range", ["own", "same"], key="ig_sum_range",
                                 format_func={"own": "Own for each dataset", "same": "Same for all log2FC"}.get)
            c = st.columns(5)
            alpha = c[0].number_input("Adjusted p below", 0.0001, 1.0, float(first.alpha), 0.01, format="%.4g",
                                      key="ig_sum_alpha")
            cut = c[1].number_input("log2FC at least", 0.0, 10.0, float(first.lfc), 0.25, key="ig_sum_lfc")
            mcut = c[2].number_input("Δ methylation at least (%)", 0.0, 100.0, float(meth[0].lfc), 5.0,
                                     key="ig_sum_mcut") if meth else 0.0
            cap = c[3].number_input("Strongest colour at log2FC", 1.0, 15.0, 5.0, 0.5, key="ig_sum_cap",
                                    help="Larger changes get the same end colour. Hover shows the real value.")
            least = c[4].number_input("Changed in at least", 0, max(1, len(use)), min(1, len(use)), key="ig_sum_least",
                                      help="Number of datasets. Used for 'Changed in most datasets' and 'A pattern'.")
            c = st.columns([2, 1, 1, 1])
            cl = c[0].selectbox("Cluster", list(IP.CLUSTER_CHOICES), format_func=IP.CLUSTER_CHOICES.get, index=3,
                                key="ig_sum_cluster", help="Group genes with similar changes, and datasets that "
                                                           "change alike (hierarchical clustering).")
            method = c[1].selectbox("Linkage", ["average", "complete", "ward", "single"], key="ig_sum_link",
                                    disabled=cl == "none")
            metric = c[2].selectbox("Distance", ["euclidean", "correlation"], key="ig_sum_metric",
                                    disabled=cl == "none" or method == "ward",
                                    help="Correlation groups genes by the pattern of change, euclidean also by its "
                                         "size.")
            dend = c[3].toggle("Dendrograms", True, key="ig_sum_dend", disabled=cl == "none")
        if not use:
            st.info("Choose at least one dataset under 'More settings'.", icon=":material/tune:")
            return
        ch = {n: g for n, g in self._gene_changes(comb, how).items() if n in use}
        use = [n for n in use if n in ch]
        lfc = pd.DataFrame({n: ch[n]["lfc"] for n in use})
        padj = pd.DataFrame({n: ch[n]["padj"] for n in use}).reindex(lfc.index)
        note = pd.DataFrame({n: ch[n]["note"] for n in use}).reindex(lfc.index)
        calls = pd.DataFrame({n: IG.call(lfc[n], padj[n].fillna(1), alpha, mcut if by[n].kind == "meth" else cut)
                              for n in use})
        n_ch = (calls != "").sum(axis=1)
        got = (mine, "my genes") if mine else self._heat_symbols(ws, comb, calls, mode)
        if got is None:
            return
        syms, label = got
        sel = lfc.index[lfc.index.isin(set(syms))]
        if mine or mode in ("list", "set"):
            gone = [g for g in dict.fromkeys(syms) if g not in lfc.index]
            if gone and (mine or mode != "set"):
                st.caption(f"Not in any of these datasets: {', '.join(gone[:15])}{' …' if len(gone) > 15 else ''}.")
        else:
            sel = sel[n_ch[sel] >= int(least)]
        if not len(sel):
            ui.problem("No gene fits these settings. Loosen the cut-offs or 'Changed in at least' (More settings), or "
                       "choose other genes.", what="Nothing to show")
            return
        # most datasets first, then the smallest adjusted p
        rank = pd.DataFrame({"n": -n_ch[sel], "p": padj.loc[sel].min(axis=1).fillna(1)}).sort_values(["n", "p"])
        sel = rank.index[: 300 if mine else int(k)]
        if len(rank) > len(sel):
            st.caption(f"Showing {len(sel)} of {len(rank):,} genes: changed in most datasets first, then the smallest "
                       "adjusted p.")
        names = comb.table["gene_name"].reindex(sel).fillna(pd.Series(sel, index=sel)).astype(str)
        parts = [d.loc[sel].set_axis(names.to_numpy()) for d in (lfc, padj, note, calls)]
        m, pv, hv, cv = parts
        groups = None
        if group != "none":
            groups = IG.change_groups(cv, [n for n in use if by[n].kind == "meth"], group)
        args = dict(units={n: "% methylation" if by[n].kind == "meth" else "log2FC" for n in use}, padj=pv,
                    own=own == "own", cap=float(cap), show=show, groups=groups, cluster=cl, dendrograms=dend,
                    method=method, metric="euclidean" if method == "ward" else metric, hover=hv,
                    title=f"Changes across datasets: {label}"[:90])
        ev = ui.figure(ws, "ig_sum_heat", IP.change_heatmap(m, **args), lambda: IP.s_change_heatmap(m, **args),
                       section=SECTION, title="Changes across datasets", select=True,
                       caption=f"{comb.conds[0]} vs {comb.conds[1]}: red = more in {comb.conds[0]}. Each column has its "
                               "own colour range (under its name); larger changes get the end colour. Grey: the gene "
                               "has no linked peak or no data there. Stars: adjusted p. Hover a cell for the peak "
                               "behind it, click it for the gene's card.")
        ids = P.selected_gene_ids(ev) if ev is not None else []
        if ids and st.session_state.get("ig_sum_last") != tuple(ids):
            st.session_state["ig_sum_last"] = tuple(ids)
            st.session_state["ig_sum_gene"] = ids[0]
            st.session_state["ig_gene_next"] = ids[0].upper()
        c = st.columns([2, 2, 1.4], vertical_alignment="bottom")
        nm = c[0].text_input("Name for this gene list", f"Changes: {label}"[:60], key=f"ig_sum_name_{'own' if mine else mode}")
        if c[1].button(f"Save these {len(sel)} genes as a list", key="ig_sum_save", icon=":material/playlist_add:"):
            self._save_genes(ws, nm, list(sel), comb, "sum")
        tab = pd.concat({"change": m, "adjusted p": pv, "from": hv}, axis=1)
        tab.columns = [f"{b} {a}" for a, b in tab.columns]
        with c[2]:
            ui.table_download(tab.rename_axis("gene").reset_index(), "changes across datasets", "ig_sum_htbl")
        self._quick_card(ws, comb, "ig_sum_gene", "ig_sum_card")

    def _both_motifs(self, ws, comb: Combined) -> None:
        from labseq.analysis import motifs as MO
        from labseq.modules.chrom_motifs import _sequences, default_tax

        p0 = comb.chrom[0]
        reg = self._sig_regions(p0)
        for p in comb.chrom[1:]:
            ov = IG.overlaps(reg, self._sig_regions(p))
            reg = reg.loc[ov["a"].unique()] if len(ov) else reg.iloc[:0]
        if comb.rna is not None:
            r = IG.rna_by_symbol(comb.rna.res.table)
            c = IG.call(r["log2FoldChange"], r["padj"].fillna(1), comb.rna.alpha, comb.rna.lfc)
            lk = comb.links.get(p0.key, pd.DataFrame(columns=["peak", "sym"]))
            keep = set(lk.loc[lk["sym"].isin(c[c != ""].index), "peak"])
            reg_rna = reg.loc[reg.index.intersection(list(keep))]
            st.caption(f"{len(reg):,} {p0.label} regions change in every chromatin dataset; {len(reg_rna):,} of them "
                       "are linked to a changed gene.")
            use_rna = st.toggle("Only regions linked to a changed gene", value=len(reg_rna) >= 20, key="ig_mo_rna")
            if use_rna:
                reg = reg_rna
        else:
            st.caption(f"{len(reg):,} {p0.label} regions change in every chromatin dataset.")
        if not p0.cd.genome_fasta:
            ui.problem("Motif search needs the genome FASTA: add it on the chromatin Import page.")
            return
        if len(reg) < 20:
            ui.problem(f"Only {len(reg)} regions: too few for a motif test (at least 20). Loosen the cut-offs.")
            return
        if st.button("Find motifs in these regions", key="ig_mo_go", icon=":material/play_arrow:"):
            seqs = _sequences(p0.cd.genome_fasta)
            tax = default_tax(p0.cd)
            res = ui.long_task("Scanning motifs", MO.motif_enrichment, seqs, reg, MO.motifs_for(tax), 200,
                               p0.cd.consensus, 2, MO.MATCH_P, 2000, 0, "Changed in all datasets", estimate=40)
            res.settings["tax"] = tax
            ws.store(f"motifs@{p0.key}")[f"Integration: changed in all ({tax})"] = res
            st.session_state["ig_mo_res"] = True
        res = ws.store(f"motifs@{p0.key}").get(f"Integration: changed in all ({default_tax(p0.cd)})")
        if res is not None:
            self._motif_views(ws, comb, res, reg)
            st.caption(f"Also saved on the Motifs page of {p0.label}.")

    MOTIF_VIEWS = ["Dot plot", "Logos", "Enrichment bubbles", "Top motifs (−log10 p)", "Across datasets",
                   "Position around centre", "Motif families"]

    def _motif_views(self, ws, comb: Combined, res, reg: pd.DataFrame) -> None:
        """Plots of the motifs found in the regions that change in every chromatin dataset."""
        from labseq.analysis import motifs as MO

        t = res.table
        by_label = {m.label: m for m in MO.motifs_for(None)}
        c = st.columns([4, 1, 1])
        view = c[0].selectbox("Plot", self.MOTIF_VIEWS, key="ig_mo_view")
        top = c[1].number_input("Motifs", 5, 60, 20, key="ig_mo_top")
        tf = None
        if comb.rna is not None:
            by_rna = c[2].toggle("Colour by TF's RNA change", False, key="ig_mo_tfrna",
                                 help="Colour each motif by the RNA-seq log2FC of its own transcription factor "
                                      "(grey: TF not measured). A TF that is up and whose motif is enriched is a "
                                      "good driver candidate.")
            if by_rna:
                tf = IP.tf_rna_change(t.index, IG.rna_by_symbol(comb.rna.res.table))
        sig = t[t["fold"] > 1]
        name = "changed in all"
        with ui.guarded(view):
            if view == "Dot plot":
                ui.figure(ws, "ig_mo_dots", CP.motif_dots(sig, int(top), "Motifs: changed in all"),
                          lambda: CP.s_motif_dots(sig, int(top), "Motifs: changed in all"),
                          section=SECTION, title="Motifs in regions changed in all datasets")
            elif view == "Logos":
                logos = {lab: by_label[lab].counts for lab in t.index[:200] if lab in by_label}
                n = min(int(top), 30)
                ui.figure(ws, "ig_mo_logos", CP.motif_ranked(t, logos, n, f"Top motifs: {name}"),
                          lambda: CP.s_motif_ranked(t, logos, n, f"Top motifs: {name}"), section=SECTION,
                          title="Motif logos: changed in all")
            elif view == "Enrichment bubbles":
                nl = st.slider("Labelled motifs", 0, 40, 12, key="ig_mo_bub_lab")
                ui.figure(ws, "ig_mo_bubbles", IP.motif_bubbles(t, res.n_target, int(top), tf, nl),
                          lambda: IP.s_motif_bubbles(t, res.n_target, int(top), tf, nl), section=SECTION,
                          title="Motif enrichment vs significance")
                st.caption("Right: more enriched; up: more significant; bubble size: regions with the motif. " +
                           ("Colour: the TF's own RNA-seq change." if tf is not None else "Colour: motif family."))
            elif view == "Top motifs (−log10 p)":
                ui.figure(ws, "ig_mo_pbars", IP.motif_pbars(t, int(top), tf),
                          lambda: IP.s_motif_pbars(t, int(top), tf), section=SECTION,
                          title="Top motifs by significance")
            elif view == "Across datasets":
                self._motifs_across(ws, comb, res, int(top))
            elif view == "Position around centre":
                self._motif_positions(ws, comb, res, reg, by_label)
            else:
                self._motif_families(ws, res, by_label, int(top))
        if tf is not None:
            show = tf.join(t[["fold", "padj"]]).dropna(subset=["tf_lfc"]).head(40)
            if len(show):
                st.dataframe(show.rename(columns={"tf_gene": "TF gene", "tf_lfc": "TF log2FC (RNA)",
                                                  "tf_padj": "TF padj (RNA)", "fold": "motif enrichment",
                                                  "padj": "motif padj"}), width="stretch", height=220)

    def _motifs_across(self, ws, comb: Combined, res, top: int) -> None:
        from labseq.analysis import motifs as MO
        from labseq.modules.chrom_motifs import _sequences, default_tax

        results = {"Changed in all": res}
        missing = []
        for p in comb.chrom:
            r = ws.store(f"motifs@{p.key}").get(f"Integration: changed in {p.label} ({default_tax(p.cd)})")
            if r is not None:
                results[p.label] = r
            elif p.cd.genome_fasta:
                missing.append(p)
        if missing and st.button(f"Scan the changed regions of {', '.join(p.label for p in missing)}",
                                 key="ig_mo_across_go", icon=":material/play_arrow:"):
            for p in missing:
                reg = self._sig_regions(p)
                if len(reg) < 20:
                    continue
                tax = default_tax(p.cd)
                r = ui.long_task(f"Scanning motifs in {p.label}", MO.motif_enrichment, _sequences(p.cd.genome_fasta),
                                 reg, MO.motifs_for(tax), 200, p.cd.consensus, 2, MO.MATCH_P, 2000, 0,
                                 f"Changed in {p.label}", estimate=40)
                r.settings["tax"] = tax
                ws.store(f"motifs@{p.key}")[f"Integration: changed in {p.label} ({tax})"] = r
                results[p.label] = r
        if len(results) < 2:
            st.info("Scan each dataset's own changed regions to compare the motifs across datasets.",
                    icon=":material/info:")
            return
        tabs_ = {k: r.table for k, r in results.items()}
        best = pd.concat([t_["pvalue"] for t_ in tabs_.values()], axis=1).min(axis=1).sort_values()
        rows = best.index[:top]
        m = pd.DataFrame({k: t_["log2_fold"].reindex(rows) for k, t_ in tabs_.items()})
        star = pd.DataFrame({k: np.where(t_["padj"].reindex(rows) < 0.05, "*", "") for k, t_ in tabs_.items()},
                            index=rows)
        m.index = star.index = [str(i).rsplit(" (", 1)[0] for i in rows]
        keep = ~m.index.duplicated()
        m, star = m[keep], star[keep]
        ui.figure(ws, "ig_mo_across", P.matrix_heatmap(m, "Motifs across datasets", True, "log2 fold", star),
                  lambda: S.matrix_heatmap(m, "Motifs across datasets", True, "log2 fold", star), section=SECTION,
                  title="Motifs across datasets")
        st.caption("Enrichment of each motif in the regions that change in each dataset, and in those changing in "
                   "all. \\* adjusted p < 0.05.")

    def _motif_positions(self, ws, comb: Combined, res, reg: pd.DataFrame, by_label) -> None:
        from labseq.analysis import motifs as MO
        from labseq.modules.chrom_motifs import _sequences

        p0 = comb.chrom[0]
        t = res.table
        c = st.columns([3, 1])
        mot = c[0].multiselect("Motifs", list(t.index[:100]), default=list(t[t["fold"] > 1].index[:3]),
                               max_selections=6, key="ig_mo_pos_m")
        width = c[1].number_input("Window (bp)", 100, 2000, 400, 100, key="ig_mo_pos_w")
        if not mot:
            ui.problem("Pick at least one motif.")
            return
        seqs = _sequences(p0.cd.genome_fasta)
        offs = {}
        for lab in mot:
            m = by_label.get(lab)
            if m is not None:
                offs[lab.rsplit(" (", 1)[0]] = MO.motif_sites(seqs, reg, m, MO.cut_of(res.settings),
                                                             int(width), 5000)["offset"].to_numpy()
        if not any(len(v) for v in offs.values()):
            ui.problem("None of these motifs occurs in the regions. Pick other motifs or a larger region set.")
            return
        ui.figure(ws, "ig_mo_pos", CP.motif_position(offs, int(width), 10, "Motif position around the region centre"),
                  lambda: CP.s_motif_position(offs, int(width), 10, "Motif position around the region centre"),
                  section=SECTION, title="Motif position: changed in all")
        st.caption("A peak at 0 means the motif sits at the centre of the changing regions (the TF likely drives "
                   "them); a flat line means it is there by chance. " +
                   ", ".join(f"{n}: {len(v):,} matches" for n, v in offs.items()))

    def _motif_families(self, ws, res, by_label, top: int) -> None:
        from labseq.analysis import motifs as MO

        t = res.table
        thr = st.slider("Similarity to group together", 0.4, 0.95, 0.7, 0.05, key="ig_mo_fam_thr",
                        help="Motifs whose letters match at least this well count as one family (e.g. AP-1, ETS).")
        keep = [lab for lab in t[t["fold"] > 1].index[: max(top, 10)] if lab in by_label]
        if len(keep) < 3:
            ui.problem("Fewer than 3 motifs are enriched, so there is nothing to group. Use a larger region set.")
            return
        sim = MO.similarity_matrix([by_label[x] for x in keep])
        fam = MO.collapse_families(t, MO.motif_clusters(sim, thr))
        st.markdown(f"**{len(fam)} groups of similar motifs** among the top {len(keep)}")
        st.dataframe(fam, hide_index=True, width="stretch", height=260,
                     column_config={"padj": st.column_config.NumberColumn(format="%.2e"),
                                    "fold": st.column_config.NumberColumn(format="%.2f")})
        ui.table_download(fam, "motif families changed in all", "ig_mo_fam_dl")
        m = sim.copy()
        m.index = m.columns = [i.rsplit(" (", 1)[0] for i in m.index]
        ui.figure(ws, "ig_mo_fam_heat", P.matrix_heatmap(m, "Motif similarity", False, "similarity", None,
                                                         cluster_cols=True),
                  lambda: S.matrix_heatmap(m, "Motif similarity", False, "similarity", None, cluster_cols=True),
                  section=SECTION, title="Motif families: changed in all")

    # ------------------------------------------------------------------ TF network
    NET_NOTE = "A motif means the TF could bind there, not that it does: ChIP-seq or CUT&RUN shows binding."
    NET_VIEWS = ["Network", "Draggable network", "TF × target heatmap", "Chord diagram", "TF modules"]

    @staticmethod
    def _net_default(results: list[str]) -> str:
        """The motif result to start with: the latest one of changed peaks, else the latest."""
        return next((r for r in reversed(results) if not r.startswith("All consensus")), results[-1])

    def _net_edges(self, ws, comb: Combined, p, rn: str, n_tf: int, direction: str
                   ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Edges TF -> gene for one chromatin dataset (motif scan of its changed peaks is cached), and how much more
        often the TFs' target genes change than other genes near changed peaks."""
        from labseq.analysis import motifs as MO
        from labseq.modules.chrom_motifs import _sequences

        t = ws.results.get(f"motifs@{p.key}", {})[rn].table
        top = [lab for lab in t[(t["fold"] > 1) & (t["padj"] < 0.05)].index[: int(n_tf)]]
        if not top:
            return None
        reg = self._sig_regions(p, "both" if direction == "changed" else direction)
        if reg.empty:
            return pd.DataFrame(columns=["tf", "gene", "n_peaks", "rna_lfc", "direction"]), pd.DataFrame()
        by = {m.label: m for m in MO.motifs_for(None)}
        ck = (p.key, rn, tuple(top), hash(tuple(reg.index)))
        cache = ws.cache.setdefault("ig_net", {})
        if ck not in cache:
            seqs = _sequences(p.cd.genome_fasta)
            s_, idx = MO.region_sequences(seqs, reg, 200)
            hits = MO.best_hits(s_, [by[x] for x in top if x in by])
            cache[ck] = pd.DataFrame(hits, index=idx, columns=[x.rsplit(" (", 1)[0] for x in top if x in by])
        args = cache[ck], comb.links[p.key], comb.rna.res.table, comb.rna.alpha, comb.rna.lfc
        return IG.tf_edges(*args), IG.tf_ranking(*args)

    def _network(self, ws, comb: Combined, setup) -> None:
        if comb.rna is None:
            ui.problem("The TF → target network links motifs in changed chromatin to changed genes: add an RNA-seq "
                       "comparison to the selection.")
            return
        ready = [x for x in comb.chrom if x.cd.genome_fasta and ws.results.get(f"motifs@{x.key}")]
        if not ready:
            missing = [x.label for x in comb.chrom if not x.cd.genome_fasta]
            ui.problem("Run a motif search on a chromatin dataset first (Motifs page, or 'Find motifs' in the Summary "
                       "tab): the network uses its enriched motifs."
                       + (f" {', '.join(missing)} also need the genome FASTA (chromatin Import page)." if missing
                          else ""))
            return
        c = st.columns([2, 1.3, 2.4])
        view = c[0].selectbox("View", self.NET_VIEWS, key="ig_net_view")
        targets = c[1].selectbox("Target genes", list(IG.NET_TARGETS), key="ig_net_tgt",
                                 format_func=IG.NET_TARGETS.get)
        focus_at = c[2].empty()  # filled below, once the links are known
        more = st.expander("More settings", icon=":material/tune:")
        with more:
            c = st.columns([3, 3, 1.2, 1.2])
        src = c[0].multiselect("Motifs from (mark / dataset)", [x.label for x in ready], default=[ready[0].label],
                               key="ig_net_srcs", help="Several datasets: their links are pooled; a TF found in "
                               "both counts the peaks of both.")
        picks = [x for x in ready if x.label in src]
        if not picks:
            ui.problem("Choose at least one dataset (More settings).")
            return
        if len(picks) == 1:
            res = list(ws.results[f"motifs@{picks[0].key}"])
            rns = {picks[0].key: c[1].selectbox("Motif result", res, index=res.index(self._net_default(res)),
                                                key="ig_net_res")}
        else:
            rns = {x.key: self._net_default(list(ws.results[f"motifs@{x.key}"])) for x in picks}
            c[1].caption("Motif results used:\n\n" + "\n\n".join(f"{x.label}: {rns[x.key]}" for x in picks))
        n_tf = c[2].number_input("Motifs scanned", 3, 40, 15, key="ig_net_ntf",
                                 help="Top enriched motifs scanned in the changed peaks.")
        direction = c[3].selectbox("Peaks", ["changed", "up", "down"], key="ig_net_dir")
        general = [x.label for x in picks if rns[x.key].startswith("All consensus")]
        if general:
            ui.note(f"The motifs come from **all** peaks of {', '.join(general)}, so they are typical of the tissue "
                    "rather than of the change. For motifs behind the change, run a motif search on the changed peaks "
                    "(Motifs page, or 'Find motifs' in the Summary tab).")
        parts, ranks = [], []
        for x in picks:
            e = self._net_edges(ws, comb, x, rns[x.key], int(n_tf), direction)
            if e is None:
                st.caption(f"{x.label}: no significantly enriched motifs in '{rns[x.key]}'.")
                continue
            parts.append(e[0].assign(dataset=x.label))
            ranks.append(e[1])
        edges = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if edges.empty:
            ui.problem("No changed gene is linked to a changed peak with these motifs. Choose more TFs, or loosen the cut-offs in the setup above.")
            return

        with more:
            f = st.columns([1.2, 1.2, 2, 2, 1.2], vertical_alignment="bottom")
        top_n = f[0].number_input("Top TFs", 2, 60, 12, key="ig_net_top", help="TFs whose target genes change more often than "
                                "expected come first.")
        min_pk = f[1].number_input("Min peaks per link", 1, 20, 1, key="ig_net_minpk")
        only_expr = f[2].toggle("Only expressed TFs", True, key="ig_net_expr",
                                help="Leaves out TFs with fewer than 10 normalised reads on average in the RNA-seq "
                                     "data: a TF that is not there cannot bind.")
        grouped = f[3].toggle("Group similar motifs", True, key="ig_net_group",
                              help="TFs of one family bind nearly the same sequence and so get nearly the same "
                                   "targets (at least half in common). They are drawn once, under the name of the "
                                   "best expressed member; '+2' means two more could be meant.")
        n_lab = f[4].number_input("Label genes", 0, 100, 0, key="ig_net_lab",
                                  help="Label the most changed genes.") if view == "Network" else 0
        info = IG.tf_info(edges["tf"].unique(), comb.rna.res.table,
                          ws.counts.gene_names if ws.counts is not None else None)
        low = info.index[info["status"] == "low"]
        if only_expr and len(low):
            edges = edges[~edges["tf"].isin(low)]
            st.caption(f"Left out, not expressed in the RNA-seq data: {', '.join(info['symbol'][low].unique())}.")
            if edges.empty:
                ui.problem("None of these TFs is expressed in the RNA-seq data. Turn off 'Only expressed TFs' (More "
                           "settings) to see them anyway.")
                return
        if grouped:
            from labseq.analysis import motifs as MO

            edges, nodes_t = IG.group_similar_tfs(edges, info, {m.name: m.family for m in MO.motifs_for(None)})
        else:
            edges = edges.assign(tf=edges["tf"].astype(str).map(info["symbol"]))
            nodes_t = info.reset_index(drop=True).assign(tf=info["symbol"].to_numpy(), similar="", motif=info.index)
        nodes_t = nodes_t.drop_duplicates("tf").set_index("tf")
        # drivers first: TFs whose targets change more often than other genes near changed peaks
        rank = pd.concat(ranks).sort_values("pvalue")
        rank = rank[~rank.index.duplicated()].reindex(nodes_t["motif"]).set_axis(nodes_t.index)
        rank = rank.sort_values("pvalue", kind="stable")
        drivers = list(rank.index[(rank["padj"] < 0.05)])
        if drivers:
            st.caption(f":green[●] The target genes of {', '.join(drivers[:8])}{' …' if len(drivers) > 8 else ''} change "
                       "more often than other genes near changed peaks (adjusted p < 0.05).")
        else:
            st.caption(":orange[●] No TF stands out: genes with a motif in their changed peaks do not change more often "
                       "than genes without it. The network shows possible links, not likely drivers.")

        # focus (a click on a TF in the network sets it)
        all_e = IG.collapse_edges(IG.filter_edges(edges, None, targets, int(min_pk)))
        nxt = st.session_state.pop("ig_net_focus_next", None)
        tf_opts = [x for x in rank.index if x in set(all_e["tf"])] if len(all_e) else []
        g_opts = sorted(all_e["gene"].astype(str).unique()) if len(all_e) else []
        opts = ["(none)"] + [f"TF: {t_}" for t_ in tf_opts] + [f"Gene: {g_}" for g_ in g_opts]
        if nxt in opts:
            st.session_state["ig_net_focus"] = nxt
        if st.session_state.get("ig_net_focus") not in opts:
            st.session_state["ig_net_focus"] = "(none)"
        focus = focus_at.selectbox("Focus on", opts, key="ig_net_focus",
                                   help="One TF and its target genes, or one gene and the TFs that may control it. "
                                        "Clicking a TF in the network focuses on it.")
        layout = "spring"
        if view in ("Network", "Draggable network"):
            with more:
                layout = st.selectbox("Layout", list(IP.NET_LAYOUTS), format_func=IP.NET_LAYOUTS.get,
                                      key="ig_net_layout")
        ftf = focus[4:] if focus.startswith("TF: ") else None
        fgene = focus[6:] if focus.startswith("Gene: ") else None
        draw = IG.collapse_edges(IG.filter_edges(edges, int(top_n), targets, int(min_pk), focus_tf=ftf,
                                                 focus_gene=fgene, order=list(rank.index)))
        if draw.empty:
            ui.problem("Nothing left with these filters: lower 'Min peaks per link' or show both directions.")
            return
        if len(draw) > 1500:
            draw = draw.sort_values("rna_lfc", key=abs, ascending=False).head(1500)
            st.caption("Showing the 1,500 links to the most changed genes.")
        min_shared = st.session_state.get("ig_net_shared", 0.2)
        mods, sim = IG.tf_modules(draw, float(min_shared))
        mod_of = dict(zip(mods["tf"], mods["module"], strict=True))
        tf_lfc = {tf: nodes_t["lfc"].get(tf, np.nan) for tf in draw["tf"].unique()}
        title = "TF → target genes" + (f": {ftf}" if ftf else f": {fgene}" if fgene else "")

        if view == "Network":
            ev = ui.figure(ws, "ig_net", IP.tf_network(draw, tf_lfc, title, layout, mod_of, int(n_lab)),
                           lambda: IP.s_tf_network(draw, tf_lfc, title, layout, mod_of, int(n_lab)), section=SECTION,
                           title=title, select=True,
                           caption="Diamonds: TF motifs (size = target genes, colour = TF module); circles: changed "
                                   "genes linked to a changed peak with that motif (colour = RNA change, size = number "
                                   "of TFs); line width = peaks behind the link. Scroll to zoom, drag to pan, hover "
                                   "for details. Click a gene for its card, a TF to focus on it. " + self.NET_NOTE)
            self._net_click(ev)
        elif view == "Draggable network":
            import streamlit.components.v1 as components

            page = IP.network_html(draw, layout, mod_of, title)
            components.html(page, height=640, scrolling=False)
            st.caption("Drag nodes to tidy the picture, scroll to zoom, drag the background to pan, double-click a TF "
                       "to show only its genes. Download it as a page that opens in any browser.")
            st.download_button("Download this network (HTML)", page.encode(), "tf_network.html", "text/html",
                               key="ig_net_html", icon=":material/download:")
        elif view == "TF × target heatmap":
            mg = st.slider("Genes shown", 10, 200, 60, 10, key="ig_net_hm_n",
                           help="Genes with most TFs first, then the largest RNA change.")
            ev = ui.figure(ws, "ig_net_hm", IP.tf_target_heatmap(draw, int(mg), "TF × target genes"),
                           lambda: IP.s_tf_target_heatmap(draw, int(mg), "TF × target genes"), section=SECTION,
                           title="TF × target genes", select=True,
                           caption="A filled cell: the TF's motif is in a changed peak linked to the gene (darker = in "
                                   "more peaks); blank: no motif. Top strip: the gene's RNA change. Rows and columns "
                                   "are ordered by shared targets. Click a cell for the gene's card. "
                                   + self.NET_NOTE)
            self._net_click(ev)
        elif view == "Chord diagram":
            mt = st.slider("TFs shown", 3, 40, 20, key="ig_net_ch_n")
            ui.figure(ws, "ig_net_chord", IP.tf_chord(draw, int(mt), mod_of), lambda: IP.s_tf_chord(draw, int(mt),
                                                                                                  mod_of),
                      section=SECTION, title="TFs sharing target genes",
                      caption="TFs around the circle (size = target genes); a ribbon joins two TFs that share target "
                              "genes, wider for more shared genes. Hover a ribbon to see them.")
        else:
            st.slider("Min shared targets to group TFs (Jaccard)", 0.05, 0.9, 0.2, 0.05, key="ig_net_shared",
                      help="Two TFs fall in one module when the overlap of their target sets (shared / all) is at "
                           "least this, on average.")
            st.dataframe(mods, hide_index=True, width="stretch",
                         column_config={"closest TF": st.column_config.TextColumn(help="TF with most targets in common"),
                                        "shared": st.column_config.NumberColumn("shared targets")})
            if len(sim) > 1:
                ui.figure(ws, "ig_net_mod", P.matrix_heatmap(sim, "TF target overlap (Jaccard)", False, "Jaccard",
                                                             None, cluster_cols=True),
                          lambda: S.matrix_heatmap(sim, "TF target overlap (Jaccard)", False, "Jaccard", None,
                                                   cluster_cols=True),
                          section=SECTION, title="TF modules")
            st.caption("TFs in one module switch the same genes: they may bind together (co-factors) or be redundant "
                       "family members. Module colours are used in the network and chord diagram.")
        self._quick_card(ws, comb, "ig_net_gene", "ig_net_card")

        # tables + export
        hubs = IG.hub_table(draw)
        hubs = hubs.set_index("tf").loc[[x for x in rank.index if x in set(hubs["tf"])]].reset_index()
        hubs.insert(1, "adjusted p", hubs["tf"].map(rank["padj"]))
        hubs.insert(2, "% changed with motif", hubs["tf"].map(rank["changed"]))
        hubs.insert(3, "% changed without", hubs["tf"].map(rank["others"]))
        hubs["module"] = hubs["tf"].map(mod_of)
        hubs["similar motifs"] = hubs["tf"].map(nodes_t["similar"])
        hubs["TF expression log2FC"] = hubs["tf"].map(tf_lfc)
        hubs["TF mean count"] = hubs["tf"].map(nodes_t["base"])
        hubs["TF RNA"] = hubs["tf"].map(nodes_t["status"])
        with st.expander("Hub TFs, links and export", expanded=False):
            st.dataframe(hubs, hide_index=True, width="stretch",
                         column_config={"adjusted p": st.column_config.NumberColumn(format="%.2g"),
                                        "% changed with motif": st.column_config.NumberColumn(format="%.0f"),
                                        "% changed without": st.column_config.NumberColumn(format="%.0f"),
                                        "TF expression log2FC": st.column_config.NumberColumn(format="%.2f"),
                                        "TF mean count": st.column_config.NumberColumn(format="%.0f")})
            st.caption("Order: TFs whose target genes change more often than genes near changed peaks without the motif, "
                       "compared between genes with the same number of peaks. A TF whose own gene also changes is a stronger candidate driver. Similar motifs: other TFs of "
                       "the family that fit the same sites.")
            ui.table_download(draw, "TF target edges", "ig_net_tbl")
            nodes, e_tab = IG.network_tables(draw)
            st.markdown("**Cytoscape**: import the GraphML (File → Import → Network from File), or the edge table "
                        "with the node table as attributes. SIF works in most network tools.")
            d = st.columns(4)
            d[0].download_button("GraphML", IG.to_graphml(draw), "tf_network.graphml", "application/xml",
                                 key="ig_net_gml", icon=":material/download:", width="stretch")
            d[1].download_button("SIF", IG.to_sif(draw).encode(), "tf_network.sif", "text/plain", key="ig_net_sif",
                                 icon=":material/download:", width="stretch")
            d[2].download_button("Edge table", e_tab.to_csv(index=False).encode(), "tf_network_edges.csv",
                                 "text/csv", key="ig_net_ecsv", icon=":material/download:", width="stretch")
            d[3].download_button("Node table", nodes.to_csv(index=False).encode(), "tf_network_nodes.csv",
                                 "text/csv", key="ig_net_ncsv", icon=":material/download:", width="stretch")
            st.caption("Publication figure: the SVG / PDF / PNG / TIFF buttons under each plot use the Figure studio "
                       "settings (fonts, size, colours).")
            tf = st.selectbox("Save the targets of", list(hubs["tf"]), key="ig_net_tf")
            if st.button("Save as gene list", key="ig_net_save", icon=":material/playlist_add:"):
                self._save_genes(ws, f"{tf} targets ({', '.join(x.label for x in picks)})",
                                 [g.upper() for g in draw.loc[draw["tf"] == tf, "gene"]], comb, "net")

    @staticmethod
    def _net_click(ev) -> None:
        """A click on the network: a TF focuses on it (rerun), a gene opens its card below."""
        ids = P.selected_gene_ids(ev) if ev is not None else []
        sig = tuple(ids)
        if not ids or st.session_state.get("ig_net_last") == sig:
            return
        st.session_state["ig_net_last"] = sig
        tfs = [i[3:] for i in ids if i.startswith("TF:")]
        genes = [i for i in ids if not i.startswith("TF:")]
        if genes:
            st.session_state["ig_net_gene"] = genes[0]
            st.session_state["ig_gene_next"] = genes[0].upper()
        if tfs and not genes:
            st.session_state["ig_net_focus_next"] = f"TF: {tfs[0]}"
            st.rerun()

    # ------------------------------------------------------------------ BETA
    BETA_REGIONS = ["all peaks (binding / mark present)", "gained peaks", "lost peaks"]
    BETA_VIEWS = ["Direct targets", "Peak-to-gene", "All factors and marks", "Robustness"]

    def _beta_regions(self, p, which: str):
        return p.cd.consensus if which.startswith("all") else self._sig_regions(p, "up" if "gained" in which
                                                                                 else "down")

    def _beta_run(self, ws, comb: Combined, p, which: str, dist_kb: int):
        """(links, BetaResult) for one factor / mark and region set, cached; None with fewer than 20 regions."""
        reg = self._beta_regions(p, which)
        if reg is None or len(reg) < 20:
            return None
        ck = (p.key, p.comparison, p.test, which, int(dist_kb), len(reg), comb.rna.key, comb.rna.alpha, comb.rna.lfc)
        cache = ws.cache.setdefault("ig_beta", {})
        if ck not in cache:
            links = IG.rp_links(reg, comb.genes, int(dist_kb) * 1000)
            tt = p.res.table
            links["peak_lfc"] = tt["log2FoldChange"].reindex(links["peak"]).to_numpy() if len(links) else []
            rp = links.groupby("sym")["rp"].sum().sort_values(ascending=False) if len(links) else \
                pd.Series(dtype=float)
            cache[ck] = (links, rp, IG.beta(rp, comb.rna.res.table, comb.rna.alpha, comb.rna.lfc), len(reg))
        return cache[ck]

    def _beta(self, ws, comb: Combined, setup) -> None:
        if comb.rna is None:
            ui.problem("Activator / repressor prediction asks whether genes near the regions go up or down: it needs an "
                       "RNA-seq comparison in the selection.")
            return
        if comb.genes is None:
            ui.problem("This needs to know where the genes are: choose a built-in genome or add a GTF on the chromatin Import page.")
            return
        c = st.columns([2, 2, 2])
        p = c[0].selectbox("Factor / mark", [x.label for x in comb.chrom], key="ig_beta_src")
        p = next(x for x in comb.chrom if x.label == p)
        which = c[1].selectbox("Regions", self.BETA_REGIONS, key="ig_beta_reg")
        dist = c[2].slider("Distance to the TSS (kb)", 10, 500, 100, 10, key="ig_beta_kb",
                           help="Regions up to this far from a gene's start count towards its regulatory potential, "
                                "closer ones much more (BETA's default: 100 kb).")
        run = self._beta_run(ws, comb, p, which, int(dist))
        if run is None:
            ui.problem("Fewer than 20 regions changed, too few for the prediction. Loosen the cut-offs in the setup above.")
            return
        links, rp, res, n_reg = run
        verdict, sentence = IG.beta_verdict(res, p.label)
        color = {"Activator": "green", "Repressor": "red", "Both": "orange", "Unclear": "gray"}[verdict]
        with st.container(border=True):
            h = st.columns([1, 5])
            h[0].badge(verdict, color=color, icon={"Activator": ":material/trending_up:",
                                                   "Repressor": ":material/trending_down:",
                                                   "Both": ":material/swap_vert:",
                                                   "Unclear": ":material/help:"}[verdict])
            h[1].markdown(f"**{p.label}** · {which.split(' (')[0]} ({n_reg:,}) · within {int(dist)} kb  \n{sentence}")
        tag = f"{p.label} ({which.split(' (')[0]}, {int(dist)} kb)"
        ui.figure(ws, f"ig_beta_{ui.slug(tag)}", IP.beta_curves(res, tag), lambda: IP.s_beta_curves(res, tag),
                  section=SECTION, title=f"BETA: {tag}",
                  caption="Genes ranked by regulatory potential (many close regions = high rank, left). A curve above "
                          "the dashed unchanged-gene curve means that group is enriched near the regions. p: one-sided "
                          "Kolmogorov-Smirnov test vs unchanged genes; p < 0.001 calls an activator / repressor "
                          "(BETA, Wang et al. 2013).")
        view = st.segmented_control("Show", self.BETA_VIEWS, default="Direct targets", key="ig_beta_view") \
            or "Direct targets"
        fn = res.function if res.function in ("activator", "repressor") else ""
        if view == "Direct targets":
            self._beta_targets(ws, comb, p, links, fn)
        elif view == "Peak-to-gene":
            self._beta_gene(ws, comb, links, int(dist), fn)
        elif view == "All factors and marks":
            self._beta_all(ws, comb, int(dist))
        else:
            self._beta_robust(ws, comb, p, which, rp, verdict)
        self._quick_card(ws, comb, "ig_beta_gene", "ig_beta_card")
        with st.expander("What this can and cannot tell you", icon=":material/info:"):
            st.markdown(
                "- BETA asks whether genes **near** the regions change more than genes far from them. Nearness is not "
                "proof of regulation: enhancers can act over longer distances or skip the closest gene.\n"
                "- It assumes the factor or mark mostly works on nearby promoters/enhancers within the chosen "
                "distance; try 50 and 200 kb in Robustness to see whether the call holds.\n"
                "- Broad marks (H3K27ac, H3K4me3, ATAC) sit at most active genes, so 'Both' is common: it says these "
                "regions mark changing genes, not that the mark itself switches them.\n"
                "- Without gene changes (few DE genes) the test has little power: 'Unclear' can mean 'not enough "
                "data'.\n"
                "- Direct targets are candidates: a strong nearby region plus a strong expression change. Confirm "
                "with perturbation (knock-down, CRISPRi) before calling them targets.")

    def _beta_targets(self, ws, comb: Combined, p, links, fn: str) -> None:
        mx = st.select_slider("Rank product cut-off", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], 0.05, key="ig_beta_rpc",
                              help="Genes must rank high for both the nearby regions and the expression change; "
                                   "smaller = stricter.")
        tg = IG.beta_direct_targets(links, comb.rna.res.table, comb.rna.alpha, comb.rna.lfc, fn, p.res.table,
                                    float(mx))
        side = {"activator": "up genes (activator)", "repressor": "down genes (repressor)"}.get(fn, "up and down genes")
        st.caption(f"{len(tg)} direct target candidates among {side}: significant expression change and strong "
                   f"{p.label} regions nearby. Click a row for the gene card; sort by any column.")
        if tg.empty:
            ui.problem("No direct target candidates with this cut-off: try a larger rank product cut-off.")
            return
        ev = st.dataframe(tg, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          key="ig_beta_tbl", column_config={
                              "RNA log2FC": st.column_config.NumberColumn(format="%.2f"),
                              "RNA padj": st.column_config.NumberColumn(format="%.1e"),
                              "regulatory potential": st.column_config.NumberColumn(format="%.2f"),
                              "closest (kb)": st.column_config.NumberColumn(format="%.1f"),
                              "region log2FC": st.column_config.NumberColumn(format="%.2f"),
                              "rank product": st.column_config.NumberColumn(format="%.4f")})
        rows = ev.selection.rows if ev is not None else []
        if rows:
            g = str(tg.iloc[rows[0]]["gene"])
            if st.session_state.get("ig_beta_last") != g:
                st.session_state["ig_beta_last"] = g
                st.session_state["ig_beta_gene"] = g
                st.session_state["ig_gene_next"] = g.upper()
        c = st.columns([1, 1, 2])
        with c[0]:
            ui.table_download(tg, f"BETA direct targets {p.label}", "ig_beta_tdl")
        if c[1].button("Save as gene list", key="ig_beta_save", icon=":material/playlist_add:"):
            self._save_genes(ws, f"BETA targets of {p.label}", [g.upper() for g in tg["gene"]], comb, "beta")
        g = st.session_state.get("ig_beta_gene")
        if g and c[2].button(f"Open {g} in the genome browser", key="ig_beta_gb", icon=":material/genetics:"):
            CU.open_dataset_browser(ws, p.cd.assay, p.key, g, g)

    def _beta_gene(self, ws, comb: Combined, links, dist: int, fn: str) -> None:
        if links.empty:
            ui.problem("None of these regions is near a gene. Check that the chosen genome is the one the peaks were called on.")
            return
        tot = links.groupby("gene_name")["rp"].sum().sort_values(ascending=False)
        opts = list(tot.index[:3000])
        cur = st.session_state.get("ig_beta_gene")
        if cur in opts:
            st.session_state["ig_beta_pg"] = cur
        g = st.selectbox("Gene", opts, key="ig_beta_pg", help="Genes with the highest regulatory potential first. "
                                                               "Type to search.")
        sub = links[links["gene_name"] == g].sort_values("distance")
        ui.figure(ws, "ig_beta_pg", IP.beta_gene_peaks(sub, g, dist * 1000),
                  lambda: IP.s_beta_gene_peaks(sub, g, dist * 1000), section=SECTION, title=f"{g}: regions near the TSS",
                  caption="Each dot is a region; its height is how much it adds to the gene's regulatory potential "
                          "(closer = more). Colour: the region's change (up / down colours, grey = unchanged).")
        st.dataframe(sub[["peak", "distance", "rp", "peak_lfc"]].rename(
            columns={"distance": "distance to TSS (bp)", "rp": "weight", "peak_lfc": "region log2FC"}),
            hide_index=True, width="stretch")

    def _beta_all(self, ws, comb: Combined, dist: int) -> None:
        rows = []
        for x in comb.chrom:
            for which in self.BETA_REGIONS:
                run = self._beta_run(ws, comb, x, which, dist)
                if run is None:
                    continue
                res = run[2]
                v, _ = IG.beta_verdict(res, x.label)
                for d in ("up", "down"):
                    rows.append({"what": f"{x.label} · {which.split(' ')[0]}", "direction": d,
                                 "p": res.pvalues.get(d, np.nan), "n": res.n_genes.get(d, 0), "verdict": v})
        sc = pd.DataFrame(rows, columns=["what", "direction", "p", "n", "verdict"])
        ui.figure(ws, "ig_beta_dots", IP.beta_dots(sc), lambda: IP.s_beta_dots(sc), section=SECTION,
                  title="Activator or repressor? All factors and marks",
                  caption=f"Every chromatin dataset and region set at {dist} kb. Dot size = −log10 p; full colour = "
                          "p < 0.001 (called), pale = p < 0.05, grey = no enrichment.")
        if len(sc):
            st.dataframe(sc.pivot_table(index=["what", "verdict"], columns="direction", values="p").reset_index(),
                         hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(f"p ({k} genes)", format="%.1e")
                                        for k in ("up", "down")})

    def _beta_robust(self, ws, comb: Combined, p, which: str, rp, verdict: str) -> None:
        st.markdown("**Distance**: does the call hold at other distances?")
        rows = []
        for d in (50, 100, 200, 500):
            run = self._beta_run(ws, comb, p, which, d)
            if run is None:
                continue
            v, _ = IG.beta_verdict(run[2], p.label)
            rows.append({"distance (kb)": d, "verdict": v, "p (up)": run[2].pvalues.get("up"),
                         "p (down)": run[2].pvalues.get("down")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"p (up)": st.column_config.NumberColumn(format="%.1e"),
                                    "p (down)": st.column_config.NumberColumn(format="%.1e")})
        st.markdown("**Permutation**: shuffle which genes are up / down / unchanged and redo the test.")
        c = st.columns([1, 3])
        n = c[0].number_input("Shuffles", 100, 2000, 200, 100, key="ig_beta_nperm")
        ck = (p.key, which, len(rp), int(n))
        store = ws.cache.setdefault("ig_beta_perm", {})
        if c[1].button("Run the permutation test", key="ig_beta_perm_go", icon=":material/shuffle:"):
            store[ck] = ui.long_task("Shuffling gene labels", IG.beta_permutation, rp, comb.rna.res.table,
                                     comb.rna.alpha, comb.rna.lfc, int(n), estimate=0.02 * int(n))
        if ck in store:
            t = store[ck]
            st.dataframe(t, hide_index=True, width="stretch",
                         column_config={"empirical p": st.column_config.NumberColumn(format="%.4f"),
                                        "KS D": st.column_config.NumberColumn(format="%.3f"),
                                        "shuffled D (95th pct)": st.column_config.NumberColumn(format="%.3f")})
            ok = t.set_index("direction")["empirical p"]
            same = {"Activator": ok.get("up", 1) < 0.05, "Repressor": ok.get("down", 1) < 0.05,
                    "Both": ok.get("up", 1) < 0.05 and ok.get("down", 1) < 0.05}.get(verdict)
            if same is True:
                st.success(f"The '{verdict}' call holds: real data beat the shuffles.", icon=":material/check:")
            elif same is False:
                st.warning(f"Shuffled data reach the same strength: treat '{verdict}' with caution.")
            else:
                st.caption("No call to confirm.")

    def _quick_card(self, ws, comb: Combined, state_key: str, fig_key: str) -> None:
        """Compact gene card for a gene picked in a plot or table (the full card is in the Gene cards tab)."""
        g = st.session_state.get(state_key)
        if not g:
            return
        sym = str(g).upper()
        t = comb.table
        if t is None or sym not in t.index:
            return
        name = str(t.loc[sym, "gene_name"])
        with st.container(border=True):
            h = st.columns([5, 1])
            h[0].markdown(f"#### {name}")
            if h[1].button("Close", key=f"{fig_key}_x", icon=":material/close:"):
                st.session_state.pop(state_key, None)
                st.rerun()
            st.info(self._summary_line(comb, sym, name), icon=":material/lightbulb:")
            rows = pd.DataFrame(self._card_info(comb, sym))
            t1 = f"{name}: {comb.conds[0]} vs {comb.conds[1]}"
            ui.figure(ws, fig_key, IP.gene_arrows(rows, name, t1), lambda: IP.s_gene_arrows(rows, name, t1),
                      section=SECTION, title=f"{name} in every dataset")
            st.caption("The full card (expression, nearby peaks, motifs, browser) is selected in the Gene cards tab.")

    # ------------------------------------------------------------------ ABC
    def _abc(self, ws, comb: Combined, setup) -> None:
        if comb.genes is None:
            ui.problem("This needs to know where the genes are: choose a built-in genome or add a GTF on the chromatin Import page.")
            return
        act = [p for p in comb.chrom if p.cd.counts is not None]
        if not act:
            ui.problem("Enhancer activity is read from counts per peak, and none of the chromatin datasets has them: add a count table or bigWig files on the chromatin Import page.")
            return
        pick = st.multiselect("Activity from", [p.label for p in act], default=[p.label for p in act][:2],
                              key="ig_abc_src", help="ABC uses accessibility (ATAC/DNase) and H3K27ac; with both, the "
                                                     "geometric mean of the two.")
        if not pick:
            ui.problem("Pick at least one dataset.")
            return
        ps = [p for p in act if p.label in pick]
        c = st.columns(3)
        cond = c[0].selectbox("Condition", ["both (all samples)", comb.conds[0], comb.conds[1]], key="ig_abc_cond")
        window = c[1].number_input("Window (kb)", 20, 1000, 100, 10, key="ig_abc_kb")
        thr = c[2].number_input("Minimum ABC score", 0.0, 0.5, 0.02, 0.01, key="ig_abc_thr")
        base = ps[0]
        regs = base.cd.consensus.loc[base.cd.consensus.index.intersection(base.cd.counts.index)]

        def activity(p: Pick) -> pd.Series:
            cnt = p.cd.counts
            cpm = cnt / cnt.sum() * 1e6
            if not cond.startswith("both"):
                gr = p.cd.groups()
                cols_ = [s_ for s_ in cpm.columns if gr.get(s_, "").lower() == cond.lower()] or list(cpm.columns)
                cpm = cpm[cols_]
            return cpm.mean(axis=1)

        a = activity(base).reindex(regs.index).fillna(0)
        for p in ps[1:]:
            ov = IG.overlaps(regs, p.cd.consensus.loc[p.cd.consensus.index.intersection(p.cd.counts.index)])
            other = activity(p)
            m = ov.assign(v=other.reindex(ov["b"]).to_numpy()).groupby("a")["v"].max()
            a = np.sqrt(a * m.reindex(regs.index).fillna(0))
        links = IG.abc_links(regs, a, comb.genes, int(window) * 1000, float(thr))
        if links.empty:
            ui.problem("No enhancer-gene link is above the threshold. Lower 'Minimum ABC score'.")
            return
        pairs = setup.get("pairs") or {}
        sp = {k.split("|", 1)[1]: v for k, v in pairs.items() if k.split("|", 1)[0] == base.key}
        if len(sp) >= IG.MIN_PAIRS and comb.rna is not None and ws.counts is not None:
            expr = comb.rna.res.normalized.copy()
            names = comb.rna.res.table["gene_name"].astype(str).str.upper()
            expr.index = names.reindex(expr.index).fillna(pd.Series(expr.index, index=expr.index)).to_numpy()
            expr = expr[~expr.index.duplicated()]
            links["correlation"] = IG.link_correlation(links, base.cd.counts, expr, sp).to_numpy()
            st.caption(f"Correlation: Pearson r across {len(sp)} paired samples between the element's signal and the "
                       "gene's expression.")
        else:
            st.caption(f"No correlation across samples: it needs {IG.MIN_PAIRS} paired samples, and there are {len(sp)}. "
                       "With fewer, most links look strongly correlated by chance. The table shows instead whether the "
                       "element and the gene change in the same direction.")
        g_lfc = comb.table[f"{comb.rna.label} log2FC"] if comb.rna is not None else None
        if g_lfc is not None:
            links["RNA log2FC"] = g_lfc.reindex(links["sym"]).to_numpy()
            g_call = comb.table[f"{comb.rna.label} call"].reindex(links["sym"]).fillna("").to_numpy()
            bt = base.res.table
            e_call = IG.call(bt["log2FoldChange"], bt["padj"].fillna(1), base.alpha, base.lfc).reindex(
                links["peak"]).fillna("").to_numpy()
            links["direction"] = np.select([(g_call == "") | (e_call == ""), g_call == e_call],
                                           ["not both changed", "same"], "opposite")
        dist = links[links["kind"] == "distal"]
        c = st.columns(4)
        if "direction" in dist:
            n_ = dist["direction"].value_counts()
            c[3].metric("Same direction", f"{int(n_.get('same', 0)):,} of {int(n_.get('same', 0) + n_.get('opposite', 0)):,}",
                        help="Distal links where element and gene both change significantly: how many change the same "
                             "way.")
        c[0].metric("Element-gene links", f"{len(links):,}")
        c[1].metric("Distal (enhancer) links", f"{len(dist):,}")
        c[2].metric("Genes with an enhancer", f"{dist['sym'].nunique():,}")
        by_n = dist.groupby("sym").size().sort_values(ascending=False)
        known = [g for g in WELL_KNOWN if g in by_n.index]
        plain = [g for g in by_n.index if not _anonymous(str(comb.table["gene_name"].get(g, g)))]
        genes_ = list(dict.fromkeys([*known, *plain, *by_n.index]))[:3000]
        sub = links.iloc[0:0]
        if genes_:
            sym = st.selectbox("Gene", genes_, format_func=lambda s_: str(comb.table["gene_name"].get(s_, s_)),
                               key="ig_abc_gene", help="Well-studied genes first, then genes with the most distal "
                                                       "elements.")
            sub = links[links["sym"] == sym].copy()
            gg = comb.genes[comb.genes["gene_name"].astype(str).str.upper() == sym]
            if len(gg):
                tss = int(IG.tss_table(gg).iloc[0]["tss"])
                strand = gg.iloc[0]["strand"]
                chrom = str(gg.iloc[0]["chrom"])
                sub["pos_offset"] = sub["distance"] * (-1 if strand == "-" else 1)
                mids = ((regs["start"] + regs["end"]) // 2).reindex(sub["peak"])
                sub["mid"] = mids.to_numpy()
                lfc = base.res.table["log2FoldChange"]
                sub["peak_lfc"] = lfc.reindex(sub["peak"]).to_numpy()
                lo = int(min(sub["mid"].min(), tss)) - 5_000
                hi = int(max(sub["mid"].max(), tss)) + 5_000
                pk = regs[(regs["chrom"].astype(str) == chrom) & (regs["end"] > lo) & (regs["start"] < hi)]
                pk = pk[["start", "end"]].assign(lfc=lfc.reindex(pk.index).to_numpy())
                gw = comb.genes[(comb.genes["chrom"].astype(str) == chrom) & (comb.genes["end"] > lo)
                                & (comb.genes["start"] < hi)][["gene_name", "start", "end", "strand"]]
                gw = gw.drop_duplicates("gene_name").head(40)
                nm = str(gg.iloc[0]["gene_name"])
                look = self._link_look(ws)
                ui.figure(ws, f"ig_abc_arcs_{ui.slug(nm)}", IP.link_arcs(sub, nm, tss, chrom, genes=gw, peaks=pk,
                                                                        look=look),
                          lambda: IP.s_link_arcs(sub, nm, tss, chrom, genes=gw, peaks=pk, look=look), section=SECTION,
                          title=f"Elements linked to {nm}")
        all_genes = st.toggle("Table: all genes", False, key="ig_abc_all",
                              help="Off: the elements of the chosen gene. On: every link, ranked by the raw score.")
        tab = links if all_genes or sub.empty else sub
        show = tab.drop(columns=[c_ for c_ in ("sym", "pos_offset", "mid") if c_ in tab.columns]).rename(
            columns={"abc": "ABC (share of gene)", "abc_raw": "ABC raw (activity × contact)",
                     "n_elements": "elements near gene", "peak_lfc": "element log2FC"})
        st.dataframe(show, hide_index=True, width="stretch", height=300,
                     column_config={"ABC (share of gene)": st.column_config.NumberColumn(format="%.3f"),
                                    "ABC raw (activity × contact)": st.column_config.NumberColumn(format="%.3g"),
                                    "activity": st.column_config.NumberColumn(format="%.1f"),
                                    "contact": st.column_config.NumberColumn(format="%.2f")})
        ui.table_download(show, "enhancer gene links", "ig_abc_tbl")
        st.caption("ABC-style score (Fulco et al. 2019): activity × contact (raw), and its share of the sum over all "
                   "elements near the gene (1.0 when the gene has a single element in the window). Contact is estimated from distance (power law), not measured Hi-C, so treat links as "
                   "candidates to test (e.g. CRISPRi).")
        if st.button("Save the enhancers as a peak set", key="ig_abc_save", icon=":material/bookmark_add:"):
            self._save_peaks(ws, base, "ABC enhancers", regs.loc[regs.index.intersection(dist["peak"].unique())])

    # ------------------------------------------------------------------ chromatin states
    def _states(self, ws, comb: Combined, setup) -> None:
        marks = {p.key: p.mark for p in comb.chrom}
        if len(comb.chrom) < 2:
            ui.problem("Chromatin states combine 2 or more marks (e.g. ATAC + H3K27ac, or H3K4me3 + H3K27me3). With one "
                       "chromatin dataset there is only 'peak' or 'no peak': add another mark to the selection.",
                       what="One mark only")
            return
        c = st.columns([2, 1])
        naming = c[0].radio("State names", ["Standard names (e.g. active promoter)", "Plain combinations of marks"],
                            horizontal=True, key="ig_st_naming")
        frac = c[1].slider("Peak in at least (% of replicates)", 25, 100, 50, 25, key="ig_st_frac")
        test, ref = comb.conds
        present: dict[str, dict[str, pd.DataFrame]] = {}
        covered: dict[str, dict[str, pd.DataFrame]] = {}
        for p in comb.chrom:
            gr = p.cd.groups()
            by = {}
            for cond, name in ((p.test, test), (p.ref, ref)):
                samples = [s_ for s_ in gr.index if gr[s_].lower() == cond.lower()]
                by[name] = IG.group_presence(p.cd.peaks, samples, frac / 100)
            lab = f"{p.label} [{marks.get(p.key) or 'Other'}]"
            present[lab] = by
            if p.kind == "meth":  # where methylation was measured at all
                covered[lab] = {n: self._measured(ws, p, c_, frac / 100) for c_, n in ((p.test, test), (p.ref, ref))}
        if all(len(r) == 0 for v in present.values() for r in v.values()):
            ui.problem("The states are built from the peaks of each sample, and none are loaded: add the peak files on the chromatin Import page.")
            return
        changed = {f"{p.label} [{marks.get(p.key) or 'Other'}]": self._sig_regions(p) for p in comb.chrom}
        ck = (tuple((k, tuple(len(r) for r in v.values())) for k, v in present.items()), naming, frac,
              tuple(len(r) for r in changed.values()), comb.conds)
        cache = ws.cache.setdefault("ig_states_c", {})
        if ck not in cache:
            cache[ck] = ui.long_task("Calling chromatin states", IG.chromatin_states, present, comb.genes,
                                     naming.startswith("Plain"), covered, changed, estimate=10)
        states = cache[ck]
        ws.cache["ig_states"] = states
        if all(mark_key == "OTHER" for mark_key in (IG.mark_key(m) for m in marks.values())) and \
                naming.startswith("Standard"):
            st.caption("The marks are not named in the setup, so standard state names can't be given: showing "
                       "combinations instead is clearer (or edit the selection).")
        c = st.columns(2)
        with c[0]:
            ui.figure(ws, "ig_st_bars", IP.state_bars(states, [ref, test]), lambda: IP.s_state_bars(states, [ref, test]),
                      section=SECTION, title="Chromatin states per condition")
        trans = IG.transitions(states, ref, test)
        with c[1]:
            ch = trans[trans["from"] != trans["to"]]
            st.metric("Regions changing state", f"{int(ch['n'].sum()):,} of {len(states):,}")
            if states["unsure"].any():
                st.caption(f"In {int(states['unsure'].sum()):,} regions a peak was found in one condition only, but the "
                           "mark does not change significantly there. It counts as present in both.")
            st.dataframe(ch.head(12), hide_index=True, width="stretch")
        min_n = st.slider("Hide transitions with fewer regions than", 0, 500, 20, 10, key="ig_st_min")
        tr = trans[trans["n"] >= min_n]
        ui.figure(ws, "ig_st_sankey", IP.state_sankey(tr, ref, test), lambda: IP.s_state_sankey(tr, ref, test),
                  section=SECTION, title=f"Chromatin states {ref} → {test}",
                  caption="Grey: regions keeping their state; orange: regions changing state.")
        with st.expander("What each state is made of", icon=":material/table_chart:"):
            cond = st.radio("Condition", [ref, test], horizontal=True, key="ig_st_mk_c")
            ui.figure(ws, "ig_st_marks", IP.state_marks(states, cond), lambda: IP.s_state_marks(states, cond),
                      section=SECTION, title=f"Chromatin state composition ({cond})",
                      caption="% of the regions in each state that have a peak of each mark.")
        trc = trans[trans["n"] >= min_n]
        ev = ui.figure(ws, "ig_st_grid", IP.transition_grid(trc, ref, test),
                       lambda: IP.s_transition_grid(trc, ref, test), section=SECTION,
                       title=f"State transitions {ref} → {test}", select=True,
                       caption="Click a dot to pick that transition below (orange = state changes).")
        opts = [f"{r['from']} → {r['to']} ({r['n']:,})" for _, r in trans.iterrows() if r["from"] != r["to"]]
        picked = P.selected_gene_ids(ev) if ev is not None else []
        if picked:
            want = next((o for o in opts if o.rsplit(" (", 1)[0] == picked[0]), None)
            if want and st.session_state.get("ig_st_last_click") != want:
                st.session_state["ig_st_last_click"] = want
                st.session_state["ig_st_tr"] = want
        if opts:
            if st.session_state.get("ig_st_tr") not in opts:
                st.session_state["ig_st_tr"] = opts[0]
            c = st.columns([3, 1, 1])
            sel = c[0].selectbox("A transition", opts, key="ig_st_tr")
            f_, t_ = sel.rsplit(" (", 1)[0].split(" → ")
            reg = states[(states[f"state {ref}"] == f_) & (states[f"state {test}"] == t_)]
            if c[1].button("Save regions", key="ig_st_save_r", icon=":material/bookmark_add:", width="stretch"):
                self._save_peaks(ws, comb.chrom[0], f"{f_} → {t_}", reg[["chrom", "start", "end"]])
            syms = set()
            if comb.genes is not None and len(reg):
                syms = set(IG.peak_gene_links(reg, comb.genes, setup.get("link", "nearest"))["sym"])
            if c[2].button(f"Save {len(syms)} genes", key="ig_st_save_g", icon=":material/playlist_add:",
                           width="stretch", disabled=not syms):
                self._save_genes(ws, f"{f_} → {t_}", syms, comb, "states")
        if comb.rna is not None and comb.genes is not None:
            self._state_rna(ws, comb, states, ref, test, setup)
        if st.button("Show the states in the genome browser", key="ig_st_gb", icon=":material/genetics:"):
            self._state_tracks(ws, comb, states, [ref, test])
            ws.ui["ig_st_gb_done"] = [ref, test]
        if ws.ui.get("ig_st_gb_done"):
            self._state_goto(ws, comb)

    @staticmethod
    def _measured(ws, p: Pick, cond: str, frac: float) -> pd.DataFrame:
        """1 kb windows where the methylation of ``cond`` was measured."""
        from labseq.core import methylation as ME

        gr = p.cd.groups()
        samples = [s_ for s_ in gr.index if gr[s_].lower() == cond.lower() and s_ in p.cd.peaks]
        ck = (p.key, tuple(samples), frac)
        cache = ws.cache.setdefault("ig_meth_measured", {})
        if ck not in cache:
            cache[ck] = ME.measured_windows(p.cd, samples, frac)
        return cache[ck]

    def _state_rna(self, ws, comb, states, ref, test, setup) -> None:
        prom = states[states["promoter"]]
        if prom.empty:
            return
        links = IG.peak_gene_links(prom, comb.genes, "promoter")
        lab = (prom[f"state {ref}"] + " → " + prom[f"state {test}"]).rename("transition")
        links = links.join(lab, on="peak")
        r = IG.rna_by_symbol(comb.rna.res.table)
        links["RNA log2FC"] = r["log2FoldChange"].reindex(links["sym"]).to_numpy()
        links = links.dropna(subset=["RNA log2FC"]).drop_duplicates("sym")
        top = links["transition"].value_counts()
        top = list(top[top >= 10].index[:10])
        if not top:
            return
        d = links[links["transition"].isin(top)]
        import plotly.graph_objects as go

        fig = go.Figure()
        for tr in top[::-1]:  # horizontal boxes: the long transition names read left of the boxes
            v = d.loc[d["transition"] == tr, "RNA log2FC"]
            a_, b_ = tr.split(" → ", 1)
            col = "#b0b0b0" if a_ == b_ else "#e6782a"
            fig.add_trace(go.Box(x=v, name=f"{tr} ({len(v)})", boxpoints="outliers", showlegend=False,
                                 orientation="h", marker_color=col, line_color=col))
        fig.add_vline(x=0, line=dict(dash="dot", color="#999999"))
        fig.update_xaxes(title="RNA log2FC of the gene")
        fig = P._layout(fig, "Expression change by promoter state transition", height=max(360, 42 * len(top) + 140))
        fig.add_annotation(xref="paper", yref="paper", x=1, y=1, xanchor="right", yanchor="bottom", showarrow=False,
                           text="orange: promoter changed state · grey: same state", font=dict(size=11))

        def static():
            fig_, ax = S._subplots((4.5, max(2.2, 0.32 * len(top) + 0.8)))
            rows = top[::-1]
            vals = [d.loc[d["transition"] == tr, "RNA log2FC"] for tr in rows]
            bp = ax.boxplot(vals, vert=False, showfliers=False, patch_artist=True, widths=0.6)
            for box, med, tr in zip(bp["boxes"], bp["medians"], rows, strict=True):
                a_, b_ = tr.split(" → ", 1)
                box.set(facecolor="#d5d5d5" if a_ == b_ else "#f3b58d", linewidth=0.7)
                med.set(color="#222222")
            ax.set_yticks(range(1, len(rows) + 1), [f"{tr} ({len(v)})" for tr, v in zip(rows, vals, strict=True)],
                          fontsize="x-small")
            ax.axvline(0, color="#999999", ls=":")
            ax.set_xlabel("RNA log2FC of the gene\norange: promoter changed state, grey: same state")
            S._title(ax, "Expression change by promoter state transition")
            return fig_

        ui.figure(ws, "ig_st_rna", fig, static, section=SECTION, title="State transitions and expression",
                  kind="compare",
                  caption="Genes whose promoter changed state: does expression follow? (transitions with ≥ 10 genes)")

    def _state_goto(self, ws, comb) -> None:
        """After 'Show the states': where the tracks are, and a way there (at a gene, if one is picked)."""
        conds = ws.ui.get("ig_st_gb_done", [])
        st.success("The tracks " + ", ".join(f"**Chromatin states: {c_}**" for c_ in conds) + " were added to the "
                   "genome browser of each chromatin dataset (colours as in the legend above).",
                   icon=":material/check_circle:")
        genes = sorted(set(comb.genes["gene_name"].dropna().astype(str))) if comb.genes is not None else []
        c = st.columns([2, 2, 1], vertical_alignment="bottom")
        opts = [p.key for p in comb.chrom]
        lab = {p.key: p.label for p in comb.chrom}
        pick = c[0].selectbox("Dataset", opts, format_func=lambda x: lab.get(x, x), key="ig_st_gb_ds",
                              disabled=len(opts) < 2)
        gene = c[1].selectbox("Open at a gene (optional)", genes, index=None, key="ig_st_gb_gene",
                              placeholder="Type a gene name…", accept_new_options=True)
        if c[2].button("Go to the genome browser", key="ig_st_gb_go", icon=":material/arrow_forward:",
                       type="primary", width="stretch"):
            p = next(p for p in comb.chrom if p.key == pick)
            CU.open_dataset_browser(ws, p.cd.assay, p.key, str(gene or ""), str(gene or ""))

    def _state_tracks(self, ws, comb, states, conds) -> None:
        from labseq.paths import cache_dir

        out = cache_dir("tracks")
        for cond in conds:
            rgb = [",".join(str(int(IP._state_color(s_, 0)[i:i + 2], 16)) for i in (1, 3, 5))
                   if (s_.split(",")[0] in IG.STATE_COLORS) else "153,153,153" for s_ in states[f"state {cond}"]]
            bed = pd.DataFrame({"chrom": states["chrom"], "start": states["start"], "end": states["end"],
                                "name": states[f"state {cond}"], "score": 0, "strand": ".",
                                "ts": states["start"], "te": states["end"], "rgb": rgb})
            path = out / f"chromatin_states_{ui.slug(cond)}.bed"
            bed.to_csv(path, sep="\t", header=False, index=False)
            for p in comb.chrom:
                name = f"Chromatin states: {cond}"
                p.cd.extra_tracks = [t for t in p.cd.extra_tracks if t.get("name") != name]
                p.cd.extra_tracks.append({"name": name, "format": "bed", "type": "annotation", "path": str(path),
                                          "kind": "annotation", "show": True})
        st.toast("Added 'Chromatin states' tracks to the genome browser of each chromatin dataset.",
                 icon=":material/genetics:")


MODULE = Integrate(
    id="integrate",
    name="Integrate datasets",
    category="Integration",
    description="Combine 2-3 datasets (RNA-seq, ATAC, ChIP marks, CUT&RUN): overlaps, fold-change scatter, profiles, "
                "gene cards, TF network, activator/repressor, enhancer-gene links and chromatin states.",
    icon=":material/merge_type:",
    order=90,
    assays=tuple(a for a in ALL_ASSAYS if a != "scrna"),  # bulk pages
)
