"""Known motifs (JASPAR) enriched in peak sets, and chromVAR-style TF activity per sample."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import motifs as MO
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Motifs"
TAX = {"vertebrates": "Vertebrates (human, mouse…)", "fungi": "Fungi (yeast)", "insects": "Insects (fly)",
       "nematodes": "Nematodes (worm)", "plants": "Plants", "urochordates": "Urochordates", "all": "All JASPAR CORE"}


def default_tax(cd) -> str:
    name = (cd.genome_name or "").lower()
    if "cerevisiae" in name or "yeast" in name or "r64" in name:
        return "fungi"
    if cd.consensus is not None and set(cd.consensus["chrom"].astype(str).unique()) & {"I", "II", "IV", "XVI"}:
        return "fungi"
    return "vertebrates"


@st.cache_resource(show_spinner="Reading the genome sequence…")
def _sequences(path: str):
    return MO.Sequences(path)


class ChromMotifs(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Motifs and TF activity: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        if not cd.genome_fasta:
            st.info("Motif analysis reads the DNA of the peaks: add the genome FASTA used by the pipeline on the "
                    "Import page (e.g. genome.fa from the nf-core reference).", icon=":material/info:")
            return
        try:
            seqs = _sequences(cd.genome_fasta)
        except (OSError, ValueError) as e:
            st.info(f"The genome FASTA could not be read ({e}).", icon=":material/info:")
            return
        release, _ = MO.jaspar()
        c = st.columns([2, 3])
        tax = c[0].selectbox("Motif collection", list(TAX), index=list(TAX).index(default_tax(cd)),
                             format_func=TAX.get, key=CU.key(ws, "mo_tax"))
        motifs = MO.motifs_for(tax)
        c[1].caption(f"{release}: {len(motifs):,} motifs. JASPAR, CC BY 4.0.")
        names = ["Enriched motifs", "TF activity per sample (chromVAR)"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Enriched motifs"], ui.guarded("Enriched motifs"):
            self._enrichment(ws, cd, seqs, motifs, tax)
        with tabs["TF activity per sample (chromVAR)"], ui.guarded("TF activity per sample (chromVAR)"):
            self._chromvar(ws, cd, seqs, motifs, tax)

    def _enrichment(self, ws, cd, seqs, motifs, tax) -> None:
        k = CU.key(ws, "mo")
        saved = list(CU.store(ws, "peaksets"))
        with st.container(border=True):
            c = st.columns([3, 2])
            name, regions = CU.peak_set_picker(ws, f"{k}_set", "Peaks to test", default=saved[0] if saved else None,
                                               target=c[0])
            bg = c[1].selectbox("Compared with", ["GC-matched random genome regions", "All consensus peaks"],
                                key=f"{k}_bg", help="All consensus peaks: what is special about these peaks among "
                                                    "all peaks (e.g. gained vs all). Random regions: what is "
                                                    "enriched in peaks in general.")
            c = st.columns(3)
            width = c[0].number_input("Width around the centre/summit (bp)", 50, 2000, 200, 50, key=f"{k}_w",
                                      help="HOMER uses 200 bp for transcription factors.")
            rel = c[1].slider("Match threshold (% of the best score)", 70, 95, 85, key=f"{k}_rel")
            mx = c[2].number_input("At most peaks", 100, 20000, 2000, 100, key=f"{k}_max")
            go = st.button("Find motifs", type="primary", key=f"{k}_go", icon=":material/play_arrow:",
                           disabled=regions is None)
        if go and regions is not None:
            if len(regions) < 20:
                st.info(f"'{name}' has only {len(regions)} peaks: too few for a meaningful motif test (at least 20, "
                        "ideally hundreds).", icon=":material/info:")
            else:
                background = cd.consensus if bg.startswith("All") and name != CU.ALL_PEAKS else None
                if bg.startswith("All") and name == CU.ALL_PEAKS:
                    st.caption("All peaks against all peaks makes no sense: random genomic regions are used.")
                try:
                    res = ui.long_task("Scanning motifs", MO.motif_enrichment, seqs, regions, motifs, int(width),
                                       background, 2, rel / 100, int(mx), 0, name, estimate=40)
                    res.settings["tax"] = tax
                    CU.store(ws, "motifs")[f"{name} ({tax})"] = res
                    st.session_state[f"{k}_res"] = f"{name} ({tax})"
                except ValueError as e:
                    st.info(str(e), icon=":material/info:")
        store = CU.store(ws, "motifs")
        if not store:
            return
        rn = st.selectbox("Result", list(store), index=len(store) - 1, key=f"{k}_res")
        res = store[rn]
        t = res.table
        sig = t[t["padj"] < 0.05]
        st.caption(f"{res.n_target:,} target sequences vs {res.n_background:,} background ({res.settings['background']}"
                   f", {res.settings['width']} bp, match ≥ {res.settings['min_rel'] * 100:.0f}% of the best score). "
                   f"{len(sig)} motifs with adjusted p < 0.05.")
        top = st.slider("Motifs shown", 5, 60, 20, key=f"{k}_top")
        show = t[t["fold"] > 1]
        ui.figure(ws, f"{k}_dots", CP.motif_dots(show, top, f"Motifs in {res.name}"),
                  lambda: CP.s_motif_dots(show, top, f"Motifs in {res.name}"), section=SECTION,
                  title=f"Motifs: {res.name}")
        cols = ["motif", "id", "family", "consensus", "pct_target", "pct_background", "fold", "pvalue", "padj"]
        picked = ui.gene_table(t[cols], f"{k}_tbl", title="Motifs", search_cols=("motif", "family"), what="motifs",
                               show_label="Show the logo of the motifs I click", download_name=f"motifs {res.name}",
                               column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                              "padj": st.column_config.NumberColumn(format="%.2e"),
                                              "fold": st.column_config.NumberColumn(format="%.2f"),
                                              "pct_target": st.column_config.NumberColumn("% targets", format="%.1f"),
                                              "pct_background": st.column_config.NumberColumn("% background",
                                                                                              format="%.1f")})
        by_label = {m.label: m for m in MO.motifs_for(None)}
        for lab in picked[:3]:
            m = by_label.get(lab)
            if m is not None:
                st.plotly_chart(CP.motif_logo(m.counts, lab), key=f"{k}_logo_{lab}", theme=None,
                                config={"displaylogo": False})
        st.caption("Enrichment is a one-sided Fisher's exact test of the share of sequences with a match "
                   "(HOMER-style known motifs). Many TFs of one family share a motif, so read the top hits as "
                   "families, not single proteins.")

    def _chromvar(self, ws, cd, seqs, motifs, tax) -> None:
        k = CU.key(ws, "cv")
        if cd.counts is None or cd.consensus is None:
            st.info("TF activity per sample needs consensus peak counts.", icon=":material/info:")
            return
        if len(cd.counts) < 200:
            st.info(f"Only {len(cd.counts)} consensus peaks: chromVAR needs a few hundred or more to estimate "
                    "background peaks. Results below may be noisy.", icon=":material/info:")
        st.caption("chromVAR: for each motif, is the accessibility (or signal) of all peaks containing it higher or "
                   "lower in a sample than expected, compared with background peaks of the same GC content and "
                   "average signal? Gives one z-score per motif and sample. Best suited to ATAC-seq.")
        c = st.columns([1, 1, 2])
        width = c[0].number_input("Peak width (bp)", 100, 1000, 300, 50, key=f"{k}_w")
        nbg = c[1].number_input("Background iterations", 10, 200, 50, 10, key=f"{k}_bg")
        ck = (CU.dsid(ws), tax, int(width), int(nbg), len(cd.counts))
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_chromvar", {})
        if c[2].button("Compute TF activity", type="primary", key=f"{k}_go", icon=":material/play_arrow:"):
            def job(progress=None):
                peaks = cd.consensus.loc[cd.counts.index.intersection(cd.consensus.index)]
                s, idx = MO.region_sequences(seqs, peaks, int(width))
                if len(s) < 50:
                    raise ValueError("Fewer than 50 peak sequences were found in the genome FASTA.")
                hits = MO.best_hits(s, motifs, 0.85, progress=progress)
                return MO.chromvar(cd.counts.loc[idx], s, hits, motifs, int(nbg))
            try:
                cache[ck] = ui.long_task("chromVAR deviations", job, estimate=60)
            except ValueError as e:
                st.info(str(e), icon=":material/info:")
        res = cache.get(ck)
        if res is None:
            return
        if res.z.empty:
            st.info("No motif matched at least 10 peaks.", icon=":material/info:")
            return
        n = st.slider("Most variable motifs", 10, min(150, len(res.z)), min(40, len(res.z)), key=f"{k}_n")
        top = res.variability.head(n).index
        m = res.z.loc[top]
        samples = cd.samples
        ann = cd.factor_columns()[:1] or None
        ui.figure(ws, f"{k}_heat", P.matrix_heatmap(m, "TF activity (chromVAR z-scores)", True, "z", None, samples, ann),
                  lambda: S.matrix_heatmap(m, "TF activity (chromVAR z-scores)", True, "z", None, samples, ann),
                  section=SECTION, title="TF activity per sample")
        groups = cd.groups()
        levels = sorted(groups.unique())
        if len(levels) >= 2:
            c = st.columns(2)
            ref = c[0].selectbox("Reference group", levels, key=f"{k}_ref")
            tgt = c[1].selectbox("Test group", [x for x in levels if x != ref], key=f"{k}_tgt")
            d = MO.differential_activity(res, groups, ref, tgt)
            if d["pvalue"].isna().all():
                st.caption("Groups need at least 2 samples each for a p-value; differences are shown alone.")
            act_tbl = pd.DataFrame({"source": d["motif"], "score": d["difference"],
                                    "pvalue": d["pvalue"].fillna(1.0), "padj": d["padj"],
                                    "n_targets": d["peaks_with_motif"]})
            act_tbl = act_tbl.reindex(act_tbl["score"].abs().sort_values(ascending=False).index)
            act_tbl = act_tbl.drop_duplicates("source")
            ui.figure(ws, f"{k}_bar", P.activity_bar(act_tbl, 20, f"TF activity: {tgt} vs {ref}"),
                      lambda: S.activity_bar(act_tbl, 20, f"TF activity: {tgt} vs {ref}"), section=SECTION,
                      title=f"TF activity {tgt} vs {ref}")
            ui.table_download(d, f"chromVAR {tgt} vs {ref}", f"{k}_tbl")


MODULE = ChromMotifs(
    id="chrom_motifs",
    name="Motifs & TF activity",
    category="Motifs & GO",
    description="JASPAR known-motif enrichment in peak sets and chromVAR-style TF activity per sample.",
    icon=":material/pattern:",
    requires=("chrom",),
    order=70,
    assays=CHROM_ASSAYS,
)
