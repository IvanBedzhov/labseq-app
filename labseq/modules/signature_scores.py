"""Gene-set scores per sample (GSVA, ssGSEA or mean z-score), plotted by group."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import scoring as SC
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.rnaseq_qc import transformed

SECTION = "Gene-set scores"


class SignatureScores(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Gene-set scores per sample")
        st.write("One score per sample for any gene set (a pathway, a GO term, a signature from a paper, your own "
                 "list), then compare the groups. Useful for small effects spread over many genes.")
        if not ui.needs(ws, self):
            return
        sel = ui.gene_set_picker("sc", ws)
        if sel is None:
            return
        lib, sets = sel
        default = list(sets) if len(sets) <= 20 else []
        terms = st.multiselect("Gene sets to score", sorted(sets), default=default, key=f"sc_terms_{ui.slug(lib)}",
                               placeholder="Type to search, e.g. hypoxia, interferon, cell cycle")
        c = st.columns(4)
        method = c[0].selectbox("Method", list(SC.METHODS), format_func=SC.METHODS.get, key="sc_method")
        factors = ws.factor_columns()
        g_by = c[1].selectbox("Compare groups in", factors, key="sc_by") if factors else None
        min_size = c[2].number_input("Smallest set", 2, 500, 5, key="sc_min")
        transform = c[3].selectbox("Expression", ["vst", "log2"], key="sc_tf",
                                   format_func={"vst": "VST", "log2": "log2 normalised"}.get)
        if not terms:
            st.info("Pick at least one gene set.")
            return
        key = f"scores::{lib}::{method}::{transform}::{int(min_size)}::{'|'.join(sorted(terms))}::" \
              f"{'_'.join(sorted(ws.excluded))}"
        if st.button("Score", type="primary", icon=":material/play_arrow:", key="sc_run"):
            values = transformed(ws, 10, transform)
            try:
                ws.cache[key] = ui.long_task("Scoring gene sets", SC.score_sets, values, ws.counts.gene_names,
                                             {t: sets[t] for t in terms}, method, int(min_size),
                                             estimate=3 + len(terms) * (0.5 if method == "zscore" else 2))
                ws.put("scores", f"{method}: {', '.join(terms)[:60]}", ws.cache[key], settings={
                    "gene set library": lib, "gene sets": list(terms), "method": SC.METHODS.get(method, method),
                    "expression": transform, "smallest set": int(min_size), "compare groups in": g_by})
            except ValueError as e:
                st.error(str(e))
        scores = ws.cache.get(key)
        if scores is None:
            return
        samples = ws.active_samples()
        k = ui.slug(key)[:60]
        tk = f"sc_tbl_{k}"
        picks = ui.table_picks(tk)
        ann = [g_by] if g_by else []
        cc = st.columns(2)
        cr = cc[0].toggle("Cluster gene sets", True, key=f"sc_heat_cr_{k}",
                          help="Hierarchical clustering puts gene sets with similar scores together.")
        cs = cc[1].toggle("Cluster samples", False, key=f"sc_heat_cc_{k}",
                          help="Off: samples stay in sample-sheet order.")
        ui.figure(ws, f"sc_heat_{k}", P.matrix_heatmap(scores, f"{SC.METHODS[method].split(' (')[0]} scores", True,
                                                         "score", samples=samples, annotate=ann, cluster_rows=cr,
                                                         cluster_cols=cs),
                  lambda: S.matrix_heatmap(scores, f"{SC.METHODS[method].split(' (')[0]} scores", True, "score",
                                           samples=samples, annotate=ann, cluster_rows=cr, cluster_cols=cs),
                  section=SECTION, title=f"Gene-set scores ({method})")
        if g_by:
            test = SC.group_test(scores, samples[g_by])
            show = list(dict.fromkeys([*picks, *test["gene_set"].head(8)]))[:24]
            names = pd.Series({t: t for t in scores.index})
            ui.figure(ws, f"sc_box_{k}_{ui.slug('_'.join(show))[:30]}",
                      P.gene_panel(scores, show, names, samples, g_by, log=False, ncols=4, ylab="score"),
                      lambda: S.gene_panel(scores, show, names, samples, g_by, log=False, ncols=4, ylab="score"),
                      section=SECTION, title=f"Scores by {g_by}",
                      caption="One dot per sample. Test across groups in the table: t-test for two groups, ANOVA "
                              "for more, Benjamini-Hochberg adjusted.")
            ui.gene_table(test.set_index("gene_set"), tk, title="Gene sets (click to plot them by group)",
                          search_cols=(), what="gene sets", show_label="Plot the gene sets I click",
                          download_name="gene set scores tests",
                          column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                         "padj": st.column_config.NumberColumn(format="%.2e")})
        ui.table_download(scores, "gene set scores", f"sc_dl_{k}")


MODULE = SignatureScores(
    id="signature_scores",
    name="Gene-set scores (GSVA)",
    category="Gene sets & pathways",
    description="GSVA, ssGSEA or mean z-score per sample for pathways, GO terms or your own lists, compared between "
                "groups.",
    icon=":material/leaderboard:",
    requires=("counts",),
    provides=("scores",),
    order=40,
)
