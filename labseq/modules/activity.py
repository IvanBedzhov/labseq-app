"""TF and pathway activity (CollecTRI, PROGENy or your own network) per comparison and per sample."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import activity as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "TF & pathway activity"
ORGS = {"Mouse": "mouse", "Human": "human", "Rat": "rat", "Zebrafish": "zebrafish",
        "Other (match symbols only)": ""}


def load_network(kind: str, organism: str, upload=None) -> pd.DataFrame:
    if kind == "upload":
        return A.read_network(upload.getvalue(), upload.name)
    net = A.collectri() if kind == "collectri" else A.progeny()
    if organism and organism != "human":
        try:
            net = A.translate(net, organism)
        except RuntimeError:
            pass  # offline: fall back to case-insensitive symbol matching
    return net


class Activity(Module):
    def render(self, ws: Workspace) -> None:
        st.title("TF & pathway activity")
        st.write("Which transcription factors and signalling pathways drive the changes? Each TF or pathway gets a "
                 "score from how its known target genes move: positive when activated targets go up and repressed "
                 "ones go down (decoupler's univariate linear model).")
        if not ui.needs(ws, self):
            return
        res = ui.pick_result(ws, "de", "Comparison", "act_de")
        c = st.columns([2, 2, 1])
        kind = c[0].radio("Network", ["collectri", "progeny", "upload"], key="act_net", horizontal=True,
                          format_func={**A.NETWORKS, "upload": "My own table"}.get)
        org_label = c[1].selectbox("Organism", list(ORGS), key="act_org",
                                   help="CollecTRI and PROGENy are human; mouse and rat genes are matched through "
                                        "HCOP orthologs (downloaded once).")
        min_n = c[2].number_input("Min. targets", 3, 100, 5, key="act_min")
        upload = None
        if kind == "upload":
            upload = st.file_uploader("Network (CSV / TSV / Excel: source, target, weight)",
                                      type=["csv", "tsv", "txt", "xlsx"], key="act_upload")
            if upload is None:
                return
        name = f"{res.name} · {kind} · {org_label}"
        if st.button("Run", type="primary", icon=":material/play_arrow:", key="act_run"):
            try:
                def job():
                    net = load_network(kind, ORGS[org_label], upload)
                    m = A.match_network(net, res.table["gene_name"])
                    tbl = A.contrast_activity(res.table, m, int(min_n))
                    smp = A.sample_activity(res.normalized, m, int(min_n))
                    return {"table": tbl, "samples": smp, "net": m, "n_edges": len(net), "kind": kind,
                            "organism": org_label, "min_targets": int(min_n)}

                ws.put("activity", name, ui.long_task("Scoring activities", job, estimate=20))
                st.rerun()
            except (RuntimeError, ValueError) as e:
                st.error(str(e))
        r = ws.store("activity").get(name)
        if r is None:
            return
        tbl = r["table"]
        if tbl.empty:
            st.warning("No TF or pathway had enough targets in the data. Check the organism setting.")
            return
        st.caption(f"{len(tbl)} {'pathways' if kind == 'progeny' else 'sources'} with ≥ {int(min_n)} targets in "
                   f"the data; {int((tbl['padj'] < 0.05).sum())} with adjusted p < 0.05.")
        k = ui.slug(name)
        tk = f"act_tbl_{k}"
        picks = ui.table_picks(tk)
        top = st.slider("Show per direction", 3, 40, 15, key=f"act_top_{k}")
        ui.figure(ws, f"act_bar_{k}", P.activity_bar(tbl, int(top), f"{res.name}"),
                  lambda: S.activity_bar(tbl, int(top), f"{res.name}"), section=SECTION,
                  title=f"Activity: {res.name} ({A.NETWORKS.get(kind, 'own network')})",
                  caption="Red: more active in the test group; blue: less active. Faded: adjusted p ≥ 0.05.")
        smp = r["samples"]
        if not smp.empty:
            srcs = list(dict.fromkeys([*picks, *tbl.head(int(top) * 2)["source"]]))
            srcs = [x for x in srcs if x in smp.index][:60]
            m = smp.loc[srcs]
            ann = [res.settings.factor]
            cc = st.columns(2)
            cr = cc[0].toggle("Cluster rows (TFs / pathways)", True, key=f"act_heat_cr_{k}",
                              help="Hierarchical clustering (average linkage, correlation) puts similar rows together.")
            cs = cc[1].toggle("Cluster samples", False, key=f"act_heat_cc_{k}",
                              help="Off: samples stay in sample-sheet order, grouped as in your design.")
            ui.figure(ws, f"act_heat_{k}", P.matrix_heatmap(m, f"Activity per sample: {res.name}", True, "score",
                                                            samples=res.samples, annotate=ann, cluster_rows=cr,
                                                            cluster_cols=cs),
                      lambda: S.matrix_heatmap(m, f"Activity per sample: {res.name}", True, "score",
                                               samples=res.samples, annotate=ann, cluster_rows=cr, cluster_cols=cs),
                      section=SECTION, title=f"Activity per sample: {res.name}",
                      caption="Per-sample scores from each gene's z-score across samples.")
        for src in picks[:3]:
            tt = A.target_table(res.table, r["net"], src)
            ui.figure(ws, f"act_tg_{k}_{ui.slug(src)}", P.target_scatter(tt, src), lambda tt=tt, src=src:
                      S.target_scatter(tt, src), section=SECTION, title=f"Targets of {src}",
                      caption="Red: the target moves the way the network expects (activated target up, or repressed "
                              "target down).")
            if st.button(f"Save the targets of {src} as a gene list", key=f"act_save_{k}_{ui.slug(src)}",
                         icon=":material/bookmark_add:"):
                ui.save_gene_list(ws, f"{src} targets", list(tt["gene_id"]), "TF / pathway targets")
                st.toast("Saved")
        ui.gene_table(tbl.set_index("source"), tk, title="All scores (click one to see its targets)",
                      search_cols=(), height=300, what="TFs or pathways", show_label="Show the targets of what I "
                      "click", download_name=f"activity {name}",
                      column_config={"score": st.column_config.NumberColumn(format="%.2f"),
                                     "pvalue": st.column_config.NumberColumn(format="%.2e"),
                                     "padj": st.column_config.NumberColumn(format="%.2e")})


MODULE = Activity(
    id="tf_activity",
    name="TF & pathway activity",
    category="Gene sets & pathways",
    description="Transcription factor activity (CollecTRI) and 14 signalling pathways (PROGENy), per comparison and "
                "per sample, with the target genes behind each score.",
    icon=":material/account_tree:",
    requires=("de",),
    provides=("activity",),
    order=30,
)
