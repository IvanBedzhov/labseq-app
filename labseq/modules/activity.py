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
        t_net, t_prom = ui.tabs(["Known targets (CollecTRI / PROGENy)", "Motifs in promoters"])
        with t_prom, ui.guarded("Motifs in promoters"):
            self._promoters(ws, res)
        with t_net:
            self._network(ws, res)

    def _network(self, ws: Workspace, res) -> None:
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
                    tbl = A.contrast_activity(res.table.assign(stat=res.rank_stat()), m, int(min_n),
                                              A.model_residuals(res))
                    smp = A.sample_activity(res.normalized, m, int(min_n))
                    return {"table": tbl, "samples": smp, "net": m, "n_edges": len(net), "kind": kind,
                            "organism": org_label, "min_targets": int(min_n)}

                ws.put("activity", name, ui.long_task("Scoring activities", job, estimate=20),
                       settings={"comparison": res.name, "network": {**A.NETWORKS, "upload": "own table"}.get(kind, kind),
                                 "organism": org_label, "min. targets": int(min_n),
                                 "file": getattr(upload, "name", None)})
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
                   f"the data; {int((tbl['padj'] < 0.05).sum())} with adjusted p < 0.05. "
                   + ("The p-values account for targets that move together between your replicates."
                      if "inflation" in tbl else
                      "Without replicates (or in results from an older version) the p-values treat the targets as "
                      "independent and are too small. Run again if you have replicates."))
        k = ui.slug(name)
        tk = f"act_tbl_{k}"
        picks = ui.table_picks(tk)
        views = ["Bar", "Dots", "Volcano", "Per sample (heatmap)", "Per group", "Compare comparisons",
                 "Target network"]
        view = st.selectbox("Plot", views, key=f"act_view_{k}", width=360)
        smp = r["samples"]
        net_name = A.NETWORKS.get(kind, "own network")
        with ui.guarded(view):
            if view in ("Bar", "Dots", "Per sample (heatmap)"):
                top = st.slider("Show per direction", 3, 40, 15, key=f"act_top_{k}")
            if view == "Bar":
                ui.figure(ws, f"act_bar_{k}", P.activity_bar(tbl, int(top), f"{res.name}"),
                          lambda: S.activity_bar(tbl, int(top), f"{res.name}"), section=SECTION,
                          title=f"Activity: {res.name} ({net_name})",
                          caption="Red: more active in the test group; blue: less active. Faded: adjusted p ≥ 0.05.")
            elif view == "Dots":
                ui.figure(ws, f"act_dots_{k}", P.activity_dots(tbl, int(top), f"{res.name}"),
                          lambda: S.activity_dots(tbl, int(top), f"{res.name}"), section=SECTION,
                          title=f"Activity dots: {res.name} ({net_name})",
                          caption="Position: activity score; dot size: targets measured in your data; colour: "
                                  "significance. Many targets and a strong score is the most trustworthy.")
            elif view == "Volcano":
                nlab = st.slider("Name the strongest", 0, 40, 12, key=f"act_vlab_{k}")
                ui.figure(ws, f"act_volc_{k}", P.activity_volcano(tbl, int(nlab), f"{res.name}"),
                          lambda: S.activity_volcano(tbl, int(nlab), f"{res.name}"), section=SECTION,
                          title=f"Activity volcano: {res.name} ({net_name})",
                          caption="Every TF / pathway: score against adjusted p (dotted line: 0.05). Dot size: "
                                  "number of targets.")
            elif view == "Per sample (heatmap)":
                if smp.empty:
                    st.info("This network has no scores per sample (too few of its targets are in the count table). Pick another network, or check the organism.", icon=":material/info:")
                else:
                    srcs = list(dict.fromkeys([*picks, *tbl.head(int(top) * 2)["source"]]))
                    srcs = [x for x in srcs if x in smp.index][:60]
                    m = smp.loc[srcs]
                    ann = [res.settings.factor]
                    cc = st.columns(2)
                    cr = cc[0].toggle("Cluster rows (TFs / pathways)", True, key=f"act_heat_cr_{k}",
                                      help="Hierarchical clustering (average linkage, correlation) puts similar rows "
                                           "together.")
                    cs = cc[1].toggle("Cluster samples", False, key=f"act_heat_cc_{k}",
                                      help="Off: samples stay in sample-sheet order, grouped as in your design.")
                    ui.figure(ws, f"act_heat_{k}", P.matrix_heatmap(m, f"Activity per sample: {res.name}", True,
                                                                    "score", samples=res.samples, annotate=ann,
                                                                    cluster_rows=cr, cluster_cols=cs),
                              lambda: S.matrix_heatmap(m, f"Activity per sample: {res.name}", True, "score",
                                                       samples=res.samples, annotate=ann, cluster_rows=cr,
                                                       cluster_cols=cs),
                              section=SECTION, title=f"Activity per sample: {res.name}",
                              caption="Per-sample scores from each gene's z-score across samples.")
            elif view == "Per group":
                if smp.empty:
                    st.info("This network has no scores per sample (too few of its targets are in the count table). Pick another network, or check the organism.", icon=":material/info:")
                else:
                    opts = [x for x in tbl["source"] if x in smp.index]
                    default = [x for x in [*picks, *opts] if x in opts]
                    chosen = st.multiselect("TFs / pathways (up to 8)", opts, default=list(dict.fromkeys(default))[:4],
                                            key=f"act_grp_{k}", max_selections=8)
                    groups = res.samples[res.settings.factor] if res.settings.factor in res.samples.columns \
                        else pd.Series("all", index=smp.columns)
                    if chosen:
                        ui.figure(ws, f"act_grp_fig_{k}", P.activity_groups(smp, chosen, groups, res.name),
                                  lambda: S.activity_groups(smp, chosen, groups, res.name), section=SECTION,
                                  title=f"Activity per group: {res.name}",
                                  caption=f"Each dot is a sample, grouped by {res.settings.factor}. The score is "
                                          "relative to the mean of all samples.")
            elif view == "Compare comparisons":
                self._compare(ws, res, r, kind, org_label, int(min_n), k)
            elif view == "Target network":
                opts = list(tbl["source"])
                src = st.selectbox("TF / pathway", opts, index=opts.index(picks[0]) if picks and picks[0] in opts
                                   else 0, key=f"act_netsrc_{k}")
                ntop = st.slider("Targets to show", 10, 80, 40, key=f"act_netn_{k}")
                tt = A.target_table(res.table, r["net"], src)
                ui.figure(ws, f"act_net_{k}", P.target_network(tt, src, int(ntop)),
                          lambda: S.target_network(tt, src, int(ntop)), section=SECTION,
                          title=f"Target network: {src}",
                          caption="Targets with the smallest adjusted p around the factor, coloured by fold change "
                                  "(size: significance). Solid line: activated target, dashed: repressed; red line: "
                                  "the target moved the way the network expects.")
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


def _compare(self, ws: Workspace, res, r: dict, kind: str, org_label: str, min_n: int, k: str) -> None:
    """The same network scored on every comparison: which TFs / pathways change where."""
    des = ws.store("de")
    if len(des) < 2:
        ui.note("Only one comparison so far. Run more comparisons on the Differential expression page to compare "
                "activities across them.")
        return
    names = st.multiselect("Comparisons", list(des), default=list(des)[:8], key=f"act_cmp_{k}")
    if len(names) < 2:
        st.info("Pick at least two comparisons.", icon=":material/info:")
        return
    cache = ws.cache.setdefault("activity_compare", {})
    cols = {}
    for n in names:
        ck = (n, kind, org_label, min_n, id(des[n]))
        if ck not in cache:
            cache[ck] = A.contrast_activity(des[n].table.assign(stat=des[n].rank_stat()), r["net"], min_n,
                                            A.model_residuals(des[n])).set_index("source")
        cols[n] = cache[ck]
    score = pd.DataFrame({n: t["score"] for n, t in cols.items()})
    padj = pd.DataFrame({n: t["padj"] for n, t in cols.items()})
    c = st.columns(2)
    top = c[0].slider("TFs / pathways", 5, 60, 25, key=f"act_cmp_n_{k}",
                      help="The ones with the smallest adjusted p in any comparison.")
    only = c[1].toggle("Only significant somewhere (padj < 0.05)", True, key=f"act_cmp_sig_{k}")
    best = padj.min(axis=1).sort_values()
    if only:
        best = best[best < 0.05]
    rows = list(best.index[:int(top)])
    if not rows:
        ui.note("Nothing is significant in these comparisons. Check on the Differential expression page how many genes change.")
        return
    m = score.loc[rows]
    stars = padj.loc[rows].map(lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
    ui.figure(ws, f"act_cmp_fig_{k}", P.matrix_heatmap(m, "Activity across comparisons", True, "score", text=stars),
              lambda: S.matrix_heatmap(m, "Activity across comparisons", True, "score", text=stars),
              section=SECTION, title="Activity across comparisons",
              caption="Activity score of each TF / pathway in each comparison (red: more active in the test group). "
                      "Stars: adjusted p < 0.05 / 0.01 / 0.001.")


def _promoters(self, ws: Workspace, res) -> None:
    """cisTarget-style: TF motifs over-represented in the promoters of up / down genes vs unchanged genes."""
    from labseq import chrom_plots as CP
    from labseq.analysis import motifs as MO
    from labseq.analysis import promoters as PR

    st.write("Which TF motifs are over-represented around the start sites (promoters) of the genes that go up or "
             "down, compared with genes that did not change? Needs no list of known targets, so it can point to "
             "factors CollecTRI does not cover. Motifs shared by a TF family cannot tell its members apart: check "
             "which family members are expressed (the TF's own fold change is shown).")
    guess = PR.guess_organism(res.table.index) or "mouse"
    c = st.columns([1, 1, 1, 1])
    org = c[0].selectbox("Organism", ["mouse", "human", "yeast"], index=["mouse", "human", "yeast"].index(guess),
                         key="prm_org")
    direction = c[1].selectbox("Genes", ["Up", "Down"], key="prm_dir",
                               format_func=lambda d: f"{d} in {res.settings.target}")
    up = c[2].number_input("Upstream of TSS (bp)", 100, 5000, 500, 100, key="prm_up")
    down = c[3].number_input("Downstream of TSS (bp)", 0, 2000, 100, 50, key="prm_dn")
    c = st.columns([2, 1, 1])
    fasta = c[0].text_input("Genome FASTA on this computer (optional)", key="prm_fa",
                            help="Without it, only the promoter bases are downloaded from the public UCSC genome copy "
                                 "(once; then cached). Mouse promoters are read from mm39, human from hg38.",
                            placeholder="optional: /data/genomes/mm39.fa")
    strict = c[1].selectbox("Match strictness", list(MO.STRICTNESS), 1, format_func=MO.STRICTNESS.get, key="prm_cut",
                            help="How often random DNA matches as well at one position. The same strictness holds for "
                                 "every motif, short or long.")
    n_bg = c[2].number_input("Background genes", 500, 10000, 3000, 500, key="prm_bg",
                             help="Random genes that were tested but did not change.")
    sig = res.significant()
    genes = sig[sig["log2FoldChange"] > 0] if direction == "Up" else sig[sig["log2FoldChange"] < 0]
    t_ = res.table
    unchanged = t_[(t_["padj"].fillna(1) > 0.5) & (t_["log2FoldChange"].abs() < 0.5)]
    target = [str(x) for x in genes["gene_name"].dropna() if str(x)]
    background = [str(x) for x in unchanged["gene_name"].dropna() if str(x)]
    st.caption(f"{len(target):,} {direction.lower()} genes (padj < {res.settings.alpha:g}, |log2FC| ≥ "
               f"{res.settings.lfc_threshold:g}) against {min(len(background), int(n_bg)):,} unchanged genes "
               "(padj > 0.5, |log2FC| < 0.5).")
    build = PR.build_for(org)
    name = f"{res.name} · {direction} · {org} · {up}/{down}"
    if st.button("Find motifs", type="primary", icon=":material/play_arrow:", key="prm_run",
                 disabled=len(target) < 5 or build is None):
        motifs = MO.motifs_for(PR.TAX.get(build, "vertebrates"))
        try:
            r = ui.long_task("Reading promoters and scanning motifs", PR.promoter_motifs, target, background, build,
                             motifs, int(up), int(down), fasta.strip() or None, float(strict), int(n_bg),
                             name=name, estimate=60)
            r.table = PR.tf_expression(r.table, res.table)
            ws.put("promoter_motifs", name, r, settings={
                "comparison": res.name, "genes": f"{direction} ({len(target):,})", "organism": org,
                "genome": build, "promoter": f"−{up} to +{down} bp around the TSS", "match strictness": MO.cut_text(strict),
                "background genes": min(len(background), int(n_bg)), "motifs": len(motifs),
                "genome FASTA": fasta.strip() or "downloaded promoter bases"})
        except Exception as e:  # noqa: BLE001
            ui.problem(e, what="The promoter motifs could not be found")
    if len(target) < 5:
        st.info("Fewer than 5 genes in this direction: nothing to test. Loosen the cut-offs of the comparison.",
                icon=":material/info:")
    r = ws.store("promoter_motifs").get(name)
    if r is None:
        return
    for line in r.log:
        st.caption(line)
    t = r.table
    st.write(f"**{int((t['padj'] < 0.05).sum())}** motifs with adjusted p < 0.05 in {r.n_target:,} promoters "
             f"(background {r.n_background:,}).")
    k = ui.slug(name)
    c = st.columns([2, 1])
    view = c[0].segmented_control("View", ["Dot plot", "Ranked with logos", "Volcano"], default="Dot plot",
                                  key=f"prm_view_{k}") or "Dot plot"
    top = c[1].number_input("Motifs shown", 5, 60, 20, key=f"prm_top_{k}")
    title = f"Motifs in promoters of {direction.lower()} genes: {res.name}"
    if view == "Dot plot":
        ui.figure(ws, f"prm_dot_{k}", CP.motif_dots(t, int(top), title), lambda: CP.s_motif_dots(t, int(top), title),
                  section=SECTION, title=title, caption="Dot size: % of target promoters with the motif; colour: "
                                                         "-log10 adjusted p.")
    elif view == "Ranked with logos":
        by_label = {m.label: m for m in MO.motifs_for(None)}
        logos = {lab: by_label[lab].counts for lab in t.index[:200] if lab in by_label}
        ui.figure(ws, f"prm_rank_{k}", CP.motif_ranked(t, logos, int(top), title),
                  lambda: CP.s_motif_ranked(t, logos, int(top), title), section=SECTION, title=title)
    else:
        ui.figure(ws, f"prm_volc_{k}", CP.motif_volcano(t, 10, 0.05, title),
                  lambda: CP.s_motif_volcano(t, 10, 0.05, title), section=SECTION, title=title)
    cols = [c_ for c_ in ("motif", "family", "consensus", "pct_target", "pct_background", "log2_fold", "pvalue",
                          "padj", "TF_log2FC", "TF_padj") if c_ in t.columns]
    ui.gene_table(t[cols], f"prm_tbl_{k}", title="Motifs", search_cols=("motif", "family"), height=320,
                  what="motifs", download_name=f"promoter motifs {name}",
                  column_config={c_: st.column_config.NumberColumn(format="%.2e") for c_ in ("pvalue", "padj",
                                                                                              "TF_padj")}
                  | {c_: st.column_config.NumberColumn(format="%.2f") for c_ in ("pct_target", "pct_background",
                                                                                   "log2_fold", "TF_log2FC")})


Activity._promoters = _promoters
Activity._compare = _compare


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
