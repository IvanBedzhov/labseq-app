"""Methylation with the other data: promoter / gene-body methylation against RNA-seq expression changes, and
methylation at the peaks of ChIP-seq, CUT&RUN and ATAC-seq datasets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import integrate as IG
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_import as MI

SECTION = "Methylation and expression"


class MethExpression(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Methylation with expression and chromatin")
        md = MI.needs(ws)
        if md is None:
            return
        t1, t2 = ui.tabs(["With expression (RNA-seq)", "At peaks (ChIP / CUT&RUN / ATAC)"], key="mx_tabs")
        with t1, ui.guarded("With expression"):
            self._expression(ws, md)
        with t2, ui.guarded("At peaks"):
            self._peaks(ws, md)

    def _expression(self, ws, md: ME.MethData) -> None:
        de = ws.store("de")
        res = MI.results(ws)
        if not de:
            ui.problem("Load RNA-seq counts and run a comparison (Differential expression) to compare methylation "
                       "with expression. Pick RNA-seq under Assay at the top of the sidebar.",
                       what="No RNA-seq comparison yet")
            return
        if not res:
            ui.problem("Run a differential methylation test first, ideally of promoters or gene bodies (DMRs work "
                       "too: each is linked to its nearest gene).", what="No methylation comparison yet")
            return
        c = st.columns(2)
        mname = c[0].selectbox("Methylation comparison", list(res), index=len(res) - 1, key="mx_meth")
        rname = c[1].selectbox("RNA-seq comparison", list(de), index=len(de) - 1, key="mx_rna")
        mres, rres = res[mname], de[rname]
        ms, rs = mres.settings, rres.settings
        if (str(ms.target).lower(), str(ms.reference).lower()) != (str(rs.target).lower(), str(rs.reference).lower()):
            st.caption(f":orange[●] The comparisons use different names ({ms.target} vs {ms.reference} and "
                       f"{rs.target} vs {rs.reference}): make sure they compare the same conditions.")
        j = MA.promoter_vs_expression(mres, rres)
        if j.empty:
            ui.problem("No gene is in both results (the methylation regions carry no gene names, or the gene "
                       "symbols don't match).", what="Nothing in common")
            return
        j["class"] = MA.expression_classes(j, ms.alpha, ms.lfc_threshold, rs.alpha, rs.lfc_threshold)
        level = mres.diagnostics.get("methylation", {}).get("level", "")
        n = j["class"].value_counts()
        c = st.columns(4)
        c[0].metric("Genes in both", f"{len(j):,}")
        c[1].metric("Hypermethylated + down", f"{int(n.get('hypermethylated + down (silenced)', 0)):,}",
                    help="Candidates for silencing by methylation (most convincing at promoters / CpG islands).")
        c[2].metric("Hypomethylated + up", f"{int(n.get('hypomethylated + up (activated)', 0)):,}")
        r = j[["delta", "rna_log2FC"]].corr(method="spearman").iloc[0, 1]
        c[3].metric("Spearman correlation", f"{r:.2f}")
        d = j.rename(columns={"delta": "lfc_a", "meth_padj": "padj_a", "rna_log2FC": "lfc_b", "rna_padj": "padj_b"})
        sa = (d["padj_a"] < ms.alpha) & (d["lfc_a"].abs() >= ms.lfc_threshold)
        sb = (d["padj_b"] < rs.alpha) & (d["lfc_b"].abs() >= rs.lfc_threshold)
        d["category"] = pd.Series("Neither", index=d.index).mask(sa & sb, "Both").mask(sa & ~sb, "First only").mask(
            ~sa & sb, "Second only")
        nl = st.slider("Labels", 0, 40, 12, key="mx_nlab")
        ax = {"xlab": f"Δ methylation (%) {level or 'regions'}", "ylab": "RNA log2FC"}
        ev = ui.figure(ws, "mx_scatter", P.fc_scatter(d, "methylation", "expression", nl,
                                                       title=f"Methylation vs expression: {ms.target} vs "
                                                             f"{ms.reference}", **ax),
                       lambda: S.fc_scatter(d, "methylation", "expression", nl,
                                            title=f"Methylation vs expression: {ms.target} vs {ms.reference}", **ax),
                       section=SECTION, title="Methylation vs expression", select=True,
                       caption="Top left: hypermethylated and down (silenced); bottom right: hypomethylated and up. "
                               "Promoter methylation usually goes against expression; gene-body methylation often "
                               "with it.")
        picked = P.selected_gene_ids(ev) if ev is not None else []
        classes = [k for k in n.index if k not in ("neither",)]
        c = st.columns([3, 1])
        which = c[0].selectbox("Genes", (["Points I selected"] if picked else []) + classes, key="mx_which")
        rows = j.loc[j.index.intersection(picked)] if which == "Points I selected" else j[j["class"] == which]
        if c[1].button(f"Save ({len(rows)})", key="mx_save", icon=":material/playlist_add:", width="stretch",
                       disabled=not len(rows)):
            r_ = IG.rna_by_symbol(rres.table)
            ids = [r_.loc[s_, "gene_id"] for s_ in rows.index if s_ in r_.index]
            nm = ui.save_gene_list(ws, f"{which} ({mname} / {rname})", ids, source="Methylation vs expression")
            st.toast(f"Saved '{nm}'.", icon=":material/bookmark_added:")
        show = j.sort_values(["class", "meth_padj"])
        st.dataframe(show, width="stretch", height=320,
                     column_config={c_: st.column_config.NumberColumn(format="%.2e") for c_ in ("meth_padj",
                                                                                               "rna_padj")})
        ui.table_download(show, "methylation vs expression", "mx_tbl")

    def _peaks(self, ws, md: ME.MethData) -> None:
        dsets = [d for d in ws.datasets("all") if getattr(ws.chrom.get(d), "assay", "") != "meth"
                 and ws.chrom[d].consensus is not None]
        if not dsets:
            ui.problem("Load a ChIP-seq, CUT&RUN or ATAC-seq dataset (with peaks) to see methylation at its peaks.",
                       what="No chromatin dataset")
            return
        c = st.columns([2, 2, 1])
        dsid = c[0].selectbox("Peaks of", dsets, format_func=ws.dataset_label, key="mx_pk_ds")
        cd = ws.chrom[dsid]
        cde = ws.results.get(f"cde@{dsid}", {})
        sets = {"All peaks": cd.consensus}
        if cde:
            rn = c[1].selectbox("Split by its comparison", ["(no split)", *cde], key="mx_pk_cmp")
            if rn != "(no split)":
                r = cde[rn]
                cl = IG.call(r.table["log2FoldChange"], r.table["padj"].fillna(1), r.settings.alpha,
                             r.settings.lfc_threshold)
                for lab, v in (("gained", "up"), ("lost", "down"), ("unchanged", "")):
                    ids = cl.index[cl == v]
                    sets[f"{lab} in {r.settings.target}"] = cd.consensus.loc[cd.consensus.index.intersection(ids)]
                sets.pop("All peaks")
        flank = c[2].number_input("± bp", 500, 10000, 2000, 500, key="mx_pk_flank")
        marks = md.marks()
        mark = st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key="mx_pk_mark") \
            if len(marks) > 1 else marks[0]
        parts = []
        for name, reg in sets.items():
            if not len(reg):
                continue
            reg = reg.sample(min(len(reg), 10000), random_state=0)
            ck = f"chrom_{ws.dataset_id()}_pk_{dsid}_{name}_{mark}_{flank}_{len(reg)}"
            if ck not in ws.cache:
                ws.cache[ck] = MA.metaplot(md, reg, mark, False, int(flank), 40, 3)
            mp = ws.cache[ck].copy()
            mp["series"] = mp["group"] + (f" · {name}" if len(sets) > 1 else "")
            mp["dash"] = {0: None, 1: "dash", 2: "dot"}.get(list(sets).index(name))
            parts.append(mp)
        if not parts:
            ui.problem("The peak sets are empty.")
            return
        mp = pd.concat(parts, ignore_index=True)
        if mp["pct"].isna().all():
            ui.problem("The peaks have no methylation reads (different chromosomes, or a region not covered by "
                       "the methylation data).", what="No overlap")
            return
        title = f"{ME.MARK_SHORT[mark]} at {ws.dataset_label(dsid)} peaks"
        ui.figure(ws, "mx_pk_meta", MP.metaplot(mp, False, title), lambda: MP.s_metaplot(mp, False, title),
                  section=SECTION, title=title,
                  caption="Open chromatin and active enhancers are usually unmethylated at their centre; a dip that "
                          "deepens in gained peaks suggests demethylation where the factor binds.")
        lev = []
        for name, reg in sets.items():
            if len(reg):
                v = MA.region_levels(md, reg, mark, 5, 1)
                for g in md.samples["group"].astype(str).unique():
                    cols = [s for s in v.columns if str(md.samples.loc[s, "group"]) == g]
                    x = v[cols].mean(axis=1).dropna()
                    lev.append({"peaks": name, "group": g, "median %": round(float(x.median()), 1) if len(x)
                                else None, "peaks with data": len(x), "of": len(reg)})
        st.dataframe(pd.DataFrame(lev), hide_index=True, width="stretch")


MODULE = MethExpression(
    id="meth_expression",
    name="With expression & peaks",
    category="Integration",
    description="Promoter / gene-body methylation against RNA-seq changes (silenced and hypermethylated genes), "
                "and methylation profiles at ChIP-seq, CUT&RUN or ATAC-seq peaks (gained / lost).",
    icon=":material/merge_type:",
    requires=("meth",),
    order=40,
    assays=("meth",),
)
