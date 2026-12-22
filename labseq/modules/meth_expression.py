"""Methylation with the other data: promoter / gene-body methylation against RNA-seq expression changes, and
methylation at the peaks of ChIP-seq, CUT&RUN and ATAC-seq datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import integrate as IG
from labseq.analysis import methtools as T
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
        MI.shift_note(ws, md)
        names = ["With expression (RNA-seq)", "By expression level", "At peaks (ChIP / CUT&RUN / ATAC)",
                 "Peaks × DMRs", "At TF motifs"]
        tabs = ui.tabs(names, key="mx_tabs")
        for t, n, fn in zip(tabs, names, (self._expression, self._strata, self._peaks, self._overlap, self._motifs),
                            strict=True):
            with t, ui.guarded(n):
                fn(ws, md)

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
        c = st.columns(3)
        mname = c[0].selectbox("Methylation comparison", list(res), index=len(res) - 1, key="mx_meth")
        rname = c[1].selectbox("RNA-seq comparison", list(de), index=len(de) - 1, key="mx_rna")
        mres, rres = res[mname], de[rname]
        ms, rs = mres.settings, rres.settings
        if (str(ms.target).lower(), str(ms.reference).lower()) != (str(rs.target).lower(), str(rs.reference).lower()):
            st.caption(f":orange[●] The comparisons use different names ({ms.target} vs {ms.reference} and "
                       f"{rs.target} vs {rs.reference}): make sure they compare the same conditions.")
        whole = md.genes is not None and set(md.samples["group"].astype(str)) >= {str(ms.target), str(ms.reference)}
        use = c[2].selectbox("Methylation of a gene", ["promoter", "region"] if whole else ["region"], key="mx_unit",
                             format_func={"promoter": "Average of its whole promoter",
                                          "region": "Its most significant region"}.get,
                             help="The average of the promoter (1 kb before to 0.5 kb after the gene start) is the same "
                                  "measure for every gene. The most significant region of the chosen comparison can be "
                                  "anywhere near the gene, and picking the lowest p-value favours extreme values.")
        if use == "promoter":
            ck = f"chrom_{ws.dataset_id()}_mxprom_{mname}_{id(mres)}"
            if ck not in ws.cache:
                ws.cache[ck] = MA.promoter_test(md, mres)
            mres = ws.cache[ck]
        j = MA.promoter_vs_expression(mres, rres)
        if j.empty:
            ui.problem("No gene is in both results (the methylation regions carry no gene names, or the gene "
                       "symbols don't match).", what="Nothing in common")
            return
        j["class"] = MA.expression_classes(j, ms.alpha, ms.lfc_threshold, rs.alpha, rs.lfc_threshold)
        level = mres.diagnostics.get("methylation", {}).get("level", "") or "most significant region"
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
        c = st.columns([2, 1])
        kind = c[0].radio("Plot", ["Δ methylation vs log2FC", "Starburst (signed −log10 adjusted p)"],
                          horizontal=True, key="mx_kind")
        nl = c[1].slider("Labels", 0, 40, 12, key="mx_nlab")
        ax = {"xlab": f"Δ methylation (%) {level or 'regions'}", "ylab": "RNA log2FC"}
        if kind.startswith("Starburst"):
            d["lfc_a"] = np.sign(j["delta"]) * -np.log10(j["meth_padj"].clip(lower=1e-300).fillna(1))
            d["lfc_b"] = np.sign(j["rna_log2FC"]) * -np.log10(j["rna_padj"].clip(lower=1e-300).fillna(1))
            ax = {"xlab": "Methylation: signed −log10 adj. p (+ hyper)", "ylab": "RNA: signed −log10 adj. p (+ up)"}
        ev = ui.figure(ws, "mx_scatter" if not kind.startswith("Starburst") else "mx_starburst", P.fc_scatter(d, "methylation", "expression", nl,
                                                       title=f"Methylation vs expression: {ms.target} vs "
                                                             f"{ms.reference}", **ax),
                       lambda: S.fc_scatter(d, "methylation", "expression", nl,
                                            title=f"Methylation vs expression: {ms.target} vs {ms.reference}", **ax),
                       section=SECTION, title="Methylation vs expression", select=True,
                       caption="Top left: hypermethylated and down (silenced); bottom right: hypomethylated and up. "
                               "Promoter methylation usually goes against expression; gene-body methylation often "
                               "with it.")
        picked = P.selected_gene_ids(ev) if ev is not None else []
        st.caption("Tip: drag a box or lasso around a quadrant to pick its genes, or choose a class below.")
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
        st.dataframe(rows.sort_values("meth_padj"), width="stretch", height=320,
                     column_config={c_: st.column_config.NumberColumn(format="%.2e") for c_ in ("meth_padj",
                                                                                               "rna_padj")})
        st.caption(f"{len(rows):,} genes of the chosen class; the download has all {len(show):,}.")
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
            ui.problem("The peak sets are empty: pick another peak set, or loosen the cut-offs of the peak comparison.")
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

    # ------------------------------------------------------------------ expression strata
    def _strata(self, ws, md: ME.MethData) -> None:
        st.caption("Genes split into five equal groups by how strongly they are expressed (mean normalised counts "
                   "of an RNA-seq comparison), and the methylation profile over their bodies for each group. Gene "
                   "bodies of highly expressed genes are usually more methylated (and richer in 5hmC); their "
                   "promoters less.")
        de = ws.store("de")
        if not de:
            ui.problem("Load RNA-seq counts and run a comparison (Differential expression) first: its mean "
                       "expression per gene sorts the genes.", what="No RNA-seq data yet")
            return
        if md.genes is None:
            ui.problem("Gene models are needed (pick the genome on the Import page).", what="No gene models")
            return
        c = st.columns([2, 2, 1])
        rname = c[0].selectbox("Expression from", list(de), index=len(de) - 1, key="mx_st_rna")
        marks = md.marks()
        with c[1]:
            mark = st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key="mx_st_mark") \
                if len(marks) > 1 else marks[0]
        nq = c[2].number_input("Groups", 3, 10, 5, key="mx_st_n")
        t = de[rname].table
        if "baseMean" not in t:
            ui.problem("This RNA-seq result has no mean expression column.", what="No expression levels")
            return
        expr = pd.Series(t["baseMean"].to_numpy(), index=t["gene_name"].astype(str))
        strata = T.expression_quintiles(expr, int(nq))
        genes = md.genes.genes
        genes = genes[genes["chrom"].isin(set(md.cpg["chrom"].cat.categories))]
        ck = f"chrom_{ws.dataset_id()}_strata_{rname}_{mark}_{nq}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Profiles per expression group", T.stratified_metaplot, md, genes, strata,
                                        mark, estimate=8)
        mp = ws.cache[ck]
        title = f"{ME.MARK_SHORT[mark]} over gene bodies by expression"
        ui.figure(ws, f"mx_strata_{mark}", MP.metaplot(mp, True, title, start="TSS", end="TES"),
                  lambda: MP.s_metaplot(mp, True, title, start="TSS", end="TES"), section=SECTION, title=title,
                  caption="Each line is one expression group (number of genes in brackets), pooled over samples.")

    # ------------------------------------------------------------------ peaks x DMRs
    def _overlap(self, ws, md: ME.MethData) -> None:
        st.caption("How often changed peaks of ChIP / CUT&RUN / ATAC comparisons overlap hyper- or hypomethylated "
                   "regions. Gained open chromatin or enhancer marks often come with lost methylation.")
        res = MI.results(ws)
        sets_p = {}
        for d in ws.datasets("all"):
            cd = ws.chrom.get(d)
            if getattr(cd, "assay", "") == "meth" or cd is None or cd.consensus is None:
                continue
            for rn, r in ws.results.get(f"cde@{d}", {}).items():
                cl = IG.call(r.table["log2FoldChange"], r.table["padj"].fillna(1), r.settings.alpha,
                             r.settings.lfc_threshold)
                for lab, v in (("gained", "up"), ("lost", "down")):
                    ids = cl.index[cl == v].intersection(cd.consensus.index)
                    if len(ids):
                        sets_p[f"{ws.dataset_label(d)}: {lab} ({rn})"] = cd.consensus.loc[ids]
        if not sets_p or not res:
            ui.problem("Run a comparison of a chromatin dataset (Differential peaks) and a differential "
                       "methylation test first.", what="Two kinds of results are needed")
            return
        sets_m = {}
        for rn, r in res.items():
            sig = r.significant()
            for lab, m in (("hyper", sig["delta"] > 0), ("hypo", sig["delta"] < 0)):
                if m.any():
                    sets_m[f"{lab} ({rn})"] = sig[m]
        if not sets_m:
            ui.problem("No region is significant in this methylation comparison. Pick another comparison, or run the test again with a smaller minimum difference (Differential methylation).", what="No DMRs")
            return
        unit = st.radio("Show", ["% of peaks overlapping", "Number of peaks"], horizontal=True, key="mx_ov_unit")
        m = pd.DataFrame(index=list(sets_p), columns=list(sets_m), dtype=float)
        for a, pa in sets_p.items():
            for b, rb in sets_m.items():
                hit = MA.overlaps_any(pa, rb).sum()
                m.loc[a, b] = hit / len(pa) * 100 if unit.startswith("%") else hit
        title = "Changed peaks overlapping DMRs"
        cb = "% peaks" if unit.startswith("%") else "peaks"
        ui.figure(ws, "mx_overlap", P.matrix_heatmap(m, title, center=False, cbar=cb, text=m.round(1)),
                  lambda: S.matrix_heatmap(m, title, center=False, cbar=cb, text=m.round(1)), section=SECTION,
                  title=title)

    # ------------------------------------------------------------------ TF motifs
    def _motifs(self, ws, md: ME.MethData) -> None:
        from labseq.analysis import motifs as MO
        from labseq.modules import meth_diff as MD

        st.caption("Methylation of the CpGs inside binding sites of one transcription factor. Some factors can't "
                   "bind methylated sites (CTCF, NRF1, YY1, MAX), so their bound sites are unmethylated; a few "
                   "prefer methylated sites (ZFP57, KLF4, CEBPB).")
        src = MD.sequences(md)
        if src is None:
            ui.problem("Motif sites need the genome sequence: give a genome FASTA on the Import page (the "
                       "example includes one for its chr11 region).", what="No genome sequence")
            return
        _rel, motifs = MO.jaspar()
        by = {f"{m.name} ({m.id})": m for m in motifs if m.tax.lower().startswith("vert")} or \
             {f"{m.name} ({m.id})": m for m in motifs}
        names = sorted(by)
        prefer = next((n for n in names if n.startswith("CTCF (")), names[0])
        choices = MD.region_choices(ws, md)
        c = st.columns([2, 2, 1])
        mname = c[0].selectbox("Motif", names, index=names.index(prefer), key="mx_mo_motif")
        kinds = [k for k in choices if k != "cpg"]
        rk = c[1].selectbox("Look in", kinds, format_func=choices.get, key="mx_mo_regions",
                            index=next((i for i, k in enumerate(kinds) if k.startswith("peaks")), 0))
        marks = md.marks()
        with c[2]:
            mark = st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, key="mx_mo_mark") if len(marks) > 1 \
                else marks[0]
        motif = by[mname]
        tf = mname.split(" (")[0].upper().split("::")[0]
        if tf in T.METH_SENSITIVE:
            st.info(f"**{tf}**: {T.METH_SENSITIVE[tf]} (Yin et al. 2017, Science).")
        reg = MD.get_regions(ws, md, rk)
        ck = f"chrom_{ws.dataset_id()}_mosites_{mname}_{rk}_{len(reg)}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Finding motif sites", MO.motif_sites, src, reg, motif, estimate=10)
        sites = ws.cache[ck]
        if sites.empty:
            ui.problem(f"No {mname} sites in these regions.", what="No motif sites")
            return
        lev = T.motif_site_levels(md, sites, mark)
        groups = md.samples["group"].astype(str)
        st.caption(f"{len(sites):,} sites, {len(lev):,} with a covered CpG.")
        if lev.empty:
            ui.problem("None of the motif sites contains a CpG with enough reads. Pick another motif, or a larger peak set.", what="No CpGs in the sites")
            return
        allreg = MA.region_levels(md, reg, mark, 5, 1)
        levels = {f"{tf} sites": lev, choices[rk].split(" (")[0]: allreg}
        title = f"{ME.MARK_SHORT[mark]} at {tf} sites"
        ui.figure(ws, f"mx_mo_box_{mark}", MP.region_boxes(levels, groups, title),
                  lambda: MP.s_region_boxes(levels, groups, title), section=SECTION, title=title,
                  caption="CpGs inside the motif sites against the regions they were found in.")
        flank = st.slider("Profile ± bp", 100, 2000, 500, 100, key="mx_mo_flank")
        mp = MA.metaplot(md, sites.head(20000), mark, False, int(flank), 40, 3)
        t2 = f"{ME.MARK_SHORT[mark]} around {tf} sites"
        ui.figure(ws, f"mx_mo_meta_{mark}", MP.metaplot(mp, False, t2), lambda: MP.s_metaplot(mp, False, t2),
                  section=SECTION, title=t2)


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
