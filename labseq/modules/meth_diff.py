"""Differential methylation: DMRs / DMCs or region tests (promoters, CpG islands, gene bodies, windows, peaks, BED)
between two groups with replicates."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import meth_plots as MP
from labseq import plots as P
from labseq import ui
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_import as MI

SECTION = "Differential methylation"
LEVELS = {"dmr": "DMRs (merged from single CpGs, like DSS / methylKit)", **ME.REGION_KINDS}


def region_choices(ws: Workspace, md: ME.MethData) -> dict[str, str]:
    """Region sets to test or summarise: built-in kinds, peaks of the chromatin datasets, BED files added here."""
    out = dict(ME.REGION_KINDS)
    if getattr(md, "genes", None) is None:
        out.pop("promoters", None)
        out.pop("bodies", None)
    for dsid in ws.datasets("all"):
        cd = ws.chrom.get(dsid)
        if cd is None or getattr(cd, "assay", "") == "meth" or cd.consensus is None:
            continue
        out[f"peaks:{dsid}"] = f"Peaks: {ws.dataset_label(dsid)}"
    for name in md.region_sets:
        if name.startswith("bed:"):
            out[name] = f"BED: {name[4:]}"
    return out


def get_regions(ws: Workspace, md: ME.MethData, kind: str) -> pd.DataFrame:
    if kind.startswith("peaks:"):
        cd = ws.chrom[kind.split(":", 1)[1]]
        reg = cd.consensus[["chrom", "start", "end"]].copy()
        if "nearest_gene" in cd.consensus:
            reg["gene_name"] = cd.consensus["nearest_gene"].fillna("").astype(str)
        return reg
    return ME.build_regions(md, kind)


def bed_adder(md: ME.MethData, key: str) -> None:
    with st.popover("Add a BED file", icon=":material/add:"):
        up = st.file_uploader("Regions (BED: chromosome, start, end, name)", type=["bed", "gz", "txt"],
                              key=f"{key}_bed")
        if up is not None and st.button("Add", key=f"{key}_bed_add"):
            try:
                md.region_sets[f"bed:{up.name}"] = ME.read_bed_regions(up, up.name)
                st.rerun()
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what="The BED file could not be read")


class MethDiff(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Differential methylation")
        md = MI.needs(ws)
        if md is None:
            return
        groups = sorted(md.samples["group"].astype(str).unique())
        if len(groups) < 2:
            ui.problem("The sample sheet has one group only. Give the samples groups (e.g. WT / KO) on the Import "
                       "page to compare them.", what="One group")
            return
        self._run(ws, md, groups)
        res_store = MI.results(ws)
        if not res_store:
            return
        st.divider()
        names = list(res_store)
        name = st.selectbox("Result", names, index=len(names) - 1, key="mdiff_pick")
        self._show(ws, md, res_store[name])

    # ------------------------------------------------------------------ run
    def _run(self, ws, md: ME.MethData, groups: list[str]) -> None:
        with st.container(border=True):
            c = st.columns(4)
            marks = md.marks()
            mark = c[0].selectbox("Mark", marks, format_func=lambda m: ME.MARKS.get(m, m) if m != "5mC" or
                                  (md.samples["mark"] == "5mC").any() else "5mC (total − 5hmC, derived)",
                                  key="mdiff_mark")
            test = c[1].selectbox("Test group", groups, index=len(groups) - 1, key="mdiff_test",
                                  help="Δ methylation = test − reference: positive = hypermethylated in the test group.")
            ref = c[2].selectbox("Reference group", [g for g in groups if g != test], key="mdiff_ref")
            choices = {"dmr": LEVELS["dmr"], **region_choices(ws, md)}
            level = c[3].selectbox("What to test", list(choices), format_func=choices.get, key="mdiff_level")
            c = st.columns(5)
            min_cov = c[0].number_input("Reads per CpG / region at least", 1, 100, 5, key="mdiff_cov",
                                        help="Per sample. Lower coverage gives noisy percentages; those are left "
                                             "out.")
            delta = c[1].number_input("|Δ methylation| at least (%)", 0.0, 100.0, 10.0, 5.0, key="mdiff_delta")
            alpha = c[2].number_input("FDR below", 0.0001, 0.5, 0.05, format="%.4f", key="mdiff_alpha")
            min_cpg = c[3].number_input("CpGs per region at least", 1, 50, 3, key="mdiff_mincpg")
            gap = c[4].number_input("DMRs: CpGs at most this far apart (bp)", 50, 5000, 300, 50, key="mdiff_gap",
                                    disabled=level != "dmr")
            reps = md.samples[md.samples["group"].astype(str).isin([test, ref])].groupby("group").size()
            if (reps < 2).any():
                st.caption(":orange[●] Fewer than two replicates in a group: the test can't tell real changes "
                           "from differences between animals. Use the result as a ranking.")
            if level != "dmr":
                bed_adder(md, "mdiff")
            if st.button("Run", type="primary", icon=":material/play_arrow:", key="mdiff_go"):
                try:
                    if level == "dmr":
                        _dmc, res = ui.long_task("Testing CpGs and calling DMRs", MA.dmc_dmr, md, mark, "group", ref,
                                                 test, int(min_cov), float(alpha), float(delta), int(gap),
                                                 int(min_cpg), estimate=max(5, len(md.cpg) / 400_000))
                    else:
                        reg = get_regions(ws, md, level)
                        res = ui.long_task("Testing regions", MA.region_test, md, reg, mark, "group", ref, test,
                                           int(min_cov), int(min_cpg), float(alpha), float(delta),
                                           level=choices[level].split(" (")[0], estimate=5)
                except Exception as e:  # noqa: BLE001
                    ui.problem(e, what="The comparison could not run")
                    return
                if res is None:
                    return
                MI.store_result(ws, md, res)
                st.session_state["mdiff_pick"] = res.name
                st.rerun()

    # ------------------------------------------------------------------ results
    def _show(self, ws, md: ME.MethData, res) -> None:
        t = res.table
        s = res.settings
        summ = res.summary()
        c = st.columns(4)
        c[0].metric("Tested", f"{summ['tested']:,}")
        c[1].metric(f"Hypermethylated in {s.target}", f"{summ['up']:,}")
        c[2].metric(f"Hypomethylated in {s.target}", f"{summ['down']:,}")
        c[3].metric("Median Δ of the changed", f"{res.significant()['delta'].median():+.1f} %"
                    if len(res.significant()) else "–")
        for line in res.log:
            st.caption(line)
        if summ["tested"] == 0:
            ui.problem("Nothing could be tested: no region had enough CpGs and reads in both groups. Lower the "
                       "coverage or CpG minimum, or pick another region type.", what="Nothing tested")
            return
        key = f"mdiff_{ui.slug(res.name)[:50]}"
        c = st.columns(2)
        with c[0]:
            n_lab = st.slider("Labels", 0, 40, 10, key=f"{key}_nlab")
            ev = ui.figure(ws, f"{key}_volc", MP.dm_volcano(t, s.alpha, s.lfc_threshold, res.name, n_lab),
                           lambda: MP.s_dm_volcano(t, s.alpha, s.lfc_threshold, res.name, n_lab), section=SECTION,
                           title=f"Volcano: {res.name}", select=True,
                           caption=f"Right: more methylated in {s.target}; left: less. Lasso points to save them.")
        sig = res.significant()
        with c[1]:
            top = st.slider("Regions in the heatmap", 10, 500, 100, 10, key=f"{key}_ntop")
            b = res.normalized.loc[sig.reindex(sig["pvalue"].sort_values().index[:top].tolist()).index] \
                if len(sig) else res.normalized.iloc[:0]
            if len(b) >= 2:
                b.index = [f"{t.loc[i, 'gene_name']}" if str(t.loc[i, "gene_name"]) != str(i) else str(i)
                           for i in b.index]
                grp = res.samples["group"].astype(str)
                ui.figure(ws, f"{key}_heat", MP.meth_heatmap(b, grp, f"Top changed: {res.name}"),
                          lambda: MP.s_meth_heatmap(b, grp, f"Top changed: {res.name}"), section=SECTION,
                          title=f"Heatmap: {res.name}",
                          caption="% methylation per sample (0 blue, 100 red), regions clustered.")
            else:
                st.caption("Fewer than two changed regions: no heatmap.")
        picked = P.selected_gene_ids(ev) if ev is not None else []
        self._save(ws, md, res, sig, picked, key)
        show = t.sort_values("pvalue")
        st.dataframe(show, width="stretch", height=320,
                     column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                    "padj": st.column_config.NumberColumn(format="%.2e"),
                                    **{c_: st.column_config.NumberColumn(format="%.1f")
                                       for c_ in ("meth_ref", "meth_test", "delta", "coverage", "dispersion")}})
        ui.table_download(show, res.name, f"{key}_tbl")
        if md.bigwigs and "chrom_browser" in ui.PAGES and len(sig):
            best = sig.sort_values("pvalue").iloc[0]
            loc = f"{best['chrom']}:{int(best['start']) - 2000}-{int(best['end']) + 2000}"
            if st.button(f"Show the top region in the genome browser ({best['gene_name']})", key=f"{key}_gb",
                         icon=":material/genetics:"):
                CU.open_dataset_browser(ws, "meth", ws.dataset_id(), loc, str(best["gene_name"]))

    def _save(self, ws, md, res, sig, picked, key) -> None:
        with st.container(border=True):
            c = st.columns([2, 2, 1, 1])
            which = c[0].selectbox("Save", (["Points I selected"] if picked else []) +
                                   ["Hypermethylated", "Hypomethylated", "All changed"], key=f"{key}_which")
            if which == "Points I selected":
                rows = res.table.loc[res.table.index.intersection(picked)]
            elif which == "All changed":
                rows = sig
            else:
                rows = sig[(sig["delta"] > 0) if which.startswith("Hyper") else (sig["delta"] < 0)]
            name = c[1].text_input("Name", f"{which}: {res.name}", key=f"{key}_name_{which}")
            if c[2].button(f"Regions ({len(rows)})", key=f"{key}_save_r", icon=":material/bookmark_add:",
                           width="stretch", disabled=not len(rows),
                           help="A region set for the other pages (motifs, profiles, Integrate)."):
                nm = CU.save_peak_set(ws, name, rows[["chrom", "start", "end"]], source=res.name)
                st.toast(f"Saved region set '{nm}'.", icon=":material/bookmark_added:")
            genes = sorted({g for g in rows["gene_name"].astype(str) if g and ":" not in g})
            if c[3].button(f"Genes ({len(genes)})", key=f"{key}_save_g", icon=":material/playlist_add:",
                           width="stretch", disabled=not genes,
                           help="Nearest / overlapping genes, as a gene list (enrichment, other pages)."):
                ids = genes
                if ws.counts is not None:  # RNA-seq gene IDs where the symbols match
                    nm_ = ws.counts.gene_names.astype(str)
                    by = {v.upper(): k for k, v in nm_.items()}
                    ids = [by.get(g.upper(), g) for g in genes]
                nm = ui.save_gene_list(ws, name, ids, source=res.name)
                st.toast(f"Saved gene list '{nm}' ({len(ids)} genes).", icon=":material/bookmark_added:")


MODULE = MethDiff(
    id="meth_diff",
    name="Differential methylation",
    category="Differential",
    description="DMRs and DMCs between groups with replicates (methylKit-style logistic regression with "
                "over-dispersion, in Python), or tests of promoters, CpG islands, gene bodies, windows, peaks or your "
                "BED; volcano, heatmap, region and gene lists.",
    icon=":material/compare_arrows:",
    requires=("meth",),
    order=20,
    assays=("meth",),
)
