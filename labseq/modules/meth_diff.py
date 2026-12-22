"""Differential methylation: DMRs / DMCs or region tests (promoters, CpG islands, gene bodies, windows, peaks, BED)
between two groups with replicates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import codegen, trust, ui
from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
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


def sequences(md: ME.MethData):
    """The genome sequence given on the Import page (cached across pages), or None."""
    from pathlib import Path

    if not md.genome_fasta or not Path(md.genome_fasta).exists():
        return None
    from labseq.modules.chrom_motifs import _sequences

    return _sequences(md.genome_fasta)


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
        ui.end_analysis_code()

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
        base = res.diagnostics.get("methylation", {}).get("genome_change")
        MI.shift_note(ws, md, res.diagnostics.get("methylation", {}).get("mark"), s.reference, s.target)
        c = st.columns(4)
        c[0].metric("Tested", f"{summ['tested']:,}")
        c[1].metric(f"Hypermethylated in {s.target}", f"{summ['up']:,}")
        c[2].metric(f"Hypomethylated in {s.target}", f"{summ['down']:,}")
        c[3].metric("Median Δ of the changed", f"{res.significant()['delta'].median():+.1f} %"
                    if len(res.significant()) else "–")
        trust.badge(res, "regions", md, key=f"mdiff_{ui.slug(res.name)}")
        if base is not None and abs(base) >= MI.SHIFT and len(res.significant()):
            g = res.significant()
            own = int((g["delta_vs_genome"].abs() >= s.lfc_threshold).sum())
            st.caption(f"Relative to the genome-wide change ({base:+.1f} points), {own:,} of the {len(g):,} changed regions "
                       f"still differ by at least {s.lfc_threshold:g} points (column delta_vs_genome in the table).")
        for line in res.log:
            st.caption(line)
        if summ["tested"] == 0:
            ui.problem("Nothing could be tested: no region had enough CpGs and reads in both groups. Lower the "
                       "coverage or CpG minimum, or pick another region type.", what="Nothing tested")
            return
        key = f"mdiff_{ui.slug(res.name)[:50]}"
        ui.analysis_code(key, lambda: codegen.methylation(res, md))
        sig = res.significant()
        names = ["Volcano", "Heatmap", "Δ vs mean", "Along the genome", "Sizes", "Where they are",
                 "GO near them", "Compare results"]
        tabs = dict(zip(names, ui.tabs(names, key="mdiff_tabs"), strict=True))
        picked: list[str] = []
        with tabs["Volcano"], ui.guarded("Volcano"):
            picked = self._volcano(ws, md, res, sig, key)
        with tabs["Heatmap"], ui.guarded("Heatmap"):
            self._heatmap(ws, md, res, sig, key, picked)
        with tabs["Δ vs mean"], ui.guarded("Δ vs mean"):
            ev = ui.figure(ws, f"{key}_ma", MP.delta_ma(t, s.alpha, s.lfc_threshold, res.name),
                           lambda: MP.s_delta_ma(t, s.alpha, s.lfc_threshold, res.name), section=SECTION,
                           title=f"Δ vs mean methylation: {res.name}", select=True,
                           caption="Changes at intermediate methylation (middle) are often enhancers or mixed "
                                   "cell populations; changes near 0 or 100 % are at CpG islands or in the "
                                   "methylated bulk of the genome.")
            picked = picked or (P.selected_gene_ids(ev) if ev is not None else [])
        with tabs["Along the genome"], ui.guarded("Along the genome"):
            self._genome(ws, md, res, key)
        with tabs["Sizes"], ui.guarded("Sizes"):
            c = st.columns(2)
            with c[0]:
                ui.figure(ws, f"{key}_len", MP.size_hist(t, s.alpha, s.lfc_threshold, "length"),
                          lambda: MP.s_size_hist(t, s.alpha, s.lfc_threshold, "length"), section=SECTION,
                          title=f"Region sizes: {res.name}")
            with c[1]:
                if "n_cpg" in t:
                    ui.figure(ws, f"{key}_ncpg", MP.size_hist(t, s.alpha, s.lfc_threshold, "n_cpg"),
                              lambda: MP.s_size_hist(t, s.alpha, s.lfc_threshold, "n_cpg"), section=SECTION,
                              title=f"CpGs per region: {res.name}")
        with tabs["Where they are"], ui.guarded("Where they are"):
            self._features(ws, md, res, key)
        ui.end_analysis_code()  # GO and comparisons are other analyses
        with tabs["GO near them"], ui.guarded("GO near them"):
            self._go(ws, md, res, sig, key)
        with tabs["Compare results"], ui.guarded("Compare results"):
            self._upset(ws)
        self._save(ws, md, res, sig, picked, key)
        show = t.sort_values("pvalue")
        st.dataframe(show, width="stretch", height=320,
                     column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                    "padj": st.column_config.NumberColumn(format="%.2e"),
                                    **{c_: st.column_config.NumberColumn(format="%.1f")
                                       for c_ in ("meth_ref", "meth_test", "delta", "delta_vs_genome", "coverage",
                                                  "dispersion")}})
        ui.table_download(show, res.name, f"{key}_tbl")
        if md.bigwigs and "chrom_browser" in ui.PAGES and len(sig):
            best = sig.sort_values("pvalue").iloc[0]
            loc = f"{best['chrom']}:{int(best['start']) - 2000}-{int(best['end']) + 2000}"
            c = st.columns(2)
            if c[0].button(f"Show the top region in the genome browser ({best['gene_name']})", key=f"{key}_gb",
                           icon=":material/genetics:"):
                CU.open_dataset_browser(ws, "meth", ws.dataset_id(), loc, str(best["gene_name"]))
            if c[1].button("Add Δ methylation and these regions as browser tracks", key=f"{key}_trk",
                           icon=":material/add_road:"):
                n = MI.add_result_tracks(md, res)
                st.toast(f"Added {n} tracks to the genome browser.", icon=":material/check:")

    def _volcano(self, ws, md, res, sig, key) -> list[str]:
        t, s = res.table, res.settings
        c = st.columns([1, 1, 1, 2])
        n_lab = c[0].slider("Labels (top regions)", 0, 60, 10, key=f"{key}_nlab")
        alpha = c[1].select_slider("Colour if adjusted p below", [0.001, 0.01, 0.05, 0.1, 0.2],
                                   value=s.alpha if s.alpha in (0.001, 0.01, 0.05, 0.1, 0.2) else 0.05,
                                   key=f"{key}_valpha", help="Only changes the colours of this plot, not the result.")
        delta = c[2].slider("and |Δ| at least (%)", 0, 50, int(s.lfc_threshold), key=f"{key}_vdelta",
                            help="Only changes the colours of this plot, not the result.")
        with c[3]:
            ui.label_box(f"{key}_lab", "Also label (genes)")
        hl: dict[str, list[str]] = {}
        dim = False
        with st.expander("Highlight gene lists", icon=":material/format_color_fill:"):
            names = t["gene_name"].astype(str)
            got = ui.gene_list_input(ws, f"{key}_hl", pd.Series(names.to_numpy(), index=names.to_numpy()),
                                     allow_sets=False)
            hl = {k_: [str(x) for x in v] for k_, v in got.items()}
            dim = st.toggle("Grey out the other regions", key=f"{key}_dim", disabled=not hl)
        labels = ui.parse_list(st.session_state.get(f"{key}_lab", ""))
        base = res.diagnostics.get("methylation", {}).get("genome_change")
        big = base is not None and abs(base) >= MI.SHIFT
        rel = big and st.radio("Δ methylation", ["measured", "relative"], horizontal=True, key=f"{key}_vrel",
                               format_func={"measured": "As measured",
                                            "relative": "Relative to the genome-wide change"}.get,
                               help="Relative: the change of all CpGs together is subtracted from every region. The "
                                    "p-values stay those of the measured change.") == "relative"
        kw = dict(shift=base if big else None, relative=rel)
        ev = ui.figure(ws, f"{key}_volc", MP.dm_volcano(t, alpha, delta, res.name, n_lab, hl, labels, dim, **kw),
                       lambda: MP.s_dm_volcano(t, alpha, delta, res.name, n_lab, hl, labels, dim, **kw),
                       section=SECTION, title=f"Volcano: {res.name}", select=True,
                       caption=f"Right: more methylated in {s.target}; left: less. Lasso or box points to save "
                               "them or to show them in the heatmap.")
        return P.selected_gene_ids(ev) if ev is not None else []

    HEAT_ROWS = {"top": "Most significant", "delta": "Largest |Δ|", "hyper": "Hypermethylated only",
                 "hypo": "Hypomethylated only", "picked": "Points picked on the volcano", "list": "A saved gene list"}

    def _heatmap(self, ws, md, res, sig, key, picked) -> None:
        t = res.table
        g_names = t["gene_name"].dropna().astype(str)
        g_names = pd.Series(g_names.to_numpy(), index=g_names.to_numpy())
        g_names = g_names[~g_names.index.duplicated()]
        mine = ui.paste_genes(ws, f"{key}_hlist", g_names, note=ui.ONLY_YOURS,
                              help="Symbols separated by commas, spaces or new lines. The heatmap shows the regions of "
                                   "these genes, changed or not.")
        c = st.columns([2, 1, 2])
        rows = c[0].selectbox("Regions", list(self.HEAT_ROWS), format_func=self.HEAT_ROWS.get, key=f"{key}_hrows",
                              disabled=bool(mine))
        top = c[1].number_input("How many", 5, 2000, 100, 10, key=f"{key}_ntop")
        scale = c[2].radio("Values", list(MP.HEAT_SCALES), format_func=MP.HEAT_SCALES.get, horizontal=True,
                           key=f"{key}_hscale",
                           help="Row z-score and difference from the row mean show the pattern of change even "
                                "where regions differ in overall level.")
        o = st.columns(5)
        means = o[0].toggle("Group means", key=f"{key}_hmeans", help="One column per group instead of per sample.")
        crow = o[1].toggle("Cluster regions", True, key=f"{key}_hcrow")
        ccol = o[2].toggle("Cluster samples", key=f"{key}_hccol", disabled=means)
        split = o[3].toggle("Split hyper / hypo", True, key=f"{key}_hsplit",
                            help="Hypermethylated regions on top, hypomethylated below, with a coloured bar.")
        lab = o[4].selectbox("Row labels", ["auto", "show", "hide"], key=f"{key}_hlab")
        pool = sig
        if mine:
            pool = t[t["gene_name"].astype(str).isin(set(mine))]
        elif rows == "hyper":
            pool = sig[sig["delta"] > 0]
        elif rows == "hypo":
            pool = sig[sig["delta"] < 0]
        elif rows == "picked":
            pool = t.loc[t.index.intersection(picked)]
            if pool.empty:
                st.info("Pick points on the volcano (box or lasso) first.")
                return
        elif rows == "list":
            got = ui.gene_list_input(ws, f"{key}_hlist", g_names, allow_sets=False, paste=False)
            want = {str(x).upper() for v in got.values() for x in v}
            pool = t[t["gene_name"].astype(str).str.upper().isin(want)]
            if pool.empty:
                st.info("Choose a saved gene list to show its regions.")
                return
        order = pool["delta"].abs().sort_values(ascending=False).index if rows == "delta" and not mine else \
            pool["pvalue"].sort_values().index
        ids = list(order[:int(top)])
        b = res.normalized.loc[res.normalized.index.intersection(ids)]
        if len(b) < 2:
            st.caption("Fewer than two regions to show: no heatmap.")
            return
        rs = pd.Series(np.where(t.loc[b.index, "delta"] > 0, "hyper", "hypo"), index=b.index) if split else None
        def _row_name(i) -> str:
            gname = str(t.loc[i, "gene_name"]) if "gene_name" in t else ""
            if gname in ("", "nan", "None", str(i)):
                return f"{i} · no nearby gene"
            return gname

        nm = [_row_name(i) for i in b.index]
        seen: dict[str, int] = {}
        uniq = []
        for n in nm:  # several regions per gene: keep the row names apart
            seen[n] = seen.get(n, 0) + 1
            uniq.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
        ren = dict(zip(b.index, uniq, strict=True))
        b = b.rename(index=ren)
        rs = rs.rename(index=ren) if rs is not None else None
        grp = res.samples["group"].astype(str)
        labels = None if lab == "auto" else lab == "show"
        title = f"{'Your genes' if mine else self.HEAT_ROWS[rows]}: {res.name}"
        kw = dict(scale=scale, cluster_rows=crow, cluster_cols=ccol and not means, means=means, row_split=rs,
                  labels=labels)
        ui.figure(ws, f"{key}_heat", MP.meth_heatmap(b, grp, title, **kw),
                  lambda: MP.s_meth_heatmap(b, grp, title, **kw), section=SECTION, title=f"Heatmap: {res.name}",
                  caption="% methylation per sample (blue low, red high); with z-scores blue = below the region's "
                          "own mean.")

    def _genome(self, ws, md, res, key) -> None:
        from labseq.modules.chrom_browser import chrom_sizes

        t, s = res.table, res.settings
        sizes = chrom_sizes(md) or md.chrom_sizes()
        if not sizes:
            ui.problem("The chromosome sizes are not known for these data: choose the genome on the Import page.", what="No chromosome sizes")
            return
        ui.figure(ws, f"{key}_manh", MP.manhattan(t, sizes, s.alpha, s.lfc_threshold, res.name),
                  lambda: MP.s_manhattan(t, sizes, s.alpha, s.lfc_threshold, res.name), section=SECTION,
                  title=f"Manhattan: {res.name}",
                  caption="Every tested region by position; changed ones in colour. Clusters of points mark "
                          "large changed domains.")
        bin_mb = st.select_slider("Density bins (Mb)", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0], 1.0, key=f"{key}_kbin")
        ui.figure(ws, f"{key}_karyo", MP.karyogram(t, sizes, s.alpha, s.lfc_threshold, res.name, bin_mb),
                  lambda: MP.s_karyogram(t, sizes, s.alpha, s.lfc_threshold, res.name, bin_mb), section=SECTION,
                  title=f"Chromosomes: {res.name}",
                  caption="Red ticks above each chromosome: hypermethylated; blue below: hypomethylated. The grey "
                          "shade is the number of changed regions per bin.")

    def _features(self, ws, md, res, key) -> None:
        ck = f"chrom_{ws.dataset_id()}_feat_{ui.slug(res.name)[:40]}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Annotating the regions", MA.feature_table, md, res, estimate=5)
        got = ws.cache[ck]
        if got is None:
            return
        counts, enr = got
        if md.genes is None:
            st.caption(":orange[●] No gene models: promoters and gene bodies are not shown (choose the genome or a "
                       "GTF on the Import page).")
        c = st.columns(2)
        with c[0]:
            ui.figure(ws, f"{key}_feat", MP.stacked_share(counts, f"Features: {res.name}"),
                      lambda: MP.s_stacked_share(counts, f"Features: {res.name}"), section=SECTION,
                      title=f"Features: {res.name}",
                      caption="Each region counted once, in this order: promoter, CpG island, shore (≤ 2 kb from an "
                              "island), shelf (2-4 kb), gene body, intergenic.")
        with c[1]:
            if enr.empty:
                st.caption("No changed regions to test.")
            else:
                e = enr.assign(label=enr["direction"].str.replace("methylated", "") + ": " + enr["feature"])
                ui.figure(ws, f"{key}_fenr", MP.enrich_bars(e, "label", color_by="direction",
                                                            title=f"Enrichment: {res.name}"),
                          lambda: MP.s_enrich_bars(e, "label", color_by="direction", title=f"Enrichment: {res.name}"),
                          section=SECTION, title=f"Feature enrichment: {res.name}",
                          caption=f"Changed regions in each feature compared with {counts.index[-1]} (log2 observed / "
                                  "expected; * adjusted p < 0.05, Fisher's exact test).")

    def _go(self, ws, md, res, sig, key) -> None:
        from labseq.analysis import great as GR
        from labseq.modules.chrom_browser import chrom_sizes

        if md.genes is None:
            ui.problem("GO near regions needs gene models (choose the genome or a GTF on the Import page).",
                       what="No gene models")
            return
        st.caption("Genes near the changed regions (GREAT: each gene's regulatory domain is its promoter plus up to "
                   f"1 Mb to the next genes), compared with {MA.background_regions(md, res, 1)[1]}.")
        c = st.columns([1, 2])
        which = c[0].radio("Regions", ["Hypermethylated", "Hypomethylated", "All changed"], key=f"{key}_go_dir")
        with c[1]:
            gs = ui.gene_set_picker(f"{key}_go_gs", ws)
        rows = sig if which == "All changed" else sig[(sig["delta"] > 0) if which.startswith("Hyper")
                                                       else (sig["delta"] < 0)]
        st.caption(f"{len(rows):,} regions.")
        rk = f"{key}_go_res"
        if st.button("Run", key=f"{key}_go_run", icon=":material/play_arrow:", disabled=gs is None or len(rows) < 10):
            lib, sets = gs
            try:
                ws.cache[rk] = ui.long_task("GREAT", GR.great, rows[["chrom", "start", "end"]], md.genes.genes, sets,
                                            chrom_sizes(md) or md.chrom_sizes(), "basal_plus_ext", 1_000_000, 3,
                                            2000, f"{which}: {res.name}", lib, MA.background_regions(md, res)[0],
                                            estimate=15)
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what="GO could not run")
        if len(rows) < 10:
            st.caption("Fewer than 10 regions: too few for a region-based test.")
        gr = ws.cache.get(rk)
        if gr is not None and not gr.table.empty:
            ora = GR.as_ora_table(gr.table)
            title = f"GO near {which.lower()} regions: {res.name}"
            ui.figure(ws, f"{key}_go_dot", P.ora_dotplot(ora, 15, title, x="odds_ratio"),
                      lambda: S.ora_dotplot(ora, 15, title, x="odds_ratio"), section=SECTION, title=title)
            ui.table_download(gr.table, title, f"{key}_go_tbl")
        elif gr is not None:
            st.caption("No gene set had enough genes near these regions.")

    def _upset(self, ws) -> None:
        from labseq.analysis import compare as C

        store = MI.results(ws)
        picked = st.multiselect("Results", list(store), default=list(store)[-4:], key="mdiff_upset_pick")
        if len(picked) < 2:
            st.info("Run two or more comparisons (other groups, marks or region types) to compare their changed "
                    "regions. Overlapping regions count as the same.", icon=":material/info:")
            return
        mem, _sizes = MA.dmr_sets({k: store[k] for k in picked})
        if mem.empty:
            st.caption("No changed regions in these results.")
            return
        sets = {k: set(mem.index[mem[k]]) for k in picked}
        inter = ui.upset_controls("mdiff_up", C.intersections(sets, 1, 500))
        sizes = {k: len(v) for k, v in sets.items()}
        tt = "Changed regions shared between results"
        ui.figure(ws, f"mdiff_upset_{ui.slug('_'.join(picked))[:60]}", P.upset(inter, sizes, tt, "regions"),
                  lambda: S.upset(inter, sizes, tt, "regions"), section=SECTION, title="UpSet: " + ", ".join(picked),
                  caption="Bars: changed regions found in exactly that combination of results (overlapping "
                          "regions merged).")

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
                "over-dispersion shared between regions, in Python), or tests of promoters, CpG islands, gene bodies, windows, peaks or your "
                "BED; volcano, heatmap, region and gene lists.",
    icon=":material/compare_arrows:",
    requires=("meth",),
    order=20,
    assays=("meth",),
)
