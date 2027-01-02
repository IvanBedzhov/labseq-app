"""Co-expression modules in one cell type: WGCNA on groups of similar cells, compared between samples, with a check whether they can be trusted."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import sc_plots as SP
from labseq import sc_signal_plots as Q
from labseq import scprep_ui as PU
from labseq import scui as SU
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import coexpression as CX
from labseq.analysis import sc_modules as M
from labseq.analysis import singlecell as A
from labseq.core import singlecell as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.coexpression import Coexpression
from labseq.modules.compare_de import gene_list_buttons

VIEWS = ["Modules", "Hub genes", "Where", "Between groups", "Pathways", "Can I trust them?"]
SCORE = "Score = mean of the module's 25 hub genes minus random genes with similar expression (log, normalised)"


class ScWgcna(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Co-expression modules (WGCNA)")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.write("Finds groups of genes that go up and down together from cell to cell within one cell type, and their hub genes.")
        st.caption("One cell has too few reads to correlate genes. So similar cells of the same sample are first joined in small groups (the idea of hdWGCNA), and the "
                   "network is made from these. Genes of one module often share a function or a regulator; that is an idea to test, not proof.")
        keep = PU.kept(sd).setdefault("modules", {})
        mask = SU.filter_bar(ws, sd, "The modules")
        self.settings(ws, sd, keep, mask)
        if not keep:
            return
        names = list(keep)
        k = st.selectbox("Result", names, index=len(names) - 1, key=f"scwg_res_{len(names)}_{ui.slug(names[-1])}") if len(names) > 1 else names[0]
        r: M.ModuleRun = keep[k]
        s = r.settings
        st.caption(f"{r.cells:,} cells of **{r.cell_type}** in {len(r.sample)} groups of {s['size']} similar cells from {r.sample.nunique()} sample{'s' if r.sample.nunique() > 1 else ''}. "
                   + r.res.log[0])
        if r.left_out:
            st.caption(f":material/info: Left out, fewer than {2 * s['size']} of these cells: {', '.join(f'{a} ({n})' for a, n in r.left_out.items())}.")
        if not r.modules:
            st.warning("No module reached the smallest size. Lower 'Smallest module', raise the split sensitivity or use more genes.", icon=":material/search_off:")
            return
        view = st.segmented_control("Show", VIEWS, default=VIEWS[0], key="scwg_view") or VIEWS[0]
        {"Modules": self.modules, "Hub genes": self.hubs, "Where": self.where, "Between groups": self.groups, "Pathways": self.pathways,
         "Can I trust them?": self.trust}[view](ws, sd, r, mask)

    # ----------------------------------------------------------------- calculating

    def settings(self, ws, sd, keep: dict, mask) -> None:
        with st.container(border=True):
            cols = PU.group_choices(sd, 60)
            if not cols:
                ui.note("This file has no cell types or clusters yet. Make them on the Clusters & UMAP page first.")
                return
            c = st.columns([2, 2, 1, 1])
            col = c[0].selectbox("Cell types from", cols, key="scwg_col", format_func=SU.name_of)
            n = sd.column(col)[mask].value_counts()
            types = [x for x in n.index if x != ""]
            ct = c[1].selectbox("Cell type", types, key=f"scwg_type_{ui.slug(col)}", format_func=lambda x: f"{x} ({n.get(x, 0):,} cells)",
                                help="One type at a time: over several types the modules would only be the marker genes of each type.")
            size = c[2].number_input("Cells per group", 10, 100, M.SIZE, 5, key="scwg_size", help="Similar cells of one sample that are joined. Smaller: more groups, but "
                                     "noisier. For cell types with few cells, try 15.")
            genes = c[3].number_input("Most variable genes", 500, 8000, 3000, 500, key="scwg_n", help="Time and memory grow with the square.")
            with st.expander("More settings", icon=":material/tune:"):
                c = st.columns(4)
                pct = c[0].number_input("Genes seen in at least % of the cells", 1, 50, 5, key="scwg_pct")
                power = c[1].number_input("Soft-threshold power (0 = automatic)", 0, 30, 0, key="scwg_power", help=ui.HELP["soft power"])
                small = c[2].number_input("Smallest module", 10, 500, 30, key="scwg_min")
                deep = c[3].selectbox("Split sensitivity (deepSplit)", [0, 1, 2, 3, 4], 2, key="scwg_deep", help="Higher values split the tree into more, smaller modules.")
                c = st.columns(2, vertical_alignment="bottom")
                merge = c[0].slider("Merge modules whose eigengenes correlate above", 0.6, 1.0, 0.75, 0.05, key="scwg_merge")
                depth = c[1].toggle("Remove what follows the reads per cell", False, key="scwg_depth", help="Takes the part of each gene that goes with the sequencing depth away. Use it when "
                                    "'Can I trust them?' says that modules follow the reads per cell. Real differences can go with it: large, active cells also have more reads.")
            have = int(n.get(ct, 0)) if types else 0
            if have and have < M.FEWEST * size:
                st.caption(f":material/info: {have:,} cells make at most {have // size} groups of {size}; at least {M.FEWEST} are needed.")
            if st.button("Find modules", type="primary", icon=":material/hub:", key="scwg_go", disabled=not types):
                out = PU.run("Finding co-expression modules", M.run, sd, col, ct, mask, int(size), int(genes), float(pct), int(power) or None, int(small), int(deep),
                             round(1 - merge, 3), True, bool(depth), estimate=15 + 8 * (genes / 3000) ** 2)
                if out is not None:
                    name = f"{ct} ({SU.name_of(col)})"
                    keep.pop(name, None)
                    keep[name] = out

    @staticmethod
    def means(ws, sd, r: M.ModuleRun, mask) -> tuple[A.TypeMeans, pd.Series]:
        """Means per cell type and sample, and the expression in the modules' cell type (for the random genes of the scores)."""
        m = SU.filtered_means(ws, sd, mask, r.column)
        per = m.per_type()
        return m, per[r.cell_type] if r.cell_type in per else per.mean(axis=1)

    @staticmethod
    def pick(r: M.ModuleRun, box=st) -> int:
        nm = r.res.genes.set_index("gene_id")["gene_name"]
        return box.selectbox("Module", r.modules, key="scwg_mod", format_func=lambda m: f"{r.res.label(m)} ({r.res.sizes[m]} genes): {', '.join(nm[r.hubs(m, 4)])}…")

    # ----------------------------------------------------------------- views

    def modules(self, ws, sd, r, mask) -> None:
        g = r.res.genes
        nm = g.set_index("gene_id")["gene_name"]
        t = pd.DataFrame([(r.res.label(m), int(r.res.sizes[m]), ", ".join(nm[r.hubs(m, 12)])) for m in r.modules], columns=["module", "genes", "strongest hub genes"])
        st.dataframe(t, hide_index=True, width="stretch", column_config={"strongest hub genes": st.column_config.TextColumn(width="large")})
        bars = {"Tree cut": r.res.dynamic.values, "Merged": g["module"].values}
        SU.figure(ws, "wg_sizes", P.module_sizes(r.res.sizes), lambda: S.module_sizes(r.res.sizes), lambda: t, title="Genes per module",
                  how="One bar per module, in the module's colour; the names of the colours are the ones WGCNA always uses. Genes without a module (grey) are not shown.")
        SU.figure(ws, "wg_tree", P.module_dendrogram(r.res.linkage, bars), lambda: S.module_dendrogram(r.res.linkage, bars), title="Gene tree and modules",
                  how="Every line end at the bottom is a gene. Genes that join low down share many neighbours in the network (1 - TOM is small). The bars show the module colours before and after "
                      "similar modules were merged; grey = in no module.")
        SU.figure(ws, "wg_power", P.soft_threshold(r.res.fit, r.res.power), lambda: S.soft_threshold(r.res.fit, r.res.power), lambda: r.res.fit, title="Choice of the soft-threshold power",
                  how=f"The dotted upright line marks the power used ({r.res.power}). Left: how well the network has few well-connected and many weakly connected genes (above 0.8 is the aim). "
                      "Right: links per gene; higher powers keep only strong correlations. If no power reaches 0.8, the usual one for this number of groups is taken.")

    def hubs(self, ws, sd, r, mask) -> None:
        m = self.pick(r)
        lab = r.res.label(m)
        genes = r.res.genes[r.res.genes["module"] == m].sort_values("kME", ascending=False).set_index("gene_id")
        plot, box, _ = ui.plot_with_settings("scwg_h")
        with box:
            n = st.slider("Hub genes shown", 10, 60, 25, 5, key="scwg_nhub")
            links = st.slider("Links kept per gene", 1, 6, 3, key="scwg_links", help="Each gene is joined to the genes with which it shares most neighbours.")
        edges, ids = CX.hub_tom_module_edges(r.res, m, int(n), int(links))
        with plot:
            if len(edges):
                a = (edges, ids, CX.layout(edges, ids), genes["kME"].to_dict(), genes["kWithin"].to_dict(), ids[:5], f"{lab}: hub genes", "kME", genes["gene_name"].to_dict())
                SU.figure(ws, "wg_net", P.network(*a), lambda: S.network(*a), lambda: edges.assign(gene_1=edges["a"].map(genes["gene_name"]), gene_2=edges["b"].map(genes["gene_name"])),
                          marks="larger dot = more connected in the module; thick ring = the 5 strongest hubs; line = most shared neighbours", title=f"{lab}: hub genes",
                          how=f"The {len(ids)} genes that follow the module best. Colour: kME, the correlation of the gene with the module's main pattern (1 = perfect). Larger dots have more and "
                              f"stronger links within the module. A line joins each gene to the {links} genes with which it shares most neighbours; its length and place have no meaning.")
            else:
                st.caption("Too few genes for a network.")
        ui.gene_table(genes[["gene_name", "kME", "kWithin", "kTotal"]], f"scwg_tbl_{m}", title=f"All {len(genes)} genes of {lab} (hub genes first)", show_label="Pick the genes I click",
                      what="genes", hide_index=True, download_name=f"module {lab} {r.cell_type}", column_config={
                          "gene_name": "gene", "kME": st.column_config.NumberColumn(format="%.2f", help=ui.HELP["kME"]),
                          "kWithin": st.column_config.NumberColumn(format="%.1f", help="Connectivity with the other genes of the module"),
                          "kTotal": st.column_config.NumberColumn(format="%.1f", help="Connectivity with all genes of the network")})
        st.download_button("Excel (all modules)", lambda: Coexpression._modules_xlsx(None, r.res, r.values, None), f"modules {ui.slug(r.cell_type)}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="scwg_xlsx", icon=":material/table_view:")
        top = st.slider("Genes to save (strongest hubs first)", 5, len(genes), min(100, len(genes)), key=f"scwg_top_{m}") if len(genes) > 5 else len(genes)
        gene_list_buttons(ws, list(genes.index[:top]), f"{lab} {r.cell_type}", f"scwg_save_{m}", "single-cell co-expression module")

    def where(self, ws, sd, r, mask) -> None:
        means, avg = self.means(ws, sd, r, mask)
        t = SU.calc(ws, "wg_where", "Scoring the modules", M.score_all, r, sd, means, avg, sig=self.sig(r, mask))
        order = [x for x in sd.levels(r.column) if x in set(t.columns.get_level_values(0))]
        w = means.n.reindex(t.columns)
        per = pd.DataFrame({x: (t[x] * w[x]).sum(axis=1) / w[x].sum() for x in order})
        kw = dict(bar="Score", center=True, per_row=1)
        SU.figure(ws, "wg_where", Q.heatmaps([("", per)], **kw), lambda: Q.s_heatmaps([("", per)], **kw), lambda: per, title="Which cells use the modules",
                  how=f"Row = module, column = cell type. {SCORE}: red = more than random genes, blue = less. The modules were found in {r.cell_type}; a module that is as high in other types "
                      "is a general programme (for example dividing cells), one that is high only here belongs to this type. Left out: types with too few cells.")
        m = self.pick(r)
        if not sd.embeddings:
            SU.no_map()
            return
        sset = M.score_set(r, m)
        v = SU.calc(ws, "wg_cells", "Scoring every cell", A.score_cells, sd, sset, avg, sig=(m, self.sig(r, mask)))
        plot, box, _ = ui.plot_with_settings("scwg_map")
        with box:
            only = st.toggle(f"Only {r.cell_type}", False, key="scwg_only")
            mm = SU.map_controls(ws, sd, "scwg_map")
            sc = SU.scale_controls("scwg_map", bool(mm["by"]), default=(-1.0, 1.0))
        cells = mask & (sd.column(r.column) == r.cell_type).to_numpy() if only else mask
        ix, xy, extra = SU.map_cells(sd, mm, cells)
        kw2 = dict(title=f"Module {sset.name}", bar="Score", center=True, **sc, **extra, **mm["args"])
        with plot:
            SU.figure(ws, "wg_map", SP.umap_values(xy, v[ix], **kw2), lambda: SP.s_umap_values(xy, v[ix], **kw2), lambda: SU.map_data(sd, ix, xy, mm, v[ix], "score", extra),
                      title=f"Module {sset.name}", how=SU.map_how(mm, sd, "its score", SCORE + "."))

    @staticmethod
    def sig(r, mask) -> tuple:
        return r.column, r.cell_type, str(r.settings), len(r.res.genes), float(r.res.genes["kME"].sum()), hash(mask.tobytes())

    def groups(self, ws, sd, r, mask) -> None:
        if not (sd.reference and sd.target and SU.has_samples(sd)):
            ui.note("This needs two conditions and a sample column. Set them on the Open data page.")
            return
        means, avg = self.means(ws, sd, r, mask)
        d, t = SU.calc(ws, "wg_test", "Comparing the modules", M.compare, r, sd, means, avg, sig=self.sig(r, mask))
        labs = [r.res.label(m) for m in r.modules]
        if t.empty or d.empty:
            ui.note(f"No sample has enough {r.cell_type}.")
            return
        one = not t["pvalue"].notna().any()
        if one:
            st.warning("One sample in a group, so nothing is tested: a difference can come from the animal or the batch.", icon=":material/looks_one:")
        col = SU.colors(ws, sd, "condition")
        a = (d, labs, [sd.reference, sd.target], col)
        kw = dict(title=f"Modules in {r.cell_type}", ylab="Module score", notes=SU.test_notes(t, labs), zero=False)
        SU.figure(ws, "wg_dots", SP.replicate_dots(*a, **kw), lambda: SP.s_replicate_dots(*a, **kw), lambda: d.reset_index(drop=True),
                  marks="dot = one replicate, line = mean" + ("" if one else ", q = adjusted p-value"), title=f"Modules, {sd.target} against {sd.reference}",
                  how=f"One dot per replicate: its mean module score over all its {r.cell_type}. " + SCORE + ". " + ("" if one else "q: t-test on the replicates, adjusted over the modules. ")
                      + "The modules were found from differences between cells within each sample, without using the conditions, so this comparison is fair.")
        st.dataframe(t, width="stretch", column_config={
            sd.reference: st.column_config.NumberColumn(format="%.3f"), sd.target: st.column_config.NumberColumn(format="%.3f"), "difference": st.column_config.NumberColumn(format="%.3f"),
            "pvalue": SU.p_col("p-value"), "padj": SU.p_col("q"), "random": None, "times_random": None, "agree": st.column_config.CheckboxColumn("replicates apart"),
            "n_ref": f"replicates, {sd.reference}", "n_target": f"replicates, {sd.target}"})
        ui.table_download(t.drop(columns=["random", "times_random"]), f"modules {r.cell_type} {sd.target} vs {sd.reference}", "scwg_t")

    def pathways(self, ws, sd, r, mask) -> None:
        st.caption("Which pathways or GO terms each module holds more genes of than expected, against all genes of the network.")
        got = ui.gene_set_picker("scwg_go_sets", ws, sd.gene_names, sd.organism)
        if got is None:
            return
        lib, sets = got
        if st.button("Test every module", type="primary", icon=":material/play_arrow:", key="scwg_go_run"):
            out = PU.run("Testing gene sets for every module", CX.module_go, r.res, sets, lib, estimate=3 * len(r.modules))
            if out is not None:
                r.go = {lib: out}
        tables = {m: t for m, t in (r.go.get(lib) or {}).items() if t is not None and not t.empty}
        if not tables:
            if lib in r.go:
                ui.note("No gene set shares genes with the modules. Check that the library fits the species.")
            return
        sig = {m: t for m, t in tables.items() if (t["padj"] < 0.05).any()}
        plot, box, _ = ui.plot_with_settings("scwg_go_plot")
        with box:
            top = st.slider("Terms per module", 1, 10, 3, key="scwg_go_top")
            show = st.multiselect("Modules", list(tables), list(sig)[:8], key=f"scwg_go_mods_{ui.slug(lib)[:30]}", help="At the start: those with a significant term.")
        sub = {m: tables[m][tables[m]["padj"] < 0.05] for m in show}
        sub = {m: t for m, t in sub.items() if len(t)}
        with plot:
            if sub:
                SU.figure(ws, "wg_go", P.ora_compare(sub, int(top)), lambda: S.ora_compare(sub, int(top)), lambda: pd.concat({m: t.sort_values("padj").head(int(top)) for m, t in sub.items()}),
                          marks="larger dot = larger share of the module's genes is in the term; only adjusted p < 0.05 is shown", title=f"Pathways of the modules: {lib}",
                          how="Column = module, row = term. Colour: adjusted p-value (the further up the scale, the less likely by chance). Dot size: share of the module's genes in the term. No dot: not "
                              "significant.")
            else:
                st.caption("No term is significant (adjusted p < 0.05) in these modules.")
        m = st.selectbox("All terms of one module", list(tables), key="scwg_go_one")
        st.dataframe(tables[m][[c for c in ("term", "padj", "overlap", "odds_ratio", "genes") if c in tables[m]]].head(50), hide_index=True, width="stretch")
        ui.table_download(tables[m], f"{m} {lib}", f"scwg_go_dl_{ui.slug(m)}")

    # ----------------------------------------------------------------- checks

    def trust(self, ws, sd, r, mask) -> None:
        st.write("Modules are always found, also in noise. Two checks show which ones to believe.")
        st.markdown("##### 1. Are they found again in each half of the data?")
        if st.button("Check in two halves", icon=":material/call_split:", key="scwg_chk", type="secondary" if r.checks is not None else "primary"):
            out = PU.run("Looking for the modules in each half", M.stability, r, sd.groups() if SU.has_samples(sd) else None, estimate=35)
            if out is not None:
                r.checks = out
        t = r.checks
        if t is not None:
            d = pd.DataFrame({"group": [*t.index, *t.index], "condition": ["this module"] * len(t) + ["random genes"] * len(t), "sample": "", "value": [*t["overlap"], *t["chance"]]})
            a = (d, list(t.index), ["this module", "random genes"], {"this module": "#1b6ca8", "random genes": "#9aa0a6"})
            kw = dict(ylab="Genes found again (%)", notes={k: "" if ok else "not found" for k, ok in t["found again"].items()})
            SU.figure(ws, "wg_halves", SP.replicate_dots(*a, **kw), lambda: SP.s_replicate_dots(*a, **kw), lambda: t, marks="blue = the module, grey = as many random genes", title="Modules found again in two halves",
                      how="The network was made again in each half of the " + ("samples (every sample is in one half only)" if t.attrs.get("by_sample") else "groups of cells, divided at random")
                          + ". Blue: genes shared by the module and its best match, as % of the genes in either (mean of both halves). Grey: what 95 % of random gene groups of the same size stay "
                          "below. 'not found': not above chance in both halves, or under 20 %.")
            if not t.attrs.get("by_sample"):
                st.caption(":material/info: There are too few samples to put different ones in each half, so this says nothing about other animals.")
            bad = list(t.index[~t["found again"]])
            deep = list(t.index[t["depth"].abs() >= M.DEPTH_R])
            if bad:
                st.warning(f"Not found again: {', '.join(bad)}. Don't build on {'it' if len(bad) == 1 else 'them'}.", icon=":material/warning:")
            if deep:
                st.warning(f"{', '.join(deep)} follow{'s' if len(deep) == 1 else ''} the reads per cell (correlation {M.DEPTH_R} or more). Large, active cells have more reads, so this can be real, but "
                           "check it: find the modules again with 'Remove what follows the reads per cell' under More settings.", icon=":material/warning:")
            st.dataframe(t, width="stretch", column_config={
                "overlap": st.column_config.NumberColumn("found again %", format="%.0f"), "chance": st.column_config.NumberColumn("random genes %", format="%.0f"),
                "depth": st.column_config.NumberColumn("r with reads per cell", format="%.2f"), "found again": st.column_config.CheckboxColumn("above chance")})
            ui.table_download(t, f"module check {r.cell_type}", "scwg_chk_t")
        st.markdown("##### 2. Are they also there in other data?")
        self.elsewhere(ws, sd, r, mask)

    def elsewhere(self, ws, sd, r, mask) -> None:
        n = sd.column(r.column)[mask].value_counts()
        types = [x for x in n.index if x not in ("", r.cell_type) and n[x] >= M.FEWEST * M.SIZE]
        opts = (["Another cell type of this file"] if types else []) + (["The bulk RNA-seq of this project"] if ws.counts is not None and ws.active_counts().shape[1] >= 6 else []) + ["Another .h5ad file"]
        c = st.columns([2, 3], vertical_alignment="bottom")
        src = c[0].selectbox("Other data", opts, key="scwg_osrc")
        name, work = "", None
        if src.startswith("Another cell"):
            ct = c[1].selectbox("Cell type", types, key="scwg_otype", format_func=lambda x: f"{x} ({n[x]:,} cells)", help="Shows whether the module is special to this cell type. It is the same "
                                "animals, so it can't confirm the module.")
            name = f"{ct}, this file"

            def work(progress=None):
                mc = M.metacells(sd, mask & (sd.column(r.column) == ct).to_numpy(), progress=lambda f, t: progress(0.5 * f, t) if progress else None)
                return M.preserved(r, mc.centred(), mc.names, progress=lambda f, t: progress(0.5 + 0.5 * f, t) if progress else None)
        elif src.startswith("The bulk"):
            from labseq.modules.rnaseq_qc import transformed

            c[1].caption(f"{ws.active_counts().shape[1]} samples. In bulk, genes also go together because samples differ in their mix of cells.")
            name = "bulk RNA-seq"
            v = transformed(ws, 10, "vst")

            def work(progress=None):
                return M.preserved(r, v, ws.counts.gene_names, progress=progress)
        else:
            path = c[1].text_input("File", key="scwg_ofile", placeholder="/data/other_ovary.h5ad", help="Another experiment or a published atlas with the same cell type. Genes are matched by name.")
            p = Path(path).expanduser() if path else None
            if p is not None and not p.exists():
                st.caption(":material/search_off: No file at this path.")
            elif p is not None:
                try:
                    scan = C.scan(p)
                    labs = [x for x in scan.obs.columns if 2 <= scan.obs[x].nunique() <= 200]
                    guess = C.guess_roles(scan.obs).get("celltype")
                    c = st.columns(2)
                    lc = c[0].selectbox("Its label column", labs, index=labs.index(guess) if guess in labs else 0, key="scwg_ocol")
                    vals = list(scan.obs[lc].astype(str).value_counts().index) if lc else []
                    ct = c[1].selectbox("Its cell type", vals, index=vals.index(r.cell_type) if r.cell_type in vals else 0, key="scwg_oct")
                    name = f"{ct}, {p.name}"

                    def work(progress=None):
                        o = C.load(scan, progress=lambda f, t: progress(0.4 * f, "reading the file: " + t) if progress else None)
                        mc = M.metacells(o, (o.obs[lc].astype(str) == ct).to_numpy(), progress=lambda f, t: progress(0.4 + 0.3 * f, t) if progress else None)
                        return M.preserved(r, mc.centred(), mc.names, progress=lambda f, t: progress(0.7 + 0.3 * f, t) if progress else None)
                except C.SingleCellError as e:
                    ui.problem(str(e), what="This file can't be used")
        if st.button("Check in this data", icon=":material/fact_check:", key="scwg_ogo", disabled=work is None):
            out = PU.run("Checking the modules in the other data", work, estimate=15)
            if out is not None:
                r.other.pop(name, None)
                r.other[name] = out
        if not r.other:
            return
        shown = list(r.other)[-4:]
        z = pd.DataFrame({k: r.other[k]["z"] for k in shown}).reindex([r.res.label(m) for m in r.modules])
        kw = dict(color=[z.clip(0, 20)], top=20.0, bar="Evidence (Z, 20 and more: darkest)", per_row=1)
        SU.figure(ws, "wg_other", Q.heatmaps([("", z)], **kw), lambda: Q.s_heatmaps([("", z)], **kw), lambda: pd.concat({k: r.other[k] for k in shown}), title="Modules in other data",
                  marks="Z 10 and more: strong evidence; 2 to 10: some evidence; below 2: none",
                  how="Row = module, column = other data. Number = Z of module preservation (Langfelder 2011): are the module's genes more correlated there, and in the same pattern, than random groups of "
                      "as many genes? Large modules reach a high Z more easily, so compare modules of similar size. Empty: fewer than 10 of its genes are in the other data.")
        k = st.selectbox("Details for", shown, index=len(shown) - 1, key=f"scwg_odet_{len(shown)}") if len(shown) > 1 else shown[0]
        t = r.other[k]
        t = t.assign(evidence=t["z"].map(M.verdict))
        st.dataframe(t, width="stretch", column_config={x: st.column_config.NumberColumn(lab, format="%.1f") for x, lab in (("z", "Z"), ("z_density", "Z, genes go together"), ("z_connectivity", "Z, same hubs"))}
                     | {"correlation": st.column_config.NumberColumn("mean correlation", format="%.2f"), "random": st.column_config.NumberColumn("random genes", format="%.2f")})
        ui.table_download(t, f"modules of {r.cell_type} in {k}", "scwg_ot")


MODULE = ScWgcna(id="sc_wgcna", name="Co-expression modules", category="Paths & signals", description="Genes that go up and down together within a cell type (WGCNA), their hub genes, and "
                 "the modules compared between groups.", icon=":material/hub:", requires=("sc",), order=78, assays=("scrna",))
