"""Cell cycle and gene scores: ready-made sets with their paper, own genes, or the up/down genes of a bulk experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import references as RF
from labseq import sc_plots as SP
from labseq import sc_signal_plots as Q
from labseq import scui as SU
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Single cell: scores"
METHOD = ("Score of a cell: mean of the set's genes minus the mean of random genes with similar expression (Tirosh 2016, as Scanpy and Seurat). 0 means "
          "'like random genes', not 'off'.")


def cite(sset: A.ScoreSet) -> str:
    """'Schubert 2018, doi…' for captions, the report and exports."""
    r = RF.REFS.get(sset.ref)
    if r is None:
        return f"Source: {sset.source or 'own list'}."
    return f"Genes: {r.text} https://doi.org/{r.doi}" if r.doi else f"Genes: {r.text}"


def cycle(ws: Workspace, sd) -> tuple[pd.DataFrame | None, str | None]:
    """Phase per cell: (table with S, G2M, phase or None, the file's own column or None)."""
    own = A.file_phase(sd)
    try:
        return SU.calc(ws, "cycle", "Finding the cell-cycle phase of every cell", A.cell_cycle, sd, SU.average(ws, sd)), own
    except ValueError:
        if own:
            return None, own
        raise


def shares(ws: Workspace, sd, phase: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    d = A.phase_shares(sd, phase)
    return d, A.cycling_test(sd, d) if sd.reference and sd.target and len(d) else None


def every_score(ws: Workspace, sd) -> dict[str, A.ScoreResult]:
    return SU.calc(ws, "allscores", "Testing the ready-made scores", A.all_scores, sd, SU.means(ws, sd), SU.average(ws, sd))


def metabolic_scores(ws: Workspace, sd) -> dict[str, A.ScoreResult]:
    return SU.calc(ws, "metascores", "Testing the metabolic pathways", A.all_scores, sd, SU.means(ws, sd), SU.average(ws, sd), metabolic=True)


def _shown(types: list[str]) -> list[str]:
    """The cell types picked for the plots of this page (all when none are picked), in the page's order."""
    pick = st.session_state.get("scs_show") or []
    return [t for t in types if t in pick] if pick else list(types)


class ScScores(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell cycle & scores")
        sd = SU.needs(ws)
        if sd is None:
            return
        mask = SU.filter_bar(ws, sd)
        st.multiselect("Cell types in the plots", sd.levels("celltype"), key="scs_show", placeholder="All",
                       help="Only the plots change: tests and their q-values still cover every cell type.")
        names = ["Cell cycle", "Ready-made scores", "Metabolism", "My genes", "My bulk result"]
        for t, n, fn in zip(ui.tabs(names, key="scs_tabs"), names, (self._cycle, self._ready, self._metabolism, self._own, self._bulk), strict=True):
            with t, ui.guarded(n):
                fn(ws, sd, mask)

    # ------------------------------------------------------------------ cell cycle
    def _cycle(self, ws, sd, mask) -> None:
        try:
            cc, own = cycle(ws, sd)
        except ValueError as e:
            ui.note(str(e))
            return
        src = "app"
        if own:
            src = st.segmented_control("Phase", ["file", "app"], default="file", key="scs_phase_src",
                                       format_func=lambda x: f"From the file ({own})" if x == "file" else "Calculated here") or "file"
            if cc is None:
                src = "file"
            else:
                a, b = sd.column(own).str.replace("/", "").to_numpy(), cc["phase"].to_numpy()
                st.caption(f"The two agree in {100 * np.mean(a == b):.0f} % of the cells.")
        phase = sd.column(own).str.replace("/", "").to_numpy() if src == "file" else cc["phase"].to_numpy()
        lv = [p for p in ("G1", "S", "G2M") if (phase == p).any()] + sorted({p for p in np.unique(phase.astype(str)) if p and p not in ("G1", "S", "G2M")})
        col = {p: SP.PHASE_COLORS.get(p, "#999999") for p in lv}
        note = ("Phase from the expression of 43 S and 54 G2/M genes (Tirosh 2016); the sorting into three phases is rough, and resting (G0) cells are "
                "counted as G1.") if src == "app" else "Phase as stored in the file."
        if sd.embeddings:
            k = "scs_cc_map"
            plot, box, _side = ui.plot_with_settings(k)
            with box:
                m = SU.map_controls(ws, sd, k)
            ix, xy, extra = SU.map_cells(sd, m, mask)
            kw = dict(title="Cell-cycle phase", legend="Phase", names_on=False, **extra, **m["args"])
            with plot:
                SU.figure(ws, "cc_map", SP.umap_groups(xy, phase[ix], col, **kw), lambda: SP.s_umap_groups(xy, phase[ix], col, **kw), lambda: SU.map_data(sd, ix, xy, m, phase[ix], "phase", extra), section=SECTION,
                          title="Cell-cycle phase", how=SU.map_how(m, sd, "its phase of the cell cycle", note))
        if not SU.has_samples(sd):
            SU.can_compare(sd, "The comparison of phases")
            return
        d, test = shares(ws, sd, phase)
        if d.empty:
            ui.note(f"No cell type has {A.MIN_CELLS} cells in a replicate.")
            return
        types = _shown([t for t in sd.levels("celltype") if (d["celltype"] == t).any()])
        conds = [sd.reference, sd.target] if sd.target else sd.levels("condition")
        ph = [p for p in lv if p in d]
        mean = d.groupby(["celltype", "condition"])[ph].mean()
        rows = [(t, c) for t in types for c in conds if (t, c) in mean.index]
        sh = mean.loc[rows]
        grp = pd.Series([t for t, _ in rows], index=[f"{t} {c}" for t, c in rows])
        sh.index = grp.index
        kw = dict(title="Phases per cell type (mean of the replicates)", legend="Phase")
        SU.figure(ws, "cc_bars", SP.stacked(sh, col, **kw), lambda: SP.s_stacked(sh, col, **kw), lambda: 100 * sh, section=SECTION, title="Phases per cell type",
                  how="One bar per cell type and condition, all its cells = 100 %. The height of a colour is the share of cells in that phase, averaged over the replicates.")
        if test is None or not len(test):
            return
        x = d.assign(value=100 * (1 - d["G1"]) if "G1" in d else 100.0).rename(columns={"celltype": "group"})
        x = x[x["condition"].isin(conds)]
        a = (x, types, conds, SU.colors(ws, sd, "condition"))
        kw2 = dict(title="Cycling cells (S + G2/M)", ylab="% of the cells of the type", notes=SU.test_notes(test, types))
        SU.figure(ws, "cc_dots", SP.replicate_dots(*a, **kw2), lambda: SP.s_replicate_dots(*a, **kw2), lambda: x[["sample", "condition", "group", "value", "cells"]], section=SECTION, marks="dot = one replicate, line = mean, q = adjusted p-value", title="Cycling cells",
                  how="One dot per replicate: the share of its cells in S or G2/M. Line: mean. Small q: the conditions really differ. q: adjusted p-value of a t-test on the replicates' shares (arcsine square root).")
        st.dataframe(test, width="stretch", column_config=_share_cols(sd))
        st.caption("The cell cycle is not removed from the data. Epiblast and streak cells divide very fast, so 'regressing out' the cycle can remove real "
                   "biology together with it.")

    # ------------------------------------------------------------------ ready-made
    def _ready(self, ws, sd, mask) -> None:
        sets = A.ready_sets()
        themes = sorted(dict.fromkeys(s["theme"] for s in sets), key=lambda t: t == "Negative control")  # always the same order
        if sd.reference and sd.target and SU.has_samples(sd) and st.toggle("All scores at once", False, key="scs_all", help="Every ready-made score in every "
                                                                          "cell type, tested on replicates (with one sample per group: shown without a test)."):
            self._overview(ws, sd)
        c = st.columns(2)
        th = c[0].selectbox("Theme", themes, key="scs_theme")
        inn = [s for s in sets if s["theme"] == th]
        sid = c[1].selectbox("Score", [s["id"] for s in inn], format_func=lambda i: next(s["name"] for s in inn if s["id"] == i), key=f"scs_set_{ui.slug(th)}")
        sset = A.ready_score(sd, sid)
        self._score(ws, sd, mask, sset, "ready")

    # ------------------------------------------------------------------ metabolism
    def _metabolism(self, ws, sd, mask) -> None:
        st.write("How strongly each cell type uses the genes of glycolysis, respiration and other metabolic pathways.")
        st.caption("These are scores of RNA: they show which cells are equipped for a pathway, not how fast it runs. Flux, nutrients and enzyme activity need "
                   "other measurements (for example isotope tracing or Seahorse).")
        t, used = SU.calc(ws, "metabolism", "Scoring the metabolic pathways", A.metabolic_activity, sd, SU.means(ws, sd), SU.average(ws, sd))
        if t.empty:
            ui.note("No cell type has enough cells, or too few genes of the pathways are in this file.")
            return
        plot, box, _side = ui.plot_with_settings("scs_meta")
        types = [x for x in _shown(sd.levels("celltype")) if x in set(t.columns.get_level_values(0))]
        smp = t.columns.get_level_values(1)
        group = pd.Series(sd.groups()).reindex(smp).fillna("").astype(str).to_numpy()
        have = [c for c in ([sd.reference, sd.target] if sd.target else []) if c in group] + [c for c in sd.levels("condition") if c in group and c not in (sd.reference, sd.target)]
        with box:
            opts = (["Conditions side by side"] if len(have) > 1 else []) + (["Samples side by side"] if 1 < len(set(smp)) <= 12 else []) + ["All cells of a type together"]
            how = st.radio("Show", opts, key="scs_meta_by")
            color = st.radio("Colour", ["Compared within each pathway", "The score itself"], key="scs_meta_col", help="Within each pathway: every row gets its own scale, so that you "
                             "see which cells use the pathway most, whatever its level.")
            names = st.multiselect("Pathways", list(t.index), key="scs_meta_paths", placeholder="All")
        t = t.loc[names] if names else t
        if how.startswith("Cond"):
            parts = [(c, t.loc[:, group == c].T.groupby(level=0).mean().T) for c in have]
        elif how.startswith("Samp"):
            parts = [(s, t.loc[:, smp == s].droplevel(1, axis=1)) for s in dict.fromkeys(smp)]
            parts.sort(key=lambda p: have.index(sd.groups().get(p[0])) if sd.groups().get(p[0]) in have else 99)
            parts = [(f"{s} ({sd.groups().get(s)})" if sd.groups().get(s) and sd.groups().get(s) != s else s, m) for s, m in parts]
        else:
            parts = [("", t.T.groupby(level=0).mean().T)]
        panels = [(n, m.reindex(columns=types)) for n, m in parts]
        every = pd.concat([m for _, m in panels], axis=1)
        within = color.startswith("Comp") and every.notna().sum(axis=1).max() >= 3
        if within:
            mid, sd_ = every.mean(axis=1), every.std(axis=1).replace(0, np.nan)
            z = [m.sub(mid, axis=0).div(sd_, axis=0).clip(-2, 2) for _, m in panels]
            kw = dict(color=z, top=2.0, bar="Compared with the pathway's mean (SD)")
        else:
            kw = dict(bar="Score")
        per = 3 if len(panels) > 4 else min(2, len(panels))
        kw |= dict(center=True, per_row=per, numbers=per * len(types) <= 24)
        with plot:
            SU.figure(ws, "meta_heat", Q.heatmaps(panels, **kw), lambda: Q.s_heatmaps(panels, **kw), lambda: pd.concat({n or "all cells": m for n, m in panels}, axis=1), section=SECTION,
                      title="Metabolic pathways per cell type", how="Row = pathway, column = cell type" + (", one panel per " + ("condition (mean of its replicates)" if how.startswith("Cond") else "sample") if len(panels) > 1 else "")
                      + (". Number = score" if kw["numbers"] else ". Score (point at a cell to see it)") + ": the mean of the pathway's genes minus random genes with similar expression; above 0 = more than random genes. "
                      + ("Colour compares within a row: red = more than this pathway's average over all cells shown, blue = less, in standard deviations (2 and more: darkest). Colours can't be compared "
                         "between rows. " if within else "Red = more than random genes, blue = less. ") + "Empty = too few cells. Genes: MSigDB Hallmark (glycolysis, oxidative phosphorylation) and Reactome.")
        few = list(used.loc[used["genes in this file"] < A.SMALL_SET, "pathway"])
        if few:
            st.caption(f":material/info: Left out because fewer than {A.SMALL_SET} of their genes are in this file: {', '.join(few)}. They are still under Ready-made scores.")
        if sd.reference and sd.target and SU.has_samples(sd):
            st.markdown(f"##### What changes in {sd.target} against {sd.reference}")
            self._overview(ws, sd, metabolic=True)
        with st.expander("The pathways and their genes", icon=":material/list:"):
            st.dataframe(used, width="stretch", hide_index=True)
            st.caption("To see one pathway on the map, with its genes and its test, choose the theme 'Metabolism' under Ready-made scores. Some pathways share genes: oxidative "
                       "phosphorylation contains most of the TCA cycle, and glycolysis a part of the pentose phosphate pathway.")

    def _overview(self, ws, sd, metabolic: bool = False) -> None:
        res = metabolic_scores(ws, sd) if metabolic else every_score(ws, sd)
        if not res:
            ui.note("None of the sets has enough genes in this file.")
            return
        t = pd.DataFrame({k: v.table["times_random"] for k, v in res.items()}).T
        q = pd.DataFrame({k: v.table["padj"].where(v.table["random"] < 0.05) for k, v in res.items()}).T
        t = t[[x for x in _shown(sd.levels("celltype")) if x in t]].dropna(axis=1, how="all")
        star = q[t.columns].map(lambda v: "*" if v < 0.05 else "")
        if t.empty:
            ui.note("No cell type has enough cells in both conditions.")
            return
        one = not q.notna().to_numpy().any() and sd.groups().value_counts().reindex([sd.reference, sd.target]).fillna(0).min() < 2
        if one:
            st.warning("One sample in a group, so nothing is tested. The colours only say how unusual a difference is compared with random gene sets in these same "
                       "samples; it can still come from the animal or the batch.", icon=":material/looks_one:")
        every = one or st.toggle("Colour the changes that are not significant too", False, key="scs_meta_ns" if metabolic else "scs_all_ns", help="They can look strong and still come from "
                          "one unusual replicate.")
        sig = star.eq("*")
        if not every and not sig.to_numpy().any():
            ui.note(f"{t.shape[0]} scores were tested in {t.shape[1]} cell types; none differs significantly between {sd.reference} and {sd.target}.")
            return
        t, _ = P.heat_order(t, None, True, False)
        star, n_all = star.loc[t.index], len(t)
        if not every:
            keep = sig.loc[t.index].any(axis=1)
            t, star = t.where(sig.loc[t.index])[keep], star[keep]
        kw = dict(title=f"Scores, {sd.target} against {sd.reference}", cbar="times chance", text=star, cluster_rows=False)
        SU.figure(ws, "meta_all" if metabolic else "scores_all", P.matrix_heatmap(t, **kw), lambda: S.matrix_heatmap(t, **kw), lambda: t, section=SECTION, marks=f"red: higher in {sd.target}, blue: lower; 1 = the usual difference of random gene sets; " + ("not tested" if one else "* significant"), title="Metabolic pathways: changes" if metabolic else "All ready-made scores",
                  how="One row per score, one column per cell type. Colour: difference between the conditions, in units of what random gene sets of the same size and expression show (about -2 to 2 is "
                          "chance). " + ("" if every else f"White: not significant; {n_all - len(t)} of the {n_all} scores tested are significant in no cell type and "
                          "are left out. ") + ("Not tested: one sample in a group. " if one else "* adjusted p < 0.05 on the replicates, over all tests here, and larger than 95 % of random sets. ") + ("" if metabolic else "The liver genes are a "
                          "control and should show nothing."))

    # ------------------------------------------------------------------ own genes
    def _own(self, ws, sd, mask) -> None:
        lists = ui.gene_list_input(ws, "scs_own", sd.gene_names, "Genes")
        if not lists:
            ui.note("Paste genes, or pick a saved list or a pathway, to score every cell.")
            return
        n = st.selectbox("Score", list(lists), key="scs_own_pick") if len(lists) > 1 else next(iter(lists))
        ids = lists[n]
        self._score(ws, sd, mask, A.ScoreSet(n, ids, asked=len(ids), source="own list", about="Own list: no published source."), "own")

    # ------------------------------------------------------------------ bulk result
    def _bulk(self, ws, sd, mask) -> None:
        st.write("Which cell types show the change you saw in bulk RNA-seq? The genes that go up or down there are scored in every cell here.")
        store, like = ws.results.get("de", {}), "the group in which the 'up' genes are high"
        up = None if store and not st.toggle("Use a table instead", False, key="scs_bulk_file") else st.file_uploader(
            "Bulk result table (CSV, TSV or Excel: gene, log2 fold change, adjusted p-value)", type=["csv", "tsv", "txt", "xlsx"], key="scs_bulk_up")
        if up is not None:
            try:
                t, name = read_bulk(up), up.name.rsplit(".", 1)[0]
            except ValueError as e:
                ui.problem(str(e), what="This table could not be used")
                return
        elif store and not st.session_state.get("scs_bulk_file"):
            name = st.selectbox("Bulk comparison", list(store), key="scs_bulk_pick")
            r = store[name]
            if r.settings.test == "lrt":
                ui.note("This result compares all groups at once, so its genes have no direction. Pick a comparison of two groups.")
                return
            t, like = r.table[["gene_name", "log2FoldChange", "padj"]], f"**{r.settings.target}** than **{r.settings.reference}**"
        else:
            ui.note("No bulk result yet. Run a comparison on the Differential expression page (RNA-seq tab), open a project that has one, or drop a "
                    "result table here.")
            return
        c = st.columns(4)
        q = c[0].number_input("Adjusted p below", 0.0001, 0.5, 0.05, 0.01, key="scs_bulk_q", format="%.4f")
        lfc = c[1].number_input("|log2FC| at least", 0.0, 10.0, 1.0, 0.25, key="scs_bulk_lfc")
        top = c[2].number_input("At most this many each", 10, 1000, 200, 10, key="scs_bulk_top", help="The genes with the lowest p-values. Very long lists "
                                "make every score look alike.")
        what = c[3].selectbox("Score", ["Up minus down", "Up genes", "Down genes"], key="scs_bulk_what")
        s = t[(t["padj"] < q) & (t["log2FoldChange"].abs() >= lfc)].sort_values("padj")
        upg, dng = (list(s.loc[(s["log2FoldChange"] > 0) == d, "gene_name"].astype(str)[:int(top)]) for d in (True, False))
        a, m1 = A.find_genes(sd.gene_names, upg)
        b, m2 = A.find_genes(sd.gene_names, dng)
        if len(m1) + len(m2) > 0.5 * max(len(upg) + len(dng), 1):
            st.warning("More than half of the bulk genes are not in the single-cell file. Are both from the same species, and do both use gene symbols?",
                       icon=":material/warning:")
        if what == "Up genes":
            b, m2, dng = [], [], []
        elif what == "Down genes":
            a, m1, upg, b, m2, dng = b, m2, dng, [], [], []
        if not a and not b:
            ui.note("No genes left: loosen the cut-offs.")
            return
        st.caption("A higher 'Up minus down' score means: this cell looks more like " + like + " in the bulk "
                   "comparison. Whole-tissue bulk changes can also come from more or fewer cells of a type; compare with the Cell type shares page.")
        self._score(ws, sd, mask, A.ScoreSet(f"{what} in bulk ({name})", a, b, m1 + m2, len(upg) + len(dng), source=f"bulk result '{name}'",
                                             about="Genes from your own bulk comparison."), "bulk")

    # ------------------------------------------------------------------ one score
    def _score(self, ws, sd, mask, sset: A.ScoreSet, k: str) -> None:
        st.markdown(f"##### {sset.name}")
        if sset.what:
            st.write(sset.what)
        r = RF.REFS.get(sset.ref)
        if r is not None:
            st.markdown(f":material/menu_book: {r.text} [doi:{r.doi}](https://doi.org/{r.doi})")
        if sset.about:
            st.caption(sset.about)
        st.caption(f"**{sset.found} of {sset.asked} genes** are in this file" + (f" ({len(sset.up)} up, {len(sset.down)} down)" if sset.down else "") + ".")
        if not sset.found:
            ui.note("None of the genes is in this file.")
            return
        if sset.found < A.SMALL_SET:
            st.warning(f"Only {sset.found} genes: a single gene can decide this score. Look at the genes one by one as well.", icon=":material/warning:")
        with st.expander("The genes", icon=":material/list:"):
            nm = lambda ids: ", ".join(str(sd.gene_names[i]) for i in ids)  # noqa: E731
            st.markdown(("**Up:** " if sset.down else "") + nm(sset.up) + (f"\n\n**Down (subtracted):** {nm(sset.down)}" if sset.down else ""))
            if sset.missing:
                st.markdown("**Not in this file:** " + ", ".join(sset.missing[:200]))
            g = pd.DataFrame({"gene": [str(sd.gene_names[i]) for i in [*sset.up, *sset.down]], "side": ["up"] * len(sset.up) + ["down"] * len(sset.down)})
            ui.table_download(g.assign(score=sset.name, source=cite(sset), notes=sset.about), f"genes {sset.name}", f"scs_{k}_genes", index=False)
        avg = SU.average(ws, sd)
        sig = (sset.name, hash(tuple(sset.up)), hash(tuple(sset.down)))
        v = SU.calc(ws, f"score_{k}", "Scoring every cell", A.score_cells, sd, sset, avg, sig=sig)
        src = cite(sset)
        if sd.embeddings:
            mk = f"scs_{k}_map"
            plot, box, _side = ui.plot_with_settings(mk)
            with box:
                m = SU.map_controls(ws, sd, mk)
                sc = SU.scale_controls(mk, bool(m["by"]), default=(-1.0, 1.0))
            ix, xy, extra = SU.map_cells(sd, m, mask)
            kw = dict(title=sset.name, bar="Score", center=True, **sc, **extra, **m["args"])
            with plot:
                SU.figure(ws, f"score_{k}_map", SP.umap_values(xy, v[ix], **kw), lambda: SP.s_umap_values(xy, v[ix], **kw), lambda: SU.map_data(sd, ix, xy, m, v[ix], "score", extra), section=SECTION,
                          title=sset.name, how=SU.map_how(m, sd, "its score", f"{METHOD} {src}"))
        types, conds = _shown(sd.levels("celltype")), sd.levels("condition") or ["all cells"]
        cond = sd.column("condition")
        cond = np.full(sd.n_cells, "all cells", dtype=object) if cond is None or conds == ["all cells"] else cond.to_numpy()
        smp = sd.column("sample")
        cells, reps = SP.sample_violin(v, sd.column("celltype"), cond, smp if smp is not None else np.full(sd.n_cells, "", dtype=object))
        col = SU.colors(ws, sd, "condition") if conds != ["all cells"] else {"all cells": "#4c72b0"}
        a = (cells, reps, types, conds, col)
        dots = SU.dots_choice(st, f"scs_{k}_dots", len(reps) > 0)
        kw = dict(title=sset.name, ylab="Score", few=A.MIN_CELLS, dots=dots)
        SU.figure(ws, f"score_{k}_violin", SP.violin(*a, **kw), lambda: SP.s_violin(*a, **kw), lambda: reps.reset_index(drop=True), section=SECTION, marks=SP.violin_marks(dots), title=f"{sset.name} per cell type",
                  how=f"The violin is wide where many cells have that score. {SP.violin_how(dots)} 0: no more than random genes. {src}")
        if not (sd.reference and sd.target and SU.has_samples(sd)):
            return
        reps, t = A.score_test(sd, SU.means(ws, sd), sset, avg)
        if t.empty:
            return
        st.markdown(f"**{sd.target} against {sd.reference}, on replicates**")
        d = reps[reps["cells"] >= A.MIN_CELLS].rename(columns={"celltype": "group"})
        b = (d, types, [sd.reference, sd.target], SU.colors(ws, sd, "condition"))
        kw = dict(title=f"{sset.name}, mean of each replicate", ylab="Score", notes=SU.test_notes(t, types), zero=False)
        SU.figure(ws, f"score_{k}_dots", SP.replicate_dots(*b, **kw), lambda: SP.s_replicate_dots(*b, **kw), lambda: d.reset_index(drop=True), section=SECTION, marks="dot = one replicate, line = mean, q = adjusted p-value", title=f"{sset.name}: test",
                  how=f"One dot per replicate: its mean score in that cell type. Line: mean. q: t-test on the replicates, adjusted over the cell types. {src}")
        st.dataframe(t, width="stretch", column_config=SU.TYPE_COL | {
            sd.reference: st.column_config.NumberColumn(format="%.3f"), sd.target: st.column_config.NumberColumn(format="%.3f"),
            "difference": st.column_config.NumberColumn(format="%.3f"), "pvalue": SU.p_col("p-value"),
            "padj": SU.p_col("q"),
            "random": st.column_config.NumberColumn("random sets as big", format="%.3f", help="Share of random gene sets (same size, same expression) whose "
                                                    "difference is at least as big. Above 0.05: random genes change as much, so the score says little."),
            "n_ref": f"replicates, {sd.reference}", "n_target": f"replicates, {sd.target}",
            "times_random": st.column_config.NumberColumn("× random", format="%.1f", help="Difference in units of the spread of random sets"),
            "agree": st.column_config.CheckboxColumn("replicates apart")})
        ui.table_download(t.assign(score=sset.name, genes=cite(sset)), f"score {sset.name}", f"scs_{k}_t")
        weak = t[(t["padj"] < 0.05) & (t["random"] >= 0.05)]
        if len(weak):
            st.info(f"In {', '.join(weak.index)} random gene sets change as much as this score. The difference is probably not specific to these genes.",
                    icon=":material/info:")
        kind = ws.chrom_kind("scscore", SU.dsid(ws))
        have = ws.results.get(kind, {})
        if k != "ready" and st.button("Update in Main findings" if sset.name in have else "Add to Main findings", key=f"scs_{k}_keep",
                                      icon=":material/add:"):
            ws.put(kind, sset.name, A.ScoreResult(sset, reps, t, sd.reference, sd.target, {"score": sset.name, "source": sset.source, "genes": sset.found}))
            st.toast("Added to Main findings.")


def _share_cols(sd) -> dict:
    return SU.TYPE_COL | {
            sd.reference: st.column_config.NumberColumn(f"{sd.reference} %", format="%.1f"), sd.target: st.column_config.NumberColumn(f"{sd.target} %", format="%.1f"),
            "difference": st.column_config.NumberColumn("difference (points)", format="%.1f"), "ratio": st.column_config.NumberColumn(format="%.2f"),
            "pvalue": SU.p_col("p-value"), "padj": SU.p_col("q"),
            "agree": st.column_config.CheckboxColumn("replicates apart")}


def read_bulk(up) -> pd.DataFrame:
    """gene_name, log2FoldChange, padj from a DESeq2, edgeR or limma table."""
    import re

    n = up.name.lower()
    t = pd.read_excel(up) if n.endswith(".xlsx") else pd.read_csv(up, sep=None, engine="python")
    want = {"gene_name": r"^(gene_?name|symbol|gene_?symbol|external_gene_name|gene|genes|sym)$", "log2FoldChange": r"^(log2_?(fold_?change|fc)|logfc|avg_log2fc|lfc)$",
            "padj": r"^(padj|adj\.?p\.?val(ue)?|fdr|p_val_adj|q_?val(ue)?|p\.?adjust(ed)?)$"}
    out = {}
    for k, pat in want.items():
        c = next((c for c in t if re.search(pat, str(c).strip().replace(" ", "_"), re.I)), None)
        if c is None and k == "gene_name" and not pd.api.types.is_numeric_dtype(t.iloc[:, 0]):
            c = t.columns[0]
        if c is None:
            raise ValueError(f"No column for {'the gene' if k == 'gene_name' else 'the log2 fold change' if k == 'log2FoldChange' else 'the adjusted p-value'} "
                             f"was found. Name it {k}. Columns in the table: {', '.join(map(str, t.columns[:12]))}.")
        out[k] = t[c]
    d = pd.DataFrame(out)
    for k in ("log2FoldChange", "padj"):
        d[k] = pd.to_numeric(d[k], errors="coerce")
    return d.dropna()


MODULE = ScScores(id="sc_scores", name="Cell cycle & scores", category="Compare", description="Phase of every cell, and gene scores with their "
                  "paper: ready-made, own genes, or your bulk result.", icon=":material/speed:", requires=("sc",), provides=("scscore",), order=70,
                  assays=("scrna",))
