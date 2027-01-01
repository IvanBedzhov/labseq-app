"""Where is my gene on? One gene in detail, several genes, two genes together."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from labseq import sc_plots as SP
from labseq import sc_prep_plots as PP
from labseq import scui as SU
from labseq import suggest, ui
from labseq.analysis import singlecell as A
from labseq.analysis.heatmap import zscore_rows
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.sc_celltypes import TWO, dot_values

FEW = A.MIN_CELLS
MANY = {"dots": "Dot plot", "violins": "Stacked violins", "between": "Each gene between groups"}
STACK_CELLS = 1500


class ScGenes(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Genes")
        sd = SU.needs(ws)
        if sd is None:
            return
        mask = SU.filter_bar(ws, sd)
        names = ["One gene", "Several genes", "Heatmap", "Two genes together"]
        for t, n, fn in zip(ui.tabs(names, key="scg_tabs"), names, (self._one, self._many, self._heat, self._two), strict=True):
            with t, ui.guarded(n):
                fn(ws, sd, mask)

    # ------------------------------------------------------------------ one gene
    def _one(self, ws: Workspace, sd, mask: np.ndarray) -> None:
        cols = SU.groupings(sd, 60)
        c = st.columns(3)
        g = SU.gene_box(ws, sd, box=c[0])
        by = c[1].selectbox("Group by", cols, format_func=SU.name_of, key="scg_by")
        few = [None, *[x for x in SU.groupings(sd, 6, 2) if x != by]]
        split = c[2].selectbox("Split by", few, index=few.index("condition") if "condition" in few else 0, key=f"scg_split_{ui.slug(by)}",
                               format_func=lambda x: "Nothing" if x is None else SU.name_of(x), help="One violin per group of this column, side by side.")
        if g is None:
            return
        name = str(sd.gene_names[g])
        x = sd.expr(g)
        on = float((x[mask] > 0).mean())
        st.markdown(f"**{name}** was seen in **{100 * on:.1f} %** of the {int(mask.sum()):,} cells shown. A cell without it may still make it: "
                    "single-cell data misses much of the RNA, most of all of weakly expressed genes.")
        if on == 0:
            ui.note(f"{name} was not seen in any of these cells.")
        if sd.embeddings:
            self._maps(ws, sd, mask, name, x, by)
        left, right = st.columns([2, 3], gap="medium")
        with left:
            self._bars(ws, sd, mask, name, x, by)
        with right:
            self._violin(ws, sd, mask, name, x, by, split)

    @staticmethod
    def _maps(ws, sd, mask, name, x, by) -> None:
        k = "scg_map"
        plot, box, _side = ui.plot_with_settings(k)
        with box:
            m = SU.map_controls(ws, sd, k)
            sc = SU.scale_controls(k, bool(m["by"]))
            top = st.toggle("Cells with most on top", False, key=f"{k}_top", help="Makes rare positive cells visible, but the gene then looks "
                            "more widespread than it is. Off: mixed order.")
            scale = st.selectbox("Colours", [*SP.SCALES, "style"], format_func=lambda v: "From the Figure studio" if v == "style" else
                                 f"Grey to {v}", key=f"{k}_scale")
        ix, xy, extra = SU.map_cells(sd, m, mask)
        title = SU.name_of(by)
        lab = sd.column(by).to_numpy()[ix]
        a = (xy, lab, SU.colors(ws, sd, by))
        kg = dict(title=title, legend=title, names_on=False, below=True, **extra, **m["args"])
        kw = dict(title=name, on_top=top, scale=scale, below=not m["by"], **sc, **extra, **m["args"])
        rng = f"colours from {sc['limits'][0]:g} to {sc['limits'][1]:g}." if sc["limits"] else "the brightest 0.5 % of positive cells share the top colour."
        with plot:
            one, two = (st.container(), st.container()) if m["by"] else st.columns(2, gap="medium")
            with one:
                SU.figure(ws, "gene_groups", SP.umap_groups(*a, **kg), lambda: SP.s_umap_groups(*a, **kg), lambda: SU.map_data(sd, ix, xy, m, lab, title, extra),
                          title=f"{title} on the {m['name']}", how=SU.map_how(m, sd, f"its {title[:1].lower() + title[1:]}"), narrow=not m["by"])
            with two:
                SU.figure(ws, "gene_umap", SP.umap_values(xy, x[ix], **kw), lambda: SP.s_umap_values(xy, x[ix], **kw),
                          lambda: SU.map_data(sd, ix, xy, m, x[ix], name, extra), title=f"{name} on the {m['name']}", narrow=not m["by"],
                          how=f"The same cells; the darker a cell, the more {name} was seen in it. Values: log, normalised; {rng}" + (" The highest cells are drawn on top." if top else ""))

    @staticmethod
    def _bars(ws, sd, mask, name, x, by) -> None:
        pc = (st.segmented_control("Cells with the gene", ["% of cells", "Number of cells"], default="% of cells", key="scg_bar") or "% of cells") == "% of cells"
        g = sd.column(by).to_numpy()[mask]
        t = pd.DataFrame({"group": g, "on": x[mask] > 0})
        t = t[t["group"] != ""].groupby("group")["on"].agg(["sum", "size"]).set_axis(["with", "all"], axis=1).astype(int)
        order = [v for v in sd.levels(by) if v in t.index]
        t = t.loc[order]
        kw = dict(percent=pc, gene=name, title=f"Cells with {name}")
        col = SU.colors(ws, sd, by)
        SU.figure(ws, "gene_bars", SP.seen_bars(t, order, col, **kw), lambda: SP.s_seen_bars(t, order, col, **kw),
                  lambda: t.assign(percent=(100 * t["with"] / t["all"]).round(2)), marks="coloured = gene seen, grey = not seen", title=f"Cells with {name}", narrow=True,
                  how="One bar per group. Coloured part: cells in which the gene was seen; grey: the other cells of the group.")

    @staticmethod
    def _violin(ws, sd, mask, name, x, by, split) -> None:
        alone = "all cells"
        n = int(mask.sum())
        cond = sd.column(split).to_numpy()[mask] if split else np.full(n, alone, dtype=object)
        conds = [c for c in sd.levels(split) if (cond == c).any()] if split else [alone]
        smp = sd.column("sample")
        smp = smp.to_numpy()[mask] if smp is not None else np.full(n, "", dtype=object)
        grp = sd.column(by).to_numpy()[mask]
        cells, reps = SP.sample_violin(x[mask], grp, cond, smp)
        cells = cells[cells["condition"].isin(conds)]
        col = SU.colors(ws, sd, split) if split else {alone: "#4c72b0"}
        c = st.columns([3, 1.4, 1.4], vertical_alignment="bottom")
        types = [t for t in sd.levels(by) if (grp == t).any()]
        show = c[0].multiselect("Groups in this plot", types, key=f"scg_vtypes_{ui.slug(by)}", placeholder="All")
        dots = SU.dots_choice(c[1], "scg_vdots", len(reps) > 0)
        half = len(conds) == 2 and c[2].toggle("Split violins", False, key="scg_half", help="The two groups as the two halves of one violin.")
        a = (cells, reps, show or types, conds, col)
        what = SU.name_of(by).lower()
        kw = dict(title=f"{name} per {what}", few=FEW, split=half, dots=dots)
        t = reps.rename(columns={"group": what, "condition": SU.name_of(split).lower() if split else "cells of", "size": "cells"})
        seen = pd.DataFrame({"g": grp, "c": cond, "s": smp, "on": x[mask] > 0}).groupby(["g", "c", "s"])["on"].mean()
        t["% cells with it"] = [100 * seen.get(k_, np.nan) for k_ in zip(reps["group"], reps["condition"], reps["sample"], strict=True)]
        t = t.round(4).reset_index(drop=True)
        SU.figure(ws, "gene_violin", SP.violin(*a, **kw), lambda: SP.s_violin(*a, **kw), lambda: t, marks=SP.violin_marks(dots), title=f"{name} per {what}",
                  how=f"The violin is wide where many cells have that value. {SP.violin_how(dots)} The test is on the Compare groups page.")

    # ------------------------------------------------------------------ several genes
    @staticmethod
    def _genes(ws, sd, key: str, most: int) -> list[str]:
        lists = ui.gene_list_input(ws, key, sd.gene_names, "Genes")
        ids = list(dict.fromkeys(g for v in lists.values() for g in v))
        if not ids:
            ui.note("Paste some genes, or pick a saved list or a pathway, to see them in every group.")
        if len(ids) > most:
            st.caption(f"The first {most} of {len(ids)} genes are shown. For a whole gene set, use the Cell cycle & scores page.")
        return ids[:most]

    def _many(self, ws, sd, mask) -> None:
        ids = self._genes(ws, sd, "scg_many", 60)
        if not ids:
            return
        kind = st.radio("Plot", list(MANY), horizontal=True, key="scg_many_kind", format_func=MANY.get)
        c = st.columns([1, 1.4, 1, 1])
        by = c[0].selectbox("Group by", SU.groupings(sd, 60), format_func=SU.name_of, key="scg_many_by")
        pick = c[1].multiselect("Groups", sd.levels(by), key=f"scg_many_g_{ui.slug(by)}", placeholder="All",
                                help="The groups in this plot, in this order. Empty = all. With 'Compare within each gene', the z-score is over the groups shown.")
        if kind == "violins":
            return self._stacked(ws, sd, mask, ids, by, list(pick) or sd.levels(by))
        if kind == "between":
            return self._between(ws, sd, mask, ids, by, list(pick) or sd.levels(by), c[2])
        scaled = c[2].toggle("Compare within each gene", False, key="scg_many_z", help="Colours show how far a group is above or below the average of that gene "
                             "(z-score).")
        split = c[3].toggle("Split by condition", False, key="scg_many_split", disabled=len(sd.levels("condition")) < 2 or by == "condition")
        lim = SU.scale_controls(f"scg_many_{scaled}", False, default=(-2.0, 2.0) if scaled else (0.0, 3.0))["limits"]
        m = SU.filtered_means(ws, sd, mask, by)
        types = list(pick) or sd.levels(by)
        if split and by != "condition":
            g = sd.groups()
            conds = sd.levels("condition")
            cond = m.n.index.get_level_values(1).map(g)
            order = [f"{t} · {v}" for t in types for v in conds]
            ix = pd.MultiIndex.from_arrays([[f"{t} · {v}" for t, v in zip(m.n.index.get_level_values(0), cond, strict=True)],
                                            m.n.index.get_level_values(1)])
            m = A.TypeMeans(m.mean.set_axis(ix, axis=1), m.frac.set_axis(ix, axis=1), m.n.set_axis(ix))
            types = order
        a = dot_values(m, ids, sd.gene_names, types, scaled)
        bar = "z-score" if scaled else "Mean expression"
        kw = dict(title="", bar=bar, center=scaled, limits=lim)
        SU.figure(ws, "genes_dot", SP.dotplot(*a, **kw), lambda: SP.s_dotplot(*a, **kw),
                  lambda: a[0].T.add_prefix(f"{bar}, ").join(a[1].T.add_prefix("% cells, ")), marks="z-score: 0 = the gene's own average, 1 = one standard deviation above it" if scaled else "", title=f"Genes per {SU.name_of(by).lower()}",
                  how="One dot per gene and group. Dot size: percent of cells in which the gene was seen. Colour: " + ("above or below the gene's own average (z-score)." if
                          scaled else "mean of all cells (log, normalised)."))

    @staticmethod
    def _stacked(ws, sd, mask, ids, by, groups) -> None:
        most = 30
        if len(ids) > most:
            st.caption(f"The first {most} genes are shown as violins.")
            ids = ids[:most]
        g = sd.column(by).to_numpy()
        rng = np.random.default_rng(0)
        at = {}
        for v in groups:
            j = np.flatnonzero(mask & (g == v))
            at[v] = np.sort(rng.choice(j, STACK_CELLS, replace=False)) if len(j) > STACK_CELLS else j
        names = [str(sd.gene_names[i]) for i in ids]
        values = {}
        for i, n in zip(ids, names, strict=True):
            x = sd.expr(i)
            values[n] = {v: x[at[v]] for v in groups}
        col = SU.colors(ws, sd, by, groups)
        what = SU.name_of(by).lower()
        SU.figure(ws, "genes_stack", PP.stacked_violins(values, names, groups, col), lambda: PP.s_stacked_violins(values, names, groups, col),
                  lambda: pd.DataFrame({n: {v: float(np.mean(values[n][v])) if len(values[n][v]) else np.nan for v in groups} for n in names}),
                  title=f"Genes per {what}",
                  how=f"One row per gene, one column per {what}. The violin is wide where many cells have that value; each row has its own scale "
                      f"(log, normalised), so compare the groups within a row, not the rows. At most {STACK_CELLS:,} random cells per {what}. "
                      "Colour only tells the groups apart. Single cells of one animal are not independent: tests are under 'Each gene between groups'.")

    @staticmethod
    def _between(ws, sd, mask, ids, by, groups, box) -> None:
        if not SU.can_compare(sd, "Comparing groups gene by gene"):
            return
        most = 16
        if len(ids) > most:
            st.caption(f"The first {most} genes are shown.")
            ids = ids[:most]
        size = pd.Series(sd.column(by).to_numpy()[mask]).value_counts()
        within = box.selectbox(f"Within {SU.name_of(by).lower()}", groups, key=f"scg_btw_in_{ui.slug(by)}",
                               index=int(np.argmax([size.get(v, 0) for v in groups])), help="The conditions are compared in these cells only.")
        conds = sd.levels("condition")
        m = SU.filtered_means(ws, sd, mask, by)
        cols = [k for k in m.n.index if k[0] == within]
        if not cols:
            ui.note(f"No cells of {within} in the cells chosen.")
            return
        g = sd.groups()
        names = [str(sd.gene_names[i]) for i in ids]
        d = pd.DataFrame([(n, g.get(s_, ""), s_, float(m.mean.loc[i, (within, s_)]), int(m.n[(within, s_)]))
                          for i, n in zip(ids, names, strict=True) for (_, s_) in cols],
                         columns=["group", "condition", "sample", "value", "cells"])
        d = d[d["condition"].isin(conds) & (d["cells"] >= FEW)]
        notes, test = {}, None
        ref, tgt = (sd.reference, sd.target) if sd.reference and sd.target else (conds[0], conds[1]) if len(conds) == 2 else ("", "")
        counts = d.drop_duplicates("sample").groupby("condition").size()
        if ref and min(counts.get(ref, 0), counts.get(tgt, 0)) >= 2:
            rows = []
            for n in names:
                x = d[d["group"] == n]
                a_, b_ = x.loc[x["condition"] == ref, "value"].to_numpy(), x.loc[x["condition"] == tgt, "value"].to_numpy()
                p = float(stats.ttest_ind(b_, a_).pvalue) if np.ptp(np.r_[a_, b_]) > 0 else np.nan
                rows.append((n, a_.mean(), b_.mean(), b_.mean() - a_.mean(), p, len(a_), len(b_)))
            test = pd.DataFrame(rows, columns=["gene", ref, tgt, "difference", "pvalue", f"animals {ref}", f"animals {tgt}"]).set_index("gene")
            test.insert(4, "padj", A.bh(test["pvalue"]))
            notes = {n: (f"q = {q:.2g}" if np.isfinite(q) else "") for n, q in test["padj"].items()}
        else:
            st.caption(f":material/info: No test: each condition needs at least 2 animals with {FEW} or more cells of {within} "
                       f"(now {', '.join(f'{k} {v}' for k, v in counts.items()) or 'none'}).")
        col = SU.colors(ws, sd, "condition")
        kw = dict(title=f"In {within}", ylab="Mean expression of the animal (log, normalised)", notes=notes, zero=True)
        a = (d, names, [c_ for c_ in conds if c_ in set(d["condition"])], col)
        SU.figure(ws, "genes_between", SP.replicate_dots(*a, **kw), lambda: SP.s_replicate_dots(*a, **kw), lambda: d.reset_index(drop=True),
                  marks="dot = one animal (replicate), line = mean" + (", q = adjusted p-value" if notes else ""), title=f"Genes in {within}",
                  how=f"One column per gene. Each dot is one animal: the mean of its cells of {within} (animals with fewer than {FEW} such cells are left out); the line is the mean of the "
                      "animals of a condition. " + (f"q: t-test on the animals ({tgt} against {ref}), corrected for the {len(names)} genes shown "
                                                    "(Benjamini-Hochberg)." if notes else "No test: too few animals."))
        if test is not None:
            st.dataframe(test, width="stretch", column_config={"pvalue": SU.p_col("p-value"), "padj": SU.p_col("q")})

    # ------------------------------------------------------------------ heatmap
    def _heat(self, ws, sd, mask) -> None:
        ids = self._genes(ws, sd, "scg_heat", 150)
        if not ids:
            return
        k = "scg_hm"
        plot, box, _side = ui.plot_with_settings(k)
        with box:
            by = st.selectbox("Group by", SU.groupings(sd, 60), format_func=SU.name_of, key=f"{k}_by")
            show = st.selectbox("Show", ["cells", "mean", "pct"], key=f"{k}_show", format_func={"cells": "Every cell", "mean": "Average per group",
                                                                                            "pct": "% of cells with the gene"}.get)
            scaled = st.toggle("Compare within each gene", show != "pct", key=f"{k}_z_{show}", help="z-score: how far above or below the gene's own average, over what is "
                               "shown. Off: the expression itself, so strong genes dominate.")
            order = st.toggle("Put similar genes together", False, key=f"{k}_cl", help="Off: the order of your list.")
            most = st.slider("Cells per group, at most", 20, 500, 100, 20, key=f"{k}_n", help="Random cells, so that big groups do not fill the plot.") if show == "cells" else 0
            pick = st.multiselect("Groups", sd.levels(by), key=f"{k}_g_{ui.slug(by)}", placeholder="All")
            d0 = (-2.0, 2.0) if scaled else (0.0, 100.0) if show == "pct" else (0.0, 3.0)
            c = st.columns(2)
            lo = c[0].number_input("Colours from", value=d0[0], step=0.5, key=f"{k}_lo_{show}_{scaled}")
            hi = c[1].number_input("to", value=d0[1], step=0.5, key=f"{k}_hi_{show}_{scaled}")
        levels = [v for v in sd.levels(by) if not pick or v in pick]
        names = [str(sd.gene_names[i]) for i in ids]
        if show == "cells":
            g = sd.column(by).to_numpy()
            rng = np.random.default_rng(0)
            at = []
            for v in levels:
                j = np.flatnonzero(mask & (g == v))
                at.append(np.sort(rng.choice(j, most, replace=False)) if len(j) > most else j)
            at = np.concatenate(at) if at else np.zeros(0, dtype=int)
            groups = [str(v) for v in g[at]]
            d = pd.DataFrame([sd.expr(i)[at] for i in ids], index=names)
            if sd.barcodes is not None:
                d.columns = np.asarray(sd.barcodes)[at].astype(str)
        else:
            m = SU.filtered_means(ws, sd, mask, by)
            d = m.per_type("mean" if show == "mean" else "frac").loc[ids].set_axis(names)
            d = d[[v for v in levels if v in d]] * (100 if show == "pct" else 1)
            groups = list(d.columns)
        with plot:
            if d.shape[1] < 2:
                ui.note("Fewer than two columns are left: choose more groups or cells.")
                return
            if scaled:
                d = zscore_rows(d)
            flat = d.index[~np.isfinite(d.to_numpy(dtype=float)).all(axis=1) | (d.max(axis=1) == d.min(axis=1)).to_numpy()]
            if order and len(d) > 2:
                from scipy.cluster.hierarchy import leaves_list, linkage

                d = d.iloc[leaves_list(linkage(np.nan_to_num(d.to_numpy(dtype=float)), "average", optimal_ordering=True))]
            bar = "z-score" if scaled else "% of cells" if show == "pct" else "Expression"
            a = (d, groups, SU.colors(ws, sd, by))
            kw = dict(title="", bar=bar, center=scaled, limits=(float(lo), float(hi)) if hi > lo else None, cells=show == "cells")
            SU.figure(ws, "genes_heat", SP.heat(*a, **kw), lambda: SP.s_heat(*a, **kw), lambda: d, marks="z-score: 0 = the gene's own average, 1 = one standard deviation above it" if scaled else "", title=f"Heatmap per {SU.name_of(by).lower()}",
                      how=(f"Each column is one cell, at most {most} random cells per group. " if show == "cells" else "Each column is one group, all its cells averaged. ")
                      + ("Colour: z-score of the gene over the columns shown." if scaled else "Colour: percent of cells in which the gene was seen." if show == "pct" else
                         "Colour: expression (log, normalised).") + (f" Values beyond {lo:g} and {hi:g} share the end colours." if float(np.nanmax(d.to_numpy())) > hi or float(np.nanmin(d.to_numpy())) < lo else "")
                      + (f" {TWO}" if scaled and d.shape[1] == 2 else "")
                      + (f" No difference to show for {', '.join(flat[:8])}." if scaled and len(flat) else ""))

    # ------------------------------------------------------------------ two genes
    def _two(self, ws, sd, mask) -> None:
        c = st.columns(3)
        first = SU.first_gene(sd)
        have = [g for g in ("T", "Sox2", "Mesp1", "Foxa2", "Epcam", "Vim") if g in set(sd.gene_names)]
        names = []
        for i, box in enumerate(c[:2]):
            d = have[i] if i < len(have) else first
            v = box.text_input(["First gene", "Second gene"][i], d, key=f"scg_two_{i}").strip()
            suggest.genes(f"scg_two_{i}", sd.gene_names, box=box)
            ids, _ = A.find_genes(sd.gene_names, [v]) if v else ([], [])
            if not ids:
                near = SU.close_names(sd, v)
                ui.note(f"'{v}' is not in this file." + (f" Did you mean {', '.join(near)}?" if near else ""))
                return
            names.append(ids[0])
        cut = c[2].number_input("Counts as on above", 0.0, 10.0, 0.0, 0.25, key="scg_two_cut", help="0: the gene was seen at all in the cell.")
        if names[0] == names[1]:
            ui.note("Choose two different genes.")
            return
        a, b = (sd.expr(i) > cut for i in names)
        na, nb = (str(sd.gene_names[i]) for i in names)
        lab = np.select([a & b, a, b], [f"{na} + {nb}", f"only {na}", f"only {nb}"], "neither").astype(object)
        col = {"neither": SP.OFF, f"only {na}": "#0072B2", f"only {nb}": "#E69F00", f"{na} + {nb}": "#111111"}
        if sd.embeddings:
            k = "scg_two_map"
            plot, box, _side = ui.plot_with_settings(k)
            with box:
                m = SU.map_controls(ws, sd, k)
            ix, xy, extra = SU.map_cells(sd, m, mask)
            kw = dict(title=f"{na} and {nb}", names_on=False, highlight=[v for v in col if v != "neither"], **extra, **m["args"])
            with plot:
                SU.figure(ws, "two_genes", SP.umap_groups(xy, lab[ix], col, **kw), lambda: SP.s_umap_groups(xy, lab[ix], col, **kw),
                          lambda: SU.map_data(sd, ix, xy, m, lab[ix], "genes", extra), title=f"{na} and {nb}", how=SU.map_how(m, sd, "which of the two genes was seen in it", "Cells with neither gene lie underneath. A gene that was not seen may still be on: single-cell data misses much of the RNA."))
        d = pd.DataFrame({"type": sd.column("celltype").to_numpy()[mask], "a": a[mask], "b": b[mask]})
        d = d[d["type"] != ""]
        t = d.groupby("type").agg(cells=("a", "size"), a=("a", "mean"), b=("b", "mean"))
        t["both"] = (d["a"] & d["b"]).groupby(d["type"]).mean()
        t["by chance"] = t["a"] * t["b"]
        t = t.reindex([x for x in sd.levels("celltype") if x in t.index])
        t[["a", "b", "both", "by chance"]] *= 100
        t = t.rename(columns={"a": f"% {na}", "b": f"% {nb}", "both": "% both", "by chance": "% both by chance"})
        st.dataframe(t, width="stretch", column_config=SU.TYPE_COL | {c_: st.column_config.NumberColumn(format="%.1f") for c_ in t if c_ != "cells"})
        st.caption("'By chance': how many cells would have both genes if they were on independently of each other within the cell type. Cells with "
                   "both can also be two cells stuck together (doublets).")


MODULE = ScGenes(id="sc_genes", name="Genes", category="Explore", description="One gene on the map with its cell counts and violin, several genes as dot plot or "
                 "heatmap, two genes together.", icon=":material/genetics:", requires=("sc",), order=40, assays=("scrna",))
