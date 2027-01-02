"""Cell-cell signalling: ligand-receptor pairs between and within cell types, per sample or group, by pathway and by gene."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import sc_prep_plots as PP
from labseq import sc_signal_plots as Q
from labseq import scprep_ui as PU
from labseq import scui as SU
from labseq import ui
from labseq.analysis import sc_prepare as P
from labseq.analysis import sc_signals as G
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

WHICH = {"all": "All signals", "between": "Between cell types only", "within": "Within one cell type (autocrine)"}
AUTOCRINE = ("Single-cell RNA can't tell a cell signalling to itself from one signalling to its neighbours of the same type: 'within one cell "
             "type' covers both.")
TOGETHER = "All chosen cells together"
VIEWS = ["Network", "Sender × receiver", "Pathways", "Find a gene", "Pairs", "Flow", "Compare", "Table"]
VALUES = {"pairs": "Number of pairs", "strength": "Total strength"}
DEPTH = ("The number of pairs also rises with the number of cells and the reads per cell. Compare the samples' patterns rather than their totals, and "
         "check cell numbers and reads per cell on the Quality control page.")
STRENGTH_IS = "Strength = the mean of the ligand in the senders and the receptor in the receivers (log, normalised)"


class ScSignalling(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell–cell signalling")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.caption("Which cell types could talk to each other: a sender makes a ligand, a receiver makes its receptor. RNA is not protein, so "
                   "these are candidates to check, not proof. " + P.LR_CITE)
        keep = PU.kept(sd).setdefault("signals", {})
        mask = SU.filter_bar(ws, sd, "The signals")
        self.settings(ws, sd, keep, mask)
        runs = self.runs(keep)
        if runs is None:
            return
        first = next(iter(runs.sets.values()))
        tested = first.settings["perms"] > 0
        col = first.column
        full = {k: G.with_pathway(s.table) for k, s in runs.sets.items()}
        spec = {k: t[t["padj"] < 0.05] if tested else t for k, t in full.items()}
        n_all, n_spec = sum(map(len, full.values())), sum(map(len, spec.values()))
        st.caption(f"{n_all:,} candidate signals between {len(runs.groups)} groups of '{SU.name_of(col)}'" + (f", found in each {SU.name_of(runs.by).lower()} on its own ({', '.join(runs.sets)})"
                   if runs.by else "") + f" ({WHICH[first.settings['which']].lower()}, both genes in ≥ {first.settings['min_pct']:g}% of cells); "
                   + (f"{n_spec:,} specific (adjusted p < 0.05 after {first.settings['perms']} shuffles)." if tested else "not tested for specificity.")
                   + (f" {first.missing_pairs:,} pairs of the resource have a gene that is not in this file." if first.missing_pairs else ""))
        for k, gone in runs.missing().items():
            st.caption(f":material/info: {k}: too few cells (under {first.settings['min_cells']}) of {', '.join(gone)}.")
        colors = SU.colors(ws, sd, col, runs.groups)
        view = st.segmented_control("Show", VIEWS, default=VIEWS[0], key="scsg_view") or VIEWS[0]
        if view == "Find a gene":
            self.gene(ws, sd, runs, full, mask)
        elif view == "Compare":
            self.compare(ws, sd, runs, full, spec, colors, mask, keep, tested)
        elif view == "Table":
            self.table(full, runs)
        else:
            {"Network": self.network, "Sender × receiver": self.matrix, "Pathways": self.pathways, "Pairs": self.pairs, "Flow": self.flow}[view](
                ws, sd, runs, full, spec, colors, mask, tested)

    # ----------------------------------------------------------------- calculating

    @staticmethod
    def runs(keep: dict) -> G.Runs | None:
        r = keep.get("runs")
        if r is None and keep.get("last") is not None:  # projects saved before 0.15.0
            r = keep["runs"] = G.Runs({G.ALL_CELLS: keep["last"]})
        return r

    def settings(self, ws, sd, keep: dict, mask) -> None:
        with st.container(border=True):
            c = st.columns([2, 2, 1, 1])
            cols = PU.group_choices(sd, 40)
            if not cols:
                ui.note("This file has no cell types or clusters yet. Make them on the Clusters & UMAP page first.")
                return
            col = c[0].selectbox("Cell types from", cols, index=0, key="scsg_col", format_func=SU.name_of)
            which = c[1].selectbox("Signals", list(WHICH), format_func=WHICH.get, key="scsg_which", help=AUTOCRINE)
            pct = c[2].number_input("Min. % of cells", 1, 50, 10, key="scsg_pct", help="Ligand and receptor must each be seen in at least this share "
                                    "of the sending and the receiving cells.")
            perms = c[3].number_input("Shuffles", 0, 2000, 500, 100, key="scsg_perm", help="How often the cell labels are shuffled to see whether a "
                                      "pair is specific to these cell types (0 = no test, faster).")
            by_cols = [x for x in dict.fromkeys(["condition", "sample", *SU.groupings(sd, 20, 2)]) if x != col and sd.column(x) is not None and len(self.present(sd, x, mask)) > 1
                       and x != (sd.roles.get("celltype") or "") and not (x == "sample" and sd.column("condition") is not None and (sd.column("sample") == sd.column("condition")).all())]
            by, levels = "", []
            c = st.columns([2, 4])
            options = [TOGETHER, *by_cols]
            by = c[0].selectbox("Find the signals in", options, index=1 if by_cols and by_cols[0] == "condition" else 0, key="scsg_by",
                                format_func=lambda x: x if x == TOGETHER else f"each {SU.name_of(x).lower()} on its own",
                                help="On its own: only cells of the same sample, stage or group are paired, and the results are shown side by side. Works with one sample per group.")
            if by != TOGETHER:
                lv = self.present(sd, by, mask)
                levels = c[1].multiselect(f"Which ({SU.name_of(by).lower()})", lv, lv[:4], key=f"scsg_lv_{ui.slug(by)}", help="Up to 6, shown side by side.", max_selections=6)
                levels = [x for x in lv if x in levels]
            elif by_cols:
                c[1].markdown("")
                c[1].warning(f"Cells of {self.listed(self.present(sd, by_cols[0], mask))} are mixed: a ligand made in one can be paired with a receptor made in another, although these "
                             "cells never met.", icon=":material/warning:")
            st.caption(AUTOCRINE)
            if 0 < perms < 100:
                st.caption(f":material/info: With only {perms} shuffles no p-value can be below {1 / (perms + 1):.2g}, so specific signals are easily missed. Use 100 or more.")
            if st.button("Find signals", type="primary", icon=":material/cell_tower:", key="scsg_go", disabled=by != TOGETHER and not levels):
                out = PU.run("Finding ligand-receptor signals", G.run, sd, col, "" if by == TOGETHER else by, levels or None, mask, float(pct), int(perms), which,
                             estimate=5 + perms * sd.n_cells / 1.5e6)
                if out is not None:
                    keep.clear()
                    keep["runs"] = out

    @staticmethod
    def present(sd, by: str, mask) -> list[str]:
        v = sd.column(by).to_numpy()[mask]
        have = set(pd.unique(v))
        return [x for x in sd.levels(by) if x in have]

    @staticmethod
    def listed(names: list[str]) -> str:
        return " and ".join(names) if len(names) < 3 else f"{', '.join(names[:3])}" + (f" and {len(names) - 3} more" if len(names) > 3 else "")

    # ----------------------------------------------------------------- shared choices

    @staticmethod
    def pick_pathways(box, t: dict[str, pd.DataFrame], k: str) -> list[str]:
        n = pd.concat([x["pathway"] for x in t.values()]).value_counts()
        names = [p for p in n.index if p != G.OTHER] + ([G.OTHER] if G.OTHER in n.index else [])
        return box.multiselect("Pathway", names, key=k, placeholder="All", format_func=lambda p: f"{p} ({n.get(p, 0):,})",
                               help="The family of the ligand (Wnt, BMP, FGF, Notch and others), sorted by the names of the ligand and the receptor. In brackets: signals found.")

    @staticmethod
    def only(t: dict[str, pd.DataFrame], paths: list[str]) -> dict[str, pd.DataFrame]:
        return {k: x[x["pathway"].isin(paths)] if paths else x for k, x in t.items()}

    @staticmethod
    def names(runs: G.Runs, t: dict) -> dict:
        """Panel names: none for a single run over all cells."""
        return {("" if k == G.ALL_CELLS else k): v for k, v in t.items()}

    @staticmethod
    def what(tested: bool, paths: list[str]) -> str:
        return ("specific " if tested else "") + (f"{', '.join(paths)} " if paths else "")

    @staticmethod
    def type_order(runs: G.Runs, related: bool = True) -> list[str]:
        return G.related_order(runs.sets, runs.groups) if related else runs.groups

    # ----------------------------------------------------------------- views

    def network(self, ws, sd, runs, full, spec, colors, mask, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_n")
        with box:
            paths = self.pick_pathways(st, spec, "scsg_npath")
            value = st.radio("Line width", list(VALUES), format_func=VALUES.get, key="scsg_nval", help="Total strength: the strengths of all pairs added up.")
            focus = st.selectbox("Cell type in focus", ["", *runs.groups], format_func=lambda x: x or "None", key="scsg_focus", help="Fades every line that does not touch it.")
            direction = "both"
            if focus:
                direction = {"Sends and receives": "both", "Only sends": "send", "Only receives": "receive"}[
                    st.radio(f"Lines of {focus}", ["Sends and receives", "Only sends", "Only receives"], key="scsg_dir")]
            loops = st.toggle("Show signals within one cell type (loops)", True, key="scsg_loops")
            dot = st.radio("Dot size", ["Number of cells", "Signals sent and received", "All the same"], key="scsg_dot")
            related = st.toggle("Related cell types side by side", True, key="scsg_rel", help="Types with similar ligands and receptors become neighbours on the circle.")
            sub = self.only(spec, paths)
            order = self.type_order(runs, related)
            mats = {k: G.matrices(x, order)[0 if value == "pairs" else 1] for k, x in sub.items()}
            vals = np.sort(np.concatenate([m.to_numpy(dtype=float).ravel() for m in mats.values()]))[::-1]
            vals = vals[vals > 0]
            if not len(vals):
                with plot:
                    st.caption("No signals for this choice.")
                return
            top = float(vals[0])
            start = float(vals[min((20 if not focus else 400) * len(mats), len(vals)) - 1])
            kk = f"scsg_min_{value}_{ui.slug('_'.join(paths))}_{bool(focus)}"
            if value == "pairs":
                lo = float(st.slider("Draw links with at least this many pairs", 1, max(2, int(top)), min(max(1, int(start)), max(2, int(top))), key=kk,
                                     help="Start: about the 20 strongest links of each network. Lower it to see more.")) if top > 1 else 1.0
            else:
                lo = float(st.slider("Draw links with at least this strength", 0.0, max(round(top, 1), 0.1), round(start * 0.999, 1) if start < top else 0.0, key=kk,
                                     help="Start: about the 20 strongest links of each network. Lower it to see more."))
            at = self.move(order)
        if dot == "Number of cells" and all(getattr(s, "cells", None) for s in runs.sets.values()):
            dots, dot_name = {k: pd.Series(s.cells) for k, s in runs.sets.items()}, "cells"
        elif dot == "Signals sent and received":
            dots, dot_name = {k: m.sum(axis=1) + m.sum(axis=0) for k, m in mats.items()}, "pairs" if value == "pairs" else "strength"
        else:
            dots, dot_name = None, ""
        kw = dict(lowest=lo, unit=value, dots=self.names(runs, dots) if dots else None, dot_name=dot_name, focus=focus, direction=direction, loops=loops, at=at,
                  missing=self.names(runs, runs.missing()))
        panels = self.names(runs, mats)
        with plot:
            SU.figure(ws, "sg_net", Q.network(panels, colors, **kw), lambda: Q.s_network(panels, colors, **kw), lambda: self.long(mats), title="Who signals to whom",
                      how=f"Each arrow goes from the sending to the receiving cell type, in the sender's colour. Line width = {VALUES[value].lower()} of {self.what(tested, paths)}signals. "
                          + (f"Dot size = {dot.lower()}. " if dots else "") + ("A loop is signalling within one cell type. " if loops else "Signals within one cell type are hidden. ")
                          + (f"Lines that don't touch {focus} are grey. " if focus else "") + f"Links below {lo:g} are not drawn."
                          + (" All networks share one scale. " + DEPTH if len(mats) > 1 else ""))

    def move(self, order: list[str]) -> dict[str, tuple[float, float]]:
        """Cell types moved by hand; kept for the download."""
        at = st.session_state.setdefault("_scsg_at", {})
        with st.expander("Move a cell type", icon=":material/open_with:"):
            g = st.selectbox("Cell type", order, key="scsg_mv")
            now = at.get(g) or Q.circle(order)[g]
            x = st.slider("Left – right", -1.4, 1.4, float(round(now[0], 2)), 0.05, key=f"scsg_mx_{ui.slug(g)}")
            y = st.slider("Down – up", -1.3, 1.3, float(round(now[1], 2)), 0.05, key=f"scsg_my_{ui.slug(g)}")
            if abs(x - now[0]) > 0.011 or abs(y - now[1]) > 0.011:
                at[g] = (x, y)
            if at and st.button("All back to the circle", key="scsg_mreset"):
                at.clear()
                for k in [k for k in st.session_state if str(k).startswith(("scsg_mx_", "scsg_my_"))]:
                    del st.session_state[k]
                st.rerun()
        return {g: v for g, v in at.items() if g in order}

    @staticmethod
    def long(mats: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = []
        for k, m in mats.items():
            d = m.rename_axis(index="sender", columns="receiver").stack().rename("value").reset_index()
            out.append(d.assign(run=k))
        return pd.concat(out, ignore_index=True)

    def matrix(self, ws, sd, runs, full, spec, colors, mask, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_h")
        with box:
            paths = self.pick_pathways(st, spec, "scsg_hpath")
            value = st.radio("Colour", list(VALUES), format_func=VALUES.get, key="scsg_hval", help="Total strength: the strengths of all pairs added up.")
            related = st.toggle("Related cell types side by side", True, key="scsg_hrel")
        order = self.type_order(runs, related)
        mats = self.names(runs, {k: G.matrices(x, order)[0 if value == "pairs" else 1] for k, x in self.only(spec, paths).items()})
        panels = self.blank(runs, mats)
        kw = dict(bar=VALUES[value], xlab="Receiver", ylab="Sender")
        with plot:
            SU.figure(ws, "sg_heat", Q.heatmaps(panels, **kw), lambda: Q.s_heatmaps(panels, **kw), lambda: self.long(mats), title="Sender × receiver",
                      how=f"Row = the cell type that makes the ligand, column = the one with the receptor. Number and colour = {VALUES[value].lower()} of {self.what(tested, paths)}signals; the "
                          "diagonal is signalling within one cell type. Empty = none." + (" All panels share one colour scale. " + DEPTH if len(panels) > 1 else ""))

    @staticmethod
    def blank(runs, mats: dict[str, pd.DataFrame]) -> list[tuple[str, pd.DataFrame]]:
        """Cell types with too few cells in a run: empty, not zero."""
        gone = runs.missing()
        out = []
        for k, m in mats.items():
            m = m.astype(float).copy()
            for g in gone.get(k, []):
                m.loc[g, :] = np.nan
                m.loc[:, g] = np.nan
            out.append((k, m))
        return out

    def pathways(self, ws, sd, runs, full, spec, colors, mask, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_w")
        with box:
            paths = self.pick_pathways(st, spec, "scsg_wpath")
            value = st.radio("Show", list(VALUES), format_func=VALUES.get, key="scsg_wval")
            most = st.slider("Pathways shown", 5, 44, 20, key="scsg_wn")
            other = st.toggle("Show 'Other' (pairs in no family)", False, key="scsg_woth")
        sub = self.only(spec, paths)
        order = self.type_order(runs)
        got = {k: G.by_pathway(x, order, value) for k, x in sub.items()}
        total = pd.concat([a.sum(axis=1) for a, _ in got.values()], axis=1).fillna(0).sum(axis=1).sort_values(ascending=False)
        rows = [p for p in total.index if p != G.OTHER][:most] + ([G.OTHER] if other and G.OTHER in total.index else [])
        with plot:
            if not rows:
                st.caption("No signals for this choice.")
                return
            panels = []
            for k, (a, b) in got.items():
                name = "" if k == G.ALL_CELLS else f"{k}: "
                panels += [(name + ("sends" if name else "Sends"), a.reindex(rows).fillna(0.0)), (name + ("receives" if name else "Receives"), b.reindex(rows).fillna(0.0))]
            top = pd.concat([m.max(axis=1) for _, m in panels], axis=1).max(axis=1).replace(0, 1)
            color = [100 * m.div(top, axis=0) for _, m in panels]
            kw = dict(color=color, top=100.0, bar="% of the pathway's highest value")
            SU.figure(ws, "sg_path", Q.heatmaps(panels, **kw), lambda: Q.s_heatmaps(panels, **kw), lambda: pd.concat({k: m for k, m in panels}, axis=1).rename_axis("pathway").reset_index()
                      .pipe(lambda d: d.set_axis([" ".join(x for x in c if x) if isinstance(c, tuple) else c for c in d.columns], axis=1)), title="Pathways sent and received",
                      how=f"Left: what each cell type sends (it makes the ligand); right: what it receives (it has the receptor). Number = {VALUES[value].lower()} of {self.what(tested, [])}signals over "
                          "all partner types; colour = the number as a share of the highest in the same row, over all panels, so that small pathways are as visible as large ones. A receptor "
                          "on the cell does not show that the signal arrives: inhibitors have rows of their own.")
            st.caption("The families are sorted by gene name for this app. Pairs with an unusual partner (for example a Wnt ligand with a receptor that is no Wnt receptor) are in 'Other'.")

    def run_choice(self, runs, k: str) -> list[str]:
        names = list(runs.sets)
        if len(names) == 1:
            return names
        x = st.selectbox(SU.name_of(runs.by), ["Side by side", *names], key=k)
        return names if x == "Side by side" else [x]

    @staticmethod
    def joined(t: dict[str, pd.DataFrame], use: list[str]) -> pd.DataFrame:
        """Runs in one table; with several runs their name goes behind the receiver, so that each becomes a column of its own."""
        d = pd.concat([t[k].assign(run=k) for k in use], ignore_index=True)
        d["who"] = d["sender"] + " → " + d["receiver"]
        if len(use) > 1:
            d["receiver_shown"] = d["receiver"] + " (" + d["run"] + ")"
        else:
            d["receiver_shown"] = d["receiver"]
        d["pair"] = d["ligand"] + " → " + d["receptor"]
        return d

    @staticmethod
    def columns(d: pd.DataFrame, rows: list[str], n: int) -> tuple[list[str], list[str]]:
        """The sender → receiver columns to show: the best one of every pair first, so that no row stays empty, then the strongest overall."""
        best = d.sort_values("strength", ascending=False).drop_duplicates("pair").set_index("pair")["who"]
        total = d.groupby("who")["strength"].sum().sort_values(ascending=False)
        need = list(dict.fromkeys(best.reindex(rows).dropna()))[:n]
        pick = set([*need, *[w for w in total.index if w not in need]][:n])
        seen = set(d.loc[d["who"].isin(pick), "pair"])
        return [w for w in total.index if w in pick], [r for r in rows if r in seen]

    def bubbles(self, ws, k: str, d: pd.DataFrame, use: list[str], rows: list[str], who: list[str], lim, title: str, how: str):
        shown = d.assign(receiver=d["receiver_shown"])
        links = [f"{w} ({r})" if len(use) > 1 else w for w in who for r in use]
        have = set(shown["sender"] + " → " + shown["receiver"])
        links = [x for x in links if x in have or len(use) > 1]
        f = shown[["sender", "receiver", "ligand", "receptor", "strength", "ligand_pct", "receptor_pct", "padj"]]
        return SU.figure(ws, k, PP.bubbles(f, rows, links, lim=lim), lambda: PP.s_bubbles(f, rows, links, lim=lim), lambda: f[(f["ligand"] + " → " + f["receptor"]).isin(rows)
                         & (f["sender"] + " → " + f["receiver"]).isin(links)], title=title, how=how, select=True)

    def pairs(self, ws, sd, runs, full, spec, colors, mask, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_p")
        with box:
            use = self.run_choice(runs, "scsg_prun")
            paths = self.pick_pathways(st, spec, "scsg_ppath")
            snd = st.multiselect("Senders", runs.groups, key="scsg_snd", placeholder="All")
            rcv = st.multiselect("Receivers", runs.groups, key="scsg_rcv", placeholder="All")
            n_pairs = st.slider("Pairs shown", 5, 40, 15, key="scsg_np")
            n_links = st.slider("Sender → receiver columns", 3, 30, 10, key="scsg_nl")
            order = st.radio("Pick the pairs by", ["Strength", "Specificity, then strength"], key="scsg_order")
        d = self.joined(self.only(spec, paths), use)
        d = d[d["sender"].isin(snd or runs.groups) & d["receiver"].isin(rcv or runs.groups)]
        if d.empty:
            with plot:
                st.caption("No signals for this choice.")
            return
        d = d.sort_values(["padj", "strength"], ascending=[True, False]) if order != "Strength" else d.sort_values("strength", ascending=False)
        rows = list(dict.fromkeys(d["pair"]))[:n_pairs]
        who, rows = self.columns(d[d["pair"].isin(rows)], rows, n_links)
        every = self.joined(full, use)
        lim = (0.0, float(every.loc[every["pair"].isin(rows) & every["who"].isin(who), "strength"].max()))
        with plot:
            ev = self.bubbles(ws, "sg_pairs", every, use, rows, who, lim, "Ligand → receptor pairs",
                              f"Each row is a ligand → receptor pair, each column a sender → receiver. Colour = strength, darker = stronger. {STRENGTH_IS}. Dot size = % of cells that have "
                              "the rarer of the two genes. A black ring = specific to these cell types (adjusted p < 0.05 in the shuffles). No dot = below the % limit. Click a dot to see "
                              "both genes on the map.")
            self.on_map(ws, sd, runs, rows, mask, ev, "p")

    def gene(self, ws, sd, runs, full, mask) -> None:
        c = st.columns([3, 2, 2])
        text = SU.typed_gene(c[0], "Genes (ligands or receptors)", "scsg_gene", st.session_state.get("_scsg_gene", ""), sd.gene_names, many=True, placeholder="e.g. Fgf4, Bmp4",
                             help="One or several names, separated by commas or spaces.")
        st.session_state["_scsg_gene"] = text
        genes = [g for g in text.replace(",", " ").replace(";", " ").split() if g]
        if not genes:
            st.caption("Type a gene to see which cell types make it, which could receive it, and through which partner.")
            return
        with c[1]:
            use = self.run_choice(runs, "scsg_grun")
        every = self.joined(full, use)
        have = {str(x).upper(): str(x) for x in sd.gene_names}
        for g in genes:
            self.gene_text(sd, runs, full, use, have.get(g.upper(), ""), g)
        d = every[G.has_gene(every, genes)]
        if d.empty:
            return
        n = c[2].slider("Pairs shown", 5, 60, 20, key="scsg_gn")
        cols = 30 // min(len(use), 3)
        rows = list(d.groupby("pair")["strength"].max().sort_values(ascending=False).index[:n])
        who, rows = self.columns(d[d["pair"].isin(rows)], rows, cols)
        total = d["who"].nunique()
        lim = (0.0, float(d.loc[d["pair"].isin(rows) & d["who"].isin(who), "strength"].max()))
        ev = self.bubbles(ws, "sg_gene", d, use, rows, who, lim, f"Signals with {', '.join(genes)}",
                          f"Each row is a ligand → receptor pair, each column a sender → receiver. Colour = strength, darker = stronger. {STRENGTH_IS}. Dot size = % of cells that have the rarer "
                          "of the two genes. A black ring = specific to these cell types (adjusted p < 0.05); pairs without a ring are shown too, since you asked for this gene. No dot = below the "
                          "% limit. Click a dot to see both genes on the map."
                          + (f" {len(rows)} of {d['pair'].nunique()} pairs are shown." if d["pair"].nunique() > len(rows) else "") + (f" The strongest {cols} of {total} sender → receiver columns are shown." if total > cols else ""))
        self.on_map(ws, sd, runs, rows, mask, ev, "g")
        with st.expander("Table"):
            out = d[["run", "pathway", "sender", "receiver", "ligand", "receptor", "strength", "ligand_pct", "receptor_pct", "padj"]].sort_values("strength", ascending=False)
            out = out if len(use) > 1 else out.drop(columns="run")
            self.show(out)
            ui.table_download(out, f"signals with {' '.join(genes)}", "scsg_gdl", index=False)

    def gene_text(self, sd, runs, full, use, name: str, asked: str) -> None:
        """One line on who makes the gene and who could receive it, also when nothing was found."""
        lig, rec = G.in_resource(sd.organism, asked)
        if not name:
            near = SU.close_names(sd, asked)
            ui.note(f"'{asked}' is not in this file." + (f" Did you mean {', '.join(near)}?" if near else ""))
            return
        if not (lig or rec):
            ui.note(f"{name} is not a ligand or receptor in the list of known pairs (LIANA consensus), so no signal can be looked up. Its expression is on the Genes page.")
            return
        for k in use:
            s, t = runs.sets[k], full[k]
            pre = f"**{name}**" + (f", {k}" if k != G.ALL_CELLS else "")
            said = []
            for side, known, here, there in (("ligand", lig, "sender", "receiver"), ("receptor", rec, "receiver", "sender")):
                if not known:
                    continue
                d = t[G.has_gene(t, [name], side)]
                pct = s.pct.loc[name] if getattr(s, "pct", None) is not None and name in s.pct.index else pd.Series(dtype=float)
                if isinstance(pct, pd.DataFrame):
                    pct = pct.iloc[0]
                if d.empty:
                    best = f" (most in {pct.idxmax()}: {pct.max():.1f} % of cells)" if len(pct) and pct.max() > 0 else " (no cell has it)" if len(pct) else ""
                    if len(pct) and pct.max() >= s.settings["min_pct"]:
                        said.append(f"as a {side}: it is there{best}, but no partner reaches the limit of {s.settings['min_pct']:g} % of cells")
                    else:
                        said.append(f"as a {side}: seen in fewer than {s.settings['min_pct']:g} % of the cells of every type{best}, so no signal is counted")
                    continue
                mine = [g for g in pct.sort_values(ascending=False).index if g in set(d[here])] if len(pct) else list(d[here].unique())
                theirs = list(d.groupby(there)["strength"].max().sort_values(ascending=False).index)
                partner = "receptor" if side == "ligand" else "ligand"
                main = list(d.groupby(partner)["strength"].max().sort_values(ascending=False).index)
                made = ", ".join(f"{g}" + (f" ({pct[g]:.0f} % of cells)" if len(pct) else "") for g in mine[:3]) + (f" and {len(mine) - 3} more" if len(mine) > 3 else "")
                said.append((f"sent by {made}; could be received by " if side == "ligand" else f"received by {made}; could be sent by ") + ", ".join(theirs[:4])
                            + (f" and {len(theirs) - 4} more" if len(theirs) > 4 else "") + f" ({'through' if side == 'ligand' else 'as'} {', '.join(main[:3])}{' and others' if len(main) > 3 else ''})")
            st.markdown(f"{pre}: " + "; ".join(said) + ".")

    def on_map(self, ws, sd, runs, rows: list[str], mask, ev, k: str) -> None:
        """Ligand and receptor of one pair side by side on the map."""
        if not SU.maps(sd):
            return
        pts = (((ev or {}).get("selection") or {}).get("points") or []) if ev is not None else []
        clicked = next((str(p.get("y")) for p in pts if str(p.get("y")) in rows), None)
        sk, seen = f"scsg_mp_{k}", f"_scsg_click_{k}"
        if clicked and st.session_state.get(seen) != clicked:
            st.session_state[sk] = clicked
        st.session_state[seen] = clicked
        if st.session_state.get(sk) not in rows:
            st.session_state.pop(sk, None)
        st.subheader("The pair on the map")
        c = st.columns([2, 2, 2])
        pair = c[0].selectbox("Pair (or click a dot above)", rows, key=sk)
        emb = c[1].selectbox("Map", SU.maps(sd), key=f"scsg_me_{k}", format_func=SU.map_name)
        names = list(runs.sets)
        run = c[2].selectbox(SU.name_of(runs.by), ["Side by side", *names], key=f"scsg_mr_{k}") if len(names) > 1 else names[0]
        ligand, receptor = pair.split(" → ")
        up = {str(x).upper(): i for i, x in reversed(list(enumerate(sd.gene_names)))}
        genes = [(g, "ligand") for g in ligand.split("_")] + [(g, "receptor") for g in receptor.split("_")]
        genes = [(g, w, up[g.upper()]) for g, w in genes if g.upper() in up][:6]
        xy = np.asarray(sd.embeddings[emb])[:, :2]
        ok = mask & np.isfinite(xy).all(axis=1)
        by = sd.column(runs.by).to_numpy() if runs.by else None
        parts = [(x, ok & (by == x)) for x in (names if run == "Side by side" else [run])] if by is not None else [("", ok)]
        X = P.shown_matrix(sd, np.array([i for *_, i in genes])).tocsc()
        XY, V, L, order = [], [], [], []
        for j, (g, w, _i) in enumerate(genes):
            v = X[:, j].toarray().ravel()
            pos = v[ok][v[ok] > 0]
            v = np.clip(v / (np.percentile(pos, 99) if len(pos) else 1.0), 0, 1)
            for x, m in parts:
                name = f"{g}, {x}" if x else f"{g} ({w})"
                order.append(name)
                XY.append(xy[m])
                V.append(v[m])
                L.append(np.full(int(m.sum()), name, dtype=object))
        XY, V, L = np.concatenate(XY), np.concatenate(V), np.concatenate(L)
        nm = SU.map_name(emb)
        kw = dict(panel=L, panel_order=order, bar="Expression (1 = highest)", limits=(0.0, 1.0), on_top=True, axes=(f"{nm} 1", f"{nm} 2"))
        SU.figure(ws, f"sg_map_{k}", SP.umap_values(XY, V, **kw), lambda: SP.s_umap_values(XY, V, **kw), lambda: pd.DataFrame({"gene": L, kw["axes"][0]: XY[:, 0], kw["axes"][1]: XY[:, 1],
                  "expression": V}), title=f"{pair} on the map",
                  how=f"{ligand.replace('_', ' + ')} is the ligand, {receptor.replace('_', ' + ')} the receptor. Each dot is one cell. Darker = more RNA of the gene, scaled for each gene so that 1 is its highest (99th percentile of the cells that have it); cells with more are drawn on "
                      "top. Cells that make the ligand can signal to cells that have the receptor. Neighbours on this map have similar RNA; it does not show where the cells lay in the tissue."
                      + (" A receptor or ligand made of several parts has one panel per part; all are needed." if len(genes) > 2 else ""))

    def flow(self, ws, sd, runs, full, spec, colors, mask, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_f")
        with box:
            names = list(runs.sets)
            run = st.selectbox(SU.name_of(runs.by), names, key="scsg_frun") if len(names) > 1 else names[0]
            have = [p for p in ("Wnt", "BMP / GDF", "FGF", "Notch") if (spec[run]["pathway"] == p).any()]
            if "scsg_fpath" not in st.session_state and have:
                st.session_state["scsg_fpath"] = have[:1]
            paths = self.pick_pathways(st, spec, "scsg_fpath")
            snd = st.multiselect("Senders", runs.groups, key="scsg_fsnd", placeholder="All")
            rcv = st.multiselect("Receivers", runs.groups, key="scsg_frcv", placeholder="All")
            n = st.slider("Signals shown (strongest first)", 5, 80, 25, key="scsg_fn")
        d = self.only(spec, paths)[run]
        d = d[d["sender"].isin(snd or runs.groups) & d["receiver"].isin(rcv or runs.groups)].sort_values("strength", ascending=False)
        with plot:
            if d.empty:
                st.caption("No signals for this choice.")
                return
            s = d.head(n)
            SU.figure(ws, "sg_flow", Q.flow(s, colors), lambda: Q.s_flow(s, colors), lambda: s, title="From sender to receiver" + (f", {run}" if run != G.ALL_CELLS else "")
                      + (f": {', '.join(paths)}" if paths else ""),
                      how=f"Each band is one signal, read from left to right: the sending cell type, its ligand, the receptor, the receiving cell type. Height of a band = strength, colour = the sender. "
                          f"{STRENGTH_IS}. The {len(s)} strongest of {len(d):,} {self.what(tested, [])}signals are drawn.")

    def table(self, full, runs) -> None:
        d = pd.concat([t.assign(run=k) for k, t in full.items()], ignore_index=True)
        first = ["run"] if len(full) > 1 else []
        d = d[[*first, "pathway", "sender", "receiver", "ligand", "receptor", "strength", "ligand_pct", "receptor_pct", "pvalue", "padj", "kind"]]
        c = st.columns([2, 2, 2])
        paths = self.pick_pathways(c[0], full, "scsg_tpath")
        snd = c[1].multiselect("Senders", runs.groups, key="scsg_tsnd", placeholder="All")
        rcv = c[2].multiselect("Receivers", runs.groups, key="scsg_trcv", placeholder="All")
        d = d[d["pathway"].isin(paths or d["pathway"].unique()) & d["sender"].isin(snd or runs.groups) & d["receiver"].isin(rcv or runs.groups)]
        st.caption(f"{len(d):,} signals" + (", the first 5,000 are shown; the download has all." if len(d) > 5000 else "."))
        self.show(d.head(5000), runs.by)
        ui.table_download(d.rename(columns={"run": SU.name_of(runs.by)}) if first else d, "ligand receptor signals", "scsg_dl", index=False)

    @staticmethod
    def show(d: pd.DataFrame, by: str = "") -> None:
        st.dataframe(d, width="stretch", hide_index=True, column_config={"pvalue": SU.p_col("p-value"), "padj": SU.p_col("adjusted p"),
                     "strength": st.column_config.NumberColumn(format="%.2f"), "ligand_pct": st.column_config.NumberColumn("ligand %", format="%.0f"),
                     "receptor_pct": st.column_config.NumberColumn("receptor %", format="%.0f"), "run": SU.name_of(by) if by else "run"})

    # ----------------------------------------------------------------- comparing

    def compare(self, ws, sd, runs, full, spec, colors, mask, keep, tested) -> None:
        names = list(runs.sets)
        if len(names) < 2:
            ui.note("To compare samples or groups, choose 'each … on its own' under 'Find the signals in' at the top and press Find signals again.")
            return
        c = st.columns([2, 2, 3])
        a = c[0].selectbox("A", names, index=len(names) - 1, key="scsg_da")
        b = c[1].selectbox("B", [x for x in names if x != a], key="scsg_db")
        modes = ["Network", "Sender × receiver", "Single signals"] + (["Test on replicates"] if SU.has_samples(sd) and self.replicated(sd, runs.by, a, b, mask) else [])
        mode = c[2].segmented_control("Difference as", modes, default=modes[0], key="scsg_dmode") or modes[0]
        if len(modes) == 3:
            st.caption(f":material/info: {a} or {b} has fewer than 2 samples, so the differences can't be tested: treat them as leads. {DEPTH}")
        elif mode != "Test on replicates":
            st.caption(f":material/info: These differences are descriptive; 'Test on replicates' compares the animals. {DEPTH}")
        if mode == "Test on replicates":
            self.replicates(ws, sd, runs, full, a, b, mask, keep)
            return
        sa, sb = runs.sets[a], runs.sets[b]
        if not set(sa.groups) & set(sb.groups):
            ui.note(f"{a} and {b} have no cell type in common with enough cells, so there is nothing to compare.")
            return
        only = [f"{g} (only in {x})" for x, s, o in ((a, sa, sb), (b, sb, sa)) for g in s.groups if g not in o.groups]
        if only:
            st.caption(f":material/info: Left out because the other side has too few cells: {', '.join(only)}.")
        if mode == "Single signals":
            self.single(ws, runs, spec, a, b, tested)
            return
        plot, box, _ = ui.plot_with_settings("scsg_d")
        with box:
            paths = self.pick_pathways(st, spec, "scsg_dpath")
            value = st.radio("Show the difference in", list(VALUES), format_func=VALUES.get, key="scsg_dval")
            sub = self.only(spec, paths)
            d, both = G.difference(sa, sb, sub[a], sub[b], value)
            order = [g for g in self.type_order(runs) if g in both]
            d = d.reindex(index=order, columns=order)
            top = float(d.abs().to_numpy().max())
            unit = VALUES[value].lower()
            if mode == "Network" and top > 0:
                vals = np.sort(d.abs().to_numpy().ravel())[::-1]
                start = float(vals[min(24, len(vals) - 1)])
                kk = f"scsg_dmin_{value}_{ui.slug(a)}_{ui.slug(b)}_{ui.slug('_'.join(paths))}"
                lo = st.slider("Draw differences of at least", 1, max(2, int(top)), min(max(1, int(start)), max(2, int(top))), key=kk) if value == "pairs" else st.slider(
                    "Draw differences of at least", 0.0, max(0.1, round(top, 1)), float(round(start, 1)) if start < top else 0.0, key=kk)
                loops = st.toggle("Show signals within one cell type (loops)", True, key="scsg_dloops")
        with plot:
            if top == 0:
                st.caption("No difference for this choice.")
            elif mode == "Network":
                kw = dict(lowest=float(lo), unit=value, loops=loops, change=(a, b))
                SU.figure(ws, "sg_dnet", Q.network({"": d}, colors, **kw), lambda: Q.s_network({"": d}, colors, **kw), lambda: self.long({f"{a} minus {b}": d}),
                          title=f"Signals: {a} minus {b}", how=f"Red arrow = {unit} is higher in {a}, blue = higher in {b}; line width = how much. Arrows go from the sending to the receiving cell type. "
                          f"Differences below {lo:g} are not drawn.")
            else:
                kw = dict(bar=f"{VALUES[value]}: {a} minus {b}", xlab="Receiver", ylab="Sender", center=True)
                SU.figure(ws, "sg_dheat", Q.heatmaps([("", d)], **kw), lambda: Q.s_heatmaps([("", d)], **kw), lambda: self.long({f"{a} minus {b}": d}),
                          title=f"Sender × receiver: {a} minus {b}", how=f"Row = sender, column = receiver. Red and plus = {unit} is higher in {a}, blue and minus = higher in {b}. Empty = no difference.")

    @staticmethod
    def replicated(sd, by: str, a: str, b: str, mask) -> bool:
        s, g = sd.column("sample").to_numpy()[mask], sd.column(by).to_numpy()[mask]
        return all(len(set(s[g == x]) - {""}) >= 2 for x in (a, b))

    def single(self, ws, runs, spec, a, b, tested) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_s")
        with box:
            paths = self.pick_pathways(st, spec, "scsg_spath")
            both = [g for g in runs.groups if all(g in runs.sets[x].groups for x in (a, b))]
            snd = st.multiselect("Senders", both, key="scsg_ssnd", placeholder="All")
            rcv = st.multiselect("Receivers", both, key="scsg_srcv", placeholder="All")
            n = st.slider("Signals shown", 5, 50, 20, key="scsg_sn")
        sub = self.only(spec, paths)
        d = G.with_pathway(G.pair_difference(sub[a], sub[b], runs.sets[a], runs.sets[b]))
        d = d[d["sender"].isin(snd or both) & d["receiver"].isin(rcv or both)]
        with plot:
            if d.empty:
                st.caption("No signals for this choice.")
                return
            s = d.head(n)
            SU.figure(ws, "sg_single", PP.change_bars(s.assign(padj=np.nan), a, b, tested=False), lambda: PP.s_change_bars(s.assign(padj=np.nan), a, b, tested=False), lambda: d,
                      title=f"Single signals: {a} vs {b}", how=f"Each bar is one pair between two cell types, the {len(s)} largest differences. Bar length = strength in {a} minus {b}; right = stronger in {a}, "
                      f"left = stronger in {b}. {STRENGTH_IS}. Not tested.")
            out = d.rename(columns={"strength_a": f"strength {a}", "strength_b": f"strength {b}"}).assign(only_in=d["only_in"].map({"a": f"only {a}", "b": f"only {b}", "both": "both"}))
            out = out.rename(columns={"only_in": "counted in"})
            st.dataframe(out.head(3000), width="stretch", hide_index=True)
            ui.table_download(out, f"signals {a} minus {b}", "scsg_sdl", index=False)

    def replicates(self, ws, sd, runs, full, a, b, mask, keep) -> None:
        st.caption("Each signal's strength is worked out in every replicate separately, and the two groups are compared across replicates "
                   "(moderated t-test), so that one animal with many cells can't decide the result.")
        gc = runs.by
        if st.button("Compare", type="primary", key="scsg_cgo"):
            first = runs.sets[a]
            key = ["sender", "receiver", "ligand", "receptor"]
            groups = [g for g in first.groups if g in runs.sets[b].groups]
            t = pd.concat([full[a], full[b]]).drop_duplicates(key)
            t = t[t["sender"].isin(groups) & t["receiver"].isin(groups)].reset_index(drop=True)
            out = PU.run(f"Comparing {a} and {b} replicate by replicate", P.compare_signalling, sd, P.Signals(t, first.column, groups, first.settings), gc, a, b, mask, estimate=10)
            if out is not None:
                keep["compare"] = (gc, a, b, out)
        got = keep.get("compare")
        if got is None or got[:3] != (gc, a, b):
            return
        out = got[3]
        plot, box, _ = ui.plot_with_settings("scsg_c")
        with box:
            n = st.slider("Signals shown", 5, 50, 20, key="scsg_cn")
            only = st.toggle("Only adjusted p < 0.05", False, key="scsg_conly")
        d = out.dropna(subset=["pvalue"])
        if only:
            d = d[d["padj"] < 0.05]
        d = d.head(n)
        with plot:
            if d.empty:
                st.caption("No signal differs at adjusted p < 0.05." if only else "No signal could be compared (too few replicates or cells).")
            else:
                SU.figure(ws, "sg_cmp", PP.change_bars(d, a, b), lambda: PP.s_change_bars(d, a, b), lambda: out, title=f"Signals that differ: {a} vs {b}",
                          how=f"Each bar is one pair between two cell types, the {n} smallest p-values. Bar length = strength in {a} minus {b} (averaged over "
                              f"replicates, same strength scale as the Pairs plot): right = stronger in {a}, left = stronger in {b}. Dark = adjusted p < 0.05, "
                              "light = not significant.")
            animals = pd.Series(out.attrs.get("animals", {}))
            st.caption(f"Replicates: {a}: {int((animals == a).sum())}, {b}: {int((animals == b).sum())}. A pair needs at least 10 cells of the sender and of the "
                       "receiver in a replicate to count there.")
            shown = out.head(3000).copy()
            shown.attrs = {}
            st.dataframe(shown, width="stretch", hide_index=True, column_config={"pvalue": SU.p_col("p-value"), "padj": SU.p_col("adjusted p")})
            ui.table_download(out, f"signals {a} vs {b}", "scsg_cdl", index=False)


MODULE = ScSignalling(id="sc_signalling", name="Cell–cell signalling", category="Paths & signals", description="Ligand-receptor signals between and "
                      "within cell types: network, pathways, search by gene, each sample or group on its own, and how they differ.",
                      icon=":material/cell_tower:", requires=("sc",), order=76, assays=("scrna",))
