"""Cell-cell signalling: ligand-receptor pairs between and within cell types, and how they differ between groups of animals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_prep_plots as PP
from labseq import scprep_ui as PU
from labseq import scui as SU
from labseq import ui
from labseq.analysis import sc_prepare as P
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

WHICH = {"all": "All signals", "between": "Between cell types only", "within": "Within one cell type (autocrine)"}
AUTOCRINE = ("Single-cell RNA can't tell a cell signalling to itself from one signalling to its neighbours of the same type: 'within one cell "
             "type' covers both.")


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
        with st.container(border=True):
            c = st.columns([2, 2, 1, 1])
            cols = PU.group_choices(sd, 40)
            col = c[0].selectbox("Cell types from", cols, index=0, key="scsg_col",
                                 format_func=SU.name_of)
            which = c[1].selectbox("Signals", list(WHICH), format_func=WHICH.get, key="scsg_which", help=AUTOCRINE)
            pct = c[2].number_input("Min. % of cells", 1, 50, 10, key="scsg_pct", help="Ligand and receptor must each be seen in at least this share "
                                    "of the sending and the receiving cells.")
            perms = c[3].number_input("Shuffles", 0, 2000, 500, 100, key="scsg_perm", help="How often the cell labels are shuffled to see whether a "
                                      "pair is specific to these cell types (0 = no test, faster).")
            st.caption(AUTOCRINE)
            if st.button("Find signals", type="primary", icon=":material/cell_tower:", key="scsg_go"):
                out = PU.run("Finding ligand-receptor signals", P.signalling, sd, col, mask, float(pct), int(perms), which, estimate=5 + perms * sd.n_cells / 1.5e6)
                if out is not None:
                    keep["last"] = out
                    keep.pop("compare", None)
        sig: P.Signals | None = keep.get("last")
        if sig is None:
            return
        t = sig.table
        tested = sig.settings["perms"] > 0
        spec = t[t["padj"] < 0.05] if tested else t
        st.caption(f"{len(t):,} candidate signals between {len(sig.groups)} groups of '{SU.name_of(sig.column)}' ({WHICH[sig.settings['which']].lower()}, "
                   f"both genes in ≥ {sig.settings['min_pct']:g}% of cells); " + (f"{len(spec):,} specific (adjusted p < 0.05 after {sig.settings['perms']} shuffles)." if tested
                                                                                  else "not tested for specificity.")
                   + (f" {sig.missing_pairs:,} pairs of the resource have a gene that is not in this file." if sig.missing_pairs else ""))
        tabs = st.tabs(["Network", "Pairs", "Compare groups", "Table"])
        colors = SU.colors(ws, sd, sig.column, sig.groups)
        with tabs[0]:
            n, _w = P.summary(sig)
            c = st.columns([1, 3])
            top = int(n.to_numpy().max()) if n.size else 0
            ranked = np.sort(n.to_numpy().ravel())[::-1]
            start = int(ranked[min(19, len(ranked) - 1)]) if len(ranked) else 2  # about the 20 strongest links, so the network stays readable
            lo = c[0].slider("Draw links with at least this many pairs", 1, max(2, top), min(max(2, start, top // 10), max(2, top)), key="scsg_min",
                             help="Start: about the 20 links with the most pairs. Lower it to see more.")
            SU.figure(ws, "sg_net", PP.network(n, colors, min_pairs=lo), lambda: PP.s_network(n, colors, min_pairs=lo), lambda: n, title="Who signals to whom",
                      how=f"Each arrow goes from the sending to the receiving cell type; its colour is the sender's. Line width = number of "
                          f"{'specific ' if tested else ''}pairs (thinnest {lo}, thickest {top}). A loop is signalling within one cell type. "
                          f"Only links with {lo} or more pairs are drawn.")
        with tabs[1]:
            self.pairs(ws, sig, spec, colors)
        with tabs[2]:
            self.compare(ws, sd, sig, mask, keep)
        with tabs[3]:
            st.dataframe(t.head(5000), width="stretch", hide_index=True, column_config={"pvalue": SU.p_col("p-value"), "padj": SU.p_col("adjusted p"),
                         "strength": st.column_config.NumberColumn(format="%.2f"), "ligand_pct": st.column_config.NumberColumn("ligand %", format="%.0f"),
                         "receptor_pct": st.column_config.NumberColumn("receptor %", format="%.0f")})
            ui.table_download(t, "ligand receptor signals", "scsg_dl", index=False)

    def pairs(self, ws, sig: P.Signals, spec: pd.DataFrame, colors) -> None:
        plot, box, _ = ui.plot_with_settings("scsg_p")
        with box:
            snd = st.multiselect("Senders", sig.groups, key="scsg_snd", placeholder="All")
            rcv = st.multiselect("Receivers", sig.groups, key="scsg_rcv", placeholder="All")
            n_pairs = st.slider("Pairs shown", 5, 40, 15, key="scsg_np")
            n_links = st.slider("Sender → receiver columns", 3, 30, 10, key="scsg_nl")
            order = st.radio("Pick the pairs by", ["Strength", "Specificity, then strength"], key="scsg_order")
        d = spec[(spec["sender"].isin(snd or sig.groups)) & (spec["receiver"].isin(rcv or sig.groups))]
        if d.empty:
            with plot:
                st.caption("No signals for this choice.")
            return
        d = d.sort_values(["padj", "strength"], ascending=[True, False]) if order != "Strength" else d.sort_values("strength", ascending=False)
        d = d.assign(pair=d["ligand"] + " → " + d["receptor"], link=d["sender"] + " → " + d["receiver"])
        pairs_ = list(dict.fromkeys(d["pair"]))[:n_pairs]
        links = list(d[d["pair"].isin(pairs_)].groupby("link")["strength"].sum().sort_values(ascending=False).index[:n_links])
        full = sig.table.assign(pair=sig.table["ligand"] + " → " + sig.table["receptor"], link=sig.table["sender"] + " → " + sig.table["receiver"])
        lim = (float(sig.table["strength"].quantile(0.05)), float(sig.table["strength"].quantile(0.995)))
        with plot:
            SU.figure(ws, "sg_pairs", PP.bubbles(full, pairs_, links, lim=lim), lambda: PP.s_bubbles(full, pairs_, links, lim=lim),
                      lambda: full[full["pair"].isin(pairs_) & full["link"].isin(links)], title="Ligand → receptor pairs",
                      how="Each row is a ligand → receptor pair, each column a sender → receiver. Colour = strength (the mean of the ligand in the "
                          "senders and the receptor in the receivers, log-normalised; darker = stronger). Dot size = % of cells that have the rarer of "
                          "the two genes. A black ring = specific to these cell types (adjusted p < 0.05 in the shuffles). No dot = below the % limit.")

    def compare(self, ws, sd, sig: P.Signals, mask, keep) -> None:
        if not SU.has_samples(sd):
            ui.note("Comparing groups needs to know which animal each cell comes from. Set the replicates on the Open data page.")
            return
        st.caption("Each signal's strength is worked out in every animal separately, and the two groups are compared across animals "
                   "(moderated t-test), so that one animal with many cells can't decide the result.")
        cols = [c for c in SU.groupings(sd, 20, 2) if c not in (sd.roles.get("sample"), sig.column)]
        c = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
        gc = c[0].selectbox("Compare the groups of", cols, index=cols.index("condition") if "condition" in cols else 0, key="scsg_cc", format_func=SU.name_of)
        lv = sd.levels(gc)
        a = c[1].selectbox("Group A", lv, index=min(1, len(lv) - 1), key=f"scsg_a_{ui.slug(gc)}")
        b = c[2].selectbox("Group B", [x for x in lv if x != a], key=f"scsg_b_{ui.slug(gc)}")
        if c[3].button("Compare", type="primary", key="scsg_cgo"):
            out = PU.run(f"Comparing {a} and {b} animal by animal", P.compare_signalling, sd, sig, gc, a, b, mask, estimate=10)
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
                st.caption("No signal differs at adjusted p < 0.05." if only else "No signal could be compared (too few animals or cells).")
            else:
                SU.figure(ws, "sg_cmp", PP.change_bars(d, a, b), lambda: PP.s_change_bars(d, a, b), lambda: out, title=f"Signals that differ: {a} vs {b}",
                          how=f"Each bar is one pair between two cell types, the {n} smallest p-values. Bar length = strength in {a} minus {b} (averaged over "
                              f"animals, same strength scale as the Pairs plot): right = stronger in {a}, left = stronger in {b}. Dark = adjusted p < 0.05, "
                              "light = not significant.")
            animals = pd.Series(out.attrs.get("animals", {}))
            st.caption(f"Animals: {a}: {int((animals == a).sum())}, {b}: {int((animals == b).sum())}. A pair needs at least 10 cells of the sender and of the "
                       "receiver in an animal to count there.")
            shown = out.head(3000).copy()
            shown.attrs = {}
            st.dataframe(shown, width="stretch", hide_index=True, column_config={"pvalue": SU.p_col("p-value"), "padj": SU.p_col("adjusted p")})
            ui.table_download(out, f"signals {a} vs {b}", "scsg_cdl", index=False)
        if np.isfinite(out["pvalue"]).sum() == 0:
            st.caption(":material/info: At least 2 animals per group are needed for the test.")


MODULE = ScSignalling(id="sc_signalling", name="Cell–cell signalling", category="Paths & signals", description="Ligand-receptor signals between and "
                      "within cell types (autocrine included), their specificity, and how they differ between groups of animals.",
                      icon=":material/cell_tower:", requires=("sc",), order=76, assays=("scrna",))
