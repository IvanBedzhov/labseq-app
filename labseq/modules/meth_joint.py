"""5mC and 5hmC together: EM-seq (5mC + 5hmC) paired with E5hmC-seq (5hmC) of the same DNA.

5mC = total − 5hmC per pair. Regions get a state per group (unmethylated / 5mC / 5hmC / 5mC + 5hmC), the page
shows how states change between groups (e.g. 5mC → 5hmC, TET-like oxidation) and the joint change of both marks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import meth_plots as MP
from labseq import plots as P
from labseq import ui
from labseq.analysis import methtools as T
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_diff as MD
from labseq.modules import meth_import as MI

SECTION = "5mC and 5hmC"


class MethJoint(Module):
    def render(self, ws: Workspace) -> None:
        st.title("5mC and 5hmC together")
        md = MI.needs(ws)
        if md is None:
            return
        have = set(md.samples["mark"])
        if "5hmC" not in have or ("total" not in have and "5mC" not in have):
            ui.problem("This page combines EM-seq (or bisulfite: 5mC + 5hmC) with E5hmC-seq (or TAB-seq: 5hmC) of the "
                       "same DNA. This dataset has only " + ", ".join(sorted(ME.MARK_SHORT[m] for m in have)) +
                       " samples. Load both kinds, with the same **pair** name for the two libraries of one DNA, "
                       "on the Import page.", what="5mC and 5hmC samples are both needed")
            return
        if "5mC" not in have and not ME.pairs(md):
            ui.problem("The 5hmC and the total samples have no shared **pair** names, so 5mC can't be worked out "
                       "(5mC = total − 5hmC of the same DNA). Give each EM-seq and E5hmC-seq library of one DNA the "
                       "same pair name on the Import page.", what="No pairs")
            return
        groups = sorted(md.samples["group"].astype(str).unique())
        c = st.columns([3, 1, 1, 1])
        choices = {"cpg": "Single CpGs", **MD.region_choices(ws, md)}
        level = c[0].selectbox("Regions", list(choices), format_func=choices.get, index=1, key="mj_level")
        min_cov = c[1].number_input("Reads at least", 1, 100, 5, key="mj_cov")
        low = c[2].number_input("Methylated from (%)", 5, 80, 20, 5, key="mj_low",
                                help="Below this total methylation a region is 'unmethylated'; 5mC (total − 5hmC) "
                                     "must reach it to count as 5mC.")
        hmin = c[3].number_input("5hmC from (%)", 1, 80, 10, 1, key="mj_hmin")
        MD.bed_adder(md, "mj")
        try:
            reg = None if level == "cpg" else MD.get_regions(ws, md, level)
        except Exception as e:  # noqa: BLE001
            ui.problem(f"These regions can't be built: {e}")
            return
        ck = f"chrom_{ws.dataset_id()}_joint_{level}_{min_cov}_{0 if reg is None else len(reg)}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("5mC and 5hmC per region", MA.joint_levels, md, reg, "group", int(min_cov),
                                        1 if level == "cpg" else 3, estimate=6)
        lev = ws.cache[ck]
        states = {}
        for g in groups:
            if f"{g} total" in lev and f"{g} 5hmC" in lev:
                states[g] = MA.classify(lev[f"{g} total"], lev[f"{g} 5hmC"], float(low), float(hmin))
        if not states:
            ui.problem("No group has samples of both kinds (5mC + 5hmC, and 5hmC alone). Check the groups and marks in the sample sheet on the Import page.", what="Nothing to combine")
            return
        t1, t2, t3, t4, t5 = ui.tabs(["States", "State changes", "Δ5mC vs Δ5hmC", "5hmC by region type",
                                      "5hmC share"], key="mj_tabs")
        with t1, ui.guarded("States"):
            self._states(ws, states, lev, choices[level])
        with t2, ui.guarded("State changes"):
            self._transitions(ws, md, states, lev, reg, groups, choices[level])
        with t3, ui.guarded("Joint change"):
            self._joint(ws, md, reg, level, groups, int(min_cov), choices[level])
        with t4, ui.guarded("5hmC by region type"):
            self._hmc_regions(ws, md, int(min_cov))
        with t5, ui.guarded("5hmC share"):
            self._share(ws, md, reg, level, choices, groups, int(min_cov))

    def _states(self, ws, states, lev, what) -> None:
        counts = pd.DataFrame({g: s[s != ""].value_counts() for g, s in states.items()}).T.fillna(0).astype(int)
        counts = counts.reindex(columns=[c for c in MA.STATES if c in counts.columns])
        ui.figure(ws, "mj_bars", MP.state_bars(counts, f"States of {what.lower()}"),
                  lambda: MP.s_state_bars(counts, f"States of {what.lower()}"), section=SECTION,
                  title=f"5mC / 5hmC states of {what.lower()}",
                  caption="Unmethylated: little of either; 5mC: methylated, little 5hmC; 5hmC: mostly hydroxy-"
                          "methylated; 5mC + 5hmC: both. 5mC = total (EM-seq) − 5hmC (E5hmC-seq) of the same DNA.")
        st.dataframe(counts, width="stretch")
        st.caption(f"{int(counts.sum(axis=1).max()):,} regions with enough reads in both marks.")

    def _transitions(self, ws, md, states, lev, reg, groups, what) -> None:
        if len(states) < 2:
            st.caption("One group only: no changes to show.")
            return
        c = st.columns(2)
        a = c[0].selectbox("From (reference)", list(states), key="mj_tr_a")
        b = c[1].selectbox("To (test)", [g for g in states if g != a], key="mj_tr_b")
        t = MA.transitions(states[a], states[b])
        ui.figure(ws, "mj_trans", MP.transition_map(t, a, b), lambda: MP.s_transition_map(t, a, b), section=SECTION,
                  title=f"5mC / 5hmC state changes {a} → {b}",
                  caption="Off-diagonal cells changed state: e.g. 5mC → 5hmC (oxidised, TET-like), 5hmC → "
                          "unmethylated (demethylated), 5hmC → 5mC (oxidation lost, as in TET loss).")
        opts = [(f, to) for f in t.index for to in t.columns if f != to and t.loc[f, to] > 0]
        if not opts:
            return
        opts.sort(key=lambda x: -t.loc[x])
        c = st.columns([3, 1, 1])
        pick = c[0].selectbox("A change", opts, format_func=lambda x: f"{x[0]} → {x[1]} ({t.loc[x]:,})",
                              key="mj_tr_pick")
        ids = states[a].index[(states[a] == pick[0]) & (states[b] == pick[1])]
        if reg is not None:
            sub = reg.loc[reg.index.intersection(ids)]
            if c[1].button("Save regions", key="mj_tr_save", icon=":material/bookmark_add:", width="stretch"):
                CU.save_peak_set(ws, f"{pick[0]} → {pick[1]} ({a} → {b})", sub[["chrom", "start", "end"]],
                                 source="5mC / 5hmC states")
                st.toast("Saved the regions.", icon=":material/bookmark_added:")
            genes = sorted({g for g in sub.get("gene_name", pd.Series(dtype=str)).astype(str) if g})
            if not genes and md.genes is not None and len(sub):
                genes = sorted({g for g in MA.nearest_gene(sub, md.genes.genes) if g})
            if c[2].button(f"Save {len(genes)} genes", key="mj_tr_genes", icon=":material/playlist_add:",
                           width="stretch", disabled=not genes):
                ui.save_gene_list(ws, f"{pick[0]} → {pick[1]} ({a} → {b})", genes, source="5mC / 5hmC states")
                st.toast("Saved the genes.", icon=":material/bookmark_added:")
        show = lev.loc[ids].round(1)
        st.dataframe(show.head(500), width="stretch", height=260)

    def _joint(self, ws, md, reg, level, groups, min_cov, what) -> None:
        if reg is None:
            st.caption("Pick a region type above (single CpGs are too noisy for this view).")
            return
        c = st.columns(4)
        ref = c[0].selectbox("Reference", groups, key="mj_j_ref")
        test = c[1].selectbox("Test", [g for g in groups if g != ref], key="mj_j_test")
        cut = c[2].number_input("|Δ| at least (%)", 1.0, 100.0, 10.0, 1.0, key="mj_j_cut")
        alpha = c[3].number_input("FDR below", 0.0001, 0.5, 0.05, format="%.4f", key="mj_j_alpha")
        ck = f"chrom_{ws.dataset_id()}_jointtest_{level}_{ref}_{test}_{min_cov}_{len(reg)}"
        if ck not in ws.cache:
            def both():
                r5 = MA.region_test(md, reg, "5mC", "group", ref, test, min_cov, 3, alpha, cut, level=what)
                rh = MA.region_test(md, reg, "5hmC", "group", ref, test, min_cov, 3, alpha, cut, level=what)
                return r5, rh

            ws.cache[ck] = ui.long_task("Testing 5mC and 5hmC", both, estimate=6)
        r5, rh = ws.cache[ck]
        d = r5.table[["gene_name", "delta", "padj", "meth_ref", "meth_test"]].rename(
            columns={"delta": "d5mC", "padj": "padj_5mC", "meth_ref": f"5mC {ref}", "meth_test": f"5mC {test}"}).join(
            rh.table[["delta", "padj", "meth_ref", "meth_test"]].rename(
                columns={"delta": "d5hmC", "padj": "padj_5hmC", "meth_ref": f"5hmC {ref}",
                         "meth_test": f"5hmC {test}"}), how="inner").dropna(subset=["d5mC", "d5hmC"])
        if d.empty:
            ui.problem("No region has enough reads for both marks in both groups. Lower 'Reads at least', or pick larger regions.", what="No data")
            return
        # a change counts when it is large enough and significant; else '='
        e5 = d["d5mC"].where((d["padj_5mC"] < alpha) & (d["d5mC"].abs() >= cut), 0.0)
        eh = d["d5hmC"].where((d["padj_5hmC"] < alpha) & (d["d5hmC"].abs() >= cut), 0.0)
        d["quadrant"] = MA.quadrants(e5, eh, cut).replace({"5mC= 5hmC=": "unchanged"})
        d["meaning"] = d["quadrant"].map(MA.QUADRANT_NOTE).fillna("")
        d["label"] = d["gene_name"]
        ev = ui.figure(ws, "mj_scatter", MP.joint_scatter(d, cut, f"{test} vs {ref}: Δ5mC vs Δ5hmC ({what})"),
                       lambda: MP.s_joint_scatter(d, cut, f"{test} vs {ref}: Δ5mC vs Δ5hmC ({what})"),
                       section=SECTION, title=f"Δ5mC vs Δ5hmC, {test} vs {ref}", select=True,
                       caption="Each dot a region; colour = which mark changed (significant and past the cut-off). "
                               "Bottom right: 5mC up, 5hmC down (less oxidation, e.g. TET loss); top left: 5mC "
                               "turned into 5hmC.")
        summ = d.groupby("quadrant").size().rename("regions").to_frame()
        summ["meaning"] = [MA.QUADRANT_NOTE.get(q, "") for q in summ.index]
        st.dataframe(summ.sort_values("regions", ascending=False), width="stretch")
        picked = P.selected_gene_ids(ev) if ev is not None else []
        qs = [q for q in summ.index if q != "unchanged"]
        c = st.columns([3, 1, 1])
        q = c[0].selectbox("Group", (["Points I selected"] if picked else []) + qs, key="mj_j_q")
        rows = d.loc[d.index.intersection(picked)] if q == "Points I selected" else d[d["quadrant"] == q]
        if c[1].button(f"Save regions ({len(rows)})", key="mj_j_save", icon=":material/bookmark_add:",
                       width="stretch", disabled=not len(rows)):
            CU.save_peak_set(ws, f"{q} ({test} vs {ref})", reg.loc[rows.index, ["chrom", "start", "end"]],
                             source="5mC vs 5hmC")
            st.toast("Saved the regions.", icon=":material/bookmark_added:")
        genes = sorted({g for g in rows["gene_name"].astype(str) if g and ":" not in g})
        if c[2].button(f"Save genes ({len(genes)})", key="mj_j_genes", icon=":material/playlist_add:",
                       width="stretch", disabled=not genes):
            ui.save_gene_list(ws, f"{q} ({test} vs {ref})", genes, source="5mC vs 5hmC")
            st.toast("Saved the genes.", icon=":material/bookmark_added:")
        show = d.drop(columns=["label"]).sort_values("padj_5hmC")
        st.dataframe(show, width="stretch", height=300,
                     column_config={c_: st.column_config.NumberColumn(format="%.2e") for c_ in ("padj_5mC",
                                                                                               "padj_5hmC")})
        ui.table_download(show, f"5mC and 5hmC {test} vs {ref}", "mj_j_tbl")
        c = st.columns(2)
        if c[0].button("Keep the 5mC comparison", key="mj_keep5", help="Adds it to the results (Differential "
                       "methylation, Integrate page, genome browser)."):
            MI.store_result(ws, md, r5)
            st.toast("Kept.", icon=":material/check:")
        if c[1].button("Keep the 5hmC comparison", key="mj_keeph"):
            MI.store_result(ws, md, rh)
            st.toast("Kept.", icon=":material/check:")

    def _hmc_regions(self, ws, md, min_cov) -> None:
        choices = MD.region_choices(ws, md)
        kinds = [k for k in ("promoters", "bodies", "cgi", "shores") if k in choices and
                 (md.genes is not None or k not in ("promoters", "bodies"))]
        kinds += [k for k in choices if k.startswith("peaks:")]
        rows = []
        for k in kinds:
            reg = MD.get_regions(ws, md, k)
            lev = MA.joint_levels(md, reg, "group", min_cov, 3)
            for c_ in lev.columns:
                g, mark = c_.rsplit(" ", 1)
                v = lev[c_].dropna()
                if len(v):
                    rows.append({"regions": choices[k].split(" (")[0], "group": g, "mark": mark,
                                 "median %": float(v.median()), "mean %": float(v.mean()), "n": len(v)})
        if not rows:
            ui.problem("No region type has enough reads. Lower 'Reads at least'.")
            return
        tab = pd.DataFrame(rows)
        hm = tab[tab["mark"] == "5hmC"]
        levels = {}
        for k in kinds:
            reg = MD.get_regions(ws, md, k)
            levels[choices[k].split(" (")[0]] = MA.region_levels(md, reg, "5hmC", min_cov, 3)
        groups = md.samples["group"].astype(str)
        ui.figure(ws, "mj_hmc_box", MP.region_boxes(levels, groups, "5hmC by region type"),
                  lambda: MP.s_region_boxes(levels, groups, "5hmC by region type"), section=SECTION,
                  title="5hmC by region type",
                  caption="5hmC is usually highest in the bodies of active genes and at active enhancers, and low at "
                          "CpG island promoters.")
        st.dataframe(hm.pivot_table(index="regions", columns="group", values="mean %").round(2), width="stretch")
        ui.table_download(tab, "5mC and 5hmC by region type", "mj_hmc_tbl")

    def _share(self, ws, md, reg, level, choices, groups, min_cov) -> None:
        st.caption("The 5hmC share = 5hmC / (5mC + 5hmC): how much of the modified cytosine is oxidised by TET "
                   "enzymes. High in active gene bodies and enhancers, in neurons, and where methylation is being "
                   "removed.")
        kinds = [k for k in ("promoters", "bodies", "cgi", "shores", "shelves") if k in choices and
                 (md.genes is not None or k not in ("promoters", "bodies"))]
        kinds += [k for k in choices if k.startswith("peaks:")]
        sets = {}
        if reg is not None and level not in kinds:
            sets[choices[level].split(" (")[0]] = reg
        for k in kinds:
            r = MD.get_regions(ws, md, k)
            sets[choices[k].split(" (")[0]] = r
        de = ws.store("de")
        if de and md.genes is not None and "bodies" in kinds:
            rname = st.selectbox("Split gene bodies by expression of", list(de), index=len(de) - 1, key="mj_sh_rna")
            t = de[rname].table
            if "baseMean" in t:
                q = T.expression_quintiles(pd.Series(t["baseMean"].to_numpy(), index=t["gene_name"].astype(str)))
                b = MD.get_regions(ws, md, "bodies")
                name = b["gene_name"].astype(str).str.upper() if "gene_name" in b else pd.Series("", index=b.index)
                cls = name.map(q)
                sets["Gene bodies, top 20% expressed"] = b[cls.str.contains("highest", na=False).to_numpy()]
                sets["Gene bodies, not expressed"] = b[(cls == "not expressed").to_numpy()]
        rows = []
        for nm, r in sets.items():
            if not len(r):
                continue
            try:
                h = T.hmc_ratio(md, r, min_cov, 3)
            except Exception:  # noqa: BLE001
                continue
            rows.append(h.assign(regions=nm))
        if not rows:
            ui.problem("No region type has enough reads for both marks. Lower 'Reads at least'.", what="Nothing to show")
            return
        d = pd.concat(rows)
        d["share %"] = d["ratio"] * 100
        summ = d.groupby(["regions", "group"], as_index=False, sort=False)["share %"].median()
        title = "5hmC share of modified CpGs"
        ui.figure(ws, "mj_share", MP.grouped_bars(summ, "regions", "share %", "group", title, "median 5hmC share (%)"),
                  lambda: MP.s_grouped_bars(summ, "regions", "share %", "group", title, "median 5hmC share (%)"),
                  section=SECTION, title=title)
        st.markdown("**TET-target-like regions**: high 5hmC and a large 5hmC share (actively oxidised).")
        if reg is None:
            st.caption("Pick a region type (not single CpGs) at the top to list them.")
            return
        c = st.columns(3)
        ref = c[0].selectbox("In group", groups, key="mj_tet_g")
        mh = c[1].number_input("5hmC at least (%)", 1, 80, 10, key="mj_tet_h")
        mr = c[2].number_input("Share at least (%)", 5, 100, 30, 5, key="mj_tet_r")
        h = T.hmc_ratio(md, reg, min_cov, 3)
        tet = T.tet_like(h, ref, float(mh), mr / 100)
        tab = reg.loc[tet.index.intersection(reg.index)].join(tet[["total", "5hmC", "5mC", "ratio"]].round(3))
        st.caption(f"{len(tab):,} of {int((h['group'] == ref).sum()):,} {choices[level].split(' (')[0].lower()} "
                   "with data.")
        st.dataframe(tab.head(2000), width="stretch", height=300)
        ui.table_download(tab, "TET-like regions", "mj_tet_tbl")


MODULE = MethJoint(
    id="meth_joint",
    name="5mC + 5hmC",
    category="Differential",
    description="EM-seq with E5hmC-seq of the same DNA: 5mC = total − 5hmC, per-region states (unmethylated / 5mC "
                "/ 5hmC / both), state changes between groups (TET-like), Δ5mC vs Δ5hmC, 5hmC at gene bodies and "
                "enhancers.",
    icon=":material/join_inner:",
    requires=("meth",),
    order=25,
    assays=("meth",),
)
