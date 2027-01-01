"""Help with naming clusters: scores for your own marker lists, or the closest type in a labelled reference file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_prep_plots as PP
from labseq import scprep_ui as PU
from labseq import scui as SU
from labseq import ui
from labseq.analysis import sc_prepare as P
from labseq.core import singlecell as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

EXAMPLE = "T cells: Cd3e Cd3d Cd2\nB cells: Cd79a Cd19 Ms4a1\nMacrophages: Adgre1 Cd68 Csf1r"


def _columns(sd: C.SCData) -> list[str]:
    made = [c for v in P.views(sd)[::-1] for c in v.clusters.values()]
    rest = [c for c in PU.group_choices(sd, 80) if c not in made]
    return made + rest


def _stable(sd: C.SCData, col: str) -> pd.Series | None:
    for v in P.views(sd):
        for r, c in v.clusters.items():
            if c == col and float(r) in v.stability:
                return v.stability[float(r)].table["stable"]
    return None


class ScNaming(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Name cell types")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.caption("IBlabSeq suggests a name for each cluster; you decide. The names are saved as a new column; the clusters and the file's own "
                   "labels stay as they are.")
        cols = _columns(sd)
        if not cols:
            ui.note("There are no clusters to name yet. Make them on Clusters & UMAP.")
            return
        col = st.selectbox("Clusters to name", cols, key="scnm_col", format_func=SU.name_of)
        mask = SU.filter_bar(ws, sd, "The scores")
        keep = PU.kept(sd).setdefault("naming", {})
        tab = st.radio("Suggest names from", ["Your marker gene lists", "A labelled reference file"], horizontal=True, key="scnm_how")
        if tab == "Your marker gene lists":
            text = st.text_area("One cell type per line: its name, a colon, then its marker genes", EXAMPLE, height=150, key="scnm_lists",
                                help="Mouse genes are written Cd3e, human CD3E. 3 to 10 well-known markers per type work best.")
            if st.button("Score the clusters", type="primary", icon=":material/category:", key="scnm_go"):
                lists = P.parse_lists(text)
                if not lists:
                    ui.note("Write at least one line like 'T cells: Cd3e Cd3d'.")
                else:
                    out = PU.run("Scoring every cluster for every list", P.name_by_lists, sd, col, lists, mask, estimate=5)
                    if out is not None:
                        keep[col] = {"kind": "lists", "scores": out[0], "best": out[1], "found": out[2]}
        else:
            c = st.columns([3, 2], vertical_alignment="bottom")
            path = c[0].text_input("Reference .h5ad (cells with labels, e.g. an atlas of the same tissue)", key="scnm_ref",
                                   placeholder="/data/atlas_ovary.h5ad")
            ref = None
            if path and Path(path).expanduser().exists():
                try:
                    scan = C.scan(Path(path).expanduser())
                    labs = [x for x in scan.obs.columns if 2 <= scan.obs[x].nunique() <= 200]
                    rc = c[1].selectbox("Its label column", labs, index=labs.index(C.guess_roles(scan.obs).get("celltype")) if C.guess_roles(scan.obs).get("celltype") in labs else 0,
                                        key="scnm_refcol")
                    ref = (scan, rc)
                except C.SingleCellError as e:
                    ui.problem(str(e), what="The reference can't be used")
            elif path:
                st.caption(":material/search_off: No file at this path.")
            if st.button("Compare with the reference", type="primary", icon=":material/compare:", key="scnm_rgo", disabled=ref is None):
                def work(progress=None):
                    rsd = C.load(ref[0], progress=lambda f, t: progress(0.6 * f, "reading the reference: " + t) if progress else None)
                    prof = P.reference_profiles(rsd, ref[1])
                    if progress:
                        progress(0.8, "correlating each cluster with each reference type")
                    return P.name_by_reference(sd, col, prof, mask)
                out = PU.run("Comparing the clusters with the reference", work, estimate=30)
                if out is not None:
                    keep[col] = {"kind": "reference", "scores": out[0], "best": out[1], "genes": out[2], "ref": f"{Path(path).name} ({ref[1]})"}
        res = keep.get(col)
        if res is None:
            return
        self.result(ws, sd, col, res)

    def result(self, ws, sd, col: str, res: dict) -> None:
        scores, best = res["scores"], res["best"]
        lists = res["kind"] == "lists"
        bar = "Score (z)" if lists else "Correlation"
        SU.figure(ws, "nm_heat", PP.naming_heat(scores, best["best"], bar=bar, center=lists), lambda: PP.s_naming_heat(scores, best["best"], bar=bar, center=lists),
                  lambda: scores, title="How well each cluster fits each cell type",
                  how=("Each row is a cluster, each column one of your lists. Colour = how much higher the list's genes are in this cluster than in the "
                       "other clusters (mean z-score; red = higher, blue = lower). ● marks the best fit.") if lists else
                      (f"Each row is a cluster, each column a cell type of the reference {res['ref']}. Colour = how alike their average profiles are "
                       f"(Spearman correlation over {res['genes']:,} informative genes; darker = more alike). ● marks the best fit."))
        if lists:
            miss = {k: v for k, v in res["found"]["missing"].items() if v}
            if miss:
                st.caption(":material/search_off: Not in the file: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in miss.items()))
        stable = _stable(sd, col)
        t = best.copy()
        n = sd.column(col).value_counts()
        t.insert(0, "cells", [int(n.get(c, 0)) for c in t.index])
        if stable is not None:
            t["stable"] = [bool(stable.get(c, True)) for c in t.index]
        clear = 0.5 if lists else 0.05
        sure = t["margin"] >= clear
        if lists:
            sure &= t["score"] >= 0.5  # no list stands out: the markers of even the best list are hardly higher here than elsewhere
        t["name"] = np.where(sure, t["best"], "")
        t["name"] = t["name"].astype(str)
        st.markdown("**Names**: edit any of them. Empty = keeps its cluster number.")
        st.caption(f"A name is filled in when the best fit is clearly ahead of the second (by {clear:g} or more)"
                   + (" and its genes are clearly higher here than in the other clusters (score 0.5 or more); otherwise none of your lists fits it." if lists else ".") + (" Clusters that fell apart in the "
                   "stability check are marked." if stable is not None else " Run the stability check on Clusters & UMAP to see which clusters are reliable."))
        cfg = {"name": st.column_config.TextColumn("Name", required=False), "score": st.column_config.NumberColumn(format="%.2f"),
               "margin": st.column_config.NumberColumn("lead over 2nd", format="%.2f"), "best": "best fit", "second": "second"}
        if stable is not None:
            cfg["stable"] = st.column_config.CheckboxColumn("stable?")
        ed = st.data_editor(t, key=f"scnm_ed_{ui.slug(col)}", width="stretch", column_config=cfg,
                            disabled=[c for c in t.columns if c != "name"])
        c = st.columns([2, 2, 3], vertical_alignment="bottom")
        skip = c[0].toggle("Skip flagged clusters", stable is not None, key="scnm_skip", disabled=stable is None,
                           help="Flagged clusters keep their number, so a name is not given to a group that may not be real.")
        new = c[1].text_input("Save as the column", f"{col} named", key="scnm_new")
        if c[2].button("Confirm these names", type="primary", icon=":material/check:", key="scnm_ok"):
            names = {k: v.strip() for k, v in ed["name"].items() if isinstance(v, str) and v.strip()}
            if skip and stable is not None:
                names = {k: v for k, v in names.items() if bool(stable.get(k, True))}
            out = P.apply_names(sd, col, names, new)
            st.success(f"Saved as the column '{out}'. Use it on any page: colour the map by it, compare its groups, or choose cells by it.",
                       icon=":material/check_circle:")


MODULE = ScNaming(id="sc_naming", name="Name cell types", category="Explore", description="Suggested names for clusters from your marker "
                  "lists or a labelled reference file; you confirm them and they are saved as a new column.", icon=":material/label:",
                  requires=("sc",), order=32, assays=("scrna",))
