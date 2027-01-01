"""Quality control of single cells: limits per sample, doublets, and the cells kept for clustering."""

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

LIMITS = [("min_counts", "Min. reads (UMIs) per cell"), ("max_counts", "Max. reads per cell"), ("min_genes", "Min. genes per cell"),
          ("max_genes", "Max. genes per cell"), ("max_mito", "Max. % mitochondrial")]


class ScQC(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Quality control")
        sd = SU.needs(ws)
        if sd is None:
            return
        keep = PU.kept(sd)
        done = PU.analysed(sd)
        if done:
            st.info("**Your facility already filtered this file.** Its cells are shown with their quality numbers; nothing is removed. To remove "
                    "more cells, turn on *Filter more cells* below: the cells you keep are used for new views on Clusters & UMAP, and the file's "
                    "own cells stay.", icon=":material/lock:")
        else:
            st.info("Raw files start here. Limits are suggested per sample from the data; change them and the numbers and plots follow.",
                    icon=":material/info:")
        if "qc" not in keep:
            keep["qc"] = PU.run("Counting reads, genes and mitochondrial reads per cell", P.qc_table, sd, estimate=sd.n_cells / 20000)
            if keep["qc"] is None:
                keep.pop("qc")
                return
        qc: pd.DataFrame = keep["qc"]
        if not qc.attrs.get("counts", True):
            st.warning("This file has no raw counts (only normalised values), so reads per cell and % mitochondrial reads can't be worked out "
                       "properly. The numbers below are sums of the stored values.", icon=":material/warning:")
        if qc.attrs.get("mito_genes", 0) == 0:
            st.caption(":material/info: No mitochondrial genes (names starting with mt- or MT-) in this file, so % mito is 0 for every cell.")
        smp = sd.column("sample")
        batch = smp.where(smp != "", "(no sample)") if smp is not None else pd.Series("All cells", index=sd.obs.index)
        samples = [s for s in (sd.levels("sample") if smp is not None else ["All cells"]) if (batch == s).any()]
        group = sd.samples["group"].astype(str).to_dict() if "group" in sd.samples else {}
        conds = sorted(set(group.values()))
        ccol = SU.colors(ws, sd, "condition", conds) if conds else {}
        colors = PP._sample_colors(samples, group, ccol)
        extra = st.toggle("Filter more cells (for new views)", False, key="scqc_extra", disabled=not done) if done else True
        tabs = st.tabs(["Cell filters", "Doublets", "Ambient RNA", "Per sample"])
        with tabs[0]:
            why = self.filters(ws, sd, qc, batch, samples, colors, ccol, extra)
        with tabs[1]:
            dbl = self.doublets(ws, sd, qc, batch, why, extra)
        with tabs[2]:
            st.info("Ambient RNA (RNA floating free in the liquid and read with every cell) is not corrected in this version. If a gene shows "
                    "up at a low level in every cell type (often haemoglobin, or genes of the most common cell type), it may be ambient. "
                    "Tools such as CellBender or SoupX can remove it before the file comes here.", icon=":material/air:")
        with tabs[3]:
            self.per_sample(qc, batch, samples, why, dbl)
        if extra:
            mask = why["keep"].to_numpy() & ~(dbl if dbl is not None else np.zeros(sd.n_cells, bool))
            c = st.columns([2, 3], vertical_alignment="center")
            if c[0].button(f"Use these {int(mask.sum()):,} cells", type="primary", icon=":material/check:", key="scqc_use"):
                keep["cells"] = mask
                col = keep.get("column") or P.free_name(sd, "QC passed")
                sd.obs[col] = pd.Categorical(np.where(mask, "passed", "removed"), categories=["passed", "removed"])
                keep["column"] = col
                st.rerun()
            if "cells" in keep:
                c[1].success(f"{int(keep['cells'].sum()):,} cells are used on Clusters & UMAP (column '{keep['column']}'). Nothing was deleted from "
                             "the file.", icon=":material/check_circle:")
                if "sc_clusters" in ui.PAGES:
                    st.page_link(ui.PAGES["sc_clusters"], label="Next: Clusters & UMAP", icon=":material/hub:")

    # ------------------------------------------------------------------- filters
    def filters(self, ws, sd, qc, batch, samples, colors, ccol, extra) -> pd.DataFrame:
        plot, box, side = ui.plot_with_settings("scqc")
        sug = P.suggest_limits(qc, batch if len(samples) > 1 else None)
        if len(samples) == 1:
            sug.index = samples
        with box:
            how = st.radio("Limits", ["Suggested per sample", "The same for all samples"], key="scqc_how", disabled=not extra,
                           help="Suggested: a cell is removed when its reads or genes are more than 5 median absolute deviations (MADs) from its "
                                "sample's middle, or its % mito more than 3 MADs above it and above 8 % (Heumos et al. 2023, Nat Rev Genet).")
            if how == "The same for all samples":
                pooled = P.suggest_limits(qc).iloc[0]
                vals = {}
                for k, label in LIMITS:
                    step = 1.0 if "mito" in k else 50.0
                    vals[k] = st.number_input(label, value=float(round(pooled[k], 1 if "mito" in k else 0)), min_value=0.0, step=step, key=f"scqc_{k}",
                                              disabled=not extra)
                lim = pd.DataFrame({s: vals for s in samples}).T
            else:
                lim = sug[[k for k, _ in LIMITS]].round(1)
                show = lim.T.rename(index=dict(LIMITS))  # one column per sample, so it fits beside the plot
                cfg = {s: st.column_config.NumberColumn(s, format="%.1f") for s in show.columns}
                if extra:
                    show = st.data_editor(show, key="scqc_table", width="stretch", column_config=cfg)
                    lim = show.rename(index={v: k for k, v in LIMITS}).T.astype(float)
                else:
                    st.dataframe(show, width="stretch", column_config=cfg)
        use = lim if extra else lim.assign(min_counts=-1.0, max_counts=np.inf, min_genes=-1.0, max_genes=np.inf, max_mito=np.inf)
        why = P.keep_cells(qc, use, batch)
        with plot:
            k = why["keep"].to_numpy()
            gone = why.drop(columns="keep").sum()
            st.markdown(f"**{int(k.sum()):,} of {len(k):,} cells kept** ({100 * k.mean():.1f}%).")
            st.caption(("Outside a limit (a cell can be outside several): " + ", ".join(f"{w} {int(v):,}" for w, v in gone.items() if v) + ".")
                       if gone.any() else "No cell is outside the limits.")
            share = pd.Series({s: 100 * k[(batch == s).to_numpy()].mean() for s in samples})
            leg = {f"{c} sample": ccol[c] for c in ccol}
            SU.figure(ws, "qc_kept", PP.kept_bars(share, colors, legend=leg), lambda: PP.s_kept_bars(share, colors, legend=leg),
                      lambda: share.rename("% kept").to_frame(), title="Cells kept per sample",
                      how="Bar length = % of the sample's cells that pass all limits. Colour = the sample's condition.")
            lim_of = lim.iloc[0] if len(lim) == 1 or how == "The same for all samples" else None
            shown = [("genes", "Genes per cell", ("min_genes", "max_genes"), True), ("pct_mito", "% mitochondrial reads", ("max_mito",), False),
                     ("counts", "Reads (UMIs) per cell", ("min_counts", "max_counts"), True)]
            if qc.attrs.get("mito_genes", 0) == 0:
                shown.pop(1)
            for col, ylab, lk, log in shown:
                vals = {s: qc[col].to_numpy()[(batch == s).to_numpy()] for s in samples}
                lines = {x.replace("_", " ").replace("counts", "reads"): float(lim_of[x]) for x in lk} if lim_of is not None else {}
                SU.figure(ws, f"qc_v_{col}", PP.qc_violins(vals, colors, ylab=ylab, limits=lines, log=log, legend=leg),
                          lambda v=vals, y=ylab, li=lines, lg=log: PP.s_qc_violins(v, colors, ylab=y, limits=li, log=lg, legend=leg),
                          lambda c=col: qc[[c]].assign(sample=batch.to_numpy()), title=ylab,
                          how="Each violin is one sample; its width shows how many cells have that value. The dark bar is the middle half of the cells, "
                              "the white dot the median. Colour = the sample's condition." + (" Red dashed lines are your limits." if lines else " The limits differ per sample; see the table."))
            SU.figure(ws, "qc_scatter", PP.qc_scatter(qc["counts"].to_numpy(), qc["genes"].to_numpy(), k),
                      lambda: PP.s_qc_scatter(qc["counts"].to_numpy(), qc["genes"].to_numpy(), k), lambda: qc.assign(kept=k), title="Reads vs genes per cell",
                      how="Each dot is one cell: blue = kept, red = removed by a limit. Cells in the lower left have little RNA (often broken cells "
                          "or empty droplets); cells far upper right can be two cells captured together.")
        return why

    # ------------------------------------------------------------------- doublets
    def doublets(self, ws, sd, qc, batch, why, extra) -> np.ndarray | None:
        keep = PU.kept(sd)
        st.caption("Doublets are two cells captured in one droplet. Scrublet (Wolock et al. 2019) mixes random pairs of cells in each sample "
                   "and scores every real cell by how much it looks like such a mix. 10x expects about 0.8 % doublets per 1,000 cells loaded.")
        if "doublets" not in keep:
            if not PU.needs_scanpy("Finding doublets"):
                return None
            if st.button("Find doublets", type="primary", icon=":material/group:", key="scqc_dbl"):
                out = PU.run("Finding doublets in each sample", P.doublet_scores, sd, why["keep"].to_numpy(), batch, estimate=sd.n_cells / 1500)
                if out is not None:
                    keep["doublets"] = out
                    st.rerun()
            return None
        d = keep["doublets"]
        plot, box, _ = ui.plot_with_settings("scqc_d")
        with box:
            auto = st.toggle("Threshold per sample, where the histogram dips", True, key="scqc_dauto",
                             help="Scrublet's own rule (Otsu's threshold on the simulated doublets of each sample).")
            cut = st.slider("Score threshold", 0.05, 0.8, 0.25, 0.01, key="scqc_dcut", disabled=auto)
            on = st.toggle("Remove doublets", True, key="scqc_don", disabled=not extra)
            if st.button("Find again", key="scqc_dagain", icon=":material/refresh:"):
                keep.pop("doublets")
                st.rerun()
        s = d["doublet_score"].to_numpy()
        call = d["doublet"].to_numpy() if auto else (s > cut)
        with plot:
            shown_cut = float(np.nanmin(s[call])) if auto and call.any() else cut
            st.markdown(f"**{int(call.sum()):,} cells called doublets** ({100 * call.mean():.1f}% of the cells scored).")
            SU.figure(ws, "qc_dbl", PP.score_hist(s, shown_cut), lambda: PP.s_score_hist(s, shown_cut), lambda: d.assign(called=call), title="Doublet scores",
                      how="Bar height = number of cells with that score. Cells right of the dashed line (red) are called doublets."
                          + (" With a threshold per sample, the line shows the lowest one." if auto else ""))
        return call if (on and extra) else None

    # ------------------------------------------------------------------- table
    def per_sample(self, qc, batch, samples, why, dbl) -> None:
        rows = {}
        for s in samples:
            m = (batch == s).to_numpy()
            k = why["keep"].to_numpy() & m
            if dbl is not None:
                k &= ~dbl
            rows[s] = {"cells read": int(m.sum()), "kept": int(k.sum()), "outside a limit": int((~why["keep"].to_numpy() & m).sum()),
                       "doublets": int((dbl & m).sum()) if dbl is not None else None, "median genes": float(np.median(qc["genes"].to_numpy()[k])) if k.any() else None,
                       "median % mito": float(np.median(qc["pct_mito"].to_numpy()[k])) if k.any() else None}
        t = pd.DataFrame(rows).T
        st.dataframe(t, width="stretch", column_config={"median % mito": st.column_config.NumberColumn(format="%.1f"),
                                                       "median genes": st.column_config.NumberColumn(format="%.0f")})
        ui.table_download(t, "quality per sample", "scqc_tab")


MODULE = ScQC(id="sc_qc", name="Quality control", category="Prepare raw files", description="Limits per sample for reads, genes and % "
              "mitochondrial reads, doublets, and which cells go on to clustering.", icon=":material/fact_check:", requires=("sc",), order=12,
              assays=("scrna",))
