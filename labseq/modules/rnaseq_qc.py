"""Sample QC: read and gene metrics, outliers and sample exclusion, PCA (scree, loadings, batch-corrected view),
sample correlation, count distributions, mean–variance and a male or female check."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import qc
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Quality control"


def transformed(ws: Workspace, min_count: int, method: str):
    """Filtered + transformed matrix of the samples in use, cached in the workspace."""
    key = f"qc_{method}_{min_count}_{id(ws.counts)}_{'_'.join(sorted(ws.excluded))}"
    if key not in ws.cache:
        counts = qc.filter_low_counts(ws.active_counts(), min_count)
        ws.cache[key] = ui.long_task("Normalising counts", qc.vst if method == "vst" else qc.log_normalized, counts,
                                     estimate=20 if method == "vst" else 2)
    return ws.cache[key]


def _opt(x):
    return "—" if x is None else x


class RnaseqQC(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Quality control")
        if not ui.needs(ws, self):
            return
        all_counts = ws.counts.counts
        counts = ws.active_counts()
        samples = ws.active_samples()
        factors = ws.factor_columns()
        columns = list(ws.samples.columns) if ws.samples is not None else []

        tabs = ui.tabs(["Samples & outliers", "PCA", "Correlation", "Counts & variance", "Male or Female check",
                        "Batch correction"])
        with tabs[0]:
            self._samples(ws, all_counts, factors)
        with tabs[1]:
            self._pca(ws, samples, columns, factors)
        with tabs[2]:
            self._correlation(ws, samples, factors)
        with tabs[3]:
            self._distributions(ws, counts, samples, factors)
        with tabs[4]:
            self._sex(ws, counts, samples)
        with tabs[5], ui.guarded("Batch correction"):
            self._batch(ws, counts, samples, factors)

    # ---------------------------------------------------------- batch correction
    def _batch(self, ws: Workspace, counts: pd.DataFrame, samples: pd.DataFrame, factors: list[str]) -> None:
        from labseq import history
        from labseq.analysis import batch as BA
        from labseq.core.io import CountData

        st.write("Remove a known batch (sequencing run, litter, day of preparation) from the counts. "
                 "**ComBat-seq** returns corrected counts for PCA, heatmaps and co-expression; differential "
                 "expression keeps testing the original counts, with the batch in its model. **RUVg** estimates hidden "
                 "unwanted factors from genes that do not change between your groups; they are added to the sample "
                 "sheet and you include them under *Account for* in Differential expression (the safer choice "
                 "for statistics).")
        if ws.raw_counts is not None:
            c = st.columns([4, 1])
            c[0].info(f"The counts in use are batch-corrected: {ws.counts.source}.", icon=":material/info:")
            if c[1].button("Undo the correction", key="qc_bc_undo", icon=":material/undo:", width="stretch"):
                ws.counts, ws.raw_counts = ws.raw_counts, None
                for k in [k for k in ws.cache if k.startswith(("qc", "norm"))]:
                    del ws.cache[k]
                ws.note("batch correction undone: original counts restored")
                st.rerun()
        if not factors:
            ui.note("The sample sheet needs a column that names the batch of each sample (and at least two "
                    "batches). Add it on the Import page.")
            return
        with st.container(border=True):
            c = st.columns(2)
            guess = next((i for i, f in enumerate(factors) if "batch" in f.lower() or "run" in f.lower()), 0)
            batch = c[0].selectbox("Batch column", factors, index=guess, key="qc_bc_batch")
            others = [f for f in factors if f != batch]
            group = c[1].selectbox("Keep the differences between", [None, *others], key="qc_bc_group",
                                   index=1 if others else 0, format_func=lambda x: "(nothing)" if x is None else x,
                                   help="Your biological groups. They are protected: only the batch is removed.")
        before_key = f"qc_bc_vst_{id(ws.counts)}_{'_'.join(sorted(ws.excluded))}"
        if ws.cache.get("qc_bc_vst", (None,))[0] != before_key:
            ws.cache["qc_bc_vst"] = (before_key, qc.vst(qc.filter_low_counts(counts)))
        before = ws.cache["qc_bc_vst"][1]
        self._batch_check(ws, before, samples, batch, group, "Batch-effect check", "qc_bc_chk")
        with st.container(border=True):
            st.markdown("**Correct the counts**")
            method = st.segmented_control("Method", ["ComBat-seq", "RUVg"], default="ComBat-seq",
                                          key="qc_bc_method")
            k = 1
            if method == "RUVg":
                k = st.number_input("Unwanted factors (k)", 1, max(1, min(5, len(samples) - 3)), 1, key="qc_bc_k",
                                    help="Start with 1; add one at a time while the PCA still shows the batch.")
            issues = BA.check_design(samples, batch, group) if method == "ComBat-seq" else []
            for i in issues:
                st.warning(i, icon=":material/warning:")
            run = st.button("Run", type="primary", icon=":material/play_arrow:", key="qc_bc_run",
                            disabled=bool(issues) or method is None)
        key = f"bc_{method}_{batch}_{group}_{k}_{id(ws.counts)}_{'_'.join(sorted(ws.excluded))}"
        if run:
            if method == "ComBat-seq":
                res = ui.long_task("ComBat-seq", BA.combat_seq, counts, samples, batch, group, estimate=20)
            else:
                res = ui.long_task("RUVg", BA.ruvg, counts, samples, int(k), group, batch=batch, estimate=5)
            ws.cache["qc_bc_last"] = (key, res)
        last = ws.cache.get("qc_bc_last")
        if not last or last[0] != key:
            return
        res = last[1]
        after = res.corrected_log
        r2b, r2a = BA.batch_strength(before, samples, batch), BA.batch_strength(after, samples, batch)
        msg = f"Share of the main PCs explained by {batch}: {r2b:.0%} before, {r2a:.0%} after."
        if group:
            g_b, g_a = BA.batch_strength(before, samples, group), BA.batch_strength(after, samples, group)
            msg += f" By {group}: {g_b:.0%} before, {g_a:.0%} after."
        st.markdown(msg)
        for n in res.notes:
            st.caption(n)
        pb, pa = qc.pca(before), qc.pca(after)
        c = st.columns(2)
        with c[0]:
            ui.figure(ws, "qc_bc_before", P.pca(pb.scores, pb.variance_ratio, samples, group or batch, batch,
                                                 title="Before correction"),
                      lambda: S.pca(pb.scores, pb.variance_ratio, samples, group or batch, batch,
                                    title="Before correction"),
                      section=SECTION, title=f"PCA before batch correction ({batch})")
        with c[1]:
            ui.figure(ws, "qc_bc_after", P.pca(pa.scores, pa.variance_ratio, samples, group or batch, batch,
                                                title=f"After correction ({res.method})"),
                      lambda: S.pca(pa.scores, pa.variance_ratio, samples, group or batch, batch,
                                    title=f"After correction ({res.method})"),
                      section=SECTION, title=f"PCA after {res.method}")
        st.caption("Colour = groups, shape = batch. After a good correction the shapes mix within each colour.")
        self._batch_check(ws, after, samples, batch, group, f"Re-check after {res.method}", "qc_bc_rechk",
                          after=True)
        if res.method == "ComBat-seq":
            if st.button("Use the corrected counts", type="primary", key="qc_bc_apply",
                         icon=":material/check:", disabled=ws.raw_counts is not None,
                         help="For PCA, heatmaps, co-expression and scores. Differential expression tests the original "
                              "counts and accounts for the batch in its model. Undo above."):
                full = ws.counts.counts.copy()
                full.loc[res.counts.index, res.counts.columns] = res.counts
                ws.raw_counts = ws.counts
                ws.ui["corrected_batch"] = batch
                ws.counts = CountData(full, ws.counts.gene_names, f"{ws.raw_counts.source} (ComBat-seq corrected "
                                      f"for {batch}" + (f", keeping {group}" if group else "") + ")")
                for kk in [kk for kk in ws.cache if kk.startswith(("qc", "norm"))]:
                    del ws.cache[kk]
                ws.note(f"ComBat-seq batch correction applied (batch {batch}, group {group})")
                history.record(ws, "batch", f"ComBat-seq ({batch})", res)
                st.rerun()
        else:
            st.dataframe(res.factors.round(3), width="stretch")
            if st.button("Add the factors to the sample sheet", type="primary", key="qc_bc_add",
                         icon=":material/playlist_add:"):
                sheet = ws.samples.copy()
                for col in res.factors.columns:
                    sheet[col] = res.factors[col].reindex(sheet.index)
                ws.set_samples(sheet)
                ws.note(f"RUVg: {', '.join(res.factors.columns)} added to the sample sheet")
                history.record(ws, "batch", f"RUVg k={res.settings['k']}", res)
                st.toast("Added. Pick them under 'Account for' in Differential expression.")
                st.rerun()

    def _batch_check(self, ws: Workspace, values: pd.DataFrame, samples: pd.DataFrame, batch: str,
                     group: str | None, heading: str, key: str, after: bool = False) -> None:
        """PVCA-style variance split, silhouette, confounding and a recommendation."""
        from labseq.analysis import batch as BA

        with st.container(border=True):
            st.markdown(f"**{heading}**")
            try:
                chk = BA.check_batch(values, samples, batch, group)
            except Exception as e:  # noqa: BLE001
                ui.problem(f"The batch check could not run on these samples: {e}")
                return
            box = {"not needed": st.success, "covariate": st.info, "combat": st.warning,
                   "confounded": st.error}[chk.verdict]
            if after:
                title = ("The batch effect is gone" if chk.verdict == "not needed" else
                         "Some batch effect remains" if chk.verdict in ("covariate", "combat") else chk.title)
            else:
                title = chk.title
            box(f"**{title}.** {chk.reason}", icon=":material/fact_check:")
            for n in chk.notes:
                st.caption(n)
            m = st.columns(4)
            m[0].metric(f"Explained by {batch}", f"{chk.summary[batch]:.0%}")
            if group:
                m[1].metric(f"Explained by {group}", f"{chk.summary[group]:.0%}")
            m[2].metric("Silhouette by batch", f"{chk.silhouette:.2f}",
                        help="How well samples cluster by batch on PCs 1-3: about 0 = mixed, 1 = separate clusters.")
            if group:
                m[3].metric("Confounding", f"{chk.confounding:.2f}",
                            help=f"Cramér's V between {batch} and {group}: 0 = balanced design, 1 = each batch "
                                 "holds only one group.")
            c = st.columns(2)
            with c[0]:
                ui.figure(ws, f"{key}_shares", P.batch_shares(chk.shares, batch, group, title=heading),
                          lambda: S.batch_shares(chk.shares, batch, group, title=heading), section=SECTION,
                          title=f"{heading}: variance by source")
            with c[1]:
                r = qc.pca(values)
                t = "PCA coloured by batch" + (" (after correction)" if after else "")
                ui.figure(ws, f"{key}_pca", P.pca(r.scores, r.variance_ratio, samples, batch, group, title=t),
                          lambda: S.pca(r.scores, r.variance_ratio, samples, batch, group, title=t),
                          section=SECTION, title=t)
            st.caption("Bars split each main principal component into the part explained by the batch only, by "
                       "your groups only, by both together (shared, from an unbalanced design) and by neither "
                       "(PVCA-style). Colour = batch in the PCA.")

    # ---------------------------------------------------------- samples
    def _samples(self, ws: Workspace, counts: pd.DataFrame, factors: list[str]) -> None:
        samples = ws.samples
        metrics = qc.qc_metrics(counts, ws.counts.gene_names)
        avail = [m for m in qc.QC_METRICS if m in metrics.columns]
        c = st.columns(2)
        metric = c[0].selectbox("Metric", avail, format_func=qc.QC_METRICS.get, key="qc_metric")
        color = c[1].selectbox("Colour by", [None, *factors], key="qc_lib_color", format_func=_opt)
        groups = samples[color] if (samples is not None and color) else None
        label = qc.QC_METRICS[metric]
        if metrics[metric].fillna(0).eq(0).all():  # empty bars would look like a fault
            kind = {"pct_mito": "mitochondrial genes (names starting with MT-)", "pct_rrna": "rRNA genes",
                    "pct_ribo_protein": "ribosomal-protein genes"}.get(metric, "any gene")
            st.info(f"{label}: 0 in every sample. The count table has no reads for {kind}: they were left out before "
                    "counting, or the table covers only part of the genome.", icon=":material/info:")
        else:
            ui.figure(ws, f"qc_metric_{metric}", P.qc_metric(metrics, metric, groups, label),
                      lambda: S.qc_metric(metrics, metric, groups, label), section=SECTION, title=label)
        if metric == "total_reads":
            st.caption("Assigned reads per sample. Samples far below the others give noisier results.")

        st.subheader("Outlier flags")
        flags = pd.DataFrame(index=counts.columns)
        flags["reads (M)"] = (metrics["total_reads"] / 1e6).round(2)
        flags["low reads"] = metrics["total_reads"] < 0.3 * metrics["total_reads"].median()
        if "pct_mito" in metrics:
            flags["% mito"] = metrics["pct_mito"].round(2)
        try:
            v = qc.log_normalized(qc.filter_low_counts(counts, 10))
            out = qc.pca_outliers(qc.pca(v, n_top=500).scores)
            flags["PCA distance (robust z)"] = out["robust_z"].round(2)
            flags["PCA outlier"] = out["outlier"]
        except ValueError:
            pass
        cooks = [r.diagnostics.get("cooks_per_sample") for r in ws.store("de").values()
                 if r.diagnostics.get("cooks_per_sample") is not None]
        if cooks:
            cm = pd.concat(cooks, axis=1).max(axis=1)
            flags["max median Cook's"] = cm.reindex(flags.index).round(3)
            med = cm.median()
            flags["Cook's outlier"] = cm.reindex(flags.index) > 5 * med if med > 0 else False
        flags["excluded"] = flags.index.isin(ws.excluded)
        st.dataframe(flags, width="stretch", height=min(420, 36 * len(flags) + 40))
        st.caption("PCA outlier: further than 3 robust z-scores from the other samples in PC1–PC3. Cook's distance "
                   "comes from the comparisons already run. A flag is a reason to look, not proof.")

        st.subheader("Leave samples out")
        suggested = [s for s in flags.index if bool(flags.loc[s].get("PCA outlier", False))
                     or bool(flags.loc[s].get("low reads", False))]
        k = "qc_exclude"
        if k not in st.session_state:
            st.session_state[k] = sorted(ws.excluded)
        pick = st.multiselect("Samples to leave out of QC plots and of comparisons run from now on",
                              list(counts.columns), key=k,
                              help=("Suggested by the flags: " + ", ".join(suggested)) if suggested else None)
        c = st.columns([1, 1, 2])
        if c[0].button("Apply", key="qc_exclude_apply", type="primary", icon=":material/check:",
                       disabled=set(pick) == ws.excluded):
            ws.set_excluded(set(pick))
            st.rerun()
        if ws.excluded and ws.has("de") and c[1].button("Re-run all comparisons", key="qc_rerun_de",
                                                         icon=":material/refresh:",
                                                         help="Each comparison runs again with its own settings, "
                                                              "without the samples left out."):
            from labseq.modules.rnaseq_de import run_and_store

            store = ws.store("de")
            try:
                for name, r in list(store.items()):
                    del store[name]
                    run_and_store(ws, r.settings)
                st.toast("All comparisons were run again.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        with st.expander("Table of all metrics"):
            st.dataframe(metrics, width="stretch")
            ui.table_download(metrics, "sample_metrics", "qc_lib")

    # -------------------------------------------------------------- PCA
    def _pca(self, ws: Workspace, samples: pd.DataFrame, columns: list[str], factors: list[str]) -> None:
        with st.container(border=True):
            c = st.columns(4)
            method = c[0].selectbox("Transform", ["vst", "log2"], key="qc_method",
                                    format_func=lambda m: {"vst": "Variance-stabilised (VST)",
                                                           "log2": "log2 normalised counts"}[m])
            n_top = c[1].select_slider("Most variable genes", [250, 500, 1000, 2000, 5000], value=500, key="qc_ntop")
            color_by = c[2].selectbox("Colour by", [None, *columns], index=1 + columns.index(factors[0])
                                      if factors else 0, key="qc_color", format_func=_opt)
            shape_by = c[3].selectbox("Shape by", [None, *columns], key="qc_shape", format_func=_opt)
            c2 = st.columns(4)
            min_count = c2[0].number_input("Min. reads per gene", 0, 1000, 10, key="qc_mincount")
            values = transformed(ws, int(min_count), method)
            res = qc.pca(values, n_top=n_top)
            pcs = list(res.scores.columns)
            px_ = c2[1].selectbox("X axis", pcs, 0, key="qc_px")
            py_ = c2[2].selectbox("Y axis", pcs, min(1, len(pcs) - 1), key="qc_py")
            label = c2[3].toggle("Label samples", key="qc_label")
            c3 = st.columns(3)
            batch = c3[0].selectbox("Remove a batch effect (view only)", [None, *factors], key="qc_batch",
                                    format_func=lambda x: "No" if x is None else x,
                                    help="limma removeBatchEffect on the transformed values, for plots only. "
                                         "For the statistics, add the batch under 'Account for' in Differential "
                                         "expression.")
            keep = c3[1].multiselect("…keeping the effect of", [f for f in factors if f != batch], key="qc_keep",
                                     disabled=batch is None)
        if batch:
            values = qc.remove_batch_effect(values, samples, batch, keep)
            res = qc.pca(values, n_top=n_top)
            st.caption(f"Batch effect of '{batch}' removed for this view.")
        if px_ not in res.scores or py_ not in res.scores:
            px_, py_ = "PC1", "PC2"
        ui.figure(ws, "qc_pca", P.pca(res.scores, res.variance_ratio, samples, color_by, shape_by, px_, py_, label),
                  lambda: S.pca(res.scores, res.variance_ratio, samples, color_by, shape_by, px_, py_, label),
                  section=SECTION, title="PCA" + (f" ({batch} removed)" if batch else ""),
                  caption=f"{len(values):,} genes after filtering; PCA on the {min(n_top, len(values))} most variable.")
        c = st.columns(2)
        with c[0]:
            ui.figure(ws, "qc_scree", P.scree(res.variance_ratio), lambda: S.scree(res.variance_ratio),
                      section=SECTION, title="Scree plot")
        with c[1]:
            pc = st.selectbox("Genes driving", pcs, key="qc_load_pc")
            top = qc.top_loadings(res, pc, 15, ws.counts.gene_names)
            ui.figure(ws, f"qc_load_{pc}", P.loadings_bar(top, pc), lambda: S.loadings_bar(top, pc),
                      section=SECTION, title=f"Top loadings {pc}")
            cc = st.columns(2)
            if cc[0].button(f"Save {pc} positive genes", key=f"qc_load_save_pos_{pc}", icon=":material/bookmark_add:"):
                ui.save_gene_list(ws, f"{pc} positive loadings", list(top[top["loading"] > 0].index), "PCA")
                st.toast("Saved")
            if cc[1].button(f"Save {pc} negative genes", key=f"qc_load_save_neg_{pc}", icon=":material/bookmark_add:"):
                ui.save_gene_list(ws, f"{pc} negative loadings", list(top[top["loading"] < 0].index), "PCA")
                st.toast("Saved")

    # ------------------------------------------------------- correlation
    def _correlation(self, ws: Workspace, samples: pd.DataFrame, factors: list[str]) -> None:
        c = st.columns(3)
        how = c[0].selectbox("Correlation", ["pearson", "spearman"], key="qc_corr_method",
                             format_func=str.capitalize)
        n_top = c[1].select_slider("Most variable genes", [500, 1000, 2000, 5000], value=1000, key="qc_corr_n")
        ann = c[2].multiselect("Annotation bars", factors, default=factors[:2], key="qc_corr_ann")
        values = transformed(ws, int(st.session_state.get("qc_mincount", 10)),
                             st.session_state.get("qc_method", "vst"))
        corr = qc.sample_correlation(values, n_top=n_top, method=how)
        ui.figure(ws, "qc_corr", P.correlation_heatmap(corr, samples, ann), lambda: S.correlation_heatmap(corr, samples,
                                                                                                           ann),
                  section=SECTION, title="Sample correlation",
                  caption=f"{how.capitalize()} correlation on the {n_top:,} most variable genes, samples clustered. "
                          "Replicates should cluster together.")

    # ---------------------------------------------------- distributions
    def _distributions(self, ws: Workspace, counts: pd.DataFrame, samples: pd.DataFrame, factors: list[str]) -> None:
        color = st.selectbox("Colour by", [None, *factors], index=1 if factors else 0, key="qc_dist_color",
                             format_func=_opt)
        groups = samples[color] if (samples is not None and color) else None
        kept = qc.filter_low_counts(counts, 10)
        norm = qc.normalized_counts(kept)
        ui.figure(ws, "qc_dist", P.count_distributions(kept, norm, groups),
                  lambda: S.count_distributions(kept, norm, groups), section=SECTION, title="Count distributions",
                  caption="After normalisation the boxes should line up; a shifted sample has a different composition "
                          "or depth problem.")
        method = st.session_state.get("qc_method", "vst")
        values = transformed(ws, 10, method)
        pts, trend = qc.mean_sd(values)
        lab = "VST" if method == "vst" else "log2"
        ui.figure(ws, "qc_meansd", P.mean_sd_plot(pts, trend, lab), lambda: S.mean_sd_plot(pts, trend, lab),
                  section=SECTION, title="Mean–variance",
                  caption="With a good variance-stabilising transform the running median is roughly flat, so PCA and "
                          "heatmaps are not dominated by a few genes.")

    # ------------------------------------------------------------- sex
    def _sex(self, ws: Workspace, counts: pd.DataFrame, samples: pd.DataFrame) -> None:
        norm = qc.normalized_counts(qc.filter_low_counts(counts, 1, 1))
        tbl = qc.sex_check(norm, ws.counts.gene_names, samples)
        if tbl["predicted"].eq("unknown").all():
            st.info("Xist and the Y-chromosome genes were not found in the count table, so the sex can't be checked. Either the table has gene IDs without symbols, or these chromosomes are not in it (the Integrate example has chromosome 11 only).")
            return
        ui.figure(ws, "qc_sex", P.sex_plot(tbl), lambda: S.sex_plot(tbl), section=SECTION, title="Male or Female check",
                  caption="Females express Xist; males express Y-chromosome genes (Ddx3y, Kdm5d, Uty, Eif2s3y…). "
                          "A sample on the wrong side of its group can mean a sample swap.")
        if "mismatch" in tbl and tbl["mismatch"].any():
            st.warning("Predicted sex differs from the sample sheet for: " + ", ".join(tbl.index[tbl["mismatch"]]))
        elif "sample_sheet" not in tbl:
            st.caption("Add a column named 'sex' to the sample sheet to check it against the prediction.")
        st.dataframe(tbl.drop(columns=["genes_used"]), width="stretch")
        st.caption("Genes used: " + tbl["genes_used"].iloc[0])


MODULE = RnaseqQC(
    id="rnaseq_qc",
    name="Quality control",
    category="Bulk RNA-seq",
    description="Reads, detected genes, % mitochondrial and rRNA; outlier flags and leaving samples out; PCA with "
                "scree plot, loadings and batch-corrected view; sample correlation; count distributions; "
                "mean–variance; male or female check.",
    icon=":material/scatter_plot:",
    requires=("counts",),
    order=10,
)
