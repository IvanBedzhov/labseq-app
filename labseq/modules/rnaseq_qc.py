"""Sample QC: reads per sample, PCA and sample correlation."""

from __future__ import annotations

import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import qc
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Quality control"


def transformed(ws: Workspace, min_count: int, method: str):
    """Filtered + transformed matrix, cached in the workspace."""
    key = f"qc_{method}_{min_count}_{id(ws.counts)}"
    if key not in ws.cache:
        counts = qc.filter_low_counts(ws.counts.counts, min_count)
        with st.spinner("Normalising counts…"):
            ws.cache[key] = qc.vst(counts) if method == "vst" else qc.log_normalized(counts)
    return ws.cache[key]


class RnaseqQC(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Quality control")
        if not ui.needs(ws, self):
            return
        counts = ws.counts.counts
        samples = ws.samples
        factors = ws.factor_columns()

        stats = qc.library_stats(counts)
        st.subheader("Reads per sample")
        color_lib = st.selectbox("Colour by", [None, *factors], key="qc_lib_color",
                                 format_func=lambda x: "—" if x is None else x)
        groups = samples[color_lib] if (samples is not None and color_lib) else None
        ui.figure(ws, "qc_libsize", P.library_sizes(stats, groups), lambda: S.library_sizes(stats, groups),
                  section=SECTION, title="Reads per sample")
        low = stats[stats["total_reads"] < 0.3 * stats["total_reads"].median()]
        if len(low):
            st.warning("Low read count compared with the other samples: " + ", ".join(low.index))
        with st.expander("Table"):
            st.dataframe(stats.style.format({"total_reads": "{:,.0f}", "genes_detected": "{:,}",
                                             "size_factor": "{:.2f}"}), width="stretch")
            ui.table_download(stats, "library_stats", "qc_lib")

        st.subheader("Sample similarity (PCA)")
        with st.container(border=True):
            c = st.columns(4)
            method = c[0].selectbox("Transform", ["vst", "log2"], key="qc_method",
                                    format_func=lambda m: {"vst": "Variance-stabilised (VST)",
                                                           "log2": "log2 normalised counts"}[m])
            n_top = c[1].select_slider("Most variable genes", [250, 500, 1000, 2000, 5000], value=500, key="qc_ntop")
            color_by = c[2].selectbox("Colour by", [None, *factors], index=1 if factors else 0, key="qc_color",
                                      format_func=lambda x: "—" if x is None else x)
            shape_by = c[3].selectbox("Shape by", [None, *factors], key="qc_shape",
                                      format_func=lambda x: "—" if x is None else x)
            c2 = st.columns(4)
            min_count = c2[0].number_input("Min. reads per gene", 0, 1000, 10, key="qc_mincount")
            pcs = [f"PC{i}" for i in range(1, 6)]
            px_ = c2[1].selectbox("X axis", pcs, 0, key="qc_px")
            py_ = c2[2].selectbox("Y axis", pcs, 1, key="qc_py")
            label = c2[3].toggle("Label samples", key="qc_label")

        values = transformed(ws, int(min_count), method)
        res = qc.pca(values, n_top=n_top)
        if px_ not in res.scores or py_ not in res.scores:
            px_, py_ = "PC1", "PC2"
        ui.figure(ws, "qc_pca", P.pca(res.scores, res.variance_ratio, samples, color_by, shape_by, px_, py_, label),
                  lambda: S.pca(res.scores, res.variance_ratio, samples, color_by, shape_by, px_, py_, label),
                  section=SECTION, title="PCA",
                  caption=f"{len(values):,} genes after filtering; PCA on the {min(n_top, len(values))} most variable.")

        st.subheader("Sample correlation")
        corr = qc.sample_correlation(values)
        ui.figure(ws, "qc_corr", P.correlation_heatmap(corr), lambda: S.correlation_heatmap(corr),
                  section=SECTION, title="Sample correlation",
                  caption="Pearson correlation on the 1,000 most variable genes, clustered.")


MODULE = RnaseqQC(
    id="rnaseq_qc",
    name="Quality control",
    category="Bulk RNA-seq",
    description="Reads per sample, PCA and sample-to-sample correlation to spot outliers and batch effects.",
    icon=":material/scatter_plot:",
    requires=("counts",),
    order=10,
)
