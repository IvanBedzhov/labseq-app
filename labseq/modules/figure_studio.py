"""Figure studio: pick a figure, tune how it looks, and combine figures into panels A, B, C…

Replaces the separate *Figure style* and *Figure builder* pages. Settings either apply to one kind of
plot (all volcano plots, all heatmaps…) or to every figure (journal width, font, group colours).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import static_plots as S
from labseq import style as ST
from labseq import ui
from labseq.core.registry import Module
from labseq.core.workspace import ReportItem, Workspace


def _swatches(colors: list[str]) -> str:
    return "".join(f"<span style='display:inline-block;width:22px;height:14px;background:{c};"
                   f"margin-right:2px;border-radius:2px'></span>" for c in colors)


def preview_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A small made-up DE table and expression matrix to preview the style without data."""
    rng = np.random.default_rng(7)
    n = 1500
    lfc = rng.normal(0, 1.2, n)
    p = np.clip(np.exp(-np.abs(lfc) * rng.uniform(1, 6, n)), 1e-30, 1)
    t = pd.DataFrame({"gene_name": [f"Gene{i}" for i in range(n)], "baseMean": rng.lognormal(5, 1.5, n),
                      "log2FoldChange": lfc, "pvalue": p, "padj": np.clip(p * 15, 0, 1)},
                     index=[f"g{i}" for i in range(n)])
    samples = pd.DataFrame({"condition": ["Control"] * 3 + ["Treated"] * 3}, index=[f"S{i}" for i in range(1, 7)])
    expr = pd.DataFrame(rng.lognormal(5, 0.6, (n, 6)), index=t.index, columns=samples.index)
    return t, samples, expr


def examples() -> dict[str, ReportItem]:
    """Figures to try the settings on before any data is loaded."""
    t, samples, expr = preview_data()
    ids = list(t.index[:4])
    return {
        "_ex_volcano": ReportItem("Example", "Example: volcano plot", None,
                                  lambda: S.volcano(t, title="Treated vs Control", n_labels=8), kind="volcano"),
        "_ex_gene": ReportItem("Example", "Example: gene plots", None,
                               lambda: S.gene_panel(expr, ids, t["gene_name"], samples, "condition", ncols=4),
                               kind="gene"),
    }


def _set_group(ws: Workspace, level: str, key: str) -> None:
    ws.style.set_group_color(level, st.session_state[key])


def _set_journal(ws: Workspace, key: str) -> None:
    ws.style.journal = st.session_state[key]
    ws.style.apply_journal()


class FigureStudio(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Figure studio")
        st.write("Pick a figure, then change how it looks. Settings apply to the app, to every SVG / PDF / PNG / "
                 "TIFF export and to figures already in the report. Below, combine figures into one "
                 "multi-panel figure.")
        report = {k: it for k, it in ws.report.items() if it.static is not None}
        items = {**report, **examples()}
        keys = list(items)
        last = ws.ui.get("studio_fig")
        if last not in items:
            last = keys[0]
        pick = st.selectbox("Figure", keys, index=keys.index(last), key="studio_pick",
                            format_func=lambda k: items[k].title + (f"  ·  {items[k].section}"
                                                                    if items[k].section and k in report else ""),
                            help="Figures you added to the report (Add to report under any plot), and two examples.")
        ws.ui["studio_fig"] = pick
        item = items[pick]
        if not report:
            st.caption("Only the two examples are here so far. Press **Add to report** under a plot on any analysis "
                       "page (QC, Differential expression, Enrichment…) to bring your own figures here; the "
                       "examples themselves can't be added.")

        left, right = st.columns([5, 6], gap="large")
        with left:
            kind = item.kind or None
            tabs = st.tabs([f"This plot ({ST.PLOT_KINDS.get(kind, 'figure')})" if kind else "This plot",
                            "All figures", "Group colours"])
            with tabs[0]:
                if kind:
                    ui.appearance_controls(ws, kind, f"studio_{kind}")
                else:
                    st.caption("This figure has no settings of its own; use All figures.")
            with tabs[1]:
                self._global(ws)
            with tabs[2]:
                self._groups(ws)
        with right:
            st.markdown("**Preview of the export**")
            if pick in report:
                st.caption(f"Data and options as they were when added ({item.added:%d %b, %H:%M}); colours, fonts and "
                           "sizes follow the settings here. To bring in later changes, press **Update in report** "
                           "under the plot.")
            try:
                st.image(S.to_bytes(item.static(), "png", dpi=110), width="stretch")
            except Exception as e:  # noqa: BLE001 - a broken figure must not break the page
                st.error(f"Could not draw this figure: {e}")
            cols = st.columns(4)
            for col, (fmt, mime) in zip(cols, ui.FIGURE_FORMATS, strict=True):
                col.download_button(fmt.upper(), data=lambda f=fmt: S.to_bytes(item.static(), f),
                                    file_name=f"{ui.slug(item.title)}.{fmt}", mime=mime, key=f"studio_dl_{fmt}",
                                    icon=":material/download:", width="stretch")
            s = ws.style
            w = s.width_mm
            st.caption(f"{'Width ' + format(w, 'g') + ' mm' if w else 'Natural size'}, {s.export_font_size:g} pt "
                       f"{s.font}, {s.dpi} dpi for PNG / TIFF. SVG and PDF keep text editable.")

        st.divider()
        self._panels(ws, report, pick)

    # ------------------------------------------------------------- all figures
    def _global(self, ws: Workspace) -> None:
        s = ws.style
        st.markdown("**Plot theme presets**")
        cols = st.columns(len(ST.PLOT_PRESETS))
        for col, name in zip(cols, ST.PLOT_PRESETS, strict=True):
            if col.button(name, key=f"sty_preset_{ui.slug(name)}", help=ST.PRESET_HELP[name], width="stretch"):
                s.apply_preset(name)
                st.toast(f"{name} preset applied. Every setting below can still be changed.",
                         icon=":material/style:")
                st.rerun()
        k = "sty_lines"
        ui._sync(k, float(s.line_scale))
        c = st.columns(2)
        c[0].slider("Line and axis width", 0.5, 3.0, step=0.1, key=k, on_change=ui._set_kind,
                    args=(ws, None, "line_scale", k))
        k = "sty_bg"
        ui._sync(k, s.background == "dark")
        c[1].toggle("Dark background (slides)", key=k, on_change=ui._set_kind,
                    args=(ws, None, "background", k, lambda v: "dark" if v else "white"),
                    help="Plots and exports on a dark background, for dark slide decks.")
        ui.appearance_controls(ws, None, "studio_all")
        st.markdown("**Size and resolution**")
        k = "sty_journal"
        ui._sync(k, s.journal)
        st.selectbox("Journal / output width", list(ST.JOURNALS), key=k, on_change=_set_journal, args=(ws, k),
                     help="Exports are made exactly this wide; height follows each plot's shape.")
        c = st.columns(2)
        k = "sty_font"
        ui._sync(k, s.font if s.font in ST.FONTS else ST.FONTS[0])
        c[0].selectbox("Font", ST.FONTS, key=k, on_change=ui._set_kind, args=(ws, None, "font", k),
                       help="Arial or Helvetica for most journals. If the font is not installed, exports use a "
                            "similar one.")
        k = "sty_width"
        ui._sync(k, float(s.custom_width_mm))
        c[1].number_input("Custom width (mm, 0 = preset)", 0.0, 400.0, step=1.0, key=k, on_change=ui._set_kind,
                          args=(ws, None, "custom_width_mm", k))
        k = "sty_dpi"
        ui._sync(k, int(s.dpi))
        st.select_slider("PNG / TIFF resolution (dpi)", [150, 300, 600, 1200], key=k, on_change=ui._set_kind,
                         args=(ws, None, "dpi", k))

    # ------------------------------------------------------------ group colours
    def _groups(self, ws: Workspace) -> None:
        s = ws.style
        st.markdown(_swatches(s.colors), unsafe_allow_html=True)
        st.caption(f"Palette: {s.palette} (change it under All figures). Each group keeps its colour in every "
                   "plot. Pick a colour to override the palette for one group.")
        levels = ws.factor_levels() if ws.samples is not None else []
        if not levels:
            st.caption("Load data with a sample sheet to set a colour for each group (e.g. WT always grey).")
            return
        ver = ws.ui.get("grp_ver", 0)
        for col_name in ws.factor_columns():
            vals = sorted(v for v in ws.samples[col_name].astype(str).unique() if v not in ("", "nan"))
            st.markdown(f"**{col_name}**")
            cols = st.columns(6)
            for i, lvl in enumerate(vals):
                k = f"sty_grp_{ver}_{ui.slug(s.palette)}_{ui.slug(col_name)}_{lvl}"
                ui._sync(k, s.color_for(lvl))
                cols[i % 6].color_picker(lvl, key=k, on_change=_set_group, args=(ws, lvl, k))
        if st.button("Reset group colours to the palette", key="sty_reset", icon=":material/restart_alt:",
                     disabled=not s.group_colors):
            s.reset_group_colors(levels)
            ws.ui["grp_ver"] = ver + 1
            st.rerun()

    # ------------------------------------------------------------------ panels
    def _panels(self, ws: Workspace, report: dict[str, ReportItem], current: str) -> None:
        st.subheader("Combine figures into one")
        if not report:
            st.info("Add figures to the report first (Add to report under any plot).", icon=":material/info:")
            return
        default = [current] if current in report else list(report)[:1]
        picked = st.multiselect("Panels, in order", list(report), format_func=lambda k: report[k].title,
                                default=default, key="fb_items")
        if not picked:
            return
        s = ws.style
        n = len(picked)
        c = st.columns(5)
        ncols = c[0].number_input("Columns", 1, 4, min(2, n), key=f"fb_cols_{min(n, 2)}")
        width = c[1].number_input("Width (mm)", 40.0, 400.0, float(s.width_mm or 183), 1.0, key="fb_width",
                                  help="Nature 183 mm, Cell 174 mm for a full page width.")
        row_h = c[2].number_input("Row height (mm)", 20.0, 300.0,
                                  float(round(float(width) / max(int(ncols), 1) * 0.85)), 1.0, key="fb_rowh")
        # one figure: no letter by default; several: A, B, C
        letters = c[3].selectbox("Panel letters", ["A, B, C", "a, b, c", "None"], index=2 if n == 1 else 0,
                                 key=f"fb_letters_{'one' if n == 1 else 'many'}")
        fmt = c[4].selectbox("Format", ["svg", "pdf", "png", "tiff"], key="fb_fmt")

        def build():
            return S.compose([report[k].static for k in picked], int(ncols), float(width), float(row_h),
                             letters != "None", "a" if letters.startswith("a") else "A")

        with st.spinner("Drawing…"):
            try:
                st.image(S.to_bytes(build(), "png", dpi=110), caption="Preview")
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not draw the combined figure: {e}")
                return
        c = st.columns([2, 2, 3])
        c[0].download_button(f"Download {fmt.upper()}", data=lambda: S.to_bytes(build(), fmt),
                             file_name=f"{ui.slug(ws.project_name)}_figure.{fmt}", icon=":material/download:",
                             type="primary", key="fb_download", width="stretch")
        key = "fb_combined_" + ui.slug("_".join(picked))[:60]
        old = ws.report.get(key)
        if c[1].button("Update in report" if old else "Add to report", key="fb_report", width="stretch",
                       icon=":material/sync:" if old else ":material/add:",
                       help="Adds this multi-panel figure to the HTML / PDF report as one figure."):
            statics = [report[k].static for k in picked]
            n_cols, w, h, lab = int(ncols), float(width), float(row_h), letters

            def combined():
                return S.compose(statics, n_cols, w, h, lab != "None", "a" if lab.startswith("a") else "A")

            ws.add_to_report(key, ReportItem("Figures", "Combined figure: " + ", ".join(report[k].title
                                                                                       for k in picked)[:120],
                                             None, combined))
            st.toast("Added to the report.", icon=":material/check:")
            st.rerun()


MODULE = FigureStudio(
    id="figure_studio",
    name="Figure studio",
    category="Output",
    description="Pick any figure and change its colours, sizes, fonts and legend; journal widths (Nature, Cell, "
                "Science); a colour per group; combine figures into panels A, B, C as editable SVG / PDF.",
    icon=":material/palette:",
    order=1,
)
