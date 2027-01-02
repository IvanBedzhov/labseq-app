"""Shared Streamlit widgets used by modules."""

from __future__ import annotations

import io
import itertools
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from labseq import settings
from labseq.core.registry import DATA_KINDS, Module
from labseq.core.workspace import ReportItem, Workspace


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "figure"


def needs(ws: Workspace, module: Module) -> bool:
    """Show what is missing before a module can run. Returns True when ready."""
    missing = module.missing(ws)
    if not missing:
        return True
    note("This step needs " + " and ".join(DATA_KINDS.get(k, k) for k in missing) + " first.")
    return False


PAGES: dict[str, Any] = {}  # module id -> st.Page, filled by the app (for "open in…" buttons)


def open_page(module_id: str, **state: Any) -> None:
    """Switch to another page, optionally setting some of its widgets first."""
    for k, v in state.items():
        st.session_state[k] = v
    page = PAGES.get(module_id)
    if page is not None:
        st.switch_page(page)


# Pages a message can point to: words in the message -> page. "Import page" means the current assay's.
_POINTERS = (
    (r"chromatin Import page|Import peaks|Load a ChIP-seq", "chrom_import"),
    (r"Open data page|Open \.h5ad", "sc_import"),
    (r"Import data|Load RNA-seq|RNA-seq counts", "import"),
    (r"Import methylation|Load DNA methylation|methylation calls first", "meth_import"),
    (r"Import page", ""),
    (r"Differential expression", "rnaseq_de"),
    (r"Differential peaks\)|Differential peaks page|differential peaks \(", "chrom_diff"),
    (r"\(Differential methylation\)|differential methylation test", "meth_diff"),
    (r"Motifs page", "chrom_motifs"),
    (r"Gene lists page|\(Gene lists", "gene_lists"),
)
_GO_LABEL = {"sc_import": "Open single-cell data", "import": "Import RNA-seq data", "chrom_import": "Import peaks & signal", "meth_import": "Import methylation",
             "rnaseq_de": "Differential expression", "chrom_diff": "Differential peaks",
             "meth_diff": "Differential methylation", "chrom_motifs": "Motifs", "gene_lists": "Gene lists"}
_GO_ASSAY = {"sc_import": "scrna", "import": "rna", "rnaseq_de": "rna", "meth_import": "meth", "meth_diff": "meth"}


def pointers(message: str, ws: Workspace | None) -> list[str]:
    """The pages a message sends the reader to, in the order the steps are done (at most two). A page whose job is
    done already (data loaded) is left out, and so is a later step that cannot run before the import."""
    out: list[str] = []
    for pat, page in _POINTERS:
        if re.search(pat, message):
            page = page or {"rna": "import", "meth": "meth_import", "scrna": "sc_import"}.get(getattr(ws, "assay", "rna"), "chrom_import")
            if page not in out:
                out.append(page)
    now = st.session_state.get("_page_now")
    if "import" in out and "rnaseq_de" in out:
        out.remove("import" if ws is not None and ws.counts is not None else "rnaseq_de")
    return [p for p in out if p != now][:2]


def go_to(page: str, ws: Workspace | None = None) -> None:
    """Open a page, switching the assay first when it belongs to another one."""
    if page in PAGES or ws is None:
        open_page(page)
        return
    assay = _GO_ASSAY.get(page)
    if assay is None:  # a chromatin page: the assay of a loaded dataset, else ChIP-seq
        assay = next((cd.assay for cd in ws.chrom.values() if cd.assay in ("chip", "cutrun", "atac")), "chip")
    st.session_state["_assay"] = assay
    st.session_state["_open_page"] = page
    st.rerun()


def go_buttons(message: str) -> None:
    """Buttons to the pages named in a message, so that nobody has to look for them in the sidebar."""
    import zlib

    from streamlit.errors import StreamlitDuplicateElementKey

    ws = st.session_state.get("_ws_now")
    pages = pointers(message, ws)
    if not pages or not PAGES:
        return
    with st.container(horizontal=True):
        for p in pages:
            icon = ":material/upload_file:" if p.endswith("import") else ":material/arrow_forward:"
            try:
                hit = st.button(_GO_LABEL[p], key=f"goto_{p}_{zlib.crc32(message.encode()):x}", icon=icon)
            except StreamlitDuplicateElementKey:  # the same message is already on the page, with its button
                continue
            if hit:
                go_to(p, ws)


def note(message: str) -> None:
    """A plain note (nothing to show yet, and what to do about it), with buttons to the pages it names."""
    st.info(message, icon=":material/info:")
    go_buttons(message)


FIGURE_FORMATS = (("svg", "image/svg+xml"), ("pdf", "application/pdf"), ("png", "image/png"),
                  ("tiff", "image/tiff"))  # all formats (Figure studio); TIFF only there, for journals that ask
PLOT_FORMATS = (("png", "image/png", "PNG picture (slides, documents)"),
                ("svg", "image/svg+xml", "SVG: editable vector (Illustrator, Inkscape)"),
                ("pdf", "application/pdf", "PDF: vector, text stays editable"))

# One matching set of file icons for the export buttons (Material has none): a page with a folded corner and a
# picture (PNG), a pen (SVG, editable vector) or the letters PDF. Drawn as CSS masks so they take the text colour.
_FILE = ("<path d='M6 2.5h8l5.5 5.5v12a1.5 1.5 0 0 1-1.5 1.5H6A1.5 1.5 0 0 1 4.5 20V4A1.5 1.5 0 0 1 6 2.5z' "
         "fill='none' stroke='black' stroke-width='1.6' stroke-linejoin='round'/>"
         "<path d='M14 2.5V8h5.5' fill='none' stroke='black' stroke-width='1.6' stroke-linejoin='round'/>")
FILE_ICONS = {
    "png": _FILE + "<circle cx='9.3' cy='11.2' r='1.4'/><path d='M7 18.5l3.2-3.8 1.9 2.1 2.4-3.3 3 5z'/>",
    "svg": _FILE + "<path d='M8.2 18.6l.7-2.9 5.6-5.6 2.2 2.2-5.6 5.6z'/><path d='M15.2 9.4l1.1-1.1 2.2 2.2-1.1 1.1z'/>",
    "pdf": _FILE + "<text x='12' y='18.2' text-anchor='middle' font-family='Arial,Helvetica,sans-serif' "
                   "font-weight='700' font-size='6.4'>PDF</text>",
}


def _icon_url(body: str) -> str:
    from urllib.parse import quote

    return "url(\"data:image/svg+xml," + quote(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>{body}</svg>") + "\")"


def file_icon_css() -> str:
    """CSS that puts the file icons on every export button (keys dl_png_*, dl_svg_*, dl_pdf_*, fs_png_*...)."""
    rules = []
    for fmt, body in FILE_ICONS.items():
        rules.append(f'div[class*="st-key-dl_{fmt}_"] button::before, div[class*="st-key-fsdl_{fmt}"] button::before '
                     f'{{ content: ""; display: inline-block; width: 1.25rem; height: 1.25rem; margin-right: .3rem; '
                     f'flex: none; background-color: currentColor; -webkit-mask: {_icon_url(body)} center / contain '
                     f'no-repeat; mask: {_icon_url(body)} center / contain no-repeat; }}')
    rules.append('div[class*="st-key-dl_"] button { padding-left: .4rem; padding-right: .4rem; }')
    return "\n".join(rules)


# Main section tabs as large, button-like tabs with icons (wet-lab users missed the small default tabs)
TAB_ICONS = {
    "Trends": "timeline", "Volcano": "scatter_plot", "MA plot": "show_chart", "Heatmap": "grid_on",
    "Gene table": "table_rows", "Gene plots": "bar_chart", "Diagnostics": "troubleshoot",
    "Samples & outliers": "person_search", "PCA": "scatter_plot", "Correlation": "grid_on",
    "Counts & variance": "stacked_bar_chart", "Male or Female check": "wc", "Overlaps (UpSet / Venn)": "join",
    "Fold change vs fold change": "compare_arrows", "Across comparisons": "view_column",
    "Enrichment across comparisons": "hub", "Interaction test": "call_split", "Network": "hub",
    "Modules and traits": "grid_on", "Module explorer": "travel_explore", "Upload files": "upload_file",
    "Your .h5ad": "upload_file", "Another .h5ad": "upload_file", "Your file": "upload_file", "Another file": "upload_file", "Open now": "check_circle", "One gene": "genetics", "Several genes": "bubble_chart", "Two genes together": "join",
    "Is the gene lost?": "rule", "Which genes change?": "scatter_plot", "One cell type": "category", "All cell types at once": "grid_on",
    "All tables": "table_rows", "Cell cycle": "cached", "Ready-made scores": "menu_book", "My genes": "edit_note",
    "My bulk result": "science", "Folder on this computer": "folder_open", "Example data": "science",
}


def tabs(names: list[str], key: str | None = None) -> list:
    """``st.tabs`` with an icon in front of each known section name (styled large by :func:`tab_css`). With a
    ``key`` the open tab is remembered when a button inside it reruns the page."""
    labels = [f":material/{TAB_ICONS[n]}: {n}" if n in TAB_ICONS else n for n in names]
    if key:
        return st.tabs(labels, key=key)
    return st.tabs(labels)


def text_on(colour: str) -> str:
    """Black or white, whichever reads better on ``colour`` (a #rrggbb hex)."""
    try:
        r, g, b = (int(colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return "#ffffff"
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111111" if lum > 0.5 else "#ffffff"


def label_box(key: str, label: str = "Also label (symbols)", target=None) -> None:
    """A larger, resizable box for gene symbols to label (commas, spaces or one per line)."""
    (target or st).text_area(label, key=key, height=96, placeholder="e.g. Actb, Gapdh, Sox2",
                             help="Symbols separated by commas, spaces or new lines. Drag the corner to make the "
                                  "box bigger. Or pick points in the plot and press 'Label these', or click genes "
                                  "in the table under the plot.")


def tab_css(primary: str, panel: str, text: str) -> None:
    """Make tabs look like large buttons: bigger bold labels, a filled panel, the selected one in the accent."""
    st.html(f"""<style>
div[data-testid="stTabs"] [role="tablist"] {{ gap: .45rem; flex-wrap: wrap; padding-bottom: .4rem; }}
div[data-testid="stTabs"] [data-testid="stTab"] {{
  background: {panel}; border-radius: .6rem; padding: .55rem 1.1rem; height: auto;
  border: 1px solid transparent; transition: border-color .15s; }}
div[data-testid="stTabs"] [data-testid="stTab"] p {{ font-size: 1.08rem; font-weight: 600; }}
div[data-testid="stTabs"] [data-testid="stTab"] p span[role="img"] {{ font-size: 1.25rem; margin-right: .15rem; }}
div[data-testid="stTabs"] [data-testid="stTab"]:hover {{ border-color: {primary}; }}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {{ background: {primary}; }}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {{ color: {text}; }}
div[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none; }}
div[data-testid="stTextArea"] textarea {{ resize: vertical; min-height: 4.5rem; }}
[data-testid="stSidebarNavViewButton"], [data-testid="stSidebarNavViewButton"] * {{ color: {primary} !important;
  font-weight: 700; }}
div[data-testid="stToast"] {{ background: #26262b !important; color: #ffffff !important;
  box-shadow: 0 6px 22px rgba(0,0,0,.35) !important; border: 1px solid #3a3a40 !important; }}
div[data-testid="stToast"] *:not(button):not(svg):not(path) {{ color: #ffffff !important; }}
div[data-testid="stToast"] button svg, div[data-testid="stToast"] button {{ color: #d0d0d4 !important;
  fill: #d0d0d4 !important; }}
div[class*="st-key-{STOP_KEY}"] button {{ background: #d64545 !important; border-color: #b83232 !important; }}
div[class*="st-key-{STOP_KEY}"] button:hover {{ background: #b83232 !important; }}
div[class*="st-key-{STOP_KEY}"] button * {{ color: #ffffff !important; }}
div[class*="st-key-genesuggest_"] {{ display: none; }}
{file_icon_css()}
</style>""")


def panel_css(primary: str, panel_accent: str | None = None) -> None:
    """Themes with a dark side panel on a white page: the selected page in the panel's accent, popovers opened from
    the panel (Project, Views, Appearance...) white like the page, accent fills with readable (black or white) text
    and a dark outline, dark hover on large buttons."""
    on = text_on(primary)
    pa = panel_accent or primary
    pa_on = text_on(pa)
    ink = "#1c1c1e"
    pop = 'div[data-testid="stPopoverBody"]'
    seg = 'button[data-variant="segmented_control"]'
    st.html(f"""<style>
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {pa}; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: {pa_on} !important; }}
{pop} {{ background: #ffffff !important; color: {ink} !important; border: 1px solid #d9d9dc !important; }}
{pop} p, {pop} label, {pop} span, {pop} small, {pop} li, {pop} h1, {pop} h2, {pop} h3, {pop} h4,
{pop} div[data-testid="stCaptionContainer"], {pop} div[data-testid="stMarkdownContainer"] {{ color: {ink}; }}
div[data-testid="stCaptionContainer"] p {{ color: #4a4a4f; }}
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {{ color: #c4c4c8; }}
{pop} div[data-testid="stCaptionContainer"], {pop} div[data-testid="stCaptionContainer"] p {{ color: #3a3a3e !important;
  opacity: 1 !important; }}
{pop} button[data-testid="stBaseButton-primary"] {{ background: {primary} !important; }}
{pop} div[data-baseweb="input"], {pop} div[data-baseweb="base-input"], {pop} div[data-baseweb="select"] > div,
{pop} input, {pop} textarea, {pop} div[data-baseweb="textarea"] {{ background: #ffffff !important;
  color: {ink} !important; border-color: #d9d9dc !important; }}
{pop} div[data-baseweb="input"], {pop} div[data-baseweb="base-input"], {pop} [data-testid="stTextInputRootElement"],
{pop} [data-testid="stNumberInputContainer"] {{ border-width: 1px !important; border-color: #d9d9dc !important; }}
{pop} button:not([data-testid="stBaseButton-primary"]):not([data-selected="true"]),
{pop} [data-testid="stFileUploaderDropzone"] {{ border-color: #d9d9dc !important; }}
{pop} button:not([data-testid="stBaseButton-primary"]):not([data-selected="true"]) {{ background: #ffffff !important; }}
{pop} button[data-testid="stBaseButton-secondary"] {{ color: {ink} !important; }}
{pop} [data-testid="stFileUploaderDropzone"] {{ background: #f2f2f3 !important; color: {ink} !important; }}
{pop} [data-testid="stFileUploaderDropzoneInstructions"] * {{ color: #4a4a4f !important; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavViewButton"],
section[data-testid="stSidebar"] [data-testid="stSidebarNavViewButton"] * {{ color: {pa} !important; }}
{pop} hr {{ border-color: #e4e4e7; }}
{pop} div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ background: #e3f3e8 !important; }}
{pop} div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ background: #fde7e7 !important; }}
{pop} div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ background: #fff3d1 !important; }}
{pop} div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background: #e5effa !important; }}
{pop} [data-testid="stAlertContentSuccess"], {pop} [data-testid="stAlertContentSuccess"] * {{ color: #0b5d2a !important; }}
{pop} [data-testid="stAlertContentError"], {pop} [data-testid="stAlertContentError"] * {{ color: #8a1c1c !important; }}
{pop} [data-testid="stAlertContentWarning"], {pop} [data-testid="stAlertContentWarning"] * {{ color: #6b4a00 !important; }}
{pop} [data-testid="stAlertContentInfo"], {pop} [data-testid="stAlertContentInfo"] * {{ color: #0b3d6b !important; }}
{pop} div[data-testid="stExpander"] details, {pop} div[data-testid="stExpander"] summary {{ background: #ffffff;
  border-color: #d9d9dc; }}
/* accent fills: readable text and a dark outline */
{seg}[data-selected="true"], div[data-testid="stPills"] button[data-selected="true"],
button[kind="pillsActive"], button[data-testid="stBaseButton-pillsActive"] {{ background: {primary} !important;
  border: 1.5px solid {ink} !important; }}
{seg}[data-selected="true"] *, button[kind="pillsActive"] *, button[data-testid="stBaseButton-pillsActive"] *
  {{ color: {on} !important; }}
span[data-baseweb="tag"] {{ background: {primary} !important; border: 1px solid {ink} !important; }}
span[data-baseweb="tag"] * {{ color: {on} !important; }}
button[data-testid="stBaseButton-primary"] {{ border: 1px solid {ink} !important; }}
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span {{ color: {on} !important; }}
/* large tab buttons: dark hover, selected one outlined */
div[data-testid="stTabs"] [data-testid="stTab"]:hover {{ border-color: {ink} !important; }}
div[data-testid="stTabs"] [data-testid="stTab"]:hover p, div[data-testid="stTabs"] [data-testid="stTab"]:hover span
  {{ color: {ink} !important; }}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {{ border: 1.5px solid {ink} !important; }}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] span {{ color: {on} !important; }}
/* slider value labels: dark text instead of the accent */
div[data-testid="stSliderThumbValue"], div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] {{ color: {ink} !important; font-weight: 600; }}
/* hover on the page's large buttons and links: dark, not a pale accent */
section.main button:not([data-testid="stBaseButton-primary"]):hover,
div[data-testid="stMain"] button:not([data-testid="stBaseButton-primary"]):not([data-selected="true"]):hover,
div[data-testid="stMain"] a[data-testid="stPageLink-NavLink"]:hover {{ border-color: {ink} !important;
  background: #f2f2f3 !important; }}
div[data-testid="stMain"] button:not([data-testid="stBaseButton-primary"]):not([data-selected="true"]):hover *,
div[data-testid="stMain"] a[data-testid="stPageLink-NavLink"]:hover * {{ color: {ink} !important; }}
</style>""")


def problem(message: Any, details: str = "", what: str = "This step could not be completed") -> None:
    """Show a limitation or error as a plain note (what happened, what to change), details folded away."""
    import traceback

    if isinstance(message, BaseException):
        from labseq.plots import friendly

        details = details or "".join(traceback.format_exception(message))[-4000:]
        message = friendly(message)
    st.warning(f"**{what}.** {message}", icon=":material/info:")
    if not details:
        go_buttons(str(message))
    if details:  # kept for Help > Report a problem
        errs = st.session_state.setdefault("recent_errors", [])
        errs.append(f"{what}: {message}\n{details[-1500:]}")
        del errs[:-5]
        with st.expander("Technical details (for reporting a problem)", icon=":material/code:"):
            st.code(details, language=None)


def figure_kind(fig: Any) -> str | None:
    """The plot kind a figure was drawn as (set by :func:`labseq.style.styled`)."""
    try:
        meta = fig.layout.meta
        return meta.get("kind") if isinstance(meta, dict) else None
    except AttributeError:
        return None


def how_to_read(text: str) -> None:
    """The line under a plot that explains it, the same on every page."""
    st.caption(f"**How to read this:** {text}")


def figure(ws: Workspace, key: str, fig: Any, static: Callable[[], Any] | None = None,
           section: str = "", title: str = "", caption: str = "", select: bool = False,
           kind: str | None = None, more: Callable[[], None] | None = None, narrow: bool = False, how: str = "") -> Any:
    """Show an interactive figure with download (SVG/PDF/PNG/TIFF), appearance and 'add to report' controls.
    ``more`` draws further controls at the top of the palette menu; ``narrow`` puts the buttons in two rows (plots side by side).

    With ``select=True`` points can be picked by click, box or lasso; the selection event is returned
    (see :func:`labseq.plots.selected_gene_ids`).

    ``how`` is the "How to read this" line under the plot: what one dot, bar, line, size and colour stands for, then what to conclude or
    not, in one to three short sentences. Use it instead of ``caption``, so that a plot has one explanation. It goes into the report too.
    """
    meta = getattr(getattr(fig, "layout", None), "meta", None)
    if isinstance(meta, dict) and meta.get("error"):
        problem(meta["error"], meta.get("details", ""), what=f"'{title or key}' could not be drawn")
        return None
    name = slug(title or key)
    kind = kind or figure_kind(fig)
    from labseq import plots as _P

    _P.tidy_axes(fig)
    config = {"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": name}}
    # theme=None: the figure's own colours (set from the app theme in labseq.plots), not Streamlit's
    if select:
        event = st.plotly_chart(fig, key=f"plot_{key}", config=config, on_select="rerun", theme=None,
                                selection_mode=("points", "box", "lasso"))
    else:
        event = None
        st.plotly_chart(fig, key=f"plot_{key}", config=config, theme=None)
    if how:
        how_to_read(how)
    if caption:
        st.caption(caption)
    caption = " ".join(x for x in (f"How to read this: {how}" if how else "", caption) if x)
    if narrow:
        a, b = st.columns([1.25, 1.2, 1.25, 1], gap="xsmall"), st.columns([1.5, 1], gap="xsmall")
        cols = [a[0], a[1], a[2], b[0], a[3], b[1]]
    else:
        cols = st.columns([1.25, 1.2, 1.25, 2.7, 1, 1.8], gap="xsmall")
    if static is not None:
        from labseq.static_plots import to_bytes

        for col, (fmt, mime, tip) in zip(cols[:3], PLOT_FORMATS, strict=True):
            col.download_button(fmt.upper(), data=lambda f=fmt: to_bytes(static(), f), file_name=f"{name}.{fmt}",
                                mime=mime, key=f"dl_{fmt}_{key}", width="stretch",
                                help=tip + ". Uses the settings in the Figure studio (TIFF is there too).")
    old = ws.report.get(key)
    if cols[3].button("Update in report" if old else "Add to report", key=f"rep_{key}",
                      icon=":material/sync:" if old else ":material/add:", width="stretch",
                      help=(f"In the report since {old.added:%H:%M}, as it looked then. Press to replace it with the "
                            "figure as it is now (data and options)." if old else
                            "Also makes the figure available in the Figure studio.")):
        ws.add_to_report(key, ReportItem(section=section, title=title or key, figure=fig, static=static,
                                         text=caption, kind=kind or ""))
        st.rerun()
    if kind:
        with cols[4].popover("", icon=":material/palette:", width="stretch", help="Appearance: colours, sizes, "
                             "fonts of this kind of plot" + (", print size, plot data" if more else "")):
            if more is not None:
                more()
            appearance_controls(ws, kind, f"ap_{key}")
    make = st.session_state.get(_CODE_KEY)
    if make is not None:
        code_buttons(f"fig_{key}", make, cols[5], labels=True)
    elif fig is not None and getattr(fig, "data", None):
        def make_plot(f=fig, t=title or key):  # no analysis code here: code that redraws the plot from its numbers
            from labseq import codegen

            return codegen.from_figure(f, t)

        code_buttons(f"plot_{key}", make_plot, cols[5], labels=True, help=PLOT_CODE_HELP)
    return event


# --------------------------------------------------------------------------- show code (transparency)

_CODE_KEY = "_analysis_code"
CODE_HELP = ("The Python and R code that reproduces this analysis, with the exact settings and data of this run. "
             "In the window, 'Explain each step' adds plain-language comments, tool versions and references.")


def analysis_code(key: str, make: Callable[[], Any]) -> None:
    """A 'Code' button for the analysis shown below; plots of it get one too.

    ``make`` returns a :class:`labseq.codegen.Script`; it runs only when a button is pressed."""
    st.session_state[_CODE_KEY] = make
    code_buttons(key, make, st.columns([1, 5])[0], labels=True)


def end_analysis_code() -> None:
    """Plots after this point belong to no analysis (no code buttons under them)."""
    st.session_state.pop(_CODE_KEY, None)


PLOT_CODE_HELP = ("Python and R code that redraws this plot from the numbers it shows (the numbers come with it). "
                  "How the numbers were computed is in the methods text of the page.")


def code_buttons(key: str, make: Callable[[], Any], where: Any = None, labels: bool | None = None,
                 help: str = CODE_HELP) -> None:
    """The 'Code' button that opens the code window (comments are switched on there)."""
    box = where if where is not None else st
    if box.button("Code" if labels or labels is None else "", key=f"code_{key}", icon=":material/code:",
                  width="stretch", help=help):
        st.session_state.pop(f"_cs_{key}", None)
        _code_dialog(key, make)


@st.dialog("Code that reproduces this analysis", width="large")
def _code_dialog(key: str, make: Callable[[], Any]) -> None:
    from labseq import codegen

    cache = f"_cs_{key}"
    try:
        script = st.session_state.get(cache) or make()
    except Exception as e:  # noqa: BLE001 - shown as a note
        if os.environ.get("LABSEQ_STRICT"):
            raise
        problem(e, what="The code for this analysis could not be written")
        return
    st.session_state[cache] = script
    st.markdown(f"**{script.title}**")
    prefs = settings.load()
    c0 = st.columns([5, 3, 2], vertical_alignment="bottom")
    with_comments = c0[0].toggle("Explain each step (comments, tools, versions, references)",
                                 bool(prefs.get("code_comments", False)), key=f"cd_com_{key}",
                                 on_change=lambda: settings.save(code_comments=bool(st.session_state[f"cd_com_{key}"])))
    names = list(CODE_THEMES)
    theme = prefs.get("code_theme") if prefs.get("code_theme") in CODE_THEMES else names[0]
    c0[1].selectbox("Colours", names, names.index(theme), key=f"cd_theme_{key}",
                    on_change=lambda: settings.save(code_theme=st.session_state[f"cd_theme_{key}"]),
                    help="Colour scheme of the code (remembered)")
    size = int(prefs.get("code_size", CODE_SIZE))
    sc = c0[2].columns(2, gap="small")
    if sc[0].button("A−", key=f"cd_smaller_{key}", width="stretch", help="Smaller text"):
        size = settings.save(code_size=max(9, size - 1))["code_size"]
    if sc[1].button("A+", key=f"cd_bigger_{key}", width="stretch", help="Larger text"):
        size = settings.save(code_size=min(24, size + 1))["code_size"]
    theme = st.session_state.get(f"cd_theme_{key}", theme)
    st.caption("Python uses the same libraries as the app and gives the same numbers. R is the usual Bioconductor "
               "way, for comparison: close, not identical. Download everything to get the input data too.")
    stem = codegen._stem(script.title)
    py, r = codegen.text(script.python, with_comments), codegen.text(script.r, with_comments)
    t = st.tabs(["Python", "R"])
    with t[0]:
        st.html(code_html(py, "python", theme, size), unsafe_allow_javascript=True)
    with t[1]:
        st.html(code_html(r, "r", theme, size), unsafe_allow_javascript=True)
    c = st.columns(4)
    c[0].download_button("Python", py, file_name=f"{stem}.py", mime="text/x-python", icon=":material/download:",
                         key=f"cd_py_{key}", width="stretch", on_click="ignore", help="The .py script")
    c[1].download_button("Notebook", codegen.notebook(py), file_name=f"{stem}.ipynb", mime="application/json",
                         icon=":material/download:", key=f"cd_nb_{key}", width="stretch", on_click="ignore",
                         help="A Jupyter notebook, one cell per step")
    c[2].download_button("R", r, file_name=f"{stem}.R", mime="text/plain", icon=":material/download:",
                         key=f"cd_r_{key}", width="stretch", on_click="ignore", help="The R script")
    c[3].download_button("Everything", lambda: codegen.bundle(script, with_comments), file_name=f"{stem}.zip",
                         mime="application/zip", icon=":material/folder_zip:", key=f"cd_zip_{key}",
                         width="stretch", type="primary", on_click="ignore",
                         help="Zip: Python, notebook, R and the input files of this run (" +
                         ", ".join(script.inputs) + ")")


CODE_SIZE = 13
# name shown -> pygments style; dark ones get light line numbers
CODE_THEMES = {"GitHub Light": "github-light", "VS Code Light": "vs", "Solarized Light": "solarized-light",
               "VS Code Dark+": "vscode-dark", "GitHub Dark": "github-dark", "Monokai": "monokai",
               "Solarized Dark": "solarized-dark", "Dracula": "dracula", "One Dark": "one-dark"}


def code_html(code: str, language: str, theme: str = "GitHub Light", size: int = CODE_SIZE,
              height: int = 420) -> str:
    """Code coloured with a chosen scheme and text size, in a scrolling box with a Copy button."""
    import html
    import uuid

    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name

    from labseq.codestyles import GitHubLight, VSCodeDark

    style = {"github-light": GitHubLight, "vscode-dark": VSCodeDark}.get(CODE_THEMES.get(theme, ""),
                                                                         CODE_THEMES.get(theme, "default"))
    fmt = HtmlFormatter(style=style, nowrap=True)
    body = highlight(code, get_lexer_by_name(language), fmt)
    bg = fmt.style.background_color or "#ffffff"
    dark = text_on(bg) == "#ffffff"
    ink = "#e6e6e6" if dark else "#1f2328"
    cid = "c" + uuid.uuid4().hex[:8]
    css = fmt.get_style_defs(f"#{cid} pre")
    return f"""<style>{css}
#{cid} {{ position: relative; border-radius: .5rem; border: 1px solid {"#3a3a40" if dark else "#d9d9dc"};
  background: {bg}; }}
#{cid} pre {{ margin: 0; padding: .8rem 1rem; max-height: {height}px; overflow: auto; background: {bg};
  color: {ink}; font-size: {size}px; line-height: 1.45; font-family: "Source Code Pro", Menlo, Consolas, monospace;
  white-space: pre; }}
#{cid} button {{ position: absolute; top: .4rem; right: .9rem; font-size: 12px; padding: .15rem .6rem;
  border-radius: .35rem; border: 1px solid {"#55555c" if dark else "#c9c9ce"}; background: {bg}; color: {ink};
  cursor: pointer; opacity: .85; }}
</style><div id="{cid}"><button onclick="navigator.clipboard.writeText(
document.getElementById('{cid}-src').value);this.textContent='Copied'">Copy</button>
<pre>{body}</pre><textarea id="{cid}-src" style="display:none">{html.escape(code)}</textarea></div>"""


# --------------------------------------------------------------------------- appearance

def _sync(key: str, value: Any) -> None:
    """Show the current setting in a widget (several widgets can edit the same setting).

    Set on every run, not only when it differs: a widget inside a popover is only drawn when the popover
    opens, and without a fresh value it would show (and then send back) its default.
    """
    st.session_state[key] = value


def _set_kind(ws: Workspace, kind: str | None, name: str, key: str, transform: Callable | None = None) -> None:
    v = st.session_state.get(key)
    if transform is not None:
        v = transform(v)
    if kind:
        ws.style.set_kind(kind, name, v)
    else:
        setattr(ws.style, name, v)


SAME = "Same as all figures"


def appearance_controls(ws: Workspace, kind: str | None, key: str) -> None:
    """Colours and look of one plot kind (``kind=None``: of all figures). Changes apply at once."""
    from labseq import style as ST

    eff = ws.style.for_kind(kind) if kind else ws.style
    own = ws.style.kinds.get(kind or "", {})
    scope = "these plots" if kind else "all figures"
    if kind:
        st.caption(f"Settings for **{ST.PLOT_KINDS.get(kind, kind)}** only. Everything else follows the "
                   "Figure studio.")

    unused = [n for n in ST.OVERRIDABLE if not ST.uses(kind, n)]

    def widget(fn, label, name, *args, transform=None, **kw):
        k = f"{key}_{name}"
        _sync(k, kw.pop("value"))
        off = not ST.uses(kind, name)
        if off:
            kw["help"] = "Not used by this kind of plot."
        return fn(label, *args, key=k, on_change=_set_kind, args=(ws, kind, name, k, transform), disabled=off, **kw)

    if unused:
        st.caption("Greyed-out settings do not apply to this kind of plot.")

    c = st.columns(2)
    widget(c[0].selectbox, "Group colours (palette)", "palette", list(ST.PALETTES), value=eff.palette)
    widget(c[1].selectbox, "Up / down colours", "up_down", list(ST.UP_DOWN), value=eff.up_down,
           help="Preset pair; the two pickers below override it.")
    c = st.columns(4)
    widget(c[0].color_picker, "Up", "up_color", value=eff.up)
    widget(c[1].color_picker, "Down", "down_color", value=eff.down)
    widget(c[2].color_picker, "Not significant", "ns_color", value=eff.ns_color)
    widget(c[3].color_picker, "Highlight", "highlight_color", value=eff.highlight_color)
    c = st.columns(2)
    widget(c[0].selectbox, "Heatmap colours (z-score, fold change)", "diverging", list(ST.DIVERGING),
           value=eff.diverging if eff.diverging in ST.DIVERGING else "RdBu_r", format_func=ST.DIVERGING.get)
    widget(c[0].toggle, "Reverse heatmap colours", "reverse_diverging", value=bool(eff.reverse_diverging))
    widget(c[1].selectbox, "Colour scale (counts, p-values)", "sequential", list(ST.SEQUENTIAL),
           value=eff.sequential if eff.sequential in ST.SEQUENTIAL else "viridis", format_func=ST.SEQUENTIAL.get)
    widget(c[1].toggle, "Reverse colour scale", "reverse_sequential", value=bool(eff.reverse_sequential))
    c = st.columns(3)
    widget(c[0].slider, "Point size", "point_size", 0.3, 3.0, step=0.1, value=float(eff.point_size))
    widget(c[1].slider, "Point opacity", "opacity", 0.1, 1.0, step=0.05, value=float(min(eff.opacity, 1.0)))
    widget(c[2].toggle, "Outline points", "outline", value=bool(eff.outline))
    c = st.columns(3)
    widget(c[0].slider, "Text size on screen (px)", "font_size", 9.0, 24.0, step=1.0, value=float(eff.font_size))
    widget(c[1].slider, "Text size in exports (pt)", "export_font_size", 5.0, 20.0, step=0.5,
           value=float(eff.export_font_size))
    widget(c[2].slider, "Gene labels", "label_size", 0.5, 1.5, step=0.05, value=float(eff.label_size))
    c = st.columns(4)
    widget(c[0].slider, "Titles", "title_scale", 0.8, 2.0, step=0.05, value=float(eff.title_scale))
    widget(c[1].selectbox, "Legend", "legend", ST.LEGENDS, value=eff.legend,
           format_func=lambda x: {"auto": "Plot default"}.get(x, x.capitalize()))
    widget(c[2].slider, "Height on screen", "height_scale", 0.5, 2.5, step=0.1, value=float(eff.height_scale))
    widget(c[3].slider, "Height in exports", "export_scale", 0.5, 2.5, step=0.1, value=float(eff.export_scale))
    widget(st.toggle, "Grid lines", "grid", value=bool(eff.grid))
    c = st.columns(2)
    if c[0].button("Reset to defaults", key=f"{key}_defaults", icon=":material/settings_backup_restore:",
                   help=f"The app's original settings for {scope}" + ("" if kind else
                                                                       " (plot kinds lose their own settings; "
                                                                       "journal width and group colours are kept)")):
        if kind:
            ws.style.reset_kind_defaults(kind)
        else:
            ws.style.reset_defaults()
        st.toast(f"Settings for {scope} are back to the defaults.", icon=":material/restart_alt:")
        st.rerun()
    if kind and own:
        if c[1].button(f"Use the settings of all figures for {scope}", key=f"{key}_reset",
                       icon=":material/restart_alt:"):
            ws.style.reset_kind(kind)
            st.rerun()


def table_download(df: pd.DataFrame, name: str, key: str, index: bool = True) -> None:
    c1, c2, _ = st.columns([1, 1, 5])
    c1.download_button("CSV", data=lambda: df.to_csv(index=index).encode(), file_name=f"{slug(name)}.csv",
                       mime="text/csv", key=f"csv_{key}", icon=":material/download:", width="stretch")

    def _xlsx() -> bytes:
        buf = io.BytesIO()
        df.to_excel(buf, index=index, sheet_name=slug(name)[:31])
        return buf.getvalue()

    if len(df) > 1_048_000:  # more rows than an Excel sheet can hold
        return
    c2.download_button("Excel", data=_xlsx, file_name=f"{slug(name)}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"xlsx_{key}", icon=":material/download:", width="stretch")


def scatter_toolkit(ws: Workspace, key: str, d: pd.DataFrame, x: str, y: str, *, title: str, xlab: str, ylab: str,
                    name: str | None = None, colors: dict[str, str] | None = None,
                    numeric: dict[str, tuple[str, bool]] | None = None, cutoffs=(), log_x: bool = False,
                    top_by: dict[str, tuple[str, bool]] | None = None, section: str = "", caption: str = "",
                    what: str = "genes") -> None:
    """The full plot toolkit for a scatter: colour by a category or a number, label points (search, list, top N),
    dot size / opacity, density contours, box plots in the margins, lasso / click to pick points (list, save, export)
    and the whole table as CSV / Excel.

    ``colors``: menu label -> category column; ``numeric``: menu label -> (number column, diverging?);
    ``top_by``: menu label -> (column, largest first?) for 'label the top N'."""
    from labseq import meth_plots as _MP

    colors = colors or {}
    numeric = numeric or {}
    lab_key = f"{key}_labels"
    bar = st.columns([3, 1], vertical_alignment="bottom")
    if name:
        genes = name == "gene_name"
        bar[0].text_area(f"Label your {'genes' if genes else what} (type or paste)", key=lab_key, height=68,
                         placeholder="e.g. Ezh2, Suz12, Eed" if genes else None, help="Names separated by commas, spaces or new lines.")
    with (bar[1] if name else bar[0]).popover("Plot options", icon=":material/tune:"):
        opts = list(colors) + list(numeric)
        cb = st.selectbox("Colour by", opts or ["nothing"], key=f"{key}_cby")
        c = st.columns(2)
        size = c[0].slider("Dot size", 0.3, 3.0, 1.0, 0.1, key=f"{key}_size")
        op = c[1].slider("Opacity", 0.1, 1.0, float(_opacity()), 0.05, key=f"{key}_op")
        c = st.columns(2)
        cont = c[0].toggle("Density contours", False, key=f"{key}_cont")
        marg = c[1].toggle("Box plots in the margins", False, key=f"{key}_marg", disabled=cb in numeric)
        if name:
            if top_by:
                c = st.columns([1, 2])
                n_top = c[0].number_input("Label the top", 0, 100, 0, key=f"{key}_ntop")
                tb = c[1].selectbox("by", list(top_by), key=f"{key}_topby")
            else:
                n_top, tb = 0, None
    labels = parse_list(st.session_state.get(lab_key, "")) if name else []
    if name and n_top and tb:
        col, desc = top_by[tb]
        labels += list(d.sort_values(col, ascending=not desc).head(int(n_top))[name].astype(str))
    if cb in numeric:
        col, div = numeric[cb]
        args = dict(color=col, numeric_color=True, color_title=cb, diverging=div)
    elif cb in colors:
        args = dict(color=colors[cb])
    else:
        args = {}
    kw = dict(title=title, xlab=xlab, ylab=ylab, name=name, labels=labels, cutoffs=tuple(cutoffs), log_x=log_x,
              size=size, opacity=op, contours=cont, margins=marg and cb not in numeric, **args)
    ev = figure(ws, key, _MP.rich_scatter(d, x, y, **kw), lambda: _MP.s_rich_scatter(d, x, y, **kw),
                section=section, title=title, caption=caption, select=True)
    from labseq import plots as _P

    picked = _P.selected_gene_ids(ev)
    idx = d.index.astype(str)
    sel = d[idx.isin(picked)] if picked else d.iloc[0:0]
    if len(sel):
        with st.container(border=True):
            nm = sel[name].astype(str).tolist() if name else sel.index.astype(str).tolist()
            st.write(f"**{len(sel):,} {what} picked:** " + ", ".join(nm[:30]) + ("…" if len(nm) > 30 else ""))
            c = st.columns([2, 1, 1])
            ln = c[0].text_input("List name", f"Selection {len(ws.store('genelists')) + 1}", key=f"{key}_selname",
                                 label_visibility="collapsed")
            if name and c[1].button("Save as gene list", key=f"{key}_selsave", icon=":material/bookmark_add:",
                                    width="stretch"):
                used = save_gene_list(ws, ln, nm, title)
                st.toast(f"Saved '{used}' ({len(nm)} {what})")
            if name:
                c[2].button("Label these", key=f"{key}_sellab", icon=":material/label:", width="stretch",
                            on_click=_add_text_labels, args=(lab_key, nm))
            table_download(sel, f"{title} picked", f"{key}_seldl")
    else:
        st.caption("Tip: click a point or draw a lasso / box (toolbar of the plot) to pick points: list them, save them "
                   "as a gene list or label them.")
    with st.expander("Table of all points", icon=":material/table:"):
        st.dataframe(d, height=260)
        table_download(d, title, f"{key}_alldl")


def _opacity() -> float:
    from labseq import style as _ST

    return max(0.1, min(1.0, float(_ST.get().opacity)))


def _add_text_labels(key: str, names: list[str]) -> None:
    cur = parse_list(st.session_state.get(key, ""))
    st.session_state[key] = "\n".join(dict.fromkeys(cur + list(names)))


def upset_controls(key: str, inter: pd.DataFrame, default_top: int = 20) -> pd.DataFrame:
    """Smallest bar, number of bars and sort order for an UpSet plot (drops the long tail of tiny bars)."""
    if inter.empty:
        return inter
    from labseq import plots as _P

    c = st.columns([1, 2, 2])
    big = int(inter["size"].max())
    mn = c[0].number_input("Smallest bar", 1, max(1, big), 1, key=f"{key}_min",
                           help="Hide combinations with fewer items than this.")
    n = int((inter["size"] >= mn).sum())
    top = c[1].slider("Bars shown", 1, max(2, n), min(default_top, max(1, n)), key=f"{key}_top",
                      disabled=n < 2) if n >= 2 else n
    order = c[2].segmented_control("Sort bars by", ["size", "degree"], default="size", key=f"{key}_sort",
                                   format_func={"size": "Size", "degree": "Number of sets"}.get) or "size"
    return _P.upset_order(inter, int(mn), int(top), order)


def gene_set_picker(key: str, ws: Workspace | None = None, names: pd.Series | None = None, organism: str = "") -> tuple[str, dict[str, list[str]]] | None:
    """Pick gene sets: an Enrichr library (downloaded once, then cached), a GMT file, or my saved gene lists. ``names``: gene ID -> name
    (without it those of the bulk counts); ``organism``: chosen at the start."""
    from labseq.analysis import enrichment as E
    from labseq.core.io import InputError, read_gmt

    opts = ["Enrichr library (GO, KEGG, Reactome, Hallmark, WikiPathways…)", "My own GMT file"]
    if ws is not None and ws.has("genelists"):
        opts.append("My saved gene lists")
    src = st.radio("Gene sets", opts, key=f"{key}_src", horizontal=True)
    if src.startswith("My saved"):
        from labseq.analysis.genelists import to_symbols

        if names is None:
            names = ws.counts.gene_names if ws.counts is not None else pd.Series(dtype=str)
        store = ws.store("genelists")
        pick = st.multiselect("Saved lists to use as gene sets", list(store), default=list(store), key=f"{key}_my")
        if not pick:
            return None
        sets = {n: to_symbols(store[n].genes, names) if len(names) else list(store[n].genes) for n in pick}
        return "My gene lists", sets
    if src.startswith("My own"):
        up = st.file_uploader("GMT file", type=["gmt", "txt", "gz"], key=f"{key}_gmt")
        if up is None:
            return None
        try:
            return up.name, read_gmt(up.getvalue())
        except InputError as e:
            st.error(str(e))
            return None
    c1, c2 = st.columns([1, 3])
    organism = c1.selectbox("Organism", E.ORGANISMS, index=E.ORGANISMS.index(organism) if organism in E.ORGANISMS else 0, key=f"{key}_org",
                            help="Mouse genes are matched to the (upper-case) symbols Enrichr uses.")
    libs = E.available_libraries("Human" if organism == "Mouse" else organism)
    default = next((x for x in libs if x.startswith("GO_Biological_Process")), libs[0])
    lib = c2.selectbox("Library", libs, index=libs.index(default), key=f"{key}_lib",
                       help="Downloaded from Enrichr the first time, then kept on this computer. MSigDB Hallmark, "
                            "Reactome and WikiPathways are in the list too.")
    if not st.session_state.get(f"{key}_loaded") == (organism, lib) and not E.is_cached(
            lib, "Human" if organism == "Mouse" else organism):
        if st.button("Load gene sets", key=f"{key}_load", icon=":material/cloud_download:"):
            try:
                with st.spinner(f"Getting {lib}…"):
                    E.load_library(lib, "Human" if organism == "Mouse" else organism)
                st.session_state[f"{key}_loaded"] = (organism, lib)
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
        return None
    return lib, E.load_library(lib, "Human" if organism == "Mouse" else organism)


def pick_result(ws: Workspace, kind: str, label: str, key: str) -> Any:
    store = ws.store(kind)
    names = list(store)
    if not names:
        return None
    name = st.selectbox(label, names, index=len(names) - 1, key=key)
    return store[name]


# --------------------------------------------------------------------------- gene lists

def save_gene_list(ws: Workspace, name: str, genes: list[str], source: str = "") -> str:
    """Store a gene list (gene IDs) under ``name`` (made unique) and return the name used."""
    from labseq.analysis.genelists import GeneList

    store = ws.store("genelists")
    base = name.strip() or "Gene list"
    final = base
    i = 2
    while final in store and list(store[final].genes) != list(genes):
        final = f"{base} ({i})"
        i += 1
    ws.put("genelists", final, GeneList(final, list(genes), source))
    return final


def paste_genes(ws: Workspace, key: str, gene_names: pd.Series, label: str = "Your genes (type or paste)",
                help: str | None = None, target=None, note: str = "", save: bool = True) -> list[str]:
    """A box for gene names that is always in sight. Returns the gene IDs found in ``gene_names``, says which names are
    not there and (``save``) offers to save them as a list. ``note``: a line shown while the box is in use."""
    from labseq.analysis.genelists import match_genes, parse_genes

    c = target or st.container()
    typed = parse_genes(c.text_area(label, key=f"{key}_paste", height=68,
                                    help=help or "Symbols or IDs, one per line or separated by commas/spaces "
                                                 "(e.g. paste a column from Excel).",
                                    placeholder="e.g. Ezh2, Suz12, Eed"))
    if not typed:
        return []
    ids, missing = match_genes(typed, gene_names)
    msg = f"{len(typed) - len(missing)} of {len(typed)} genes found."
    if missing:
        msg += " Not found: " + ", ".join(missing[:15]) + ("…" if len(missing) > 15 else "") + "."
    c.caption(msg + (f" {note}" if note and ids else ""))
    if ids and save:
        sc1, sc2 = c.columns([2, 1])
        nm = sc1.text_input("Save as", "My genes", key=f"{key}_paste_name", label_visibility="collapsed")
        if sc2.button("Save list", key=f"{key}_paste_save", icon=":material/bookmark_add:"):
            used = save_gene_list(ws, nm, ids, "pasted")
            st.toast(f"Saved gene list '{used}' ({len(ids)} genes)")
    return ids


ONLY_YOURS = "Only these are shown. Empty the box for the choices below."


def gene_list_input(ws: Workspace, key: str, gene_names: pd.Series, label: str = "Gene lists",
                    allow_sets: bool = True, help: str | None = None, paste: bool = True) -> dict[str, list[str]]:
    """Pick saved gene lists and/or paste genes. Returns name -> gene IDs (matched to ``gene_names``).

    ``gene_names`` is indexed by gene ID with symbols as values (e.g. a DE table's ``gene_name``). ``paste`` = False:
    without the box (the page shows :func:`paste_genes` itself).
    """
    from labseq.analysis.genelists import match_genes

    out: dict[str, list[str]] = {}
    saved = ws.store("genelists")
    c1, c2 = st.columns([1, 1]) if paste else (st.container(), None)
    picked = c1.multiselect(f"{label}: saved lists", list(saved), key=f"{key}_saved",
                            help="Lists you saved from a plot selection, heatmap clusters, overlaps or the "
                                 "Gene lists page.", placeholder="Choose saved lists")
    for name in picked:
        ids, _ = match_genes(saved[name].genes, gene_names)
        out[name] = ids
    if paste:
        out["Pasted genes"] = paste_genes(ws, key, gene_names, f"{label}: paste genes", help, c2)
    if allow_sets:
        with st.expander("Add a pathway or GO term", icon=":material/hub:"):
            picked_sets = gene_set_picker(f"{key}_gs", ws)
            if picked_sets is not None:
                lib, sets = picked_sets
                terms = st.multiselect("Terms", sorted(sets), key=f"{key}_terms",
                                       placeholder="Type to search, e.g. Polycomb, hypoxia, cell cycle")
                for t in terms:
                    ids, _ = match_genes(sets[t], gene_names)
                    out[t[:60]] = ids
                if terms:
                    edited = term_genes_editor(ws, f"{key}_te", terms, sets, gene_names)
                    for t, ids in edited.items():
                        out[t[:60]] = ids
    return {k: v for k, v in out.items() if v}


def term_genes_editor(ws: Workspace, key: str, terms: list[str], sets: dict[str, list[str]],
                      gene_names: pd.Series) -> dict[str, list[str]]:
    """Click a term to see its genes (A to Z), edit them, save them as a gene list or download a CSV.

    Returns term -> edited gene IDs for terms whose list was edited and is used in the plot.
    """
    from labseq.analysis.genelists import match_genes, parse_genes, to_symbols

    out: dict[str, list[str]] = {}
    term = st.pills("Click a term to see and edit its genes", terms, key=f"{key}_open",
                    format_func=lambda t: t if len(t) < 50 else t[:49] + "…")
    if not term:
        return out
    ids, missing = match_genes(sets[term], gene_names)
    in_data = sorted(dict.fromkeys(to_symbols(ids, gene_names)), key=str.upper)
    tk = f"{key}_txt_{slug(term)[:40]}"
    with st.container(border=True):
        st.markdown(f"**{term}**")
        st.caption(f"{len(sets[term])} genes in the term, {len(in_data)} of them in your data (shown A to Z). "
                   "Edit the list (one gene per line), then save or download it."
                   + (f" Not in your data: {', '.join(sorted(missing, key=str.upper)[:25])}"
                      + ("…" if len(missing) > 25 else "") if missing else ""))
        text = st.text_area("Genes", "\n".join(in_data), key=tk, height=220, label_visibility="collapsed")
        genes = parse_genes(text)
        new_ids, not_found = match_genes(genes, gene_names)
        edited = sorted(genes, key=str.upper) != in_data
        if not_found:
            st.caption("Not in your data: " + ", ".join(not_found[:20]))
        c = st.columns([2, 1, 1])
        nm = c[0].text_input("Name", term[:60], key=f"{tk}_name", label_visibility="collapsed")
        if c[1].button("Save as my gene list", key=f"{tk}_save", icon=":material/bookmark_add:", width="stretch",
                       disabled=not new_ids):
            used = save_gene_list(ws, nm, new_ids, f"term: {term[:40]}" + (" (edited)" if edited else ""))
            st.toast(f"Saved gene list '{used}' ({len(new_ids)} genes)")
        csv = pd.DataFrame({"gene_name": to_symbols(new_ids, gene_names), "gene_id": new_ids})
        c[2].download_button("Download CSV", data=csv.to_csv(index=False).encode(), file_name=f"{slug(nm)}.csv",
                             mime="text/csv", key=f"{tk}_csv", icon=":material/download:", width="stretch",
                             help="Load it again later on the Gene lists page (Upload a list).")
        if edited and st.toggle("Use my edited list in this plot", True, key=f"{tk}_use"):
            out[term] = new_ids
    return out


def selection_actions(ws: Workspace, ids: list[str], key: str, gene_names: pd.Series,
                      label_key: str | None = None) -> None:
    """Under a plot: what to do with the points picked by click / box / lasso."""
    if not ids:
        st.caption("Tip: click a point, or use the box / lasso tool in the plot's toolbar, to pick genes. "
                   "You can label them or save them as a gene list.")
        return
    names = [str(gene_names.get(i, i)) for i in ids]
    with st.container(border=True):
        st.write(f"**{len(ids)} genes selected:** " + ", ".join(names[:30]) + ("…" if len(names) > 30 else ""))
        c = st.columns([2, 1, 1])
        nm = c[0].text_input("List name", f"Selection {len(ws.store('genelists')) + 1}", key=f"{key}_selname",
                             label_visibility="collapsed")
        if c[1].button("Save as gene list", key=f"{key}_selsave", icon=":material/bookmark_add:", width="stretch"):
            used = save_gene_list(ws, nm, ids, "plot selection")
            st.toast(f"Saved '{used}' ({len(ids)} genes)")
        if label_key:
            c[2].button("Label these", key=f"{key}_sellab", icon=":material/label:", width="stretch",
                        on_click=_add_labels, args=(label_key, names))
        if getattr(ws, "rna_tracks", None) is not None:
            from labseq.modules.rna_browser import gene_buttons

            gene_buttons(ws, names, f"{key}_sel")


def _add_labels(label_key: str, names: list[str]) -> None:
    cur = st.session_state.get(label_key, "")
    st.session_state[label_key] = ", ".join(dict.fromkeys([*parse_list(cur), *names]))


def parse_list(text: str) -> list[str]:
    from labseq.analysis.genelists import parse_genes

    return parse_genes(text or "")


# --------------------------------------------------------------------------- tables you can click

def table_picks(key: str) -> list[str]:
    """Row IDs (index values) the user clicked in :func:`gene_table` ``key`` (read before drawing the plot)."""
    if not st.session_state.get(f"{key}_show", True):
        return []
    ver = st.session_state.get(f"{key}_ver", 0)
    ev = st.session_state.get(f"{key}_df{ver}")
    idx = st.session_state.get(f"{key}__idx", [])
    try:
        rows = ev["selection"]["rows"] if isinstance(ev, dict) else ev.selection.rows
    except (AttributeError, KeyError, TypeError):
        return []
    return [idx[r] for r in rows if 0 <= r < len(idx)]


def _clear_picks(key: str) -> None:
    st.session_state[f"{key}_ver"] = st.session_state.get(f"{key}_ver", 0) + 1


def gene_table(df: pd.DataFrame, key: str, *, title: str = "Table", search_cols: tuple[str, ...] = ("gene_name",),
               column_config: dict | None = None, height: int = 320, show_label: str = "Show the genes I click "
               "on the plot", download_name: str | None = None, what: str = "genes", hide_index: bool = False) -> list[str]:
    """A searchable table under a plot. Clicking rows picks them (returned as index values). ``hide_index``: the IDs are only in
    the download.

    Use :func:`table_picks` with the same ``key`` before drawing the plot to show the picked rows on it.
    """
    with st.container(border=True):
        c = st.columns([3, 2, 1])
        c[0].markdown(f"**{title}**")
        q = c[0].text_input("Search", key=f"{key}_q", placeholder=f"Search {what}…", label_visibility="collapsed",
                            help="Part of a name or ID; several separated by commas or spaces.")
        c[1].toggle(show_label, True, key=f"{key}_show",
                    help=f"Click rows (tick the box on the left) to pick {what}; they are labelled on the plot.")
        c[2].button("Clear", key=f"{key}_clear", icon=":material/close:", on_click=_clear_picks, args=(key,),
                    width="stretch")
        t = df
        terms = [x for x in parse_list(q)] if q else []
        if terms:
            mask = pd.Series(False, index=t.index)
            hay = [t.index.astype(str).to_series(index=t.index)] + [t[c_].astype(str) for c_ in search_cols
                                                                     if c_ in t.columns]
            for term in terms:
                for h in hay:
                    mask |= h.str.contains(term, case=False, regex=False)
            t = t[mask]
        st.session_state[f"{key}__idx"] = list(t.index)
        ver = st.session_state.get(f"{key}_ver", 0)
        ev = st.dataframe(t, key=f"{key}_df{ver}", on_select="rerun", selection_mode="multi-row", height=height,
                          width="stretch", column_config=column_config, hide_index=hide_index or None)
        try:
            rows = ev.selection.rows
        except AttributeError:
            rows = []
        picked = [t.index[r] for r in rows if 0 <= r < len(t)]
        st.caption(f"{len(t):,} of {len(df):,} rows" + (f" · {len(picked)} picked" if picked else ""))
        if download_name:
            table_download(t, download_name, f"{key}_dl")
    return [str(x) for x in picked]


# --------------------------------------------------------------------------- long tasks

class Stopped(Exception):  # noqa: N818 - reads as "the task was stopped"
    """Raised inside a background task when the user presses Stop."""


class Progress:
    """Shared progress of a background task: set ``frac`` (0-1) and ``text`` from the worker, optionally the
    step (``step(i, n, text)``). Calling it after Stop raises :class:`Stopped`, so tasks that report progress end
    at their next step."""

    def __init__(self) -> None:
        self.frac: float | None = None
        self.text = ""
        self.i: int | None = None
        self.n: int | None = None
        self.cancelled = False

    def __call__(self, frac: float, text: str = "") -> None:
        if self.cancelled:
            raise Stopped
        self.frac = float(max(0.0, min(1.0, frac)))
        if text:
            self.text = text

    def step(self, i: int, n: int, text: str = "") -> None:
        """Step ``i`` (1-based) of ``n`` starts."""
        self.i, self.n = int(i), int(n)
        self(max(0.0, (i - 1) / max(n, 1)), text)


def _mem_text() -> str:
    try:
        from labseq import resources

        snap = resources.snapshot()
        return f" · memory {snap.mem_pct:.0f}%" + (" (high)" if snap.mem_pct >= resources.MEM_WARN else "")
    except Exception:  # noqa: BLE001 - the indicator must never break a job
        return ""


def resource_status() -> None:
    """Sidebar indicator: CPU, memory and free disk (project folder), refreshed every few seconds."""
    from labseq import project, resources

    @st.fragment(run_every=4)
    def _show() -> None:
        try:
            snap = resources.snapshot(project.default_folder())
        except Exception:  # noqa: BLE001 - no psutil or an unusual system: just hide the indicator
            return
        colour = {"ok": "green", "warn": "orange", "bad": "red"}[snap.level]
        disk = f" · disk {snap.disk_free_gb:.0f} GB free" if snap.disk_free_gb is not None else ""
        st.caption(f":{colour}[●] CPU {snap.cpu:.0f}% · memory {snap.mem_pct:.0f}% "
                   f"({snap.mem_used_gb:.1f} of {snap.mem_total_gb:.0f} GB){disk}",
                   help=f"This app uses {snap.app_gb:.1f} GB. Free disk is for {snap.disk_path}.")
        for t in snap.tips():
            st.caption(f":{colour}[{t}]")

    _show()


def _accent() -> str:
    from streamlit import config

    return config.get_option("theme.primaryColor") or "#F5C518"


HELIX_DOTS = 12


def helix_html(color: str | None = None) -> str:
    """Two strands of dots in a travelling wave (a DNA helix seen from the side), pure CSS."""
    c = color or _accent()
    dots = []
    for i in range(HELIX_DOTS):
        d = -i * 0.12
        dots.append(f'<span class="lsq-hx" style="left:{i * 9}px;animation-delay:{d:.2f}s"></span>'
                    f'<span class="lsq-hx lsq-hx2" style="left:{i * 9}px;animation-delay:{d:.2f}s"></span>')
    return (f"<style>.lsq-helix{{position:relative;height:34px;width:{HELIX_DOTS * 9}px;margin-top:4px}}"
            f".lsq-hx{{position:absolute;top:13px;width:7px;height:7px;border-radius:50%;background:{c};"
            "animation:lsq-a 1.4s ease-in-out infinite}"
            ".lsq-hx2{background:#8a8a8a;animation-name:lsq-b}"
            "@keyframes lsq-a{0%,100%{transform:translateY(-12px) scale(.8);opacity:.75}"
            "50%{transform:translateY(12px) scale(1.15);opacity:1}}"
            "@keyframes lsq-b{0%,100%{transform:translateY(12px) scale(1.15);opacity:1}"
            "50%{transform:translateY(-12px) scale(.8);opacity:.75}}</style>"
            f'<div class="lsq-helix" aria-label="working">{"".join(dots)}</div>')


def busy_html(label: str, step: str, elapsed: float, frac: float | None, i: int | None = None,
              n: int | None = None, extra: str = "", color: str | None = None) -> str:
    """What is running, the current step, elapsed time and a bar (Step N of M, %)."""
    import html

    c = color or _accent()
    m, s = divmod(int(elapsed), 60)
    el = f"{m}:{s:02d}" if m else f"{s} s"
    pct = "" if frac is None else f"{100 * frac:.0f}%"
    where = (f"Step {i} of {n}" + (f" · {pct}" if pct else "")) if i and n else (pct or "working…")
    width = 100 * frac if frac is not None else 0
    bar_bg = "rgba(128,128,128,.25)"
    return (f'<div style="line-height:1.35">'
            f'<div style="font-weight:600">{html.escape(label)}</div>'
            f'<div style="opacity:.8;font-size:.9em">{html.escape(step) if step else "&nbsp;"}</div>'
            f'<div style="display:flex;justify-content:space-between;font-size:.85em;opacity:.75;margin-top:4px">'
            f'<span>{html.escape(where)}</span><span>{el}{html.escape(extra)}</span></div>'
            f'<div style="height:8px;border-radius:4px;background:{bar_bg};margin-top:3px;overflow:hidden">'
            f'<div style="height:8px;width:{width:.1f}%;background:{c};border-radius:4px;transition:width .3s">'
            f"</div></div></div>")


def _raise_in_thread(t, exc=Stopped) -> bool:
    """Ask Python to raise ``exc`` in thread ``t`` (takes effect at its next Python step; a running C routine
    finishes first)."""
    import ctypes

    if not t.is_alive() or t.ident is None:
        return False
    n = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(t.ident), ctypes.py_object(exc))
    return n == 1


_STOPPED: dict[str, str] = {}  # session -> label of the task running now
STOP_KEY = "_stop_task"
_STOP_IDS = itertools.count()


def _session_id() -> str:
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    return ctx.session_id if ctx is not None else ""


def stopped_note() -> None:
    """Called once per page run: say that the last task was stopped."""
    # the Stop click arrives with the rerun it causes; the stopped run unwinds in parallel
    lab = _STOPPED.pop(_session_id(), None)
    if not any(st.session_state.get(k) for k in list(st.session_state.keys())
               if isinstance(k, str) and k.startswith(STOP_KEY)):
        return
    if lab:
        st.info(f"Stopped: {lab}. Nothing was changed; press its button again to restart.",
                icon=":material/stop_circle:")


def long_task(label: str, fn: Callable[..., Any], *args, estimate: float = 30.0, memory_gb: float | None = None,
              **kw) -> Any:
    """Run ``fn`` in the background with a busy indicator (helix, what is running, current step, elapsed time,
    bar with Step N of M / %) and a Stop button. ``fn`` may accept ``progress=`` (a :class:`Progress`) to report
    its steps; otherwise the bar follows the expected duration (``estimate`` seconds). ``memory_gb``: expected
    memory use, checked against the free memory first (a plain warning; the job still runs).

    Stop (or any other click while it runs) ends the task: Progress raises at the task's next step and the worker
    thread is interrupted; no result is stored."""
    import inspect
    import threading
    import time

    from labseq import resources

    if memory_gb is not None:
        level, note = resources.memory_check(memory_gb)
        if level != "ok":
            st.warning(note, icon=":material/memory:")

    prog = Progress()
    if "progress" in inspect.signature(fn).parameters:
        kw["progress"] = prog
    box: dict[str, Any] = {}

    def work() -> None:
        import sys

        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 20000))  # with the 256 MB thread stack below
        try:
            box["result"] = fn(*args, **kw)
        except BaseException as e:  # noqa: BLE001 - re-raised in the script thread
            box["error"] = e
        finally:
            sys.setrecursionlimit(limit)

    old = threading.stack_size()
    try:
        threading.stack_size(256 * 1024 * 1024)  # deep recursion (large gene trees) needs a bigger stack
    except (ValueError, RuntimeError):
        pass
    t = threading.Thread(target=work, daemon=True)
    try:
        threading.stack_size(old)
    except (ValueError, RuntimeError):
        pass
    # an st.empty slot, so the whole panel can be removed when the task ends (container.empty() would only add
    # an empty element inside the container and leave the frozen bar and spinning helix on the page)
    box_ui = st.empty()
    with box_ui.container(border=True):
        cols = st.columns([1.3, 6, 1.2], vertical_alignment="center")
        cols[0].html(helix_html())
        info = cols[1].empty()
        # a click anywhere (this button included) makes Streamlit rerun the page, which ends this loop below
        _STOPPED[_session_id()] = label
        cols[2].button("Stop", key=f"{STOP_KEY}{next(_STOP_IDS)}", icon=":material/stop_circle:", type="secondary",
                       help="Stop this step. Results so far are not kept.")
    start = time.time()
    t.start()
    try:
        while t.is_alive():
            t.join(0.25)
            el = time.time() - start
            frac = prog.frac if prog.frac is not None else min(0.95, 1 - pow(2.718, -el / max(estimate, 1)))
            left = ""
            if prog.frac and 0.05 < prog.frac < 0.99 and el > 5:
                left = f" · about {el * (1 - prog.frac) / prog.frac:.0f} s left"
            elif prog.frac is None and el < estimate:
                left = f" · usually ~{estimate:.0f} s"
            info.html(busy_html(label, prog.text, el, frac, prog.i, prog.n, left + _mem_text()))
    except BaseException:
        # the page is rerunning (Stop or another click): end the worker instead of letting it run on unseen
        prog.cancelled = True
        _raise_in_thread(t)
        raise
    box_ui.empty()
    _STOPPED.pop(_session_id(), None)
    if "error" in box:
        if isinstance(box["error"], Stopped):
            st.info(f"Stopped: {label}.", icon=":material/stop_circle:")
            st.stop()
        st.toast(f"{label} failed.", icon=":material/error:")
        raise box["error"]
    el = time.time() - start
    if el > 3:  # notify when a long job finishes (the user may have looked away)
        st.toast(f"{label}: done in {el:.0f} s.", icon=":material/check_circle:")
    return box.get("result")


# --------------------------------------------------------------------------- widget memory

# Selection state of plots and tables is read-only in Streamlit: never remember or restore it.
_READ_ONLY = re.compile(r"^plot_|_df\d+$|_editor|^gene_card_|_visit\d+$")
_KEEP_TYPES = {"bool_value", "string_value", "double_value", "int_value", "string_array_value",
               "double_array_value", "int_array_value"}


def _settable(v: Any) -> bool:
    """A widget value that can be written back: plain values only. Data editors and chart selections hold
    dicts (their edits or selections) and Streamlit refuses to have those set."""
    import datetime as _dt

    plain = (str, int, float, bool, _dt.date, _dt.time)
    if v is None or isinstance(v, plain):
        return True
    return isinstance(v, (list, tuple)) and all(x is None or isinstance(x, plain) for x in v)


def widget_values() -> dict[str, Any]:
    """Settings of all widgets that hold a value (not buttons or uploads), including remembered ones from
    pages not shown right now."""
    ss = st.session_state
    out = dict(ss.get("_kept_widgets", {}))
    try:
        from streamlit.runtime.state import get_session_state

        state = get_session_state()._state
        meta = state._new_widget_state.widget_metadata
        for k in list(ss.keys()):
            if not isinstance(k, str) or k.startswith("_") or _READ_ONLY.search(k):
                continue
            wid = state._key_id_mapper.get_id_from_key(k)
            md = meta.get(wid) if wid else None
            if md is not None and md.value_type in _KEEP_TYPES and _settable(ss[k]):
                out[k] = ss[k]
    except Exception:  # noqa: BLE001
        pass
    return out


def remember_widgets(restore: bool) -> None:
    """Keep widget settings when the user switches page (Streamlit forgets widgets that are not shown).

    Call with ``restore=True`` before the page is drawn and ``restore=False`` after it.
    """
    ss = st.session_state
    kept = ss.setdefault("_kept_widgets", {})
    if restore:
        for k, v in list(kept.items()):
            if _READ_ONLY.search(k) or not _settable(v):
                kept.pop(k, None)
                continue
            if k not in ss:
                try:
                    ss[k] = v
                except Exception:  # noqa: BLE001 - e.g. a widget that cannot be set
                    pass
        return
    try:
        from streamlit.runtime.state import get_session_state

        state = get_session_state()._state
        meta = state._new_widget_state.widget_metadata
        for k in list(ss.keys()):
            if not isinstance(k, str) or k.startswith("_") or _READ_ONLY.search(k):
                continue
            wid = state._key_id_mapper.get_id_from_key(k)
            md = meta.get(wid) if wid else None
            if md is not None and md.value_type in _KEEP_TYPES and _settable(ss[k]):
                kept[k] = ss[k]
    except Exception:  # noqa: BLE001 - Streamlit internals changed: just don't remember
        pass


# --------------------------------------------------------------------------- help, references, workflow

HELP: dict[str, str] = {
    "padj": "Adjusted p-value (Benjamini-Hochberg false discovery rate). padj < 0.05 means that, among all genes "
            "called at this cut-off, about 5% are expected to be false positives.",
    "pvalue": "Raw p-value of the test for this gene, before correcting for testing thousands of genes. Use padj "
              "to call genes.",
    "log2FC": "log2 fold change: 1 = twice as much, -1 = half, 0 = no change. Positive means higher in the "
              "target group than in the reference.",
    "shrinkage": "LFC shrinkage pulls noisy fold changes of low-count genes towards 0 (apeglm or a normal prior), "
                 "so they rank sensibly. p-values do not change.",
    "baseMean": "Mean of the normalised counts over all samples: how strongly the gene is expressed.",
    "lfcSE": "Standard error of the log2 fold change: its uncertainty.",
    "stat": "Test statistic (Wald z, likelihood-ratio chi-square, or moderated t for limma).",
    "VST": "Variance-stabilising transformation: log2-like counts whose spread no longer depends on expression "
           "level. Used for PCA, heatmaps, clustering and WGCNA, never for the DE test itself.",
    "NES": "Normalised enrichment score (GSEA): positive when the set's genes sit at the up-regulated end of the "
           "ranked list, negative at the down-regulated end.",
    "FDR": "False discovery rate: the expected share of false positives among the results called significant.",
    "z-score": "Each gene's values minus its mean, divided by its standard deviation: shows the pattern across "
               "samples, not the expression level.",
    "kME": "Module membership: correlation of a gene with its module eigengene. Genes near 1 are hub genes.",
    "eigengene": "First principal component of a module's genes: one value per sample summarising the module.",
    "TOM": "Topological overlap: how many neighbours two genes share in the co-expression network (0 to 1).",
    "soft power": "WGCNA raises correlations to this power so strong links dominate and the network becomes close "
                  "to scale-free. 0 picks the lowest power with a scale-free fit R² of at least 0.8.",
    "Cook's distance": "How much a single count pulls a gene's fit. Very high values flag outlier counts.",
    "dispersion": "Biological variability of a gene between replicates, beyond counting noise.",
    "independent filtering": "DESeq2 drops genes with too few reads to ever reach significance before adjusting "
                             "p-values, which gains power for the others.",
    "GSVA": "Gene set variation analysis: a per-sample score of how active a gene set is relative to the other "
            "samples.",
}


def glossary() -> None:
    """Every term and abbreviation of the app, A-Z with letter headings, a search box and a letter jump bar."""
    from labseq import glossary as G

    items = G.entries()
    q = st.text_input("Search the glossary", key="gl_q", placeholder="e.g. DMR, entropy, NES",
                      label_visibility="collapsed")
    letters = list(dict.fromkeys(G.letter(t) for t, _ in items))
    pick = st.segmented_control("Jump to", ["All", *letters], default="All", key="gl_letter",
                                label_visibility="collapsed")
    ql = (q or "").strip().casefold()
    shown = [(t, x) for t, x in items if (not ql or ql in t.casefold() or ql in x.casefold())
             and (ql or pick in (None, "All") or G.letter(t) == pick)]
    if not shown:
        st.caption("Nothing found.")
    cur = None
    for term, text in shown:
        if G.letter(term) != cur:
            cur = G.letter(term)
            st.markdown(f"##### {cur}")
        st.markdown(f"**{term}**: {text}")


def references(keys: list[str] | None = None, page: str | None = None) -> None:
    """The papers behind the tools used on a page, with DOI links, at the bottom of the page."""
    from labseq import references as R

    keys = keys if keys is not None else R.PAGE_REFS.get(page or "", [])
    if not keys:
        return
    st.divider()
    with st.expander("References for the tools on this page", icon=":material/menu_book:"):
        st.markdown(R.markdown(keys))


WORKFLOW = (("import", "Import data", ":material/upload_file:"), ("rnaseq_qc", "Quality control", ":material/fact_check:"),
            ("rnaseq_de", "Differential expression", ":material/compare_arrows:"),
            ("enrich_ora", "Enrichment", ":material/category:"))


CHROM_WORKFLOW = (("chrom_import", "Import", ":material/upload_file:"), ("chrom_qc", "QC", ":material/fact_check:"),
                  ("chrom_diff", "Differential", ":material/compare_arrows:"),
                  ("chrom_annot", "Annotation", ":material/label:"),
                  ("chrom_signal", "Signal", ":material/stacked_line_chart:"),
                  ("chrom_motifs", "Motifs", ":material/pattern:"), ("integrate", "Integration", ":material/merge_type:"))


METH_WORKFLOW = (("meth_import", "Import", ":material/upload_file:"), ("meth_qc", "QC", ":material/fact_check:"),
                 ("meth_diff", "Differential", ":material/compare_arrows:"),
                 ("meth_regions", "Regions", ":material/stacked_line_chart:"),
                 ("meth_expression", "With expression", ":material/merge_type:"),
                 ("integrate", "Integration", ":material/merge_type:"))


SC_WORKFLOW = (("sc_import", "Open", ":material/upload_file:"), ("sc_umap", "UMAP", ":material/scatter_plot:"),
               ("sc_genes", "Genes", ":material/genetics:"), ("sc_composition", "Shares", ":material/stacked_bar_chart:"),
               ("sc_de", "Compare", ":material/compare_arrows:"), ("sc_scores", "Scores", ":material/speed:"),
               ("sc_results", "Findings", ":material/summarize:"))


def workflow_done(ws: Workspace) -> dict[str, bool]:
    if ws.assay == "scrna":
        return {p: bool(ws.ui.get(f"visited_{p}_scrna")) for p, _, _ in SC_WORKFLOW} | {
            "sc_import": ws.chrom_data() is not None, "sc_de": bool(ws.results.get(ws.chrom_kind("scde")))}
    if ws.assay == "meth":
        return {"meth_import": ws.chrom_data() is not None, "meth_qc": bool(ws.ui.get("visited_meth_qc_meth")),
                "meth_diff": bool(ws.results.get(ws.chrom_kind("cde"))),
                "meth_regions": bool(ws.ui.get("visited_meth_regions_meth")),
                "meth_expression": bool(ws.ui.get("visited_meth_expression_meth")),
                "integrate": bool(ws.ui.get("visited_integrate"))}
    if ws.assay != "rna":
        a = ws.assay
        return {"chrom_import": ws.chrom_data() is not None,
                "chrom_qc": bool(ws.ui.get(f"visited_chrom_qc_{a}")),
                "chrom_diff": bool(ws.results.get(ws.chrom_kind("cde"))),
                "chrom_annot": bool(ws.ui.get(f"visited_chrom_annot_{a}")),
                "chrom_signal": bool(ws.ui.get(f"visited_chrom_signal_{a}")),
                "chrom_motifs": bool(ws.results.get(ws.chrom_kind("motifs"))),
                "integrate": bool(ws.ui.get("visited_integrate"))}
    return {"import": ws.counts is not None, "rnaseq_qc": bool(ws.ui.get("visited_rnaseq_qc")),
            "rnaseq_de": bool(ws.store("de")), "enrich_ora": bool(ws.store("ora") or ws.store("gsea"))}


def workflow_bar(ws: Workspace, current: str) -> None:
    """Import → QC → DE → Enrichment (chromatin: Import → QC → Differential → Annotation → Signal → Motifs →
    Integration), with what is done ticked; each step opens its page."""
    done = workflow_done(ws)
    steps = [s for s in (WORKFLOW if ws.assay == "rna" else METH_WORKFLOW if ws.assay == "meth" else SC_WORKFLOW if ws.assay == "scrna"
                         else CHROM_WORKFLOW)
             if s[0] in PAGES]
    if not steps:
        return
    cols = st.columns(len(steps))
    for col, (mid, label, icon) in zip(cols, steps, strict=True):
        mark = "✓ " if done.get(mid) else ""
        col.page_link(PAGES[mid], label=f"{mark}{label}", icon=icon, disabled=mid == current,
                      help="Done" if done.get(mid) else "Not done yet", width="stretch")


# --------------------------------------------------------------------------- gene card / search

def gene_links(gid: str, sym: str) -> str:
    links = [f"[NCBI Gene](https://www.ncbi.nlm.nih.gov/gene/?term={sym})",
             f"[GeneCards](https://www.genecards.org/cgi-bin/carddisp.pl?gene={sym})",
             f"[UniProt](https://www.uniprot.org/uniprotkb?query=gene:{sym})"]
    if str(gid).upper().startswith("ENS"):
        links.insert(1, f"[Ensembl](https://www.ensembl.org/id/{str(gid).split('.')[0]})")
    else:
        links.insert(1, f"[Ensembl](https://www.ensembl.org/Multi/Search/Results?q={sym})")
    return " · ".join(links)


def gene_de_rows(ws: Workspace, gid: str) -> pd.DataFrame:
    rows = []
    for name, other in ws.store("de").items():
        if gid not in other.table.index:
            continue
        o = other.table.loc[gid]
        sig = gid in other.significant().index
        rows.append({"Comparison": name, "log2FC": o["log2FoldChange"], "padj": o["padj"],
                     "Mean count": o["baseMean"],
                     "Call": ("Up" if o["log2FoldChange"] > 0 else "Down") if sig else "n.s."})
    return pd.DataFrame(rows)


def gene_card(ws: Workspace, gid: str, plot: bool = True) -> None:
    """Everything the app knows about one gene: links, every comparison, its module and lists, its expression."""
    names = ws.counts.gene_names if ws.counts is not None else pd.Series(dtype=str)
    sym = str(names.get(gid, gid))
    c = st.columns([2, 3])
    c[0].markdown(f"### *{sym}*")
    if gid != sym:
        c[0].caption(gid)
    c[0].markdown(gene_links(gid, sym))
    rows = gene_de_rows(ws, gid)
    if not rows.empty:
        c[1].dataframe(rows, hide_index=True, width="stretch", column_config={
            "log2FC": st.column_config.NumberColumn(format="%.2f", help=HELP["log2FC"]),
            "padj": st.column_config.NumberColumn(format="%.2e", help=HELP["padj"]),
            "Mean count": st.column_config.NumberColumn(format="%.0f", help=HELP["baseMean"])})
    else:
        c[1].caption("No comparison run yet.")
    extra = []
    for name, res in ws.store("modules").items():
        g = res.genes.set_index("gene_id")
        if gid in g.index and g.loc[gid, "module"] > 0:
            extra.append(f"Co-expression module **{res.label(int(g.loc[gid, 'module']))}** (kME "
                         f"{g.loc[gid, 'kME']:.2f}; WGCNA run: {name})")
    lists = [n for n, gl in ws.store("genelists").items() if gid in set(gl.genes)]
    if lists:
        extra.append("In gene lists: " + ", ".join(f"**{n}**" for n in lists))
    for e in extra:
        st.markdown(e)
    if plot and ws.counts is not None and gid in ws.counts.counts.index and ws.factor_columns():
        from labseq import plots as P

        samples = ws.active_samples()
        by = st.selectbox("Group by", ws.factor_columns(), key="gene_card_by")
        norm = ws.active_counts()
        lib = norm.sum(axis=0)
        cpm = norm.loc[[gid]].div(lib, axis=1) * 1e6
        from labseq import static_plots as S

        figure(ws, f"gene_card_plot_{gid}", P.gene_panel(cpm, [gid], {gid: sym}, samples, by, ncols=1, ylab="CPM"),
               lambda: S.gene_panel(cpm, [gid], {gid: sym}, samples, by, ncols=1, ylab="CPM"),
               section="Genes", title=f"{sym} expression (CPM)", kind="gene")


# --------------------------------------------------------------------------- layout

def plot_with_settings(key: str, ratio: tuple[int, int] = (5, 2)):
    """A large plot with its settings in a panel beside it (default), or above it in a collapsible box.

    Returns (plot container, settings container, side). Use :func:`opt_cols` for rows of settings so they
    stack when they sit in the narrow side panel."""
    side = st.toggle("Settings beside the plot", True, key=f"{key}_side",
                     help="Off: settings sit above the plot in a box you can collapse, and the plot gets the full "
                          "width.")
    if side:
        left, right = st.columns(list(ratio), gap="medium")
        box = right.container(border=True, height=720)
        undo_reset(f"{key}_", box)
        return left, box, True
    box = st.expander("Plot settings", expanded=True, icon=":material/tune:")
    undo_reset(f"{key}_", box)
    return st.container(), box, False


def opt_cols(spec, side: bool) -> list:
    """``st.columns(spec)`` normally; in the side panel, one full-width row per item."""
    if side:
        n = spec if isinstance(spec, int) else len(spec)
        return [st.container() for _ in range(n)]
    return st.columns(spec)


def explain_error(e: BaseException, where: str = "this page") -> None:
    """A plain-language note in place of a crash (see :func:`problem`)."""
    problem(e, what=f"Part of {where} could not be shown with the current data")


def safe_render(module, ws) -> None:
    """Run a page; on an unexpected error show :func:`explain_error` instead of a red traceback."""
    from streamlit.runtime.scriptrunner_utils.exceptions import ScriptControlException

    st.session_state.pop(_CODE_KEY, None)
    st.session_state["_page_now"], st.session_state["_ws_now"] = module.id, ws
    try:
        module.render(ws)
    except ScriptControlException:
        raise
    except Exception as e:  # noqa: BLE001 - shown to the user as a note
        if os.environ.get("LABSEQ_STRICT"):  # tests: keep real errors visible
            raise
        explain_error(e, f"the {module.name} page")


class guarded:  # noqa: N801 - used like a function: ``with tabs[x], ui.guarded(x):``
    """Context manager: an error inside one tab or section becomes a plain-language note, the rest of the
    page keeps working."""

    def __init__(self, where: str):
        self.where = where

    def __enter__(self):
        return self

    def __exit__(self, kind, e, tb) -> bool:
        if e is None or not isinstance(e, Exception):
            return False
        from streamlit.runtime.scriptrunner_utils.exceptions import ScriptControlException

        if isinstance(e, ScriptControlException) or os.environ.get("LABSEQ_STRICT"):
            return False
        explain_error(e, f'"{self.where}"')
        return True


# --------------------------------------------------------------------------- undo / reset of settings panels


def _is_trigger(k: str) -> bool:
    """Buttons, uploads and the like: they have no setting to go back to and Streamlit refuses to set them."""
    try:
        from streamlit.runtime.state import get_session_state

        state = get_session_state()._state
        wid = state._key_id_mapper.get_id_from_key(k)
        md = state._new_widget_state.widget_metadata.get(wid) if wid else None
        return md is not None and md.value_type not in _KEEP_TYPES
    except Exception:  # noqa: BLE001 - Streamlit internals changed
        return False


def _in_panel(k: Any, prefix: str, exclude: tuple[str, ...], keys: tuple[str, ...] | None) -> bool:
    return (isinstance(k, str) and k.startswith(prefix) and k not in exclude and not _READ_ONLY.search(k)
            and (keys is None or k in keys) and not _is_trigger(k))


def _apply_settings(prefix: str, values: dict[str, Any], exclude: tuple[str, ...],
                    keys: tuple[str, ...] | None = None) -> None:
    ss = st.session_state
    kept = ss.setdefault("_kept_widgets", {})
    for k in [k for k in list(ss.keys()) if _in_panel(k, prefix, exclude, keys)]:
        if k not in values and _settable(ss[k]):
            del ss[k]
            kept.pop(k, None)
    for k, v in values.items():
        try:
            ss[k] = v
        except Exception:  # noqa: BLE001 - a widget that refuses to be set
            pass


def undo_reset(prefix: str, where=None, exclude: tuple[str, ...] = (), keys: tuple[str, ...] | None = None) -> None:
    """Undo (step back through the last 20 changes) and Reset (all to defaults) for every widget whose key
    starts with ``prefix`` (only ``keys`` if given). Call before the panel's widgets are drawn."""
    ss = st.session_state
    excl = (*exclude, f"{prefix}side", f"{prefix}undo", f"{prefix}reset")
    snap = {k: ss[k] for k in list(ss.keys()) if _in_panel(k, prefix, excl, keys) and _settable(ss[k])}
    hist = ss.setdefault(f"_undo_{prefix}", [])
    last = ss.get(f"_last_{prefix}")
    # a panel just reset to defaults ({}) gets its keys back as the widgets draw: not a change of its own
    if last and last != snap and not (set(last) - set(snap)) and all(snap.get(k) == v for k, v in last.items()):
        pass
    elif last and last != snap:
        hist.append(last)
        del hist[:-20]
    ss[f"_last_{prefix}"] = snap

    def undo():
        if hist:
            prev = hist.pop()
            _apply_settings(prefix, prev, excl, keys)
            ss[f"_last_{prefix}"] = prev

    def reset():
        if snap:
            hist.append(snap)
        _apply_settings(prefix, {}, excl, keys)
        ss[f"_last_{prefix}"] = {}

    area = where if where is not None else st
    c = area.columns(2)
    c[0].button("Undo", key=f"{prefix}undo", on_click=undo, disabled=not hist, icon=":material/undo:",
                width="stretch", help="Back to the settings before the last change.")
    c[1].button("Reset", key=f"{prefix}reset", on_click=reset, disabled=not snap,
                icon=":material/settings_backup_restore:", width="stretch",
                help="All settings of this panel back to their defaults (Undo brings them back).")


# --------------------------------------------------------------------------- sample sheet checker


def sheet_check(samples, data_samples=None, factors=None, where: str = "") -> list:
    """Show the sample sheet checker's findings (typos, missing replicates, unbalanced design)."""
    from labseq.analysis import sheetcheck as SC

    issues = SC.check(samples, data_samples, factors)
    label = "Sample sheet check" + (f" ({where})" if where else "")
    if not issues:
        st.success(f"{label}: no problems found.", icon=":material/check_circle:")
        return issues
    n_err = sum(i.level == "error" for i in issues)
    n_warn = sum(i.level == "warning" for i in issues)
    head = f"{label}: " + ", ".join(x for x in (f"{n_err} problem(s)" if n_err else "",
                                                f"{n_warn} thing(s) to check" if n_warn else "",
                                                "notes" if not (n_err or n_warn) else "") if x)
    with st.expander(head, expanded=bool(n_err or n_warn), icon=":material/rule:"):
        for i in issues:
            icon = {"error": ":material/error:", "warning": ":material/warning:"}.get(i.level, ":material/info:")
            (st.error if i.level == "error" else st.warning if i.level == "warning" else st.info)(i.text, icon=icon)
        st.caption("Fix the sheet in the table above (or in your file) and the check runs again.")
    return issues


# ------------------------------------------------------------------ path fields with Browse and drag-and-drop
def drop_limit(key: str) -> int:
    """The biggest file (MB) that can be dropped now in the box ``key`` of :func:`path_input`: the browser hands it over through the memory,
    then it is copied to the disk. The value stays while a file lies in the box, because a new limit would empty it."""
    import shutil

    import psutil

    from labseq import paths

    kept = f"_droplimit_{key}"
    if kept not in st.session_state or st.session_state.get(f"{key}_drop") is None:
        free = min(psutil.virtual_memory().available * 0.6, shutil.disk_usage(paths.user_dir()).free * 0.9) / 1e6
        st.session_state[kept] = int(free // 1000 * 1000) if free >= 1000 else max(int(free // 100 * 100), 50)
    return st.session_state[kept]


def _save_drop(key: str) -> None:
    """file_uploader callback: copy the dropped file to the app's folder and put its path in the text field."""
    from labseq import paths

    up = st.session_state.get(f"{key}_drop")
    if up is None:
        return
    d = paths.user_dir() / "dropped"
    d.mkdir(parents=True, exist_ok=True)
    target = d / Path(up.name).name
    if not (target.exists() and target.stat().st_size == up.size):
        try:
            with open(target, "wb") as fh:
                for chunk in iter(lambda: up.read(8 << 20), b""):
                    fh.write(chunk)
        except OSError:  # usually a full disk
            target.unlink(missing_ok=True)
            st.session_state[f"{key}_dropfail"] = f"{up.name} ({up.size / 1e9:.1f} GB) could not be copied: there is not enough free space on the disk."
            return
    st.session_state[key] = str(target)


def path_input(label: str, key: str, *, kind: str = "file", placeholder: str = "", help: str | None = None,
               value: str | None = None, drop: bool = True, drop_types: list[str] | None = None,
               prompt: str | None = None, max_drop_mb: int | None = None) -> str:
    """A path box with a **Browse…** button (the computer's own file or folder window) and, for files, a drop
    zone. Typing a path or a web address still works. ``kind``: "file", "folder" or "any" (both buttons).
    ``max_drop_mb``: a dropped file must be smaller than this (see :func:`drop_limit`).
    Returns the stripped path (quotes removed)."""
    from labseq.project import can_pick_folder, pick_file, pick_folder

    if value and key not in st.session_state:
        st.session_state[key] = value
    n_btn = 2 if kind == "any" else 1
    c = st.columns([5] + [1] * n_btn, vertical_alignment="bottom")
    text = c[0].text_input(label, key=key, placeholder=placeholder, help=help)
    start = text.strip().strip('"') or None
    if start and not Path(start).expanduser().exists():
        start = None
    elif start and Path(start).expanduser().is_file():
        start = str(Path(start).expanduser().parent)

    def _browse(folder: bool) -> None:
        p = (pick_folder(start, prompt or label) if folder else pick_file(start, prompt or label))
        if p:
            st.session_state[key] = p

    ok = can_pick_folder()
    tip = "Open your computer's own window to pick it." if ok else \
        "No file window is available here (on Linux, install zenity or kdialog). Type or drop the path instead."
    if kind in ("file", "any"):
        c[1].button("File…" if kind == "any" else "Browse…", key=f"{key}_browse", on_click=_browse, args=(False,),
                    disabled=not ok, width="stretch", help=tip, icon=":material/description:")
    if kind in ("folder", "any"):
        c[-1].button("Folder…" if kind == "any" else "Browse…", key=f"{key}_browse_dir", on_click=_browse,
                     args=(True,), disabled=not ok, width="stretch", help=tip, icon=":material/folder_open:")
    if drop and kind in ("file", "any"):
        st.file_uploader(f"…or drop a file here ({label.lower()})", key=f"{key}_drop", type=drop_types, max_upload_size=max_drop_mb,
                         on_change=_save_drop, args=(key,), label_visibility="collapsed",
                         help="A dropped file is copied into IBlabSeq's own folder (browsers do not pass the "
                              "original location); Browse… uses the file where it is.")
        fail = st.session_state.pop(f"{key}_dropfail", None)
        if fail:
            st.warning(f"{fail} Use **{'File…' if kind == 'any' else 'Browse…'}** instead: it opens the file where it is, without a copy.", icon=":material/hard_drive:")
    return text.strip().strip('"')
