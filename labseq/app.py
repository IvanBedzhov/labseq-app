"""The Streamlit app. Started by ``iblabseq`` (or ``labseq``) via ``labseq/gui/streamlit_app.py``."""

from __future__ import annotations

import streamlit as st

from labseq import autosave, project, settings, ui, version_label, views
from labseq import style as figure_style
from labseq.core.registry import CATEGORIES, Module, discover_modules
from labseq.core.workspace import Workspace
from labseq.settings import APP_NAME

PRIMARY = "#2f6fb0"


@st.cache_resource
def workspace() -> Workspace:
    """One workspace per app process: survives page reloads (the app is single-user and local)."""
    return Workspace()


@st.cache_resource
def modules() -> list[Module]:
    return discover_modules()


def library_page(mods: list[Module], ws: Workspace) -> None:
    st.title("Module library")
    st.write("Each analysis is a module. New ones can be added without changing the rest of the app.")
    for cat in [*CATEGORIES, *sorted({m.category for m in mods} - set(CATEGORIES))]:
        items = [m for m in mods if m.category == cat]
        if not items:
            continue
        st.subheader(cat)
        for m in items:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"{m.icon} **{m.name}**" + ("" if m.builtin else "  ·  _plugin_"))
                c1.caption(m.description)
                missing = m.missing(ws)
                c2.write(":green[Ready]" if not missing else ":gray[Needs " + ", ".join(missing) + "]")
    with st.container(border=True):
        st.markdown("**Coming next:** more single-cell pages (immune cells, dormancy, the uterus), and splicing / isoform analysis once salmon transcript or rMATS "
                    "outputs are part of your runs.")


# Sidebar groups (module id -> group). Plugins without an entry go to their own category.
GROUPS = ["Home", "Data", "Quality control", "Differential expression", "Comparisons & modules",
          "Enrichment & pathways", "Integration", "Figures & report"]
GROUP_OF = {"overview": "Home", "import": "Data", "gene_lists": "Data", "rnaseq_qc": "Quality control",
            "rnaseq_de": "Differential expression", "rna_browser": "Differential expression",
            "compare_de": "Comparisons & modules",
            "coexpression": "Comparisons & modules", "enrich_ora": "Enrichment & pathways",
            "enrich_gsea": "Enrichment & pathways", "tf_activity": "Enrichment & pathways",
            "signature_scores": "Enrichment & pathways", "figure_studio": "Figures & report",
            "report": "Figures & report", "history": "Figures & report",
            # chromatin (ChIP-seq, CUT&RUN, ATAC-seq)
            "chrom_import": "Data", "chrom_qc": "Quality control", "chrom_peaks": "Peaks",
            "chrom_diff": "Peaks", "chrom_annot": "Annotation & signal", "chrom_signal": "Annotation & signal",
            "chrom_browser": "Annotation & signal", "chrom_motifs": "Motifs & GO", "chrom_great": "Motifs & GO",
            "integrate": "Integration", "transposons": "Integration",
            # DNA methylation
            "meth_import": "Data", "meth_qc": "Quality control", "meth_diff": "Differential methylation",
            "meth_joint": "Differential methylation", "meth_regions": "Regions & signal",
            "meth_expression": "Integration", "meth_tools": "Regions & signal", "meth_locus": "Regions & signal",
            # single cell
            "sc_import": "Data", "sc_umap": "Explore", "sc_celltypes": "Explore", "sc_genes": "Explore",
            "sc_composition": "Compare", "sc_de": "Compare", "sc_pathways": "Compare", "sc_scores": "Compare",
            "sc_results": "Results", "sc_qc": "Prepare raw files", "sc_clusters": "Prepare raw files", "sc_naming": "Explore",
            "sc_pseudotime": "Paths & signals", "sc_signalling": "Paths & signals",
            "sc_wgcna": "Paths & signals"}
SC_GROUPS = ["Home", "Data", "Prepare raw files", "Explore", "Compare", "Paths & signals", "Results", "Figures & report"]
CHROM_GROUPS = ["Home", "Data", "Quality control", "Peaks", "Annotation & signal", "Motifs & GO", "Integration",
                "Figures & report"]
METH_GROUPS = ["Home", "Data", "Quality control", "Differential methylation", "Regions & signal", "Motifs & GO",
               "Integration", "Figures & report"]
METH_GROUP_OF = {"chrom_browser": "Regions & signal", "chrom_motifs": "Motifs & GO"}
SHARED = {"overview", "gene_lists", "figure_studio", "report", "history"}  # pages shown for every assay
NO_WORKFLOW = {"modules"}

# Colour-blind-safe status colours (Okabe & Ito) for the interface
CB_SAFE = {"theme.redColor": "#D55E00", "theme.greenColor": "#009E73", "theme.blueColor": "#0072B2",
           "theme.orangeColor": "#E69F00", "theme.yellowColor": "#F0E442", "theme.violetColor": "#CC79A7"}
HIGH_CONTRAST = {
    "light": {"theme.textColor": "#000000", "theme.backgroundColor": "#ffffff",
              "theme.secondaryBackgroundColor": "#e6e6e6", "theme.borderColor": "#000000",
              "theme.showWidgetBorder": True, "theme.linkUnderline": True},
    "dark": {"theme.textColor": "#ffffff", "theme.backgroundColor": "#000000",
             "theme.secondaryBackgroundColor": "#1f1f1f", "theme.borderColor": "#ffffff",
             "theme.showWidgetBorder": True, "theme.linkUnderline": True},
}
# Navy (matching the lab inventory site: near-black navy page, navy panels, bright blue accent) and Warm dark
# (dark brown page, yellow-orange accent). Each also comes with plots on white.
PALETTE_UI = {
    "navy": {"theme.backgroundColor": figure_style.NAVY_BG, "theme.secondaryBackgroundColor": "#111c31",
             "theme.textColor": "#e6ecf5", "theme.borderColor": "#24324d", "theme.showWidgetBorder": True},
    "warm": {"theme.backgroundColor": figure_style.WARM_BG, "theme.secondaryBackgroundColor": "#241d15",
             "theme.textColor": "#fdf4ec", "theme.borderColor": "#5c4520", "theme.showWidgetBorder": True},
}
# IBlabSeq Dark Yellow (the logo's colours), Gruvbox (the gruvbox dark palette) and Green (the "Scandinavian"
# theme of st_yled, MIT licence, (c) st_yled contributors / Jonathan Alles, EVOBYTE Digital Biology).
PALETTE_UI["darkyellow"] = {
    "theme.backgroundColor": figure_style.DARKYELLOW_BG, "theme.secondaryBackgroundColor": "#333336",
    "theme.textColor": "#ededed", "theme.borderColor": "#46464a", "theme.showWidgetBorder": True,
    "theme.grayTextColor": "#a0a0a0", "theme.sidebar.backgroundColor": "#2a2a2c",
    "theme.sidebar.secondaryBackgroundColor": "#333336", "theme.sidebar.textColor": "#ededed"}
PALETTE_UI["gruvbox"] = {
    "theme.backgroundColor": figure_style.GRUVBOX_BG, "theme.secondaryBackgroundColor": "#3c3836",
    "theme.textColor": "#ebdbb2", "theme.borderColor": "#504945", "theme.showWidgetBorder": True,
    "theme.grayTextColor": "#a89984", "theme.sidebar.backgroundColor": "#32302f",
    "theme.sidebar.secondaryBackgroundColor": "#3c3836", "theme.sidebar.textColor": "#ebdbb2"}
PALETTE_UI["green"] = {
    "theme.backgroundColor": "#F7F7F2", "theme.secondaryBackgroundColor": "#E8ECE6", "theme.textColor": "#1E2421",
    "theme.borderColor": "#CED7CE", "theme.showWidgetBorder": True, "theme.codeBackgroundColor": "#E3E8E1",
    "theme.dataframeBorderColor": "#C8D1C8", "theme.dataframeHeaderBackgroundColor": "#D8E0D7",
    "theme.sidebar.backgroundColor": "#EEF2EC", "theme.sidebar.secondaryBackgroundColor": "#E1E8E1",
    "theme.sidebar.textColor": "#222925"}
# White page and popovers with the Dark Yellow side panel; the selected page in the accent with black text.
# panelblue: the same with the colour-blind-safe Okabe-Ito blue (white text) instead of yellow.
for _pal in ("panelyellow", "panelblue", "panelduo"):
    PALETTE_UI[_pal] = {
        "theme.backgroundColor": "#ffffff", "theme.secondaryBackgroundColor": "#f2f2f3", "theme.textColor": "#1c1c1e",
        "theme.borderColor": "#d9d9dc", "theme.showWidgetBorder": True,
        "theme.sidebar.backgroundColor": "#2a2a2c", "theme.sidebar.secondaryBackgroundColor": "#333336",
        "theme.sidebar.textColor": "#ededed", "theme.sidebar.borderColor": "#46464a"}
PANEL_THEMES = {"panelyellow", "panelblue", "panelduo"}
PANEL_ACCENT = {"panelduo": "#f5c518"}  # panelduo: blue page accent, yellow side panel (selection, logo)
PALETTE_ACCENT = {"panelyellow": "#f5c518", "panelblue": "#0072b2", "panelduo": "#0072b2", "light": PRIMARY,
                  "dark": "#6aa5e6",
                  "navy": "#2e6fdc", "warm": "#eab308",
                  "darkyellow": "#f5c518", "gruvbox": "#fabd2f", "green": "#5B8C7D"}
PALETTE_LINK = {"green": "#4A7B6C"}
_EXTRA_KEYS = sorted({k for v in PALETTE_UI.values() for k in v})
UI_KEYS = tuple(dict.fromkeys(("theme.primaryColor", "theme.linkColor", "theme.textColor", "theme.backgroundColor",
                               "theme.secondaryBackgroundColor", "theme.borderColor", "theme.showWidgetBorder",
                               "theme.linkUnderline", "theme.sidebar.primaryColor", "theme.sidebar.linkColor",
                               *_EXTRA_KEYS, *CB_SAFE)))


def themed_logo(accent: str) -> str:
    """The sidebar logo with "IB" and "Seq" in the theme's accent colour ("lab" stays grey)."""
    import re

    from labseq.paths import cache_dir

    accent = accent if re.fullmatch(r"#[0-9a-fA-F]{6}", accent or "") else "#D19A1F"
    out = cache_dir("logo") / f"logo_{accent[1:].lower()}.svg"
    if not out.exists():
        svg = paths_data("logo.svg").read_text(encoding="utf-8")
        out.write_text(svg.replace('fill="#D19A1F"', f'fill="{accent}"'), encoding="utf-8")
    return str(out)


def ui_options(name: str, accent: str = "", contrast: bool = False, cb_safe: bool = False) -> dict:
    """Streamlit theme options for the app theme, accent colour and accessibility modes."""
    pal = figure_style.palette(name) if figure_style.palette(name) in PALETTE_ACCENT else "light"
    base = "light" if pal in figure_style.LIGHT_PALETTES else "dark"
    primary = accent or PALETTE_ACCENT[pal]
    if cb_safe and not accent:
        primary = "#0072B2" if base == "light" else "#56B4E9"
    opts: dict = {k: None for k in UI_KEYS}
    opts["theme.base"] = base
    opts["theme.primaryColor"] = primary
    opts["theme.linkColor"] = primary if accent else PALETTE_LINK.get(pal, primary)
    opts.update(PALETTE_UI.get(pal, {}))
    if any(k.startswith("theme.sidebar.") for k in PALETTE_UI.get(pal, {})):
        side = PANEL_ACCENT.get(pal) if not accent else None
        opts["theme.sidebar.primaryColor"] = side or primary
        opts["theme.sidebar.linkColor"] = side or opts["theme.linkColor"]
    if contrast:
        opts.update(HIGH_CONTRAST[base])
    if cb_safe:
        opts.update(CB_SAFE)
    return opts


def apply_theme(name: str, accent: str = "", contrast: bool = False, cb_safe: bool = False) -> bool:
    """Set Streamlit's colours for the chosen theme. Returns True if they changed (the page must reload)."""
    from streamlit import config

    figure_style.set_theme(name)
    changed = False
    for k, v in ui_options(name, accent, contrast, cb_safe).items():
        if config.get_option(k) != v:
            config.set_option(k, v)
            changed = True
    return changed


def _prefs() -> dict:
    """Interface settings: the widgets' values when present, else the saved ones."""
    saved = settings.load()
    ss = st.session_state
    return {"name": ss.get("app_theme") or saved.get("theme", figure_style.DEFAULT_THEME),
            "accent": ss.get("ui_accent", saved.get("accent", "")) or "",
            "contrast": bool(ss.get("ui_contrast", saved.get("contrast", False))),
            "cb_safe": bool(ss.get("ui_cbsafe", saved.get("cb_safe", False)))}


def _save_prefs() -> None:
    p = _prefs()
    settings.save(theme=p["name"], accent=p["accent"], contrast=p["contrast"], cb_safe=p["cb_safe"])


def theme_picker() -> None:
    with st.popover("Appearance", icon=":material/contrast:", width="stretch"):
        p = _prefs()
        name = p["name"] if p["name"] in figure_style.THEMES else figure_style.DEFAULT_THEME
        ui._sync("app_palette", figure_style.palette(name))
        ui._sync("app_white_plots", figure_style.white_plots(name))

        def _set_theme():
            # clicking the selected theme again clears the control: keep the theme then
            pal = st.session_state.get("app_palette") or figure_style.palette(name)
            white = pal not in figure_style.LIGHT_PALETTES and st.session_state.get("app_white_plots")
            st.session_state["app_theme"] = pal + ("_white_plots" if white else "")
            _save_prefs()

        st.segmented_control("Theme", list(figure_style.UI_PALETTES), key="app_palette",
                             format_func=figure_style.UI_PALETTES.get, on_change=_set_theme,
                             help="Navy is a blue dark theme, Warm dark a brown one with a yellow-orange accent, "
                                  "IBlabSeq Dark Yellow the logo's charcoal and yellow, Gruvbox the warm retro "
                                  "palette, Green a calm light sage theme, Light with dark panel a white page with the Dark Yellow side "
                                  "panel (yellow, or colour-blind-safe blue).")
        st.toggle("Plots on white", key="app_white_plots", on_change=_set_theme,
                  disabled=figure_style.palette(name) in figure_style.LIGHT_PALETTES,
                  help="With a dark theme, keep plots and heatmaps on white, as they will be published. "
                       "Exports are always on white.")
        ui._sync("ui_accent_pick", p["accent"] or PRIMARY)
        c = st.columns([2, 1])
        c[0].color_picker("Accent colour (buttons, links, selected tabs)", key="ui_accent_pick",
                          on_change=lambda: (st.session_state.__setitem__("ui_accent",
                                                                          st.session_state["ui_accent_pick"]),
                                             _save_prefs()))
        c[1].button("Default", key="ui_accent_reset", help="Back to the theme's own accent colour",
                    on_click=lambda: (st.session_state.__setitem__("ui_accent", ""), _save_prefs()))
        ui._sync("ui_contrast", p["contrast"])
        st.toggle("High contrast", key="ui_contrast", on_change=_save_prefs,
                  help="Black and white text and backgrounds, visible borders around every field, underlined links.")
        ui._sync("ui_cbsafe", p["cb_safe"])
        st.toggle("Colour-blind-safe interface", key="ui_cbsafe", on_change=_save_prefs,
                  help="Messages, badges and the accent use the Okabe-Ito colours, which stay distinct with red-"
                       "green colour blindness. (Plot colours are set in the Figure studio.)")
        saved = settings.load()
        ui._sync("ui_updates", bool(saved.get("check_updates", True)))
        st.toggle("Check for new versions (once a day)", key="ui_updates",
                  on_change=lambda: settings.save(check_updates=bool(st.session_state["ui_updates"])),
                  help="Asks GitHub for the latest release number; nothing about you or your data is sent.")


def _stopped_page(kind: str) -> None:
    """What the page shows after Quit / Restart (the server is about to end)."""
    if kind == "restart":
        title, text = "Restarting IBlabSeq…", "This page reconnects by itself in a few seconds."
    else:
        title, text = "IBlabSeq has stopped.", "You can close this window. Start it again from the launcher or app."
    st.markdown(f"<div style='margin:16vh auto 0;text-align:center'><h2>{title}</h2><p>{text}</p></div>",
                unsafe_allow_html=True)
    if kind == "restart":  # reload once the new copy answers (the old one has ended by then)
        st.html("""<script>(function(){const t0=Date.now();function poll(){
fetch('_stcore/health',{cache:'no-store'}).then(r=>{if(r.ok&&Date.now()-t0>4000){location.reload()}else{setTimeout(poll,1000)}})
.catch(()=>setTimeout(poll,1000))}setTimeout(poll,4000)})()</script>""", unsafe_allow_javascript=True)


def _quit() -> None:
    from labseq import lifecycle

    lifecycle.quit_app()
    st.session_state["_app_stopping"] = "quit"
    st.rerun()


def _restart() -> None:
    from labseq import lifecycle

    try:
        lifecycle.restart_app()
    except OSError as e:
        st.error(f"IBlabSeq could not restart itself ({e}). Quit and start it again instead.")
        return
    st.session_state["_app_stopping"] = "restart"
    st.rerun()


def help_panel(ws) -> None:
    """Version, What's new, Check my installation, Report a problem, update channel."""
    from labseq import about

    st.markdown(f"**{APP_NAME}**, Bedzhov lab  \n{version_label()}")
    t = st.segmented_control("Help", ["What's new", "Check installation", "Report a problem", "Updates"],
                             default="What's new", key="help_tab", label_visibility="collapsed")
    if t == "What's new":
        st.markdown(about.changelog())
    elif t == "Check installation":
        st.caption("Checks the libraries, secure-connection certificates, folders and file windows this app needs.")
        net_ok = st.toggle("Also test the internet connection", False, key="help_check_net",
                           help="Contacts GitHub and the genome-sequence server once. Nothing about you is sent.")
        if st.button("Check my installation", key="help_check", icon=":material/fact_check:", width="stretch"):
            st.session_state["help_check_res"] = about.check_installation(network=net_ok)
        res = st.session_state.get("help_check_res")
        if res is not None:
            bad = int((res[""] == "❌").sum())
            (st.error if bad else st.success)(f"{bad} problem(s) found." if bad else "Everything this app needs is "
                                              "in place.", icon=":material/fact_check:")
            # a plain table: in popovers opened from a dark side panel, the data grid would be drawn dark
            rows = ["| " + " | ".join(str(c) or " " for c in res.columns) + " |",
                    "|" + "---|" * len(res.columns)]
            rows += ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in res.itertuples(index=False)]
            st.markdown("\n".join(rows))
    elif t == "Report a problem":
        st.caption("Describe what happened, download the report (versions, checks and the app's log; none of your "
                   "data) and send it with the GitHub form or by e-mail to the lab's bioinformatics contact.")
        desc = st.text_area("What happened, and what did you expect?", key="help_problem_text", height=110)
        title = st.text_input("Short title", key="help_problem_title", placeholder="e.g. Volcano plot is empty")
        page = ws.ui.get("last_page", "")
        st.download_button("Download the problem report",
                           lambda: about.problem_report(desc, page, st.session_state.get("recent_errors"),
                                                        about.check_installation()),
                           "IBlabSeq_problem_report.txt", "text/plain", key="help_problem_dl",
                           icon=":material/download:", width="stretch")
        st.link_button("Open the GitHub problem form", about.issue_url(title, page), icon=":material/bug_report:",
                       width="stretch", help="Needs a free GitHub account. Drag the downloaded report into the form.")
    else:
        ch = about.channel()
        new = st.radio("Update channel", ["stable", "beta"], index=0 if ch == "stable" else 1, key="help_channel",
                       captions=["Tested releases only.", "Every new build as soon as it passes the checks: new "
                                 "features earlier, more likely to have problems."])
        if new != ch:
            about.set_channel(new)
            st.toast(f"Update channel: {new}. Checking for updates now.")
            from labseq import updates

            updates.check_in_background(force=True)


def whats_new_notice() -> None:
    """Once after an update: point to What's new."""
    seen = settings.load().get("seen_version", "")
    now = version_label(short=True)
    if not seen:  # first start: nothing to announce
        settings.save(seen_version=now)
        return
    if seen == now:
        return
    with st.container(border=True):
        st.markdown(f":material/celebration: **Updated to {now}.** See *Help > What's new*.")
        if st.button("OK", key="ui_whatsnew_ok", width="stretch"):
            settings.save(seen_version=now)
            st.rerun()


def update_notice() -> None:
    from labseq import updates

    updates.check_in_background()
    tag = updates.available()
    if not tag:
        return
    with st.container(border=True):
        page = updates.PAGE_ALL if "beta" in tag else updates.PAGE
        st.markdown(f":material/new_releases: **{APP_NAME} {tag.lstrip('v')} is available** "
                    f"(you have {version_label(short=True)}). [Download it]({page})")
        if st.button("Not now", key="ui_update_dismiss", width="stretch"):
            settings.save(update_dismissed=tag)
            st.rerun()


def sidebar_groups(mods: list[Module], assay: str) -> dict[str, list[Module]]:
    """Sidebar sections of an assay in order: the assay's pages, then Integration (Transposable elements,
    Integrate), then Figures & report always last (Ivan, 2026-12-21)."""
    out: dict[str, list[Module]] = {g: [] for g in (GROUPS if assay == "rna" else METH_GROUPS if assay == "meth" else SC_GROUPS if assay == "scrna"
                                                    else CHROM_GROUPS)}
    for m in mods:
        if not (assay in m.assays or m.id in SHARED) or (m.id == "overview" and assay not in m.assays):
            continue
        group = (METH_GROUP_OF.get(m.id) if assay == "meth" else None) or GROUP_OF.get(m.id, m.category)
        out.setdefault(group, []).append(m)
    out["Figures & report"] = out.pop("Figures & report")
    return out


def main() -> None:
    from labseq import net

    net.use_certifi_everywhere()
    st.set_page_config(page_title=APP_NAME, page_icon=str(paths_data("logo_icon.svg")), layout="wide")
    p = _prefs()
    if apply_theme(p["name"], p["accent"], p["contrast"], p["cb_safe"]):
        st.rerun()
    stopping = st.session_state.get("_app_stopping")
    if stopping:
        _stopped_page(stopping)
        st.stop()
    ui.stopped_note()
    from streamlit import config

    dark = figure_style.palette(p["name"]) not in figure_style.LIGHT_PALETTES
    primary = config.get_option("theme.primaryColor") or PRIMARY
    if figure_style.palette(p["name"]) in PANEL_THEMES:
        ui.panel_css(primary, None if p["accent"] else PANEL_ACCENT.get(figure_style.palette(p["name"])))
    ui.tab_css(primary, config.get_option("theme.secondaryBackgroundColor") or ("#262730" if dark else "#f0f2f6"),
               ui.text_on(primary))
    ws = workspace()
    mods = modules()
    from labseq import chromui

    if chromui.top_bar(ws, theme_picker):
        st.rerun()
    figure_style.use(ws.style)
    if ws.samples is not None:
        ws.style.assign_levels(ws.factor_levels())  # same colour per group in every plot

    def page_for(m: Module):
        page = st.Page(lambda m=m: ui.safe_render(m, ws), title=m.name, icon=m.icon, url_path=m.id,
                       default=m.id == home)
        ui.PAGES[m.id] = page
        return page

    rna = ws.assay == "rna"
    home = "sc_import" if ws.assay == "scrna" else "overview"  # the single-cell Open page is its overview too
    meth = ws.assay == "meth"
    ui.PAGES.clear()
    sections: dict[str, list] = {g: [page_for(m) for m in ms] for g, ms in sidebar_groups(mods, ws.assay).items()}
    sections["Figures & report"].append(st.Page(lambda: library_page(mods, ws), title="Module library",
                                                icon=":material/extension:", url_path="modules"))
    nav = st.navigation({("" if g == "Home" else g): v for g, v in sections.items() if v})
    pending = st.session_state.pop("_open_page", None)  # a page of another assay, asked for before the switch
    if pending in ui.PAGES:
        st.switch_page(ui.PAGES[pending])

    logo_acc = {"panelblue": "#56b4e9", "panelduo": "#f5c518"}.get(figure_style.palette(p["name"]))
    st.logo(themed_logo(logo_acc if logo_acc and not p["accent"] else primary), icon_image=str(paths_data("logo_icon.svg")), size="large")
    with st.sidebar:
        cd = ws.chrom_data()
        if meth and cd is not None and getattr(cd, "cpg", None) is not None:
            st.caption(f"**Data:** {len(cd.samples)} samples · {len(cd.cpg):,} CpGs")
        elif ws.assay == "scrna" and cd is not None:
            st.caption(f"**Data:** {cd.n_cells:,} cells · {len(cd.levels('celltype'))} cell types · {len(cd.samples)} replicates")
        elif not rna and cd is not None:
            st.caption(f"**Data:** {chromui.summary_line(cd)}")
        if rna and ws.counts is not None:
            n = ws.counts.counts.shape[1]
            ex = len(ws.excluded)
            st.caption(f"**Data:** {n - ex} samples" + (f" ({ex} excluded)" if ex else "")
                       + f" · {ws.counts.counts.shape[0]:,} genes")
            n_de = len(ws.store("de"))
            if n_de:
                st.caption(f"**Comparisons:** {n_de}")
        project.sidebar(ws)
        views.sidebar(ws)
        c = st.columns(2)
        with c[0].popover("Glossary", icon=":material/menu_book:", width="stretch"):
            ui.glossary()
        with c[1].popover("Help", icon=":material/help:", width="stretch"):
            help_panel(ws)
        c = st.columns(2)
        with c[0].popover("Restart", icon=":material/restart_alt:", width="stretch"):
            st.caption("Starts IBlabSeq again (a few seconds); this page reconnects by itself. "
                       + autosave.quit_note())
            if st.button("Restart now", key="app_restart", icon=":material/restart_alt:", type="primary"):
                _restart()
        with c[1].popover("Quit", icon=":material/power_settings_new:", width="stretch"):
            st.caption("Ends IBlabSeq completely (closing the window does so too, after a short while). "
                       + autosave.quit_note())
            if st.button("Quit IBlabSeq", key="app_quit", icon=":material/power_settings_new:", type="primary"):
                _quit()
        ui.resource_status()
        update_notice()
        whats_new_notice()
        st.caption(f"{APP_NAME} {version_label()}")
    page_id = nav.url_path or home
    ws.ui["last_page"] = nav.title
    if ws.ui.get("page_id") != page_id:
        st.session_state["_visit"] = st.session_state.get("_visit", 0) + 1
    ws.ui["page_id"] = page_id
    if page_id == "rnaseq_qc" and ws.counts is not None:
        ws.ui["visited_rnaseq_qc"] = True
    if page_id.startswith(("chrom_", "meth_", "sc_")) and ws.assay != "rna":
        ws.ui[f"visited_{page_id}_{ws.assay}"] = True
    if page_id not in NO_WORKFLOW:
        ui.workflow_bar(ws, page_id)
    ui.remember_widgets(restore=True)
    try:
        nav.run()
    except Exception as e:  # noqa: BLE001 - one page's problem should explain itself, not crash the app
        ui.problem(e, what=f"{nav.title} could not finish")
    ui.remember_widgets(restore=False)
    autosave.watch(ws, ui.widget_values())
    ui.references(page=page_id)



def paths_data(name: str):
    from labseq.paths import data_dir

    return data_dir() / name
