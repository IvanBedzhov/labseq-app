"""Figure style shared by every plot: palettes, fonts, text size, journal widths, group colours.

One :class:`FigureStyle` is active at a time (the app is single-user). The interactive
plots (:mod:`labseq.plots`) and the static exports (:mod:`labseq.static_plots`) both read
it, so a change in the *Figure studio* applies everywhere, including figures already
added to the report when they are exported.

Colours per group are remembered: once ``KO`` is orange it stays orange in the PCA, the
heatmap annotation bar and the gene plots.
"""

from __future__ import annotations

import contextvars
import functools
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import Any

# Categorical palettes. The first two are safe for the common forms of colour blindness.
PALETTES: dict[str, list[str]] = {
    "Okabe-Ito (colour-blind safe)": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
                                      "#F0E442", "#000000"],
    "Paul Tol bright (colour-blind safe)": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377",
                                            "#BBBBBB"],
    "IBlabSeq": ["#2f6fb0", "#e08a2c", "#3a9a6a", "#c8443b", "#7b5ea7", "#8c6d4f", "#d36fa8", "#6f7782",
               "#a9a23a", "#33a7b5"],
    "Tableau 10": ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7",
                   "#9C755F", "#BAB0AC"],
    "Set2 (pastel)": ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"],
    "Dark2": ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666"],
    "Greys (print)": ["#222222", "#777777", "#AAAAAA", "#444444", "#CCCCCC", "#999999"],
}

# Up / down colours for volcano, MA, GSEA bars, fold-change heatmaps.
UP_DOWN: dict[str, tuple[str, str]] = {
    "Red / blue": ("#c8443b", "#2f6fb0"),
    "Orange / blue (colour-blind safe)": ("#D55E00", "#0072B2"),
    "Purple / green": ("#7B3294", "#008837"),
    "Magenta / teal": ("#C51B7D", "#2A9D8F"),
    "Black / grey": ("#222222", "#888888"),
}

# Continuous colour maps (matplotlib names). Plotly figures get the same colours through cscale(), so
# any matplotlib map works on screen and in exports.
DIVERGING = {"RdBu_r": "Blue – white – red", "PuOr_r": "Purple – white – orange", "PiYG_r": "Green – white – pink",
             "BrBG_r": "Teal – white – brown", "PRGn_r": "Green – white – purple", "RdYlBu_r": "Blue – yellow – red",
             "RdYlGn_r": "Green – yellow – red", "Spectral_r": "Spectral", "coolwarm": "Cool – warm (soft)",
             "bwr": "Blue – white – red (bright)", "vlag": "Vlag (muted blue – red)", "icefire": "Ice – fire (dark centre)",
             "seismic": "Seismic (dark ends)"}
SEQUENTIAL = {"viridis": "Viridis", "magma": "Magma", "inferno": "Inferno", "plasma": "Plasma", "cividis": "Cividis",
              "mako": "Mako", "rocket": "Rocket", "turbo": "Turbo (rainbow)", "Blues": "Blues", "Reds": "Reds",
              "Greens": "Greens", "Purples": "Purples", "Oranges": "Oranges", "YlOrRd": "Yellow – orange – red",
              "YlGnBu": "Yellow – green – blue", "Greys": "Greys"}


def _cmap(name: str):
    import matplotlib

    try:
        return matplotlib.colormaps[name]
    except KeyError:
        try:
            import seaborn.cm  # noqa: F401 - registers mako, rocket, vlag, icefire
            return matplotlib.colormaps[name]
        except Exception:  # noqa: BLE001
            return matplotlib.colormaps["RdBu_r" if name in DIVERGING else "viridis"]


def cmap_name(name: str, reverse: bool = False) -> str:
    """A colour map name that matplotlib knows (registering seaborn's maps if needed), reversed if asked."""
    name = name or "viridis"
    if reverse:
        name = name[:-2] if name.endswith("_r") else name + "_r"
    _cmap(name)
    return name


def cscale(name: str, n: int = 11) -> list[list]:
    """The colour map as a Plotly colorscale ([[0, '#..'], ..., [1, '#..']])."""
    from matplotlib.colors import to_hex

    cm = _cmap(name)
    return [[i / (n - 1), to_hex(cm(i / (n - 1)))] for i in range(n)]

# Width of one / two journal columns in mm. Heights follow the plot's own aspect ratio.
JOURNALS: dict[str, dict[str, float] | None] = {
    "Screen (no fixed width)": None,
    "Nature: 1 column (89 mm)": {"width_mm": 89, "font": 7},
    "Nature: 1.5 columns (120 mm)": {"width_mm": 120, "font": 7},
    "Nature: 2 columns (183 mm)": {"width_mm": 183, "font": 7},
    "Cell: 1 column (85 mm)": {"width_mm": 85, "font": 7},
    "Cell: 1.5 columns (114 mm)": {"width_mm": 114, "font": 7},
    "Cell: 2 columns (174 mm)": {"width_mm": 174, "font": 7},
    "Science: 1 column (55 mm)": {"width_mm": 55, "font": 7},
    "Science: 2 columns (120 mm)": {"width_mm": 120, "font": 7},
    "Science: 3 columns (183 mm)": {"width_mm": 183, "font": 7},
    "PNAS / eLife: 1 column (87 mm)": {"width_mm": 87, "font": 7},
    "Poster / slides (240 mm)": {"width_mm": 240, "font": 14},
}

# Plot kinds whose appearance can be tuned separately (Figure studio, or "Appearance" under a plot).
PLOT_KINDS: dict[str, str] = {
    "volcano": "Volcano plot",
    "ma": "MA plot",
    "heatmap": "Heatmap",
    "gene": "Gene plots",
    "qc": "QC plots (PCA, reads, correlation)",
    "compare": "Compare comparisons (UpSet, Venn, fold change)",
    "ora": "GO & pathway plots",
    "gsea": "GSEA plots",
    "activity": "TF / pathway activity and gene-set scores",
    "modules": "Co-expression modules (WGCNA)",
    "chromatin": "Peaks & signal (profiles, annotation, motifs, tracks)",
    "singlecell": "Single-cell plots (UMAP, violins, dots per replicate)",
}

# Fields a plot kind may override; everything else is shared by all plots.
OVERRIDABLE = ("palette", "up_down", "up_color", "down_color", "ns_color", "highlight_color", "diverging",
               "sequential", "reverse_diverging", "reverse_sequential", "font_size", "export_font_size", "title_scale", "label_size", "point_size",
               "opacity", "grid", "legend", "height_scale", "export_scale", "outline")
LEGENDS = ["auto", "right", "bottom", "top", "none"]

FONTS = ["Arial", "Helvetica", "Inter", "Calibri", "Times New Roman", "DejaVu Sans"]
NS_COLOR = "#b9bcc2"
HIGHLIGHT_COLOR = "#f0b400"


@dataclass
class FigureStyle:
    palette: str = "IBlabSeq"
    up_down: str = "Red / blue"
    diverging: str = "RdBu_r"
    sequential: str = "viridis"
    reverse_diverging: bool = False
    reverse_sequential: bool = False
    font: str = "Arial"
    font_size: float = 13.0  # interactive (screen) base size, px
    export_font_size: float = 8.0  # static export base size, pt
    title_scale: float = 1.15
    label_size: float = 0.85  # gene labels relative to the base size
    point_size: float = 1.0  # multiplier
    journal: str = "Screen (no fixed width)"
    custom_width_mm: float = 0.0  # overrides the journal width when > 0
    dpi: int = 300
    group_colors: dict[str, str] = field(default_factory=dict)  # colours picked by hand: level -> colour
    group_order: list[str] = field(default_factory=list)  # levels in the order first seen (palette position)
    up_color: str = ""  # custom up / down colours ("" = the up_down preset)
    down_color: str = ""
    ns_color: str = NS_COLOR
    highlight_color: str = HIGHLIGHT_COLOR
    opacity: float = 1.0  # multiplier for point opacity
    grid: bool = False
    legend: str = "auto"  # auto (each plot's default) / right / bottom / top / none
    height_scale: float = 1.0  # screen plot height multiplier
    export_scale: float = 1.0  # export height multiplier (width follows the journal preset)
    outline: bool = False  # thin dark outline around points
    line_scale: float = 1.0  # axis and line widths (thicker for slides and posters)
    background: str = "white"  # "white", or "dark" for dark slides (screen and exports)
    kinds: dict[str, dict[str, Any]] = field(default_factory=dict)  # plot kind -> overridden fields

    # --------------------------------------------------------------- colours
    @property
    def colors(self) -> list[str]:
        return PALETTES.get(self.palette, PALETTES["IBlabSeq"])

    @property
    def up(self) -> str:
        return self.up_color or UP_DOWN.get(self.up_down, UP_DOWN["Red / blue"])[0]

    @property
    def down(self) -> str:
        return self.down_color or UP_DOWN.get(self.up_down, UP_DOWN["Red / blue"])[1]

    def palette_color(self, level: str) -> str:
        """The palette colour of a group level (its position among the levels seen so far)."""
        level = str(level)
        if level not in self.group_order:
            self.group_order.append(level)
        return self.colors[self.group_order.index(level) % len(self.colors)]

    def color_for(self, level: str) -> str:
        """Colour of a group level: picked by hand, else its palette colour. Changing the palette
        recolours every group that was not picked by hand."""
        level = str(level)
        base = self.palette_color(level)
        return self.group_colors.get(level, base)

    def set_group_color(self, level: str, color: str) -> None:
        level = str(level)
        if color.lower() == self.palette_color(level).lower():
            self.group_colors.pop(level, None)
        else:
            self.group_colors[level] = color

    def assign_levels(self, levels: list[str]) -> None:
        for lvl in levels:
            self.palette_color(lvl)

    def reset_group_colors(self, levels: list[str] | None = None) -> None:
        """Forget hand-picked colours; groups take their palette colours (in the order of ``levels``)."""
        self.group_colors = {}
        if levels:
            self.group_order = [str(x) for x in levels]

    @property
    def div_cmap(self) -> str:
        """Diverging map name with the reverse switch applied (matplotlib)."""
        return cmap_name(self.diverging, self.reverse_diverging)

    @property
    def seq_cmap(self) -> str:
        return cmap_name(self.sequential, self.reverse_sequential)

    @property
    def div_scale(self) -> list[list]:
        """Diverging colours for Plotly."""
        return cscale(self.div_cmap)

    @property
    def seq_scale(self) -> list[list]:
        return cscale(self.seq_cmap)

    # ------------------------------------------------------- plot kinds
    def for_kind(self, kind: str | None) -> FigureStyle:
        """This style with a plot kind's own settings applied (e.g. other colours for volcano plots)."""
        ov = self.kinds.get(kind or "", {})
        if not ov:
            return self
        ok = {f.name for f in fields(self)}
        new = replace(self, **{k: v for k, v in ov.items() if k in ok and k in OVERRIDABLE})
        # share the (mutable) group colours so a group keeps its colour in every kind
        new.group_colors = self.group_colors
        new.group_order = self.group_order
        new.kinds = self.kinds
        return new

    def set_kind(self, kind: str, name: str, value: Any) -> None:
        if name not in OVERRIDABLE:
            raise KeyError(name)
        self.kinds.setdefault(kind, {})[name] = value

    def reset_kind(self, kind: str) -> None:
        self.kinds.pop(kind, None)

    # ------------------------------------------------------------------ sizes
    @property
    def width_mm(self) -> float | None:
        if self.custom_width_mm and self.custom_width_mm > 0:
            return float(self.custom_width_mm)
        j = JOURNALS.get(self.journal)
        return float(j["width_mm"]) if j else None

    def fit(self, figsize: tuple[float, float]) -> tuple[float, float]:
        """Scale a default figure size (inches) to the journal width, keeping the aspect ratio."""
        w = self.width_mm
        if not w:
            return figsize
        target = w / 25.4
        k = target / figsize[0]
        return target, figsize[1] * k

    def mpl_rc(self) -> dict:
        fs = self.export_font_size
        return {
            "font.family": "sans-serif",
            "font.sans-serif": [self.font, "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": fs,
            "axes.titlesize": fs * self.title_scale,
            "axes.labelsize": fs,
            "xtick.labelsize": fs * 0.9,
            "ytick.labelsize": fs * 0.9,
            "legend.fontsize": fs * 0.85,
            "figure.dpi": 100,
            "savefig.dpi": self.dpi,
            "axes.prop_cycle": __import__("cycler").cycler(color=self.colors),
            "image.cmap": self.seq_cmap,
            "axes.grid": bool(self.grid),
            "grid.color": "#e3e5e8",
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "axes.linewidth": 0.8 * self.line_scale,
            "lines.linewidth": 1.5 * self.line_scale,
            "xtick.major.width": 0.8 * self.line_scale,
            "ytick.major.width": 0.8 * self.line_scale,
            # always the full set: rcParams are global, so a dark figure must not leave its colours behind
            **(_DARK_RC if self.background == "dark" else _LIGHT_RC),
        }

    # ------------------------------------------------------------------ resets and presets
    def reset_defaults(self) -> None:
        """Every look setting back to the app's defaults, for all figures (plot kinds lose their own settings).
        Journal width, resolution and hand-picked group colours are kept."""
        d = FigureStyle()
        for f in (*OVERRIDABLE, "font", "line_scale", "background"):
            setattr(self, f, getattr(d, f))
        self.kinds = {}

    def reset_kind_defaults(self, kind: str) -> None:
        """One plot kind back to the app's defaults, whatever the settings of all figures are."""
        d = FigureStyle()
        self.kinds[kind] = {f: getattr(d, f) for f in OVERRIDABLE if getattr(self, f) != getattr(d, f)}
        if not self.kinds[kind]:
            self.kinds.pop(kind)

    def apply_preset(self, name: str) -> None:
        """A plot theme preset (Classic, Minimal, Presentation, Poster, Dark slides) on top of the defaults."""
        keep = (self.journal, self.custom_width_mm, self.dpi, self.palette, self.diverging, self.sequential,
                self.reverse_diverging, self.reverse_sequential, self.up_down, self.up_color, self.down_color)
        self.reset_defaults()
        (self.journal, self.custom_width_mm, self.dpi, self.palette, self.diverging, self.sequential,
         self.reverse_diverging, self.reverse_sequential, self.up_down, self.up_color, self.down_color) = keep
        for k, v in PLOT_PRESETS[name].items():
            setattr(self, k, v)

    def apply_journal(self) -> None:
        """Pick the text size a journal preset expects."""
        j = JOURNALS.get(self.journal)
        if j:
            self.export_font_size = float(j["font"])


_DARK_RC = {"figure.facecolor": "#1b1d22", "axes.facecolor": "#1b1d22", "savefig.facecolor": "#1b1d22",
            "text.color": "#f2f3f5", "axes.labelcolor": "#f2f3f5", "axes.edgecolor": "#c9ccd1",
            "xtick.color": "#c9ccd1", "ytick.color": "#c9ccd1", "grid.color": "#3a3f47",
            "legend.labelcolor": "#f2f3f5"}

_LIGHT_RC = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
             "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
             "xtick.color": "black", "ytick.color": "black", "grid.color": "#e3e5e8",
             "legend.labelcolor": "None"}
assert set(_LIGHT_RC) == set(_DARK_RC)

# Plot theme presets: a starting point; every setting can still be changed afterwards.
PLOT_PRESETS: dict[str, dict[str, Any]] = {
    "Classic": {"grid": True, "outline": True, "legend": "auto"},
    "Minimal": {"grid": False, "outline": False, "line_scale": 0.8, "title_scale": 1.0},
    "Presentation": {"font_size": 18.0, "export_font_size": 14.0, "title_scale": 1.25, "label_size": 1.0,
                     "point_size": 1.6, "line_scale": 1.8, "height_scale": 1.2},
    "Poster": {"font_size": 22.0, "export_font_size": 20.0, "title_scale": 1.3, "label_size": 1.0,
               "point_size": 2.0, "line_scale": 2.2, "height_scale": 1.3, "journal": "Poster / slides (240 mm)"},
    "Dark slides": {"font_size": 18.0, "export_font_size": 14.0, "title_scale": 1.25, "label_size": 1.0,
                    "point_size": 1.6, "line_scale": 1.8, "height_scale": 1.2, "background": "dark"},
}
PRESET_HELP = {
    "Classic": "White background, light grid, outlined points.",
    "Minimal": "No grid, thin lines, smaller titles.",
    "Presentation": "Bigger text, points and thicker lines for slides.",
    "Poster": "Large text and points, 240 mm wide exports.",
    "Dark slides": "Like Presentation, on a dark background on screen and in exports.",
}

# Settings each plot kind actually uses. The others are shown greyed out under that plot.
ALWAYS = {"font_size", "export_font_size", "title_scale", "height_scale", "export_scale"}
USES: dict[str, set[str]] = {
    "volcano": {"up_down", "up_color", "down_color", "ns_color", "highlight_color", "point_size", "opacity",
                "outline", "label_size", "legend", "grid"},
    "ma": {"up_down", "up_color", "down_color", "ns_color", "highlight_color", "point_size", "opacity",
           "outline", "label_size", "legend", "grid"},
    "heatmap": {"palette", "diverging", "reverse_diverging", "sequential", "reverse_sequential", "label_size",
                "legend"},
    "gene": {"palette", "point_size", "opacity", "outline", "legend", "grid", "highlight_color"},
    "qc": {"palette", "point_size", "opacity", "outline", "label_size", "legend", "grid", "sequential",
           "reverse_sequential", "diverging", "reverse_diverging"},
    "compare": {"palette", "up_down", "up_color", "down_color", "ns_color", "highlight_color", "point_size",
                "opacity", "outline", "label_size", "legend", "grid", "diverging", "reverse_diverging",
                "sequential", "reverse_sequential"},
    "ora": {"sequential", "reverse_sequential", "diverging", "reverse_diverging", "point_size", "label_size",
            "legend", "grid", "palette"},
    "gsea": {"up_down", "up_color", "down_color", "diverging", "reverse_diverging", "sequential",
             "reverse_sequential", "point_size", "label_size", "legend", "grid"},
    "activity": {"palette", "up_down", "up_color", "down_color", "diverging", "reverse_diverging", "sequential",
                 "reverse_sequential", "point_size", "opacity", "outline", "legend", "grid", "label_size"},
    "singlecell": {"palette", "diverging", "reverse_diverging", "sequential", "reverse_sequential", "point_size", "opacity", "outline",
                   "label_size", "legend", "grid"},
    "modules": {"palette", "diverging", "reverse_diverging", "sequential", "reverse_sequential", "point_size",
                "opacity", "outline", "label_size", "legend", "grid"},
}


def uses(kind: str | None, name: str) -> bool:
    """Whether plots of ``kind`` use setting ``name`` (all settings apply when no kind is given)."""
    return kind is None or kind not in USES or name in ALWAYS or name in USES[kind]


_ACTIVE = FigureStyle()
_KIND: contextvars.ContextVar[str | None] = contextvars.ContextVar("labseq_plot_kind", default=None)


def get() -> FigureStyle:
    """The active style, with the settings of the plot kind being drawn (see :func:`styled`)."""
    k = _KIND.get()
    return _ACTIVE.for_kind(k) if k else _ACTIVE


def base() -> FigureStyle:
    """The shared style without any plot-kind settings."""
    return _ACTIVE


def use(style: FigureStyle) -> None:
    global _ACTIVE
    _ACTIVE = style


def current_kind() -> str | None:
    return _KIND.get()


# Set by labseq.plots: turns an error while drawing an interactive plot into a figure that explains it
PLACEHOLDER: Callable[[BaseException, str], Any] | None = None


def styled(kind: str, after: Callable[[Any], Any] | None = None):
    """Decorator: draw with the settings of plot ``kind``; ``after(fig)`` finishes the figure.

    An interactive (Plotly) plot that fails becomes a placeholder explaining the problem, so one plot cannot
    break the whole page; publication (matplotlib) figures raise, and their callers show the message."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kw):
            outer = _KIND.get()
            token = _KIND.set(outer or kind)  # a figure drawn inside another keeps the outer kind
            try:
                fig = fn(*args, **kw)
                return after(fig) if after is not None else fig
            except Exception as e:  # noqa: BLE001
                if outer is None and PLACEHOLDER is not None and fn.__module__ in ("labseq.plots", "labseq.sc_plots") and not fn.__name__.startswith("s_"):
                    return PLACEHOLDER(e, fn.__name__)
                raise
            finally:
                _KIND.reset(token)

        wrapper.plot_kind = kind
        return wrapper

    return deco


# --------------------------------------------------------------------------- screen theme
# The app's colour scheme. Exports are always drawn on white for publication.
UI_PALETTES = {"light": "Light", "dark": "Dark", "navy": "Navy", "warm": "Warm dark",
               "darkyellow": "IBlabSeq Dark Yellow", "gruvbox": "Gruvbox", "green": "Green",
               "panelyellow": "Light, dark panel (yellow)", "panelblue": "Light, dark panel (blue)",
               "panelduo": "Light blue, dark panel yellow"}
# light pages: plots are on white anyway (panelyellow / panelblue: white page with the Dark Yellow side panel)
LIGHT_PALETTES = {"light", "green", "panelyellow", "panelblue", "panelduo"}
THEMES = {}
for _k, _v in UI_PALETTES.items():
    THEMES[_k] = _v
    if _k not in LIGHT_PALETTES:
        THEMES[f"{_k}_white_plots"] = f"{_v}, plots on white"
NAVY_BG = "#0b1220"  # the Navy theme's page colour, also used behind its interactive plots
WARM_BG = "#1a1510"  # the Warm dark theme's page colour
DARKYELLOW_BG = "#1c1c1e"
GRUVBOX_BG = "#282828"
_PLOT_BG = {"navy": (NAVY_BG, "rgba(11,18,32,0.6)"), "warm": (WARM_BG, "rgba(26,21,16,0.6)"),
            "darkyellow": (DARKYELLOW_BG, "rgba(28,28,30,0.6)"), "gruvbox": (GRUVBOX_BG, "rgba(40,40,40,0.6)")}


def palette(name: str | None = None) -> str:
    """The theme's colour scheme without its plot option: light, dark, navy or warm."""
    return (name or _THEME).removesuffix("_white_plots")


def white_plots(name: str | None = None) -> bool:
    return (name or _THEME).endswith("_white_plots")
DEFAULT_THEME = "panelduo"  # Ivan, 2026-12-20: light blue page, dark panel with yellow
_THEME = DEFAULT_THEME


def set_theme(name: str) -> None:
    global _THEME
    _THEME = name if name in THEMES else DEFAULT_THEME


def theme() -> str:
    return _THEME


def dark_plots() -> bool:
    """Interactive plots on a dark background (the full dark theme, or the Dark slides plot preset)."""
    return (palette() not in LIGHT_PALETTES and not white_plots()) or _ACTIVE.background == "dark"


def ink() -> str:
    """Text and axis colour of interactive plots."""
    return "#e3e6ea" if dark_plots() else "#2b2f36"


def paper() -> str:
    if _THEME in _PLOT_BG and _ACTIVE.background != "dark":
        return _PLOT_BG[_THEME][0]
    return "#171614" if dark_plots() else "#ffffff"  # Streamlit's dark background


def label_bg() -> str:
    if _THEME in _PLOT_BG and _ACTIVE.background != "dark":
        return _PLOT_BG[_THEME][1]
    return "rgba(23,22,20,0.6)" if dark_plots() else "rgba(255,255,255,0.6)"


def faint() -> str:
    """Thin guide lines (zero lines, thresholds)."""
    return "#5b616b" if dark_plots() else "#999999"
