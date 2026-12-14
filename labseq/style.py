"""Figure style shared by every plot: palettes, fonts, text size, journal widths, group colours.

One :class:`FigureStyle` is active at a time (the app is single-user). The interactive
plots (:mod:`labseq.plots`) and the static exports (:mod:`labseq.static_plots`) both read
it, so a change on the *Figure style* page applies everywhere, including figures already
added to the report when they are exported.

Colours per group are remembered: once ``KO`` is orange it stays orange in the PCA, the
heatmap annotation bar and the gene plots.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Categorical palettes. The first two are safe for the common forms of colour blindness.
PALETTES: dict[str, list[str]] = {
    "Okabe-Ito (colour-blind safe)": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
                                      "#F0E442", "#000000"],
    "Paul Tol bright (colour-blind safe)": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377",
                                            "#BBBBBB"],
    "LabSeq": ["#2f6fb0", "#e08a2c", "#3a9a6a", "#c8443b", "#7b5ea7", "#8c6d4f", "#d36fa8", "#6f7782",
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

# Continuous colour maps: names valid in both Plotly and matplotlib.
DIVERGING = ["RdBu_r", "PuOr_r", "PiYG_r", "BrBG_r", "coolwarm", "bwr"]
SEQUENTIAL = ["viridis", "magma", "plasma", "cividis", "Blues", "Reds", "YlOrRd", "Greys"]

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

FONTS = ["Arial", "Helvetica", "Inter", "Calibri", "Times New Roman", "DejaVu Sans"]
NS_COLOR = "#b9bcc2"
HIGHLIGHT_COLOR = "#f0b400"


@dataclass
class FigureStyle:
    palette: str = "LabSeq"
    up_down: str = "Red / blue"
    diverging: str = "RdBu_r"
    sequential: str = "viridis"
    font: str = "Arial"
    font_size: float = 13.0  # interactive (screen) base size, px
    export_font_size: float = 8.0  # static export base size, pt
    title_scale: float = 1.15
    label_size: float = 0.85  # gene labels relative to the base size
    point_size: float = 1.0  # multiplier
    journal: str = "Screen (no fixed width)"
    custom_width_mm: float = 0.0  # overrides the journal width when > 0
    dpi: int = 300
    group_colors: dict[str, str] = field(default_factory=dict)  # remembered level -> colour

    # --------------------------------------------------------------- colours
    @property
    def colors(self) -> list[str]:
        return PALETTES.get(self.palette, PALETTES["LabSeq"])

    @property
    def up(self) -> str:
        return UP_DOWN.get(self.up_down, UP_DOWN["Red / blue"])[0]

    @property
    def down(self) -> str:
        return UP_DOWN.get(self.up_down, UP_DOWN["Red / blue"])[1]

    def color_for(self, level: str) -> str:
        """Stable colour for a group level: the same everywhere once assigned."""
        level = str(level)
        if level not in self.group_colors:
            used = set(self.group_colors.values())
            free = [c for c in self.colors if c not in used]
            self.group_colors[level] = free[0] if free else self.colors[len(self.group_colors) % len(self.colors)]
        return self.group_colors[level]

    def assign_levels(self, levels: list[str]) -> None:
        for lvl in levels:
            self.color_for(lvl)

    def reset_group_colors(self, levels: list[str] | None = None) -> None:
        self.group_colors = {}
        if levels:
            self.assign_levels(levels)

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
            "image.cmap": self.sequential,
        }

    def apply_journal(self) -> None:
        """Pick the text size a journal preset expects."""
        j = JOURNALS.get(self.journal)
        if j:
            self.export_font_size = float(j["font"])


_ACTIVE = FigureStyle()


def get() -> FigureStyle:
    return _ACTIVE


def use(style: FigureStyle) -> None:
    global _ACTIVE
    _ACTIVE = style
