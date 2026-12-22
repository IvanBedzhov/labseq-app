"""Figures for the Integrate page (interactive ``fn`` and publication ``s_fn`` twins with the same arguments)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis.integrate import STATE_COLORS


def _beta_cols():
    s = ST.get()
    return {"up": s.up, "down": s.down, "static": "#9a9a9a"}


@ST.styled("compare", after=P._tag)
def beta_curves(res, name: str = "", title: str = "") -> go.Figure:
    """BETA: cumulative fraction of up / down / unchanged genes by the factor's regulatory potential rank."""
    cols = _beta_cols()
    fig = go.Figure()
    for k, c in res.curves.items():
        p = res.pvalues.get(k)
        lab = f"{k} ({res.n_genes.get(k, 0):,})" + (f", p = {p:.1e}" if p is not None and p == p else "")
        fig.add_trace(go.Scatter(x=c.index, y=c.to_numpy(), mode="lines", name=lab,
                                 line=dict(color=cols[k], width=2 if k != "static" else 1.4,
                                           dash="dash" if k == "static" else None)))
    fig.update_xaxes(title=f"Genes ranked by regulatory potential of {name}" if name else "Regulatory potential rank")
    fig.update_yaxes(title="Cumulative fraction of genes", range=[0, 1.02])
    return P._layout(fig, title or f"Is {name or 'it'} an activator or a repressor?", height=420)


@ST.styled("compare", after=S._finish)
def s_beta_curves(res, name="", title=""):
    cols = _beta_cols()
    fig, ax = S._subplots((4, 3))
    for k, c in res.curves.items():
        p = res.pvalues.get(k)
        lab = f"{k} ({res.n_genes.get(k, 0):,})" + (f", p = {p:.1e}" if p is not None and p == p else "")
        ax.plot(c.index, c.to_numpy(), color=cols[k], lw=1.4, ls="--" if k == "static" else "-", label=lab)
    ax.set_xlabel("Regulatory potential rank")
    ax.set_ylabel("Cumulative fraction of genes")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or f"Is {name or 'it'} an activator or a repressor?")
    return fig


def _beta_p_color(direction: str, p: float) -> str:
    s = ST.get()
    if not np.isfinite(p) or p >= 0.05:
        return NEUTRAL
    base = s.up if direction == "up" else s.down
    return base if p < 1e-3 else _mix(NEUTRAL, base, 0.55)


@ST.styled("compare", after=P._tag)
def beta_dots(scores: pd.DataFrame, title: str = "") -> go.Figure:
    """Cross-dataset BETA: one column per factor / mark and region set, rows up / down genes; dot size =
    -log10 p, full colour when p < 0.001 (activator / repressor call), pale when p < 0.05, grey otherwise."""
    if scores.empty:
        return P.placeholder(ValueError("No BETA results to compare."))
    lp = -np.log10(scores["p"].clip(lower=1e-50).fillna(1))
    top = max(float(lp.max()), 3.0)
    fig = go.Figure(go.Scatter(
        x=scores["what"], y=scores["direction"].map({"up": "Up genes", "down": "Down genes"}), mode="markers",
        marker=dict(size=8 + 34 * lp / top, color=[_beta_p_color(d, p) for d, p in
                                                    zip(scores["direction"], scores["p"], strict=True)],
                    line=dict(width=0.6, color=ST.ink())),
        customdata=np.c_[scores["p"], scores["verdict"], scores["n"]],
        hovertemplate="%{x}<br>%{y}: p = %{customdata[0]:.1e} (%{customdata[2]} genes)<br>verdict: "
                      "%{customdata[1]}<extra></extra>"))
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(categoryorder="array", categoryarray=["Down genes", "Up genes"])
    return P._layout(fig, title or "Activator or repressor? All factors and marks", height=360)


@ST.styled("compare", after=S._finish)
def s_beta_dots(scores, title=""):
    fig, ax = S._subplots((max(3.5, 0.8 * scores["what"].nunique() + 1.5), 2.6))
    if scores.empty:
        ax.text(0.5, 0.5, "No BETA results", ha="center")
        ax.set_axis_off()
        return fig
    xs = list(dict.fromkeys(scores["what"]))
    lp = -np.log10(scores["p"].clip(lower=1e-50).fillna(1))
    top = max(float(lp.max()), 3.0)
    ax.scatter([xs.index(w) for w in scores["what"]], [1 if d == "up" else 0 for d in scores["direction"]],
               s=[S._ps(15 + 260 * v / top) for v in lp],
               color=[_beta_p_color(d, p) for d, p in zip(scores["direction"], scores["p"], strict=True)],
               edgecolors="#333333", linewidths=0.5)
    ax.set_xticks(range(len(xs)), xs, rotation=30, ha="right", fontsize="small")
    ax.set_yticks([0, 1], ["Down genes", "Up genes"])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_ylim(-0.6, 1.6)
    S._title(ax, title or "Activator or repressor?")
    return fig


@ST.styled("compare", after=P._tag)
def beta_gene_peaks(links: pd.DataFrame, gene: str, distance: int, title: str = "") -> go.Figure:
    """Peak-to-gene view: the gene's regions by distance to its TSS and their weight in the regulatory potential
    (BETA's exponential decay, drawn as the grey curve); colour = the region's change."""
    s = ST.get()
    if links.empty:
        return P.placeholder(ValueError(f"No regions within {distance // 1000} kb of {gene}."))
    x = np.linspace(-distance, distance, 301)
    fig = go.Figure(go.Scatter(x=x / 1000, y=np.exp(-(0.5 + 4 * np.abs(x) / distance)), mode="lines",
                               line=dict(color=NEUTRAL, dash="dot"), name="weight by distance", hoverinfo="skip"))
    v = links["peak_lfc"].to_numpy(float) if "peak_lfc" in links else np.full(len(links), np.nan)
    lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
    fig.add_trace(go.Scatter(
        x=links["distance"] / 1000, y=links["rp"], mode="markers", name="regions",
        marker=dict(size=13, color=[_lfc_color(a, lim) for a in v], line=dict(width=0.6, color=ST.ink())),
        customdata=np.c_[links["peak"], np.nan_to_num(v)],
        hovertemplate="%{customdata[0]}<br>%{x:.1f} kb from TSS<br>weight %{y:.3f}<br>region log2FC "
                      "%{customdata[1]:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=s.colors[0], width=1.5))
    fig.update_xaxes(title=f"Distance to the {gene} TSS (kb; + = downstream)")
    fig.update_yaxes(title="Weight in regulatory potential", range=[0, 0.65])
    return P._layout(fig, title or f"{gene}: regions and their weight (total {links['rp'].sum():.2f})", height=360)


@ST.styled("compare", after=S._finish)
def s_beta_gene_peaks(links, gene, distance, title=""):
    fig, ax = S._subplots((4.5, 2.6))
    x = np.linspace(-distance, distance, 301)
    ax.plot(x / 1000, np.exp(-(0.5 + 4 * np.abs(x) / distance)), color=NEUTRAL, ls=":", lw=1)
    ax.axvline(0, color=ST.get().colors[0], lw=1)
    if len(links):
        v = links["peak_lfc"].to_numpy(float) if "peak_lfc" in links else np.full(len(links), np.nan)
        lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
        ax.scatter(links["distance"] / 1000, links["rp"], c=[_lfc_color(a, lim) for a in v], s=S._ps(30),
                   edgecolors="#333333", linewidths=0.5, zorder=3)
    ax.set_xlabel(f"Distance to the {gene} TSS (kb)")
    ax.set_ylabel("Weight")
    ax.set_ylim(0, 0.65)
    S._title(ax, title or f"{gene}: regions near the TSS")
    return fig


def _state_color(name: str, i: int) -> str:
    base = STATE_COLORS.get(name) or STATE_COLORS.get(str(name).split(",")[0])
    if base and str(name).endswith(", methylated"):  # the same state with DNA methylation: a darker shade
        r, g, b = (int(base[k:k + 2], 16) for k in (1, 3, 5))
        return "#{:02x}{:02x}{:02x}".format(*(int(v * 0.6) for v in (r, g, b)))
    if base and str(name).endswith(", no methylation data"):  # not measured: a pale shade
        r, g, b = (int(base[k:k + 2], 16) for k in (1, 3, 5))
        return "#{:02x}{:02x}{:02x}".format(*(int(v * 0.4 + 255 * 0.6) for v in (r, g, b)))
    return base or ST.get().colors[i % len(ST.get().colors)]


@ST.styled("compare", after=P._tag)
def state_sankey(trans: pd.DataFrame, a: str, b: str, title: str = "") -> go.Figure:
    """How regions change chromatin state from condition ``a`` (left) to ``b`` (right)."""
    left = list(dict.fromkeys(trans.sort_values("n", ascending=False)["from"]))
    right = list(dict.fromkeys(trans.sort_values("n", ascending=False)["to"]))
    labels = [f"{x} ({a})" for x in left] + [f"{x} ({b})" for x in right]
    names = list(dict.fromkeys([*left, *right]))  # one colour per state on both sides
    colors = [_state_color(x, names.index(x)) for x in [*left, *right]]
    src = [left.index(f) for f in trans["from"]]
    dst = [len(left) + right.index(t) for t in trans["to"]]
    link_col = [("rgba(150,150,150,0.25)" if f == t else "rgba(230,120,40,0.45)") for f, t in
                zip(trans["from"], trans["to"], strict=True)]
    tot = float(trans["n"].sum()) or 1.0
    n_left = trans.groupby("from")["n"].sum()
    n_right = trans.groupby("to")["n"].sum()
    share = [n_left.get(x, 0) / tot for x in left] + [n_right.get(x, 0) / tot for x in right]
    # small states get no label on the plot (their labels would sit on top of each other); hover still names them
    shown = [lab if sh >= 0.025 else "" for lab, sh in zip(labels, share, strict=True)]
    fig = go.Figure(go.Sankey(node=dict(label=shown, color=colors, pad=16, thickness=14, customdata=labels,
                                        hovertemplate="%{customdata}<br>%{value:,} regions<extra></extra>"),
                              link=dict(source=src, target=dst, value=trans["n"].tolist(), color=link_col)))
    hidden = sum(1 for x in shown if not x)
    fig = P._layout(fig, title or f"Chromatin states: {a} → {b}", height=max(460, 30 * max(len(left), len(right))))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.02, xanchor="left", yanchor="top", showarrow=False,
                       font=dict(size=11, color=ST.faint()),
                       text="Orange: regions that change state; grey: same state." + (
                           f" {hidden} small state(s) are unlabelled: hover to see them." if hidden else ""))
    fig.update_layout(margin=dict(b=50))
    return fig


@ST.styled("compare", after=S._finish)
def s_state_sankey(trans, a, b, title=""):
    """The same flow diagram as on screen, drawn with matplotlib."""
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MPath

    t = trans[trans["n"] > 0].sort_values("n", ascending=False)
    left, right = list(dict.fromkeys(t["from"])), list(dict.fromkeys(t["to"]))
    tot = float(t["n"].sum()) or 1.0
    gap = 0.03
    height = 1 + gap * (max(len(left), len(right)) - 1)
    fig, ax = S._subplots((6.4, max(3.2, 0.42 * max(len(left), len(right)) + 1.4)))
    tops: dict[tuple[int, str], float] = {}
    every = list(dict.fromkeys([*left, *right]))
    for side, (names, col) in enumerate(((left, "from"), (right, "to"))):
        size = t.groupby(col)["n"].sum() / tot
        y = height - (height - 1 - gap * (len(names) - 1)) / 2  # both columns centred
        x = side * 0.96
        for n in names:
            h = float(size[n])
            ax.add_patch(Rectangle((x, y - h), 0.04, h, color=_state_color(n, every.index(n)), lw=0))
            if h >= 0.025:  # smaller states have no room for a name, as on screen
                ax.text(x + (0.05 if side else -0.01), y - h / 2, n, va="center", ha="left" if side else "right",
                        fontsize="x-small")
            tops[side, n] = y
            y -= h + gap
    hidden = sum(1 for col in ("from", "to") for v in t.groupby(col)["n"].sum() if v / tot < 0.025)
    for f in left:  # links leave and arrive in the order of the states, so that they cross as little as possible
        for g in right:
            n = float(t.loc[(t["from"] == f) & (t["to"] == g), "n"].sum()) / tot
            if not n:
                continue
            y0, y1 = tops[0, f], tops[1, g]
            tops[0, f], tops[1, g] = y0 - n, y1 - n
            path = MPath([(0.04, y0), (0.5, y0), (0.5, y1), (0.96, y1), (0.96, y1 - n), (0.5, y1 - n), (0.5, y0 - n),
                          (0.04, y0 - n), (0.04, y0)], [1, 4, 4, 4, 2, 4, 4, 4, 79])
            ax.add_patch(PathPatch(path, facecolor="#969696" if f == g else "#e6782a", alpha=0.25 if f == g else 0.45,
                                   lw=0))
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.02, height + 0.08)
    ax.text(0.02, height + 0.03, a, ha="center", va="bottom", fontweight="bold")
    ax.text(0.98, height + 0.03, b, ha="center", va="bottom", fontweight="bold")
    ax.text(-0.45, -0.04, "Orange: regions that change state; grey: same state."
            + (f" {hidden} small state(s) are unlabelled." if hidden else ""), fontsize="xx-small", color="#777777",
            va="top")
    ax.axis("off")
    S._title(ax, title or f"Chromatin states: {a} → {b}")
    return fig


@ST.styled("compare", after=P._tag)
def state_bars(states: pd.DataFrame, conds: list[str], title: str = "") -> go.Figure:
    fig = go.Figure()
    names = list(dict.fromkeys(v for c in conds for v in states[f"state {c}"]))
    for i, n in enumerate(names):
        fig.add_trace(go.Bar(x=conds, y=[int((states[f"state {c}"] == n).sum()) for c in conds], name=n,
                             marker_color=_state_color(n, i)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Regions")
    return P._layout(fig, title or "Chromatin states per condition", height=400)


@ST.styled("compare", after=S._finish)
def s_state_bars(states, conds, title=""):
    names = list(dict.fromkeys(v for c in conds for v in states[f"state {c}"]))
    fig, ax = S._subplots((max(2.5, 1.0 * len(conds) + 2), 3))
    bottom = np.zeros(len(conds))
    for i, n in enumerate(names):
        y = np.array([int((states[f"state {c}"] == n).sum()) for c in conds])
        ax.bar(conds, y, bottom=bottom, color=_state_color(n, i), label=n)
        bottom += y
    ax.set_ylabel("Regions")
    ax.legend(frameon=False, fontsize="x-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "Chromatin states per condition")
    return fig


@ST.styled("compare", after=P._tag)
def transition_grid(trans: pd.DataFrame, a: str, b: str, title: str = "") -> go.Figure:
    """State in ``a`` (rows) x state in ``b`` (columns): dot area = regions. Click a dot to pick that transition
    (customdata[-1] = "from → to")."""
    order = list(dict.fromkeys(trans.groupby("from")["n"].sum().sort_values(ascending=False).index))
    cols = list(dict.fromkeys(trans.groupby("to")["n"].sum().sort_values(ascending=False).index))
    d = trans[trans["n"] > 0]
    changed = d["from"] != d["to"]
    size = 8 + 34 * np.sqrt(d["n"] / max(int(d["n"].max()), 1))
    fig = go.Figure(go.Scatter(
        x=d["to"], y=d["from"], mode="markers+text", text=[f"{n:,}" for n in d["n"]], textposition="middle right",
        textfont=dict(size=10), marker=dict(size=size, color=np.where(changed, "#e6782a", "#b0b0b0"),
                                            line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["n"], d["from"] + " → " + d["to"]], axis=-1),
        hovertemplate="%{y} → %{x}<br>%{customdata[0]:,} regions<extra>click to pick</extra>"))
    fig.update_xaxes(title=f"State in {b}", categoryorder="array", categoryarray=cols, tickangle=-45)
    fig.update_yaxes(title=f"State in {a}", categoryorder="array", categoryarray=order[::-1])
    fig.update_layout(clickmode="event+select", dragmode="select")
    for nm, col in (("changed state", "#e6782a"), ("same state", "#b0b0b0")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm, legendgroup="kind",
                                 legendgrouptitle_text="Colour", marker=dict(size=12, color=col)))
    fig = P._layout(fig, title or f"State transitions {a} → {b}", height=max(420, 44 * len(order) + 200),
                    showlegend=True)
    P.size_legend(fig, d["n"], lambda v: 8 + 34 * np.sqrt(np.asarray(v, dtype=float) / max(int(d["n"].max()), 1)),
                  "Regions")
    return P.heat_side(fig)


@ST.styled("compare", after=S._finish)
def s_transition_grid(trans, a, b, title=""):
    order = list(trans.groupby("from")["n"].sum().sort_values(ascending=False).index)
    cols = list(trans.groupby("to")["n"].sum().sort_values(ascending=False).index)
    d = trans[trans["n"] > 0]
    fig, ax = S._subplots((max(3.5, 0.8 * len(cols) + 2), max(2.5, 0.5 * len(order) + 1.2)))
    x = [cols.index(t) for t in d["to"]]
    y = [len(order) - 1 - order.index(f) for f in d["from"]]
    area = 20 + 600 * d["n"] / max(int(d["n"].max()), 1)
    ax.scatter(x, y, s=area, c=np.where(d["from"] != d["to"], "#e6782a", "#b0b0b0"), edgecolors="#333333",
               linewidths=0.4)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(order)), order[::-1])
    ax.set_xlabel(f"State in {b}")
    ax.set_ylabel(f"State in {a}")
    ax.margins(0.15)
    S._title(ax, title or f"State transitions {a} → {b}")
    return fig


def state_mark_table(states: pd.DataFrame, cond: str) -> pd.DataFrame:
    """% of the regions in each state (in ``cond``) where each mark has a peak: what the state is made of. Methylation is empty for states without
    methylation data."""
    marks = [c[: -len(cond) - 1] for c in states.columns if c.endswith(f" {cond}") and not c.startswith("state ")]
    if not marks:
        return pd.DataFrame()
    t = states.groupby(f"state {cond}")[[f"{m} {cond}" for m in marks]].mean() * 100
    t.columns = marks
    for m in marks:
        if "methylation" in m.lower():
            t.loc[t.index.str.contains("no methylation data"), m] = np.nan
    t["regions"] = states[f"state {cond}"].value_counts().reindex(t.index)
    return t.sort_values("regions", ascending=False)


@ST.styled("heatmap", after=P._tag)
def state_marks(states: pd.DataFrame, cond: str, title: str = "") -> go.Figure:
    t = state_mark_table(states, cond)
    z = t.drop(columns="regions")
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=list(z.columns), y=[f"{i} ({n:,})" for i, n in t["regions"].items()],
                               colorscale="Blues", zmin=0, zmax=100, colorbar=dict(title="% with peak"),
                               text=[["no data" if np.isnan(v) else f"{v:.0f}" for v in row] for row in z.to_numpy()],
                               texttemplate="%{text}",
                               hovertemplate="%{y}<br>%{x}: %{z:.0f}% of regions<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return P._layout(fig, title or f"What each state is made of ({cond})", height=max(300, 34 * len(t) + 140))


@ST.styled("heatmap", after=S._finish)
def s_state_marks(states, cond, title=""):
    t = state_mark_table(states, cond)
    z = t.drop(columns="regions")
    fig, ax = S._subplots((max(3, 0.9 * z.shape[1] + 2.5), max(2, 0.35 * len(z) + 1)))
    im = ax.imshow(z.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(z.to_numpy()):
        ax.text(j, i, "no data" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize="x-small",
                color="white" if v > 60 else "black")
    ax.set_xticks(range(z.shape[1]), list(z.columns), rotation=30, ha="right")
    ax.set_yticks(range(len(z)), [f"{i} ({n:,})" for i, n in t["regions"].items()])
    fig.colorbar(im, ax=ax, label="% with peak", shrink=0.7)
    S._title(ax, title or f"What each state is made of ({cond})")
    return fig


NET_LAYOUTS = {"spring": "Spring (force)", "hub": "Hub-centred", "ring": "TF ring"}


def _net_graph(edges: pd.DataFrame):
    import networkx as nx

    g = nx.Graph()
    for r in edges.itertuples(index=False):
        g.add_edge(("tf", r.tf), ("gene", r.gene), w=float(r.n_peaks))
    return g


def _spread(pos: dict, nodes: list, gap: float = 0.13) -> dict:
    """Push ``nodes`` apart until none is nearer to another than ``gap`` of the drawing: TFs with the same targets
    land on the same spot, with their names on top of each other."""
    if len(nodes) < 2:
        return pos
    every = np.array(list(pos.values()))
    gap = gap * float(np.ptp(every, axis=0).max())
    p = np.array([pos[n] for n in nodes], dtype=float)
    for _ in range(200):
        moved = False
        for i in range(len(p)):
            for j in range(i):
                v = p[i] - p[j]
                d = float(np.hypot(*v))
                if d < gap * 0.999:
                    u = v / d if d > 1e-9 else np.array([np.cos(i), np.sin(i)])
                    p[i], p[j] = p[i] + u * (gap - d) / 2, p[j] - u * (gap - d) / 2
                    moved = True
        if not moved:
            break
    return {**pos, **dict(zip(nodes, p, strict=True))}


def _layout_network(edges: pd.DataFrame, layout: str = "spring", seed: int = 1):
    """Node positions: spring (force-directed), hub-centred (biggest hub in the middle, other TFs on an inner
    ring, genes outside next to their TFs) or TF ring (TFs on a circle, genes inside between their TFs)."""
    import networkx as nx

    g = _net_graph(edges)
    tfs = sorted([n for n in g.nodes if n[0] == "tf"], key=lambda n: (-g.degree(n), n[1]))
    genes = [n for n in g.nodes if n[0] == "gene"]
    rng = np.random.default_rng(seed)
    if layout == "spring" or len(tfs) < 2:
        pos = nx.spring_layout(g, seed=seed, k=1.2 / max(np.sqrt(g.number_of_nodes()), 1))
        return g, _spread(pos, tfs)
    pos = {}
    if layout == "hub":
        pos[tfs[0]] = np.array([0.0, 0.0])
        ring = tfs[1:]
        for i, n in enumerate(ring):
            a = 2 * np.pi * i / len(ring)
            pos[n] = 0.45 * np.array([np.cos(a), np.sin(a)])
        ang = {}
        for k, n in enumerate(genes):
            nb = [m for m in g.neighbors(n) if m != tfs[0]]
            if nb:
                v = np.mean([pos[m] for m in nb], axis=0)
                ang[n] = np.arctan2(v[1], v[0]) if np.linalg.norm(v) > 1e-9 else 2 * np.pi * k / len(genes)
            else:  # only the hub: fill in later at even spacing
                ang[n] = 2 * np.pi * k / len(genes)
        order = sorted(genes, key=lambda n: ang[n])
        for i, n in enumerate(order):  # spread evenly in angle order, two staggered rings when crowded
            a = 2 * np.pi * i / max(len(order), 1)
            r = 1.0 + (0.12 if (len(order) > 60 and i % 2) else 0.0)
            pos[n] = r * np.array([np.cos(a), np.sin(a)])
        return g, pos
    # TF ring
    for i, n in enumerate(tfs):
        a = 2 * np.pi * i / len(tfs)
        pos[n] = np.array([np.cos(a), np.sin(a)])
    for n in genes:
        nb = list(g.neighbors(n))
        v = np.mean([pos[m] for m in nb], axis=0)
        if len(nb) == 1:
            v = v * (0.72 + 0.18 * rng.random())
        a = rng.normal(0, 0.05, 2)
        pos[n] = v * 0.85 + a
    return g, pos


def _edge_width(n: float) -> float:
    return float(0.5 + 0.9 * np.log2(max(n, 1)) + 0.4 * (n > 1))


def _module_colors(modules: Mapping[str, str] | None) -> dict[str, str]:
    s = ST.get()
    mods = sorted({m for m in (modules or {}).values() if m and m != "-"}, key=lambda m: int(m[1:]))
    return {m: s.colors[(i + 1) % len(s.colors)] for i, m in enumerate(mods)}


@ST.styled("compare", after=P._tag)
def tf_network(edges: pd.DataFrame, tf_lfc: Mapping[str, float] | None = None, title: str = "", layout: str = "spring",
               modules: Mapping[str, str] | None = None, label_genes: int = 0) -> go.Figure:
    """TF -> target network: diamonds = TF motifs (size = number of targets, colour = TF module), circles = genes
    (colour = RNA change, size = number of TFs), line width = number of peaks behind the link. Click a gene for its
    card, a TF to focus on it."""
    s = ST.get()
    if edges.empty:
        return P.placeholder(ValueError("No TF-target links with these settings."))
    g, pos = _layout_network(edges, layout)
    fig = go.Figure()
    bins = {}
    for u, v, d in g.edges(data=True):
        w = round(_edge_width(d["w"]), 1)
        bx, by = bins.setdefault(w, ([], []))
        bx += [pos[u][0], pos[v][0], None]
        by += [pos[u][1], pos[v][1], None]
    for w, (bx, by) in sorted(bins.items()):
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=ST.faint(), width=w), hoverinfo="skip",
                                 showlegend=False))
    genes = [n for n in g.nodes if n[0] == "gene"]
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    tfs_of = edges.groupby("gene")["tf"].apply(lambda x: ", ".join(dict.fromkeys(x)))
    vals = [float(lfc.get(n[1], 0)) for n in genes]
    lim = lfc_limit(vals)
    top = set(sorted(genes, key=lambda n: -abs(lfc.get(n[1], 0)))[: int(label_genes)])
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in genes], y=[pos[n][1] for n in genes], mode="markers+text" if top else "markers",
        marker=dict(size=[(6 + 2.2 * np.sqrt(g.degree(n))) * s.point_size for n in genes], color=vals,
                    colorscale=s.div_scale, cmin=-lim, cmax=lim, colorbar=dict(title="RNA log2FC", len=0.6),
                    line=dict(width=0.4, color=ST.ink())),
        text=[n[1] if n in top else "" for n in genes], textposition="bottom center", textfont=dict(size=9),
        customdata=[[tfs_of.get(n[1], ""), g.degree(n), n[1]] for n in genes], name="genes",
        hovertemplate="<b>%{customdata[2]}</b><br>RNA log2FC %{marker.color:.2f}<br>%{customdata[1]} TF(s): "
                      "%{customdata[0]}<br><i>click for the gene card</i><extra></extra>"))
    tfs = [n for n in g.nodes if n[0] == "tf"]
    mc = _module_colors(modules)
    up = edges[edges["direction"] == "up"].groupby("tf")["gene"].nunique()
    dn = edges[edges["direction"] == "down"].groupby("tf")["gene"].nunique()
    tcol = [mc.get((modules or {}).get(n[1], "-"), s.colors[1 % len(s.colors)]) for n in tfs]
    tlfc = [f"{tf_lfc[n[1]]:.2f}" if tf_lfc and pd.notna(tf_lfc.get(n[1])) else "n/a" for n in tfs]
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in tfs], y=[pos[n][1] for n in tfs], mode="markers+text",
        marker=dict(symbol="diamond", size=[11 + 3 * np.sqrt(g.degree(n)) for n in tfs], color=tcol,
                    line=dict(width=0.8, color=ST.ink())),
        text=[n[1] for n in tfs], textposition="top center", textfont=dict(size=11), name="TF motifs",
        customdata=[[g.degree(n), int(up.get(n[1], 0)), int(dn.get(n[1], 0)),
                     (modules or {}).get(n[1], "-"), tl, "TF:" + n[1]] for n, tl in zip(tfs, tlfc, strict=True)],
        hovertemplate="<b>%{text}</b><br>%{customdata[0]} target genes (%{customdata[1]} up, %{customdata[2]} down)"
                      "<br>module %{customdata[3]} · own RNA log2FC %{customdata[4]}<br><i>click to focus</i>"
                      "<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig = P._layout(fig, title or "TF → target genes", height=680)
    fig.update_layout(dragmode="pan", hovermode="closest", clickmode="event+select")
    return fig


@ST.styled("compare", after=S._finish)
def s_tf_network(edges, tf_lfc=None, title="", layout="spring", modules=None, label_genes=0):
    s = ST.get()
    fig, ax = S._subplots((6.5, 6))
    if edges.empty:
        ax.text(0.5, 0.5, "No TF-target links", ha="center")
        ax.set_axis_off()
        return fig
    g, pos = _layout_network(edges, layout)
    for u, v, d in g.edges(data=True):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#b5b5b5", lw=0.5 * _edge_width(d["w"]),
                zorder=1, solid_capstyle="round")
    genes = [n for n in g.nodes if n[0] == "gene"]
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    vals = np.array([lfc.get(n[1], 0) for n in genes], dtype=float)
    lim = lfc_limit(vals)
    sc = ax.scatter([pos[n][0] for n in genes], [pos[n][1] for n in genes], c=vals, cmap=s.div_cmap, vmin=-lim,
                    vmax=lim, s=[S._ps(10 + 5 * g.degree(n)) for n in genes], edgecolors="#333333", linewidths=0.3,
                    zorder=2)
    for n in sorted(genes, key=lambda n: -abs(lfc.get(n[1], 0)))[: int(label_genes)]:
        ax.annotate(n[1], pos[n], fontsize=5.5, xytext=(0, -6), textcoords="offset points", ha="center",
                    style="italic")
    tfs = [n for n in g.nodes if n[0] == "tf"]
    mc = _module_colors(modules)
    ax.scatter([pos[n][0] for n in tfs], [pos[n][1] for n in tfs], marker="D",
               s=[S._ps(24 + 8 * g.degree(n) ** 0.5) for n in tfs],
               color=[mc.get((modules or {}).get(n[1], "-"), s.colors[1 % len(s.colors)]) for n in tfs],
               edgecolors="#333333", linewidths=0.5, zorder=3)
    for n in tfs:
        ax.annotate(n[1], pos[n], fontsize="x-small", fontweight="bold", xytext=(0, 6), textcoords="offset points",
                    ha="center", zorder=4)
    fig.colorbar(sc, ax=ax, label="RNA log2FC", shrink=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    S._title(ax, title or "TF → target genes")
    return fig


def tf_target_matrix(edges: pd.DataFrame, max_genes: int = 60) -> pd.DataFrame:
    """TF x target gene: number of changed peaks linked to the gene that carry the TF's motif, blank without one;
    genes with most TFs first (then largest change), both axes ordered by shared pattern."""
    if edges.empty:
        return pd.DataFrame()
    e = edges.drop_duplicates(["tf", "gene"])
    ntf = e.groupby("gene")["tf"].nunique()
    lfc = e.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    keep = sorted(ntf.index, key=lambda gn: (-ntf[gn], -abs(lfc[gn])))[: int(max_genes)]
    m = e[e["gene"].isin(keep)].pivot(index="tf", columns="gene", values="n_peaks")
    b = m.notna().astype(float)
    if len(b) > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage

        m = m.iloc[leaves_list(linkage(b.to_numpy(), "average", metric="jaccard"))]
    if b.shape[1] > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage

        m = m.iloc[:, leaves_list(linkage(b.T.to_numpy(), "average", metric="jaccard"))]
    return m


def lfc_limit(values, cap: float = 5.0) -> float:
    """Colour range for log2 fold changes: the largest one, but at most ``cap`` (a gene with next to no reads in one
    group reaches 10 and would make every other colour pale)."""
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    return float(np.clip(v.max() if len(v) else 0.5, 0.5, cap))


def _tf_target_parts(edges: pd.DataFrame, max_genes: int):
    m = tf_target_matrix(edges, max_genes)
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"].reindex(m.columns) if len(m) else None
    return m, lfc


@ST.styled("compare", after=P._tag)
def tf_target_heatmap(edges: pd.DataFrame, max_genes: int = 60, title: str = "") -> go.Figure:
    """TF x target genes: colour = peaks behind the link; the strip on top = the gene's own RNA change."""

    s = ST.get()
    m, lfc = _tf_target_parts(edges, max_genes)
    if m.empty:
        return P.placeholder(ValueError("No TF-target links with these settings."))
    lim = lfc_limit(lfc)
    top = max(1.0, float(np.nanmax(m.to_numpy())))
    h = max(380, 26 * len(m) + 200)
    strip = 20 / (h - 160)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[strip, 1 - strip],
                        vertical_spacing=8 / (h - 160))
    bar = dict(lenmode="pixels", len=110, thickness=14, yanchor="top", x=1.02, xanchor="left")
    genes = list(m.columns)
    fig.add_trace(go.Heatmap(z=[lfc.to_numpy()], x=genes, y=["RNA change"], colorscale=s.div_scale, zmin=-lim,
                             zmax=lim, xgap=1, colorbar=dict(title="RNA log2FC", y=1.0, **bar), customdata=[genes],
                             hovertemplate="%{x}<br>RNA log2FC %{z:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Heatmap(z=m.to_numpy(), x=genes, y=list(m.index), xgap=1, ygap=1, zmin=0, zmax=top,
                             colorscale=[[0, _mix(ST.ink(), "#ffffff", 0.9)], [1, s.colors[0]]],
                             colorbar=dict(title="Peaks with<br>the motif", y=1 - 150 / (h - 160),
                                           **({"dtick": 1} if top < 6 else {}), **bar),
                             customdata=np.array([[g] * len(m.index) for g in genes]).T,
                             hovertemplate="%{y} → %{x}<br>%{z:.0f} changed peaks with the motif<extra></extra>"),
                  row=2, col=1)
    fig.update_xaxes(showticklabels=False, ticks="", row=1, col=1)
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=9), row=2, col=1)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    fig.update_yaxes(ticks="", row=1, col=1)
    return P._layout(fig, title or "TF × target genes", height=h)


@ST.styled("compare", after=S._finish)
def s_tf_target_heatmap(edges, max_genes=60, title=""):
    from matplotlib.colors import LinearSegmentedColormap

    s = ST.get()
    m, lfc = _tf_target_parts(edges, max_genes)
    height = max(2.8, 0.22 * len(m) + 1.5)
    fig, axs = S._subplots((max(4.5, 0.16 * m.shape[1] + 2.2), height), nrows=2, sharex=True,
                           gridspec_kw={"height_ratios": [1, max(len(m), 1)]})
    if m.empty:
        for ax in axs:
            ax.set_axis_off()
        axs[1].text(0.5, 0.5, "No TF-target links", ha="center")
        return fig
    lim = lfc_limit(lfc)
    top = max(1.0, float(np.nanmax(m.to_numpy())))
    links = LinearSegmentedColormap.from_list("links", [_mix(ST.ink(), "#ffffff", 0.9), s.colors[0]])
    a = axs[0].imshow([lfc.to_numpy()], cmap=s.div_cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    axs[0].set_yticks([0], ["RNA change"], fontsize="x-small")
    b = axs[1].imshow(np.ma.masked_invalid(m.to_numpy(float)), cmap=links, vmin=0, vmax=top, aspect="auto",
                      interpolation="nearest")
    axs[1].set_xticks(range(m.shape[1]), m.columns, rotation=90, fontsize=5.5, style="italic")
    axs[1].set_yticks(range(len(m)), m.index, fontsize="x-small")
    for ax in axs:
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].tick_params(labelbottom=False)
    fig.colorbar(b, ax=axs, label="Peaks with the motif", shrink=0.6, ticks=range(int(top) + 1) if top < 6 else None)
    fig.colorbar(a, ax=axs, label="RNA log2FC", shrink=0.6)
    S._title(axs[0], title or "TF × target genes")
    return fig


def _chord_data(edges: pd.DataFrame, max_tfs: int = 20):
    sets = {tf: set(gs) for tf, gs in edges.groupby("tf")["gene"]}
    tfs = sorted(sets, key=lambda t: -len(sets[t]))[: int(max_tfs)]
    n = len(tfs)
    ang = {tf: np.pi / 2 - 2 * np.pi * i / max(n, 1) for i, tf in enumerate(tfs)}
    pairs = [(a, b, len(sets[a] & sets[b])) for i, a in enumerate(tfs) for b in tfs[i + 1:]]
    return tfs, sets, ang, [p for p in pairs if p[2] > 0]


def _bezier(p0, p2, k: int = 30, pull: float = 0.15):
    t = np.linspace(0, 1, k)[:, None]
    p1 = np.array([0.0, 0.0]) + pull * (np.asarray(p0) + np.asarray(p2)) / 2
    return (1 - t) ** 2 * np.asarray(p0) + 2 * (1 - t) * t * p1 + t ** 2 * np.asarray(p2)


@ST.styled("compare", after=P._tag)
def tf_chord(edges: pd.DataFrame, max_tfs: int = 20, modules: Mapping[str, str] | None = None,
             title: str = "") -> go.Figure:
    """Chord diagram: TFs around a circle (size = targets), ribbons = target genes two TFs share."""
    s = ST.get()
    if edges.empty:
        return P.placeholder(ValueError("No TF-target links with these settings."))
    tfs, sets, ang, pairs = _chord_data(edges, max_tfs)
    mc = _module_colors(modules)
    col = {tf: mc.get((modules or {}).get(tf, "-"), s.colors[i % len(s.colors)]) for i, tf in enumerate(tfs)}
    top = max([p[2] for p in pairs], default=1)
    fig = go.Figure()
    for a, b, k in sorted(pairs, key=lambda p: p[2]):
        xy = _bezier([np.cos(ang[a]), np.sin(ang[a])], [np.cos(ang[b]), np.sin(ang[b])])
        shared = ", ".join(sorted(sets[a] & sets[b])[:12]) + (" …" if k > 12 else "")
        fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", showlegend=False,
                                 line=dict(color=col[a], width=1 + 10 * k / top), opacity=0.25 + 0.5 * k / top,
                                 hovertemplate=f"{a} & {b}: {k} shared targets<br>{shared}<extra></extra>"))
    big = max(len(sets[t]) for t in tfs)
    fig.add_trace(go.Scatter(
        x=[np.cos(ang[t]) for t in tfs], y=[np.sin(ang[t]) for t in tfs], mode="markers", showlegend=False,
        marker=dict(size=[12 + 26 * len(sets[t]) / big for t in tfs], color=[col[t] for t in tfs],
                    line=dict(width=0.8, color=ST.ink())),
        customdata=[[len(sets[t]), "TF:" + t] for t in tfs], text=tfs,
        hovertemplate="<b>%{text}</b><br>%{customdata[0]} targets<extra></extra>"))
    for t in tfs:
        a = ang[t]
        fig.add_annotation(x=1.2 * np.cos(a), y=1.2 * np.sin(a), text=t, showarrow=False, font=dict(size=11),
                           xanchor="left" if np.cos(a) > 0.2 else ("right" if np.cos(a) < -0.2 else "center"))
    fig.update_xaxes(visible=False, range=[-1.6, 1.6])
    fig.update_yaxes(visible=False, range=[-1.4, 1.4], scaleanchor="x", scaleratio=1)
    return P._layout(fig, title or "TFs sharing target genes", height=620)


@ST.styled("compare", after=S._finish)
def s_tf_chord(edges, max_tfs=20, modules=None, title=""):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    s = ST.get()
    fig, ax = S._subplots((5.5, 5.5))
    if edges.empty:
        ax.text(0.5, 0.5, "No TF-target links", ha="center")
        ax.set_axis_off()
        return fig
    tfs, sets, ang, pairs = _chord_data(edges, max_tfs)
    mc = _module_colors(modules)
    col = {tf: mc.get((modules or {}).get(tf, "-"), s.colors[i % len(s.colors)]) for i, tf in enumerate(tfs)}
    top = max([p[2] for p in pairs], default=1)
    for a, b, k in sorted(pairs, key=lambda p: p[2]):
        p0, p2 = (np.cos(ang[a]), np.sin(ang[a])), (np.cos(ang[b]), np.sin(ang[b]))
        p1 = 0.15 * (np.asarray(p0) + np.asarray(p2)) / 2
        ax.add_patch(PathPatch(Path([p0, p1, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none",
                               ec=col[a], lw=0.6 + 6 * k / top, alpha=0.25 + 0.5 * k / top, zorder=1))
    big = max(len(sets[t]) for t in tfs)
    ax.scatter([np.cos(ang[t]) for t in tfs], [np.sin(ang[t]) for t in tfs],
               s=[S._ps(30 + 150 * len(sets[t]) / big) for t in tfs], color=[col[t] for t in tfs],
               edgecolors="#333333", linewidths=0.5, zorder=2)
    for t in tfs:
        a = ang[t]
        ax.text(1.18 * np.cos(a), 1.18 * np.sin(a), t, fontsize="x-small", va="center",
                ha="left" if np.cos(a) > 0.2 else ("right" if np.cos(a) < -0.2 else "center"))
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    S._title(ax, title or "TFs sharing target genes")
    return fig


def network_html(edges: pd.DataFrame, layout: str = "spring", modules: Mapping[str, str] | None = None,
                 title: str = "TF → target genes") -> str:
    """A standalone page (no internet needed) with the network as SVG: drag nodes, scroll to zoom, drag the
    background to pan, hover for details. Opens in any browser; also shown inside the app."""
    import html
    import json

    s = ST.get()
    if edges.empty:
        return "<p>No TF-target links.</p>"
    g, pos = _layout_network(edges, layout)
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    lim = lfc_limit(lfc)
    mc = _module_colors(modules)
    nodes, idx = [], {}
    for n in g.nodes:
        idx[n] = len(nodes)
        x, y = (float(v) for v in pos[n])
        if n[0] == "tf":
            c = mc.get((modules or {}).get(n[1], "-"), s.colors[1 % len(s.colors)])
            nodes.append(dict(id=n[1], tf=1, x=x, y=y, r=7 + 2.5 * np.sqrt(g.degree(n)), c=c,
                              tip=f"{n[1]}: {g.degree(n)} target genes"))
        else:
            v = float(lfc.get(n[1], 0))
            c = _mix("#f2f2f2", s.up if v > 0 else s.down, 0.3 + 0.7 * min(abs(v) / lim, 1))
            nodes.append(dict(id=n[1], tf=0, x=x, y=y, r=4 + 1.5 * np.sqrt(g.degree(n)), c=c,
                              tip=f"{n[1]}: RNA log2FC {v:.2f}, {g.degree(n)} TF(s)"))
    links = [dict(a=idx[u], b=idx[v], w=_edge_width(d["w"])) for u, v, d in g.edges(data=True)]
    data = json.dumps({"nodes": nodes, "links": links})
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{margin:0;font-family:Helvetica,Arial,sans-serif;background:#fff}}svg{{width:100%;height:96vh;cursor:grab}}
text{{font-size:11px;pointer-events:none;fill:#222}} .g text{{font-size:8px;font-style:italic;fill:#555}}
#h{{position:fixed;left:8px;top:6px;font-size:12px;color:#555}}</style></head><body>
<div id="h">{html.escape(title)} · drag nodes, scroll to zoom, drag the background to pan, double-click a TF to show only its genes</div>
<svg id="s"><g id="v"></g></svg><script>
const D={data};const S=document.getElementById('s'),V=document.getElementById('v'),NS='http://www.w3.org/2000/svg';
const W=900,H=700,sc=300;let k=1,tx=W/2,ty=H/2;S.setAttribute('viewBox','0 0 '+W+' '+H);
const P=n=>[n.x*sc,-n.y*sc];const L=[],N=[];
function el(t,a,p){{const e=document.createElementNS(NS,t);for(const q in a)e.setAttribute(q,a[q]);(p||V).appendChild(e);return e}}
D.links.forEach(l=>L.push(el('line',{{stroke:'#bbb','stroke-width':l.w,'stroke-opacity':0.8}})));
D.nodes.forEach((n,i)=>{{const g=el('g',{{class:n.tf?'t':'g'}});const sh=n.tf?el('rect',{{width:n.r*2,height:n.r*2,x:-n.r,y:-n.r,
transform:'rotate(45)',fill:n.c,stroke:'#333','stroke-width':0.8}},g):el('circle',{{r:n.r,fill:n.c,stroke:'#333','stroke-width':0.4}},g);
const ti=el('title',{{}},sh);ti.textContent=n.tip;const tx_=el('text',{{y:n.tf?-n.r-4:n.r+9,'text-anchor':'middle'}},g);tx_.textContent=n.id;
g.style.cursor='move';N.push(g);g.addEventListener('mousedown',e=>{{e.stopPropagation();drag=i}});
g.addEventListener('dblclick',()=>{{if(!n.tf)return;focus=focus===i?null:i;draw()}})}});
let drag=null,pan=null,focus=null;
function vis(i){{if(focus===null)return true;if(i===focus)return true;return D.links.some(l=>(l.a===focus&&l.b===i)||(l.b===focus&&l.a===i))}}
function draw(){{V.setAttribute('transform','translate('+tx+','+ty+') scale('+k+')');D.links.forEach((l,j)=>{{const a=P(D.nodes[l.a]),b=P(D.nodes[l.b]);
L[j].setAttribute('x1',a[0]);L[j].setAttribute('y1',a[1]);L[j].setAttribute('x2',b[0]);L[j].setAttribute('y2',b[1]);
L[j].style.display=(vis(l.a)&&vis(l.b))?'':'none'}});D.nodes.forEach((n,i)=>{{const p=P(n);N[i].setAttribute('transform','translate('+p[0]+','+p[1]+')');
N[i].style.display=vis(i)?'':'none'}})}}
function pt(e){{const r=S.getBoundingClientRect();return[(e.clientX-r.left)*W/r.width,(e.clientY-r.top)*H/r.height]}}
S.addEventListener('mousedown',e=>{{pan=[...pt(e),tx,ty]}});
window.addEventListener('mousemove',e=>{{const p=pt(e);if(drag!==null){{D.nodes[drag].x=((p[0]-tx)/k)/sc;D.nodes[drag].y=-((p[1]-ty)/k)/sc;draw()}}
else if(pan){{tx=pan[2]+p[0]-pan[0];ty=pan[3]+p[1]-pan[1];draw()}}}});
window.addEventListener('mouseup',()=>{{drag=null;pan=null}});
S.addEventListener('wheel',e=>{{e.preventDefault();const p=pt(e),f=e.deltaY<0?1.15:1/1.15;tx=p[0]-(p[0]-tx)*f;ty=p[1]-(p[1]-ty)*f;k*=f;draw()}},{{passive:false}});
draw();</script></body></html>"""


def _arc_rows(links: pd.DataFrame, tss: int, score: str):
    top = float(links[score].max()) or 1.0
    lfc = links["peak_lfc"] if "peak_lfc" in links else pd.Series(np.nan, index=links.index)
    lim = float(np.nanmax(np.abs(lfc.to_numpy(float)))) if lfc.notna().any() else 1.0
    for r, v in zip(links.itertuples(index=False), lfc.to_numpy(float), strict=True):
        x0 = int(getattr(r, "mid", tss + int(getattr(r, "pos_offset", 0) or 0)))
        yield r, x0, float(getattr(r, score)) / top, v, max(lim, 0.5)


LINK_COLOR_MODES = {"lfc": "Element log2FC (up / down colours)", "kind": "Promoter vs distal", "one": "One colour"}
NEUTRAL = "#7d838c"  # mid grey: visible on white and on dark backgrounds


def _mix(a: str, b: str, t: float) -> str:
    import matplotlib.colors as mc

    ca, cb = np.array(mc.to_rgb(a)), np.array(mc.to_rgb(b))
    return mc.to_hex((1 - t) * ca + t * cb)


def _lfc_color(v: float, lim: float, look: dict | None = None) -> str:
    """Up / down colour of the theme, from mid grey (no change) to full colour; never white (unreadable)."""
    look = look or {}
    s = ST.get()
    if not np.isfinite(v):
        return NEUTRAL
    t = max(0.0, min(1.0, abs(v) / lim))
    return _mix(NEUTRAL, look.get("up", s.up) if v > 0 else look.get("down", s.down), 0.35 + 0.65 * t)


def _link_color(r, v: float, lim: float, look: dict | None) -> str:
    look = look or {}
    mode = look.get("mode", "lfc")
    if mode == "one":
        return look.get("color", "#d19a1f")
    if mode == "kind":
        return look.get("promoter", "#7b52ab") if getattr(r, "kind", "distal") == "promoter" else \
            look.get("distal", "#2a9d8f")
    return _lfc_color(v, lim, look)


def _legend_text(look: dict | None) -> str:
    mode = (look or {}).get("mode", "lfc")
    if mode == "kind":
        return "solid = distal element, dashed = promoter · colour = promoter / distal"
    if mode == "one":
        return "solid = distal element, dashed = promoter"
    return "solid = distal element, dashed = promoter · colour = element log2FC (up / down colours, grey = no change)"


@ST.styled("compare", after=P._tag)
def link_arcs(links: pd.DataFrame, gene: str, tss: int, chrom: str, score: str = "abc", title: str = "",
              genes: pd.DataFrame | None = None, peaks: pd.DataFrame | None = None,
              look: dict | None = None) -> go.Figure:
    """Elements linked to one gene: arcs to the TSS (height = score; solid = distal enhancer, dashed = promoter;
    colour = the element's log2FC), with the elements and the genes of the window drawn underneath."""

    from labseq.chrom_plots import _arc

    if links.empty:
        return P.placeholder(ValueError(f"No linked elements for {gene}."))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.14, 0.24], vertical_spacing=0.03)
    look = look or {}
    wk, op = float(look.get("width", 1.0)), float(look.get("opacity", 0.9))
    rows = list(_arc_rows(links, tss, score))
    xs = [x0 for _, x0, *_ in rows] + [tss]
    span = max(float(max(xs) - min(xs)), 1.0)
    shown: list[float] = []
    for _, x0, _h, *_ in sorted(rows, key=lambda t: -t[2]):
        if all(abs(x0 - o) > 0.06 * span for o in shown) and len(shown) < 10:
            shown.append(x0)
    for r, x0, h, v, lim in rows:
        x, y = _arc(min(x0, tss), max(x0, tss), h)
        prom = getattr(r, "kind", "distal") == "promoter"
        col = _link_color(r, v, lim, look)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", showlegend=False, opacity=op,
            line=dict(color=col, width=(1.5 + 4 * h) * wk, dash="dash" if prom else "solid"),
            hovertemplate=(f"{r.peak} ({'promoter' if prom else 'distal'})<br>ABC {float(r.abc):.3f}"
                           + (f" · raw {float(r.abc_raw):.3g}" if hasattr(r, "abc_raw") else "")
                           + f"<br>{int(r.distance):+,} bp from the TSS"
                           + (f"<br>log2FC {v:+.2f}" if np.isfinite(v) else "") + "<extra></extra>")), row=1, col=1)
        fig.add_trace(go.Scatter(x=[x0], y=[h], mode="markers+text" if x0 in shown else "markers",
                                 text=[str(r.peak)[-12:]],
                                 textposition="top center", textfont=dict(size=9), showlegend=False,
                                 marker=dict(size=6, color=col), hoverinfo="skip"), row=1, col=1)
    fig.add_vline(x=tss, line=dict(color=ST.ink(), width=1.5), row=1, col=1)
    fig.add_annotation(x=tss, y=1.12, text=f"{gene} TSS", showarrow=False, row=1, col=1)
    if peaks is not None and len(peaks):
        lim = float(np.nanmax(np.abs(peaks["lfc"].to_numpy(float)))) if peaks["lfc"].notna().any() else 1.0
        for pk in peaks.itertuples():
            fig.add_shape(type="rect", x0=pk.start, x1=pk.end, y0=0.15, y1=0.85, line_width=0,
                          fillcolor=_lfc_color(float(pk.lfc), max(lim, 0.5), look), row=2, col=1)
        fig.add_trace(go.Scatter(x=((peaks["start"] + peaks["end"]) // 2).to_numpy(), y=[0.5] * len(peaks),
                                 mode="markers", marker=dict(size=10, opacity=0), showlegend=False,
                                 text=[f"{i}<br>log2FC {v:+.2f}" for i, v in zip(peaks.index, peaks["lfc"], strict=True)],
                                 hovertemplate="%{text}<extra></extra>"), row=2, col=1)
    if genes is not None and len(genes):
        for i, g in enumerate(genes.itertuples(index=False)):
            y = 0.3 + 0.4 * (i % 2)
            bold = str(g.gene_name).upper() == gene.upper()
            fig.add_trace(go.Scatter(x=[g.start, g.end], y=[y, y], mode="lines", showlegend=False,
                                     line=dict(color=ST.ink() if bold else NEUTRAL, width=4 if bold else 2),
                                     hovertemplate=f"{g.gene_name} ({g.strand})<extra></extra>"), row=3, col=1)
            fig.add_annotation(x=(g.start + g.end) / 2, y=y + 0.18, text=f"{g.gene_name} {'→' if g.strand == '+' else '←'}",
                               showarrow=False, font=dict(size=9), row=3, col=1)
    fig.update_yaxes(title=f"{score.upper()} (relative)", range=[0, 1.25], row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    fig.update_yaxes(visible=False, range=[0, 1.2], row=3, col=1)
    fig.update_xaxes(title=f"{chrom} position", row=3, col=1)
    fig.add_annotation(xref="paper", yref="paper", x=0, xanchor="left", y=0, yanchor="top", yshift=-62,
                       showarrow=False, font=dict(size=10), text=_legend_text(look))
    P._layout(fig, title or f"Regulatory elements linked to {gene}", height=556)
    fig.update_layout(margin=dict(b=max(int(fig.layout.margin.b or 0), 96)))
    return fig


@ST.styled("compare", after=S._finish)
def s_link_arcs(links, gene, tss, chrom, score="abc", title="", genes=None, peaks=None, look=None):
    from labseq.chrom_plots import _arc

    fig, (ax, axp, axg) = S.plt.subplots(3, 1, figsize=(5.5, 3.6), sharex=True,
                                        gridspec_kw={"height_ratios": [4, 0.8, 1.4], "hspace": 0.08})
    if not links.empty:
        for r, x0, h, v, lim in _arc_rows(links, tss, score):
            x, y = _arc(min(x0, tss), max(x0, tss), h)
            ax.plot(x, y, color=_link_color(r, v, lim, look), lw=(0.6 + 2.5 * h) * float((look or {}).get("width", 1.0)),
                    alpha=float((look or {}).get("opacity", 0.9)),
                    ls="--" if getattr(r, "kind", "distal") == "promoter" else "-")
    ax.axvline(tss, color="#333333", lw=1)
    ax.set_ylabel(f"{score.upper()} (relative)")
    ax.set_ylim(0, 1.2)
    if peaks is not None and len(peaks):
        lim = float(np.nanmax(np.abs(peaks["lfc"].to_numpy(float)))) if peaks["lfc"].notna().any() else 1.0
        for pk in peaks.itertuples():
            axp.axvspan(pk.start, pk.end, 0.15, 0.85, color=_lfc_color(float(pk.lfc), max(lim, 0.5), look), lw=0)
    axp.set_yticks([])
    if genes is not None and len(genes):
        for i, g in enumerate(genes.itertuples(index=False)):
            y = 0.3 + 0.4 * (i % 2)
            bold = str(g.gene_name).upper() == gene.upper()
            axg.plot([g.start, g.end], [y, y], color="#222222" if bold else NEUTRAL, lw=3 if bold else 1.5)
            axg.text((g.start + g.end) / 2, y + 0.12, str(g.gene_name), ha="center", fontsize=5)
    axg.set_ylim(0, 1.1)
    axg.set_yticks([])
    axg.set_xlabel(f"{chrom} position")
    S._title(ax, title or f"Regulatory elements linked to {gene}")
    return fig


LFC_END = 6.0  # bars of the gene card stop here; the number beside them is the real value


def _arrow_rows(rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame, float]]:
    """The gene card's rows by unit: (unit, rows with ``draw`` and ``text``, end of the axis)."""
    d = rows.copy()
    for col, default in (("unit", "log2FC"), ("note", ""), ("missing", "")):
        if col not in d:
            d[col] = default
        d[col] = d[col].fillna(default)
    out = []
    for unit in dict.fromkeys(d["unit"]):
        x = d[d["unit"] == unit].copy()
        end = LFC_END if unit == "log2FC" else 100.0
        big = float(x["lfc"].abs().max()) if x["lfc"].notna().any() else 1.0
        end = min(end, max(1.0 if unit == "log2FC" else 10.0, big))
        x["draw"] = x["lfc"].clip(-end, end).fillna(0.0)
        x["text"] = [f"no data{': ' + m if m else ''}" if pd.isna(v) else
                     ("▲ " if v > 0 else "▼ ") + (f"{v:+.2f}" if unit == "log2FC" else f"{v:+.0f}%") + stars(p)
                     + (f"  {n}" if n else "")
                     for v, p, n, m in zip(x["lfc"], x["padj"].astype(float), x["note"], x["missing"], strict=True)]
        out.append((unit, x, end))
    return out


def _arrow_axis(unit: str) -> str:
    return "log2 fold change" if unit == "log2FC" else "Δ methylation (percentage points)"


@ST.styled("compare", after=P._tag)
def gene_arrows(rows: pd.DataFrame, gene: str, title: str = "") -> go.Figure:
    """One gene across datasets: a bar per dataset with its value, stars for the adjusted p and a note; methylation
    has its own axis; datasets without data keep their row and say why. ``rows``: dataset, lfc, padj and optionally
    unit, note, missing."""
    s = ST.get()
    parts = _arrow_rows(rows)
    n = [len(x) for _u, x, _e in parts]
    fig = make_subplots(rows=len(parts), cols=1, row_heights=n, vertical_spacing=min(0.3, 70 / (50 * sum(n) + 60))
                        if len(parts) > 1 else 0)
    for i, (unit, x, end) in enumerate(parts, 1):
        fig.add_trace(go.Bar(x=x["draw"], y=x["dataset"], orientation="h", showlegend=False, width=0.6,
                             marker_color=[s.up if v > 0 else s.down for v in x["draw"]],
                             customdata=[[t] for t in x["text"]], hovertemplate="%{y}<br>%{customdata[0]}<extra></extra>"),
                      row=i, col=1)
        # the text starts at the middle line, on the side without the bar: never cut off and never on the bar
        for ds, v, t, gone in zip(x["dataset"], x["draw"], x["text"], x["lfc"].isna(), strict=True):
            fig.add_annotation(x=-end if gone else 0, y=ds, text=t, showarrow=False,
                               xanchor="right" if v > 0 else "left", xshift=-6 if v > 0 else 6, font=dict(color=ST.faint() if gone else ST.ink()), row=i,
                               col=1)
        if x["lfc"].notna().any():
            fig.add_vline(x=0, line=dict(color=ST.faint()), row=i, col=1)
        else:
            fig.update_xaxes(visible=False, row=i, col=1)
        fig.update_xaxes(title=_arrow_axis(unit), range=[-1.05 * end, 1.05 * end], row=i, col=1)
        fig.update_yaxes(autorange="reversed", ticks="", row=i, col=1)
    return P._layout(fig, title or f"{gene} in every dataset", height=max(240, 50 * sum(n) + 90 * len(parts) + 60))


@ST.styled("compare", after=S._finish)
def s_gene_arrows(rows, gene, title=""):
    s = ST.get()
    parts = _arrow_rows(rows)
    n = [len(x) for _u, x, _e in parts]
    fig, axs = S._subplots((4.4, 0.4 * sum(n) + 0.75 * len(parts) + 0.3), nrows=len(parts), squeeze=False,
                           gridspec_kw={"height_ratios": n, "hspace": 1.6 / max(1.0, sum(n) / len(n))})
    for ax, (unit, x, end) in zip(axs[:, 0], parts, strict=True):
        ax.barh(range(len(x)), x["draw"], height=0.6, color=[s.up if v > 0 else s.down for v in x["draw"]])
        for i, (v, t, gone) in enumerate(zip(x["draw"], x["text"], x["lfc"].isna(), strict=True)):
            ax.annotate(t.replace("▲ ", "").replace("▼ ", ""), (-end if gone else 0, i), xytext=(-4 if v > 0 else 4, 0),
                        textcoords="offset points", ha="right" if v > 0 else "left", va="center", fontsize="small",
                        color="#888888" if gone else "#222222")
        if x["lfc"].notna().any():
            ax.axvline(0, color="#888888", lw=0.6)
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
        ax.set_yticks(range(len(x)), x["dataset"])
        ax.set_ylim(len(x) - 0.5, -0.5)
        ax.set_xlim(-1.05 * end, 1.05 * end)
        ax.set_xlabel(_arrow_axis(unit) if x["lfc"].notna().any() else "")
    S._title(axs[0, 0], title or f"{gene} in every dataset")
    return fig


@ST.styled("compare", after=P._tag)
def gene_samples(panels: list[dict], gene: str, title: str = "") -> go.Figure:
    """One gene, every sample: a small panel per dataset with a point per sample and a line at each group's mean.
    ``panels``: dicts with title, unit, values (Series by sample), groups (Series by sample)."""
    fig = make_subplots(rows=1, cols=len(panels), horizontal_spacing=min(0.12, 0.3 / len(panels)),
                        subplot_titles=[f"{p['title']}<br><sup>{p['unit']}</sup>" for p in panels])
    for i, p in enumerate(panels, 1):
        g = p["groups"].astype(str).reindex(p["values"].index)
        cols = P.group_colors(g)
        for k, lv in enumerate(dict.fromkeys(g)):
            v = p["values"][g == lv].astype(float)
            off = (np.arange(len(v)) - (len(v) - 1) / 2) * min(0.16, 0.6 / max(len(v), 1))
            m = float(v.mean())
            fig.add_trace(go.Scatter(x=[k - 0.3, k + 0.3], y=[m, m], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=ST.ink(), width=2)), row=1, col=i)
            fig.add_trace(go.Scatter(x=k + off, y=v, mode="markers", showlegend=False, text=list(v.index),
                                     marker=dict(size=S_POINT, color=cols[lv], line=dict(width=0.6, color=ST.ink())),
                                     hovertemplate="%{text}<br>%{y:,.1f}<extra></extra>"), row=1, col=i)
        lv = list(dict.fromkeys(g))
        fig.update_xaxes(tickvals=list(range(len(lv))), ticktext=lv, range=[-0.6, len(lv) - 0.4], tickangle=-35,
                         row=1, col=i)
        top = 100.0 if p.get("percent") else max(1.0, float(p["values"].max()) * 1.12)
        fig.update_yaxes(range=[0, top], tickformat="~s" if top >= 10_000 else None, row=1, col=i)
    fig.update_annotations(font=dict(size=ST.get().font_size))
    fig = P._layout(fig, title or f"{gene} in every sample", height=380)
    fig.update_layout(margin=dict(t=100))
    return fig


S_POINT = 9


@ST.styled("compare", after=S._finish)
def s_gene_samples(panels, gene, title=""):
    fig, axs = S._subplots((1.55 * len(panels) + 0.4, 2.7), ncols=len(panels), squeeze=False)
    S._own_room(fig)
    for ax, p in zip(axs[0], panels, strict=True):
        g = p["groups"].astype(str).reindex(p["values"].index)
        cols = P.group_colors(g)
        lv = list(dict.fromkeys(g))
        for k, name in enumerate(lv):
            v = p["values"][g == name].astype(float)
            off = (np.arange(len(v)) - (len(v) - 1) / 2) * min(0.16, 0.6 / max(len(v), 1))
            ax.plot([k - 0.3, k + 0.3], [v.mean()] * 2, color="#222222", lw=1.4, zorder=2)
            ax.scatter(k + off, v, s=S._ps(22), color=cols[name], edgecolors="#222222", linewidths=0.4, zorder=3)
        ax.set_xticks(range(len(lv)), lv, rotation=35, ha="right")
        ax.set_xlim(-0.6, len(lv) - 0.4)
        ax.set_ylim(0, 100 if p.get("percent") else max(1.0, float(p["values"].max()) * 1.12))
        ax.set_title(f"{p['title']}\n{p['unit']}", fontsize="small")
    fig.suptitle(title or f"{gene} in every sample")
    return fig


# --------------------------------------------------------------------------- clustered summary heatmap
CLUSTER_CHOICES = {"none": "No clustering (ranked)", "rows": "Genes", "cols": "Datasets", "both": "Genes and datasets"}


def _linkage(x: np.ndarray, method: str = "average", metric: str = "euclidean"):
    from scipy.cluster.hierarchy import linkage

    x = np.nan_to_num(np.asarray(x, dtype=float))
    if metric == "correlation":
        # constant rows have no correlation: fall back to euclidean for them
        if (x.std(axis=1) == 0).any():
            metric = "euclidean"
    return linkage(x, method=method, metric=metric)


def cluster_matrix(m: pd.DataFrame, cluster: str = "both", method: str = "average", metric: str = "euclidean"):
    """Reordered matrix with the row and column linkages (None when that side is not clustered)."""
    from scipy.cluster.hierarchy import leaves_list

    zr = zc = None
    if cluster in ("rows", "both") and len(m) >= 3:
        zr = _linkage(m.values, method, metric)
        m = m.iloc[leaves_list(zr)]
    if cluster in ("cols", "both") and m.shape[1] >= 3:
        zc = _linkage(m.values.T, method, metric)
        m = m.iloc[:, leaves_list(zc)]
    elif cluster in ("cols", "both") and m.shape[1] == 2:
        zc = np.array([[0, 1, float(np.linalg.norm(np.nan_to_num(m.values[:, 0] - m.values[:, 1]))), 2]])
    return m, zr, zc


# --------------------------------------------------------------------------- changes of genes / repeats across datasets
NO_DATA = "#d5d8dc"


def stars(p) -> str:
    """*** p < 0.001, ** p < 0.01, * p < 0.05 (adjusted p)."""
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _nice_cap(v: float) -> float:
    if v < 2:
        return max(0.5, round(v * 2) / 2)
    return float(round(v)) if v < 10 else float(5 * round(v / 5))


def column_caps(m: pd.DataFrame, units: Mapping[str, str], own: bool = True, cap: float = 5.0) -> dict[str, float]:
    """Where the colour of each column stops: its 95th percentile, for log2 fold changes at most ``cap``. With
    ``own=False`` columns of the same unit share the widest range."""
    out = {}
    for i, c in enumerate(m.columns):
        v = np.abs(m.iloc[:, i].to_numpy(float))
        v = v[np.isfinite(v)]
        q = float(np.quantile(v, 0.95)) if len(v) else 1.0
        out[c] = _nice_cap(min(q, cap) if units.get(c, "log2FC") == "log2FC" else q)
    if not own:
        for u in {units.get(c, "log2FC") for c in out}:
            same = [c for c in out if units.get(c, "log2FC") == u]
            out.update(dict.fromkeys(same, max(out[c] for c in same)))
    return out


def _change_parts(m, units, padj, own, cap, show, groups, cluster, method, metric):
    """Everything both versions of the heatmap draw, in drawing order."""
    m = m.astype(float)
    units = {c: (units or {}).get(c, "log2FC") for c in m.columns}
    caps = column_caps(m, units, own, cap)
    z = m / pd.Series(caps)
    zr = None
    if groups is not None:
        levels = list(dict.fromkeys(pd.Series(groups).astype(str)))  # blocks in the order they come in ``groups``
        g = pd.Series(groups).reindex(m.index).astype(str)
        parts = []
        for name in levels:
            sub = z[(g == name).to_numpy()]
            parts.append(cluster_matrix(sub, "rows", method, metric)[0] if cluster in ("rows", "both") else sub)
        z = pd.concat(parts)
        zc = None
        if cluster in ("cols", "both"):
            z2, _, zc = cluster_matrix(z, "cols", method, metric)
            z = z2
        g = g.reindex(z.index)
    else:
        g = None
        z, zr, zc = cluster_matrix(z, cluster, method, metric)
    raw = m.loc[z.index, z.columns]
    p = padj.reindex(index=z.index, columns=z.columns).to_numpy(float) if padj is not None else np.full(z.shape, np.nan)
    v = raw.to_numpy()
    p = np.where(np.isfinite(v), p, np.nan)
    if show == "stars":
        text = np.array([[stars(x) for x in row] for row in p], dtype=object).reshape(z.shape)
    elif show == "values":
        text = np.array([[("" if not np.isfinite(a) else f"{a:+.1f}" + stars(b)) for a, b in zip(r, q, strict=True)]
                         for r, q in zip(v, p, strict=True)], dtype=object).reshape(z.shape)
    else:
        text = np.full(z.shape, "", dtype=object)
    one = len({(units[c], caps[c]) for c in z.columns}) == 1
    first = z.columns[0]
    names = list(z.columns) if one else [f"{c}\n± {caps[c]:g} " + ("%" if units[c].startswith("%") else units[c])
                                            for c in z.columns]
    bar = ((units[first], [f"−{caps[first]:g}", "0", f"+{caps[first]:g}"]) if one else
           ("Change", ["− range", "0", "+ range"]))
    return dict(z=z, raw=raw, p=p, text=text, zr=zr, zc=zc, groups=g, names=names, bar=bar, units=units)


def _white_on(z: np.ndarray) -> np.ndarray:
    return np.abs(np.nan_to_num(z)) > 0.62


@ST.styled("compare", after=P._tag)
def change_heatmap(m: pd.DataFrame, units: Mapping[str, str] | None = None, padj: pd.DataFrame | None = None,
                   own: bool = True, cap: float = 5.0, show: str = "stars", groups: pd.Series | None = None,
                   cluster: str = "both", dendrograms: bool = True, method: str = "average",
                   metric: str = "euclidean", hover: pd.DataFrame | None = None, title: str = "") -> go.Figure:
    """Changes of genes (or repeat families) in several datasets. Every column has its own colour range (written
    under its name), so log2 fold changes and % methylation can stand side by side; larger values are drawn in the
    end colour. Grey = no data. ``show``: stars for adjusted p, values, or nothing; ``groups`` puts the rows in
    labelled blocks; ``hover``: extra text per cell."""
    d = _change_parts(m, units, padj, own, cap, show, groups, cluster, method, metric)
    z, raw, zr, zc, g = d["z"], d["raw"], d["zr"], d["zc"], d["groups"]
    s = ST.get()
    nr, nc = z.shape
    top, left = dendrograms and zc is not None, dendrograms and zr is not None
    strip = g is not None
    size = max(7, min(11, 700 / max(nr, 1)))
    row_px = 20 if nr <= 60 else 14
    top_px = 60 if top else 1
    h = row_px * nr + top_px + 130
    fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", shared_yaxes="rows",
                        row_heights=[top_px, row_px * nr],
                        column_widths=[0.13 if left else 0.03 if strip else 0.001,
                                       0.87 if left else 0.97 if strip else 0.999],
                        horizontal_spacing=0.006, vertical_spacing=4 / (row_px * nr + top_px))
    xs, ys = list(range(nc)), list(range(nr))
    if raw.isna().to_numpy().any():
        fig.add_trace(go.Heatmap(z=np.where(raw.isna(), 1.0, np.nan), x=xs, y=ys, showscale=False, hoverinfo="skip",
                                 colorscale=[[0, NO_DATA], [1, NO_DATA]]), row=2, col=2)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="no data",
                                 marker=dict(symbol="square", size=10, color=NO_DATA)), row=2, col=2)
    tips = []
    for i, gene in enumerate(z.index):
        row = []
        for j, c in enumerate(z.columns):
            t = f"<b>{gene}</b> · {c}<br>{d['units'][c]} {raw.iat[i, j]:+.2f}"
            if np.isfinite(d["p"][i, j]):
                t += f"<br>adjusted p {d['p'][i, j]:.2g}"
            if hover is not None and isinstance(x := hover.at[gene, c], str) and x:
                t += f"<br>{x}"
            row.append([t, gene])
        tips.append(row)
    title_, ticks = d["bar"]
    fig.add_trace(go.Heatmap(z=z.clip(-1, 1).to_numpy(), x=xs, y=ys, colorscale=s.div_scale, zmid=0, zmin=-1, zmax=1,
                             xgap=1, ygap=1 if nr <= 60 else 0, customdata=tips,
                             hovertemplate="%{customdata[0]}<extra></extra>",
                             colorbar=dict(title=title_, tickvals=[-1, 0, 1], ticktext=ticks)), row=2, col=2)
    if show != "none" and nr <= 150:
        white = _white_on(z.to_numpy())
        for on, col in ((False, "#222222"), (True, "#ffffff")):  # black on pale cells, white on dark ones
            at = [(j, i) for i in ys for j in xs if d["text"][i][j] and white[i][j] == on]
            if at:
                fig.add_trace(go.Scatter(x=[a[0] for a in at], y=[a[1] for a in at], mode="text", hoverinfo="skip",
                                         text=[d["text"][i][j] for j, i in at], showlegend=False,
                                         textfont=dict(size=size, color=col)), row=2, col=2)
    ink = ST.ink()
    if top:
        for x_, y_ in zip(*P.dendro_coords(zc)[:2], strict=True):
            fig.add_trace(go.Scatter(x=(np.array(x_) - 5) / 10, y=y_, mode="lines", line=dict(color=ink, width=1),
                                     hoverinfo="skip", showlegend=False), row=1, col=2)
    if left:
        for x_, y_ in zip(*P.dendro_coords(zr)[:2], strict=True):
            fig.add_trace(go.Scatter(x=[-v for v in y_], y=(np.array(x_) - 5) / 10, mode="lines",
                                     line=dict(color=ink, width=1), hoverinfo="skip", showlegend=False), row=2, col=1)
    if strip:
        levels = list(dict.fromkeys(g))
        te = P.te_class_colors([str(v) for v in levels])
        cols = [te.get(str(v), s.colors[i % len(s.colors)]) for i, v in enumerate(levels)]
        fig.add_trace(go.Heatmap(z=[[levels.index(v)] for v in g], y=ys, x=[0], showscale=False, zmin=-0.5,
                                 zmax=len(levels) - 0.5, colorscale=P._discrete_scale(cols),
                                 customdata=[[v] for v in g], hovertemplate="%{customdata}<extra></extra>"),
                      row=2, col=1)
        for lv, col in zip(levels, cols, strict=True):
            n = int((g == lv).sum())
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{lv} ({n})",
                                     marker=dict(symbol="square", size=10, color=col)), row=2, col=2)
    if top:
        fig.update_yaxes(range=[0, 1.04 * max(max(y) for y in P.dendro_coords(zc)[1])], row=1, col=2)
    for r, c in ((1, 1), (1, 2), (2, 1), (2, 2)):
        on = (r, c) == (2, 2)
        fig.update_xaxes(visible=on, showgrid=False, zeroline=False, showline=False, row=r, col=c)
        fig.update_yaxes(visible=on, showgrid=False, zeroline=False, showline=False, row=r, col=c)
    labels = P.unique_labels(z.index, 30)
    fig.update_xaxes(tickvals=xs, ticktext=[n.replace("\n", "<br>") for n in d["names"]], tickangle=0 if nc <= 6 else -35,
                     ticks="", showticklabels=True, range=[-0.5, nc - 0.5], row=2, col=2)
    fig.update_yaxes(tickvals=ys, ticktext=labels, side="right", range=[nr - 0.5, -0.5], ticks="", showticklabels=True,
                     tickfont=dict(size=size), row=2, col=2)
    fig.update_yaxes(range=[nr - 0.5, -0.5], row=2, col=1)
    fig = P._layout(fig, title or "Changes across datasets", height=h)
    return P.heat_side(fig, P._names_px(labels, size))


@ST.styled("compare", after=S._finish)
def s_change_heatmap(m, units=None, padj=None, own=True, cap=5.0, show="stars", groups=None, cluster="both",
                     dendrograms=True, method="average", metric="euclidean", hover=None, title=""):
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from scipy.cluster.hierarchy import dendrogram as dg

    d = _change_parts(m, units, padj, own, cap, show, groups, cluster, method, metric)
    z, raw, zr, zc, g = d["z"], d["raw"], d["zr"], d["zc"], d["groups"]
    s = ST.get()
    nr, nc = z.shape
    top, left = dendrograms and zc is not None, dendrograms and zr is not None
    strip = g is not None
    lw = 0.6 if left else 0.12 if strip else 0.01
    rh = 0.17 if nr <= 60 else 0.12
    fig = S._figure((2.6 + 0.75 * nc + lw, 1.3 + rh * nr + (0.5 if top else 0)))
    gs = fig.add_gridspec(2, 3, width_ratios=[lw, 0.75 * nc, 0.13], height_ratios=[0.5 if top else 0.01, rh * nr],
                          wspace=0.02, hspace=0.02, top=1 - 0.35 / (1.3 + rh * nr + (0.5 if top else 0)))
    ax = fig.add_subplot(gs[1, 1])
    cm = colormaps[s.div_cmap].copy() if isinstance(s.div_cmap, str) else s.div_cmap.copy()
    cm.set_bad(NO_DATA)
    im = ax.imshow(np.ma.masked_invalid(z.clip(-1, 1).to_numpy()), cmap=cm, vmin=-1, vmax=1, aspect="auto",
                   interpolation="nearest")
    fs = min(7.0, rh * 72 * 0.62)
    if show != "none" and nr <= 150:
        white = _white_on(z.to_numpy())
        for i in range(nr):
            for j in range(nc):
                if d["text"][i][j]:
                    ax.text(j, i, d["text"][i][j], ha="center", va="center_baseline", fontsize=fs,
                            color="white" if white[i][j] else "#222222")
    ax.set_xticks(range(nc), d["names"], rotation=0 if nc <= 6 else 45, ha="center" if nc <= 6 else "right",
                  fontsize="x-small")
    ax.set_yticks(range(nr), P.unique_labels(z.index, 30), fontsize=fs)
    ax.yaxis.tick_right()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_subplot(gs[1, 2])
    name, ticks = d["bar"]
    cb = fig.colorbar(im, cax=cax, label=name)
    cb.set_ticks([-1, 0, 1], labels=ticks)
    S._beside_labels(fig, ax, cax)
    if top:
        axt = fig.add_subplot(gs[0, 1])
        dg(zc, ax=axt, color_threshold=0, above_threshold_color="#444444", no_labels=True)
        axt.axis("off")
    if left:
        axl = fig.add_subplot(gs[1, 0])
        dg(zr, ax=axl, orientation="left", color_threshold=0, above_threshold_color="#444444", no_labels=True)
        axl.invert_yaxis()
        axl.axis("off")
    handles = [Patch(color=NO_DATA, label="no data")] if raw.isna().to_numpy().any() else []
    if strip:
        levels = list(dict.fromkeys(g))
        te = P.te_class_colors([str(v) for v in levels])
        cols = [te.get(str(v), s.colors[i % len(s.colors)]) for i, v in enumerate(levels)]
        axl = fig.add_subplot(gs[1, 0])
        axl.imshow([[levels.index(v)] for v in g], cmap=ListedColormap(cols), vmin=-0.5, vmax=len(levels) - 0.5,
                   aspect="auto", interpolation="nearest")
        axl.axis("off")
        handles = [Patch(color=c, label=f"{lv} ({int((g == lv).sum())})") for lv, c in zip(levels, cols, strict=True)
                   ] + handles
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False,
                   fontsize="x-small")
    fig.suptitle(title or "Changes across datasets")
    return fig


# --------------------------------------------------------------------------- motifs in the Summary
def motif_tf_names(label: str) -> list[str]:
    """Gene symbols of a motif label: 'FOS::JUN (MA0099.3)' -> ['FOS', 'JUN']; variants like '(var.2)' dropped."""
    import re

    name = str(label).rsplit(" (", 1)[0]
    name = re.sub(r"\(var\.\d+\)", "", name)
    return [x.strip().upper() for x in name.split("::") if x.strip()]


def tf_rna_change(labels, rna: pd.DataFrame | None) -> pd.DataFrame:
    """RNA-seq log2FC / padj of each motif's TF (the strongest change when the motif names several TFs).
    ``rna``: indexed by upper-case symbol with log2FoldChange and padj."""
    rows = []
    for lab in labels:
        best = (np.nan, np.nan, "")
        if rna is not None:
            for g in motif_tf_names(lab):
                if g in rna.index:
                    v, p = float(rna.at[g, "log2FoldChange"]), float(rna.at[g, "padj"])
                    if not np.isfinite(best[0]) or abs(v) > abs(best[0]):
                        best = (v, p, g)
        rows.append({"motif": lab, "tf_lfc": best[0], "tf_padj": best[1], "tf_gene": best[2]})
    return pd.DataFrame(rows).set_index("motif")


def _motif_frame(table: pd.DataFrame, n_target: int, top: int) -> pd.DataFrame:
    d = table[table["fold"] > 1].head(top).copy()
    d["n_peaks"] = np.round(d["pct_target"] / 100 * n_target).astype(int)
    d["mlog10p"] = -np.log10(d["padj"].clip(lower=1e-300))
    d["short"] = [str(i).rsplit(" (", 1)[0] for i in d.index]
    return d


@ST.styled("chromatin", after=P._tag)
def motif_bubbles(table: pd.DataFrame, n_target: int, top: int = 30, tf: pd.DataFrame | None = None,
                  n_labels: int = 12, title: str = "") -> go.Figure:
    """Enrichment (x) vs significance (y); bubble size = peaks with the motif; colour = family, or the TF's own
    RNA-seq fold change when ``tf`` is given."""
    d = _motif_frame(table, n_target, top)
    if d.empty:
        return P.placeholder(ValueError("No enriched motifs."))
    size = 8 + 30 * np.sqrt(d["n_peaks"] / max(1, d["n_peaks"].max())) * ST.get().point_size
    fig = go.Figure()
    hover = ("%{text}<br>log2 enrichment %{x:.2f}<br>-log10 padj %{y:.1f}<br>%{customdata[0]} peaks"
             "<br>%{customdata[1]}<extra></extra>")
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0
        has = np.isfinite(v)
        if (~has).any():
            fig.add_trace(go.Scatter(x=d["log2_fold"][~has], y=d["mlog10p"][~has], mode="markers",
                                     text=d["short"][~has], name="TF not in RNA-seq",
                                     marker=dict(size=size[~has], color=P.ns(), line=dict(width=0.5, color=ST.ink())),
                                     customdata=np.stack([d["n_peaks"][~has], d["family"][~has]], axis=-1),
                                     hovertemplate=hover))
        if has.any():
            fig.add_trace(go.Scatter(
                x=d["log2_fold"][has], y=d["mlog10p"][has], mode="markers", text=d["short"][has],
                name="TF log2FC (RNA)", marker=dict(size=size[has], color=v[has], colorscale=ST.get().div_scale,
                                                     cmin=-max(lim, 0.5), cmax=max(lim, 0.5),
                                                     colorbar=dict(title="TF log2FC<br>(RNA)"),
                                                     line=dict(width=0.5, color=ST.ink())),
                customdata=np.stack([d["n_peaks"][has], [f"TF {g}: log2FC {x:+.2f}" for g, x in
                                                         zip(tf["tf_gene"].reindex(d.index)[has], v[has],
                                                             strict=True)]], axis=-1),
                hovertemplate=hover))
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        for f in fams.unique():
            sel = (fams == f).to_numpy()
            fig.add_trace(go.Scatter(x=d["log2_fold"][sel], y=d["mlog10p"][sel], mode="markers", text=d["short"][sel],
                                     name=P._short(f, 28), marker=dict(size=size[sel], color=cols[f], opacity=0.85,
                                                                        line=dict(width=0.5, color=ST.ink())),
                                     customdata=np.stack([d["n_peaks"][sel], fams[sel]], axis=-1),
                                     hovertemplate=hover))
    lab = d.head(n_labels)
    fig.add_trace(go.Scatter(x=lab["log2_fold"], y=lab["mlog10p"], mode="text", text=lab["short"],
                             textposition="top center", textfont=dict(size=10, color=ST.ink()), showlegend=False,
                             hoverinfo="skip"))
    fig.update_xaxes(title="log2 enrichment over background")
    fig.update_yaxes(title="-log10 adjusted p")
    return P._layout(fig, title or "Motif enrichment vs significance (size = peaks with the motif)", height=520)


@ST.styled("chromatin", after=S._finish)
def s_motif_bubbles(table, n_target, top=30, tf=None, n_labels=12, title=""):
    d = _motif_frame(table, n_target, top)
    fig, ax = S._subplots((5, 4))
    size = 10 + 200 * np.sqrt(d["n_peaks"] / max(1, d["n_peaks"].max()))
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
        has = np.isfinite(v)
        ax.scatter(d["log2_fold"][~has], d["mlog10p"][~has], s=size[~has], color="#bbbbbb", edgecolors="#333333",
                   linewidths=0.3, label="TF not in RNA-seq")
        sc = ax.scatter(d["log2_fold"][has], d["mlog10p"][has], s=size[has], c=v[has], cmap=ST.get().div_cmap,
                        vmin=-lim, vmax=lim, edgecolors="#333333", linewidths=0.3)
        fig.colorbar(sc, ax=ax, label="TF log2FC (RNA)", shrink=0.6)
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        ax.scatter(d["log2_fold"], d["mlog10p"], s=size, c=[cols[f] for f in fams], edgecolors="#333333",
                   linewidths=0.3, alpha=0.85)
    for r in d.head(n_labels).itertuples():
        ax.annotate(r.short, (r.log2_fold, r.mlog10p), fontsize=5, ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points")
    ax.set_xlabel("log2 enrichment over background")
    ax.set_ylabel("-log10 adjusted p")
    S._title(ax, title or "Motif enrichment vs significance")
    return fig


@ST.styled("chromatin", after=P._tag)
def motif_pbars(table: pd.DataFrame, top: int = 20, tf: pd.DataFrame | None = None, title: str = "") -> go.Figure:
    """-log10 adjusted p of the top motifs; bars coloured by family, or by the TF's RNA-seq fold change."""
    d = _motif_frame(table, 1, top).iloc[::-1]
    if d.empty:
        return P.placeholder(ValueError("No enriched motifs."))
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
        marker = dict(color=np.nan_to_num(v), colorscale=ST.get().div_scale, cmin=-lim, cmax=lim,
                      colorbar=dict(title="TF log2FC<br>(RNA)"))
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        marker = dict(color=[cols[f] for f in fams])
    fig = go.Figure(go.Bar(x=d["mlog10p"], y=d["short"], orientation="h", marker=marker,
                           customdata=np.stack([d["family"].astype(str), d["fold"]], axis=-1),
                           hovertemplate="%{y}<br>-log10 padj %{x:.1f}<br>%{customdata[0]}<br>fold "
                                         "%{customdata[1]:.2f}<extra></extra>"))
    fig.add_vline(x=-np.log10(0.05), line=dict(color=ST.faint(), dash="dot"), annotation_text="adjusted p 0.05",
                  annotation_position="top", annotation_font=dict(size=10, color=ST.faint()))
    fig.update_xaxes(title="-log10 adjusted p")
    return P._layout(fig, title or "Top motifs", height=max(340, 22 * len(d) + 120))


@ST.styled("chromatin", after=S._finish)
def s_motif_pbars(table, top=20, tf=None, title=""):
    d = _motif_frame(table, 1, top).iloc[::-1]
    fig, ax = S._subplots((4.2, max(2.2, 0.18 * len(d) + 1)))
    if tf is not None:
        from matplotlib import colormaps
        from matplotlib.colors import Normalize

        v = np.nan_to_num(tf["tf_lfc"].reindex(d.index).to_numpy(float))
        lim = max(float(np.abs(v).max()), 0.5)
        cols = colormaps[ST.get().div_cmap](Normalize(-lim, lim)(v))
    else:
        fams = d["family"].fillna("other").astype(str)
        cmap = P.group_colors(fams)
        cols = [cmap[f] for f in fams]
    ax.barh(range(len(d)), d["mlog10p"], color=cols)
    ax.set_yticks(range(len(d)), list(d["short"]))
    ax.axvline(-np.log10(0.05), color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("-log10 adjusted p")
    S._title(ax, title or "Top motifs")
    return fig
