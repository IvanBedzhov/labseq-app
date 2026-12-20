"""Visualisation helpers: style, labels, gene lists, heatmap clustering, overlaps, term networks, plots."""

import json

import numpy as np
import pandas as pd
import pytest

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis import compare as C
from labseq.analysis import genelists as G
from labseq.analysis import heatmap as H
from labseq.analysis import terms as T
from labseq.labels import repel


@pytest.fixture(autouse=True)
def _fresh_style():
    ST.use(ST.FigureStyle())
    yield
    ST.use(ST.FigureStyle())


@pytest.fixture(scope="module")
def de_table():
    rng = np.random.default_rng(0)
    n = 1500
    lfc = rng.normal(0, 1.5, n)
    p = np.clip(np.exp(-np.abs(lfc) * rng.uniform(1, 5, n)), 1e-40, 1)
    t = pd.DataFrame({"gene_name": [f"Gene{i}" for i in range(n)], "baseMean": rng.lognormal(5, 2, n),
                      "log2FoldChange": lfc, "pvalue": p, "padj": np.clip(p * 10, 0, 1)},
                     index=[f"ENSG{i:05d}" for i in range(n)])
    t["log2FoldChange_shrunk"] = t["log2FoldChange"] * 0.8
    return t


@pytest.fixture(scope="module")
def expr(de_table):
    rng = np.random.default_rng(1)
    samples = pd.DataFrame({"condition": ["WT"] * 3 + ["KO"] * 3, "batch": list("abcabc")},
                           index=[f"S{i}" for i in range(6)])
    base = rng.lognormal(5, 1, (len(de_table), 1))
    fc = np.where(np.arange(6) >= 3, 2 ** de_table["log2FoldChange"].values[:, None], 1)
    values = pd.DataFrame(base * fc * rng.lognormal(0, 0.1, (len(de_table), 6)), index=de_table.index,
                          columns=samples.index)
    return values, samples


# ------------------------------------------------------------------ style

def test_group_colours_are_stable_and_follow_palette():
    s = ST.get()
    s.palette = "Okabe-Ito (colour-blind safe)"
    a = P.group_colors(pd.Series(["KO", "WT"]))
    b = P.group_colors(pd.Series(["WT", "KO", "Het"]))
    assert a["KO"] == b["KO"] and a["WT"] == b["WT"]  # same colour whatever the order or plot
    assert len(set(b.values())) == 3
    assert a["KO"] == ST.PALETTES["Okabe-Ito (colour-blind safe)"][0]
    s.group_colors["WT"] = "#777777"
    assert P.group_colors(["WT"])["WT"] == "#777777"


def test_journal_width_scales_exports():
    s = ST.get()
    s.journal = "Nature: 1 column (89 mm)"
    s.apply_journal()
    assert s.export_font_size == 7
    w, h = s.fit((4.0, 3.0))
    assert np.isclose(w, 89 / 25.4) and np.isclose(h / w, 0.75)
    fig = S.volcano(pd.DataFrame({"gene_name": ["a", "b"], "baseMean": [1, 2], "log2FoldChange": [1.0, -2.0],
                                  "pvalue": [0.01, 0.2], "padj": [0.02, 0.3]}, index=["A", "B"]))
    assert np.isclose(fig.get_figwidth(), 89 / 25.4)
    s.custom_width_mm = 120
    assert s.width_mm == 120


def test_up_down_colours_used_in_volcano(de_table):
    ST.get().up_down = "Orange / blue (colour-blind safe)"
    fig = P.volcano(de_table)
    colours = {tr.name.split(" (")[0]: tr.marker.color for tr in fig.data}
    assert colours["Up"] == "#D55E00" and colours["Down"] == "#0072B2"


def test_font_size_applies_to_both_kinds_of_plot(de_table):
    ST.get().font_size = 20
    ST.get().export_font_size = 11
    fig = P.ma_plot(de_table)
    assert fig.layout.font.size == 20
    S.ma_plot(de_table)
    import matplotlib.pyplot as plt

    assert plt.rcParams["font.size"] == 11


# ------------------------------------------------------------------ labels

def test_repel_separates_overlapping_labels():
    x = np.array([0.0, 0.01, 0.02, 0.03])
    y = np.array([1.0, 1.0, 1.0, 1.0])
    texts = ["Alpha", "Beta", "Gamma", "Delta"]
    pos = repel(x, y, texts, xlim=(-1, 1), ylim=(0, 2))
    char_w, line_h = 0.011 * 2, 0.03 * 2  # in data units (axes span 2)
    for i in range(4):
        for j in range(i + 1, 4):
            dx = abs(pos[i, 0] - pos[j, 0])
            dy = abs(pos[i, 1] - pos[j, 1])
            min_dx = (len(texts[i]) + len(texts[j])) / 2 * char_w
            assert dx >= min_dx * 0.9 or dy >= line_h * 0.9, (i, j, dx, dy)


# ------------------------------------------------------------------ gene lists

def test_parse_and_match_gene_lists():
    names = pd.Series({"ENSMUSG01": "Ezh2", "ENSMUSG02": "Suz12", "ENSMUSG03": "Eed", "ENSMUSG04": "Eed"})
    typed = G.parse_genes("Gene\nezh2, SUZ12;ENSMUSG03.5\tNotAGene\nezh2")
    assert typed == ["ezh2", "SUZ12", "ENSMUSG03.5", "NotAGene"]
    ids, missing = G.match_genes(typed + ["Eed"], names)
    assert ids == ["ENSMUSG01", "ENSMUSG02", "ENSMUSG03", "ENSMUSG04"]
    assert missing == ["NotAGene"]


# ------------------------------------------------------------------ heatmap

def test_heatmap_clusters_recover_patterns():
    rng = np.random.default_rng(0)
    up = rng.normal(0, 0.2, (20, 6)) + np.array([0, 0, 0, 3, 3, 3])
    down = rng.normal(0, 0.2, (20, 6)) + np.array([3, 3, 3, 0, 0, 0])
    values = pd.DataFrame(2 ** (np.vstack([up, down]) + 5), index=[f"u{i}" for i in range(20)] + [f"d{i}" for i in range(20)],
                          columns=list("abcdef"))
    names = pd.Series(values.index, index=values.index)
    for method, metric in [("average", "correlation"), ("ward", "euclidean"), ("complete", "spearman")]:
        hm = H.prepare(values, list(values.index), names, k=2, method=method, metric=metric)
        cl = hm.clusters
        assert cl.nunique() == 2
        assert cl[[f"u{i}" for i in range(20)]].nunique() == 1 and cl[[f"d{i}" for i in range(20)]].nunique() == 1
        assert list(hm.clusters.values[:1]) == [1]  # numbered top to bottom
    tbl = H.cluster_table(hm)
    assert set(tbl.columns) == {"gene_id", "gene_name", "cluster"} and len(tbl) == 40


def test_heatmap_scales_and_sample_order(expr, de_table):
    values, samples = expr
    ids = list(de_table.index[:30])
    z = H.prepare(values, ids, de_table["gene_name"], scale="zscore")
    assert np.allclose(z.values.mean(axis=1), 0, atol=1e-9)
    raw = H.prepare(values, ids, de_table["gene_name"], scale="normalized", cluster_rows=False)
    assert list(raw.values.index) == ids and np.allclose(raw.values.values, values.loc[ids].values)
    ordered = H.prepare(values, ids, de_table["gene_name"], samples=samples, order_by=["condition"])
    assert list(ordered.values.columns) == ["S3", "S4", "S5", "S0", "S1", "S2"]  # KO before WT (sorted)
    with pytest.raises(ValueError):
        H.prepare(values, ["nope"], de_table["gene_name"])


# ------------------------------------------------------------------ overlaps

def test_intersections_and_venn():
    sets = {"A": {"1", "2", "3", "4"}, "B": {"3", "4", "5"}, "C": {"4", "6"}}
    inter = C.intersections(sets).set_index("label")
    assert inter.loc["A", "size"] == 2 and inter.loc["A & B", "size"] == 1
    assert inter.loc["A & B & C", "genes"] == ["4"]
    assert inter["size"].sum() == len(set().union(*sets.values()))
    v = C.venn_counts(sets)
    assert v[("A",)] == 2 and v[("A", "B")] == 1 and v[("A", "B", "C")] == 1 and v[("C",)] == 1
    with pytest.raises(ValueError):
        C.venn_counts({"A": set()})


def test_fc_table_categories(de_table):
    b = de_table.copy()
    b["padj"] = b["padj"].values[::-1]
    m = C.fc_table(de_table, b)
    assert set(m["category"]) <= set(P.FC_CATS)
    both = m[m["category"] == "Both"]
    assert ((both["padj_a"] < 0.05) & (both["padj_b"] < 0.05)).all()
    r_all, _ = C.fc_correlation(m)
    assert r_all > 0.99


# ------------------------------------------------------------------ enrichment helpers

@pytest.fixture
def ora_table():
    return pd.DataFrame({
        "term": ["cell cycle", "mitotic cell cycle", "DNA replication", "immune response", "T cell activation"],
        "padj": [1e-8, 1e-6, 1e-4, 1e-3, 1e-2], "pvalue": [1e-9, 1e-7, 1e-5, 1e-4, 1e-3],
        "genes": ["A;B;C;D", "A;B;C", "C;D;E", "X;Y;Z", "X;Y"],
        "overlap": ["4/100", "3/80", "3/50", "3/200", "2/90"], "n_overlap": [4, 3, 3, 3, 2],
        "gene_ratio": [0.4, 0.3, 0.3, 0.3, 0.2], "odds_ratio": [5, 4, 3, 2, 2], "combined_score": [50, 40, 30, 20, 10],
    })


def test_term_clusters_and_simplify(ora_table):
    c = T.cluster_terms(ora_table, threshold=0.5).table.set_index("term")
    assert c.loc["mitotic cell cycle", "representative"] == "cell cycle"
    assert c.loc["T cell activation", "representative"] == "immune response"
    s = T.simplify(ora_table, 0.5)  # DNA replication shares 2/5 genes with cell cycle: kept
    assert set(s["term"]) == {"cell cycle", "immune response", "DNA replication"}
    assert s.set_index("term").loc["cell cycle", "n_similar_terms"] == 1
    pos = T.spring_layout(T.similarity(T.term_genes(ora_table)))
    assert pos.shape == (5, 2) and np.isfinite(pos).all()


def test_gene_term_matrix(ora_table):
    lfc = pd.Series({"A": 2.0, "B": -1.0, "C": 0.5, "X": 3.0})
    m = T.gene_term_matrix(ora_table, lfc, top=5)
    assert m.loc["cell cycle", "A"] == 2.0 and np.isnan(m.loc["immune response", "A"])
    assert m.loc["immune response", "Z"] == 0.0  # member without a fold change
    assert list(m.columns[:1]) == ["C"]  # in most terms (3)


# ------------------------------------------------------------------ every plot draws, interactive and static

def test_all_plots_render(de_table, expr, ora_table, tmp_path):
    values, samples = expr
    hl = {"My list": list(de_table.index[:5]), "Pathway": list(de_table.index[5:9])}
    figs = []
    for fn in ("volcano", "ma_plot"):
        figs.append((getattr(P, fn)(de_table, highlight=hl, labels=["Gene100"], dim_others=True,
                                    column="log2FoldChange_shrunk"),
                     getattr(S, fn)(de_table, highlight=hl, labels=["Gene100"], n_labels=5)))
    hm = H.prepare(values, list(de_table.index[:40]), de_table["gene_name"], samples=samples, k=3, cluster_cols=True)
    figs.append((P.heatmap(hm, samples, ["condition", "batch"]), S.heatmap(hm, samples, ["condition", "batch"])))
    for kind in P.GENE_PLOT_KINDS:
        args = (values, list(de_table.index[:3]), de_table["gene_name"], samples, "condition", kind, True,
                de_table["padj"].to_dict(), ("WT", "KO"))
        figs.append((P.gene_panel(*args), S.gene_panel(*args)))
    sets = {"A": set(de_table.index[:50]), "B": set(de_table.index[30:90]), "C": set(de_table.index[80:100])}
    inter = C.intersections(sets)
    sizes = {k: len(v) for k, v in sets.items()}
    figs.append((P.upset(inter, sizes), S.upset(inter, sizes)))
    vc = C.venn_counts(sets)
    figs.append((P.venn(vc, list(sets)), S.venn(vc, list(sets))))
    m = C.fc_table(de_table, de_table.assign(log2FoldChange=de_table["log2FoldChange"] * -1))
    figs.append((P.fc_scatter(m, "A", "B"), S.fc_scatter(m, "A", "B")))
    for fn in ("ora_dotplot", "ora_barplot"):
        figs.append((getattr(P, fn)(ora_table), getattr(S, fn)(ora_table)))
    figs.append((P.ora_compare({"up": ora_table, "down": ora_table.iloc[2:]}),
                 S.ora_compare({"up": ora_table, "down": ora_table.iloc[2:]})))
    sim = T.similarity(T.term_genes(ora_table))
    pos = T.spring_layout(sim)
    figs.append((P.term_network(ora_table, sim, pos), S.term_network(ora_table, sim, pos)))
    gm = T.gene_term_matrix(ora_table, pd.Series({"A": 1.0}))
    figs.append((P.gene_concept_heatmap(gm), S.gene_concept_heatmap(gm)))
    gsea = ora_table.rename(columns={"padj": "fdr", "genes": "leading_edge"}).assign(
        NES=[2.1, 1.8, -1.5, -2.2, 1.1], size=[100, 80, 50, 200, 90])
    ranking = pd.Series(np.linspace(3, -3, 30), index=list("ABCDEXYZ") + [f"g{i}" for i in range(22)])
    curves = {"cell cycle": {"res": list(np.sin(np.linspace(0, 3, 30))), "hits": [0, 1, 2]},
              "immune response": {"res": list(-np.sin(np.linspace(0, 3, 30))), "hits": [5, 6, 7]}}
    stats = {"cell cycle": (2.1, 0.01), "immune response": (-2.2, 0.02)}
    figs += [(P.gsea_bar(gsea), S.gsea_bar(gsea)), (P.gsea_dotplot(gsea), S.gsea_dotplot(gsea)),
             (P.gsea_curves(curves, 30, stats, ranking), S.gsea_curves(curves, 30, stats, ranking)),
             (P.gsea_curve(curves["cell cycle"]["res"], [0, 1], 30, "cell cycle", 2.1, 0.01),
              S.gsea_curve(curves["cell cycle"]["res"], [0, 1], 30, "cell cycle", 2.1, 0.01)),
             (P.gsea_ridge(gsea, ranking), S.gsea_ridge(gsea, ranking)),
             (P.term_network(gsea, sim, pos, color="NES"), S.term_network(gsea, sim, pos, color="NES"))]
    for i, (interactive, static) in enumerate(figs):
        interactive.to_json()
        out = S.to_bytes(static, "pdf" if i % 2 else "svg")
        assert out.startswith(b"%PDF") if i % 2 else b"<svg" in out
    # TIFF export
    assert S.to_bytes(S.venn(vc, list(sets)), "tiff", dpi=72)[:2] in (b"II", b"MM")


def test_volcano_labels_and_selection_ids(de_table):
    fig = P.volcano(de_table, n_labels=3, labels=["Gene7"], highlight={"x": ["ENSG00010"]})
    texts = {a.text for a in fig.layout.annotations}
    assert "Gene7" in texts and "Gene10" in texts and len(texts) >= 5
    event = {"selection": {"points": [{"customdata": [0.01, 50, "ENSG00001"]}, {"customdata": [0.2, 3, "ENSG00002"]}]}}
    assert P.selected_gene_ids(event) == ["ENSG00001", "ENSG00002"]
    assert P.selected_gene_ids(None) == []


def test_compose_makes_one_vector_figure(de_table):
    fig = S.compose([lambda: S.volcano(de_table), lambda: S.ma_plot(de_table), lambda: S.venn({("A",): 1, ("B",): 2,
                     ("A", "B"): 3}, ["A", "B"])], ncols=2, width_mm=183)
    assert np.isclose(fig.get_figwidth(), 183 / 25.4)
    svg = S.to_bytes(fig, "svg").decode()
    for letter in ("A", "B", "C"):
        assert f">{letter}<" in svg  # editable panel letters
    with pytest.raises(ValueError):
        S.compose([])


def test_view_roundtrip():
    from labseq import views
    from labseq.analysis.genelists import GeneList
    from labseq.core.workspace import Workspace

    ws = Workspace()
    ws.style.palette = "Dark2"
    ws.store("genelists")["PRC2"] = GeneList("PRC2", ["Ezh2", "Suz12"], "pasted")
    state = {"de_hm_x_k": 3, "de_volcano_x_labels": "Ezh2", "rep_de_volcano": True, "de_run": False,
             "ora_lists": ["PRC2"], "obj": object()}
    text = views.dump(ws, state, "test")
    data = json.loads(text)
    assert "rep_de_volcano" not in data["settings"] and "de_run" not in data["settings"] and "obj" not in data["settings"]
    ws2 = Workspace()
    new_state: dict = {}
    n = views.load(ws2, text, new_state)
    assert ws2.style.palette == "Dark2" and ws2.store("genelists")["PRC2"].genes == ["Ezh2", "Suz12"]
    assert new_state["de_volcano_x_labels"] == "Ezh2" and n["gene_lists"] == 1
    with pytest.raises(ValueError):
        views.load(ws2, "{}", {})


def test_palette_change_and_reset_reach_group_colours():
    s = ST.get()
    s.palette = "Okabe-Ito (colour-blind safe)"
    s.reset_group_colors(["WT", "KO"])
    assert P.group_colors(["WT", "KO"])["KO"] == ST.PALETTES["Okabe-Ito (colour-blind safe)"][1]
    s.set_group_color("KO", "#123456")
    s.palette = "Dark2"
    assert P.group_colors(["WT", "KO"])["KO"] == "#123456"  # a hand-picked colour survives a palette change
    assert P.group_colors(["WT", "KO"])["WT"] == ST.PALETTES["Dark2"][0]
    s.reset_group_colors(["WT", "KO"])
    assert P.group_colors(["WT", "KO"])["KO"] == ST.PALETTES["Dark2"][1]


def test_per_plot_overrides_and_themes(de_table):
    s = ST.get()
    s.set_kind("volcano", "up_color", "#00ff00")
    v = P.volcano(de_table)
    m = P.ma_plot(de_table)
    colours = lambda f: {str(t.marker.color) for t in f.data}  # noqa: E731
    assert any("#00ff00" in c for c in colours(v)) and not any("#00ff00" in c for c in colours(m))
    assert v.layout.meta["kind"] == "volcano"
    s.reset_kind("volcano")
    assert not any("#00ff00" in c for c in colours(P.volcano(de_table)))
    try:
        ST.set_theme("dark")
        assert P.volcano(de_table).layout.paper_bgcolor not in (None, "white", "#ffffff")
        ST.set_theme("dark_white_plots")
        assert P.volcano(de_table).layout.paper_bgcolor in ("white", "#ffffff", "#fff")
    finally:
        ST.set_theme("light")


def test_colour_scales_render_everywhere():
    """Every listed scale (incl. matplotlib/seaborn-only ones like coolwarm, mako) works in plotly and matplotlib,
    reversed too."""
    import plotly.graph_objects as go

    s = ST.get()
    for name in [*ST.DIVERGING, *ST.SEQUENTIAL]:
        for rev in (False, True):
            scale = ST.cscale(ST.cmap_name(name, rev))
            go.Heatmap(z=[[0, 1]], colorscale=scale)  # raised "not a valid colorscale" for 'coolwarm' before
            assert scale[0][0] == 0 and scale[-1][0] == 1
    s.diverging, s.reverse_diverging = "coolwarm", True
    s.sequential, s.reverse_sequential = "mako", True
    assert s.div_cmap.endswith("_r") and s.seq_cmap.endswith("_r")
    m = pd.DataFrame(np.arange(12.0).reshape(3, 4) - 6, index=list("abc"), columns=list("wxyz"))
    P.matrix_heatmap(m, "t", True, "r")
    S.matrix_heatmap(m, "t", True, "r")
    P.module_heatmap(m, "t", False, "x")


def test_presets_resets_and_unused_settings():
    s = ST.FigureStyle()
    ST.use(s)
    s.apply_preset("Presentation")
    assert s.font_size == 18 and s.line_scale > 1
    s.apply_preset("Dark slides")
    assert s.background == "dark" and ST.dark_plots()
    assert S.plt.rcParams is not None and s.mpl_rc()["savefig.facecolor"] != "white"
    s.set_kind("volcano", "point_size", 2.5)
    s.reset_defaults()
    assert s.background == "white" and s.font_size == ST.FigureStyle().font_size and not s.kinds
    s.point_size = 2.0
    s.reset_kind_defaults("heatmap")
    assert s.for_kind("heatmap").point_size == 1.0 and s.point_size == 2.0
    assert ST.uses("volcano", "up_color") and not ST.uses("volcano", "diverging")
    assert not ST.uses("heatmap", "point_size") and ST.uses("heatmap", "font_size") and ST.uses(None, "palette")


def test_references_have_dois():
    from labseq import references as R

    for page, keys in R.PAGE_REFS.items():
        assert keys and all(k in R.REFS for k in keys), page
    md = R.markdown(R.PAGE_REFS["coexpression"])
    assert "doi.org/10.1093/bioinformatics/btad415" in md and "WGCNA" in md
    assert all(r.doi.startswith("10.") or r.url for r in R.REFS.values())
