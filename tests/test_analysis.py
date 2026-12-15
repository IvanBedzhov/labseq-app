import numpy as np
import pandas as pd
import pytest

from labseq.analysis import qc
from labseq.analysis.deseq import DESettings, run_de
from labseq.analysis.enrichment import gsea_prerank, ora


def test_qc_pca_separates_groups(simulated):
    counts, samples = simulated
    v = qc.vst(qc.filter_low_counts(counts))
    res = qc.pca(v)
    pc1 = res.scores["PC1"]
    a, b = pc1[samples.condition == "A"], pc1[samples.condition == "B"]
    assert (a.max() < b.min()) or (b.max() < a.min())
    assert res.variance_ratio["PC1"] > 0.5


def test_size_factors_recover_depth():
    rng = np.random.default_rng(0)
    base = rng.poisson(200, size=(500, 1))
    counts = pd.DataFrame(np.hstack([base, base * 2, base * 4]), columns=["a", "b", "c"])
    sf = qc.size_factors(counts)
    assert np.allclose(sf["b"] / sf["a"], 2, rtol=0.05) and np.allclose(sf["c"] / sf["a"], 4, rtol=0.05)


def test_deseq_recovers_planted_genes(simulated):
    counts, samples = simulated
    res = run_de(counts, samples, DESettings("condition", "A", "B", covariates=["batch"]))
    sig = res.significant()
    up = set(sig.index[sig.log2FoldChange > 0])
    down = set(sig.index[sig.log2FoldChange < 0])
    planted_up = {f"G{i}" for i in range(100)}
    planted_down = {f"G{i}" for i in range(100, 200)}
    assert len(up & planted_up) / len(up) > 0.9 and len(up & planted_up) > 70
    assert len(down & planted_down) / len(down) > 0.9 and len(down & planted_down) > 70
    assert np.isclose(res.table.reindex(list(planted_up))["log2FoldChange"].median(), 2, atol=0.3)
    assert "log2FoldChange_shrunk" in res.table


def test_deseq_needs_replicates(simulated):
    counts, samples = simulated
    s = samples.copy()
    s.loc["S1", "condition"] = "C"
    s.loc["S2", "condition"] = "B"
    import pytest

    with pytest.raises(ValueError, match="replicates"):
        run_de(counts, s, DESettings("condition", "C", "B"))


def test_ora_and_gsea_find_planted_set(simulated):
    counts, samples = simulated
    res = run_de(counts, samples, DESettings("condition", "A", "B", shrink=False))
    rng = np.random.default_rng(3)
    genes = list(counts.index)
    sets = {f"random_{i}": list(rng.choice(genes, 40, replace=False)) for i in range(30)}
    sets["planted_up"] = [f"G{i}" for i in range(60)]
    sets["planted_down"] = [f"G{i}" for i in range(100, 160)]
    sig = res.significant()
    up = sig.index[sig.log2FoldChange > 0].tolist()
    o = ora(up, sets, res.table.index[res.table.padj.notna()].tolist())
    assert o.table.iloc[0]["term"] == "planted_up"
    assert o.table.iloc[0]["padj"] < 1e-10

    g = gsea_prerank(res.ranking(by="gene_id"), sets, permutations=200, min_size=10)
    top = g.table.set_index("term")
    assert top.loc["planted_up", "NES"] > 1.5 and top.loc["planted_up", "fdr"] < 0.05
    assert top.loc["planted_down", "NES"] < -1.5 and top.loc["planted_down", "fdr"] < 0.05
    assert "planted_up" in g.curves and len(g.curves["planted_up"]["hits"]) == top.loc["planted_up", "size"]


def test_limma_voom_recovers_planted_genes(simulated):
    counts, samples = simulated
    res = run_de(counts, samples, DESettings("condition", "A", "B", engine="limma"))
    sig = res.significant()
    planted = {f"G{i}" for i in range(200)}
    assert len(set(sig.index) & planted) / len(sig) > 0.9 and len(set(sig.index) & planted) > 140


def test_lrt_normal_shrink_and_lfc_threshold(simulated):
    counts, samples = simulated
    lrt = run_de(counts, samples, DESettings("condition", "A", "B", test="lrt"))
    assert lrt.settings.reduced == "~ 1" and len(lrt.significant()) > 140
    normal = run_de(counts, samples, DESettings("condition", "A", "B", shrink_method="normal"))
    assert "log2FoldChange_shrunk" in normal.table
    strict = run_de(counts, samples, DESettings("condition", "A", "B", lfc_test=True, lfc_threshold=1.0))
    plain = run_de(counts, samples, DESettings("condition", "A", "B", lfc_threshold=1.0))
    # testing |LFC| > 1 is stricter than testing LFC != 0
    assert (strict.table["pvalue"].median() >= plain.table["pvalue"].median())
    assert strict.diagnostics.get("dispersions") is not None


def test_interaction_finds_genotype_by_treatment_genes():
    rng = np.random.default_rng(3)
    genes, cols, rows = 600, {}, []
    base = rng.lognormal(5, 1, genes)
    for g in ("WT", "KO"):
        for t in ("ctrl", "drug"):
            for r in range(3):
                fc = np.ones(genes)
                if g == "KO" and t == "drug":
                    fc[:50] = 6  # KO effect only under drug
                mu = base * fc
                cols[f"{g}_{t}_{r}"] = rng.negative_binomial(20, 20 / (20 + mu))
                rows.append((f"{g}_{t}_{r}", g, t))
    counts = pd.DataFrame(cols, index=[f"G{i}" for i in range(genes)])
    samples = pd.DataFrame(rows, columns=["sample", "genotype", "treatment"]).set_index("sample")
    s = DESettings("genotype", "WT", "KO", test="interaction", factor2="treatment", reference2="ctrl",
                   target2="drug", lfc_threshold=0.5)
    res = run_de(counts, samples, s)
    sig = set(res.significant().index)
    assert len(sig & {f"G{i}" for i in range(50)}) >= 40 and len(sig - {f"G{i}" for i in range(50)}) < 10


def test_all_pairs():
    from labseq.analysis.deseq import all_pairs

    assert all_pairs(["a", "b", "c"], "a") == [("a", "b"), ("a", "c")]
    assert len(all_pairs(["a", "b", "c", "d"])) == 6


def test_qc_metrics_outliers_batch_and_sex(simulated):
    counts, samples = simulated
    names = pd.Series({g: g for g in counts.index})
    names["G1500"], names["G1501"] = "mt-Co1", "Xist"
    m = qc.qc_metrics(counts, names)
    assert {"total_reads", "genes_detected"} <= set(m.columns) and (m.filter(like="mito").iloc[:, 0] > 0).all()
    v = qc.vst(qc.filter_low_counts(counts))
    out = qc.pca_outliers(qc.pca(v).scores)
    assert len(out) == len(counts.columns)
    shifted = v.copy()
    shifted.loc[:, samples.batch == "y"] += 3
    fixed = qc.remove_batch_effect(shifted, samples, "batch", ["condition"])
    gap = (fixed.loc[:, samples.batch == "y"].mean(axis=1) - fixed.loc[:, samples.batch == "x"].mean(axis=1)).abs()
    assert gap.median() < 0.5
    assert len(qc.sex_check(v, names, samples)) == len(counts.columns)


def test_compare_quadrants_concordance_rrho():
    from labseq.analysis import compare as C

    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=2000), index=[f"g{i}" for i in range(2000)])
    b = a + rng.normal(scale=0.3, size=2000)
    m = pd.DataFrame({"lfc_a": a, "lfc_b": b})
    m["category"] = np.where((a.abs() > 1) & (b.abs() > 1), "Both", np.where(a.abs() > 1, "Only A", "Neither"))
    q = C.quadrant_genes(m, "both")
    assert sum(len(v) for v in q.values()) == (m["category"] == "Both").sum()
    c = C.concordance(m)
    assert c["same_direction_both"] > 95
    mat, edges = C.rrho(a, b, steps=20)
    assert mat.shape == (19, 19) and mat[0, 0] > 10 and mat[0, -1] < mat[0, 0]
    tc = C.trend_clusters(pd.DataFrame({"x": a, "y": b, "z": -a}).head(300), k=3)
    assert tc.nunique() == 3


def test_ulm_activity_signs():
    from labseq.analysis import activity as A

    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(1000)]
    stat = pd.Series(rng.normal(size=1000), index=genes)
    stat.iloc[:40] += 4  # targets of TF1 go up
    stat.iloc[40:80] -= 4  # activated targets of TF2 go down
    net = pd.DataFrame({"source": ["TF1"] * 40 + ["TF2"] * 40, "gene_id": genes[:80], "weight": 1.0})
    scores, pvals = A.ulm(stat.to_frame("stat"), net)
    assert scores.loc["TF1", "stat"] > 5 and scores.loc["TF2", "stat"] < -5 and pvals.max().max() < 1e-5


def test_gene_set_scores_and_markers(simulated):
    from labseq.analysis import scoring as SC

    counts, samples = simulated
    v = qc.vst(qc.filter_low_counts(counts))
    names = pd.Series({g: g for g in counts.index})
    sets = {"planted_up": [f"G{i}" for i in range(100)], "random": [f"G{i}" for i in range(1000, 1100)]}
    for method in ("zscore", "gsva", "ssgsea"):
        sc = SC.score_sets(v, names, sets, method)
        t = SC.group_test(sc, samples["condition"])
        assert t.iloc[0]["gene_set"] == "planted_up", method


def test_coexpression_modules_and_hubs():
    from labseq.analysis import coexpression as CX

    rng = np.random.default_rng(2)
    n = 20
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    rows = [f1 + rng.normal(scale=0.3, size=n) for _ in range(80)] + \
           [f2 + rng.normal(scale=0.3, size=n) for _ in range(80)] + [rng.normal(size=n) for _ in range(140)]
    v = pd.DataFrame(rows, index=[f"g{i}" for i in range(300)], columns=[f"s{i}" for i in range(n)])
    res = CX.find_modules(v, pd.Series(v.index, index=v.index), n_genes=300, min_size=20, merge=0.25)
    mod_of = res.genes.set_index("gene_id")["module"]
    assert mod_of[[f"g{i}" for i in range(80)]].mode()[0] > 0
    assert mod_of[[f"g{i}" for i in range(80)]].mode()[0] != mod_of[[f"g{i}" for i in range(80, 160)]].mode()[0]
    traits = pd.DataFrame({"f1": f1}, index=v.columns)
    r, _p = CX.module_trait(res.eigengenes, traits)
    assert r["f1"].abs().max() > 0.9
    # PyWGCNA pieces: scale-free fit table, dynamic tree cut labels, colours, TOM sample, kWithin, hubs
    assert {"power", "r2", "mean_k"} <= set(res.fit.columns) and res.method == "PyWGCNA"
    assert res.dynamic is not None and len(res.dynamic) == len(res.genes)
    assert res.genes.loc[res.genes["module"] == 1, "color"].iloc[0] == "turquoise"
    assert CX.color_hex(0) == "#808080" and res.tom.shape[0] == res.tom.shape[1] > 0
    assert (res.genes["kWithin"] <= res.genes["kTotal"] + 1e-9).all()
    m1 = int(res.genes["module"].max())
    e, ids = CX.hub_edges(res, v, m1, 10)
    assert len(ids) == min(10, int((res.genes["module"] == m1).sum())) and len(e) > 0
    gs = CX.gene_significance(v, res.genes.head(20), pd.Series(f1, index=v.columns))
    assert gs.abs().max() > 0.5
    adj, tree = CX.eigengene_network(res.eigengenes)
    assert adj.shape[0] == len(res.eigengenes)
    edges = pd.DataFrame({"a": ["hub"] * 5 + ["x1"], "b": ["x1", "x2", "x3", "x4", "x5", "x2"], "score": 0.9})
    h = CX.hubs(edges)
    assert h.iloc[0]["gene"] == "hub" and h.iloc[0]["degree"] == 5


def test_project_file_roundtrip(simulated):
    from labseq import project
    from labseq.core.io import CountData
    from labseq.core.workspace import Workspace

    counts, samples = simulated
    ws = Workspace()
    ws.set_data(CountData(counts, pd.Series(counts.index, index=counts.index), "sim"), samples)
    ws.project_name = "Saved one"
    ws.cache["x"] = 1
    data = project.dump(ws, {"de_alpha": 0.01})
    assert data.startswith(project.MAGIC)
    ws2 = Workspace()
    widgets = project.load(ws2, data)
    assert widgets == {"de_alpha": 0.01} and ws2.project_name == "Saved one" and ws2.cache == {}
    assert ws2.counts.counts.equals(ws.counts.counts)
    with pytest.raises(ValueError):
        project.load(ws2, b"not a project")


def test_project_saved_to_a_chosen_folder(simulated, tmp_path, monkeypatch):
    """Save into a folder the user picks (created if missing), list it there, open it again."""
    from labseq import project
    from labseq.core.io import CountData
    from labseq.core.workspace import Workspace
    from labseq.ui import _settable

    counts, samples = simulated
    ws = Workspace()
    ws.set_data(CountData(counts, pd.Series(counts.index, index=counts.index), "sim"), samples)
    folder = tmp_path / "my projects" / "rnaseq"
    path = project.save_to(ws, f"  {folder}  ", "exp1.iblabseq", {"de_alpha": 0.05})
    assert path == folder / "exp1.iblabseq" and path.exists()
    assert project.projects_in(folder) == [path]
    ws2 = Workspace()
    assert project.load(ws2, path.read_bytes()) == {"de_alpha": 0.05}
    with pytest.raises(ValueError):
        project.save_to(ws, folder, "bad/name")
    # an empty box saves into the default folder; a relative path (inside the read-only app) is refused
    monkeypatch.setattr(project, "default_folder", lambda: tmp_path / "default")
    assert project.save_to(ws, "  ", "x").parent == tmp_path / "default"
    with pytest.raises(ValueError, match="full folder path"):
        project.save_to(ws, ".", "x")
    assert project.projects_in("relative/folder") == []
    # data editor edits and chart selections (dicts) are never written back into widgets
    assert _settable("x") and _settable([1, 2]) and not _settable({"edited_rows": {}})


def test_tom_views_deep_trees_and_friendly_errors():
    """TOM summaries, Cytoscape tables, a gene tree too deep for scipy's recursive dendrogram, and plot errors
    turned into notes instead of crashes."""
    import sys

    from scipy.cluster.hierarchy import dendrogram, linkage

    from labseq import plots as P
    from labseq import static_plots as S
    from labseq.analysis import coexpression as CX

    rng = np.random.default_rng(0)
    tom = rng.uniform(0, 0.1, (60, 60))
    mods = np.repeat([1, 2, 0], 20)
    tom[:20, :20] += 0.5
    tom[20:40, 20:40] += 0.4
    tom = (tom + tom.T) / 2
    np.fill_diagonal(tom, 1)
    mt = CX.module_tom(tom, mods)
    assert list(mt.index) == [1, 2] and mt.loc[1, 1] > mt.loc[1, 2] and mt.loc[2, 2] > mt.loc[1, 2]
    mds = CX.tom_mds(1 - tom, [f"g{i}" for i in range(60)], mods, n=50)
    assert len(mds) == 50 and set(mds.columns) == {"gene_id", "x", "y", "module"}
    e = CX.top_tom_edges(tom, [f"g{i}" for i in range(60)], mods, k=3)
    assert set(e["module"]) == {1, 2} and (e["tom"] > 0.4).all()

    x = rng.normal(size=(200, 4))
    z = linkage(x, "average")
    ic, dc, leaves = P.dendro_coords(z)
    d = dendrogram(z, no_plot=True)
    assert leaves == d["leaves"] and sorted(map(tuple, ic)) == sorted(map(tuple, d["icoord"]))
    n = 5000  # a chain tree: scipy's dendrogram recurses once per level
    chain = np.array([[0, 1, 1, 2]] + [[n + i - 1, i + 1, i + 1, i + 2] for i in range(1, n - 1)], dtype=float)
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        fig = P.module_dendrogram(chain, {"Modules": np.ones(n, dtype=int)})
        assert "error" not in (fig.layout.meta or {})
        S.to_bytes(S.module_dendrogram(chain, {"Modules": np.ones(n, dtype=int)}), "png")
    finally:
        sys.setrecursionlimit(old)

    bad = P.tom_mds(pd.DataFrame({"gene_id": ["a"], "x": [0.0]}))  # missing columns: a note, not a crash
    assert "error" in bad.layout.meta and "missing" in bad.layout.meta["error"]
    assert "fewer" in P.friendly(RecursionError())
    with pytest.raises(KeyError):  # publication exports still raise (their callers show the note)
        S.tom_mds(pd.DataFrame({"gene_id": ["a"], "x": [0.0]}))
