"""Co-expression modules with WGCNA (Langfelder & Horvath 2008) via PyWGCNA (Rezaie et al. 2023).

1. The most variable genes (log scale) are correlated with each other.
2. A soft-threshold power is picked so the network is close to scale-free (pickSoftThreshold).
3. Topological overlap (TOM) measures shared neighbours; genes are clustered on 1 - TOM.
4. The tree is cut into modules with the dynamic hybrid tree cut; similar modules are merged by eigengene correlation.
5. Each module's eigengene (first principal component) is correlated with the sample sheet; hub genes have high kME.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def eigengenes(values: pd.DataFrame, modules: pd.Series) -> pd.DataFrame:
    """First PC of each module's standardised expression (modules x samples), signed to follow the mean."""
    out = {}
    for m in sorted(modules.unique()):
        if m == 0:
            continue
        genes = modules.index[modules == m]
        x = values.loc[genes]
        z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, 1), axis=0).T.values  # samples x genes
        u, s, _vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
        pc = u[:, 0] * s[0]
        if np.corrcoef(pc, z.mean(axis=1))[0, 1] < 0:
            pc = -pc
        out[m] = pc / (np.std(pc) or 1)
    return pd.DataFrame(out, index=values.columns).T


# WGCNA's standard module colours (module 1 = turquoise, 2 = blue, ...); grey = no module
WGCNA_COLORS = ["turquoise", "blue", "brown", "yellow", "green", "red", "black", "pink", "magenta", "purple",
                "greenyellow", "tan", "salmon", "cyan", "midnightblue", "lightcyan", "grey60", "lightgreen",
                "lightyellow", "royalblue", "darkred", "darkgreen", "darkturquoise", "darkgrey", "orange",
                "darkorange", "skyblue", "saddlebrown", "steelblue", "paleturquoise", "violet", "darkolivegreen",
                "darkmagenta", "sienna", "yellowgreen", "skyblue3", "plum1", "orangered4", "mediumpurple3",
                "lightsteelblue1", "lightcyan1", "ivory", "floralwhite", "darkorange2", "brown4", "bisque4",
                "darkslateblue", "plum2", "thistle2", "thistle1", "salmon4", "palevioletred3", "navajowhite2",
                "maroon", "lightpink4", "lavenderblush3", "honeydew1", "darkseagreen4", "coral1", "antiquewhite4"]
_X11 = {"grey60": "#999999", "skyblue3": "#6ca6cd", "plum1": "#ffbbff", "orangered4": "#8b2500",
        "mediumpurple3": "#8968cd", "lightsteelblue1": "#cae1ff", "lightcyan1": "#e0ffff", "darkorange2": "#ee7600",
        "brown4": "#8b2323", "bisque4": "#8b7d6b", "plum2": "#eeaeee", "thistle2": "#eed2ee", "thistle1": "#ffe1ff",
        "salmon4": "#8b4c39", "palevioletred3": "#cd6889", "navajowhite2": "#eecfa1", "lightpink4": "#8b5f65",
        "lavenderblush3": "#cdc1c5", "honeydew1": "#f0fff0", "darkseagreen4": "#698b69", "coral1": "#ff7256",
        "antiquewhite4": "#8b8378"}


def color_name(m: int) -> str:
    return "grey" if m <= 0 else WGCNA_COLORS[(m - 1) % len(WGCNA_COLORS)]


def color_hex(m: int) -> str:
    from matplotlib.colors import to_hex

    name = color_name(m)
    return _X11.get(name) or to_hex(name)


@dataclass
class ModuleResult:
    genes: pd.DataFrame  # gene_id, gene_name, module, color, kME, kWithin, kTotal
    eigengenes: pd.DataFrame  # modules x samples
    power: int
    fit: pd.DataFrame  # power, r2, slope, mean_k, median_k, max_k
    signed: bool
    linkage: np.ndarray | None = None  # gene tree on 1 - TOM
    order: list[int] = field(default_factory=list)  # leaf order of the gene tree
    log: list[str] = field(default_factory=list)
    dynamic: pd.Series | None = None  # modules from the dynamic tree cut, before merging
    tom: pd.DataFrame | None = None  # TOM for a subset of module genes (for the TOM plot)
    method: str = "PyWGCNA"
    module_tom: pd.DataFrame | None = None  # mean TOM within (diagonal) and between modules, all genes
    mds: pd.DataFrame | None = None  # gene_id, x, y, module: classical MDS of 1 - TOM for a sample of genes
    hub_tom: pd.DataFrame | None = None  # TOM between the top hub genes of every module
    edges: pd.DataFrame | None = None  # a, b, tom, module: each module gene's strongest TOM partners (Cytoscape)
    module_hub_tom: dict | None = None  # module -> TOM among its 60 highest-kME genes (hub network)

    @property
    def sizes(self) -> pd.Series:
        return self.genes[self.genes["module"] > 0]["module"].value_counts().sort_index()

    def label(self, m: int) -> str:
        return f"M{m} {color_name(m)}"


@contextlib.contextmanager
def _quiet():
    """PyWGCNA prints progress and calls sys.exit() on bad input: keep the console clean, turn exits into errors."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield buf
    except SystemExit as e:
        raise ValueError(f"WGCNA stopped: {e}") from None


def _pywgcna():
    """PyWGCNA's WGCNA class, with two small fixes for current SciPy / platforms."""
    import sys
    import types

    try:
        import resource  # noqa: F401
    except ImportError:  # Windows: PyWGCNA only uses it to report memory
        try:
            import rsrc  # noqa: F401
        except ImportError:
            sys.modules["resource"] = types.ModuleType("resource")
    stub = False
    try:
        import IPython.display  # noqa: F401
    except ImportError:  # pyvis imports IFrame for notebooks only; the app bundle leaves IPython out
        ip, disp = types.ModuleType("IPython"), types.ModuleType("IPython.display")
        disp.IFrame = type("IFrame", (), {"__init__": lambda self, *a, **k: None})
        ip.display = disp
        sys.modules["IPython"], sys.modules["IPython.display"] = ip, disp
        stub = True
    try:
        with _quiet():
            import PyWGCNA.wgcna as WM
            from scipy.stats import rankdata
    finally:
        if stub:  # matplotlib treats any IPython in sys.modules as real (reads IPython.version_info)
            sys.modules.pop("IPython", None)
            sys.modules.pop("IPython.display", None)
    if not getattr(WM, "_labseq_patched", False):
        # cutreeHybrid indexes arrays with rankdata(), which returns floats in current SciPy
        WM.rankdata = lambda *a, **k: rankdata(*a, **k).astype(int)
        WM._labseq_patched = True
    np.seterr(divide="warn", invalid="warn")  # PyWGCNA silences these globally on import
    return WM.WGCNA


def _kwithin(adj: np.ndarray, mods: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ktot = adj.sum(axis=1)
    kin = np.zeros(len(mods))
    for m in np.unique(mods):
        if m == 0:
            continue
        idx = np.where(mods == m)[0]
        kin[idx] = adj[np.ix_(idx, idx)].sum(axis=1)
    return kin, ktot


def find_modules(values: pd.DataFrame, gene_names: pd.Series, n_genes: int = 2000, power: int | None = None,
                 signed: bool = True, min_size: int = 30, cut_height: float = 0.99, merge: float = 0.25,
                 progress=None, deep_split: int = 2) -> ModuleResult:
    """WGCNA co-expression modules (PyWGCNA) from log-scale expression (genes x samples).

    Soft threshold (pickSoftThreshold), signed/unsigned adjacency, topological overlap (TOMsimilarity), average
    linkage on 1 - TOM and the dynamic hybrid tree cut (cutreeHybrid) come from PyWGCNA. Module eigengenes,
    merging of close modules, kME and kWithin are computed here, as in R WGCNA's moduleEigengenes,
    mergeCloseModules and signedKME.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    def step(f, t):
        if progress is not None:
            progress(f, t)

    if values.shape[1] < 6:
        raise ValueError("Co-expression modules need at least 6 samples (15 or more is better).")
    var = values.var(axis=1).sort_values(ascending=False)
    v = values.loc[var.index[: min(n_genes, len(var))]]
    v = v[v.std(axis=1) > 0]
    X = v.T  # samples x genes, as WGCNA wants
    net = "signed" if signed else "unsigned"
    step(0.05, "loading WGCNA")
    W = _pywgcna()
    step(0.15, "choosing the soft-threshold power")
    powers = list(range(1, 11)) + list(range(12, 31, 2))
    with _quiet():
        auto, sft = W.pickSoftThreshold(X, RsquaredCut=0.8, MeanCut=100, powerVector=powers, networkType=net)
    fit = pd.DataFrame({"power": sft["Power"].astype(int), "r2": sft["SFT.R.sq"].astype(float),
                        "slope": sft["slope"].astype(float), "mean_k": sft["mean(k)"].astype(float),
                        "median_k": sft["median(k)"].astype(float), "max_k": sft["max(k)"].astype(float)})
    if power:
        pw = int(power)
    elif auto is not None and not (isinstance(auto, float) and np.isnan(auto)):
        pw = int(auto)
    else:  # no power reaches R² 0.8 (few samples or strong batch): WGCNA's recommended default
        pw = 12 if signed else 6
    step(0.35, "adjacency and topological overlap")
    with _quiet():
        adj = np.asarray(W.adjacency(X, power=pw, adjacencyType=net), dtype=float)
        tom = np.asarray(W.TOMsimilarity(adj, TOMType=net), dtype=float)
    np.fill_diagonal(adj, 0)
    diss = np.clip(1 - tom, 0, 1)
    np.fill_diagonal(diss, 0)
    diss = (diss + diss.T) / 2
    step(0.55, "gene tree and dynamic tree cut")
    z = linkage(squareform(np.round(diss, 10), checks=False), method="average")
    with _quiet():
        cut = W.cutreeHybrid(dendro=z, distM=pd.DataFrame(diss), minClusterSize=int(min_size),
                             deepSplit=int(deep_split), pamRespectsDendro=False)
    if isinstance(cut, pd.DataFrame):  # labels are in "Name" ("labels" when nothing could be cut)
        cut = cut["Name"] if "Name" in cut.columns else cut.iloc[:, 0]
    lab = np.asarray(cut).astype(int).ravel()
    dynamic = pd.Series(lab, index=v.index)
    step(0.75, "merging close modules")
    mods = dynamic.copy()
    if merge and (mods > 0).sum():
        for _ in range(50):
            me = eigengenes(v, mods)
            if len(me) < 2:
                break
            c = np.corrcoef(me.values)
            np.fill_diagonal(c, -1)
            i, j = np.unravel_index(np.argmax(c), c.shape)
            if 1 - c[i, j] >= merge:
                break
            a_, b_ = me.index[i], me.index[j]
            mods[mods == b_] = a_
    # number modules by size, largest = 1 (turquoise), as WGCNA does
    sizes = mods[mods > 0].value_counts()
    remap = {m: i + 1 for i, m in enumerate(sizes.index)}
    mods = mods.map(lambda m: remap.get(m, 0)).astype(int)
    dsz = dynamic[dynamic > 0].value_counts()
    dynamic = dynamic.map({**{m: i + 1 for i, m in enumerate(dsz.index)}, 0: 0}).astype(int)
    me = eigengenes(v, mods)
    step(0.9, "module membership and hub genes")
    kme = np.full(len(v), np.nan)
    zv = v.sub(v.mean(axis=1), axis=0)
    for m in me.index:
        idx = np.where(mods.values == m)[0]
        e = me.loc[m].values - me.loc[m].values.mean()
        x = zv.values[idx]
        kme[idx] = (x @ e) / (np.sqrt((x ** 2).sum(axis=1)) * np.sqrt((e ** 2).sum()) + 1e-12)
    kin, ktot = _kwithin(adj, mods.values)
    genes = pd.DataFrame({"gene_id": v.index, "gene_name": [str(gene_names.get(g, g)) for g in v.index],
                          "module": mods.values.astype(int), "color": [color_name(m) for m in mods.values],
                          "kME": kme, "kWithin": kin, "kTotal": ktot})
    # TOM of up to 800 module genes (sampled at random) for the TOM plot
    rng = np.random.default_rng(0)
    in_mod = np.where(mods.values > 0)[0]
    pick = np.sort(rng.choice(in_mod, size=min(800, len(in_mod)), replace=False)) if len(in_mod) else in_mod
    tom_sub = pd.DataFrame(tom[np.ix_(pick, pick)].astype(np.float32), index=v.index[pick], columns=v.index[pick])
    step(0.95, "summaries of the topological overlap")
    mtom = module_tom(tom, mods.values)
    mds = tom_mds(diss, v.index, mods.values, rng=rng)
    hubs = genes[genes["module"] > 0].sort_values("kME", ascending=False).groupby("module").head(10)
    hidx = [v.index.get_loc(g) for g in hubs["gene_id"]]
    hub_tom = pd.DataFrame(tom[np.ix_(hidx, hidx)].astype(np.float32), index=hubs["gene_id"].values,
                           columns=hubs["gene_id"].values)
    edges = top_tom_edges(tom, v.index, mods.values)
    mh_tom = {}
    for m, gm in genes[genes["module"] > 0].sort_values("kME", ascending=False).groupby("module"):
        ix = [v.index.get_loc(g) for g in gm["gene_id"].head(60)]
        mh_tom[int(m)] = pd.DataFrame(tom[np.ix_(ix, ix)].astype(np.float32), index=v.index[ix], columns=v.index[ix])
    r2 = fit.set_index("power")["r2"].get(pw, np.nan)
    log = [f"{len(v)} most variable genes; {net} network, soft-threshold power {pw} "
           f"(scale-free fit R² {r2:.2f}{'' if power else ', picked automatically'}); dynamic hybrid tree cut "
           f"(deepSplit {deep_split}, modules of at least {min_size} genes) found {int(dsz.size)} modules, "
           f"merged to {int(sizes.size)} when eigengenes correlate above {1 - merge:.2f}; "
           f"{int((mods == 0).sum())} genes in no module (grey)."]
    step(1.0, "done")
    return ModuleResult(genes, me, pw, fit, signed, z, list(leaves_list(z)), log, dynamic, tom_sub,
                        module_tom=mtom, mds=mds, hub_tom=hub_tom, edges=edges, module_hub_tom=mh_tom)


def module_tom(tom: np.ndarray, mods: np.ndarray) -> pd.DataFrame:
    """Mean topological overlap within each module (diagonal, without self-overlap) and between modules."""
    levels = [int(m) for m in sorted(set(mods.tolist())) if m > 0]
    out = pd.DataFrame(np.nan, index=levels, columns=levels)
    idx = {m: np.where(mods == m)[0] for m in levels}
    for i, a in enumerate(levels):
        for b in levels[i:]:
            block = tom[np.ix_(idx[a], idx[b])]
            if a == b:
                n = len(idx[a])
                val = (block.sum() - np.trace(block)) / max(n * (n - 1), 1)
            else:
                val = block.mean()
            out.loc[a, b] = out.loc[b, a] = float(val)
    return out


def tom_mds(diss: np.ndarray, ids, mods: np.ndarray, n: int = 1000, rng=None) -> pd.DataFrame:
    """Classical multidimensional scaling of the TOM dissimilarity (1 - TOM) for up to ``n`` genes, grey included:
    genes that share many neighbours land close together (WGCNA's cmdscale plot)."""
    rng = rng or np.random.default_rng(0)
    k = len(ids)
    pick = np.sort(rng.choice(k, size=min(n, k), replace=False)) if k > n else np.arange(k)
    d = diss[np.ix_(pick, pick)]
    m = len(pick)
    j = np.eye(m) - 1.0 / m
    b = -0.5 * j @ (d ** 2) @ j
    w, vec = np.linalg.eigh(b)
    top = np.argsort(w)[::-1][:2]
    xy = vec[:, top] * np.sqrt(np.clip(w[top], 0, None))
    if xy.shape[1] < 2:
        xy = np.column_stack([xy, np.zeros(m)])
    return pd.DataFrame({"gene_id": np.asarray(ids)[pick], "x": xy[:, 0], "y": xy[:, 1],
                         "module": mods[pick].astype(int)})


def top_tom_edges(tom: np.ndarray, ids, mods: np.ndarray, k: int = 10) -> pd.DataFrame:
    """Within each module, every gene's ``k`` strongest topological-overlap partners (for network export)."""
    ids = np.asarray(ids)
    rows = []
    for m in sorted(set(mods.tolist())):
        if m <= 0:
            continue
        idx = np.where(mods == m)[0]
        if len(idx) < 2:
            continue
        block = tom[np.ix_(idx, idx)].copy()
        np.fill_diagonal(block, -1)
        kk = min(k, len(idx) - 1)
        best = np.argpartition(-block, kk - 1, axis=1)[:, :kk]
        seen = set()
        for i, js in enumerate(best):
            for j in js:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    rows.append((ids[idx[a]], ids[idx[b]], float(block[a, b]), int(m)))
    return pd.DataFrame(rows, columns=["a", "b", "tom", "module"])


def hub_tom_edges(res: ModuleResult, per_module: int = 10, links: int = 3) -> tuple[pd.DataFrame, list[str]]:
    """Network of the top hub genes of all modules, linked by topological overlap: each gene keeps its
    ``links`` strongest partners, so modules that share neighbours sit next to each other."""
    h = getattr(res, "hub_tom", None)
    if h is None or len(h) < 3:
        return pd.DataFrame(columns=["a", "b", "score"]), []
    g = res.genes.set_index("gene_id").loc[h.index]
    keep_ids = list(g.reset_index().sort_values("kME", ascending=False).groupby("module").head(per_module)["gene_id"])
    t = h.loc[keep_ids, keep_ids].values.astype(float)
    np.fill_diagonal(t, 0)
    keep = np.zeros_like(t, dtype=bool)
    for i in range(len(keep_ids)):
        keep[i, np.argsort(t[i])[::-1][:links]] = True
    mods = g.loc[keep_ids, "module"].values
    for ma in np.unique(mods):  # plus the strongest link between every two modules, to place related ones close
        for mb in np.unique(mods):
            if ma < mb:
                ia, ib = np.where(mods == ma)[0], np.where(mods == mb)[0]
                block = t[np.ix_(ia, ib)]
                if block.size and block.max() > 0:
                    i, j = np.unravel_index(np.argmax(block), block.shape)
                    keep[ia[i], ib[j]] = True
    keep = keep | keep.T
    rows = [(keep_ids[i], keep_ids[j], float(t[i, j])) for i in range(len(keep_ids))
            for j in range(i + 1, len(keep_ids)) if keep[i, j]]
    return pd.DataFrame(rows, columns=["a", "b", "score"]), keep_ids


def cytoscape_tables(res: ModuleResult, module: int, threshold: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Edge and node tables for Cytoscape (like WGCNA's exportNetworkToCytoscape) for one module."""
    e = getattr(res, "edges", None)
    g = res.genes.set_index("gene_id")
    if e is None:
        e = pd.DataFrame(columns=["a", "b", "tom", "module"])
    e = e[(e["module"] == module) & (e["tom"] >= threshold)]
    edges = pd.DataFrame({"fromNode": e["a"].values, "toNode": e["b"].values, "weight": e["tom"].round(5).values,
                          "fromAltName": g.loc[e["a"], "gene_name"].values if len(e) else [],
                          "toAltName": g.loc[e["b"], "gene_name"].values if len(e) else []})
    nodes = g[g["module"] == module].reset_index()[["gene_id", "gene_name", "color", "kME", "kWithin"]]
    nodes = nodes.rename(columns={"gene_id": "nodeName", "gene_name": "altName", "color": "nodeAttr.module"})
    return edges, nodes


def eigengene_network(me: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Eigengene adjacency (r + 1) / 2 and its clustering tree (for the eigengene dendrogram/heatmap)."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    if len(me) < 2:
        return pd.DataFrame(1.0, index=me.index, columns=me.index), None
    c = pd.DataFrame(np.corrcoef(me.values), index=me.index, columns=me.index)
    d = np.clip(1 - c.values, 0, 2)
    np.fill_diagonal(d, 0)
    return (c + 1) / 2, linkage(squareform((d + d.T) / 2, checks=False), method="average")


def gene_significance(values: pd.DataFrame, genes: pd.DataFrame, trait: pd.Series) -> pd.Series:
    """Gene significance: correlation of each module gene's expression with a trait."""
    t = trait.reindex(values.columns).astype(float)
    ok = t.notna().values
    x = values.loc[genes["gene_id"]].values[:, ok]
    tt = t.values[ok] - t.values[ok].mean()
    x = x - x.mean(axis=1, keepdims=True)
    r = (x @ tt) / (np.sqrt((x ** 2).sum(axis=1)) * np.sqrt((tt ** 2).sum()) + 1e-12)
    return pd.Series(r, index=genes["gene_id"].values)


def hub_edges(res: ModuleResult, values: pd.DataFrame, module: int, n: int = 30, threshold: float = 0.0) -> \
        tuple[pd.DataFrame, list[str]]:
    """Edges between the ``n`` highest-kME genes of a module, weighted by the soft-thresholded correlation."""
    g = res.genes[res.genes["module"] == module].sort_values("kME", ascending=False).head(n)
    ids = list(g["gene_id"])
    if len(ids) < 2:
        return pd.DataFrame(columns=["a", "b", "score"]), ids
    c = np.corrcoef(values.loc[ids].values)
    a = ((1 + c) / 2) ** res.power if res.signed else np.abs(c) ** res.power
    np.fill_diagonal(a, 0)
    if threshold > 0:
        keep = a >= threshold
    else:  # each gene keeps its 3 strongest links, so every hub is connected
        keep = np.zeros_like(a, dtype=bool)
        for i in range(len(ids)):
            keep[i, np.argsort(a[i])[::-1][:3]] = True
        keep = keep | keep.T
    rows = [(ids[i], ids[j], float(a[i, j])) for i in range(len(ids)) for j in range(i + 1, len(ids)) if keep[i, j]]
    e = pd.DataFrame(rows, columns=["a", "b", "score"])
    return e.reset_index(drop=True), ids


def hub_tom_module_edges(res: ModuleResult, module: int, n: int = 30, links: int = 3) -> \
        tuple[pd.DataFrame, list[str]]:
    """Edges between the ``n`` highest-kME genes of a module weighted by topological overlap (TOM); each gene
    keeps its ``links`` strongest. Empty when the saved TOM does not hold these genes."""
    g = res.genes[res.genes["module"] == module].sort_values("kME", ascending=False).head(n)
    tom = (getattr(res, "module_hub_tom", None) or {}).get(int(module), getattr(res, "tom", None))
    ids = [i for i in g["gene_id"] if tom is not None and i in tom.index]
    if len(ids) < 3:
        return pd.DataFrame(columns=["a", "b", "score"]), ids
    t = tom.loc[ids, ids].to_numpy(dtype=float).copy()
    np.fill_diagonal(t, 0)
    keep = np.zeros_like(t, dtype=bool)
    for i in range(len(ids)):
        keep[i, np.argsort(t[i])[::-1][:links]] = True
    keep = keep | keep.T
    rows = [(ids[i], ids[j], float(t[i, j])) for i in range(len(ids)) for j in range(i + 1, len(ids)) if keep[i, j]]
    return pd.DataFrame(rows, columns=["a", "b", "score"]), ids


def module_go(res: ModuleResult, gene_sets: dict[str, list[str]], library: str, min_size: int = 10,
              max_size: int = 1000) -> dict[str, pd.DataFrame]:
    """Over-representation (GO or any gene-set library) per module, against all genes of the network."""
    from labseq.analysis.enrichment import ora

    names = res.genes.set_index("gene_id")["gene_name"].fillna("").astype(str)
    background = [n for n in names.unique() if n]
    out = {}
    for m in sorted(x for x in res.genes["module"].unique() if x > 0):
        genes = [names[i] for i in res.genes.loc[res.genes["module"] == m, "gene_id"] if names.get(i)]
        r = ora(genes, gene_sets, background, library, res.label(m), min_size, max_size)
        out[res.label(m)] = r.table
    return out


def trait_table(samples: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Sample-sheet columns as numbers: numeric columns as is, each group of a categorical column as 0/1."""
    out = {}
    for c in columns:
        v = samples[c]
        num = pd.to_numeric(v, errors="coerce")
        if num.notna().mean() > 0.9 and num.nunique() > 2:
            out[c] = num
            continue
        levels = [x for x in sorted(v.astype(str).unique()) if x not in ("", "nan")]
        for lvl in levels if len(levels) > 2 else levels[1:]:
            out[f"{c}: {lvl}"] = (v.astype(str) == lvl).astype(float)
    return pd.DataFrame(out, index=samples.index)


def module_trait(me: pd.DataFrame, traits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pearson r and p between module eigengenes and traits (modules x traits)."""
    from scipy.stats import pearsonr

    t = traits.reindex(me.columns)
    r = pd.DataFrame(index=me.index, columns=t.columns, dtype=float)
    p = r.copy()
    for m in me.index:
        for c in t.columns:
            ok = t[c].notna()
            if ok.sum() > 2 and t.loc[ok, c].std() > 0:
                rr, pp = pearsonr(me.loc[m, ok.values].values, t.loc[ok, c].values)
                r.loc[m, c], p.loc[m, c] = rr, pp
    return r, p


# --------------------------------------------------------------------------- networks

def hubs(edges: pd.DataFrame) -> pd.DataFrame:
    """Degree and a betweenness-like score per gene (shortest paths through it), most connected first."""
    deg = pd.concat([edges["a"], edges["b"]]).value_counts()
    nodes = list(deg.index)
    idx = {n: i for i, n in enumerate(nodes)}
    adj: list[list[int]] = [[] for _ in nodes]
    for a, b in edges[["a", "b"]].itertuples(index=False):
        adj[idx[a]].append(idx[b])
        adj[idx[b]].append(idx[a])
    between = np.zeros(len(nodes))
    for s in range(len(nodes)):  # Brandes' algorithm, unweighted
        stack, pred = [], [[] for _ in nodes]
        sigma = np.zeros(len(nodes))
        sigma[s] = 1
        dist = np.full(len(nodes), -1)
        dist[s] = 0
        queue = [s]
        while queue:
            v = queue.pop(0)
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = np.zeros(len(nodes))
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += sigma[v] / sigma[w] * (1 + delta[w])
            if w != s:
                between[w] += delta[w]
    n = len(nodes)
    norm = (n - 1) * (n - 2) if n > 2 else 1
    return pd.DataFrame({"gene": nodes, "degree": deg.values, "betweenness": between / norm}).sort_values(
        ["degree", "betweenness"], ascending=False).reset_index(drop=True)


def layout(edges: pd.DataFrame, nodes: list[str], seed: int = 1) -> np.ndarray:
    """Spring layout positions (n x 2) for ``nodes`` (edges: a, b, score)."""
    from labseq.analysis.terms import spring_layout

    idx = {n: i for i, n in enumerate(nodes)}
    sim = np.zeros((len(nodes), len(nodes)))
    for a, b, s in edges[["a", "b", "score"]].itertuples(index=False):
        if a in idx and b in idx:
            sim[idx[a], idx[b]] = sim[idx[b], idx[a]] = max(float(s), 0.05)
    return spring_layout(pd.DataFrame(sim, index=nodes, columns=nodes), threshold=0.0, seed=seed)
