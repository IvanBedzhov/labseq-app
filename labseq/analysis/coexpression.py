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
    blocks: list[dict] = field(default_factory=list)  # blockwise runs: per block its gene positions and gene tree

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


def tree_cut(W, z: np.ndarray, diss: np.ndarray, min_size: int, deep_split: int) -> np.ndarray:
    """Dynamic hybrid tree cut: module per gene, 0 = none. The branches come from PyWGCNA's cutreeHybrid; its second
    step (genes left over by the tree join the module they are closest to on average) is done here, because PyWGCNA
    puts branches too small for a module into the module *before* the closest one."""
    with _quiet():
        cut = W.cutreeHybrid(dendro=z, distM=pd.DataFrame(diss), minClusterSize=int(min_size),
                             deepSplit=int(deep_split), pamRespectsDendro=False, pamStage=False)
    if isinstance(cut, pd.DataFrame):  # labels are in "Name" ("labels" when nothing could be cut)
        cut = cut["Name"] if "Name" in cut.columns else cut.iloc[:, 0]
    lab = np.asarray(cut).astype(int).ravel()
    mods = np.unique(lab[lab > 0])
    left = np.flatnonzero(lab == 0)
    if not len(mods) or not len(left):
        return lab
    near = np.column_stack([diss[np.ix_(left, np.flatnonzero(lab == m))].mean(axis=1) for m in mods])
    h = np.sort(z[:, 2])  # genes further away than 99 % of the tree's height range stay grey, as in cutreeHybrid
    low = h[max(int(round(len(h) * 0.05)) - 1, 0)]
    ok = near.min(axis=1) < 0.99 * (h[-1] - low) + low
    out = lab.copy()
    out[left[ok]] = mods[near.argmin(axis=1)][ok]
    return out


def _kwithin(adj: np.ndarray, mods: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ktot = adj.sum(axis=1)
    kin = np.zeros(len(mods))
    for m in np.unique(mods):
        if m == 0:
            continue
        idx = np.where(mods == m)[0]
        kin[idx] = adj[np.ix_(idx, idx)].sum(axis=1)
    return kin, ktot


def _fit_table(sft: pd.DataFrame) -> pd.DataFrame:
    """The table of pickSoftThreshold, with R² signed as in the WGCNA tutorials: a scale-free network has many genes
    with few links and few with many (slope < 0); a good fit with a rising line is the opposite and counts as
    negative."""
    fit = pd.DataFrame({"power": sft["Power"].astype(int), "r2": sft["SFT.R.sq"].astype(float),
                        "slope": sft["slope"].astype(float), "mean_k": sft["mean(k)"].astype(float),
                        "median_k": sft["median(k)"].astype(float), "max_k": sft["max(k)"].astype(float)})
    fit["r2"] *= -np.sign(fit["slope"])
    return fit


def _how(r2: float, n_samples: int) -> str:
    return ", picked automatically" if r2 > 0.8 else f", no power reaches 0.8: the usual one for {n_samples} samples"


def pick_power(fit: pd.DataFrame, n_samples: int, signed: bool, r2: float = 0.8, mean_k: float = 100) -> int:
    """The lowest power with signed R² above 0.8 and mean connectivity up to 100 (as R's pickSoftThreshold); without
    one (few samples, strong groups or batches) the default of the WGCNA authors for this number of samples."""
    ok = fit[(fit["r2"] > r2) & (fit["mean_k"] <= mean_k)]
    if len(ok):
        return int(ok["power"].min())
    k = 9 if n_samples < 20 else 8 if n_samples <= 30 else 7 if n_samples <= 40 else 6
    return 2 * k if signed else k


def find_modules(values: pd.DataFrame, gene_names: pd.Series, n_genes: int = 2000, power: int | None = None,
                 signed: bool = True, min_size: int = 30, cut_height: float = 0.99, merge: float = 0.25,
                 progress=None, deep_split: int = 2, block_size: int = 5000) -> ModuleResult:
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
    v = values.loc[var.index[: min(n_genes, len(var)) if n_genes else len(var)]]  # n_genes 0 = all genes
    v = v[v.std(axis=1) > 0]
    if len(v) > block_size:
        return _blockwise(v, gene_names, power, signed, min_size, merge, step, deep_split, block_size,
                          whole=not n_genes or n_genes >= len(var))
    X = v.T  # samples x genes, as WGCNA wants
    net = "signed" if signed else "unsigned"
    step(0.05, "loading WGCNA")
    W = _pywgcna()
    step(0.15, "choosing the soft-threshold power")
    powers = list(range(1, 11)) + list(range(12, 31, 2))
    with _quiet():
        _, sft = W.pickSoftThreshold(X, RsquaredCut=0.8, MeanCut=100, powerVector=powers, networkType=net)
    fit = _fit_table(sft)
    if power:
        pw = int(power)
    else:
        pw = pick_power(fit, X.shape[0], signed)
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
    lab = tree_cut(W, z, diss, min_size, deep_split)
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
           f"(scale-free fit R² {r2:.2f}{'' if power else _how(r2, v.shape[1])}); dynamic hybrid tree cut "
           f"(deepSplit {deep_split}, modules of at least {min_size} genes) found {int(dsz.size)} modules, "
           f"merged to {int(sizes.size)} when eigengenes correlate above {1 - merge:.2f}; "
           f"{int((mods == 0).sum())} genes in no module (grey)."]
    step(1.0, "done")
    return ModuleResult(genes, me, pw, fit, signed, z, list(leaves_list(z)), log, dynamic, tom_sub,
                        module_tom=mtom, mds=mds, hub_tom=hub_tom, edges=edges, module_hub_tom=mh_tom)


def _unit_rows(v: pd.DataFrame) -> np.ndarray:
    """Genes x samples, centred and scaled to length 1: the correlation of two genes is the dot product."""
    x = v.to_numpy(dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _adj_rows(z: np.ndarray, rows: np.ndarray, power: int, signed: bool) -> np.ndarray:
    """Adjacency of the genes ``rows`` to every gene (self-adjacency 0), as WGCNA: ((1 + r) / 2)^power signed,
    |r|^power unsigned."""
    c = np.clip(z[rows] @ z.T, -1, 1)
    a = ((1 + c) / 2) ** power if signed else np.abs(c) ** power
    a[np.arange(len(rows)), rows] = 0
    return a.astype(np.float32)


def tom_subset(z: np.ndarray, rows, power: int, signed: bool) -> np.ndarray:
    """Exact topological overlap among a few genes, with shared neighbours counted over the whole network
    (TOM_ij = (sum_u a_iu a_uj + a_ij) / (min(k_i, k_j) + 1 - a_ij)); needs only these genes' rows."""
    rows = np.asarray(rows, dtype=int)
    a = _adj_rows(z, rows, power, signed).astype(np.float64)
    k = a.sum(axis=1)
    shared = a @ a.T
    a_ss = a[:, rows]
    tom = (shared + a_ss) / (np.minimum.outer(k, k) + 1 - a_ss)
    np.fill_diagonal(tom, 1.0)
    return tom


def _connectivity(z: np.ndarray, mods: np.ndarray, power: int, signed: bool, chunk: int = 1500):
    """kWithin and kTotal over the whole network, a chunk of genes at a time (never the full matrix)."""
    n = len(z)
    kin, ktot = np.zeros(n), np.zeros(n)
    for a0 in range(0, n, chunk):
        rows = np.arange(a0, min(n, a0 + chunk))
        a = _adj_rows(z, rows, power, signed)
        ktot[rows] = a.sum(axis=1)
        for m in np.unique(mods[rows]):
            if m <= 0:
                continue
            sel = mods[rows] == m
            kin[rows[sel]] = a[np.ix_(sel, mods == m)].sum(axis=1)
    return kin, ktot


def preblocks(z: np.ndarray, block_size: int, seed: int = 0) -> list[np.ndarray]:
    """Split genes into blocks of at most ``block_size`` that keep correlated genes together (WGCNA's projective
    k-means pre-clustering): many small k-means clusters, ordered by their centres' similarity, packed into
    blocks in that order."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.cluster.vq import kmeans2

    n = len(z)
    k = int(max(2, min(n // 20, 100 * n / block_size)))
    rng = np.random.default_rng(seed)
    cent, lab = kmeans2(z, z[rng.choice(n, k, replace=False)], iter=20, minit="matrix", seed=seed)
    used = [c for c in range(k) if (lab == c).any()]
    if len(used) > 2:
        cn = cent[used] / (np.linalg.norm(cent[used], axis=1, keepdims=True) + 1e-12)
        order = [used[i] for i in leaves_list(linkage(cn, method="average", metric="cosine"))]
    else:
        order = used
    blocks, cur = [], []
    for c in order:
        members = list(np.where(lab == c)[0])
        while members:  # a cluster bigger than a block is split
            room = block_size - len(cur)
            cur += members[:room]
            members = members[room:]
            if len(cur) >= block_size:
                blocks.append(np.array(sorted(cur)))
                cur = []
    if cur:
        if blocks and len(cur) < block_size // 4:  # a small remainder joins the smallest block if it fits
            small = int(np.argmin([len(b) for b in blocks]))
            if len(blocks[small]) + len(cur) <= block_size * 1.1:
                blocks[small] = np.array(sorted(list(blocks[small]) + cur))
                cur = []
        if cur:
            blocks.append(np.array(sorted(cur)))
    return blocks


def _merge_close(v: pd.DataFrame, mods: pd.Series, merge: float, rounds: int = 500) -> pd.Series:
    """Merge the two modules whose eigengenes correlate best until none correlate above 1 - ``merge``."""
    mods = mods.copy()
    if not merge or not (mods > 0).sum():
        return mods
    for _ in range(rounds):
        me = eigengenes(v, mods)
        if len(me) < 2:
            break
        c = np.corrcoef(me.values)
        np.fill_diagonal(c, -1)
        i, j = np.unravel_index(np.argmax(c), c.shape)
        if 1 - c[i, j] >= merge:
            break
        mods[mods == me.index[j]] = me.index[i]
    return mods


def _blockwise(v: pd.DataFrame, gene_names: pd.Series, power, signed: bool, min_size: int, merge: float, step,
               deep_split: int, block_size: int, whole: bool) -> ModuleResult:
    """WGCNA blockwiseModules: one soft-threshold power for all genes, a network, gene tree and tree cut in each
    block of correlated genes, then modules merged across blocks and kME / connectivity over all genes."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    net = "signed" if signed else "unsigned"
    z = _unit_rows(v)
    step(0.03, "loading WGCNA")
    W = _pywgcna()
    step(0.06, "choosing the soft-threshold power (on the most variable genes)")
    powers = list(range(1, 11)) + list(range(12, 31, 2))
    with _quiet():
        _, sft = W.pickSoftThreshold(v.iloc[:block_size].T, RsquaredCut=0.8, MeanCut=100, powerVector=powers,
                                     networkType=net)
    fit = _fit_table(sft)
    if power:
        pw = int(power)
    else:
        pw = pick_power(fit, v.shape[1], signed)
    step(0.1, "splitting the genes into blocks of correlated genes")
    blocks = preblocks(z, block_size)
    labels = np.zeros(len(v), dtype=int)
    info, nxt = [], 1
    for b, idx in enumerate(blocks):
        f0 = 0.12 + 0.6 * b / len(blocks)
        step(f0, f"block {b + 1} of {len(blocks)} ({len(idx):,} genes): adjacency and topological overlap")
        X = v.iloc[idx].T
        with _quiet():
            adj = np.asarray(W.adjacency(X, power=pw, adjacencyType=net), dtype=float)
            tom = np.asarray(W.TOMsimilarity(adj, TOMType=net), dtype=float)
        del adj
        diss = np.clip(1 - tom, 0, 1)
        del tom
        np.fill_diagonal(diss, 0)
        diss = (diss + diss.T) / 2
        step(f0 + 0.4 / len(blocks), f"block {b + 1} of {len(blocks)}: gene tree and dynamic tree cut")
        zl = linkage(squareform(np.round(diss, 10), checks=False), method="average")
        lab = tree_cut(W, zl, diss, min_size, deep_split)
        del diss
        for m in sorted(set(lab.tolist()) - {0}):
            labels[idx[lab == m]] = nxt
            nxt += 1
        info.append({"genes": idx, "linkage": zl, "n_modules": int(len(set(lab.tolist()) - {0}))})
    dynamic = pd.Series(labels, index=v.index)
    step(0.75, "merging close modules across blocks")
    mods = _merge_close(v, dynamic, merge)
    sizes = mods[mods > 0].value_counts()
    remap = {m: i + 1 for i, m in enumerate(sizes.index)}
    mods = mods.map(lambda m: remap.get(m, 0)).astype(int)
    dsz = dynamic[dynamic > 0].value_counts()
    dynamic = dynamic.map({**{m: i + 1 for i, m in enumerate(dsz.index)}, 0: 0}).astype(int)
    me = eigengenes(v, mods)
    step(0.82, "module membership and connectivity over all genes")
    mv = mods.values
    kme = np.full(len(v), np.nan)
    zv = v.sub(v.mean(axis=1), axis=0)
    for m in me.index:
        idx = np.where(mv == m)[0]
        e = me.loc[m].values - me.loc[m].values.mean()
        x = zv.values[idx]
        kme[idx] = (x @ e) / (np.sqrt((x ** 2).sum(axis=1)) * np.sqrt((e ** 2).sum()) + 1e-12)
    kin, ktot = _connectivity(z, mv, pw, signed)
    genes = pd.DataFrame({"gene_id": v.index, "gene_name": [str(gene_names.get(g, g)) for g in v.index],
                          "module": mv.astype(int), "color": [color_name(m) for m in mv],
                          "kME": kme, "kWithin": kin, "kTotal": ktot})
    step(0.9, "topological overlap summaries (exact, on samples of genes)")
    rng = np.random.default_rng(0)
    ids = v.index
    in_mod = np.where(mv > 0)[0]
    pick = np.sort(rng.choice(in_mod, size=min(800, len(in_mod)), replace=False)) if len(in_mod) else in_mod
    tom_sub = pd.DataFrame(tom_subset(z, pick, pw, signed).astype(np.float32), index=ids[pick], columns=ids[pick])
    per = np.concatenate([rng.choice(np.where(mv == m)[0], min(60, int((mv == m).sum())), replace=False)
                          for m in sorted(set(mv.tolist()) - {0})]) if len(in_mod) else np.array([], int)
    mtom = module_tom(tom_subset(z, per, pw, signed), mv[per]) if len(per) else None
    sm = np.sort(rng.choice(len(v), size=min(1000, len(v)), replace=False))
    mds = tom_mds(1 - tom_subset(z, sm, pw, signed), ids[sm], mv[sm], n=len(sm), rng=rng)
    hubs = genes[genes["module"] > 0].sort_values("kME", ascending=False).groupby("module").head(10)
    hidx = np.array([ids.get_loc(g) for g in hubs["gene_id"]], dtype=int)
    hub_tom = pd.DataFrame(tom_subset(z, hidx, pw, signed).astype(np.float32), index=hubs["gene_id"].values,
                           columns=hubs["gene_id"].values) if len(hidx) else None
    mh_tom, edge_parts = {}, []
    for m, gm in genes[genes["module"] > 0].sort_values("kME", ascending=False).groupby("module"):
        top = np.array([ids.get_loc(g) for g in gm["gene_id"].head(300)], dtype=int)
        t = tom_subset(z, top, pw, signed)
        mh_tom[int(m)] = pd.DataFrame(t[:60, :60].astype(np.float32), index=ids[top[:60]], columns=ids[top[:60]])
        edge_parts.append(top_tom_edges(t, ids[top], np.full(len(top), int(m))))
    edges = pd.concat(edge_parts, ignore_index=True) if edge_parts else None
    r2 = fit.set_index("power")["r2"].get(pw, np.nan)
    log = [f"{'All' if whole else 'The'} {len(v):,} {'expressed' if whole else 'most variable'} genes in "
           f"{len(blocks)} blocks of at most {block_size:,} correlated genes (blockwise WGCNA); {net} network, "
           f"soft-threshold power {pw} (scale-free fit R² {r2:.2f} on the {min(block_size, len(v)):,} most variable "
           f"genes{'' if power else _how(r2, v.shape[1])}); dynamic hybrid tree cut in each block (deepSplit "
           f"{deep_split}, modules of at least {min_size} genes) found {int(dsz.size)} modules, merged across blocks "
           f"to {int(sizes.size)} when eigengenes correlate above {1 - merge:.2f}; {int((mv == 0).sum()):,} genes in "
           "no module (grey). kME and connectivity use all genes; topological overlap plots use exact values for "
           "samples of genes."]
    step(1.0, "done")
    return ModuleResult(genes, me, pw, fit, signed, info[0]["linkage"], [], log, dynamic, tom_sub,
                        module_tom=mtom, mds=mds, hub_tom=hub_tom, edges=edges, module_hub_tom=mh_tom,
                        blocks=[{"genes": b["genes"], "linkage": b["linkage"], "n_modules": b["n_modules"]}
                                for b in info])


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


def adjust_all(p: pd.DataFrame) -> pd.DataFrame:
    """Benjamini-Hochberg over every module x trait test of the table."""
    from labseq.analysis.limma import bh

    s = p.stack()
    return bh(pd.Series(s.to_numpy(float), index=range(len(s)))).set_axis(s.index).unstack().reindex(
        index=p.index, columns=p.columns)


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
