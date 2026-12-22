"""A made-up mouse embryo .h5ad (WT and Eomes KO, 3 embryos each) with known answers.

It looks like a processed file from a facility: cell types, UMAP, samples, log-normalised values and a 'counts' layer.
The numbers are invented; only the gene names are real. What was put in (:data:`TRUTH`) is what the pages must find,
so it serves as example data, for the plot check and for the tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from labseq.analysis.singlecell import ready_sets

TYPES = {  # cell type -> (share in WT, share in KO, markers, share of cells in S, G2M)
    "Epiblast": (0.34, 0.40, "Pou5f1 Sox2 Otx2 Fgf5 Dnmt3b Utf1 Pim2 Slc7a3 Sfrp2 Tdgf1 Car14 Epcam", (0.45, 0.30)),
    "Primitive streak": (0.16, 0.20, "T Mixl1 Wnt3 Eomes Fgf8 Nodal Gsc Fst Lhx1 Sp5 Wnt3a Evx1", (0.45, 0.30)),
    "Nascent mesoderm": (0.18, 0.08, "Mesp1 Lefty2 Snai1 Pdgfra Msgn1 Lhx1 Fn1 Mesp2 Dll3 Tbx6 Cited1 Hand1", (0.38, 0.25)),
    "Definitive endoderm": (0.05, 0.05, "Sox17 Foxa2 Cer1 Hhex Trh Cldn6 Krt19 Cldn4 Spink1 Emb Pyy Gsc", (0.30, 0.18)),
    "Visceral endoderm": (0.12, 0.12, "Afp Ttr Apoa1 Apoe Amn Cubn Apom Rbp4 Trf Apob Fgb Dab2", (0.28, 0.15)),
    "Extraembryonic ectoderm": (0.145, 0.145, "Bmp4 Elf5 Tfap2c Cdx2 Rhox5 Wnt7b Esrrb Hand1 Ascl2 Gata3 Krt8 Krt18", (0.40, 0.25)),
    "Primordial germ cells": (0.005, 0.005, "Prdm1 Dppa3 Ifitm3 Tfap2c Nanos3 Dnd1 Prdm14 Kit Sox2 Pou5f1 Nanog Alpl", (0.30, 0.15)),
}
KO_GENE = "Eomes"
CHANGED = {"Primitive streak": 120, "Nascent mesoderm": 90}  # genes that differ in the KO, half up, half down
G1_ARREST = "Primitive streak"  # fewer cycling cells in the KO
WNT_DOWN = "Primitive streak"  # the Wnt response is weaker in the KO
CENTRE = {"Epiblast": (-1.0, 0.0), "Primitive streak": (2.6, 1.2), "Nascent mesoderm": (6.0, 3.4), "Definitive endoderm":
          (5.4, -2.6), "Visceral endoderm": (-6.8, -5.2), "Extraembryonic ectoderm": (-7.0, 4.8), "Primordial germ cells":
          (1.0, 5.6)}


def simulate(n_cells: int = 9000, reps: int = 3, effect: bool = True, seed: int = 11, extra_genes: int = 0):
    """Returns (counts cells x genes, obs, gene names, UMAP, truth). ``effect=False``: KO and WT are the same."""
    r = np.random.default_rng(seed)
    sets = {s["id"]: s for s in ready_sets()}
    marks = {t: v[2].split() for t, v in TYPES.items()}
    genes = sorted({g for s in sets.values() for k in ("up", "down") for g in s[k]["mouse"]} | {g for m in marks.values() for g in m}
                   | {"Actb", "Gapdh", "mt-Co1", "mt-Nd1", "S100a8", "S100a9", "Hbb-bs", "Hba-a1"})
    genes += [f"Gene{i}" for i in range(extra_genes)]
    ix = {g: i for i, g in enumerate(genes)}
    m = len(genes)
    base = r.normal(-1.2, 1.5, m)
    liver = [ix[g] for g in sets["control_liver"]["up"]["mouse"]]
    base[liver] -= 2.0
    s_genes, g_genes = ([ix[g] for g in sets[k]["up"]["mouse"]] for k in ("tirosh_s", "tirosh_g2m"))
    base[s_genes + g_genes] = r.normal(-0.6, 0.5, len(s_genes) + len(g_genes))
    for g in ("Actb", "Gapdh", "mt-Co1"):
        base[ix[g]] = 4.0
    for g in ("S100a8", "S100a9", "Hbb-bs", "Hba-a1"):
        base[ix[g]] = -6.0
    for g in {x for v in marks.values() for x in v}:
        base[ix[g]] = -4.5
    quiet = [ix[g] for g in ("S100a8", "S100a9", "Hbb-bs", "Hba-a1")]
    free = np.array([i for i in range(m) if i not in set(s_genes + g_genes + liver + quiet) and genes[i] not in
                     {x for v in marks.values() for x in v}])
    types = list(TYPES)
    lt = np.tile(base, (len(types), 1))
    for k, t in enumerate(types):
        pick = r.choice(free, 160, replace=False)
        lt[k, pick] += r.normal(0, 1.3, 160)
        for g in marks[t]:
            lt[k, ix[g]] = r.uniform(0.6, 2.2)
    lt[types.index("Visceral endoderm"), liver] += 2.6  # visceral endoderm shares many genes with liver
    lt[types.index("Definitive endoderm"), ix[KO_GENE]] = 0.2
    lt[types.index("Nascent mesoderm"), ix[KO_GENE]] = 0.6
    lfc = np.zeros((len(types), m))
    truth: dict = {"changed": {}, "gene": KO_GENE}
    if effect:
        lfc[:, ix[KO_GENE]] = np.log(0.04)
        wnt = sets["p_wnt"]
        loud = free[base[free] > -1.6]
        for t, n in CHANGED.items():
            k = types.index(t)
            pick = r.choice(loud, n, replace=False)
            sign = np.where(np.arange(n) % 2 == 0, 1, -1)
            lfc[k, pick] = sign * r.uniform(0.9, 2.0, n) * np.log(2)
            truth["changed"][t] = {genes[i]: float(lfc[k, i] / np.log(2)) for i in pick}
        k = types.index(WNT_DOWN)
        for side, sg in (("up", -1), ("down", 1)):
            for g in wnt[side]["mouse"]:
                if lfc[k, ix[g]] == 0 and genes[ix[g]] not in marks[WNT_DOWN]:
                    lfc[k, ix[g]] = sg * 0.7
                    truth["changed"][WNT_DOWN][g] = sg * 0.7 / np.log(2)
    smp = [(f"{c}{i + 1}", c, f"L{i + 1}") for c in ("WT", "KO") for i in range(reps)]
    size = (r.uniform(0.8, 1.2, len(smp)) * n_cells / len(smp)).astype(int)
    rows, blocks, um = [], [], []
    for (name, cond, lit), n in zip(smp, size, strict=True):
        ko = cond == "KO" and effect
        share = np.array([TYPES[t][1 if ko else 0] for t in types]) * r.gamma(60, 1 / 60, len(types))
        kt = np.sort(r.choice(len(types), n, p=share / share.sum()))
        wobble = r.normal(0, 0.12, m) + r.normal(0, 0.08, (len(types), m))  # differences between embryos
        prog = np.array([[TYPES[t][3][0], TYPES[t][3][1]] for t in types])
        if ko:
            prog[types.index(G1_ARREST)] *= 0.5
        u = r.random(n)
        phase = np.where(u < prog[kt, 0], 1, np.where(u < prog[kt].sum(axis=1), 2, 0))
        depth = np.exp(r.normal(np.log(6000), 0.35, n))
        for k in range(len(types)):
            for ph in range(3):
                at = np.flatnonzero((kt == k) & (phase == ph))
                if not len(at):
                    continue
                e = lt[k] + wobble[k] + (lfc[k] if cond == "KO" else 0)
                e = e.copy()
                e[s_genes] += 1.3 if ph == 1 else -0.5
                e[g_genes] += 1.6 if ph == 2 else -0.6
                mu = np.exp(e)
                mu = mu / mu.sum() * depth[at][:, None]
                x = r.poisson(mu * r.gamma(4.0, 0.25, mu.shape))
                blocks.append(sp.csr_matrix(x.astype(np.float32)))
                rows.append(pd.DataFrame({"sample": name, "condition": cond, "litter": lit, "cell_type": types[k],
                                          "true_phase": ["G1", "S", "G2M"][ph]}, index=range(len(at))))
                c = np.array(CENTRE[types[k]])
                z = r.normal(0, 1, (len(at), 2)) * (1.05 if k in (0, 4, 5) else 0.8 if k < 4 else 0.35)
                ang = {"Epiblast": 0.35, "Primitive streak": 0.6, "Nascent mesoderm": 0.7}.get(types[k], 0.0)
                rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                um.append(c + (z * [1.5, 0.75]) @ rot.T + np.array([0.0, 0.5, -0.5])[ph] * np.array([0.3, 0.8]))
    X = sp.vstack(blocks).tocsr()
    obs = pd.concat(rows, ignore_index=True)
    mix = r.permutation(len(obs))  # as in a real file: cells in no particular order
    X, obs, xy = X[mix], obs.iloc[mix].reset_index(drop=True), np.vstack(um)[mix].astype(np.float32)
    return X, obs, genes, xy, truth


def write(path: Path, X, obs: pd.DataFrame, genes: list[str], xy: np.ndarray, counts: bool = True) -> Path:
    """Save as .h5ad the way processed files usually look."""
    import anndata as ad

    lib = np.asarray(X.sum(axis=1)).ravel()
    L = sp.diags_array(1e4 / np.maximum(lib, 1)).dot(X).tocsr().astype(np.float32)
    L.data = np.log1p(L.data)
    o = obs.drop(columns=[c for c in ("true_phase",) if c in obs]).copy()
    o["n_counts"], o["n_genes"], o["stage"] = lib, np.diff(X.indptr), "E7.0"
    for c in ("sample", "condition", "litter", "cell_type", "stage"):
        o[c] = pd.Categorical(o[c], categories=[t for t in TYPES if t in set(o[c])] if c == "cell_type" else None)
    seq = np.random.default_rng(0).choice(list("ACGT"), (len(o), 16))
    o.index = ["".join(s) + "-1" for s in seq]
    a = ad.AnnData(L, obs=o, var=pd.DataFrame({"highly_variable": True}, index=genes))
    if counts:
        a.layers["counts"] = X
    a.obsm["X_umap"] = xy
    a.uns["note"] = "Made-up data for IBlabSeq (not an experiment)."
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.h5ad")
    a.write_h5ad(tmp, compression="lzf")
    tmp.replace(path)
    return path


def example_file(progress=None) -> Path:
    """The example .h5ad in the app's folder (made the first time, a few seconds)."""
    from labseq.paths import user_dir

    p = user_dir() / "example_singlecell" / "made_up_embryo_v1.h5ad"
    if not p.exists():
        if progress is not None:
            progress(0.1, "making the example data")
        X, obs, genes, xy, _ = simulate()
        if progress is not None:
            progress(0.7, "writing the file")
        write(p, X, obs, genes, xy)
    return p
