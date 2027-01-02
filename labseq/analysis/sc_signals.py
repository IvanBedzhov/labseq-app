"""Reading cell-cell signals: pathways of the ligand-receptor pairs, search by gene, runs per sample, and differences between two runs.
The signals themselves are found by :func:`labseq.analysis.sc_prepare.signalling`."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from labseq.analysis import sc_prepare as P
from labseq.core.singlecell import SCData

OTHER = "Other"
# pathway, ligand, receptor ("" = any). The first line that fits a pair counts. Sorted into families by gene symbol, for this app: morphogen
# families only count with their own receptors, and secreted inhibitors are kept apart, because more of them means LESS signalling.
_RULES = [
    ("Wnt inhibitors", r"DKK\d|SFRP\d|WIF1|SOST|SOSTDC1|DRAXIN|NOTUM", ""),
    ("BMP / activin inhibitors", r"GREM\d|FST|FSTL\d|NOG|CHRD|CHRDL\d|BAMBI|WFIKKN\d", ""),
    ("Nodal inhibitors", r"LEFTY\d|CER1", ""),
    ("Wnt", r"WNT\d+[AB]?|RSPO\d|NDP", r"FZD|LRP[56]|ROR\d|RYK|LGR\d|PTK7|MUSK|RNF43|ZNRF3"),
    ("BMP / GDF", r"BMP\d+[AB]?|GDF\d+|AMH|RGM[AB]", r"BMPR|ACVR|ACVRL1|AMHR2|ENG|TGFBR|RGMB|NEO1|TDGF1"),
    ("Nodal / activin", r"NODAL|INHB[A-E]|INHA|TDGF1|GDF1|GDF3|CFC1", r"ACVR|TGFBR|BAMBI|TDGF1|CFC1|ENG|CRIPTO"),
    ("TGF-beta", r"TGFB\d", r"TGFBR|ACVR|ENG|ITG|SDC|LRP1|VASN|CD109|CAV1|EGFR"),
    ("FGF", r"FGF\d+", r"FGFR|KLB|KL|SDC|CD44|NRP1|CNTN1"),
    ("Notch", r"DLL\d|JAG\d|DLK\d|MFNG|CNTN[16]", r"NOTCH\d?"),
    ("Hedgehog", r"SHH|IHH|DHH", ""),
    ("Hippo / FAT", r"FAT\d", ""),
    ("EGF / neuregulin", r"EGF|TGFA|AREG|EREG|EPGN|BTC|HBEGF|NRG\d", ""),
    ("IGF / insulin", r"IGF[12]|INS|IGFL\d|INSL\d|RLN\d|IGFBP\d|IGFBPL1", ""),
    ("VEGF", r"VEGF[A-D]|PGF|PIGF", ""),
    ("PDGF", r"PDGF[A-D]", ""),
    ("Angiopoietin", r"ANGPT\d|ANGPTL\d", ""),
    ("HGF / MST1", r"HGF|MST1", ""),
    ("KIT, CSF and FLT3", r"KITLG|CSF\d|IL34|FLT3LG", ""),
    ("GAS6 / PROS1", r"GAS6|PROS1", ""),
    ("GDNF family", r"GDNF|NRTN|ARTN|PSPN", ""),
    ("Neurotrophins", r"NGF|BDNF|NTF\d", ""),
    ("Midkine / pleiotrophin", r"MDK|PTN", ""),
    ("LIF / IL6 family", r"LIF|IL6|IL11|OSM|CNTF|CTF1|CLCF1|CRLF1|IL27|EBI3|LEP", ""),
    ("Interferon", r"IFN[A-Z]+\d*", ""),
    ("TNF family", r"TNF|TNFSF\d+[A-Z]?|LTA|LTB|FASLG|CD40LG|CD70|EDA", ""),
    ("Interleukins", r"IL\d+[A-Z]*\d*|IL1RN|IL1F\d+|IL36RN|TSLP", ""),
    ("Chemokines", r"CCL\d+[A-Z]?\d*|CXCL\d+|CX3CL1|XCL\d|PF4V?1?|PPBP|CKLF", ""),
    ("Complement", r"C1Q[AB]|C3|C4[AB]|C5|C4BPA|CFH|CFP", ""),
    ("Antigen presentation", r"HLA-.+|B2M|CD1D|H2-.+|MIC[AB]|ULBP\d|RAET1[A-Z]", ""),
    ("Immune checkpoints and co-stimulation", r"CD80|CD86|CD274|PDCD1LG2|ICOSLG|CD28|TIGIT|BTLA|CD200|CD47|SIRP[AGB]\d?|LGALS9|HHLA2|CD48|CD58|CD96|NECTIN\d", ""),
    ("Galectins", r"LGALS\d+(3BP)?", ""),
    ("Ephrins", r"EFN[AB]\d", ""),
    ("Semaphorins", r"SEMA\d[A-G]", ""),
    ("Netrin / Slit", r"NTN\d|NTNG\d|SLIT\d", ""),
    ("Collagens", r"COL\d+A\d+|COLQ", ""),
    ("Laminins", r"LAM[ABC]\d", ""),
    ("Fibronectin and other matrix", r"FN1|VTN|TNC|TNR|TNN|TNXB|THBS\d|COMP|SPP1|IBSP|POSTN|FBN1|FBLN\d|NID1|HSPG2|AGRN|VCAN|BGN|DCN|LUM|NPNT|RELN|VWF|FG[ABG]|EFEMP\d|SPARC|CCN\d|MFAP\d|MFGE8|EDIL3", ""),
    ("Cadherins and junctions", r"CDH\d+|DSC\d|DSG\d|F11R|JAM\d|CADM\d|NCAM1|L1CAM|ALCAM|PECAM1|CNTN\d|NRXN\d|NLGN.*|CEACAM\d+|DSCAM|OCLN|CXADR|NFASC|AFDN", ""),
    ("ICAM / VCAM / selectins", r"ICAM\d|VCAM1|MADCAM1|SEL[ELP]|SELPLG|ITGB2|ITGAV", ""),
    ("ADAMs and proteases", r"ADAM\d+|ADAMTS\d+|MMP\d+|TIMP\d|PLAU|PLAT|PLG|SERPIN[A-Z]\d+|F\d+[AB]?\d?|PRSS\d|A2M|TFPI", ""),
    ("Apolipoproteins", r"APO[A-Z]\d?|LPL|LIPC|PLTP|PSAP|LRPAP1", ""),
    ("Endothelin, angiotensin, adrenomedullin", r"EDN\d|AGT|ADM2?|KNG\d|APLN|APELA|NPP[ABC]|UTS2B?", ""),
    ("Hormones and neuropeptides", r"CGA|FSHB|LHB|TSHB|CGB8|GPH[AB]\d|PRL|GH\d|CSHL?\d?|PTH\d?|PTHLH|CRH|UCN\d?|POMC|ADCYAP1|VIP|SST|TAC\d|PENK|PDYN|NPY|PYY|PPY|CALC[AB]|GAL|GALP|GNRH\d|OXT|AVP|TRH|GCG|GIP|SCT|CCK|GAST|KISS1|NM[BSU]|NTS|NP[BSW]|NPFF|PNOC|GRP|MLN|GHRH|GHRL|HCRT|AGRP|ADIPOQ|EPO|THPO|FNDC5", ""),
    ("S100 and danger signals", r"S100[AB]\d*|HMGB1|SAA\d|ANXA\d|HSPA\d[A]?|HSP90.+|HEBP1|CAMP|MIF|IL33", ""),
]


@functools.lru_cache(maxsize=1)
def _compiled() -> list:
    return [(n, re.compile(a) if a else None, re.compile(b) if b else None) for n, a, b in _RULES]


@functools.lru_cache(maxsize=20000)
def pathway(ligand: str, receptor: str) -> str:
    """The signalling family of a pair, from the symbols of its ligand and receptor (complexes: any subunit)."""
    lg, rc = ligand.upper().split("_"), receptor.upper().split("_")
    for name, a, b in _compiled():
        if (a is None or any(a.fullmatch(x) for x in lg)) and (b is None or any(b.match(x) for x in rc)):
            return name
    return OTHER


def with_pathway(t: pd.DataFrame) -> pd.DataFrame:
    return t.assign(pathway=[pathway(a, b) for a, b in zip(t["ligand"], t["receptor"], strict=True)])


def specific(sig: P.Signals, q: float = 0.05) -> pd.DataFrame:
    """The signals to count: specific to their cell types, or all of them when nothing was shuffled."""
    return sig.table[sig.table["padj"] < q] if sig.settings["perms"] else sig.table


def has_gene(t: pd.DataFrame, genes: list[str], side: str = "both") -> pd.Series:
    """Rows in which one of the genes is the ligand or receptor, also as part of a complex."""
    want = {g.upper() for g in genes}

    def hit(s: pd.Series) -> pd.Series:
        known = {x: bool(want & set(x.upper().split("_"))) for x in s.unique()}
        return s.map(known).astype(bool)
    a, b = hit(t["ligand"]), hit(t["receptor"])
    return a if side == "ligand" else b if side == "receptor" else a | b


def in_resource(organism: str, gene: str) -> tuple[bool, bool]:
    """Is the gene known as a ligand, as a receptor?"""
    t = P.pairs(organism)
    return bool(has_gene(t, [gene], "ligand").any()), bool(has_gene(t, [gene], "receptor").any())


def matrices(t: pd.DataFrame, groups: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sender x receiver: number of pairs and their summed strength."""
    n = pd.crosstab(t["sender"], t["receiver"]).reindex(index=groups, columns=groups).fillna(0).astype(int)
    w = t.pivot_table(index="sender", columns="receiver", values="strength", aggfunc="sum").reindex(index=groups, columns=groups).fillna(0.0)
    return n, w


def by_pathway(t: pd.DataFrame, groups: list[str], value: str = "pairs") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pathway x cell type: what each type sends and what it receives (number of pairs, or summed strength)."""
    out = []
    for side in ("sender", "receiver"):
        if value == "pairs":
            m = pd.crosstab(t["pathway"], t[side])
        else:
            m = t.pivot_table(index="pathway", columns=side, values="strength", aggfunc="sum")
        out.append(m.reindex(columns=groups).fillna(0.0).astype(float))
    return out[0], out[1]


@dataclass
class Runs:
    """Signals found in all chosen cells together, or in each sample / group on its own."""

    sets: dict[str, P.Signals]
    by: str = ""  # the column they were split by; empty: all cells together

    @property
    def groups(self) -> list[str]:
        """The cell types of all runs."""
        return list(dict.fromkeys(g for s in self.sets.values() for g in s.groups))

    def missing(self) -> dict[str, list[str]]:
        """Cell types with too few cells in a run."""
        return {k: m for k, s in self.sets.items() if (m := [g for g in self.groups if g not in s.groups])}


ALL_CELLS = "All cells"


def run(sd: SCData, column: str, by: str = "", levels: list[str] | None = None, mask: np.ndarray | None = None, min_pct: float = 10.0, perms: int = 500,
        which: str = "all", min_cells: int = 10, progress=None) -> Runs:
    """:func:`labseq.analysis.sc_prepare.signalling` for all cells, or once for every level of ``by`` with only the cells of that level: a ligand
    of one stage is then never paired with a receptor of another."""
    if not by:
        return Runs({ALL_CELLS: P.signalling(sd, column, mask, min_pct, perms, which, min_cells, progress=progress)})
    v = sd.column(by).to_numpy()
    sets = {}
    lv = levels or sd.levels(by)
    for i, x in enumerate(lv):
        m = (v == x) & (mask if mask is not None else True)
        lab = pd.Series(sd.column(column).to_numpy()[m])
        if (lab[lab != ""].value_counts() >= min_cells).sum() < 1:
            continue

        def tell(f: float, text: str, i=i, x=x) -> None:
            if progress is not None:
                progress((i + f) / len(lv), f"{x}: {text}")
        sets[x] = P.signalling(sd, column, m, min_pct, perms, which, min_cells, progress=tell)
    if not sets:
        raise ValueError(f"No group of '{by}' has a cell type with at least {min_cells} cells.")
    return Runs(sets, by)


def related_order(sets: dict[str, P.Signals], groups: list[str]) -> list[str]:
    """Cell types in an order that puts types with similar ligands and receptors next to each other."""
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import pdist

    m = [s.means for s in sets.values() if getattr(s, "means", None) is not None]
    if len(groups) < 4 or not m:
        return list(groups)
    genes = m[0].index
    x = pd.concat([d.reindex(genes) for d in m], axis=1)
    x = x.T.groupby(level=0).mean().reindex(groups).fillna(0.0).to_numpy()
    x = x - x.mean(axis=0)
    if not np.all(x.std(axis=1) > 0):
        return list(groups)
    d = pdist(x, "correlation")
    return [groups[i] for i in leaves_list(optimal_leaf_ordering(linkage(d, "average"), d))]


def difference(a: P.Signals, b: P.Signals, ta: pd.DataFrame, tb: pd.DataFrame, value: str = "pairs") -> tuple[pd.DataFrame, list[str]]:
    """Sender x receiver, run ``a`` minus run ``b``, only for the cell types both have. ``ta``, ``tb``: the signals of each to count."""
    both = [g for g in a.groups if g in b.groups]
    i = 0 if value == "pairs" else 1
    return matrices(ta, both)[i] - matrices(tb, both)[i], both


def strengths(sig: P.Signals, t: pd.DataFrame) -> np.ndarray:
    """The strength of the signals ``t`` in a run, also of those below its limit for the % of cells."""
    if getattr(sig, "means", None) is None:
        key = ["sender", "receiver", "ligand", "receptor"]
        return t[key].merge(sig.table[[*key, "strength"]], "left", key)["strength"].fillna(0).to_numpy()
    m = sig.means[~sig.means.index.str.upper().duplicated()]
    pos = {g.upper(): i for i, g in enumerate(m.index)}
    M = m.to_numpy()

    def side(names: pd.Series, groups: pd.Series) -> np.ndarray:
        rows = {n: M[[pos[x.upper()] for x in n.split("_")]].min(axis=0) for n in names.unique()}
        at = {g: i for i, g in enumerate(m.columns)}
        return np.array([rows[n][at[g]] for n, g in zip(names, groups, strict=True)], dtype=float)
    return (side(t["ligand"], t["sender"]) + side(t["receptor"], t["receiver"])) / 2 if len(t) else np.zeros(0)


def pair_difference(ta: pd.DataFrame, tb: pd.DataFrame, a: P.Signals, b: P.Signals) -> pd.DataFrame:
    """Every signal counted in one run or the other, with its strength in both. ``only_in``: the run in which it is counted."""
    both = set(a.groups) & set(b.groups)
    key = ["sender", "receiver", "ligand", "receptor"]
    out = ta[key].merge(tb[key], "outer", key, indicator=True)
    out = out[out["sender"].isin(both) & out["receiver"].isin(both)].reset_index(drop=True)
    out["only_in"] = out.pop("_merge").map({"left_only": "a", "right_only": "b", "both": "both"}).astype(str)
    out["strength_a"], out["strength_b"] = strengths(a, out), strengths(b, out)
    out["difference"] = out["strength_a"] - out["strength_b"]
    return out.reindex(out["difference"].abs().sort_values(ascending=False, kind="stable").index).reset_index(drop=True)
