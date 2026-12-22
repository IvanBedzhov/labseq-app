"""The same value everywhere (table, plot, exported plot, Excel, ZIP, HTML report, exported code), and the results of
the example data against the stored ones of the last version."""

import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labseq import codegen, report
from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
from labseq.analysis import methylation as MA
from labseq.analysis.deseq import DESettings, run_de
from labseq.core import methylation as ME

FROZEN = Path(__file__).parent / "data" / "example_results.json"


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    from labseq.app import workspace
    from labseq.modules import integrate as INT
    from labseq.modules import transposons as TP

    os.environ["LABSEQ_HOME"] = str(tmp_path_factory.mktemp("home"))
    w = workspace()
    w.chrom.clear()
    w.results.clear()
    w.te.clear()
    INT.load_example(w)
    TP.load_example(w)
    yield w
    w.set_data(None, None)
    w.chrom.clear()
    w.results.clear()
    w.te.clear()


def _drawn(fig) -> dict[str, tuple[float, float]]:
    """id -> (x, y) of the dots of a plotly figure."""
    out = {}
    for t in fig.data:
        ids = t.ids if t.ids is not None else t.customdata[:, -1] if np.ndim(t.customdata) == 2 else None
        if ids is not None and t.x is not None and re.search(r"\([\d,]+\)$", t.name or ""):
            out.update({i: (float(x), float(y)) for i, x, y in zip(ids, t.x, t.y, strict=True)})
    return out


def _counts_in_legend(fig) -> dict[str, int]:
    return {m[1].strip(): int(m[2].replace(",", "")) for t in fig.data
            if (m := re.match(r"(.+) \(([\d,]+)\)$", t.name or ""))}


def _export_dots(f) -> np.ndarray:
    from matplotlib.collections import PathCollection

    pts = [np.asarray(c.get_offsets()) for ax in f.axes for c in ax.collections if isinstance(c, PathCollection)]
    return np.vstack([p for p in pts if len(p)])


def _same_dots(table: pd.DataFrame, x: str, fig, static) -> None:
    d = table.dropna(subset=["pvalue", x])
    y = P.neg_log10_p(d["pvalue"])
    pts = _drawn(fig)
    assert set(pts) == set(d.index.astype(str))
    for i in d.index[:: max(len(d) // 200, 1)]:
        assert pts[str(i)] == pytest.approx((d.at[i, x], y[i]), rel=1e-5, abs=1e-6)
    want = np.sort(d[x].to_numpy(float))
    got = np.sort(_export_dots(static)[:, 0].astype(float))
    assert len(got) >= len(want) and np.isin(want.round(4), got.round(4)).mean() > 0.999


def test_expression_everywhere(ws, tmp_path):
    name, r = next(iter(ws.store("de").items()))
    st, t = r.settings, r.table
    sig = r.significant()
    fig = P.volcano(t, st.alpha, st.lfc_threshold)
    _same_dots(t, "log2FoldChange", fig, S.volcano(t, st.alpha, st.lfc_threshold))
    n = _counts_in_legend(fig)
    up, dn = int((sig["log2FoldChange"] > 0).sum()), int((sig["log2FoldChange"] < 0).sum())
    assert (n["Up"], n["Down"]) == (up, dn) == (r.summary()["up"], r.summary()["down"])
    # Excel and ZIP
    x = pd.read_excel(io.BytesIO(report.build_xlsx(ws)), sheet_name=None, index_col=0)
    sheet = next(v for k, v in x.items() if k.startswith("DE "))
    z = zipfile.ZipFile(io.BytesIO(report.build_zip(ws, figure_formats=())))
    csv = pd.read_csv(z.open(next(f for f in z.namelist() if f.startswith("tables/DE_") and f.endswith(".csv"))),
                      index_col=0)
    for other in (sheet, csv):
        for c in ("log2FoldChange", "pvalue", "padj", "baseMean"):
            assert np.allclose(other.loc[t.index, c].astype(float), t[c].astype(float), rtol=1e-6, equal_nan=True)
    # every kind of result has its table in both files
    want = {"ATAC", "H3K27ac", "TE"} if ws.te.get("results") else {"ATAC", "H3K27ac"}
    for w in want:
        assert any(w in k for k in x) and any(w.lower() in f.lower() for f in z.namelist()), w
    # HTML report: the numbers of the text and the first row of the table
    html = report.build_html(ws)
    assert str(up) in html and str(dn) in html
    top = sig.iloc[0]
    assert f"{top['log2FoldChange']:.3g}" in html and str(top["gene_name"]) in html
    # exported Python code, run on its own
    d = tmp_path / "code"
    d.mkdir()
    zipfile.ZipFile(io.BytesIO(codegen.bundle(codegen.deseq(r, ws.counts.counts), False))).extractall(d)
    py = next(d.glob("*.py"))
    p = subprocess.run([sys.executable, py.name], cwd=d, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    outs = [pd.read_csv(f, index_col=0, sep=None, engine="python") for f in d.rglob("*")
            if f.suffix in (".csv", ".tsv") and f.name not in ("counts.tsv", "samples.csv")]
    res = next(o for o in outs if {"log2FoldChange", "padj"} <= set(o.columns))
    both = t.index.intersection(res.index)
    assert len(both) >= len(sig)
    assert np.allclose(res.loc[both, "log2FoldChange"], t.loc[both, "log2FoldChange"], rtol=1e-4, atol=1e-5)


def test_methylation_and_peaks_everywhere(ws):
    dsid = next(k for k, v in ws.chrom.items() if v.assay == "meth")
    md = ws.chrom[dsid]
    r = MA.region_test(md, ME.build_regions(md, "promoters"), "total", "group", "forebrain", "liver")
    fig = MP.dm_volcano(r.table, r.settings.alpha, r.settings.lfc_threshold)
    _same_dots(r.table, "delta", fig, MP.s_dm_volcano(r.table, r.settings.alpha, r.settings.lfc_threshold))
    n = _counts_in_legend(fig)
    assert (n["Hyper"], n["Hypo"]) == (r.summary()["up"], r.summary()["down"])
    ws.results.setdefault(f"cde@{dsid}", {})["promoters"] = r
    names = [k for k, _t, _i in report.tables(ws)]
    assert any("promoters" in k for k in names)
    # the difference in the table is the difference of the two group columns
    assert np.allclose(r.table["meth_test"] - r.table["meth_ref"], r.table["delta"], atol=1e-3)
    for k, cd in ws.chrom.items():
        if cd.assay == "meth":
            continue
        c = next(iter(ws.results[f"cde@{k}"].values()))
        fig = P.volcano(c.table, 0.05, 1)
        _same_dots(c.table, "log2FoldChange", fig, S.volcano(c.table, 0.05, 1))


def _key_numbers(ws) -> dict:
    """The results of the example data in a few numbers: totals and the ten strongest rows of every test."""
    from labseq.analysis import peaks as PK
    from labseq.analysis import qc
    from labseq.analysis import te as TE

    def top(t, col):
        d = t.dropna(subset=["pvalue"]).sort_values(["pvalue"], kind="stable")
        d = d.assign(_i=d.index.astype(str)).sort_values(["pvalue", "_i"]).head(10)
        return {str(i): [float(f"{r[col]:.5g}"), float(f"{np.log10(max(r['pvalue'], 1e-300)):.5g}")]
                for i, r in d.iterrows()}

    def de(r, col="log2FoldChange"):
        s = r.summary()
        return {"tested": int(s["tested"]), "up": int(s["up"]), "down": int(s["down"]), "top": top(r.table, col)}

    out = {}
    c, smp = ws.counts, ws.samples
    out["RNA DESeq2"] = de(next(iter(ws.store("de").values())))
    out["RNA limma"] = de(run_de(c.counts, smp, DESettings("tissue", "forebrain", "liver", engine="limma")))
    out["RNA PCA %"] = [round(float(x), 3) for x in np.asarray(qc.pca(qc.vst(c.counts)).variance_ratio)[:2]]
    for k, cd in ws.chrom.items():
        if cd.assay == "meth":
            for kind in ("promoters", "cgi"):
                out[f"WGBS {kind}"] = de(MA.region_test(cd, ME.build_regions(cd, kind), "total", "group", "forebrain",
                                                        "liver"), "delta")
            out["WGBS DMRs"] = de(MA.dmc_dmr(cd, "total", "group", "forebrain", "liver")[1], "delta")
        else:
            lab = ws.dataset_label(k)
            out[f"{lab} peaks"] = len(cd.consensus)
            out[f"{lab} features"] = {a: int(b) for a, b in
                                      PK.feature_counts(PK.annotate(cd.consensus, cd.genes)).items()}
            out[f"{lab} test"] = de(next(iter(ws.results[f"cde@{k}"].values())))
    te = TE.te_de(TE.collapse(ws.te["counts"], "family"), smp, DESettings("tissue", "forebrain", "liver"),
                  ws.te.get("genes"))
    out["TE families"] = de(te)
    from labseq.modules import integrate as INT

    setup = {**ws.store("integration")["setup"], "cuts": {}, "conds": ("liver", "forebrain")}
    comb = INT.combine(ws, setup)
    for p in comb.picks:
        c = comb.table[f"{p.label} call"]
        out[f"Integrate {p.label}"] = {"up": int((c == "up").sum()), "down": int((c == "down").sum())}
    return out


def _differences(old, new, path="") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        out = [f"{path}: {k} is new" for k in new if k not in old] + [f"{path}: {k} is gone" for k in old if k not in new]
        for k in old:
            if k in new:
                out += _differences(old[k], new[k], f"{path} > {k}" if path else k)
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [x for i, (a, b) in enumerate(zip(old, new, strict=True)) for x in _differences(a, b, f"{path}[{i}]")]
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        # other library builds move the last digits; totals may move by one or two rows at the cut-off
        # log10 p grows with the square of the test statistic, so 2 % there is 4 % here: the type of processor alone
        # moves p = 1e-275 to 1e-282
        rel = 0.04 if " > top > " in path and path.endswith("[1]") else 0.02
        slack = max(2, 0.005 * abs(old)) if isinstance(old, int) and isinstance(new, int) else rel * abs(old) + 1e-3
        return [] if abs(old - new) <= slack else [f"{path}: {old} -> {new}"]
    return [] if old == new else [f"{path}: {old} -> {new}"]


def test_example_results_have_not_moved(ws):
    """A change here is fine when a method was changed on purpose: say so in the changelog and store the new results
    with ``LABSEQ_FREEZE=1 pytest tests/test_same_numbers.py -k moved``."""
    new = json.loads(json.dumps(_key_numbers(ws)))
    if os.environ.get("LABSEQ_FREEZE"):
        FROZEN.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
    diff = _differences(json.loads(FROZEN.read_text()), new)
    assert not diff, "\n".join(diff[:40])
