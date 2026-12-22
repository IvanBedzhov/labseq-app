"""Draw every plot of the app on the bundled example data and save each one as plotly JSON (step 1 of the plot
check; ``render.cjs`` draws them in a browser, measures them and writes the gallery).

    LABSEQ_HOME=$(mktemp -d) python tools/plotcheck/collect.py OUT_DIR

Every page of every assay is run in Streamlit's AppTest with the example data loaded; pages that only draw after a
button (GO, GSEA, TF activity, scores, Compare, Integrate, motifs, GREAT, WGCNA) are run with a small made-up gene
set library and TF network, so the check needs no internet. ``ui.figure`` is wrapped to save each figure it shows.
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "plotcheck-out").resolve()
FIGS = OUT / "json"
FIGS.mkdir(parents=True, exist_ok=True)
EXPORTS = OUT / "gallery" / "export"
EXPORTS.mkdir(parents=True, exist_ok=True)
for f in [*FIGS.glob("*.json"), *EXPORTS.glob("*.png")]:
    f.unlink()
os.environ.setdefault("LABSEQ_STRICT", "")  # pages explain problems instead of raising: those are reported too
HOME = Path(os.environ.get("LABSEQ_HOME") or OUT / "home")
os.environ["LABSEQ_HOME"] = str(HOME)
ONLY = os.environ.get("PLOTCHECK_ONLY", "")  # regex of steps ("rna/", "run/gsea"): a quick look while fixing
NET = OUT / "net.pkl"
LOG = OUT / "pages.jsonl"

from streamlit.testing.v1 import AppTest  # noqa: E402

from labseq.app import modules, workspace  # noqa: E402
from labseq.modules import integrate as INT  # noqa: E402
from labseq.modules import sc_import as SCI  # noqa: E402
from labseq.modules import transposons as TP  # noqa: E402

HEAD = '''
import json, re, sys, pandas as pd
sys.path.insert(0, {tools!r})
import streamlit as st
from labseq import ui
from labseq.app import workspace
from labseq.modules.{mod} import MODULE
from labseq.analysis import activity as A
A.collectri = lambda *a, **k: pd.read_pickle({net!r})
if not hasattr(ui, "_plotcheck_orig"):
    ui._plotcheck_orig = ui.figure
def export(static, name):
    """Draw and check the exported version of the plot."""
    if static is None:
        return dict()
    import static_check
    import matplotlib.pyplot as plt
    try:
        f = static()
        found = static_check.check(f)
        f.savefig({exports!r} + "/" + name + ".png", dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(f)
    except Exception as e:
        return dict(export_err=["could not be drawn: " + repr(e)[:200]])
    return dict(export=name + ".png", export_err=found)
def rec(ws, key, fig, static=None, section="", title="", caption="", select=False, kind=None):
    ev = ui._plotcheck_orig(ws, key, fig, static, section, title, caption, select, kind)  # tidies the axes first
    name = re.sub(r"[^A-Za-z0-9_]+", "_", "{assay}__{mod}__" + key)[:150]
    path = {figs!r} + "/" + name + ".json"
    if hasattr(fig, "to_json"):
        d = json.loads(fig.to_json())
        d["_check"] = dict(page="{mod}", assay="{assay}", key=key, title=title or key, kind=kind or ui.figure_kind(fig),
                           static=static is not None, select=select,
                           code=st.session_state.get(ui._CODE_KEY) is not None, **export(static, name))
        open(path, "w").write(json.dumps(d))
    return ev
ui.figure = rec
ws = workspace(); ws.assay = "{assay}"
from labseq import style as figure_style
figure_style.use(ws.style)
if ws.samples is not None:
    ws.style.assign_levels(ws.factor_levels())  # as the app does: one colour per group in every plot
ui.safe_render(MODULE, ws)
'''
LIB = "Enrichr library (GO, KEGG, Reactome, Hallmark, WikiPathways…)"
SKIP = {"figure_studio", "report", "history", "overview", "report_export"}


def setup():
    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.te.clear()
    INT.load_example(ws)
    TP.load_example(ws)
    SCI.load_example(ws)
    res = next(iter(ws.store("de").values()))
    t = res.table.dropna(subset=["padj"])
    sym = t["gene_name"].astype(str).str.upper()
    up = list(sym[(t.padj < .05) & (t.log2FoldChange > 1)])
    dn = list(sym[(t.padj < .05) & (t.log2FoldChange < -1)])
    rng = np.random.default_rng(0)
    allg = list(sym)
    sets = {f"GO_TERM_{i}": list(rng.choice(allg, 60, replace=False)) for i in range(150)}
    for i in range(10):
        sets[f"LIVER_UP_{i}"] = list(rng.choice(up, 40)) + list(rng.choice(allg, 20))
        sets[f"BRAIN_UP_{i}"] = list(rng.choice(dn, 40)) + list(rng.choice(allg, 20))
    c = HOME / "cache" / "genesets"
    c.mkdir(parents=True, exist_ok=True)
    (c / "_names_Human.json").write_text(json.dumps(["TEST_LIBRARY"]))
    (c / "Human_TEST_LIBRARY.json").write_text(json.dumps(sets))
    net = pd.DataFrame([(f"TF{i}", g, 1.0) for i in range(6) for g in rng.choice(allg, 40, replace=False)],
                       columns=["source", "target", "weight"])
    net.to_pickle(NET)
    return ws, res


def page(ws, mod: str, assay: str) -> AppTest:
    ws.assay = assay
    if assay != "rna":
        ds = [d for d in ws.chrom if getattr(ws.chrom[d], "assay", "") == assay]
        if ds:
            ws.active[assay] = ds[0]
    return AppTest.from_string(HEAD.format(mod=mod, assay=assay, figs=str(FIGS), net=str(NET), exports=str(EXPORTS),
                                            tools=str(Path(__file__).resolve().parent)), default_timeout=900)


def log(name: str, at=None, err: str = "") -> None:
    exc = at.exception[0].value[:300] if at is not None and at.exception else ""
    with LOG.open("a") as f:
        f.write(json.dumps({"step": name, "exception": exc, "error": err}) + "\n")
    print(name, "ERR" if err or exc else "ok", (err or exc)[:200], flush=True)


def step(name, fn):
    if ONLY and not re.search(ONLY, name):
        return
    try:
        log(name, fn())
    except Exception as e:  # noqa: BLE001 - reported, the other pages still run
        log(name, err=repr(e)[:300] + "\n" + traceback.format_exc()[-600:])


def main() -> None:
    LOG.write_text("")
    ws, res = setup()
    mods = modules()
    for assay in ("rna", "chip", "atac", "meth", "scrna"):
        if assay != "rna" and not ws.datasets(assay):
            continue
        for m in mods:
            if assay == "scrna" and m.id in ("transposons", "integrate"):  # bulk pages
                continue
            if not (assay in m.assays or m.id in ("gene_lists",)) or m.id in SKIP:
                continue
            mod = m.__module__.split(".")[-1]
            step(f"{assay}/{m.id}", lambda mod=mod, assay=assay: page(ws, mod, assay).run())

    def ora():
        at = page(ws, "enrich_ora", "rna").run()
        at.button(key="ora_run").click().run()
        return at.run()

    def gsea():
        at = page(ws, "enrich_gsea", "rna").run()
        at.select_slider(key="gsea_perm").set_value(100).run()
        at.button(key="gsea_run").click().run()
        for v in ["Bar plot (NES)", "Dot plot", "Enrichment plot", "Ridge plot", "Enrichment map (network)",
                  "Leading-edge heatmap", "Leading-edge overlap", "Genes in terms (heatmap)"]:
            k = next(s.key for s in at.selectbox if s.key and s.key.startswith("gsea_plot_"))
            at.selectbox(key=k).set_value(v).run()
        return at

    def act():
        at = page(ws, "activity", "rna").run()
        at.selectbox(key="act_org").set_value("Other (match symbols only)").run()
        at.button(key="act_run").click().run()
        for view in ["Dots", "Volcano", "Per sample (heatmap)", "Per group", "Target network", "Bar"]:
            seg = next((w for w in at.selectbox if (w.key or "").startswith("act_view_")), None)
            if seg is None:
                break
            seg.set_value(view).run()
        return at

    def scores():
        at = page(ws, "signature_scores", "rna").run()
        at.radio(key="sc_src").set_value(LIB).run()
        at.multiselect(key="sc_terms_test_library").set_value(["LIVER_UP_0", "BRAIN_UP_0", "GO_TERM_1"]).run()
        at.button(key="sc_run").click().run()
        return at

    def compare():
        from labseq.analysis.deseq import DESettings, run_de

        r2 = run_de(ws.counts.counts, ws.samples, DESettings(res.settings.factor, res.settings.reference,
                                                             res.settings.target, engine="limma"),
                    ws.counts.gene_names)
        r2.label = f"{res.label or res.settings.name} [limma]"
        ws.put("de", r2.label, r2)
        return page(ws, "compare_de", "rna").run()

    def integ():
        at = page(ws, "integrate", "rna").run()
        b = next((b for b in at.button if b.label == "Combine"), None)
        if b:
            b.click().run()
        return at

    def integ_net():
        """The TF network: needs a motif search on a chromatin dataset first."""
        motifs("atac")
        return integ()

    def motifs(a):
        at = page(ws, "chrom_motifs", a).run()
        at.selectbox(key=f"chrom_{a}_mo_set").set_value("All consensus peaks").run()
        at.number_input(key=f"chrom_{a}_mo_max").set_value(150).run()
        next(b for b in at.button if b.label == "Find motifs").click().run()
        return at

    def great(a):
        at = page(ws, "chrom_great", a).run()
        r = next((r for r in at.radio if (r.key or "").endswith("_gs_src")), None)
        if r:
            r.set_value(LIB).run()
        next(b for b in at.button if b.label == "Run").click().run()
        return at

    def coexpression():
        """The example has 4 samples, too few for modules: 18 simulated ones with 5 modules. Replaces the RNA data, so
        it runs last."""
        import dataclasses

        r = np.random.default_rng(0)
        cond, hours = np.repeat(["control", "drug", "drug + washout"], 6), np.tile([0, 0, 6, 6, 24, 24], 3)
        base = ws.counts.counts.mean(axis=1)
        base = base[base > 50].head(1100)
        prog = r.normal(size=(6, 18))
        prog[0] += 2 * (cond == "drug")
        prog[1] -= 2 * (hours == 24)
        prog[5] = 0  # the last genes follow no programme
        mod = np.repeat(np.arange(6), [200, 170, 140, 110, 80, 400])[: len(base)]
        mu = np.outer(base, r.uniform(0.7, 1.4, 18)) * 2 ** (prog[mod] * r.uniform(0.6, 1.2, len(base))[:, None])
        c = pd.DataFrame(r.negative_binomial(15, 15 / (15 + mu)), index=base.index, columns=[f"s{i + 1}" for i in range(18)])
        smp = pd.DataFrame({"condition": cond, "hours": hours.astype(str)}, index=pd.Index(c.columns, name="sample"))
        ws.set_data(dataclasses.replace(ws.counts, counts=c, gene_names=ws.counts.gene_names.loc[c.index]), smp)
        at = page(ws, "coexpression", "rna").run()
        at.button(key="cx_run").click().run()
        at.button(key="cx_go_run").click().run()
        return at.run()

    def untested():
        """Differential peaks with one sample in a group: fold changes without a test."""
        import dataclasses

        ws.active["atac"] = next(d for d in ws.chrom if ws.chrom[d].assay == "atac")
        d = ws.active["atac"]
        cd = ws.chrom[d]
        ws.chrom[d] = dataclasses.replace(cd, counts=cd.counts.iloc[:, :3], samples=cd.samples.iloc[:3])
        try:
            at = page(ws, "chrom_diff", "atac").run()
            next(b for b in at.button if b.label.startswith("Run")).click().run()
        finally:
            ws.chrom[d] = cd
        return at

    def relative():
        """Methylation changes minus the genome-wide change."""
        at = page(ws, "meth_diff", "meth").run()
        at.radio(key=next(r.key for r in at.radio if (r.key or "").endswith("_vrel"))).set_value("relative").run()
        at = page(ws, "transposons", "meth").run()
        return at.radio(key="te_me_rel").set_value("relative").run()

    def sc_de():
        """WT vs KO per cell type, one plot kind after the other; then the page that collects the findings."""
        at = page(ws, "sc_de", "scrna").run()
        at.selectbox(key="scd_shrink").set_value("apeglm").run()
        at.button(key="scd_run").click().run()
        at.segmented_control(key="scd_plot").set_value("MA plot").run()
        return page(ws, "sc_results", "scrna").run() if not at.exception else at

    def sc_scores():
        """All ready-made scores, pasted genes and the bulk result."""
        at = page(ws, "sc_scores", "scrna").run()
        at.toggle(key="scs_all").set_value(True).run()
        at.toggle(key="scs_all_ns").set_value(True).run()
        return at

    def sc_panels():
        """One map per condition and per replicate, and a filter that hides most cells."""
        for mod, k in (("sc_umap", "scu_main"), ("sc_genes", "scg_map"), ("sc_scores", "scs_cc_map")):
            for v in ("sample", "condition"):
                at = page(ws, mod, "scrna").run()
                at.segmented_control(key=f"{k}_split").set_value(v).run()
                if at.exception:
                    return at
        return at

    for n, f in [("run/sc_de", sc_de), ("run/sc_scores", sc_scores), ("run/sc_panels", sc_panels), ("run/untested", untested), ("run/relative", relative), ("run/ora", ora), ("run/gsea", gsea), ("run/activity", act), ("run/scores", scores),
                 ("run/compare", compare), ("run/integrate", integ), ("run/motifs", lambda: motifs("atac")),
                 ("run/int_network", integ_net),
                 ("run/great", lambda: great("atac")), ("run/coexpression", coexpression)]:
        step(n, f)
    print(len(list(FIGS.glob("*.json"))), "figures in", FIGS)
    bad = [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()]
    bad = [b for b in bad if b["exception"] or b["error"]]
    for b in bad:
        print("PAGE ERROR", b["step"], (b["exception"] or b["error"])[:300])
    if bad:  # a page that crashes on the example data blocks the release too
        sys.exit(1)


if __name__ == "__main__":
    main()
