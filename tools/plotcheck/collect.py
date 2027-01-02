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

from labseq import scui as SU  # noqa: E402
from labseq import ui  # noqa: E402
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
def rec(ws, key, fig, static=None, section="", title="", caption="", select=False, kind=None, **kw):
    ev = ui._plotcheck_orig(ws, key, fig, static, section, title, caption, select, kind, **kw)  # tidies the axes first
    name = re.sub(r"[^A-Za-z0-9_]+", "_", "{assay}__{mod}__" + getattr(ui, "_plotcheck_tag", "") + key)[:150]
    path = {figs!r} + "/" + name + ".json"
    if hasattr(fig, "to_json"):
        d = json.loads(fig.to_json())
        d["_check"] = dict(page="{mod}", assay="{assay}", key=key, title=title or key, kind=kind or ui.figure_kind(fig),
                           static=static is not None, select=select,
                           width=640 if "{mod}".startswith("sc_") and "map" in key else 1100,  # maps stand beside their settings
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

    def tagged(tag, fn):
        """The same plots again with other settings, saved under their own names."""
        ui._plotcheck_tag = f"{tag}_"
        try:
            return fn()
        finally:
            ui._plotcheck_tag = ""

    def sc_de():
        """The two conditions per cell type, then cell types against each other within each animal; then the page with the findings."""
        at = page(ws, "sc_de", "scrna").run()
        at.selectbox(key="scd_shrink").set_value("apeglm").run()
        at.button(key="scd_run").click().run()
        for view in ("MA plot", "Heatmap", "Diagnostics", "Genes"):
            at.segmented_control(key="scd_view").set_value(view).run()
        at.toggle(key="scd_g_every").set_value(True).run()

        def pairs():
            at = page(ws, "sc_de", "scrna").run()
            at.selectbox(key="scd_by").set_value("celltype").run()
            return at.button(key="scd_run").click().run()

        if not at.exception:
            at = tagged("celltypes", pairs)
        return page(ws, "sc_results", "scrna").run() if not at.exception else at

    def sc_pathways():
        """GO and GSEA of one cell type, from the comparison made above."""
        at = page(ws, "sc_pathways", "scrna").run()
        at.button(key=next(b.key for b in at.button if str(b.key).endswith("_ora_run"))).click().run()
        if at.exception:
            return at
        at = page(ws, "sc_pathways", "scrna").run()
        at.segmented_control(key="scp_view").set_value("GSEA").run()
        at.select_slider(key=next(b.key for b in at.select_slider if str(b.key).endswith("_gsea_perm"))).set_value(100).run()
        return at.button(key=next(b.key for b in at.button if str(b.key).endswith("_gsea_run"))).click().run()

    def sc_scores():
        """All ready-made scores, pasted genes and the bulk result."""
        at = page(ws, "sc_scores", "scrna").run()
        at.toggle(key="scs_all").set_value(True).run()
        at.toggle(key="scs_all_ns").set_value(True).run()
        return at

    def sc_metabolism():
        """The metabolic pathways per condition, per sample and together."""
        at = page(ws, "sc_scores", "scrna").run()
        for v in at.radio(key="scs_meta_by").options[1:]:
            tagged(v, lambda v=v: at.radio(key="scs_meta_by").set_value(v).run())
            if at.exception:
                return at
        tagged("raw", lambda: at.radio(key="scs_meta_col").set_value("The score itself").run())
        return tagged("ns", lambda: at.toggle(key="scs_meta_ns").set_value(True).run())

    def sc_panels():
        """Every map with one panel per condition and per replicate, with one colour scale and with a scale for each panel (a gene and a
        score on the map had overlapping colour bars with that choice)."""
        def draw(mod, v, own):
            at = page(ws, mod, "scrna").run()
            if mod == "sc_umap" and own:
                at.selectbox(key="scu_main_by").set_value(SU.number_columns(ws.chrom[ws.active["scrna"]])[0]).run()
            for k in [b.key for b in at.selectbox if str(b.key).endswith("_split") and {"condition", "sample"} <= set(b.options) | set(
                    {"One per condition": "condition", "One per replicate": "sample"}.get(o, "") for o in b.options)]:
                at.selectbox(key=k).set_value(v).run()
            if own:
                keys = [t.key for t in at.toggle if str(t.key).endswith("_same")]
                if not keys:
                    raise RuntimeError(f"{mod}: no switch for a colour scale per panel")
                for k in keys:
                    at.toggle(key=k).set_value(False).run()
            return at

        for mod in ("sc_umap", "sc_genes", "sc_scores"):
            for v in ("sample", "condition"):
                for own in (False, True):
                    at = tagged(f"{v}_{'own' if own else 'same'}", lambda mod=mod, v=v, own=own: draw(mod, v, own))
                    if at.exception:
                        return at
        return at

    def sc_ko():
        """A knockout, for the plots the real example cannot show: the simulated embryos of the tests."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        import sc_madeup as M

        from labseq.core import singlecell as C

        X, obs, genes, xy, _ = M.simulate()
        sd = C.load(C.scan(M.write(OUT / "ko.h5ad", X, obs, genes, xy)))
        sd.label, sd.ko_gene = "Embryos", M.KO_GENE
        chrom, results = dict(ws.chrom), {k: v for k, v in ws.results.items() if k.endswith("@scrna")}
        ws.set_chrom("scrna", sd)
        try:
            at = page(ws, "sc_de", "scrna").run()
            at = tagged("ko", lambda: at.button(key="scd_run").click().run())
            return page(ws, "sc_results", "scrna").run() if not at.exception else at
        finally:
            ws.chrom.clear()
            ws.chrom.update(chrom)
            ws.results.update(results)

    def borrowed(sd, fn):
        """Run ``fn`` with another single-cell dataset open, then put the example back."""
        chrom, results = dict(ws.chrom), {k: v for k, v in ws.results.items() if k.endswith("@scrna")}
        for k in results:
            ws.results.pop(k)
        ws.set_chrom("scrna", sd)
        try:
            return fn()
        finally:
            ws.chrom.clear()
            ws.chrom.update(chrom)
            for k in [k for k in ws.results if k.endswith("@scrna")]:
                ws.results.pop(k)
            ws.results.update(results)

    def sc_one():
        """A file with two samples and no condition (one sample per group): every page, and the comparison without a test."""
        import anndata as ad

        from labseq.analysis import sc_ovary as O
        from labseq.core import singlecell as C

        a = ad.read_h5ad(O.example_file())
        a = a[a.obs["donor_id"].isin(["mouse_1", "mouse_5"])].copy()
        a.obs = pd.DataFrame({"cell_type": a.obs["cell_type"].astype(str), "orig.ident": a.obs["donor_id"].astype(str).map({"mouse_1": "E45", "mouse_5": "Imp"})}, index=a.obs_names)
        a.write_h5ad(OUT / "one.h5ad")
        sd = C.load(C.scan(OUT / "one.h5ad"))
        sd.label = "Two samples"

        def walk():
            for m in mods:
                if "scrna" in m.assays and m.id not in SKIP and m.id != "sc_import" and m.category != "Shared":
                    mod = m.__module__.split(".")[-1]
                    if mod.startswith("sc_"):
                        log(f"run/sc_one/{m.id}", page(ws, mod, "scrna").run())
            at = page(ws, "sc_de", "scrna").run()
            at.button(key="scd_run").click().run()
            for view in ("Percent of cells", "Ranked genes", "Genes"):
                at.segmented_control(key="scd_view_one").set_value(view).run()
            at.toggle(key="scd_g_every").set_value(True).run()
            if at.exception:
                return at
            at = page(ws, "sc_scores", "scrna").run()
            at.toggle(key="scs_all").set_value(True).run()
            log("run/sc_one/scores", at)
            log("run/sc_one/signals", signal_views())
            log("run/sc_one/results", page(ws, "sc_results", "scrna").run())
            return page(ws, "sc_pathways", "scrna").run()
        return borrowed(sd, lambda: tagged("one", walk))

    def signal_views():
        """Every view of the signalling page, with each group on its own (the default)."""
        at = page(ws, "sc_signalling", "scrna").run()
        at.number_input(key="scsg_perm").set_value(100).run()
        at.button(key="scsg_go").click().run()

        def show(view):
            return at.segmented_control(key="scsg_view").set_value(view).run()
        for v in ("Sender × receiver", "Pathways", "Pairs", "Flow", "Table"):
            tagged(v, lambda v=v: show(v))
            if at.exception:
                return at
        tagged("network", lambda: show("Network"))
        first = at.selectbox(key="scsg_focus").options[1]
        tagged("focus", lambda: (at.selectbox(key="scsg_focus").set_value(first).run(), at.radio(key="scsg_dir").set_value("Only receives").run()))
        at.selectbox(key="scsg_focus").set_value("").run()
        tagged("notch", lambda: (at.multiselect(key="scsg_npath").set_value(["Notch"]).run(), at.radio(key="scsg_nval").set_value("strength").run(),
                                 at.radio(key="scsg_dot").set_value("Signals sent and received").run(), at.toggle(key="scsg_loops").set_value(False).run()))
        show("Find a gene")
        next(b for b in at.text_input if str(b.key).startswith("scsg_gene")).set_value("Gdf9, Vegfa, Fgf4, Actb").run()
        tagged("gene", lambda: at.run())
        show("Compare")
        for v in at.segmented_control(key="scsg_dmode").options:
            tagged(f"compare_{v}", lambda v=v: at.segmented_control(key="scsg_dmode").set_value(v).run())
            if at.exception:
                return at
        if "Test on replicates" in at.segmented_control(key="scsg_dmode").options:
            tagged("test", lambda: at.button(key="scsg_cgo").click().run())
        return at

    def sc_wgcna():
        """Every view of the co-expression page for one cell type, with both checks."""
        at = page(ws, "sc_wgcna", "scrna").run()
        at.selectbox(key="scwg_type_celltype").set_value("granulosa cell").run()
        at.number_input(key="scwg_n").set_value(1500).run()
        at.button(key="scwg_go").click().run()
        for v in ("Hub genes", "Where", "Between groups"):
            tagged(v, lambda v=v: at.segmented_control(key="scwg_view").set_value(v).run())
            if at.exception:
                return at
        at.segmented_control(key="scwg_view").set_value("Can I trust them?").run()
        at.button(key="scwg_chk").click().run()
        return tagged("trust", lambda: at.button(key="scwg_ogo").click().run())

    def sc_path():
        """The pseudotime page with a path made by hand (Scanpy is not installed here): connected types, and separate islands."""
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree

        from labseq import scprep_ui as PU
        from labseq.analysis import sc_prepare as P

        sd = ws.chrom[ws.active.get("scrna") or next(d for d in ws.chrom if getattr(ws.chrom[d], "assay", "") == "scrna")]
        lab, R = sd.column("celltype").to_numpy(), np.asarray(sd.embeddings["X_pca"])
        at = None
        for name, gr in (("Path", ["stromal cell", "theca cell", "granulosa cell"]), ("Islands", ["stromal cell", "T cell", "phagocyte"])):
            ix = np.flatnonzero(np.isin(lab, gr))
            _, nn = cKDTree(R[ix, :20]).query(R[ix, :20], 15, workers=-1)
            g = csr_matrix((np.ones(14 * len(ix)), nn[:, 1:].ravel(), np.arange(0, 14 * len(ix) + 1, 14)), shape=(len(ix), len(ix)))
            d = np.linalg.norm(R[ix, :5] - np.median(R[ix[lab[ix] == gr[0]], :5], axis=0), axis=1)
            v = np.full(sd.n_cells, np.nan)
            v[ix] = d / d.max()
            col = P.free_name(sd, f"{name} pseudotime")
            sd.obs[col] = v
            PU.kept(sd).setdefault("pseudotime", {})[col] = P.Pseudotime(v, col, gr[0], gr, "", P.group_links(g, lab[ix], gr), "celltype", name)
            at = tagged(name, lambda: page(ws, "sc_pseudotime", "scrna").run())
            if at.exception:
                return at
            next(x for x in at.text_input if str(x.key).startswith("scpt_genes")).set_value("Inha, Cyp17a1, Dcn").run()
            tagged(f"{name}_genes", lambda: at.run())
            tagged(f"{name}_genes_one", lambda: at.toggle(key="scpt_gsplit").set_value(False).run())
            if at.exception:
                return at
        return at

    def sc_heat():
        """Split violins, and the heatmaps of cells, means and percent."""
        at = page(ws, "sc_genes", "scrna").run()
        at.toggle(key=next(t.key for t in at.toggle if t.label == "Split violins")).set_value(True).run()
        genes = "Cyp11a1, Zp3, Cd3e, Cd79a, Col1a1, Flt1, Amh, Foxl2, Cd68, Krt18"
        for k in ("scg_many", "scg_heat"):
            next(b for b in at.text_area if str(b.key).startswith(k)).set_value(genes).run()
        for v in ("mean", "pct", "cells"):
            tagged(v, lambda v=v: at.selectbox(key="scg_hm_show").set_value(v).run())
            if at.exception:
                return at
        at = page(ws, "sc_celltypes", "scrna").run()
        k = next(b.key for b in at.segmented_control if str(b.key).endswith("_kind"))
        return tagged("heat", lambda: at.segmented_control(key=k).set_value("Heatmap").run())

    for n, f in [("run/sc_de", sc_de), ("run/sc_pathways", sc_pathways), ("run/sc_scores", sc_scores), ("run/sc_metabolism", sc_metabolism), ("run/sc_panels", sc_panels), ("run/sc_heat", sc_heat), ("run/sc_ko", sc_ko), ("run/sc_one", sc_one), ("run/sc_signals", signal_views), ("run/sc_path", sc_path), ("run/sc_wgcna", sc_wgcna), ("run/untested", untested), ("run/relative", relative), ("run/ora", ora), ("run/gsea", gsea), ("run/activity", act), ("run/scores", scores),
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
