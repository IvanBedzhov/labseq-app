"""Drive the real Streamlit pages headlessly with the bundled public example dataset."""

import json
import os
from pathlib import Path

import pytest  # noqa: F401
from streamlit.testing.v1 import AppTest

import labseq

APP = str(Path(labseq.__file__).parent / "gui" / "streamlit_app.py")
TIMEOUT = 300


def page(module_name: str) -> AppTest:
    script = f"""
from labseq.app import workspace
from labseq.modules.{module_name} import MODULE
MODULE.render(workspace())
"""
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.fixture
def offline_library():
    """A cached 'Enrichr' library so enrichment runs without internet."""
    home = Path(os.environ["LABSEQ_HOME"])  # per-test folder set in conftest
    from labseq.core.io import example_dataset

    cd, _ = example_dataset()
    symbols = [s for s in cd.gene_names.unique() if not s.startswith("ENSMUSG")][:6000]
    sets = {f"SET_{i}": symbols[i * 40:(i + 1) * 40] for i in range(100)}
    cache = home / "cache" / "genesets"
    cache.mkdir(parents=True)
    (cache / "_names_Human.json").write_text(json.dumps(["TEST_LIBRARY"]))
    (cache / "Human_TEST_LIBRARY.json").write_text(json.dumps(sets))


def test_full_app_starts():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    no_errors(at)
    assert any("Welcome to IBlabSeq" in t.value for t in at.title)  # Overview is the home page


def test_workflow_on_example_data(offline_library):
    from labseq.app import workspace

    ws = workspace()
    ws.set_data(None, None)

    # Import
    at = page("data_import").run()
    no_errors(at)
    next(b for b in at.button if b.label == "Load example data").click().run()
    no_errors(at)
    assert ws.counts is not None and ws.counts.counts.shape == (52636, 24)
    assert "genotype" in ws.factor_columns()

    # QC
    at = page("rnaseq_qc").run()
    no_errors(at)
    keys = {c.key for c in at.get("plotly_chart")}
    assert {"plot_qc_pca", "plot_qc_scree", "plot_qc_corr"} <= keys and len(keys) >= 8
    # leave one sample out, then put it back
    first = ws.counts.counts.columns[0]
    at.multiselect(key="qc_exclude").select(first).run()
    at.button(key="qc_exclude_apply").click().run()
    no_errors(at)
    assert ws.excluded == {first} and first not in ws.active_counts().columns
    at.multiselect(key="qc_exclude").unselect(first).run()
    at.button(key="qc_exclude_apply").click().run()
    assert not ws.excluded

    # DE: KO vs WT, accounting for treatment
    at = page("rnaseq_de").run()
    at.selectbox(key="de_factor").select("genotype").run()
    assert at.selectbox(key="de_ref_genotype").value == "WT"  # control guessed as reference
    at.selectbox(key="de_tgt_genotype").select("KO").run()
    at.multiselect(key="de_covs").select("treatment").run()
    at.button(key="de_run").click().run()
    no_errors(at)
    (name, res), = ws.store("de").items()
    assert name == "KO vs WT (+treatment)"
    summ = res.summary()
    assert summ["tested"] > 10000 and summ["up"] + summ["down"] > 50
    # Add the volcano to the report
    at.button(key="rep_de_volcano_ko_vs_wt_treatment").click().run()
    no_errors(at)
    assert any(k.startswith("de_volcano") for k in ws.report)

    # ORA with the offline library
    at = page("enrich_ora").run()
    no_errors(at)
    at.button(key="ora_run").click().run()
    no_errors(at)
    assert len(ws.store("ora")) == 2

    # GSEA
    at = page("enrich_gsea").run()
    at.select_slider(key="gsea_perm").set_value(100).run()
    at.button(key="gsea_run").click().run()
    no_errors(at)
    (g,) = ws.store("gsea").values()
    assert not g.table.empty

    # Report and zip export
    at = page("report_export").run()
    no_errors(at)
    from labseq import report

    html = report.build_html(ws)
    assert "KO vs WT" in html and "PyDESeq2" in html and "plotly" in html.lower()
    import io
    import zipfile

    z = zipfile.ZipFile(io.BytesIO(report.build_zip(ws)))
    names = z.namelist()
    assert "report.html" in names and any(n.endswith(".svg") for n in names)
    assert any(n.startswith("tables/DE_") and n.endswith(".xlsx") for n in names)


def test_visualisation_pages(offline_library):
    """Every new plot page and option, on two real comparisons of the example data."""
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.app import workspace
    from labseq.core.io import example_dataset

    ws = workspace()
    cd, samples = example_dataset()
    ws.set_data(cd, samples)
    for treat in ("Control", "Treated"):
        sub = samples[samples["treatment"] == treat]
        res = run_de(cd.counts[sub.index], sub, DESettings("genotype", "WT", "KO", shrink=False), cd.gene_names)
        res.label = f"KO vs WT ({treat})"
        ws.put("de", res.label, res)
    res = ws.store("de")["KO vs WT (Treated)"]
    top = list(res.significant().sort_values("pvalue")["gene_name"].head(6))
    key = "ko_vs_wt_treated"

    # Volcano: extra labels, pasted highlight list, faded others, shrunk/raw switch
    at = page("rnaseq_de").run()
    no_errors(at)
    at.text_area(key=f"de_volcano_{key}_labels").input(", ".join(top[:2])).run()
    at.text_area(key=f"de_volcano_{key}_hl_paste").input("\n".join(top[2:5]) + "\nNotAGene").run()
    at.toggle(key=f"de_volcano_{key}_dim").set_value(True).run()
    no_errors(at)
    assert any("3 of 4 pasted genes found" in c.value for c in at.caption)
    at.button(key=f"de_volcano_{key}_hl_paste_save").click().run()
    no_errors(at)
    assert "My genes" in ws.store("genelists")
    # Volcano: add a GO term / pathway, open it, edit its genes, save as my own list
    hk = f"de_volcano_{key}_hl"
    at.multiselect(key=f"{hk}_terms").set_value(["SET_0"]).run()
    no_errors(at)
    at.button_group(key=f"{hk}_te_open").set_value("SET_0").run()
    no_errors(at)
    tk = f"{hk}_te_txt_{ui_slug('SET_0')[:40]}"
    genes = at.text_area(key=tk).value.splitlines()
    assert genes == sorted(genes, key=str.upper) and len(genes) > 5  # A to Z
    at.text_area(key=tk).input("\n".join(genes[:5])).run()
    at.text_input(key=f"{tk}_name").input("SET_0 edited").run()
    at.button(key=f"{tk}_save").click().run()
    no_errors(at)
    assert len(ws.store("genelists")["SET_0 edited"]) == 5
    assert at.toggle(key=f"{tk}_use").value  # the edited list is what the plot highlights
    at.multiselect(key=f"{hk}_terms").set_value([]).run()
    # MA plot highlights the saved list
    at.multiselect(key=f"de_ma_{key}_hl_saved").select("My genes").run()
    no_errors(at)

    # Heatmap: pasted genes, normalised counts, Ward clustering, cluster cut, all samples, save clusters
    at.radio(key=f"de_hm_{key}_src").set_value("My gene list / pathway").run()
    at.text_area(key=f"de_hm_{key}_gl_paste").input("\n".join(top)).run()
    at.selectbox(key=f"de_hm_{key}_scale").set_value("normalized").run()
    at.selectbox(key=f"de_hm_{key}_samples").set_value("All samples").run()
    at.multiselect(key=f"de_hm_{key}_ann").select("treatment").run()
    no_errors(at)
    at.radio(key=f"de_hm_{key}_src").set_value("Top DE genes").run()
    at.selectbox(key=f"de_hm_{key}_scale").set_value("zscore").run()
    at.selectbox(key=f"de_hm_{key}_method").set_value("ward").run()
    at.number_input(key=f"de_hm_{key}_k").set_value(3).run()
    at.toggle(key=f"de_hm_{key}_ccol").set_value(True).run()
    no_errors(at)
    at.button(key=f"de_hm_{key}_clsave").click().run()
    no_errors(at)
    clusters = [n for n in ws.store("genelists") if "cluster" in n]
    assert len(clusters) == 3

    # Gene card and multi-gene panel with every plot kind
    at.selectbox(key=f"de_gkind_{key}").set_value("Violin + points").run()
    no_errors(at)
    assert any("NCBI Gene" in m.value for m in at.markdown)
    at.radio(key=f"de_gmode_{key}").set_value("Several genes (panel)").run()
    at.text_area(key=f"de_gpanel_{key}_paste").input(" ".join(top[:4])).run()
    for kind in ("Bar (mean ± SE) + points", "Mean ± SE + points"):
        at.selectbox(key=f"de_gkind_{key}").set_value(kind).run()
        no_errors(at)
    at.button(key=f"de_savelists_{key}").click().run()
    no_errors(at)

    # Compare comparisons: UpSet, Venn, intersection list, fold change vs fold change
    at = page("compare_de").run()
    no_errors(at)
    at.toggle(key="cmp_split").set_value(True).run()
    no_errors(at)
    at.toggle(key="cmp_split").set_value(False).run()
    at = page("compare_de")
    at.session_state["cmp_inter"] = "KO vs WT (Control) only (12)"  # a stale label from an earlier run
    at.run()
    no_errors(at)
    assert at.selectbox(key="cmp_inter").value == 0
    at.button(key="cmp_inter_save").click().run()
    no_errors(at)
    keys = {c.key for c in at.get("plotly_chart")}
    assert {"plot_cmp_upset_ko_vs_wt_control_ko_vs_wt_treated", "plot_cmp_venn_ko_vs_wt_control_ko_vs_wt_treated",
            "plot_cmp_fc_ko_vs_wt_control_ko_vs_wt_treated"} <= keys

    # Gene lists page: combine
    at = page("gene_lists").run()
    no_errors(at)
    at.multiselect(key="gl_comb_lists").select(clusters[0]).select(clusters[1]).run()
    at.button(key="gl_combine").click().run()
    no_errors(at)
    assert "Combined" in ws.store("genelists")

    # GO on saved lists (heatmap clusters), every plot type
    at = page("enrich_ora").run()
    at.radio(key="ora_source").set_value("Saved gene lists").run()
    at.multiselect(key="ora_lists").set_value(clusters).run()
    at.button(key="ora_run").click().run()
    no_errors(at)
    ora_keys = [k for k in ws.store("ora") if "list:" in k]
    assert len(ora_keys) == 3
    k = "ora_" + ui_slug(ora_keys[0])
    for plot in ("Bar plot", "Enrichment map (network)", "Genes in terms (heatmap)"):
        at.selectbox(key=f"{k}_plot").set_value(plot).run()
        no_errors(at)
    at.toggle(key=f"{k}_simp").set_value(True).run()
    no_errors(at)

    # GSEA, every plot type
    at = page("enrich_gsea").run()
    at.select_slider(key="gsea_perm").set_value(100).run()
    at.button(key="gsea_run").click().run()
    no_errors(at)
    gk = ui_slug(next(iter(ws.store("gsea"))))
    from labseq.modules.enrich_gsea import GSEA_PLOTS

    for plot in GSEA_PLOTS:
        at.selectbox(key=f"gsea_plot_{gk}").set_value(plot).run()
        no_errors(at)
    at.toggle(key=f"gsea_simp_{gk}").set_value(True).run()
    no_errors(at)

    # Figure studio: palette and journal apply everywhere, group colours can be set and reset
    at = page("figure_studio").run()
    no_errors(at)
    at.selectbox(key="studio_all_palette").set_value("Okabe-Ito (colour-blind safe)").run()
    at.selectbox(key="sty_journal").set_value("Cell: 2 columns (174 mm)").run()
    no_errors(at)
    assert ws.style.palette.startswith("Okabe") and ws.style.width_mm == 174
    from labseq import style as ST

    okabe = ST.PALETTES["Okabe-Ito (colour-blind safe)"]
    assert ws.style.color_for("KO") in okabe  # the palette change reaches the groups
    pk = next(c.key for c in at.color_picker if c.key.endswith("_genotype_KO"))
    at.color_picker(key=pk).pick("#123456").run()
    assert ws.style.color_for("KO") == "#123456"
    at.button(key="sty_reset").click().run()
    no_errors(at)
    assert ws.style.color_for("KO") in okabe and not ws.style.group_colors
    # one figure: no panel letter by default
    at = page("rnaseq_de").run()
    at.button(key=f"rep_de_volcano_{key}").click().run()
    no_errors(at)
    at = page("figure_studio").run()
    no_errors(at)
    assert at.selectbox(key="fb_letters_one").value == "None"
    at = page("rnaseq_de").run()
    at.button(key=f"rep_de_ma_{key}").click().run()
    at = page("figure_studio").run()
    at.multiselect(key="fb_items").set_value(list(ws.report)[:2]).run()
    no_errors(at)
    assert at.selectbox(key="fb_letters_many").value == "A, B, C"
    assert at.get("imgs") or at.get("image")
    # per-plot appearance: volcano colours only
    at.selectbox(key="studio_pick").set_value(next(k for k in ws.report if k.startswith("de_volcano"))).run()
    at.color_picker(key="studio_volcano_up_color").pick("#00aa00").run()
    no_errors(at)
    assert ws.style.for_kind("volcano").up == "#00aa00" and ws.style.for_kind("ma").up != "#00aa00"


def ui_slug(text: str) -> str:
    from labseq.ui import slug

    return slug(text)


def _small_example(n_genes: int = 6000):
    """The example data cut to its most expressed genes, with a 4-level group column (genotype x treatment)."""
    from labseq.core.io import CountData, example_dataset

    cd, samples = example_dataset()
    keep = cd.counts.mean(axis=1).sort_values(ascending=False).index[:n_genes]
    small = CountData(cd.counts.loc[keep].copy(), cd.gene_names.loc[keep].copy(), "example (top genes)")
    samples = samples.copy()
    samples["group"] = samples["genotype"].astype(str) + "_" + samples["treatment"].astype(str)
    return small, samples


def test_de_options_and_new_pages(offline_library, monkeypatch):
    """Design builder (limma, interaction, LRT, all pairs), theme, and every new analysis page."""
    import pandas as pd

    from labseq.analysis import activity as A
    from labseq.app import workspace

    ws = workspace()
    cd, samples = _small_example()
    ws.set_data(cd, samples)

    # limma-voom
    at = page("rnaseq_de").run()
    at.selectbox(key="de_factor").select("genotype").run()
    at.selectbox(key="de_tgt_genotype").select("KO").run()
    at.radio(key="de_engine").set_value("limma").run()
    at.button(key="de_run").click().run()
    no_errors(at)
    limma_name = next(n for n in ws.store("de") if "limma" in n)
    sm = ws.store("de")[limma_name].summary()
    assert sm["up"] + sm["down"] > 0

    # interaction: is the KO effect different in treated cells?
    at.radio(key="de_engine").set_value("deseq2").run()
    at.radio(key="de_test").set_value("interaction").run()
    at.selectbox(key="de_f2").select("treatment").run()
    at.button(key="de_run").click().run()
    no_errors(at)
    assert any(n.startswith("Interaction") for n in ws.store("de"))

    # LRT across the 4 groups, with trend clusters
    at.radio(key="de_test").set_value("lrt").run()
    at.selectbox(key="de_factor").select("group").run()
    at.button(key="de_run").click().run()
    no_errors(at)
    lrt = next(r for n, r in ws.store("de").items() if "LRT" in n)
    assert lrt.settings.reduced == "~ 1" and lrt.summary()["tested"] > 1000

    # all pairwise comparisons against the reference, normal shrinkage, lfcThreshold test
    at.radio(key="de_test").set_value("wald").run()
    at.selectbox(key="de_shrink_m").set_value("normal").run()
    at.toggle(key="de_lfctest").set_value(True).run()
    at.button(key="de_run_pairs").click().run()
    no_errors(at)
    pairs = [r for r in ws.store("de").values() if r.settings.factor == "group" and r.settings.test == "wald"]
    assert len(pairs) == 3 and all(r.settings.shrink_kind == "normal" and r.settings.lfc_test for r in pairs)

    # the result tabs of the last comparison render (summary, diagnostics, tables with search)
    at = page("rnaseq_de").run()
    no_errors(at)
    keys = {c.key for c in at.get("plotly_chart")}
    assert any(k.startswith("plot_de_summary") for k in keys)
    assert any("de_phist" in k for k in keys) and any("de_disp" in k for k in keys)

    # Compare comparisons with 3+ comparisons: fold-change heatmap and trend clusters
    at = page("compare_de").run()
    no_errors(at)
    keys = {c.key for c in at.get("plotly_chart")}
    assert any("cmp_lfc" in k or "cmp_mh" in k for k in keys)

    # TF activity with an offline network
    wt_ko = next(r for r in ws.store("de").values() if r.settings.engine == "limma")
    top = wt_ko.table.sort_values("pvalue")["gene_name"].astype(str)
    rows = []
    for i, tf in enumerate(["TF_UP", "TF_DOWN", "TF_MIX"]):
        for j, g in enumerate(top.iloc[i * 30:(i + 1) * 30]):
            rows.append((tf, g, 1.0 if (tf != "TF_MIX" or j % 2) else -1.0))
    net = pd.DataFrame(rows, columns=["source", "target", "weight"])
    monkeypatch.setattr(A, "collectri", lambda: net)
    at = page("activity").run()
    at.selectbox(key="act_de").set_value(limma_name).run()
    at.selectbox(key="act_org").set_value("Other (match symbols only)").run()
    at.button(key="act_run").click().run()
    no_errors(at)
    (act,) = ws.store("activity").values()
    assert set(act["table"]["source"]) == {"TF_UP", "TF_DOWN", "TF_MIX"}
    assert act["samples"].shape[1] == 24

    # Gene-set scores (z-score, quick) compared between genotypes
    at = page("signature_scores").run()
    at.radio(key="sc_src").set_value("Enrichr library (GO, KEGG, Reactome, Hallmark, WikiPathways…)").run()
    lib = json.loads((Path(os.environ["LABSEQ_HOME"]) / "cache" / "genesets" / "Human_TEST_LIBRARY.json").read_text())
    have = {str(g).upper() for g in cd.gene_names}
    usable = sorted(t for t, g in lib.items() if len({x.upper() for x in g} & have) >= 5)[:3]
    assert len(usable) == 3
    at.multiselect(key="sc_terms_test_library").set_value(usable).run()
    at.selectbox(key="sc_by").select("genotype").run()
    at.button(key="sc_run").click().run()
    no_errors(at)
    (scores,) = ws.store("scores").values()
    assert scores.shape == (3, 24)

    # Co-expression modules on 1000 genes
    at = page("coexpression").run()
    at.number_input(key="cx_n").set_value(1000).run()
    at.button(key="cx_run").click().run()
    no_errors(at)
    (mods,) = ws.store("modules").values()
    assert len(mods.sizes) >= 1 and mods.eigengenes.shape[1] == 24
    keys = {c.key for c in at.get("plotly_chart")}
    for k in ("plot_cx_trait", "plot_cx_power", "plot_cx_dendro", "plot_cx_sizes", "plot_cx_tom", "plot_cx_menet",
              "plot_cx_me", "plot_cx_net_1", "plot_cx_mmgs_1"):
        assert k in keys, k
    # the hub-gene table is searchable / clickable
    tbl = next(k for k in (t.key for t in at.text_input) if k.startswith("cx_tbl_") and k.endswith("_q"))
    hub = mods.genes.sort_values("kME", ascending=False)["gene_name"].iloc[0]
    at.text_input(key=tbl).input(str(hub)).run()
    no_errors(at)
    assert any(" of " in c.value and "rows" in c.value for c in at.caption)

    # Methods mention every analysis, with references
    from labseq import report

    md = report.methods_text(ws)
    for words in ("limma", "interaction", "likelihood ratio", "decoupler", "WGCNA", "PyWGCNA", "Gene-set scores", "doi:", "### References"):
        assert words in md, words
    html = report.build_html(ws)
    assert "<h3>Differential expression</h3>" in html and "<ol>" in html
    at = page("report_export").run()
    no_errors(at)


def test_theme_switch():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    no_errors(at)
    from labseq import style as ST

    for theme in ("dark_white_plots", "dark", "navy", "navy_white_plots", "warm", "warm_white_plots", "light"):
        at.session_state["app_theme"] = theme
        at.run()
        no_errors(at)
        assert ST.theme() == theme
        assert ST.dark_plots() == (theme != "light" and not theme.endswith("_white_plots"))
        from streamlit import config

        assert config.get_option("theme.base") == ("light" if theme == "light" else "dark")


def test_home_assistant_and_interface(offline_library, monkeypatch):
    """Overview dashboard, Ask AI (fake providers), glossary/gene search/project in the full app, UI themes."""
    from labseq import assistant as AI
    from labseq.app import workspace

    ws = workspace()
    cd, samples = _small_example()
    ws.set_data(cd, samples)
    at = page("overview").run()
    no_errors(at)
    assert any(m.label == "Samples" for m in at.metric)

    # Ask AI: Ollama not running explains how to set it up; Claude with a key and Ollama with a model answer
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(AI, "ollama_models", lambda url=AI.OLLAMA_URL: None)
    monkeypatch.setattr(AI, "ask_any", lambda prov, cfg, hist, ctx, on_text=None: f"{prov}: {hist[-1]['content']}")
    at = page("ask_ai").run()
    no_errors(at)
    assert any("Set up the assistant" in c.value for c in at.caption)
    assert any("ollama pull" in m.value for m in at.markdown)
    assert any("My question" in c.value for c in at.code)  # Copy for Claude
    at.session_state["ai_provider"] = "claude"
    at.session_state["_claude_key_value"] = "sk-ant-test"
    at.run()
    at.chat_input(key="ai_input").set_value("What stands out?").run()
    no_errors(at)
    assert at.session_state["ai_chat"][-1]["content"] == "claude: What stands out?"
    monkeypatch.setattr(AI, "ollama_models", lambda url=AI.OLLAMA_URL: ["llama3.1:8b", "qwen3:8b"])
    at.session_state["ai_provider"] = "ollama"
    at.session_state["ai_focus"] = {"title": "Volcano plot", "summary": "x axis: log2 fold change"}
    at.run()
    no_errors(at)
    assert at.selectbox(key="ollama_model").value == "qwen3:8b"
    assert any("Volcano plot" in c.value for c in at.code)
    at.chat_input(key="ai_input").set_value("And now?").run()
    assert at.session_state["ai_chat"][-1]["content"] == "ollama: And now?"

    # The full app: Overview with the workflow bar, gene search, project and references at the bottom
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    no_errors(at)
    assert ws.project_name in [t.value for t in at.title]
    gid = cd.counts.index[0]
    at.selectbox(key="gene_search").set_value(gid).run()
    no_errors(at)
    assert any(str(cd.gene_names[gid]) in m.value for m in at.markdown)
    assert any("doi.org" in m.value for m in at.markdown)  # references expander
    # accent colour, high contrast and colour-blind-safe modes reach Streamlit's theme
    from streamlit import config

    at.session_state["ui_contrast"] = True
    at.session_state["ui_cbsafe"] = True
    at.session_state["ui_accent"] = "#aa3377"
    at.run()
    no_errors(at)
    assert config.get_option("theme.primaryColor") == "#aa3377"
    assert config.get_option("theme.textColor") == "#000000" and config.get_option("theme.redColor") == "#D55E00"
    at.session_state["ui_contrast"] = False
    at.session_state["ui_cbsafe"] = False
    at.session_state["ui_accent"] = ""
    at.run()
    assert config.get_option("theme.textColor") is None
