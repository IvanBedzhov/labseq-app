"""Self-contained HTML report and a zip with all tables and figures."""

from __future__ import annotations

import html
import io
import zipfile
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

import pandas as pd

from labseq import __version__
from labseq.core.workspace import Workspace


def _ver(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "?"


REFERENCES = {
    "deseq2": "Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion for RNA-seq data with "
              "DESeq2. Genome Biol 15, 550 (2014).",
    "pydeseq2": "Muzellec B, Teleńczuk M, Cabeli V, Andreux M. PyDESeq2: a python package for bulk RNA-seq "
                "differential expression analysis. Bioinformatics 39, btad547 (2023).",
    "apeglm": "Zhu A, Ibrahim JG, Love MI. Heavy-tailed prior distributions for sequence count data: removing the "
              "noise and preserving large differences. Bioinformatics 35, 2084-2092 (2019).",
    "limma": "Ritchie ME et al. limma powers differential expression analyses for RNA-sequencing and microarray "
             "studies. Nucleic Acids Res 43, e47 (2015).",
    "voom": "Law CW, Chen Y, Shi W, Smyth GK. voom: precision weights unlock linear model analysis tools for RNA-seq "
            "read counts. Genome Biol 15, R29 (2014).",
    "bh": "Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to "
          "multiple testing. J R Stat Soc B 57, 289-300 (1995).",
    "gseapy": "Fang Z, Liu X, Peltz G. GSEApy: a comprehensive package for performing gene set enrichment analysis "
              "in Python. Bioinformatics 39, btac757 (2023).",
    "gsea": "Subramanian A et al. Gene set enrichment analysis: a knowledge-based approach for interpreting "
            "genome-wide expression profiles. PNAS 102, 15545-15550 (2005).",
    "gsva": "Hänzelmann S, Castelo R, Guinney J. GSVA: gene set variation analysis for microarray and RNA-seq data. "
            "BMC Bioinformatics 14, 7 (2013).",
    "ssgsea": "Barbie DA et al. Systematic RNA interference reveals that oncogenic KRAS-driven cancers require TBK1. "
              "Nature 462, 108-112 (2009).",
    "decoupler": "Badia-i-Mompel P et al. decoupleR: ensemble of computational methods to infer biological "
                 "activities from omics data. Bioinform Adv 2, vbac016 (2022).",
    "collectri": "Müller-Dott S et al. Expanding the coverage of regulons from high-confidence prior knowledge for "
                 "accurate estimation of transcription factor activities. Nucleic Acids Res 51, 10934-10949 (2023).",
    "progeny": "Schubert M et al. Perturbation-response genes reveal signaling footprints in cancer gene expression. "
               "Nat Commun 9, 20 (2018).",
    "hcop": "Yates B et al. HCOP: the HGNC comparison of orthology predictions search tool. Mamm Genome 32, "
            "467-476 (2021).",
    "wgcna": "Langfelder P, Horvath S. WGCNA: an R package for weighted correlation network analysis. "
             "BMC Bioinformatics 9, 559 (2008).",
    "string": "Szklarczyk D et al. The STRING database in 2023: protein-protein association networks and functional "
              "enrichment analyses for any sequenced genome of interest. Nucleic Acids Res 51, D638-D646 (2023).",
    "mcp": "Becht E et al. Estimating the population abundance of tissue-infiltrating immune and stromal cell "
           "populations using gene expression. Genome Biol 17, 218 (2016).",
    "rrho": "Cahill KM, Huo Z, Tseng GC, Logan RW, Seney ML. Improved identification of concordant and discordant "
            "gene expression signatures using an updated rank-rank hypergeometric overlap approach. Sci Rep 8, "
            "9588 (2018).",
}


def _de_paragraph(name: str, r, refs: list[str]) -> str:
    s = r.settings
    d = r.diagnostics or {}
    n_tested = int(r.table["padj"].notna().sum()) if "padj" in r.table else len(r.table)
    groups = r.samples[s.factor].astype(str).value_counts() if s.factor in r.samples else None
    sizes = ", ".join(f"{k} n = {v}" for k, v in groups.items()) if groups is not None else ""
    p = [f"**{name}.** {len(r.samples)} samples ({sizes})." if sizes else f"**{name}.**"]
    p.append(f"Genes with at least {s.min_count} reads in at least "
             f"{s.min_samples if s.min_samples is not None else 'as many samples as the smallest group'} "
             f"were kept ({len(r.table):,} genes).")
    if s.engine == "limma":
        refs += ["limma", "voom"]
        p.append(f"Counts were converted to log2 counts per million (total-count library sizes) with voom precision weights and fitted with a limma "
                 f"linear model (design {s.design}), with empirical Bayes moderation of the gene variances "
                 "(re-implemented in Python following limma's voom, lmFit and eBayes).")
    else:
        refs += ["deseq2", "pydeseq2"]
        p.append(f"Size factors (median of ratios), gene-wise dispersions with a parametric trend and maximum a "
                 f"posteriori shrinkage, and negative binomial GLMs were fitted with PyDESeq2 {_ver('pydeseq2')} "
                 f"(design {s.design}).")
    if s.test == "lrt":
        p.append(f"A likelihood ratio test compared the full model with the reduced model {s.reduced}, testing "
                 f"for any difference between the levels of {s.factor}.")
    elif s.test == "interaction":
        p.append(f"The interaction term {s.factor2}:{s.factor} was tested: whether the {s.target} vs "
                 f"{s.reference} difference changes between {s.target2} and {s.reference2} of {s.factor2} "
                 "(difference of differences).")
    else:
        p.append(f"{s.target} was compared with {s.reference} by a Wald test"
                 + (f" of the null hypothesis |log2FC| ≤ {s.lfc_threshold:g} (lfcThreshold, altHypothesis "
                    "greaterAbs)." if s.lfc_test else "."))
    if s.covariates:
        p.append(f"{', '.join(s.covariates)} {'was' if len(s.covariates) == 1 else 'were'} included as "
                 "covariate(s) to account for their effect.")
    if s.engine != "limma":
        if s.independent_filter:
            nf = d.get("n_independent_filtered")
            p.append("Independent filtering on mean normalised counts was applied before p-value adjustment"
                     + (f" ({nf:,} genes filtered)." if isinstance(nf, int | float) else "."))
        nc = d.get("n_cooks_outliers")
        if nc:
            p.append(f"{int(nc):,} genes with outlier counts (Cook's distance) were flagged or refitted as in DESeq2.")
        kind = s.shrink_kind
        if kind == "apeglm":
            refs.append("apeglm")
            p.append("Fold changes for ranking and plotting were shrunk with an apeGLM (Cauchy) prior; tests use "
                     "the unshrunken estimates.")
        elif kind == "normal":
            p.append("Fold changes for ranking and plotting were shrunk with a normal prior (DESeq2's original "
                     "'normal' shrinkage); tests use the unshrunken estimates.")
    refs.append("bh")
    p.append(f"P-values were adjusted with the Benjamini-Hochberg procedure; genes with adjusted p < {s.alpha:g}"
             + (f" and |log2FC| ≥ {s.lfc_threshold:g}" if s.lfc_threshold else "")
             + f" were called differentially expressed ({n_tested:,} genes tested).")
    try:
        sm = r.summary()
        p.append(f"Result: {sm['up']:,} genes up and {sm['down']:,} down.")
    except Exception:  # noqa: BLE001
        pass
    return " ".join(p)


def methods_text(ws: Workspace) -> str:
    """Methods as Markdown: one section per analysis that was run, with references at the end."""
    refs: list[str] = []
    out = ["## Methods", "",
           f"*Generated by IBlabSeq {__version__} on {datetime.now():%d %B %Y}. Edit freely; check every value "
           "against your own records before publication.*", ""]
    out += ["### Data", ""]
    if ws.counts is not None:
        n_all = ws.counts.counts.shape[1]
        line = (f"Gene-level read counts were imported from {ws.counts.source} ({ws.counts.counts.shape[0]:,} "
                f"genes, {n_all} samples).")
        if ws.excluded:
            line += (f" {len(ws.excluded)} sample(s) were excluded after quality control "
                     f"({', '.join(sorted(ws.excluded))}).")
        out += [line, ""]
    else:
        out += ["No data loaded.", ""]

    out += ["### Quality control", "",
            "Library sizes, detected genes and the fraction of mitochondrial and ribosomal RNA reads were computed "
            "per sample. Counts were normalised with DESeq2 size factors and transformed with a design-blind "
            "variance-stabilising transformation (VST) for visualisation. Principal component analysis used the "
            "most variable genes after VST; samples more than three robust standard deviations from the centre on "
            "the first principal components were flagged as possible outliers. Sample-to-sample similarity was "
            "assessed with Pearson or Spearman correlation and hierarchical clustering. Sex was checked from XIST "
            "and Y-chromosome gene expression. Batch effects, where shown, were removed for visualisation only by "
            "regressing the batch term out of the transformed values (as limma's removeBatchEffect); statistical "
            "tests instead include batch as a covariate.", ""]

    de = ws.store("de")
    if de:
        out += ["### Differential expression", ""]
        for name, r in de.items():
            out += [_de_paragraph(name, r, refs), ""]

    if len(de) >= 2 and any(i.section == "Comparisons" for i in ws.report.values()):
        refs.append("rrho")
        out += ["### Comparing comparisons", "",
                "Overlaps between lists of differentially expressed genes were shown as UpSet plots. Fold changes "
                "of two comparisons were compared gene by gene (Pearson correlation of log2FC and the fraction of "
                "shared significant genes changing in the same direction); rank-rank hypergeometric overlap (RRHO2 "
                "layout) tested concordance along the full ranked lists without a significance cut-off. Genes were "
                "clustered by their fold-change profiles across comparisons (k-means on scaled log2FC).", ""]

    ora, gsea = ws.store("ora"), ws.store("gsea")
    if ora or gsea:
        refs += ["gseapy", "bh"]
        out += ["### Gene-set enrichment", ""]
        if ora:
            libs = sorted({r.library for r in ora.values() if r.library})
            out += [f"Over-representation of gene sets ({', '.join(libs) or 'gene-set libraries'}) among "
                    f"selected genes was tested with a one-sided hypergeometric test (gseapy {_ver('gseapy')}), "
                    "using all genes tested in the comparison as the background, and adjusted with "
                    "Benjamini-Hochberg. "
                    + " ".join(f"{n}: {r.n_genes} genes against {r.n_background:,} background genes." for n, r in
                               list(ora.items())[:8]), ""]
        if gsea:
            refs.append("gsea")
            libs = sorted({r.library for r in gsea.values() if r.library})
            out += [f"Gene set enrichment analysis (GSEA, pre-ranked; gseapy {_ver('gseapy')}) ranked all tested "
                    f"genes by sign(log2FC) × −log10(p) and tested {', '.join(libs) or 'gene-set libraries'} with "
                    "gene-set permutations; normalised enrichment scores (NES) and FDR q-values are reported.", ""]

    act = ws.store("activity")
    if act:
        refs.append("decoupler")
        kinds = {v.get("kind") for v in act.values() if isinstance(v, dict)}
        nets = []
        if "collectri" in kinds:
            refs.append("collectri")
            nets.append("transcription factor regulons from CollecTRI")
        if "progeny" in kinds:
            refs.append("progeny")
            nets.append("the PROGENy pathway footprints (top 500 responsive genes per pathway)")
        if "upload" in kinds:
            nets.append("a user-provided regulatory network")
        orgs = {v.get("organism") for v in act.values() if isinstance(v, dict)}
        out += ["### Transcription factor and pathway activity", "",
                f"Activities were inferred from {', '.join(nets) or 'prior-knowledge networks'} with a univariate "
                "linear model (as decoupler's ulm): for each regulator, gene-level statistics (DE Wald statistic, or "
                "per-sample z-scores of normalised expression) were regressed on the signed target weights, and the "
                "t-value of the slope is the activity score; p-values were adjusted with Benjamini-Hochberg."
                + (" Mouse and rat genes were mapped to human orthologs with HCOP." if orgs - {"Human", None} else ""),
                ""]
        if orgs - {"Human", None}:
            refs.append("hcop")

    if ws.store("scores"):
        methods = {k.split(":")[0] for k in ws.store("scores")}
        bits = []
        if "gsva" in methods:
            refs.append("gsva")
            bits.append("GSVA")
        if "ssgsea" in methods:
            refs.append("ssgsea")
            bits.append("single-sample GSEA")
        if "zscore" in methods:
            bits.append("the mean z-score of member genes")
        out += ["### Gene-set scores", "",
                f"Per-sample gene-set scores were computed from VST expression with {', '.join(bits)}. Groups were "
                "compared with a two-sided t-test (two groups) or one-way ANOVA (more groups), "
                "Benjamini-Hochberg adjusted.", ""]
        refs.append("bh")

    comp = ws.store("composition")
    if comp:
        out += ["### Cell-type composition", ""]
        if any("Marker" in k for k in comp):
            refs.append("mcp")
            out += ["Cell-type abundance scores were the mean z-score (across samples, VST expression) of marker "
                    "genes per cell type, in the spirit of MCP-counter; they rank samples within a cell type and are "
                    "not proportions.", ""]
        if any("NNLS" in k for k in comp):
            out += ["Cell-type proportions were estimated per sample by non-negative least squares regression of "
                    "CPM-normalised expression on a user-provided signature matrix, normalised to sum to one.", ""]

    mods = ws.store("modules")
    if mods:
        refs.append("wgcna")
        r = list(mods.values())[-1]
        out += ["### Co-expression modules", "",
                "A weighted gene co-expression network was built following the WGCNA approach (re-implemented in "
                f"Python): {' '.join(r.log)} Topological overlap dissimilarity was clustered with average linkage. "
                "Module eigengenes (first principal component of the scaled expression of each module) were "
                "correlated with sample traits (Pearson); module membership (kME) is each gene's correlation with "
                "its module eigengene.", ""]

    net = ws.store("ppi")
    if net:
        v = list(net.values())[-1]
        if v.get("source") == "string":
            refs.append("string")
            out += ["### Protein interaction network", "",
                    f"Interactions among the selected genes were retrieved from STRING v12 ({v['species']}, combined "
                    f"score ≥ {v['min_score'] / 1000:.2f}). Hub genes were ranked by degree and betweenness "
                    "centrality (Brandes' algorithm).", ""]
        else:
            out += ["### Protein interaction network", "",
                    "A user-provided interaction table was restricted to the selected genes; hub genes were ranked "
                    "by degree and betweenness centrality.", ""]

    out += ["### Software", "",
            f"IBlabSeq {__version__} (Python), PyDESeq2 {_ver('pydeseq2')}, gseapy {_ver('gseapy')}, "
            f"scipy {_ver('scipy')}, scikit-learn {_ver('scikit-learn')}, pandas {_ver('pandas')}, "
            f"plotly {_ver('plotly')} and matplotlib {_ver('matplotlib')}.", ""]
    refs = list(dict.fromkeys(refs))
    if refs:
        out += ["### References", ""]
        out += [f"{i}. {REFERENCES[k]}" for i, k in enumerate(refs, 1)]
    return "\n".join(out).strip() + "\n"


def methods_plain(ws: Workspace) -> str:
    """The methods without Markdown markup (for pasting into a manuscript)."""
    import re

    t = methods_text(ws)
    t = re.sub(r"^#+ ", "", t, flags=re.M)
    return t.replace("**", "").replace("*", "")


CSS = """
body{font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;color:#2b2f36;max-width:1100px;margin:32px auto;padding:0 24px;line-height:1.5}
h1{font-size:26px;margin-bottom:4px} h2{font-size:20px;margin-top:40px;border-bottom:1px solid #e3e5e8;padding-bottom:6px}
h3{font-size:16px;margin-top:28px} .meta{color:#6f7782;font-size:13px}
table{border-collapse:collapse;font-size:12px;margin:8px 0} th,td{border-bottom:1px solid #eceef1;padding:4px 8px;text-align:left}
th{background:#f6f7f9} .methods{background:#f6f7f9;border-radius:8px;padding:4px 20px 12px;font-size:13px}
"""


def build_html(ws: Workspace, title: str | None = None) -> str:
    title = title or ws.project_name
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><div class='meta'>IBlabSeq {__version__} · {datetime.now():%d %b %Y %H:%M}</div>"]

    de = ws.store("de")
    if de:
        parts.append("<h2>Summary</h2><table><tr><th>Comparison</th><th>Genes tested</th><th>Up</th><th>Down</th></tr>")
        for name, r in de.items():
            s = r.summary()
            parts.append(f"<tr><td>{html.escape(name)}</td><td>{s['tested']:,}</td><td>{s['up']:,}</td>"
                         f"<td>{s['down']:,}</td></tr>")
        parts.append("</table>")

    first = True
    section = None
    for item in ws.report.values():
        if item.section != section:
            section = item.section
            parts.append(f"<h2>{html.escape(section or 'Figures')}</h2>")
        parts.append(f"<h3>{html.escape(item.title)}</h3>")
        if item.figure is not None:
            parts.append(item.figure.to_html(full_html=False, include_plotlyjs=True if first else False,
                                             config={"displaylogo": False}))
            first = False
        if item.text:
            parts.append(f"<p class='meta'>{html.escape(item.text)}</p>")
        if item.table is not None:
            parts.append(item.table.head(50).to_html(classes="tbl", float_format=lambda x: f"{x:.3g}"))

    for name, r in de.items():
        parts.append(f"<h3>Top genes: {html.escape(name)}</h3>")
        cols = [c for c in ("gene_name", "baseMean", "log2FoldChange", "padj") if c in r.table]
        parts.append(r.significant().head(25)[cols].to_html(float_format=lambda x: f"{x:.3g}"))

    parts.append(f"<div class='methods'>{_md_html(methods_text(ws))}</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _md_html(md: str) -> str:
    """The small Markdown subset used by methods_text, as HTML."""
    import re

    out, in_list = [], False
    for line in md.splitlines():
        esc = html.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"\*(.+?)\*", r"<i>\1</i>", esc)
        m = re.match(r"^(#+) (.*)", esc)
        num = re.match(r"^\d+\. (.*)", esc)
        if num and not in_list:
            out.append("<ol>")
            in_list = True
        if in_list and not num:
            out.append("</ol>")
            in_list = False
        if m:
            lvl = min(len(m.group(1)), 4)
            out.append(f"<h{lvl}>{m.group(2)}</h{lvl}>")
        elif num:
            out.append(f"<li>{num.group(1)}</li>")
        elif esc.strip():
            out.append(f"<p>{esc}</p>")
    if in_list:
        out.append("</ol>")
    return "\n".join(out)


def _xlsx(df: pd.DataFrame, index: bool = True) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=index)
    return buf.getvalue()


def build_zip(ws: Workspace, figure_formats: tuple[str, ...] = ("svg", "pdf")) -> bytes:
    """Everything in one archive: report, tables (CSV + Excel), figures, methods."""
    from labseq.static_plots import to_bytes
    from labseq.ui import slug

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.html", build_html(ws))
        z.writestr("methods.md", methods_text(ws))
        z.writestr("methods.txt", methods_plain(ws))
        if ws.samples is not None:
            z.writestr("tables/sample_sheet.csv", ws.samples.to_csv())
        for name, r in ws.store("de").items():
            z.writestr(f"tables/DE_{slug(name)}.csv", r.table.to_csv())
            z.writestr(f"tables/DE_{slug(name)}.xlsx", _xlsx(r.table))
            z.writestr(f"tables/normalised_counts_{slug(name)}.csv", r.normalized.to_csv())
        for name, r in ws.store("ora").items():
            if not r.table.empty:
                z.writestr(f"tables/ORA_{slug(name)}.csv", r.table.to_csv(index=False))
        for name, r in ws.store("gsea").items():
            if not r.table.empty:
                z.writestr(f"tables/GSEA_{slug(name)}.csv", r.table.to_csv(index=False))
        for item in ws.report.values():
            if item.static is None:
                continue
            for fmt in figure_formats:
                z.writestr(f"figures/{slug(item.title)}.{fmt}", to_bytes(item.static(), fmt))
        z.writestr("log.txt", "\n".join(ws.log))
    return buf.getvalue()
