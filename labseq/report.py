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


def methods_text(ws: Workspace) -> str:
    lines = [f"Analysis performed with LabSeq {__version__} on {datetime.now():%Y-%m-%d}."]
    if ws.counts is not None:
        lines.append(f"Input: {ws.counts.source} ({ws.counts.counts.shape[0]:,} genes, "
                     f"{ws.counts.counts.shape[1]} samples).")
    for name, r in ws.store("de").items():
        s = r.settings
        lines.append(
            f"Differential expression ({name}): genes with at least {s.min_count} reads in at least the "
            f"size of the smaller group were kept; DESeq2 as implemented in PyDESeq2 {_ver('pydeseq2')} "
            f"with design {s.design}; Wald test of {s.target} vs {s.reference}; p-values adjusted with "
            f"Benjamini-Hochberg; genes called significant at padj < {s.alpha:g} and |log2FC| ≥ {s.lfc_threshold:g}"
            + ("; fold changes shrunk with an apeGLM-type prior." if s.shrink else ".")
        )
    if ws.has("ora"):
        lines.append(f"Over-representation analysis: hypergeometric test (gseapy {_ver('gseapy')} enrich) "
                     "against all tested genes as background, Benjamini-Hochberg adjusted.")
    if ws.has("gsea"):
        lines.append(f"GSEA: gseapy {_ver('gseapy')} prerank on genes ranked by sign(log2FC) x -log10(p).")
    lines.append("PCA on the most variable genes after a variance-stabilising transform.")
    return "\n".join(lines)


CSS = """
body{font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;color:#2b2f36;max-width:1100px;margin:32px auto;padding:0 24px;line-height:1.5}
h1{font-size:26px;margin-bottom:4px} h2{font-size:20px;margin-top:40px;border-bottom:1px solid #e3e5e8;padding-bottom:6px}
h3{font-size:16px;margin-top:28px} .meta{color:#6f7782;font-size:13px}
table{border-collapse:collapse;font-size:12px;margin:8px 0} th,td{border-bottom:1px solid #eceef1;padding:4px 8px;text-align:left}
th{background:#f6f7f9} .methods{background:#f6f7f9;border-radius:8px;padding:12px 16px;font-size:13px;white-space:pre-wrap}
"""


def build_html(ws: Workspace, title: str | None = None) -> str:
    title = title or ws.project_name
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><div class='meta'>LabSeq {__version__} · {datetime.now():%d %b %Y %H:%M}</div>"]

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

    parts.append(f"<h2>Methods</h2><div class='methods'>{html.escape(methods_text(ws))}</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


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
        z.writestr("methods.txt", methods_text(ws))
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
