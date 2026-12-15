"""Ask Claude: questions about the current results, answered by Claude with the user's own API key.

The key is typed in by the user (or read from ANTHROPIC_API_KEY). It is kept in memory for the session and, only
if the user asks, in ~/.labseq/settings.json on this computer. It is never written to project or view files.
Only a text summary of the results (sample groups, comparisons, top genes and terms) is sent, never the counts.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from labseq.core.workspace import Workspace

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000

SYSTEM = """You are the assistant built into IBlabSeq, a desktop app for bulk RNA-seq analysis (QC, differential \
expression with DESeq2 or limma-voom, GO/pathway enrichment, GSEA, TF and pathway activity, gene-set scores and \
WGCNA co-expression modules). Its users are wet-lab biologists, mostly not bioinformaticians.

Answer questions about their results and plots using the summary of the current analysis below. Be concrete and \
brief: name genes, terms and numbers from the summary, explain statistics in plain words, say what a plot shows \
and how to read it, and suggest sensible next steps in the app (which page, which setting). When the summary does \
not contain what is needed, say what is missing instead of guessing; never invent genes, numbers or results. \
Flag analysis problems you notice (too few replicates, outlier samples, suspicious p-value distributions). Use \
Markdown; italicise gene symbols."""


# --------------------------------------------------------------------------- key handling

def env_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "")


def saved_key() -> str:
    from labseq import settings

    return str(settings.load().get("anthropic_api_key", "") or "")


def save_key(key: str) -> None:
    """Remember the key on this computer only (user settings file, readable by this user only)."""
    from labseq import settings

    settings.save(anthropic_api_key=key)
    try:
        settings._file().chmod(0o600)
    except OSError:
        pass


def forget_key() -> None:
    from labseq import settings

    data = settings.load()
    data.pop("anthropic_api_key", None)
    try:
        settings._file().write_text(__import__("json").dumps(data, indent=1))
    except OSError:
        pass


# --------------------------------------------------------------------------- context

def _top_genes(t: pd.DataFrame, n: int, up: bool) -> str:
    d = t[t["log2FoldChange"] > 0] if up else t[t["log2FoldChange"] < 0]
    d = d.sort_values("padj").head(n)
    return ", ".join(f"{g} ({lfc:+.1f})" for g, lfc in zip(d["gene_name"], d["log2FoldChange"], strict=True)) \
        or "none"


def context(ws: Workspace, page: str = "", n_genes: int = 15, n_terms: int = 8) -> str:
    """A compact text summary of the analysis (no counts, no sample-level data beyond group sizes)."""
    out = [f"# Project: {ws.project_name}"]
    if page:
        out.append(f"The user is currently looking at the page: {page}.")
    if ws.counts is None:
        out.append("No data loaded yet.")
        return "\n".join(out)
    n = ws.counts.counts.shape[1]
    out.append(f"Data: {ws.counts.source}; {n - len(ws.excluded)} samples used ({len(ws.excluded)} excluded"
               f"{': ' + ', '.join(ws.excluded) if ws.excluded else ''}), {ws.counts.counts.shape[0]:,} genes.")
    samples = ws.active_samples()
    for f in ws.factor_columns()[:4]:
        vc = samples[f].astype(str).value_counts()
        out.append(f"- Factor {f}: " + ", ".join(f"{k} (n={v})" for k, v in vc.items()))
    for name, r in ws.store("de").items():
        s = r.summary()
        st_ = r.settings
        t = r.table
        sig = r.significant()
        out += ["", f"## Comparison: {name}",
                f"Engine {getattr(st_, 'engine', 'deseq2')}, design {getattr(st_, 'design', '')}, padj < "
                f"{st_.alpha}, |log2FC| >= {st_.lfc_threshold}. Tested {s['tested']:,}; up {s['up']:,}, down "
                f"{s['down']:,}.",
                f"Top up: {_top_genes(sig, n_genes, True)}", f"Top down: {_top_genes(sig, n_genes, False)}"]
        p = t["pvalue"].dropna()
        if len(p):
            out.append(f"p-value histogram: {np.mean(p < 0.05):.0%} below 0.05, {np.mean(p > 0.9):.0%} above 0.9.")
    for name, res in ws.store("ora").items():
        tab = getattr(res, "table", res)
        if isinstance(tab, pd.DataFrame) and len(tab):
            col = "term" if "term" in tab else tab.columns[0]
            pcol = "padj" if "padj" in tab else ("fdr" if "fdr" in tab else None)
            top = tab.sort_values(pcol).head(n_terms) if pcol else tab.head(n_terms)
            out += ["", f"## Enrichment (ORA): {name}"] + [
                f"- {r[col]}" + (f" (padj {r[pcol]:.1e})" if pcol else "") for _, r in top.iterrows()]
    for name, res in ws.store("gsea").items():
        tab = getattr(res, "table", res)
        if isinstance(tab, pd.DataFrame) and "NES" in tab:
            col = "term" if "term" in tab else tab.columns[0]
            fcol = "fdr" if "fdr" in tab else ("padj" if "padj" in tab else None)
            top = tab.reindex(tab["NES"].abs().sort_values(ascending=False).index).head(n_terms)
            out += ["", f"## GSEA: {name}"] + [
                f"- {r[col]} (NES {r['NES']:+.2f}" + (f", FDR {r[fcol]:.1e})" if fcol else ")")
                for _, r in top.iterrows()]
    for name, res in ws.store("modules").items():
        out += ["", f"## Co-expression modules (WGCNA): {name}", " ".join(getattr(res, "log", []))]
        g = res.genes[res.genes["module"] > 0]
        for m, size in res.sizes.items():
            hubs = g[g["module"] == m].sort_values("kME", ascending=False)["gene_name"].head(8)
            out.append(f"- {res.label(int(m))}: {size} genes; hubs {', '.join(hubs)}")
    for name, act in ws.store("activity").items():
        if isinstance(act, dict) and isinstance(act.get("table"), pd.DataFrame) and len(act["table"]):
            c = act["table"].head(n_terms * 2)
            out += ["", f"## TF / pathway activity: {name}"] + [
                f"- {r['source']}: score {r['score']:+.2f}, padj {r.get('padj', np.nan):.1e}" for _, r in c.iterrows()]
    for name, sc in ws.store("scores").items():
        if isinstance(sc, pd.DataFrame):
            out += ["", f"## Gene-set scores: {name}", f"{sc.shape[0]} sets: {', '.join(map(str, sc.index[:10]))}"]
    lists = ws.store("genelists")
    if lists:
        out += ["", "## Saved gene lists"] + [f"- {k}: {len(v.genes)} genes" for k, v in lists.items()]
    if ws.report:
        out += ["", "## Figures in the report"] + [f"- {it.title}" for it in list(ws.report.values())[-15:]]
    return "\n".join(out)[:60000]


# --------------------------------------------------------------------------- asking

class AskError(Exception):
    """A problem the user can fix (shown as a message)."""


def ask(api_key: str, history: list[dict], ctx: str, on_text: Callable[[str], None] | None = None,
        client=None) -> str:
    """Send the conversation (``history``: role/content dicts) and stream the answer. Returns the full text.

    Claude Opus 5.5 with adaptive thinking; server-side refusal fallbacks are on ("default"), so a request a safety
    classifier declines is retried on a fallback model in the same call."""
    import anthropic

    if client is None:
        if not api_key:
            raise AskError("Enter your Anthropic API key first.")
        client = anthropic.Anthropic(api_key=api_key, max_retries=2)
    system = [{"type": "text", "text": SYSTEM},
              {"type": "text", "text": "Summary of the current analysis:\n\n" + ctx,
               "cache_control": {"type": "ephemeral"}}]
    parts: list[str] = []
    try:
        with client.beta.messages.stream(model=MODEL, max_tokens=MAX_TOKENS, system=system, messages=history,
                                         thinking={"type": "adaptive"}, betas=[FALLBACK_BETA],
                                         fallbacks="default") as stream:
            for text in stream.text_stream:
                parts.append(text)
                if on_text is not None:
                    on_text("".join(parts))
            final = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise AskError("The API key was not accepted. Check it in the Ask Claude settings.") from None
    except anthropic.PermissionDeniedError:
        raise AskError("This API key is not allowed to use Claude Opus 5.5.") from None
    except anthropic.RateLimitError:
        raise AskError("Too many requests right now (rate limit). Try again in a minute.") from None
    except anthropic.APIConnectionError:
        raise AskError("Could not reach the Claude API. Check the internet connection (or a proxy).") from None
    except anthropic.APIStatusError as e:
        raise AskError(f"The Claude API returned an error ({e.status_code}): {e.message}") from None
    if final.stop_reason == "refusal":
        return "".join(parts) + "\n\n_Claude declined to answer this request._"
    text = "".join(b.text for b in final.content if getattr(b, "type", "") == "text") or "".join(parts)
    if final.stop_reason == "max_tokens":
        text += "\n\n_(The answer was cut off at the length limit.)_"
    return text


def suggestions(ws: Workspace) -> Iterable[str]:
    out = ["How do I read a volcano plot?", "What is the difference between padj and p-value?"]
    if ws.store("de"):
        out = ["Summarise my differential expression results in plain words.",
               "Which genes should I validate by qPCR, and why?",
               "Do my p-value distributions look healthy?"]
    if ws.store("ora") or ws.store("gsea"):
        out.append("What biological story do the enriched pathways tell?")
    if ws.store("modules"):
        out.append("Which co-expression module is most interesting for my groups?")
    return out[:4]
