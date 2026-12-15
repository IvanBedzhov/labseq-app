"""Ask AI: questions about the current results and plots, answered by Claude, a local Ollama model or Gemini.

- Claude: the user's own Anthropic API key. Gemini: the user's own Google AI Studio key. Keys are typed in by the
  user (or read from ANTHROPIC_API_KEY / GEMINI_API_KEY), kept in memory for the session and, only if the user
  asks, in ~/.labseq/settings.json on this computer. They are never written to project or view files.
- Ollama runs a model on this computer: nothing leaves it.
Only a text summary of the results (sample groups, comparisons, top genes and terms, the plot being asked about)
is sent, never the counts. "Copy for Claude" builds the same text for pasting into claude.ai.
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


PROVIDERS = {
    "ollama": "Ollama (on this computer, free, private)",
    "claude": "Claude (Anthropic API key)",
    "gemini": "Gemini (Google API key)",
}
OLLAMA_URL = "http://localhost:11434"
OLLAMA_SUGGESTED = ["qwen3:8b", "gemma3:12b", "llama3.1:8b"]
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
_KEY_SETTING = {"claude": "anthropic_api_key", "gemini": "gemini_api_key"}
_KEY_ENV = {"claude": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


# --------------------------------------------------------------------------- key handling

def env_key(provider: str = "claude") -> str:
    return os.environ.get(_KEY_ENV.get(provider, ""), "") if provider in _KEY_ENV else ""


def saved_key(provider: str = "claude") -> str:
    from labseq import settings

    return str(settings.load().get(_KEY_SETTING.get(provider, ""), "") or "") if provider in _KEY_SETTING else ""


def save_key(key: str, provider: str = "claude") -> None:
    """Remember the key on this computer only (user settings file, readable by this user only)."""
    from labseq import settings

    settings.save(**{_KEY_SETTING[provider]: key})
    try:
        settings._file().chmod(0o600)
    except OSError:
        pass


def forget_key(provider: str = "claude") -> None:
    from labseq import settings

    data = settings.load()
    data.pop(_KEY_SETTING.get(provider, ""), None)
    try:
        settings._file().write_text(__import__("json").dumps(data, indent=1))
    except OSError:
        pass


# --------------------------------------------------------------------------- plots as text

def _rng(v) -> str:
    a = np.asarray([x for x in (v if v is not None else []) if x is not None], dtype=object)
    try:
        f = a.astype(float)
        f = f[np.isfinite(f)]
        return f"{f.min():.3g} to {f.max():.3g}" if len(f) else ""
    except (TypeError, ValueError):
        return ", ".join(map(str, a[:12])) + (" …" if len(a) > 12 else "")


def figure_summary(fig, max_chars: int = 6000) -> str:
    """What a Plotly figure shows, as text: title, axes, and each trace (name, size, ranges, labelled points)."""
    try:
        lay = fig.layout
        out = []
        title = getattr(getattr(lay, "title", None), "text", None)
        if title:
            out.append(f"Title: {title}")
        for ax in ("xaxis", "yaxis"):
            t = getattr(getattr(getattr(lay, ax, None), "title", None), "text", None)
            if t:
                out.append(f"{ax[0]} axis: {t}")
        for tr in fig.data:
            kind = tr.type
            name = getattr(tr, "name", None) or ""
            if kind == "heatmap":
                z = np.asarray(tr.z, dtype=float) if tr.z is not None else np.zeros((0, 0))
                if z.ndim == 2 and z.shape[0] > 1:
                    ys = list(tr.y) if tr.y is not None else []
                    xs = list(tr.x) if tr.x is not None else []
                    out.append(f"Heatmap {z.shape[0]} rows x {z.shape[1]} columns, values {_rng(z.ravel())}; "
                               f"rows: {', '.join(map(str, ys[:40]))}{' …' if len(ys) > 40 else ''}; "
                               f"columns: {', '.join(map(str, xs[:30]))}{' …' if len(xs) > 30 else ''}")
                continue
            x = getattr(tr, "x", None)
            y = getattr(tr, "y", None)
            n = len(x) if x is not None else (len(y) if y is not None else 0)
            if n == 0 or (kind == "scatter" and getattr(tr, "mode", "") == "lines" and not name):
                continue
            line = f"{kind} '{name}': {n} points"
            if x is not None:
                line += f", x {_rng(x)}"
            if y is not None:
                line += f", y {_rng(y)}"
            text = [t for t in (getattr(tr, "text", None) or []) if isinstance(t, str) and t.strip()] \
                if not isinstance(getattr(tr, "text", None), str) else []
            if text:
                line += f"; labelled: {', '.join(text[:30])}"
            out.append(line)
        return "\n".join(out)[:max_chars]
    except Exception:  # noqa: BLE001 - a summary must never break the page
        return ""


# --------------------------------------------------------------------------- context

def _top_genes(t: pd.DataFrame, n: int, up: bool) -> str:
    d = t[t["log2FoldChange"] > 0] if up else t[t["log2FoldChange"] < 0]
    d = d.sort_values("padj").head(n)
    return ", ".join(f"{g} ({lfc:+.1f})" for g, lfc in zip(d["gene_name"], d["log2FoldChange"], strict=True)) \
        or "none"


def context(ws: Workspace, page: str = "", n_genes: int = 15, n_terms: int = 8, focus: dict | None = None) -> str:
    """A compact text summary of the analysis (no counts, no sample-level data beyond group sizes).

    ``focus``: a plot the user asked about (title, caption, summary), described first."""
    out = [f"# Project: {ws.project_name}"]
    if page:
        out.append(f"The user is currently looking at the page: {page}.")
    if focus:
        out += ["", f"## The plot the user is asking about: {focus.get('title', '')}"]
        if focus.get("page"):
            out.append(f"(on the page {focus['page']})")
        if focus.get("caption"):
            out.append(f"Caption: {focus['caption']}")
        if focus.get("summary"):
            out.append(focus["summary"])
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


def _system(ctx: str) -> str:
    return SYSTEM + "\n\nSummary of the current analysis:\n\n" + ctx


def ask_ollama(model: str, history: list[dict], ctx: str, on_text: Callable[[str], None] | None = None,
               base_url: str = OLLAMA_URL, session=None) -> str:
    """Stream an answer from a model running in Ollama on this computer (POST /api/chat, NDJSON stream)."""
    import json

    import requests

    http = session or requests
    if not model:
        raise AskError("Choose an Ollama model first.")
    body = {"model": model, "stream": True,
            "messages": [{"role": "system", "content": _system(ctx)}, *history]}
    parts: list[str] = []
    try:
        with http.post(f"{base_url.rstrip('/')}/api/chat", json=body, stream=True, timeout=(5, 600)) as r:
            if r.status_code == 404:
                raise AskError(f"Ollama has no model '{model}'. Download it with: ollama pull {model}")
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise AskError(f"Ollama: {d['error']}")
                piece = (d.get("message") or {}).get("content", "")
                if piece:
                    parts.append(piece)
                    if on_text is not None:
                        on_text("".join(parts))
                if d.get("done"):
                    break
    except AskError:
        raise
    except requests.ConnectionError:
        raise AskError("Ollama is not running. Install it from ollama.com, start it, and download a model "
                       f"(for example: ollama pull {OLLAMA_SUGGESTED[0]}).") from None
    except requests.RequestException as e:
        raise AskError(f"Ollama did not answer ({e}).") from None
    return "".join(parts)


def ollama_models(base_url: str = OLLAMA_URL) -> list[str] | None:
    """Models downloaded in Ollama (GET /api/tags), or None when Ollama is not running."""
    import requests

    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=2)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []))
    except (requests.RequestException, ValueError, KeyError):
        return None


def ask_gemini(api_key: str, model: str, history: list[dict], ctx: str,
               on_text: Callable[[str], None] | None = None, session=None) -> str:
    """Stream an answer from the Gemini API (streamGenerateContent, server-sent events)."""
    import json

    import requests

    http = session or requests
    if not api_key:
        raise AskError("Enter your Gemini API key first.")
    body = {"system_instruction": {"parts": [{"text": _system(ctx)}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in history]}
    parts: list[str] = []
    try:
        with http.post(GEMINI_URL.format(model=model or GEMINI_MODEL), json=body, stream=True, timeout=(10, 600),
                       headers={"x-goog-api-key": api_key}) as r:
            if r.status_code in (400, 401, 403):
                try:
                    msg = r.json().get("error", {}).get("message", "")
                except ValueError:
                    msg = ""
                raise AskError(f"Gemini refused the request ({r.status_code}): {msg or 'check the API key'}")
            if r.status_code == 404:
                raise AskError(f"Gemini has no model '{model}'. Check the model name.")
            if r.status_code == 429:
                raise AskError("Gemini rate limit reached (the free tier allows a few requests per minute).")
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                d = json.loads(line[5:].strip())
                for c in d.get("candidates", [])[:1]:
                    for p_ in (c.get("content") or {}).get("parts", []):
                        if p_.get("text") and not p_.get("thought"):
                            parts.append(p_["text"])
                    if on_text is not None and parts:
                        on_text("".join(parts))
    except AskError:
        raise
    except requests.ConnectionError:
        raise AskError("Could not reach the Gemini API. Check the internet connection (or a proxy).") from None
    except requests.RequestException as e:
        raise AskError(f"Gemini did not answer ({e}).") from None
    return "".join(parts)


def ask_any(provider: str, cfg: dict, history: list[dict], ctx: str,
            on_text: Callable[[str], None] | None = None) -> str:
    """Ask the chosen provider. ``cfg``: key, model, url."""
    if provider == "ollama":
        return ask_ollama(cfg.get("model", ""), history, ctx, on_text, cfg.get("url") or OLLAMA_URL)
    if provider == "gemini":
        return ask_gemini(cfg.get("key", ""), cfg.get("model") or GEMINI_MODEL, history, ctx, on_text)
    return ask(cfg.get("key", ""), history, ctx, on_text)


def copy_text(ctx: str, question: str = "") -> str:
    """The prompt for pasting into claude.ai (or any chat assistant)."""
    q = question.strip() or "Explain what these results show and what I should look at next."
    return (f"{SYSTEM}\n\n---\n\n{ctx}\n\n---\n\nMy question: {q}")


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
        raise AskError("The API key was not accepted. Check it in the Ask AI settings.") from None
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
