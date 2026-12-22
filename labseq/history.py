"""Analysis history: every result that is computed is logged with its settings, so it can be re-run (for example
after excluding a sample or correcting a batch) or reopened with the same settings."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import datetime
from typing import Any

SKIP_WIDGETS = ("app_", "ui_", "_", "FormSubmitter")
RERUN: dict[str, Callable[[Any, dict], str]] = {}


def entries(ws) -> list[dict]:
    """The history list (older project files have none)."""
    return ws.__dict__.setdefault("history", [])


def _params(obj: Any) -> dict:
    s = getattr(obj, "settings", None)
    if dataclasses.is_dataclass(s) and not isinstance(s, type):
        try:
            return dataclasses.asdict(s)
        except Exception:  # noqa: BLE001 - not plain data
            return {}
    if isinstance(s, dict):
        return dict(s)
    return {}


def _widgets() -> dict:
    """The current values of the app's simple widgets (to reopen a page with the same settings)."""
    try:
        import streamlit as st

        from labseq import ui

        out = {}
        for k in list(st.session_state.keys()):
            if not isinstance(k, str) or k.startswith(SKIP_WIDGETS) or ui._READ_ONLY.search(k):
                continue
            v = st.session_state[k]
            if isinstance(v, (str, int, float, bool)) or (isinstance(v, (list, tuple)) and len(v) < 200 and all(
                    isinstance(x, (str, int, float, bool)) for x in v)):
                out[k] = v
        return out
    except Exception:  # noqa: BLE001 - outside a Streamlit run (tests, scripts)
        return {}


def _summary(obj: Any) -> str:
    """One line on the outcome, for any result type."""
    try:
        if hasattr(obj, "summary") and callable(obj.summary):
            s = obj.summary()
            if isinstance(s, dict) and {"up", "down"} <= set(s):
                return f"{s['up']:,} up, {s['down']:,} down"
        t = obj.get("table") if isinstance(obj, dict) else getattr(obj, "table", None)
        if t is not None and hasattr(t, "columns") and len(t):
            for col in ("padj", "fdr", "FDR", "p_adj"):
                if col in t.columns:
                    sig = int((t[col] < 0.05).sum())
                    out = f"{sig:,} of {len(t):,} significant ({'FDR' if col.lower() == 'fdr' else 'adjusted p'} < 0.05)"
                    if "NES" in t.columns and sig:
                        s_ = t[t[col] < 0.05]
                        out += f": {int((s_['NES'] > 0).sum()):,} up, {int((s_['NES'] < 0).sum()):,} down"
                    return out
            return f"{len(t):,} rows"
        sizes = getattr(obj, "sizes", None)
        if sizes is not None and len(sizes):
            return f"{len(sizes)} modules"
    except Exception:  # noqa: BLE001 - a summary is a nicety
        return ""
    return ""


def _top(obj: Any, n: int = 5) -> list[str]:
    """The first few rows' names (top terms, factors, motifs), as shown on the result's page."""
    t = obj.get("table") if isinstance(obj, dict) else getattr(obj, "table", None)
    try:
        if t is not None and hasattr(t, "index") and len(t):
            for col in ("term", "name", "Term", "source", "motif"):
                if col in t.columns:
                    return [str(x) for x in t[col].head(n)]
            return [str(x) for x in t.index[:n]]
    except Exception:  # noqa: BLE001
        return []
    return []


def last_params(ws, kind: str, name: str) -> dict:
    """Settings of the latest history entry for result ``name`` of ``kind`` ({} if none)."""
    for e in reversed(entries(ws)):
        if e.get("kind") == kind and e.get("name") == name:
            return dict(e.get("params") or {})
    return {}


def record(ws, kind: str, name: str, obj: Any = None, summary: str = "", settings: dict | None = None) -> None:
    page = ws.ui.get("page_id", "")
    params = _params(obj)
    if settings:
        params = {**params, **{k: v for k, v in settings.items() if v is not None}}
    log = getattr(obj, "log", None)
    entries(ws).append({"time": datetime.now(), "kind": kind, "name": name, "page": page, "assay": ws.assay,
                        "params": params, "widgets": _widgets(), "summary": summary or _summary(obj),
                        "top": _top(obj) if kind.split("@")[0] not in ("de", "cde", "scde", "scscore") else [],
                        "log": [str(x) for x in log][:40] if isinstance(log, (list, tuple)) else [],
                        "excluded": sorted(getattr(ws, "excluded", set()))})
    del entries(ws)[:-500]


KINDS = {"de": "Differential expression", "cde": "Differential peaks", "cfc": "Fold changes (not tested)", "gsea": "GSEA", "ora": "Over-representation",
         "activity": "TF & pathway activity", "promoter_motifs": "Motifs in promoters", "modules": "WGCNA modules",
         "scores": "Gene set scores", "great": "GREAT", "motifs": "Motif enrichment", "batch": "Batch correction",
         "genelists": "Gene list", "scde": "WT vs KO per cell type", "scscore": "Single-cell score"}


def readable(params: dict) -> dict[str, str]:
    """Settings as short text (lists joined, long values cut, empty ones left out)."""
    out = {}
    for k, v in params.items():
        if v is None or v == [] or v == "" or v == {}:
            continue
        if isinstance(v, (list, tuple)):
            txt = ", ".join(map(str, v[:12])) + (f" … (+{len(v) - 12})" if len(v) > 12 else "")
        elif isinstance(v, dict):
            txt = ", ".join(f"{a}: {b}" for a, b in list(v.items())[:8])
        elif isinstance(v, float):
            txt = f"{v:g}"
        else:
            txt = str(v)
        out[str(k).replace("_", " ")] = txt if len(txt) <= 160 else txt[:157] + "…"
    return out


def can_rerun(entry: dict) -> bool:
    return entry["kind"].split("@")[0] in RERUN and bool(entry.get("params"))


def rerun(ws, entry: dict) -> str:
    """Run the analysis again on the current data with the same settings. Returns the new result's name."""
    fn = RERUN[entry["kind"].split("@")[0]]
    return fn(ws, entry)


def _rerun_de(ws, entry: dict) -> str:
    from labseq.analysis.deseq import DESettings
    from labseq.modules.rnaseq_de import run_and_store

    names = {f.name for f in dataclasses.fields(DESettings)}
    s = DESettings(**{k: v for k, v in entry["params"].items() if k in names})
    if ws.counts is None:
        raise ValueError("No RNA-seq counts are loaded.")
    return run_and_store(ws, s)


def _rerun_cde(ws, entry: dict) -> str:
    from labseq import ui
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.core import chromatin as C

    dsid = entry["kind"].split("@", 1)[1]
    cd = ws.chrom.get(dsid)
    if cd is None or cd.counts is None:
        raise ValueError(f"The {dsid} dataset is not loaded (or has no peak counts).")
    names = {f.name for f in dataclasses.fields(DESettings)}
    s = DESettings(**{k: v for k, v in entry["params"].items() if k in names})
    s.norm = C.norm_of(cd, s.norm)
    sf = C.size_factors(cd, s.norm)
    if sf is None and s.norm != "peaks":
        raise ValueError(f"This comparison was normalised by {'library size' if s.norm == 'library' else 'spike-in reads'}"
                         ", and those numbers are no longer in the dataset (Import page).")
    res = ui.long_task(f"DESeq2 on peaks: {s.name}", run_de, cd.counts, cd.samples, s, cd.peak_labels(),
                       estimate=20, size_factors=sf)
    res.label = entry["name"]
    ws.results.setdefault(f"cde@{dsid}", {})[res.label] = res
    record(ws, entry["kind"], res.label, res)
    return res.label


def _rerun_scde(ws, entry: dict) -> str:
    from labseq.analysis.deseq import DESettings
    from labseq.modules.sc_de import run_and_store

    dsid, p = entry["kind"].split("@", 1)[1], entry["params"]
    sd = ws.chrom.get(dsid)
    if sd is None:
        raise ValueError("The single-cell dataset of this run is not loaded.")
    ws.active["scrna"] = dsid
    names = {f.name for f in dataclasses.fields(DESettings)}
    s = DESettings(**{k: v for k, v in p.items() if k in names})
    return run_and_store(ws, sd, s, [t for t in p.get("celltypes") or sd.levels("celltype") if t in sd.levels("celltype")],
                         int(p.get("min_cells", 20)))


RERUN.update({"de": _rerun_de, "cde": _rerun_cde, "scde": _rerun_scde})


def table(ws):
    import pandas as pd

    rows = [{"When": e["time"].strftime("%d %b %H:%M"), "Analysis": KINDS.get(e["kind"].split("@")[0], e["kind"].split("@")[0]),
             "Dataset": e["kind"].split("@")[1] if "@" in e["kind"] else e.get("assay", ""),
             "Settings": "; ".join(f"{k} {v}" for k, v in list(readable(e.get("params", {})).items())[:4]),
             "Result": e["name"], "Outcome": e.get("summary", ""),
             "Samples left out": ", ".join(e.get("excluded", []))} for e in entries(ws)]
    return pd.DataFrame(rows)
