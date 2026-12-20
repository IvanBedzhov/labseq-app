"""Sample sheet checker: catches typos in group names, missing replicates and unbalanced designs before they
silently change an analysis."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

SKIP = {"sample", "replicate", "rep", "fastq_1", "fastq_2", "fastq", "file", "path", "control", "bam", "bigwig",
        "peaks", "strandedness", "antibody"}


@dataclass
class Issue:
    level: str  # "error" (analysis will be wrong / impossible), "warning" (check), "info"
    column: str
    text: str


def _norm(v: str) -> str:
    return "".join(ch for ch in v.lower() if ch.isalnum())


def similar_names(values: list[str], cutoff: float = 0.85) -> list[tuple[str, str]]:
    """Pairs of different spellings that are probably the same group (case, spaces, one letter off)."""
    vals = sorted({str(v) for v in values if str(v) not in ("", "nan")})
    pairs = []
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            na, nb = _norm(a), _norm(b)
            if na == nb:
                pairs.append((a, b))
                continue
            if min(len(na), len(nb)) < 3:
                continue
            # rep1 / rep2, KO1 / KO2 and dose series differ in a digit on purpose
            if (any(c.isdigit() for c in na) and any(c.isdigit() for c in nb)
                    and [c for c in na if not c.isdigit()] == [c for c in nb if not c.isdigit()]):
                continue
            if SequenceMatcher(None, na, nb).ratio() >= cutoff:
                pairs.append((a, b))
    return pairs


def check(samples: pd.DataFrame, data_samples: list[str] | None = None, factors: list[str] | None = None,
          min_reps: int = 2) -> list[Issue]:
    """Problems in a sample sheet (rows = samples). ``data_samples``: sample names in the data files."""
    out: list[Issue] = []
    if samples is None or samples.empty:
        return [Issue("error", "", "The sample sheet is empty.")]
    idx = [str(i) for i in samples.index]
    dup = sorted({i for i in idx if idx.count(i) > 1})
    if dup:
        out.append(Issue("error", "sample", f"Sample names used twice: {', '.join(dup)}."))
    if data_samples is not None:
        ds = {str(s) for s in data_samples}
        miss = [i for i in idx if i not in ds]
        extra = sorted(ds - set(idx))
        if miss:
            out.append(Issue("warning", "sample", f"In the sheet but not in the data: {', '.join(miss[:10])}"
                             + (" …" if len(miss) > 10 else "") + "."))
        if extra:
            out.append(Issue("warning", "sample", f"In the data but not in the sheet (left out of comparisons): "
                             f"{', '.join(extra[:10])}" + (" …" if len(extra) > 10 else "") + "."))
    cols = factors or [c for c in samples.columns if str(c).lower() not in SKIP]
    groups = []
    for c in cols:
        v = samples[c].astype(str).str.strip()
        n_unique = v[(v != "") & (v != "nan")].nunique()
        if n_unique < 2 or n_unique == len(v):
            continue  # constant, or one value per sample (an ID column)
        groups.append(c)
        empty = int(((v == "") | (v == "nan")).sum())
        if empty:
            out.append(Issue("warning", c, f"{empty} sample(s) have no value in {c}."))
        raw = samples[c].astype(str)
        spaced = sorted({x for x in raw if x != x.strip()})
        if spaced:
            out.append(Issue("warning", c, f"Values with extra spaces in {c}: "
                             + ", ".join(f"'{x}'" for x in spaced[:5]) + ". They count as different groups."))
        for a, b in similar_names(list(v)):
            na, nb = int((v == a).sum()), int((v == b).sum())
            out.append(Issue("warning", c, f"'{a}' ({na}) and '{b}' ({nb}) in {c} look like the same group "
                             "spelled differently. If so, correct one of them."))
        sizes = v[(v != "") & (v != "nan")].value_counts()
        small = sizes[sizes < min_reps]
        if len(small):
            out.append(Issue("error" if (sizes < 2).any() else "warning", c,
                             f"{', '.join(f'{k} ({n})' for k, n in small.items())} in {c}: fewer than {min_reps} "
                             "replicates. Without replicates the variation within a group cannot be estimated, "
                             "so tests involving this group are unreliable or impossible."))
        if len(sizes) >= 2 and sizes.max() >= 3 * sizes.min():
            out.append(Issue("info", c, f"Unbalanced groups in {c} ({', '.join(f'{k}: {n}' for k, n in sizes.items())}"
                             "). Tests still work, but power is set by the smaller group."))
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            va, vb = samples[a].astype(str), samples[b].astype(str)
            tab = pd.crosstab(va, vb)
            if tab.shape[0] > 1 and tab.shape[1] > 1:
                if (tab.gt(0).sum(axis=1) == 1).all() and (tab.gt(0).sum(axis=0) == 1).all():
                    out.append(Issue("warning", f"{a} / {b}", f"{a} and {b} are confounded: each {a} occurs with one "
                                     f"{b} only, so their effects cannot be separated (e.g. a batch that holds one "
                                     "group)."))
                elif (tab == 0).any().any() and "batch" in f"{a}{b}".lower():
                    out.append(Issue("info", f"{a} / {b}", f"Not every combination of {a} and {b} has samples; "
                                         "batch correction and interaction tests have less to work with."))
    return out


def ok(issues: list[Issue]) -> bool:
    return not any(i.level == "error" for i in issues)
