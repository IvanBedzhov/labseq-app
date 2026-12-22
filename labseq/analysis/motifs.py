"""Known-motif analysis with JASPAR: enrichment in peak sets (HOMER-style, against GC-matched background)
and chromVAR-style TF activity per sample."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

TAX_FOR_GENOME = {"human": "vertebrates", "mouse": "vertebrates", "rat": "vertebrates", "zebrafish": "vertebrates",
                  "yeast": "fungi", "fly": "insects", "worm": "nematodes", "arabidopsis": "plants"}
_CODE = np.full(256, 4, np.int8)
for _i, _b in enumerate("ACGT"):
    _CODE[ord(_b)] = _i
    _CODE[ord(_b.lower())] = _i


# --------------------------------------------------------------------------- motifs


@dataclass
class Motif:
    id: str
    name: str
    tax: str
    family: str
    counts: np.ndarray  # 4 x L (A, C, G, T)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.id})"

    def pwm(self, bg: np.ndarray | None = None, pseudo: float = 0.8) -> np.ndarray:
        """Log2-odds matrix L x 4."""
        bg = np.full(4, 0.25) if bg is None else bg
        c = self.counts + pseudo * bg[:, None]
        p = c / c.sum(axis=0, keepdims=True)
        return np.log2(p / bg[:, None]).T

    def consensus(self) -> str:
        return "".join("ACGT"[i] for i in self.counts.argmax(axis=0))


@lru_cache(maxsize=1)
def jaspar() -> tuple[str, list[Motif]]:
    from labseq.paths import data_dir

    d = json.loads(gzip.decompress((data_dir() / "jaspar_core.json.gz").read_bytes()))
    ms = [Motif(m["id"], m["name"], m["tax"], m.get("family", ""), np.array(m["m"], float)) for m in d["motifs"]]
    return d["release"], ms


def motifs_for(tax: str | None = None) -> list[Motif]:
    _, ms = jaspar()
    return [m for m in ms if tax in (None, "", "all") or m.tax == tax]


def read_meme(text: str) -> list[Motif]:
    """Motifs from a MEME-format file (user-supplied collections)."""
    out = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("MOTIF"):
            p = ln.split()
            mid, name = p[1], (p[2] if len(p) > 2 else p[1])
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("letter-probability"):
                i += 1
            i += 1
            rows = []
            while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("MOTIF", "URL")):
                try:
                    rows.append([float(x) for x in lines[i].split()[:4]])
                except ValueError:
                    break
                i += 1
            if rows:
                out.append(Motif(mid, name, "custom", "", np.array(rows).T * 100))
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- sequences


class Sequences:
    """Genome (or peak-region) sequences from a FASTA file (plain or .gz).

    Headers like ``chr1:100-600`` (bedtools getfasta) are treated as pieces of the genome, so a FASTA of
    regions can stand in for the whole genome (the bundled examples use this)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.seqs: dict[str, str] = {}
        self.pieces: dict[str, list[tuple[int, int, str]]] = {}
        opener = gzip.open if self.path.endswith(".gz") else open
        name, buf = None, []
        with opener(self.path, "rt") as f:
            for line in f:
                if line.startswith(">"):
                    if name is not None:
                        self._add(name, "".join(buf))
                    name, buf = line[1:].split()[0], []
                else:
                    buf.append(line.strip())
        if name is not None:
            self._add(name, "".join(buf))
        for v in self.pieces.values():
            v.sort()

    def _add(self, name: str, seq: str) -> None:
        import re

        m = re.match(r"^(.+):(\d+)-(\d+)$", name)
        if m and len(seq) == int(m.group(3)) - int(m.group(2)):
            self.pieces.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), seq))
        else:
            self.seqs[name] = seq

    @property
    def regions_only(self) -> bool:
        return not self.seqs

    def chrom_sizes(self) -> dict[str, int]:
        if self.seqs:
            return {k: len(v) for k, v in self.seqs.items()}
        return {k: max(e for _, e, _ in v) for k, v in self.pieces.items()}

    def fetch(self, chrom: str, start: int, end: int) -> str | None:
        if chrom in self.seqs:
            s = self.seqs[chrom]
            return s[max(0, start):end] if end <= len(s) else None
        for a, b, seq in self.pieces.get(chrom, []):
            if a <= start and end <= b:
                return seq[start - a:end - a]
        return None

    def random_regions(self, n: int, width: int, seed: int = 0) -> list[tuple[str, int, int]]:
        rng = np.random.default_rng(seed)
        if self.seqs:
            sizes = {k: len(v) for k, v in self.seqs.items() if len(v) > width * 2}
            names = list(sizes)
            w = np.array([sizes[k] for k in names], float)
            cs = rng.choice(len(names), size=n, p=w / w.sum())
            return [(names[c], int(s), int(s) + width) for c in cs
                    for s in [rng.integers(0, sizes[names[c]] - width)]]
        pieces = [(c, a, b) for c, v in self.pieces.items() for a, b, _ in v if b - a >= width]
        if not pieces:
            return []
        w = np.array([b - a - width + 1 for _, a, b in pieces], float)
        idx = rng.choice(len(pieces), size=n, p=w / w.sum())
        out = []
        for i in idx:
            c, a, b = pieces[i]
            s = int(rng.integers(a, b - width + 1))
            out.append((c, s, s + width))
        return out


def gc_content(seqs: list[str]) -> np.ndarray:
    out = np.zeros(len(seqs))
    for i, s in enumerate(seqs):
        u = s.upper()
        acgt = sum(u.count(b) for b in "ACGT")
        out[i] = (u.count("G") + u.count("C")) / acgt if acgt else np.nan
    return out


def region_sequences(src: Sequences, regions: pd.DataFrame, width: int | None = 200) -> tuple[list[str], list]:
    """Sequences centred on each region's summit/centre (``width`` bp, or the whole region if None)."""
    seqs, idx = [], []
    for i, r in regions.iterrows():
        if width:
            c = int(r["summit_pos"]) if "summit_pos" in r and pd.notna(r.get("summit_pos")) else (
                int(r["start"]) + int(r["end"])) // 2
            a, b = c - width // 2, c + width // 2
        else:
            a, b = int(r["start"]), int(r["end"])
        s = src.fetch(str(r["chrom"]), a, b)
        if s is None and width:  # region FASTAs: fall back to the region itself
            s = src.fetch(str(r["chrom"]), int(r["start"]), int(r["end"]))
        if s:
            seqs.append(s)
            idx.append(i)
    return seqs, idx


def matched_background(src: Sequences, fg: list[str], n_per: int = 2, width: int = 200, seed: int = 0,
                       exclude: pd.DataFrame | None = None) -> list[str]:
    """Random genomic sequences with the same GC distribution as ``fg`` (HOMER-style)."""
    gc = gc_content(fg)
    cand = src.random_regions(max(len(fg) * n_per * 6, 2000), width, seed)
    if exclude is not None and len(exclude):
        from labseq.analysis.peaks import overlaps

        cdf = pd.DataFrame(cand, columns=["chrom", "start", "end"])
        keep = ~overlaps(cdf, exclude)
        cand = [c for c, k in zip(cand, keep, strict=True) if k]
    cseq = [src.fetch(*c) for c in cand]
    cseq = [s for s in cseq if s and s.upper().count("N") < len(s) * 0.1]
    cgc = gc_content(cseq)
    bins = np.linspace(0, 1, 21)
    fb = np.clip(np.digitize(gc, bins) - 1, 0, 19)
    cb = np.clip(np.digitize(cgc, bins) - 1, 0, 19)
    rng = np.random.default_rng(seed)
    out = []
    for b in range(20):
        want = int((fb == b).sum()) * n_per
        pool = np.flatnonzero(cb == b)
        if want == 0:
            continue
        if len(pool) == 0:  # nearest GC bin with candidates
            near = np.argsort(np.abs(np.arange(20) - b))
            pool = next((np.flatnonzero(cb == nb) for nb in near if (cb == nb).any()), np.array([], int))
        if len(pool):
            pick = rng.choice(pool, size=want, replace=len(pool) < want)
            out += [cseq[i] for i in pick]
    return out


def match_gc(fg: list[str], pool: list[str], n_per: int = 2, seed: int = 0) -> list[str]:
    """The part of ``pool`` (each sequence at most once) with the GC distribution of ``fg``. Without this, any
    GC-rich motif looks enriched when, say, the gained peaks hold more promoters than the others. As many sequences
    as the pool allows while 95 % of the GC range of ``fg`` stays represented."""
    if not pool:
        return []
    bins = np.linspace(0, 1, 21)
    fb = np.clip(np.digitize(np.nan_to_num(gc_content(fg), nan=0.5), bins) - 1, 0, 19)
    pb = np.clip(np.digitize(np.nan_to_num(gc_content(pool), nan=0.5), bins) - 1, 0, 19)
    share = np.bincount(fb, minlength=20) / len(fg)
    have = np.bincount(pb, minlength=20)
    n = min(len(fg) * n_per, len(pool))
    while n > 20 and np.minimum(share * n, have).sum() < 0.95 * n:
        n = int(n * 0.95)
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for b in range(20):
        take = min(int(round(share[b] * n)), int(have[b]))
        if take:
            out += [pool[i] for i in rng.choice(np.flatnonzero(pb == b), size=take, replace=False)]
    return out


# --------------------------------------------------------------------------- scanning


def _encode(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate with an N spacer; returns codes and the start offset of each sequence."""
    joined = "N".join(seqs) + "N"
    codes = _CODE[np.frombuffer(joined.encode("ascii", "replace"), np.uint8)]
    lens = np.array([len(s) for s in seqs])
    starts = np.r_[0, np.cumsum(lens + 1)[:-1]]
    return codes, starts


def _scores(codes: np.ndarray, pwm: np.ndarray) -> np.ndarray:
    """Best of both strands' log-odds score at each position (positions running into N score -inf)."""
    w = pwm.shape[0]
    n = len(codes) - w + 1
    if n <= 0:
        return np.full(len(codes), -np.inf, np.float32)
    big = np.vstack([pwm.T, np.full(w, -1e4)]).astype(np.float32)  # 5 x w
    rc = big[[3, 2, 1, 0, 4]][:, ::-1]
    f = np.zeros(n, np.float32)
    r = np.zeros(n, np.float32)
    for j in range(w):
        c = codes[j:j + n]
        f += big[c, j]
        r += rc[c, j]
    out = np.full(len(codes), -np.inf, np.float32)
    out[:n] = np.maximum(f, r)
    return out


MATCH_P = 1e-4  # a match this good at one position of random DNA: the usual cut-off (FIMO)
STRICTNESS = {1e-3: "Loose (1 in 1,000)", 1e-4: "Standard (1 in 10,000)", 1e-5: "Strict (1 in 100,000)"}


def cut_text(cut: float) -> str:
    """The match cut-off in words."""
    return f"match p < {cut:g}" if cut < 0.5 else f"match ≥ {cut:.0%} of the best score"


@lru_cache(maxsize=20_000)
def _p_threshold(raw: bytes, w: int, p: float) -> float:
    """Lowest score that random DNA (equal bases) reaches at one position and strand with probability <= ``p``:
    the exact score distribution, in steps of 1/50 bit. Motifs too short to reach ``p`` need a perfect match."""
    pwm = np.frombuffer(raw).reshape(w, 4)
    step = 0.02
    q = np.round(pwm / step).astype(int)
    q0 = q.min(axis=1)
    dist = np.ones(1)
    for row, lo in zip(q, q0, strict=True):
        new = np.zeros(len(dist) + int(row.max() - lo))
        for v in row:
            new[v - lo:v - lo + len(dist)] += 0.25 * dist
        dist = new
    tail = np.cumsum(dist[::-1])[::-1]  # P(score >= s)
    k = int(np.argmax(tail <= p)) if (tail <= p).any() else len(tail) - 1
    # rounding: at most half a step per position, never above the best possible score
    return float(min((k + q0.sum()) * step, pwm.max(axis=1).sum() - 1e-4))


def score_cut(motif: Motif, cut: float = MATCH_P, bg: np.ndarray | None = None) -> float:
    """Lowest log-odds score that counts as a match. ``cut`` below 0.5: probability by chance per position (the same
    strictness for every motif); otherwise a share of the motif's score range (long, vague motifs then match
    almost everywhere)."""
    pwm = motif.pwm(bg)
    if cut < 0.5:
        return _p_threshold(np.ascontiguousarray(pwm, dtype=float).tobytes(), len(pwm), float(cut))
    lo, hi = pwm.min(axis=1).sum(), pwm.max(axis=1).sum()
    return float(lo + cut * (hi - lo))


def cut_of(settings: dict) -> float:
    """The match cut-off of a stored result (results from before 0.10.1 used a share of the best score)."""
    return float(settings.get("cut", settings.get("min_rel", 0.85)))


def best_hits(seqs: list[str], motifs: list[Motif], cut: float = MATCH_P, bg: np.ndarray | None = None,
              progress=None) -> np.ndarray:
    """sequences x motifs: does the sequence contain a match (see :func:`score_cut`)?"""
    codes, starts = _encode(seqs)
    hits = np.zeros((len(seqs), len(motifs)), bool)
    for k, m in enumerate(motifs):
        pwm = m.pwm(bg)
        thr = score_cut(m, cut, bg)
        sc = _scores(codes, pwm)
        best = np.maximum.reduceat(sc, starts)
        hits[:, k] = best >= thr
        if progress is not None and k % 25 == 0:
            progress((k + 1) / len(motifs), f"motif {k + 1:,} of {len(motifs):,}")
    return hits


def motif_sites(src: Sequences, regions: pd.DataFrame, motif: Motif, cut: float = MATCH_P,
                width: int | None = None, max_regions: int = 20000) -> pd.DataFrame:
    """Every match of ``motif`` in the regions: chrom, start, end, score (0-1 of the motif's range), the region
    and the offset of the site's centre from the region's centre/summit (for positional plots)."""
    # region names can repeat (e.g. one row per summit): rows are looked up by position
    names = regions.index[:max_regions]
    reg = regions.head(max_regions).reset_index(drop=True)
    seqs, idx = region_sequences(src, reg, width)
    if not seqs:
        return pd.DataFrame(columns=["chrom", "start", "end", "score", "region", "offset"])
    codes, starts = _encode(seqs)
    pwm = motif.pwm()
    w = pwm.shape[0]
    lo, hi = pwm.min(axis=1).sum(), pwm.max(axis=1).sum()
    sc = _scores(codes, pwm)
    rel = (sc - lo) / (hi - lo)
    pos = np.flatnonzero(sc >= score_cut(motif, cut))
    which = np.searchsorted(starts, pos, side="right") - 1
    rows = []
    for p_, k in zip(pos, which, strict=True):
        off = int(p_ - starts[k])
        if off + w > len(seqs[k]):
            continue
        r = reg.loc[idx[k]]
        if width:
            c = int(r["summit_pos"]) if "summit_pos" in r and pd.notna(r.get("summit_pos")) else (
                int(r["start"]) + int(r["end"])) // 2
            a = c - width // 2
        else:
            a = int(r["start"])
            c = (int(r["start"]) + int(r["end"])) // 2
        st_ = a + off
        rows.append((str(r["chrom"]), st_, st_ + w, float(rel[p_]), names[idx[k]], st_ + w // 2 - c))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "score", "region", "offset"])


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.clip(q, 0, 1)
    return out


def enrichment(fg_hits: np.ndarray, bg_hits: np.ndarray, motifs: list[Motif]) -> pd.DataFrame:
    """One-sided Fisher's exact test per motif: more target than background sequences with a match."""
    from scipy.stats import hypergeom

    a = fg_hits.sum(axis=0)
    b = bg_hits.sum(axis=0)
    n_fg, n_bg = fg_hits.shape[0], bg_hits.shape[0]
    total = a + b
    p = hypergeom.sf(a - 1, n_fg + n_bg, total, n_fg)
    pf = (a + 0.5) / (n_fg + 1)
    pb = (b + 0.5) / (n_bg + 1)
    df = pd.DataFrame({
        "motif": [m.name for m in motifs], "id": [m.id for m in motifs], "family": [m.family for m in motifs],
        "consensus": [m.consensus() for m in motifs],
        "pct_target": 100 * a / max(n_fg, 1), "pct_background": 100 * b / max(n_bg, 1),
        "fold": pf / pb, "pvalue": p,
    })
    df["log2_fold"] = np.log2(df["fold"])
    df["padj"] = bh(df["pvalue"].to_numpy())
    df["neg_log10_p"] = -np.log10(df["pvalue"].clip(lower=1e-300))
    df.index = [m.label for m in motifs]
    df.index.name = "motif_label"
    return df.sort_values(["pvalue", "fold"], ascending=[True, False])


@dataclass
class MotifResult:
    name: str
    table: pd.DataFrame
    n_target: int
    n_background: int
    settings: dict


def motif_enrichment(src: Sequences, regions: pd.DataFrame, motifs: list[Motif], width: int = 200,
                     background: pd.DataFrame | None = None, n_bg: int = 2, cut: float = MATCH_P,
                     max_regions: int = 2000, seed: int = 0, name: str = "", progress=None) -> MotifResult:
    """Known-motif enrichment in ``regions`` vs ``background`` regions (e.g. all consensus peaks) or,
    without one, GC-matched random genomic sequences."""
    reg = regions.sample(max_regions, random_state=seed) if len(regions) > max_regions else regions
    fg, _ = region_sequences(src, reg, width)
    if not fg:
        raise ValueError("No sequences found for these regions in the genome FASTA (check chromosome names).")
    if background is not None and len(background):
        bgr = background.drop(index=regions.index, errors="ignore")
        if len(bgr) > max_regions * n_bg * 5:
            bgr = bgr.sample(max_regions * n_bg * 5, random_state=seed + 1)
        bgs, _ = region_sequences(src, bgr, width)
        bgs = match_gc(fg, bgs, n_bg, seed)
        how = "the other peaks with the same GC content"
    else:
        bgs = matched_background(src, fg, n_bg, width or 200, seed, exclude=regions)
        how = "GC-matched random genomic regions"
    if not bgs:
        raise ValueError("No background sequences could be made.")

    def prog(f, t):
        if progress is not None:
            progress(0.05 + 0.9 * f, t)

    gc = [float(np.nanmean(gc_content(x))) for x in (fg, bgs)]
    allh = best_hits(fg + bgs, motifs, cut, progress=prog)
    t = enrichment(allh[:len(fg)], allh[len(fg):], motifs)
    return MotifResult(name, t, len(fg), len(bgs), {"width": width, "background": how, "cut": cut,
                                                     "motifs": len(motifs), "gc": gc})


# --------------------------------------------------------------------------- chromVAR-style activity


@dataclass
class ActivityResult:
    z: pd.DataFrame  # motifs x samples (deviation z-scores)
    deviations: pd.DataFrame  # motifs x samples (bias-corrected deviations)
    variability: pd.Series  # sd of z across samples
    n_peaks: pd.Series  # peaks with a match per motif


def chromvar(counts: pd.DataFrame, peak_seqs: list[str], hits: np.ndarray, motifs: list[Motif],
             n_bg: int = 50, seed: int = 0) -> ActivityResult:
    """chromVAR deviations (Schep et al. 2017): for each motif and sample, accessibility of peaks with the
    motif relative to expectation, corrected with background peak sets matched on GC and mean accessibility."""
    x = counts.to_numpy(float)
    total = x.sum()
    expect = np.outer(x.sum(axis=1) / total, x.sum(axis=0))  # peaks x samples
    m = hits.astype(float)  # peaks x motifs
    obs = m.T @ x
    exp = m.T @ expect
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (obs - exp) / exp
    gc = gc_content(peak_seqs)
    gc = np.where(np.isnan(gc), np.nanmean(gc), gc)
    inten = np.log10(x.sum(axis=1) + 1)
    rng = np.random.default_rng(seed)
    # bin peaks on GC x intensity and permute within bins (background peaks share both)
    gb = pd.qcut(gc, 10, labels=False, duplicates="drop")
    ib = pd.qcut(inten, 10, labels=False, duplicates="drop")
    key = np.asarray(gb) * 100 + np.asarray(ib)
    groups = [np.flatnonzero(key == k) for k in np.unique(key)]
    bg = np.zeros((n_bg, *raw.shape))
    for b in range(n_bg):
        perm = np.arange(len(x))
        for g in groups:
            perm[g] = rng.permutation(g)
        xb = x[perm]
        eb = expect[perm]
        with np.errstate(divide="ignore", invalid="ignore"):
            bg[b] = (m.T @ xb - m.T @ eb) / (m.T @ eb)
    import warnings

    with warnings.catch_warnings():  # motifs without any match give all-NaN backgrounds
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(bg, axis=0), np.nanstd(bg, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (raw - mu) / sd
    names = [m_.label for m_ in motifs]
    zdf = pd.DataFrame(z, index=names, columns=counts.columns)
    ddf = pd.DataFrame(raw - mu, index=names, columns=counts.columns)
    npk = pd.Series(hits.sum(axis=0), index=names)
    ok = npk >= 10
    zdf, ddf, npk = zdf[ok], ddf[ok], npk[ok]
    return ActivityResult(zdf, ddf, zdf.std(axis=1).sort_values(ascending=False), npk)


def differential_activity(res: ActivityResult, groups: pd.Series, ref: str, target: str) -> pd.DataFrame:
    """Welch t-test of deviation z-scores, target vs reference group."""
    from scipy.stats import ttest_ind

    a = [s for s in res.z.columns if groups.get(s) == target]
    b = [s for s in res.z.columns if groups.get(s) == ref]
    za, zb = res.z[a].to_numpy(), res.z[b].to_numpy()
    diff = za.mean(axis=1) - zb.mean(axis=1)
    if len(a) >= 2 and len(b) >= 2:
        p = ttest_ind(za, zb, axis=1, equal_var=False).pvalue
    else:
        p = np.full(len(diff), np.nan)
    df = pd.DataFrame({"motif": [i.rsplit(" (", 1)[0] for i in res.z.index], "difference": diff,
                       "mean_" + target: za.mean(axis=1), "mean_" + ref: zb.mean(axis=1), "pvalue": p,
                       "peaks_with_motif": res.n_peaks.to_numpy()}, index=res.z.index)
    df["padj"] = bh(np.nan_to_num(df["pvalue"].to_numpy(), nan=1.0))
    return df.sort_values("pvalue")


# --------------------------------------------------------------------------- motif similarity / families


def _col_profile(m: Motif) -> np.ndarray:
    p = (m.counts + 0.01) / (m.counts + 0.01).sum(axis=0, keepdims=True)
    return p.T  # L x 4


def motif_similarity(a: Motif, b: Motif, min_overlap: int = 5) -> float:
    """Best average column Pearson correlation of two motifs over all offsets and both strands (0-1)."""
    pa = _col_profile(a)
    best = 0.0
    for pb in (_col_profile(b), _col_profile(b)[::-1, ::-1]):  # forward and reverse complement
        la, lb = len(pa), len(pb)
        for off in range(-(lb - min_overlap), la - min_overlap + 1):
            i0, j0 = max(off, 0), max(-off, 0)
            n = min(la - i0, lb - j0)
            if n < min_overlap:
                continue
            x, y = pa[i0:i0 + n] - 0.25, pb[j0:j0 + n] - 0.25
            num = (x * y).sum(axis=1)
            den = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1)) + 1e-9
            # averaged over the shorter motif: a core motif inside a longer variant counts as the same family
            best = max(best, float((num / den).sum() / min(la, lb)))
    return max(best, 0.0)


def similarity_matrix(motifs: list[Motif]) -> pd.DataFrame:
    n = len(motifs)
    s = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            s[i, j] = s[j, i] = motif_similarity(motifs[i], motifs[j])
    labels = [m.label for m in motifs]
    return pd.DataFrame(s, index=labels, columns=labels)


def motif_clusters(sim: pd.DataFrame, threshold: float = 0.6) -> pd.Series:
    """Group similar motifs (average linkage on 1 - similarity): label -> cluster number (1, 2, ...)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    if len(sim) < 2:
        return pd.Series(1, index=sim.index)
    d = squareform(np.clip(1 - sim.to_numpy(), 0, None), checks=False)
    z = linkage(d, "average")
    return pd.Series(fcluster(z, 1 - threshold, "distance"), index=sim.index)


def collapse_families(table: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """One row per group of similar motifs: the best motif, its p-value and the other members."""
    t = table.loc[table.index.intersection(clusters.index)].copy()
    t["cluster"] = clusters.reindex(t.index)
    rows = []
    for _c, g in t.sort_values("pvalue").groupby("cluster", sort=False):
        best = g.iloc[0]
        fams = [f for f in g["family"].dropna().unique() if f]
        rows.append({"best_motif": best["motif"], "family": "; ".join(fams[:3]), "n_motifs": len(g),
                     "members": ", ".join(g["motif"].astype(str).tolist()[:12]), "fold": best["fold"],
                     "padj": best["padj"], "pct_target": best["pct_target"]})
    return pd.DataFrame(rows).sort_values("padj").reset_index(drop=True)
