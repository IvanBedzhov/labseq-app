"""Signal from bigWig files: profiles and heatmaps around regions (deepTools computeMatrix-style),
TSS enrichment, signal-derived counts and genome-browser windows."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=64)
def _open(path: str):
    import pybigtools

    return pybigtools.open(path)


def chroms(path: str) -> dict[str, int]:
    return dict(_open(path).chroms())


def values(path: str, chrom: str, start: int, end: int, bins: int | None = None,
           missing: float = 0.0) -> np.ndarray:
    """Mean signal per bin. Positions the file leaves out, or beyond the chromosome, count as ``missing``: 0 for
    coverage (no reads there), NaN for methylation (no CpG there), which leaves them out of the mean."""
    gaps = np.isnan(missing)
    bw = _open(path)
    size = bw.chroms().get(chrom)
    n = bins or (end - start)
    if size is None or end <= 0 or start >= size:
        return np.full(n, missing)
    s, e = max(0, start), min(size, end)
    if bins is None:
        arr = np.asarray(bw.values(chrom, s, e, fillna=missing), float)
        out = np.full(end - start, missing)
        out[s - start:s - start + len(arr)] = arr
        return out
    if s == start and e == end:
        # bins only partly covered: without ``uncovered`` the mean would skip the positions that have no reads
        fill = {"fillna": missing} if gaps else {"fillna": 0.0, "uncovered": 0.0}
        v = np.asarray(bw.values(chrom, s, e, bins=bins, summary="mean", exact=False, **fill), float)
        return v if gaps else np.nan_to_num(v)
    # partly outside the chromosome: compute at base resolution of the clipped window, then bin
    full = values(path, chrom, start, end, missing=missing)
    edges = np.linspace(0, len(full), bins + 1).astype(int)
    return np.array([nanmean(full[a:b]) if b > a else missing for a, b in zip(edges[:-1], edges[1:], strict=True)])


def nanmean(a, axis: int | None = None):
    """Mean without the missing values; NaN (and no warning) where everything is missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


@dataclass
class SignalMatrix:
    """deepTools-style matrix: one row per region, ``bins`` columns spanning -upstream..+downstream
    (reference-point mode) or upstream | scaled body | downstream (scale-regions mode)."""

    values: dict[str, np.ndarray]  # sample -> regions x bins
    regions: pd.DataFrame
    upstream: int
    downstream: int
    bin_size: int
    mode: str = "reference-point"  # or scale-regions
    body_bins: int = 0
    labels: list[str] = field(default_factory=list)  # x-axis tick labels positions handled by plots

    @property
    def x(self) -> np.ndarray:
        n = next(iter(self.values.values())).shape[1]
        if self.mode == "scale-regions":
            return np.arange(n)
        return np.linspace(-self.upstream, self.downstream, n, endpoint=False) + self.bin_size / 2

    def profile(self, sample: str, rows: np.ndarray | None = None) -> np.ndarray:
        m = self.values[sample] if rows is None else self.values[sample][rows]
        return nanmean(m, axis=0) if len(m) else np.zeros(m.shape[1])


def compute_matrix(bigwigs: Mapping[str, str], regions: pd.DataFrame, upstream: int = 2000, downstream: int = 2000,
                   bin_size: int = 50, reference: str = "center", mode: str = "reference-point",
                   body_length: int = 3000, max_regions: int = 5000, progress=None, seed: int = 0,
                   missing: float = 0.0) -> SignalMatrix:
    """Signal around each region. ``reference``: center / start (TSS) / end / summit (strand-aware for genes).
    ``mode='scale-regions'`` scales each region body to ``body_length`` bp. ``missing``: see :func:`values`."""
    reg = regions
    if len(reg) > max_regions:
        reg = reg.sample(max_regions, random_state=seed)
    strand = reg["strand"].to_numpy() if "strand" in reg.columns else np.array(["+"] * len(reg))
    st = reg["start"].to_numpy().astype(int)
    en = reg["end"].to_numpy().astype(int)
    if reference == "start":
        ref = np.where(strand == "-", en - 1, st)
    elif reference == "end":
        ref = np.where(strand == "-", st, en - 1)
    elif reference == "summit" and "summit_pos" in reg.columns:
        ref = np.where(reg["summit_pos"].notna(), reg["summit_pos"], (st + en) // 2).astype(int)
    else:
        ref = (st + en) // 2
    out = {}
    nb_up, nb_dn = max(1, upstream // bin_size), max(1, downstream // bin_size)
    nb_body = max(1, body_length // bin_size)
    chroms_ = reg["chrom"].astype(str).to_numpy()
    total = len(bigwigs) * len(reg)

    def body_of(path, c, i):
        if en[i] - st[i] < nb_body:
            return np.full(nb_body, missing)
        return values(path, c, st[i], en[i], nb_body, missing)

    done = 0
    for name, path in bigwigs.items():
        avail = chroms(path)
        m = np.full((len(reg), nb_up + nb_dn + (nb_body if mode == "scale-regions" else 0)), missing)
        for i in range(len(reg)):
            c = chroms_[i]
            if c not in avail:
                continue
            if mode == "scale-regions":
                if strand[i] == "-":
                    up = values(path, c, en[i], en[i] + upstream, nb_up, missing)[::-1]
                    body = body_of(path, c, i)[::-1]
                    dn = values(path, c, st[i] - downstream, st[i], nb_dn, missing)[::-1]
                else:
                    up = values(path, c, st[i] - upstream, st[i], nb_up, missing)
                    body = body_of(path, c, i)
                    dn = values(path, c, en[i], en[i] + downstream, nb_dn, missing)
                m[i] = np.concatenate([up, body, dn])
            else:
                if strand[i] == "-":
                    v = values(path, c, ref[i] - downstream, ref[i] + upstream, nb_up + nb_dn, missing)[::-1]
                else:
                    v = values(path, c, ref[i] - upstream, ref[i] + downstream, nb_up + nb_dn, missing)
                m[i] = v
            done += 1
            if progress is not None and done % 500 == 0:
                progress(done / total, f"{name}: {i + 1:,} of {len(reg):,} regions")
        out[name] = m
    sm = SignalMatrix(out, reg, upstream, downstream, bin_size, mode, nb_body if mode == "scale-regions" else 0)
    sm.ref_points = np.asarray(ref, dtype=np.int64)  # so other tracks (external) can be read at the same places
    return sm


def kmeans_rows(sm: SignalMatrix, k: int, samples: list[str] | None = None, seed: int = 0) -> np.ndarray:
    """Cluster regions by their signal (all chosen samples side by side), like deepTools --kmeans."""
    from sklearn.cluster import KMeans

    names = samples or list(sm.values)
    x = np.hstack([sm.values[s] for s in names])
    x = np.log1p(np.clip(x, 0, None))
    if len(x) <= k:
        return np.arange(len(x))
    lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
    # order clusters by mean signal, strongest first
    order = np.argsort([-x[lab == i].mean() for i in range(k)])
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return remap[lab]


def tss_enrichment(bigwig: str, genes: pd.DataFrame, flank: int = 2000, n: int = 3000, seed: int = 0
                   ) -> tuple[float, np.ndarray]:
    """ENCODE-style TSS enrichment: signal at the TSS (±50 bp) over the signal at the ±(flank-100..flank)
    ends. Returns (score, profile per 10 bp from -flank to +flank)."""
    g = genes
    avail = chroms(bigwig)
    g = g[g["chrom"].isin(avail)]
    if len(g) > n:
        g = g.sample(n, random_state=seed)
    reg = pd.DataFrame({"chrom": g["chrom"], "start": g["tss"], "end": g["tss"] + 1, "strand": g["strand"]})
    sm = compute_matrix({"s": bigwig}, reg, flank, flank, 10, reference="start", max_regions=n)
    prof = sm.profile("s")
    edge = np.r_[prof[:10], prof[-10:]].mean()
    centre = prof[len(prof) // 2 - 5:len(prof) // 2 + 5].mean()
    score = float(centre / edge) if edge > 0 else float("nan")
    return score, prof


def counts_from_bigwig(bigwigs: Mapping[str, str], regions: pd.DataFrame, fragment: int = 200,
                       scale_to: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Approximate fragment counts per region from bigWig coverage: sum of coverage / fragment length.

    nf-core bigWigs are scaled to 1 million reads; pass ``scale_to`` (sample -> millions of reads) to get back
    to raw-like counts. Only used when no consensus count table is available."""
    out = {}
    for s, path in bigwigs.items():
        avail = chroms(path)
        v = np.zeros(len(regions))
        for i, (c, a, b) in enumerate(regions[["chrom", "start", "end"]].itertuples(index=False)):
            if c in avail and b > a:
                v[i] = values(path, c, int(a), int(b), 1)[0] * (b - a) / fragment
        if scale_to and s in scale_to:
            v = v * scale_to[s]
        out[s] = np.round(v).astype(int)
    return pd.DataFrame(out, index=regions.index)


def window(bigwigs: Mapping[str, str], chrom: str, start: int, end: int, bins: int = 600) -> pd.DataFrame:
    """Binned signal for a genome-browser window: columns = samples, index = bin start."""
    start, end = max(0, int(start)), int(end)
    bins = max(1, min(bins, end - start))
    data = {s: values(p, chrom, start, end, bins) for s, p in bigwigs.items()}
    idx = np.linspace(start, end, bins, endpoint=False).astype(int)
    return pd.DataFrame(data, index=idx)


def region_mean(bigwigs: Mapping[str, str], regions: pd.DataFrame) -> pd.DataFrame:
    """Mean signal per region and sample."""
    out = {}
    for s, path in bigwigs.items():
        avail = chroms(path)
        out[s] = [values(path, c, int(a), int(b), 1)[0] if c in avail and b > a else 0.0
                  for c, a, b in regions[["chrom", "start", "end"]].itertuples(index=False)]
    return pd.DataFrame(out, index=regions.index)
