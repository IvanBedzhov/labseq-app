"""External signal tracks (public ENCODE data, a collaborator's bigWig, a file from GEO) drawn over the user's own
regions in profile plots and heatmaps.

They are annotation only: never used for sorting, clustering or any statistic, and always on their own colour
scale, because a fold-change track from another lab is not comparable in magnitude with the user's CPM tracks.
The genome build must match: a track from another build would put the signal in the wrong places."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

NOTE = "external, not comparable in magnitude"
SIGNAL_TYPES = ["Fold change (FC)", "CPM / RPGC (normalised coverage)", "Signal p-value", "Raw coverage", "Other"]
# chr1 length of each build: tells builds apart when a track does not say which one it is
CHR1 = {195471971: "mm10", 195154279: "mm39", 248956422: "hg38", 249250621: "hg19", 230218: "sacCer3"}
ASSEMBLY_TO_BUILD = {"GRCh38": "hg38", "hg38": "hg38", "hg19": "hg19", "GRCh37": "hg19", "mm10": "mm10",
                     "GRCm38": "mm10", "mm39": "mm39", "GRCm39": "mm39", "sacCer3": "sacCer3"}


@dataclass
class Check:
    ok: bool
    note: str
    build: str | None = None


def source(track: dict) -> str:
    return str(track.get("path") or track.get("url") or "")


def is_signal(track: dict) -> bool:
    """A bigWig the matrix can read (bedGraph tracks are shown in the browser only)."""
    src = source(track).lower().split("?")[0]
    return track.get("type") == "wig" and src.endswith((".bw", ".bigwig"))


def guess_type(text: str) -> str:
    t = (text or "").lower()
    if "fold" in t or re.search(r"\bfc\b|_fc|fe\b", t):
        return SIGNAL_TYPES[0]
    if any(w in t for w in ("cpm", "rpgc", "rpkm", "bpm", "normali")):
        return SIGNAL_TYPES[1]
    if "p-value" in t or "pval" in t:
        return SIGNAL_TYPES[2]
    return SIGNAL_TYPES[4]


def short_type(signal_type: str) -> str:
    return {SIGNAL_TYPES[0]: "FC", SIGNAL_TYPES[1]: "CPM", SIGNAL_TYPES[2]: "p-value",
            SIGNAL_TYPES[3]: "coverage"}.get(signal_type, "signal")


def label(track: dict) -> str:
    """Panel title: name · cell type · signal type (external, not comparable in magnitude)."""
    meta = track.get("meta", {})
    bits = [track.get("name", "external")]
    if meta.get("cell"):
        bits.append(str(meta["cell"]))
    bits.append(short_type(meta.get("signal_type", "")))
    return " · ".join(bits) + f" ({NOTE})"


def _open(src: str):
    import pybigtools

    return pybigtools.open(src)


def check_build(track: dict, build: str | None, data_sizes: dict[str, int]) -> Check:
    """Same genome build as the user's data? Uses the build the track declares (ENCODE) and the chromosome
    lengths in the file (the length of chr1 differs between builds)."""
    from labseq.core import genomes as GN

    meta = track.get("meta", {})
    declared = ASSEMBLY_TO_BUILD.get(str(meta.get("assembly", "")), meta.get("assembly") or None)
    if declared and build and declared != build:
        return Check(False, f"'{track.get('name')}' is for {declared}, your data is {build}. Use a track for the "
                            "same genome build (or convert it with UCSC liftOver first).", declared)
    try:
        sizes = dict(_open(source(track)).chroms())
    except Exception as e:  # noqa: BLE001
        return Check(False, f"'{track.get('name')}' could not be opened ({e}). Is the file or address right, and "
                            "is it a bigWig?")
    names = GN.rename_to(list(sizes), list(data_sizes))  # data name -> track name
    shared = {d: t for d, t in names.items() if t in sizes and d in data_sizes}
    if not shared:
        return Check(False, f"'{track.get('name')}' has none of your data's chromosomes (it has e.g. "
                            f"{', '.join(list(sizes)[:4])}). It is probably for another organism or genome.")
    differ = [d for d, t in shared.items() if abs(int(sizes[t]) - int(data_sizes[d])) > 1000
              and int(data_sizes[d]) > 1_000_000]
    file_build = next((CHR1[n] for n in sizes.values() if n in CHR1), None)
    if differ and len(differ) >= max(1, len(shared) // 3):
        return Check(False, f"'{track.get('name')}' has other chromosome lengths than your data ("
                            f"{', '.join(differ[:3])}…), so it is from another genome build"
                     + (f" ({file_build})" if file_build else "") + ". Use a track for the same build.", file_build)
    return Check(True, "same genome build" + (f" ({file_build})" if file_build else ""), file_build or declared)


def matrix(track: dict, sm, data_sizes: dict[str, int], progress=None) -> np.ndarray:
    """Signal of ``track`` on exactly the rows and bins of the user's matrix ``sm`` (so the panels line up)."""
    from labseq.core import genomes as GN

    bw = _open(source(track))
    sizes = dict(bw.chroms())
    names = GN.rename_to(list(sizes), list(data_sizes))
    reg = sm.regions
    n_bins = next(iter(sm.values.values())).shape[1]
    out = np.zeros((len(reg), n_bins))
    strand = reg["strand"].to_numpy() if "strand" in reg.columns else np.array(["+"] * len(reg))
    st_, en = reg["start"].to_numpy().astype(int), reg["end"].to_numpy().astype(int)
    ref = getattr(sm, "ref_points", None)
    if ref is None or len(ref) != len(reg):
        ref = (st_ + en) // 2

    def vals(c, a, b, k):
        size = sizes.get(c)
        if size is None or b <= 0 or a >= size or k <= 0:
            return np.zeros(max(k, 0))
        a2, b2 = max(0, a), min(size, b)
        v = bw.values(c, a2, b2, bins=k, summary="mean", exact=False, fillna=0.0, uncovered=0.0)
        return np.nan_to_num(np.asarray(v, float))

    order = np.lexsort((ref, reg["chrom"].astype(str).to_numpy()))  # in file order: far fewer reads
    up, dn, bs = sm.upstream, sm.downstream, sm.bin_size
    nb_up, nb_dn = max(1, up // bs), max(1, dn // bs)
    for j, i in enumerate(order):
        c = names.get(str(reg["chrom"].iloc[i]), str(reg["chrom"].iloc[i]))
        if sm.mode == "scale-regions":
            nb_body = n_bins - nb_up - nb_dn
            if strand[i] == "-":
                row = np.concatenate([vals(c, en[i], en[i] + up, nb_up)[::-1],
                                      vals(c, st_[i], en[i], nb_body)[::-1], vals(c, st_[i] - dn, st_[i], nb_dn)[::-1]])
            else:
                row = np.concatenate([vals(c, st_[i] - up, st_[i], nb_up), vals(c, st_[i], en[i], nb_body),
                                      vals(c, en[i], en[i] + dn, nb_dn)])
        elif strand[i] == "-":
            row = vals(c, ref[i] - dn, ref[i] + up, n_bins)[::-1]
        else:
            row = vals(c, ref[i] - up, ref[i] + dn, n_bins)
        if len(row) == n_bins:
            out[i] = row
        if progress is not None and j % 250 == 0:
            progress(j / max(1, len(reg)), f"{track.get('name')}: {j:,} of {len(reg):,} regions")
    return out


def describe(tracks: list[dict]) -> pd.DataFrame:
    rows = []
    for t in tracks:
        m = t.get("meta", {})
        rows.append({"track": t.get("name"), "cell type": m.get("cell", ""), "signal": m.get("signal_type", ""),
                     "build": m.get("assembly", ""), "source": source(t)[:80]})
    return pd.DataFrame(rows)
