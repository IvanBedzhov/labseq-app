"""Built-in genome browser (igv.js, offline): bigWig tracks coloured by group, peaks and differential peaks as
boxes, gene models, RNA-seq context, and a static figure of the same view for the Figure studio."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import ui
from labseq.analysis import signal as SG
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Genome browser"
UP, DOWN = "#c0392b", "#2c6fbb"


@lru_cache(maxsize=1)
def _component():
    import streamlit.components.v1 as components

    from labseq.paths import data_dir

    return components.declare_component("iblabseq_igv", path=str(data_dir() / "igv"))


def chrom_sizes(cd) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for p in cd.bigwigs.values():
        try:
            for c, n in SG.chroms(p).items():
                sizes[c] = max(sizes.get(c, 0), int(n))
        except Exception:  # noqa: BLE001 - unreadable file: skip
            continue
    if not sizes and cd.genes is not None:
        sizes = cd.genes.genes.groupby("chrom")["end"].max().astype(int).to_dict()
    if cd.consensus is not None:
        for c, n in cd.consensus.groupby("chrom")["end"].max().items():
            sizes[c] = max(sizes.get(c, 0), int(n) + 1000)
    return sizes


def parse_locus(text: str, cd, sizes: dict[str, int]) -> tuple[str, int, int] | None:
    t = text.strip().replace(",", "")
    m = re.match(r"^([^:\s]+):(\d+)-(\d+)$", t)
    if m and m.group(1) in sizes:
        a, b = int(m.group(2)), int(m.group(3))
        return m.group(1), max(0, min(a, b)), max(a, b)
    if cd.consensus is not None and t in cd.consensus.index:
        r = cd.consensus.loc[t]
        pad = max(2000, int(r["end"] - r["start"]))
        return str(r["chrom"]), max(0, int(r["start"]) - pad), int(r["end"]) + pad
    if cd.genes is not None:
        g = cd.genes.genes
        hit = g[(g["gene_name"].astype(str).str.upper() == t.upper()) | (g.index.astype(str).str.upper() == t.upper())]
        if len(hit):
            r = hit.iloc[0]
            pad = max(3000, int((r["end"] - r["start"]) * 0.3))
            return str(r["chrom"]), max(0, int(r["start"]) - pad), int(r["end"]) + pad
    return None


def _features_in(df: pd.DataFrame, chrom: str, start: int, end: int, limit: int = 3000) -> pd.DataFrame:
    sub = df[(df["chrom"].astype(str) == chrom) & (df["end"] > start) & (df["start"] < end)]
    return sub.head(limit)


def build_spec(ws, cd, chrom, start, end, samples, sets: dict[str, pd.DataFrame], diff, overlay, shared, sizes):
    width = end - start
    lo, hi = max(0, start - width), min(sizes.get(chrom, end + width), end + width)
    bins = int(min(3000, max(200, (hi - lo) // 10)))
    win = SG.window({s: cd.bigwigs[s] for s in samples}, chrom, lo, hi, bins) if samples else pd.DataFrame()
    step = (hi - lo) / max(1, bins)
    groups = cd.groups().to_dict()
    cols = CP._colors(samples, groups)
    ymax = float(win.loc[(win.index >= start) & (win.index <= end)].to_numpy().max()) if len(win) else 0
    tracks = []
    wigs = []
    for s in samples:
        v = win[s].to_numpy()
        nz = np.flatnonzero(v > 0)
        feats = [{"chr": chrom, "start": int(win.index[i]), "end": int(win.index[i] + step), "value": round(float(v[i]),
                                                                                                         3)}
                 for i in nz]
        t = {"name": f"{s}" + (f" ({groups.get(s)})" if groups.get(s) and groups.get(s) not in s else ""),
             "type": "wig", "features": feats, "color": cols[s], "height": 50}
        if shared and ymax > 0:
            t.update({"autoscale": False, "min": 0, "max": round(ymax * 1.05, 3)})
        else:
            t["autoscale"] = True
        wigs.append(t)
    if overlay and wigs:
        for w in wigs:
            w["color"] = w["color"]
        tracks.append({"name": "Signal (overlaid)", "type": "merged", "tracks": wigs, "height": 110,
                       **({"autoscale": False, "min": 0, "max": round(ymax * 1.05, 3)} if shared and ymax else {})})
    else:
        tracks += wigs
    if diff is not None:
        t = diff.table
        sig = t[(t["padj"] < diff.settings.alpha) & (t["log2FoldChange"].abs() >= diff.settings.lfc_threshold)]
        reg = cd.consensus.reindex(sig.index).dropna(subset=["chrom"])
        sub = _features_in(reg, chrom, lo, hi)
        feats = [{"chr": chrom, "start": int(r["start"]), "end": int(r["end"]), "name": f"{i} {sig.loc[i, 'log2FoldChange']:+.1f}",
                  "color": UP if sig.loc[i, "log2FoldChange"] > 0 else DOWN} for i, r in sub.iterrows()]
        tracks.append({"name": f"Differential: {diff.label} (red up, blue down)", "type": "annotation",
                       "displayMode": "EXPANDED", "features": feats, "height": 40})
    for name, reg in sets.items():
        sub = _features_in(reg, chrom, lo, hi)
        feats = [{"chr": chrom, "start": int(r["start"]), "end": int(r["end"]), "name": str(i)}
                 for i, r in sub.iterrows()]
        tracks.append({"name": name, "type": "annotation", "displayMode": "COLLAPSED", "features": feats,
                       "color": "#333333", "height": 30})
    if cd.genes is not None:
        g = cd.genes.genes
        gsub = g[(g["chrom"] == chrom) & (g["end"] > lo) & (g["start"] < hi)].head(400)
        ex = cd.genes.exons
        exsub = ex[ex["gene_id"].isin(gsub.index)]
        exg = {k_: v for k_, v in exsub.groupby("gene_id")}
        feats = []
        for gid, r in gsub.iterrows():
            e = exg.get(gid)
            exons = [] if e is None else [{"start": int(a), "end": int(b)} for a, b in
                                          e[["start", "end"]].drop_duplicates().sort_values("start").to_numpy()]
            feats.append({"chr": chrom, "start": int(r["start"]), "end": int(r["end"]), "name": str(r["gene_name"]),
                          "strand": r["strand"], **({"exons": exons} if exons else {})})
        tracks.append({"name": "Genes", "type": "annotation", "format": "refgene", "displayMode": "EXPANDED",
                       "features": feats, "color": "#1f3a93", "height": 70})
    loaded = {"chr": chrom, "start": int(lo), "end": int(hi), "view_start": int(start), "view_end": int(end)}
    spec = {"genome_id": cd.genome_name or "genome", "genome_name": cd.genome_name or "genome",
            "chrom_sizes": [[c, int(n)] for c, n in sizes.items()], "locus": f"{chrom}:{start + 1}-{end}",
            "tracks": tracks, "loaded": loaded}
    return spec, win


class ChromBrowser(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Genome browser: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        sizes = chrom_sizes(cd)
        if not sizes:
            st.info("The genome browser needs bigWigs, peaks or gene models to know the chromosomes.",
                    icon=":material/info:")
            return
        k = CU.key(ws, "gb")
        loc_key = f"{k}_locus"
        goto = st.session_state.pop("gb_goto", None)
        if goto:
            st.session_state[loc_key] = goto
        moved = st.session_state.get(f"{k}_igv")
        if moved and moved != st.session_state.get(f"{k}_last_moved"):
            st.session_state[f"{k}_last_moved"] = moved
            st.session_state[loc_key] = moved
        if loc_key not in st.session_state:
            st.session_state[loc_key] = self._default_locus(cd, sizes)
        c = st.columns([3, 2, 1, 1, 1])
        c[0].text_input("Go to (gene, peak or chr:start-end)", key=loc_key,
                        help="Type a gene name, a peak ID (peak_12) or coordinates. Click peaks in any table to jump "
                             "here.")
        names = sorted(cd.genes.genes["gene_name"].astype(str).unique()) if cd.genes is not None else []

        def _gene():
            g = st.session_state.get(f"{k}_gene")
            if g:
                st.session_state[loc_key] = g

        c[1].selectbox("Find a gene", names, index=None, key=f"{k}_gene", placeholder="Gene…", on_change=_gene)
        parsed = parse_locus(st.session_state[loc_key], cd, sizes)
        if parsed is None:
            st.warning("Not found. Use chr:start-end with a chromosome of these data, a gene name or a peak ID.",
                       icon=":material/info:")
            parsed = parse_locus(self._default_locus(cd, sizes), cd, sizes)
        chrom, start, end = parsed

        def shift(f: float, zoom: float = 1.0):
            w = end - start
            mid = (start + end) / 2 + f * w
            nw = w * zoom
            st.session_state[loc_key] = f"{chrom}:{max(0, int(mid - nw / 2))}-{int(mid + nw / 2)}"

        c[2].button("◀", key=f"{k}_left", on_click=shift, args=(-0.5,), width="stretch", help="Move left")
        c[3].button("▶", key=f"{k}_right", on_click=shift, args=(0.5,), width="stretch", help="Move right")
        c[4].button("Zoom out", key=f"{k}_out", on_click=shift, args=(0, 3.0), width="stretch")
        with st.expander("Tracks", icon=":material/tune:"):
            samples = st.multiselect("Signal (bigWigs)", list(cd.bigwigs), default=list(cd.bigwigs)[:8],
                                     key=f"{k}_samples")
            c = st.columns(3)
            overlay = c[0].toggle("Overlay the samples", False, key=f"{k}_overlay")
            shared = c[1].toggle("Same scale for all", True, key=f"{k}_shared",
                                 help="Conditions are directly comparable when tracks share the y-axis.")
            sets_all = CU.peak_sets(ws)
            dflt = [n for n in sets_all if n.startswith("Peaks of ")][:4] or [CU.ALL_PEAKS]
            show_sets = st.multiselect("Peak tracks", list(sets_all), default=[d for d in dflt if d in sets_all],
                                       key=f"{k}_sets")
            de_store = CU.store(ws, "cde")
            de_name = c[2].selectbox("Differential peaks", ["None", *de_store], index=1 if de_store else 0,
                                     key=f"{k}_de")
        diff = de_store.get(de_name) if de_name != "None" else None
        try:
            spec, win = build_spec(ws, cd, chrom, start, end, samples, {n: sets_all[n] for n in show_sets}, diff,
                                   overlay, shared, sizes)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not read this region: {e}", icon=":material/info:")
            return
        _component()(spec=spec, key=f"{k}_igv", default=None)
        st.caption("Drag to move, scroll or use + / − to zoom, click a feature for details. The camera icon at the "
                   "top right saves the view as SVG or PNG.")
        self._context(ws, cd, chrom, start, end, diff)
        with st.expander("Figure of this view (for the Figure studio and the report)", icon=":material/image:"):
            if samples:
                view = SG.window({s: cd.bigwigs[s] for s in samples}, chrom, start, end, 600)
                pk = {n: sets_all[n] for n in show_sets}
                groups = cd.groups().to_dict()
                title = f"{chrom}:{start:,}-{end:,}"
                ui.figure(ws, f"{k}_fig", CP.tracks(view, chrom, start, end, pk, cd.genes, groups, shared, title),
                          lambda: CP.s_tracks(view, chrom, start, end, pk, cd.genes, groups, shared, title),
                          section=SECTION, title=f"Tracks {title}")

    @staticmethod
    def _default_locus(cd, sizes) -> str:
        if cd.consensus is not None and len(cd.consensus):
            r = cd.consensus.iloc[len(cd.consensus) // 3]
            return f"{r['chrom']}:{max(0, int(r['start']) - 5000)}-{int(r['end']) + 5000}"
        c, n = next(iter(sizes.items()))
        return f"{c}:1-{min(n, 20000)}"

    @staticmethod
    def _context(ws, cd, chrom, start, end, diff) -> None:
        """Side card: genes in view with their RNA-seq change, peaks in view with their differential result."""
        cols = st.columns(2)
        if cd.genes is not None:
            g = cd.genes.genes
            gsub = g[(g["chrom"] == chrom) & (g["end"] > start) & (g["start"] < end)]
            if len(gsub):
                rows = []
                for _gid, r in gsub.head(15).iterrows():
                    row = {"gene": r["gene_name"], "strand": r["strand"]}
                    for name, res in list(ws.store("de").items())[:3]:  # RNA-seq results, matched by symbol
                        t = res.table
                        hit = t[t["gene_name"].astype(str).str.upper() == str(r["gene_name"]).upper()]
                        if len(hit):
                            row[f"RNA log2FC {name}"] = round(float(hit["log2FoldChange"].iloc[0]), 2)
                    rows.append(row)
                cols[0].markdown("**Genes in view**")
                cols[0].dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if cd.consensus is not None:
            c = cd.consensus
            psub = c[(c["chrom"] == chrom) & (c["end"] > start) & (c["start"] < end)]
            if len(psub):
                t = psub[["start", "end"] + [x for x in ("nearest_gene", "feature") if x in psub]].copy()
                if diff is not None:
                    t["log2FC"] = diff.table["log2FoldChange"].reindex(t.index).round(2)
                    t["padj"] = diff.table["padj"].reindex(t.index)
                cols[1].markdown(f"**Peaks in view** ({len(psub)})")
                cols[1].dataframe(t.head(30), width="stretch", column_config={
                    "padj": st.column_config.NumberColumn(format="%.2e")})
        if not ws.store("de"):
            st.caption("Load RNA-seq data and run a comparison to see each gene's expression change here.")


MODULE = ChromBrowser(
    id="chrom_browser",
    name="Genome browser",
    category="Annotation & signal",
    description="igv.js genome browser (offline): bigWig tracks by group, peaks, differential peaks and genes.",
    icon=":material/genetics:",
    requires=("chrom",),
    order=60,
    assays=CHROM_ASSAYS,
)
