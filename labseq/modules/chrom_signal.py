"""deepTools-style profile plots and heatmaps from bigWigs around TSSs, gene bodies or any peak set, with k-means
clusters that can be saved as peak sets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import ui
from labseq.analysis import signal as SG
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Signal profiles"
TSS = "Transcription start sites (all genes)"
BODIES = "Gene bodies (scaled)"


def _signal_type(meta: dict, name: str) -> str:
    """The track's signal type as one of the listed ones (a type set elsewhere, e.g. ENCODE's own wording, is
    matched by its words)."""
    from labseq.analysis import external as EX

    v = meta.get("signal_type")
    if v in EX.SIGNAL_TYPES:
        return v
    return EX.guess_type(f"{v or ''} {name}")


def external_picker(ws, cd, k: str) -> list[dict]:
    """External bigWigs (ENCODE, a file, a web address) to draw over the user's regions: annotation only."""
    from labseq.analysis import external as EX
    from labseq.modules.chrom_browser import chrom_sizes

    tracks = [t for t in cd.extra_tracks if EX.is_signal(t)]
    with st.expander("External tracks (public or other data, annotation only)", icon=":material/travel_explore:"):
        st.caption("Draw signal from outside your experiment (ENCODE, GEO, a collaborator) over your regions, e.g. "
                   "a public H3K27ac track over your ATAC peaks. Each external track gets its own purple colour "
                   "scale and is marked *external, not comparable in magnitude*. It is never used for sorting, "
                   "clustering or any statistic. The genome build must match your data.")
        src = ui.path_input("Add a bigWig: path or web address", f"{k}_ext_src", kind="file",
                            placeholder="/data/H3K27ac_liver.bigWig or https://…/ENCFF123ABC.bigWig",
                            drop_types=["bw", "bigwig", "bigWig"], prompt="bigWig file to add")
        c = st.columns([2, 2, 1], vertical_alignment="bottom")
        stype = c[0].selectbox("Signal type", EX.SIGNAL_TYPES, index=EX.SIGNAL_TYPES.index(EX.guess_type(src)),
                               key=f"{k}_ext_type")
        cell = c[1].text_input("Cell type / tissue", key=f"{k}_ext_cell", placeholder="e.g. liver, K562")
        if c[2].button("Add", key=f"{k}_ext_add", icon=":material/add:", width="stretch", disabled=not src.strip()):
            path = src.strip().strip('"')
            is_url = path.startswith(("http://", "https://"))
            if not is_url and not Path(path).expanduser().is_file():
                st.warning(f"File not found: {path}", icon=":material/info:")
            else:
                name = Path(path.split("?")[0]).name.rsplit(".", 1)[0]
                cfg = {"name": name, "format": "bigwig", "type": "wig", "color": "#5b3f8c", "height": 50,
                       "autoscale": True, "show": True,
                       "meta": {"signal_type": stype, "cell": cell.strip(), "source": "web" if is_url else "file"}}
                cfg["url" if is_url else "path"] = path if is_url else str(Path(path).expanduser())
                cd.extra_tracks.append(cfg)
                st.rerun()
        st.caption("Tracks added in the genome browser (Add tracks: file, web address or ENCODE) are listed here "
                   "too.")
        if not tracks:
            return []
        names = [t["name"] for t in tracks]
        chosen = st.multiselect("External tracks to draw over your regions", names, key=f"{k}_ext_pick",
                                help="Each one is added as a purple panel under the profile and beside the heatmap.")
        out = []
        sizes = chrom_sizes(cd)
        for t in tracks:
            if t["name"] not in chosen:
                continue
            meta = t.setdefault("meta", {})
            c = st.columns([3, 2, 2])
            c[0].markdown(f"**{t['name']}**  \n:gray[{EX.source(t)[:70]}]")
            meta["signal_type"] = c[1].selectbox("Signal type", EX.SIGNAL_TYPES,
                                                 index=EX.SIGNAL_TYPES.index(_signal_type(meta, t["name"])),
                                                 key=f"{k}_ext_t_{ui.slug(t['name'])}")
            meta["cell"] = c[2].text_input("Cell type / tissue", meta.get("cell", ""),
                                           key=f"{k}_ext_c_{ui.slug(t['name'])}")
            ck = (EX.source(t), cd.genome_build, tuple(sorted(sizes.items()))[:3])
            cache = ws.cache.setdefault("external_build_checks", {})
            if ck not in cache:
                with st.spinner(f"Checking the genome build of {t['name']}…"):
                    cache[ck] = EX.check_build(t, cd.genome_build, sizes)
            chk = cache[ck]
            if chk.ok:
                st.caption(f":material/check_circle: {t['name']}: {chk.note}.")
                out.append(t)
            else:
                ui.problem(chk.note, what=f"'{t['name']}' is not shown")
        return out


def with_externals(ws, cd, sm, tracks: list[dict], ck) -> tuple:
    """The user's matrix plus one matrix per external track on the same rows (read once, then cached)."""
    from dataclasses import replace

    from labseq.analysis import external as EX
    from labseq.modules.chrom_browser import chrom_sizes

    cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_external", {})
    sizes = chrom_sizes(cd)
    vals, labels = dict(sm.values), {}
    for t in tracks:
        key = (ck, EX.source(t))
        if key not in cache:
            remote = EX.source(t).startswith("http")
            try:
                cache[key] = ui.long_task(f"Reading external track {t['name']}"
                                          + (" over the internet" if remote else ""), EX.matrix, t, sm, sizes,
                                          estimate=60 if remote else 10)
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what=f"'{t['name']}' could not be read")
                continue
        name = f"{t['name']} [external]"
        vals[name] = cache[key]
        labels[name] = EX.label(t)
    out = replace(sm, values=vals)
    if hasattr(sm, "ref_points"):
        out.ref_points = sm.ref_points
    return out, labels


class ChromSignal(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Signal profiles and heatmaps: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        k = CU.key(ws, "sig")
        sets = CU.peak_sets(ws)
        options = list(sets) + ([TSS, BODIES] if cd.genes is not None else [])
        plot_area, box, side = ui.plot_with_settings(k)
        with box:
            where = st.selectbox("Regions", options, key=f"{k}_where",
                                 help="Any saved peak set (e.g. peaks gained in one group), all consensus peaks, "
                                      "or the genes' TSSs / bodies.")
            samples = st.multiselect("Samples (bigWigs)", list(cd.bigwigs), default=[
                s for s in cd.sample_names if s in cd.bigwigs] or list(cd.bigwigs)[:4], key=f"{k}_samples")
            c = ui.opt_cols(3, side)
            up = c[0].number_input("Upstream (bp)", 200, 20000, 2000, 500, key=f"{k}_up")
            dn = c[1].number_input("Downstream (bp)", 200, 20000, 2000, 500, key=f"{k}_dn")
            bs = c[2].number_input("Bin (bp)", 10, 1000, 50, 10, key=f"{k}_bs")
            c = ui.opt_cols(3, side)
            ref = c[0].selectbox("Centre on", ["center", "summit", "start", "end"], key=f"{k}_ref",
                                 disabled=where in (TSS, BODIES),
                                 help="Peak centre or summit; start / end follow the strand for genes.")
            kclu = c[1].number_input("k-means clusters", 0, 8, 0, key=f"{k}_k",
                                     help="Group regions with similar signal (deepTools --kmeans). 0 = none.")
            maxr = c[2].number_input("At most regions", 200, 30000, 5000, 500, key=f"{k}_max",
                                     help="A random subset above this, to keep it quick.")
            c = ui.opt_cols(3, side)
            by_group = c[0].toggle("Mean per group", False, key=f"{k}_bygroup",
                                   help="Profile and heatmap show one line / panel per group (the mean of its "
                                        "samples) instead of one per sample.")
            sort_opts = ["mean", "none"] + list(samples)
            sort_by = c[1].selectbox("Heatmap: sort regions by", sort_opts, key=f"{k}_sort",
                                     format_func=lambda v: {"mean": "Mean signal (all samples)",
                                                            "none": "Keep the regions' order"}.get(v, f"Signal in {v}"))
            pct = c[2].select_slider("Heatmap: colour max (percentile)", [90, 95, 98, 99, 99.5, 100], 98,
                                     key=f"{k}_pct", help="Signal above this percentile shows in the darkest colour.")
        externals = external_picker(ws, cd, k)
        if not samples:
            plot_area.info("Pick at least one sample with a bigWig.", icon=":material/info:")
            return
        if where == TSS:
            g = cd.genes.tss(True)
            regions = pd.DataFrame({"chrom": g["chrom"], "start": g["tss"], "end": g["tss"] + 1,
                                    "strand": g["strand"], "nearest_gene": g["gene_name"]})
            ref_pt, mode = "start", "reference-point"
        elif where == BODIES:
            g = cd.genes.tss(True)
            regions = pd.DataFrame({"chrom": g["chrom"], "start": g["start"], "end": g["end"], "strand": g["strand"],
                                    "nearest_gene": g["gene_name"]})
            ref_pt, mode = "start", "scale-regions"
        else:
            regions = sets[where]
            ref_pt, mode = ref, "reference-point"
        missing = set(regions["chrom"].astype(str).unique()) - set().union(
            *[set(SG.chroms(cd.bigwigs[s])) for s in samples])
        if missing and len(missing) == regions["chrom"].nunique():
            plot_area.info("None of these regions' chromosomes are in the bigWigs (e.g. 'chr1' vs '1'). Check that "
                           "the peaks, GTF and bigWigs use the same genome.", icon=":material/info:")
            return
        ck = ("chrom_sig", CU.dsid(ws), where, len(regions), tuple(samples), up, dn, bs, ref_pt, mode, maxr,
              cd.use_spikein)
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_signal", {})
        if ck not in cache:
            try:
                cache.clear()
                cache[ck] = ui.long_task("Reading signal from the bigWigs", SG.compute_matrix,
                                         {s: cd.bigwigs[s] for s in samples}, regions, int(up), int(dn), int(bs),
                                         ref_pt, mode, 3000, int(maxr), estimate=10)
            except Exception as e:  # noqa: BLE001
                plot_area.warning(f"Could not read the signal: {e}", icon=":material/info:")
                return
        sm = cache[ck]
        if cd.use_spikein and not getattr(sm, "_spiked", False):
            from labseq.core import chromatin as C

            for s_, f in C.signal_scale(cd).items():
                if s_ in sm.values:
                    sm.values[s_] = sm.values[s_] * f
            sm._spiked = True
            st.caption("Signal scaled by spike-in reads (Import page).")
        clusters = SG.kmeans_rows(sm, int(kclu), samples) if kclu and len(sm.regions) > kclu else None  # own data only
        ext_labels: dict[str, str] = {}
        if externals:
            sm, ext_labels = with_externals(ws, cd, sm, externals, ck)
        groups = cd.groups().to_dict()
        title = f"{where}" + (f" ({len(sm.regions):,} of {len(regions):,})" if len(sm.regions) < len(regions) else "")
        hsm, hpanels = CP.group_matrix(sm, samples, groups) if by_group else (sm, list(samples))
        if by_group and sort_by not in ("mean", "none"):
            sort_by = str(groups.get(sort_by, sort_by))  # a sample's group panel
        with plot_area:
            t1, t2 = st.tabs(["Profile", "Heatmap"])
            with t1:
                ui.figure(ws, f"{k}_prof", CP.profile_plot(sm, samples, clusters, groups, by_group, title,
                                                           external=ext_labels),
                          lambda: CP.s_profile_plot(sm, samples, clusters, groups, by_group, title,
                                                    external=ext_labels), section=SECTION,
                          title=f"Profile: {title}")
            with t2:
                ui.figure(ws, f"{k}_heat", CP.signal_heatmap(hsm, hpanels, clusters, None, title, external=ext_labels,
                                                             sort_by=sort_by, pct=pct),
                          lambda: CP.s_signal_heatmap(hsm, hpanels, clusters, None, title, external=ext_labels,
                                                      sort_by=sort_by, pct=pct),
                          section=SECTION,
                          title=f"Heatmap: {title}",
                          caption=("One panel per group (mean of its samples). " if by_group else "")
                          + ("Regions in their original order" if sort_by == "none" else
                             "Regions sorted by " + ("mean signal" if sort_by == "mean" else f"signal in {sort_by}"))
                          + (" within clusters" if clusters is not None else "")
                          + f"; colours up to the {pct:g}th percentile. Signal = coverage per million fragments as in "
                            "the bigWigs.")
        if clusters is not None:
            counts = pd.Series(clusters).value_counts().sort_index()
            st.write("**Clusters**: " + ", ".join(f"{i + 1}: {n:,} regions" for i, n in counts.items()))
            c = st.columns([2, 1])
            prefix = c[0].text_input("Save clusters as peak sets named", f"{where} cluster", key=f"{k}_clname")
            if c[1].button("Save clusters", key=f"{k}_clsave", icon=":material/bookmark_add:", width="stretch"):
                for i in sorted(counts.index):
                    CU.save_peak_set(ws, f"{prefix} {i + 1}", sm.regions[clusters == i], f"signal cluster {i + 1}")
                st.toast("Saved. Use them for motifs, GO or overlaps.", icon=":material/bookmark_added:")


MODULE = ChromSignal(
    id="chrom_signal",
    name="Signal plots",
    category="Annotation & signal",
    description="Profile plots and heatmaps of bigWig signal around TSSs, gene bodies or peak sets, with k-means.",
    icon=":material/stacked_line_chart:",
    requires=("chrom", "chrom_bigwig"),
    order=50,
    assays=CHROM_ASSAYS,
)
