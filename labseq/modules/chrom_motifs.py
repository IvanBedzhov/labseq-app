"""Known motifs (JASPAR) enriched in peak sets, and chromVAR-style TF activity per sample."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import plots as P
from labseq import resources as RS
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import motifs as MO
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Motifs"
TAX = {"vertebrates": "Vertebrates (human, mouse…)", "fungi": "Fungi (yeast)", "insects": "Insects (fly)",
       "nematodes": "Nematodes (worm)", "plants": "Plants", "urochordates": "Urochordates", "all": "All JASPAR CORE"}


def default_tax(cd) -> str:
    name = (cd.genome_name or "").lower()
    if "cerevisiae" in name or "yeast" in name or "r64" in name:
        return "fungi"
    if cd.consensus is not None and set(cd.consensus["chrom"].astype(str).unique()) & {"I", "II", "IV", "XVI"}:
        return "fungi"
    return "vertebrates"


@st.cache_resource(show_spinner="Reading the genome sequence…")
def _sequences(path: str):
    return MO.Sequences(path)


def match_bams(folder: str, samples: list[str]) -> dict[str, str]:
    """BAM files in ``folder`` (and its subfolders) whose file name contains a sample's name; the longest sample
    name wins, so 'WT_1' and 'WT_10' are told apart."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        return {}
    files = sorted(root.rglob("*.bam"))[:2000]
    out: dict[str, str] = {}
    for f in files:
        stem = f.name[:-4]
        hits = [s for s in samples if s == stem or stem.startswith(s + ".") or stem.startswith(s + "_")
                or stem.startswith(s + "-") or s in stem]
        if hits:
            best = max(hits, key=lambda s: (s == stem, len(s)))
            if best not in out or len(f.name) < len(Path(out[best]).name):
                out[best] = str(f)
    return out


class ChromMotifs(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Motifs and TF activity: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        if not cd.genome_fasta:
            ui.note("Motif analysis reads the DNA of the peaks: add the genome FASTA used by the pipeline on the "
                    "Import page (e.g. genome.fa from the nf-core reference).")
            return
        try:
            seqs = _sequences(cd.genome_fasta)
        except (OSError, ValueError) as e:
            st.info(f"The genome FASTA could not be read ({e}).", icon=":material/info:")
            return
        release, _ = MO.jaspar()
        c = st.columns([2, 3])
        tax = c[0].selectbox("Motif collection", list(TAX), index=list(TAX).index(default_tax(cd)),
                             format_func=TAX.get, key=CU.key(ws, "mo_tax"))
        motifs = MO.motifs_for(tax)
        c[1].caption(f"{release}: {len(motifs):,} motifs. JASPAR, CC BY 4.0.")
        names = ["Enriched motifs", "TF activity per sample (chromVAR)"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Enriched motifs"], ui.guarded("Enriched motifs"):
            self._enrichment(ws, cd, seqs, motifs, tax)
        with tabs["TF activity per sample (chromVAR)"], ui.guarded("TF activity per sample (chromVAR)"):
            self._chromvar(ws, cd, seqs, motifs, tax)

    def _enrichment(self, ws, cd, seqs, motifs, tax) -> None:
        k = CU.key(ws, "mo")
        saved = list(CU.store(ws, "peaksets"))
        with st.container(border=True):
            c = st.columns([3, 2])
            name, regions = CU.peak_set_picker(ws, f"{k}_set", "Peaks to test", default=saved[0] if saved else None,
                                               target=c[0])
            bg = c[1].selectbox("Compared with", ["GC-matched random genome regions", "All consensus peaks"],
                                key=f"{k}_bg", format_func=lambda n: CU.words(ws, n),
                                help=CU.words(ws, "All consensus peaks: what is special about these peaks among all "
                                                  "peaks (e.g. gained vs all); peaks with the same GC content are used, so that "
                                                  "GC-rich motifs don't win just because of promoters. Random genome sequence: what is enriched "
                                                  "in peaks in general."))
            c = st.columns(3)
            width = c[0].number_input("Width around the centre/summit (bp)", 50, 2000, 200, 50, key=f"{k}_w",
                                      help="HOMER uses 200 bp for transcription factors.")
            cut = c[1].selectbox("Match strictness", list(MO.STRICTNESS), 1, format_func=MO.STRICTNESS.get,
                                 key=f"{k}_cut", help="How often random DNA matches as well at one position. The same "
                                 "strictness holds for every motif, short or long.")
            mx = c[2].number_input(CU.words(ws, "At most peaks"), 100, 20000, 2000, 100, key=f"{k}_max")
            go = st.button("Find motifs", type="primary", key=f"{k}_go", icon=":material/play_arrow:",
                           disabled=regions is None)
        if go and regions is not None:
            if len(regions) < 20:
                st.info(CU.words(ws, f"'{name}' has only {len(regions)} peaks: too few for a meaningful motif test (at "
                                     "least 20, ideally hundreds)."), icon=":material/info:")
            else:
                background = cd.consensus if bg.startswith("All") and name != CU.ALL_PEAKS else None
                if bg.startswith("All") and name == CU.ALL_PEAKS:
                    st.caption(CU.words(ws, "All peaks against all peaks makes no sense: random genome sequence is used."))
                try:
                    res = ui.long_task("Scanning motifs", MO.motif_enrichment, seqs, regions, motifs, int(width),
                                       background, 2, float(cut), int(mx), 0, name, estimate=40)
                    res.settings["tax"] = tax
                    ws.put(ws.chrom_kind("motifs"), f"{name} ({tax})", res, settings={
                        "peaks": f"{CU.words(ws, name)} ({len(regions):,})", "compared with": bg, "width (bp)": int(width),
                        "match strictness": MO.cut_text(cut), "at most peaks": int(mx), "motif collection": tax,
                        "motifs": len(motifs)})
                    st.session_state[f"{k}_res"] = f"{name} ({tax})"
                except ValueError as e:
                    st.info(str(e), icon=":material/info:")
        store = CU.store(ws, "motifs")
        if not store:
            return
        if st.session_state.get(f"{k}_res") not in store:
            st.session_state[f"{k}_res"] = list(store)[-1]
        rn = st.selectbox("Result", list(store), key=f"{k}_res")
        res = store[rn]
        t = res.table
        sig = t[t["padj"] < 0.05]
        st.caption(f"{res.n_target:,} target sequences vs {res.n_background:,} background ({res.settings['background']}"
                   f", {res.settings['width']} bp, {MO.cut_text(MO.cut_of(res.settings))}). "
                   f"{len(sig)} motifs with adjusted p < 0.05.")
        by_label = {m.label: m for m in MO.motifs_for(None)}
        views = ["Dot plot", "Ranked with logos", "Volcano", "Across peak sets", "Position around summits",
                 "Similar motifs", "Footprints"]
        view = st.selectbox("Plot", views, key=f"{k}_view", width=360)
        with ui.guarded(view):
            self._motif_view(ws, cd, seqs, res, by_label, view, k)
        cols = ["motif", "id", "family", "consensus", "pct_target", "pct_background", "fold", "pvalue", "padj"]
        picked = ui.gene_table(t[cols], f"{k}_tbl", title="Motifs", search_cols=("motif", "family"), what="motifs",
                               show_label="Show the logo of the motifs I click", download_name=f"motifs {res.name}",
                               column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                              "padj": st.column_config.NumberColumn(format="%.2e"),
                                              "fold": st.column_config.NumberColumn(format="%.2f"),
                                              "pct_target": st.column_config.NumberColumn("% targets", format="%.1f"),
                                              "pct_background": st.column_config.NumberColumn("% background",
                                                                                              format="%.1f")})
        for lab in picked[:3]:
            m = by_label.get(lab)
            if m is not None:
                st.plotly_chart(CP.motif_logo(m.counts, lab), key=f"{k}_logo_{lab}", theme=None,
                                config={"displaylogo": False})
        st.caption("Enrichment is a one-sided Fisher's exact test of the share of sequences with a match "
                   "(HOMER-style known motifs). Many TFs of one family share a motif, so read the top hits as "
                   "families, not single proteins.")

    def _motif_view(self, ws, cd, seqs, res, by_label, view, k) -> None:
        t = res.table
        if view == "Dot plot":
            top = st.slider("Motifs shown", 5, 60, 20, key=f"{k}_top")
            show = t[t["fold"] > 1]
            ui.figure(ws, f"{k}_dots", CP.motif_dots(show, top, f"Motifs in {CU.words(ws, res.name)}"),
                      lambda: CP.s_motif_dots(show, top, f"Motifs in {CU.words(ws, res.name)}"), section=SECTION,
                      title=f"Motifs: {res.name}")
        elif view == "Ranked with logos":
            top = st.slider("Motifs shown", 5, 30, 12, key=f"{k}_rtop")
            logos = {lab: by_label[lab].counts for lab in t.index[:200] if lab in by_label}
            ui.figure(ws, f"{k}_ranked", CP.motif_ranked(t, logos, top, f"Top motifs in {CU.words(ws, res.name)}"),
                      lambda: CP.s_motif_ranked(t, logos, top, f"Top motifs in {CU.words(ws, res.name)}"), section=SECTION,
                      title=f"Ranked motifs: {res.name}")
        elif view == "Volcano":
            n = st.slider("Labelled motifs", 0, 40, 12, key=f"{k}_vlab")
            ui.figure(ws, f"{k}_volcano", CP.motif_volcano(t, n, title=f"Motifs in {CU.words(ws, res.name)}"),
                      lambda: CP.s_motif_volcano(t, n, title=f"Motifs in {CU.words(ws, res.name)}"), section=SECTION,
                      title=f"Motif volcano: {res.name}")
            st.caption("Right: more often in the peaks than in the background. Left: depleted.")
        elif view == "Across peak sets":
            self._across_sets(ws, k)
        elif view == "Position around summits":
            self._positions(ws, cd, seqs, res, by_label, k)
        elif view == "Similar motifs":
            self._families(ws, res, by_label, k)
        else:
            self._footprints(ws, cd, seqs, res, by_label, k)

    def _across_sets(self, ws, k) -> None:
        store = CU.store(ws, "motifs")
        if len(store) < 2:
            st.info(CU.words(ws, "Run the motif search on at least two peak sets (e.g. gained and lost peaks, or two "
                                 "comparisons) to compare them here."), icon=":material/info:")
            return
        pick = st.multiselect("Results to compare", list(store), default=list(store)[-4:], key=f"{k}_across")
        if len(pick) < 2:
            st.info("Pick at least two results.", icon=":material/info:")
            return
        c = st.columns(2)
        n = c[0].slider("Motifs (best in any set)", 5, 80, 25, key=f"{k}_across_n")
        val = c[1].radio("Colour by", ["log2 enrichment", "-log10 adjusted p"], horizontal=True, key=f"{k}_across_v")
        tabs_ = {p: store[p].table for p in pick}
        best = pd.concat([t_["pvalue"] for t_ in tabs_.values()], axis=1).min(axis=1).sort_values()
        rows = best.index[:n]
        col = "log2_fold" if val.startswith("log2") else "padj"
        m = pd.DataFrame({p: t_[col].reindex(rows) for p, t_ in tabs_.items()})
        if col == "padj":
            m = -np.log10(m.clip(lower=1e-300))
        star = pd.DataFrame({p: np.where(t_["padj"].reindex(rows) < 0.05, "*", "") for p, t_ in tabs_.items()},
                            index=rows)
        m.index = [i.rsplit(" (", 1)[0] for i in m.index]
        star.index = m.index
        m = m[~m.index.duplicated()]
        star = star[~star.index.duplicated()]
        center = col == "log2_fold"
        title = CU.words(ws, "Motifs across peak sets")
        cbar = "log2 fold" if center else "-log10 padj"
        ui.figure(ws, f"{k}_across_heat",
                  P.matrix_heatmap(m, title, center, cbar, star, cluster_cols=True),
                  lambda: S.matrix_heatmap(m, title, center, cbar, star, cluster_cols=True),
                  section=SECTION, title=title)
        st.caption(CU.words(ws, "\\* adjusted p < 0.05 in that peak set."))

    def _positions(self, ws, cd, seqs, res, by_label, k) -> None:
        t = res.table
        regs = CU.peak_sets(ws)
        c = st.columns([3, 2, 1])
        mot = c[0].multiselect("Motifs", list(t.index[:100]), default=list(t.index[:2]), max_selections=6,
                               key=f"{k}_pos_m")
        set_name = c[1].selectbox(CU.words(ws, "Peaks"), list(regs), format_func=lambda n: CU.words(ws, n),
                                  index=list(regs).index(res.name) if res.name in regs else 0,
                                  key=f"{k}_pos_set")
        width = c[2].number_input("Window (bp)", 100, 2000, 400, 100, key=f"{k}_pos_w")
        regions = regs[set_name]
        if hasattr(regions, "table"):
            regions = regions.table
        if not mot or regions is None or not len(regions):
            ui.problem(CU.words(ws, "Pick at least one motif and a peak set."))
            return
        if "summit_pos" not in regions.columns:
            st.caption(CU.words(ws, "These peaks have no summit position: distances are measured from the peak centre."))
        offs = {}
        for lab in mot:
            m = by_label.get(lab)
            if m is None:
                continue
            sites = MO.motif_sites(seqs, regions, m, MO.cut_of(res.settings), int(width), 5000)
            offs[lab.rsplit(" (", 1)[0]] = sites["offset"].to_numpy()
        if not any(len(v) for v in offs.values()):
            ui.problem(CU.words(ws, "No matches of these motifs were found in the peaks. Try another motif, or a larger set of "
                                    "peaks."))
            return
        title = f"Motif position: {CU.words(ws, set_name)}"
        ui.figure(ws, f"{k}_pos", CP.motif_position(offs, int(width), 10, title),
                  lambda: CP.s_motif_position(offs, int(width), 10, title),
                  section=SECTION, title=title)
        st.caption("A sharp peak at 0 means the TF binds at the summit (it likely drives the peak); a flat line "
                   "means the motif is there by chance or binds elsewhere. " +
                   ", ".join(f"{n}: {len(v):,} matches" for n, v in offs.items()))

    def _families(self, ws, res, by_label, k) -> None:
        t = res.table
        c = st.columns(2)
        n = c[0].slider("Top motifs to group", 10, 80, 30, key=f"{k}_fam_n")
        thr = c[1].slider("Similarity to group together", 0.4, 0.95, 0.7, 0.05, key=f"{k}_fam_thr",
                          help="Motifs whose letters match at least this well (column correlation) count as one "
                               "family.")
        top = [lab for lab in t[t["fold"] > 1].index[:n] if lab in by_label]
        if len(top) < 3:
            ui.problem("Fewer than 3 motifs are enriched, so there is nothing to group. "
                       + CU.words(ws, "Run the search on more peaks to find more."))
            return
        sim = MO.similarity_matrix([by_label[x] for x in top])
        cl = MO.motif_clusters(sim, thr)
        fam = MO.collapse_families(t, cl)
        st.markdown(f"**{len(fam)} groups of similar motifs** among the top {len(top)}")
        st.dataframe(fam, hide_index=True, width="stretch",
                     column_config={"padj": st.column_config.NumberColumn(format="%.2e"),
                                    "fold": st.column_config.NumberColumn(format="%.2f"),
                                    "pct_target": st.column_config.NumberColumn("% targets", format="%.1f")})
        ui.table_download(fam, f"motif families {res.name}", f"{k}_fam_dl")
        m = sim.copy()
        m.index = [i.rsplit(" (", 1)[0] for i in m.index]
        m.columns = m.index
        ui.figure(ws, f"{k}_fam_heat",
                  P.matrix_heatmap(m, "Motif similarity", False, "similarity", None, cluster_cols=True),
                  lambda: S.matrix_heatmap(m, "Motif similarity", False, "similarity", None, cluster_cols=True),
                  section=SECTION, title=f"Motif similarity: {res.name}")
        st.caption("Many TFs of one family bind nearly the same DNA, so they light up together. Read each group as "
                   "one signal and check which family member is expressed (e.g. in your RNA-seq).")

    def _footprints(self, ws, cd, seqs, res, by_label, k) -> None:
        from labseq.analysis import bam as BA

        st.caption("A TF footprint: where a protein sits on DNA, Tn5 cannot cut, so insertions dip right at the "
                   "motif and rise just around it. Needs the reads themselves (indexed BAM files); best for "
                   "ATAC-seq with deep sequencing.")
        bams = {s_: p for s_, p in cd.bams.items() if s_ in cd.samples.index}
        with st.expander(f"BAM files ({len(bams)} of {len(cd.samples)} samples)", expanded=not bams,
                         icon=":material/folder_open:"):
            st.caption("Sorted, indexed BAM files (the .bai next to each). Pick a folder to match them to your "
                       "samples by name, or set each one.")
            folder = ui.path_input("Folder with the BAM files", f"{k}_bam_dir", kind="folder", drop=False,
                                   placeholder="/data/atac/bwa/merged_library", prompt="Folder with the BAM files")
            if st.button("Match BAM files to samples", key=f"{k}_bam_match", icon=":material/join_inner:",
                         disabled=not folder):
                found = match_bams(folder, list(cd.samples.index))
                if not found:
                    st.warning(f"No BAM file in {folder} matches a sample name.", icon=":material/info:")
                else:
                    cd.bams = {**cd.bams, **found}
                    for s_, p_ in found.items():
                        st.session_state[f"{k}_bam_{ui.slug(s_)}"] = p_
                    st.toast(f"Matched {len(found)} of {len(cd.samples)} samples.", icon=":material/check:")
                    st.rerun()
            for s_ in cd.samples.index:
                p_ = ui.path_input(f"{s_}", f"{k}_bam_{ui.slug(s_)}", kind="file", drop=False,
                                   value=cd.bams.get(s_, ""), placeholder="/path/to/sample.bam",
                                   prompt=f"BAM file for {s_}")
                if p_ != cd.bams.get(s_, ""):
                    if p_:
                        cd.bams[s_] = p_
                    else:
                        cd.bams.pop(s_, None)
                if p_ and not Path(p_).expanduser().is_file():
                    st.caption(f":orange[File not found: {p_}]")
            bams = {s_: p for s_, p in cd.bams.items() if s_ in cd.samples.index}
        if not bams:
            st.info("No BAM files are attached to this dataset, so footprints can't be computed. Add the "
                       "sorted, indexed BAM files (with .bai) above, or import an nf-core folder that has them.", icon=":material/info:")
            return
        missing = [s_ for s_, p in bams.items() if BA.index_path(p) is None]
        if missing:
            ui.problem("These BAM files have no index (.bai) next to them: " + ", ".join(missing) +
                       ". Create it with `samtools index file.bam`.")
            return
        t = res.table
        c = st.columns([3, 1, 1])
        lab = c[0].selectbox("Motif", list(t.index[:100]), key=f"{k}_fp_m")
        flank = c[1].number_input("Flank (bp)", 50, 300, 100, 25, key=f"{k}_fp_f")
        mx = c[2].number_input("At most sites", 200, 20000, 3000, 200, key=f"{k}_fp_n")
        regs = CU.peak_sets(ws)
        regions = regs.get(res.name, cd.consensus)
        if hasattr(regions, "table"):
            regions = regions.table
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_footprint", {})
        ck = (lab, res.name, int(flank), int(mx), tuple(sorted(bams.items())))
        if st.button("Compute footprint", type="primary", key=f"{k}_fp_go", icon=":material/play_arrow:"):
            m = by_label[lab]

            def job(progress=None):
                sites = MO.motif_sites(seqs, regions, m, MO.cut_of(res.settings), None, 20000)
                if sites.empty:
                    raise ValueError("No matches of this motif in the peaks.")
                sites = sites.sort_values("score", ascending=False)
                prof = BA.footprint(bams, sites, int(flank), int(mx), progress)
                return prof, len(sites.head(int(mx))), m.counts.shape[1]
            try:
                cache[ck] = ui.long_task("Counting Tn5 insertions", job, estimate=30)
            except (ValueError, OSError) as e:
                ui.problem(str(e))
        if ck not in cache:
            return
        prof, n_sites, w = cache[ck]
        groups = cd.groups()
        by_group: dict[str, list] = {}
        for s_, y in prof.items():
            by_group.setdefault(str(groups.get(s_, s_)), []).append(y)
        mean = {g: pd.concat(v, axis=1).mean(axis=1) for g, v in by_group.items()}
        show = st.radio("Lines", ["Group averages", "Each sample"], horizontal=True, key=f"{k}_fp_lines")
        data = mean if show == "Group averages" else prof
        name = lab.rsplit(" (", 1)[0]
        ui.figure(ws, f"{k}_fp", CP.footprint(data, w, f"{name} footprint ({n_sites:,} sites)"),
                  lambda: CP.s_footprint(data, w, f"{name} footprint ({n_sites:,} sites)"), section=SECTION,
                  title=f"Footprint: {name}")
        st.caption(":orange[●] Tn5 prefers some DNA sequences, and this plot is not corrected for that: a dip can come "
                   "from the motif's own sequence even where nothing is bound. The dip is convincing when it differs "
                   "between groups at the same sites, or is missing for this motif in closed chromatin.")
        st.caption("Values are insertions per site relative to the outer flanks. Shallow data (under ~50 million "
                   "reads) gives noisy footprints; compare groups rather than reading single samples.")

    def _chromvar(self, ws, cd, seqs, motifs, tax) -> None:
        k = CU.key(ws, "cv")
        if cd.counts is None or cd.consensus is None:
            ui.note("TF activity per sample needs read counts per peak: add the consensus count table or bigWig files on the Import page.")
            return
        if len(cd.counts) < 200:
            st.info(f"Only {len(cd.counts)} consensus peaks: chromVAR needs a few hundred or more to estimate "
                    "background peaks. Results below may be noisy.", icon=":material/info:")
        st.caption("chromVAR: for each motif, is the accessibility (or signal) of all peaks containing it higher or "
                   "lower in a sample than expected, compared with background peaks of the same GC content and "
                   "average signal? Gives one z-score per motif and sample. Best suited to ATAC-seq.")
        c = st.columns([1, 1, 2])
        width = c[0].number_input("Peak width (bp)", 100, 1000, 300, 50, key=f"{k}_w")
        nbg = c[1].number_input("Background iterations", 10, 200, 50, 10, key=f"{k}_bg")
        ck = (CU.dsid(ws), tax, int(width), int(nbg), len(cd.counts))
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_chromvar", {})
        if c[2].button("Compute TF activity", type="primary", key=f"{k}_go", icon=":material/play_arrow:"):
            def job(progress=None):
                peaks = cd.consensus.loc[cd.counts.index.intersection(cd.consensus.index)]
                s, idx = MO.region_sequences(seqs, peaks, int(width))
                if len(s) < 50:
                    raise ValueError("Fewer than 50 peak sequences were found in the genome FASTA.")
                hits = MO.best_hits(s, motifs, progress=progress)
                return MO.chromvar(cd.counts.loc[idx], s, hits, motifs, int(nbg))
            try:
                cache[ck] = ui.long_task("chromVAR deviations", job, estimate=60, memory_gb=RS.estimate_chromvar(
                    len(cd.counts), cd.counts.shape[1], len(motifs), int(nbg)))
            except ValueError as e:
                st.info(str(e), icon=":material/info:")
        res = cache.get(ck)
        if res is None:
            return
        if res.z.empty:
            st.info("No motif matched at least 10 peaks. Use a larger peak set.", icon=":material/info:")
            return
        samples = cd.samples
        ann = cd.factor_columns()[:1] or None
        views = ["Heatmap", "Variability", "Per TF by group", "Group comparison"]
        view = st.segmented_control("Plot", views, default=views[0], key=f"{k}_view") or views[0]
        if view == "Heatmap":
            c = st.columns([3, 2])
            n = c[0].slider("Most variable motifs", 10, max(11, min(150, len(res.z))), min(40, len(res.z)),
                            key=f"{k}_n")
            clus = c[1].toggle("Cluster samples too", value=True, key=f"{k}_clus",
                               help="Order samples by similarity of their TF activity instead of the sample sheet.")
            m = res.z.loc[res.variability.head(n).index]
            ui.figure(ws, f"{k}_heat",
                      P.matrix_heatmap(m, "TF activity (chromVAR z-scores)", True, "z", None, samples, ann,
                                       cluster_cols=clus),
                      lambda: S.matrix_heatmap(m, "TF activity (chromVAR z-scores)", True, "z", None, samples, ann,
                                               cluster_cols=clus),
                      section=SECTION, title="TF activity per sample")
            return
        if view == "Variability":
            n = st.slider("Labelled motifs", 0, 40, 10, key=f"{k}_vn")
            ui.figure(ws, f"{k}_var", CP.variability(res.variability, n), lambda: CP.s_variability(res.variability, n),
                      section=SECTION, title="TF motif variability")
            st.caption("Motifs at the top change most between samples, whatever the groups: good candidates for the "
                       "TFs that drive differences in accessibility.")
            return
        groups = cd.groups()
        if view == "Per TF by group":
            c = st.columns([4, 1])
            pick = c[0].multiselect("Motifs", list(res.variability.index), default=list(res.variability.index[:3]),
                                    max_selections=8, key=f"{k}_box_m")
            kind = c[1].radio("Shape", ["box", "violin"], key=f"{k}_box_k")
            if not pick:
                ui.problem("Pick at least one motif.")
                return
            vals = res.z.loc[pick]
            g = groups.reindex(vals.columns).fillna("other").astype(str)
            ui.figure(ws, f"{k}_box", CP.activity_box(vals, g, kind), lambda: CP.s_activity_box(vals, g, kind),
                      section=SECTION, title="TF activity by group")
            if g.value_counts().min() < 3:
                st.caption("Some groups have fewer than 3 samples: the boxes show the points rather than a spread.")
            return
        levels = sorted(groups.unique())
        if len(levels) < 2:
            ui.problem("Comparing groups needs at least two groups in the sample sheet (Import page).")
        else:
            c = st.columns(2)
            ref = c[0].selectbox("Reference group", levels, key=f"{k}_ref")
            tgt = c[1].selectbox("Test group", [x for x in levels if x != ref], key=f"{k}_tgt")
            d = MO.differential_activity(res, groups, ref, tgt)
            if d["pvalue"].isna().all():
                st.caption("Groups need at least 2 samples each for a p-value; differences are shown alone.")
            act_tbl = pd.DataFrame({"source": d["motif"], "score": d["difference"],
                                    "pvalue": d["pvalue"].fillna(1.0), "padj": d["padj"],
                                    "n_targets": d["peaks_with_motif"]})
            act_tbl = act_tbl.reindex(act_tbl["score"].abs().sort_values(ascending=False).index)
            act_tbl = act_tbl.drop_duplicates("source")
            ui.figure(ws, f"{k}_bar", P.activity_bar(act_tbl, 20, f"TF activity: {tgt} vs {ref}"),
                      lambda: S.activity_bar(act_tbl, 20, f"TF activity: {tgt} vs {ref}"), section=SECTION,
                      title=f"TF activity {tgt} vs {ref}")
            ui.table_download(d, f"chromVAR {tgt} vs {ref}", f"{k}_tbl")


MODULE = ChromMotifs(
    id="chrom_motifs",
    name="Motifs & TF activity",
    category="Motifs & GO",
    description="JASPAR known-motif enrichment in peak sets and chromVAR-style TF activity per sample.",
    icon=":material/pattern:",
    requires=("chrom",),
    order=70,
    assays=(*CHROM_ASSAYS, "meth"),
)
