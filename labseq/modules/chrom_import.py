"""Import ChIP-seq / CUT&RUN / ATAC-seq results: nf-core folders, uploaded files or the bundled examples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import ui
from labseq.core import chromatin as C
from labseq.core.io import InputError
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

_MOUSE = ("Mouse liver vs forebrain at embryonic day 16.5, 2 replicates each, chromosome 11 of mm10. ENCODE "
          "fold-change bigWigs and peaks of each replicate; peak counts are estimated from the signal.")
EXAMPLES = {
    "atac": f"ATAC-seq. {_MOUSE}",
    "chip": f"H3K27ac ChIP-seq (active promoters and enhancers). {_MOUSE}",
    "cutrun": f"There is no public mouse CUT&RUN in ENCODE, so this uses the mouse H3K27ac ChIP-seq as a stand-in "
              f"to show the page. {_MOUSE} Spike-in, IgG and SEACR options show a note as this data has none.",
}


def _upload_dir(assay: str) -> Path:
    from labseq.paths import user_dir

    p = user_dir() / "uploads" / assay
    p.mkdir(parents=True, exist_ok=True)
    return p


class ChromImport(Module):
    def render(self, ws: Workspace) -> None:
        if ws.assay == "rna":
            st.title("Import peaks & signal")
            st.info("Pick **ChIP-seq**, **CUT&RUN** or **ATAC-seq** under *Assay* at the top of the sidebar.",
                    icon=":material/info:")
            return
        assay = ws.assay
        st.title(f"Import {C.ASSAYS[assay]} data")
        self._target(ws, assay)
        st.write("Point the app to your pipeline results, or upload peaks, bigWigs and a count table. Only "
                 "processed files are read; nothing leaves this computer.")
        with st.expander("What the app reads", icon=":material/help:"):
            st.markdown(
                "- **nf-core/chipseq, nf-core/atacseq or nf-core/cutandrun results folder**: peaks, bigWigs, the "
                "consensus peak count table, FRiP and fragment-size reports are found automatically\n"
                "- **Peaks**: MACS2/MACS3 `narrowPeak` / `broadPeak`, SEACR `.bed`, any BED file\n"
                "- **Signal**: `bigWig` files, one per sample (and controls such as input or IgG)\n"
                "- **Counts**: a consensus peak count table (featureCounts from nf-core, or any table with peak "
                "coordinates and one column per sample). Without one, consensus peaks are merged from the peak "
                "files and counts are estimated from the bigWigs.\n"
                "- **Gene models**: a GTF file (the one used by the pipeline) for annotation, TSS plots, GO and "
                "the genome browser\n"
                "- **Genome FASTA** (optional): for motif analysis")
        t_folder, t_files, t_example = ui.tabs(["Folder on this computer", "Upload files", "Example data"])
        with t_folder:
            self._folder(ws, assay)
        with t_files:
            self._files(ws, assay)
        with t_example:
            st.write(EXAMPLES[assay])
            if st.button("Load example data", key=f"cimp_ex_{assay}", icon=":material/play_arrow:", type="primary"):
                with st.spinner("Loading the example…"):
                    cd = C.prepare(C.example_chromatin(assay))
                self._store(ws, assay, cd)
                st.rerun()
        cd = ws.chrom_data()
        if cd is None:
            return
        st.divider()
        self._loaded(ws, cd)

    # ------------------------------------------------------------------ which dataset
    @staticmethod
    def _target(ws: Workspace, assay: str) -> None:
        """Replace the dataset shown, or add another one (e.g. a second ChIP-seq mark)."""
        ids = ws.datasets(assay)
        c = st.columns([2, 3])
        if ids:
            c[0].radio("New data", ["Replace the current dataset", "Add as another dataset"], key=f"cimp_mode_{assay}",
                       help="Keep several datasets of one assay (e.g. H3K27ac and H3K4me3, or two experiments) and "
                            "switch between them at the top; the Integrate page combines them.")
        c[1].text_input("Dataset name", key=f"cimp_label_{assay}", placeholder="e.g. H3K27ac KO vs WT",
                        help="Shown in titles and on the Integrate page.")

    @staticmethod
    def _store(ws: Workspace, assay: str, cd: C.ChromData) -> None:
        add = st.session_state.get(f"cimp_mode_{assay}", "").startswith("Add")
        label = (st.session_state.get(f"cimp_label_{assay}") or "").strip()
        cd.label = label or (cd.label if cd.label else "")
        dsid, dup = ws.place(cd, add)
        if dup:
            st.session_state["_dup_note"] = ws.dataset_label(dsid)

    # ------------------------------------------------------------------ sources
    def _folder(self, ws: Workspace, assay: str) -> None:
        path = ui.path_input("Path to the results folder", f"cimp_path_{assay}", kind="folder", drop=False,
                             placeholder="/data/project/results   or   C:\\data\\atac\\results",
                             prompt="nf-core results folder")
        if not path:
            return
        try:
            scan = C.scan_folder(path.strip().strip('"'))
        except InputError as e:
            st.warning(str(e))
            return
        for line in scan.summary():
            st.markdown(line)
        if scan.assay and scan.assay != assay and scan.assay in CHROM_ASSAYS:
            st.info(f"This looks like {C.ASSAYS[scan.assay]} output, but {C.ASSAYS[assay]} is selected. "
                    "You can still load it here, or switch the assay in the sidebar first.", icon=":material/info:")
        with st.expander(f"Files found ({len(scan.peaks)} peaks, {len(scan.bigwigs)} bigWigs)"):
            st.dataframe(pd.DataFrame({"peaks": pd.Series(scan.peaks), "bigWig": pd.Series(scan.bigwigs)}),
                         width="stretch")
        gtf = ui.path_input("GTF file (if not in the folder)", f"cimp_gtf_{assay}", value=scan.gtf, drop=False,
                            prompt="Gene annotation (GTF)")
        fasta = ui.path_input("Genome FASTA for motifs (optional)", f"cimp_fa_{assay}", value=scan.fasta,
                              drop=False, prompt="Genome FASTA")
        if st.button("Load", type="primary", key=f"cimp_load_{assay}", icon=":material/upload:"):
            scan.gtf, scan.fasta = gtf.strip().strip('"'), fasta.strip().strip('"')
            try:
                with st.spinner("Reading peaks, counts and gene models…"):
                    cd = C.load_scan(scan, assay)
                    cd = C.prepare(cd)
                self._store(ws, assay, cd)
                st.rerun()
            except (InputError, OSError, ValueError) as e:
                st.error(f"Could not load this folder: {e}")

    def _files(self, ws: Workspace, assay: str) -> None:
        k = f"cimp_up_{assay}"
        peaks = st.file_uploader("Peak files (narrowPeak, broadPeak, SEACR or BED; one per sample)",
                                 accept_multiple_files=True, key=f"{k}_peaks",
                                 type=["narrowPeak", "broadPeak", "bed", "gz", "txt"])
        bws = st.file_uploader("bigWig files (one per sample; controls too)", accept_multiple_files=True,
                               key=f"{k}_bw", type=["bigWig", "bw", "bigwig"])
        c = st.columns(3)
        counts = c[0].file_uploader("Consensus count table (optional)", key=f"{k}_counts",
                                    type=["txt", "tsv", "csv", "gz"])
        gtf = c[1].file_uploader("GTF gene models (optional)", key=f"{k}_gtf", type=["gtf", "gff", "gff3", "gz"])
        sheet = c[2].file_uploader("Sample sheet (optional)", key=f"{k}_sheet", type=["csv", "tsv", "txt"])
        if not (peaks or bws or counts):
            return
        if st.button("Load files", type="primary", key=f"{k}_go", icon=":material/upload:"):
            try:
                pk, fmt = {}, {}
                for f in peaks or []:
                    s = C.sample_from_file(f.name)
                    if s in pk:
                        raise InputError(f"Two of the peak files belong to sample “{s}” ({f.name} is the second): "
                                         "upload one per sample, e.g. only the stringent ones.")
                    pk[s], fmt[s] = C.read_peaks(f.getvalue(), f.name)
                bigwigs = {}
                for f in bws or []:  # bigWigs are read from disk: keep a copy in the app's folder
                    dest = _upload_dir(assay) / f.name
                    dest.write_bytes(f.getvalue())
                    bigwigs[C.sample_from_file(f.name)] = str(dest)
                cnt = coords = None
                if counts is not None:
                    cnt, coords = C.read_count_table(counts.getvalue(), counts.name)
                names = list(cnt.columns) if cnt is not None else list(pk) or list(bigwigs)
                samples = C.read_samplesheet(sheet.getvalue(), sheet.name) if sheet is not None else None
                samples = C._match_sheet(samples, names) if samples is None or not set(names) <= set(
                    samples.index) else samples.loc[names]
                cd = C.ChromData(assay=assay, samples=samples, peaks=pk, peak_format=fmt, bigwigs=bigwigs,
                                 counts=cnt, consensus=coords, source="uploaded files",
                                 counts_source=counts.name if counts is not None else "")
                if gtf is not None:
                    cd.genes = C.read_gtf(gtf.getvalue(), gtf.name)
                with st.spinner("Building consensus peaks…"):
                    cd = C.prepare(cd)
                self._store(ws, assay, cd)
                st.rerun()
            except (InputError, ValueError, OSError) as e:
                st.error(f"Could not read the files: {e}")

    # ------------------------------------------------------------------ genome / spike-in
    @staticmethod
    def _genome(ws: Workspace, cd: C.ChromData) -> None:
        from labseq.core import genomes as GN

        opts = ["", *GN.BUILTIN]
        c = st.columns([2, 3])
        gid = c[0].selectbox("Genome", opts, index=opts.index(cd.genome_build) if cd.genome_build in opts else 0,
                             format_func=lambda g: GN.BUILTIN.get(g, "Other (from my files)"),
                             key=f"cimp_genome_{CU.dsid(ws)}",
                             help="A built-in genome brings gene models, chromosome bands and links to UCSC / "
                                  "Ensembl, so no GTF is needed. Recognised automatically from the bigWigs.")
        if gid != cd.genome_build:
            C.use_builtin_genome(cd, gid)
            C.prepare(cd)
            st.rerun()
        if cd.genes is not None:
            c[1].caption(f"Gene models: {cd.genes.source} ({len(cd.genes.genes):,} genes)")

    @staticmethod
    def _spikein(ws: Workspace, cd: C.ChromData) -> None:
        with st.expander("Library size and spike-in", icon=":material/balance:", expanded=cd.spikein is not None):
            st.caption("Mapped reads per sample (the *target reads* column; nf-core's MultiQC report lists them) let "
                       "you normalise differential peaks by library size instead of reads in peaks.")
            st.caption("CUT&RUN / CUT&Tag often add spike-in DNA (E. coli carry-over or yeast / Drosophila). Scaling "
                       "by spike-in reads keeps global changes (e.g. a mark lost everywhere after a knockout) that "
                       "normalising by library size would hide. nf-core/cutandrun writes the spike-in alignment "
                       "reports, which are read automatically.")
            names = list(cd.samples.index)
            cur = cd.spikein.reindex(names) if cd.spikein is not None else pd.Series(np.nan, index=names)
            lib = cd.library.reindex(names) if cd.library is not None else pd.Series(np.nan, index=names)
            tab = pd.DataFrame({"spike-in reads": cur, "target reads": lib})
            ed = st.data_editor(tab, key=f"cimp_spike_{CU.dsid(ws)}", width="stretch",
                                column_config={"spike-in reads": st.column_config.NumberColumn(format="%d"),
                                               "target reads": st.column_config.NumberColumn(format="%d")})
            c = st.columns([1, 2])
            if c[0].button("Save spike-in reads", key=f"cimp_spike_save_{CU.dsid(ws)}"):
                sp = pd.to_numeric(ed["spike-in reads"], errors="coerce")
                lb = pd.to_numeric(ed["target reads"], errors="coerce")
                cd.spikein = sp if sp.notna().any() else None
                cd.library = lb if lb.notna().any() else None
                st.rerun()
            ok = cd.spikein is not None and cd.spikein.reindex(names).notna().all()
            use = c[1].toggle("Use spike-in normalisation", cd.use_spikein and ok, disabled=not ok,
                              key=f"cimp_spike_use_{CU.dsid(ws)}",
                              help="Differential peaks then use spike-in size factors, and signal tracks, profiles "
                                   "and heatmaps are rescaled by library / spike-in reads. If your bigWigs were "
                                   "already spike-in normalised by the pipeline (nf-core/cutandrun "
                                   "--normalisation_mode Spikein), the signal is used as it is.")
            if use != cd.use_spikein:
                cd.use_spikein = use
                for k in [k for k in ws.cache if k.startswith(f"chrom_{CU.dsid(ws)}_")]:
                    del ws.cache[k]
                st.rerun()
            if not ok:
                st.caption("Fill in the spike-in reads of every sample to use it.")

    # ------------------------------------------------------------------ loaded
    def _loaded(self, ws: Workspace, cd: C.ChromData) -> None:
        st.subheader("Loaded" + (f": {cd.label}" if cd.label else ""))
        st.caption(cd.source)
        if len(ws.datasets()) > 1 and st.button("Remove this dataset", key=f"cimp_drop_{CU.dsid(ws)}",
                                                 icon=":material/delete:"):
            ws.drop_chrom(CU.dsid(ws))
            st.rerun()
        c = st.columns(5)
        c[0].metric("Samples", len(cd.samples))
        c[1].metric("Peak files", len(cd.peaks))
        c[2].metric("bigWigs", len(cd.bigwigs))
        c[3].metric("Consensus peaks", f"{len(cd.consensus):,}" if cd.consensus is not None else "none")
        c[4].metric("Gene models", f"{len(cd.genes.genes):,} genes" if cd.genes is not None else "none")
        if cd.counts_source:
            st.caption(f"Counts: {cd.counts_source}")
        missing = []
        if cd.genes is None:
            missing.append("gene models (a GTF, or pick a built-in genome below): needed for annotation, TSS plots, "
                           "GO and gene names")
        if not cd.bigwigs:
            missing.append("bigWigs: needed for profile plots, heatmaps, TSS enrichment and the genome browser")
        if not cd.genome_fasta:
            missing.append("a genome FASTA: needed for motif analysis")
        if cd.counts is None:
            missing.append("counts: needed for differential peaks (load the consensus count table or bigWigs)")
        for m in missing:
            st.caption(f":material/info: Without {m}.")
        for line in cd.log[-6:]:
            (st.warning if line.startswith("Could not") else st.caption)(line)

        self._genome(ws, cd)
        self._spikein(ws, cd)
        if any(len(v) > 1 for v in cd.peak_variants.values()):
            opts = [k for k in C.PEAK_KINDS if any(k in v for v in cd.peak_variants.values())]
            v = st.segmented_control("Peak set", opts, default=cd.peak_variant if cd.peak_variant in opts else opts[0],
                                     format_func=C.KIND_NAMES.get, key=f"cimp_seacr_{CU.dsid(ws)}",
                                     help="Your folder has several peak sets per sample. SEACR calls a stringent set "
                                          "(the strongest enriched regions, fewer false positives) and a relaxed set "
                                          "(more regions, including weaker ones); MACS2 / MACS3 is the other common "
                                          "peak caller. Stringent is the usual choice; relaxed helps with weak or "
                                          "broad marks.")
            if v and v != cd.peak_variant:
                with st.spinner(f"Loading {C.KIND_NAMES[v]} peaks…"):
                    C.use_peak_variant(cd, v)
                for k in [k for k in ws.results if k.endswith(f"@{CU.dsid(ws)}") and not k.startswith("peaksets")]:
                    del ws.results[k]
                st.rerun()
        with st.expander("Add gene models or a genome FASTA", icon=":material/add:",
                         expanded=cd.genes is None):
            c = st.columns(2)
            g = c[0].file_uploader("GTF / GFF", key=f"cimp_addgtf_{CU.dsid(ws)}", type=["gtf", "gff", "gff3", "gz"])
            if g is not None and c[0].button("Use these genes", key=f"cimp_addgtf_go_{CU.dsid(ws)}"):
                try:
                    cd.genes = C.read_gtf(g.getvalue(), g.name)
                    C.prepare(cd)
                    st.rerun()
                except InputError as e:
                    st.error(str(e))
            with c[1]:
                fa = ui.path_input("Path to the genome FASTA (.fa, .fa.gz)", f"cimp_addfa_{CU.dsid(ws)}",
                                   value=cd.genome_fasta or "", drop=False, prompt="Genome FASTA",
                                   help="The same genome the reads were aligned to. A large genome takes a while "
                                        "to read the first time.")
            if fa != cd.genome_fasta and c[1].button("Use this FASTA", key=f"cimp_addfa_go_{CU.dsid(ws)}"):
                if Path(fa.strip().strip('"')).is_file():
                    cd.genome_fasta = fa.strip().strip('"')
                    st.rerun()
                else:
                    st.error("File not found.")

        st.subheader("Samples and groups")
        st.caption("Samples with the same **group** are replicates. Add columns for other factors (e.g. batch).")
        sheet = cd.samples.copy()
        if "group" not in sheet.columns:
            sheet.insert(0, "group", "")
        edited = st.data_editor(sheet, key=f"cimp_sheet_{CU.dsid(ws)}_{hash(tuple(sheet.columns))}",
                                width="stretch", num_rows="fixed")
        c = st.columns([1, 1, 3])
        if c[0].button("Save groups", type="primary", key=f"cimp_save_{CU.dsid(ws)}", icon=":material/save:"):
            cd.samples = edited.astype(str).apply(lambda s: s.str.strip())
            for k in [k for k in ws.cache if k.startswith(f"chrom_{CU.dsid(ws)}_")]:
                del ws.cache[k]
            st.success("Saved.")
        groups = cd.groups()
        st.write("Groups: " + ", ".join(f"**{g}** ({n})" for g, n in groups.value_counts().items()))
        if groups.nunique() < 2:
            st.info("Differential peaks need at least two groups. Fill in the *group* column.", icon=":material/info:")
        else:
            ui.sheet_check(edited, None, [c for c in edited.columns if c not in ("control", "replicate")])

        if cd.peaks:
            with st.expander("Consensus peaks", icon=":material/join:"):
                st.caption(CU.HELP["consensus"])
                c = st.columns([2, 1, 1], vertical_alignment="bottom")
                rule = c[0].selectbox("Keep a peak found in", ["group", "samples"], key=f"cimp_consrule_{CU.dsid(ws)}",
                                      format_func={"group": "two replicates of one group (recommended)",
                                                   "samples": "a number of samples, any group"}.get,
                                      help="A peak seen in a single sample is often noise. A group with one sample "
                                           "keeps all its peaks. nf-core keeps every peak: choose 'a number of "
                                           "samples' and 1 for that.")
                n = c[1].number_input("Samples", 1, max(1, len(cd.peaks)), 1, key=f"cimp_minsamp_{CU.dsid(ws)}",
                                      disabled=rule == "group")
                if c[2].button("Rebuild from peak files", key=f"cimp_rebuild_{CU.dsid(ws)}",
                               icon=":material/refresh:",
                               help="Replaces the consensus peaks; counts then come from the bigWigs unless the "
                                    "count table matches."):
                    C.prepare(cd, min_samples=1 if rule == "group" else int(n), rebuild=True,
                              min_in_group=2 if rule == "group" else 1)
                    for k in [k for k in ws.results if k.endswith(f"@{CU.dsid(ws)}") and not k.startswith("peaksets")]:
                        del ws.results[k]
                    st.rerun()


MODULE = ChromImport(
    id="chrom_import",
    name="Import peaks & signal",
    category="Data",
    description="Load nf-core ChIP-seq, CUT&RUN or ATAC-seq results: peaks, bigWigs, consensus counts, GTF.",
    icon=":material/upload_file:",
    provides=("chrom",),
    order=0,
    assays=CHROM_ASSAYS,
)
