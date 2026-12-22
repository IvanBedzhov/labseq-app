"""Import DNA methylation calls (EM-seq, E5hmC-seq, WGBS, TAB-seq, oxBS…): a folder, uploaded files or the example.

Also the helpers the other methylation pages share (the dataset shown, storing results)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import trust, ui
from labseq.core import chromatin as C
from labseq.core import genomes as GN
from labseq.core import methylation as ME
from labseq.core.io import InputError
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

EXAMPLE = ("Mouse embryonic day 16.5 liver vs forebrain, 2 replicates each: ENCODE whole-genome bisulfite "
           "sequencing (ENCSR129SBE, ENCSR430SAY), mm10 chr11:90-106 Mb, as Bismark coverage files. It matches the "
           "RNA-seq, ATAC-seq and H3K27ac examples, so the Integrate page can combine all four. Bisulfite (like "
           "EM-seq) reads 5mC and 5hmC together; ENCODE has no mouse 5hmC data, so the 5mC + 5hmC page shows a note "
           "with this example.")


# --------------------------------------------------------------------------- shared helpers


def data(ws: Workspace) -> ME.MethData | None:
    cd = ws.chrom_data()
    return cd if isinstance(cd, ME.MethData) else None


def needs(ws: Workspace) -> ME.MethData | None:
    """The methylation dataset shown, or a note on how to load one (returns None)."""
    if ws.assay != "meth":
        st.info("This page is for DNA methylation. Pick **Methylation** under *Assay* at the top of the sidebar.",
                icon=":material/info:")
        return None
    md = data(ws)
    if md is None:
        ui.note("Load methylation calls first (or the example data).")
        if "meth_import" in ui.PAGES:
            st.page_link(ui.PAGES["meth_import"], label="Import methylation data", icon=":material/upload_file:")
    return md


def results(ws: Workspace) -> dict:
    return ws.store(ws.chrom_kind("cde"))


SHIFT = 5.0  # percentage points between groups over all CpGs from which the pages warn


def shift_note(ws: Workspace, md: ME.MethData, mark: str | None = None, ref: str = "", test: str = "") -> None:
    """Say it when the groups differ in methylation everywhere: single regions then look more special than they are."""
    from labseq.analysis import methylation as MA

    mark = mark or md.marks()[0]
    ck = f"chrom_{ws.dataset_id()}_glevels_{mark}_{id(md)}_{hash(tuple(md.samples['group'].astype(str)))}"
    if ck not in ws.cache:
        ws.cache[ck] = MA.genome_levels(md, mark)
    lv = ws.cache[ck].dropna()
    if ref in lv.index and test in lv.index:
        lv = lv[[ref, test]]
    if len(lv) < 2 or lv.max() - lv.min() < SHIFT:
        return
    lo, hi = lv.idxmin(), lv.idxmax()
    st.warning(f"**{ME.MARK_SHORT.get(mark, mark)} differs everywhere, not only in single regions:** over all measured "
               f"CpGs it is {lv[hi]:.0f}% in {hi} and {lv[lo]:.0f}% in {lo}. Most regions follow this shift. The "
               "interesting ones change clearly more, less or in the other direction, so look at the change relative "
               "to the genome too.", icon=":material/public:")


def store_result(ws: Workspace, md: ME.MethData, res) -> str:
    """Keep a differential methylation result (also for the Integrate page and the genome browser): its regions
    join the dataset's region table (``consensus``)."""
    reg = res.table[["chrom", "start", "end"]].copy()
    if "gene_name" in res.table:
        reg["nearest_gene"] = res.table["gene_name"].astype(str)
    old = md.consensus
    md.consensus = reg if old is None else pd.concat([old, reg[~reg.index.isin(old.index)]])
    ws.put(ws.chrom_kind("cde"), res.name, res, settings=res.diagnostics.get("methylation"))
    return res.name


def finish(md: ME.MethData, progress=None) -> ME.MethData:
    """After loading: genome browser tracks (bigWig of % per CpG) and methylated 1 kb windows per sample (the
    methylation layer of chromatin states)."""
    if progress:
        progress(0.92, "Writing genome browser tracks")
    try:
        md.bigwigs = ME.write_tracks(md)
    except Exception as e:  # noqa: BLE001 - only the browser tracks and profiles are missing
        md.log.append(f"Genome browser tracks could not be written: {e}")
    tl = ME.tiles(md, 1000, 3)
    M, N, _ = ME.region_sums(md, tl)
    for j, s in enumerate(md.samples.index):
        if md.samples.loc[s, "mark"] == "5hmC":
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            on = (N[:, j] >= 5) & (M[:, j] / N[:, j] >= 0.5)
        md.peaks[str(s)] = tl.loc[on, ["chrom", "start", "end"]].assign(name="methylated")
        md.peak_format[str(s)] = "methylated 1 kb windows (≥ 50 %)"
    return md


def load_example_into(ws: Workspace, folder: Path, add: bool = True):
    """Load the bundled methylation example and compare liver with forebrain (DMRs); returns (dataset id, result)."""
    from labseq.analysis import methylation as MA

    files, mb = ME.scan_folder(folder)
    smp = pd.read_csv(folder / "samplesheet.csv", index_col=0)
    md = ME.load(files, smp, mb)
    md.label = "WGBS"
    md.genome_name = "Mouse mm10, chr11:90-106 Mb"
    md.source = "Example: mouse E16.5 liver vs forebrain whole-genome bisulfite sequencing (ENCODE)"
    C.use_builtin_genome(md, "mm10")
    fa = folder / "genome_chr11_90-106Mb.fa.gz"
    if fa.exists():
        md.genome_fasta = str(fa)
    finish(md)
    dsid, _dup = ws.place(md, add)
    _dmc, res = MA.dmc_dmr(md, "total", "group", "forebrain", "liver", min_cov=5, alpha=0.05, delta=20.0)
    res.label = "liver vs forebrain"
    reg = res.table[["chrom", "start", "end", "gene_name"]].rename(columns={"gene_name": "nearest_gene"})
    md.consensus = reg
    ws.results.setdefault(f"cde@{dsid}", {})[res.name] = res
    return dsid, res


def _upload_dir() -> Path:
    from labseq.paths import user_dir

    p = user_dir() / "uploads" / "meth"
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- page


class MethImport(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Import methylation data")
        if ws.assay != "meth":
            st.info("Pick **Methylation** under *Assay* at the top of the sidebar.", icon=":material/info:")
            return
        st.write("Start from methylation calls, the way RNA-seq starts from counts: one file per sample from "
                 "Bismark, MethylDackel, Biscuit or modkit (aligning reads stays with your pipeline). Nothing leaves "
                 "this computer.")
        with st.expander("What the app reads, and EM-seq vs E5hmC-seq", icon=":material/help:"):
            st.markdown(
                "- **Bismark** coverage files (`*.bismark.cov.gz`) or CpG / cytosine reports "
                "(`*.CpG_report.txt.gz`, `*.CX_report.txt.gz`: the CHH calls give the conversion rate)\n"
                "- **MethylDackel** bedGraphs (`*_CpG.bedGraph`), e.g. from nf-core/methylseq\n"
                "- **bedMethyl** (ENCODE, modkit) and **Biscuit** beta-value BED files\n"
                "- **Bismark M-bias** reports (`*.M-bias.txt`, optional): for the M-bias plot\n"
                "- Spike-ins on contigs named lambda / J02459 (unmethylated) and pUC19 / L09137 (methylated) are "
                "used for the conversion check and kept out of the analysis\n\n"
                "**Marks.** EM-seq and bisulfite read **5mC and 5hmC together** (*total*). E5hmC-seq, TAB-seq and "
                "ACE-seq read **5hmC** only. Give samples of the same DNA the same **pair** name: the app then "
                "estimates **5mC = total − 5hmC** for each pair (floored at 0) and can compare both marks.")
        c = st.columns([2, 3])
        if ws.datasets("meth"):
            c[0].radio("New data", ["Replace the current dataset", "Add as another dataset"], key="mimp_mode")
        c[1].text_input("Dataset name", key="mimp_label", placeholder="e.g. EM-seq + E5hmC-seq, Tet2 KO vs WT")
        t_folder, t_files, t_example = ui.tabs(["Folder on this computer", "Upload files", "Example data"],
                                               key="mimp_tabs")
        with t_folder:
            self._folder(ws)
        with t_files:
            self._files(ws)
        with t_example:
            st.write(EXAMPLE)
            if st.button("Load example data", key="mimp_ex", icon=":material/play_arrow:", type="primary"):
                from labseq import examples

                try:
                    root = examples.ensure("example_integration")
                except FileNotFoundError as e:
                    ui.problem(str(e), what="The example could not be loaded")
                    return
                if not (root / "methylation").is_dir():
                    ui.problem("This copy of the example data has no methylation files (it came with an older "
                               "version). Delete the examples folder in ~/.labseq and try again.",
                               what="No methylation example")
                    return
                ui.long_task("Loading the methylation example", load_example_into, ws, root / "methylation",
                             st.session_state.get("mimp_mode", "").startswith("Add"), estimate=8)
                st.rerun()
        md = data(ws)
        if md is None:
            return
        st.divider()
        self._loaded(ws, md)

    # ------------------------------------------------------------------ sources
    def _sheet(self, names: list[str], key: str) -> pd.DataFrame:
        st.markdown("**Samples** (edit the groups, replicates, marks and pairs)")
        up = st.file_uploader("Or upload a sample sheet (CSV / TSV: sample, group, replicate, mark, pair)",
                              type=["csv", "tsv", "txt"], key=f"{key}_sheet")
        base = ME.default_samples(names)
        if up is not None:
            try:
                sep = "\t" if up.name.lower().endswith((".tsv", ".txt")) else ","
                s = pd.read_csv(up, sep=sep, index_col=0, dtype=str)
                base = ME.check_samples(s, names)
            except (InputError, ValueError) as e:
                ui.problem(str(e), what="The sample sheet doesn't fit the files")
        base = base.reset_index()
        ed = st.data_editor(base, key=f"{key}_ed_{len(names)}", hide_index=True, width="stretch",
                            disabled=["sample"],
                            column_config={"mark": st.column_config.SelectboxColumn(
                                "mark", options=list(ME.MARKS), help="total = EM-seq / WGBS (5mC + 5hmC); 5hmC = "
                                "E5hmC-seq / TAB-seq; 5mC = oxBS or 5mC-only data"),
                                "pair": st.column_config.TextColumn(
                                    "pair", help="Same name for the EM-seq and the E5hmC-seq library of one DNA")})
        return ed.set_index("sample")

    def _genome(self, key: str) -> tuple[str, str]:
        c = st.columns(2)
        opts = ["", *GN.BUILTIN]
        gid = c[0].selectbox("Genome (gene models for promoters, gene bodies and links to genes)", opts,
                             index=opts.index("mm10"), format_func=lambda g: GN.BUILTIN.get(g, "None"),
                             key=f"{key}_genome")
        fasta = c[1].text_input("Genome FASTA for motifs in DMRs (optional)", key=f"{key}_fasta",
                                placeholder="/data/genome/mm10.fa")
        return gid, fasta.strip().strip('"')

    def _load(self, ws: Workspace, files: dict, mbias: dict, sheet: pd.DataFrame, gid: str, fasta: str) -> None:
        def work(progress=None):
            md = ME.load(files, sheet, mbias, progress=progress)
            if gid:
                C.use_builtin_genome(md, gid)
            if fasta:
                md.genome_fasta = fasta
            return finish(md, progress)

        try:
            md = ui.long_task("Reading the methylation calls", work, estimate=10 + 6 * len(files))
        except (InputError, OSError, ValueError) as e:
            ui.problem(e, what="The files could not be read")
            return
        if md is None:
            return
        add = st.session_state.get("mimp_mode", "").startswith("Add")
        md.label = (st.session_state.get("mimp_label") or "").strip()
        md.source = f"{len(files)} files: " + ", ".join(sorted(map(str, files))[:3])
        dsid, dup = ws.place(md, add)
        ws.active["meth"] = dsid
        if dup:
            st.session_state["_dup_note"] = ws.dataset_label(dsid)
        st.rerun()

    def _folder(self, ws: Workspace) -> None:
        path = ui.path_input("Path to the folder with the methylation calls", "mimp_path", kind="folder", drop=False,
                             placeholder="/data/project/methylseq/results", prompt="Methylation results folder")
        if not path:
            return
        try:
            files, mbias = ME.scan_folder(path)
        except InputError as e:
            ui.problem(str(e), what="Folder not readable")
            return
        if not files:
            ui.problem("No methylation call files (Bismark .cov / CpG_report, MethylDackel .bedGraph, bedMethyl) "
                       "were found in this folder or its subfolders.", what="Nothing found")
            return
        st.markdown(f":green[●] {len(files)} samples found" + (f", {len(mbias)} M-bias reports" if mbias else ""))
        with st.expander("Files"):
            st.dataframe(pd.DataFrame({"file": pd.Series(files)}), width="stretch")
        sheet = self._sheet(list(files), "mimp_f")
        gid, fasta = self._genome("mimp_f")
        if st.button("Load", type="primary", key="mimp_load", icon=":material/upload:"):
            self._load(ws, files, mbias, sheet, gid, fasta)

    def _files(self, ws: Workspace) -> None:
        ups = st.file_uploader("Methylation calls (one file per sample)", accept_multiple_files=True,
                               key="mimp_up", type=["gz", "cov", "bedGraph", "bedgraph", "bed", "txt", "tsv",
                                                     "bedMethyl"])
        mb = st.file_uploader("Bismark M-bias reports (optional)", accept_multiple_files=True, key="mimp_mb",
                              type=["txt"])
        if not ups:
            return
        folder = _upload_dir()
        files = {}
        for u in ups:
            p = folder / u.name
            p.write_bytes(u.getbuffer())
            files[ME.sample_from_file(u.name)] = str(p)
        mbias = {ME.sample_from_file(u.name.split(".M-bias")[0]): u for u in (mb or [])}
        sheet = self._sheet(list(files), "mimp_u")
        gid, fasta = self._genome("mimp_u")
        if st.button("Load", type="primary", key="mimp_load_up", icon=":material/upload:"):
            self._load(ws, files, mbias, sheet, gid, fasta)

    # ------------------------------------------------------------------ loaded
    def _loaded(self, ws: Workspace, md: ME.MethData) -> None:
        st.subheader(f"Loaded: {md.label or ws.dataset_label(ws.dataset_id())}")
        n5 = len(ME.pairs(md))
        c = st.columns(4)
        c[0].metric("Samples", len(md.samples))
        c[1].metric("CpGs", f"{len(md.cpg):,}")
        c[2].metric("Marks", ", ".join(ME.MARK_SHORT[m] for m in md.marks()))
        c[3].metric("5mC / 5hmC pairs", n5)
        if md.source:
            st.caption(md.source)
        st.dataframe(md.samples, width="stretch")
        if md.genes is None:
            st.caption(":material/info: No gene models: promoters, gene bodies and links to genes are off. Pick a "
                       "genome and load again to use them.")
        for line in md.log[-4:]:
            st.caption(line)
        if "meth_qc" in ui.PAGES:
            st.page_link(ui.PAGES["meth_qc"], label="Next: quality control", icon=":material/arrow_forward:")


def overview(ws: Workspace) -> None:
    """The Home page for the methylation assay."""
    st.title(ws.project_name if ws.chrom else "DNA methylation")
    md = data(ws)
    if md is None:
        from labseq import autosave

        autosave.start_panel(ws)
        st.write("Analyse EM-seq, E5hmC-seq, whole-genome bisulfite and other methylation data from their CpG "
                 "calls: conversion and coverage QC, differential methylation (DMRs) with replicates, promoters / "
                 "CpG islands / gene bodies, 5mC and 5hmC together, and links to expression and chromatin.")
        if "meth_import" in ui.PAGES:
            st.page_link(ui.PAGES["meth_import"], label="Import methylation data", icon=":material/upload_file:")
        return
    res = results(ws)
    c = st.columns(4)
    c[0].metric("Samples", len(md.samples))
    c[1].metric("CpGs", f"{len(md.cpg):,}")
    c[2].metric("Marks", ", ".join(ME.MARK_SHORT[m] for m in md.marks()))
    c[3].metric("Comparisons", len(res))
    if md.source:
        st.caption(md.source)
    if res:
        rows = [{"Comparison": n, "tested": r.summary()["tested"], "hyper": r.summary()["up"],
                 "hypo": r.summary()["down"],
                 "Can I trust it?": trust.assess(r, "regions", md).label} for n, r in res.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    other = [a for a in ws.chrom if a != ws.dataset_id()]
    if other or ws.counts is not None:
        st.subheader("Other data in this project")
        if ws.counts is not None:
            st.markdown(f"- RNA-seq: {ws.counts.counts.shape[1]} samples, {len(ws.store('de'))} comparisons")
        for a in other:
            st.markdown(f"- {ws.dataset_label(a)}: {CU.summary_line(ws.chrom[a])}")


MODULE = MethImport(
    id="meth_import",
    name="Import methylation",
    category="Data",
    description="EM-seq, E5hmC-seq, WGBS, TAB-seq: Bismark, MethylDackel, bedMethyl or Biscuit CpG calls; pairs "
                "EM-seq with E5hmC-seq of the same DNA (5mC = total − 5hmC).",
    icon=":material/upload_file:",
    order=1,
    assays=("meth",),
)


def add_result_tracks(md: ME.MethData, res) -> int:
    """Δ methylation (bigWig, per region / CpG) and the hyper / hypo regions (BED) of a result as browser tracks."""
    import hashlib

    import pybigtools

    from labseq.paths import cache_dir

    t = res.table.dropna(subset=["delta"]).sort_values(["chrom", "start"])
    folder = cache_dir("meth_tracks")
    tag = hashlib.md5((res.name + str(len(t)) + str(float(t["delta"].sum()))).encode()).hexdigest()[:12]
    sizes = md.chrom_sizes()
    bw = folder / f"delta_{tag}.bigWig"
    if not bw.exists():
        last: dict[str, int] = {}
        rows = []
        for c, a, b, v in t[["chrom", "start", "end", "delta"]].itertuples(index=False):
            a = max(int(a), last.get(str(c), 0))  # bigWig intervals must not overlap
            if int(b) > a:
                rows.append((str(c), a, int(b), float(v)))
                last[str(c)] = int(b)
        w = pybigtools.open(str(bw), "w")
        w.write({c: int(v) + 2 for c, v in sizes.items()}, iter(rows))
    sig = res.significant()
    bed = folder / f"dmr_{tag}.bed"
    if not bed.exists():
        with open(bed, "w") as f:
            for _, r in sig.sort_values(["chrom", "start"]).iterrows():
                col = "192,57,43" if r["delta"] > 0 else "44,123,182"
                f.write(f"{r['chrom']}\t{int(r['start'])}\t{int(r['end'])}\t{r['gene_name']} {r['delta']:+.0f}%\t0\t.\t"
                        f"{int(r['start'])}\t{int(r['end'])}\t{col}\n")
    names = {x["name"] for x in md.extra_tracks}
    added = 0
    for cfg in ({"name": f"Δ methylation: {res.name}", "type": "wig", "format": "bigwig", "path": str(bw),
                 "color": "#c0392b", "altColor": "#2c7bb6", "height": 60},
                {"name": f"Changed regions: {res.name}", "type": "annotation", "format": "bed", "path": str(bed),
                 "displayMode": "EXPANDED"}):
        if cfg["name"] not in names:
            md.extra_tracks.append({**cfg, "show": True})
            added += 1
    return added
