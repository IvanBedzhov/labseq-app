"""Locus view: every CpG of a gene or region per sample (lollipops), group profiles along the locus, single reads
from BAM files (with read-level heterogeneity) and allele-specific methylation."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chromui, ui
from labseq import meth_plots as MP
from labseq.analysis import methreads as R
from labseq.core import methylation as ME
from labseq.core.io import InputError
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_import as MI
from labseq.modules.meth_regions import _mark_pick

SECTION = "Locus view"
MAX_CPG = 300


def parse_locus(md: ME.MethData, text: str, flank: int) -> tuple[str, int, int, str] | None:
    """A gene name or chr:start-end → (chrom, start, end, label)."""
    text = text.strip().replace(",", "")
    m = re.fullmatch(r"(\w+):(\d+)-(\d+)", text)
    if m:
        s, e = int(m.group(2)), int(m.group(3))
        return m.group(1), min(s, e), max(s, e), text
    if md.genes is None or not text:
        return None
    g = md.genes.genes
    hit = g[g["gene_name"].astype(str).str.lower() == text.lower()]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return str(r["chrom"]), max(0, int(r["start"]) - flank), int(r["end"]) + flank, str(r["gene_name"])


def cpg_levels(md: ME.MethData, chrom: str, start: int, end: int, mark: str, min_cov: int = 1
               ) -> pd.DataFrame:
    """% methylation per CpG (rows = positions) and sample of one mark inside a window."""
    a, b = ME.site_index(md, chrom)
    pos = md.cpg["pos"].to_numpy()[a:b]
    lo, hi = a + int(np.searchsorted(pos, start)), a + int(np.searchsorted(pos, end))
    M, N, names = ME.mark_counts(md, mark, md.meth[lo:hi].astype(np.int64), md.cov[lo:hi].astype(np.int64))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(N >= min_cov, M / N * 100, np.nan)
    return pd.DataFrame(v, index=md.cpg["pos"].to_numpy()[lo:hi], columns=names)


def match_bams(folder: str | Path, samples: list[str]) -> dict[str, str]:
    """BAM files of a folder matched to sample names (file name contains the sample name)."""
    files = sorted(Path(folder).expanduser().glob("**/*.bam"))
    out = {}
    for s in sorted(samples, key=len, reverse=True):
        key = s.lower()
        for f in files:
            if key in f.name.lower() and str(f) not in out.values():
                out[s] = str(f)
                break
    return out


class MethLocus(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Locus view")
        md = MI.needs(ws)
        if md is None:
            return
        st.caption("Every CpG of one gene or region, sample by sample, and, with BAM files, the single reads.")
        genes = [] if md.genes is None else sorted(
            md.genes.genes.loc[md.genes.genes["chrom"].isin(set(md.cpg["chrom"].cat.categories)), "gene_name"]
            .astype(str).unique())
        c = st.columns([3, 1, 2])
        default = st.session_state.get("mloc_goto") or ("Igf2bp1" if "Igf2bp1" in genes else (genes[0] if genes
                                                                                               else ""))
        text = c[0].text_input("Gene or region (chr:start-end)", default, key="mloc_text")
        flank = c[1].number_input("Flank (bp)", 0, 50000, 2000, 500, key="mloc_flank")
        with c[2]:
            mark = _mark_pick(md, "mloc_mark")
        loc = parse_locus(md, text, int(flank))
        if loc is None:
            ui.problem("Type a gene name from the annotation, or a region such as chr11:96,300,000-96,320,000.",
                       what="Gene or region not found")
            return
        chrom, start, end, label = loc
        st.caption(f"**{label}**: {chrom}:{start:,}-{end:,} ({(end - start) / 1000:,.1f} kb)")
        if st.button("Open in the genome browser", key="mloc_gb", icon=":material/genetics:"):
            chromui.open_dataset_browser(ws, "meth", ws.active.get("meth", "meth"), f"{chrom}:{start}-{end}", label)
        names = ["CpGs", "Single reads", "Allele-specific"]
        tabs = ui.tabs(names, key="mloc_tabs")
        with tabs[0], ui.guarded("CpGs"):
            self._cpgs(ws, md, chrom, start, end, mark, label)
        with tabs[1], ui.guarded("Single reads"):
            self._reads(ws, md, chrom, start, end, label)
        with tabs[2], ui.guarded("Allele-specific"):
            self._asm(ws, md, chrom, start, end, label)

    # ------------------------------------------------------------------ CpG lollipops
    def _cpgs(self, ws, md, chrom, start, end, mark, label) -> None:
        min_cov = st.slider("Reads per CpG at least", 1, 30, 3, key="mloc_cov")
        lev = cpg_levels(md, chrom, start, end, mark, min_cov)
        lev = lev[lev.notna().any(axis=1)]
        if lev.empty:
            ui.problem(f"No CpG in {label} has {min_cov} or more reads in any sample. Pick another gene or region, "
                       "or lower the read threshold.", what="No covered CpGs here")
            return
        groups = md.samples["group"].astype(str)
        shown = lev
        if len(lev) > MAX_CPG:
            st.info(f"{len(lev):,} covered CpGs here; the lollipops show the {MAX_CPG} most variable ones. "
                    "Narrow the region to see them all.")
            shown = lev.loc[lev.var(axis=1).fillna(0).nlargest(MAX_CPG).index].sort_index()
        title = f"{label}: {ME.MARK_SHORT.get(mark, mark)} per CpG"
        ui.figure(ws, f"mloc_lolli_{mark}", MP.lollipop(shown, groups, title), lambda: MP.s_lollipop(shown, groups, title),
                  section=SECTION, title=title,
                  caption="One row per sample, one circle per CpG: white unmethylated, black fully methylated.")
        g = pd.DataFrame({grp: lev[[s for s in lev.columns if groups.get(s) == grp]].mean(axis=1)
                          for grp in dict.fromkeys(groups[lev.columns])})
        smooth = st.slider("Smooth over CpGs", 1, 25, 5, key="mloc_smooth")
        if smooth > 1:
            g = g.rolling(smooth, center=True, min_periods=1).mean()
        long = g.reset_index(names="pos").melt("pos", var_name="group", value_name="meth").dropna()
        t2 = f"{label}: group means along the locus"
        ui.figure(ws, f"mloc_line_{mark}",
                  MP.line_groups(long, "pos", "meth", "group", t2, "Position", "% methylation"),
                  lambda: MP.s_line_groups(long, "pos", "meth", "group", t2, "Position", "% methylation"),
                  section=SECTION, title=t2)
        with st.expander("Table"):
            st.dataframe(lev.round(1), width="stretch")

    # ------------------------------------------------------------------ BAM reads
    def _bam_setup(self, md) -> None:
        with st.expander("BAM files" + (f" ({len(md.bams)} linked)" if md.bams else ""), expanded=not md.bams):
            st.caption("Aligned reads with methylation calls: Bismark / bwa-meth BAMs (XM tag, as from nf-core/"
                       "methylseq) or BAMs with MM/ML tags (Nanopore, PacBio, some EM-seq pipelines). Each BAM needs "
                       "its index (.bai) next to it. Files are matched to samples by name.")
            folder = st.text_input("Folder with BAM files", key="mloc_bamdir")
            if st.button("Link BAM files", key="mloc_bamlink", disabled=not folder):
                if not Path(folder).expanduser().is_dir():
                    ui.problem(f"{folder} is not a folder on this computer.", what="Folder not found")
                else:
                    found = match_bams(folder, list(md.samples.index))
                    if not found:
                        ui.problem("No .bam file there has a sample name in its file name.", what="No BAMs matched")
                    md.bams.update(found)
            if md.bams:
                st.dataframe(pd.Series(md.bams, name="BAM").rename_axis("sample"), width="stretch")

    def _reads(self, ws, md, chrom, start, end, label) -> None:
        self._bam_setup(md)
        if not md.bams:
            st.info("Single reads need the BAM files (the coverage tables only keep counts per CpG). Link them "
                    "above to see reads, read-level heterogeneity (discordant reads) and allele-specific "
                    "methylation. The built-in example has no BAMs.")
            return
        if end - start > 20000:
            st.info("Reads are shown for regions up to 20 kb: the first 20 kb are used.")
            end = start + 20000
        smp = st.selectbox("Sample", list(md.bams), key="mloc_rsample")
        ck = f"chrom_{ws.dataset_id()}_reads_{smp}_{chrom}_{start}_{end}"
        if ck not in ws.cache:
            try:
                ws.cache[ck] = R.calls(md.bams[smp], chrom, start, end)
            except (InputError, OSError, ValueError) as e:
                ui.problem(e, what="Could not read this BAM file")
                return
        df = ws.cache[ck]
        if df.empty:
            ui.problem("No reads with methylation calls here. Either the region has no reads in this sample, or "
                       "the BAM carries no calls (no XM or MM/ML tags): run the methylation extractor's BAM "
                       "output, or a caller that writes MM/ML tags.", what="No methylation calls on reads")
            return
        n = st.slider("Reads shown at most", 20, 500, 150, 10, key="mloc_nreads")
        m = R.read_matrix(df, n)
        t = f"{label}: reads of {smp}"
        ui.figure(ws, "mloc_reads", MP.read_plot(m, t), lambda: MP.s_read_plot(m, t), section=SECTION, title=t,
                  caption="Each row is one read (pair): black methylated CpG, white unmethylated.")
        rows = []
        for s, p in md.bams.items():
            try:
                d = df if s == smp else R.calls(p, chrom, start, end)
            except (InputError, OSError, ValueError):
                continue
            rows.append({"sample": s, "group": md.samples.loc[s, "group"], **R.discordance(d)})
        tab = pd.DataFrame(rows)
        st.markdown("**Read-level heterogeneity** (PDR, Landan et al. 2012): the share of reads with 4+ CpGs that "
                    "carry both methylated and unmethylated CpGs. High PDR = cells differ from each other, or "
                    "methylation is being gained or lost.")
        st.dataframe(tab.rename(columns={"reads": "reads (4+ CpGs)", "pdr": "discordant reads %",
                                         "meth": "% methylation"}).round(1), width="stretch",
                     hide_index=True)

    # ------------------------------------------------------------------ allele-specific
    def _asm(self, ws, md, chrom, start, end, label) -> None:
        st.caption("Allele-specific methylation: reads are split by the allele they carry at heterozygous SNPs "
                   "(C/T and G/A changes are skipped, as bisulfite / enzymatic conversion makes them look alike); "
                   "the two alleles' methylation is compared with Fisher's test. Imprinted regions and hybrid "
                   "crosses (e.g. B6 x CAST) show it best. Inbred strains have no heterozygous SNPs.")
        if not md.bams:
            st.info("Allele-specific methylation needs BAM files: link them in the Single reads tab.")
            return
        if end - start > 50000:
            st.info("Scanning the first 50 kb of the region.")
            end = start + 50000
        smp = st.selectbox("Sample", list(md.bams), key="mloc_asample")
        if not st.button("Scan for allele-specific methylation", key="mloc_asm"):
            return
        with st.spinner("Scanning reads"):
            out = R.asm_scan(md.bams[smp], chrom, start, end)
        if out.empty:
            ui.problem("No heterozygous SNP with enough reads in this region of this sample.",
                       what="No heterozygous SNPs")
            return
        st.dataframe(out.round(3), width="stretch", hide_index=True)


MODULE = MethLocus(
    id="meth_locus",
    name="Locus view",
    category="Annotation & signal",
    description="Every CpG of a gene or region per sample, single reads from BAMs, allele-specific methylation.",
    icon=":material/biotech:",
    requires=("meth",),
    order=36,
    assays=("meth",),
)
