"""Transposable elements across the assays: the RepeatMasker annotation (L1, ERVs such as IAP / MERVL / ETn, SINEs),
TE expression from RNA-seq (TEtranscripts-style) with DE per subfamily, peaks over TE families, methylation of TE
families (young vs old elements, full-length elements, Δ per family) and one TE heatmap across all assays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import codegen, ui
from labseq import integrate_plots as IP
from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
from labseq.analysis import integrate as IG
from labseq.analysis import methylation as MA
from labseq.analysis import te as TE
from labseq.core import methylation as ME
from labseq.core import repeats as RP
from labseq.core.io import InputError
from labseq.core.registry import ALL_ASSAYS, Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_import as MI

SECTION = "Transposable elements"
CLASS_COLORS = {"LINE": "#1f78b4", "SINE": "#33a02c", "LTR": "#e31a1c", "DNA": "#ff7f00", "Retroposon": "#6a3d9a"}
MULTI_NOTE = ("**Multimapping:** young TEs (L1Md_T/A/Gf, IAPEz, MERVL, ETn) are nearly identical copies, so reads "
              "from them map to many places. Aligners keep one random position (or drop them with strict MAPQ "
              "filters), so per-element signals of young TEs are unreliable; per-subfamily / family totals are "
              "robust. Peaks and methylation over young elements can be missing simply because no read was "
              "uniquely placed: compare with older families of the same class before concluding.")


def repeats(ws: Workspace) -> RP.Repeats | None:
    return ws.te.get("rep")


def _build(ws: Workspace) -> str:
    for d in ws.datasets("all"):
        b = getattr(ws.chrom.get(d), "genome_build", "")
        if b:
            return b
    return "mm10"


def _level_pick(key: str, default: str = "family") -> str:
    return st.radio("Group TEs by", list(RP.LEVELS), index=list(RP.LEVELS).index(default),
                    format_func=RP.LEVELS.get, horizontal=True, key=key)


def _rna_samples(ws: Workspace, cols: list[str]) -> pd.DataFrame:
    """The RNA-seq sample sheet for the TE count columns, or one made from the names (rep1 / _1 endings dropped)."""
    if ws.samples is not None and set(cols) <= set(ws.samples.index):
        return ws.samples.loc[cols]
    import re

    grp = [re.sub(r"([_.-]?(rep|r)?\d+)$", "", c, flags=re.I) or c for c in cols]
    return pd.DataFrame({"group": grp}, index=cols)


def load_example(ws: Workspace) -> None:
    """The example RepeatMasker table (mm10 chr11) and the example TE counts (ENCODE E16.5 liver / forebrain)."""
    from labseq import examples

    rep = RP.example()
    if rep is None:
        raise InputError("The example data are not installed.")
    ws.te["rep"] = rep
    root = examples.path("example_integration")
    f = root / "rna" / "te_counts.tsv.gz" if root else None
    if f is not None and f.exists():
        te, genes = TE.read_counts(str(f), f.name)
        ws.te.update(counts=te, genes=genes, counts_source="Example: estimated from ENCODE RNA-seq coverage "
                     "(E16.5 liver and forebrain, chr11)")


def _te_code(res, te: pd.DataFrame, genes: pd.DataFrame | None, name: str):
    """Show code for a TE test: the TE counts at the level tested, size factors from the gene counts."""
    level = res.diagnostics.get("te_level")
    if level is None:  # results from before 0.8: find the level whose groups match the table
        level = next((lv for lv in RP.LEVELS if set((TE.collapse(te, lv) if lv != "name" else te).index)
                      >= set(res.table.index)), "name")
    cnt = TE.collapse(te, level) if level != "name" else te
    used = [c for c in res.samples.index if c in cnt.columns]
    sf = TE.size_factors(genes[used]) if genes is not None and set(used) <= set(genes.columns) else None
    return codegen.deseq(res, cnt, "TE groups", sf, title=f"TE expression: {name}")


def _mark_name(ws, dsid: str) -> str:
    """'H3K27ac' for a ChIP / CUT&RUN dataset, as on the Integrate page; "" when it is not known."""
    from labseq.modules.integrate import _short_labels, sources

    srcs = sources(ws)
    chips = [k for k, s in srcs.items() if s.kind not in ("rna", "meth")]
    return _short_labels(srcs, chips).get(dsid, "") if dsid in chips else ""


def _col_name(ws, dsid: str, comparison: str) -> str:
    """Short column name: the assay (and the dataset's own name when the assay has several) and the comparison,
    which says the direction (test vs reference), e.g. 'ATAC-seq: liver vs forebrain'."""
    from labseq.core.chromatin import ASSAY_SHORT

    cd = ws.chrom.get(dsid)
    a = getattr(cd, "assay", dsid.split("-")[0])
    name = ASSAY_SHORT.get(a, a)
    mark = _mark_name(ws, dsid) if a in ("chip", "cutrun") else ""
    if mark:
        return f"{mark}: {comparison}"
    if len(ws.datasets(a)) > 1:
        name += f" ({ws.describe(cd).removesuffix(' · example')[:24]})"
    return f"{name}: {comparison}"


def _grey_few(t: pd.DataFrame, column: str, least: int):
    """The table with the rows resting on fewer than ``least`` copies or peaks in grey."""
    few = t[column] < least
    return t.style.apply(lambda row: ["color: #9aa0a6" if few[row.name] else ""] * len(row), axis=1).format(
        {c: ("{:.2e}" if c in ("pvalue", "padj") else "{:.2f}") for c in t.select_dtypes("float").columns}, na_rep="–")


class Transposons(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Transposable elements")
        st.caption("TEs from RepeatMasker (LINEs such as L1, LTR retrotransposons / ERVs such as IAP, MERVL, ETn, "
                   "SINEs such as B1 / B2, DNA transposons) across RNA-seq, peaks and methylation.")
        self._source(ws)
        rep = repeats(ws)
        if rep is None:
            return
        names = ["Annotation", "Expression (RNA-seq)", "Peaks", "Methylation", "Across assays"]
        tabs = ui.tabs(names, key="te_tabs")
        fns = (self._annotation, self._expression, self._peaks, self._methylation, self._across)
        for t, n, fn in zip(tabs, names, fns, strict=True):
            with t, ui.guarded(n):
                fn(ws, rep)
            ui.end_analysis_code()

    # ------------------------------------------------------------------ source
    def _source(self, ws) -> None:
        rep = repeats(ws)
        with st.expander("TE annotation" + (f": {rep.source}, {len(rep):,} elements" if rep else ""),
                         expanded=rep is None):
            build = _build(ws)
            c = st.columns(3)
            if c[0].button(f"Built-in RepeatMasker ({build})", key="te_builtin", icon=":material/cloud_download:",
                           width="stretch", disabled=build not in RP.URLS,
                           help="UCSC RepeatMasker table; downloaded once (about 140 MB for mouse) and kept."):
                try:
                    ws.te["rep"] = ui.long_task("RepeatMasker", RP.builtin, build, estimate=60)
                    st.rerun()
                except Exception as e:  # noqa: BLE001 - network, proxy or file problems: explain, don't crash
                    ui.problem(f"The built-in RepeatMasker table could not be set up: {e} You can also load the "
                               "file itself (rmsk.txt.gz from UCSC, or RepeatMasker's .out) in the box on the "
                               "right.", what="RepeatMasker not available")
            if c[1].button("Example (mouse chr11)", key="te_example", icon=":material/science:", width="stretch"):
                load_example(ws)
                st.rerun()
            path = c[2].text_input("Or a file: rmsk.txt(.gz), .out or BED", key="te_path",
                                   placeholder="/path/to/rmsk.txt.gz")
            if path and st.button("Load this file", key="te_load"):
                try:
                    ws.te["rep"] = RP.from_file(Path(path).expanduser(), build)
                    st.rerun()
                except (InputError, RP.RepeatError, OSError, ValueError) as e:
                    ui.problem(e, what="Could not read the TE file")
            if rep is None:
                st.info("Pick a TE annotation to start. The built-in table covers mm10, mm39 and hg38.")

    # ------------------------------------------------------------------ annotation
    def _annotation(self, ws, rep: RP.Repeats) -> None:
        t = rep.table
        n = t.groupby("cls", observed=True).agg(elements=("name", "size"),
                                                 Mb=("end", lambda e: 0)).reset_index()
        bp = (t["end"] - t["start"]).groupby(t["cls"].astype(str)).sum() / 1e6
        n["Mb"] = n["cls"].astype(str).map(bp).round(1)
        c = st.columns(len(n) + 1)
        c[0].metric("TEs", f"{len(t):,}")
        for col, (_, r) in zip(c[1:], n.iterrows(), strict=False):
            col.metric(str(r["cls"]), f"{int(r['elements']):,}", f"{r['Mb']} Mb", delta_color="off")
        level = _level_pick("te_an_level")
        cls = st.multiselect("Classes", list(RP.TE_CLASSES), default=["LINE", "LTR", "SINE"], key="te_an_cls")
        sub = t[t["cls"].astype(str).isin(cls)] if cls else t
        top = (sub["end"] - sub["start"]).groupby(sub[level].astype(str)).sum().sort_values(ascending=False) / 1e6
        top = top[top >= max(0.05, 0.005 * float(top.max() if len(top) else 0))]  # no row of empty bars
        d = pd.DataFrame({"group": top.index[:30], "Mb": top.to_numpy()[:30]})
        first_cls = sub.groupby(sub[level].astype(str))["cls"].first().astype(str)
        d["class"] = d["group"].map(first_cls)
        title = f"Largest TE {RP.plural(level)} (Mb of genome)"
        ui.figure(ws, "te_an_bars", MP.grouped_bars(d, "group", "Mb", "class", title, "Mb"),
                  lambda: MP.s_grouped_bars(d, "group", "Mb", "class", title, "Mb"), section=SECTION, title=title)
        if sub["div"].notna().any():
            have = set(sub.loc[sub["div"].notna(), level].astype(str))
            fam = st.selectbox("Age profile of", [g for g in rep.groups(level).index if g in have][:200],
                               key="te_an_age", help="Groups of the classes chosen above.")
            x = sub[sub[level].astype(str) == fam]
            h = pd.DataFrame({"divergence": np.round(x["div"].clip(upper=40)).astype(int), "n": 1}).groupby(
                "divergence", as_index=False)["n"].sum().assign(group=fam)
            t2 = f"{fam}: divergence from the consensus (younger to the left)"
            ui.figure(ws, "te_an_div", MP.grouped_bars(h, "divergence", "n", "group", t2, "elements",
                                                         xlab="Divergence from the consensus (%)"),
                      lambda: MP.s_grouped_bars(h, "divergence", "n", "group", t2, "elements",
                                                xlab="Divergence from the consensus (%)"), section=SECTION,
                      title=t2, caption="Divergence (% mismatches to the consensus) is a proxy for age: young, "
                                        "potentially active copies have low divergence.")
        st.caption(MULTI_NOTE)

    # ------------------------------------------------------------------ RNA-seq
    def _expression(self, ws, rep: RP.Repeats) -> None:
        st.caption("TE expression per subfamily, as TEtranscripts / TEcount (Jin et al. 2015): reads in all copies "
                   "of a subfamily are summed, multimapping reads shared between their positions. DE per "
                   "subfamily uses DESeq2 with size factors from the gene counts.")
        with st.expander("TE counts" + (f": {ws.te['counts_source']}" if "counts" in ws.te else ""),
                         expanded="counts" not in ws.te):
            c = st.columns(2)
            up = c[0].file_uploader("TEtranscripts / TEcount table (.cntTable) or featureCounts on a TE GTF",
                                    key="te_cnt_up")
            if up is not None and st.session_state.get("_te_cnt_name") != up.name:
                try:
                    te, genes = TE.read_counts(up, up.name)
                    ws.te.update(counts=te, genes=genes, counts_source=up.name)
                    st.session_state["_te_cnt_name"] = up.name
                except (InputError, ValueError) as e:
                    ui.problem(e, what="Could not read the TE counts")
            with c[1]:
                folder = st.text_input("Or count from BAM files in a folder", key="te_bam_dir",
                                       help="Indexed BAMs (e.g. STAR with --outSAMmultNmax 100 / --winAnchorMultimapNmax"
                                            " 100, as TEtranscripts recommends). Reads count 1/NH per position.")
                if folder and st.button("Count TE reads", key="te_bam_go"):
                    self._count_bams(ws, rep, folder)
                if ws.counts is not None and getattr(ws.rna_tracks, "bigwigs", None) and \
                        st.button("Estimate from the RNA-seq coverage", key="te_bw_go",
                                  help="Without BAMs: reads over TEs estimated from the coverage bigWigs, scaled to "
                                       "the gene counts. Unique reads only, so young TEs are undercounted."):
                    self._count_bigwigs(ws, rep)
        te = ws.te.get("counts")
        if te is None:
            ui.problem("Load a TE counts table (TEtranscripts / TEcount), count from BAM files, or use the example "
                       "(the TE annotation box above).", what="No TE counts yet")
            return
        genes = ws.te.get("genes")
        if genes is None and ws.counts is not None and set(te.columns) <= set(ws.counts.counts.columns):
            genes = (ws.raw_counts or ws.counts).counts[list(te.columns)]  # never the batch-corrected counts
        samples = _rna_samples(ws, list(te.columns))
        factors = [c for c in samples.columns if samples[c].nunique() > 1 and samples[c].nunique() < len(samples)]
        if not factors:
            ui.problem("The samples need a column with two or more groups (the RNA-seq sample sheet).",
                       what="No groups")
            return
        de = ws.store("de")
        last = next(iter(reversed(de.values())), None) if de else None
        c = st.columns(4)
        f0 = last.settings.factor if last is not None and last.settings.factor in factors else factors[0]
        factor = c[0].selectbox("Compare by", factors, index=factors.index(f0), key="te_de_factor")
        lv = list(dict.fromkeys(samples[factor].astype(str)))
        r0 = last.settings.reference if last is not None and last.settings.reference in lv else lv[0]
        ref = c[1].selectbox("Reference", lv, index=lv.index(r0), key="te_de_ref")
        others = [x for x in lv if x != ref]
        t0 = last.settings.target if last is not None and last.settings.target in others else others[0]
        tgt = c[2].selectbox("Test", others, index=others.index(t0), key="te_de_tgt")
        level = c[3].selectbox("Level", list(RP.LEVELS), format_func=RP.LEVELS.get, key="te_de_level")
        from labseq.analysis.deseq import DESettings

        name = f"{tgt} vs {ref} ({RP.LEVELS[level].lower()})"
        if st.button("Test TE expression", key="te_de_go", type="primary", icon=":material/play_arrow:"):
            cnt = TE.collapse(te, level) if level != "name" else te
            s = DESettings(factor, ref, tgt, min_count=10, shrink=False)
            try:
                res = ui.long_task("DESeq2 on TEs", TE.te_de, cnt, samples, s, genes, estimate=20)
                res.diagnostics["te_level"] = level
                ws.te.setdefault("results", {})[name] = res
            except (InputError, ValueError) as e:
                ui.problem(e, what="The TE test could not run")
        results = ws.te.get("results", {})
        if not results:
            return
        pick = st.selectbox("Result", list(results), index=len(results) - 1, key="te_de_pick")
        res = results[pick]
        tab = res.table
        info = TE.split_name(tab.index)
        tab = tab.join(info[["family", "cls"]]) if "family" not in tab else tab
        tab["gene_name"] = info["name"].to_numpy()
        sig = (tab["padj"] < res.settings.alpha) & (tab["log2FoldChange"].abs() >= res.settings.lfc_threshold)
        ui.analysis_code(f"te_{ui.slug(pick)}", lambda: _te_code(res, te, genes, pick))
        c = st.columns(3)
        c[0].metric("TE groups tested", f"{tab['pvalue'].notna().sum():,}")
        c[1].metric("Up", f"{int((sig & (tab['log2FoldChange'] > 0)).sum()):,}")
        c[2].metric("Down", f"{int((sig & (tab['log2FoldChange'] < 0)).sum()):,}")
        feat = [x for x in RP.FEATURED if x in set(tab["gene_name"])]
        lab = st.multiselect("Label", sorted(tab["gene_name"].astype(str).unique()), default=feat[:8],
                             key="te_de_lab")
        ids = tab.index[tab["gene_name"].isin(lab)].tolist()
        title = f"TE expression: {pick}"
        ui.figure(ws, "te_volc", P.volcano(tab, res.settings.alpha, res.settings.lfc_threshold, title, 10, ids),
                  lambda: S.volcano(tab, res.settings.alpha, res.settings.lfc_threshold, title, 10, ids),
                  section=SECTION, title=title)
        cs = TE.class_summary(res.table, res.settings.alpha, res.settings.lfc_threshold)
        cs = cs.reindex(columns=[x for x in ("up", "down", "unchanged") if x in cs.columns])
        ui.figure(ws, "te_cls", MP.stacked_share(cs, "Changed TE groups per class",
                                                 {"up": MP.UP, "down": MP.DOWN, "unchanged": "#cccccc"},
                                                 "% of TE groups"),
                  lambda: MP.s_stacked_share(cs, "Changed TE groups per class",
                                             {"up": MP.UP, "down": MP.DOWN, "unchanged": "#cccccc"},
                                             "% of TE groups"), section=SECTION, title="Changed TE groups per class")
        show = tab.sort_values("pvalue")[["gene_name", "family", "cls", "baseMean", "log2FoldChange", "pvalue",
                                          "padj"]]
        st.dataframe(show, width="stretch", height=300)
        ui.table_download(show, f"TE expression {pick}", "te_de_tbl")
        for line in res.log[-2:]:
            st.caption(line)

    def _count_bams(self, ws, rep, folder) -> None:
        files = sorted(Path(folder).expanduser().glob("**/*.bam"))
        if not files:
            ui.problem(f"No .bam files in {folder}.", what="No BAM files")
            return

        def run(progress=None):
            out = {}
            for i, f in enumerate(files):
                if progress:
                    progress(i / len(files), f"Counting {f.name}")
                out[f.name.split(".")[0]] = TE.count_bam(str(f), rep)
            return pd.DataFrame(out).fillna(0).round().astype(int)

        try:
            te = ui.long_task("Counting TE reads", run, estimate=60 * len(files))
        except (InputError, OSError, ValueError) as e:
            ui.problem(e, what="Could not count the BAM files")
            return
        ws.te.update(counts=te, genes=None, counts_source=f"Counted from {len(files)} BAM files")

    def _count_bigwigs(self, ws, rep) -> None:
        rt = ws.rna_tracks
        bws = {s: ([f] if isinstance(f, str) else list(f)) for s, f in rt.bigwigs.items()}
        from labseq.core import genomes as GN

        try:
            exons = GN.genes(_build(ws)).exons
        except Exception:  # noqa: BLE001 - no built-in gene models: signal / read length
            exons = None
        try:
            te = ui.long_task("Estimating TE reads", TE.count_bigwigs, bws, rep, ws.active_counts(), exons,
                              estimate=60)
        except (InputError, OSError, ValueError) as e:
            ui.problem(e, what="Could not estimate TE reads")
            return
        ws.te.update(counts=te, genes=None, counts_source="Estimated from RNA-seq coverage (unique reads)")

    # ------------------------------------------------------------------ peaks
    def _peaks(self, ws, rep: RP.Repeats) -> None:
        st.caption("Do peaks fall in TEs more (or less) often than expected? Gained and lost peaks are "
                   "compared with all peaks, which are equally easy to map. "
                   "Binomial test, peak centres.")
        dsets = [d for d in ws.datasets("all") if getattr(ws.chrom.get(d), "assay", "") != "meth"
                 and ws.chrom[d].consensus is not None]
        if not dsets:
            ui.problem("This tab needs peaks. Load a ChIP-seq, CUT&RUN or ATAC-seq dataset first.", what="No peaks")
            return
        c = st.columns([2, 2, 2, 2])
        cur = ws.dataset_id() if ws.dataset_id() in dsets else dsets[0]  # the assay this page is opened from
        if st.session_state.get("te_pk_ds") not in dsets or st.session_state.get("_te_pk_assay") != ws.assay:
            st.session_state["te_pk_ds"] = cur
            st.session_state["_te_pk_assay"] = ws.assay
        dsid = c[0].selectbox("Peaks of", dsets, format_func=ws.dataset_label, key="te_pk_ds")
        cd = ws.chrom[dsid]
        cde = ws.results.get(f"cde@{dsid}", {})
        which = ["All peaks"]
        if cde:
            rn = list(cde)[-1]
            which = [f"Gained in {cde[rn].settings.target}", f"Lost in {cde[rn].settings.target}", "All peaks"]
        what = c[1].selectbox("Which peaks", which, key="te_pk_which")
        with c[2]:
            level = _level_pick("te_pk_level")
        every = what == "All peaks"
        against = c[3].selectbox("Compared with", ["genome"] if every else ["peaks", "genome"], key=f"te_pk_bg_{every}",
                                 format_func={"peaks": "All consensus peaks", "genome": "The genome"}.get,
                                 help="The genome counts every copy, also those where reads cannot be placed. Many "
                                      "repeats then look depleted for technical reasons.")
        if against == "genome":
            st.caption(":orange[●] Compared with the genome, repeats that are hard to map can look depleted for technical "
                       "reasons." + (" Gained and lost peaks can be compared with all peaks instead." if every and cde
                                     else ""))
        reg, bg = cd.consensus, None
        if what != "All peaks":
            r = cde[list(cde)[-1]]
            cl = IG.call(r.table["log2FoldChange"], r.table["padj"].fillna(1), r.settings.alpha,
                         r.settings.lfc_threshold)
            ids = cl.index[cl == ("up" if what.startswith("Gained") else "down")]
            reg = cd.consensus.loc[cd.consensus.index.intersection(ids)]
            bg = cd.consensus if against == "peaks" else None
            if reg.empty:
                ui.problem(f"The comparison has no peaks {what.lower()}.", what="Nothing to test")
                return
        from labseq.core import chromatin as CH

        sizes = CH.data_chroms(cd) or None
        ck = f"te_pk_{dsid}_{what}_{against}_{level}_{len(reg)}_{rep.source}"
        if ck not in ws.cache:
            ws.cache[ck] = TE.peak_enrichment(rep, reg, level, 5, sizes, bg)
        e = ws.cache[ck]
        if e.empty:
            ui.problem("Too few peaks lie in any TE group to test. Use families instead of subfamilies, or a larger peak set.", what="Nothing to test")
            return
        title = f"{_col_name(ws, dsid, what.lower())} over TE {RP.plural(level)}"
        ui.figure(ws, "te_pk_enr", MP.enrich_bars(e, "group", title=title, color_by="class"),
                  lambda: MP.s_enrich_bars(e, "group", title=title, color_by="class"), section=SECTION, title=title,
                  caption="log2 observed / expected; * adjusted p < 0.05. Colour = TE class.")
        st.dataframe(e.round(4), width="stretch", height=280, hide_index=True)
        ui.table_download(e, title, "te_pk_tbl", index=False)
        if cde:
            r = cde[list(cde)[-1]]
            fc = TE.peak_te_fc(rep, r.table.join(cd.consensus[["chrom", "start", "end"]], how="left",
                                                 rsuffix="_c") if "chrom" not in r.table else r.table, level, 1)
            if len(fc):
                st.markdown(f"**Mean change of the peaks in each TE group** ({r.settings.target} vs "
                            f"{r.settings.reference})")
                least = st.number_input("Grey out below this many peaks", 1, 500, 10, key="te_pk_min",
                                        help="Averages of a few peaks jump around.")
                fc = fc.sort_values("mean change")
                st.dataframe(_grey_few(pd.concat([fc[fc["regions"] >= least], fc[fc["regions"] < least]]), "regions",
                                       int(least)), width="stretch", height=240)
        st.caption(MULTI_NOTE)

    # ------------------------------------------------------------------ methylation
    def _methylation(self, ws, rep: RP.Repeats) -> None:
        mds = [d for d in ws.datasets("all") if getattr(ws.chrom.get(d), "assay", "") == "meth"]
        if not mds:
            ui.problem("Load DNA methylation data (pick DNA methylation under Assay) to see TE methylation.",
                       what="No methylation data")
            return
        md: ME.MethData = ws.chrom[mds[0]]
        st.caption("Most TEs are heavily methylated, which keeps them silent; young L1 and IAP elements lose "
                   "methylation first when silencing fails (e.g. in Dnmt or Tet mutants, or in the early embryo). "
                   "Reads are pooled over all elements of a group.")
        MI.shift_note(ws, md)
        c = st.columns([2, 2, 1])
        marks = md.marks()
        with c[0]:
            level = _level_pick("te_me_level")
        with c[1]:
            mark = st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key="te_me_mark") \
                if len(marks) > 1 else marks[0]
        min_el = c[2].number_input("Copies at least", 5, 500, 20, 5, key="te_me_minel",
                                   help="Copies with methylation data. Groups with fewer are left out of the plots and "
                                        "grey in the table.")
        ck = f"te_me_{mds[0]}_{level}_{mark}_{min_el}_{rep.source}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Methylation per TE group", TE.meth_by_group, md, rep, mark, level, 5,
                                        int(min_el), estimate=15)
        d = ws.cache[ck]
        if d.empty:
            ui.problem("No TE group has enough elements with methylation reads. Lower 'Copies at least', or use families instead of subfamilies.", what="No data")
            return
        g = d.groupby(["group", "class", "condition"], as_index=False)["pct"].mean()
        order = d.groupby("group")["elements"].max().sort_values(ascending=False).index[:25]
        feat = [x for x in RP.FEATURED if x in set(g["group"])]
        top = list(dict.fromkeys([*feat, *order]))[:25]
        g = g[g["group"].isin(top)]
        n_of = d.groupby("group")["elements"].max()
        named = {x: f"{x} ({n_of[x]:,})" for x in top}
        g["group"] = pd.Categorical(g["group"].map(named), [named[x] for x in top], ordered=True)
        g = g.sort_values("group")
        title = f"{ME.MARK_SHORT[mark]} of TE {RP.plural(level)}"
        ui.figure(ws, f"te_me_bars_{mark}", MP.grouped_bars(g, "group", "pct", "condition", title, "% methylation"),
                  lambda: MP.s_grouped_bars(g, "group", "pct", "condition", title, "% methylation"),
                  section=SECTION, title=title, caption="In brackets: copies with methylation data.")
        groups = list(dict.fromkeys(md.samples["group"].astype(str)))
        if len(groups) >= 2:
            c = st.columns(2)
            ref = c[0].selectbox("Reference", groups, key="te_me_ref")
            tgt = c[1].selectbox("Test", [x for x in groups if x != ref], key="te_me_tgt")
            ck2 = f"te_md_{mds[0]}_{level}_{mark}_{ref}_{tgt}_{min_el}_{rep.source}"
            if ck2 not in ws.cache:
                every = TE.meth_diff_by_group(md, rep, mark, ref, tgt, level, 1)
                ws.cache[ck2] = (TE.meth_diff_by_group(md, rep, mark, ref, tgt, level, int(min_el)),
                                 every[every["elements"] < int(min_el)].assign(pvalue=np.nan, padj=np.nan),
                                 MA.genome_change(md, mark, ref, tgt))
            t, few, base = ws.cache[ck2]
            t, few = (x.assign(delta_vs_genome=x["delta"] - base) for x in (t, few))
            if len(t):
                t2 = t.copy()
                t2["log2FoldChange"] = t2["delta"]
                t2["gene_name"] = t2.index.astype(str)
                ids = t2.index[t2.index.isin(feat)].tolist()
                title = f"Δ{ME.MARK_SHORT[mark]} per TE {RP.LEVELS[level].lower()}: {tgt} vs {ref}"
                big = abs(base) >= MI.SHIFT
                rel = big and st.radio("Δ methylation", ["measured", "relative"], horizontal=True, key="te_me_rel",
                                       format_func={"measured": "As measured",
                                                    "relative": "Relative to the genome-wide change"}.get) == "relative"
                kw = dict(labels=ids, shift=base if big else None, relative=rel)
                ui.figure(ws, f"te_me_volc_{mark}", MP.dm_volcano(t2, 0.05, 5, title, **kw),
                          lambda: MP.s_dm_volcano(t2, 0.05, 5, title, **kw), section=SECTION, title=title,
                          caption=f"All CpGs together change by {base:+.1f} percentage points. The p-values test the "
                                  "measured change.")
                show = pd.concat([t, few])[["class", "elements", "delta", "delta_vs_genome", "pvalue", "padj"]]
                st.dataframe(_grey_few(show.rename(columns={"elements": "copies"}), "copies", int(min_el)),
                             width="stretch", height=240)
                st.caption("delta: as measured. delta_vs_genome: minus the change of all CpGs together. Grey: fewer "
                           "copies than the minimum above.")
        st.markdown("**Young vs old elements** (divergence from the consensus)")
        names = rep.groups("name").index.tolist()
        defaults = [x for x in ("L1Md_T", "L1Md_A", "L1Md_F", "IAPEz-int", "B1_Mm") if x in names]
        pick = st.multiselect("Subfamilies", names[:400], default=defaults[:4], key="te_me_age_pick")
        if pick:
            a = TE.age_table(md, rep, pick, mark)
            if a.empty:
                st.caption("These subfamilies have too few covered elements.")
            else:
                t3 = f"{ME.MARK_SHORT[mark]} by element age"
                conds = list(dict.fromkeys(a["condition"].astype(str)))
                ui.figure(ws, f"te_me_age_{mark}",
                          MP.line_groups(a, "div_mid", "pct", "group", t3, "Divergence (%; younger to the left)",
                                         "% methylation", dash="condition"),
                          lambda: MP.s_line_groups(a, "div_mid", "pct", "group", t3,
                                                   "Divergence (%; younger to the left)", "% methylation",
                                                   dash="condition"),
                          section=SECTION, title=t3,
                          caption="One colour per subfamily; " + " and ".join(
                              f"{c} {['solid', 'dashed', 'dotted', 'dash-dot'][i % 4]}" for i, c in enumerate(conds))
                          + ".")
            full = TE.element_regions(rep, pick, "name", full_length=True)
            full = full[full["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
            if len(full) >= 5:
                mp = MA.metaplot(md, full.head(5000), mark, True, 2000, 40, 3, strand=full.head(5000)["strand"])
                t4 = f"{ME.MARK_SHORT[mark]} over full-length elements ({len(full):,})"
                ui.figure(ws, f"te_me_meta_{mark}", MP.metaplot(mp, True, t4, start="5′", end="3′", flank="2 kb", smooth=3),
                          lambda: MP.s_metaplot(mp, True, t4, start="5′", end="3′", flank="2 kb", smooth=3), section=SECTION, title=t4,
                          caption="Elements covering ≥ 80% of their consensus, scaled 5′ → 3′ with 2 kb flanks. The "
                                  "5′ end of L1 (its promoter) is where methylation matters for silencing.")
        st.caption(MULTI_NOTE)

    # ------------------------------------------------------------------ across assays
    def _across(self, ws, rep: RP.Repeats) -> None:
        st.caption("How each kind of TE changes in every comparison you ran: RNA (TE expression), peaks (ChIP / "
                   "CUT&RUN / ATAC) that lie in its copies, and methylation of its copies.")
        c = st.columns([1.5, 1.5, 1.7, 1.3])
        level = c[0].selectbox("Rows", ["family", "name"], key="te_x_level",
                               format_func={"family": "Families (L1, ERVK …)",
                                            "name": "Subfamilies (L1Md_T, IAPEz-int …)"}.get)
        order = c[1].selectbox("Order", ["class", "change", "cluster"], key="te_x_order",
                               format_func={"class": "By class (LTR, LINE …)", "change": "Largest change first",
                                            "cluster": "Similar changes together"}.get)
        show = c[2].selectbox("In the cells", ["stars", "values", "none"], key="te_x_show",
                              format_func={"stars": "Stars (adjusted p)", "values": "Values and stars",
                                           "none": "Nothing"}.get)
        least = c[3].number_input("At least regions", 1, 500, 10, key="te_x_min",
                                  help="Peaks in the TE's copies, or copies with methylation data, behind each value. "
                                       "Means of a few regions jump around; such cells are left grey.")
        rel = st.segmented_control("Methylation", ["both", "measured", "relative"], default="both", key="te_x_rel",
                                   format_func={"both": "Both", "measured": "As measured",
                                                "relative": "Relative to the genome"}.get,
                                   help="Relative: minus the change of all CpGs together. When one tissue has less "
                                        "methylation everywhere, every TE goes down with it; this shows which TEs "
                                        "change more or less than that.") or "both"
        cols = self._across_columns(ws, rep, level, rel)
        if not cols:
            ui.problem("Run a TE expression test (Expression tab), a peak comparison or a methylation comparison "
                       "first.", what="Nothing to combine yet")
            return
        if not any(v["kind"] == "rna" for v in cols.values()):
            st.info("No RNA column yet: " + ("run the test in the Expression tab to add it." if ws.te.get("counts")
                    is not None else "add TE counts and run the test in the Expression tab to add it."),
                    icon=":material/info:")
        val, padj, note = {}, {}, {}
        for n_, v in cols.items():
            t = v["table"]
            ok = (t["n"] >= int(least)) | t["n"].isna()  # RNA: tested on reads, no number of regions
            val[n_], padj[n_] = t["value"].where(ok), t["padj"].where(ok)
            note[n_] = pd.Series([v["what"].format(n=f"{int(x):,}") if pd.notna(x) else "" for x in t["n"]],
                                 index=t.index)
        m = pd.DataFrame(val)
        m = m[m.notna().any(axis=1)]
        own = st.multiselect("Only these (empty = the largest changes)", sorted(m.index, key=str.casefold),
                             key=f"te_x_own_{level}")
        if own:
            m = m.loc[own]
        elif len(m) > 5:
            size = (m.abs() / pd.Series(IP.column_caps(m, {n_: v["unit"] for n_, v in cols.items()}))).max(axis=1)
            n = st.slider(f"How many of the {len(m)} with data", 5, len(m), min(40, len(m)), key=f"te_x_n_{level}")
            m = m.loc[size.sort_values(ascending=False).index[:n]]
        if m.empty:
            ui.problem("No TE has enough regions for these settings: lower 'At least regions'.",
                       what="Nothing to show")
            return
        tab = rep.table
        cls = tab.drop_duplicates(level).set_index(tab.drop_duplicates(level)[level].astype(str))["cls"].astype(str)
        cls = cls.reindex(m.index).fillna("other")
        groups = None
        if order == "class":
            groups = cls.iloc[np.argsort([(list(cls.value_counts().index)).index(x) for x in cls], kind="stable")]
        same = {v["comparison"] for v in cols.values()}
        one = len(same) == 1 and len({v["short"] for v in cols.values()}) == len(cols)
        names = {n_: v["short"] if one else f"{v['short']}\n{v['comparison']}" for n_, v in cols.items()}
        frames = [pd.DataFrame(x).reindex(m.index)[list(m.columns)].rename(columns=names) for x in (padj, note)]
        title = "TEs across assays" + (f": {next(iter(same))}" if one else "")
        args = dict(units={names[n_]: v["unit"] for n_, v in cols.items()}, padj=frames[0], hover=frames[1], show=show,
                    groups=groups, cluster="rows" if order == "cluster" else "none", title=title)
        shown = m.rename(columns=names)
        ev = ui.figure(ws, "te_x_heat", IP.change_heatmap(shown, **args), lambda: IP.s_change_heatmap(shown, **args),
                       section=SECTION, title=title, select=True,
                       caption="Each column has its own colour range (under its name). Grey: no data, or fewer regions "
                               "than asked for. Stars: RNA and methylation = changed between the groups; peaks = the "
                               "peaks in this TE change differently from all other peaks (Mann-Whitney). All adjusted "
                               "for multiple testing. Hover a cell for the number of regions; click it for the "
                               "copies.")
        out = pd.concat({"change": shown, "adjusted p": frames[0], "from": frames[1]}, axis=1)
        out.columns = [f"{b_} {a_}".replace("\n", " ") for a_, b_ in out.columns]
        ui.table_download(out.assign(**{"class": cls}).rename_axis("TE").reset_index(), "TEs across assays", "te_x_tbl")
        with st.expander("Number of peaks or copies behind each value", icon=":material/tag:"):
            num = pd.DataFrame({names[n_].replace("\n", " "): v["table"]["n"] for n_, v in cols.items()
                                if v["table"]["n"].notna().any()}).reindex(m.index)
            st.dataframe(num, width="stretch", height=240,
                         column_config={x: st.column_config.NumberColumn(format="%d") for x in num})
        ids = P.selected_gene_ids(ev) if ev is not None else []
        if ids and ids[0] in m.index and st.session_state.get("te_x_last") != ids[0]:
            st.session_state["te_x_last"] = ids[0]
            st.session_state["te_x_one"] = ids[0]
        self._copies(ws, rep, level, list(m.index))
        st.markdown("**TEs near changed genes**: are TE families more common within ±10 kb of the TSS of changed "
                    "genes than of other genes? (Fisher's test)")
        de = ws.store("de")
        if not de:
            st.caption("Run an RNA-seq comparison for this part.")
            return
        rname = st.selectbox("Genes changed in", list(de), index=len(de) - 1, key="te_x_rna")
        genes = self._genes(ws)
        if genes is None:
            st.caption("Gene models are needed (load a chromatin or methylation dataset with a genome).")
            return
        r = de[rname]
        t = r.table
        sig = t[(t["padj"] < r.settings.alpha) & (t["log2FoldChange"].abs() >= r.settings.lfc_threshold)]
        changed = set(sig["gene_name"].astype(str).str.upper())
        bg = set(t["gene_name"].astype(str).str.upper()) - changed
        window = st.select_slider("Window", [2000, 5000, 10000, 20000, 50000], 10000, key="te_x_win",
                                  format_func=lambda v: f"± {v // 1000} kb")
        ck = f"te_near_{rname}_{window}_{rep.source}"
        if ck not in ws.cache:
            ws.cache[ck] = TE.near_gene_enrichment(rep, genes, changed, bg, "family", int(window))
        e = ws.cache[ck]
        if e.empty:
            st.caption("Too few TEs near these genes.")
            return
        st.dataframe(e.round(4), width="stretch", height=260, hide_index=True)
        fam = st.selectbox("Changed genes with a TE of", e["Family"].tolist(), key="te_x_fam")
        near = TE.te_near_genes(rep, genes, changed, "family", int(window), [fam])
        if len(near):
            lfc = t.assign(sym=t["gene_name"].astype(str).str.upper()).drop_duplicates("sym").set_index("sym")
            near["RNA log2FC"] = near["gene_id"].map(lfc["log2FoldChange"]).round(2)
            st.dataframe(near, width="stretch", height=240, hide_index=True)
            if st.button(f"Save these {near['gene_id'].nunique()} genes as a list", key="te_x_save",
                         icon=":material/playlist_add:"):
                r_ = IG.rna_by_symbol(t)
                ids = [r_.loc[s_, "gene_id"] for s_ in near["gene_id"].unique() if s_ in r_.index]
                nm = ui.save_gene_list(ws, f"Changed genes near {fam} ({rname})", ids, source="Transposable elements")
                st.toast(f"Saved '{nm}'.", icon=":material/bookmark_added:")

    @staticmethod
    def _across_columns(ws, rep: RP.Repeats, level: str, show: str) -> dict[str, dict]:
        """One entry per comparison: ``table`` (value, padj, n by TE), unit, short assay name, comparison, kind."""
        cols: dict[str, dict] = {}

        def add(key, table, unit, comparison, kind, what, short):
            cols[key] = dict(table=table, unit=unit, comparison=comparison, kind=kind, what=what, short=short)

        for name, res in ws.te.get("results", {}).items():
            t = res.table
            info = TE.split_name(t.index)
            fam_level = (info["name"] == info["family"]).all() or "family" in name
            comp = f"{res.settings.target} vs {res.settings.reference}"
            if level == "family" and not fam_level:
                g = pd.DataFrame({"f": info["family"].to_numpy(), "v": t["log2FoldChange"].to_numpy(),
                                  "p": t["padj"].to_numpy()}).groupby("f")
                d = pd.DataFrame({"value": g["v"].mean(), "padj": g["p"].apply(IG.simes), "n": np.nan})
            elif level == "name" and fam_level:
                continue
            else:
                d = pd.DataFrame({"value": t["log2FoldChange"].to_numpy(), "padj": t["padj"].to_numpy(), "n": np.nan},
                                 index=info["name"].to_numpy())
                d = d[~d.index.duplicated()]
            add(f"rna {name}", d, "log2FC", comp, "rna", "", "RNA")
        for d_ in ws.datasets("all"):
            cd = ws.chrom.get(d_)
            if cd is None or cd.consensus is None:
                continue
            for rn, r in ws.results.get(f"cde@{d_}", {}).items():
                short = _col_name(ws, d_, "").removesuffix(": ")
                ck = f"te_x2_{d_}_{rn}_{level}_{rep.source}"
                if getattr(cd, "assay", "") == "meth":
                    s = r.settings
                    groups = set(cd.samples["group"].astype(str))
                    if s.reference not in groups or s.target not in groups:
                        continue
                    if ck not in ws.cache:
                        mark = cd.marks()[0]
                        ws.cache[ck] = (TE.meth_diff_by_group(cd, rep, mark, s.reference, s.target, level),
                                        MA.genome_change(cd, mark, s.reference, s.target))
                    t, base = ws.cache[ck]
                    for relative in (False, True):
                        if show == ("measured" if relative else "relative"):
                            continue
                        d = pd.DataFrame({"value": t["delta"] - (base if relative else 0.0),
                                          "padj": np.nan if relative else t["padj"], "n": t["elements"]})
                        add(f"{ck}_{relative}", d, "% methylation", rn, "meth", "{n} copies" + (
                            f", genome {base:+.1f}%" if relative else ""), short + (" vs genome" if relative else ""))
                    continue
                if ck not in ws.cache:
                    tab = r.table
                    if "chrom" not in tab:
                        tab = tab.join(cd.consensus[["chrom", "start", "end"]], how="inner")
                    ws.cache[ck] = TE.peak_te_fc(rep, tab, level, min_n=1)
                t = ws.cache[ck]
                if len(t):
                    add(ck, pd.DataFrame({"value": t["mean change"], "padj": t["padj"], "n": t["regions"]}), "log2FC",
                        rn, "peaks", "{n} peaks in its copies", short)
        return cols

    def _copies(self, ws, rep: RP.Repeats, level: str, names: list[str]) -> None:
        """The peaks and changed regions in the copies of one TE, with a way to the genome browser."""
        with st.expander("Copies of one TE", icon=":material/list:", expanded="te_x_last" in st.session_state):
            if st.session_state.get("te_x_one") not in names:
                st.session_state["te_x_one"] = names[0]
            one = st.selectbox("TE", names, key="te_x_one")
            sub = rep.table[rep.table[level].astype(str) == one]
            full = int((sub["cons_frac"].fillna(0) >= 0.8).sum()) if "cons_frac" in sub else 0
            st.caption(f"{len(sub):,} copies in the annotation, {full:,} of them at least 80% complete.")
            rows = []
            for d in ws.datasets("all"):
                cd = ws.chrom.get(d)
                if cd is None or cd.consensus is None:
                    continue
                for rn, r in ws.results.get(f"cde@{d}", {}).items():
                    tab = r.table[["log2FoldChange", "padj"]].join(cd.consensus[["chrom", "start", "end"]], how="inner")
                    ck = f"te_x_lab_{d}_{rn}_{level}_{rep.source}"
                    if ck not in ws.cache:
                        ws.cache[ck] = rep.assign(tab, level)
                    hit = tab[(ws.cache[ck].reindex(tab.index) == one).to_numpy()]
                    rows.append(hit.assign(data=_col_name(ws, d, rn), dataset=d, assay=getattr(cd, "assay", "")))
            t = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
            if t.empty:
                st.caption("No peak or changed region lies in its copies.")
                return
            t = t.sort_values("padj").head(500).reset_index(drop=True)
            view = t[["data", "chrom", "start", "end", "log2FoldChange", "padj"]].rename(
                columns={"data": "comparison", "log2FoldChange": "change", "padj": "adjusted p"})
            st.dataframe(view, width="stretch", height=240, hide_index=True)
            st.caption("Change: log2 fold change for peaks, percentage points for methylation.")
            c = st.columns([3, 1.4], vertical_alignment="bottom")
            i = c[0].selectbox("Region", range(min(100, len(t))), key="te_x_reg", format_func=lambda j:
                               f"{t.at[j, 'data']}, {t.at[j, 'chrom']}:{int(t.at[j, 'start']):,}-{int(t.at[j, 'end']):,}")
            if c[1].button("Show in the genome browser", key="te_x_gb", icon=":material/open_in_new:"):
                from labseq.chromui import locus_of, open_dataset_browser

                open_dataset_browser(ws, t.at[i, "assay"], t.at[i, "dataset"], locus_of(t.loc[i]), one)

    @staticmethod
    def _genes(ws) -> pd.DataFrame | None:
        """Gene models indexed by upper-case symbol (from a loaded chromatin / methylation dataset or genome)."""
        g = None
        for d in ws.datasets("all"):
            cd = ws.chrom.get(d)
            if cd is not None and cd.genes is not None:
                g = cd.genes.genes
                break
        if g is None:
            try:
                from labseq.core import genomes as GN

                g = GN.genes(_build(ws)).genes
            except Exception:  # noqa: BLE001
                return None
        g = g.assign(sym=g["gene_name"].astype(str).str.upper())
        return g[~g["sym"].duplicated()].set_index("sym")


MODULE = Transposons(
    id="transposons",
    name="Transposable elements",
    category="Integration",
    description="TEs from RepeatMasker (L1, IAP, MERVL, ETn, SINEs): TE expression (TEtranscripts-style) with DE "
                "per subfamily, peak enrichment over TE families, TE methylation (young vs old), and TEs across "
                "assays.",
    icon=":material/all_inclusive:",
    order=88,
    assays=tuple(a for a in ALL_ASSAYS if a != "scrna"),  # bulk pages
)
