"""Methylation by region type (promoters, CpG islands, shores, gene bodies, enhancers / peaks, BED) and profiles
across genes and peaks (metaplots)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import ui
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_diff as MD
from labseq.modules import meth_import as MI

SECTION = "Methylation by region"


def _mark_pick(md: ME.MethData, key: str, multi: bool = False):
    marks = md.marks()
    if multi:
        return st.multiselect("Marks", marks, default=marks, format_func=ME.MARK_SHORT.get, key=key)
    return st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key=key) if len(marks) > 1 \
        else marks[0]


class MethRegions(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Methylation by region and profiles")
        md = MI.needs(ws)
        if md is None:
            return
        MI.shift_note(ws, md)
        names = ["Region types", "Profiles across genes and peaks", "Profile heatmaps", "Islands, shores & shelves",
                 "CpG density & promoter classes"]
        tabs = ui.tabs(names, key="mreg_tabs")
        with tabs[0], ui.guarded("Region types"):
            self._summary(ws, md)
        with tabs[1], ui.guarded("Profiles"):
            self._profiles(ws, md)
        with tabs[2], ui.guarded("Profile heatmaps"):
            self._heatmaps(ws, md)
        with tabs[3], ui.guarded("Islands, shores & shelves"):
            self._landscape(ws, md)
        with tabs[4], ui.guarded("CpG density & promoter classes"):
            self._classes(ws, md)

    def _summary(self, ws, md: ME.MethData) -> None:
        choices = MD.region_choices(ws, md)
        default = [k for k in ("promoters", "cgi", "shores", "bodies") if k in choices and
                   (md.genes is not None or k not in ("promoters", "bodies"))]
        c = st.columns([3, 2, 1])
        kinds = c[0].multiselect("Region types", list(choices), default=default, format_func=choices.get,
                                 key="mreg_kinds")
        with c[1]:
            mark = _mark_pick(md, "mreg_mark")
        min_cov = c[2].number_input("Reads at least", 1, 100, 5, key="mreg_cov")
        MD.bed_adder(md, "mreg")
        if not kinds:
            return
        levels, notes = {}, []
        for k in kinds:
            try:
                reg = MD.get_regions(ws, md, k)
            except Exception as e:  # noqa: BLE001
                notes.append(f"{choices[k]}: {e}")
                continue
            lev = MA.region_levels(md, reg, mark, int(min_cov), 1)
            n = int(lev.notna().any(axis=1).sum())
            notes.append(f"{choices[k].split(' (')[0]}: {n:,} of {len(reg):,} regions with ≥ {min_cov} reads")
            if n:
                levels[choices[k].split(" (")[0]] = lev
        if not levels:
            ui.problem("None of these region types has enough reads. Lower 'Reads at least', or pick other region types.", what="No data")
            return
        groups = md.samples["group"].astype(str)
        ui.figure(ws, f"mreg_box_{mark}", MP.region_boxes(levels, groups, f"{ME.MARK_SHORT[mark]} by region type"),
                  lambda: MP.s_region_boxes(levels, groups, f"{ME.MARK_SHORT[mark]} by region type"),
                  section=SECTION, title=f"{ME.MARK_SHORT[mark]} by region type",
                  caption="Each box: regions of that type, mean of the replicates of each group. CpG islands and "
                          "active promoters are usually unmethylated, gene bodies of expressed genes methylated.")
        st.caption(" · ".join(notes))
        rows = []
        base = MA.genome_levels(md, mark)
        for name, lev in levels.items():
            for g in groups.unique():
                cols = [s for s in lev.columns if groups.get(s) == g]
                v = lev[cols].mean(axis=1).dropna()
                rows.append({"regions": name, "group": g, "median %": round(float(v.median()), 1) if len(v) else None,
                             "mean %": round(float(v.mean()), 1) if len(v) else None,
                             "mean minus all CpGs": round(float(v.mean() - base[g]), 1) if len(v) and g in base else None,
                             "regions with data": len(v)})
        tab = pd.DataFrame(rows)
        st.dataframe(tab, hide_index=True, width="stretch")
        ui.table_download(tab, "methylation by region", "mreg_tbl")

    @staticmethod
    def _region_options(ws, md: ME.MethData) -> dict[str, str]:
        opts = {}
        if md.genes is not None:
            opts["genes"] = "Gene bodies (TSS → TES, scaled)"
        opts.update({k: v for k, v in MD.region_choices(ws, md).items() if k not in ("bodies", "tiles")})
        for n in ws.store(ws.chrom_kind("peaksets")):
            opts[f"set:{n}"] = f"Saved regions: {n}"
        return opts

    @staticmethod
    def _regions(ws, md: ME.MethData, what: str, cap: int = 20000):
        strand = None
        if what == "genes":
            g = md.genes.genes
            if (g["biotype"] == "protein_coding").any():
                g = g[g["biotype"] == "protein_coding"]
            g = g[g["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
            # only genes inside the sequenced span of each chromosome (a region-limited dataset covers a few Mb)
            span = md.cpg.groupby(md.cpg["chrom"].astype(str), observed=True)["pos"].agg(["min", "max"])
            lo = g["chrom"].map(span["min"]).astype(float)
            hi = g["chrom"].map(span["max"]).astype(float)
            g = g[(g["end"] >= lo) & (g["start"] <= hi)]
            reg = g[["chrom", "start", "end", "gene_name"]]
            strand = g["strand"]
        elif what.startswith("set:"):
            reg = ws.store(ws.chrom_kind("peaksets"))[what[4:]].regions
        else:
            reg = MD.get_regions(ws, md, what)
        if len(reg) > cap:
            reg = reg.sample(cap, random_state=0)
            st.caption(f"{cap:,} regions drawn at random from the set.")
        return reg, strand

    def _profiles(self, ws, md: ME.MethData) -> None:
        opts = self._region_options(ws, md)
        c = st.columns([3, 2, 1, 1])
        what = c[0].selectbox("Regions", list(opts), format_func=opts.get, key="mreg_prof_what")
        with c[1]:
            marks = _mark_pick(md, "mreg_prof_marks", multi=True)
        flank = c[2].number_input("Flanks (bp)", 500, 20000, 2000, 500, key="mreg_prof_flank")
        scaled_default = what in ("genes", "cgi")
        scaled = c[3].toggle("Scaled", scaled_default, key=f"mreg_prof_scaled_{what}",
                             help="Scale each region from start to end (genes, islands); off: around the centres "
                                  "(peaks, DMRs).")
        if not marks:
            return
        reg, strand = self._regions(ws, md, what)
        if not len(reg):
            ui.problem("This region set is empty: pick another one, or loosen the cut-offs it was made with.")
            return
        parts = []
        for m in marks:
            ck = f"chrom_{ws.dataset_id()}_meta_{what}_{m}_{flank}_{scaled}_{len(reg)}"
            if ck not in ws.cache:
                ws.cache[ck] = ui.long_task(f"Profile of {ME.MARK_SHORT[m]}", MA.metaplot, md, reg, m, scaled,
                                            int(flank), 40, 3, strand, estimate=5)
            mp = ws.cache[ck].copy()
            mp["series"] = mp["group"] + (f" {ME.MARK_SHORT[m]}" if len(marks) > 1 else "")
            mp["dash"] = {"total": None, "5mC": "dash", "5hmC": "dot"}.get(m)
            parts.append(mp)
        mp = pd.concat(parts, ignore_index=True)
        lab = opts[what].split(" (")[0]
        se = ("TSS", "TES") if what == "genes" else ("start", "end")
        ui.figure(ws, f"mreg_meta_{ui.slug(what)}", MP.metaplot(mp, scaled, f"Methylation across {lab}",
                                                               start=se[0], end=se[1]),
                  lambda: MP.s_metaplot(mp, scaled, f"Methylation across {lab}", start=se[0], end=se[1]),
                  section=SECTION, title=f"Methylation across {lab}",
                  caption=f"{len(reg):,} regions; reads of each group pooled per bin. Solid: 5mC + 5hmC, dashed: "
                          "5mC, dotted: 5hmC.")


    def _heatmaps(self, ws, md: ME.MethData) -> None:
        st.caption("deepTools-style heatmaps: each row is one region (gene, island, peak, DMR…), drawn from upstream "
                   "through the region to downstream; the line plot on top is the mean of the rows (± standard "
                   "error). Split the rows to compare clusters, expression groups or DMR status.")
        opts = self._region_options(ws, md)
        c = st.columns([3, 2, 2, 1])
        what = c[0].selectbox("Regions", list(opts), format_func=opts.get, key="mreg_hm_what")
        with c[1]:
            marks = _mark_pick(md, "mreg_hm_marks", multi=True)
        flank = c[2].slider("Flanks (bp)", 500, 20000, 2000, 500, key="mreg_hm_flank",
                            help="Upstream and downstream of each region (or of its centre when not scaled).")
        scaled = c[3].toggle("Scaled", what in ("genes", "cgi"), key=f"mreg_hm_scaled_{what}",
                             help="Stretch every region to the same length (genes, islands); off: centred.")
        if not marks:
            st.info("Pick at least one mark.", icon=":material/info:")
            return
        groups = list(dict.fromkeys(md.samples["group"].astype(str)))
        c = st.columns([2, 2, 1, 1])
        sort = c[0].selectbox("Sort rows by", ["mean", "delta", "position"], key="mreg_hm_sort",
                              format_func={"mean": "Methylation (high to low)", "delta": "Change between groups",
                                           "position": "Position"}.get)
        by = c[1].selectbox("Methylation of", ["all groups", *groups], key="mreg_hm_by", disabled=sort != "mean")
        n = c[2].number_input("Regions at most", 100, 5000, 1500, 100, key="mreg_hm_n")
        min_cov = c[3].number_input("Reads per bin ≥", 1, 50, 1, key="mreg_hm_cov",
                                    help="Bins with fewer reads (pooled over the group) are left blank.")
        reg, strand = self._regions(ws, md, what, int(n))
        if not len(reg):
            ui.problem("This region set is empty: pick another one, or loosen the cut-offs it was made with.")
            return
        mats: dict[str, pd.DataFrame] = {}
        for mark in marks:
            ck = f"chrom_{ws.dataset_id()}_pmat_{what}_{mark}_{flank}_{scaled}_{len(reg)}_{min_cov}"
            if ck not in ws.cache:
                ws.cache[ck] = ui.long_task(f"Profile heatmap ({ME.MARK_SHORT[mark]})", MA.profile_matrix, md, reg,
                                            mark, scaled, int(flank), 40, int(min_cov), strand, estimate=8)
            for g, m in ws.cache[ck].items():
                mats[f"{g} {ME.MARK_SHORT[mark]}" if len(marks) > 1 else g] = m
        with st.expander("Rows and colours", icon=":material/tune:", expanded=False):
            c = st.columns(3)
            keep_empty = c[0].toggle("Keep regions without data", False, key="mreg_hm_keep",
                                     help="Regions with too few CpGs covered (e.g. genes outside the sequenced part "
                                          "of the genome) are left out by default.")
            mode = c[1].radio("Panels", ["Each group", "Mean of the groups"], key="mreg_hm_mode")
            show_delta = c[2].toggle("Add a Δ panel", len(groups) >= 2, key="mreg_hm_delta",
                                     disabled=len(groups) < 2 or mode != "Each group",
                                     help=f"{groups[-1]} minus {groups[0]}, percentage points." if len(groups) >= 2
                                     else None)
            c = st.columns(3)
            pal = c[0].selectbox("Colours", list(MP.HEAT_PALETTES), key="mreg_hm_pal")
            rng = c[1].radio("Colour range", ["0 to 100 %", "Fit the data"], key="mreg_hm_rng", horizontal=True)
            top = c[2].toggle("Mean profile on top", True, key="mreg_hm_top")
        total = len(next(iter(mats.values())))
        dropped = 0
        if not keep_empty:
            mats, dropped = MA.drop_empty(mats)
        if not len(next(iter(mats.values()))):
            ui.problem("None of these regions has methylation data (are they inside the sequenced part of the "
                       "genome?).", what="No data in these regions")
            return
        split = self._heat_split(ws, md, reg, mats)
        if mode.startswith("Mean"):
            by_mark: dict[str, list] = {}
            for k_, m in mats.items():
                by_mark.setdefault(k_.split(" ")[-1] if len(marks) > 1 else "", []).append(m)
            mats = {("mean of the groups " + mk).strip(): sum(ms) / len(ms) for mk, ms in by_mark.items()}
        delta: tuple[str, ...] = ()
        if show_delta and mode == "Each group" and len(groups) >= 2:
            for mark in marks:
                sfx = f" {ME.MARK_SHORT[mark]}" if len(marks) > 1 else ""
                a_, b_ = f"{groups[-1]}{sfx}", f"{groups[0]}{sfx}"
                if a_ in mats and b_ in mats:
                    nm = f"Δ {groups[-1]} − {groups[0]}{sfx}"
                    mats[nm] = MA.delta_matrix(mats, a_, b_)
                    delta += (nm,)
        order, split_o = MA.order_split({k_: v for k_, v in mats.items() if k_ not in delta}, split, sort,
                                        None if by == "all groups" else by)
        mats = {g: m.loc[order] for g, m in mats.items()}
        if rng.startswith("Fit"):
            allv = np.concatenate([m.to_numpy(float).ravel() for g, m in mats.items() if g not in delta])
            zr = tuple(float(x) for x in np.nanpercentile(allv, [2, 98]))
        else:
            zr = (0.0, 100.0)
        names = self._row_names(reg).reindex(order)
        lab = opts[what].split(" (")[0]
        se = ("TSS", "TES") if what == "genes" else ("start", "end")
        mk = " + ".join(ME.MARK_SHORT[m] for m in marks)
        title = f"{mk} across {lab}"
        scale = MP.HEAT_PALETTES[pal]
        ui.figure(ws, f"mreg_hm_{ui.slug(what)}",
                  MP.profile_heatmap(mats, scaled, title, se[0], se[1], split_o, delta, zr, scale, names, top),
                  lambda: MP.s_profile_heatmap(mats, scaled, title, se[0], se[1], split_o, delta, zr, scale, names,
                                               top),
                  section=SECTION, title=f"Profile heatmap: {lab}",
                  caption=f"{len(order):,} regions (rows, same order in every panel); 40 bins along each region and "
                          "its flanks; reads of each group pooled. Hover a row for its name.")
        if dropped:
            st.caption(f"{dropped:,} of {total:,} regions had no methylation data and were left out (switch on "
                       "*Keep regions without data* under *Rows and colours* to show them).")
        self._heat_rows(ws, md, reg, mats, order, split_o, names, delta, what)

    @staticmethod
    def _row_names(reg: pd.DataFrame) -> pd.Series:
        loc = reg["chrom"].astype(str) + ":" + reg["start"].astype(int).map("{:,}".format) + "-" + \
            reg["end"].astype(int).map("{:,}".format)
        for col in ("gene_name", "name", "nearest_gene"):
            if col in reg:
                return reg[col].astype(str).where(reg[col].notna(), loc) + " · " + loc
        return loc

    def _heat_split(self, ws, md: ME.MethData, reg: pd.DataFrame, mats) -> pd.Series | None:
        from labseq.analysis import methtools as T

        opts = {"none": "Nothing (one block)", "kmeans": "Clusters (k-means)"}
        de = ws.store("de")
        if de and "gene_name" in reg:
            opts["expr"] = "Expression level (RNA-seq)"
        res = MI.results(ws)
        if res:
            opts["dmr"] = "Changed regions (DMR status)"
        if "gene_name" in reg and md.genes is not None:
            opts["cls"] = "Promoter class (HCP / ICP / LCP)"
            opts["list"] = "Your genes or a saved list"
        c = st.columns([2, 2])
        how = c[0].selectbox("Split rows by", list(opts), format_func=opts.get, key="mreg_hm_split")
        rows = next(iter(mats.values())).index
        if how == "kmeans":
            k = c[1].slider("Clusters", 2, 8, 3, key="mreg_hm_k")
            return MA.cluster_rows(mats, k)
        if how == "expr":
            rn = c[1].selectbox("Expression from", list(de), index=len(de) - 1, key="mreg_hm_rna")
            t = de[rn].table
            if "baseMean" not in t:
                st.caption("This RNA-seq result has no mean expression column.")
                return None
            q = T.expression_quintiles(pd.Series(t["baseMean"].to_numpy(), index=t["gene_name"].astype(str)), 5)
            sym = reg.loc[rows, "gene_name"].astype(str).str.upper()
            return sym.map(q).fillna("not in the RNA-seq data")
        if how == "dmr":
            rn = c[1].selectbox("Result", list(res), index=len(res) - 1, key="mreg_hm_dmr")
            sig = res[rn].significant()
            out = pd.Series("no DMR", index=rows, dtype=object)
            r = reg.loc[rows]
            if len(sig):
                for d, sel in (("hyper", sig["log2FoldChange"] > 0), ("hypo", sig["log2FoldChange"] < 0)):
                    hit = MA.overlaps_any(r, sig[sel])
                    out[hit & (out == "no DMR").to_numpy()] = f"{d}methylated DMR"
            return out
        if how == "cls":
            ck = f"chrom_{ws.dataset_id()}_pcls_split"
            if ck not in ws.cache:
                ws.cache[ck] = ui.long_task("Promoter classes", T.promoter_classes, md, estimate=8)[0]
            cl = ws.cache[ck]
            m = cl.drop_duplicates("gene_name").set_index(cl.drop_duplicates("gene_name")["gene_name"].astype(str)
                                                          .str.upper())["cls"]
            return reg.loc[rows, "gene_name"].astype(str).str.upper().map(m).fillna("other")
        if how == "list":
            lists = ws.store("genelists")
            g = reg["gene_name"].dropna().astype(str).unique()
            mine = ui.paste_genes(ws, "mreg_hm", pd.Series(g, index=g), target=c[1])
            if mine:
                sym = reg.loc[rows, "gene_name"].astype(str)
                return pd.Series(np.where(sym.isin(mine), "my genes", "other genes"), index=rows)
            if not lists:
                c[1].caption("Type genes above, or save a gene list from any table or plot.")
                return None
            ln = c[1].selectbox("Gene list", list(lists), key="mreg_hm_gl")
            want = {str(g).upper() for g in lists[ln].genes}
            if ws.counts is not None:
                want |= {str(ws.counts.gene_names.get(g, g)).upper() for g in lists[ln].genes}
            sym = reg.loc[rows, "gene_name"].astype(str).str.upper()
            return pd.Series(np.where(sym.isin(want), ln, "not in the list"), index=rows)
        return None

    def _heat_rows(self, ws, md, reg, mats, order, split, names, delta, what) -> None:
        with st.expander("Rows: table, export, open one in Locus view", icon=":material/table_rows:"):
            tab = pd.DataFrame({"region": names.to_numpy()}, index=order)
            if split is not None:
                tab["block"] = split.to_numpy()
            for g, m in mats.items():
                tab[f"mean {g}"] = m.mean(axis=1).round(1)
            tab = tab.reset_index(drop=True)
            st.dataframe(tab, hide_index=True, height=260, key="mreg_hm_tab")
            ui.table_download(tab, f"heatmap rows {what}", "mreg_hm_dl", index=False)
            c = st.columns([3, 1], vertical_alignment="bottom")
            pick = c[0].selectbox("Region", range(len(order)), format_func=lambda i: str(names.iloc[i]),
                                  key="mreg_hm_row", placeholder="Type to search…")
            if c[1].button("Open in Locus view", key="mreg_hm_go", icon=":material/arrow_forward:",
                           width="stretch"):
                r = reg.loc[order[pick]]
                ui.open_page("meth_locus", mloc_text=f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}",
                             mloc_goto=f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}")
            if split is not None and "gene_name" in reg:
                c = st.columns([3, 1], vertical_alignment="bottom")
                lv = c[0].selectbox("Save one block as a gene list", list(dict.fromkeys(split)), key="mreg_hm_blk")
                if c[1].button("Save", key="mreg_hm_save", icon=":material/bookmark_add:", width="stretch"):
                    genes = reg.loc[split.index[split == lv], "gene_name"].astype(str).tolist()
                    nm = ui.save_gene_list(ws, f"Heatmap {what}: {lv}", genes, "Methylation profile heatmap")
                    st.toast(f"Saved '{nm}' ({len(genes)} genes).", icon=":material/bookmark_added:")

    def _landscape(self, ws, md: ME.MethData) -> None:
        mark = _mark_pick(md, "mreg_land_mark")
        min_cov = st.number_input("Reads at least", 1, 100, 5, key="mreg_land_cov")
        kinds = {"cgi": "CpG islands", "shores": "Shores (≤ 2 kb)", "shelves": "Shelves (2-4 kb)",
                 "tiles": "Open sea (1 kb windows)"}
        levels = {}
        for k, lab in kinds.items():
            reg = ME.build_regions(md, k)
            if k == "tiles":  # windows away from islands, shores and shelves
                near = pd.concat([ME.build_regions(md, x) for x in ("cgi", "shores", "shelves")])
                reg = reg[~MA.overlaps_any(reg, near)]
            lev = MA.region_levels(md, reg, mark, int(min_cov), 1)
            if lev.notna().any().any():
                levels[lab] = lev
        if not levels:
            ui.problem("No region of these types has enough reads. Lower 'Reads at least', or pick other region types.", what="No data")
            return
        groups = md.samples["group"].astype(str)
        ui.figure(ws, f"mreg_land_{mark}", MP.region_boxes(levels, groups, "From CpG islands to the open sea"),
                  lambda: MP.s_region_boxes(levels, groups, "From CpG islands to the open sea"), section=SECTION,
                  title="CpG islands, shores, shelves, open sea",
                  caption="Islands are found from CpG density in the data (≥ 7 CpGs per 100 bp over ≥ 300 bp). "
                          "Methylation usually rises from islands to the open sea; changes in shores often track "
                          "gene expression (Irizarry et al. 2009).")

    def _classes(self, ws, md: ME.MethData) -> None:
        from labseq.analysis import methtools as T

        mark = _mark_pick(md, "mreg_cls_mark")
        c = st.columns(2)
        with c[0]:
            d = T.density_vs_meth(md, mark)
            ui.figure(ws, f"mreg_dens_{mark}", MP.density2d(d, "density", "meth", "CpG density and methylation",
                                                            "CpGs per 100 bp (1 kb windows)", "% methylation"),
                      lambda: MP.s_density2d(d, "density", "meth", "CpG density and methylation",
                                             "CpGs per 100 bp", "% methylation"), section=SECTION,
                      title="CpG density vs methylation",
                      caption="CpG-poor DNA is mostly methylated; CpG-rich windows (islands) mostly unmethylated.")
        if md.genes is None:
            with c[1]:
                ui.problem("Promoter classes need gene models (choose the genome or a GTF on the Import page).",
                           what="No gene models")
            return
        src = MD.sequences(md)
        pc, how = T.promoter_classes(md, src, mark)
        gcols = [x for x in pc.columns if x.startswith("% ")]
        with c[1]:
            levels = {k: pc.loc[pc["cls"] == k, gcols].rename(columns=lambda x: x[2:]) for k in ("HCP", "ICP", "LCP")
                      if (pc["cls"] == k).any()}
            groups = pd.Series({g[2:]: g[2:] for g in gcols})
            ui.figure(ws, f"mreg_pcls_{mark}", MP.region_boxes(levels, groups, "Methylation by promoter class"),
                      lambda: MP.s_region_boxes(levels, groups, "Methylation by promoter class"), section=SECTION,
                      title="Promoter classes",
                      caption="HCP: high-CpG promoters (CpG o/e > 0.75, GC > 55 %), ICP: intermediate, LCP: low "
                              "(o/e < 0.48), after Weber et al. 2007. HCPs stay unmethylated even when silent; LCPs "
                              "are methylated unless active.")
        self._oe_scatter(ws, md, pc, gcols, mark)
        st.caption(("CpG o/e and GC from the genome sequence." if how == "sequence" else
                    ":orange[●] No genome sequence: CpG o/e estimated from the CpGs in the data with a mouse-average "
                    "GC of 42 %; add the genome FASTA on the Import page for exact classes.")
                   + f" {len(pc):,} promoters: " + ", ".join(f"{k} {int((pc['cls'] == k).sum()):,}"
                                                            for k in ("HCP", "ICP", "LCP")))
        ui.table_download(pc, "promoter classes", "mreg_pcls_tbl")


    @staticmethod
    def _oe_scatter(ws, md: ME.MethData, pc: pd.DataFrame, gcols: list[str], mark: str) -> None:
        groups = [g[2:] for g in gcols]
        d = pc.assign(meth=pc[gcols].mean(axis=1)).dropna(subset=["meth"]).copy()
        d["gene_name"] = d["gene_name"].astype(str)
        if len(groups) >= 2:
            d["delta"] = d[f"% {groups[-1]}"] - d[f"% {groups[0]}"]
        de = ws.store("de")
        numeric = {f"% methylation, {g}": (f"% {g}", False) for g in groups}
        if "delta" in d:
            numeric = {f"Δ methylation ({groups[-1]} − {groups[0]})": ("delta", True), **numeric}
        if de:
            t = de[list(de)[-1]].table
            sym = t.assign(s=t["gene_name"].astype(str).str.upper()).drop_duplicates("s").set_index("s")
            up = d["gene_name"].str.upper()
            d["RNA log2FC"] = up.map(sym["log2FoldChange"])
            if "baseMean" in sym:
                d["expression (log10 mean)"] = np.log10(up.map(sym["baseMean"]).astype(float) + 1)
                numeric["Expression (log10 mean counts)"] = ("expression (log10 mean)", False)
            numeric["RNA log2FC"] = ("RNA log2FC", True)
        ys = {"Mean of the groups": "meth", **{f"{g} only": f"% {g}" for g in groups}}
        if "delta" in d:
            ys[f"Δ ({groups[-1]} − {groups[0]})"] = "delta"
        yk = st.radio("Y axis", list(ys), horizontal=True, key="mreg_oe_y")
        yc = ys[yk]
        top_by = {"most methylated": ("meth", True), "least methylated": ("meth", False)}
        if "delta" in d:
            top_by.update({"largest gain": ("delta", True), "largest loss": ("delta", False)})
        ui.scatter_toolkit(
            ws, f"mreg_oe_{mark}", d, "cpg_oe", yc, title="CpG o/e and methylation of promoters",
            xlab="CpG observed / expected (TSS −700 to +500)",
            ylab="Δ methylation (percentage points)" if yc == "delta" else f"% methylation ({yk.lower()})",
            name="gene_name", colors={"Promoter class": "cls"}, numeric=numeric,
            cutoffs=[("x", 0.48, "LCP | ICP (0.48)"), ("x", 0.75, "ICP | HCP (0.75)")]
            + ([("y", 0.0, "no change")] if yc == "delta" else []),
            top_by=top_by, section=SECTION, what="promoters",
            caption="One dot per promoter; hover for the gene. Classes after Weber et al. 2007.")


MODULE = MethRegions(
    id="meth_regions",
    name="Regions & profiles",
    category="Annotation & signal",
    description="Methylation of promoters, CpG islands, shores, gene bodies, peaks or your BED per group; "
                "metaplots across genes, islands and peaks.",
    icon=":material/stacked_line_chart:",
    requires=("meth",),
    order=30,
    assays=("meth",),
)
