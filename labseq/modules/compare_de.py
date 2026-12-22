"""Compare DE results: overlaps (UpSet / Venn), fold change vs fold change with quadrants, concordance and RRHO,
fold changes across many comparisons with trend clusters, and enrichment across comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import compare as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Comparisons"
NUM = {c: st.column_config.NumberColumn(format="%.2f") for c in ("lfc_a", "lfc_b")}


def de_sets(ws: Workspace, names: list[str], direction: str) -> dict[str, set[str]]:
    out = {}
    for n in names:
        sig = ws.store("de")[n].significant()
        if direction == "Up":
            sig = sig[sig["log2FoldChange"] > 0]
        elif direction == "Down":
            sig = sig[sig["log2FoldChange"] < 0]
        label = n if direction == "Up and down" else f"{n} ({direction.lower()})"
        out[label] = set(sig.index)
    return out


def _save_and_go(ws: Workspace, name: str, genes: list[str], source: str, target: str) -> None:
    used = ui.save_gene_list(ws, name, genes, source)
    if target == "enrich_ora":
        ui.open_page("enrich_ora", ora_source="Saved gene lists", ora_lists=[used])
    else:
        st.toast(f"Saved '{used}' ({len(genes)} genes)")


def gene_list_buttons(ws: Workspace, genes: list[str], default_name: str, key: str, source: str) -> None:
    """Save a set of genes as a list, optionally straight into GO enrichment."""
    c = st.columns([2, 1, 1])
    nm = c[0].text_input("Name", default_name, key=f"{key}_name", label_visibility="collapsed")
    if c[1].button("Save as gene list", key=f"{key}_save", icon=":material/bookmark_add:", width="stretch",
                   disabled=not genes):
        _save_and_go(ws, nm, genes, source, "")
    if c[2].button("Save and test for GO", key=f"{key}_go", icon=":material/hub:", width="stretch",
                   disabled=not genes, help="Opens GO & pathway enrichment with this list selected."):
        _save_and_go(ws, nm, genes, source, "enrich_ora")


def shared_note(store, names: list[str]) -> None:
    """Warn when comparisons use the same samples: they then agree (or disagree) without any biology."""
    from itertools import combinations

    hits, seen = [], set()
    for a, b in combinations(names, 2):
        sh = C.shared_samples(store[a], store[b])
        if sh["all"]:  # the same samples in another method or model: agreement is expected
            seen.add("all")
        elif sh["same"] or sh["opposite"]:
            seen.update(k for k in ("same", "opposite") if sh[k])
            hits.append((a, b, sh["same"] or sh["opposite"]))
    if hits:
        a, b, ids = hits[0]
        more = f" and {len(hits) - 1} more pair{'s' if len(hits) > 2 else ''}" if len(hits) > 1 else ""
        look = "look alike" if "same" in seen else "look opposite"
        r = " or ".join([*(["+0.5"] if "same" in seen else []), *(["−0.5"] if "opposite" in seen else [])])
        st.warning(f"**{a}** and **{b}**{more} share samples ({', '.join(ids[:6])}{' …' if len(ids) > 6 else ''}). "
                   f"Chance differences in the shared group then appear in both, so the comparisons {look} even "
                   f"without a real effect: their fold changes correlate at about {r}. Read the correlation and "
                   "the overlap with care. For a fair test give each comparison its own control samples, or compare "
                   "the two test groups directly.", icon=":material/warning:")
    elif "all" in seen:
        st.caption(":material/info: These comparisons test the same samples (with another method or model), so "
                   "they agree by design.")


class CompareDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Compare comparisons")
        if not ui.needs(ws, self):
            return
        store = ws.store("de")
        if len(store) < 2:
            ui.note("Run at least two comparisons on the Differential expression page "
                    "(e.g. KO vs WT in untreated and in treated cells).")
            return
        names_all = pd.concat([r.table["gene_name"] for r in store.values()])
        names_all = names_all[~names_all.index.duplicated()]
        tabs = ui.tabs(["Overlaps (UpSet / Venn)", "Fold change vs fold change", "Across comparisons",
                        "Enrichment across comparisons", "Interaction test"])
        with tabs[0]:
            self._overlaps(ws, store, names_all)
        with tabs[1]:
            self._fc(ws, store, names_all)
        with tabs[2]:
            self._across(ws, store, names_all)
        with tabs[3]:
            self._enrichment(ws, store)
        with tabs[4]:
            self._interaction(ws)

    # ------------------------------------------------------------- overlaps
    def _overlaps(self, ws, store, names_all) -> None:
        c = st.columns([3, 1, 1])
        picked = c[0].multiselect("Comparisons", list(store), default=list(store)[:4], key="cmp_sets")
        direction = c[1].selectbox("Genes", ["Up and down", "Up", "Down"], key="cmp_dir")
        split = c[2].toggle("Up and down as separate sets", False, key="cmp_split", disabled=direction != "Up and down")
        if len(picked) < 2:
            st.info("Pick at least two comparisons.")
            return
        shared_note(store, picked)
        sets = {**de_sets(ws, picked, "Up"), **de_sets(ws, picked, "Down")} if (
            split and direction == "Up and down") else de_sets(ws, picked, direction)
        inter = C.intersections(sets, 1, 500)
        sizes = {k: len(v) for k, v in sets.items()}
        if inter.empty:
            st.info("No gene is significant in these comparisons with the current cut-offs. Raise the FDR or lower the minimum fold change.")
            return
        inter = ui.upset_controls("cmp_up", inter)
        ev = ui.figure(ws, f"cmp_upset_{ui.slug('_'.join(sets))[:60]}", P.upset(inter, sizes),
                       lambda: S.upset(inter, sizes), section=SECTION, title="UpSet: " + ", ".join(picked),
                       select=True, caption="Click a bar to see its genes.")
        clicked = P.selected_gene_ids(ev)
        if clicked and clicked[0] in set(inter["label"]):
            st.session_state["cmp_inter"] = int(inter.index[inter["label"] == clicked[0]][0])
        if 2 <= len(sets) <= 3:
            vc = C.venn_counts(sets)
            ui.figure(ws, f"cmp_venn_{ui.slug('_'.join(sets))[:60]}", P.venn(vc, list(sets)),
                      lambda: S.venn(vc, list(sets)), section=SECTION, title="Venn: " + ", ".join(sets))
        st.subheader("Genes per intersection")
        cur = st.session_state.get("cmp_inter", 0)
        # the stored choice can be stale or a label (when the comparisons or direction changed): start over
        if not isinstance(cur, int) or isinstance(cur, bool) or not 0 <= cur < len(inter):
            st.session_state["cmp_inter"] = 0
        pick = st.selectbox("Intersection", list(range(len(inter))),
                            format_func=lambda i: f"{inter.loc[i, 'label']} only ({inter.loc[i, 'size']})",
                            key="cmp_inter")
        genes = inter.loc[pick, "genes"]
        tbl = pd.DataFrame({"gene_name": [names_all.get(g, g) for g in genes]}, index=pd.Index(genes, name="gene_id"))
        for n in picked:
            tbl[f"log2FC {n}"] = store[n].table["log2FoldChange"].reindex(genes).values
        ui.gene_table(tbl, "cmp_inter_tbl", title=f"{inter.loc[pick, 'label']} only", height=260,
                      show_label="Keep the genes I click as a selection", what="genes")
        gene_list_buttons(ws, genes, f"{inter.loc[pick, 'label']} only", "cmp_inter", "overlap")
        full = inter.drop(columns=["genes"]).assign(genes=inter["genes"].map(
            lambda g: ";".join(str(names_all.get(x, x)) for x in g)))
        ui.table_download(full, "intersections", "cmp_inter_tbl_all", index=False)

    # ---------------------------------------------------------------- FC
    def _fc(self, ws, store, names_all) -> None:
        c = st.columns(4)
        a = c[0].selectbox("First (x axis)", list(store), 0, key="cmp_fc_a")
        b = c[1].selectbox("Second (y axis)", list(store), 1, key="cmp_fc_b")
        n_lab = c[2].number_input("Label top genes", 0, 100, 10, key="cmp_fc_nlab")
        shr = c[3].toggle("Shrunk fold changes", False, key="cmp_fc_shr",
                          help="Less noisy for low-count genes, if both comparisons have them.")
        lab_key = "cmp_fc_labels"
        ui.label_box(lab_key)
        if a == b:
            st.info("The same comparison is chosen on both axes: pick a different one on the y axis.",
                    icon=":material/info:")
            return
        ra, rb = store[a], store[b]
        col = "log2FoldChange_shrunk" if (shr and "log2FoldChange_shrunk" in ra.table
                                          and "log2FoldChange_shrunk" in rb.table) else "log2FoldChange"
        m = C.fc_table(ra.table, rb.table, min(ra.settings.alpha, rb.settings.alpha),
                       min(ra.settings.lfc_threshold, rb.settings.lfc_threshold), col)
        conc = C.concordance(m)
        shared_note(store, [a, b])
        cc = st.columns(4)
        cc[0].metric("Pearson r, all genes", f"{conc['pearson_all']:.2f}")
        cc[1].metric("Pearson r, significant in either", f"{conc['pearson_sig']:.2f}")
        cc[2].metric("Same direction (significant in either)", f"{conc['same_direction_either']:.0f}%",
                     help=f"{int(conc['n_either'])} genes")
        cc[3].metric("Same direction (significant in both)",
                     f"{conc['same_direction_both']:.0f}%" if np.isfinite(conc["same_direction_both"]) else "–",
                     help=f"{int(conc['n_both'])} genes")
        tk = "cmp_fc_tbl"
        picks = ui.table_picks(tk)
        labels = ui.parse_list(st.session_state.get(lab_key, "")) + picks
        ev = ui.figure(ws, f"cmp_fc_{ui.slug(a + '_' + b)[:60]}", P.fc_scatter(m, a, b, int(n_lab), labels),
                       lambda: S.fc_scatter(m, a, b, int(n_lab), labels), section=SECTION,
                       title=f"Fold change: {a} vs {b}", select=True,
                       caption="Numbers in the corners: genes significant in at least one comparison, per quadrant.")
        ui.selection_actions(ws, P.selected_gene_ids(ev), "cmp_fc", names_all, lab_key)

        with st.container(border=True):
            st.markdown("**Quadrants**: save the genes of one quadrant as a list (e.g. for GO).")
            req = st.radio("Genes", ["either", "both", "all"], horizontal=True, key="cmp_q_req",
                           format_func={"either": "Significant in at least one", "both": "Significant in both",
                                        "all": "All genes"}.get)
            q = C.quadrant_genes(m, req)
            qc_ = st.columns(4)
            for i, (qk, (label, _sa, _sb)) in enumerate(C.QUADRANTS.items()):
                with qc_[i]:
                    st.markdown(f"**{label}**  \n{len(q[qk]):,} genes")
                    if st.button("Save", key=f"cmp_q_save_{qk}", icon=":material/bookmark_add:", width="stretch",
                                 disabled=not q[qk]):
                        _save_and_go(ws, f"{label} ({a} / {b})", q[qk], "quadrant", "")
                    if st.button("Test for GO", key=f"cmp_q_go_{qk}", icon=":material/hub:", width="stretch",
                                 disabled=not q[qk]):
                        _save_and_go(ws, f"{label} ({a} / {b})", q[qk], "quadrant", "enrich_ora")

        if st.toggle("Rank-rank overlap (RRHO)", False, key="cmp_rrho",
                     help="Compares the whole rankings, not only significant genes: hot corners mean the two "
                          "comparisons change the same genes in the same (bottom-left, top-right) or opposite "
                          "(other corners) direction."):
            sa = ra.table.dropna(subset=["pvalue"])
            sb = rb.table.dropna(subset=["pvalue"])
            score_a = np.sign(sa[col]) * -np.log10(sa["pvalue"].clip(lower=1e-300))
            score_b = np.sign(sb[col]) * -np.log10(sb["pvalue"].clip(lower=1e-300))
            steps = st.slider("Resolution (steps)", 20, 100, 40, 10, key="cmp_rrho_steps")
            mat, edges = C.rrho(score_a, score_b, int(steps))
            ui.figure(ws, f"cmp_rrho_{ui.slug(a + '_' + b)[:60]}", P.rrho_map(mat, edges, a, b),
                      lambda: S.rrho_map(mat, edges, a, b), section=SECTION, title=f"RRHO: {a} vs {b}",
                      caption="-log10 hypergeometric p of the overlap between the top genes of both rankings.")
        mt = m.rename(columns={"lfc_a": f"log2FC {a}", "lfc_b": f"log2FC {b}"})
        ui.gene_table(mt, tk, title="Genes (click to label them on the plot)", height=300,
                      column_config={f"log2FC {a}": st.column_config.NumberColumn(format="%.2f"),
                                     f"log2FC {b}": st.column_config.NumberColumn(format="%.2f"),
                                     "padj_a": st.column_config.NumberColumn(format="%.2e"),
                                     "padj_b": st.column_config.NumberColumn(format="%.2e")},
                      download_name=f"FC {a} vs {b}")

    # ------------------------------------------------------------- across
    def _across(self, ws, store, names_all) -> None:
        c = st.columns([3, 1])
        picked = c[0].multiselect("Comparisons (columns)", list(store), default=list(store)[:6], key="cmp_mh_pick")
        mine = ui.paste_genes(ws, "cmp_mh_gl", names_all, note=ui.ONLY_YOURS)
        src = c[1].radio("Genes", ["Top DE genes", "Saved list / pathway"], key="cmp_mh_src", disabled=bool(mine))
        if len(picked) < 2:
            st.info("Pick at least two comparisons.")
            return
        if mine:
            genes = mine
        elif src == "Top DE genes":
            n = st.slider("Genes (most significant in any comparison)", 10, 500, 60, 10, key="cmp_mh_n")
            best = pd.concat([store[p].significant()["pvalue"] for p in picked]).groupby(level=0).min()
            genes = list(best.sort_values().index[: int(n)])
        else:
            lists = ui.gene_list_input(ws, "cmp_mh_gl", names_all, "Genes", paste=False)
            genes = list(dict.fromkeys(g for v in lists.values() for g in v))
        if not genes:
            st.info("No genes: lower the cut-offs or pick a list.")
            return
        mat = C.lfc_matrix({p: store[p].table for p in picked}, genes)
        shown = mat.copy()
        shown.index = [str(names_all.get(g, g)) for g in mat.index]
        shown = shown[~shown.index.duplicated()]
        ccol = st.toggle("Cluster comparisons", False, key="cmp_mh_ccol")
        ui.figure(ws, f"cmp_mh_{len(picked)}_{len(genes)}", P.lfc_heatmap(shown, cluster_cols=ccol),
                  lambda: S.lfc_heatmap(shown, cluster_cols=ccol), section=SECTION,
                  title=f"log2FC across {len(picked)} comparisons",
                  caption="Rows (genes) are clustered; colour = log2 fold change in each comparison.")
        if len(picked) >= 3:
            st.subheader("Trend clusters")
            c = st.columns(2)
            k = c[0].number_input("Clusters", 2, 12, 4, key="cmp_tr_k")
            scaled = c[1].toggle("Compare shapes (z-score each gene)", True, key="cmp_tr_z")
            cl = C.trend_clusters(mat, int(k), scale=scaled)
            ui.figure(ws, f"cmp_trend_{len(picked)}_{len(genes)}_{k}", P.trend_lines(mat, cl, scaled=scaled),
                      lambda: S.trend_lines(mat, cl, scaled=scaled), section=SECTION, title="Trend clusters",
                      caption="Genes grouped by how their fold change moves across the comparisons.")
            if st.button("Save the clusters as gene lists", key="cmp_tr_save", icon=":material/bookmark_add:"):
                for cn in sorted(cl.unique()):
                    ui.save_gene_list(ws, f"Trend cluster {cn}", list(cl.index[cl == cn]), "trend cluster")
                st.toast("Saved. Test them on the GO & pathway page.")

    # ---------------------------------------------------------- enrichment
    def _enrichment(self, ws, store) -> None:
        from labseq.analysis.enrichment import ora
        from labseq.modules.enrich_ora import gene_key, gene_lists

        st.write("GO terms or pathways of the up and down genes of several comparisons in one dot plot "
                 "(like clusterProfiler's compareCluster).")
        picked = st.multiselect("Comparisons", list(store), default=list(store)[:4], key="cmp_en_pick")
        dirs = st.multiselect("Gene lists", ["Up", "Down"], default=["Up", "Down"], key="cmp_en_dirs")
        sel = ui.gene_set_picker("cmp_en", ws)
        if sel is None or not picked:
            self._gsea_compare(ws, store)
            return
        lib, sets = sel
        top = st.slider("Terms per list", 2, 15, 5, key="cmp_en_top")
        key = f"cmp_en::{lib}::{'|'.join(picked)}::{'|'.join(dirs)}"
        if st.button("Run", type="primary", key="cmp_en_run", icon=":material/play_arrow:"):
            def job():
                out = {}
                for p in picked:
                    r = store[p]
                    lists, bg = gene_lists(r, gene_key(r, sets))
                    for d, genes in lists.items():
                        if d.split(" ")[0] in dirs:
                            out[f"{p} · {d.split(' ')[0].lower()}"] = ora(genes, sets, bg, lib).table
                return out

            ws.cache[key] = ui.long_task("Testing gene sets", job, estimate=10 * len(picked))
        tables = ws.cache.get(key)
        if tables:
            tables = {k_: v for k_, v in tables.items() if not v.empty}
            if tables:
                ui.figure(ws, f"cmp_en_{ui.slug(lib)}_{len(tables)}", P.ora_compare(tables, int(top)),
                          lambda: S.ora_compare(tables, int(top)), section=SECTION,
                          title=f"Enrichment across comparisons ({lib})")
            else:
                st.info("No term is enriched with these settings. Try another gene set library, or loosen the cut-offs to include more genes.")
        self._gsea_compare(ws, store)

    def _gsea_compare(self, ws, store) -> None:
        gs = ws.store("gsea")
        if not gs:
            return
        st.subheader("GSEA across comparisons")
        libs = sorted({r.library for r in gs.values()})
        lib = st.selectbox("Library", libs, key="cmp_gsea_lib")
        tables = {n.split(" · ")[0]: r.table for n, r in gs.items() if r.library == lib and not r.table.empty}
        if len(tables) < 2:
            st.caption("Run GSEA with this library for at least two comparisons to compare them here.")
            return
        top = st.slider("Gene sets per comparison", 2, 15, 6, key="cmp_gsea_top")
        ui.figure(ws, f"cmp_gsea_{ui.slug(lib)}_{len(tables)}", P.gsea_compare(tables, int(top)),
                  lambda: S.gsea_compare(tables, int(top)), section=SECTION, title=f"GSEA across comparisons ({lib})",
                  caption="Colour = NES (direction), size = -log10 FDR.")

    # ---------------------------------------------------------- interaction
    def _interaction(self, ws) -> None:
        st.write("Comparing two volcano plots by eye cannot tell whether an effect really differs between conditions "
                 "(e.g. whether the KO changes a gene more in treated than in untreated cells). The interaction test "
                 "in DESeq2 answers exactly that: ~ treatment + genotype + treatment:genotype, testing the "
                 "interaction term (the difference of differences).")
        factors = ws.factor_columns()
        if len(factors) < 2:
            st.info("The sample sheet needs two columns of groups (e.g. genotype and treatment).")
            return
        from labseq.analysis.deseq import DESettings
        from labseq.modules.rnaseq_de import guess_reference, run_and_store

        samples = ws.active_samples()

        def levels(f):
            return sorted(v for v in samples[f].astype(str).unique() if v not in ("", "nan"))

        with st.container(border=True):
            c = st.columns(3)
            f1 = c[0].selectbox("Main factor (e.g. genotype)", factors, key="cmp_int_f1")
            l1 = levels(f1)
            r1 = c[1].selectbox("Its reference", l1, index=guess_reference(l1), key=f"cmp_int_r1_{f1}")
            t1 = c[2].selectbox("Its test level", [x for x in l1 if x != r1], key=f"cmp_int_t1_{f1}")
            c = st.columns(3)
            f2 = c[0].selectbox("Condition (e.g. treatment)", [f for f in factors if f != f1], key="cmp_int_f2")
            l2 = levels(f2)
            r2 = c[1].selectbox("Its reference", l2, index=guess_reference(l2), key=f"cmp_int_r2_{f2}")
            t2 = c[2].selectbox("Its other level", [x for x in l2 if x != r2], key=f"cmp_int_t2_{f2}")
            c = st.columns(3)
            engine = c[0].radio("Method", ["deseq2", "limma"], horizontal=True, key="cmp_int_engine",
                                format_func={"deseq2": "DESeq2", "limma": "limma-voom"}.get)
            alpha = c[1].number_input("Adjusted p-value cut-off", 0.0001, 0.5, 0.05, 0.01, format="%.4f",
                                      key="cmp_int_alpha")
            lfc = c[2].number_input("|log2 fold change| at least", 0.0, 10.0, 1.0, 0.25, key="cmp_int_lfc")
            st.caption(f"Model ~ {f2} + {f1} + {f2}:{f1}. Tests whether the {t1} vs {r1} difference is different "
                       f"in {t2} than in {r2}. Positive log2FC = the {t1} effect is larger in {t2}.")
            run = st.button("Run the interaction test", type="primary", key="cmp_int_go",
                            icon=":material/play_arrow:", disabled=not (t1 and t2))
        if run:
            s = DESettings(f1, r1, t1, [], alpha=float(alpha), lfc_threshold=float(lfc), engine=engine,
                           test="interaction", factor2=f2, reference2=r2, target2=t2)
            try:
                st.session_state["cmp_int_last"] = run_and_store(ws, s)
            except ValueError as e:
                ui.problem(e, what="The interaction test could not be run")
        done = [n for n, r in ws.store("de").items() if r.settings.test == "interaction"]
        if not done:
            return
        pick = st.selectbox("Interaction result", done[::-1], key="cmp_int_pick",
                            index=done[::-1].index(st.session_state["cmp_int_last"])
                            if st.session_state.get("cmp_int_last") in done else 0)
        res = ws.store("de")[pick]
        sm = res.summary()
        st.markdown(f"**{sm['up'] + sm['down']:,} genes** whose {res.settings.target} effect differs between "
                    f"{res.settings.target2} and {res.settings.reference2} ({sm['up']:,} larger, {sm['down']:,} "
                    "smaller).")
        args = dict(alpha=res.settings.alpha, lfc=res.settings.lfc_threshold, title=res.name, n_labels=15)
        ui.figure(ws, f"cmp_int_volcano_{ui.slug(pick)}", P.volcano(res.table, **args),
                  lambda: S.volcano(res.table, **args), section=SECTION, title=f"Volcano: {res.name}")
        cols = [c_ for c_ in ("gene_name", "baseMean", "log2FoldChange", "pvalue", "padj") if c_ in res.table]
        ui.gene_table(res.table[cols].sort_values("pvalue"), f"cmp_int_tbl_{ui.slug(pick)}",
                      title="Genes", download_name=f"interaction {pick}")
        if st.button("Open in Differential expression (all plots)", key="cmp_int_open",
                     icon=":material/open_in_new:"):
            ui.open_page("rnaseq_de", de_pick=pick)

MODULE = CompareDE(
    id="compare_de",
    name="Compare comparisons",
    category="Bulk RNA-seq",
    description="UpSet and Venn overlaps (click a bar for its genes), fold change vs fold change with quadrant "
                "export, concordance and RRHO, fold changes across comparisons with trend clusters, enrichment across "
                "comparisons and the interaction test.",
    icon=":material/join_inner:",
    requires=("de",),
    order=30,
)
