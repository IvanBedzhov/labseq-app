"""Open a single-cell file (.h5ad, 10x, BD Rhapsody, Seurat .rds, .h5mu, .loom), confirm its columns, and check whether the design allows a comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from labseq import autosave, suggest, ui
from labseq import scui as SU
from labseq.analysis import singlecell as A
from labseq.core import sc_readers as R
from labseq.core import singlecell as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

ICON = {"good": ":material/check_circle:", "care": ":material/warning:", "poor": ":material/error:"}
FROM_NAMES = "sample_from_cell_names"


EXAMPLE = ("**Real, published data:** 14,349 cells of the ovaries of 4 young (3 months) and 4 old (9 months) mice, 10 cell types. Isola et al. 2024, *Nature "
         "Aging*, [doi:10.1038/s43587-023-00552-5](https://doi.org/10.1038/s43587-023-00552-5), licence CC BY 4.0, from CZ CELLxGENE. Every cell of all 8 mice is "
         "in it. To make the file smaller only the raw counts are kept, for the genes seen in at least 10 cells; the app normalises them for the plots.")


def load_example(ws: Workspace, progress=None) -> str:
    from labseq.analysis import sc_ovary as O

    sd = C.load(C.scan(O.example_file(progress)), progress=progress)
    sd.label, sd.source = O.LABEL, O.SOURCE
    return ws.place(sd, True)[0]


def show_checks(checks: list[A.Check], link: bool = False) -> None:
    """``link``: a way to the sample table, for the other pages, when a check asks to add something there."""
    for level, fn in (("poor", st.error), ("care", st.warning), ("note", st.info), ("good", st.success)):
        t = [c.text for c in checks if c.level == level]
        if t:
            fn("\n".join(f"- {x}" for x in t) if len(t) > 1 else t[0], icon=ICON[level])
    if link and "sc_import" in ui.PAGES and any("'Samples & conditions'" in c.text for c in checks):
        st.page_link(ui.PAGES["sc_import"], label="Samples & conditions", icon=":material/group:")


def design_line(sd: C.SCData) -> None:
    """One short line for the pages that don't test genes: the full text is on the Open page."""
    n = sum(c.level in ("care", "poor") for c in A.check_design(sd))
    if n:
        c = st.columns([4, 1], vertical_alignment="center")
        c[0].caption(f":material/warning: {n} thing{'s' * (n != 1)} about the design to keep in mind when you read this page.")
        if "sc_import" in ui.PAGES:
            c[1].page_link(ui.PAGES["sc_import"], label="Read them", icon=":material/group:")


def saved_comparisons(ws: Workspace) -> pd.DataFrame:
    """One row per comparison of genes that was run."""
    rows = []
    for n, r in SU.store(ws, "scde").items():
        c, s = r.comparison, r.summary()
        one = r.untested
        rows.append({"Title": n, "Compared": f"{r.settings.target} vs {r.settings.reference}", "By": SU.name_of(c.column) if c else "Condition",
                     "Cells": (r.cells_text or "all") if c else "all", "Cell types": len(r.results), "Up": None if one else s["up"], "Down": None if one else s["down"],
                     "Tested": "no, one sample" if one else "yes"})
    return pd.DataFrame(rows)


NEXT = {"sc_umap": "Look at the UMAP", "sc_genes": "See where your gene is on", "sc_composition": "Compare how many cells of each type there are",
        "sc_de": "Test which genes differ between two groups", "sc_scores": "Look at the cell cycle and at gene scores", "sc_results": "Read the main findings"}


class ScImport(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Open a single-cell file")
        st.write("Start from the processed **.h5ad** of your facility, or from counts as they come from the sequencer's software (10x Cell "
                 "Ranger, BD Rhapsody) or from Seurat (.rds), .h5mu and .loom. In an analysed file, cell types, UMAP, samples and values are used "
                 "exactly as they are; new clusters and maps are saved next to them. Raw counts go to *Prepare raw files* first. Your file "
                 "itself is never changed, and nothing leaves this computer.")
        st.info(SU.NEW, icon=":material/new_releases:")
        sd = SU.data(ws)
        if sd is None:
            SU.gone_note(ws)
            autosave.start_panel(ws)
            t_file, t_ex = ui.tabs(["Your file", "Example data"], key="sci_tabs")
        else:  # a new key after every opening, so that the file just opened is in front
            t_open, t_file, t_ex = ui.tabs(["Open now", "Another file", "Example data"], key=f"sci_tabs_{st.session_state.get('_sci_n', 0)}")
            with t_open, ui.guarded("The open file"):
                self._loaded(ws, sd)
        with t_file:
            self._file(ws)
        with t_ex:
            with st.container(border=True):
                st.markdown("##### Ageing mouse ovary")
                st.markdown(EXAMPLE)
                st.caption("The first time 35 MB are downloaded from the app's page on GitHub; afterwards it opens from this computer.")
                if st.button("Load example data", key="sci_ex", icon=":material/play_arrow:", type="primary"):
                    try:
                        ui.long_task("Opening the ovary example", load_example, ws, estimate=40)
                    except FileNotFoundError as e:
                        ui.problem(str(e), what="The example could not be opened")
                    else:
                        self._opened()

    @staticmethod
    def _opened() -> None:
        st.session_state["_sci_n"] = st.session_state.get("_sci_n", 0) + 1
        st.rerun()

    # ----------------------------------------------------------------- a new file
    def _file(self, ws: Workspace) -> None:
        most = ui.drop_limit("sci_path")
        st.markdown("**Browse…** opens a file of any size where it is, without copying it. Use it for single-cell files.")
        path = ui.path_input("Single-cell file or folder", "sci_path", kind="any", placeholder="/data/embryos.h5ad  ·  a .h5ad, .h5, .h5mu, .rds, .loom or a folder",
                             drop_types=["h5ad", "h5", "h5mu", "rds", "loom"], max_drop_mb=most,
                             help="An analysed .h5ad; 10x Genomics output (.h5 or the matrix folder, also a folder of several samples); BD Rhapsody "
                                  "(the MolsPerCell MEX folder with its Sample Tag calls); a Seurat object (.rds, read without R); .h5mu; .loom. "
                                  "Browse… or a typed path uses the file where it is; files other than .h5ad are read once into the app's folder.")
        st.caption(f"Dropping a file copies it first, so it is slower and needs free memory and disk space. Right now there is room for a dropped file of up "
                   f"to about {most / 1000:,.0f} GB." if most >= 1000 else "Dropping a file copies it first, so it is slower and needs free memory and disk "
                   f"space. Right now there is only room for a dropped file of up to about {most} MB.")
        if not path:
            return
        try:
            p = Path(path).expanduser()
            stamp = (str(p), p.stat().st_mtime_ns if p.exists() else 0)
            if st.session_state.get("_sci_stamp") != stamp:
                st.session_state["_sci_scan"] = ui.long_task("Reading the file", R.scan_any, path, estimate=10 if p.suffix == ".h5ad" else 60)
                st.session_state["_sci_stamp"] = stamp
            sc: C.Scan = st.session_state["_sci_scan"]
        except C.SingleCellError as e:
            ui.problem(str(e), what="This file could not be opened")
            return
        self._found(sc)
        st.subheader("What is what in the file")
        guess = C.guess_roles(sc.obs)
        names = C.barcode_ending(sc.barcodes) if not guess["sample"] else None
        cols = [c for c in sc.obs if C.looks_like(sc.obs, c) in ("groups", "yes / no", "one value")]
        k = f"sci_{ui.slug(p.name)}"
        c = st.columns(3)
        roles: dict[str, str | None] = {}
        none = "(not in the file)"
        for box, (role, label) in zip(c, C.ROLES.items(), strict=True):
            opts = [none, *cols] + ([FROM_NAMES] if role == "sample" and names is not None else [])
            g = guess[role] or (FROM_NAMES if role == "sample" and names is not None else none)
            v = box.selectbox(label[0].upper() + label[1:], opts, index=opts.index(g) if g in opts else 0, key=f"{k}_{role}",
                              format_func=lambda x: "from the cell names" if x == FROM_NAMES else x)
            roles[role] = None if v == none else v
            if roles[role]:
                x = names if v == FROM_NAMES else C.text(sc.obs[v])
                vc = x[x != ""].value_counts()
                box.caption(f"{len(vc)} values: " + ", ".join(f"{a} ({b:,})" for a, b in vc.head(6).items()) + ("…" if len(vc) > 6 else ""))
        if roles["celltype"] and not C.has_names(sc.obs[roles["celltype"]]):
            st.info(f"**{roles['celltype']}** holds cluster numbers, not names. If another column has the names, choose it above (all columns are listed "
                    "under 'All columns of the cell table'). If the file has no names, give them on the *Name cell types* page.", icon=":material/info:")
        if roles["sample"] and roles["condition"] and roles["sample"] != FROM_NAMES and not C.nested(sc.obs, roles["sample"], roles["condition"]):
            st.warning(f"One value of **{roles['sample']}** occurs in several values of **{roles['condition']}**. A replicate is one animal or "
                       "embryo and has one condition, so this is probably not the replicate column.", icon=":material/warning:")
        if not roles["sample"]:
            st.info("Without a replicate column all plots work, but groups cannot be tested against each other. Ask which cells come from which animal or embryo.",
                    icon=":material/info:")
        kc = C.guess_ko(C.text(sc.obs[roles["condition"]]).unique(), sc.slots[sc.values].genes) if roles["condition"] else ""
        box = st.columns(2)[0]
        ko = box.text_input("Is a gene knocked out? (optional)", kc, key=f"{k}_ko", placeholder="e.g. Eomes",
                            help="Only for knockouts: the Compare groups page then also checks whether its RNA is really lost.")
        suggest.genes(f"{k}_ko", sc.slots[sc.values].genes, box=box)
        with st.expander("More: values and species", icon=":material/tune:"):
            ok = [s for s in sc.slots.values() if s.kind != "scaled" and s.maximum > 0]
            vals = st.selectbox("Values shown on the plots", [s.key for s in ok], index=[s.key for s in ok].index(sc.values),
                                format_func=lambda x: sc.slots[x].label, key=f"{k}_values",
                                help="Normalised log values are used as they are. Raw counts are normalised to 10,000 per cell and logged for "
                                     "display only.")
            org = st.segmented_control("Species", ["mouse", "human"], default="human" if sc.organism == "human" else "mouse", key=f"{k}_org",
                                       help="Read from the gene names. Decides which gene lists the scores use.")
        if st.button("Open", type="primary", key=f"{k}_go", icon=":material/play_arrow:"):
            if roles["sample"] == FROM_NAMES:
                sc.obs[FROM_NAMES] = names.to_numpy()
            try:
                sd = ui.long_task("Opening the single-cell file", C.load, sc, roles, vals,
                                  estimate=5 + sum(s.shape[0] for s in sc.slots.values()) / 4000)
            except C.SingleCellError as e:
                ui.problem(str(e), what="This file could not be opened")
                return
            sd.organism, sd.ko_gene = org or sd.organism, ko.strip()
            if sc.__dict__.get("original"):  # converted from another file type: named after the user's file
                sd.label, sd.source = Path(sc.original).stem or Path(sc.original).name, Path(sc.original).name
            ws.place(sd, True)
            self._opened()

    @staticmethod
    def _found(sc: C.Scan) -> None:
        with st.container(border=True):
            c = st.columns(4)
            c[0].metric("Cells", f"{len(sc.obs):,}")
            c[1].metric("Genes", f"{len(sc.slots[sc.values].genes):,}")
            c[2].metric("Maps", len(sc.embeddings), help="UMAP, t-SNE, PCA stored in the file")
            c[3].metric("Raw counts", "yes" if sc.counts_key else "no", help="Whole-number counts, needed for testing genes between groups")
            st.markdown("\n".join(f"- {s.label}" for s in sc.slots.values()))
            if sc.embeddings:
                st.markdown("- maps: " + ", ".join(SU.map_name(k) for k in sc.embeddings))
            st.markdown("**Earlier corrections seen in the file:** " + (" ".join(sc.notes) if sc.notes else "none recorded. That does not mean "
                        "none were made; ask the facility what 'corrected' covers."))
            if not sc.counts_key:
                st.warning("There are no raw counts in this file. Plots, cell type shares and scores work; the test of single genes between groups "
                           "does not. Ask for a file with raw counts, in a layer called 'counts' or in 'raw'.", icon=":material/warning:")
            if C.decimals(sc.slots, sc.counts_key):
                st.warning(C.decimals(sc.slots, sc.counts_key), icon=":material/warning:")
            with st.expander(f"All columns of the cell table ({sc.obs.shape[1]})"):
                st.dataframe(pd.DataFrame([{"Column": c_, "Holds": C.looks_like(sc.obs, c_), "Values": sc.obs[c_].nunique(),
                                            "For example": ", ".join(C.text(sc.obs[c_]).drop_duplicates().head(4))} for c_ in sc.obs]),
                             hide_index=True, width="stretch")

    # ----------------------------------------------------------------- the open file
    def _loaded(self, ws: Workspace, sd: C.SCData) -> None:
        if SU.needs(ws) is None:
            return
        st.subheader(sd.label or "The open file")
        todo = [k for k, v in ui.workflow_done(ws).items() if not v and k in ui.PAGES and k in NEXT]
        if todo:
            c = st.columns([4, 1], vertical_alignment="center")
            c[0].info(f"**Next step:** {NEXT[todo[0]]}.", icon=":material/assistant_navigation:")
            c[1].page_link(ui.PAGES[todo[0]], label="Go", icon=":material/arrow_forward:")
        c = st.columns(6)
        c[0].metric("Cells", f"{sd.n_cells:,}")
        c[1].metric("Genes", f"{len(sd.gene_names):,}")
        c[2].metric("Cell types", len(sd.levels("celltype")))
        c[3].metric("Replicates", len(sd.samples) or "unknown")
        c[4].metric("Raw counts", "yes" if sd.counts_key else "no")
        c[5].metric("Figures in report", len(ws.report))
        st.caption(f"Data: {sd.source}")
        st.markdown("#### Can the conditions be compared?")
        show_checks(A.check_design(sd))
        st.caption(f":material/info: {A.REMINDER}")
        self._samples(ws, sd)
        t = saved_comparisons(ws)
        if len(t):
            st.markdown("#### Saved comparisons")
            st.dataframe(t, hide_index=True, width="stretch")
            if "sc_de" in ui.PAGES:
                st.page_link(ui.PAGES["sc_de"], label="Compare groups", icon=":material/compare_arrows:")
        self._types(ws, sd)
        with st.expander("Leaked RNA (a light check)", icon=":material/water_drop:"):
            if len(sd.levels("celltype")) >= 4:
                bad = A.leaked(SU.means(ws, sd), sd.gene_names)
                if bad:
                    st.warning("Seen in most cells of nearly every cell type: " + "; ".join(bad) + ". This is typical of RNA that leaked from burst "
                               "cells. Don't read these genes as expressed in the other types. The app does not remove anything.",
                               icon=":material/water_drop:")
                else:
                    st.success("Typical leaking genes (haemoglobin, S100a8/a9, liver proteins) are not spread over all cell types.",
                               icon=":material/check_circle:")
            else:
                st.caption("Needs at least 4 cell types.")

    def _samples(self, ws: Workspace, sd: C.SCData) -> None:
        st.markdown("#### Samples & conditions")
        k = f"sci_s_{SU.dsid(ws)}_{sd.version}"
        if not SU.has_samples(sd):
            cols = [c for c in SU.group_columns(sd) if c != sd.roles.get("celltype")]
            names = C.barcode_ending(sd.barcodes) if sd.barcodes is not None else None
            opts = cols + ([FROM_NAMES] if names is not None else [])
            if not opts:
                st.info("No column of the file tells the animals or embryos apart, and the cell names don't either.", icon=":material/info:")
                return
            c = st.columns([3, 1], vertical_alignment="bottom")
            v = c[0].selectbox("Column that tells the replicates apart", opts, key=f"{k}_col",
                               format_func=lambda x: "from the cell names" if x == FROM_NAMES else x)
            if c[1].button("Use it", key=f"{k}_use", width="stretch"):
                if v == FROM_NAMES:
                    sd.obs[FROM_NAMES] = names.to_numpy()
                sd.roles["sample"] = v
                C.set_samples(sd)
                st.rerun()
            return
        st.caption("One row per animal or embryo. Correct the condition, or add what the file does not say (litter, stage, age, pregnancy day): the "
                   "tests can account for it.")
        base = sd.samples.copy()
        lib = np.asarray(sd.lib) if sd.lib is not None else np.zeros(0)
        if sd.counts_key and len(lib) == sd.n_cells:
            base["counts per cell"] = pd.Series(lib).groupby(sd.column("sample").to_numpy()).median().reindex(base.index).round().to_numpy()
        base = base.rename(columns={"group": "condition"})
        extra = st.multiselect("Add columns", [x for x in ("litter", "stage", "age", "sex", "pregnancy day", "batch") if x not in base],
                               key=f"{k}_add", placeholder="litter, stage, age…")
        for x in extra:
            base[x] = ""
        ed = st.data_editor(base.reset_index(), key=f"{k}_editor_{len(extra)}", hide_index=True, width="stretch",
                            disabled=["sample", "cells", "counts per cell"],
                            column_config={"counts per cell": st.column_config.NumberColumn(format="%d", help="Median raw counts per cell")})
        if sd.own_groups:
            st.info("The file does not say which condition each sample has, so each sample is its own group for now. If several samples belong to one condition, write "
                    "that name next to each of them.", icon=":material/info:")
        elif len(sd.samples) > 1 and sd.groups().nunique() < 2:
            b = st.columns([3, 1], vertical_alignment="center")
            b[0].write("No two conditions yet. Type them into the table, or compare the samples themselves:")
            if b[1].button("Use each sample as its own group", key=f"{k}_own", icon=":material/group:", width="stretch"):
                C.samples_as_groups(sd)
                st.rerun()
        lv = [x for x in dict.fromkeys(ed["condition"].fillna("").astype(str)) if x]
        c = st.columns([2, 2, 1], vertical_alignment="bottom")
        ref = c[0].selectbox("Control", lv, index=lv.index(sd.reference) if sd.reference in lv else 0, key=f"{k}_ref") if lv else ""
        rest = [x for x in lv if x != ref]
        tgt = c[1].selectbox("Compared with it", rest, index=rest.index(sd.target) if sd.target in rest else 0, key=f"{k}_tgt") if rest else ""
        new = ed.set_index("sample").drop(columns="counts per cell", errors="ignore").rename(columns={"condition": "group"}).fillna("")
        new = new[[x for x in new if x in ("group", "cells") or (new[x].astype(str) != "").any()]]
        same = new.astype(str).equals(sd.samples.fillna("").astype(str)) and (ref, tgt) == (sd.reference, sd.target)
        if c[2].button("Save", key=f"{k}_save", type="secondary" if same else "primary", disabled=same, width="stretch", icon=":material/save:"):
            sd.reference, sd.target = ref, tgt or ""
            C.set_samples(sd, new)
            st.toast("Saved. Results made before are kept; run them again to use the new table.")
            st.rerun()
        box = st.columns(2)[0]
        ko = box.text_input("Knocked-out gene (optional)", sd.ko_gene, key=f"{k}_ko", placeholder="e.g. Eomes", help="Only for knockouts: adds the "
                            "check whether its RNA is lost to the Compare groups page.")
        suggest.genes(f"{k}_ko", sd.gene_names, box=box)
        if ko.strip() != sd.ko_gene:
            sd.ko_gene = ko.strip()
            st.rerun()

    @staticmethod
    def _types(ws: Workspace, sd: C.SCData) -> None:
        lv = sd.levels("celltype")
        with st.expander("Order and colours of the cell types", icon=":material/palette:"):
            st.caption("Used in every plot and figure. Colours come from the file when it has them.")
            k = f"sci_t_{SU.dsid(ws)}_{sd.version}"
            n = sd.column("celltype").value_counts()
            ed = st.data_editor(pd.DataFrame({"Position": range(1, len(lv) + 1), "Cell type": lv, "Cells": [int(n[x]) for x in lv]}),
                                key=f"{k}_order_editor", hide_index=True, disabled=["Cell type", "Cells"], width="stretch")
            want = list(ed.sort_values("Position", kind="stable")["Cell type"])
            if want != lv and st.button("Use this order", key=f"{k}_order", icon=":material/swap_vert:"):
                sd.order["celltype"] = want
                sd.version += 1
                st.rerun()
            SU.color_editor(ws, sd, "celltype", k, 4)


MODULE = ScImport(id="sc_import", name="Open data", category="Data", description="Open a single-cell file (.h5ad, 10x, BD Rhapsody, Seurat .rds, .h5mu, .loom), confirm its columns "
                  "and check the design.", icon=":material/upload_file:", provides=("sc",), order=10, assays=("scrna",))
