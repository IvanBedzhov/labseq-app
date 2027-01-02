# IBlabSeq

Point-and-click analysis of **processed** sequencing data for wet-lab scientists.
It covers **bulk RNA-seq**: from a count table to quality control, differential expression,
GO / pathway enrichment, GSEA, TF and pathway activity, gene-set scores, and
co-expression modules (WGCNA), publication figures and an HTML report with a methods section.
Everything runs on your own computer; no data leaves it (except downloads of gene-set libraries and
regulatory networks, see below).

## Start the app

### Recommended: IBlabSeq Launcher (always the newest version, small download)

Paste one line, once. It installs [uv](https://docs.astral.sh/uv/) (a Python installer, into your home folder, no
administrator rights) and an **IBlabSeq Launcher** with the IBlabSeq icon:

- **Mac** (Terminal): `curl -LsSf https://raw.githubusercontent.com/IvanBedzhov/labseq-app/main/packaging/launcher/install.sh | sh`
  → *IBlabSeq Launcher* in your Applications folder (and in Spotlight).
- **Windows** (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/IvanBedzhov/labseq-app/main/packaging/launcher/install.ps1 | iex"`
  → *IBlabSeq Launcher* on the desktop and in the Start menu.
- **Linux** (terminal): same command as Mac → *IBlabSeq Launcher* in the app menu and on the desktop.

The launcher window shows the version (latest, or pick an older one to pin it), what is included with download sizes,
an *Include example data* switch, optional add-ons, and **Start IBlabSeq**. The first start downloads about 240 MB;
later starts take seconds and work offline. Each version stays cached, so switching back is instant. Because
the launcher is made on your own computer, the Mac does not block it (no "unidentified developer" warning).

### Offline app (no internet needed after download)

1. Open the repository's **Releases** page (or the launcher's *Download offline app* link) and download the file for
   your computer:
   - Windows: `IBlabSeq-…-windows-x64.zip`
   - Mac with Apple chip (M1–M4): `IBlabSeq-…-macos-arm64.zip`, older Intel Macs: `IBlabSeq-…-macos-intel.zip`
   - Linux: `IBlabSeq-…-linux-x64.tar.gz`
2. Unzip it anywhere (Desktop, a USB stick…).
3. Double-click **IBlabSeq** (`IBlabSeq.exe` on Windows, `IBlabSeq.app` on Mac). A loading page opens in your
   browser and moves on to the app when it is ready.

First start takes 10–60 seconds. If nothing happens, the log is in `~/.labseq/labseq.log`
(Windows: `C:\Users\<you>\.labseq\labseq.log`). Builds between releases are under
*Actions → Portable app → (latest run) → Artifacts*.

> **Mac:** the offline app is not signed by Apple, so macOS blocks it the first time. Either
> double-click it once, close the warning, then go to **System Settings → Privacy & Security** and click
> **Open Anyway**; or run once in Terminal:
> `xattr -dr com.apple.quarantine ~/Downloads/IBlabSeq.app` (adjust the path). If it still does not open,
> use the launcher above.
>
> **Windows:** if SmartScreen warns, click **More info → Run anyway**.

### For people who use the command line

```bash
uvx --from git+https://github.com/IvanBedzhov/labseq-app iblabseq
```

Add `--port 8600` to use another port and `--no-browser` to not open a browser. Example data is downloaded the
first time you load it.

## What it does

| Step | What you get |
| --- | --- |
| **Overview** | Home page: samples and groups, every comparison with its up / down counts, other results, recent figures and the next step to take. A tracker bar on every page shows Import → QC → DE → Enrichment. |
| **Import data** | nf-core/rnaseq results folder, featureCounts, Salmon (`quant.sf`), or any CSV/TSV/Excel count table. Sample sheet from a file or typed into the app. Gene symbols added from a GTF if the table only has IDs. A bundled public example (mouse, 24 samples) to try everything. The sample sheet is checked as you type: group names that differ only in spelling or spaces, groups without replicates, unbalanced or confounded designs. |
| **Quality control** | Library size, detected genes, % mitochondrial and rRNA reads; outlier flags (PCA distance, Cook's distances) and a one-click *exclude samples and re-run*; PCA on PC1–PC10 with scree plot, top loadings, colour/shape by any column and batch removal for display; correlation heatmap with clustering; count distributions before/after normalisation and mean–SD plot; male or female check (Xist vs Y-chromosome genes). *Batch correction*: ComBat-seq (corrected counts used by every page, with undo) or RUVg (unwanted factors added to the sample sheet as covariates), with PCA before / after. |
| **Differential expression** | DESeq2 via [PyDESeq2](https://github.com/owkin/PyDESeq2) or limma-voom. Design builder (covariates such as batch, interaction of two factors, likelihood ratio test for any change across 3+ groups), all pairwise comparisons in one click, apeGLM or normal shrinkage, lfcThreshold test, independent filtering. A progress bar for long runs. Summary bar chart, p-value histogram, dispersion plot and Cook's distances. |
| **Volcano, MA, heatmaps, gene plots** | Every page has a searchable table at the bottom: click genes to show and label them on the plot. Highlight pasted or saved lists or whole GO terms / pathways; open a term to see its genes A–Z, edit them, save as your own list or download a CSV. Heatmaps with clustering, cut into clusters you can save and test for GO. Gene cards with NCBI, Ensembl and GeneCards links. |
| **Compare comparisons** | UpSet (click a bar to get its genes) and Venn plots, fold change vs fold change with quadrant counts, correlation, % same direction and RRHO; fold-change heatmap and trend clusters across comparisons; enrichment side by side; an interaction (difference of differences) test. Save any group of genes and send it straight to GO enrichment. |
| **Gene lists** | Paste, save, combine (union / intersection / difference) and download gene lists; every plot page can use them. Mouse ↔ human conversion of lists and DE tables with HCOP orthologs. |
| **GO & pathway enrichment** | Over-representation of GO, KEGG, Reactome, Hallmark (any Enrichr library) or your own GMT, for up and down genes or any saved gene list. Dot, bar, side-by-side, enrichment-map (network) and gene-by-term plots; merge redundant terms. |
| **GSEA** | Preranked GSEA ([gseapy](https://github.com/zqfang/GSEApy)): NES bar and dot plots, enrichment plots (several gene sets overlaid, with the ranked metric), ridge plots, enrichment map, leading-edge heatmap. |
| **TF & pathway activity** | Transcription factor activity (CollecTRI) and 14 signalling pathways (PROGENy) per comparison and per sample, decoupler-style; mouse and rat through human orthologs. Target genes behind each score. *Motifs in promoters*: cisTarget-style JASPAR motif enrichment in promoters of up- or down-regulated genes against unchanged genes, with the TF's own fold change. |
| **Gene-set scores** | GSVA, ssGSEA or mean z-score per sample for any pathway, GO term or your own list, compared between groups. |
| **Co-expression modules** | WGCNA via [PyWGCNA](https://github.com/mortazavilab/PyWGCNA): soft-threshold picker, gene dendrogram with dynamic tree cut and merged module colours, module sizes, topological overlap views (TOM plot with gene tree and adjustable contrast, mean TOM within and between modules, MDS map of genes, hub-gene network of all modules), Cytoscape export per module, module–trait correlation (clusterable), eigengene network, eigengenes by group, module membership vs gene significance, hub gene network and table (kME, kWithin); save any module and test it for GO. |
| **Figure studio** | Pick any figure and change it right there: colours, sizes, fonts, legend, grid, journal widths (Nature, Cell, Science…), one fixed colour per group across all plots; combine several figures into panels A, B, C… (no letter when there is only one); editable SVG / PDF, or PNG / TIFF. Every plot also has an *Appearance* button for quick changes to that kind of plot. |
| **Appearance** | Sidebar *Appearance*: Light, Dark, Navy or Warm dark, each dark theme with or without plots on white (what you will publish); your own accent colour; high-contrast and colour-blind-safe modes. Plot presets in the Figure studio: Classic, Minimal, Presentation, Poster, Dark slides. Settings a plot does not use are greyed out, and *Reset to defaults* is everywhere. 30 colour scales (viridis, magma, mako, cividis, red–blue, Spectral…), each reversible. |
| **Projects** | Sidebar *Project*: save everything (data, results, gene lists, figures, settings) in one `.iblabseq` file, in a folder you choose (remembered for next time), and open it later from that folder to continue. |
| **References** | The bottom of every page lists the papers behind its tools, with DOI links; the Methods text cites them too. |
| **Saved views** | Save the style, gene lists and plot settings to a small file (sidebar, *Views*) that labmates open after loading the same data. |
| **Show code** | *Code* and *Code + comments* buttons on each analysis: the Python script that reproduces the run (same libraries, same numbers) and the R / Bioconductor equivalent, with plain-language comments, tool versions and references if you like; download as .py, notebook, .R or a zip with the input data. |
| **Report & export** | Every figure as SVG / PDF / PNG / TIFF, tables as CSV / Excel, a single-file HTML report, a zip of everything, and a detailed methods section with references, written from the analyses you ran. Also a PDF report and one Excel workbook with a sheet per analysis; the Methods text covers batch correction, chromatin analyses and promoter motifs with versions and references. |
| **Analysis history** | Every analysis with its settings and outcome; re-run one on the current data (after excluding a sample or correcting a batch) or reopen its page with the same settings. |
| **Help** | Undo / Reset on settings panels, and a notice when a newer version is on GitHub (once a day, can be switched off). |

### Single-cell RNA-seq

Switch **Bulk / Single cell** at the top. The app opens the analysed file of a facility (**.h5ad**, Seurat **.rds**, .h5mu, .loom) or raw counts (10x, BD Rhapsody). Of an analysed file it uses the cell types, UMAP, samples and values as they are (no filtering, clustering or correction; the file is never changed). This part is new and was tested on two published mouse datasets only: please check your results.

| Page | What it does |
|---|---|
| **Open data** | Shows what the file holds, confirms the columns for cell type, condition and replicate (or assigns replicates by hand), checks the design. Files of any size. *Load example data* opens a published ageing mouse ovary (Isola et al. 2024, doi 10.1038/s43587-023-00552-5, 35 MB download). |
| **UMAP, Cell types, Genes** | Maps from the file side by side per condition, markers, dot plots, violins with replicate dots, two genes together, a page for one gene (type a few letters and pick it from the list), heatmaps per cell or per group. Every plot has a line on how to read it. The cell filter (any column, number or gene) holds for plots, markers and comparisons. |
| **Cell type shares** | Share of each type per replicate; moderated t-test on transformed shares (as propeller). |
| **Compare groups** | Any two groups of cells (conditions, cell types, clusters), pseudobulk DESeq2 on replicates, per cell type or together, combined with the cell filter. Comparisons are saved with a title. All cell types at once: which types change most (a measure that does not grow with cell numbers), a heatmap and one table. For knockouts also: is the gene lost? With only one sample in a group it shows fold changes, the percent of cells with each gene and ranked genes, without p-values. Table filters, Excel, diagnostics. Needs raw counts. |
| **Pathways** | GO and GSEA of a saved comparison, per cell type, with the genes tested there as background. |
| **Scores** | Cell-cycle phase, ready-made scores with references, own gene lists, genes of a bulk result; tested on replicate means against random gene sets. |
| **Metabolism** | How strongly each cell type uses 26 metabolic pathways (glycolysis, respiration, lipids, amino acids and others), per condition or sample. A tab of the scores page. |
| **Pseudotime** | Cells ordered from a start you choose, arrows along the main path, a warning when the cells form separate islands, genes along the path. |
| **Cell–cell signalling** | Ligand-receptor pairs, found in each sample or group on its own and shown side by side; by pathway (Wnt, BMP, FGF, Notch and others) or by gene; network, heatmaps, flow plot, differences between groups. |
| **Co-expression modules** | WGCNA within one cell type, on small groups of similar cells (the idea of hdWGCNA): hub genes, where the modules are active, groups compared on replicates, and checks whether the modules can be trusted. |
| **Results** | Main findings, marked strong or weak. |

### ChIP-seq, CUT&RUN and ATAC-seq (bulk)

Switch assay at the top of the app (**RNA-seq · ChIP-seq · CUT&RUN · ATAC-seq**). Each assay keeps its own data and results, and an assay can hold several datasets (e.g. two ChIP-seq marks, picked at the top); gene lists, the Figure studio and the report are shared. A sidebar line shows CPU, memory and free disk, with a warning before heavy jobs that may not fit in memory.

| Step | What you get |
| --- | --- |
| **Import peaks & signal** | One wizard for an nf-core/chipseq, cutandrun or atacseq results folder: it finds narrow/broad/SEACR peaks, bigWigs, the consensus featureCounts table, FRiP and fragment-size reports, and the sample sheet. Or upload files. Add the GTF and genome FASTA, or pick a built-in genome (hg38, mm10, mm39, sacCer3: genes, chromosome sizes and bands, recognised automatically from the bigWigs). CUT&RUN: spike-in normalisation from the spike-in alignment reports, SEACR stringent / relaxed peaks. *Load example data* per assay (mouse ENCODE embryonic liver vs forebrain, mm10 chromosome 11: ATAC-seq and H3K27ac; the CUT&RUN page uses the H3K27ac data as a stand-in). |
| **Quality control** | FRiP, peak numbers and TSS enrichment with green / amber / red badges, fragment sizes (nucleosome ladder), TSS profiles, PCA and correlation on peak counts, peak widths. |
| **Consensus peaks & overlaps** | Consensus peaks (found in N samples or in a group), UpSet and Venn plots, peak sets that work like gene lists (save, combine, upload BED, download). |
| **Differential binding / accessibility** | DESeq2 on consensus peak counts: volcano, MA, tables with gained / lost (ATAC: opening / closing) peaks, saved as peak sets; nearest genes saved as gene lists. Volcano and MA plots have the RNA-seq tools: label top peaks or typed genes, highlight gene lists and peak sets, select and save. |
| **Peak annotation** | Nearest gene, promoter / exon / intron / distal, distance to TSS. |
| **Signal profiles & heatmaps** | deepTools-style profiles and heatmaps from bigWigs around peaks or TSSs, reference-point or scaled regions, k-means clusters you can save. Add external bigWigs (ENCODE, file or URL) as annotation on your peak sets: same genome build enforced, own colour scale, labelled *external, not comparable in magnitude*, never used in statistics. |
| **Genome browser** | Built-in offline [igv.js](https://github.com/igvteam/igv.js): replicates and/or group averages, a difference track, shared or per-group scales, highlights (differential peaks, motif matches, your regions), gene search across all chromosomes, chromosome numbers instead of Roman numerals, DNA sequence and ideogram, link-outs to UCSC / Ensembl. Add tracks from files on your computer (bigWig, BED, BAM, junctions), from any web address or ENCODE search, or standard annotations (CpG islands, ENCODE cCREs). Bookmarks with multi-panel figures, sashimi plots, and publication track figures in the Figure studio. |
| **Motifs & TF activity** | Known-motif enrichment (JASPAR 2026 CORE, bundled) in any peak set against GC-matched background or all peaks; chromVAR-style TF activity per sample and between groups. Plots: dot plot, ranked bars with logos, volcano, heatmap across peak sets, motif position around summits, groups of similar motifs, TF footprints (with indexed BAMs), variability ranking, per-TF box / violin by group. |
| **Region GO (GREAT)** | GREAT-style GO / pathway enrichment for peak sets (basal + extension regulatory domains, binomial and hypergeometric tests). |
| **Integrate datasets** | Combine 2-3 datasets of one experiment (RNA-seq, ATAC, ChIP marks, CUT&RUN). Setup: choose datasets, automatic checks (genome, condition names, sample pairing), peak-gene link and cut-offs. Then: UpSet overlaps, fold change vs fold change with quadrants you can save, side-by-side profiles, *Explain this gene* cards, a combined table and heatmap with motifs in regions changing in all, a TF → target network, BETA-style activator / repressor prediction, ABC-style enhancer-gene links and chromatin states (Sankey of state changes, state tracks in the browser). Example: ENCODE mouse E16.5 liver vs forebrain RNA-seq + ATAC-seq + H3K27ac, chromosome 11 (one click). |

When the data cannot support an analysis (for example one sample per group, no bigWigs, or no FASTA), the page says what is missing instead of failing.

Gene-set libraries (Enrichr), and regulatory networks (CollecTRI from Zenodo, PROGENy from OmniPath, HCOP orthologs from HGNC)
are downloaded the first time they are used and then kept in `~/.labseq/cache`,
so later runs work offline. Mouse genes are
matched to the upper-case symbols most libraries use.

## Adding analyses (modules)

Each analysis is a module: a class that says which data it needs and draws its own
page. The app finds modules automatically and shows them in the sidebar and in the
*Module library*. See [docs/modules.md](docs/modules.md).

## For developers

```bash
uv sync --extra dev        # create .venv with everything
uv run iblabseq            # start the app
uv run pytest              # tests, including a click-through of the app on the example data
uv run ruff check labseq tests
```

Layout:

```
labseq/
  core/       io (readers), workspace (session state), registry (module discovery)
  analysis/   qc, deseq, limma, enrichment, activity, scoring, coexpression: plain functions, no UI, fully tested
  modules/    one file per page (Streamlit)
  plots.py / static_plots.py   interactive (Plotly) and export (matplotlib) figures
  report.py   HTML report and zip export
  gui/streamlit_app.py         the script Streamlit runs
packaging/    PyInstaller spec for the portable app
```

Releases: bump `__version__` in `labseq/__init__.py`, then tag `vX.Y.Z` and push the
tag; the *Portable app* workflow builds all platforms and attaches them to a release.

Example data: nf-core/test-datasets (MIT), see `labseq/data/example/README.md`.
