# LabSeq

Point-and-click analysis of **processed** sequencing data for wet-lab scientists.
Version 0.1 covers **bulk RNA-seq**: from a count table to differential expression,
GO / pathway enrichment, GSEA, publication figures and an HTML report.
Everything runs on your own computer; no data leaves it (except gene-set
downloads from Enrichr, see below).

## Start the app

### Option 1: portable app (no installation)

1. Open the repository's **Releases** page and download the file for your computer:
   - Windows: `LabSeq-…-windows-x64.zip`
   - Mac with Apple chip (M1–M4): `LabSeq-…-macos-arm64.zip`, older Intel Macs: `LabSeq-…-macos-intel.zip`
   - Linux: `LabSeq-…-linux-x64.tar.gz`
2. Unzip it anywhere (Desktop, a USB stick…).
3. Double-click **LabSeq** (`LabSeq.exe` on Windows, `LabSeq.app` on Mac).
   A small terminal window opens and your browser shows the app. Close that window to quit.

First start takes 10–60 seconds. If nothing happens, the log is in `~/.labseq/labseq.log`
(Windows: `C:\Users\<you>\.labseq\labseq.log`). Builds between releases are under
*Actions → Portable app → (latest run) → Artifacts*.

> **Mac:** the app is not signed by Apple yet, so macOS blocks it the first time. Either
> double-click it once, close the warning, then go to **System Settings → Privacy & Security** and click
> **Open Anyway**; or run once in Terminal:
> `xattr -dr com.apple.quarantine ~/Downloads/LabSeq.app` (adjust the path).
> The app has no window of its own: your browser opens when it is ready (up to a minute the first time).
>
> **Windows:** if SmartScreen warns, click **More info → Run anyway**.

### Option 2: one command, always the newest version

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then:

```bash
uvx --from git+https://github.com/IvanBedzhov/labseq-app labseq
```

The repository is private, so git must be signed in to GitHub on that computer
(e.g. `gh auth login`, or Git Credential Manager on Windows).
Add `--port 8600` to use another port and `--no-browser` to not open a browser.

## What it does

| Step | What you get |
| --- | --- |
| **Import data** | nf-core/rnaseq results folder, featureCounts, Salmon (`quant.sf`), or any CSV/TSV/Excel count table. Sample sheet from a file or typed into the app. Gene symbols added from a GTF if the table only has IDs. A bundled public example (mouse, 24 samples) to try everything. |
| **Quality control** | Reads per sample, PCA (VST, colour/shape by any column), sample correlation heatmap. |
| **Differential expression** | DESeq2 via [PyDESeq2](https://github.com/owkin/PyDESeq2), with covariates (e.g. batch). Volcano and MA plots with non-overlapping gene labels, highlighting of pasted gene lists, saved lists or whole pathways, and click / box / lasso selection that labels genes or saves them as a list. Searchable gene table. |
| **Heatmaps** | Genes from top DE, a pasted or saved list, or a pathway. Row z-score, log2 or plain normalised counts; hierarchical clustering of genes and/or samples (linkage and distance of your choice), cut into clusters that can be saved and tested for GO; annotation bars for any sample-sheet column. |
| **Gene plots** | A gene card (fold change and padj in every comparison, links to NCBI, Ensembl, GeneCards, UniProt) and multi-gene panels as box, violin, mean ± SE or bar plots with the DE p-value. |
| **Compare comparisons** | UpSet and Venn plots of DE genes across comparisons (save any intersection as a list) and fold change vs fold change scatter. |
| **Gene lists** | Paste, save, combine (union / intersection / difference) and download gene lists; every plot page can use them. |
| **GO & pathway enrichment** | Over-representation of GO, KEGG, Reactome, Hallmark (any Enrichr library) or your own GMT, for up and down genes or any saved gene list. Dot, bar, side-by-side, enrichment-map (network) and gene-by-term plots; merge redundant terms. |
| **GSEA** | Preranked GSEA ([gseapy](https://github.com/zqfang/GSEApy)): NES bar and dot plots, enrichment plots (several gene sets overlaid, with the ranked metric), ridge plots, enrichment map, leading-edge heatmap. |
| **Figure style** | Colour-blind safe palettes, up/down and heatmap colours, font and text size, journal widths (Nature, Cell, Science…), export resolution, and one fixed colour per group across all plots. |
| **Figure builder** | Arrange figures into panels A, B, C… of one figure at journal width; editable SVG / PDF, or PNG / TIFF. |
| **Saved views** | Save the style, gene lists and plot settings to a small file (sidebar, *Views*) that labmates open after loading the same data. |
| **Report & export** | Every figure as SVG / PDF / PNG / TIFF, tables as CSV / Excel, a single-file HTML report, a zip of everything, and a methods paragraph. |

Gene-set libraries are downloaded from Enrichr the first time they are used and
then kept in `~/.labseq/cache`, so later runs work offline. Mouse genes are
matched to the upper-case symbols most libraries use.

## Adding analyses (modules)

Each analysis is a module: a class that says which data it needs and draws its own
page. The app finds modules automatically and shows them in the sidebar and in the
*Module library*. See [docs/modules.md](docs/modules.md).

## For developers

```bash
uv sync --extra dev        # create .venv with everything
uv run labseq              # start the app
uv run pytest              # tests, including a click-through of the app on the example data
uv run ruff check labseq tests
```

Layout:

```
labseq/
  core/       io (readers), workspace (session state), registry (module discovery)
  analysis/   qc, deseq, enrichment: plain functions, no UI, fully tested
  modules/    one file per page (Streamlit)
  plots.py / static_plots.py   interactive (Plotly) and export (matplotlib) figures
  report.py   HTML report and zip export
  gui/streamlit_app.py         the script Streamlit runs
packaging/    PyInstaller spec for the portable app
```

Releases: bump `__version__` in `labseq/__init__.py`, then tag `vX.Y.Z` and push the
tag; the *Portable app* workflow builds all platforms and attaches them to a release.

Example data: nf-core/test-datasets (MIT), see `labseq/data/example/README.md`.
