# What's new

## 0.4.0 (December 2026)
- **WGCNA on the whole transcriptome**: pick *Whole transcriptome* to use every expressed gene. Genes are split into blocks of correlated genes (like R's blockwiseModules), and modules are merged across blocks. About 15,000 genes take under a minute and less than 2 GB of memory.
- **TF & pathway activity**: new views. *Dots* (size = targets), *Volcano*, *Per group* (box plots of the per-sample scores), *Compare comparisons* (heatmap of every comparison with significance stars) and *Target network* (a factor with its most changed targets).
- **Signal profiles and heatmaps**:
  - the heatmap has its own Appearance settings;
  - *Mean per group* now applies to the heatmap too;
  - new *Sort regions by* and *Colour max (percentile)* options;
  - external tracks drawn over your regions work again (picking one used to stop the page).
- **Figure studio**: the profiles above an exported heatmap share one scale, as on screen. Figures already in the report have an **Update in report** button that replaces them with the current version. The studio shows when each figure was added.
- **Analysis history**: every analysis shows its settings, outcome, top results and run log. This covers GSEA, enrichment, TF activity, promoter motifs, WGCNA, gene-set scores, GREAT and motifs.
- **Footprinting**: *Browse…* buttons for each sample's BAM file, and *Match BAM files to samples* from a folder.
- Notifications have a dark background so they stand out; the Stop button is red.
- **New default theme**: *Light blue, dark panel yellow*: a white page with blue accents and a dark side panel with yellow selections and logo.
- Dark-panel themes are easier to read:
  - the selected item in the side panel, popovers and selected boxes uses dark text with a dark outline;
  - popover descriptions are darker;
  - hovering over large buttons and tabs shows a dark outline instead of yellow on grey;
  - slider numbers are dark and bold.

## 0.3.0 (December 2026)
- **IBlabSeq Launcher**: one install line per system creates an *IBlabSeq Launcher* (Mac app, Windows shortcut, Linux menu entry) that always starts the newest version through uv, or a version you pin. It shows what is included with download sizes, an *Include example data* switch, add-ons, and links to the offline app for every system.
- **Loading page** while the app starts: progress bar, current step and the steps ticking off.
- **Stop button** and a new busy indicator (what is running, current step, elapsed time, Step N of M) for long steps.
- **Themes**: *IBlabSeq Dark Yellow*, *Gruvbox* and *Green*; plots on white work with every theme. The *IB* and *Seq* of the logo follow the theme's accent colour.
- **Integrate**: interactive TF network (click a gene for its card, a TF to focus on it; hub-centred and TF-ring layouts; filters; draggable view; TF × target heatmap; chord diagram; TF modules; Cytoscape export). Activator / repressor (BETA): verdict card, distance slider, direct targets table, peak-to-gene view, all factors at a glance, robustness checks and a note on limits. Summary: clustered heatmap with dendrograms and seven motif views. Enhancer-gene links: readable colours with your own colours, widths and opacity.
- Figure studio: *Reverse colour scale* and dark-background settings no longer leak into later figures.
- **Restart and Quit** in the sidebar (and on the launcher's *already running* bar): Quit really ends IBlabSeq; Restart starts a fresh copy and the page reconnects by itself.
- The launcher opens IBlabSeq in its own maximised window, and says *Core already installed* when only the example data is left to download. Downloadable launchers (Mac, Windows, Linux) are on every release.
- **Themes**: *Light, dark panel* (white page, dark grey side panel, yellow selection) and the same in colour-blind-safe blue.
- **Chromatin states**: click a dot in the new transition grid to pick that transition; *What each state is made of* shows the marks behind each state.
- The busy panel now disappears as soon as a step has finished (it could stay frozen with the helix spinning).
- GREAT and enrichment dot plots: dot sizes stay readable for thousands of regions, with a *Dot size* slider.
- Ensembl buttons open the gene's page.
- Example data is downloaded on first use when it is not part of your copy.

## 0.2.0 (December 2026)
- **Batch correction**: a batch-effect check (variance from batch vs your groups, clustering by batch, confounding) that recommends *not needed*, *batch as a DE covariate* or *ComBat-seq*, and checks again after correction. PCA plots are titled *Before* / *After correction*.
- **WGCNA**: full gene list per module (kME, GS) with Copy, CSV, Send to Gene lists and one Excel file with every module; an *All modules* tab (block heatmap, eigengene heatmap, eigengene lines, eigengene tree); genes ticked in the hub table are marked on the kME vs GS plot.
- **Interaction test** runs and shows its result on its own tab.
- **Fragment sizes** are computed from indexed BAM files when no Picard reports exist.
- **Browse… buttons and drag-and-drop** wherever a file or folder path is typed.
- **Genome browser**: example peak tracks load, gene search moves the view, chromosome list and ideogram are back, the gene list follows the chromosomes your data covers.
- **Integrate**: TF network fixed for TFs with several motifs, Activator/repressor follows the chosen regions, Enhancer-gene links show the selected gene with raw and relative ABC scores, promoter vs distal arcs, gene and peak tracks.
- **Help**: version with build number and date, this *What's new*, *Check my installation*, *Report a problem*, and a choice of stable or beta updates.
- Downloads work in the packaged app (secure-connection certificates are bundled).
- **One copy at a time**: double-clicking the app while it runs shows the running app; it stops by itself 30 minutes after its last browser tab is closed, so old copies no longer pile up in the background.
- New app icon. The guided tour and "What next" hints were removed.

## 0.1.0 (December 2026)
- First portable app: bulk RNA-seq (QC, DE, enrichment, GSEA, WGCNA, deconvolution), ChIP-seq, CUT&RUN and ATAC-seq pages, Integrate, genome browser, figure studio, reports.
