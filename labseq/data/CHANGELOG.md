# What's new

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
