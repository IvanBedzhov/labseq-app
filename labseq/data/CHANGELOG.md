# What's new

## 0.15.0 (January 2027)
**Single cell: comparing with one sample, better signalling, metabolism and co-expression**
- **Compare groups with one sample per group**: fold changes, percent of cells with each gene, ranked genes and plots. There are no p-values, and the page says so: one sample can't show whether a difference is more than chance.
- **Files without conditions**: the samples themselves are offered as the groups (for example E45 against Imp).
- **Compare groups**, more from the bulk page: filters for the table, Excel, the filtered genes saved as a gene list, and **Diagnostics** (p-values, influence of each replicate).
- **Cell–cell signalling**, rebuilt: each sample or group on its own, side by side; a warning when cells of different samples are mixed; signals sorted by **pathway** (Wnt, BMP, FGF, Notch and more); **search by gene**, with the reason when a gene gives nothing; sender × receiver and pathway heatmaps; a **flow plot**; both genes of a pair on the UMAP; **differences** between two groups, and a test on replicates.
- **Signalling network**: put one cell type in focus, only what it sends or receives, one pathway only, lines as number or strength of signals, dots as number of cells, related cell types side by side, and cell types can be moved.
- **Metabolism** (new tab of *Cell cycle & scores*): 26 metabolic pathways per cell type, condition or sample, and what changes between the groups.
- **Co-expression modules** (new page): WGCNA within one cell type, on small groups of similar cells. Hub genes, where each module is active, groups compared on replicates, pathways. *Can I trust them?* looks for the modules again in each half of the samples and in other data.
- **Pseudotime**: arrows along the main path and a star at the start, a warning when the chosen cells form separate islands, and a colour scale that a few extreme cells can't stretch. The path now starts at the outer end of the start group, no longer at a stray cell.

**Fixed**
- Seurat .rds: **cell type names** are kept. Names given with RenameIdents were not read before, and numbers were shown instead. Files opened earlier are converted again once.
- Pseudotime, *Genes along the path*: the plot was empty for a file without conditions. It now shows one line for all cells.
- *Open .h5ad* is now called **Open data**, since it opens 10x, BD Rhapsody, Seurat, .h5mu and .loom files too.

## 0.14.0 (January 2027)
**Single cell: raw files, clusters, cell type names, paths and signals**
- **Open** reads more files: 10x (.h5 and the matrix folder), BD Rhapsody, Seurat .rds (without R), .h5mu and .loom, next to .h5ad. The original file is never changed.
- **Prepare raw files** (only for files that are not yet analysed): cell filters with suggested limits per sample, doublets per sample (Scrublet), and the cells kept per sample. An analysed file can be filtered further if you want.
- **Clusters & UMAP**: make a new **view** (all cells or the ones you choose) with its own map and clusters, optionally corrected for sample with Harmony; the page shows how well samples mix and that cell types stay apart. The file's own clusters, labels and map are never changed. A **stability check** re-clusters random subsets and flags clusters that fall apart.
- **Name cell types**: suggestions from your own marker lists or a labelled reference file, with a heatmap and the lead over the second best. A name is filled in only when it is clear; unstable clusters are flagged. Names are saved as a new column.
- **Pseudotime**: order cells along a path from the start cells you choose, follow genes along it, and compare groups on animals. A warning appears when the path jumps between groups that don't touch.
- **Cell–cell signalling**: ligand–receptor pairs between and within cell types (autocrine included), with a network, a dot plot and a table; groups compared across animals.
- **Ambient RNA** (Quality control, for raw 10x files with their raw_feature_bc_matrix): the share of "soup" RNA from empty droplets is estimated per sample, and can be subtracted (SoupX idea). The corrected counts are an extra layer of the app's own copy; a switch says which counts the plots and tests use.
- **Genes > Several genes**: choose which groups are shown, as on the heatmap. Two new plots: **stacked violins** (one row per gene, one column per group) and **each gene between groups** (in one cell type, one dot per animal, with a test on the animals corrected for the genes shown).
- **Compare groups**, closer to the bulk RNA-seq page: mark your own genes on the volcano and MA plot (labelled, the others faded), a **heatmap** of the top or your genes over the replicates, your genes with one dot per replicate and the comparison's p-value, and **one gene in every cell type**.
- **Violins** can show the animals, single cells, both or no dots. *Cell cycle & scores* can show only the cell types you pick.
- The clustering tools (Scanpy) are an add-on, set up once on first use (a few minutes, needs internet).
- The **launcher** lists what each version contains (read from the version you choose, no longer fixed in the launcher).

## 0.13.0 (January 2027)
**Single cell, first round of improvements**
- **Open .h5ad**: the file you opened comes first, in its own tab; another file or the example is one tab away. Before, everything about the file was shown twice.
- The **knocked-out gene** is filled in when a condition is named after it (for example *Eomes_KO*). You can still change it.
- Titles, warnings and the dataset name use **the names of your conditions**, always as "changed against control" (*Eomes_KO vs Control*).
- Warnings about litter or stage have a link to the table where you can add it.
- The **marker table** has the same order as the marker plot, and the "closest relative" of a cell type is no longer a type with only a few cells.
- p-values in the tables are easier to read (0.728 instead of 7.28e-1), and *Main findings* is called the same everywhere.
- Fixed on every page: the letters on the PNG, SVG and PDF buttons were cut off beside a settings panel.

**Single cell, general functions**
- **Compare groups** replaces *WT vs KO*: any two groups of any column (conditions, cell types, clusters, ages), in all cells or in the ones you choose. Comparisons are kept in a list with your titles. Groups of cells from the same animals are compared within each animal. *Is the gene lost?* appears only when you name a knocked-out gene.
- **All cell types at once**: the same comparison in every cell type, in one ranking, one heatmap and one table. The ranking uses a measure that does not grow with the number of cells; types with too few animals or cells are shown as *not tested*.
- **Pathways**: GO and GSEA in one click from a finished comparison. The background is the genes tested there.
- **Type a few letters and pick the gene from a list**, in every box for a gene. Case does not matter; names that start with the letters come first.
- **How to read this**: a line under every plot says what each dot, bar, line, size and colour means. The short version is written into the plot, also in the download.
- **Choose cells** works with every column, with numbers and with several genes at once, and now also holds for the markers and the comparisons.
- **Genes**: one page for one gene (maps, cells that have it, violins), and a new **heatmap** per cell, as average or as percent of cells.
- **Cell types & markers**: markers of any column, cut-offs, a heatmap, and the full ranked list as a download.
- **Plots**: split violins, a fixed colour range, other principal components, your own colours for every column, and the numbers behind each plot as a table.
- Fixed: with a separate colour scale for each map the **colour bars overlapped** and numbers were cut off. Each bar now stands beside its own map, and one scale for all maps is the normal setting.
- The **example is now real, published data**: ageing mouse ovary, 14,349 cells of 4 young and 4 old mice (Isola et al. 2024, Nature Aging), 35 MB to download. The simulated embryos are gone; a session saved with them still opens and says so.
- **No limit on the file size.** *File…* opens a file of any size where it is. Dropping it copies it first, which needs free memory and disk space; the page says so.
- Fixed: the gene box could look empty after a change of page although its gene was still shown.
- Downloaded GO and GSEA dot plots and enrichment maps (bulk too) now have a legend for the dot size.
- Tidier: the overview is part of the *Open* page; *Transposable elements* and *Integrate* are only in the bulk menu; notes appear once; the *Project* choice is gone; gene IDs are only in the downloads; *Preview at print size* is in the palette menu of each plot.

**Single cell, tried on two published mouse datasets** (ageing ovary, 4 young and 4 old mice; *Col7a1* knockout skin, 2 WT and 2 KO)
- Files from CELLxGENE: the **cell type and condition columns are found** by themselves. Before, a column of database codes or a score could be taken for the cell type.
- WT and KO are read from the **sample names** (WT1, KO1) when the file has no condition column, and the younger or healthy group is chosen as the control.
- No more false warning that a second name for the condition (for example age and stage) is mixed up with it.
- The *Genes* page starts with a gene that is on in it.
- Plots: a "0" in *Significant genes per cell type* stood on the wrong side, and long cell type names squeezed the cell-cycle bars.

## 0.12.0 (December 2026)
**New: single-cell RNA-seq** (switch *Bulk / Single cell* at the top). For processed files from your facility.
**This part is new, please check your results.** So far it was tested on made-up and simulated data, not on a real facility file. Compare a few genes and cell numbers with what you already know.
- **Open a .h5ad**: cell types, UMAP, samples and values are used exactly as they are. Nothing is filtered, corrected or clustered again, and your file is never changed. The page shows what is in the file, lets you say which columns are cell type, condition and replicate, and checks the design (enough replicates, litter or batch mixed up with genotype, leaked RNA) before any test.
- **UMAP, Cell types, Genes**: maps side by side per condition with the same number of cells and the same colour scale, markers, dot plots, violins with one dot per replicate, two genes together. A cell type has the same colour everywhere.
- **Cell type shares**: which types become rarer or more common, tested on replicates.
- **WT vs KO per cell type**: is the gene really lost, and which genes change. Reads are added up per animal (pseudobulk, DESeq2), so cells never count as replicates.
- **Scores**: cell-cycle phase, ready-made scores (signalling, ageing and senescence, inflammation, hormones and others) with the paper behind each one, your own genes, and **your bulk result scored in every cell type**.
- **Results**: the main findings on one page, marked strong or weak, with the reason.
- *Preview at print size* shows a figure in millimetres as it will be printed.
- Example: made-up embryos with known changes. Not included yet: the SenCat senescence lists, trajectories, and pages for dormancy, inflammation and uterus.

**Also new: a box for your own genes**
- **"Your genes" box in plain sight**: type or paste gene names above the *Integrate* heatmap and it shows exactly these genes. Before, the box was hidden in the *Genes* menu. The same box is now always visible on the heatmaps of differential expression, of several comparisons and of differential methylation. It says which names were not found; empty it to go back to the automatic choice.
- **Label your genes** on *Integrate > FC vs FC* (new) and on the methylation scatter plots (was inside *Plot options*).
- *Methylation profile heatmaps* can be split by genes you type, not only by a saved list.
- Fixed: in the exported methylation heatmap the gene names were hidden under the hyper / hypo strip.

## 0.10.2 (December 2026)
**Integrate: results that change.** Please combine your datasets again if you used an earlier version:
- **All nearby peaks of a gene count together.** Their reads are added up and tested as one, so one small peak no longer speaks for the gene (methylation: the reads of all linked regions). Promoter only, nearest, largest change and mean are still choices in the setup. Genes with regions going up and others going down are counted, and the table shows both numbers.
- **Motifs** use the same cut-off as the Motifs page: a match that random DNA gives in 1 of 10,000 positions.
- **TF network**: TFs come first when their target genes change more often than other genes near changed peaks with the same number of peaks, not when their motif is common. The page says so when no TF stands out.
- **Chromatin states**: a region changes state only when a mark changes significantly there. A peak that was just missed in one condition no longer counts.
- **Enhancer-gene correlation** needs 8 paired samples. Below that, the table shows whether the element and the gene change in the same direction.
- **Opposite comparisons** (liver vs forebrain with forebrain vs liver) are turned round automatically, with a note.

**New**
- **More than by chance?** Overlaps show how many genes or regions were measured in every dataset and how many shared changes you would expect by chance.
- The page opens on *Summary*.
- **Example data**: ATAC and H3K27ac keep their background signal. Before, peaks of one tissue had no reads at all in the other, which gave huge fold changes.

**Fixed**
- A comparison that was run again under the same name with other settings is used at once; Integrate kept the old one.

## 0.10.1 (December 2026)
**Results that change.** The defaults of several pages are stricter or fairer. Please re-run these analyses if you used 0.10.0:
- **TF and pathway activity**: the p-value takes into account that the targets of a TF move together. Far fewer false hits; the scores are the same.
- **GSEA**: gene sets count as significant below FDR 0.05 (was 0.25). You can change it on the page.
- **Co-expression**: the module-trait p-values are corrected for the number of modules and traits, with a warning below 15 samples.
- **Motifs** (peaks, promoters, TF activity from ATAC, browser): a match must be one that random DNA gives in 1 of 10,000 positions. Before, long vague motifs matched almost every peak. *Match strictness* has a looser and a stricter choice. *Integrate* still uses its own cut-off.
- **Consensus peaks**: a peak must be found in two replicates of one group. The old rules are on the Import page.
- **GREAT** compares only with the chromosomes that have data.
- **Methylation with expression** uses the average of the whole promoter of each gene. The most significant region is still a choice.
- **Transposable elements in peaks**: gained or lost peaks compared with all peaks come first; the genome is a choice.

**New**
- **Differential peaks without replicates** gives fold changes, clearly marked as not tested, instead of stopping.
- **Comparing two comparisons** warns when they share samples: the same control alone makes them look alike.
- **Differential expression** points out a batch column that the model leaves out, with a button to add it.
- **Genome-wide methylation shifts** are named at the top of the methylation pages, and regions and repeat families are shown as measured and relative to the shift.
- **Repeat families** show how many copies or peaks each value rests on, and values below a minimum you set are grey.

## 0.10.0 (December 2026)
**Results that change.** Please re-run these comparisons if you used 0.9.0:
- **Spike-in normalisation** had no effect on differential peaks and TE tests. It does now.
- **Differential methylation**: regions share their variability across the genome, so 2-3 replicates give far fewer false hits; DMRs use neighbouring CpGs and are now found at usual coverage (about 12 reads per CpG). A CpG needs two covered samples per group.
- **modkit files** read as "total" counted 5mC only. They now count 5mC + 5hmC.
- **Integrate**: "Activator or repressor" gave confident answers for random peaks; methylation profiles counted positions without a CpG as 0 %; regions without methylation data were called unmethylated.
- **Co-expression**: some genes landed in the module next to theirs, and the automatic soft-threshold power could be picked from a bad fit.
- **Consensus peaks** rebuilt with a higher minimum number of samples kept the counts of the old peaks.
- **Peak counts estimated from bigWigs** were too high, and samples whose peaks have several summits showed too many peaks.
- **After batch correction (ComBat-seq)**, tests use the original counts with the batch in the design.
- **CUT&RUN folders** (nf-core/cutandrun): replicates named `_R1` / `_R2`, spike-in reports and MACS2 peaks are matched to the right sample.

**New**
- **"Can I trust this?"**: a green, amber or red label with the reasons on every comparison (replicates, depth, quality, batches), and notes on single genes and peaks that rest on few reads.
- **Automatic saving**: your work is saved while you use the app and offered again after a crash or a closed window. *Recent work* on the start page opens your last projects.
- **Make samples comparable by** reads in peaks, all mapped reads or spike-in reads (differential peaks), with a warning when the signal changes everywhere.
- **Changes across datasets**: choose genes (typed, saved list, pathway, pattern), filters, order and colours; significance stars; a colour range for each dataset; grey for no data. *Transposable elements > Across assays* has the same heatmap, with subfamilies and a minimum number of copies.
- **Explain this gene**: names the peak and its distance, shows the values of each sample and says why data are missing.
- **TF network**: only expressed TFs, similar motifs grouped, clearer TF × target heatmap; the view is a drop-down.
- **Motifs**: a background with the same GC content. **ATAC quality limits** for mouse. A note on Tn5 bias at footprints.
- **Peak sets**: switch between SEACR stringent, SEACR relaxed and MACS peaks of one folder.
- **Whole-genome methylation**: files with 20 million CpGs load in seconds and fit in memory. Crowded plots draw a part of the dots and say so.
- **Excel and ZIP exports** include every result table (peaks, chromatin, methylation, TEs, modules).
- **Example data**: liver and forebrain are now of the same age (E16.5) in all datasets, each replicate has its own peaks, and ATAC has fragment sizes.

**Fixed**
- Crashes: MDS in methylation QC, Undo after a button, the same comparison on both axes, motif positions around a sample's peaks.
- Plots: names no longer cover each other in exported figures, notes no longer sit on bars, heatmaps keep rows with the same name, groups keep their colour everywhere.
- Messages say when a problem is in the app and not in your data. Damaged bigWig files are named and left out.

**Checked**: results are tested on simulated data with a known answer and on data in which nothing changes, every setting is tried, and the results of the example data are compared with the previous version at each release.

## 0.9.0 (December 2026)
- **New top bar**: *Bulk* / *Single cell* on the left (single cell is coming), the appearance button on the right, then the data types as full-width tabs (RNA-seq, ChIP-seq, CUT&RUN, ATAC-seq and Methylation; none is cut off any more), and a *Dataset* chip below: which data is open, with switching, renaming, removing and loading another. The welcome page lists every data type, Methylation and Transposable elements included.
- **One Code button** on each analysis and under every plot. In the code window, *Explain each step* switches the comments on, *Colours* picks a code colour scheme (GitHub Light / Dark, VS Code Light / Dark+, Monokai, Solarized, Dracula, One Dark) and A− / A+ change the text size; your choice is remembered. Plots of pages without an analysis script (QC, TF activity, scores, motifs, GREAT, Integrate…) get code that redraws the plot from the numbers it shows, in Python and R.
- **Plot downloads** have matching file icons: a picture (PNG), a pen (SVG, editable) and "PDF".
- **Plots tidied across the app** (all 150+ plots were drawn on the example data and checked): legends no longer sit on colour bars or titles (one shared legend layout for every heatmap), log axes say 1k / 10k instead of stray "2"s, labelled cut-off lines, titles that say what the plot is, dot-size legends, no more 1-pixel dots, no "PC2 (0 %)", labels kept apart on volcano / PCA / FC plots, the TE page says "families", the region-size histogram is drawn, and more. ATAC / ChIP plots explain the ±10 fold changes of peaks found in one tissue only.
- **DMR heatmap**: the legend (*Group*, *Direction*) sits apart from the colour bar, the direction strip is labelled, and every row has a name ("no nearby gene" where none is close).
- **Profile heatmaps** (Regions & profiles): regions without methylation data are left out (with a note), rows can be split by k-means clusters, expression level, DMR status, promoter class or a gene list, with a mean profile (± SE) per block on top, a Δ panel, 5mC and 5hmC side by side, colour schemes and ranges, the rows as a table, saving a block as a gene list and opening a row in the Locus view.
- **Scatter plots with the full toolkit** (CpG o/e vs promoter methylation, UMR / LMR segments): colour by class, Δ methylation, group or expression; labelled cut-offs; label genes by name or the top N; dot size and opacity; density contours; box plots in the margins; lasso or click to list, label or save points; the table as CSV / Excel.
- **UpSet plots** (Integrate, Compare, Peaks, Differential methylation): "regions" where regions are counted, one label size, a smallest-bar setting, how many bars and sorting by size or number of sets; the set names fit; Integrate colours sets by dataset (dark = up, light = down) and a click on a bar lists its regions (with the nearest gene), exports them or opens one in the genome browser.
- **Glossary** (Help): about 90 terms, A-Z with letter headings, a search box and a jump bar; now with methylation, TE and plot terms.
- **Automatic plot check** for every new version: all plots are drawn on the example data and checked for overlapping or cut-off text, colliding labels, empty plots and tiny dots; a gallery of every plot comes with each build, and a failing plot stops the release.

## 0.8.0 (December 2026)
- **Show the code** of an analysis (for transparency and for methods sections): two small buttons on differential expression, differential peaks, differential methylation, GO enrichment, GSEA and TE expression, and under their plots. *Code* gives the Python script that reproduces the run with the exact settings and samples (it uses the same libraries as the app, so it gives the same numbers) and the R / Bioconductor equivalent (DESeq2, limma-voom, methylKit, clusterProfiler, fgsea) for comparison. *Code + comments* adds plain-language explanations of each step and setting, the tools with their versions, and the references with DOIs. Download as .py, Jupyter notebook or .R, or *Everything* as a zip with the input data of that run.
- **Differential methylation**: *Volcano* and *Heatmap* are now separate tabs. The volcano has its own colour cut-offs and labels; the heatmap can show the top, most changed, hyper- or hypomethylated regions, the ones you selected or a gene list, as % methylation, row z-score or difference from the row mean, with group means, clustering of regions and samples, hyper / hypo blocks and row labels.
- **Dataset names** say what is in them (for example "Methylation: WGBS, forebrain vs liver (5mC+5hmC) · example") instead of "Methylation (2)". Rename or remove a dataset with the pencil next to its name. Loading the same data twice replaces the copy and says so.
- **Side panel order**: the pages of each data type, then *Transposable elements* and *Integrate*, then *Figures & report* always last.
- **Plot downloads** are now small PNG, SVG and PDF buttons with tips; the *Appearance* button is a palette icon. TIFF moved to the *Figure studio* (for journals that ask for it). *Add to report* is unchanged.

## 0.7.1 (December 2026)
- **Transposable elements**: the built-in RepeatMasker table (mm10, mm39, hg38) failed to load after downloading ("Error tokenizing data"). It now loads; if a download is blocked or broken, the page says so and offers loading the file instead.

## 0.7.0 (December 2026)
- **DNA methylation: many more views.**
  - *Quality control*: violin / density plots of methylation levels, MDS next to PCA, and a clustered heatmap of the most variable 1 kb windows.
  - *Differential methylation*: the result is now in tabs. Volcano with labels and highlighted gene lists, Δ methylation against mean level, Manhattan plot and karyogram (hyper vs hypo along the chromosomes), DMR sizes, where DMRs fall (promoters, CpG islands, shores, shelves, gene bodies, intergenic, as stacked bars and as enrichment over the tested regions), **GO terms of genes near DMRs** (GREAT-style), UpSet across comparisons, and a button that adds Δ methylation and the DMRs to the genome browser.
  - *Regions & profiles*: profile heatmaps (one row per region, sorted, with group means on top), the island / shore / shelf / open-sea landscape, CpG density against methylation and promoter classes (high, intermediate and low CpG promoters).
- **Methylation tools** (new page): UMRs, LMRs and PMDs (MethylSeekR-style; UMRs ≈ promoters, LMRs ≈ active enhancers), CpG heterogeneity (methylation entropy), the mouse epigenetic clock (Thompson et al. 2018; with the caveats spelled out, and a note when too few clock CpGs are covered) and the imprinting control regions (H19, IG-DMR, Snrpn, Kcnq1ot1, Peg3 …; about 50 % expected).
- **Locus view** (new page): every CpG of a gene or region per sample (lollipops) and group means along the locus. With BAM files (Bismark / bwa-meth XM tags, or MM/ML tags from Nanopore / PacBio): the single reads, discordant reads (read-level heterogeneity) and allele-specific methylation at heterozygous SNPs.
- **5mC + 5hmC**: the 5hmC share of modified CpGs per region type (gene bodies of highly vs not expressed genes when RNA-seq is loaded) and a list of TET-target-like regions.
- **Methylation with expression & peaks**: a starburst plot (signed −log10 p of methylation against RNA), methylation over gene bodies by expression level, a heatmap of changed peaks overlapping hyper- / hypomethylated regions, and methylation at TF motif sites (CTCF, NRF1 and others that can't bind methylated DNA; ZFP57, KLF4 that prefer it).
- **Transposable elements** (new page, for every data type): RepeatMasker built in (mm10, mm39, hg38; downloaded once) with L1, ERV (IAP, MERVL, ETn), SINE families and subfamilies. TE expression from a TEtranscripts / TEcount table, from BAM files or estimated from RNA-seq coverage, with DESeq2 per subfamily / family; peaks over TE families (observed / expected); TE methylation per family, young vs old elements (divergence), profiles over full-length elements and Δ per family; one TE heatmap across all assays, and TE families near changed genes. Plain notes on multimapping reads of young TEs. The example includes the mouse chr11 RepeatMasker table and TE counts for the liver / forebrain RNA-seq.

## 0.6.0 (December 2026)
- **DNA methylation (EM-seq and E5hmC-seq)**: a new *Methylation* data type (pick it at the top of the side panel).
  - **Import** Bismark coverage files and CpG reports, MethylDackel and Biscuit bedGraphs, or modkit / ONT bedMethyl files, from a folder or by upload. No alignment: start from your methylation calls. Both strands of each CpG are merged.
  - Tell the app which samples are EM-seq (5mC + 5hmC) and which are E5hmC-seq (5hmC), and which belong together. **5mC is then total minus 5hmC** for each pair.
  - **Quality control**: conversion from the lambda / pUC19 spike-ins or CHH calls (a warning below 99 %), coverage, methylation distributions, M-bias (Bismark M-bias files), sample correlation and PCA.
  - **Differential methylation** between two groups with replicates: single CpGs (DMCs), DMRs merged from them, or regions (promoters, CpG islands, shores, gene bodies, 1 kb windows, peaks of your ChIP / CUT&RUN / ATAC datasets, your own BED file). Minimum reads, minimum change and the significance cut-off are yours to set. Δ methylation volcano, heatmap of DMRs, save regions or genes as lists, open in the genome browser.
  - **5mC + 5hmC together**: each region classed as unmethylated, 5mC, 5hmC or mixed per group; how regions move between states from reference to test (e.g. 5hmC → 5mC when TET activity is lost); Δ5mC against Δ5hmC with quadrants; 5hmC by region type.
  - **Regions & profiles**: methylation per region type and metaplots over genes (TSS to TES), your regions or saved lists.
  - **Methylation and expression**: promoter (or gene body) methylation change against RNA-seq fold change, with gained / lost classes you can save, and methylation profiles at your chromatin peaks.
  - Genome browser tracks (% methylation per sample, 5mC / 5hmC), and motif enrichment in DMRs on the *Motifs* page.
  - **Integrate**: methylation as a dataset next to RNA-seq and chromatin. Overlaps, fold change against Δ methylation, gene card with nearby regions, and a methylated / unmethylated layer in *Chromatin states* (e.g. "Active promoter, unmethylated").
  - **Example data**: mouse E16.5 liver vs forebrain whole-genome bisulfite sequencing from ENCODE (chromosome 11 region, 2 replicates each), matching the RNA-seq, ATAC and H3K27ac examples. There is no public mouse 5hmC set to go with it, so the 5mC + 5hmC page needs your own data.
- **Mac**: IBlabSeq now opens in its own window with its own Dock icon, so it shows up in the Dock and in Cmd-Tab like other apps (it used to be a browser window). If the window can't be opened, the app falls back to the browser as before.
- **Add to report** is now also under the combined figure in *Figure studio*.
- **HTML report**: every figure is now also saved as a picture, so the report shows the plots in viewers that don't run scripts (Quick Look, mail previews, some file viewers). In a browser you still get the interactive plots.

## 0.5.0 (December 2026)
- **RNA-seq reads in the genome browser**: a new *Genome browser* page for bulk RNA-seq.
  - Pick your nf-core/rnaseq results folder (or any folder). bigWigs, BAM files with their index and STAR `SJ.out.tab` splice junctions are found and matched to your samples by name. Forward and reverse strand bigWigs are added up.
  - Coverage per sample or per group, splice junctions added up per group, reads (BAM) and sashimi plots. *Group the tracks by* any column of the sample sheet.
  - **Show in the genome browser** buttons for genes picked on the volcano plot or in the results table.
  - On the ChIP / CUT&RUN / ATAC genome browsers, *RNA-seq coverage* (group means or samples) can be drawn under the signal when both use the same genome.
  - **Integrate**: the gene card's mini browser includes the RNA-seq coverage per group, with a button to open the gene's reads.
- **Integrate → Chromatin states**: after *Show the states in the genome browser*, a note says where the tracks are, with a **Go to the genome browser** button (pick the dataset and, optionally, a gene to open at). *Open in the genome browser* on the gene card and in BETA now switches to the right assay by itself.
- **Integrate** stays on the tab you are on when you press a button (it used to jump back to *Overlaps*, which hid the result).
- The RNA-seq genome browser opens at the most changed gene of your comparison, where the reads are.
- The *Everything this app needs is in place* message (Help → Check installation) is readable in the dark-panel themes.
- Closing the IBlabSeq window now shuts the app down after about 20 seconds, so you don't have to press Quit (a page reload or Restart within that time keeps it running).
- *View N more* in the side panel is bold and in the panel's accent colour (yellow in the default theme), so it is easier to notice.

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
