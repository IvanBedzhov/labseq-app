"""Glossary shown under Help: every term and abbreviation the pages use, in plain language, sorted A-Z.

Keep the entries in alphabetical order (case-insensitive): a test checks it, and another checks that the abbreviations
the pages print have an entry here."""

from __future__ import annotations

GLOSSARY: dict[str, str] = {
    '.h5ad': 'File of a processed single-cell experiment (AnnData): the values of every gene in every cell, plus '
             'cell types, samples and UMAP.',
    '5hmC': '5-hydroxymethylcytosine: an oxidised form of 5mC made by TET enzymes, often an intermediate of '
            'demethylation; enriched in gene bodies of active genes and at enhancers, high in brain.',
    '5mC': '5-methylcytosine: the classic DNA methylation mark, on CpGs in mammals. High at most of the '
           'genome, low at CpG island promoters.',
    'ABC': 'Activity-by-contact: links an enhancer to a gene by its activity (signal) times its contact with '
           'the promoter (here estimated from distance).',
    'ambient RNA': 'RNA from burst cells that floats in the suspension and ends up in every droplet. Genes of '
                   'abundant or fragile cells (haemoglobin, neutrophil granules) then seem to be on everywhere.',
    'ANOVA': 'Analysis of variance: tests whether a value differs between more than two groups at once.',
    'ASM': 'Allele-specific methylation: one allele methylated, the other not (e.g. imprinted regions); seen '
           'as two kinds of reads at one locus.',
    'ATAC-seq': 'Assay for transposase-accessible chromatin: reads mark open chromatin (promoters, '
                'enhancers).',
    'baseMean': 'Mean of the normalised counts over all samples: how strongly the gene is expressed.',
    'BD Rhapsody': 'A single-cell platform from BD (Becton Dickinson) that captures cells in micro-wells; its pipeline writes a table of counts per cell and gene, like 10x.',
    'BETA': "Binding and expression target analysis: whether a factor's binding near genes goes with their "
            'up- or down-regulation (activator or repressor), from regulatory potential.',
    'bigWig': 'Indexed file of signal along the genome (coverage); what the genome browser and profiles read.',
    'BMP': 'Bone morphogenetic protein: a family of signalling proteins (Bmp2, Bmp4 and others) that act through SMAD1/5/9.',
    'C57BL/6 × CAST': 'Two mouse strains; crosses give reads that can be told apart by SNPs (for allele-'
                      'specific methylation).',
    'CC BY 4.0': 'A licence of published data: anyone may use and share it when the source is named.',
    'cell-cycle phase': 'G1, S or G2/M, guessed for every cell from its S and G2/M genes. Rough; resting (G0) cells '
                        'are counted as G1.',
    'CHH / CHG': 'Cytosines outside CpGs (H = A, C or T). Their methylation is near 0 % in most mouse '
                 'tissues, so it is used to check conversion.',
    'ChIP-seq': 'Chromatin immunoprecipitation + sequencing: where a protein or histone mark sits on the '
                'genome.',
    'conversion rate': 'Share of unmethylated cytosines read as T after bisulfite / enzymatic conversion; '
                       'should be above 99 %. Lower values inflate methylation.',
    "Cook's distance": "How much a single count pulls a gene's fit. Very high values flag outlier counts.",
    'CpG': 'A C followed by a G on the same strand: where DNA methylation happens in mammals.',
    'CpG island': 'Stretch of DNA rich in CpGs (high GC, CpG o/e > 0.6), usually at promoters and usually '
                  'unmethylated. Shores (≤ 2 kb) and shelves (2-4 kb) flank it.',
    'CpG o/e': 'CpG observed / expected: CpGs counted in a region divided by C × G / length. Low genome-wide '
               '(CpGs mutate when methylated), high at CpG islands.',
    'CUT&RUN': 'Cleavage under targets and release using nuclease: like ChIP-seq, with less background and '
               'fewer cells.',
    'deepTools': 'Tools (and the style of plot) for signal profiles and heatmaps over regions (plotProfile, '
                 'plotHeatmap).',
    'dispersion': 'Biological variability of a gene between replicates, beyond counting noise.',
    'divergence': "How far a transposable element copy has mutated from its family's consensus (%): young "
                  'copies have low divergence and may still be active.',
    'DMC': 'Differentially methylated CpG: one CpG whose methylation differs between groups.',
    'DMR': 'Differentially methylated region: neighbouring CpGs that change together between groups.',
    'doublet': 'Two cells read as one. They show the marker genes of two cell types at once.',
    'E5hmC-seq': 'Enzymatic 5hmC sequencing: reads only 5hmC (5mC is converted away), so it measures 5hmC '
                 'alone.',
    'eigengene': "First principal component of a module's genes: one value per sample summarising the module.",
    'EM-seq': 'Enzymatic methyl-seq: enzymatic conversion instead of bisulfite; reads 5mC + 5hmC together '
              "('total').",
    'entropy': 'Methylation entropy: how mixed the reads are at a CpG or region (0 = all reads alike, high = '
               'mixed methylated and unmethylated reads, i.e. cell-to-cell heterogeneity).',
    'epigenetic clock': 'A weighted sum of methylation at chosen CpGs that estimates age; trained on other '
                        'tissues and strains, so treat it as relative.',
    'ERV': 'Endogenous retrovirus: LTR transposable elements from ancient viral infections (IAP, MERVL, ETn '
           'in mouse).',
    'family': 'Transposable element family (e.g. L1Md_T); families group into classes (LINE, SINE, LTR, DNA) '
              'and split into subfamilies.',
    'FDR': 'False discovery rate: the expected share of false positives among the results called significant.',
    'FGF': 'Fibroblast growth factor: a family of signalling proteins that act through the receptors Fgfr1 to Fgfr4.',
    'FPKM': 'Fragments per kilobase per million reads: length- and depth-normalised expression; fine for '
            'looking, not for DE tests (use counts).',
    'GDF': 'Growth differentiation factor: signalling proteins related to the BMPs, for example Gdf9 from the oocyte.',
    'GREAT': 'Genomic regions enrichment of annotations tool: GO enrichment for regions, via the genes whose '
             'regulatory domain they fall in (binomial test over regions).',
    'GS': 'Gene significance (WGCNA): correlation of a gene with a trait; with high kME it marks trait-'
          'related hub genes.',
    'GSEA': "Gene set enrichment analysis: whether a set's genes sit at the top or bottom of the ranked gene "
            'list.',
    'GSVA': 'Gene set variation analysis: a per-sample score of how active a gene set is relative to the '
            'other samples.',
    'HCOP': 'HGNC comparison of orthology predictions: the human-mouse gene name mapping used for gene sets.',
    'HCP': 'High-CpG promoter (CpG o/e > 0.75, GC > 55 %): CpG island promoter, stays unmethylated even when '
           'silent.',
    'IAP': 'Intracisternal A-particle: young, active mouse ERV family; silenced by DNA methylation.',
    'ICP': 'Intermediate-CpG promoter: between HCP and LCP.',
    'ICR': 'Imprinting control region: methylated on one parental allele only (about 50 % in bulk data).',
    'independent filtering': 'DESeq2 drops genes with too few reads to ever reach significance before '
                             'adjusting p-values, which gains power for the others.',
    'kME': 'Module membership: correlation of a gene with its module eigengene. Genes near 1 are hub genes.',
    'KO check': 'Whether the RNA of the knocked-out gene is really lower, per cell type. A KO that only removes a '
                'small exon can keep its RNA.',
    'L1': 'LINE-1: the main active autonomous retrotransposon family in mouse (L1Md_T, _A, _Gf are young).',
    'LCP': 'Low-CpG promoter (CpG o/e < 0.48): methylated unless the gene is active.',
    'lfcSE': 'Standard error of the log2 fold change: its uncertainty.',
    'LINE': 'Long interspersed nuclear element (e.g. L1): autonomous retrotransposon.',
    'litter effect': 'Embryos of one litter resemble each other. If all WT come from one litter and all KO from '
                     'another, litter and genotype cannot be told apart.',
    'LMR': 'Low-methylated region (MethylSeekR): few CpGs, intermediate methylation (10-50 %); typically '
           'enhancers.',
    'log2FC': 'log2 fold change: 1 = twice as much, -1 = half, 0 = no change. Positive means higher in the '
              'target group than in the reference.',
    'LTR': 'Long terminal repeat: retrotransposons with repeats at both ends (ERVs, MaLR).',
    'M-bias': 'Methylation along the read position; ends of reads often biased, so they are trimmed.',
    'MA plot': 'log2 fold change against mean expression; shows whether changes depend on expression level.',
    'MACS2': 'Peak caller for ChIP-seq / ATAC-seq (MACS3 is its successor); SEACR is a peak caller made for '
             'CUT&RUN.',
    'MAPQ': 'Mapping quality of a read: low when it fits several places equally well (multimapping).',
    'MDS': 'Multidimensional scaling: like PCA, places samples so that distances on the plot match their '
           'differences.',
    'MERVL': 'Mouse endogenous retrovirus L: active in the 2-cell embryo, silent later.',
    'Metacell': 'A small group of similar cells of one sample, joined because one cell has too few reads to correlate genes.',
    'Δ methylation': 'Difference in % methylation between two groups, in percentage points (pp): 60 % vs 40 %'
                     ' is Δ 20 pp.',
    'MEX': 'Market Exchange format: the folder of three files (matrix.mtx, barcodes, features) in which 10x Cell Ranger and others write counts per cell.',
    'multimapping': 'Reads that align equally well to several places (common for young TEs); counted '
                    'fractionally or per family rather than per copy.',
    'NES': "Normalised enrichment score (GSEA): positive when the set's genes sit at the up-regulated end of "
           'the ranked list, negative at the down-regulated end.',
    'ORA': 'Over-representation analysis: whether a gene list contains more genes of a set than expected by '
           'chance (hypergeometric test).',
    'padj': 'Adjusted p-value (Benjamini-Hochberg false discovery rate). padj < 0.05 means that, among all '
            'genes called at this cut-off, about 5 % are expected to be false positives.',
    'PCA': 'Principal component analysis: the main axes of variation between samples; samples close together '
           'are similar.',
    'PDR': 'Proportion of discordant reads: share of reads with both methylated and unmethylated CpGs '
           '(heterogeneity).',
    'PMD': 'Partially methylated domain: long (100 kb +) stretches of intermediate, variable methylation, '
           'typical of cultured or late-replicating cells.',
    'pseudobulk': 'The reads of all cells of one type from one animal, added up to one sample. Then the groups are '
                  'compared as in bulk RNA-seq, with animals as replicates, not cells.',
    'pvalue': 'Raw p-value of the test, before correcting for testing thousands of genes. Use padj to call '
              'genes.',
    'PVCA': 'Principal variance component analysis: how much of the variation each factor (group, batch) '
            'explains.',
    'RepeatMasker': 'The annotation of repeats and transposable elements in the genome (class, family, '
                    'divergence); built in for mouse mm10.',
    'RRBS': 'Reduced-representation bisulfite sequencing: bisulfite reads of CpG-rich regions only.',
    'RRHO': 'Rank-rank hypergeometric overlap: compares two ranked gene lists across all cut-offs at once.',
    'score (single cell)': 'Mean of the genes of a set in a cell, minus the mean of random genes with similar '
                           'expression (as in Scanpy and Seurat). Good for comparing cells within one score, not '
                           'between scores.',
    'scRNA-seq': 'Single-cell RNA sequencing: gene expression of each cell on its own. Many genes are missed in a '
                 'cell although they are on.',
    'SenMayo': 'Set of 125 genes that go up in senescent cells with age, mostly secreted factors (SASP). Built from '
               'the literature, tested in human and mouse bone.',
    'Show code': 'The Code button: Python and R code that reproduces an analysis (or redraws a plot) with the'
                 " exact settings used; 'Explain each step' adds comments, versions and references.",
    'shrinkage': 'LFC shrinkage pulls noisy fold changes of low-count genes towards 0 (apeglm or a normal '
                 'prior), so they rank sensibly. p-values do not change.',
    'SINE': 'Short interspersed nuclear element (B1, B2 in mouse): non-autonomous retrotransposon.',
    'soft power': 'WGCNA raises correlations to this power so strong links dominate and the network becomes '
                  'close to scale-free. 0 picks the lowest power with a scale-free fit R² of at least 0.8.',
    'STAR': 'RNA-seq aligner; its SJ.out.tab file lists splice junctions (sashimi arcs in the browser).',
    'starburst': 'Plot of Δ methylation against RNA log2FC per gene; quadrants show genes that lose '
                 'methylation and go up, etc.',
    'stat': 'Test statistic (Wald z, likelihood-ratio chi-square, or moderated t for limma).',
    'subfamily': 'Finer transposable element group within a family (e.g. L1Md_T within L1); differ in age.',
    't-SNE': 'Older kind of cell map, like UMAP: neighbours are meaningful, distances between groups are not.',
    'TAB-seq': 'TET-assisted bisulfite sequencing: reads 5hmC only (like E5hmC-seq).',
    'TCA cycle': 'Tricarboxylic acid (Krebs) cycle: burns acetyl-CoA in the mitochondria and feeds the respiratory chain.',
    'TE': 'Transposable element: DNA that can (or once could) copy itself to new places; about 40 % of the '
          'mouse genome.',
    'TET': 'Ten-eleven translocation enzymes (TET1-3): oxidise 5mC to 5hmC and beyond, the first step of '
           'active demethylation.',
    'TEtranscripts': 'Method that counts RNA-seq reads per TE family, sharing multimapping reads, for TE '
                     'differential expression.',
    'TOM': 'Topological overlap: how many neighbours two genes share in the co-expression network (0 to 1).',
    'TSS': "Transcription start site: where a gene's transcript begins. TES: where it ends.",
    'UMAP': 'Map that puts similar cells close together. Neighbours are meaningful; the distance between far-apart '
            'groups, and the size of a group, are not.',
    'UMI': 'Unique molecular identifier: a short random tag on each captured RNA molecule, so copies made by PCR are counted once. Reads (UMIs) per cell = molecules counted.',
    'UMR': 'Unmethylated region (MethylSeekR): many CpGs, near 0 % methylation; typically CpG island '
           'promoters.',
    'UpSet': 'Plot of overlaps between many sets: each bar counts items in exactly the combination shown by '
             'the dots below it (clearer than a Venn for more than three sets).',
    'VST': 'Variance-stabilising transformation: log2-like counts whose spread no longer depends on '
           'expression level. Used for PCA, heatmaps, clustering and WGCNA, never for the DE test itself.',
    'WGBS': 'Whole-genome bisulfite sequencing: reads 5mC + 5hmC at every CpG (like EM-seq).',
    'WGCNA': 'Weighted gene co-expression network analysis: groups genes that rise and fall together into '
             'modules.',
    'z-score': "Each gene's values minus its mean, divided by its standard deviation: shows the pattern "
               'across samples, not the expression level.',
}

# abbreviations the pages print that are common enough to need no entry
KNOWN = {"SNE", "G0", "G2", "G2M", "RNA", "DNA", "GO", "PNG", "SVG", "PDF", "CSV", "TSV", "BED", "BAM", "GTF", "TIFF", "URL", "ID", "IDS",
         "UMAP", "KO", "WT", "GC", "CPM", "TPM", "PC", "SE", "SD", "HTML", "R", "OK", "QC", "DE", "MB", "KB", "BP",
         "ENCODE", "GEO", "CZ", "BY",  # CZ CELLxGENE, CC BY
         "JASPAR", "HOMER", "CTCF", "NRF1", "TF", "TFS", "FASTA", "IGV", "API", "AND", "OR", "NOT",
         "UCSC", "NCBI", "MGI", "HGNC", "MSIGDB", "KEGG", "DOI", "PP", "LFC", "UI", "CPU", "GB", "RAM", "NA", "TSS",
         "TES", "ES", "MM", "HG", "GRC", "VS", "MPI", "II", "III", "XLSX", "JSON", "MAD", "FC", "LRT", "CI", "NB", "BH",
         "MAX", "MIN", "SNP", "SNPS", "ATAC", "CHIP", "WGS", "NF", "IQR", "XY", "CDS", "UTR", "BETA", "PMDS", "LMRS",
         "UMRS", "DMRS", "DMCS", "TEX", "ICRS", "HCPS", "LCPS", "ICPS", "ERVS", "ERVK", "MT", "LINES", "SINES", "LTRS",
         "CPG", "CPGS", "H3K27AC", "H3K4ME3", "H3K27ME3", "H3K9ME3", "H3K36ME3", "H3K4ME1", "IAPS", "PE", "MSE", "AUC", "LOC", "ML", "CORE", "MODULE", "GMT", "SIF", "VCF", "GFF", "TXT", "DMSO", "K562", "YY1", "KLF4", "ZFP57", "CEBPB", "ETS", "J02459", "L09137", "B1", "B2", "B6", "CAST", "C57BL", "E14", "E15", "E16", "SJ", "MACS3", "SEACR", "PC1", "PC2", "PC3", "TSSS", "ACE", "AP", "CH", "CHH", "CHG", "XM", "NH", "OB", "OT", "CUT", "RUN", "EM", "ROC", "N", "X", "Y", "M", "A", "B", "C", "D"}


def entries() -> list[tuple[str, str]]:
    return sorted(GLOSSARY.items(), key=lambda kv: _key(kv[0]))


def _key(term: str) -> str:
    t = term.lstrip("Δ").strip()
    return t.casefold()


def letter(term: str) -> str:
    c = _key(term)[:1].upper()
    return c if c.isalpha() else "#"
