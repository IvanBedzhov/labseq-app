"""Papers behind the tools the app uses: shown at the bottom of each page and in the Methods text."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ref:
    tool: str  # what the paper is for (shown in bold)
    text: str  # citation
    doi: str = ""
    url: str = ""  # link when there is no DOI (software pages)

    @property
    def link(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else self.url


REFS: dict[str, Ref] = {
    "tirosh": Ref("Cell cycle genes, gene scores", "Tirosh I et al. Dissecting the multicellular ecosystem of metastatic melanoma by single-cell "
                  "RNA-seq. Science 352, 189-196 (2016).", "10.1126/science.aad0501"),
    "scanpy": Ref("Scanpy (score method)", "Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene expression data analysis. Genome Biol 19, "
                  "15 (2018).", "10.1186/s13059-017-1382-0"),
    "squair": Ref("Why replicates, not cells", "Squair JW et al. Confronting false discoveries in single-cell differential expression. Nat Commun 12, "
                  "5692 (2021).", "10.1038/s41467-021-25960-2"),
    "propeller": Ref("propeller (cell type shares)", "Phipson B et al. propeller: testing for differences in cell type proportions in single cell data. "
                     "Bioinformatics 38, 4720-4726 (2022).", "10.1093/bioinformatics/btac582"),
    "senmayo": Ref("SenMayo", "Saul D et al. A new gene set identifies senescent cells and predicts senescence-associated pathways across tissues. Nat "
                   "Commun 13, 4827 (2022).", "10.1038/s41467-022-32552-1"),
    "fridman": Ref("Fridman senescence genes", "Fridman AL, Tainsky MA. Critical pathways in cellular senescence and immortalization revealed by gene "
                   "expression profiling. Oncogene 27, 5975-5987 (2008).", "10.1038/onc.2008.213"),
    "hsiao": Ref("Liver genes (control)", "Hsiao LL et al. A compendium of gene expression in normal human tissues. Physiol Genomics 7, 97-104 (2001).",
                 "10.1152/physiolgenomics.00040.2001"),
    "progeny_mouse": Ref("PROGENy for mouse", "Holland CH, Szalai B, Saez-Rodriguez J. Transfer of regulatory knowledge from human to mouse for functional "
                         "genomics analysis. Biochim Biophys Acta Gene Regul Mech 1863, 194431 (2020).", "10.1016/j.bbagrm.2019.194431"),
    "anndata": Ref("AnnData (.h5ad)", "Virshup I et al. anndata: Access and store annotated data matrices. J Open Source Softw 9, 4371 (2024).",
                   "10.21105/joss.04371"),
    "umap": Ref("UMAP", "Becht E et al. Dimensionality reduction for visualizing single-cell data using UMAP. Nat Biotechnol 37, 38-44 (2019).",
                "10.1038/nbt.4314"),
    "deseq2": Ref("DESeq2", "Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion for "
                  "RNA-seq data with DESeq2. Genome Biol 15, 550 (2014).", "10.1186/s13059-014-0550-8"),
    "pydeseq2": Ref("PyDESeq2", "Muzellec B, Teleńczuk M, Cabeli V, Andreux M. PyDESeq2: a python package for bulk "
                    "RNA-seq differential expression analysis. Bioinformatics 39, btad547 (2023).",
                    "10.1093/bioinformatics/btad547"),
    "apeglm": Ref("apeglm (LFC shrinkage)", "Zhu A, Ibrahim JG, Love MI. Heavy-tailed prior distributions for "
                  "sequence count data: removing the noise and preserving large differences. Bioinformatics 35, "
                  "2084-2092 (2019).", "10.1093/bioinformatics/bty895"),
    "limma": Ref("limma", "Ritchie ME et al. limma powers differential expression analyses for RNA-sequencing and "
                 "microarray studies. Nucleic Acids Res 43, e47 (2015).", "10.1093/nar/gkv007"),
    "voom": Ref("voom", "Law CW, Chen Y, Shi W, Smyth GK. voom: precision weights unlock linear model analysis tools "
                "for RNA-seq read counts. Genome Biol 15, R29 (2014).", "10.1186/gb-2014-15-2-r29"),
    "bh": Ref("Benjamini-Hochberg (padj)", "Benjamini Y, Hochberg Y. Controlling the false discovery rate: a "
              "practical and powerful approach to multiple testing. J R Stat Soc B 57, 289-300 (1995).",
              "10.1111/j.2517-6161.1995.tb02031.x"),
    "gseapy": Ref("GSEApy", "Fang Z, Liu X, Peltz G. GSEApy: a comprehensive package for performing gene set "
                  "enrichment analysis in Python. Bioinformatics 39, btac757 (2023).",
                  "10.1093/bioinformatics/btac757"),
    "gsea": Ref("GSEA", "Subramanian A et al. Gene set enrichment analysis: a knowledge-based approach for "
                "interpreting genome-wide expression profiles. PNAS 102, 15545-15550 (2005).",
                "10.1073/pnas.0506580102"),
    "enrichr": Ref("Enrichr (gene-set libraries)", "Kuleshov MV et al. Enrichr: a comprehensive gene set enrichment "
                   "analysis web server 2016 update. Nucleic Acids Res 44, W90-W97 (2016).", "10.1093/nar/gkw377"),
    "msigdb": Ref("MSigDB Hallmark", "Liberzon A et al. The Molecular Signatures Database (MSigDB) hallmark gene set "
                  "collection. Cell Syst 1, 417-425 (2015).", "10.1016/j.cels.2015.12.004"),
    "reactome": Ref("Reactome", "Milacic M et al. The Reactome Pathway Knowledgebase 2024. Nucleic Acids Res 52, D672-D678 (2024).",
                    "10.1093/nar/gkad1025"),
    "gsva": Ref("GSVA", "Hänzelmann S, Castelo R, Guinney J. GSVA: gene set variation analysis for microarray and "
                "RNA-seq data. BMC Bioinformatics 14, 7 (2013).", "10.1186/1471-2105-14-7"),
    "ssgsea": Ref("ssGSEA", "Barbie DA et al. Systematic RNA interference reveals that oncogenic KRAS-driven cancers "
                  "require TBK1. Nature 462, 108-112 (2009).", "10.1038/nature08460"),
    "decoupler": Ref("decoupler", "Badia-i-Mompel P et al. decoupleR: ensemble of computational methods to infer "
                     "biological activities from omics data. Bioinform Adv 2, vbac016 (2022).",
                     "10.1093/bioadv/vbac016"),
    "collectri": Ref("CollecTRI (TF regulons)", "Müller-Dott S et al. Expanding the coverage of regulons from "
                     "high-confidence prior knowledge for accurate estimation of transcription factor activities. "
                     "Nucleic Acids Res 51, 10934-10949 (2023).", "10.1093/nar/gkad841"),
    "progeny": Ref("PROGENy (pathways)", "Schubert M et al. Perturbation-response genes reveal signaling footprints "
                   "in cancer gene expression. Nat Commun 9, 20 (2018).", "10.1038/s41467-017-02391-6"),
    "hcop": Ref("HCOP (mouse-human orthologs)", "Yates B, Gray KA, Jones TEM, Bruford EA. Updates to HCOP: the HGNC "
                "comparison of orthology predictions tool. Brief Bioinform 22, bbab155 (2021).",
                "10.1093/bib/bbab155"),
    "wgcna": Ref("WGCNA", "Langfelder P, Horvath S. WGCNA: an R package for weighted correlation network analysis. "
                 "BMC Bioinformatics 9, 559 (2008).", "10.1186/1471-2105-9-559"),
    "pywgcna": Ref("PyWGCNA", "Rezaie N, Reese F, Mortazavi A. PyWGCNA: a Python package for weighted gene "
                   "co-expression network analysis. Bioinformatics 39, btad415 (2023).",
                   "10.1093/bioinformatics/btad415"),
    "hdwgcna": Ref("hdWGCNA (WGCNA on groups of similar cells)", "Morabito S, Reese F, Rahimzadeh N, Miyoshi E, Swarup V. hdWGCNA identifies co-expression networks in "
                   "high-dimensional transcriptomics data. Cell Rep Methods 3, 100498 (2023).", "10.1016/j.crmeth.2023.100498"),
    "preservation": Ref("Modules checked in other data", "Langfelder P, Luo R, Oldham MC, Horvath S. Is my network module preserved and reproducible? PLoS Comput Biol 7, "
                        "e1001057 (2011).", "10.1371/journal.pcbi.1001057"),
    "dynamictreecut": Ref("Dynamic Tree Cut", "Langfelder P, Zhang B, Horvath S. Defining clusters from a "
                          "hierarchical cluster tree: the Dynamic Tree Cut package for R. Bioinformatics 24, 719-720 "
                          "(2008).", "10.1093/bioinformatics/btm563"),
    "rrho": Ref("RRHO2", "Cahill KM, Huo Z, Tseng GC, Logan RW, Seney ML. Improved identification of concordant and "
                "discordant gene expression signatures using an updated rank-rank hypergeometric overlap approach. "
                "Sci Rep 8, 9588 (2018).", "10.1038/s41598-018-27903-2"),
    "upset": Ref("UpSet plots", "Lex A, Gehlenborg N, Strobelt H, Vuillemot R, Pfister H. UpSet: visualization of "
                 "intersecting sets. IEEE Trans Vis Comput Graph 20, 1983-1992 (2014).",
                 "10.1109/TVCG.2014.2346248"),
    "nfcore": Ref("nf-core", "Ewels PA et al. The nf-core framework for community-curated bioinformatics pipelines. "
                  "Nat Biotechnol 38, 276-278 (2020).", "10.1038/s41587-020-0439-x"),
    "scipy": Ref("SciPy (clustering, statistics)", "Virtanen P et al. SciPy 1.0: fundamental algorithms for "
                 "scientific computing in Python. Nat Methods 17, 261-272 (2020).", "10.1038/s41592-019-0686-2"),
    "matplotlib": Ref("Matplotlib (exported figures)", "Hunter JD. Matplotlib: a 2D graphics environment. Comput Sci "
                      "Eng 9, 90-95 (2007).", "10.1109/MCSE.2007.55"),
    "seaborn": Ref("seaborn (mako, rocket, vlag, icefire colour scales)", "Waskom ML. seaborn: statistical data "
                   "visualization. J Open Source Softw 6, 3021 (2021).", "10.21105/joss.03021"),
    "cividis": Ref("cividis colour scale", "Nuñez JR, Anderton CR, Renslow RS. Optimizing colormaps with "
                   "consideration for color vision deficiency to enable accurate interpretation of scientific data. "
                   "PLoS One 13, e0199239 (2018).", "10.1371/journal.pone.0199239"),
    "plotly": Ref("Plotly (interactive plots)", "Plotly Technologies Inc. Collaborative data science. Montréal, QC "
                  "(2015).", url="https://plot.ly"),
    "streamlit": Ref("Streamlit (app framework)", "Streamlit Inc. Streamlit: a faster way to build and share data "
                     "apps.", url="https://streamlit.io"),
}

# tools used by each page (module id); the bottom of the page lists these papers
REFS.update({
    "macs": Ref("MACS (peak calling)", "Zhang Y et al. Model-based analysis of ChIP-Seq (MACS). Genome Biol 9, R137 "
            "(2008).", "10.1186/gb-2008-9-9-r137"),
    "nfcore_chip": Ref("nf-core pipelines", "Ewels PA et al. The nf-core framework for community-curated "
                       "bioinformatics pipelines. Nat Biotechnol 38, 276-278 (2020).", "10.1038/s41587-020-0439-x"),
    "diffbind": Ref("Differential binding (DiffBind approach)", "Ross-Innes CS et al. Differential oestrogen "
                    "receptor binding is associated with clinical outcome in breast cancer. Nature 481, 389-393 "
                    "(2012).", "10.1038/nature10730"),
    "chipseeker": Ref("Peak annotation (ChIPseeker approach)", "Yu G, Wang LG, He QY. ChIPseeker: an R/Bioconductor "
                      "package for ChIP peak annotation, comparison and visualization. Bioinformatics 31, 2382-2383 "
                      "(2015).", "10.1093/bioinformatics/btv145"),
    "deeptools": Ref("Profile plots and heatmaps (deepTools approach)", "Ramírez F et al. deepTools2: a next "
                     "generation web server for deep-sequencing data analysis. Nucleic Acids Res 44, W160-W165 "
                     "(2016).", "10.1093/nar/gkw257"),
    "encode_atac": Ref("ATAC-seq QC (FRiP, TSS enrichment)", "ENCODE Project Consortium. ATAC-seq data standards "
                       "and processing pipeline.", url="https://www.encodeproject.org/atac-seq/"),
    "igv": Ref("Genome browser (igv.js)", "Robinson JT, Thorvaldsdóttir H, Turner D, Mesirov JP. igv.js: an "
               "embeddable JavaScript implementation of the Integrative Genomics Viewer (IGV). Bioinformatics 39, "
               "btac830 (2023).", "10.1093/bioinformatics/btac830"),
    "jaspar": Ref("JASPAR motifs", "Rauluseviciute I et al. JASPAR 2024: 20th anniversary of the open-access "
                  "database of transcription factor binding profiles. Nucleic Acids Res 52, D174-D182 (2024).",
                  "10.1093/nar/gkad1059"),
    "homer": Ref("Known-motif enrichment (HOMER approach)", "Heinz S et al. Simple combinations of lineage-determining "
                 "transcription factors prime cis-regulatory elements required for macrophage and B cell "
                 "identities. Mol Cell 38, 576-589 (2010).", "10.1016/j.molcel.2010.05.004"),
    "chromvar": Ref("chromVAR (TF activity)", "Schep AN, Wu B, Buenrostro JD, Greenleaf WJ. chromVAR: inferring "
                    "transcription-factor-associated accessibility from single-cell epigenomic data. Nat Methods 14, "
                    "975-978 (2017).", "10.1038/nmeth.4401"),
    "great": Ref("GREAT (region GO)", "McLean CY et al. GREAT improves functional interpretation of cis-regulatory "
                 "regions. Nat Biotechnol 28, 495-501 (2010).", "10.1038/nbt.1630"),
    "combatseq": Ref("ComBat-seq (batch correction)", "Zhang Y, Parmigiani G, Johnson WE. ComBat-seq: batch effect "
                     "adjustment for RNA-seq count data. NAR Genom Bioinform 2, lqaa078 (2020).",
                     "10.1093/nargab/lqaa078"),
    "ruv": Ref("RUVg (unwanted variation)", "Risso D, Ngai J, Speed TP, Dudoit S. Normalization of RNA-seq data using "
               "factor analysis of control genes or samples. Nat Biotechnol 32, 896-902 (2014).", "10.1038/nbt.2931"),
    "cistarget": Ref("Motif enrichment in promoters (cisTarget approach)", "Aibar S et al. SCENIC: single-cell "
                     "regulatory network inference and clustering. Nat Methods 14, 1083-1086 (2017).",
                     "10.1038/nmeth.4463"),
    "encode": Ref("ENCODE (example data)", "ENCODE Project Consortium et al. Expanded encyclopaedias of DNA elements "
                  "in the human and mouse genomes. Nature 583, 699-710 (2020).", "10.1038/s41586-020-2493-4"),
    "pybigtools": Ref("bigWig reading (pybigtools)", "Huey JD, Abdennur N. Bigtools: a high-performance BigWig and "
                      "BigBed library in Rust. Bioinformatics 40, btae350 (2024).", "10.1093/bioinformatics/btae350"),
    "methylkit": Ref("methylKit (overdispersion, DMR testing)", "Akalin A et al. methylKit: a comprehensive R package "
                     "for the analysis of genome-wide DNA methylation profiles. Genome Biol 13, R87 (2012).",
                     "10.1186/gb-2012-13-10-r87"),
    "dss": Ref("DSS (DMLs and DMRs)", "Feng H, Conneely KN, Wu H. A Bayesian hierarchical model to detect "
               "differentially methylated loci from single nucleotide resolution sequencing data. Nucleic Acids Res "
               "42, e69 (2014).", "10.1093/nar/gku154"),
    "bismark": Ref("Bismark", "Krueger F, Andrews SR. Bismark: a flexible aligner and methylation caller for "
                   "Bisulfite-Seq applications. Bioinformatics 27, 1571-1572 (2011).", "10.1093/bioinformatics/btr167"),
    "emseq": Ref("EM-seq", "Vaisvila R et al. Enzymatic methyl sequencing detects DNA methylation at single-base "
                 "resolution from picograms of DNA. Genome Res 31, 1280-1289 (2021).", "10.1101/gr.266551.120"),
    "methyldackel": Ref("MethylDackel", "Ryan DP. MethylDackel: methylation extractor for BS-seq and EM-seq.",
                        url="https://github.com/dpryan79/MethylDackel"),
    "cgi": Ref("CpG islands", "Gardiner-Garden M, Frommer M. CpG islands in vertebrate genomes. J Mol Biol 196, "
               "261-282 (1987).", "10.1016/0022-2836(87)90689-9"),
    "methylseekr": Ref("UMRs / LMRs / PMDs (MethylSeekR approach)", "Burger L, Gaidatzis D, Schübeler D, Stadler MB. "
                       "Identification of active regulatory regions from DNA methylation data. Nucleic Acids Res 41, "
                       "e155 (2013).", "10.1093/nar/gkt599"),
    "mouseclock": Ref("Mouse epigenetic clock", "Thompson MJ et al. A multi-tissue full lifespan epigenetic clock for "
                      "mice. Aging 10, 2832-2854 (2018).", "10.18632/aging.101590"),
    "promclass": Ref("Promoter classes (HCP / ICP / LCP)", "Weber M et al. Distribution, silencing potential and "
                     "evolutionary impact of promoter DNA methylation in the human genome. Nat Genet 39, 457-466 "
                     "(2007).", "10.1038/ng1990"),
    "tetranscripts": Ref("TEtranscripts (TE expression)", "Jin Y, Tam OH, Paniagua E, Hammell M. TEtranscripts: a "
                         "package for including transposable elements in differential expression analysis of RNA-seq "
                         "datasets. Bioinformatics 31, 3593-3599 (2015).", "10.1093/bioinformatics/btv422"),
    "pdr": Ref("Discordant reads (PDR)", "Landan G et al. Epigenetic polymorphism and the stochastic formation of "
               "differentially methylated regions in normal and cancerous tissues. Nat Genet 44, 1207-1214 (2012).",
               "10.1038/ng.2442"),
    "meth_entropy": Ref("Methylation entropy", "Xie H et al. Genome-wide quantitative assessment of variation in DNA "
                        "methylation patterns. Nucleic Acids Res 39, 4099-4108 (2011).", "10.1093/nar/gkr017"),
    "methyl_selex": Ref("Methylation and TF binding", "Yin Y et al. Impact of cytosine methylation on DNA binding "
                        "specificities of human transcription factors. Science 356, eaaj2239 (2017).",
                        "10.1126/science.aaj2239"),
    "imprinting": Ref("Genomic imprinting", "Tucci V, Isles AR, Kelsey G, Ferguson-Smith AC, Erice Imprinting Group. "
                      "Genomic imprinting and physiological processes in mammals. Cell 176, 952-965 (2019).",
                      "10.1016/j.cell.2019.01.043"),
    "repeatmasker": Ref("RepeatMasker", "Smit AFA, Hubley R, Green P. RepeatMasker Open-4.0 (2013-2015).",
                        url="https://www.repeatmasker.org"),
})

PAGE_REFS: dict[str, list[str]] = {
    "sc_import": ["anndata"],
    "sc_umap": ["umap"],
    "sc_celltypes": ["anndata", "scanpy"],
    "sc_genes": ["anndata", "umap"],
    "sc_composition": ["propeller", "limma", "bh"],
    "sc_de": ["squair", "deseq2", "pydeseq2", "bh"],
    "sc_pathways": ["enrichr", "gseapy", "gsea", "msigdb", "hcop", "bh"],
    "sc_scores": ["tirosh", "scanpy", "msigdb", "reactome", "progeny", "progeny_mouse", "senmayo", "fridman", "hsiao", "hcop"],
    "sc_wgcna": ["hdwgcna", "wgcna", "pywgcna", "dynamictreecut", "preservation", "squair"],
    "sc_results": ["squair", "propeller", "tirosh"],
    "chrom_import": ["nfcore_chip", "macs"],
    "chrom_qc": ["encode_atac", "pybigtools"],
    "chrom_peaks": ["nfcore_chip"],
    "chrom_diff": ["deseq2", "pydeseq2", "diffbind"],
    "chrom_annot": ["chipseeker"],
    "chrom_signal": ["deeptools", "pybigtools"],
    "chrom_browser": ["igv", "pybigtools"],
    "chrom_motifs": ["jaspar", "homer", "chromvar"],
    "chrom_great": ["great"],
    "meth_import": ["bismark", "methyldackel", "emseq", "encode"],
    "meth_qc": ["emseq", "bismark"],
    "meth_diff": ["methylkit", "dss", "bh", "great"],
    "meth_joint": ["emseq", "methylkit"],
    "meth_regions": ["cgi", "deeptools", "promclass"],
    "meth_expression": ["methylkit", "methyl_selex", "jaspar"],
    "meth_tools": ["methylseekr", "meth_entropy", "mouseclock", "imprinting", "promclass"],
    "meth_locus": ["bismark", "pdr"],
    "transposons": ["repeatmasker", "tetranscripts", "deseq2", "pydeseq2", "methylkit"],
    "import": ["nfcore", "deseq2"],
    "overview": ["pydeseq2", "deseq2", "limma"],
    "gene_lists": ["hcop"],
    "rnaseq_qc": ["deseq2", "pydeseq2", "scipy", "combatseq", "ruv"],
    "rnaseq_de": ["pydeseq2", "deseq2", "apeglm", "limma", "voom", "bh"],
    "compare_de": ["rrho", "upset", "scipy"],
    "coexpression": ["wgcna", "pywgcna", "dynamictreecut", "deseq2"],
    "enrich_ora": ["enrichr", "gseapy", "msigdb", "hcop", "bh"],
    "enrich_gsea": ["gsea", "gseapy", "enrichr", "msigdb"],
    "tf_activity": ["decoupler", "collectri", "progeny", "cistarget", "jaspar", "scipy"],
    "signature_scores": ["gsva", "ssgsea", "enrichr", "scipy"],
    "figure_studio": ["matplotlib", "plotly", "seaborn", "cividis", "upset"],
    "report": ["deseq2", "pydeseq2", "limma", "gseapy"],
}


def markdown(keys: list[str]) -> str:
    """Numbered list of the papers (with DOI links) for ``keys`` (unknown keys are skipped)."""
    out = []
    for i, k in enumerate([k for k in dict.fromkeys(keys) if k in REFS], 1):
        r = REFS[k]
        link = f" [doi:{r.doi}]({r.link})" if r.doi else (f" [{r.link}]({r.link})" if r.link else "")
        out.append(f"{i}. **{r.tool}**: {r.text}{link}")
    return "\n".join(out)
