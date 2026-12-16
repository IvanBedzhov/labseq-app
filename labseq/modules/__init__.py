"""Built-in analysis modules. Each submodule exposes ``MODULE`` (a ``labseq.core.registry.Module``).

Listed explicitly so they are found inside frozen (PyInstaller) builds too.
"""

BUILTIN = [
    "overview",
    "data_import",
    "rnaseq_qc",
    "rnaseq_de",
    "compare_de",
    "gene_lists",
    "enrich_ora",
    "enrich_gsea",
    "activity",
    "signature_scores",
    "coexpression",
    "chrom_import",
    "chrom_qc",
    "chrom_peaks",
    "chrom_diff",
    "chrom_annot",
    "chrom_signal",
    "chrom_browser",
    "chrom_motifs",
    "chrom_great",
    "integrate",
    "figure_studio",
    "report_export",
    "history",
]
