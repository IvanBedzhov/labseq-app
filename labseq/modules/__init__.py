"""Built-in analysis modules. Each submodule exposes ``MODULE`` (a ``labseq.core.registry.Module``).

Listed explicitly so they are found inside frozen (PyInstaller) builds too.
"""

BUILTIN = [
    "data_import",
    "rnaseq_qc",
    "rnaseq_de",
    "compare_de",
    "gene_lists",
    "enrich_ora",
    "enrich_gsea",
    "figure_style",
    "figure_builder",
    "report_export",
]
