"""Built-in analysis modules. Each submodule exposes ``MODULE`` (a ``labseq.core.registry.Module``).

Listed explicitly so they are found inside frozen (PyInstaller) builds too.
"""

BUILTIN = [
    "data_import",
    "rnaseq_qc",
    "rnaseq_de",
    "enrich_ora",
    "enrich_gsea",
    "report_export",
]
