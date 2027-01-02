Seurat objects for the reader tests (labseq/core/sc_readers.py), and per-cell sums that R (Seurat 5.4) wrote for them.

- pbmc_small_*.rds: SeuratObject's `pbmc_small` example (MIT), saved with Seurat 5.4 as a v3/v4 Assay, a v5 Assay5 split by
  `groups`, and with SCTransform + an ADT assay. Made by mk.R / mk2.R in the reader check.
- htodemux.rds: nf-core/test-datasets (MIT), modules branch,
  data/genomics/homo_sapiens/10xgenomics/cellranger/hashing_demultiplexing/htodemux.rds (only the second parser reads it).
- *.R_cells.csv: cell, counts per cell (csum), normalised sum (dsum), genes per cell (nnz), from R.
- renamed_idents.rds, names_in_odd_column.rds, numbers_only.rds: `pbmc_small` with made-up cell type names, saved with SeuratObject in R 4.4.
  Names only in the active identities (RenameIdents, with the identities in another cell order than the table); names in a column called
  `my_groups`; cluster numbers only. renamed_idents.R_idents.csv: cell, name, cluster number, from R.
