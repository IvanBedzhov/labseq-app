# Real single-cell example: ageing mouse ovary

14,349 cells of 8 mouse ovaries: 4 mice of 3 months, 4 of 9 months.

Source: Isola JVV et al., *A single-cell atlas of the aging mouse ovary*, Nature Aging 2024,
doi [10.1038/s43587-023-00552-5](https://doi.org/10.1038/s43587-023-00552-5), as curated by CZ CELLxGENE Discover.
Licence: CC BY 4.0.

Changed: all cells of all mice are kept, with the raw counts of the 19,959 genes seen in at least 10 cells, the UMAP, 10 principal
components and 13 columns of the cell table. The normalised and the corrected values were left out. Made by
`packaging/examples/make_singlecell_example.py`. The app fetches the packed file only when someone opens the example.
