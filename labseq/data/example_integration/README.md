Integration example: K562 vs HepG2 cells, ENCODE (GRCh38), chromosome 19 only.

- RNA-seq gene quantifications (RSEM expected counts): ENCSR000AEM (K562), ENCSR000CPE (HepG2)
- ATAC-seq fold-change bigWigs and replicated peaks: ENCSR483RKN (K562), ENCSR042AWH (HepG2)
- H3K27ac ChIP-seq fold-change bigWigs and replicated peaks: ENCSR000AKP (K562), ENCSR000AMO (HepG2)

bigWigs averaged to 100 bp, fold change below 1.5 left out. Each replicate carries its experiment's replicated peaks. Peak counts are
computed from the signal. Gene symbols: HGNC. ENCODE data are free to use (cite the ENCODE Consortium).
Built by packaging/examples/make_integration_example.py.
