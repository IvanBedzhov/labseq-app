Mouse example: embryonic liver vs forebrain, ENCODE (mm10), chromosome 11 only.

- RNA-seq gene quantifications (RSEM expected counts): ENCSR826HIQ (liver), ENCSR752RGN (forebrain)
- ATAC-seq fold-change bigWigs and replicated peaks: ENCSR609OHJ (liver), ENCSR836PUC (forebrain)
- H3K27ac ChIP-seq fold-change bigWigs and replicated peaks: ENCSR616TJM (liver), ENCSR428OEK (forebrain)

Tissue identity was checked on the data (liver: Alb, Afp; forebrain: Foxg1, Neurod6). bigWigs averaged to 100 bp, fold change below 1.5 left out. Each replicate carries its experiment's replicated peaks. Peak counts are
computed from the signal. Gene symbols: GENCODE vM21. ENCODE data are free to use (cite the ENCODE Consortium).
Built by packaging/examples/make_mouse_examples.py.
