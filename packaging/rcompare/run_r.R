# DESeq2 and limma-voom in R on the files written by compare.py prepare (same design: ~ treatment + genotype).
args <- commandArgs(trailingOnly = TRUE)
out <- args[1]
suppressPackageStartupMessages({ library(DESeq2); library(limma); library(edgeR) })
counts <- as.matrix(read.csv(file.path(out, "counts.csv"), row.names = 1, check.names = FALSE))
samples <- read.csv(file.path(out, "samples.csv"), row.names = 1, stringsAsFactors = TRUE)
samples <- samples[colnames(counts), , drop = FALSE]
samples$genotype <- relevel(factor(samples$genotype), ref = "WT")
samples$treatment <- factor(samples$treatment)

dds <- DESeqDataSetFromMatrix(round(counts), samples, ~ treatment + genotype)
dds <- DESeq(dds, quiet = TRUE)
res <- results(dds, contrast = c("genotype", "KO", "WT"), alpha = 0.05)
write.csv(data.frame(log2FoldChange = res$log2FoldChange, pvalue = res$pvalue, padj = res$padj,
                     row.names = rownames(res)), file.path(out, "r_deseq2.csv"))

design <- model.matrix(~ treatment + genotype, samples)
y <- DGEList(counts)
y <- calcNormFactors(y)
v <- voom(y, design)
fit <- eBayes(lmFit(v, design))
tt <- topTable(fit, coef = "genotypeKO", number = Inf, sort.by = "none")
write.csv(data.frame(log2FoldChange = tt$logFC, pvalue = tt$P.Value, padj = tt$adj.P.Val, row.names = rownames(tt)),
          file.path(out, "r_limma.csv"))
cat("R done\n")
