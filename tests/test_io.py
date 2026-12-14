import gzip

import numpy as np
import pandas as pd
import pytest

from labseq.core import io as lio


def test_featurecounts_raw(tmp_path):
    f = tmp_path / "counts.txt"
    f.write_text(
        "# Program:featureCounts v2.0.6; Command:...\n"
        "Geneid\tChr\tStart\tEnd\tStrand\tLength\t/data/bam/WT_1.sorted.bam\t/data/bam/KO_1.sorted.bam\n"
        "ENSG1\tchr1\t1\t100\t+\t100\t10\t20\n"
        "ENSG2\tchr1\t200\t300\t+\t100\t0\t5\n"
    )
    cd = lio.read_counts(f)
    assert cd.samples == ["WT_1", "KO_1"]
    assert cd.counts.loc["ENSG1", "KO_1"] == 20
    assert not cd.has_symbols


def test_nfcore_merged_with_symbols(tmp_path):
    d = tmp_path / "results" / "star_salmon"
    d.mkdir(parents=True)
    (d / "salmon.merged.gene_counts.tsv").write_text(
        "gene_id\tgene_name\tA\tB\nENSMUSG1\tTrp53\t10.4\t3.6\nENSMUSG2\tGapdh\t1000\t900\n")
    cd = lio.read_path(tmp_path / "results")
    assert cd.has_symbols
    assert cd.gene_names["ENSMUSG1"] == "Trp53"
    assert cd.counts.loc["ENSMUSG1"].tolist() == [10, 4]  # Salmon estimates are rounded


def test_salmon_quant_folders(tmp_path):
    for s, v in (("s1", 10.2), ("s2", 30.0)):
        (tmp_path / s).mkdir()
        (tmp_path / s / "quant.genes.sf").write_text(
            f"Name\tLength\tEffectiveLength\tTPM\tNumReads\ng1\t100\t80\t5\t{v}\ng2\t100\t80\t5\t3\n")
    cd = lio.read_path(tmp_path)
    assert cd.samples == ["s1", "s2"]
    assert cd.counts.loc["g1", "s2"] == 30


def test_generic_csv_and_gzip(tmp_path):
    f = tmp_path / "m.csv.gz"
    f.write_bytes(gzip.compress(b",a,b,c\nTP53,1,2,3\nMYC,4,5,6\n"))
    cd = lio.read_counts(f)
    assert cd.samples == ["a", "b", "c"]
    assert cd.counts.loc["MYC", "c"] == 6


def test_excel(tmp_path):
    f = tmp_path / "m.xlsx"
    pd.DataFrame({"gene": ["x", "y"], "s1": [1, 2], "s2": [3, 4]}).to_excel(f, index=False)
    assert lio.read_counts(f).counts.loc["y", "s2"] == 4


def test_rejects_tpm(tmp_path):
    f = tmp_path / "tpm.tsv"
    rows = "\n".join(f"g{i}\t{np.random.rand():.3f}\t{np.random.rand():.3f}" for i in range(50))
    f.write_text("gene\ta\tb\n" + rows)
    with pytest.raises(lio.InputError, match="normalised"):
        lio.read_counts(f)


def test_sample_sheet_matching():
    cd = lio.CountData(pd.DataFrame({"S1": [1], "S2": [2], "S3": [3]}, index=["g"]))
    sheet = pd.DataFrame({"name": ["S1", "S2", "S4"], "condition": ["a", "b", "b"]})
    samples = lio.index_samples(sheet.astype(str), cd.samples)
    counts, samples, warnings = lio.match_samples(cd, samples)
    assert counts.samples == ["S1", "S2"]
    assert len(warnings) == 2


def test_gene_map_from_gtf(tmp_path):
    gtf = tmp_path / "a.gtf"
    gtf.write_text('1\thavana\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG1.5"; gene_name "TP53";\n'
                   '1\thavana\texon\t1\t10\t.\t+\t.\tgene_id "ENSG1.5"; gene_name "TP53";\n')
    m = lio.read_gene_map(gtf)
    cd = lio.CountData(pd.DataFrame({"a": [1, 2]}, index=["ENSG1.5", "ENSG2"]))
    new, n = lio.apply_gene_map(cd, m)
    assert n == 1 and new.gene_names["ENSG1.5"] == "TP53" and new.gene_names["ENSG2"] == "ENSG2"


def test_example_dataset():
    cd, samples = lio.example_dataset()
    assert cd.counts.shape == (52636, 24)
    assert cd.has_symbols
    assert set(samples.columns) == {"genotype", "treatment", "time", "batch"}
    assert list(samples.index) == cd.samples or set(samples.index) == set(cd.samples)
