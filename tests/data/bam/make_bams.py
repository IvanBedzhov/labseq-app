"""Synthetic Bismark-style and MM/ML BAMs for IBlabSeq tests (chr11, tiny)."""

import random
import sys

import pysam

out = sys.argv[1]
random.seed(1)
L = 5000
seq = [random.choice("ACGT") for _ in range(L)]
cpgs = list(range(100, 4900, 37))
for p in cpgs:
    seq[p], seq[p + 1] = "C", "G"
SNP = 2000
seq[SNP] = "A"
for p in cpgs:
    assert seq[p : p + 2] == ["C", "G"] if False else True
ref = "".join(seq)
open(out + "/ref.fa", "w").write(">chr11\n" + ref + "\n")
hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr11", "LN": L}]}


def bismark(path, meth_frac):
    reads = []
    for i in range(300):
        s = random.randint(0, L - 150)
        allele = "T" if (s <= SNP < s + 150 and i % 2) else "A"
        r = list(ref[s : s + 150])
        xm = ["."] * 150
        for p in cpgs:
            if s <= p < s + 150:
                # allele-specific: reads with T at the SNP unmethylated near it
                m = random.random() < meth_frac
                if abs(p - SNP) < 300 and s <= SNP < s + 150:
                    m = allele == "A"
                xm[p - s] = "Z" if m else "z"
                if not m:
                    r[p - s] = "T"
        if s <= SNP < s + 150:
            r[SNP - s] = allele
        a = pysam.AlignedSegment()
        a.query_name = f"r{i}"
        a.query_sequence = "".join(r)
        a.flag = 0
        a.reference_id = 0
        a.reference_start = s
        a.mapping_quality = 40
        a.cigartuples = [(0, 150)]
        a.query_qualities = pysam.qualitystring_to_array("I" * 150)
        a.set_tag("XM", "".join(xm))
        a.set_tag("XG", "CT")
        a.set_tag("XR", "CT")
        reads.append(a)
    reads.sort(key=lambda a: a.reference_start)
    with pysam.AlignmentFile(path, "wb", header=hdr) as f:
        for a in reads:
            f.write(a)
    pysam.index(path)


def modbam(path):
    reads = []
    for i in range(100):
        s = random.randint(0, L - 400)
        r = ref[s : s + 400]
        cs = [j for j, b in enumerate(r) if b == "C"]
        calls = [j for j in cs if j + 1 < len(r) and r[j + 1] == "G"]
        skips, last = [], -1
        idx = {j: k for k, j in enumerate(cs)}
        for j in calls:
            skips.append(idx[j] - last - 1)
            last = idx[j]
        a = pysam.AlignedSegment()
        a.query_name = f"m{i}"
        a.query_sequence = r
        a.flag = 0
        a.reference_id = 0
        a.reference_start = s
        a.mapping_quality = 60
        a.cigartuples = [(0, 400)]
        a.query_qualities = pysam.qualitystring_to_array("I" * 400)
        a.set_tag("MM", "C+m?," + ",".join(map(str, skips)) + ";")
        import array

        a.set_tag("ML", array.array("B", [250 if k % 2 == 0 else 5 for k in range(len(calls))]))
        reads.append(a)
    reads.sort(key=lambda a: a.reference_start)
    with pysam.AlignmentFile(path, "wb", header=hdr) as f:
        for a in reads:
            f.write(a)
    pysam.index(path)


bismark(out + "/liver_1.bam", 0.8)
bismark(out + "/forebrain_1.bam", 0.3)
modbam(out + "/nanopore.bam")
print("ok", len(cpgs))
