"""Accuracy: simulated data with a known answer, data in which nothing changes, and every method setting changing the
result the way its name says."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from labseq.analysis import enrichment as EN
from labseq.analysis.deseq import DESettings, run_de


def rna(n=3000, k=4, changed=300, lfc=1.5, disp=0.06, seed=0, batch=0.0):
    """Counts with ``changed`` genes: the first half up and the second half down by ``lfc``; unequal depth."""
    r = np.random.default_rng(seed)
    truth = np.zeros(n)
    truth[:changed // 2], truth[changed // 2:changed] = lfc, -lfc
    mu = r.lognormal(5, 1.5, n)[:, None] * r.uniform(0.6, 1.6, 2 * k)
    g = np.arange(2 * k) >= k
    b = np.arange(2 * k) % 2 == 1
    mu = mu * 2 ** (truth[:, None] * g) * 2 ** (r.normal(0, batch, n)[:, None] * b if batch else 0)
    cols = [f"s{i}" for i in range(2 * k)]
    c = pd.DataFrame(r.negative_binomial(1 / disp, 1 / (1 + mu * disp)), columns=cols, index=[f"G{i}" for i in range(n)])
    s = pd.DataFrame({"group": np.where(g, "b", "a"), "batch": np.where(b, "y", "x")}, index=cols)
    return c, s, pd.Series(truth, index=c.index)


@pytest.mark.parametrize("engine", ["deseq2", "limma"])
def test_genes_with_a_known_change(engine):
    c, s, truth = rna()
    t = run_de(c, s, DESettings("group", "a", "b", engine=engine, lfc_threshold=0)).table
    tr = truth.reindex(t.index)
    sig = t["padj"] < 0.05
    assert (sig & (tr != 0)).sum() / (tr != 0).sum() > 0.85  # found
    assert (sig & (tr == 0)).sum() / sig.sum() < 0.08  # wrong ones: about the 5 % asked for
    hi = t["baseMean"] > 100 if engine == "deseq2" else c.mean(axis=1).reindex(t.index) > 100
    up, dn = (t.loc[hi & (tr == x), "log2FoldChange"].median() for x in (1.5, -1.5))
    assert up == pytest.approx(1.5, abs=0.12) and dn == pytest.approx(-1.5, abs=0.12)


@pytest.mark.parametrize("engine", ["deseq2", "limma"])
def test_nothing_changes(engine):
    c, s, _ = rna(changed=0, seed=3)
    t = run_de(c, s, DESettings("group", "a", "b", engine=engine)).table
    assert (t["pvalue"] < 0.05).mean() < 0.075 and (t["padj"] < 0.05).sum() <= 5


def test_batch_as_covariate_recovers_genes():
    c, s, truth = rna(batch=1.0, seed=5)
    plain, cov = (run_de(c, s, DESettings("group", "a", "b", covariates=x, lfc_threshold=0)).table["padj"] < 0.05
                  for x in ([], ["batch"]))
    ch = truth != 0
    assert (cov & ch.reindex(cov.index)).sum() > 1.3 * (plain & ch.reindex(plain.index)).sum()
    assert (cov & ~ch.reindex(cov.index)).sum() / cov.sum() < 0.1


def test_every_de_setting_changes_the_result():
    c, s, _ = rna(n=1200, k=3, changed=200, lfc=1.2, seed=7)

    def run(**kw):
        return run_de(c, s, DESettings("group", "a", "b", **kw))

    base = run()
    assert len(run(min_count=200).table) < len(base.table)
    assert len(run(min_count=60, min_samples=6).table) < len(run(min_count=60, min_samples=1).table)
    # smaller changes are pulled in more by shrinkage, and never change sign
    for m in ("apeglm", "normal"):
        r = run(shrink_method=m).table
        assert r["log2FoldChange_shrunk"].abs().mean() < r["log2FoldChange"].abs().mean()
        assert (r["log2FoldChange_shrunk"] * r["log2FoldChange"] >= -1e-6).mean() > 0.99
    assert not np.allclose(run(shrink_method="normal").table["log2FoldChange_shrunk"],
                           run(shrink_method="apeglm").table["log2FoldChange_shrunk"], atol=1e-3)
    n = [len(run(lfc_threshold=x).significant()) for x in (0, 0.8, 2)]
    assert n[0] > n[1] > n[2]
    m = [len(run(alpha=a).significant()) for a in (0.2, 0.05, 0.001)]
    assert m[0] > m[1] > m[2]
    assert len(run(lfc_test=True).significant()) < len(base.significant())  # the strict test asks for proof
    low = pd.concat([c, pd.DataFrame(np.random.default_rng(1).poisson(2, (2000, 6)), columns=c.columns,
                                     index=[f"low{i}" for i in range(2000)])])
    a, b = (run_de(low, s, DESettings("group", "a", "b", min_count=1, independent_filter=x)) for x in (True, False))
    assert len(a.significant()) > len(b.significant())  # genes too low to test no longer cost the others
    assert not run(engine="limma").table["pvalue"].equals(base.table["pvalue"])
    # reference and test swapped: the same genes, opposite sign
    back = run_de(c, s, DESettings("group", "b", "a")).table
    assert np.allclose(back["log2FoldChange"], -base.table["log2FoldChange"], atol=1e-3)


def _sets(genes, n=200, size=40, seed=0):
    r = np.random.default_rng(seed)
    return {f"T{i}": list(r.choice(genes, size, replace=False)) for i in range(n)}


def test_ora_is_the_hypergeometric_test():
    genes = [f"G{i}" for i in range(2000)]
    sets = {**_sets(genes), "PLANTED": genes[:30] + genes[1000:1020]}
    res = EN.ora(genes[:150], sets, genes)
    t = res.table.set_index("term")
    assert t.index[0] == "PLANTED" and t["overlap"].iloc[0] == "30/50"
    for term in ("PLANTED", t.index[5], t.index[-1]):
        k, n = map(int, t.loc[term, "overlap"].split("/"))
        assert t.loc[term, "pvalue"] == pytest.approx(stats.hypergeom.sf(k - 1, 2000, n, 150), rel=1e-6)
    r = np.random.default_rng(1)
    null = EN.ora(list(r.choice(genes, 150, replace=False)), _sets(genes, 400), genes).table
    assert (null["padj"] < 0.05).sum() <= 2
    # the background matters: against the genes that could be found, the same set is less surprising
    small = EN.ora(genes[:150], sets, genes[:400] + genes[1000:1020]).table.set_index("term")
    assert small.loc["PLANTED", "pvalue"] > t.loc["PLANTED", "pvalue"]
    assert "PLANTED" not in set(EN.ora(genes[:150], sets, genes, max_size=45).table["term"])
    assert set(EN.ora(genes[:150], sets, genes, min_size=45).table["term"]) == {"PLANTED"}


def test_gsea_finds_direction_and_stays_quiet_without_a_signal():
    genes = [f"G{i}" for i in range(3000)]
    r = np.random.default_rng(2)
    rank = pd.Series(np.sort(r.normal(size=3000))[::-1], index=genes)
    sets = {**_sets(genes, 150, seed=4), "UP": list(r.choice(genes[:400], 40, replace=False)),
            "DOWN": list(r.choice(genes[-400:], 40, replace=False))}
    t = EN.gsea_prerank(rank, sets, permutations=500).table.set_index("term")
    assert t.loc["UP", "NES"] > 1.8 and t.loc["DOWN", "NES"] < -1.8 and (t.loc[["UP", "DOWN"], "fdr"] < 0.01).all()
    assert (t.drop(["UP", "DOWN"])["fdr"] < 0.05).sum() <= 2
    flip = EN.gsea_prerank(-rank, sets, permutations=500).table.set_index("term")
    assert flip.loc["UP", "NES"] == pytest.approx(-t.loc["UP", "NES"], abs=0.25)
    assert EN.gsea_prerank(rank, sets, permutations=100, min_size=41).table.empty
    a, b = (EN.gsea_prerank(rank, sets, permutations=200, seed=7).table for _ in range(2))
    pd.testing.assert_frame_equal(a, b)  # the same seed, the same answer


def test_tf_activity_is_the_slope_of_a_regression():
    from labseq.analysis import activity as A

    r = np.random.default_rng(0)
    genes = pd.Index([f"G{i}" for i in range(1000)])
    net = pd.DataFrame([(f"TF{i}", g, w) for i in range(80) for g, w in
                        zip(r.choice(genes, 30, replace=False), r.choice([1.0, -1.0], 30), strict=True)],
                       columns=["source", "gene_id", "weight"])
    x = pd.DataFrame({"c": r.normal(size=1000)}, index=genes)
    act, p = A.ulm(x, net)
    w = net[net.source == "TF3"].set_index("gene_id")["weight"].reindex(genes).fillna(0)
    fit = stats.linregress(w, x["c"])
    assert act.loc["TF3", "c"] == pytest.approx(fit.slope / fit.stderr, rel=1e-6)
    assert p.loc["TF3", "c"] == pytest.approx(fit.pvalue, rel=1e-6)
    assert (p["c"] < 0.05).mean() < 0.15
    w0 = net[net.source == "TF0"].set_index("gene_id")["weight"]
    x.loc[w0.index, "c"] += w0  # TF0 active: activated targets up, repressed ones down
    assert A.ulm(x, net)[0]["c"].idxmax() == "TF0"


def test_modules_with_a_known_structure():
    from sklearn.metrics import adjusted_rand_score

    from labseq.analysis import coexpression as CO

    r = np.random.default_rng(0)
    f = r.normal(size=(4, 24))
    truth = np.repeat([1, 2, 3, 4, 0], 80)
    v = np.vstack([(f[k - 1] if k else 0) + r.normal(0, 0.45 if k else 1, 24) for k in truth])
    v = pd.DataFrame(v, index=[f"G{i}" for i in range(400)], columns=[f"s{i}" for i in range(24)])
    names = pd.Series(v.index, index=v.index)
    res = CO.find_modules(v, names, n_genes=400)
    res.genes = res.genes.set_index("gene_id")
    got = res.genes["module"].reindex(v.index).fillna(0).astype(int).to_numpy()
    assert adjusted_rand_score(truth[truth > 0], got[truth > 0]) > 0.9
    assert res.power == 16 and (res.fit.loc[res.fit["slope"] > 0, "r2"] < 0).all()  # 0.9.0 picked 1: a rising line
    kme = res.genes["kME"].reindex(v.index)
    assert kme[truth > 0].median() > 0.85 and kme[truth == 0].median() < 0.6  # genes without a pattern: weak members
    n = lambda **k: CO.find_modules(v, names, n_genes=400, **k).genes.set_index("gene_id")["module"].sort_index()  # noqa: E731
    assert (n(min_size=100) > 0).sum() < (got > 0).sum()  # no module of 80 genes is allowed
    assert not n(power=3).equals(n(power=16))


def test_gene_set_scores_follow_the_genes():
    from labseq.analysis import scoring as SC

    r = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(800)]
    x = pd.DataFrame(r.normal(6, 1, (800, 8)), index=genes, columns=[f"s{i}" for i in range(8)])
    x.iloc[:40, 4:] += 1.5
    sets = {"ON": genes[:40], "OTHER": genes[400:440]}
    grp = pd.Series(["a"] * 4 + ["b"] * 4, index=x.columns)
    for m in ("gsva", "ssgsea", "zscore"):
        sc = SC.score_sets(x, pd.Series(genes, index=genes), sets, method=m)
        assert sc.loc["ON", grp == "b"].min() > sc.loc["ON", grp == "a"].max(), m
        d = [abs(sc.loc[k, grp == "b"].mean() - sc.loc[k, grp == "a"].mean()) for k in sets]
        assert d[0] > 3 * d[1], m


def test_motif_enrichment_known_and_nothing():
    from labseq.analysis import motifs as MO

    r = np.random.default_rng(0)
    seqs = ["".join(r.choice(list("ACGT"), 200)) for _ in range(900)]
    mots = MO.motifs_for("vertebrates")[:60]
    target = max(mots, key=lambda m: m.counts.shape[1])
    fg, bg = seqs[:300], seqs[300:]
    back = MO.best_hits(bg, mots)
    assert (MO.enrichment(MO.best_hits(fg, mots), back, mots)["padj"] < 0.05).sum() == 0
    word = target.consensus()
    hit = [s[:90] + word + s[90 + len(word):] if i < 100 else s for i, s in enumerate(fg)]
    t = MO.enrichment(MO.best_hits(hit, mots), back, mots)
    assert target.name in set(t["motif"].head(3)) and t["pct_target"].iloc[0] >= 33
    loose, strict = (MO.best_hits(hit, mots, min_rel=x).sum() for x in (0.8, 0.95))
    assert loose > strict > 0


def test_peak_settings():
    from labseq.analysis import integrate as IG
    from labseq.analysis import peaks as PK
    from labseq.core.chromatin import Genes

    def pk(*xs):
        return pd.DataFrame({"chrom": "chr1", "start": xs, "end": [x + 200 for x in xs]})

    peaks = {"a1": pk(1000, 5000, 9000), "a2": pk(1050, 5100), "b1": pk(1000, 20000), "b2": pk(20050, 40000)}
    smp = pd.DataFrame({"group": ["a", "a", "b", "b"]}, index=list(peaks))
    n = [len(PK.consensus_peaks(peaks, smp, min_samples=k)) for k in (1, 2, 3, 4)]
    assert n == [5, 3, 1, 0]
    assert len(PK.consensus_peaks(peaks, smp, min_in_group=2)) == 3  # 1000 and 5000 (a), 20000 (b)
    tab = pd.DataFrame({"chrom": "chr1", "start": [1100, 30000], "end": [4000, 45000], "strand": ["+", "-"],
                          "gene_name": ["A", "B"], "tss": [1100, 45000],
                        "biotype": "protein_coding"}, index=["ga", "gb"])
    genes = Genes(tab, pd.DataFrame(columns=["chrom", "start", "end", "gene_id", "transcript_id", "strand"]))
    reg = PK.consensus_peaks(peaks, smp)
    near, far = (PK.annotate(reg, genes, promoter=p, promoter_far=p) for p in (1000, 6000))
    assert near.iloc[0]["nearest_gene"] == "A"
    assert (far["feature"].astype(str).str.contains("romoter")).sum() >= \
        (near["feature"].astype(str).str.contains("romoter")).sum()
    k = [len(IG.peak_gene_links(reg, tab, mode="window", window=w)) for w in (2000, 20000)]
    assert k[0] < k[1]


def test_every_methylation_setting_changes_the_result():
    from labseq.analysis import methylation as MA
    from labseq.core import methylation as ME

    r = np.random.default_rng(3)
    pos = np.concatenate([8000 * b + np.arange(10) * 45 for b in range(300)])
    block = np.repeat(np.arange(300), 10)
    base = np.repeat(r.uniform(0.35, 0.9, 300), 10)
    eff = np.select([block < 40, block < 80], [0.30, 0.15], 0)
    N = r.poisson(14, (len(pos), 6))
    M = np.column_stack([r.binomial(N[:, j], base - (eff if j >= 3 else 0)) for j in range(6)])
    smp = pd.DataFrame({"group": ["WT"] * 3 + ["KO"] * 3, "mark": "total"}, index=list("abcdef"))
    md = ME.MethData(assay="meth", samples=smp, meth=M.astype(np.int32), cov=N.astype(np.int32),
                     cpg=pd.DataFrame({"chrom": pd.Categorical(["chr1"] * len(pos)), "pos": pos}))

    def dmr(**k):
        return MA.dmc_dmr(md, "total", "group", "WT", "KO", **k)[1]

    base_r = dmr()
    t = base_r.table
    hit = t["start"] // 8000 < 40
    assert hit.sum() >= 36 and t.loc[hit, "delta"].median() == pytest.approx(-30, abs=3)
    assert (t["start"] // 8000 >= 80).sum() <= 2
    assert len(dmr(delta=25).table) < len(t) < len(dmr(delta=5).table)
    assert len(dmr(alpha=1e-6).table) < len(t)
    assert len(dmr(gap=30).table) != len(t)  # CpGs 45 bp apart no longer belong together
    assert len(dmr(min_cpg=11).table) == 0
    assert len(dmr(min_cov=16).table) < len(t)  # fewer CpGs have that many reads of their own

    def region(**k):
        return MA.region_test(md, ME.tiles(md, 1000, 3), "total", "group", "WT", "KO", **k)

    a = region()
    assert a.summary()["down"] >= 38 and a.summary()["up"] <= 1
    assert region(delta=25).summary()["down"] < region(delta=5).summary()["down"]
    assert region(min_cpg=11).summary()["tested"] == 0 if len(region().table) else True
    assert not region(min_cov=160).table["delta"].reset_index(drop=True).equals(a.table["delta"].reset_index(drop=True))
    back = MA.region_test(md, ME.tiles(md, 1000, 3), "total", "group", "KO", "WT").table
    assert np.allclose(back["delta"].sort_index(), -a.table["delta"].sort_index())


def test_shared_changes_and_agreement():
    from labseq.analysis import compare as CP

    r = np.random.default_rng(0)
    ix = [f"G{i}" for i in range(2000)]
    x = pd.Series(r.normal(size=2000), index=ix)

    def tab(v):
        return pd.DataFrame({"gene_name": ix, "log2FoldChange": v, "padj": np.where(v.abs() > 1.5, 0.001, 0.5),
                             "stat": v, "pvalue": 0.1}, index=ix)

    same = CP.fc_correlation(CP.fc_table(tab(x), tab(x + r.normal(0, 0.2, 2000))))
    none = CP.fc_correlation(CP.fc_table(tab(x), tab(pd.Series(r.permutation(x), index=ix))))
    assert same[0] > 0.95 and abs(none[0]) < 0.1


BT2 = """{t} reads; of these:
  {t} (100.00%) were paired; of these:
    0 (0.00%) aligned concordantly 0 times
    {a} (90.00%) aligned concordantly exactly 1 time
    {b} (10.00%) aligned concordantly >1 times
"""


def test_cutandrun_folder(tmp_path):
    """The file names of nf-core/cutandrun: replicates GROUP_R1, GROUP_R2, SEACR and MACS2 peaks, spike-in logs, IgG."""
    from labseq.core import chromatin as C

    def write(path, text):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)

    pk = "03_peak_calling/04_called_peaks"
    names = ["ko_R1", "ko_R2", "wt_R1", "wt_R2"]
    for i, n in enumerate(names):
        write(f"{pk}/seacr/{n}.seacr.peaks.stringent.bed", "chr1\t100\t500\t90\t9\tchr1:200-210\n")
        write(f"{pk}/seacr/{n}.seacr.peaks.relaxed.bed", "chr1\t100\t500\t90\t9\tchr1:200-210\nchr1\t900\t990\t9\t1\tx\n")
        write(f"{pk}/macs2/{n}.macs2_peaks.narrowPeak", "chr1\t100\t500\tp\t9\t.\t5\t9\t9\t50\n" "chr1\t3000\t3300\tq\t9\t.\t5\t9\t9\t50\n")
        write(f"02_alignment/bowtie2/target/log/{n}.bowtie2.log", BT2.format(t=1000, a=900, b=100))
        write(f"02_alignment/bowtie2/spikein/log/{n}.spikein.bowtie2.log", BT2.format(t=1000, a=90 * (1 + i // 2), b=10))
        write(f"03_peak_calling/03_bed_to_bigwig/{n}.bigWig", "")
    write("03_peak_calling/03_bed_to_bigwig/igg_R1.bigWig", "")
    write("samplesheet.csv", "group,replicate,fastq_1,control\nko,1,a,igg\nko,2,a,igg\nwt,1,a,igg\nwt,2,a,igg\nigg,1,a,\n")
    scan = C.scan_folder(tmp_path)
    assert scan.assay == "cutrun" and sorted(scan.peaks) == names and scan.peak_kind == "stringent"
    cd = C.load_scan(scan, "cutrun")
    assert list(cd.samples["group"]) == ["ko", "ko", "wt", "wt"]
    assert cd.spikein.reindex(names).tolist() == [100, 100, 190, 190] and cd.library.reindex(names).tolist() == [1000] * 4
    assert any("igg_R1" in x for x in cd.log)
    C.prepare(cd)
    assert not cd.bigwigs and any(x.startswith("Could not read these bigWig") for x in cd.log)  # empty files here
    sizes = {k: (C.use_peak_variant(cd, k), len(cd.consensus))[1] for k in ("relaxed", "MACS", "stringent")}
    assert sizes == {"relaxed": 2, "MACS": 2, "stringent": 1} and set(cd.peak_format.values()) == {"SEACR"}


def test_rebuilt_peaks_get_new_counts():
    """0.9.0 kept the counts of the old peaks under the new numbers when fewer peaks were left."""
    from labseq.analysis import signal as SG
    from labseq.core import chromatin as C

    cd = C.prepare(C.example_chromatin("atac"))
    n = len(cd.consensus)
    C.prepare(cd, min_samples=3, rebuild=True)
    assert len(cd.consensus) < n and list(cd.counts.index) == list(cd.consensus.index)
    want = SG.counts_from_bigwig({s: cd.bigwigs[s] for s in cd.samples.index}, cd.consensus.tail(50),
                                 fragment=cd.fragment, scale_to={s: 1.0 for s in cd.samples.index})
    assert (cd.counts.tail(50) == want).all().all()


@pytest.mark.parametrize("order", [["b", "a"], ["b"], ["a", "b"]])
def test_one_gene_plot_follows_the_group_order(order):
    from labseq import plots as P
    from labseq import static_plots as S

    c, s, _ = rna(n=20, changed=0)
    args = (c, "G1", "G1", s, "group", "Box + points", True, 0.01, ("a", "b"), order)
    shown = [str(x) for t in P.gene_expression(*args).data for x in (t.x if t.x is not None else [])]
    assert list(dict.fromkeys(shown)) == order
    ax = S.gene_expression(*args).axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == order
