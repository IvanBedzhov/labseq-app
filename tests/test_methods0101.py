"""The method changes after the 0.10.0 review: each default does what the page says, on data with a known answer."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labseq.analysis import activity as A
from labseq.analysis import batch as B
from labseq.analysis import coexpression as CX
from labseq.analysis import compare as CP
from labseq.analysis import methylation as MA
from labseq.analysis import motifs as MO
from labseq.analysis import peaks as PK
from labseq.analysis.deseq import DESettings, fold_changes

EXAMPLE = Path(__file__).parents[1] / "labseq" / "data" / "example_integration"


def test_motif_cutoff_is_reached_as_often_as_it_says():
    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(list("ACGT"), 1000)) for _ in range(300)]
    mots = [m for m in MO.jaspar()[1] if len(m.pwm()) >= 9][:40]
    share = MO.best_hits(seqs, mots, 1e-4).mean()
    # 1,000 positions x 2 strands x 1e-4: a match by chance in at most ~18 % of the sequences
    assert 0.08 < share < 0.2


def test_short_motif_needs_a_perfect_match():
    pwm = np.log2(np.where(np.eye(4)[[0, 1, 2, 3]] > 0, 0.97, 0.01) / 0.25)
    thr = MO._p_threshold(np.ascontiguousarray(pwm).tobytes(), 4, 1e-4)
    best = pwm.max(axis=1).sum()
    assert best - 0.01 < thr < best


def test_old_motif_results_keep_their_cutoff():
    assert MO.cut_of({"min_rel": 0.8}) == 0.8 and MO.cut_of({"cut": 1e-4}) == 1e-4


@pytest.fixture(scope="module")
def example_md():
    from labseq.app import workspace
    from labseq.modules import meth_import as MI

    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    return ws.chrom["meth"]


def _counts():
    c = pd.DataFrame({"a1": [100, 100, 0, 50], "b1": [400, 100, 3, 50], "b2": [420, 100, 2, 55]},
                     index=["up", "same", "few", "same2"])
    return c, pd.DataFrame({"group": ["a", "b", "b"]}, index=c.columns)


def test_fold_changes_without_replicates_are_not_tested():
    c, s = _counts()
    res = fold_changes(c, s, DESettings("group", "a", "b"), size_factors=pd.Series(1.0, index=c.columns))
    assert res.table["pvalue"].isna().all() and res.table["padj"].isna().all()
    assert res.table["log2FoldChange"].idxmax() == "up"
    assert res.table.loc["up", "log2FoldChange"] == pytest.approx(np.log2(415 / 105), abs=0.01)
    assert abs(res.table["log2FoldChange"].get("few", 0)) < 1  # a few reads against none is not a big change
    assert res.diagnostics["untested"] and len(res.significant()) == 0


def _bed(*starts):
    return pd.DataFrame({"chrom": "chr1", "start": starts, "end": [x + 100 for x in starts]})


def test_consensus_needs_two_replicates_of_one_group():
    peaks = {"a1": _bed(1000, 5000), "a2": _bed(1000), "b1": _bed(5000, 9000), "b2": _bed(20000)}
    grp = pd.DataFrame({"group": list("aabb")}, index=list(peaks))
    assert set(PK.consensus_peaks(peaks, grp, min_in_group=2)["start"]) == {1000}
    assert len(PK.consensus_peaks(peaks, grp)) == 4
    # a group with a single sample keeps its peaks
    one = {k: peaks[k] for k in ("a1", "a2", "b1")}
    assert set(PK.consensus_peaks(one, grp.loc[list(one)], min_in_group=2)["start"]) == {1000, 5000, 9000}


def test_shared_control_is_noticed():
    c, s = _counts()
    a = fold_changes(c, s, DESettings("group", "a", "b"))
    b = fold_changes(c, s, DESettings("group", "b", "a"))
    assert CP.shared_samples(a, a)["same"] and not CP.shared_samples(a, a)["opposite"]
    assert CP.shared_samples(a, b)["opposite"]


def test_module_trait_p_values_are_corrected():
    p = pd.DataFrame(np.full((4, 5), 0.01))
    p.iloc[0, 0] = 1e-6
    adj = CX.adjust_all(p)
    assert adj.iloc[0, 0] == pytest.approx(2e-5) and (adj >= p).all().all()


def test_forgotten_batch_is_noticed():
    s = pd.DataFrame({"group": list("aabb"), "batch": ["1", "2", "1", "2"], "note": list("wxyz")})
    assert B.forgotten_batch(s, ["batch", "note"], "group") == [("batch", True)]
    s["batch"] = ["1", "1", "2", "2"]  # the batches are the groups: no model can separate them
    assert B.forgotten_batch(s, ["batch"], "group") == [("batch", False)]


def test_comoving_targets_need_a_stronger_score():
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(600)]
    r = rng.normal(size=(600, 6))
    r[:40] += 2 * rng.normal(size=6)  # targets of T move together
    resid = pd.DataFrame(r, index=genes)
    resid.attrs["df"] = 4
    net = pd.DataFrame({"source": ["T"] * 40 + ["U"] * 40, "gene_id": genes[:40] + genes[100:140], "weight": 1.0})
    v = A.variance_inflation(resid, net, ["T", "U"])
    assert v["T"] > 5 * v["U"] and v["U"] >= 1


def test_genome_change_is_subtracted(example_md):
    md = example_md
    base = MA.genome_change(md, "total", "forebrain", "liver")
    assert base < -5
    _, res = MA.dmc_dmr(md, "total", "group", "forebrain", "liver")
    t = res.table
    np.testing.assert_allclose(t["delta_vs_genome"], t["delta"] - base)
    prom = MA.promoter_test(md, res)
    assert prom.table["gene_name"].is_unique and prom.settings.target == "liver"
