import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _labseq_home(tmp_path, monkeypatch):
    monkeypatch.setenv("LABSEQ_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LABSEQ_STRICT", "1")


@pytest.fixture(scope="session")
def simulated():
    """Negative-binomial counts: 2000 genes, 3 vs 3 samples, genes G0-G99 up 4x and G100-G199 down 4x."""
    rng = np.random.default_rng(1)
    n_genes, groups = 2000, ["A"] * 3 + ["B"] * 3
    base = rng.lognormal(mean=5, sigma=1.5, size=n_genes)
    fc = np.ones(n_genes)
    fc[:100] = 4
    fc[100:200] = 0.25
    disp = 0.05
    cols = {}
    for i, g in enumerate(groups):
        mu = base * (fc if g == "B" else 1) * rng.uniform(0.8, 1.2)
        p = 1 / (1 + mu * disp)
        cols[f"S{i + 1}"] = rng.negative_binomial(1 / disp, p)
    counts = pd.DataFrame(cols, index=[f"G{i}" for i in range(n_genes)])
    samples = pd.DataFrame({"condition": groups, "batch": ["x", "y", "x", "y", "x", "y"]},
                           index=pd.Index(counts.columns, name="sample"))
    return counts, samples
