"""The single-cell example: ageing mouse ovary (Isola et al. 2024), 4 young and 4 old mice.

The app ships without it. The first time it is opened, one packed file (35 MB) is fetched from the app's own page on GitHub, checked, and
written as an ordinary .h5ad into the user's folder. ``packaging/examples/make_singlecell_example.py`` made the packed file and says what
was kept."""

from __future__ import annotations

import hashlib
import io
import lzma
from pathlib import Path

import numpy as np
import pandas as pd

DOI = "10.1038/s43587-023-00552-5"
LABEL, SOURCE = "Ageing mouse ovary", f"Example: ageing mouse ovary, Isola et al. 2024, Nature Aging, doi {DOI} (CC BY 4.0, via CZ CELLxGENE)"
FILE = "example_singlecell/ovary_isola2024.xz"
SHA256 = "a3fc260825d3f71a437d559e8e81f135686ffc87d7be3273ede59d1a622ed793"
MB = 35


def packed(progress=None) -> bytes:
    """The packed file: from this copy of the app, else from GitHub."""
    from labseq import examples, net
    from labseq.paths import data_dir

    here = data_dir() / FILE
    if here.exists():
        data = here.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{examples.REPO}/{examples.source_ref()}/labseq/data/{FILE}"
        buf = io.BytesIO()
        try:
            with net.urlopen(url, timeout=60) as r:
                while chunk := r.read(1 << 20):
                    buf.write(chunk)
                    if progress is not None:
                        progress(min(0.6 * buf.tell() / (MB * 1e6), 0.6), f"downloading, {buf.tell() / 1e6:.0f} of {MB} MB")
        except OSError as e:
            raise FileNotFoundError("The example could not be downloaded. Is this computer online? "
                                    f"({e})") from e
        data = buf.getvalue()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise FileNotFoundError("The example arrived incomplete or changed, so it was not opened. Please try again.")
    return data


def unpack(data: bytes):
    """Counts (cells x genes), the cell table, gene IDs and names, UMAP, principal components."""
    import scipy.sparse as sp

    with np.load(io.BytesIO(lzma.decompress(data)), allow_pickle=False) as z:
        def whole(k: str) -> np.ndarray:
            x = z[k]
            n = len(x) // 2
            return x[:n].astype(np.int32) | (x[n:].astype(np.int32) << 8)

        ptr, rows = z["indptr"], whole("gap").astype(np.int64)
        total = np.cumsum(rows)  # the gaps of every gene start at 0 again
        start = ptr[:-1]
        before = np.where(start > 0, total[start - 1], 0)
        rows = (total - np.repeat(before, np.diff(ptr))).astype(np.int32)
        X = sp.csc_matrix((whole("data").astype(np.float32), rows, ptr), shape=tuple(z["shape"]))
        obs = pd.DataFrame({k[4:]: z[k] for k in z.files if k.startswith("obs:")}, index=z["cells"])
        return X, obs, pd.DataFrame({"gene_name": z["gene_name"]}, index=z["gene_id"]), z["umap"], z["pca"]


def example_file(progress=None) -> Path:
    """The example as .h5ad in the app's folder (made the first time)."""
    import anndata as ad

    from labseq.paths import user_dir

    p = user_dir() / "example_singlecell" / "ovary_isola2024_v1.h5ad"
    if p.exists():
        return p
    data = packed(progress)
    if progress is not None:
        progress(0.65, "unpacking")
    X, obs, var, umap, pca = unpack(data)
    for c in obs:
        if obs[c].dtype.kind not in "fi":
            lv = ["YOUNG", "OLD"] if c == "age" else None
            obs[c] = pd.Categorical(obs[c], categories=lv)
    a = ad.AnnData(X.tocsr(), obs=obs, var=var, obsm={"X_umap": umap, "X_pca": pca})
    a.uns["note"] = SOURCE
    if progress is not None:
        progress(0.8, "writing the file")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part.h5ad")
    a.write_h5ad(tmp, compression="lzf")
    tmp.replace(p)
    return p
