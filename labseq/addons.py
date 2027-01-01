"""Optional add-ons that are installed the first time a page needs them, not with every copy of IBlabSeq.

The single-cell preparation pages (quality control, clusters and UMAP, pseudotime) use Scanpy. Scanpy brings a compiler
library (llvmlite, about 170 MB on disk) that bulk-only users never need, so it is installed on first use into
``~/.labseq/addons/<name>-py<version>`` and put at the end of ``sys.path``. Packages IBlabSeq already has are kept at the
versions it has (they are passed as constraints and the copies in the add-on folder are removed), so installing an add-on
never changes what the rest of the app uses.

After installing, :func:`warm_up` runs a tiny clustering once so the compiled code is cached; the first real clustering
is then not minutes slower.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from labseq.paths import user_dir


@dataclass(frozen=True)
class Addon:
    name: str
    label: str
    packages: tuple[str, ...]
    imports: tuple[str, ...]  # all must import for the add-on to count as present
    download_mb: int
    disk_mb: int
    why: str


ADDONS = {
    "scanpy": Addon("scanpy", "Scanpy (single-cell preparation)", ("scanpy>=1.11,<2", "igraph>=0.11"), ("scanpy", "igraph", "umap"),
                    70, 210, "quality control, clusters and UMAP, the stability check and pseudotime"),
}
_state: dict[str, dict] = {}
_lock = threading.Lock()


def folder(name: str) -> Path:
    return user_dir() / "addons" / f"{name}-py{sys.version_info.major}{sys.version_info.minor}"


def activate(name: str) -> None:
    """Make an installed add-on importable (after the app's own packages, so those always win)."""
    p = str(folder(name))
    if Path(p).is_dir() and p not in sys.path:
        sys.path.append(p)
        importlib.invalidate_caches()
    os.environ.setdefault("NUMBA_CACHE_DIR", str(user_dir() / "addons" / "numba-cache"))


def available(name: str) -> bool:
    activate(name)
    try:
        for m in ADDONS[name].imports:
            importlib.import_module(m)
    except Exception:  # noqa: BLE001 - missing or broken: either way not usable
        return False
    return True


def can_install() -> tuple[bool, str]:
    """Whether this copy of IBlabSeq can add packages, and if not, why (in plain words)."""
    if getattr(sys, "frozen", False):
        return False, ("This is the packaged app, which can't add packages. Start IBlabSeq with the Launcher instead (it can), "
                       "or ask for the full offline app that includes Scanpy.")
    if _uv() is None and not _has_pip():
        return False, "Neither uv nor pip was found, so packages can't be added. Run the IBlabSeq install command again."
    return True, ""


def _uv() -> str | None:
    for c in (shutil.which("uv"), str(Path.home() / ".local" / "bin" / "uv"), str(Path.home() / ".cargo" / "bin" / "uv")):
        if c and Path(c).exists():
            return c
    return None


def _has_pip() -> bool:
    try:
        import pip  # noqa: F401
    except ImportError:
        return False
    return True


def status(name: str) -> dict:
    return dict(_state.get(name, {"state": "idle", "progress": 0.0, "text": ""}))


def _set(name: str, **kw) -> None:
    with _lock:
        _state.setdefault(name, {"state": "idle", "progress": 0.0, "text": ""}).update(kw)


def install(name: str, warm: bool = True) -> None:
    """Install in a background thread; follow it with :func:`status`."""
    if status(name)["state"] == "running":
        return
    _set(name, state="running", progress=0.02, text="starting", error="")
    threading.Thread(target=_install, args=(name, warm), daemon=True, name=f"addon-{name}").start()


def _constraints(tmp: Path) -> Path:
    c = tmp / "constraints.txt"
    c.write_text("\n".join(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"]))
    return c


def _install(name: str, warm: bool) -> None:
    a, dest = ADDONS[name], folder(name)
    work = dest.with_name(dest.name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        cons = _constraints(work)
        uv = _uv()
        if uv:
            cmd = [uv, "pip", "install", "--python", sys.executable, "--target", str(work), "--constraint", str(cons), *a.packages]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "--target", str(work), "--constraint", str(cons), "--no-input", *a.packages]
        _set(name, progress=0.1, text=f"downloading {a.label} (about {a.download_mb} MB)")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip().splitlines()[-6:]
            offline = any(w in " ".join(err).lower() for w in ("connect", "dns", "network", "resolve", "timed out", "offline"))
            raise RuntimeError(("No internet connection, so the add-on could not be downloaded. Connect to the internet (or ask "
                                "your IT about a proxy) and try again. " if offline else "") + "Details: " + " | ".join(err))
        # keep only what the app does not already have
        have = {d.metadata["Name"].lower().replace("-", "_") for d in md.distributions() if d.metadata["Name"]}
        for info in work.glob("*.dist-info"):
            pkg = info.name.split("-")[0].lower().replace("-", "_")
            if pkg in have:
                for line in (info / "RECORD").read_text().splitlines() if (info / "RECORD").exists() else []:
                    top = line.split(",")[0].split("/")[0]
                    if top and top != ".." and (work / top).exists() and not top.endswith(".dist-info"):
                        shutil.rmtree(work / top, ignore_errors=True) if (work / top).is_dir() else (work / top).unlink()
                shutil.rmtree(info, ignore_errors=True)
        shutil.rmtree(work / "bin", ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)
        work.rename(dest)
        _set(name, progress=0.7, text="installed")
        if not available(name):
            raise RuntimeError("The add-on was installed but could not be loaded. Restart IBlabSeq and try again.")
        if warm:
            _set(name, progress=0.75, text="preparing the clustering code once (a few minutes, only this time)")
            warm_up()
        _set(name, state="done", progress=1.0, text="ready")
    except Exception as e:  # noqa: BLE001 - reported on the page
        shutil.rmtree(work, ignore_errors=True)
        _set(name, state="failed", text=str(e), error=str(e))


def warm_up(n: int = 12000) -> float:
    """Run a tiny neighbours + UMAP + Leiden once so numba compiles and caches its code. Returns seconds."""
    import time

    import numpy as np

    t = time.time()
    import anndata as ad
    import scanpy as sc

    rng = np.random.default_rng(0)
    # the same steps and types as a real run, with over 4,096 cells so the approximate neighbour search is compiled too
    import scipy.sparse as sp

    a = ad.AnnData(sp.random(n, 800, density=0.1, format="csr", random_state=0, dtype=np.float32,
                             data_rvs=lambda k: rng.integers(1, 6, k)))
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=30)
    sc.pp.neighbors(a, n_neighbors=15)
    sc.tl.umap(a)
    sc.tl.leiden(a, flavor="igraph", n_iterations=2)
    sc.tl.diffmap(a)
    return time.time() - t
