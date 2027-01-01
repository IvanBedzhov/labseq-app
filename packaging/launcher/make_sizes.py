"""Download sizes shown in the launcher: per module, from the wheels on PyPI of the versions in this environment.

Run from the repository root with the project's environment:  uv run python packaging/launcher/make_sizes.py
Writes packaging/launcher/sizes.json. Sizes are for macOS arm64 / CPython 3.13 wheels (other systems are within
a few per cent)."""

from __future__ import annotations

import json
import re
import urllib.request
from importlib import metadata
from pathlib import Path

ROOTS = {
    "core": ["streamlit", "pandas", "numpy", "scipy", "plotly", "matplotlib", "openpyxl", "requests", "psutil",
             "certifi"],
    "rna": ["pydeseq2", "gseapy", "statsmodels", "scikit-learn", "PyWGCNA"],
    "chromatin": ["pybigtools"],
    "singlecell": ["anndata", "h5py", "rds2py", "rdata"],
}
PYTHON_MB = 20.0  # uv's CPython 3.13 download (python-build-standalone, install_only_stripped)


def norm(n: str) -> str:
    return re.sub(r"[-_.]+", "-", n).lower()


def deps(name: str, seen: set[str]) -> set[str]:
    n = norm(name)
    if n in seen:
        return seen
    try:
        d = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return seen
    seen.add(n)
    for r in d.requires or []:
        if "extra ==" in r:
            continue
        m = re.match(r"([A-Za-z0-9_.\-]+)", r)
        if m:
            deps(m.group(1), seen)
    return seen


def wheel_size(name: str) -> int:
    v = metadata.version(name)
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{v}/json", timeout=30) as r:
        files = json.load(r)["urls"]
    whl = [f for f in files if f["filename"].endswith(".whl")]

    def score(f):
        fn = f["filename"]
        return (("macosx" in fn and ("arm64" in fn or "universal2" in fn)) * 4 + ("cp313" in fn) * 2
                + ("none-any" in fn) * 3 + ("abi3" in fn))

    pick = max(whl, key=score) if whl else (files[0] if files else None)
    return int(pick["size"]) if pick else 0


def main() -> None:
    owner: dict[str, str] = {}
    for mod, roots in ROOTS.items():  # a package belongs to the first module that needs it
        for r in roots:
            for p in deps(r, set()):
                owner.setdefault(p, mod)
    sizes = {m: 0 for m in ROOTS}
    for p, mod in sorted(owner.items()):
        try:
            sizes[mod] += wheel_size(p)
        except Exception as e:  # noqa: BLE001
            print("skip", p, e)
    data = Path("labseq/data")
    app_mb = sum(f.stat().st_size for f in Path("labseq").rglob("*") if f.is_file()
                 and "example" not in f.parts[2:3] and not any(x.startswith("example") for x in f.parts)) / 1e6
    ex_mb = sum(f.stat().st_size for d in ("example", "example_integration") for f in (data / d).rglob("*")
                if f.is_file()) / 1e6
    genomes_mb = sum(f.stat().st_size for d in ("genomes", "igv") for f in (data / d).rglob("*") if f.is_file()) / 1e6
    out = {"python_mb": PYTHON_MB,
           "core_mb": round(sizes["core"] / 1e6 + app_mb - genomes_mb, 1),
           "modules": {"rna": round(sizes["rna"] / 1e6, 1),
                       "chromatin": round(sizes["chromatin"] / 1e6 + genomes_mb, 1),
                       "methylation": 0.5, "singlecell": round(sizes["singlecell"] / 1e6, 1), "integrate": 0.1},
           "examples_mb": round(ex_mb, 1)}
    old = Path("packaging/launcher/sizes.json")
    if old.exists() and "texts" in (prev := json.loads(old.read_text())):  # the texts are written by hand; keep them
        out["texts"] = prev["texts"]
    Path("packaging/launcher/sizes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
