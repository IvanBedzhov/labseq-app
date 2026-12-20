"""Example data: part of the portable app and of a source checkout; fetched on first use otherwise.

The wheel the launcher installs leaves the example data out (the launcher's "Include example data" switch fetches
it ahead of time instead). Downloads go to ~/.labseq/examples/<version>/ and come from the release's examples
archive, or from the source archive of the same version on GitHub."""

from __future__ import annotations

import io
import os
import shutil
import tarfile
from pathlib import Path

from labseq import BUILD, __version__
from labseq.paths import data_dir, user_dir

REPO = "IvanBedzhov/labseq-app"
NAMES = ("example", "example_integration")


def source_ref() -> str:
    """The git ref this copy came from: set by the launcher, else the build's commit, else the version tag."""
    return os.environ.get("LABSEQ_SOURCE_REF") or BUILD.get("commit") or f"v{__version__}"


def local_dir() -> Path:
    return user_dir() / "examples" / __version__


def path(name: str) -> Path | None:
    """Folder of example ``name`` if it is on this computer."""
    for base in (data_dir(), local_dir()):
        p = base / name
        if p.is_dir() and any(p.iterdir()):
            return p
    return None


def urls(ref: str | None = None) -> list[str]:
    ref = ref or source_ref()
    out = []
    if ref.startswith("v"):
        out.append(f"https://github.com/{REPO}/releases/download/{ref}/iblabseq-examples-{ref.lstrip('v')}.tar.gz")
    out.append(f"https://codeload.github.com/{REPO}/tar.gz/{ref}")
    return out


def extract(data: bytes, dest: Path) -> list[str]:
    """Unpack the example folders from a release examples archive or a source archive into ``dest``."""
    got = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            parts = Path(m.name).parts
            # source archive: <repo-ref>/labseq/data/<name>/...; examples archive: <name>/...
            for i, p in enumerate(parts):
                if p in NAMES and (i == 0 or parts[i - 2:i] == ("labseq", "data")):
                    rel = Path(*parts[i:])
                    break
            else:
                continue
            if not m.isfile() or ".." in rel.parts:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            got.add(rel.parts[0])
    return sorted(got)


def ensure(name: str, progress=None) -> Path:
    """The folder of example ``name``, downloading the example data first if needed."""
    p = path(name)
    if p is not None:
        return p
    from labseq import net

    errors = []
    for url in urls():
        if progress is not None:
            progress(0.1, "downloading the example data")
        try:
            with net.urlopen(url, timeout=120) as r:
                data = r.read()
        except Exception as e:  # noqa: BLE001 - try the next source
            errors.append(f"{url}: {e}")
            continue
        tmp = local_dir().with_name(local_dir().name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        if name in extract(data, tmp):
            shutil.rmtree(local_dir(), ignore_errors=True)
            tmp.rename(local_dir())
            return local_dir() / name
        shutil.rmtree(tmp, ignore_errors=True)
        errors.append(f"{url}: no {name} folder inside")
    raise FileNotFoundError("The example data is not on this computer and could not be downloaded "
                            "(no internet connection?). " + " | ".join(errors[-2:]))
