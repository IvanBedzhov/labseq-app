"""Help panel: version and What's new, Check my installation, Report a problem, update channel."""

from __future__ import annotations

import importlib
import platform
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from labseq import BUILD, __version__, settings, version_label

REPO = "IvanBedzhov/labseq-app"
ISSUES = f"https://github.com/{REPO}/issues/new"

LIBRARIES = ["numpy", "pandas", "scipy", "pydeseq2", "gseapy", "PyWGCNA", "plotly", "matplotlib", "openpyxl",
             "pybigtools", "anndata", "h5py", "certifi", "psutil"]


def changelog() -> str:
    from labseq.paths import data_dir

    p = data_dir() / "CHANGELOG.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def latest_changes() -> str:
    """The newest section of the changelog."""
    text = changelog()
    parts = text.split("\n## ")
    return ("## " + parts[1]).strip() if len(parts) > 1 else text


def system_info() -> dict[str, str]:
    info = {"IBlabSeq": version_label(), "channel": BUILD.get("channel", "source"),
            "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": sys.version.split()[0], "packaged app": "yes" if getattr(sys, "frozen", False) else "no"}
    try:
        import psutil

        info["memory"] = f"{psutil.virtual_memory().total / 1e9:.0f} GB"
        info["processors"] = str(psutil.cpu_count())
    except Exception:  # noqa: BLE001
        pass
    return info


def _row(check: str, ok: bool | None, detail: str) -> dict:
    return {"": "✅" if ok else ("⚠️" if ok is None else "❌"), "Check": check, "Result": detail}


def check_installation(network: bool = False) -> pd.DataFrame:
    """Libraries, secure-connection certificates, folders, file windows and (optionally) internet access."""
    from labseq import net, paths
    from labseq.project import can_pick_folder, default_folder

    rows = []
    for lib in LIBRARIES:
        try:
            m = importlib.import_module(lib)
            rows.append(_row(f"Library {lib}", True, str(getattr(m, "__version__", "loaded"))))
        except Exception as e:  # noqa: BLE001
            rows.append(_row(f"Library {lib}", False, f"{type(e).__name__}: {e}"[:160]))
    try:
        n = net.context().cert_store_stats().get("x509_ca", 0)
        rows.append(_row("Secure-connection certificates", n > 50, f"{n} root certificates (certifi)"))
    except Exception as e:  # noqa: BLE001
        rows.append(_row("Secure-connection certificates", False, str(e)[:160]))
    for name, folder in (("App folder (settings, caches)", paths.user_dir()), ("Project folder", default_folder())):
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
            probe = Path(folder) / ".labseq_write_test"
            probe.write_text("ok")
            probe.unlink()
            rows.append(_row(name, True, f"writable: {folder}"))
        except Exception as e:  # noqa: BLE001
            rows.append(_row(name, False, f"{folder}: {e}"[:160]))
    try:
        import shutil

        free = shutil.disk_usage(paths.user_dir()).free / 1e9
        rows.append(_row("Free disk space", free > 2 if free else None, f"{free:.0f} GB"))
    except Exception:  # noqa: BLE001
        pass
    rows.append(_row("File and folder windows (Browse…)", True if can_pick_folder() else None,
                     "available" if can_pick_folder() else "not available: type or drop paths (Linux: install zenity)"))
    try:
        from labseq.paths import data_dir

        ok = (data_dir() / "igv").exists() and (data_dir() / "genomes").exists()
        rows.append(_row("Genome browser files", ok, "igv.js and built-in genomes found" if ok else "missing"))
    except Exception as e:  # noqa: BLE001
        rows.append(_row("Genome browser files", False, str(e)[:160]))
    if network:
        for what, url in (("Internet: GitHub (updates)", "https://api.github.com"),
                          ("Internet: genome sequences (motifs in promoters)",
                           "https://s3.amazonaws.com/igv.broadinstitute.org/genomes/seq/hg38/hg38.fa.fai")):
            t = time.time()
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": net.USER_AGENT})
                with net.urlopen(req, timeout=8) as r:
                    rows.append(_row(what, True, f"reached in {time.time() - t:.1f} s (HTTP {r.status})"))
            except Exception as e:  # noqa: BLE001
                rows.append(_row(what, False, f"{type(e).__name__}: {e}"[:160]))
    return pd.DataFrame(rows)


def log_tail(n: int = 200) -> str:
    from labseq.paths import user_dir

    p = user_dir() / "labseq.log"
    if not p.exists():
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def problem_report(description: str, page: str, recent_errors: list[str] | None = None,
                   checks: pd.DataFrame | None = None) -> str:
    """A plain-text report to attach to an issue or e-mail: no data, only versions, checks and the log tail."""
    out = ["IBlabSeq problem report", "=" * 23, "", "What happened:", description.strip() or "(not described)", "",
           f"Page: {page}", ""]
    out += [f"{k}: {v}" for k, v in system_info().items()]
    if recent_errors:
        out += ["", "Recent errors:", *recent_errors[-5:]]
    if checks is not None and not checks.empty:
        out += ["", "Installation check:"] + [f"{r['']} {r['Check']}: {r['Result']}" for _, r in checks.iterrows()]
    tail = log_tail()
    if tail:
        out += ["", "Last lines of the log:", tail]
    return "\n".join(out)


def issue_url(title: str, page: str) -> str:
    """A GitHub 'new issue' link that carries only the title, version and system (the report is attached by
    the user)."""
    from urllib.parse import urlencode

    body = (f"**What happened**\n\n(describe it here, and drag the downloaded problem report file into this box)"
            f"\n\n**Page:** {page}\n**Version:** {version_label()}\n**System:** {system_info()['system']}\n")
    return ISSUES + "?" + urlencode({"title": title or "Problem in IBlabSeq", "body": body})


def channel() -> str:
    return settings.load().get("update_channel", "beta" if BUILD.get("channel") == "beta" else "stable")


def set_channel(value: str) -> None:
    settings.save(update_channel=value, update_checked=0, update_latest="")


__all__ = ["__version__", "changelog", "check_installation", "problem_report", "issue_url", "channel"]
