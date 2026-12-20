"""Computer resources for the sidebar indicator and memory checks before heavy jobs (psutil)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

MEM_WARN = 85.0  # % of memory in use
DISK_WARN_GB = 5.0


@dataclass
class Snapshot:
    cpu: float  # % of all cores
    mem_pct: float
    mem_used_gb: float
    mem_total_gb: float
    mem_free_gb: float  # available to new work
    app_gb: float  # this app's own memory
    disk_free_gb: float | None
    disk_path: str

    @property
    def level(self) -> str:
        if self.mem_pct >= 95 or (self.disk_free_gb is not None and self.disk_free_gb < 1):
            return "bad"
        if self.mem_pct >= MEM_WARN or (self.disk_free_gb is not None and self.disk_free_gb < DISK_WARN_GB):
            return "warn"
        return "ok"

    def tips(self) -> list[str]:
        out = []
        if self.mem_pct >= MEM_WARN:
            out.append(f"Memory is {self.mem_pct:.0f}% full. Close other programs (browsers with many tabs, "
                       "Excel), or analyse fewer genes/peaks at once. Big jobs may slow down or stop.")
        if self.disk_free_gb is not None and self.disk_free_gb < DISK_WARN_GB:
            out.append(f"Only {self.disk_free_gb:.1f} GB free on the disk with your projects. Free some space "
                       "before saving projects or exporting figures.")
        return out


def snapshot(folder: str | Path | None = None) -> Snapshot:
    import psutil

    vm = psutil.virtual_memory()
    try:
        app = psutil.Process().memory_info().rss / 1e9
    except Exception:  # noqa: BLE001 - some systems hide process details
        app = 0.0
    path = Path(folder) if folder else Path.home()
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        free = shutil.disk_usage(path).free / 1e9
    except OSError:
        free = None
    return Snapshot(cpu=psutil.cpu_percent(interval=None), mem_pct=vm.percent, mem_used_gb=(vm.total - vm.available) / 1e9,
                    mem_total_gb=vm.total / 1e9, mem_free_gb=vm.available / 1e9, app_gb=app, disk_free_gb=free,
                    disk_path=str(path))


def available_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


# --------------------------------------------------------------------------- memory estimates (GB)


def estimate_wgcna(n_genes: int, n_samples: int) -> float:
    # gene x gene adjacency + TOM + dissimilarity (float64), plus working copies
    return 4 * n_genes ** 2 * 8 / 1e9 + n_genes * n_samples * 8 * 4 / 1e9 + 0.3


def estimate_deseq2(n_genes: int, n_samples: int) -> float:
    # counts, normalised counts, mu, hat diagonals, Cook's distances, per-gene fits
    return n_genes * n_samples * 8 * 40 / 1e9 + 0.3


def estimate_chromvar(n_peaks: int, n_samples: int, n_motifs: int, n_bg: int) -> float:
    return (n_bg * n_motifs * n_samples * 8 + n_peaks * n_motifs + 3 * n_peaks * n_samples * 8 * 2) / 1e9 + 0.3


def memory_check(need_gb: float) -> tuple[str, str]:
    """('ok' | 'warn' | 'bad', plain-language note) for a job that needs about ``need_gb``."""
    free = available_gb()
    if need_gb < 0.5 or need_gb < 0.5 * free:
        return "ok", ""
    if need_gb < 0.9 * free:
        return "warn", (f"This needs about {need_gb:.1f} GB of memory and {free:.1f} GB is free: it will be slow. "
                        "Close other programs first if you can.")
    return "bad", (f"This needs about {need_gb:.1f} GB of memory but only {free:.1f} GB is free. It will probably "
                   "fail or freeze the computer. Use fewer genes/peaks (a stricter filter), close other programs, or "
                   "run it on a computer with more memory.")
