"""Shared settings for heavy computations."""

from __future__ import annotations

import os
import sys
import threading

# One heavy job at a time: Streamlit can run several script threads at once (e.g. the user
# switches page while DESeq2 runs) and joblib's process pool must not be resized concurrently.
LOCK = threading.RLock()


def n_cpus() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def inference(cpus: int | None = None):
    """PyDESeq2 inference engine: worker processes from source, threads inside frozen builds."""
    from pydeseq2.default_inference import DefaultInference

    backend = "threading" if getattr(sys, "frozen", False) else "loky"
    return DefaultInference(n_cpus=cpus or n_cpus(), backend=backend)
