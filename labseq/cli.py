"""Command-line launcher: ``labseq`` starts the app and opens it in the browser."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

from labseq import __version__
from labseq.paths import package_dir


def _free_port(preferred: int) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 50)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


class _Tee:
    """Copy console output to ~/.labseq/labseq.log (a double-clicked app may have no visible console)."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        for target in (self.stream, self.log):
            try:
                if target is not None:
                    target.write(data)
                    target.flush()
            except Exception:  # noqa: BLE001
                pass
        return len(data)

    def flush(self):
        for target in (self.stream, self.log):
            try:
                if target is not None:
                    target.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self):
        return False

    def fileno(self):
        if self.stream is None:
            raise OSError("no console")
        return self.stream.fileno()


def _setup_log():
    from labseq.paths import user_dir

    path = user_dir() / "labseq.log"
    log = open(path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - kept open for the app's lifetime
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    return path


def _open(url: str) -> None:
    """IBlabSeq's own window on macOS (Dock + Cmd-Tab icon, see labseq.window), else the default browser."""
    from labseq import window

    if not window.open_native(url):
        webbrowser.open(url)


def _open_browser_when_ready(url: str, timeout: float = 180) -> None:
    """Open the browser once the server answers (first start of a frozen app can take a while)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    print(f"IBlabSeq is ready: {url}")
                    _open(url)
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    print(f"IBlabSeq did not start within {timeout:.0f} s. See the log above.")


def _show_loading_page():
    """Open the loading page (logo, progress bar, steps) at once; returns its Startup, or None if it failed."""
    try:
        from labseq import loading

        startup = loading.Startup()
        _srv, lurl = loading.serve(startup, int(os.environ.get("LABSEQ_LOADING_PORT", "0")))
        startup.finish("Starting IBlabSeq")
        if not os.environ.get("LABSEQ_NO_OPEN"):  # the launcher shows this page in its own window
            _open(lurl)
        return startup
    except Exception:  # noqa: BLE001 - the app still starts, only without the loading page
        traceback.print_exc()
        return None


def _fetch_examples() -> None:
    try:
        from labseq import examples

        examples.ensure("example")
    except Exception as e:  # noqa: BLE001 - examples are fetched again when someone loads them
        print(f"Example data not downloaded now: {e}")


def _finish_loading(startup, url: str, preload: threading.Thread, timeout: float = 240) -> None:
    """Move the loading page on: server answering + libraries loaded -> open the app."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    else:
        from labseq.paths import user_dir

        startup.fail(f"IBlabSeq did not start within {timeout:.0f} s.\nDetails are in {user_dir() / 'labseq.log'}.")
        return
    preload.join(timeout=max(1.0, deadline - time.time()))
    startup.finish("Starting the app server")
    print(f"IBlabSeq is ready: {url}")
    startup.ready(url)


IDLE_MINUTES = 30  # never opened in a browser: stop after this long
CLOSE_GRACE = 20  # seconds with no window after one was open: IBlabSeq stops (time for a reload or Restart)

def _running_file() -> Path:
    from labseq.paths import user_dir

    return user_dir() / "running.json"


def _already_running() -> str | None:
    """URL of an IBlabSeq that is already running on this computer (started by an earlier double-click)."""
    import json

    try:
        info = json.loads(_running_file().read_text())
        url = f"http://localhost:{int(info['port'])}"
        with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as r:
            return url if r.status == 200 else None
    except Exception:  # noqa: BLE001 - no file, stale file, or nothing answering
        return None


def _note_running(port: int) -> None:
    import json

    try:
        _running_file().write_text(json.dumps({"pid": os.getpid(), "port": port, "version": __version__}))
    except OSError:
        pass


def _stop_when_idle(minutes: float = IDLE_MINUTES, poll: float = 4, grace: float | None = None) -> None:
    """Quit when its window is closed: ``grace`` seconds after the last browser tab went away (a reload or Restart
    reconnects well within that), or ``minutes`` after the start if no tab ever connected. A double-clicked app
    has no window of its own, so without this every start would leave a server running in the background."""
    if grace is None:
        grace = float(os.environ.get("LABSEQ_CLOSE_GRACE", CLOSE_GRACE))
    idle_since = last = time.time()
    seen = False
    while True:
        time.sleep(poll)
        now = time.time()
        if now - last > 3 * poll + 30:  # the computer slept: give the window time to reconnect
            idle_since = now
        last = now
        try:
            from streamlit.runtime import Runtime

            n = Runtime.instance()._session_mgr.num_active_sessions() if Runtime.exists() else 1
        except Exception:  # noqa: BLE001 - never stop because the count could not be read
            n = 1
        if n:
            seen = True
            idle_since = now
            continue
        waited = now - idle_since
        if (seen and waited > grace) or waited > minutes * 60:
            print("The IBlabSeq window was closed: IBlabSeq stops. Start it again from the launcher." if seen else
                  f"No browser tab for {minutes:.0f} minutes: IBlabSeq stops. Double-click it to start again.")
            try:
                _running_file().unlink(missing_ok=True)
            except OSError:
                pass
            from labseq import lifecycle

            lifecycle.save_last_changes()
            os._exit(0)


def check_export(folder: str) -> int:
    """Draw a few figures and save them as SVG, PDF, PNG and TIFF (what the download buttons do).

    Returns 0 when every file was written and looks like its format, 1 otherwise. Used by CI on
    the portable builds, where a missing matplotlib backend would otherwise only show in the app.
    """
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from labseq import static_plots as S

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 300
    t = pd.DataFrame({"gene_name": [f"Gene{i}" for i in range(n)], "baseMean": rng.lognormal(5, 1, n),
                      "log2FoldChange": rng.normal(0, 1.5, n), "pvalue": rng.uniform(0, 1, n) ** 3},
                     index=[f"g{i}" for i in range(n)])
    t["padj"] = (t["pvalue"] * 10).clip(upper=1)
    figures = {"volcano": lambda: S.volcano(t, n_labels=5),
               "panels": lambda: S.compose([lambda: S.volcano(t), lambda: S.ma_plot(t)], ncols=2)}
    magic = {"svg": b"<svg", "pdf": b"%PDF", "png": b"\x89PNG", "tiff": (b"II", b"MM")}
    failed = 0
    for name, make in figures.items():
        for fmt, head in magic.items():
            path = out / f"{name}.{fmt}"
            try:
                data = S.to_bytes(make(), fmt)
                ok = data.startswith(head) if isinstance(head, bytes) else data[:2] in head
                if fmt == "svg":
                    ok = ok or b"<svg" in data[:500]
                path.write_bytes(data)
                print(f"{'ok  ' if ok else 'BAD '} {path} ({len(data):,} bytes)")
                failed += not ok
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {path}: {type(e).__name__}: {e}")
                failed += 1
    print("All export formats work." if not failed else f"{failed} export(s) failed.")
    return 1 if failed else 0


def check_modules() -> int:
    """Import every page and analysis module, plus the libraries they load lazily, and run a tiny WGCNA.

    Returns 0 when everything loads. Used by CI on the portable builds, where a library left out of the
    bundle would otherwise only fail when someone opens that page.
    """
    import importlib
    import pkgutil

    import numpy as np
    import pandas as pd

    import labseq.analysis
    import labseq.modules

    failed = 0
    names = [f"labseq.modules.{m.name}" for m in pkgutil.iter_modules(labseq.modules.__path__)]
    names += [f"labseq.analysis.{m.name}" for m in pkgutil.iter_modules(labseq.analysis.__path__)]
    names += ["labseq.project", "labseq.report", "gseapy", "cloudpickle"]
    for name in names:
        try:
            importlib.import_module(name)
            print(f"ok   import {name}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL import {name}: {type(e).__name__}: {e}")
            failed += 1
    try:
        from labseq.analysis import coexpression as CX

        rng = np.random.default_rng(0)
        base = rng.normal(0, 1, (12, 4))
        genes = [f"g{i}" for i in range(80)]
        values = pd.DataFrame(np.hstack([base[:, [i % 4]] + rng.normal(0, 0.3, (12, 1)) for i in range(80)]).T,
                              index=genes, columns=[f"s{j}" for j in range(12)])
        res = CX.find_modules(values, pd.Series(genes, index=genes), n_genes=80, power=6, min_size=5)
        print(f"ok   WGCNA (PyWGCNA): {len(res.sizes)} module(s)")
        from labseq import static_plots as S

        S.to_bytes(S.module_sizes(res.sizes), "png")  # figures must still draw after PyWGCNA was loaded
        print("ok   figure export after WGCNA")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL WGCNA (PyWGCNA): {type(e).__name__}: {e}")
        failed += 1
    try:
        from labseq.analysis import motifs as MO
        from labseq.analysis import signal as SG
        from labseq.core import chromatin as CH

        cd = CH.prepare(CH.example_chromatin("atac"))
        print(f"ok   chromatin example: {len(cd.consensus)} consensus peaks, {len(cd.bigwigs)} bigWig(s)")
        top = cd.consensus.head(20)
        m = SG.compute_matrix(dict(list(cd.bigwigs.items())[:1]), top, upstream=500, downstream=500)
        print(f"ok   bigWig read (pybigtools): {next(iter(m.values.values())).shape} matrix")
        res = MO.motif_enrichment(MO.Sequences(cd.genome_fasta), top, MO.motifs_for("vertebrates")[:5], n_bg=1)
        print(f"ok   motif scan (JASPAR): {len(res.table)} motif(s) tested")
        igv = Path(CH.__file__).parent.parent / "data" / "igv" / "igv.min.js"
        if not igv.exists():
            raise FileNotFoundError(igv)
        print("ok   genome browser (igv.js) files")
        from labseq.core import genomes as GN

        print(f"ok   built-in genomes: {', '.join(g for g in GN.BUILTIN if GN.sizes(g))}")
        from labseq import resources

        snap = resources.snapshot()
        print(f"ok   resource indicator (psutil): memory {snap.mem_pct:.0f}%")
        ex = Path(CH.__file__).parent.parent / "data" / "example_integration" / "rna" / "counts.tsv.gz"
        if not ex.exists():
            raise FileNotFoundError(ex)
        print("ok   integration example files")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL chromatin: {type(e).__name__}: {e}")
        failed += 1
    print("All modules load." if not failed else f"{failed} check(s) failed.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    from labseq import net

    net.use_certifi_everywhere()  # the packaged app has no CA store of its own (SSL CERTIFICATE_VERIFY_FAILED)
    frozen = getattr(sys, "frozen", False)
    log_path = None
    if frozen:
        try:
            log_path = _setup_log()
        except Exception:  # noqa: BLE001
            pass
    try:
        _main(argv)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        if frozen:
            print(f"\nIBlabSeq could not start. Details were saved to {log_path}")
            if sys.platform == "win32" and sys.stdin is not None:
                try:
                    input("Press Enter to close this window.")
                except Exception:  # noqa: BLE001
                    pass
        sys.exit(1)


def _main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="iblabseq", description="IBlabSeq: analysis of processed sequencing data.")
    p.add_argument("--port", type=int, default=8501, help="port to serve on (default 8501, or the next free one)")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--version", action="version", version=f"IBlabSeq {__version__}")
    p.add_argument("--check-export", metavar="FOLDER",
                   help="write test figures in every export format to FOLDER and exit (checks an installation)")
    p.add_argument("--check-modules", action="store_true",
                   help="load every analysis page and its libraries, then exit (checks an installation)")
    # parse_known_args: macOS can pass extra arguments (e.g. -psn_0_12345) to apps opened from Finder.
    args, _unknown = p.parse_known_args(argv)
    if args.check_export:
        sys.exit(check_export(args.check_export))
    if args.check_modules:
        sys.exit(check_modules())
    from labseq import lifecycle

    lifecycle.remember_argv(argv)  # for Restart in the sidebar
    lifecycle.wait_for_previous()  # a restart: the old copy frees its port first, so the open tab reconnects

    if not args.no_browser:
        running = _already_running()
        if running:  # a second double-click: show the running app instead of starting another copy
            print(f"IBlabSeq is already running: {running}")
            _open(running)
            return
    port = _free_port(args.port)
    url = f"http://localhost:{port}"
    app = str(package_dir() / "gui" / "streamlit_app.py")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    print(f"IBlabSeq {__version__} is starting at {url}  (it stops by itself when you close its window)")
    print("The first start can take up to a minute. Your browser will open when it is ready.")
    if os.environ.get("LABSEQ_FETCH_EXAMPLES"):  # the launcher's "Include example data" switch
        threading.Thread(target=_fetch_examples, daemon=True).start()
    startup = None
    if not args.no_browser:
        _note_running(port)
        startup = _show_loading_page()
        if startup is None:  # no loading page: open the app itself once it answers
            threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
        threading.Thread(target=_stop_when_idle, daemon=True).start()

    from streamlit.web import cli as stcli

    if startup is not None:
        from labseq import loading

        startup.finish("Loading the web framework")
        pre = threading.Thread(target=loading.preload, args=(startup,), daemon=True)
        pre.start()
        threading.Thread(target=_finish_loading, args=(startup, url, pre), daemon=True).start()

    from labseq.settings import load as load_settings
    from labseq.style import DEFAULT_THEME

    theme = load_settings().get("theme", DEFAULT_THEME)

    sys.argv = [
        "streamlit", "run", app,
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true",  # we open the browser ourselves once the server answers
        "--server.showEmailPrompt=false",  # the first-run email prompt would block a double-clicked app
        "--server.maxUploadSize=1000000",
        "--browser.gatherUsageStats=false",
        f"--theme.base={'light' if theme == 'light' else 'dark'}",
        f"--theme.primaryColor={'#2f6fb0' if theme == 'light' else '#6aa5e6'}",
        "--client.toolbarMode=minimal",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
