"""Command-line launcher: ``labseq`` starts the app and opens it in the browser."""

from __future__ import annotations

import argparse
import os
import socket
import sys

from labseq import __version__
from labseq.paths import package_dir


def _free_port(preferred: int) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 50)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="labseq", description="LabSeq: analysis of processed sequencing data.")
    p.add_argument("--port", type=int, default=8501, help="port to serve on (default 8501, or the next free one)")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--version", action="version", version=f"labseq {__version__}")
    args = p.parse_args(argv)

    port = _free_port(args.port)
    app = str(package_dir() / "gui" / "streamlit_app.py")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    print(f"LabSeq {__version__} is starting at http://localhost:{port}  (close this window to quit)")

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", app,
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        f"--server.headless={'true' if args.no_browser else 'false'}",
        "--server.maxUploadSize=4000",
        "--browser.gatherUsageStats=false",
        "--theme.base=light",
        "--theme.primaryColor=#2f6fb0",
        "--client.toolbarMode=minimal",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
