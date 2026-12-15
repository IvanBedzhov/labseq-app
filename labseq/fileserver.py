"""A tiny local web server that hands files to the genome browser (igv.js) with byte ranges, so igv.js reads
bigWig, BAM, FASTA and annotation files directly: the whole genome is browsable and nothing is copied.

Only files registered by the app are served, under unguessable addresses, and only on this computer
(127.0.0.1)."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

_FILES: dict[str, Path] = {}
_LOCK = threading.Lock()
_SERVER: ThreadingHTTPServer | None = None


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet
        pass

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")

    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server API
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(head=True)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(head=False)

    def _serve(self, head: bool) -> None:
        parts = self.path.split("?")[0].split("/")
        token = parts[2] if len(parts) > 3 and parts[1] == "f" else ""
        path = _FILES.get(token)
        if path is None or not path.is_file():
            self.send_response(404)
            self._cors()
            self.end_headers()
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start = int(a)
                end = min(int(b), size - 1) if b else size - 1
            elif b:  # suffix range
                start = max(0, size - int(b))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self._cors()
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        n = end - start + 1
        self.send_header("Content-Length", str(n))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Cache-Control", "no-cache")
        self._cors()
        self.end_headers()
        if head:
            return
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = n
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _start() -> ThreadingHTTPServer:
    global _SERVER
    with _LOCK:
        if _SERVER is None:
            srv = ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("LABSEQ_FILE_PORT", "0"))), _Handler)
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True, name="iblabseq-files").start()
            _SERVER = srv
    return _SERVER


def url(path: str | Path) -> str:
    """Address under which igv.js can read ``path`` (registered on first use)."""
    p = Path(path).expanduser().resolve()
    st = p.stat()
    token = hashlib.sha1(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:24]
    _FILES[token] = p
    srv = _start()
    return f"http://127.0.0.1:{srv.server_address[1]}/f/{token}/{quote(p.name)}"


def path_of(address: str) -> Path | None:
    """The file behind an address made by :func:`url` (None for other addresses)."""
    parts = unquote(address).split("/")
    return _FILES.get(parts[4]) if len(parts) > 5 and parts[3] == "f" else None
