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
_SEARCH: dict[str, dict[str, tuple[str, int, int]]] = {}  # token -> NAME -> (chrom, start, end), for igv.js search
_LOCK = threading.Lock()
_SERVER: ThreadingHTTPServer | None = None


class _Server(ThreadingHTTPServer):
    # igv.js opens many connections at once (every track, several byte ranges each). The default backlog of 5
    # makes macOS refuse the extra connections outright, which igv.js reports as "could not be reached".
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: fewer new connections per track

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
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self._serve(head=True)

    def do_GET(self) -> None:  # noqa: N802
        self._serve(head=False)

    def _search(self) -> None:
        """igv.js search service: /s/<token>?q=NAME -> {"chromosome", "start", "end"} (0-based) or []."""
        import json
        from urllib.parse import parse_qs, urlparse

        u = urlparse(self.path)
        index = _SEARCH.get(u.path.split("/")[2] if u.path.count("/") >= 2 else "", {})
        q = unquote(parse_qs(u.query).get("q", [""])[0]).strip().upper()
        hit = index.get(q)
        body = json.dumps({"chromosome": hit[0], "start": hit[1], "end": hit[2], "gene": q} if hit else []).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _serve(self, head: bool) -> None:
        if self.path.startswith("/s/"):
            self._search()
            return
        parts = self.path.split("?")[0].split("/")
        token = parts[2] if len(parts) > 3 and parts[1] == "f" else ""
        path = _FILES.get(token)
        if path is None or not path.is_file():
            self.send_response(404)
            self._cors()
            self.send_header("Content-Length", "0")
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
                self.send_header("Content-Length", "0")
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
            srv = _Server(("127.0.0.1", int(os.environ.get("LABSEQ_FILE_PORT", "0"))), _Handler)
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


def search_url(index: dict[str, tuple[str, int, int]]) -> str:
    """A local search service for igv.js over ``index`` (NAME -> chrom, 0-based start, end). igv.js replaces
    $FEATURE$ with what was typed (upper case). Answers instantly and works offline, unlike igv.js's default
    web service (which waits for a time-out when there is no internet)."""
    idx = {str(k).upper(): v for k, v in index.items()}
    token = hashlib.sha1(repr(sorted(idx.items())[:50]).encode() + str(len(idx)).encode()).hexdigest()[:24]
    _SEARCH[token] = idx
    srv = _start()
    return f"http://127.0.0.1:{srv.server_address[1]}/s/{token}?q=$FEATURE$"


def path_of(address: str) -> Path | None:
    """The file behind an address made by :func:`url` (None for other addresses)."""
    parts = unquote(address).split("/")
    return _FILES.get(parts[4]) if len(parts) > 5 and parts[3] == "f" else None
