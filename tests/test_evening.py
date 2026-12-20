"""Tests for the 2026-12-16 evening list: SSL context, batch check, fragment sizes from BAM, integrate fixes."""
from __future__ import annotations

import struct
import zlib

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ helpers: a tiny BAM + BAI
def _bgzf(data: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    cdata = c.compress(data) + c.flush()
    bsize = 18 + len(cdata) + 8 - 1
    head = b"\x1f\x8b\x08\x04" + b"\0\0\0\0" + b"\0\xff" + struct.pack("<H", 6) + b"BC" + struct.pack("<HH", 2, bsize)
    return head + cdata + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))


def _record(ref: int, pos: int, flag: int, tlen: int, name: bytes = b"r", rlen: int = 50) -> bytes:
    name = name + b"\0"
    body = struct.pack("<iiBBHHHiiii", ref, pos, len(name), 60, 0, 1, flag, 0, ref, pos + max(tlen, 0), tlen)
    body += name + struct.pack("<I", rlen << 4)  # one cigar op: rlen M
    return struct.pack("<i", len(body)) + body


def write_bam(path, records, chrom="chr1", length=100_000) -> None:
    text = b""
    head = b"BAM\x01" + struct.pack("<i", len(text)) + text + struct.pack("<i", 1)
    nm = chrom.encode() + b"\0"
    head += struct.pack("<i", len(nm)) + nm + struct.pack("<i", length)
    b1 = _bgzf(head)
    b2 = _bgzf(b"".join(records))
    eof = _bgzf(b"")
    path.write_bytes(b1 + b2 + eof)
    n_intv = length // 16384 + 1
    vo = len(b1) << 16
    bai = b"BAI\x01" + struct.pack("<i", 1) + struct.pack("<i", 0) + struct.pack("<i", n_intv)
    bai += struct.pack(f"<{n_intv}Q", *([vo] * n_intv))
    (path.parent / (path.name + ".bai")).write_bytes(bai)


def test_fragment_sizes_from_bam(tmp_path):
    from labseq.analysis import bam

    rng = np.random.default_rng(1)
    recs = []
    lens = np.concatenate([rng.integers(60, 120, 300), rng.integers(180, 240, 150)])
    for i, ln in enumerate(sorted(rng.integers(0, 90_000, len(lens)))):
        t = int(lens[i])
        recs.append(_record(0, int(ln), 0x1 | 0x2 | 0x40, t, f"p{i}".encode()))
        recs.append(_record(0, int(ln), 0x1 | 0x2 | 0x80, -t, f"p{i}".encode()))
    recs.sort(key=lambda r: struct.unpack_from("<i", r, 8)[0])
    p = tmp_path / "s.bam"
    write_bam(p, recs)
    h = bam.fragment_sizes(p, n_windows=3, window=50_000)
    assert h.sum() == len(lens)  # one count per pair (first mates only)
    assert h.loc[60:120].sum() == 300


def test_fragment_sizes_single_end(tmp_path):
    import pytest

    from labseq.analysis import bam

    p = tmp_path / "se.bam"
    write_bam(p, [_record(0, 100 + i, 0, 0, f"r{i}".encode()) for i in range(20)])
    with pytest.raises(ValueError, match="single-end"):
        bam.fragment_sizes(p)


# ------------------------------------------------------------------ SSL
def test_certifi_context_has_roots():
    from labseq import net

    ctx = net.context()
    assert ctx.cert_store_stats()["x509_ca"] > 50
    assert net.ca_file()


def test_all_urlopen_calls_use_the_certifi_context():
    """Every urllib download in the package goes through labseq.net (the packaged app has no system CA store)."""
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1] / "labseq"
    bad = []
    for f in root.rglob("*.py"):
        if f.name == "net.py":
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if re.search(r"urllib\.request\.urlopen|(?<![\w.])urlopen\(", line) and "net.urlopen" not in line \
                    and "_stcore/health" not in line:  # local health check over http
                bad.append(f"{f.relative_to(root)}:{i}")
    assert not bad, bad


# ------------------------------------------------------------------ batch check
def _batchy(confounded=False, strength=2.0):
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"run": list("aabbaabb"), "group": list("xxyyxxyy") if confounded else list("xyxyxyxy")},
                     index=[f"s{i}" for i in range(8)])
    v = pd.DataFrame(rng.normal(size=(400, 8)), columns=s.index)
    v.loc[:, (s.run == "b").to_numpy()] += rng.normal(size=(400, 1)) * strength
    return v, s


def test_batch_check_verdicts():
    from labseq.analysis import batch as B

    v, s = _batchy()
    c = B.check_batch(v, s, "run", "group")
    assert c.verdict == "combat" and c.summary["run"] > 0.4 and c.confounding < 0.1
    v0, s0 = _batchy(strength=0.0)
    assert B.check_batch(v0, s0, "run", "group").verdict in ("not needed", "covariate")
    vc, sc = _batchy(confounded=True)
    assert B.check_batch(vc, sc, "run", "group").verdict == "confounded"


# ------------------------------------------------------------------ integrate
def test_tf_edges_duplicate_motif_columns():
    """Several matrices per TF give repeated column names; that crashed the TF network ("1-dimensional")."""
    from labseq.analysis import integrate as IG

    hits = pd.DataFrame([[True, False, True], [False, True, False]], index=["p1", "p2"],
                        columns=["SOX9", "SOX9", "GATA4"])
    links = pd.DataFrame({"peak": ["p1", "p2"], "sym": ["ALB", "AFP"]})
    rna = pd.DataFrame({"gene_name": ["Alb", "Afp"], "log2FoldChange": [3.0, -2.0], "padj": [1e-5, 1e-4]},
                       index=["g1", "g2"])
    e = IG.tf_edges(hits, links, rna)
    assert set(map(tuple, e[["tf", "gene"]].to_numpy())) == {("SOX9", "Alb"), ("SOX9", "Afp"), ("GATA4", "Alb")}


# ------------------------------------------------------------------ genome-browser file server
def test_fileserver_many_parallel_requests(tmp_path):
    """igv.js opens many connections at once; none may be refused (macOS refused them with a backlog of 5)."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from labseq import fileserver as FS

    f = tmp_path / "peaks.bed"
    f.write_text("".join(f"chr11\t{i * 100}\t{i * 100 + 50}\tp{i}\n" for i in range(2000)))
    url = FS.url(f)

    def get(i):
        req = urllib.request.Request(url, headers={"Range": f"bytes={i}-{i + 99}"} if i % 2 else {})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, len(r.read()), r.headers.get("Access-Control-Allow-Origin")

    with ThreadPoolExecutor(64) as ex:
        res = list(ex.map(get, range(200)))
    assert all(s in (200, 206) and c == "*" for s, _n, c in res)
    assert {n for s, n, _c in res if s == 206} == {100}
    assert {n for s, n, _c in res if s == 200} == {f.stat().st_size}


def test_single_instance_and_idle_stop(tmp_path, monkeypatch):
    """A second start shows the running app; the desktop app stops itself when no tab is open."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from labseq import cli

    monkeypatch.setenv("LABSEQ_HOME", str(tmp_path))
    assert cli._already_running() is None  # no file
    cli._note_running(1)
    assert cli._already_running() is None  # nothing answers on that port

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "running.json").write_text(json.dumps({"pid": 1, "port": srv.server_port}))
        assert cli._already_running() == f"http://localhost:{srv.server_port}"
    finally:
        srv.shutdown()

    # idle stop: no runtime -> counts as busy (never stops); with 0 sessions it exits
    class FakeMgr:
        def num_active_sessions(self):
            return 0

    class FakeRuntime:
        _session_mgr = FakeMgr()

        @classmethod
        def exists(cls):
            return True

        @classmethod
        def instance(cls):
            return cls

    import streamlit.runtime as rt

    monkeypatch.setattr(rt, "Runtime", FakeRuntime)
    exited = []

    def fake_exit(code):
        exited.append(code)
        raise SystemExit

    monkeypatch.setattr(cli.os, "_exit", fake_exit)
    try:
        cli._stop_when_idle(minutes=0, poll=0.01)
    except SystemExit:
        pass
    assert exited == [0]
    assert not (tmp_path / "running.json").exists()


def test_stops_soon_after_the_window_closes(monkeypatch, tmp_path):
    """Once a window was open, closing it stops the app after a short grace (not 30 minutes)."""
    from labseq import cli

    monkeypatch.setattr(cli, "_running_file", lambda: tmp_path / "running.json")
    counts = iter([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    class Mgr:
        @staticmethod
        def num_active_sessions():
            return next(counts, 0)

    class FakeRuntime:
        _session_mgr = Mgr

        @classmethod
        def exists(cls):
            return True

        @classmethod
        def instance(cls):
            return cls

    import streamlit.runtime as rt

    monkeypatch.setattr(rt, "Runtime", FakeRuntime)
    exited = []

    def fake_exit(code):
        exited.append(code)
        raise SystemExit

    monkeypatch.setattr(cli.os, "_exit", fake_exit)
    try:
        cli._stop_when_idle(minutes=30, poll=0.01, grace=0.03)
    except SystemExit:
        pass
    assert exited == [0]
