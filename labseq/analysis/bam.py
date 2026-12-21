"""A small, dependency-free reader for indexed, coordinate-sorted BAM files (enough for read ends in a region:
TF footprints, coverage checks). Pure Python so it works the same in the Windows, Mac and Linux builds."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

_CONSUMES_REF = {0, 2, 3, 7, 8}  # M D N = X


class BamError(ValueError):
    pass


def index_path(path: str | Path) -> Path | None:
    p = Path(path)
    for cand in (Path(str(p) + ".bai"), p.with_suffix(".bai"), Path(str(p) + ".csi")):
        if cand.exists() and cand.suffix == ".bai":
            return cand
    return None


class Bam:
    """Open a BAM with its .bai index. ``ends(chrom, start, end)`` gives the 5' ends of reads (Tn5 cut sites)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        bai = index_path(self.path)
        if bai is None:
            raise BamError(f"{self.path.name} has no index (.bai) next to it: index it with 'samtools index'.")
        self._f = open(self.path, "rb")  # noqa: SIM115 - kept open for the reader's lifetime
        self.refs = self._header()
        self.ref_id = {n: i for i, (n, _) in enumerate(self.refs)}
        self._linear = self._read_bai(bai)

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # ---- BGZF
    def _block(self, coffset: int) -> tuple[bytes, int]:
        f = self._f
        f.seek(coffset)
        head = f.read(18)
        if len(head) < 18:
            return b"", coffset
        if head[:4] != b"\x1f\x8b\x08\x04":
            raise BamError(f"{self.path.name} is not a BGZF-compressed BAM file.")
        bsize = struct.unpack("<H", head[16:18])[0]
        rest = f.read(bsize - 17)
        data = zlib.decompress(rest[:-8], -15)
        return data, coffset + bsize + 1

    def _stream(self, voffset: int) -> Iterator[bytes]:
        coff, uoff = voffset >> 16, voffset & 0xFFFF
        first = True
        while True:
            data, nxt = self._block(coff)
            if not data:
                if nxt == coff:
                    return
            yield data[uoff:] if first else data
            first = False
            coff = nxt

    def _header(self) -> list[tuple[str, int]]:
        buf = bytearray()
        it = self._stream(0)
        while len(buf) < 12:
            buf += next(it)
        if bytes(buf[:4]) != b"BAM\x01":
            raise BamError(f"{self.path.name} is not a BAM file.")
        l_text = struct.unpack("<i", buf[4:8])[0]
        need = 8 + l_text + 4
        while len(buf) < need:
            buf += next(it)
        n_ref = struct.unpack("<i", buf[8 + l_text:need])[0]
        pos, refs = need, []
        for _ in range(n_ref):
            while len(buf) < pos + 4:
                buf += next(it)
            ln = struct.unpack("<i", buf[pos:pos + 4])[0]
            while len(buf) < pos + 8 + ln:
                buf += next(it)
            name = bytes(buf[pos + 4:pos + 4 + ln - 1]).decode()
            size = struct.unpack("<i", buf[pos + 4 + ln:pos + 8 + ln])[0]
            refs.append((name, size))
            pos += 8 + ln
        return refs

    @staticmethod
    def _read_bai(bai: Path) -> list[np.ndarray]:
        b = bai.read_bytes()
        if b[:4] != b"BAI\x01":
            raise BamError(f"{bai.name} is not a BAM index.")
        n_ref = struct.unpack_from("<i", b, 4)[0]
        p, linear = 8, []
        for _ in range(n_ref):
            n_bin = struct.unpack_from("<i", b, p)[0]
            p += 4
            for _ in range(n_bin):
                _bin, n_chunk = struct.unpack_from("<Ii", b, p)
                p += 8 + 16 * n_chunk
            n_intv = struct.unpack_from("<i", b, p)[0]
            p += 4
            linear.append(np.frombuffer(b, dtype="<u8", count=n_intv, offset=p).copy())
            p += 8 * n_intv
        return linear

    # ---- records
    def reads(self, chrom: str, start: int, end: int, min_mapq: int = 0, skip_flags: int = 0x704):
        """(start, end, is_reverse) of reads overlapping [start, end) on ``chrom`` (0-based, end-exclusive)."""
        for a, b, flag, _tlen in self.records(chrom, start, end, min_mapq, skip_flags):
            yield a, b, bool(flag & 0x10)

    def records(self, chrom: str, start: int, end: int, min_mapq: int = 0, skip_flags: int = 0x704):
        """(start, end, flag, template length) of reads overlapping [start, end) on ``chrom``."""
        rid = self.ref_id.get(chrom)
        if rid is None or rid >= len(self._linear) or not len(self._linear[rid]):
            return
        lin = self._linear[rid]
        w = min(start >> 14, len(lin) - 1)
        vo = int(lin[w])
        while vo == 0 and w > 0:  # empty windows hold 0: fall back to the previous one
            w -= 1
            vo = int(lin[w])
        buf = bytearray()
        it = self._stream(vo)
        pos = 0
        while True:
            while len(buf) - pos < 4:
                try:
                    buf = buf[pos:] + next(it)
                except StopIteration:
                    return
                pos = 0
            size = struct.unpack_from("<i", buf, pos)[0]
            while len(buf) - pos < 4 + size:
                try:
                    buf = buf[pos:] + next(it)
                except StopIteration:
                    return
                pos = 0
            r = pos + 4
            ref, rpos, l_name, mapq, _bin, n_cig, flag, _l_seq, _nref, _npos, tlen = struct.unpack_from(
                "<iiBBHHHiiii", buf, r)
            pos = r + size
            if ref != rid:
                if ref > rid or ref < 0:
                    return
                continue
            if rpos >= end:
                return
            if flag & skip_flags or mapq < min_mapq:
                continue
            cig = struct.unpack_from(f"<{n_cig}I", buf, r + 32 + l_name)
            rlen = sum(c >> 4 for c in cig if (c & 0xF) in _CONSUMES_REF) or 1
            if rpos + rlen <= start:
                continue
            yield rpos, rpos + rlen, flag, tlen


    def alignments(self, chrom: str, start: int, end: int, min_mapq: int = 0, skip_flags: int = 0x704,
                   max_reads: int = 100_000):
        """Full records overlapping [start, end): dicts with name, pos, end, flag, mapq, cigar [(op, len)],
        seq (str) and tags (dict; Z/i/B arrays decoded)."""
        rid = self.ref_id.get(chrom)
        if rid is None or rid >= len(self._linear) or not len(self._linear[rid]):
            return
        lin = self._linear[rid]
        w = min(start >> 14, len(lin) - 1)
        vo = int(lin[w])
        while vo == 0 and w > 0:
            w -= 1
            vo = int(lin[w])
        it = self._stream(vo)
        buf, pos, n_out = bytearray(), 0, 0
        while n_out < max_reads:
            while len(buf) - pos < 4:
                try:
                    buf = buf[pos:] + next(it)
                except StopIteration:
                    return
                pos = 0
            size = struct.unpack_from("<i", buf, pos)[0]
            while len(buf) - pos < 4 + size:
                try:
                    buf = buf[pos:] + next(it)
                except StopIteration:
                    return
                pos = 0
            r = pos + 4
            rec = bytes(buf[r:r + size])
            pos = r + size
            ref, rpos, l_name, mapq, _bin, n_cig, flag, l_seq = struct.unpack_from("<iiBBHHHi", rec, 0)
            if ref != rid:
                if ref > rid or ref < 0:
                    return
                continue
            if rpos >= end:
                return
            if flag & skip_flags or mapq < min_mapq:
                continue
            o = 32
            name = rec[o:o + l_name - 1].decode(errors="replace")
            o += l_name
            cig = [(c & 0xF, c >> 4) for c in struct.unpack_from(f"<{n_cig}I", rec, o)]
            o += 4 * n_cig
            rlen = sum(n for op, n in cig if op in _CONSUMES_REF) or 1
            if rpos + rlen <= start:
                continue
            packed = rec[o:o + (l_seq + 1) // 2]
            seq = "".join("=ACMGRSVTWYHKDBN"[b >> 4] + "=ACMGRSVTWYHKDBN"[b & 0xF] for b in packed)[:l_seq]
            o += (l_seq + 1) // 2 + l_seq  # sequence and qualities
            n_out += 1
            yield {"name": name, "pos": rpos, "end": rpos + rlen, "flag": flag, "mapq": mapq, "cigar": cig,
                   "seq": seq, "tags": _tags(rec, o)}


_TAG_FMT = {"c": "b", "C": "B", "s": "h", "S": "H", "i": "i", "I": "I", "f": "f"}


def _tags(rec: bytes, o: int) -> dict:
    out = {}
    n = len(rec)
    while o + 3 <= n:
        tag = rec[o:o + 2].decode()
        t = chr(rec[o + 2])
        o += 3
        if t == "A":
            out[tag] = chr(rec[o])
            o += 1
        elif t in _TAG_FMT:
            f = "<" + _TAG_FMT[t]
            out[tag] = struct.unpack_from(f, rec, o)[0]
            o += struct.calcsize(f)
        elif t in "ZH":
            e = rec.index(b"\0", o)
            out[tag] = rec[o:e].decode(errors="replace")
            o = e + 1
        elif t == "B":
            sub = chr(rec[o])
            cnt = struct.unpack_from("<i", rec, o + 1)[0]
            f = "<" + _TAG_FMT[sub] * cnt
            out[tag] = list(struct.unpack_from(f, rec, o + 5))
            o += 5 + struct.calcsize(f)
        else:
            break
    return out


def cut_sites(bam: Bam, chrom: str, start: int, end: int, shift: bool = True) -> np.ndarray:
    """Tn5 insertion positions in [start, end): read 5' ends, shifted +4 / -5 bp (Buenrostro et al. 2013)."""
    out = []
    for a, b, rev in bam.reads(chrom, start - 200, end + 200):
        p = (b - 1 - (5 if shift else 0)) if rev else (a + (4 if shift else 0))
        if start <= p < end:
            out.append(p)
    return np.asarray(out, dtype=np.int64)


def footprint(bams: dict[str, str], sites, flank: int = 100, max_sites: int = 3000, progress=None):
    """Average insertions per bp around motif sites (``sites``: chrom, start, end), per BAM, normalised to the
    outer 20 bp on each side. Returns name -> Series indexed by distance from the motif centre."""
    import pandas as pd

    sites = sites.head(max_sites)
    out = {}
    for i, (name, path) in enumerate(bams.items()):
        prof = np.zeros(2 * flank + 1)
        with Bam(path) as bam:
            for j, r in enumerate(sites.itertuples(index=False)):
                c = (int(r.start) + int(r.end)) // 2
                cs = cut_sites(bam, str(r.chrom), c - flank, c + flank + 1)
                np.add.at(prof, cs - (c - flank), 1)
                if progress and j % 200 == 0:
                    progress((i + j / max(len(sites), 1)) / len(bams), f"{name}: {j:,} of {len(sites):,} sites")
        prof /= max(len(sites), 1)
        flanks = np.r_[prof[:20], prof[-20:]].mean()
        out[name] = pd.Series(prof / flanks if flanks > 0 else prof, index=np.arange(-flank, flank + 1))
    return out


def fragment_sizes(path: str | Path, max_pairs: int = 300_000, max_len: int = 2000, n_windows: int = 60,
                   window: int = 2_000_000, min_mapq: int = 10) -> pd.Series:
    """Fragment-length histogram of a paired-end, indexed BAM (Picard CollectInsertSizeMetrics-like).

    Samples ``n_windows`` windows spread over the chromosomes (in proportion to their length) and counts the
    template length of properly paired first mates (one count per pair) until ``max_pairs``. Index = length (bp),
    values = number of pairs. Raises ValueError for single-end data."""
    counts = np.zeros(max_len + 1, dtype=np.int64)
    seen = paired = 0
    with Bam(path) as b:
        refs = [(c, ln) for c, ln in b.refs if ln > 0 and not c.lower().startswith(("chrun", "un", "chrm", "mt"))
                and "_" not in c] or [(c, ln) for c, ln in b.refs if ln > 0]
        total = sum(ln for _c, ln in refs) or 1
        for c, ln in refs:
            k = max(1, round(n_windows * ln / total))
            starts = np.linspace(0, max(0, ln - window), k).astype(int)
            done_to = 0
            for st_ in starts:
                lo, hi = max(int(st_), done_to), int(st_) + window
                if lo >= hi:
                    continue
                done_to = hi
                for a, _b, flag, tlen in b.records(c, lo, hi, min_mapq, 0x904):
                    if a < lo:  # started in the previous window: counted there
                        continue
                    seen += 1
                    if not flag & 0x1:
                        continue
                    paired += 1
                    if flag & 0x2 and flag & 0x40 and 0 < abs(tlen) <= max_len:
                        counts[abs(tlen)] += 1
                    if counts.sum() >= max_pairs:
                        break
                if counts.sum() >= max_pairs:
                    break
            if counts.sum() >= max_pairs:
                break
    if seen and paired == 0:
        raise ValueError("These BAM files hold single-end reads, which have no fragment length.")
    if counts.sum() == 0:
        raise ValueError("No properly paired reads were found in the BAM file.")
    s = pd.Series(counts, index=pd.RangeIndex(0, max_len + 1, name="length"), name="pairs")
    return s[s.index > 0]
