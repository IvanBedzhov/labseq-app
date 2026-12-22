"""Read the lazy-load databases (.rdx / .rdb) of installed R packages without R (needs the ``rdata`` package)."""

from __future__ import annotations

import bz2
import lzma
import struct
import zlib
from pathlib import Path

import rdata


def _unpack(b: bytes) -> bytes:
    kind = b[4:5]  # 4 bytes length, then the compression type (none: plain zlib)
    if kind == b"2":
        return bz2.decompress(b[5:])
    if kind == b"Z":
        return lzma.decompress(b[5:], format=lzma.FORMAT_RAW,
                               filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 26}])
    if kind == b"0":
        return b[5:]
    assert struct.unpack(">I", b[:4])[0]
    return zlib.decompress(b[4:])


def _convert(raw: bytes):
    return rdata.conversion.convert(rdata.parser.parse_data(raw))


def load(stem: str | Path, name: str):
    """Object ``name`` of the database ``stem``.rdx / ``stem``.rdb."""
    stem = Path(stem)
    index = _convert(zlib.decompress(stem.with_suffix(".rdx").read_bytes(), 47))
    off, n = (int(x) for x in index["variables"][name])
    return _convert(_unpack(stem.with_suffix(".rdb").read_bytes()[off:off + n]))
