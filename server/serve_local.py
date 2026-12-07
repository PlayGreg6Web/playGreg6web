#!/usr/bin/env python3
"""Local dev & asset-streaming HTTP server for playgta6web.

- Serves `web/` at `/` and `--data` (default `local-data/`) at `/data/`.
- Serves `GTA6_GAME_DIR` (when configured) at `/game/` for local game & splash assets.
- Serves `local-data/shaders/` at `/shaders/` and `work/recomp_build/` at `/boot/`
  (boot allowlisted to `.pgim`/`.json`/`.wasm`/`.js` only).
- Serves sanitized JSON readiness diagnostics at `/api/status` (including staged
  `/dist/*.wasm` side-module discovery).
- Optionally enables `POST /__pg6_dump/<relpath>` (with `?append=1`) when started with
  `--allow-dump-dir <dir>` to capture live Chrome Wasm64 pipeline dumps strictly inside
  the configured directory with traversal protection and per-file size caps.
- Sends Cross-Origin Isolation headers (COOP/COEP/CORP) required for SharedArrayBuffer.
- Uses HTTP/1.1 persistent keep-alive connections with large streaming buffers (1 MiB)
  and a bounded thread-safe read-only file-handle cache for `.rpf`/`.pack`/`.pgim`/`.wasm`.
- Supports HTTP `Range` (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`), `HEAD`,
  `OPTIONS`, `Cache-Control: no-cache`, deterministic strong `ETag`/`Last-Modified`,
  `If-Match` (`412`), `If-None-Match` (`304`), and `If-Range`.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
import errno
import http.client
import importlib.util
import io
import json
import mimetypes
import ntpath
import os
import posixpath
import re
import select
import socket
import stat
import sys
import tempfile
import threading
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import _SocketWriter
from typing import Any, Iterator
from urllib.parse import parse_qs, unquote, urlsplit


def _import_sibling_module(module_name: str) -> Any:
    """Import sibling module across package, sys.path, and standalone copy loads."""
    try:
        return __import__(f"{__package__}.{module_name}", fromlist=[module_name]) if __package__ else __import__(module_name)
    except ImportError:
        pass
    try:
        return __import__(module_name)
    except ImportError:
        pass
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    filename = f"{module_name}.py"
    candidates = [Path(__file__).resolve().with_name(filename)]
    if sys.argv and sys.argv[0]:
        try:
            argv_base = Path(sys.argv[0]).resolve()
            candidates.append(argv_base.parent.parent / "server" / filename)
            candidates.append(argv_base.parent / filename)
        except OSError:
            pass
    candidates.append(Path.cwd() / "server" / filename)

    for helper_path in candidates:
        if not helper_path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(module_name, helper_path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    raise ImportError(f"failed to load sibling module {candidates[0]}")


_range_cache = _import_sibling_module("range_stream_cache")
_range_batch = _import_sibling_module("range_batch_handler")

_EXTRA_CACHEABLE_SUFFIXES = (
    ".xvc",
    ".xvd",
    ".rpf7",
    ".rpf8",
    ".wgpk",
    ".bin",
    ".dat",
    ".img",
    ".pak",
    ".srl",
    ".idx",
    ".xex",
    ".exe",
    ".dll",
    ".ydd",
    ".ydr",
    ".ytd",
    ".yft",
    ".ymap",
    ".ytyp",
    ".ybn",
    ".ymt",
    ".ycd",
    ".ynd",
    ".ynv",
    ".ymf",
)
CACHEABLE_IMMUTABLE_SUFFIXES = _range_cache.CACHEABLE_IMMUTABLE_SUFFIXES + tuple(
    suffix
    for suffix in _EXTRA_CACHEABLE_SUFFIXES
    if suffix not in _range_cache.CACHEABLE_IMMUTABLE_SUFFIXES
)
DEFAULT_FILE_HANDLE_CACHE_SIZE = 128  # Avoid LRU thrash across 64-128 streamed 3D-world archives
DEFAULT_CONCURRENT_FD_POOL_SIZE = _range_cache.DEFAULT_CONCURRENT_FD_POOL_SIZE
DEFAULT_MAX_TOTAL_OPEN_FDS = 384  # Global FD budget safely below default Windows 512 UCRT stdio cap
DEFAULT_THREAD_LOCAL_FD_CACHE_SIZE = 16  # Per-worker bounded LRU for non-suffixed 206 Range assets
DEFAULT_CONN_PATH_CACHE_SIZE = 64  # Per-connection zero-lock resolved-path cache bound
DEFAULT_CONN_BORROWED_HANDLES_MAX = _range_cache.DEFAULT_CONN_BORROWED_HANDLES_MAX
IMMUTABLE_STAT_TTL_SECONDS = _range_cache.IMMUTABLE_STAT_TTL_SECONDS
DEFAULT_RESOLVED_PATH_CACHE_SIZE = _range_cache.DEFAULT_RESOLVED_PATH_CACHE_SIZE
SOCKET_SNDBUF_BYTES = _range_cache.SOCKET_SNDBUF_BYTES
SOCKET_RCVBUF_BYTES = 256 * 1024  # 256 KiB TCP receive buffer hint for keep-alive Range bursts
CachedFileStat = _range_cache.CachedFileStat
RANGE_BATCH_URL = _range_batch.RANGE_BATCH_URL
RANGE_BATCH_MAGIC = _range_batch.RANGE_BATCH_MAGIC
MAX_BATCH_RANGES = _range_batch.MAX_BATCH_RANGES
FastHTTPHeaders = _range_cache.FastHTTPHeaders
ReadOnlyFileHandleCache = _range_cache.ReadOnlyFileHandleCache
_ResolvedPathCache = _range_cache.ResolvedPathCache
_BorrowedFileReader = _range_cache._BorrowedFileReader
_CachedFileHandle = _range_cache._CachedFileHandle
_HAS_PREAD = _range_cache._HAS_PREAD
_HAS_PREADV = _range_cache._HAS_PREADV
_ORIG_BORROWED_READ_AT = _range_cache._ORIG_BORROWED_READ_AT
_ORIG_OS_READ = _range_cache._ORIG_OS_READ
_open_readonly_fd = _range_cache._open_readonly_fd
_close_fd_safely = _range_cache._close_fd_safely
_get_thread_stream_buffer = _range_cache.get_thread_stream_buffer
_cached_http_date_now = _range_cache.cached_http_date_now
_cached_log_date_time_now = _range_cache.cached_log_date_time_now
_format_mtime_http_date = _range_cache.format_mtime_http_date
_get_cached_stat_metadata = _range_cache.get_cached_stat_metadata
_configure_socket_low_latency = _range_cache.configure_socket_low_latency
_parse_http_headers_fast = _range_cache.parse_http_headers_fast


def is_cacheable_file_path(path: Path) -> bool:
    """Return True for large immutable archive/asset suffixes eligible for FD caching."""
    return path.name.lower().endswith(CACHEABLE_IMMUTABLE_SUFFIXES)


_WINDOWS_MAXSTDIO_LOCK = threading.Lock()
_WINDOWS_MAXSTDIO_RAISED = False
_WINDOWS_MIN_MAXSTDIO = 2048


def _ensure_windows_maxstdio(min_fds: int = _WINDOWS_MIN_MAXSTDIO) -> int | None:
    """Best-effort raise of Windows UCRT `_setmaxstdio` so large archive FD pools never hit 512."""
    global _WINDOWS_MAXSTDIO_RAISED
    if os.name != "nt":
        return None
    if _WINDOWS_MAXSTDIO_RAISED:
        return None
    with _WINDOWS_MAXSTDIO_LOCK:
        if _WINDOWS_MAXSTDIO_RAISED:
            return None
        _WINDOWS_MAXSTDIO_RAISED = True
        try:
            ucrt = ctypes.CDLL("ucrtbase")
            ucrt._getmaxstdio.restype = ctypes.c_int
            ucrt._setmaxstdio.argtypes = [ctypes.c_int]
            ucrt._setmaxstdio.restype = ctypes.c_int
            current = int(ucrt._getmaxstdio())
            target = max(current, min(int(min_fds), 8192))
            if target > current:
                updated = int(ucrt._setmaxstdio(target))
                return updated if updated > 0 else current
            return current
        except (OSError, AttributeError, ValueError):
            return None


_THREAD_STREAM_VIEWS = threading.local()


def _get_thread_stream_buffer_and_view(chunk_bytes: int) -> tuple[bytearray, memoryview]:
    """Return a reusable per-thread `(bytearray, memoryview)` pair with zero per-request alloc."""
    buf = _get_thread_stream_buffer(chunk_bytes)
    cached_buf: bytearray | None = getattr(_THREAD_STREAM_VIEWS, "buf", None)
    cached_mv: memoryview | None = getattr(_THREAD_STREAM_VIEWS, "mv", None)
    if cached_buf is buf and cached_mv is not None:
        return buf, cached_mv
    mv = memoryview(buf)
    _THREAD_STREAM_VIEWS.buf = buf
    _THREAD_STREAM_VIEWS.mv = mv
    return buf, mv


_MAX_HEADER_LINE = getattr(http.client, "_MAXLINE", 65536)
_MAX_HEADERS = getattr(http.client, "_MAXHEADERS", 100)
_HOT_HEADER_BYTES_TO_STR: dict[bytes, str] = {
    b"range": "range",
    b"Range": "range",
    b"connection": "connection",
    b"Connection": "connection",
    b"if-match": "if-match",
    b"If-Match": "if-match",
    b"if-none-match": "if-none-match",
    b"If-None-Match": "if-none-match",
    b"if-modified-since": "if-modified-since",
    b"If-Modified-Since": "if-modified-since",
    b"if-range": "if-range",
    b"If-Range": "if-range",
    b"content-length": "content-length",
    b"Content-Length": "content-length",
    b"transfer-encoding": "transfer-encoding",
    b"Transfer-Encoding": "transfer-encoding",
    b"expect": "expect",
    b"Expect": "expect",
}
_HOT_HEADER_FIRST_BYTES = frozenset(k[0] for k in _HOT_HEADER_BYTES_TO_STR)
_HOT_HEADER_NAMES_STR = frozenset(_HOT_HEADER_BYTES_TO_STR.values())


class _LazyFastHTTPHeaders:
    """Zero-waste HTTP/1.1 header container decoding only hot Range/framing headers eagerly.

    Unused browser headers (`User-Agent`, `Sec-Fetch-*`, `Referer`, `Accept-*`, etc.) remain as
    unparsed raw byte slices unless explicitly requested, cutting per-request GIL overhead while
    preserving 100% `FastHTTPHeaders` / `http.client.HTTPMessage` read parity.
    """

    __slots__ = ("_hot", "_hot_multi", "_raw_lines", "_materialized")

    def __init__(
        self,
        hot: dict[str, str],
        hot_multi: dict[str, list[str]] | None,
        raw_lines: list[bytes],
    ) -> None:
        self._hot = hot
        self._hot_multi = hot_multi
        self._raw_lines = raw_lines
        self._materialized: Any | None = None

    def _materialize(self) -> Any:
        mat = self._materialized
        if mat is not None:
            return mat
        headers = FastHTTPHeaders()
        for line in self._raw_lines:
            colon = line.find(b":")
            if colon <= 0:
                continue
            name = line[:colon].decode("iso-8859-1")
            val = line[colon + 1 :].decode("iso-8859-1").strip(" \t\r\n")
            headers.add(name, val)
        self._materialized = headers
        return headers

    def get(self, name: str, failobj: Any = None) -> Any:
        mat = self._materialized
        if mat is not None:
            return mat.get(name, failobj)
        low = name.lower()
        if low in _HOT_HEADER_NAMES_STR:
            val = self._hot.get(low)
            return failobj if val is None else val
        return self._materialize().get(name, failobj)

    def get_combined(self, name: str) -> str | None:
        mat = self._materialized
        if mat is not None:
            return mat.get_combined(name)
        low = name.lower()
        if low in _HOT_HEADER_NAMES_STR:
            if self._hot_multi is not None:
                bucket = self._hot_multi.get(low)
                if bucket is not None:
                    return ", ".join(bucket)
            return self._hot.get(low)
        return self._materialize().get_combined(name)

    def get_all(self, name: str, failobj: Any = None) -> list[str] | Any:
        mat = self._materialized
        if mat is not None:
            return mat.get_all(name, failobj)
        low = name.lower()
        if low in _HOT_HEADER_NAMES_STR:
            if self._hot_multi is not None:
                bucket = self._hot_multi.get(low)
                if bucket is not None:
                    return list(bucket)
            val = self._hot.get(low)
            return [val] if val is not None else failobj
        return self._materialize().get_all(name, failobj)

    def __getitem__(self, name: str) -> str | None:
        return self.get(name)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        mat = self._materialized
        if mat is not None:
            return name in mat
        low = name.lower()
        if low in _HOT_HEADER_NAMES_STR:
            return low in self._hot
        return name in self._materialize()

    def __len__(self) -> int:
        return len(self._materialize())

    def __iter__(self) -> Iterator[str]:
        return iter(self._materialize())

    def keys(self) -> list[str]:
        return self._materialize().keys()

    def values(self) -> list[str]:
        return self._materialize().values()

    def items(self) -> list[tuple[str, str]]:
        return self._materialize().items()


def _parse_http_headers_buffered(
    fp: Any,
    *,
    message_class: type = http.client.HTTPMessage,
) -> _LazyFastHTTPHeaders | Any:
    """Single-shot buffered HTTP/1.1 header parser with exact fallback to `_parse_http_headers_fast`."""
    peek = getattr(fp, "peek", None)
    if peek is None:
        return _parse_http_headers_fast(fp, message_class=message_class)
    peeked = peek(1)
    if not peeked:
        return _LazyFastHTTPHeaders({}, None, [])
    if peeked[:2] == b"\r\n":
        fp.read(2)
        return _LazyFastHTTPHeaders({}, None, [])
    if peeked[0] in (10, 32, 9):
        return _parse_http_headers_fast(fp, message_class=message_class)
    end_idx = peeked.find(b"\r\n\r\n")
    if end_idx <= 0 or end_idx > _MAX_HEADER_LINE - 2:
        return _parse_http_headers_fast(fp, message_class=message_class)
    block = peeked[:end_idx]
    # Reject bare LF (mixed line endings or LF-only terminator) or obs-fold; fall back cleanly.
    crlf_count = block.count(b"\r\n")
    if block.count(b"\n") != crlf_count:
        return _parse_http_headers_fast(fp, message_class=message_class)
    if crlf_count + 1 > _MAX_HEADERS:
        return _parse_http_headers_fast(fp, message_class=message_class)

    lines = block.split(b"\r\n")
    hot: dict[str, str] = {}
    hot_multi: dict[str, list[str]] | None = None
    hot_lookup = _HOT_HEADER_BYTES_TO_STR.get
    hot_first = _HOT_HEADER_FIRST_BYTES
    for line in lines:
        if not line or line[0] in (32, 9):
            return _parse_http_headers_fast(fp, message_class=message_class)
        colon = line.find(b":")
        if colon <= 0:
            return _parse_http_headers_fast(fp, message_class=message_class)
        name_b = line[:colon]
        if b" " in name_b or b"\t" in name_b:
            return _parse_http_headers_fast(fp, message_class=message_class)
        if name_b[0] in hot_first and colon <= 17:
            hot_key = hot_lookup(name_b)
            if hot_key is None:
                hot_key = hot_lookup(name_b.lower())
            if hot_key is not None:
                val = line[colon + 1 :].decode("iso-8859-1").strip(" \t")
                existing = hot.get(hot_key)
                if existing is None:
                    hot[hot_key] = val
                else:
                    if hot_multi is None:
                        hot_multi = {hot_key: [existing, val]}
                    else:
                        bucket = hot_multi.get(hot_key)
                        if bucket is None:
                            hot_multi[hot_key] = [existing, val]
                        else:
                            bucket.append(val)

    # All header lines validated cleanly; consume the exact header block + CRLFCRLF terminator.
    fp.read(end_idx + 4)
    return _LazyFastHTTPHeaders(hot, hot_multi, lines)


class _ThreadLocalFDEntry:
    """Single read-only FD entry owned by one worker thread's bounded `ThreadLocalFileHandleCache`."""

    __slots__ = ("realpath", "identity", "fd", "fileio", "cursor", "in_use", "retired")

    def __init__(
        self,
        realpath: str,
        identity: tuple[int, int, int, int, int],
        fd: int,
        fileio: io.FileIO | None,
    ) -> None:
        self.realpath = realpath
        self.identity = identity
        self.fd = fd
        self.fileio = fileio
        self.cursor: int | None = 0
        self.in_use = 1
        self.retired = False

    def readinto_at(self, offset: int, mv: memoryview) -> int:
        if _HAS_PREAD and _HAS_PREADV:
            return int(os.preadv(self.fd, (mv,), offset))
        fio = self.fileio
        if fio is None:
            chunk = self.read_at(offset, len(mv))
            n = len(chunk)
            if n:
                mv[:n] = chunk
            return n
        if self.cursor != offset:
            os.lseek(self.fd, offset, os.SEEK_SET)
        try:
            n = fio.readinto(mv)
        except OSError:
            self.cursor = None
            raise
        n_int = int(n or 0)
        self.cursor = offset + n_int
        return n_int

    def read_at(self, offset: int, size: int) -> bytes:
        if _HAS_PREAD:
            return os.pread(self.fd, size, offset)
        if self.cursor != offset:
            os.lseek(self.fd, offset, os.SEEK_SET)
        try:
            chunk = os.read(self.fd, size)
        except OSError:
            self.cursor = None
            raise
        self.cursor = offset + len(chunk)
        return chunk


def _close_thread_local_entry_fds(
    fios: list[io.FileIO],
    fds: list[int],
) -> None:
    for fio in fios:
        try:
            fio.close()
        except OSError:
            pass
    for fd in fds:
        _close_fd_safely(fd)


class ThreadLocalFileHandleCache:
    """Per-worker-thread bounded LRU cache of open read-only FDs for HTTP 206 Range streaming.

    Eliminates repeated Windows `CreateFileW`/`CloseHandle` + Defender scan latency for any
    ranged file not covered by the global archive suffix table, while keeping strict
    `(realpath, file_identity)` freshness validation and deterministic zero-leak cleanup on
    eviction, worker exit, dump writes, and server shutdown.
    """

    __slots__ = (
        "_max_entries",
        "_lock",
        "_entries",
        "_mru_key",
        "_closed",
        "_hits",
        "_misses",
        "_evictions",
        "_invalidations",
        "_open_handles",
    )

    def __init__(self, max_entries: int = DEFAULT_THREAD_LOCAL_FD_CACHE_SIZE) -> None:
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _ThreadLocalFDEntry] = OrderedDict()
        self._mru_key: str | None = None
        self._closed = False
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._invalidations = 0
        self._open_handles = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _retire_locked(
        self,
        entry: _ThreadLocalFDEntry,
        fios: list[io.FileIO],
        fds: list[int],
    ) -> None:
        entry.retired = True
        if entry.in_use <= 0 and entry.fd >= 0:
            if entry.fileio is not None:
                fios.append(entry.fileio)
                entry.fileio = None
            fds.append(entry.fd)
            entry.fd = -1
            self._open_handles -= 1

    def acquire(
        self,
        path: Path,
        st: os.stat_result,
        *,
        realpath: str | None = None,
    ) -> _ThreadLocalFDEntry | None:
        if self._max_entries <= 0:
            return None
        if realpath is None:
            try:
                realpath = os.path.realpath(path)
            except OSError:
                return None
        expected_identity = _range_cache.file_identity(st)
        stale_fios: list[io.FileIO] = []
        stale_fds: list[int] = []

        with self._lock:
            if self._closed:
                return None
            existing = self._entries.get(realpath)
            if existing is not None:
                if existing.identity == expected_identity and existing.fd >= 0 and not existing.retired:
                    if self._mru_key != realpath:
                        self._entries.move_to_end(realpath)
                        self._mru_key = realpath
                    existing.in_use += 1
                    self._hits += 1
                    return existing
                self._entries.pop(realpath, None)
                if self._mru_key == realpath:
                    self._mru_key = None
                self._invalidations += 1
                self._retire_locked(existing, stale_fios, stale_fds)

        if stale_fios or stale_fds:
            _close_thread_local_entry_fds(stale_fios, stale_fds)

        try:
            fd = _open_readonly_fd(path)
        except OSError:
            return None
        try:
            fstat = os.fstat(fd)
        except OSError:
            _close_fd_safely(fd)
            return None
        if not stat.S_ISREG(fstat.st_mode) or _range_cache.file_identity(fstat) != expected_identity:
            _close_fd_safely(fd)
            return None
        try:
            fio: io.FileIO | None = io.FileIO(fd, "rb", closefd=False)
        except OSError:
            fio = None

        fios_to_close: list[io.FileIO] = []
        fds_to_close: list[int] = []
        entry: _ThreadLocalFDEntry | None = None
        with self._lock:
            if self._closed:
                if fio is not None:
                    fios_to_close.append(fio)
                fds_to_close.append(fd)
            else:
                prev = self._entries.pop(realpath, None)
                if prev is not None:
                    self._invalidations += 1
                    self._retire_locked(prev, fios_to_close, fds_to_close)
                entry = _ThreadLocalFDEntry(realpath, expected_identity, fd, fio)
                self._entries[realpath] = entry
                self._mru_key = realpath
                self._open_handles += 1
                self._misses += 1
                while len(self._entries) > self._max_entries:
                    ev_key, evicted = self._entries.popitem(last=False)
                    if ev_key == self._mru_key:
                        self._mru_key = None
                    self._evictions += 1
                    self._retire_locked(evicted, fios_to_close, fds_to_close)

        if fios_to_close or fds_to_close:
            _close_thread_local_entry_fds(fios_to_close, fds_to_close)
        return entry

    def release(self, entry: _ThreadLocalFDEntry) -> None:
        fios: list[io.FileIO] = []
        fds: list[int] = []
        with self._lock:
            entry.in_use -= 1
            if entry.retired and entry.in_use <= 0 and entry.fd >= 0:
                if entry.fileio is not None:
                    fios.append(entry.fileio)
                    entry.fileio = None
                fds.append(entry.fd)
                entry.fd = -1
                self._open_handles -= 1
        if fios or fds:
            _close_thread_local_entry_fds(fios, fds)

    def invalidate(self, path: Path, *, realpath: str | None = None) -> None:
        if realpath is None:
            try:
                realpath = os.path.realpath(path)
            except OSError:
                return
        fios: list[io.FileIO] = []
        fds: list[int] = []
        with self._lock:
            existing = self._entries.pop(realpath, None)
            if self._mru_key == realpath:
                self._mru_key = None
            if existing is not None:
                self._invalidations += 1
                self._retire_locked(existing, fios, fds)
        if fios or fds:
            _close_thread_local_entry_fds(fios, fds)

    def invalidate_entry(self, entry: _ThreadLocalFDEntry) -> None:
        fios: list[io.FileIO] = []
        fds: list[int] = []
        with self._lock:
            if self._entries.get(entry.realpath) is entry:
                self._entries.pop(entry.realpath, None)
                if self._mru_key == entry.realpath:
                    self._mru_key = None
                self._invalidations += 1
            self._retire_locked(entry, fios, fds)
        if fios or fds:
            _close_thread_local_entry_fds(fios, fds)

    def close_all(self) -> None:
        fios: list[io.FileIO] = []
        fds: list[int] = []
        with self._lock:
            self._closed = True
            self._mru_key = None
            while self._entries:
                _, entry = self._entries.popitem(last=False)
                self._retire_locked(entry, fios, fds)
        if fios or fds:
            _close_thread_local_entry_fds(fios, fds)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
                "open_handles": self._open_handles,
            }


class _ThreadLocalFDRegistry:
    """Server-owned tracker for active worker-thread FD caches ensuring zero-leak shutdown."""

    __slots__ = ("_lock", "_caches", "_closed")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caches: set[ThreadLocalFileHandleCache] = set()
        self._closed = False

    def register(self, cache: ThreadLocalFileHandleCache) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._caches.add(cache)
            return True

    def unregister(self, cache: ThreadLocalFileHandleCache) -> None:
        with self._lock:
            self._caches.discard(cache)

    def invalidate(self, path: Path, *, realpath: str | None = None) -> None:
        if realpath is None:
            try:
                realpath = os.path.realpath(path)
            except OSError:
                return
        with self._lock:
            snapshot = list(self._caches)
        for cache in snapshot:
            cache.invalidate(path, realpath=realpath)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            snapshot = list(self._caches)
            self._caches.clear()
        for cache in snapshot:
            cache.close_all()

    def stats(self) -> dict[str, int]:
        with self._lock:
            snapshot = list(self._caches)
        totals = {
            "active_workers": len(snapshot),
            "entries": 0,
            "open_handles": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "invalidations": 0,
        }
        for cache in snapshot:
            st = cache.stats()
            totals["entries"] += st["entries"]
            totals["open_handles"] += st["open_handles"]
            totals["hits"] += st["hits"]
            totals["misses"] += st["misses"]
            totals["evictions"] += st["evictions"]
            totals["invalidations"] += st["invalidations"]
        return totals


if __name__ in ("serve_local", "server.serve_local"):
    _range_cache.bind_runtime_hooks(
        has_pread=lambda: _HAS_PREAD and _range_cache._HAS_PREAD,
        open_readonly_fd=lambda path: _open_readonly_fd(path),
    )

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$", re.IGNORECASE | re.ASCII)

BOOT_ALLOWED_SUFFIXES = (".pgim", ".json", ".wasm", ".js")
DEFAULT_INTERSTAGE_CACHE_SIZE = 16  # Bounded LRU cache for dynamically extracted .interstage.json bytes
INTERSTAGE_SIDECAR_SUFFIX = ".interstage.json"
REFLECT_SIDECAR_SUFFIX = ".reflect.json"
STAGE_REFLECTION_SCHEMA = "playgta6-stage-reflection"
STAGE_REFLECTION_INTERSTAGE_VERSION = 3
RUNTIME_WASM_NAME = "runtime.wasm"
PREFERRED_SHADER_PACK_NAMES = ("splash.wgsl.pack", "fallback.wgsl.pack")
SAFE_SIDE_MODULE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.wasm$", re.IGNORECASE)

DUMP_URL_PREFIX = "/__pg6_dump/"
DEFAULT_MAX_DUMP_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB default cap per dumped file
_DUMP_WRITE_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()

STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer for large full-file 200 OK reads
STREAM_CHUNK_SIZE = STREAM_CHUNK_BYTES  # Backwards-compatible alias
RANGE_STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer for 206 Partial Content (R11 P1.2)
SENDFILE_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB per POSIX os.sendfile syscall (64-bit safe)
DEFAULT_RANGE_LOG_INTERVAL_SECONDS = 1.0  # Rate-limit 206 Range access logs to prevent _LOG_LOCK stalls
MAX_METHOD_NOT_ALLOWED_DRAIN_BYTES = 65536  # Drain small bodies on 405 to prevent Windows RST races
KEEP_ALIVE_TIMEOUT = 30.0  # Idle socket timeout (seconds) for HTTP/1.1 keep-alive connections
ALLOWED_METHODS = "GET, HEAD, OPTIONS"
DUMP_ALLOWED_METHODS = "POST, OPTIONS"

_SENDFILE_FALLBACK_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EINVAL", None),
        getattr(errno, "ENOTSOCK", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "EAFNOSUPPORT", None),
        getattr(errno, "ESPIPE", None),
    )
    if code is not None
)

CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    TimeoutError,
)
_DISCONNECT_WINERRORS = frozenset({10038, 10053, 10054, 10057, 10058})
_DISCONNECT_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EPIPE", None),
        getattr(errno, "ECONNRESET", None),
        getattr(errno, "ECONNABORTED", None),
        getattr(errno, "ESHUTDOWN", None),
        getattr(errno, "ENOTCONN", None),
    )
    if code is not None
)


def _is_client_disconnect_error(exc: BaseException | None) -> bool:
    """Return True when `exc` represents a benign client socket disconnect/abort."""
    if exc is None:
        return False
    if isinstance(exc, CLIENT_DISCONNECT_ERRORS):
        return True
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if winerr in _DISCONNECT_WINERRORS:
            return True
        if exc.errno in _DISCONNECT_ERRNOS:
            return True
    return False


mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/json", ".json")


def _try_resolve_root(root: Path | None) -> Path | None:
    """Resolve an optional root directory path once, returning None on failure."""
    if root is None:
        return None
    try:
        return root.resolve()
    except OSError:
        return None


def _normalize_safe_relpath(rel_url_path: str) -> str | None:
    """Pure-Python lexical validation and normalization of a relative URL path."""
    if (
        rel_url_path
        and rel_url_path != "."
        and "%" not in rel_url_path
        and "\\" not in rel_url_path
        and "\x00" not in rel_url_path
        and ".." not in rel_url_path
        and "//" not in rel_url_path
        and rel_url_path[0] != "/"
        and rel_url_path[-1] != "/"
        and "/./" not in rel_url_path
        and not rel_url_path.startswith("./")
        and not rel_url_path.endswith("/.")
    ):
        return rel_url_path
    decoded = unquote(rel_url_path)
    if "\x00" in decoded:
        return None
    unslashed = decoded.replace("\\", "/")
    if ".." in unslashed.split("/"):
        return None
    normalized = posixpath.normpath("/" + unslashed).lstrip("/")
    if not normalized or normalized.startswith(".."):
        return None
    return normalized


def safe_resolve(
    root: Path,
    rel_url_path: str,
    *,
    root_resolved: Path | None = None,
) -> Path | None:
    """Resolve a URL path strictly inside `root`, rejecting traversal and external symlinks."""
    normalized = _normalize_safe_relpath(rel_url_path)
    if normalized is None:
        return None
    try:
        resolved_root = root_resolved if root_resolved is not None else root.resolve()
        candidate = (resolved_root / normalized).resolve()
        candidate.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    return candidate


def _is_u32_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 0xFFFFFFFF


def _normalize_interstage_params(raw_params: Any) -> list[dict[str, int]] | None:
    """Validate and normalize FSSM `vs_outputs` / `ps_inputs` arrays (#2085)."""
    if not isinstance(raw_params, list):
        return None
    normalized: list[dict[str, int]] = []
    for item in raw_params:
        if not isinstance(item, dict):
            return None
        semantic_reg = item.get("semantic_reg")
        location = item.get("location")
        if not (_is_u32_int(semantic_reg) and semantic_reg <= 0xFF and _is_u32_int(location)):
            return None
        rec: dict[str, int] = {
            "semantic_reg": semantic_reg,
            "location": location,
        }
        if "mask" in item and item["mask"] is not None:
            mask = item["mask"]
            if not (_is_u32_int(mask) and mask <= 0x0F):
                return None
            rec["mask"] = mask
        normalized.append(rec)
    return normalized


STALE_REFLECT_MIN_BYTES = 100_000
_INTERSTAGE_HEALTH_CACHE_LOCK = threading.Lock()
_INTERSTAGE_HEALTH_CACHE: OrderedDict[tuple[str, int, int], tuple[int | None, str | None]] = OrderedDict()
_INTERSTAGE_HEALTH_CACHE_MAX = 16


def _file_contains_interstage_markers(path: Path) -> bool:
    """Fast streaming scan for `"vs_outputs"` / `"ps_inputs"` keys without parsing 80+ MiB JSON."""
    markers = (b'"vs_outputs"', b'"ps_inputs"')
    overlap = 32
    tail = b""
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                return False
            buf = tail + chunk
            for marker in markers:
                if marker in buf:
                    return True
            tail = buf[-overlap:] if len(buf) >= overlap else buf


def inspect_shader_pack_interstage_health(
    shaders_root: Path | None,
    preferred_shader_pack_url: str | None,
) -> tuple[int | None, str | None]:
    """Return `(interstage_stage_count, stale_warning)` for the active shader pack (zero host paths).

    Uses a bounded stat-keyed cache so `/api/status` stays O(1) after the first check.
    """
    if shaders_root is None or not preferred_shader_pack_url:
        return None, None
    prefix = "/shaders/"
    if not preferred_shader_pack_url.startswith(prefix):
        return None, None
    rel = _normalize_safe_relpath(preferred_shader_pack_url[len(prefix) :])
    if not rel:
        return None, None

    interstage_path = safe_resolve(shaders_root, f"{rel}{INTERSTAGE_SIDECAR_SUFFIX}")
    reflect_path = safe_resolve(shaders_root, f"{rel}{REFLECT_SIDECAR_SUFFIX}")

    reflect_size = 0
    if reflect_path is not None:
        try:
            rst = reflect_path.stat()
            if stat.S_ISREG(rst.st_mode):
                reflect_size = rst.st_size
        except OSError:
            reflect_size = 0

    stale_msg = (
        "Staged shader pack reflection sidecar has 0 FSSM vs_outputs/ps_inputs stages "
        "(predates #2077/#2085); brightness calibration and FSSM UI blits will not render "
        "until the pack and .reflect.json are rebuilt or overlaid."
    )

    if interstage_path is not None:
        try:
            ist = interstage_path.stat()
            if stat.S_ISREG(ist.st_mode):
                ckey = (os.path.realpath(interstage_path), ist.st_mtime_ns, ist.st_size)
                with _INTERSTAGE_HEALTH_CACHE_LOCK:
                    hit = _INTERSTAGE_HEALTH_CACHE.get(ckey)
                    if hit is not None:
                        _INTERSTAGE_HEALTH_CACHE.move_to_end(ckey)
                        return hit
                with interstage_path.open(encoding="utf-8-sig") as f:
                    doc = json.load(f)
                stages = doc.get("stages") if isinstance(doc, dict) else None
                count = len(stages) if isinstance(stages, dict) else 0
                warn = stale_msg if (count == 0 and reflect_size >= STALE_REFLECT_MIN_BYTES) else None
                res = (count, warn)
                with _INTERSTAGE_HEALTH_CACHE_LOCK:
                    _INTERSTAGE_HEALTH_CACHE[ckey] = res
                    _INTERSTAGE_HEALTH_CACHE.move_to_end(ckey)
                    while len(_INTERSTAGE_HEALTH_CACHE) > _INTERSTAGE_HEALTH_CACHE_MAX:
                        _INTERSTAGE_HEALTH_CACHE.popitem(last=False)
                return res
        except (OSError, ValueError):
            pass

    if reflect_path is not None and reflect_size >= STALE_REFLECT_MIN_BYTES:
        try:
            rst = reflect_path.stat()
            ckey = (os.path.realpath(reflect_path), rst.st_mtime_ns, rst.st_size)
            with _INTERSTAGE_HEALTH_CACHE_LOCK:
                hit = _INTERSTAGE_HEALTH_CACHE.get(ckey)
                if hit is not None:
                    _INTERSTAGE_HEALTH_CACHE.move_to_end(ckey)
                    return hit
            has_markers = _file_contains_interstage_markers(reflect_path)
            res = (None, None) if has_markers else (0, stale_msg)
            with _INTERSTAGE_HEALTH_CACHE_LOCK:
                _INTERSTAGE_HEALTH_CACHE[ckey] = res
                _INTERSTAGE_HEALTH_CACHE.move_to_end(ckey)
                while len(_INTERSTAGE_HEALTH_CACHE) > _INTERSTAGE_HEALTH_CACHE_MAX:
                    _INTERSTAGE_HEALTH_CACHE.popitem(last=False)
            return res
        except OSError:
            pass

    return None, None


def extract_interstage_sidecar_bytes(reflect_path: Path, source: Any = None) -> bytes:
    """Extract a compact `playgta6-stage-reflection` v3 interstage JSON from a `.reflect.json` file.

    Retains only stages with non-empty `vs_outputs` (vertex) or `ps_inputs` (fragment) so the
    browser GPU worker can fetch ~20-40 KiB instead of parsing an 80+ MiB full sidecar.
    `source`, when given, is an already-open binary handle for `reflect_path` to parse instead.
    """
    if source is not None:
        doc = json.loads(source.read())
    else:
        with reflect_path.open(encoding="utf-8-sig") as f:
            doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("schema") != STAGE_REFLECTION_SCHEMA:
        raise ValueError("invalid stage reflection sidecar schema")
    stages = doc.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("stage reflection sidecar 'stages' must be an object")

    compact_stages: dict[str, Any] = {}
    for key, stage_obj in stages.items():
        if not isinstance(key, str) or not key or not isinstance(stage_obj, dict):
            continue
        raw_stage = stage_obj.get("stage")
        stage = {"vertex": "vertex", "fragment": "fragment", "pixel": "fragment"}.get(
            str(raw_stage)
        )
        if stage == "vertex":
            raw_vs = stage_obj.get("vs_outputs")
            if raw_vs is None:
                continue
            vs_outputs = _normalize_interstage_params(raw_vs)
            if vs_outputs:
                compact_stages[key] = {
                    "stage": "vertex",
                    "bindings": [],
                    "vs_outputs": vs_outputs,
                }
        elif stage == "fragment":
            raw_ps = stage_obj.get("ps_inputs")
            if raw_ps is None:
                continue
            ps_inputs = _normalize_interstage_params(raw_ps)
            if ps_inputs:
                compact_stages[key] = {
                    "stage": "fragment",
                    "bindings": [],
                    "ps_inputs": ps_inputs,
                }

    payload = {
        "schema": STAGE_REFLECTION_SCHEMA,
        "version": STAGE_REFLECTION_INTERSTAGE_VERSION,
        "stages": compact_stages,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class _InterstageSidecarCache:
    """Thread-safe bounded LRU cache for dynamically extracted `.interstage.json` UTF-8 bytes.

    Keyed by `(realpath, file_identity)` of the opened `<name>.reflect.json` handle (dev/ino/
    size/mtime_ns, plus ctime_ns off Windows), so edits and atomic replacements invalidate
    cached bytes on every platform, with per-key coalescing to avoid redundant parses of 80+
    MiB files. Bytes are parsed from the same handle whose identity forms the key, and are only
    published if that identity is unchanged after the parse.
    """

    _MAX_BUILD_ATTEMPTS = 3

    def __init__(self, max_entries: int = DEFAULT_INTERSTAGE_CACHE_SIZE) -> None:
        self._max_entries = max(0, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, tuple[int, ...]], bytes] = OrderedDict()
        self._inflight: dict[tuple[str, tuple[int, ...]], threading.Event] = {}
        self._hits = 0
        self._misses = 0

    def get_or_build(
        self,
        reflect_path: Path,
        *,
        realpath: str | None = None,
    ) -> tuple[bytes, os.stat_result]:
        """Return `(compact_bytes, stat)` where `stat` describes the source the bytes came from."""
        resolved_key_path = realpath if realpath is not None else os.path.realpath(reflect_path)
        for _ in range(self._MAX_BUILD_ATTEMPTS):
            with reflect_path.open("rb") as f:
                st = os.fstat(f.fileno())
                result = self._get_or_build_from(reflect_path, f, st, resolved_key_path)
            if result is not None:
                return result, st
        raise OSError("reflection sidecar kept changing while it was parsed")

    def _get_or_build_from(
        self, reflect_path: Path, f: Any, st: os.stat_result, resolved_key_path: str
    ) -> bytes | None:
        identity = _range_cache.file_identity(st)
        if self._max_entries <= 0:
            data = extract_interstage_sidecar_bytes(reflect_path, f)
            return data if _range_cache.file_identity(os.fstat(f.fileno())) == identity else None

        cache_key = (resolved_key_path, identity)
        while True:
            with self._lock:
                cached = self._entries.get(cache_key)
                if cached is not None:
                    self._entries.move_to_end(cache_key)
                    self._hits += 1
                    return cached
                inflight_ev = self._inflight.get(cache_key)
                if inflight_ev is None:
                    inflight_ev = threading.Event()
                    self._inflight[cache_key] = inflight_ev
                    is_builder = True
                    break
                is_builder = False
            if not is_builder:
                inflight_ev.wait()

        try:
            data = extract_interstage_sidecar_bytes(reflect_path, f)
            # An in-place rewrite during the parse may have mixed old and new bytes.
            unchanged = _range_cache.file_identity(os.fstat(f.fileno())) == identity
        except Exception:
            with self._lock:
                self._inflight.pop(cache_key, None)
                inflight_ev.set()
            raise

        with self._lock:
            self._misses += 1
            if unchanged:
                self._entries[cache_key] = data
                self._entries.move_to_end(cache_key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
            self._inflight.pop(cache_key, None)
            inflight_ev.set()
        return data if unchanged else None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
            }


_DEFAULT_INTERSTAGE_SIDECAR_CACHE = _InterstageSidecarCache()


def resolve_dump_target(
    dump_root: Path, rel_url_path: str
) -> tuple[tuple[Path, str] | None, HTTPStatus | None, str | None]:
    """Validate `<relpath>` for `POST /__pg6_dump/<relpath>` strictly inside `dump_root`.

    Rejects empty paths, absolute paths, drive letters/colons, backslashes, `.`/`..`
    traversal segments, NUL/control characters, directory targets, and symlinks
    escaping the resolved `dump_root`.

    Returns:
        `((target_path, sanitized_relpath), None, None)` on success, or
        `(None, HTTPStatus, static_error_message)` on rejection (zero host paths).
    """
    if not rel_url_path:
        return None, HTTPStatus.BAD_REQUEST, "empty dump path"

    decoded = unquote(rel_url_path)
    if not decoded:
        return None, HTTPStatus.BAD_REQUEST, "empty dump path"
    if "\x00" in rel_url_path or any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded):
        return None, HTTPStatus.BAD_REQUEST, "invalid control character in dump path"
    if "\\" in decoded:
        return None, HTTPStatus.BAD_REQUEST, "backslashes are not permitted in dump path"
    if decoded.startswith("/") or posixpath.isabs(decoded) or ntpath.isabs(decoded):
        return None, HTTPStatus.BAD_REQUEST, "absolute paths are not permitted"
    if ntpath.splitdrive(decoded)[0] or ":" in decoded:
        return None, HTTPStatus.BAD_REQUEST, "drive letters and colons are not permitted"

    segments = decoded.split("/")
    if not segments or any(seg in ("", ".", "..") for seg in segments):
        return None, HTTPStatus.BAD_REQUEST, "invalid dump path segment"

    try:
        root_resolved = dump_root.resolve()
    except (OSError, RuntimeError):
        return None, HTTPStatus.FORBIDDEN, "invalid dump directory"
    if root_resolved.exists() and not root_resolved.is_dir():
        return None, HTTPStatus.FORBIDDEN, "invalid dump directory"

    current = root_resolved
    for idx, seg in enumerate(segments):
        current = current / seg
        try:
            if current.is_symlink():
                resolved_link = current.resolve()
                if not resolved_link.is_relative_to(root_resolved):
                    return None, HTTPStatus.FORBIDDEN, "symlink escapes dump directory"
                if idx == len(segments) - 1 and resolved_link == root_resolved:
                    return None, HTTPStatus.FORBIDDEN, "symlink escapes dump directory"
            if idx < len(segments) - 1 and current.exists() and not current.is_dir():
                return None, HTTPStatus.BAD_REQUEST, "parent path is not a directory"
        except (OSError, ValueError, RuntimeError):
            return None, HTTPStatus.FORBIDDEN, "invalid dump target"

    try:
        candidate_resolved = current.resolve()
        if not candidate_resolved.is_relative_to(root_resolved) or candidate_resolved == root_resolved:
            return None, HTTPStatus.FORBIDDEN, "path escapes dump directory"
        if current.exists() and current.is_dir():
            return None, HTTPStatus.BAD_REQUEST, "target path is a directory"
    except (OSError, ValueError, RuntimeError):
        return None, HTTPStatus.FORBIDDEN, "invalid dump target"

    sanitized_relpath = "/".join(segments)
    return (current, sanitized_relpath), None, None


def parse_byte_range_status(header: str, file_size: int) -> tuple[str, tuple[int, int] | None]:
    """Classify an HTTP `Range` header per RFC 9110 §14.1.2 (64-bit safe, zero-regex fast path).

    Returns:
        - `("ok", (start, end))` for a valid satisfiable single `bytes=` range.
        - `("unsatisfiable", None)` for a single `bytes=` range that is malformed or
          cannot be satisfied against `file_size` (server responds `416`).
        - `("ignore", None)` for unsupported range units (e.g. `items=0-5`) or
          multi-range specs (`bytes=0-10, 20-30`) (server ignores `Range` and
          responds `200 OK`).
    """
    stripped = header.strip()
    if not stripped:
        return "ignore", None
    if stripped.startswith("bytes="):
        spec = stripped[6:]
    elif len(stripped) >= 6 and stripped[:6].lower() == "bytes=":
        spec = stripped[6:]
    else:
        return "ignore", None
    if "," in spec:
        return "ignore", None
    dash = spec.find("-")
    if dash < 0 or spec.find("-", dash + 1) != -1:
        return "unsatisfiable", None
    start_s = spec[:dash]
    end_s = spec[dash + 1 :]
    if not start_s and not end_s:
        return "unsatisfiable", None
    if (start_s and not (start_s.isascii() and start_s.isdigit())) or (
        end_s and not (end_s.isascii() and end_s.isdigit())
    ):
        return "unsatisfiable", None
    if file_size <= 0:
        return "unsatisfiable", None
    try:
        if start_s and end_s:
            start = int(start_s)
            raw_end = int(end_s)
            end = raw_end if raw_end < file_size else (file_size - 1)
        elif start_s:
            start = int(start_s)
            end = file_size - 1
        else:
            suffix = int(end_s)
            if suffix <= 0:
                return "unsatisfiable", None
            start = (file_size - suffix) if suffix < file_size else 0
            end = file_size - 1
    except ValueError:
        return "unsatisfiable", None
    if start > end or start >= file_size:
        return "unsatisfiable", None
    return "ok", (start, end)


def parse_byte_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte range against `file_size`."""
    status, bounds = parse_byte_range_status(header, file_size)
    return bounds if status == "ok" else None


def compute_etag(stat_result: os.stat_result) -> str:
    """Return a deterministic validator for the observed identity and metadata."""
    return _range_cache.compute_file_etag(stat_result)


def _strip_weak_prefix(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.startswith(("W/", "w/")):
        return cleaned[2:].strip()
    return cleaned


def etag_matches_if_none_match(header_value: str, etag: str) -> bool:
    """Evaluate `If-None-Match` using RFC 9110 weak comparison."""
    target = _strip_weak_prefix(etag)
    for raw_token in header_value.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if token == "*":
            return True
        if _strip_weak_prefix(token) == target:
            return True
    return False


def etag_matches_if_match(header_value: str, etag: str) -> bool:
    """Evaluate `If-Match` using RFC 9110 Section 13.1.1 strong comparison."""
    if not etag or etag.startswith(("W/", "w/")):
        return False
    for raw_token in header_value.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if token == "*":
            return True
        if token.startswith(("W/", "w/")):
            continue
        if token == etag:
            return True
    return False


def if_range_matches(header_value: str, etag: str, last_modified: str, mtime: float) -> bool:
    """Evaluate RFC 9110 Section 13.1.5 `If-Range` condition (strong ETag or HTTP-date)."""
    value = header_value.strip()
    if not value:
        return False
    if value.startswith('"') or value.startswith(("W/", "w/")):
        # Strong comparison only: weak entity-tags never match If-Range.
        if value.startswith(("W/", "w/")) or etag.startswith(("W/", "w/")):
            return False
        return value == etag
    if value == last_modified:
        return True
    try:
        parsed_dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return False
    if parsed_dt is None:
        return False
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    return int(parsed_dt.timestamp()) == int(mtime)


def if_modified_since_not_modified(header_value: str, mtime: float) -> bool:
    """Evaluate RFC 9110 Section 13.1.3 `If-Modified-Since` (1-second HTTP-date granularity)."""
    value = header_value.strip()
    if not value:
        return False
    try:
        parsed_dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return False
    if parsed_dt is None:
        return False
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    return int(mtime) <= int(parsed_dt.timestamp())


def _count_shader_packs(web_root: Path, data_root: Path, shaders_root: Path | None = None) -> int:
    """Count `.wgsl.pack` bundles across expected shallow directories."""
    candidate_dirs = [
        data_root,
        data_root / "shaders",
        web_root / "dist",
        web_root / "shaders",
    ]
    if shaders_root is not None:
        candidate_dirs.append(shaders_root)
    seen: set[Path] = set()
    count = 0
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        try:
            resolved = directory.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            for entry in directory.iterdir():
                if entry.is_file() and entry.name.lower().endswith(".wgsl.pack"):
                    count += 1
        except OSError:
            continue
    return count


BCPACK_VIRTUAL_URL = "/data/bcpack.pg6bcpak"
BCPACK_MAX_BYTES = 4 * 1024 * 1024  # 4 MiB cap (docs/BCPACK.md)
_TOOLS_MODULE_CACHE: dict[str, Any | None] = {}


def _load_tools_module(module_name: str, *, cached: bool = True) -> Any | None:
    """Lazily load `tools/<module_name>.py` by file location."""
    if cached and module_name in _TOOLS_MODULE_CACHE:
        return _TOOLS_MODULE_CACHE[module_name]
    tools_path = Path(__file__).resolve().parent.parent / "tools" / f"{module_name}.py"
    mod_key = f"_playgta6_{module_name}"
    module: Any | None = None
    if tools_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location(mod_key, tools_path)
            if spec is not None and spec.loader is not None:
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[mod_key] = loaded
                spec.loader.exec_module(loaded)
                module = loaded
        except Exception:
            sys.modules.pop(mod_key, None)
    if cached:
        _TOOLS_MODULE_CACHE[module_name] = module
    return module


def _load_inspect_game_assets() -> Any | None:
    return _load_tools_module("inspect_game_assets", cached=False)


def _load_artifact_stamps() -> Any | None:
    return _load_tools_module("artifact_stamps", cached=True)


def _stat_valid_bcpack_file(path: Path | str | None) -> tuple[Path, os.stat_result] | None:
    if path is None:
        return None
    try:
        resolved = Path(path).resolve(strict=True)
        st = resolved.stat()
    except OSError:
        return None
    return (resolved, st) if (stat.S_ISREG(st.st_mode) and st.st_size <= BCPACK_MAX_BYTES) else None


def resolve_server_bcpack_tables(
    cli_path: Path | str | None, *, repo_root: Path, env: Any | None = None, env_file: Path | None = None
) -> tuple[Path | None, str | None, str | None]:
    """Resolve CLI > PLAYGTA6_BCPACK_TABLES > .env into `(active_path, error, warning)`."""
    cfg_mod = _load_tools_module("bcpack_browser_config", cached=True)
    if cfg_mod is not None:
        res = cfg_mod.resolve_bcpack_tables(cli_path=cli_path, env=env, repo_root=repo_root, env_file=env_file)
        if res.source == "cli" and not res.valid:
            return None, res.error or "invalid --bcpack-tables file", None
        return (res.active_path, None, res.warning) if res.source in ("cli", "env", "dotenv") else (None, None, None)
    env_map = os.environ if env is None else env
    cli_s, env_s = (str(cli_path).strip() if cli_path is not None else ""), (env_map.get("PLAYGTA6_BCPACK_TABLES") or "").strip()
    raw, src = (cli_s, "cli") if cli_s else ((env_s, "env") if env_s else ((_load_dotenv_value(repo_root, "PLAYGTA6_BCPACK_TABLES") or "").strip(), "dotenv"))
    if not raw:
        return None, None, None
    cand = Path(raw).expanduser()
    valid = _stat_valid_bcpack_file(cand if cand.is_absolute() else (repo_root / cand))
    if valid is not None:
        return valid[0], None, None
    msg = f"invalid BCPack tables file '{cand.name or '<unknown>'}'"
    return (None, msg, None) if src == "cli" else (None, None, msg)


def _resolve_active_shader_pack_path(
    shaders_root: Path | None,
    preferred_shader_pack_url: str | None,
) -> Path | None:
    if shaders_root is None or not preferred_shader_pack_url:
        return None
    prefix = "/shaders/"
    if not preferred_shader_pack_url.startswith(prefix):
        return None
    rel = _normalize_safe_relpath(preferred_shader_pack_url[len(prefix) :])
    if not rel:
        return None
    return safe_resolve(shaders_root, rel)


def check_startup_artifact_staleness(
    repo_root: Path,
    web_root: Path,
    shaders_root: Path | None,
) -> dict[str, Any] | None:
    """Check repo-local Wasm and real shader pack staleness for startup gating and `/api/status`."""
    stamps = _load_artifact_stamps()
    if stamps is None:
        return None
    preferred_url = _discover_shader_pack_url(shaders_root)
    active_pack = _resolve_active_shader_pack_path(shaders_root, preferred_url)
    try:
        return stamps.check_repo_artifacts_staleness(repo_root, web_root, active_pack)
    except Exception:
        return None


def _discover_splash_image_url(game_root: Path | None) -> str | None:
    """Return `/game/<rel>` when ShellVisuals.SplashScreenImage exists inside game_root."""
    if game_root is None:
        return None
    try:
        if not game_root.is_dir():
            return None
        game_resolved = game_root.resolve()
    except OSError:
        return None

    iga = _load_inspect_game_assets()
    if iga is None:
        return None

    try:
        config_path = iga._locate_microsoft_game_config(game_root)
        if config_path is None:
            return None
        parsed = iga.parse_microsoft_game_config(config_path)
        declared = (parsed.get("shellVisuals") or {}).get("splashScreenImage")
        parts, err = iga._validate_package_relative_path(declared)
        if err is not None or parts is None:
            return None
        package_root = config_path.parent
        package_root_resolved = package_root.resolve()
        resolved_file = iga._resolve_case_insensitive_in_root(
            package_root, package_root_resolved, parts
        )
        if resolved_file is None or not resolved_file.is_file():
            return None
        resolved = resolved_file.resolve()
        if not resolved.is_relative_to(game_resolved):
            return None
        rel = resolved.relative_to(game_resolved).as_posix()
        if not rel or ".." in rel.split("/"):
            return None
        return f"/game/{rel}"
    except Exception:
        return None


def _list_shader_pack_names(shaders_root: Path | None) -> list[str]:
    if shaders_root is None or not shaders_root.is_dir():
        return []
    try:
        shaders_root_resolved = shaders_root.resolve()
    except OSError:
        return []
    names: list[str] = []
    try:
        for entry in shaders_root.iterdir():
            try:
                if not entry.name.lower().endswith(".wgsl.pack"):
                    continue
                if not entry.is_file():
                    continue
                # Ensure the file stays inside shaders_root (reject external symlinks).
                resolved = entry.resolve(strict=True)
                if not resolved.is_relative_to(shaders_root_resolved):
                    continue
                if not resolved.is_file() or not resolved.name.lower().endswith(".wgsl.pack"):
                    continue
                names.append(entry.name)
            except OSError:
                continue
    except OSError:
        return []
    return sorted(names, key=lambda name: (name.lower(), name))


def _discover_shader_pack_url(shaders_root: Path | None) -> str | None:
    """Return the preferred `/shaders/<name>` URL for local `.wgsl.pack` bundles.

    Preference order matches `runtime/wasm_boot.cpp`:
    1. `splash.wgsl.pack` when present
    2. `fallback.wgsl.pack` when present
    3. First sorted `*.wgsl.pack` file if any
    4. `None` when no `.wgsl.pack` files exist
    """
    names = _list_shader_pack_names(shaders_root)
    if not names:
        return None
    for preferred_name in PREFERRED_SHADER_PACK_NAMES:
        match = next((name for name in names if name.lower() == preferred_name), None)
        if match is not None:
            return f"/shaders/{match}"
    return f"/shaders/{names[0]}"


def _discover_reflection_manifest_url(shaders_root: Path | None) -> str | None:
    if shaders_root is None or not shaders_root.is_dir():
        return None
    candidate = shaders_root / "reflection-manifest.json"
    try:
        if not candidate.is_file():
            return None
        resolved = candidate.resolve()
        if not resolved.is_relative_to(shaders_root.resolve()):
            return None
    except OSError:
        return None
    return "/shaders/reflection-manifest.json"


def _pgim_sort_key(rel_posix: str) -> tuple[int, str, str]:
    """Rank discovered `.pgim` paths: `main/image/guest.pgim`, other `main/*`, top-level, nested."""
    lowered = rel_posix.lower()
    if lowered == "main/image/guest.pgim":
        rank = 0
    elif lowered.startswith("main/"):
        rank = 1
    elif "/" not in lowered:
        rank = 2
    else:
        rank = 3
    return (rank, lowered, rel_posix)


def _discover_pgim_url(boot_root: Path | None) -> str | None:
    if boot_root is None or not boot_root.is_dir():
        return None
    try:
        boot_root_resolved = boot_root.resolve()
    except OSError:
        return None

    candidates: list[str] = []
    seen: set[str] = set()
    try:
        for dirpath, _dirnames, filenames in os.walk(boot_root, followlinks=False):
            dir_path = Path(dirpath)
            for filename in filenames:
                if not filename.lower().endswith(".pgim"):
                    continue
                entry = dir_path / filename
                try:
                    if not entry.is_file():
                        continue
                    resolved = entry.resolve(strict=True)
                    if not resolved.is_relative_to(boot_root_resolved):
                        continue
                    if not resolved.name.lower().endswith(".pgim"):
                        continue
                    rel_posix = entry.relative_to(boot_root).as_posix()
                except (OSError, ValueError):
                    continue
                if not rel_posix or ".." in rel_posix.split("/") or rel_posix in seen:
                    continue
                seen.add(rel_posix)
                candidates.append(rel_posix)
    except OSError:
        return None

    if not candidates:
        return None
    candidates.sort(key=_pgim_sort_key)
    return f"/boot/{candidates[0]}"


def _discover_program_manifest_url(boot_root: Path | None) -> str | None:
    if boot_root is None or not boot_root.is_dir():
        return None
    candidate = boot_root / "program-manifest.json"
    try:
        if not candidate.is_file():
            return None
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(boot_root.resolve()):
            return None
        if not _boot_extension_allowed(resolved):
            return None
    except OSError:
        return None
    return "/boot/program-manifest.json"


def _boot_extension_allowed(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in BOOT_ALLOWED_SUFFIXES)


def _natural_sort_key(name: str) -> tuple[tuple[int, int | str], ...]:
    """Return a case-insensitive natural sort key (e.g., part_2 before part_10)."""
    parts = re.split(r"(\d+)", name.lower())
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts if part)


def is_safe_side_module_name(filename: str) -> bool:
    """Return True only for safe top-level sibling `*.wasm` side-module filenames."""
    if not filename or filename.lower() == RUNTIME_WASM_NAME.lower():
        return False
    if "/" in filename or "\\" in filename or "\x00" in filename or ".." in filename:
        return False
    return SAFE_SIDE_MODULE_NAME_RE.match(filename) is not None


def _discover_side_module_urls(web_root: Path) -> list[str]:
    """Discover top-level `*.wasm` side modules in `web_root/dist` as `/dist/<name>` URLs.

    Excludes `runtime.wasm`, skips directories, nested files, unsafe filenames, and
    broken or escaping symlinks, and returns URLs in natural sort order with zero host paths.
    """
    dist_dir = web_root / "dist"
    if not dist_dir.is_dir():
        return []
    try:
        web_root_resolved = web_root.resolve()
        dist_resolved = dist_dir.resolve(strict=True)
        if not dist_resolved.is_relative_to(web_root_resolved):
            return []
        entries = list(dist_dir.iterdir())
    except OSError:
        return []

    names: list[str] = []
    for entry in entries:
        name = entry.name
        if not is_safe_side_module_name(name):
            continue
        try:
            resolved = entry.resolve(strict=True)
            if not resolved.is_relative_to(dist_resolved):
                continue
            if not resolved.is_file():
                continue
            if not resolved.name.lower().endswith(".wasm"):
                continue
        except OSError:
            continue
        names.append(name)

    names.sort(key=lambda item: (_natural_sort_key(item), item))
    urls: list[str] = []
    seen_lower: set[str] = set()
    for name in names:
        lowered = name.lower()
        if lowered in seen_lower:
            continue
        seen_lower.add(lowered)
        urls.append(f"/dist/{name}")
    return urls


def build_status_payload(
    web_root: Path,
    data_root: Path,
    *,
    game_root: Path | None = None,
    shaders_root: Path | None = None,
    boot_root: Path | None = None,
    bcpack_tables_file: Path | None = None,
    allow_stale: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build sanitized readiness metadata with zero host filesystem paths."""
    data_configured = data_root.is_dir()
    has_manifest = data_configured and (data_root / "data-manifest.json").is_file()
    has_bootset = data_configured and (data_root / "bootset.json").is_file()

    dist_dir = web_root / "dist"
    side_module_urls = _discover_side_module_urls(web_root)
    has_wasm = False
    runtime_wasm = dist_dir / RUNTIME_WASM_NAME
    if runtime_wasm.is_file():
        try:
            web_root_resolved = web_root.resolve()
            dist_resolved = dist_dir.resolve(strict=True)
            runtime_resolved = runtime_wasm.resolve(strict=True)
            has_wasm = (
                dist_resolved.is_relative_to(web_root_resolved)
                and runtime_resolved.is_relative_to(dist_resolved)
                and runtime_resolved.is_file()
            )
        except OSError:
            has_wasm = False
    if not has_wasm:
        has_wasm = bool(side_module_urls)

    effective_shaders = shaders_root if shaders_root is not None else (data_root / "shaders")
    preferred_shader_pack_url = _discover_shader_pack_url(effective_shaders)
    interstage_stage_count, interstage_stale_warning = inspect_shader_pack_interstage_health(
        effective_shaders,
        preferred_shader_pack_url,
    )

    effective_repo = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    staleness = check_startup_artifact_staleness(effective_repo, web_root, effective_shaders)
    wasm_stale_warning: str | None = (
        staleness.get("wasmStaleWarning") if isinstance(staleness, dict) else None
    )
    stamp_shader_warning: str | None = (
        staleness.get("shaderPackStaleWarning") if isinstance(staleness, dict) else None
    )
    shader_warnings = [w for w in (interstage_stale_warning, stamp_shader_warning) if w]
    shader_pack_stale_warning: str | None = " ".join(shader_warnings) if shader_warnings else None

    bcpack_candidate = bcpack_tables_file if bcpack_tables_file is not None else (safe_resolve(data_root, "bcpack.pg6bcpak") if data_configured else None)
    payload: dict[str, Any] = {
        "ok": True,
        "coopCoep": True,
        "dataDirConfigured": data_configured,
        "hasManifest": has_manifest,
        "hasBootset": has_bootset,
        "hasBcpackTables": _stat_valid_bcpack_file(bcpack_candidate) is not None,
        "hasWasmBinary": has_wasm,
        "sideModuleCount": len(side_module_urls),
        "sideModuleUrls": side_module_urls,
        "shaderPackCount": _count_shader_packs(web_root, data_root, effective_shaders),
        "splashImage": _discover_splash_image_url(game_root),
        "shaderPackUrl": preferred_shader_pack_url,
        "preferredShaderPackUrl": preferred_shader_pack_url,
        "reflectionManifestUrl": _discover_reflection_manifest_url(effective_shaders),
        "shaderPackInterstageStages": interstage_stage_count,
        "shaderPackStaleWarning": shader_pack_stale_warning,
        "pgimUrl": _discover_pgim_url(boot_root),
        "programManifestUrl": _discover_program_manifest_url(boot_root),
        "gameBase": "/game/" if (game_root is not None and game_root.is_dir()) else None,
    }
    if allow_stale or (isinstance(staleness, dict) and staleness.get("checked")):
        payload["wasmStaleWarning"] = wasm_stale_warning
        payload["allowStale"] = bool(allow_stale)
        payload["artifactStaleness"] = staleness
    return payload


class PlayGta6Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    default_request_version = "HTTP/1.1"
    timeout = KEEP_ALIVE_TIMEOUT
    disable_nagle_algorithm = True
    rbufsize = 16384

    def __init__(
        self,
        *args,
        web_root: Path,
        data_root: Path,
        game_root: Path | None = None,
        shaders_root: Path | None = None,
        boot_root: Path | None = None,
        bcpack_tables_file: Path | None = None,
        dump_root: Path | None = None,
        max_dump_file_bytes: int = DEFAULT_MAX_DUMP_FILE_BYTES,
        keep_alive_timeout: float | None = None,
        stream_chunk_bytes: int | None = None,
        range_stream_chunk_bytes: int | None = None,
        quiet: bool = False,
        quiet_range: bool = False,
        range_log_interval_seconds: float | None = None,
        allow_stale: bool = False,
        repo_root: Path | None = None,
        _resolved_roots: dict[str, Path | None] | None = None,
        _mount_cache_prefixes: dict[str, str | None] | None = None,
        **kwargs,
    ):
        self.web_root = web_root
        self.data_root = data_root
        self.game_root = game_root
        self.shaders_root = shaders_root if shaders_root is not None else (data_root / "shaders")
        self.boot_root = boot_root
        self.bcpack_tables_file = bcpack_tables_file
        self.dump_root = dump_root
        self.max_dump_file_bytes = max_dump_file_bytes
        if keep_alive_timeout is not None:
            self.timeout = keep_alive_timeout
        self._stream_chunk_bytes = stream_chunk_bytes
        self._range_stream_chunk_bytes = range_stream_chunk_bytes
        self.quiet = bool(quiet)
        self.quiet_range = bool(quiet_range)
        self._range_log_interval_seconds = range_log_interval_seconds
        self.allow_stale = bool(allow_stale)
        self.repo_root = repo_root
        if _resolved_roots is not None:
            self._web_root_resolved = _resolved_roots.get("web")
            self._data_root_resolved = _resolved_roots.get("data")
            self._game_root_resolved = _resolved_roots.get("game")
            self._shaders_root_resolved = _resolved_roots.get("shaders")
            self._boot_root_resolved = _resolved_roots.get("boot")
        else:
            self._web_root_resolved = _try_resolve_root(self.web_root)
            self._data_root_resolved = _try_resolve_root(self.data_root)
            self._game_root_resolved = _try_resolve_root(self.game_root)
            self._shaders_root_resolved = _try_resolve_root(self.shaders_root)
            self._boot_root_resolved = _try_resolve_root(self.boot_root)
        if _mount_cache_prefixes is not None:
            self._mount_cache_prefixes = _mount_cache_prefixes
        else:
            self._mount_cache_prefixes = {
                "web": f"web:{self._web_root_resolved}" if self._web_root_resolved is not None else None,
                "data": f"data:{self._data_root_resolved}" if self._data_root_resolved is not None else None,
                "game": f"game:{self._game_root_resolved}" if self._game_root_resolved is not None else None,
                "shaders": (
                    f"shaders:{self._shaders_root_resolved}"
                    if self._shaders_root_resolved is not None
                    else None
                ),
                "boot": f"boot:{self._boot_root_resolved}" if self._boot_root_resolved is not None else None,
            }
        self._headers_sent = False
        self._connection_header_sent = False
        self._client_requested_close = False
        self._allow_keep_alive = False
        super().__init__(*args, **kwargs)

    def _is_quiet(self) -> bool:
        if getattr(self, "quiet", False):
            return True
        server = getattr(self, "server", None)
        return bool(getattr(server, "quiet", False)) if server is not None else False

    def _is_quiet_range(self) -> bool:
        if getattr(self, "quiet_range", False):
            return True
        server = getattr(self, "server", None)
        return bool(getattr(server, "quiet_range", False)) if server is not None else False

    def _get_range_log_interval(self) -> float:
        configured = getattr(self, "_range_log_interval_seconds", None)
        if configured is not None:
            return float(configured)
        server = getattr(self, "server", None)
        if server is not None:
            server_interval = getattr(server, "range_log_interval_seconds", None)
            if server_interval is not None:
                return float(server_interval)
        return DEFAULT_RANGE_LOG_INTERVAL_SECONDS

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Log HTTP requests while keeping high-frequency 206 Range bursts lock-free and bounded."""
        if self._is_quiet():
            return
        is_partial = code == HTTPStatus.PARTIAL_CONTENT or code == 206
        if is_partial:
            if self._is_quiet_range():
                return
            interval = self._get_range_log_interval()
            if (
                interval > 0.0
                and type(self).log_message is PlayGta6Handler.log_message
                and "log_message" not in self.__dict__
            ):
                stderr = sys.stderr
                if stderr is None:
                    return
                server = getattr(self, "server", None)
                if server is not None and hasattr(server, "_range_log_last_ts"):
                    now = time.monotonic()
                    last_ts = server._range_log_last_ts
                    if last_ts > 0.0 and (now - last_ts) < interval:
                        server._range_log_suppressed += 1
                        return
                    if not _LOG_LOCK.acquire(blocking=False):
                        server._range_log_suppressed += 1
                        return
                    try:
                        last_ts = server._range_log_last_ts
                        if last_ts > 0.0 and (now - last_ts) < interval:
                            server._range_log_suppressed += 1
                            return
                        suppressed = server._range_log_suppressed
                        server._range_log_suppressed = 0
                        server._range_log_last_ts = now
                        req_line = str(getattr(self, "requestline", ""))
                        table = getattr(self, "_control_char_table", None)
                        if table is not None:
                            req_line = req_line.translate(table)
                        suffix = f" (+{suppressed} suppressed 206s)" if suppressed > 0 else ""
                        line = (
                            f"{self.address_string()} - - "
                            f'[{self.log_date_time_string()}] "{req_line}" 206 {size}{suffix}\n'
                        )
                        try:
                            stderr.write(line)
                        except (OSError, ValueError):
                            return
                    finally:
                        _LOG_LOCK.release()
                    return
        super().log_request(code, size)

    def log_message(self, format: str, *args: Any) -> None:
        """Write a lock-serialized log line to stderr without aborting responses."""
        if self._is_quiet():
            return
        stderr = sys.stderr
        if stderr is None:
            return
        try:
            message = format % args if args else str(format)
            table = getattr(self, "_control_char_table", None)
            if table is not None:
                message = message.translate(table)
            line = (
                f"{self.address_string()} - - "
                f"[{self.log_date_time_string()}] {message}\n"
            )
        except (OSError, ValueError):
            return
        with _LOG_LOCK:
            try:
                stderr.write(line)
            except (OSError, ValueError):
                return

    def log_date_time_string(self) -> str:
        return _cached_log_date_time_now()

    def setup(self) -> None:
        self.connection = self.request
        if self.timeout is not None and hasattr(self.connection, "settimeout"):
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass
        self._configure_client_socket()
        self.rfile = self.connection.makefile("rb", self.rbufsize)
        if self.wbufsize == 0:
            self.wfile = _SocketWriter(self.connection)
        else:
            self.wfile = self.connection.makefile("wb", self.wbufsize)
        self._conn_path_cache: dict[str, tuple[Path, str, str, tuple[str, str], bool, bool, Any]] = {}
        self._conn_path_cache_epoch = -1
        self._conn_borrowed_handles: OrderedDict[str, tuple[ReadOnlyFileHandleCache, _CachedFileHandle]] = OrderedDict()
        self._conn_borrowed_mru_key: str | None = None
        self._conn_fd_cache: ThreadLocalFileHandleCache | None = None
        server = getattr(self, "server", None)
        if server is not None:
            tl_limit = int(
                getattr(server, "thread_local_fd_cache_size", DEFAULT_THREAD_LOCAL_FD_CACHE_SIZE)
            )
            if tl_limit > 0 and getattr(server, "file_handle_cache", None) is not None:
                tl_cache = ThreadLocalFileHandleCache(max_entries=tl_limit)
                registry = getattr(server, "thread_local_fd_registry", None)
                if registry is None or registry.register(tl_cache):
                    self._conn_fd_cache = tl_cache
                else:
                    tl_cache.close_all()

    def finish(self) -> None:
        _range_batch.release_all_conn_handles(self)
        conn_fd_cache = getattr(self, "_conn_fd_cache", None)
        if conn_fd_cache is not None:
            self._conn_fd_cache = None
            server = getattr(self, "server", None)
            registry = getattr(server, "thread_local_fd_registry", None) if server is not None else None
            if registry is not None:
                registry.unregister(conn_fd_cache)
            conn_fd_cache.close_all()
        conn_path_cache = getattr(self, "_conn_path_cache", None)
        if conn_path_cache is not None:
            conn_path_cache.clear()
        super().finish()

    def _configure_client_socket(self) -> None:
        conn = getattr(self, "connection", None)
        _configure_socket_low_latency(
            conn,
            enable_nodelay=bool(getattr(self, "disable_nagle_algorithm", True)),
            sndbuf_bytes=SOCKET_SNDBUF_BYTES,
        )
        if conn is not None and SOCKET_RCVBUF_BYTES > 0 and hasattr(conn, "setsockopt"):
            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_RCVBUF_BYTES)
            except OSError:
                pass

    def _get_stream_chunk_bytes(self) -> int:
        configured = getattr(self, "_stream_chunk_bytes", None)
        if configured is not None:
            return configured
        if STREAM_CHUNK_BYTES != 1024 * 1024:
            return STREAM_CHUNK_BYTES
        return STREAM_CHUNK_SIZE

    def _get_range_stream_chunk_bytes(self) -> int:
        configured_range = getattr(self, "_range_stream_chunk_bytes", None)
        if configured_range is not None:
            return configured_range
        configured_stream = getattr(self, "_stream_chunk_bytes", None)
        if configured_stream is not None:
            return configured_stream
        return RANGE_STREAM_CHUNK_BYTES

    def _request_has_unconsumed_body(self) -> bool:
        headers = getattr(self, "headers", None)
        if headers is None:
            return False
        if type(headers) is _LazyFastHTTPHeaders:
            hot = headers._hot
            if hot.get("transfer-encoding"):
                return True
            raw_length = hot.get("content-length")
        else:
            if headers.get("Transfer-Encoding"):
                return True
            raw_length = headers.get("Content-Length")
        if not raw_length:
            return False
        try:
            return int(raw_length.strip()) > 0
        except ValueError:
            return True

    def parse_request(self) -> bool:
        self.command = None  # set in case of error on the first line
        self.request_version = version = self.default_request_version
        self.close_connection = True
        requestline = str(self.raw_requestline, "iso-8859-1").rstrip("\r\n")
        self.requestline = requestline
        words = requestline.split()
        if not words:
            return False

        if len(words) == 3 and words[2] == "HTTP/1.1":
            if self.protocol_version >= "HTTP/1.1":
                self.close_connection = False
            self.request_version = "HTTP/1.1"
            command, path = words[0], words[1]
        else:
            if len(words) >= 3:
                version = words[-1]
                try:
                    if not version.startswith("HTTP/"):
                        raise ValueError
                    base_version_number = version.split("/", 1)[1]
                    version_number = base_version_number.split(".")
                    if len(version_number) != 2:
                        raise ValueError
                    if any(not component.isdigit() for component in version_number):
                        raise ValueError("non digit in http version")
                    if any(len(component) > 10 for component in version_number):
                        raise ValueError("unreasonable length http version")
                    ver_tuple = int(version_number[0]), int(version_number[1])
                except (ValueError, IndexError):
                    self.send_error(HTTPStatus.BAD_REQUEST, f"Bad request version ({version!r})")
                    return False
                if ver_tuple >= (1, 1) and self.protocol_version >= "HTTP/1.1":
                    self.close_connection = False
                if ver_tuple >= (2, 0):
                    self.send_error(
                        HTTPStatus.HTTP_VERSION_NOT_SUPPORTED,
                        f"Invalid HTTP version ({base_version_number})",
                    )
                    return False
                self.request_version = version

            if not 2 <= len(words) <= 3:
                self.send_error(HTTPStatus.BAD_REQUEST, f"Bad request syntax ({requestline!r})")
                return False
            command, path = words[0], words[1]
            if len(words) == 2:
                self.close_connection = True
                if command != "GET":
                    self.send_error(
                        HTTPStatus.BAD_REQUEST, f"Bad HTTP/0.9 request type ({command!r})"
                    )
                    return False

        if path.startswith("//"):
            path = "/" + path.lstrip("/")
        self.command, self.path = command, path

        try:
            self.headers = _parse_http_headers_buffered(
                self.rfile, message_class=self.MessageClass
            )
        except http.client.LineTooLong as err:
            self.send_error(
                HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE,
                "Line too long",
                str(err),
            )
            return False
        except http.client.HTTPException as err:
            self.send_error(
                HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE,
                "Too many headers",
                str(err),
            )
            return False

        headers_obj = self.headers
        if type(headers_obj) is _LazyFastHTTPHeaders:
            hot = headers_obj._hot
            if headers_obj._hot_multi is not None and "connection" in headers_obj._hot_multi:
                conn_combined: str | None = ", ".join(headers_obj._hot_multi["connection"])
            else:
                conn_combined = hot.get("connection")
            has_unconsumed = bool(hot.get("transfer-encoding"))
            if not has_unconsumed:
                raw_cl = hot.get("content-length")
                if raw_cl:
                    try:
                        has_unconsumed = int(raw_cl.strip()) > 0
                    except ValueError:
                        has_unconsumed = True
            expect = hot.get("expect")
        else:
            conn_combined = self._get_combined_header("Connection")
            has_unconsumed = self._request_has_unconsumed_body()
            expect = headers_obj.get("Expect")

        if conn_combined:
            conn_low = conn_combined.lower()
            if "," not in conn_low:
                tok = conn_low.strip()
                self._client_requested_close = tok == "close"
                want_keep_alive = tok == "keep-alive"
            else:
                tokens = {tok.strip() for tok in conn_low.split(",") if tok.strip()}
                self._client_requested_close = "close" in tokens
                want_keep_alive = "keep-alive" in tokens
        else:
            self._client_requested_close = False
            want_keep_alive = False

        self._allow_keep_alive = (
            not self._client_requested_close
            and self.protocol_version >= "HTTP/1.1"
            and (self.request_version >= "HTTP/1.1" or want_keep_alive)
        )
        if self._client_requested_close or has_unconsumed:
            self.close_connection = True
        elif want_keep_alive and self.protocol_version >= "HTTP/1.1":
            self.close_connection = False

        if (
            expect
            and expect.lower() == "100-continue"
            and self.protocol_version >= "HTTP/1.1"
            and self.request_version >= "HTTP/1.1"
        ):
            if not self.handle_expect_100():
                self.close_connection = True
                return False
        return True

    def _can_use_fast_response_headers(self) -> bool:
        cls = type(self)
        inst = self.__dict__
        return (
            getattr(self, "request_version", None) not in (None, "HTTP/0.9")
            and cls.send_response is BaseHTTPRequestHandler.send_response
            and cls.send_header is PlayGta6Handler.send_header
            and cls._append_standard_headers is PlayGta6Handler._append_standard_headers
            and cls.date_time_string is PlayGta6Handler.date_time_string
            and "send_response" not in inst
            and "send_header" not in inst
            and "_append_standard_headers" not in inst
            and "date_time_string" not in inst
        )

    def _build_fast_file_headers(
        self,
        status: HTTPStatus,
        content_type: str,
        length: int,
        etag: str,
        last_modified: str,
        start: int,
        end: int,
        file_size: int,
    ) -> bytes:
        """Assemble standard 200/206 file headers in one string encode (byte-identical to send_header)."""
        self.log_request(status)
        self._connection_header_sent = True
        if self.close_connection:
            static_tail = getattr(self, "_cached_static_tail_close", None)
            if static_tail is None:
                static_tail = (
                    "\r\nCross-Origin-Opener-Policy: same-origin\r\n"
                    "Cross-Origin-Embedder-Policy: require-corp\r\n"
                    "Cross-Origin-Resource-Policy: same-origin\r\n"
                    "Accept-Ranges: bytes\r\n"
                    "Connection: close\r\n\r\n"
                )
                self._cached_static_tail_close = static_tail
        else:
            static_tail = getattr(self, "_cached_static_tail_keepalive", None)
            if static_tail is None:
                if isinstance(self.timeout, (int, float)) and self.timeout > 0:
                    conn_part = (
                        f"Connection: keep-alive\r\n"
                        f"Keep-Alive: timeout={max(1, int(self.timeout))}\r\n\r\n"
                    )
                else:
                    conn_part = "Connection: keep-alive\r\n\r\n"
                static_tail = (
                    "\r\nCross-Origin-Opener-Policy: same-origin\r\n"
                    "Cross-Origin-Embedder-Policy: require-corp\r\n"
                    "Cross-Origin-Resource-Policy: same-origin\r\n"
                    "Accept-Ranges: bytes\r\n"
                    f"{conn_part}"
                )
                self._cached_static_tail_keepalive = static_tail

        if status == HTTPStatus.PARTIAL_CONTENT:
            prefix_206 = getattr(self, "_cached_206_prefix", None)
            if prefix_206 is None:
                prefix_206 = (
                    f"{self.protocol_version} 206 Partial Content\r\n"
                    f"Server: {self.version_string()}\r\n"
                    "Date: "
                )
                self._cached_206_prefix = prefix_206
            return (
                f"{prefix_206}{_cached_http_date_now()}\r\n"
                f"Content-Type: {content_type}\r\n"
                f"Content-Length: {length}\r\n"
                f"ETag: {etag}\r\n"
                f"Last-Modified: {last_modified}\r\n"
                f"Cache-Control: no-cache\r\n"
                f"Content-Range: bytes {start}-{end}/{file_size}"
                f"{static_tail}"
            ).encode("latin-1", "strict")

        server_hdr = getattr(self, "_cached_server_hdr", None)
        if server_hdr is None:
            server_hdr = f"Server: {self.version_string()}\r\n"
            self._cached_server_hdr = server_hdr
        return (
            f"{self.protocol_version} {status.value} {status.phrase}\r\n"
            f"{server_hdr}"
            f"Date: {_cached_http_date_now()}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {length}\r\n"
            f"ETag: {etag}\r\n"
            f"Last-Modified: {last_modified}\r\n"
            f"Cache-Control: no-cache"
            f"{static_tail}"
        ).encode("latin-1", "strict")

    def send_header(self, keyword: str, value: str) -> None:
        if keyword.lower() == "connection":
            self._connection_header_sent = True
        super().send_header(keyword, value)

    def date_time_string(self, timestamp: float | None = None) -> str:
        if timestamp is None:
            return _cached_http_date_now()
        return super().date_time_string(timestamp)

    def _append_standard_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Accept-Ranges", "bytes")
        if not getattr(self, "_connection_header_sent", False):
            if getattr(self, "close_connection", False):
                self.send_header("Connection", "close")
            else:
                self.send_header("Connection", "keep-alive")
                if isinstance(self.timeout, (int, float)) and self.timeout > 0:
                    self.send_header("Keep-Alive", f"timeout={max(1, int(self.timeout))}")

    def end_headers(self) -> None:
        self._append_standard_headers()
        self._headers_sent = True
        super().end_headers()

    def _finish_headers_buffered(self) -> bytes:
        """Finalize headers into bytes without writing to the socket yet (for header+body coalescing)."""
        self._append_standard_headers()
        if self.request_version != "HTTP/0.9":
            self._headers_buffer.append(b"\r\n")
        header_bytes = b"".join(self._headers_buffer)
        self._headers_buffer = []
        return header_bytes

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        self.close_connection = True
        try:
            super().send_error(code, message, explain)
        except OSError as exc:
            if not _is_client_disconnect_error(exc):
                raise
            self.close_connection = True

    def _send_empty(self, status: HTTPStatus) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, Any],
        *,
        close: bool = False,
    ) -> None:
        if close:
            if self._request_has_unconsumed_body():
                self._drain_small_request_body()
            self.close_connection = True
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if hasattr(self.wfile, "_sock"):
            header_bytes = self._finish_headers_buffered()
            self._headers_sent = True
            try:
                self.wfile.write(header_bytes + body)
            except OSError as exc:
                self.close_connection = True
                if _is_client_disconnect_error(exc):
                    return
                raise
            except Exception:
                self.close_connection = True
                raise
            return
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError as exc:
            self.close_connection = True
            if _is_client_disconnect_error(exc):
                return
            raise
        except Exception:
            self.close_connection = True
            raise

    def _drain_small_request_body(
        self, max_bytes: int = MAX_METHOD_NOT_ALLOWED_DRAIN_BYTES
    ) -> None:
        """Drain a small unread request body once before closing to avoid Windows TCP RST races."""
        if getattr(self, "_request_body_consumed", False):
            return
        self._request_body_consumed = True
        headers = getattr(self, "headers", None)
        rfile = getattr(self, "rfile", None)
        if headers is None or rfile is None:
            return
        if headers.get("Transfer-Encoding"):
            return
        raw_length = headers.get("Content-Length")
        if not raw_length:
            return
        try:
            content_length = int(raw_length.strip())
        except ValueError:
            return
        if content_length <= 0 or content_length > max_bytes:
            return
        remaining = content_length
        try:
            while remaining > 0:
                chunk = rfile.read(min(remaining, 8192))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (CLIENT_DISCONNECT_ERRORS, OSError):
            pass

    def _send_method_not_allowed(self) -> None:
        # Drain small unread bodies before closing so Windows loopback clients do
        # not hit WinError 10053 TCP RST races while reading the 405 response.
        self._drain_small_request_body()
        # Close the connection because unsupported methods (e.g. POST/PUT) may
        # carry an unread request body that would desynchronize keep-alive.
        self.close_connection = True
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", ALLOWED_METHODS)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        wfile = getattr(self, "wfile", None)
        if wfile is not None and hasattr(wfile, "flush"):
            try:
                wfile.flush()
            except CLIENT_DISCONNECT_ERRORS:
                pass

    def handle_one_request(self) -> None:
        """Handle a single HTTP request with quiet disconnect/timeout handling."""
        self._headers_sent = False
        self._connection_header_sent = False
        self._request_body_consumed = False
        try:
            self.raw_requestline = self.rfile.readline(65537)
            if len(self.raw_requestline) > 65536:
                self.requestline = ""
                self.request_version = self.default_request_version
                self.command = ""
                self.close_connection = True
                self.send_error(HTTPStatus.REQUEST_URI_TOO_LONG)
                return
            if not self.raw_requestline:
                self.close_connection = True
                return
            if not self.parse_request():
                self.close_connection = True
                return
            mname = "do_" + self.command
            if not hasattr(self, mname):
                self._send_method_not_allowed()
                return
            method = getattr(self, mname)
            method()
            if self.close_connection:
                _range_batch.release_all_conn_handles(self)
            wfile = self.wfile
            if type(wfile) is not _SocketWriter or "flush" in wfile.__dict__:
                wfile.flush()
        except OSError as exc:
            self.close_connection = True
            _range_batch.release_all_conn_handles(self)
            if _is_client_disconnect_error(exc):
                return
            if not self._headers_sent:
                try:
                    self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.wfile.flush()
                except OSError:
                    pass
            raise
        except Exception:
            self.close_connection = True
            _range_batch.release_all_conn_handles(self)
            if not self._headers_sent:
                try:
                    self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.wfile.flush()
                except OSError:
                    pass
            raise

    def _get_resolved_path_cache(self) -> _ResolvedPathCache | None:
        cache = getattr(self, "resolved_path_cache", None)
        if cache is not None:
            return cache
        server = getattr(self, "server", None)
        return getattr(server, "resolved_path_cache", None) if server is not None else None

    def _get_interstage_sidecar_cache(self) -> _InterstageSidecarCache:
        cache = getattr(self, "interstage_sidecar_cache", None)
        if cache is not None:
            return cache
        server = getattr(self, "server", None)
        server_cache = getattr(server, "interstage_sidecar_cache", None) if server is not None else None
        return server_cache if server_cache is not None else _DEFAULT_INTERSTAGE_SIDECAR_CACHE

    def _try_serve_dynamic_interstage(self, url_path: str, send_body: bool) -> bool:
        """Dynamically extract and serve `/shaders/<name>.interstage.json` from `<name>.reflect.json`.

        Called only when no static `<name>.interstage.json` exists on disk. Returns True if a
        response was sent, False to fall through to a normal 404.
        """
        if not url_path.startswith("/shaders/") or self.shaders_root is None:
            return False
        rel = url_path[len("/shaders/") :]
        normalized = _normalize_safe_relpath(rel)
        if normalized is None or not normalized.lower().endswith(INTERSTAGE_SIDECAR_SUFFIX):
            return False
        stem = normalized[: -len(INTERSTAGE_SIDECAR_SUFFIX)]
        if not stem or stem.endswith("/"):
            return False
        reflect_rel = f"{stem}{REFLECT_SIDECAR_SUFFIX}"
        reflect_path = safe_resolve(
            self.shaders_root,
            reflect_rel,
            root_resolved=getattr(self, "_shaders_root_resolved", None),
        )
        if reflect_path is None:
            return False
        try:
            st = reflect_path.stat()
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False

        cache = self._get_interstage_sidecar_cache()
        try:
            body, st = cache.get_or_build(reflect_path, realpath=str(reflect_path))
        except (OSError, ValueError):
            return False

        etag = '"interstage-' + "-".join(f"{part:x}" for part in _range_cache.file_identity(st)) + '"'
        last_modified = _format_mtime_http_date(st.st_mtime)
        if_match = self._get_combined_header("If-Match")
        if if_match is not None and not etag_matches_if_match(if_match, etag):
            self._send_precondition_failed(etag, last_modified)
            return True
        if_none_match = self._get_combined_header("If-None-Match")
        if if_none_match and etag_matches_if_none_match(if_none_match, etag):
            self._send_not_modified(etag, last_modified)
            return True

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Cache-Control", "no-cache")
        if not send_body:
            self.end_headers()
            return True
        if hasattr(self.wfile, "_sock"):
            header_bytes = self._finish_headers_buffered()
            self._headers_sent = True
            try:
                self.wfile.write(header_bytes + body)
            except OSError as exc:
                self.close_connection = True
                if _is_client_disconnect_error(exc):
                    return True
                raise
            except Exception:
                self.close_connection = True
                raise
            return True
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError as exc:
            self.close_connection = True
            if _is_client_disconnect_error(exc):
                return True
            raise
        except Exception:
            self.close_connection = True
            raise
        return True

    def _classify_route(
        self, url_path: str
    ) -> tuple[str, Path, Path | None, str, bool] | None:
        """Classify `url_path` into `(mount, root, root_resolved, rel_url, is_boot)`."""
        if url_path == "/":
            return ("web", self.web_root, getattr(self, "_web_root_resolved", None), "index.html", False)
        if url_path.startswith("/data/"):
            return (
                "data",
                self.data_root,
                getattr(self, "_data_root_resolved", None),
                url_path[len("/data/") :],
                False,
            )
        if url_path.startswith("/game/"):
            if self.game_root is None:
                return None
            return (
                "game",
                self.game_root,
                getattr(self, "_game_root_resolved", None),
                url_path[len("/game/") :],
                False,
            )
        if url_path.startswith("/shaders/"):
            if self.shaders_root is None:
                return None
            return (
                "shaders",
                self.shaders_root,
                getattr(self, "_shaders_root_resolved", None),
                url_path[len("/shaders/") :],
                False,
            )
        if url_path.startswith("/boot/"):
            if self.boot_root is None:
                return None
            return (
                "boot",
                self.boot_root,
                getattr(self, "_boot_root_resolved", None),
                url_path[len("/boot/") :],
                True,
            )
        return (
            "web",
            self.web_root,
            getattr(self, "_web_root_resolved", None),
            url_path.lstrip("/"),
            False,
        )

    def _resolve_target(self, url_path: str) -> Path | None | tuple[None, HTTPStatus]:
        """Resolve a URL path to a filesystem target.

        Returns:
            Path on success, None for a generic 404, or (None, status) for an
            explicit error status (e.g. 403 for disallowed `/boot/` extensions).
        """
        if url_path == BCPACK_VIRTUAL_URL and getattr(self, "bcpack_tables_file", None) is not None:
            bc = _stat_valid_bcpack_file(self.bcpack_tables_file)
            return bc[0] if bc is not None else None
        route = self._classify_route(url_path)
        if route is None:
            return None
        _mount, root, root_resolved, rel, is_boot = route
        target = safe_resolve(root, rel, root_resolved=root_resolved)
        if target is None:
            return None
        if is_boot and not _boot_extension_allowed(target):
            return (None, HTTPStatus.FORBIDDEN)
        return target

    def _resolve_target_fast(
        self, url_path: str
    ) -> tuple[
        Path | None,
        str | None,
        str | None,
        tuple[str, str] | None,
        bool,
        HTTPStatus | None,
        bool | None,
    ]:
        """Resolve `url_path` using the bounded LRU cache for verified non-symlink paths.

        Returns `(target, realpath, content_type, cache_key, from_cache, err_status, is_cacheable)`.
        """
        route = self._classify_route(url_path)
        if route is None:
            return (None, None, None, None, False, None, None)
        mount, root, root_resolved, rel, is_boot = route
        normalized = _normalize_safe_relpath(rel)
        if normalized is None:
            return (None, None, None, None, False, None, None)

        path_cache = self._get_resolved_path_cache()
        cache_key: tuple[str, str] | None = None
        if path_cache is not None and root_resolved is not None:
            prefixes = getattr(self, "_mount_cache_prefixes", None)
            mount_prefix = prefixes.get(mount) if prefixes is not None else None
            if mount_prefix is None:
                mount_prefix = f"{mount}:{root_resolved}"
            cache_key = (mount_prefix, normalized)
            cached = path_cache.get_entry(cache_key)
            if cached is not None:
                c_target, c_realpath, c_ctype, c_cacheable = cached
                if is_boot and not _boot_extension_allowed(c_target):
                    return (None, None, None, None, False, HTTPStatus.FORBIDDEN, None)
                return (c_target, c_realpath, c_ctype, cache_key, True, None, c_cacheable)

        try:
            eff_root = root_resolved if root_resolved is not None else root.resolve()
            candidate_raw = eff_root / normalized
            target = candidate_raw.resolve()
            target.relative_to(eff_root)
        except (OSError, ValueError):
            return (None, None, None, None, False, None, None)

        if is_boot and not _boot_extension_allowed(target):
            return (None, None, None, None, False, HTTPStatus.FORBIDDEN, None)

        realpath_str = str(target) if target.is_absolute() else None
        content_type, _ = mimetypes.guess_type(realpath_str or str(target))
        content_type = content_type or "application/octet-stream"
        cacheable = is_cacheable_file_path(target)

        # Only allow caching when candidate_raw was not a symlink/reparse redirect so
        # subsequent hits can verify non-symlink regular file identity in a single os.lstat().
        can_cache = (
            path_cache is not None
            and cache_key is not None
            and realpath_str is not None
            and target == candidate_raw
        )
        return (
            target,
            realpath_str,
            content_type,
            cache_key if can_cache else None,
            False,
            None,
            cacheable,
        )

    def _serve_status(self, send_body: bool) -> None:
        payload = build_status_payload(
            self.web_root,
            self.data_root,
            game_root=self.game_root,
            shaders_root=self.shaders_root,
            boot_root=self.boot_root,
            bcpack_tables_file=getattr(self, "bcpack_tables_file", None),
            allow_stale=getattr(self, "allow_stale", False),
            repo_root=getattr(self, "repo_root", None),
        )
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if not send_body:
            self.end_headers()
            return
        if hasattr(self.wfile, "_sock"):
            header_bytes = self._finish_headers_buffered()
            self._headers_sent = True
            try:
                self.wfile.write(header_bytes + body)
            except OSError as exc:
                self.close_connection = True
                if _is_client_disconnect_error(exc):
                    return
                raise
            except Exception:
                self.close_connection = True
                raise
            return
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError as exc:
            self.close_connection = True
            if _is_client_disconnect_error(exc):
                return
            raise
        except Exception:
            self.close_connection = True
            raise

    def _get_file_handle_cache(self) -> ReadOnlyFileHandleCache | None:
        cache = getattr(self, "file_handle_cache", None)
        if cache is not None:
            return cache
        server = getattr(self, "server", None)
        return getattr(server, "file_handle_cache", None) if server is not None else None

    def _get_combined_header(self, name: str) -> str | None:
        headers = self.headers
        get_combined = getattr(headers, "get_combined", None)
        if get_combined is not None:
            return get_combined(name)
        if hasattr(headers, "get_all"):
            values = headers.get_all(name)
            return ", ".join(values) if values else None
        return headers.get(name)

    def _send_not_modified(self, etag: str, last_modified: str) -> None:
        self.send_response(HTTPStatus.NOT_MODIFIED)
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _send_precondition_failed(self, etag: str, last_modified: str) -> None:
        self.send_response(HTTPStatus.PRECONDITION_FAILED)
        self.send_header("Content-Length", "0")
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _try_sendfile_range(
        self,
        file_fd: int,
        start: int,
        length: int,
        *,
        pending_headers: bytes | None,
        cache: ReadOnlyFileHandleCache | None = None,
        entry: _CachedFileHandle | None = None,
    ) -> tuple[bool, bool]:
        """Attempt POSIX kernel zero-copy `os.sendfile` for large transfers (> chunk size).

        Returns `(completed, headers_already_sent)` so callers fall back cleanly to
        `readinto` without duplicating headers when `os.sendfile` is unavailable or rejected.
        """
        sendfile = getattr(os, "sendfile", None)
        if sendfile is None:
            return (False, False)
        wfile = self.wfile
        if type(wfile) is not _SocketWriter or "write" in wfile.__dict__:
            return (False, False)
        sock = getattr(wfile, "_sock", None)
        if type(sock) is not socket.socket:
            return (False, False)
        try:
            sock_fd = sock.fileno()
        except OSError:
            return (False, False)
        if sock_fd < 0 or file_fd < 0:
            return (False, False)

        headers_sent = False
        if pending_headers is not None:
            sock.sendall(pending_headers)
            self._headers_sent = True
            headers_sent = True

        offset = start
        remaining = length
        timeout = sock.gettimeout()
        while remaining > 0:
            to_send = SENDFILE_CHUNK_BYTES if remaining > SENDFILE_CHUNK_BYTES else remaining
            try:
                sent = sendfile(sock_fd, file_fd, offset, to_send)
            except BlockingIOError:
                _, writable, _ = select.select((), (sock_fd,), (), timeout)
                if not writable:
                    raise TimeoutError("timed out waiting for socket writability during sendfile")
                continue
            except OSError as exc:
                if offset == start and exc.errno in _SENDFILE_FALLBACK_ERRNOS:
                    return (False, headers_sent)
                if cache is not None and entry is not None and not _is_client_disconnect_error(exc):
                    cache.invalidate_entry(entry)
                raise
            if sent <= 0:
                if cache is not None and entry is not None:
                    cache.invalidate_entry(entry)
                self.close_connection = True
                return (True, headers_sent)
            offset += sent
            remaining -= sent
        return (True, headers_sent)

    def _stream_cached_file_range(
        self,
        entry: _CachedFileHandle,
        start: int,
        length: int,
        cache: ReadOnlyFileHandleCache,
        *,
        chunk_bytes: int | None = None,
        pending_headers: bytes | None = None,
    ) -> None:
        effective_chunk = max(
            1,
            chunk_bytes if chunk_bytes is not None else self._get_range_stream_chunk_bytes(),
        )
        offset = start
        remaining = length
        wfile = self.wfile
        if type(wfile) is _SocketWriter and "write" not in wfile.__dict__:
            write = wfile._sock.sendall
        else:
            write = wfile.write
        headers_to_send = pending_headers
        with entry.borrow_fd(hint_offset=start) as reader:
            orig_readers = (
                type(reader).read_at is _ORIG_BORROWED_READ_AT
                and os.read is _ORIG_OS_READ
            )
            if orig_readers and remaining > effective_chunk:
                sf_done, sf_hdrs_sent = self._try_sendfile_range(
                    reader.fd,
                    start,
                    length,
                    pending_headers=headers_to_send,
                    cache=cache,
                    entry=entry,
                )
                if sf_done:
                    return
                if sf_hdrs_sent:
                    headers_to_send = None

            use_readinto = (
                orig_readers
                and reader.can_readinto()
                and hasattr(wfile, "_sock")
            )
            if use_readinto:
                header_len = len(headers_to_send) if headers_to_send else 0
                buf, mv = _get_thread_stream_buffer_and_view(header_len + effective_chunk)
                while remaining > 0:
                    to_read = effective_chunk if remaining > effective_chunk else remaining
                    if headers_to_send is not None:
                        hdr_len = len(headers_to_send)
                        buf[:hdr_len] = headers_to_send
                        try:
                            n = reader.readinto_at(offset, mv[hdr_len : hdr_len + to_read])
                        except OSError:
                            cache.invalidate_entry(entry)
                            raise
                        self._headers_sent = True
                        headers_to_send = None
                        if not n:
                            cache.invalidate_entry(entry)
                            self.close_connection = True
                            write(mv[:hdr_len])
                            break
                        offset += n
                        remaining -= n
                        write(mv[: hdr_len + n])
                    else:
                        try:
                            n = reader.readinto_at(offset, mv[:to_read])
                        except OSError:
                            cache.invalidate_entry(entry)
                            raise
                        if not n:
                            cache.invalidate_entry(entry)
                            self.close_connection = True
                            break
                        offset += n
                        remaining -= n
                        write(mv[:n])
                return

            while remaining > 0:
                to_read = effective_chunk if remaining > effective_chunk else remaining
                try:
                    chunk = reader.read_at(offset, to_read)
                except OSError:
                    cache.invalidate_entry(entry)
                    raise
                if not chunk:
                    # File shrank mid-stream after Content-Length was emitted:
                    # invalidate handle and force socket close so HTTP/1.1 framing stays synced.
                    cache.invalidate_entry(entry)
                    self.close_connection = True
                    if headers_to_send is not None:
                        self._headers_sent = True
                        write(headers_to_send)
                        headers_to_send = None
                    break
                chunk_len = len(chunk)
                offset += chunk_len
                remaining -= chunk_len
                if headers_to_send is not None:
                    self._headers_sent = True
                    write(headers_to_send + chunk)
                    headers_to_send = None
                else:
                    write(chunk)

    def _stream_thread_local_file_range(
        self,
        entry: _ThreadLocalFDEntry,
        start: int,
        length: int,
        tl_cache: ThreadLocalFileHandleCache,
        *,
        chunk_bytes: int | None = None,
        pending_headers: bytes | None = None,
    ) -> None:
        effective_chunk = max(
            1,
            chunk_bytes if chunk_bytes is not None else self._get_range_stream_chunk_bytes(),
        )
        offset = start
        remaining = length
        wfile = self.wfile
        if type(wfile) is _SocketWriter and "write" not in wfile.__dict__:
            write = wfile._sock.sendall
        else:
            write = wfile.write
        headers_to_send = pending_headers

        if remaining > effective_chunk and getattr(os, "sendfile", None) is not None and entry.fd >= 0:
            sf_done, sf_hdrs_sent = self._try_sendfile_range(
                entry.fd,
                start,
                length,
                pending_headers=headers_to_send,
                cache=tl_cache,  # type: ignore[arg-type]
                entry=entry,  # type: ignore[arg-type]
            )
            if sf_done:
                return
            if sf_hdrs_sent:
                headers_to_send = None

        if hasattr(wfile, "_sock") and ((_HAS_PREAD and _HAS_PREADV) or entry.fileio is not None):
            header_len = len(headers_to_send) if headers_to_send else 0
            buf, mv = _get_thread_stream_buffer_and_view(header_len + effective_chunk)
            while remaining > 0:
                to_read = effective_chunk if remaining > effective_chunk else remaining
                if headers_to_send is not None:
                    hdr_len = len(headers_to_send)
                    buf[:hdr_len] = headers_to_send
                    try:
                        n = entry.readinto_at(offset, mv[hdr_len : hdr_len + to_read])
                    except OSError:
                        tl_cache.invalidate_entry(entry)
                        raise
                    self._headers_sent = True
                    headers_to_send = None
                    if not n:
                        tl_cache.invalidate_entry(entry)
                        self.close_connection = True
                        write(mv[:hdr_len])
                        break
                    offset += n
                    remaining -= n
                    write(mv[: hdr_len + n])
                else:
                    try:
                        n = entry.readinto_at(offset, mv[:to_read])
                    except OSError:
                        tl_cache.invalidate_entry(entry)
                        raise
                    if not n:
                        tl_cache.invalidate_entry(entry)
                        self.close_connection = True
                        break
                    offset += n
                    remaining -= n
                    write(mv[:n])
            return

        while remaining > 0:
            to_read = effective_chunk if remaining > effective_chunk else remaining
            try:
                chunk = entry.read_at(offset, to_read)
            except OSError:
                tl_cache.invalidate_entry(entry)
                raise
            if not chunk:
                tl_cache.invalidate_entry(entry)
                self.close_connection = True
                if headers_to_send is not None:
                    self._headers_sent = True
                    write(headers_to_send)
                    headers_to_send = None
                break
            chunk_len = len(chunk)
            offset += chunk_len
            remaining -= chunk_len
            if headers_to_send is not None:
                self._headers_sent = True
                write(headers_to_send + chunk)
                headers_to_send = None
            else:
                write(chunk)

    def _stream_file_range(
        self,
        f: Any,
        length: int,
        *,
        chunk_bytes: int | None = None,
        pending_headers: bytes | None = None,
        start_offset: int | None = None,
    ) -> None:
        effective_chunk = max(
            1,
            chunk_bytes if chunk_bytes is not None else self._get_stream_chunk_bytes(),
        )
        headers_to_send = pending_headers
        wfile = self.wfile
        if type(wfile) is _SocketWriter and "write" not in wfile.__dict__:
            write = wfile._sock.sendall
        else:
            write = wfile.write

        if start_offset is not None and length > effective_chunk and getattr(os, "sendfile", None) is not None:
            fileno_fn = getattr(f, "fileno", None)
            if callable(fileno_fn):
                try:
                    file_fd = fileno_fn()
                except (OSError, ValueError, io.UnsupportedOperation):
                    file_fd = -1
                if file_fd >= 0:
                    sf_done, sf_hdrs_sent = self._try_sendfile_range(
                        file_fd,
                        start_offset,
                        length,
                        pending_headers=headers_to_send,
                    )
                    if sf_done:
                        f.close()
                        return
                    if sf_hdrs_sent:
                        headers_to_send = None

        readinto = getattr(f, "readinto", None)
        use_fast_buffer = callable(readinto) and hasattr(wfile, "_sock")

        remaining = length
        if use_fast_buffer:
            header_len = len(headers_to_send) if headers_to_send else 0
            buf, mv = _get_thread_stream_buffer_and_view(header_len + effective_chunk)
            while remaining > 0:
                to_read = effective_chunk if remaining > effective_chunk else remaining
                if headers_to_send is not None:
                    hdr_len = len(headers_to_send)
                    buf[:hdr_len] = headers_to_send
                    n = readinto(mv[hdr_len : hdr_len + to_read])
                    self._headers_sent = True
                    headers_to_send = None
                    if not n:
                        self.close_connection = True
                        write(mv[:hdr_len])
                        break
                    remaining -= n
                    if remaining == 0:
                        f.close()
                    write(mv[: hdr_len + n])
                else:
                    n = readinto(mv[:to_read])
                    if not n:
                        # File shrank mid-stream after Content-Length was emitted:
                        # force socket close so HTTP/1.1 framing cannot desynchronize.
                        self.close_connection = True
                        break
                    remaining -= n
                    if remaining == 0:
                        # Release the file before the last bytes reach the client: once the
                        # response is complete the file can be replaced or deleted (Windows
                        # refuses to delete a file that is still open).
                        f.close()
                    write(mv[:n])
            return

        while remaining > 0:
            chunk = f.read(min(effective_chunk, remaining))
            if not chunk:
                # File shrank mid-stream after Content-Length was emitted:
                # force socket close so HTTP/1.1 framing cannot desynchronize.
                self.close_connection = True
                if headers_to_send is not None:
                    self._headers_sent = True
                    write(headers_to_send)
                    headers_to_send = None
                break
            remaining -= len(chunk)
            if remaining == 0:
                # Release the file before the last bytes reach the client: once the
                # response is complete the file can be replaced or deleted (Windows
                # refuses to delete a file that is still open).
                f.close()
            if headers_to_send is not None:
                self._headers_sent = True
                write(headers_to_send + chunk)
                headers_to_send = None
            else:
                write(chunk)

    @staticmethod
    def _evaluate_file_request(
        cur_st: os.stat_result,
        *,
        if_match: str | None,
        range_header: str | None,
        if_none_match: str | None,
        if_modified_since: str | None,
        if_range_header: str | None,
    ) -> tuple[str, int, str, str, int, int, int, HTTPStatus]:
        cur_size = cur_st.st_size
        cur_etag, cur_last_modified = _get_cached_stat_metadata(cur_st)

        # RFC 9110 §13.2.2 Step 1: evaluate If-Match (strong comparison) before Range / If-None-Match.
        if if_match is not None and not etag_matches_if_match(if_match, cur_etag):
            return ("412", cur_size, cur_etag, cur_last_modified, 0, 0, 0, HTTPStatus.PRECONDITION_FAILED)

        # Never short-circuit HTTP Range requests to 304 Not Modified: browsers
        # attach cached If-None-Match / If-Modified-Since headers when fetching
        # subsequent slices of large .rpf / .wgsl.pack files, and returning 304
        # starves or corrupts ranged streaming (RFC 9110 §13.1.5 uses If-Range).
        if not range_header:
            if if_none_match:
                if etag_matches_if_none_match(if_none_match, cur_etag):
                    return ("304", cur_size, cur_etag, cur_last_modified, 0, 0, 0, HTTPStatus.NOT_MODIFIED)
            elif if_modified_since and if_modified_since_not_modified(if_modified_since, cur_st.st_mtime):
                return ("304", cur_size, cur_etag, cur_last_modified, 0, 0, 0, HTTPStatus.NOT_MODIFIED)

        apply_range = bool(range_header)
        if apply_range and if_range_header is not None:
            if not if_range_matches(if_range_header, cur_etag, cur_last_modified, cur_st.st_mtime):
                apply_range = False

        cur_start, cur_end = 0, max(cur_size - 1, 0)
        cur_status = HTTPStatus.OK
        if apply_range and range_header:
            range_kind, parsed = parse_byte_range_status(range_header, cur_size)
            if range_kind == "unsatisfiable":
                return (
                    "416",
                    cur_size,
                    cur_etag,
                    cur_last_modified,
                    0,
                    0,
                    0,
                    HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                )
            if range_kind == "ok" and parsed is not None:
                cur_start, cur_end = parsed
                cur_status = HTTPStatus.PARTIAL_CONTENT

        cur_length = (cur_end - cur_start + 1) if cur_size > 0 else 0
        return ("send", cur_size, cur_etag, cur_last_modified, cur_start, cur_end, cur_length, cur_status)

    def _emit_file_headers(
        self,
        cur_status: HTTPStatus,
        content_type: str,
        cur_length: int,
        cur_etag: str,
        cur_last_modified: str,
        cur_start: int,
        cur_end: int,
        cur_size: int,
        *,
        use_fast_headers: bool,
        buffered: bool = False,
    ) -> bytes | None:
        if use_fast_headers and (buffered or hasattr(self.wfile, "_sock")):
            hdr_bytes = self._build_fast_file_headers(
                cur_status,
                content_type,
                cur_length,
                cur_etag,
                cur_last_modified,
                cur_start,
                cur_end,
                cur_size,
            )
            if buffered:
                return hdr_bytes
            self._headers_sent = True
            try:
                self.wfile.write(hdr_bytes)
            except OSError as exc:
                self.close_connection = True
                if _is_client_disconnect_error(exc):
                    return None
                raise
            return None
        self.send_response(cur_status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(cur_length))
        self.send_header("ETag", cur_etag)
        self.send_header("Last-Modified", cur_last_modified)
        self.send_header("Cache-Control", "no-cache")
        if cur_status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {cur_start}-{cur_end}/{cur_size}")
        if buffered:
            return self._finish_headers_buffered()
        self.end_headers()
        return None

    def _evict_resolved_path(
        self, url_path: str, target: Any, target_realpath: str | None,
        path_cache: Any, path_cache_key: tuple[str, str] | None,
        cache: Any, conn_path_cache: dict[str, Any] | None, conn_fd_cache: Any,
    ) -> None:
        if conn_path_cache is not None:
            conn_path_cache.pop(url_path, None)
        if path_cache is not None and path_cache_key is not None:
            path_cache.invalidate(path_cache_key)
        if isinstance(target, Path):
            if cache is not None:
                cache.invalidate(target, realpath=target_realpath)
            if conn_fd_cache is not None:
                conn_fd_cache.invalidate(target, realpath=target_realpath)
        _range_batch.unpin_conn_handle(self, target_realpath)

    def _resolve_and_stat_path(self, url_path: str) -> tuple[Any, ...]:
        """Resolve and stat `url_path` using `_conn_path_cache`, `resolved_path_cache`, and `/game/*` TTL stat."""
        if url_path == BCPACK_VIRTUAL_URL and getattr(self, "bcpack_tables_file", None) is not None:
            bc = _stat_valid_bcpack_file(self.bcpack_tables_file)
            if bc is None:
                return (None, None, None, None, None, False, False, False, HTTPStatus.NOT_FOUND)
            return (bc[0], str(bc[0]), "application/octet-stream", None, bc[1], False, False, False, None)
        path_cache = self._get_resolved_path_cache()
        use_fast_resolve = (
            type(self)._resolve_target is PlayGta6Handler._resolve_target
            and "_resolve_target" not in self.__dict__
        )
        conn_path_cache = getattr(self, "_conn_path_cache", None) if path_cache is not None else None
        if conn_path_cache is not None:
            server = getattr(self, "server", None)
            server_epoch = getattr(server, "_resolved_path_cache_epoch", 0) if server is not None else 0
            if getattr(self, "_conn_path_cache_epoch", -1) != server_epoch:
                conn_path_cache.clear()
                _range_batch.release_all_conn_handles(self)
                self._conn_path_cache_epoch = server_epoch

        if use_fast_resolve:
            conn_hit = conn_path_cache.get(url_path) if conn_path_cache is not None else None
            if conn_hit is not None:
                target, target_realpath, content_type, path_cache_key, is_cacheable, is_immutable_game = conn_hit[:6]
                from_path_cache, err_status = True, None
            else:
                target, target_realpath, content_type, path_cache_key, from_path_cache, err_status, is_cacheable = (
                    self._resolve_target_fast(url_path)
                )
                is_immutable_game = bool(is_cacheable and url_path.startswith("/game/"))
                if (
                    from_path_cache and conn_path_cache is not None and target is not None
                    and target_realpath is not None and content_type is not None
                    and path_cache_key is not None and is_cacheable is not None
                ):
                    if len(conn_path_cache) >= DEFAULT_CONN_PATH_CACHE_SIZE:
                        conn_path_cache.clear()
                    conn_path_cache[url_path] = (
                        target, target_realpath, content_type, path_cache_key, is_cacheable, is_immutable_game, None
                    )
        else:
            resolved = self._resolve_target(url_path)
            if isinstance(resolved, tuple):
                return (None, None, None, None, None, False, False, False, resolved[1])
            target = resolved
            target_realpath = str(target) if (isinstance(target, Path) and target.is_absolute()) else None
            content_type, path_cache_key, from_path_cache, err_status, is_cacheable = None, None, False, None, None
            is_immutable_game = bool(
                isinstance(target, Path) and is_cacheable_file_path(target) and url_path.startswith("/game/")
            )

        if err_status is not None or target is None:
            return (None, None, None, None, None, False, False, False, err_status)

        cache = self._get_file_handle_cache()
        conn_fd_cache = getattr(self, "_conn_fd_cache", None)
        st: Any = None
        used_ttl_stat = False
        if from_path_cache and is_immutable_game and cache is not None and target_realpath is not None:
            cached_st = cache.get_cached_stat(target_realpath)
            if cached_st is not None:
                st, used_ttl_stat = cached_st, True

        if st is None and from_path_cache:
            try:
                st = os.lstat(target_realpath if target_realpath is not None else target)
                if stat.S_ISLNK(st.st_mode):
                    self._evict_resolved_path(
                        url_path, target, target_realpath, path_cache, path_cache_key, cache, conn_path_cache, conn_fd_cache
                    )
                    st, from_path_cache, path_cache_key = None, False, None
                    resolved = self._resolve_target(url_path)
                    if isinstance(resolved, tuple):
                        return (None, None, None, None, None, False, False, False, resolved[1])
                    target = resolved
                    if target is None:
                        return (None, None, None, None, None, False, False, False, None)
                    target_realpath = str(target) if (isinstance(target, Path) and target.is_absolute()) else None
                    content_type = mimetypes.guess_type(target_realpath or str(target))[0] or "application/octet-stream"
                    is_cacheable = is_cacheable_file_path(target) if isinstance(target, Path) else False
                    is_immutable_game = bool(is_cacheable and url_path.startswith("/game/"))
            except OSError:
                self._evict_resolved_path(
                    url_path, target, target_realpath, path_cache, path_cache_key, cache, conn_path_cache, conn_fd_cache
                )
                return (target, None, None, None, None, False, False, False, None)

        if st is None:
            try:
                st = target.stat()
            except OSError:
                self._evict_resolved_path(
                    url_path, target, target_realpath, None, None, cache, conn_path_cache, conn_fd_cache
                )
                return (target, None, None, None, None, False, False, False, None)

        if not stat.S_ISREG(st.st_mode):
            self._evict_resolved_path(
                url_path, target, target_realpath, path_cache if from_path_cache else None,
                path_cache_key, cache, conn_path_cache, conn_fd_cache,
            )
            return (target, None, None, None, None, False, False, False, HTTPStatus.NOT_FOUND)

        cached_st_val = st if used_ttl_stat else None
        if (
            not used_ttl_stat and is_immutable_game and cache is not None
            and target_realpath is not None and (from_path_cache or path_cache_key is not None)
        ):
            cached_st_val = cache.put_cached_stat(target_realpath, st)

        if not from_path_cache and path_cache is not None and path_cache_key is not None and target_realpath and content_type:
            path_cache.put(path_cache_key, target, target_realpath, content_type, is_cacheable=is_cacheable)
            if conn_path_cache is not None and is_cacheable is not None:
                if len(conn_path_cache) >= DEFAULT_CONN_PATH_CACHE_SIZE:
                    conn_path_cache.clear()
                conn_path_cache[url_path] = (
                    target, target_realpath, content_type, path_cache_key, is_cacheable, is_immutable_game, cached_st_val
                )
        elif from_path_cache and conn_path_cache is not None and cached_st_val is not None and url_path in conn_path_cache:
            prev = conn_path_cache[url_path]
            if len(prev) >= 7 and prev[6] is not cached_st_val:
                conn_path_cache[url_path] = (*prev[:6], cached_st_val)

        if content_type is None:
            content_type = mimetypes.guess_type(target_realpath or str(target))[0] or "application/octet-stream"
        target_is_cacheable = (is_cacheable if is_cacheable is not None else is_cacheable_file_path(target)) if isinstance(target, Path) else False
        return (target, target_realpath, content_type, path_cache_key, st, target_is_cacheable, is_immutable_game, used_ttl_stat, None)

    def _serve_file(self, url_path: str, send_body: bool) -> None:
        target, target_realpath, content_type, path_cache_key, st, target_is_cacheable, is_immutable_game, used_ttl_stat, err_status = (
            self._resolve_and_stat_path(url_path)
        )
        if err_status is not None:
            self._send_empty(err_status)
            return
        if target is None or st is None:
            if target is not None and self._try_serve_dynamic_interstage(url_path, send_body):
                return
            self._send_empty(HTTPStatus.NOT_FOUND)
            return

        cache = self._get_file_handle_cache()
        path_cache = self._get_resolved_path_cache()
        conn_path_cache = getattr(self, "_conn_path_cache", None) if path_cache is not None else None
        conn_fd_cache = getattr(self, "_conn_fd_cache", None)
        assert content_type is not None

        headers_obj = self.headers
        if type(headers_obj) is _LazyFastHTTPHeaders:
            hot = headers_obj._hot
            hot_multi = headers_obj._hot_multi
            if hot_multi is not None and "if-match" in hot_multi:
                if_match: str | None = ", ".join(hot_multi["if-match"])
            else:
                if_match = hot.get("if-match")
            range_header = hot.get("range")
            if not range_header:
                if hot_multi is not None and "if-none-match" in hot_multi:
                    if_none_match: str | None = ", ".join(hot_multi["if-none-match"])
                else:
                    if_none_match = hot.get("if-none-match")
                if_modified_since = hot.get("if-modified-since") if not if_none_match else None
            else:
                if_none_match = None
                if_modified_since = None
            if_range_header = hot.get("if-range")
        else:
            if_match = self._get_combined_header("If-Match")
            range_header = headers_obj.get("Range")
            if_none_match = self._get_combined_header("If-None-Match") if not range_header else None
            if_modified_since = (
                headers_obj.get("If-Modified-Since")
                if (not range_header and not if_none_match)
                else None
            )
            if_range_header = headers_obj.get("If-Range")

        action, file_size, etag, last_modified, start, end, length, status = (
            self._evaluate_file_request(
                st,
                if_match=if_match,
                range_header=range_header,
                if_none_match=if_none_match,
                if_modified_since=if_modified_since,
                if_range_header=if_range_header,
            )
        )
        if action == "416" and used_ttl_stat:
            fresh_st, recheck_err = _range_batch.recheck_stat_after_ttl_failure(
                self, url_path, target, target_realpath, path_cache, path_cache_key, cache, conn_path_cache, conn_fd_cache
            )
            if recheck_err is not None or fresh_st is None:
                self._send_empty(recheck_err or HTTPStatus.NOT_FOUND)
                return
            st = fresh_st
            used_ttl_stat = False
            action, file_size, etag, last_modified, start, end, length, status = (
                self._evaluate_file_request(
                    st,
                    if_match=if_match,
                    range_header=range_header,
                    if_none_match=if_none_match,
                    if_modified_since=if_modified_since,
                    if_range_header=if_range_header,
                )
            )
        if action == "412":
            self._send_precondition_failed(etag, last_modified)
            return
        if action == "304":
            self._send_not_modified(etag, last_modified)
            return
        if action == "416":
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Content-Length", "0")
            self.send_header("ETag", etag)
            self.send_header("Last-Modified", last_modified)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        use_fast_headers = self._can_use_fast_response_headers()

        if not send_body or length == 0:
            self._emit_file_headers(
                status,
                content_type,
                length,
                etag,
                last_modified,
                start,
                end,
                file_size,
                use_fast_headers=use_fast_headers,
            )
            return

        can_coalesce_headers = hasattr(self.wfile, "_sock")
        chunk_bytes = (
            self._get_range_stream_chunk_bytes()
            if status == HTTPStatus.PARTIAL_CONTENT
            else self._get_stream_chunk_bytes()
        )

        if cache is not None and isinstance(target, Path) and target_is_cacheable:
            cached_entry, is_pinned = _range_batch.acquire_pinned_or_cached_handle(
                self,
                target,
                st,
                target_realpath,
                cache,
                is_immutable_game=is_immutable_game,
                file_identity_fn=_range_cache.file_identity,
            )
            if cached_entry is not None:
                released = False
                try:
                    pending_hdrs = self._emit_file_headers(
                        status,
                        content_type,
                        length,
                        etag,
                        last_modified,
                        start,
                        end,
                        file_size,
                        use_fast_headers=use_fast_headers,
                        buffered=can_coalesce_headers,
                    )
                    self._stream_cached_file_range(
                        cached_entry,
                        start,
                        length,
                        cache,
                        chunk_bytes=chunk_bytes,
                        pending_headers=pending_hdrs,
                    )
                except OSError as exc:
                    self.close_connection = True
                    if not _is_client_disconnect_error(exc):
                        _range_batch.invalidate_immutable_stat(self, url_path, target_realpath, cache)
                        if is_pinned:
                            released = _range_batch.unpin_conn_handle(self, target_realpath, expected_entry=cached_entry)
                            is_pinned = False
                        raise
                    return
                except Exception:
                    self.close_connection = True
                    _range_batch.invalidate_immutable_stat(self, url_path, target_realpath, cache)
                    if is_pinned:
                        released = _range_batch.unpin_conn_handle(self, target_realpath, expected_entry=cached_entry)
                        is_pinned = False
                    raise
                finally:
                    if is_pinned and cached_entry.retired:
                        released = _range_batch.unpin_conn_handle(self, target_realpath, expected_entry=cached_entry)
                        _range_batch.invalidate_immutable_stat(self, url_path, target_realpath, cache)
                        is_pinned = False
                    if not is_pinned and not released:
                        cache.release(cached_entry)
                return
        elif (
            status == HTTPStatus.PARTIAL_CONTENT
            and cache is not None
            and conn_fd_cache is not None
            and isinstance(target, Path)
            and not target_is_cacheable
        ):
            tl_entry = conn_fd_cache.acquire(target, st, realpath=target_realpath)
            if tl_entry is not None:
                try:
                    pending_hdrs = self._emit_file_headers(
                        status,
                        content_type,
                        length,
                        etag,
                        last_modified,
                        start,
                        end,
                        file_size,
                        use_fast_headers=use_fast_headers,
                        buffered=can_coalesce_headers,
                    )
                    self._stream_thread_local_file_range(
                        tl_entry,
                        start,
                        length,
                        conn_fd_cache,
                        chunk_bytes=chunk_bytes,
                        pending_headers=pending_hdrs,
                    )
                except OSError as exc:
                    self.close_connection = True
                    if _is_client_disconnect_error(exc):
                        return
                    raise
                except Exception:
                    self.close_connection = True
                    raise
                finally:
                    conn_fd_cache.release(tl_entry)
                return

        try:
            f = target.open("rb", buffering=0) if isinstance(target, Path) else target.open("rb")
        except OSError:
            self._send_empty(HTTPStatus.NOT_FOUND)
            return

        try:
            with f:
                try:
                    fstat = os.fstat(f.fileno())
                except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
                    fstat = None
                if fstat is not None and (
                    _range_cache.file_identity(fstat) != _range_cache.file_identity(st)
                ):
                    if not stat.S_ISREG(fstat.st_mode):
                        self._send_empty(HTTPStatus.NOT_FOUND)
                        return
                    action, file_size, etag, last_modified, start, end, length, status = (
                        self._evaluate_file_request(
                            fstat,
                            if_match=if_match,
                            range_header=range_header,
                            if_none_match=if_none_match,
                            if_modified_since=if_modified_since,
                            if_range_header=if_range_header,
                        )
                    )
                    if action == "412":
                        self._send_precondition_failed(etag, last_modified)
                        return
                    if action == "304":
                        self._send_not_modified(etag, last_modified)
                        return
                    if action == "416":
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Content-Length", "0")
                        self.send_header("ETag", etag)
                        self.send_header("Last-Modified", last_modified)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    if length == 0:
                        self._emit_file_headers(
                            status,
                            content_type,
                            length,
                            etag,
                            last_modified,
                            start,
                            end,
                            file_size,
                            use_fast_headers=use_fast_headers,
                        )
                        return
                    chunk_bytes = (
                        self._get_range_stream_chunk_bytes()
                        if status == HTTPStatus.PARTIAL_CONTENT
                        else self._get_stream_chunk_bytes()
                    )

                if start > 0:
                    f.seek(start)
                pending_hdrs = self._emit_file_headers(
                    status,
                    content_type,
                    length,
                    etag,
                    last_modified,
                    start,
                    end,
                    file_size,
                    use_fast_headers=use_fast_headers,
                    buffered=can_coalesce_headers,
                )
                self._stream_file_range(
                    f,
                    length,
                    chunk_bytes=chunk_bytes,
                    pending_headers=pending_hdrs,
                    start_offset=start,
                )
        except OSError as exc:
            self.close_connection = True
            if _is_client_disconnect_error(exc):
                return
            raise
        except Exception:
            self.close_connection = True
            raise

    def _dispatch(self, send_body: bool) -> None:
        raw_path = self.path
        if raw_path.startswith("/") and "?" not in raw_path and "#" not in raw_path:
            url_path = raw_path
        else:
            url_path = urlsplit(raw_path).path
        if url_path == "/api/status":
            self._serve_status(send_body=send_body)
            return
        self._serve_file(url_path, send_body=send_body)

    def _parse_content_length(self) -> tuple[int | None, HTTPStatus | None, str | None]:
        if self.headers.get("Transfer-Encoding"):
            return None, HTTPStatus.LENGTH_REQUIRED, "Content-Length required"
        if hasattr(self.headers, "get_all"):
            raw_values = self.headers.get_all("Content-Length") or []
        else:
            single = self.headers.get("Content-Length")
            raw_values = [single] if single else []
        if not raw_values:
            return None, HTTPStatus.LENGTH_REQUIRED, "Content-Length header required"

        parsed_values: set[int] = set()
        for raw in raw_values:
            cleaned = raw.strip()
            if not cleaned or not (cleaned.isascii() and cleaned.isdigit()):
                return None, HTTPStatus.BAD_REQUEST, "invalid Content-Length header"
            try:
                parsed_values.add(int(cleaned))
            except ValueError:
                return None, HTTPStatus.BAD_REQUEST, "invalid Content-Length header"
        if len(parsed_values) != 1:
            return None, HTTPStatus.BAD_REQUEST, "conflicting Content-Length headers"
        return next(iter(parsed_values)), None, None

    def _handle_dump_post(self, parsed_url: Any) -> None:
        if self.dump_root is None:
            self._drain_small_request_body()  # avoid Windows RST (WinError 10053) on unread body
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "dump endpoint disabled"},
                close=True,
            )
            return

        rel_url_path = parsed_url.path[len(DUMP_URL_PREFIX) :]
        resolved, err_status, err_msg = resolve_dump_target(self.dump_root, rel_url_path)
        if resolved is None:
            self._drain_small_request_body()  # avoid Windows RST (WinError 10053) on unread body
            self._send_json(
                err_status or HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": err_msg or "invalid dump path"},
                close=True,
            )
            return
        target, sanitized_relpath = resolved

        content_length, len_status, len_msg = self._parse_content_length()
        if content_length is None:
            self._send_json(
                len_status or HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": len_msg or "invalid Content-Length"},
                close=True,
            )
            return

        max_bytes = self.max_dump_file_bytes
        if content_length > max_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": "payload exceeds max dump file size"},
                close=True,
            )
            return

        query = parse_qs(parsed_url.query, keep_blank_values=True)
        append_vals = query.get("append", [])
        append_mode = any(v.strip().lower() in ("1", "true", "yes") for v in append_vals)

        if append_mode:
            try:
                existing_size = target.stat().st_size if target.exists() else 0
            except OSError:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": "dump write failed"},
                    close=True,
                )
                return
            if existing_size + content_length > max_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": "payload exceeds max dump file size"},
                    close=True,
                )
                return

        try:
            root_resolved = self.dump_root.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            parent_resolved = target.parent.resolve(strict=True)
            if not parent_resolved.is_relative_to(root_resolved):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "path escapes dump directory"},
                    close=True,
                )
                return
        except OSError:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": "dump write failed"},
                close=True,
            )
            return

        tmp_path: Path | None = None
        bytes_written = 0
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=".pg6_dump_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                remaining = content_length
                chunk_bytes = max(1, self._get_stream_chunk_bytes())
                while remaining > 0:
                    chunk = self.rfile.read(min(chunk_bytes, remaining))
                    if not chunk:
                        self._request_body_consumed = True
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "incomplete request body"},
                            close=True,
                        )
                        return
                    bytes_written += len(chunk)
                    if bytes_written > max_bytes:
                        self._request_body_consumed = True
                        self._send_json(
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"ok": False, "error": "payload exceeds max dump file size"},
                            close=True,
                        )
                        return
                    tmp_file.write(chunk)
                    remaining -= len(chunk)

            # Request body is completely consumed; keep-alive is safe if the client negotiated it.
            self._request_body_consumed = True
            if getattr(self, "_allow_keep_alive", False):
                self.close_connection = False

            with _DUMP_WRITE_LOCK:
                # Re-validate target containment under lock before committing bytes.
                recheck, re_status, re_msg = resolve_dump_target(self.dump_root, rel_url_path)
                if recheck is None:
                    self._send_json(
                        re_status or HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": re_msg or "invalid dump target"},
                        close=True,
                    )
                    return

                cache = self._get_file_handle_cache()
                if cache is not None:
                    cache.invalidate(target)
                server = getattr(self, "server", None)
                registry = getattr(server, "thread_local_fd_registry", None) if server is not None else None
                if registry is not None:
                    registry.invalidate(target)
                path_cache = self._get_resolved_path_cache()
                if path_cache is not None:
                    path_cache.clear()
                if server is not None and hasattr(server, "_resolved_path_cache_epoch"):
                    server._resolved_path_cache_epoch += 1

                if append_mode:
                    current_size = target.stat().st_size if target.exists() else 0
                    if current_size + bytes_written > max_bytes:
                        self._send_json(
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"ok": False, "error": "payload exceeds max dump file size"},
                            close=True,
                        )
                        return
                    with target.open("ab") as dest, tmp_path.open("rb") as src:
                        chunk_bytes = max(1, self._get_stream_chunk_bytes())
                        while True:
                            buf = src.read(chunk_bytes)
                            if not buf:
                                break
                            dest.write(buf)
                    total_bytes = target.stat().st_size
                else:
                    os.replace(tmp_path, target)
                    tmp_path = None
                    total_bytes = bytes_written
        except CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
            return
        except OSError:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": "dump write failed"},
                close=True,
            )
            return
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "path": sanitized_relpath,
                "bytes_written": bytes_written,
                "total_bytes": total_bytes,
            },
        )

    def do_GET(self) -> None:
        self._dispatch(send_body=True)

    def do_HEAD(self) -> None:
        self._dispatch(send_body=False)

    def do_POST(self) -> None:
        parsed_url = urlsplit(self.path)
        if parsed_url.path == RANGE_BATCH_URL:
            _range_batch.handle_range_batch_post(
                self,
                file_identity_fn=_range_cache.file_identity,
                is_disconnect_fn=_is_client_disconnect_error,
            )
            return
        if parsed_url.path.startswith(DUMP_URL_PREFIX):
            self._handle_dump_post(parsed_url)
            return
        self._send_method_not_allowed()

    def do_OPTIONS(self) -> None:
        url_path = urlsplit(self.path).path
        allow = (
            DUMP_ALLOWED_METHODS
            if (
                url_path == RANGE_BATCH_URL
                or (self.dump_root is not None and url_path.startswith(DUMP_URL_PREFIX))
            )
            else ALLOWED_METHODS
        )
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Allow", allow)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that suppresses noisy tracebacks on client disconnects."""

    request_queue_size = 256
    daemon_threads = True
    block_on_close = False

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: Any,
        bind_and_activate: bool = True,
        *,
        file_handle_cache_size: int = DEFAULT_FILE_HANDLE_CACHE_SIZE,
        max_concurrent_fds_per_file: int = DEFAULT_CONCURRENT_FD_POOL_SIZE,
        max_total_open_fds: int | None = DEFAULT_MAX_TOTAL_OPEN_FDS,
        thread_local_fd_cache_size: int = DEFAULT_THREAD_LOCAL_FD_CACHE_SIZE,
        resolved_path_cache_size: int = DEFAULT_RESOLVED_PATH_CACHE_SIZE,
        quiet: bool = False,
        quiet_range: bool = False,
        range_log_interval_seconds: float = DEFAULT_RANGE_LOG_INTERVAL_SECONDS,
    ) -> None:
        if file_handle_cache_size < 0:
            raise ValueError("file_handle_cache_size must be >= 0")
        if max_concurrent_fds_per_file < 1:
            raise ValueError("max_concurrent_fds_per_file must be >= 1")
        if max_total_open_fds is not None and max_total_open_fds < 1:
            raise ValueError("max_total_open_fds must be >= 1")
        if thread_local_fd_cache_size < 0:
            raise ValueError("thread_local_fd_cache_size must be >= 0")
        if resolved_path_cache_size < 0:
            raise ValueError("resolved_path_cache_size must be >= 0")
        if range_log_interval_seconds < 0:
            raise ValueError("range_log_interval_seconds must be >= 0")
        if file_handle_cache_size > 0:
            _ensure_windows_maxstdio()
        self.quiet = bool(quiet)
        self.quiet_range = bool(quiet_range)
        self.range_log_interval_seconds = float(range_log_interval_seconds)
        self._range_log_last_ts = 0.0
        self._range_log_suppressed = 0
        self._resolved_path_cache_epoch = 0
        self.thread_local_fd_cache_size = int(thread_local_fd_cache_size)
        self.thread_local_fd_registry = _ThreadLocalFDRegistry()
        self.file_handle_cache: ReadOnlyFileHandleCache | None = (
            ReadOnlyFileHandleCache(
                max_entries=file_handle_cache_size,
                max_concurrent_fds_per_file=max_concurrent_fds_per_file,
                max_total_open_fds=max_total_open_fds,
            )
            if file_handle_cache_size > 0
            else None
        )
        self.resolved_path_cache: _ResolvedPathCache | None = (
            _ResolvedPathCache(max_entries=resolved_path_cache_size)
            if resolved_path_cache_size > 0
            else None
        )
        self.interstage_sidecar_cache: _InterstageSidecarCache = _InterstageSidecarCache(
            max_entries=DEFAULT_INTERSTAGE_CACHE_SIZE
        )
        super().__init__(
            server_address,
            RequestHandlerClass,
            bind_and_activate=bind_and_activate,
        )

    def server_bind(self) -> None:
        _configure_socket_low_latency(
            getattr(self, "socket", None),
            enable_nodelay=False,
            sndbuf_bytes=SOCKET_SNDBUF_BYTES,
        )
        super().server_bind()

    def server_close(self) -> None:
        registry = getattr(self, "thread_local_fd_registry", None)
        if registry is not None:
            registry.close_all()
        cache = getattr(self, "file_handle_cache", None)
        if cache is not None:
            cache.close_all()
        path_cache = getattr(self, "resolved_path_cache", None)
        if path_cache is not None:
            path_cache.clear()
        if hasattr(self, "_resolved_path_cache_epoch"):
            self._resolved_path_cache_epoch += 1
        interstage_cache = getattr(self, "interstage_sidecar_cache", None)
        if interstage_cache is not None:
            interstage_cache.clear()
        super().server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if _is_client_disconnect_error(exc):
            return
        with _LOG_LOCK:
            try:
                super().handle_error(request, client_address)
            except (OSError, ValueError):
                return


def create_server(
    host: str,
    port: int,
    web_root: Path,
    data_root: Path,
    *,
    game_root: Path | None = None,
    shaders_root: Path | None = None,
    boot_root: Path | None = None,
    bcpack_tables_file: Path | None = None,
    dump_root: Path | None = None,
    max_dump_file_bytes: int = DEFAULT_MAX_DUMP_FILE_BYTES,
    keep_alive_timeout: float | None = None,
    stream_chunk_bytes: int | None = None,
    range_stream_chunk_bytes: int | None = None,
    file_handle_cache_size: int = DEFAULT_FILE_HANDLE_CACHE_SIZE,
    max_concurrent_fds_per_file: int = DEFAULT_CONCURRENT_FD_POOL_SIZE,
    max_total_open_fds: int | None = DEFAULT_MAX_TOTAL_OPEN_FDS,
    thread_local_fd_cache_size: int = DEFAULT_THREAD_LOCAL_FD_CACHE_SIZE,
    resolved_path_cache_size: int = DEFAULT_RESOLVED_PATH_CACHE_SIZE,
    quiet: bool = False,
    quiet_range: bool = False,
    range_log_interval_seconds: float = DEFAULT_RANGE_LOG_INTERVAL_SECONDS,
    allow_stale: bool = False,
    repo_root: Path | None = None,
) -> QuietThreadingHTTPServer:
    if max_dump_file_bytes < 0:
        raise ValueError("max_dump_file_bytes must be >= 0")
    if stream_chunk_bytes is not None and stream_chunk_bytes <= 0:
        raise ValueError("stream_chunk_bytes must be > 0")
    if range_stream_chunk_bytes is not None and range_stream_chunk_bytes <= 0:
        raise ValueError("range_stream_chunk_bytes must be > 0")
    if file_handle_cache_size < 0:
        raise ValueError("file_handle_cache_size must be >= 0")
    if max_concurrent_fds_per_file < 1:
        raise ValueError("max_concurrent_fds_per_file must be >= 1")
    if max_total_open_fds is not None and max_total_open_fds < 1:
        raise ValueError("max_total_open_fds must be >= 1")
    if thread_local_fd_cache_size < 0:
        raise ValueError("thread_local_fd_cache_size must be >= 0")
    if resolved_path_cache_size < 0:
        raise ValueError("resolved_path_cache_size must be >= 0")
    if range_log_interval_seconds < 0:
        raise ValueError("range_log_interval_seconds must be >= 0")
    effective_shaders_root = shaders_root if shaders_root is not None else (data_root / "shaders")
    resolved_roots = {
        "web": _try_resolve_root(web_root),
        "data": _try_resolve_root(data_root),
        "game": _try_resolve_root(game_root),
        "shaders": _try_resolve_root(effective_shaders_root),
        "boot": _try_resolve_root(boot_root),
    }
    mount_cache_prefixes = {
        mount: (f"{mount}:{root_res}" if root_res is not None else None)
        for mount, root_res in resolved_roots.items()
    }
    handler = partial(
        PlayGta6Handler,
        web_root=web_root,
        data_root=data_root,
        game_root=game_root,
        shaders_root=shaders_root,
        boot_root=boot_root,
        bcpack_tables_file=bcpack_tables_file,
        dump_root=dump_root,
        max_dump_file_bytes=max_dump_file_bytes,
        keep_alive_timeout=keep_alive_timeout,
        stream_chunk_bytes=stream_chunk_bytes,
        range_stream_chunk_bytes=range_stream_chunk_bytes,
        quiet=quiet,
        quiet_range=quiet_range,
        range_log_interval_seconds=range_log_interval_seconds,
        allow_stale=allow_stale,
        repo_root=repo_root,
        _resolved_roots=resolved_roots,
        _mount_cache_prefixes=mount_cache_prefixes,
    )
    return QuietThreadingHTTPServer(
        (host, port),
        handler,
        file_handle_cache_size=file_handle_cache_size,
        max_concurrent_fds_per_file=max_concurrent_fds_per_file,
        max_total_open_fds=max_total_open_fds,
        thread_local_fd_cache_size=thread_local_fd_cache_size,
        resolved_path_cache_size=resolved_path_cache_size,
        quiet=quiet,
        quiet_range=quiet_range,
        range_log_interval_seconds=range_log_interval_seconds,
    )


def _load_dotenv_value(repo_root: Path, key: str) -> str | None:
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return None
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            val = v.strip().strip('"').strip("'")
            return val or None
    return None


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_data_raw = os.environ.get("GTA6_DATA_DIR") or _load_dotenv_value(repo_root, "GTA6_DATA_DIR")
    default_data = Path(default_data_raw) if default_data_raw else (repo_root / "local-data")
    if not default_data.is_absolute():
        default_data = (repo_root / default_data).resolve()

    default_game_raw = os.environ.get("GTA6_GAME_DIR") or _load_dotenv_value(repo_root, "GTA6_GAME_DIR")
    default_game = Path(default_game_raw) if default_game_raw else None
    if default_game is not None and not default_game.is_absolute():
        default_game = (repo_root / default_game).resolve()

    default_work_raw = os.environ.get("GTA6_WORK_DIR") or _load_dotenv_value(repo_root, "GTA6_WORK_DIR")
    default_work = Path(default_work_raw) if default_work_raw else (repo_root / "work")
    if not default_work.is_absolute():
        default_work = (repo_root / default_work).resolve()

    parser = argparse.ArgumentParser(description="Local COOP/COEP + HTTP Range server for playgta6web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--web", type=Path, default=repo_root / "web")
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument(
        "--game",
        type=Path,
        default=default_game,
        help="Local Xbox Series game directory served at /game/ (from GTA6_GAME_DIR when set).",
    )
    parser.add_argument(
        "--shaders",
        type=Path,
        default=None,
        help="Shader pack directory served at /shaders/ (default: <data>/shaders).",
    )
    parser.add_argument(
        "--boot",
        type=Path,
        default=None,
        help="Boot-bundle directory served at /boot/ (default: <work>/recomp_build).",
    )
    parser.add_argument("--work", type=Path, default=default_work, help="Work directory used to derive the default --boot path.")
    parser.add_argument("--bcpack-tables", type=Path, default=None, metavar="FILE", help="BCPack .pg6bcpak file served read-only at /data/bcpack.pg6bcpak.")
    parser.add_argument(
        "--allow-dump-dir",
        type=Path,
        default=None,
        help="Opt-in local directory enabling POST /__pg6_dump/<relpath> (disabled by default).",
    )
    parser.add_argument(
        "--max-dump-file-bytes",
        type=int,
        default=DEFAULT_MAX_DUMP_FILE_BYTES,
        help=f"Maximum allowed byte size per file written via POST /__pg6_dump/ (default: {DEFAULT_MAX_DUMP_FILE_BYTES}).",
    )
    parser.add_argument(
        "--range-chunk-bytes",
        type=int,
        default=None,
        help=(
            "Streaming chunk size in bytes for HTTP 206 Partial Content responses "
            f"(default: {RANGE_STREAM_CHUNK_BYTES})."
        ),
    )
    parser.add_argument(
        "--max-concurrent-fds",
        type=int,
        default=DEFAULT_CONCURRENT_FD_POOL_SIZE,
        help=(
            "Maximum concurrent read-only file descriptors pooled per cached file on "
            f"non-pread platforms (default: {DEFAULT_CONCURRENT_FD_POOL_SIZE})."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request HTTP access logs on stderr.",
    )
    parser.add_argument(
        "--quiet-range",
        action="store_true",
        help="Suppress 206 Partial Content Range access logs on stderr while keeping other logs.",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help=(
            "Allow starting the server even when repo-local web/dist/runtime.wasm or a real "
            "shader pack is stale or unstamped (intended ONLY for pure web/ UI iteration)."
        ),
    )
    args = parser.parse_args()

    if args.max_dump_file_bytes < 0:
        parser.error("--max-dump-file-bytes must be >= 0")
    if args.range_chunk_bytes is not None and args.range_chunk_bytes <= 0:
        parser.error("--range-chunk-bytes must be > 0")
    if args.max_concurrent_fds < 1:
        parser.error("--max-concurrent-fds must be >= 1")
    bcpack_tables_file, bcpack_err, bcpack_warn = resolve_server_bcpack_tables(args.bcpack_tables, repo_root=repo_root)
    if bcpack_err:
        print(f"[bcpack] error: {bcpack_err}", file=sys.stderr)
        sys.exit(2)
    if bcpack_warn:
        print(f"[bcpack] warning: {bcpack_warn}", file=sys.stderr)

    args.data.mkdir(parents=True, exist_ok=True)
    shaders_root = args.shaders if args.shaders is not None else (args.data / "shaders")
    boot_root = args.boot if args.boot is not None else (args.work / "recomp_build")
    game_root = args.game if args.game is not None else None
    dump_root = args.allow_dump_dir.resolve() if args.allow_dump_dir is not None else None
    if dump_root is not None:
        dump_root.mkdir(parents=True, exist_ok=True)

    staleness = check_startup_artifact_staleness(repo_root, args.web, shaders_root)
    if isinstance(staleness, dict) and staleness.get("hasStale"):
        stamps_mod = _load_artifact_stamps()
        if not args.allow_stale:
            if stamps_mod is not None and hasattr(stamps_mod, "format_staleness_error"):
                print(stamps_mod.format_staleness_error(staleness), file=sys.stderr)
            else:
                stages_str = ", ".join(staleness.get("staleStages") or [])
                print(
                    f"[stale-artifacts] Refusing to start with stale/unstamped stages ({stages_str}). "
                    "Rebuild with .\\tools\\play_local.ps1 / .\\tools\\build_shader_pack.ps1 "
                    "or pass --allow-stale for pure web/ UI iteration.",
                    file=sys.stderr,
                )
            sys.exit(2)
        else:
            stages_str = ", ".join(staleness.get("staleStages") or [])
            print(
                f"[stale-artifacts] WARNING: starting with --allow-stale despite stale/unstamped "
                f"stages: {stages_str}",
                file=sys.stderr,
            )

    httpd = create_server(
        args.host,
        args.port,
        args.web,
        args.data,
        game_root=game_root,
        shaders_root=shaders_root,
        boot_root=boot_root,
        bcpack_tables_file=bcpack_tables_file,
        dump_root=dump_root,
        max_dump_file_bytes=args.max_dump_file_bytes,
        range_stream_chunk_bytes=args.range_chunk_bytes,
        max_concurrent_fds_per_file=args.max_concurrent_fds,
        quiet=args.quiet,
        quiet_range=args.quiet_range,
        allow_stale=args.allow_stale,
        repo_root=repo_root,
    )
    dump_summary = f", /__pg6_dump={dump_root} (max={args.max_dump_file_bytes}B)" if dump_root is not None else ""
    bcpack_summary = f", {BCPACK_VIRTUAL_URL}={bcpack_tables_file.name}" if bcpack_tables_file is not None else ""
    print(
        f"Serving web={args.web}, /data={args.data}, /shaders={shaders_root}, "
        f"/boot={boot_root}, /game={game_root}{dump_summary}{bcpack_summary} at http://{args.host}:{args.port}/"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
