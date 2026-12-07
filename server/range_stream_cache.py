#!/usr/bin/env python3
"""High-throughput HTTP/1.1 Range streaming cache, FD pool, and header fast-paths.

Extracted from `server/serve_local.py` as a cohesive, single-purpose module:
- `configure_socket_low_latency`: sets `TCP_NODELAY` and `SO_SNDBUF` safely (ignoring `OSError`
  on mock or non-TCP sockets).
- `FastHTTPHeaders` & `parse_http_headers_fast`: RFC 9110-compliant request header parser that
  avoids `email.feedparser` GIL overhead on 8-lane HTTP/1.1 keep-alive Range bursts while
  preserving exact DoS caps (`LineTooLong`, `MAXHEADERS`) and obs-fold fallback.
- `StatMetadataCache`: lock-free-read bounded LRU cache mapping file identity to
  strong `ETag` and RFC 9110 `Last-Modified` strings, plus 1-second HTTP/log date caches.
- `ResolvedPathCache`: bounded LRU cache for verified non-symlink in-root file paths, MIME
  types, and cacheability flags (still verified via `os.lstat()` per request for zero staleness).
- `ReadOnlyFileHandleCache` / `_CachedFileHandle` / `_BorrowedFileReader`: thread-safe bounded
  LRU cache of read-only file descriptors with a per-file concurrent FD pool on non-`pread`
  platforms (Windows), per-FD sequential cursor tracking to skip redundant `os.lseek()`, atomic
  global FD budget enforcement, and zero-leak cleanup on eviction/invalidation/shutdown.
- `get_thread_stream_buffer`: reusable per-thread `bytearray` for zero-alloc `readinto()` +
  header/first-chunk coalesced writes.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import ctypes
from email.utils import formatdate
import errno
import http.client
import io
import os
from pathlib import Path
import socket
import stat
import sys
import threading
import time
from typing import Any, Callable, Iterator

if os.name == "nt":
    import msvcrt

CACHEABLE_IMMUTABLE_SUFFIXES = (
    ".rpf",
    ".rpf9",
    ".pack",
    ".pgim",
    ".wasm",
    ".bk2",
    ".bik",
    ".awc",
    ".ttpf",
    ".reflect.json",
)
DEFAULT_FILE_HANDLE_CACHE_SIZE = 32
DEFAULT_CONCURRENT_FD_POOL_SIZE = 16  # Concurrent read-only FDs per cached file on non-pread OSes
DEFAULT_MAX_TOTAL_OPEN_FDS = 256  # Global open FD budget across all cached entries
DEFAULT_RESOLVED_PATH_CACHE_SIZE = 512  # Bounded LRU cache for verified non-symlink resolved paths
DEFAULT_STAT_METADATA_CACHE_SIZE = 256  # Bounded LRU cache for identity -> (ETag, Last-Modified)
DEFAULT_CONN_BORROWED_HANDLES_MAX = 8  # Per-connection pinned immutable handle cap
IMMUTABLE_STAT_TTL_SECONDS = 5.0  # Monotonic stat TTL for immutable /game/* archives
SOCKET_SNDBUF_BYTES = 1024 * 1024  # 1 MiB TCP send buffer hint for loopback Range throughput

_MAX_HEADER_LINE = getattr(http.client, "_MAXLINE", 65536)
_MAX_HEADERS = getattr(http.client, "_MAXHEADERS", 100)

_STREAM_BUFFERS = threading.local()

_HAS_PREAD = hasattr(os, "pread")
_HAS_PREADV = hasattr(os, "preadv")
_ORIG_OS_READ = os.read

_DATE_CACHE_LOCK = threading.Lock()
_DATE_CACHE_SEC: int = -1
_DATE_CACHE_STR: str = ""

_LOG_DATE_MONTHNAME = (
    None,
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_LOG_DATE_CACHE_LOCK = threading.Lock()
_LOG_DATE_CACHE_SEC: int = -1
_LOG_DATE_CACHE_STR: str = ""


def cached_http_date_now() -> str:
    """Return RFC 9110 Date header string cached at 1-second resolution."""
    global _DATE_CACHE_SEC, _DATE_CACHE_STR
    now_sec = int(time.time())
    if now_sec == _DATE_CACHE_SEC and _DATE_CACHE_STR:
        return _DATE_CACHE_STR
    formatted = formatdate(now_sec, usegmt=True)
    with _DATE_CACHE_LOCK:
        _DATE_CACHE_SEC = now_sec
        _DATE_CACHE_STR = formatted
    return formatted


def cached_log_date_time_now() -> str:
    """Return `BaseHTTPRequestHandler.log_date_time_string()` format cached at 1-second resolution."""
    global _LOG_DATE_CACHE_SEC, _LOG_DATE_CACHE_STR
    now_sec = int(time.time())
    if now_sec == _LOG_DATE_CACHE_SEC and _LOG_DATE_CACHE_STR:
        return _LOG_DATE_CACHE_STR
    year, month, day, hh, mm, ss, _x, _y, _z = time.localtime(now_sec)
    formatted = f"{day:02d}/{_LOG_DATE_MONTHNAME[month]}/{year:04d} {hh:02d}:{mm:02d}:{ss:02d}"
    with _LOG_DATE_CACHE_LOCK:
        _LOG_DATE_CACHE_SEC = now_sec
        _LOG_DATE_CACHE_STR = formatted
    return formatted


def configure_socket_low_latency(
    conn: Any,
    *,
    enable_nodelay: bool = True,
    sndbuf_bytes: int = SOCKET_SNDBUF_BYTES,
) -> None:
    """Configure accepted or listening TCP sockets for low-latency Range streaming.

    Safely ignores `OSError` on mock sockets, socketpairs, or platforms disallowing tuning.
    """
    if conn is None or not hasattr(conn, "setsockopt"):
        return
    if enable_nodelay:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    if sndbuf_bytes > 0:
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf_bytes)
        except OSError:
            pass


class FastHTTPHeaders:
    """Lightweight case-insensitive HTTP/1.1 header container compatible with `Message` reads.

    Avoids `email.feedparser.FeedParser` allocation and GIL overhead on high-rate Range bursts.
    """

    __slots__ = ("_first", "_multi", "_pairs")

    def __init__(self) -> None:
        self._first: dict[str, str] = {}
        self._multi: dict[str, list[str]] = {}
        self._pairs: list[tuple[str, str]] = []

    def add(self, name: str, value: str) -> None:
        self._pairs.append((name, value))
        low = name.lower()
        existing = self._first.get(low)
        if existing is None:
            self._first[low] = value
        else:
            bucket = self._multi.get(low)
            if bucket is None:
                self._multi[low] = [existing, value]
            else:
                bucket.append(value)

    def get(self, name: str, failobj: Any = None) -> Any:
        val = self._first.get(name.lower())
        return failobj if val is None else val

    def get_all(self, name: str, failobj: Any = None) -> list[str] | Any:
        low = name.lower()
        bucket = self._multi.get(low)
        if bucket is not None:
            return list(bucket)
        val = self._first.get(low)
        if val is not None:
            return [val]
        return failobj

    def get_combined(self, name: str) -> str | None:
        """Return a single comma-joined header string without allocating a list on single headers."""
        low = name.lower()
        bucket = self._multi.get(low)
        if bucket is not None:
            return ", ".join(bucket)
        return self._first.get(low)

    def __getitem__(self, name: str) -> str | None:
        return self._first.get(name.lower())

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return name.lower() in self._first

    def __len__(self) -> int:
        return len(self._pairs)

    def __iter__(self) -> Iterator[str]:
        return (k for k, _ in self._pairs)

    def keys(self) -> list[str]:
        return [k for k, _ in self._pairs]

    def values(self) -> list[str]:
        return [v for _, v in self._pairs]

    def items(self) -> list[tuple[str, str]]:
        return list(self._pairs)


def parse_http_headers_fast(
    fp: Any,
    *,
    message_class: type = http.client.HTTPMessage,
) -> FastHTTPHeaders | Any:
    """Parse HTTP/1.1 headers from `fp` with zero `email.feedparser` overhead.

    Enforces `http.client.LineTooLong` (`_MAX_HEADER_LINE`) and `_MAX_HEADERS`, and
    transparently falls back to `http.client._parse_header_lines` for obs-fold lines or
    unusual header syntax so RFC edge-case parity is preserved.
    """
    headers = FastHTTPHeaders()
    raw_lines: list[bytes] = []
    readline = fp.readline
    max_line = _MAX_HEADER_LINE
    max_headers = _MAX_HEADERS
    count = 0

    while True:
        line = readline(max_line + 1)
        if len(line) > max_line:
            raise http.client.LineTooLong("header line")
        if line in (b"\r\n", b"\n", b""):
            return headers
        count += 1
        if count > max_headers:
            raise http.client.HTTPException(f"got more than {max_headers} headers")
        raw_lines.append(line)

        first_byte = line[0]
        if first_byte in (32, 9):  # obs-fold leading SP / HTAB
            break
        colon_idx = line.find(b":")
        if colon_idx <= 0:
            break
        name_b = line[:colon_idx]
        # Reject whitespace in field-name on the fast path; let stdlib fallback handle quirks.
        if b" " in name_b or b"\t" in name_b:
            break
        name = name_b.decode("iso-8859-1")
        val = line[colon_idx + 1 :].decode("iso-8859-1").strip(" \t\r\n")
        headers.add(name, val)

    # Rare fallback path (obs-fold or unusual syntax): finish reading raw lines and delegate.
    while True:
        line = readline(max_line + 1)
        if len(line) > max_line:
            raise http.client.LineTooLong("header line")
        if line in (b"\r\n", b"\n", b""):
            break
        count += 1
        if count > max_headers:
            raise http.client.HTTPException(f"got more than {max_headers} headers")
        raw_lines.append(line)
    return http.client._parse_header_lines(raw_lines, _class=message_class)


_FILE_IDENTITY_USES_CTIME = os.name != "nt"


class CachedFileStat:
    """Monotonic TTL stat snapshot for immutable `/game/*` archives (skips per-206 `os.lstat()`)."""

    __slots__ = (
        "st_mode",
        "st_size",
        "st_mtime_ns",
        "st_mtime",
        "st_dev",
        "st_ino",
        "st_ctime_ns",
        "identity",
        "expires_at",
    )

    def __init__(
        self,
        st_size: int,
        st_mtime_ns: int,
        identity: tuple[int, int, int, int, int],
        expires_at: float,
        *,
        st_mode: int = stat.S_IFREG,
        st_mtime: float | None = None,
    ) -> None:
        self.st_mode = st_mode
        self.st_size = st_size
        self.st_mtime_ns = st_mtime_ns
        self.st_mtime = float(st_mtime_ns // 1_000_000_000) if st_mtime is None else st_mtime
        self.st_dev = identity[0]
        self.st_ino = identity[1]
        self.st_ctime_ns = identity[4]
        self.identity = identity
        self.expires_at = expires_at


def file_identity(st: os.stat_result | CachedFileStat) -> tuple[int, int, int, int, int]:
    """Track file replacement as well as size/time changes for cached descriptors."""
    if type(st) is CachedFileStat:
        return st.identity
    # Some Windows/Python versions expose creation time in stat(), but change
    # time in fstat(). Comparing those values would mismatch the same file.
    ctime_ns = st.st_ctime_ns if _FILE_IDENTITY_USES_CTIME else 0
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, ctime_ns)


def compute_file_etag(st: os.stat_result | CachedFileStat) -> str:
    """Return a deterministic validator for the observed identity and metadata."""
    return '"' + '-'.join(f'{part:x}' for part in file_identity(st)) + '"'


class StatMetadataCache:
    """Thread-safe bounded LRU cache for file identity -> (etag, last_modified).

    Uses a lock-free dict snapshot read on hits (CPython dict `.get()` is atomic) so 8-lane
    Range bursts never contend on a global lock just to compute `ETag` / `Last-Modified`.
    """

    __slots__ = ("_max_entries", "_lock", "_entries", "_fast_map", "_mtime_dates", "_mru_key")

    def __init__(self, max_entries: int = DEFAULT_STAT_METADATA_CACHE_SIZE) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[int, int, int, int, int], tuple[str, str]] = OrderedDict()
        self._fast_map: dict[tuple[int, int, int, int, int], tuple[str, str]] = {}
        self._mtime_dates: OrderedDict[int, str] = OrderedDict()
        self._mru_key: tuple[int, int, int, int, int] | None = None

    def format_mtime_http_date(self, mtime: float) -> str:
        """Return RFC 9110 Last-Modified HTTP-date cached by integer mtime second."""
        sec = int(mtime)
        # Lock-free read fast path
        cached = self._mtime_dates.get(sec)
        if cached is not None:
            return cached
        formatted = formatdate(sec, usegmt=True)
        with self._lock:
            existing = self._mtime_dates.get(sec)
            if existing is not None:
                return existing
            self._mtime_dates[sec] = formatted
            while len(self._mtime_dates) > self._max_entries:
                self._mtime_dates.popitem(last=False)
        return formatted

    def get_etag_and_last_modified(self, st: os.stat_result | CachedFileStat) -> tuple[str, str]:
        """Return deterministic strong `(ETag, Last-Modified)` for `st` with lock-free cache hits."""
        key = file_identity(st)
        cached = self._fast_map.get(key)
        if cached is not None:
            return cached
        etag = compute_file_etag(st)
        last_modified = self.format_mtime_http_date(st.st_mtime)
        pair = (etag, last_modified)
        with self._lock:
            existed = key in self._entries
            self._entries[key] = pair
            if existed and self._mru_key != key:
                self._entries.move_to_end(key)
            self._mru_key = key
            self._fast_map[key] = pair
            while len(self._entries) > self._max_entries:
                evicted_key, _ = self._entries.popitem(last=False)
                if evicted_key == self._mru_key:
                    self._mru_key = None
                self._fast_map.pop(evicted_key, None)
        return pair

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._fast_map.clear()
            self._mtime_dates.clear()
            self._mru_key = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_DEFAULT_STAT_METADATA_CACHE = StatMetadataCache()


def format_mtime_http_date(mtime: float) -> str:
    """Return RFC 9110 Last-Modified HTTP-date cached by integer mtime second."""
    return _DEFAULT_STAT_METADATA_CACHE.format_mtime_http_date(mtime)


def get_cached_stat_metadata(st: os.stat_result | CachedFileStat) -> tuple[str, str]:
    """Return cached `(ETag, Last-Modified)` pair for `os.stat_result` or `CachedFileStat`."""
    return _DEFAULT_STAT_METADATA_CACHE.get_etag_and_last_modified(st)


def is_cacheable_file_path(path: Path) -> bool:
    """Return True for large immutable asset suffixes eligible for FD caching."""
    return path.name.lower().endswith(CACHEABLE_IMMUTABLE_SUFFIXES)


class ResolvedPathCache:
    """Thread-safe bounded LRU cache for verified non-symlink in-root file paths.

    Eliminates redundant per-request `Path.resolve()` (`nt._getfinalpathname`),
    `mimetypes.guess_type()`, and suffix cacheability checks while remaining zero-staleness:
    callers still `os.lstat()` the cached path on every request and immediately evict on
    missing/non-regular/symlink changes.
    """

    __slots__ = ("_max_entries", "_lock", "_entries", "_mru_key")

    def __init__(self, max_entries: int = DEFAULT_RESOLVED_PATH_CACHE_SIZE) -> None:
        self._max_entries = max(0, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], tuple[Path, str, str, bool]] = OrderedDict()
        self._mru_key: tuple[str, str] | None = None

    def get(self, key: tuple[str, str]) -> tuple[Path, str, str] | None:
        """Backwards-compatible 3-tuple getter `(target, realpath, content_type)`."""
        entry = self.get_entry(key)
        if entry is None:
            return None
        return (entry[0], entry[1], entry[2])

    def get_entry(self, key: tuple[str, str]) -> tuple[Path, str, str, bool] | None:
        """Return `(target, realpath, content_type, is_cacheable)` or None."""
        if self._max_entries <= 0:
            return None
        with self._lock:
            val = self._entries.get(key)
            if val is not None and self._mru_key != key:
                self._entries.move_to_end(key)
                self._mru_key = key
            return val

    def put(
        self,
        key: tuple[str, str],
        target: Path,
        realpath: str,
        content_type: str,
        is_cacheable: bool | None = None,
    ) -> None:
        if self._max_entries <= 0:
            return
        cacheable = is_cacheable_file_path(target) if is_cacheable is None else bool(is_cacheable)
        with self._lock:
            existed = key in self._entries
            self._entries[key] = (target, realpath, content_type, cacheable)
            if existed and self._mru_key != key:
                self._entries.move_to_end(key)
            self._mru_key = key
            while len(self._entries) > self._max_entries:
                evicted_key, _ = self._entries.popitem(last=False)
                if evicted_key == self._mru_key:
                    self._mru_key = None

    def invalidate(self, key: tuple[str, str]) -> None:
        if self._max_entries <= 0:
            return
        with self._lock:
            self._entries.pop(key, None)
            if key == self._mru_key:
                self._mru_key = None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._mru_key = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def get_thread_stream_buffer(chunk_bytes: int) -> bytearray:
    """Return a reusable per-thread `bytearray` of at least `chunk_bytes` for zero-alloc streaming."""
    buf: bytearray | None = getattr(_STREAM_BUFFERS, "buf", None)
    if buf is None or len(buf) < chunk_bytes:
        buf = bytearray(chunk_bytes)
        _STREAM_BUFFERS.buf = buf
    return buf


def _make_unowned_fileio(fd: int) -> io.FileIO | None:
    try:
        return io.FileIO(fd, "rb", closefd=False)
    except OSError:
        return None


def _close_fileio_safely(fio: io.FileIO | None) -> None:
    if fio is None:
        return
    try:
        fio.close()
    except OSError:
        pass


_WIN32_KERNEL32: Any | None = None
_WIN32_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_WIN32_GENERIC_READ = 0x80000000
_WIN32_FILE_SHARE_ALL = 0x01 | 0x02 | 0x04  # READ | WRITE | DELETE
_WIN32_OPEN_EXISTING = 3
_WIN32_FILE_ATTRIBUTE_NORMAL = 0x80
_WIN32_FILE_FLAG_RANDOM_ACCESS = 0x10000000


def _get_win32_kernel32() -> Any | None:
    global _WIN32_KERNEL32
    if os.name != "nt":
        return None
    if _WIN32_KERNEL32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        _WIN32_KERNEL32 = k32
    return _WIN32_KERNEL32


def _open_readonly_fd(path: Path) -> int:
    """Open `path` read-only with delete/write sharing on Windows for safe FD caching."""
    path_str = str(path)
    if os.name == "nt":
        k32 = _get_win32_kernel32()
        if k32 is not None:
            handle = k32.CreateFileW(
                path_str,
                _WIN32_GENERIC_READ,
                _WIN32_FILE_SHARE_ALL,
                None,
                _WIN32_OPEN_EXISTING,
                _WIN32_FILE_ATTRIBUTE_NORMAL | _WIN32_FILE_FLAG_RANDOM_ACCESS,
                None,
            )
            if handle is not None and handle != _WIN32_INVALID_HANDLE_VALUE:
                try:
                    return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
                except OSError:
                    k32.CloseHandle(handle)
    return os.open(path_str, os.O_RDONLY | getattr(os, "O_BINARY", 0))


_DEFAULT_OPEN_READONLY_FD = _open_readonly_fd


def _close_fd_safely(fd: int | None) -> None:
    if fd is None or fd < 0:
        return
    try:
        os.close(fd)
    except OSError:
        pass


# Runtime hooks allow `serve_local` tests that monkeypatch `serve_local._HAS_PREAD` or
# `serve_local._open_readonly_fd` to continue functioning seamlessly after extraction.
_has_pread_hook: Callable[[], bool] | None = None
_open_readonly_fd_hook: Callable[[Path], int] | None = None


def bind_runtime_hooks(
    *,
    has_pread: Callable[[], bool] | None = None,
    open_readonly_fd: Callable[[Path], int] | None = None,
) -> None:
    """Bind optional lookup hooks used by `serve_local` for monkeypatch compatibility."""
    global _has_pread_hook, _open_readonly_fd_hook
    _has_pread_hook = has_pread
    _open_readonly_fd_hook = open_readonly_fd


def _effective_has_pread() -> bool:
    for mod_name in ("serve_local", "server.serve_local"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            val = getattr(mod, "_HAS_PREAD", _HAS_PREAD)
            if bool(val) != _HAS_PREAD:
                return bool(val)
    if _has_pread_hook is not None:
        return bool(_has_pread_hook())
    return _HAS_PREAD


def _effective_open_readonly_fd(path: Path) -> int:
    if _open_readonly_fd is not _DEFAULT_OPEN_READONLY_FD:
        return _open_readonly_fd(path)
    for mod_name in ("serve_local", "server.serve_local"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            fn = getattr(mod, "_open_readonly_fd", None)
            if fn is not None and fn is not _DEFAULT_OPEN_READONLY_FD:
                return fn(path)
    if _open_readonly_fd_hook is not None:
        return _open_readonly_fd_hook(path)
    return _open_readonly_fd(path)


class _BorrowedFileReader:
    """Per-transfer reader over a borrowed read-only file descriptor."""

    __slots__ = ("_fd", "_io_lock", "_use_pread", "_cursor", "_shared_cursor", "_fileio")

    def __init__(
        self,
        fd: int,
        *,
        io_lock: threading.Lock | None,
        use_pread: bool,
        fileio: io.FileIO | None = None,
        initial_cursor: int | None = None,
        shared_cursor: list[int | None] | None = None,
    ) -> None:
        self._fd = fd
        self._io_lock = io_lock
        self._use_pread = use_pread
        self._cursor: int | None = initial_cursor
        self._shared_cursor = shared_cursor
        self._fileio = fileio

    @property
    def fd(self) -> int:
        return self._fd

    def can_readinto(self) -> bool:
        if self._use_pread:
            return _HAS_PREADV
        return self._fileio is not None

    def readinto_at(self, offset: int, mv: memoryview) -> int:
        if self._use_pread and _HAS_PREADV:
            return int(os.preadv(self._fd, (mv,), offset))
        fio = self._fileio
        if fio is None:
            chunk = self.read_at(offset, len(mv))
            n = len(chunk)
            if n:
                mv[:n] = chunk
            return n
        if self._io_lock is not None:
            shared = self._shared_cursor
            with self._io_lock:
                if shared is None or shared[0] != offset:
                    os.lseek(self._fd, offset, os.SEEK_SET)
                try:
                    n = fio.readinto(mv)
                except OSError:
                    if shared is not None:
                        shared[0] = None
                    raise
                n_int = int(n or 0)
                if shared is not None:
                    shared[0] = offset + n_int
                return n_int
        if self._cursor != offset:
            os.lseek(self._fd, offset, os.SEEK_SET)
        try:
            n = fio.readinto(mv)
        except OSError:
            self._cursor = None
            raise
        n_int = int(n or 0)
        self._cursor = offset + n_int
        return n_int

    def read_at(self, offset: int, size: int) -> bytes:
        if self._use_pread:
            return os.pread(self._fd, size, offset)
        if self._io_lock is not None:
            shared = self._shared_cursor
            with self._io_lock:
                if shared is None or shared[0] != offset:
                    os.lseek(self._fd, offset, os.SEEK_SET)
                try:
                    chunk = os.read(self._fd, size)
                except OSError:
                    if shared is not None:
                        shared[0] = None
                    raise
                if shared is not None:
                    shared[0] = offset + len(chunk)
                return chunk
        if self._cursor != offset:
            os.lseek(self._fd, offset, os.SEEK_SET)
        try:
            chunk = os.read(self._fd, size)
        except OSError:
            self._cursor = None
            raise
        self._cursor = offset + len(chunk)
        return chunk


_ORIG_BORROWED_READ_AT = _BorrowedFileReader.read_at


class _CachedFileHandle:
    """Refcounted read-only file descriptor entry guarded by path and file identity.

    On platforms with `os.pread`, all concurrent readers share the single primary FD
    lock-free. On non-`pread` platforms (notably Windows), a bounded lazy per-entry pool
    grants each concurrent reader its own dedicated read-only FD (up to
    `max_concurrent_fds`) with per-FD sequential cursor tracking so 8-lane HTTPFS Range
    transfers never serialize behind `io_lock` and skip redundant `os.lseek()` syscalls.
    """

    __slots__ = (
        "realpath",
        "size",
        "mtime_ns",
        "identity",
        "key",
        "fd",
        "io_lock",
        "refcount",
        "retired",
        "max_concurrent_fds",
        "_pool_lock",
        "_primary_users",
        "_primary_cursor",
        "_idle_pool_fds",
        "_active_pool_fds",
        "_pending_pool_opens",
        "_fd_fileios",
        "_fd_cursors",
        "_on_before_pool_open",
        "_on_pool_fd_opened",
        "_on_pool_open_aborted",
        "_on_pool_fd_closed",
    )

    def __init__(
        self,
        realpath: str,
        size: int,
        mtime_ns: int,
        fd: int,
        identity: tuple[int, int, int, int, int],
        *,
        max_concurrent_fds: int = DEFAULT_CONCURRENT_FD_POOL_SIZE,
        on_before_pool_open: Callable[[], bool] | None = None,
        on_pool_fd_opened: Callable[[], None] | None = None,
        on_pool_open_aborted: Callable[[], None] | None = None,
        on_pool_fd_closed: Callable[[int], None] | None = None,
    ) -> None:
        self.realpath = realpath
        self.size = size
        self.mtime_ns = mtime_ns
        self.identity = identity
        self.key = (realpath, identity)
        self.fd = fd
        self.io_lock = threading.Lock()
        self.refcount = 1
        self.retired = False
        self.max_concurrent_fds = max(1, max_concurrent_fds)
        self._pool_lock = threading.Lock()
        self._primary_users = 0
        self._primary_cursor: list[int | None] = [0]
        self._idle_pool_fds: list[int] = []
        self._active_pool_fds = 0
        self._pending_pool_opens = 0
        self._fd_fileios: dict[int, io.FileIO] = {}
        self._fd_cursors: dict[int, int | None] = {}
        primary_fio = _make_unowned_fileio(fd)
        if primary_fio is not None:
            self._fd_fileios[fd] = primary_fio
        self._on_before_pool_open = on_before_pool_open
        self._on_pool_fd_opened = on_pool_fd_opened
        self._on_pool_open_aborted = on_pool_open_aborted
        self._on_pool_fd_closed = on_pool_fd_closed

    def _register_fileio_locked(self, fd: int) -> io.FileIO | None:
        fio = self._fd_fileios.get(fd)
        if fio is None and fd >= 0:
            fio = _make_unowned_fileio(fd)
            if fio is not None:
                self._fd_fileios[fd] = fio
        return fio

    def _pop_fileio_locked(self, fd: int) -> io.FileIO | None:
        self._fd_cursors.pop(fd, None)
        return self._fd_fileios.pop(fd, None)

    def try_donate_pooled_fd(self, fd: int) -> bool:
        """Accept an already-opened, validated FD into the idle pool during cold-miss races."""
        with self._pool_lock:
            if self.retired or self.fd < 0:
                return False
            total_fds = (
                1
                + len(self._idle_pool_fds)
                + self._active_pool_fds
                + self._pending_pool_opens
            )
            if total_fds >= self.max_concurrent_fds:
                return False
            self._register_fileio_locked(fd)
            self._fd_cursors[fd] = 0
            self._idle_pool_fds.append(fd)
            return True

    def evict_one_idle_pool_fd(self) -> int | None:
        """Pop one idle pooled FD for global FD budget reclamation, or return None."""
        fio: io.FileIO | None = None
        fd: int | None = None
        with self._pool_lock:
            if not self._idle_pool_fds:
                return None
            fd = self._idle_pool_fds.pop(0)
            fio = self._pop_fileio_locked(fd)
        _close_fileio_safely(fio)
        return fd

    def mark_retired(self) -> list[int]:
        """Mark entry retired and detach any idle pooled FDs for immediate closure."""
        fios: list[io.FileIO] = []
        with self._pool_lock:
            self.retired = True
            if not self._idle_pool_fds:
                return []
            idle = list(self._idle_pool_fds)
            self._idle_pool_fds.clear()
            for idle_fd in idle:
                fio = self._pop_fileio_locked(idle_fd)
                if fio is not None:
                    fios.append(fio)
        for fio in fios:
            _close_fileio_safely(fio)
        return idle

    def detach_fd(self) -> int | None:
        fio: io.FileIO | None = None
        with self._pool_lock:
            fd = self.fd
            if fd < 0:
                return None
            self.fd = -1
            fio = self._pop_fileio_locked(fd)
        _close_fileio_safely(fio)
        return fd

    def detach_all_fds(self) -> tuple[int | None, list[int]]:
        """Detach primary FD and any remaining idle pooled FDs."""
        fios: list[io.FileIO] = []
        with self._pool_lock:
            primary_fd: int | None = None
            if self.fd >= 0:
                primary_fd = self.fd
                self.fd = -1
                fio = self._pop_fileio_locked(primary_fd)
                if fio is not None:
                    fios.append(fio)
            if self._idle_pool_fds:
                idle = list(self._idle_pool_fds)
                self._idle_pool_fds.clear()
                for idle_fd in idle:
                    fio = self._pop_fileio_locked(idle_fd)
                    if fio is not None:
                        fios.append(fio)
            else:
                idle = []
        for fio in fios:
            _close_fileio_safely(fio)
        return primary_fd, idle

    @contextlib.contextmanager
    def borrow_fd(self, *, hint_offset: int | None = None) -> Iterator[_BorrowedFileReader]:
        """Borrow a dedicated reader for an entire Range transfer.

        - When `_effective_has_pread()` is True, uses lock-free `os.pread(self.fd, ...)` with
          zero pool expansion.
        - When `_effective_has_pread()` is False, uses the primary FD when uncontended
          (sequential reads open only 1 FD), pops an idle pooled FD (preferring one whose cursor
          already sits at `hint_offset`), or lazily opens a new read-only FD up to
          `max_concurrent_fds`. If all pooled FDs are busy, cleanly falls back to the primary FD
          guarded by `self.io_lock`.
        """
        if _effective_has_pread():
            fd = self.fd
            if fd < 0:
                raise OSError(errno.EBADF, "cached file handle is closed")
            yield _BorrowedFileReader(fd, io_lock=None, use_pread=True)
            return

        is_pooled = False
        needs_open = False
        fd = -1
        fio: io.FileIO | None = None
        initial_cursor: int | None = None
        with self._pool_lock:
            if self.fd < 0:
                raise OSError(errno.EBADF, "cached file handle is closed")
            if self._primary_users == 0:
                self._primary_users = 1
                fd = self.fd
                fio = self._register_fileio_locked(fd)
            elif self._idle_pool_fds:
                chosen_idx = -1
                if hint_offset is not None and len(self._idle_pool_fds) > 1:
                    for idx in range(len(self._idle_pool_fds) - 1, -1, -1):
                        if self._fd_cursors.get(self._idle_pool_fds[idx]) == hint_offset:
                            chosen_idx = idx
                            break
                fd = self._idle_pool_fds.pop(chosen_idx)
                initial_cursor = self._fd_cursors.get(fd)
                self._active_pool_fds += 1
                is_pooled = True
                fio = self._register_fileio_locked(fd)
            elif (
                not self.retired
                and (
                    1
                    + len(self._idle_pool_fds)
                    + self._active_pool_fds
                    + self._pending_pool_opens
                )
                < self.max_concurrent_fds
            ):
                self._pending_pool_opens += 1
                needs_open = True
            else:
                self._primary_users += 1
                fd = self.fd
                fio = self._register_fileio_locked(fd)

        if needs_open:
            new_fd: int | None = None
            opened_ok = False
            budget_ok = True
            if self._on_before_pool_open is not None:
                budget_ok = bool(self._on_before_pool_open())
            if budget_ok:
                try:
                    candidate_fd = _effective_open_readonly_fd(Path(self.realpath))
                    try:
                        fstat = os.fstat(candidate_fd)
                        if (
                            stat.S_ISREG(fstat.st_mode)
                            and file_identity(fstat) == self.identity
                        ):
                            new_fd = candidate_fd
                            opened_ok = True
                        else:
                            _close_fd_safely(candidate_fd)
                    except OSError:
                        _close_fd_safely(candidate_fd)
                except OSError:
                    opened_ok = False

            discard_fd: int | None = None
            notify_opened = False
            with self._pool_lock:
                self._pending_pool_opens -= 1
                if opened_ok and new_fd is not None and not self.retired:
                    self._active_pool_fds += 1
                    fd = new_fd
                    fio = self._register_fileio_locked(fd)
                    initial_cursor = 0
                    is_pooled = True
                    notify_opened = True
                else:
                    if new_fd is not None:
                        discard_fd = new_fd
                    self._primary_users += 1
                    fd = self.fd
                    fio = self._register_fileio_locked(fd)

            if discard_fd is not None:
                _close_fd_safely(discard_fd)
            if notify_opened:
                if self._on_pool_fd_opened is not None:
                    self._on_pool_fd_opened()
            elif budget_ok and self._on_pool_open_aborted is not None:
                self._on_pool_open_aborted()

        reader = _BorrowedFileReader(
            fd,
            io_lock=None if is_pooled else self.io_lock,
            use_pread=False,
            fileio=fio,
            initial_cursor=initial_cursor if is_pooled else None,
            shared_cursor=None if is_pooled else self._primary_cursor,
        )
        try:
            yield reader
        finally:
            fd_to_close: int | None = None
            fio_to_close: io.FileIO | None = None
            with self._pool_lock:
                if is_pooled:
                    self._active_pool_fds -= 1
                    if self.retired:
                        fd_to_close = fd
                        fio_to_close = self._pop_fileio_locked(fd)
                    else:
                        self._fd_cursors[fd] = reader._cursor
                        self._idle_pool_fds.append(fd)
                else:
                    self._primary_users -= 1
            if fio_to_close is not None:
                _close_fileio_safely(fio_to_close)
            if fd_to_close is not None:
                _close_fd_safely(fd_to_close)
                if self._on_pool_fd_closed is not None:
                    self._on_pool_fd_closed(1)

    def read_at(self, offset: int, size: int) -> bytes:
        if _effective_has_pread():
            return os.pread(self.fd, size, offset)
        with self.borrow_fd(hint_offset=offset) as reader:
            return reader.read_at(offset, size)


class ReadOnlyFileHandleCache:
    """Thread-safe bounded LRU cache of read-only file descriptors for large Range assets.

    Entries are validated against path and file identity on every acquire;
    stale entries are immediately retired and closed once in-flight reads release them.
    """

    def __init__(
        self,
        max_entries: int = DEFAULT_FILE_HANDLE_CACHE_SIZE,
        *,
        max_concurrent_fds_per_file: int = DEFAULT_CONCURRENT_FD_POOL_SIZE,
        max_total_open_fds: int | None = DEFAULT_MAX_TOTAL_OPEN_FDS,
        immutable_stat_ttl_seconds: float = IMMUTABLE_STAT_TTL_SECONDS,
    ) -> None:
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        if max_concurrent_fds_per_file < 1:
            raise ValueError("max_concurrent_fds_per_file must be >= 1")
        if max_total_open_fds is not None and max_total_open_fds < 1:
            raise ValueError("max_total_open_fds must be >= 1")
        if immutable_stat_ttl_seconds < 0:
            raise ValueError("immutable_stat_ttl_seconds must be >= 0")
        self._max_entries = max_entries
        self._max_concurrent_fds_per_file = max_concurrent_fds_per_file
        self._max_total_open_fds = max_total_open_fds
        self._immutable_stat_ttl = float(immutable_stat_ttl_seconds)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CachedFileHandle] = OrderedDict()
        self._mru_key: str | None = None
        self._stat_cache: dict[str, CachedFileStat] = {}
        self._stat_cache_max = max(256, max_entries * 2)
        self._closed = False
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._invalidations = 0
        self._open_handles = 0
        self._pooled_handles = 0
        self._pool_opens = 0
        self._reserved_pool_opens = 0

    def get_cached_stat(
        self, realpath: str, *, now: float | None = None
    ) -> CachedFileStat | None:
        """Return non-expired `CachedFileStat` for an immutable `/game/*` path (lock-free read)."""
        if self._immutable_stat_ttl <= 0.0:
            return None
        entry = self._stat_cache.get(realpath)
        if entry is None:
            return None
        cur_now = time.monotonic() if now is None else now
        if cur_now < entry.expires_at:
            return entry
        self._stat_cache.pop(realpath, None)
        return None

    def put_cached_stat(
        self, realpath: str, st: os.stat_result | CachedFileStat, *, now: float | None = None
    ) -> CachedFileStat:
        """Cache `(st_size, st_mtime_ns, file_identity)` with monotonic TTL for immutable `/game/*`."""
        cur_now = time.monotonic() if now is None else now
        ident = file_identity(st)
        entry = CachedFileStat(
            st.st_size,
            st.st_mtime_ns,
            ident,
            cur_now + self._immutable_stat_ttl,
            st_mode=st.st_mode,
            st_mtime=st.st_mtime,
        )
        if self._immutable_stat_ttl > 0.0:
            with self._lock:
                if not self._closed:
                    if len(self._stat_cache) >= self._stat_cache_max and realpath not in self._stat_cache:
                        try:
                            self._stat_cache.pop(next(iter(self._stat_cache)), None)
                        except StopIteration:
                            pass
                    self._stat_cache[realpath] = entry
        return entry

    def invalidate_cached_stat(self, realpath: str) -> None:
        """Immediately evict cached immutable stat for `realpath`."""
        self._stat_cache.pop(realpath, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _trim_idle_pooled_fds_locked(self, target_max_open: int, fds_to_close: list[int]) -> None:
        """Reclaim idle pooled FDs from least-recently-used entries under `self._lock`."""
        if self._open_handles <= target_max_open:
            return
        for entry in self._entries.values():
            while self._open_handles > target_max_open:
                evicted_fd = entry.evict_one_idle_pool_fd()
                if evicted_fd is None:
                    break
                self._open_handles -= 1
                self._pooled_handles -= 1
                fds_to_close.append(evicted_fd)
            if self._open_handles <= target_max_open:
                break

    def _reserve_global_pool_fd_budget(self) -> bool:
        """Atomically reserve one pooled FD slot within `max_total_open_fds`."""
        limit = self._max_total_open_fds
        if limit is None:
            return True
        fds_to_close: list[int] = []
        allowed = False
        with self._lock:
            if self._closed:
                return False
            if self._open_handles + self._reserved_pool_opens >= limit:
                self._trim_idle_pooled_fds_locked(
                    max(0, limit - 1 - self._reserved_pool_opens), fds_to_close
                )
            allowed = (self._open_handles + self._reserved_pool_opens) < limit
            if allowed:
                self._reserved_pool_opens += 1
        for fd in fds_to_close:
            _close_fd_safely(fd)
        return allowed

    def _record_pool_fd_opened(self) -> None:
        with self._lock:
            if self._reserved_pool_opens > 0:
                self._reserved_pool_opens -= 1
            self._open_handles += 1
            self._pooled_handles += 1
            self._pool_opens += 1

    def _release_global_pool_fd_reservation(self) -> None:
        with self._lock:
            if self._reserved_pool_opens > 0:
                self._reserved_pool_opens -= 1

    def _record_pool_fd_closed(self, count: int) -> None:
        with self._lock:
            self._open_handles -= count
            self._pooled_handles -= count

    def _retire_entry_locked(
        self, entry: _CachedFileHandle, fds_to_close: list[int]
    ) -> None:
        """Retire `entry` under `self._lock`, collecting any FDs ready to close."""
        idle_fds = entry.mark_retired()
        if idle_fds:
            self._open_handles -= len(idle_fds)
            self._pooled_handles -= len(idle_fds)
            fds_to_close.extend(idle_fds)
        if entry.refcount <= 0:
            primary_fd, leftover_idle = entry.detach_all_fds()
            if primary_fd is not None:
                self._open_handles -= 1
                fds_to_close.append(primary_fd)
            if leftover_idle:
                self._open_handles -= len(leftover_idle)
                self._pooled_handles -= len(leftover_idle)
                fds_to_close.extend(leftover_idle)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "max_concurrent_fds_per_file": self._max_concurrent_fds_per_file,
                "max_total_open_fds": (
                    self._max_total_open_fds if self._max_total_open_fds is not None else 0
                ),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
                "open_handles": self._open_handles,
                "pooled_handles": self._pooled_handles,
                "pool_opens": self._pool_opens,
            }

    def acquire(
        self,
        path: Path,
        st: os.stat_result | CachedFileStat,
        *,
        realpath: str | None = None,
    ) -> _CachedFileHandle | None:
        """Borrow a refcounted handle matching the requested file identity."""
        if self._max_entries <= 0:
            return None
        if realpath is None:
            try:
                realpath = os.path.realpath(path)
            except OSError:
                return None
        expected_key = (realpath, file_identity(st))
        stale_fds: list[int] = []

        with self._lock:
            if self._closed:
                return None
            existing = self._entries.get(realpath)
            if existing is not None:
                if existing.key == expected_key:
                    if self._mru_key != realpath:
                        self._entries.move_to_end(realpath)
                        self._mru_key = realpath
                    existing.refcount += 1
                    self._hits += 1
                    return existing
                self._entries.pop(realpath, None)
                if self._mru_key == realpath:
                    self._mru_key = None
                self._stat_cache.pop(realpath, None)
                self._invalidations += 1
                self._retire_entry_locked(existing, stale_fds)

        for stale_fd in stale_fds:
            _close_fd_safely(stale_fd)

        try:
            fd = _effective_open_readonly_fd(path)
        except OSError:
            return None

        try:
            fstat = os.fstat(fd)
        except OSError:
            _close_fd_safely(fd)
            return None

        if (
            not stat.S_ISREG(fstat.st_mode)
            or file_identity(fstat) != file_identity(st)
        ):
            _close_fd_safely(fd)
            return None

        fds_to_close: list[int] = []
        with self._lock:
            if self._closed:
                fds_to_close.append(fd)
                entry: _CachedFileHandle | None = None
            else:
                existing = self._entries.get(realpath)
                if existing is not None and existing.key == expected_key:
                    if self._mru_key != realpath:
                        self._entries.move_to_end(realpath)
                        self._mru_key = realpath
                    existing.refcount += 1
                    self._hits += 1
                    donated = False
                    if not _effective_has_pread():
                        limit = self._max_total_open_fds
                        if (
                            limit is not None
                            and self._open_handles + self._reserved_pool_opens >= limit
                        ):
                            self._trim_idle_pooled_fds_locked(
                                max(0, limit - 1 - self._reserved_pool_opens), fds_to_close
                            )
                        if (
                            limit is None
                            or (self._open_handles + self._reserved_pool_opens) < limit
                        ):
                            donated = existing.try_donate_pooled_fd(fd)
                            if donated:
                                self._open_handles += 1
                                self._pooled_handles += 1
                                self._pool_opens += 1
                    if not donated:
                        fds_to_close.append(fd)
                    entry = existing
                else:
                    if existing is not None:
                        self._entries.pop(realpath, None)
                        if self._mru_key == realpath:
                            self._mru_key = None
                        self._stat_cache.pop(realpath, None)
                        self._invalidations += 1
                        self._retire_entry_locked(existing, fds_to_close)
                    if (
                        self._max_total_open_fds is not None
                        and self._open_handles + self._reserved_pool_opens
                        >= self._max_total_open_fds
                    ):
                        self._trim_idle_pooled_fds_locked(
                            max(0, self._max_total_open_fds - 1 - self._reserved_pool_opens),
                            fds_to_close,
                        )
                    entry = _CachedFileHandle(
                        realpath,
                        st.st_size,
                        st.st_mtime_ns,
                        fd,
                        file_identity(st),
                        max_concurrent_fds=self._max_concurrent_fds_per_file,
                        on_before_pool_open=self._reserve_global_pool_fd_budget,
                        on_pool_fd_opened=self._record_pool_fd_opened,
                        on_pool_open_aborted=self._release_global_pool_fd_reservation,
                        on_pool_fd_closed=self._record_pool_fd_closed,
                    )
                    self._entries[realpath] = entry
                    self._mru_key = realpath
                    self._open_handles += 1
                    self._misses += 1
                    while len(self._entries) > self._max_entries:
                        evicted_key, evicted = self._entries.popitem(last=False)
                        if evicted_key == self._mru_key:
                            self._mru_key = None
                        self._evictions += 1
                        self._retire_entry_locked(evicted, fds_to_close)
                    while (
                        self._max_total_open_fds is not None
                        and self._open_handles > self._max_total_open_fds
                        and len(self._entries) > 1
                    ):
                        self._trim_idle_pooled_fds_locked(
                            self._max_total_open_fds, fds_to_close
                        )
                        if self._open_handles <= self._max_total_open_fds:
                            break
                        evicted_key, evicted = self._entries.popitem(last=False)
                        if evicted_key == self._mru_key:
                            self._mru_key = None
                        self._evictions += 1
                        self._retire_entry_locked(evicted, fds_to_close)

        for dead_fd in fds_to_close:
            _close_fd_safely(dead_fd)
        return entry

    def release(self, entry: _CachedFileHandle) -> None:
        """Release a previously acquired handle; closes all remaining FDs if retired."""
        fds_to_close: list[int] = []
        with self._lock:
            entry.refcount -= 1
            if entry.retired and entry.refcount <= 0:
                primary_fd, idle_fds = entry.detach_all_fds()
                if primary_fd is not None:
                    self._open_handles -= 1
                    fds_to_close.append(primary_fd)
                if idle_fds:
                    self._open_handles -= len(idle_fds)
                    self._pooled_handles -= len(idle_fds)
                    fds_to_close.extend(idle_fds)
        for fd in fds_to_close:
            _close_fd_safely(fd)

    def invalidate(self, path: Path, *, realpath: str | None = None) -> None:
        """Evict and retire any cached handle for `path`."""
        if realpath is None:
            try:
                realpath = os.path.realpath(path)
            except OSError:
                return
        fds_to_close: list[int] = []
        with self._lock:
            self._stat_cache.pop(realpath, None)
            existing = self._entries.pop(realpath, None)
            if self._mru_key == realpath:
                self._mru_key = None
            if existing is not None:
                self._invalidations += 1
                self._retire_entry_locked(existing, fds_to_close)
        for fd in fds_to_close:
            _close_fd_safely(fd)

    def invalidate_entry(self, entry: _CachedFileHandle) -> None:
        """Retire a specific cached entry (e.g., on mid-stream truncation)."""
        fds_to_close: list[int] = []
        with self._lock:
            self._stat_cache.pop(entry.realpath, None)
            if self._entries.get(entry.realpath) is entry:
                self._entries.pop(entry.realpath, None)
                if self._mru_key == entry.realpath:
                    self._mru_key = None
                self._invalidations += 1
                self._retire_entry_locked(entry, fds_to_close)
        for fd in fds_to_close:
            _close_fd_safely(fd)

    def close_all(self) -> None:
        """Close all idle cached handles and prevent further caching after shutdown."""
        fds_to_close: list[int] = []
        with self._lock:
            self._closed = True
            self._mru_key = None
            self._stat_cache.clear()
            while self._entries:
                _, entry = self._entries.popitem(last=False)
                self._retire_entry_locked(entry, fds_to_close)
        for fd in fds_to_close:
            _close_fd_safely(fd)


__all__ = [
    "CACHEABLE_IMMUTABLE_SUFFIXES",
    "DEFAULT_CONCURRENT_FD_POOL_SIZE",
    "DEFAULT_CONN_BORROWED_HANDLES_MAX",
    "DEFAULT_FILE_HANDLE_CACHE_SIZE",
    "DEFAULT_MAX_TOTAL_OPEN_FDS",
    "DEFAULT_RESOLVED_PATH_CACHE_SIZE",
    "DEFAULT_STAT_METADATA_CACHE_SIZE",
    "IMMUTABLE_STAT_TTL_SECONDS",
    "SOCKET_SNDBUF_BYTES",
    "CachedFileStat",
    "FastHTTPHeaders",
    "ReadOnlyFileHandleCache",
    "ResolvedPathCache",
    "StatMetadataCache",
    "_BorrowedFileReader",
    "_CachedFileHandle",
    "_HAS_PREAD",
    "_HAS_PREADV",
    "_ORIG_BORROWED_READ_AT",
    "_ORIG_OS_READ",
    "_close_fd_safely",
    "_open_readonly_fd",
    "bind_runtime_hooks",
    "cached_http_date_now",
    "cached_log_date_time_now",
    "configure_socket_low_latency",
    "format_mtime_http_date",
    "get_cached_stat_metadata",
    "get_thread_stream_buffer",
    "is_cacheable_file_path",
    "parse_http_headers_fast",
]
