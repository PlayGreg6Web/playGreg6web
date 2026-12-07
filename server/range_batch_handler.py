#!/usr/bin/env python3
"""Binary batch Range endpoint (`POST /__pg6_range_batch`) and immutable `/game/*` fast-path helpers.

- `handle_range_batch_post`: serves up to 64 byte ranges in one HTTP/1.1 Keep-Alive
  `application/octet-stream` response framed with `'PG6B'` magic (`0x42364750`), preserving
  1:1 request order while grouping unique paths & borrowed FDs once per batch and enforcing
  the exact root-containment, symlink, traversal, and allowlist security checks as `GET`.
- Shared per-connection pinned immutable handle (`_conn_borrowed_handles`, cap 8) and
  5-second TTL stat invalidation helpers reused by both `GET` and `POST /__pg6_range_batch`.
"""

from __future__ import annotations

from collections import OrderedDict
from http import HTTPStatus
import json
import ntpath
import os
from pathlib import Path
import stat
import struct
from typing import Any, Sequence
from urllib.parse import unquote, urlsplit

RANGE_BATCH_URL = "/__pg6_range_batch"
RANGE_BATCH_MAGIC = 0x42364750  # 'PG6B' little-endian
MAX_BATCH_RANGES = 64
MAX_BATCH_REQUEST_BYTES = 256 * 1024
MAX_BATCH_TOTAL_BYTES = 64 * 1024 * 1024
RANGE_BATCH_ALLOWED_METHODS = "POST, OPTIONS"
DEFAULT_CONN_BORROWED_HANDLES_MAX = 8
_COALESCE_BATCH_MAX_BYTES = 4 * 1024 * 1024

_BATCH_HEADER_STRUCT = struct.Struct("<II")
_ENTRY_HEADER_STRUCT = struct.Struct("<HHI")


def encode_range_batch_response(entries: Sequence[tuple[int, int, bytes]]) -> bytearray:
    """Encode `(http_status, flags, payload)` entries into `'PG6B'` little-endian framing."""
    total = 8 + sum(8 + len(payload) for _, _, payload in entries)
    buf = bytearray(total)
    _BATCH_HEADER_STRUCT.pack_into(buf, 0, RANGE_BATCH_MAGIC, len(entries))
    offset = 8
    for status_code, flags, payload in entries:
        plen = len(payload)
        _ENTRY_HEADER_STRUCT.pack_into(buf, offset, status_code, flags, plen)
        offset += 8
        if plen:
            buf[offset : offset + plen] = payload
            offset += plen
    return buf


def decode_range_batch_response(data: bytes | memoryview) -> list[tuple[int, int, bytes]]:
    """Decode `'PG6B'` little-endian batch response into `[(http_status, flags, payload), ...]`."""
    mv = memoryview(data)
    if len(mv) < 8:
        raise ValueError("truncated batch response header")
    magic, count = _BATCH_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != RANGE_BATCH_MAGIC:
        raise ValueError(f"invalid batch magic: 0x{magic:08x}")
    offset = 8
    out: list[tuple[int, int, bytes]] = []
    for _ in range(count):
        if offset + 8 > len(mv):
            raise ValueError("truncated batch entry header")
        status_code, flags, plen = _ENTRY_HEADER_STRUCT.unpack_from(mv, offset)
        offset += 8
        if offset + plen > len(mv):
            raise ValueError("truncated batch entry payload")
        out.append((status_code, flags, bytes(mv[offset : offset + plen])))
        offset += plen
    if offset != len(mv):
        raise ValueError("trailing bytes after batch response")
    return out


def invalidate_immutable_stat(handler: Any, url_path: str | None, realpath: str | None, cache: Any) -> None:
    """Evict TTL-cached immutable stat from global handle cache and per-connection path cache."""
    if cache is not None and realpath is not None and hasattr(cache, "invalidate_cached_stat"):
        cache.invalidate_cached_stat(realpath)
    conn_path_cache = getattr(handler, "_conn_path_cache", None)
    if conn_path_cache is not None and url_path is not None:
        existing = conn_path_cache.get(url_path)
        if existing is not None and len(existing) >= 7 and existing[6] is not None:
            conn_path_cache[url_path] = (*existing[:6], None)


def unpin_conn_handle(handler: Any, realpath: str | None, *, expected_entry: Any = None) -> bool:
    """Release and unpin a single immutable handle from `handler._conn_borrowed_handles`."""
    borrowed: OrderedDict[str, tuple[Any, Any]] | None = getattr(handler, "_conn_borrowed_handles", None)
    if realpath is None or not borrowed:
        return False
    cur = borrowed.get(realpath)
    if cur is None or (expected_entry is not None and cur[1] is not expected_entry):
        return False
    borrowed.pop(realpath, None)
    if getattr(handler, "_conn_borrowed_mru_key", None) == realpath:
        handler._conn_borrowed_mru_key = None
    try:
        cur[0].release(cur[1])
    except Exception:
        pass
    return True


def release_all_conn_handles(handler: Any) -> None:
    """Release every pinned handle held by `handler._conn_borrowed_handles`."""
    borrowed: OrderedDict[str, tuple[Any, Any]] | None = getattr(handler, "_conn_borrowed_handles", None)
    if not borrowed:
        return
    items = list(borrowed.values())
    borrowed.clear()
    handler._conn_borrowed_mru_key = None
    for pinned_cache, pinned_entry in items:
        try:
            pinned_cache.release(pinned_entry)
        except Exception:
            pass


def acquire_pinned_or_cached_handle(
    handler: Any, target: Path, st: Any, realpath: str | None, cache: Any, *,
    is_immutable_game: bool, file_identity_fn: Any,
) -> tuple[Any | None, bool]:
    """Return `(handle_entry, is_pinned)` using zero-lock per-connection pin for `/game/*`."""
    borrowed: OrderedDict[str, tuple[Any, Any]] | None = getattr(handler, "_conn_borrowed_handles", None)
    if not is_immutable_game or realpath is None or borrowed is None:
        return cache.acquire(target, st, realpath=realpath), False

    expected_identity = file_identity_fn(st)
    pinned = borrowed.get(realpath)
    if pinned is not None:
        pinned_cache, pinned_entry = pinned
        if (
            pinned_cache is cache and not pinned_entry.retired
            and pinned_entry.fd >= 0 and pinned_entry.identity == expected_identity
        ):
            if getattr(handler, "_conn_borrowed_mru_key", None) != realpath:
                borrowed.move_to_end(realpath)
                handler._conn_borrowed_mru_key = realpath
            return pinned_entry, True
        borrowed.pop(realpath, None)
        if getattr(handler, "_conn_borrowed_mru_key", None) == realpath:
            handler._conn_borrowed_mru_key = None
        pinned_cache.release(pinned_entry)

    entry = cache.acquire(target, st, realpath=realpath)
    if entry is None:
        return None, False

    for stale_key in [k for k, (_, e) in borrowed.items() if e.retired or e.fd < 0]:
        stale_cache, stale_entry = borrowed.pop(stale_key)
        if getattr(handler, "_conn_borrowed_mru_key", None) == stale_key:
            handler._conn_borrowed_mru_key = None
        stale_cache.release(stale_entry)

    cache_max = getattr(cache, "_max_entries", DEFAULT_CONN_BORROWED_HANDLES_MAX)
    max_pins = min(DEFAULT_CONN_BORROWED_HANDLES_MAX, cache_max) if (isinstance(cache_max, int) and cache_max > 0) else DEFAULT_CONN_BORROWED_HANDLES_MAX
    borrowed[realpath] = (cache, entry)
    handler._conn_borrowed_mru_key = realpath
    while len(borrowed) > max_pins:
        ev_key, (ev_cache, ev_entry) = borrowed.popitem(last=False)
        if getattr(handler, "_conn_borrowed_mru_key", None) == ev_key:
            handler._conn_borrowed_mru_key = None
        ev_cache.release(ev_entry)
    return entry, True


def recheck_stat_after_ttl_failure(
    handler: Any, url_path: str, target: Path, target_realpath: str | None,
    path_cache: Any, path_cache_key: tuple[str, str] | None, cache: Any,
    conn_path_cache: dict[str, Any] | None, conn_fd_cache: Any,
) -> tuple[os.stat_result | None, HTTPStatus | None]:
    """Invalidate TTL stat + pinned handle and run fresh `os.lstat()` verification."""
    invalidate_immutable_stat(handler, url_path, target_realpath, cache)
    unpin_conn_handle(handler, target_realpath)
    try:
        fresh_st = os.lstat(target_realpath if target_realpath is not None else target)
        is_valid = (not stat.S_ISLNK(fresh_st.st_mode)) and stat.S_ISREG(fresh_st.st_mode)
    except OSError:
        fresh_st, is_valid = None, False
    if not is_valid:
        if conn_path_cache is not None:
            conn_path_cache.pop(url_path, None)
        if path_cache is not None and path_cache_key is not None:
            path_cache.invalidate(path_cache_key)
        if isinstance(target, Path):
            if cache is not None:
                cache.invalidate(target, realpath=target_realpath)
            if conn_fd_cache is not None:
                conn_fd_cache.invalidate(target, realpath=target_realpath)
        return None, HTTPStatus.NOT_FOUND
    return fresh_st, None


def validate_batch_entry_path(raw_path: Any) -> tuple[str | None, int | None]:
    """Validate a single batch entry's URL path against traversal/absolute/internal escapes."""
    if not isinstance(raw_path, str) or not raw_path or not raw_path.startswith("/") or raw_path.startswith("//"):
        return None, int(HTTPStatus.FORBIDDEN)
    if "\x00" in raw_path or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        return None, int(HTTPStatus.FORBIDDEN)
    url_path = raw_path if ("?" not in raw_path and "#" not in raw_path) else urlsplit(raw_path).path
    decoded = unquote(url_path)
    if (
        not url_path.startswith("/") or url_path.startswith("//") or not decoded
        or "\x00" in decoded or "\\" in decoded or ":" in decoded
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded)
        or ntpath.splitdrive(decoded.lstrip("/"))[0]
        or ".." in decoded.split("/")
        or url_path.startswith("/__pg6_") or url_path == "/api/status" or url_path.startswith("/api/")
    ):
        return None, int(HTTPStatus.FORBIDDEN)
    return url_path, None


def _is_escaping_symlink(handler: Any, url_path: str) -> bool:
    route = handler._classify_route(url_path)
    if route is None:
        return False
    _mount, root, root_resolved, rel, _is_boot = route
    decoded = unquote(rel).replace("\\", "/")
    if not decoded or ".." in decoded.split("/"):
        return False
    try:
        eff_root = root_resolved if root_resolved is not None else root.resolve()
        candidate = eff_root / decoded.lstrip("/")
        if candidate.is_symlink():
            return True
        for parent in candidate.parents:
            if parent == eff_root:
                break
            if parent.is_symlink():
                return True
    except OSError:
        return False
    return False


def _read_exact(read_fn: Any, start: int, length: int, *, seek_fn: Any = None) -> bytes:
    if length <= 0:
        return b""
    if seek_fn is not None:
        seek_fn(start)
        first = read_fn(length)
    else:
        first = read_fn(start, length)
    if len(first) == length or not first:
        return first
    chunks, got = [first], len(first)
    while got < length:
        part = read_fn(length - got) if seek_fn is not None else read_fn(start + got, length - got)
        if not part:
            break
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def _read_group_ranges(
    handler: Any, url_path: str, resolved: tuple[Any, ...],
    path_cache: Any, cache: Any, conn_path_cache: dict[str, Any] | None, conn_fd_cache: Any,
    valid_items: list[tuple[int, int, int]], results: list[tuple[int, int, bytes]], file_identity_fn: Any,
) -> None:
    """Borrow one FD for `target` and populate `results[orig_idx]` for every valid range."""
    target, target_realpath, path_cache_key, st, target_is_cacheable, is_immutable_game, used_ttl_stat = resolved
    s206, s416, s404 = int(HTTPStatus.PARTIAL_CONTENT), int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE), int(HTTPStatus.NOT_FOUND)

    if cache is not None and isinstance(target, Path) and target_is_cacheable:
        cached_entry, is_pinned = acquire_pinned_or_cached_handle(
            handler, target, st, target_realpath, cache,
            is_immutable_game=is_immutable_game, file_identity_fn=file_identity_fn,
        )
        if cached_entry is not None:
            short_or_err = False
            released = False
            try:
                with cached_entry.borrow_fd(hint_offset=valid_items[0][1]) as reader:
                    for orig_idx, start, clamped in valid_items:
                        data = _read_exact(reader.read_at, start, clamped)
                        if len(data) < clamped:
                            short_or_err = True
                            cache.invalidate_entry(cached_entry)
                            results[orig_idx] = (s206, 0, data) if data else (s416, 0, b"")
                        else:
                            results[orig_idx] = (s206, 0, data)
            except OSError:
                short_or_err = True
                cache.invalidate_entry(cached_entry)
            finally:
                if short_or_err or cached_entry.retired:
                    invalidate_immutable_stat(handler, url_path, target_realpath, cache)
                    if is_pinned:
                        released = unpin_conn_handle(handler, target_realpath, expected_entry=cached_entry)
                        is_pinned = False
                if not is_pinned and not released:
                    cache.release(cached_entry)
            if short_or_err and used_ttl_stat:
                recheck_stat_after_ttl_failure(
                    handler, url_path, target, target_realpath, path_cache, path_cache_key, cache, conn_path_cache, conn_fd_cache
                )
            return

    if cache is not None and conn_fd_cache is not None and isinstance(target, Path) and not target_is_cacheable:
        tl_entry = conn_fd_cache.acquire(target, st, realpath=target_realpath)
        if tl_entry is not None:
            try:
                for orig_idx, start, clamped in valid_items:
                    data = _read_exact(tl_entry.read_at, start, clamped)
                    if len(data) < clamped:
                        conn_fd_cache.invalidate_entry(tl_entry)
                        results[orig_idx] = (s206, 0, data) if data else (s416, 0, b"")
                    else:
                        results[orig_idx] = (s206, 0, data)
            except OSError:
                conn_fd_cache.invalidate_entry(tl_entry)
            finally:
                conn_fd_cache.release(tl_entry)
            return

    try:
        with (target.open("rb", buffering=0) if isinstance(target, Path) else target.open("rb")) as f:
            for orig_idx, start, clamped in valid_items:
                data = _read_exact(f.read, start, clamped, seek_fn=f.seek)
                results[orig_idx] = (s206, 0, data) if (data or clamped == 0) else (s416, 0, b"")
    except OSError:
        if used_ttl_stat:
            invalidate_immutable_stat(handler, url_path, target_realpath, cache)
        for orig_idx, _, _ in valid_items:
            results[orig_idx] = (s404, 0, b"")


def _send_batch_binary_response(handler: Any, results: Sequence[tuple[int, int, bytes]], *, is_disconnect_fn: Any) -> None:
    """Write HTTP 200 `application/octet-stream` response with `'PG6B'` framing over keep-alive."""
    body_len = 8 + sum(8 + len(payload) for _, _, payload in results)
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("Content-Length", str(body_len))
    handler.send_header("Cache-Control", "no-store")
    can_coalesce = hasattr(handler.wfile, "_sock")
    try:
        first_chunk = (
            encode_range_batch_response(results)
            if body_len <= _COALESCE_BATCH_MAX_BYTES
            else _BATCH_HEADER_STRUCT.pack(RANGE_BATCH_MAGIC, len(results))
        )
        if can_coalesce:
            header_bytes = handler._finish_headers_buffered()
            handler._headers_sent = True
            handler.wfile.write(header_bytes + first_chunk)
        else:
            handler.end_headers()
            handler.wfile.write(first_chunk)
        if body_len > _COALESCE_BATCH_MAX_BYTES:
            for status_code, flags, payload in results:
                entry_hdr = _ENTRY_HEADER_STRUCT.pack(status_code, flags, len(payload))
                handler.wfile.write(entry_hdr + payload if payload else entry_hdr)
    except OSError as exc:
        handler.close_connection = True
        if not is_disconnect_fn(exc):
            raise
    except Exception:
        handler.close_connection = True
        raise


def parse_batch_range_entry(item: Any) -> tuple[str, int, int] | None:
    """Parse one `POST /__pg6_range_batch` entry into `(path, start, length)` or `None` if invalid.

    Canonical schema is `{path, start, length}` (preserving per-entry 416 handling for
    out-of-range start/length). When `length` is omitted, inclusive `{path, start, end}` is
    accepted as a backwards-compatible fallback (`end >= start >= 0 -> length = end - start + 1`).
    """
    if not isinstance(item, dict):
        return None
    p = item.get("path")
    s = item.get("start")
    if not isinstance(p, str) or not isinstance(s, int) or isinstance(s, bool):
        return None
    if "length" in item:
        length = item["length"]
        if not isinstance(length, int) or isinstance(length, bool):
            return None
        return (p, s, length)
    end = item.get("end")
    if not isinstance(end, int) or isinstance(end, bool) or s < 0 or end < s:
        return None
    return (p, s, end - s + 1)


def _read_batch_request_ranges(handler: Any, is_disconnect_fn: Any) -> dict[str, list[tuple[int, int, int]]] | None:
    content_length, len_status, len_msg = handler._parse_content_length()
    if content_length is None:
        handler._send_json(len_status or HTTPStatus.BAD_REQUEST, {"ok": False, "error": len_msg or "invalid Content-Length"}, close=True)
        return None
    if content_length > MAX_BATCH_REQUEST_BYTES:
        handler._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "batch request body exceeds max size"}, close=True)
        return None

    raw_chunks, remaining = [], content_length
    try:
        while remaining > 0:
            chunk = handler.rfile.read(remaining)
            if not chunk:
                handler._request_body_consumed = True
                handler._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "incomplete request body"}, close=True)
                return None
            raw_chunks.append(chunk)
            remaining -= len(chunk)
    except OSError as exc:
        handler.close_connection = True
        if is_disconnect_fn(exc):
            return None
        raise

    handler._request_body_consumed = True
    if getattr(handler, "_allow_keep_alive", False):
        handler.close_connection = False

    try:
        doc = json.loads(b"".join(raw_chunks).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        handler._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid JSON body"})
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("ranges"), list):
        handler._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "expected object with 'ranges' array"})
        return None
    raw_ranges: list[Any] = doc["ranges"]
    if len(raw_ranges) > MAX_BATCH_RANGES:
        handler._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"batch exceeds max {MAX_BATCH_RANGES} ranges"})
        return None

    groups: dict[str, list[tuple[int, int, int]]] = {}
    for idx, item in enumerate(raw_ranges):
        if not isinstance(item, dict):
            handler._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "each range entry must be an object"})
            return None
        parsed = parse_batch_range_entry(item)
        if parsed is None:
            handler._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "each range entry requires string path and int start/length (or non-negative int start <= end)"},
            )
            return None
        p, s, l = parsed
        groups.setdefault(p, []).append((idx, s, l))
    return groups


def handle_range_batch_post(handler: Any, *, file_identity_fn: Any, is_disconnect_fn: Any) -> None:
    """Handle `POST /__pg6_range_batch` with single-response `'PG6B'` binary framing."""
    groups = _read_batch_request_ranges(handler, is_disconnect_fn)
    if groups is None:
        return
    total_count = sum(len(items) for items in groups.values())
    path_cache = handler._get_resolved_path_cache()
    conn_path_cache = getattr(handler, "_conn_path_cache", None) if path_cache is not None else None
    cache = handler._get_file_handle_cache()
    conn_fd_cache = getattr(handler, "_conn_fd_cache", None)
    results: list[tuple[int, int, bytes]] = [(int(HTTPStatus.NOT_FOUND), 0, b"")] * total_count
    total_payload_bytes = 0

    for raw_path, items in groups.items():
        url_path, path_err = validate_batch_entry_path(raw_path)
        if path_err is not None or url_path is None:
            code = path_err or int(HTTPStatus.FORBIDDEN)
            for orig_idx, _, _ in items:
                results[orig_idx] = (code, 0, b"")
            continue

        target, target_realpath, _ctype, path_cache_key, st, target_is_cacheable, is_immutable_game, used_ttl_stat, resolve_err = (
            handler._resolve_and_stat_path(url_path)
        )
        if resolve_err is not None or target is None or st is None:
            code = int(resolve_err) if resolve_err is not None else (
                int(HTTPStatus.FORBIDDEN) if (target is None and _is_escaping_symlink(handler, url_path)) else int(HTTPStatus.NOT_FOUND)
            )
            for orig_idx, _, _ in items:
                results[orig_idx] = (code, 0, b"")
            continue

        if used_ttl_stat and any(start >= st.st_size for _, start, _ in items):
            fresh_st, recheck_err = recheck_stat_after_ttl_failure(
                handler, url_path, target, target_realpath, path_cache, path_cache_key, cache, conn_path_cache, conn_fd_cache
            )
            if recheck_err is not None or fresh_st is None:
                code = int(recheck_err or HTTPStatus.NOT_FOUND)
                for orig_idx, _, _ in items:
                    results[orig_idx] = (code, 0, b"")
                continue
            st, used_ttl_stat = fresh_st, False

        file_size = st.st_size
        valid_items: list[tuple[int, int, int]] = []
        for orig_idx, start, req_len in items:
            if start < 0 or req_len <= 0 or start >= file_size:
                results[orig_idx] = (int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE), 0, b"")
                continue
            clamped = req_len if (start + req_len) <= file_size else (file_size - start)
            total_payload_bytes += clamped
            if total_payload_bytes > MAX_BATCH_TOTAL_BYTES:
                handler._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "batch response exceeds max total bytes"})
                return
            valid_items.append((orig_idx, start, clamped))

        if not valid_items:
            continue
        valid_items.sort(key=lambda rec: rec[1])
        _read_group_ranges(
            handler, url_path,
            (target, target_realpath, path_cache_key, st, target_is_cacheable, is_immutable_game, used_ttl_stat),
            path_cache, cache, conn_path_cache, conn_fd_cache, valid_items, results, file_identity_fn,
        )

    _send_batch_binary_response(handler, results, is_disconnect_fn=is_disconnect_fn)


__all__ = [
    "DEFAULT_CONN_BORROWED_HANDLES_MAX", "MAX_BATCH_RANGES", "MAX_BATCH_REQUEST_BYTES",
    "MAX_BATCH_TOTAL_BYTES", "RANGE_BATCH_ALLOWED_METHODS", "RANGE_BATCH_MAGIC", "RANGE_BATCH_URL",
    "acquire_pinned_or_cached_handle", "decode_range_batch_response", "encode_range_batch_response",
    "handle_range_batch_post", "invalidate_immutable_stat", "parse_batch_range_entry",
    "recheck_stat_after_ttl_failure", "release_all_conn_handles", "unpin_conn_handle",
    "validate_batch_entry_path",
]
