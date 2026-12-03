"""Post-link optimizer for split-module Emscripten runtime.js (pthread throttle & GC)."""

from __future__ import annotations

import re
from pathlib import Path

from .constants import (
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    DEFAULT_MAX_IDLE_PTHREAD_WORKERS,
    SHARD_DISPATCH_FN_PREFIX,
    SPLIT_PTHREAD_OPT_MARKER,
)
from .options import (
    parse_max_concurrent_pthread_loads,
    parse_max_idle_pthread_workers,
)


_STUB_CREATOR_RE = re.compile(
    r"(?P<prefix>if\s*\(\s*!\s*\(\s*(?P<prop>[A-Za-z_$][\w$]*)\s+in\s+(?P<stubs>[A-Za-z_$][\w$]*)\s*\)\s*\)\s*\{\s*"
    r"(?:var|let)\s+(?P<resolved>[A-Za-z_$][\w$]*)\s*;\s*)"
    r"(?P<stub_assign>(?P=stubs)\s*\[\s*(?P=prop)\s*\]\s*=\s*\(\s*\.\.\.(?P<args>[A-Za-z_$][\w$]*)\s*\)\s*=>\s*\{\s*"
    r"(?P=resolved)\s*\|\|=\s*(?P<resolve_fn>[A-Za-z_$][\w$]*)\s*\(\s*(?P=prop)\s*\)\s*;\s*"
    r"return\s+(?P=resolved)\s*\(\s*\.\.\.(?P=args)\s*\)\s*;?\s*\}\s*;?)"
)

_MODULE_EXPORTS_DECL_RE = re.compile(r"\b((?:var|let)\s+moduleExports\s*;)")

_AWAIT_LOAD_DYLIBS_RE = re.compile(r"\bawait\s+loadDylibs\s*\(\s*\)\s*;")

# Emscripten's `updateGOT(exports, replace)` loop head, up to `var value = exports[symName];`.
_UPDATE_GOT_LOOP_RE = re.compile(
    r"(?P<head>(?:\bfunction\s+updateGOT\s*|\bupdateGOT\s*=\s*(?:function\s*)?)"
    r"\(\s*(?P<exports>[A-Za-z_$][\w$]*)\s*,\s*(?P<replace>[A-Za-z_$][\w$]*)\s*\)\s*(?:=>\s*)?\{\s*"
    r"for\s*\(\s*(?:var|let|const)\s+(?P<sym>[A-Za-z_$][\w$]*)\s+in\s+(?P=exports)\s*\)\s*\{\s*"
    r"if\s*\(\s*isInternalSym\s*\(\s*(?P=sym)\s*\)\s*\)\s*(?:\{\s*continue\s*;?\s*\}|continue\s*;)\s*"
    r"(?:var|let|const)\s+(?P<value>[A-Za-z_$][\w$]*)\s*=\s*(?P=exports)\s*\[\s*(?P=sym)\s*\]\s*;)"
)

_WORKER_POST_MESSAGE_OBJ_RE = re.compile(
    r"(?P<worker>[A-Za-z_$][\w$]*)\s*\.\s*postMessage\s*\(\s*\{"
)

_CMD_LOAD_PROP_RE = re.compile(
    r"(?:^|[{,\s])(?:['\"])?cmd(?:['\"])?\s*:\s*(?:CMD_LOAD|['\"]load['\"])(?=\s*[,}])"
)

_CASE_CMD_LOADED_RE = re.compile(r"(\bcase\s+(?:CMD_LOADED|['\"]loaded['\"])\s*:)")

_IF_CMD_LOADED_RE = re.compile(
    r"(\bif\s*\(\s*(?:[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*===?\s*"
    r"(?:CMD_LOADED|['\"]loaded['\"])\s*\)\s*\{)"
)

_WORKER_ONERROR_THROW_RE = re.compile(
    r"(?P<head>\bworker\s*\.\s*onerror\s*=\s*"
    r"(?:function\s*\(\s*(?P<ev1>[A-Za-z_$][\w$]*)\s*\)"
    r"|\(\s*(?P<ev2>[A-Za-z_$][\w$]*)\s*\)\s*=>"
    r"|(?P<ev3>[A-Za-z_$][\w$]*)\s*=>)\s*\{"
    r"(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\}){0,1200}?)"
    r"\bthrow\s+(?P<thrown>[A-Za-z_$][\w$]*)(?:\s*;|\s*(?=\}))"
)

_RETURN_WORKER_TO_POOL_RE = re.compile(
    r"\breturnWorkerToPool\s*"
    r"(?:"
    r":\s*(?:function\s*\(\s*(?P<p1>[A-Za-z_$][\w$]*)\s*\)"
    r"|\(\s*(?P<p2>[A-Za-z_$][\w$]*)\s*\)\s*=>"
    r"|(?P<p3>[A-Za-z_$][\w$]*)\s*=>)"
    r"|\(\s*(?P<p4>[A-Za-z_$][\w$]*)\s*\)"
    r")\s*\{"
)

def _find_balanced_delim_end(
    js_text: str,
    open_idx: int,
    open_ch: str,
    close_ch: str,
) -> int | None:
    """Return index of the matching `close_ch` for `js_text[open_idx] == open_ch`."""
    n = len(js_text)
    if open_idx < 0 or open_idx >= n or js_text[open_idx] != open_ch:
        return None
    depth = 0
    idx = open_idx
    quote: str | None = None
    while idx < n:
        ch = js_text[idx]
        if quote is not None:
            if ch == "\\" and idx + 1 < n:
                idx += 2
                continue
            if ch == quote:
                quote = None
            idx += 1
            continue
        if ch == "/" and idx + 1 < n:
            nxt = js_text[idx + 1]
            if nxt == "/":
                nl = js_text.find("\n", idx + 2)
                if nl == -1:
                    return None
                idx = nl + 1
                continue
            if nxt == "*":
                end_comment = js_text.find("*/", idx + 2)
                if end_comment == -1:
                    return None
                idx = end_comment + 2
                continue
        if ch in ("'", '"', "`"):
            quote = ch
            idx += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return None

def _find_balanced_call_end(js_text: str, open_paren_idx: int) -> int | None:
    """Return index of the matching `)` for `js_text[open_paren_idx] == '('`."""
    return _find_balanced_delim_end(js_text, open_paren_idx, "(", ")")

def _find_balanced_brace_end(js_text: str, open_brace_idx: int) -> int | None:
    """Return index of the matching `}` for `js_text[open_brace_idx] == '{'`."""
    return _find_balanced_delim_end(js_text, open_brace_idx, "{", "}")

def _patch_pthread_cmd_load_throttle(
    js_text: str,
    *,
    max_concurrent: int,
) -> tuple[str, bool, bool]:
    """Atomically patch `CMD_LOAD` throttling + `CMD_LOADED` queue dispatch.

    Returns `(updated_js, throttle_applied, dispatch_applied)`. If either site is
    missing, both edits are skipped so queued workers can never deadlock.
    """
    load_span: tuple[int, int, str, str] | None = None
    for match in _WORKER_POST_MESSAGE_OBJ_RE.finditer(js_text):
        open_paren = js_text.find("(", match.start())
        close_paren = _find_balanced_call_end(js_text, open_paren)
        if close_paren is None:
            continue
        args_text = js_text[open_paren + 1 : close_paren]
        if not _CMD_LOAD_PROP_RE.search(args_text):
            continue
        end_idx = close_paren + 1
        while end_idx < len(js_text) and js_text[end_idx] in " \t":
            end_idx += 1
        if end_idx < len(js_text) and js_text[end_idx] == ";":
            end_idx += 1
        else:
            end_idx = close_paren + 1
        load_span = (match.start(), end_idx, match.group("worker"), args_text)
        break

    if load_span is None:
        return js_text, False, False

    loaded_re: re.Pattern[str] | None = None
    if _CASE_CMD_LOADED_RE.search(js_text) is not None:
        loaded_re = _CASE_CMD_LOADED_RE
    elif _IF_CMD_LOADED_RE.search(js_text) is not None:
        loaded_re = _IF_CMD_LOADED_RE
    if loaded_re is None:
        return js_text, False, False

    start_idx, end_idx, worker_var, args_text = load_span
    throttled_block = (
        "{ (() => {"
        f" var _w = {worker_var};"
        f" var _loadArgs = [{args_text}];"
        f" var _maxLoads = {max_concurrent};"
        " if (_w) _w.__pg6LoadInFlight = true;"
        " PThread._loadQueue ||= [];"
        " PThread._activeLoads ||= 0;"
        " PThread._dispatchCmdLoad ||= () => {"
        " while (PThread._activeLoads < _maxLoads && PThread._loadQueue.length > 0) {"
        " var _next = PThread._loadQueue.shift();"
        " PThread._activeLoads++;"
        " _next();"
        " }"
        " };"
        " var _hasOwnPost = Object.prototype.hasOwnProperty.call(_w, 'postMessage');"
        " var _origPost = _w.postMessage;"
        " var _pending = [];"
        " var _dispatched = false;"
        " var _sendLoad = () => {"
        " if (_dispatched) return;"
        " _dispatched = true;"
        " if (_hasOwnPost) { _w.postMessage = _origPost; } else { delete _w.postMessage; }"
        " var _settled = false;"
        " var _onLoadErr = () => {"
        " if (_settled) return;"
        " _settled = true;"
        " if (_w) _w.__pg6LoadInFlight = false;"
        " if (typeof _w.removeEventListener === 'function') {"
        " try { _w.removeEventListener('error', _onLoadErr); } catch (_e) {}"
        " try { _w.removeEventListener('message', _onLoadMsg); } catch (_e) {}"
        " }"
        " if (PThread._activeLoads > 0) PThread._activeLoads--;"
        " PThread._dispatchCmdLoad();"
        " };"
        " var _onLoadMsg = (_ev) => {"
        " if (_settled) return;"
        " var _d = _ev && _ev.data;"
        " if (_d && ((typeof CMD_LOADED !== 'undefined' && _d.cmd === CMD_LOADED) || _d.cmd === 3 || _d.cmd === 'loaded' || _d.cmd === 'CMD_LOADED')) {"
        " _settled = true;"
        " if (_w) _w.__pg6LoadInFlight = false;"
        " if (typeof _w.removeEventListener === 'function') {"
        " try { _w.removeEventListener('error', _onLoadErr); } catch (_e) {}"
        " try { _w.removeEventListener('message', _onLoadMsg); } catch (_e) {}"
        " }"
        " }"
        " };"
        " if (typeof _w.addEventListener === 'function') {"
        " try { _w.addEventListener('error', _onLoadErr); _w.addEventListener('message', _onLoadMsg); } catch (_e) {}"
        " }"
        " var _args = _loadArgs;"
        " _loadArgs = null;"
        " try {"
        " _origPost.apply(_w, _args);"
        " for (var _i = 0; _i < _pending.length; _i++) { _origPost.apply(_w, _pending[_i]); }"
        " } catch (_err) {"
        " _pending.length = 0;"
        " _onLoadErr();"
        " throw _err;"
        " }"
        " _pending.length = 0;"
        " };"
        " _w.postMessage = (..._a) => {"
        " if (_dispatched) return _origPost.apply(_w, _a);"
        " _pending.push(_a);"
        " };"
        " PThread._loadQueue.push(_sendLoad);"
        " PThread._dispatchCmdLoad();"
        " })(); }"
    )
    updated = js_text[:start_idx] + throttled_block + js_text[end_idx:]

    loaded_hook = (
        f" if (typeof {worker_var} !== 'undefined' && {worker_var}) {worker_var}.__pg6LoadInFlight = false;"
        " if (typeof PThread !== 'undefined' && PThread) {"
        " if (PThread._activeLoads > 0) PThread._activeLoads--;"
        " if (typeof PThread._dispatchCmdLoad === 'function') PThread._dispatchCmdLoad();"
        " }"
    )
    updated, dispatch_count = loaded_re.subn(
        lambda m: f"{m.group(1)}{loaded_hook}",
        updated,
        count=1,
    )
    if dispatch_count == 0:
        return js_text, False, False
    return updated, True, True

def _patch_pthread_idle_worker_reclaim(
    js_text: str,
    *,
    max_idle_workers: int,
) -> tuple[str, bool]:
    """Patch Emscripten's `returnWorkerToPool(worker)` to cap `PThread.unusedWorkers`.

    When a pthread exits and `PThread.unusedWorkers.length >= max_idle_workers`, removes
    the worker from `PThread.runningWorkers` (if present) and calls `worker.terminate()`
    instead of parking another full V8 Isolate + side-module instance indefinitely.
    Guards cleanly so workers still present in `PThread.pthreads` or with an in-flight
    `CMD_LOAD` (`__pg6LoadInFlight`) are never terminated. Works on both formatted and
    minified Emscripten 7.0.1 output (including comma-expression bodies).
    """
    if max_idle_workers <= 0:
        return js_text, False

    for match in _RETURN_WORKER_TO_POOL_RE.finditer(js_text):
        param_name = (
            match.group("p1")
            or match.group("p2")
            or match.group("p3")
            or match.group("p4")
        )
        if not param_name:
            continue
        open_brace = match.end() - 1
        close_brace = _find_balanced_brace_end(js_text, open_brace)
        if close_brace is None:
            continue
        body = js_text[open_brace + 1 : close_brace]
        push_re = re.compile(
            rf"\bPThread\s*\.\s*unusedWorkers\s*\.\s*push\s*\(\s*{re.escape(param_name)}\s*\)"
        )
        push_match = push_re.search(body)
        if push_match is None:
            continue

        reclaim_expr = (
            "((_w) => {"
            f" var _maxIdle = {max_idle_workers};"
            " var _loadBusy = Boolean(_w && _w.__pg6LoadInFlight);"
            " var _stillRunning = false;"
            " if (typeof PThread !== 'undefined' && PThread && PThread.pthreads) {"
            " for (var _pk in PThread.pthreads) {"
            " if (PThread.pthreads[_pk] === _w) { _stillRunning = true; break; }"
            " }"
            " }"
            " if (!_stillRunning && !_loadBusy && _w && typeof _w.terminate === 'function'"
            " && Array.isArray(PThread.unusedWorkers) && PThread.unusedWorkers.length >= _maxIdle) {"
            " var _rw = PThread.runningWorkers;"
            " if (Array.isArray(_rw)) {"
            " var _ri = _rw.indexOf(_w);"
            " if (_ri !== -1) _rw.splice(_ri, 1);"
            " }"
            " try { _w.onmessage = () => {}; } catch (_e) {}"
            " _w.terminate();"
            " PThread._reclaimedIdleWorkers = (PThread._reclaimedIdleWorkers || 0) + 1;"
            " } else {"
            " PThread.unusedWorkers.push(_w);"
            " }"
            f" }})({param_name})"
        )
        new_body = body[: push_match.start()] + reclaim_expr + body[push_match.end() :]
        updated = js_text[: open_brace + 1] + new_body + js_text[close_brace:]
        return updated, True

    return js_text, False

def optimize_split_runtime_js(
    js_text: str,
    *,
    max_concurrent_pthread_loads: int = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    max_idle_pthread_workers: int = DEFAULT_MAX_IDLE_PTHREAD_WORKERS,
) -> tuple[str, dict[str, bool]]:
    """Apply idempotent R33 V8-cage GC, throttled pthread `CMD_LOAD`, and idle worker reclaim patches to split `runtime.js`.

    Patch 1 (V8 4 GiB pointer-compression cage cleanup + T97 zero-alloc fixed-arity stubs):
      - Registers eager cross-shard stub binders inside `instantiateModule`'s `proxyHandler`
        (`globalThis.__pg6StubBinders`) and replaces Emscripten's rest-parameter `(...args)`
        stub wrapper with fixed-arity zero-allocation wrappers chosen once at stub creation time
        (`(a) => ...` for `sub_*`, `(a, b) => ...` for `__playgta6_dispatch_shard_*`, and
        `(...args) => ...` fallback for all other symbols).
      - Registers `moduleExports`/`localScope` clearers right after `var moduleExports;`
        (`globalThis.__pg6ExportClearers`).
      - Immediately after `await loadDylibs();`, binds all lazy stubs, clears `moduleExports`
        and `localScope`, empties `LDSO.loadedLibsByName[lib].exports` for
        `guest_part_\\d+\\.wasm`, deletes `sub_*` keys from `wasmImports` and `GOT`, and clears
        `functionsInTableMap`.

    Patch 2 (Ordered throttled pthread `CMD_LOAD`, when `max_concurrent_pthread_loads > 0`):
      - Limits concurrent `worker.postMessage({ cmd: CMD_LOAD, ... })` calls to
        `max_concurrent_pthread_loads` via `PThread._loadQueue` / `PThread._activeLoads`.
      - Wraps `worker.postMessage` until `_dispatchCmdLoad` posts `CMD_LOAD`, buffering any
        early `CMD_RUN` or other messages and flushing them strictly AFTER `CMD_LOAD`.
      - Decrements `PThread._activeLoads` and dispatches the next queued load on `CMD_LOADED`.

    Patch 3 (Idle/exited `em-pthread` Web Worker reclamation, when `max_idle_pthread_workers > 0`):
      - Caps `PThread.unusedWorkers` to `max_idle_pthread_workers` (default 4) inside
        `returnWorkerToPool(worker)` by terminating excess exited workers instead of retaining
        unbounded idle V8 Isolates + side-module instances.

    Patch 4 (Lazy GOT function entries, #2419):
      - Stock `updateGOT` gives EVERY exported function a `WebAssembly.Global`, a new table slot and a
        `wasmTableMirror` entry, in every isolate. The guest parts cross-export ~88k functions, but only
        ~850 are imported through `GOT.func`, so each loading pthread made ~70 MB of cage garbage.
      - Function exports now only fill GOT entries that already exist. Entries for later `GOT.func`
        imports are created by `GOTHandler` and filled by `reportUndefinedSymbols`, on every thread in the
        same order, so table indices still match across threads.
    """
    max_loads = parse_max_concurrent_pthread_loads(max_concurrent_pthread_loads)
    max_idle = parse_max_idle_pthread_workers(max_idle_pthread_workers)
    status: dict[str, bool] = {
        "already_patched": False,
        "stub_binders": False,
        "export_clearers": False,
        "post_load_dylibs_cleanup": False,
        "pthread_cmd_load_throttle": False,
        "pthread_cmd_loaded_dispatch": False,
        "pthread_idle_worker_reclaim": False,
        "lazy_got_functions": False,
    }
    if SPLIT_PTHREAD_OPT_MARKER in js_text:
        status["already_patched"] = True
        return js_text, status

    updated = js_text

    # Patch 1: apply atomically only when both lazy stub creator and `await loadDylibs();` exist
    # so we never clear `wasmImports`/`moduleExports` without eager stub binding first.
    if (
        _STUB_CREATOR_RE.search(updated) is not None
        and _AWAIT_LOAD_DYLIBS_RE.search(updated) is not None
    ):
        def _inject_stub_binder(match: re.Match[str]) -> str:
            prop = match.group("prop")
            stubs = match.group("stubs")
            resolved = match.group("resolved")
            resolve_fn = match.group("resolve_fn")
            args_name = match.group("args")
            used = {prop, stubs, resolved, resolve_fn, args_name}
            p_var = "_p" if "_p" not in used else "_pg6p"
            used.add(p_var)
            e_var = "_e" if "_e" not in used else "_pg6e"
            arg1 = "a" if "a" not in used else "_a0"
            arg2 = "b" if "b" not in used and "b" != arg1 else "_a1"
            binder = (
                f"const {p_var} = {prop}; "
                "(globalThis.__pg6StubBinders ||= []).push(() => { "
                f"try {{ {resolved} ||= {resolve_fn}({p_var}); "
                f"if ({resolved}) {stubs}[{p_var}] = {resolved}; }} catch ({e_var}) {{}} "
                "}); "
            )
            # T97: specialize hot guest cross-part stubs at creation time to avoid per-call
            # `...args` rest-array allocation and spread overhead on every invocation.
            fast_stub_assign = (
                f"{stubs}[{p_var}] = "
                f"(typeof {p_var} === 'string' && {p_var}.startsWith('sub_')) "
                f"? ({arg1}) => ({resolved} || ({resolved} = {resolve_fn}({p_var})))({arg1}) "
                f": (typeof {p_var} === 'string' && {p_var}.startsWith('{SHARD_DISPATCH_FN_PREFIX}')) "
                f"? ({arg1}, {arg2}) => ({resolved} || ({resolved} = {resolve_fn}({p_var})))({arg1}, {arg2}) "
                f": (...{args_name}) => ({resolved} || ({resolved} = {resolve_fn}({p_var})))(...{args_name});"
            )
            return f"{match.group('prefix')}{binder}{fast_stub_assign}"

        updated, stub_count = _STUB_CREATOR_RE.subn(_inject_stub_binder, updated)
        status["stub_binders"] = stub_count > 0

        clearer_snippet = (
            " (globalThis.__pg6ExportClearers ||= []).push(() => {"
            " moduleExports = null;"
            " if (typeof localScope !== 'undefined') localScope = null;"
            " });"
        )
        updated, clearer_count = _MODULE_EXPORTS_DECL_RE.subn(
            lambda m: f"{m.group(1)}{clearer_snippet}",
            updated,
        )
        status["export_clearers"] = clearer_count > 0

        post_cleanup = (
            "{ await loadDylibs(); (() => {"
            " var _binders = globalThis.__pg6StubBinders;"
            " if (_binders) {"
            " for (var _i = 0; _i < _binders.length; _i++) {"
            " try { _binders[_i](); } catch (_e) {}"
            " }"
            " _binders.length = 0;"
            " globalThis.__pg6StubBinders = null;"
            " }"
            " var _clearers = globalThis.__pg6ExportClearers;"
            " if (_clearers) {"
            " for (var _j = 0; _j < _clearers.length; _j++) {"
            " try { _clearers[_j](); } catch (_e) {}"
            " }"
            " _clearers.length = 0;"
            " globalThis.__pg6ExportClearers = null;"
            " }"
            " if (typeof LDSO !== 'undefined' && LDSO && LDSO.loadedLibsByName) {"
            " for (var _lib in LDSO.loadedLibsByName) {"
            " if (/guest_part_\\d+\\.wasm$/.test(_lib) && LDSO.loadedLibsByName[_lib]) {"
            " LDSO.loadedLibsByName[_lib].exports = {};"
            " }"
            " }"
            " }"
            " if (typeof wasmImports !== 'undefined' && wasmImports) {"
            " for (var _k in wasmImports) {"
            " if (_k.startsWith('sub_')) delete wasmImports[_k];"
            " }"
            " }"
            " if (typeof GOT !== 'undefined' && GOT) {"
            " for (var _g in GOT) {"
            " if (_g.startsWith('sub_')) delete GOT[_g];"
            " }"
            " }"
            " if (typeof functionsInTableMap !== 'undefined' && functionsInTableMap) {"
            " if (typeof functionsInTableMap.clear === 'function') {"
            " functionsInTableMap.clear();"
            " } else {"
            " try { functionsInTableMap = undefined; } catch (_e) {}"
            " }"
            " }"
            " if (typeof Module !== 'undefined' && Module && Module.wasmBinary) {"
            " try { Module.wasmBinary = null; } catch (_e) {}"
            " }"
            " })(); }"
        )
        updated, cleanup_count = _AWAIT_LOAD_DYLIBS_RE.subn(
            lambda _m: post_cleanup,
            updated,
        )
        status["post_load_dylibs_cleanup"] = cleanup_count > 0

    # Patch 2: ordered throttled pthread CMD_LOAD (disabled when max_loads == 0).
    if max_loads > 0:
        updated, throttle_ok, dispatch_ok = _patch_pthread_cmd_load_throttle(
            updated,
            max_concurrent=max_loads,
        )
        status["pthread_cmd_load_throttle"] = throttle_ok
        status["pthread_cmd_loaded_dispatch"] = dispatch_ok

    # Patch 3: cap PThread.unusedWorkers in returnWorkerToPool (disabled when max_idle == 0).
    if max_idle > 0:
        updated, reclaim_ok = _patch_pthread_idle_worker_reclaim(
            updated,
            max_idle_workers=max_idle,
        )
        status["pthread_idle_worker_reclaim"] = reclaim_ok

    # Patch 4: only fill GOT entries for functions something imports via `GOT.func`.
    def _skip_unreferenced_got_function(match: re.Match[str]) -> str:
        return (
            f"{match.group('head')} if (!{match.group('replace')} && !GOT[{match.group('sym')}]"
            f" && typeof {match.group('value')} === 'function') continue;"
        )

    updated, lazy_got_count = _UPDATE_GOT_LOOP_RE.subn(_skip_unreferenced_got_function, updated)
    status["lazy_got_functions"] = lazy_got_count > 0

    # Harden Emscripten `worker.onerror = (e) => { ... throw e; }` so Chrome surfaces an
    # informative Error message/location instead of opaque `Uncaught [object ErrorEvent]`.
    def _wrap_worker_onerror_throw(match: re.Match[str]) -> str:
        ev_var = match.group("ev1") or match.group("ev2") or match.group("ev3") or ""
        thrown = match.group("thrown")
        if thrown != ev_var:
            return match.group(0)
        return (
            f"{match.group('head')}"
            f"throw ({ev_var} instanceof Error ? {ev_var} : "
            f"({ev_var} && {ev_var}.error instanceof Error ? {ev_var}.error : "
            f"new Error('pthread worker error: ' + "
            f"(({ev_var} && {ev_var}.message) || String({ev_var})) + "
            f"({ev_var} && {ev_var}.filename ? ' (' + {ev_var}.filename + ':' + "
            f"({ev_var}.lineno || 0) + ':' + ({ev_var}.colno || 0) + ')' : ''))));"
        )

    updated = _WORKER_ONERROR_THROW_RE.sub(_wrap_worker_onerror_throw, updated)

    any_applied = any(v for k, v in status.items() if k != "already_patched")
    if any_applied:
        updated = f"{SPLIT_PTHREAD_OPT_MARKER}\n{updated}"
    return updated, status

def patch_split_runtime_js_file(
    runtime_js_path: Path,
    *,
    max_concurrent_pthread_loads: int = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    max_idle_pthread_workers: int = DEFAULT_MAX_IDLE_PTHREAD_WORKERS,
) -> dict[str, bool]:
    """Read, optimize in-place, and return patch status for a split-module `runtime.js` file."""
    max_loads = parse_max_concurrent_pthread_loads(max_concurrent_pthread_loads)
    max_idle = parse_max_idle_pthread_workers(max_idle_pthread_workers)
    if not runtime_js_path.is_file():
        return {
            "already_patched": False,
            "stub_binders": False,
            "export_clearers": False,
            "post_load_dylibs_cleanup": False,
            "pthread_cmd_load_throttle": False,
            "pthread_cmd_loaded_dispatch": False,
            "pthread_idle_worker_reclaim": False,
            "lazy_got_functions": False,
        }
    original = runtime_js_path.read_text(encoding="utf-8")
    patched, status = optimize_split_runtime_js(
        original,
        max_concurrent_pthread_loads=max_loads,
        max_idle_pthread_workers=max_idle,
    )
    if patched != original:
        runtime_js_path.write_text(patched, encoding="utf-8")
    return status
