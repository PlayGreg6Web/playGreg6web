"""Shard partitioning, llvm-nm cross-exports, response files, and link command planning."""

from __future__ import annotations

import re
import shutil
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Sequence

from .constants import (
    ASSERTIONS_PREFIX,
    BROWSER_BOOT_EXPORTED_FUNCTIONS,
    BROWSER_BOOT_EXPORTED_RUNTIME_METHODS,
    BROWSER_BOOT_EXPORT_LINK_FLAGS,
    CommandRunner,
    DEFAULT_CAPPED_SIDE_MODULE_MIB,
    DEFAULT_MAX_SIDE_MODULE_MIB,
    DEFAULT_PTHREAD_STACK_SIZE_PREFIX,
    DEFAULT_SPLIT_STRATEGY,
    EMIT_SYMBOL_MAP_FLAG,
    INITIAL_MEMORY_PREFIX,
    LINK_FLAGS,
    LINK_OPT_LEVELS,
    LLVM_NM_DEFINED_GLOBAL_TYPES,
    LLVM_NM_MAX_CMD_CHARS,
    LLVM_NM_UNDEFINED_TYPES,
    MAIN_MODULE_FLAG,
    MAX_SIDE_MODULE_MIB_LIMIT,
    PROXY_TO_PTHREAD_FLAG,
    PTHREAD_POOL_SIZE_PREFIX,
    RESPONSE_FILE_THRESHOLD,
    RUNTIME_WASM,
    SIDE_MODULE_CTOR_EXPORT_FLAG,
    SIDE_MODULE_LINK_FLAGS,
    SIDE_MODULE_MIN_INPUT_BYTES_FOR_SIZE_GUARD,
    SIDE_MODULE_MIN_OUTPUT_BYTES,
    SIDE_MODULE_PRUNED_LINK_FLAGS,
    SIDE_MODULE_REQUIRED_EXPORT_NAMES,
    SIDE_MODULE_REQUIRED_EXPORT_PREFIXES,
    SPLIT_DEFAULT_INITIAL_MEMORY,
    SPLIT_DEFAULT_PTHREAD_POOL_SIZE,
    SPLIT_INCOMING_MODULE_JS_API,
    SPLIT_RUNTIME_ARCHIVE_EXCLUDES,
    STACK_SIZE_PREFIX,
    STRIP_ALL_LINK_FLAG,
    STRIP_LINK_FLAGS,
    V8_MAX_WASM_MODULE_BYTES,
    WASM_EXCEPTIONS_FLAG,
)
from .models import (
    BuildGuestWasmError,
    CommandResult,
    UnitBuildResult,
)
from .options import (
    parse_assertions,
    parse_size_token,
    parse_split_modules,
    parse_split_strategy,
)
from .toolchain import (
    _is_companion_static_lib,
    _object_bytes,
    default_run_command,
    sanitize_text,
)
from .discovery import is_side_shard_unit


def _partition_weight(item: UnitBuildResult) -> int:
    obj_size = item.object_bytes or _object_bytes(item.object_path)
    if obj_size > 0:
        return obj_size
    return _object_bytes(item.unit.path)

def _minimax_contiguous_bound(weights: Sequence[int], bucket_count: int) -> int:
    """Return the exact minimum possible max bucket weight across `bucket_count` contiguous slices."""
    lo = max(weights)
    hi = sum(weights)
    if lo == hi or bucket_count == 1:
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        buckets_used = 1
        current = 0
        for weight in weights:
            if current + weight > mid:
                buckets_used += 1
                if buckets_used > bucket_count:
                    break
                current = weight
            else:
                current += weight
        if buckets_used <= bucket_count:
            hi = mid
        else:
            lo = mid + 1
    return lo

def partition_shards_contiguous(
    shard_items: Sequence[UnitBuildResult],
    bucket_count: int,
) -> list[list[UnitBuildResult]]:
    """Partition shards into up to `bucket_count` contiguous slices in ascending `unit_id` order.

    Uses exact minimax contiguous partitioning (binary search for the tightest possible max
    bucket byte size, followed by exact minimum-variance contiguous DP under that cap) so every
    bucket is a strictly contiguous slice of sorted `unit_id`s with optimal byte balance and
    `min(bucket_count, len(shard_items))` non-empty buckets.
    """
    bucket_limit = parse_split_modules(bucket_count)
    if not shard_items:
        return []
    ordered = sorted(shard_items, key=lambda item: item.unit.unit_id)
    n = len(ordered)
    k = min(bucket_limit, n)
    if k == 1:
        return [ordered]
    if k == n:
        return [[item] for item in ordered]

    weights = [_partition_weight(item) for item in ordered]
    prefix = [0] * (n + 1)
    for idx, weight in enumerate(weights):
        prefix[idx + 1] = prefix[idx] + weight

    max_cap = _minimax_contiguous_bound(weights, k)

    # Among all k-way contiguous partitions where every bucket has sum <= max_cap, minimize
    # (sum of squared bucket weights, sum of squared bucket shard counts). Both quadratic
    # terms satisfy the quadrangle inequality under the per-bucket cap, so divide-and-conquer
    # DP computes the exact global optimum in O(K * N * log N).
    max_end = [0] * k
    max_end[0] = min(n - (k - 1), bisect_right(prefix, max_cap) - 1)
    for b in range(1, k):
        prev_max = max_end[b - 1]
        limit_i = n - (k - 1 - b)
        reach = bisect_right(prefix, prefix[prev_max] + max_cap) - 1
        max_end[b] = min(limit_i, reach)

    prev_w = [0] * (n + 1)
    prev_c = [0] * (n + 1)
    for i in range(1, max_end[0] + 1):
        seg = prefix[i]
        prev_w[i] = seg * seg
        prev_c[i] = i * i

    split_at: list[list[int]] = [[0] * (n + 1) for _ in range(k)]

    for b in range(1, k):
        prev_max = max_end[b - 1]
        if b == k - 1:
            p_n = prefix[n]
            j_lo = max(b, bisect_left(prefix, p_n - max_cap))
            j_hi = min(n - 1, prev_max)
            best_j = -1
            best_w = 0
            best_c = 0
            for j in range(j_lo, j_hi + 1):
                seg = p_n - prefix[j]
                if seg > max_cap:
                    continue
                cnt = n - j
                cand_w = prev_w[j] + seg * seg
                cand_c = prev_c[j] + cnt * cnt
                if best_j == -1 or cand_w < best_w or (cand_w == best_w and cand_c < best_c):
                    best_j = j
                    best_w = cand_w
                    best_c = cand_c
            split_at[b][n] = best_j
            break

        curr_w = [0] * (n + 1)
        curr_c = [0] * (n + 1)
        row_split = split_at[b]

        def _solve(i_lo: int, i_hi: int, opt_lo: int, opt_hi: int) -> None:
            if i_lo > i_hi:
                return
            mid = (i_lo + i_hi) // 2
            p_mid = prefix[mid]
            j_start = max(opt_lo, bisect_left(prefix, p_mid - max_cap))
            j_end = min(opt_hi, mid - 1, prev_max)
            best_j = -1
            best_w = 0
            best_c = 0
            for j in range(j_start, j_end + 1):
                seg = p_mid - prefix[j]
                if seg > max_cap:
                    continue
                cnt = mid - j
                cand_w = prev_w[j] + seg * seg
                cand_c = prev_c[j] + cnt * cnt
                if best_j == -1 or cand_w < best_w or (cand_w == best_w and cand_c < best_c):
                    best_j = j
                    best_w = cand_w
                    best_c = cand_c
            curr_w[mid] = best_w
            curr_c[mid] = best_c
            row_split[mid] = best_j
            _solve(i_lo, mid - 1, opt_lo, best_j)
            _solve(mid + 1, i_hi, best_j, opt_hi)

        _solve(b + 1, max_end[b], b, prev_max)
        prev_w = curr_w
        prev_c = curr_c

    cuts = [0] * (k + 1)
    cuts[k] = n
    end = n
    for b in range(k - 1, 0, -1):
        start = split_at[b][end]
        cuts[b] = start
        end = start
    return [ordered[cuts[b] : cuts[b + 1]] for b in range(k)]

def partition_shards_asymmetric(
    shard_items: Sequence[UnitBuildResult],
    bucket_count: int,
    *,
    max_bucket_bytes: int | None = None,
    collapse_if_fits: bool = False,
) -> list[list[UnitBuildResult]]:
    """Partition shards into up to `bucket_count` asymmetric contiguous slices in VA order.

    Packs `part_0` greedily up to `max_bucket_bytes` (default `DEFAULT_MAX_SIDE_MODULE_MIB` MiB,
    the proven ~994 MiB Chrome ceiling under V8's 1,024 MiB module cap), then packs remaining
    shards into `part_1..N-1` in strictly contiguous `unit_id` order while keeping every bucket
    non-empty. When total weight exceeds `bucket_count * max_bucket_bytes`, relaxes the per-bucket
    ceiling only to the exact minimax contiguous bound so remaining buckets stay as small as
    possible under V8's 1 GiB limit (two-part shape ≈ 994/171 MiB).

    When `collapse_if_fits=True` and the combined weight of all shards is `<= max_bucket_bytes`,
    collapses all code shards into a single bucket (`[ordered]`) so there are zero cross-part
    `sub_*` imports/exports between code side modules.
    """
    bucket_limit = parse_split_modules(bucket_count)
    if max_bucket_bytes is not None:
        if (
            isinstance(max_bucket_bytes, bool)
            or not isinstance(max_bucket_bytes, int)
            or max_bucket_bytes < 1
        ):
            raise BuildGuestWasmError(
                f"invalid max_bucket_bytes {max_bucket_bytes!r}; expected a positive integer"
            )
        ceiling = max_bucket_bytes
    else:
        ceiling = DEFAULT_MAX_SIDE_MODULE_MIB * 1024 * 1024

    if not shard_items:
        return []
    ordered = sorted(shard_items, key=lambda item: item.unit.unit_id)
    n = len(ordered)
    k = min(bucket_limit, n)
    if k == 1:
        return [ordered]

    weights = [_partition_weight(item) for item in ordered]
    if collapse_if_fits and sum(weights) <= ceiling:
        return [ordered]
    if k == n:
        return [[item] for item in ordered]

    minimax_cap = _minimax_contiguous_bound(weights, k)
    effective_cap = max(ceiling, minimax_cap)

    buckets: list[list[UnitBuildResult]] = []
    pos = 0
    for b in range(k):
        remaining_buckets = k - 1 - b
        if remaining_buckets == 0:
            buckets.append(ordered[pos:])
            break
        max_end_idx = n - remaining_buckets
        bucket: list[UnitBuildResult] = [ordered[pos]]
        acc = weights[pos]
        pos += 1
        while pos < max_end_idx and acc + weights[pos] <= effective_cap:
            bucket.append(ordered[pos])
            acc += weights[pos]
            pos += 1
        buckets.append(bucket)
    return buckets

def partition_shards_capped(
    shard_items: Sequence[UnitBuildResult],
    max_parts: int,
    *,
    max_bucket_bytes: int,
) -> list[list[UnitBuildResult]]:
    """Size-driven contiguous partition: the fewest parts whose every part is <= `max_bucket_bytes`.

    N is auto-chosen (smallest k with exact minimax contiguous bound <= cap), then the shards are
    split into k contiguous `unit_id`-ordered slices with minimum size variance
    (`partition_shards_contiguous`), so parts are balanced rather than front-loaded. Fully
    deterministic. Raises `BuildGuestWasmError` instead of ever returning an over-cap part.
    """
    limit = parse_split_modules(max_parts)
    if isinstance(max_bucket_bytes, bool) or not isinstance(max_bucket_bytes, int) or max_bucket_bytes < 1:
        raise BuildGuestWasmError(
            f"invalid max_bucket_bytes {max_bucket_bytes!r}; expected a positive integer"
        )
    if not shard_items:
        return []
    ordered = sorted(shard_items, key=lambda item: item.unit.unit_id)
    weights = [_partition_weight(item) for item in ordered]
    mib = 1024 * 1024
    biggest = max(range(len(weights)), key=lambda i: weights[i])
    if weights[biggest] > max_bucket_bytes:
        raise BuildGuestWasmError(
            f"shard {ordered[biggest].unit.unit_id} alone is {weights[biggest] / mib:.1f} MiB, over the "
            f"{max_bucket_bytes / mib:.1f} MiB per-part cap; shrink it (--shrink-largest-shards) or "
            f"raise --max-side-module-mib (hard limit {MAX_SIDE_MODULE_MIB_LIMIT})"
        )
    total = sum(weights)
    k = max(1, -(-total // max_bucket_bytes))
    k = min(k, len(ordered))
    while k < len(ordered) and _minimax_contiguous_bound(weights, k) > max_bucket_bytes:
        k += 1
    if k > limit:
        raise BuildGuestWasmError(
            f"guest code ({total / mib:.1f} MiB of objects) needs {k} parts of <= "
            f"{max_bucket_bytes / mib:.1f} MiB but --split-modules allows only {limit}; "
            f"raise --split-modules (parts are auto-sized, it is only an upper bound)"
        )
    buckets = partition_shards_contiguous(ordered, k)
    worst = max(sum(_partition_weight(it) for it in b) for b in buckets)
    if worst > max_bucket_bytes:
        raise BuildGuestWasmError(
            f"capped partition produced a {worst / mib:.1f} MiB part over the "
            f"{max_bucket_bytes / mib:.1f} MiB cap"
        )
    return buckets

def partition_shard_units(
    items: Sequence[UnitBuildResult],
    split_modules: int,
    *,
    strategy: str = DEFAULT_SPLIT_STRATEGY,
    max_bucket_bytes: int | None = None,
    collapse_if_fits: bool = False,
) -> list[list[UnitBuildResult]]:
    """Deterministically partition `.ll` shard units into up to `split_modules` buckets.

    Supports three strategies:
      - `"balanced"` (default): greedy LPT bin-packing by compiled `.o` byte size (falling
        back to source file byte size for dry-runs), tie-broken deterministically by `unit_id`.
      - `"contiguous"`: exact minimax contiguous partition in ascending `unit_id` (guest VA /
        `.text`) order via `partition_shards_contiguous`, keeping adjacent shards together to
        minimize cross-module imports and JS stub closures.
      - `"asymmetric"`: contiguous min-cut via `partition_shards_asymmetric`, packing `part_0`
        up to `max_bucket_bytes` (default 994 MiB) under V8's 1 GiB cap so a two-part guest
        reproduces the proven ~994/171 MiB browser split; pairs with `-sSIDE_MODULE=2`.
        Pass `collapse_if_fits=True` to collapse all code shards into 1 side module whenever
        their combined weight fits within `max_bucket_bytes`.

    Emits only non-empty buckets when fewer shards exist than `split_modules`.
    """
    bucket_limit = parse_split_modules(split_modules)
    split_strat = parse_split_strategy(strategy)
    shards = [item for item in items if is_side_shard_unit(item.unit)]
    if not shards:
        return []
    if split_strat == "contiguous":
        return partition_shards_contiguous(shards, bucket_limit)
    if split_strat == "capped":
        return partition_shards_capped(
            shards,
            bucket_limit,
            max_bucket_bytes=(
                max_bucket_bytes
                if max_bucket_bytes is not None
                else DEFAULT_CAPPED_SIDE_MODULE_MIB * 1024 * 1024
            ),
        )
    if split_strat == "asymmetric":
        return partition_shards_asymmetric(
            shards,
            bucket_limit,
            max_bucket_bytes=max_bucket_bytes,
            collapse_if_fits=collapse_if_fits,
        )
    bucket_count = min(bucket_limit, len(shards))
    ranked = sorted(shards, key=lambda item: (-_partition_weight(item), item.unit.unit_id))
    buckets: list[list[UnitBuildResult]] = [[] for _ in range(bucket_count)]
    totals: list[int] = [0] * bucket_count
    for item in ranked:
        target_idx = min(range(bucket_count), key=lambda idx: (totals[idx], len(buckets[idx]), idx))
        buckets[target_idx].append(item)
        totals[target_idx] += _partition_weight(item)
    for bucket in buckets:
        bucket.sort(key=lambda item: item.unit.unit_id)
    return [bucket for bucket in buckets if bucket]

def should_use_response_file(object_count: int, requested: bool | None) -> bool:
    if requested is False:
        return False
    if requested is True:
        return True
    return object_count > RESPONSE_FILE_THRESHOLD

def _format_rsp_path(item: Path | str) -> str:
    """Normalize a response-file object path to POSIX slashes; quote if it contains whitespace."""
    normalized = str(item).replace("\\", "/")
    if any(ch.isspace() for ch in normalized):
        escaped = normalized.replace('"', '\\"')
        return f'"{escaped}"'
    return normalized

def write_link_response_file(path: Path, objects: Sequence[Path | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_format_rsp_path(item) for item in objects]
    text = "\n".join(lines)
    if lines:
        text += "\n"
    path.write_text(text, encoding="utf-8")
    return path

_HEX_OR_DASH_RE = re.compile(r"^[0-9a-fA-F-]+$")

def is_required_side_export_symbol(
    symbol: str,
    *,
    required_prefixes: Sequence[str] = SIDE_MODULE_REQUIRED_EXPORT_PREFIXES,
    required_names: frozenset[str] = SIDE_MODULE_REQUIRED_EXPORT_NAMES,
) -> bool:
    """Return True for dynamic-init/registration/dispatch roots always kept exported."""
    if symbol in required_names:
        return True
    prefixes = tuple(required_prefixes)
    return bool(prefixes) and symbol.startswith(prefixes)

_LLVM_NM_ALL_TYPES: frozenset[str] = LLVM_NM_DEFINED_GLOBAL_TYPES | LLVM_NM_UNDEFINED_TYPES

def parse_llvm_nm_output(stdout: str) -> tuple[set[str], set[str]]:
    """Parse BSD (default) or POSIX `llvm-nm` output into `(defined_globals, undefined)`."""
    defined: set[str] = set()
    undefined: set[str] = set()
    defined_add = defined.add
    undefined_add = undefined.add
    def_types = LLVM_NM_DEFINED_GLOBAL_TYPES
    undef_types = LLVM_NM_UNDEFINED_TYPES
    all_types = _LLVM_NM_ALL_TYPES
    hex_match = _HEX_OR_DASH_RE.match

    for raw_line in stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped[-1] == ":":
            continue
        parts = stripped.split()
        n_parts = len(parts)
        if n_parts < 2:
            continue
        p0 = parts[0]
        p1 = parts[1]
        if n_parts == 2 and p0 in all_types:
            # BSD format without address (common on wasm objects / `U`): `T sub_...` / `U sub_...`
            sym_type = p0
            sym_name = p1
        elif p1 in all_types:
            if n_parts >= 3 and hex_match(p0) is not None:
                # BSD format with address or dashes: `00000000 T sub_140001000` / `-------- D foo`
                sym_type = p1
                sym_name = parts[2]
            else:
                # POSIX format (`-P`): `sub_140001000 T 0 0` / `sub_140009000 U`
                sym_type = p1
                sym_name = p0
        else:
            continue
        if not sym_name:
            continue
        if sym_type in def_types:
            defined_add(sym_name)
        elif sym_type in undef_types:
            undefined_add(sym_name)
    return defined, undefined

def _chunk_object_paths(
    objects: Sequence[Path | str],
    *,
    max_cmd_chars: int = LLVM_NM_MAX_CMD_CHARS,
) -> list[list[str]]:
    """Split object paths into command-line-safe batches below Windows' 32 KiB CreateProcess cap."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for obj in objects:
        token = str(obj)
        token_len = len(token) + 3
        if current and current_chars + token_len > max_cmd_chars:
            batches.append(current)
            current = [token]
            current_chars = token_len
        else:
            current.append(token)
            current_chars += token_len
    if current:
        batches.append(current)
    return batches

def _inspect_objects_with_llvm_nm(
    objects: Sequence[Path | str],
    *,
    llvm_nm_path: Path | str,
    run_command: CommandRunner,
    max_cmd_chars: int = LLVM_NM_MAX_CMD_CHARS,
) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    undefined: set[str] = set()
    if not objects:
        return defined, undefined
    for batch in _chunk_object_paths(objects, max_cmd_chars=max_cmd_chars):
        argv = (str(llvm_nm_path), "--extern-only", "--no-sort", *batch)
        result = run_command(argv)
        if result.returncode != 0:
            err = sanitize_text((result.stderr or result.stdout or "llvm-nm failed").strip())
            raise BuildGuestWasmError(f"llvm-nm failed (exit {result.returncode}): {err}")
        batch_def, batch_undef = parse_llvm_nm_output(result.stdout)
        defined.update(batch_def)
        undefined.update(batch_undef)
    return defined, undefined

def compute_side_module_cross_exports(
    side_buckets: Sequence[Sequence[Path | str]],
    main_objects: Sequence[Path | str],
    llvm_nm_path: Path | str,
    *,
    run_command: CommandRunner | None = None,
    required_prefixes: Sequence[str] = SIDE_MODULE_REQUIRED_EXPORT_PREFIXES,
    required_names: frozenset[str] = SIDE_MODULE_REQUIRED_EXPORT_NAMES,
    max_cmd_chars: int = LLVM_NM_MAX_CMD_CHARS,
) -> list[list[str]]:
    """Compute per-bucket required cross-module exports for `-sSIDE_MODULE=2` via `llvm-nm`.

    For each side bucket `i`, returns the deterministically sorted list of global symbols
    defined (`T`, `W`, `D`, `B`, `R`, `C`, `V`) in bucket `i` that are either:
      - referenced as undefined (`U`, `w`) by ANY other side bucket `j != i`,
      - referenced as undefined (`U`, `w`) by `main_objects`, or
      - matched by required dynamic-init / registration / dispatch / entry prefixes or names.

    Intra-bucket symbols that are never referenced outside bucket `i` are omitted so
    `wasm-ld` under `-sSIDE_MODULE=2` prunes them from the Wasm export section.
    """
    runner = run_command or default_run_command
    bucket_defined: list[set[str]] = []
    bucket_undefined: list[set[str]] = []
    for bucket in side_buckets:
        b_def, b_undef = _inspect_objects_with_llvm_nm(
            bucket,
            llvm_nm_path=llvm_nm_path,
            run_command=runner,
            max_cmd_chars=max_cmd_chars,
        )
        bucket_defined.append(b_def)
        bucket_undefined.append(b_undef)

    _, main_undefined = _inspect_objects_with_llvm_nm(
        main_objects,
        llvm_nm_path=llvm_nm_path,
        run_command=runner,
        max_cmd_chars=max_cmd_chars,
    )

    undef_ref_counts: dict[str, int] = {}
    for b_undef in bucket_undefined:
        for sym in b_undef:
            undef_ref_counts[sym] = undef_ref_counts.get(sym, 0) + 1

    req_prefixes_tuple = tuple(required_prefixes)
    has_req_prefixes = bool(req_prefixes_tuple)
    undef_get = undef_ref_counts.get
    exports_per_bucket: list[list[str]] = []
    for idx, b_def in enumerate(bucket_defined):
        own_undef = bucket_undefined[idx]
        needed: list[str] = []
        needed_append = needed.append
        for sym in b_def:
            if (
                sym in main_undefined
                or undef_get(sym, 0) > (1 if sym in own_undef else 0)
                or sym in required_names
                or (has_req_prefixes and sym.startswith(req_prefixes_tuple))
            ):
                needed_append(sym)
        needed.sort()
        exports_per_bucket.append(needed)
    return exports_per_bucket

def write_side_exports_response_file(
    path: Path,
    symbols: Sequence[str],
    *,
    include_ctors: bool = True,
) -> Path:
    """Write `-Wl,--export=<sym>` flags (plus `__wasm_call_ctors` root) to a linker `.rsp` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if include_ctors:
        lines.append(SIDE_MODULE_CTOR_EXPORT_FLAG)
    seen: set[str] = set()
    for sym in symbols:
        if not sym or sym in seen:
            continue
        seen.add(sym)
        if sym == "__wasm_call_ctors" and include_ctors:
            continue
        flag = f"-Wl,--export={sym}"
        if any(ch.isspace() for ch in flag):
            escaped = flag.replace('"', '\\"')
            flag = f'"{escaped}"'
        lines.append(flag)
    text = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(text, encoding="utf-8")
    return path

def check_side_module_not_empty(
    wasm_bytes: int,
    *,
    input_object_bytes: int,
    module_name: str,
    side_module_mode: int = 1,
    min_output_bytes: int = SIDE_MODULE_MIN_OUTPUT_BYTES,
    min_input_bytes: int = SIDE_MODULE_MIN_INPUT_BYTES_FOR_SIZE_GUARD,
) -> str | None:
    """Return an error string if a linked side module looks stripped/empty relative to its inputs."""
    if input_object_bytes <= min_input_bytes:
        return None
    if wasm_bytes >= min_output_bytes:
        return None
    mode_hint = (
        "under -sSIDE_MODULE=2 (check cross-module llvm-nm export response file and root symbols)"
        if side_module_mode == 2
        else "during side-module linking"
    )
    return (
        f"{module_name} linked to only {wasm_bytes} bytes from {input_object_bytes} bytes of "
        f"input objects (threshold: output >= {min_output_bytes} bytes when inputs > "
        f"{min_input_bytes} bytes); all guest functions appear to have been stripped {mode_hint}"
    )

def resolve_link_flags(
    *,
    opt: str = "O2",
    strip: bool = False,
    pthread_pool_size: int | None = None,
    extra_link_flags: Sequence[str] = (),
    no_link_opt: bool = False,
    wasm_exceptions: bool = False,
    initial_memory: str | None = None,
    stack_size: str | None = None,
    assertions: int | None = None,
    browser_boot_exports: bool = False,
    main_module: bool = False,
    proxy_to_pthread: bool = False,
    emit_symbol_map: bool | None = None,
) -> tuple[str, ...]:
    """Compute effective linker flags for em++ from defaults and build options."""
    if pthread_pool_size is not None:
        if isinstance(pthread_pool_size, bool) or pthread_pool_size < 1:
            raise BuildGuestWasmError("--pthread-pool-size must be >= 1")
    effective_pool_size = (
        pthread_pool_size
        if pthread_pool_size is not None
        else (SPLIT_DEFAULT_PTHREAD_POOL_SIZE if main_module else None)
    )
    initial_memory_token = (
        parse_size_token(initial_memory, flag_name="--initial-memory")
        if initial_memory is not None
        else (SPLIT_DEFAULT_INITIAL_MEMORY if main_module else None)
    )
    stack_size_token = (
        parse_size_token(stack_size, flag_name="--stack-size")
        if stack_size is not None
        else None
    )
    assertions_val = parse_assertions(assertions)

    flags: list[str] = []
    replaced_pool = False
    for flag in LINK_FLAGS:
        if effective_pool_size is not None and flag.startswith(PTHREAD_POOL_SIZE_PREFIX):
            flags.append(f"{PTHREAD_POOL_SIZE_PREFIX}{effective_pool_size}")
            replaced_pool = True
        else:
            flags.append(flag)
    if effective_pool_size is not None and not replaced_pool:
        flags.append(f"{PTHREAD_POOL_SIZE_PREFIX}{effective_pool_size}")

    if main_module:
        for growth_flag in ("-sALLOW_MEMORY_GROWTH=1", "-sMAXIMUM_MEMORY=16GB"):
            if growth_flag not in flags:
                flags.append(growth_flag)
        if MAIN_MODULE_FLAG not in flags:
            flags.append(MAIN_MODULE_FLAG)

    if not no_link_opt and opt in LINK_OPT_LEVELS:
        opt_flag = f"-{opt}"
        if opt_flag not in flags:
            flags.append(opt_flag)

    if wasm_exceptions and WASM_EXCEPTIONS_FLAG not in flags:
        flags.append(WASM_EXCEPTIONS_FLAG)

    if initial_memory_token is not None:
        init_mem_flag = f"{INITIAL_MEMORY_PREFIX}{initial_memory_token}"
        if init_mem_flag not in flags:
            flags.append(init_mem_flag)

    if stack_size_token is not None:
        for stack_flag in (
            f"{STACK_SIZE_PREFIX}{stack_size_token}",
            f"{DEFAULT_PTHREAD_STACK_SIZE_PREFIX}{stack_size_token}",
        ):
            if stack_flag not in flags:
                flags.append(stack_flag)

    if main_module:
        split_incoming_flag = f"-sINCOMING_MODULE_JS_API={SPLIT_INCOMING_MODULE_JS_API}"
        if split_incoming_flag not in flags:
            flags.append(split_incoming_flag)
        if browser_boot_exports:
            for export_flag in (
                f"-sEXPORTED_RUNTIME_METHODS={BROWSER_BOOT_EXPORTED_RUNTIME_METHODS}",
                f"-sEXPORTED_FUNCTIONS={BROWSER_BOOT_EXPORTED_FUNCTIONS}",
            ):
                if export_flag not in flags:
                    flags.append(export_flag)
    elif browser_boot_exports:
        for export_flag in BROWSER_BOOT_EXPORT_LINK_FLAGS:
            if export_flag not in flags:
                flags.append(export_flag)

    # Zero-overhead symbol map sidecar (`runtime.js.symbols`, #2419): emitted on stripped
    # release links by default (or explicitly via --emit-symbol-map) without growing runtime.wasm.
    effective_emit_symbol_map = strip if emit_symbol_map is None else emit_symbol_map
    symbol_map_requested = effective_emit_symbol_map or EMIT_SYMBOL_MAP_FLAG in extra_link_flags

    if strip:
        for strip_flag in STRIP_LINK_FLAGS:
            if assertions_val is not None and strip_flag.startswith(ASSERTIONS_PREFIX):
                continue
            # emcc writes the symbol map from the name section after wasm-ld and strips that
            # section itself; `-Wl,--strip-all` drops it first (emcc `assert names`, emsdk 7.0.1).
            if symbol_map_requested and strip_flag == STRIP_ALL_LINK_FLAG:
                continue
            if strip_flag not in flags:
                flags.append(strip_flag)

    if assertions_val is None and not any(f.startswith(ASSERTIONS_PREFIX) for f in flags):
        # Release default: no runtime checks (pass --assertions 1 for a debug build).
        flags.extend(["-sASSERTIONS=0", "-sSAFE_HEAP=0"])
    if assertions_val is not None:
        flags = [f for f in flags if not f.startswith(ASSERTIONS_PREFIX)]
        assertions_flag = f"{ASSERTIONS_PREFIX}{assertions_val}"
        if assertions_flag not in flags:
            flags.append(assertions_flag)

    if proxy_to_pthread and PROXY_TO_PTHREAD_FLAG not in flags:
        flags.append(PROXY_TO_PTHREAD_FLAG)

    if (
        effective_emit_symbol_map
        and EMIT_SYMBOL_MAP_FLAG not in flags
        and EMIT_SYMBOL_MAP_FLAG not in extra_link_flags
    ):
        flags.append(EMIT_SYMBOL_MAP_FLAG)

    for extra in extra_link_flags:
        if extra:
            flags.append(extra)

    return tuple(flags)

def resolve_side_module_link_flags(
    *,
    opt: str = "O2",
    strip: bool = False,
    no_link_opt: bool = False,
    wasm_exceptions: bool = False,
    pruned: bool = False,
    profiling_funcs: bool = False,
) -> tuple[str, ...]:
    """Compute em++ linker flags for a guest shard side module.

    Uses `-sSIDE_MODULE=1` by default. When `pruned=True` (asymmetric browser split), uses
    `-sSIDE_MODULE=2` so Emscripten drops unused internal `sub_*` exports. `profiling_funcs`
    keeps the name section (`--profiling-funcs`), so profiles and traps name guest `sub_*` frames.
    """
    flags: list[str] = list(
        SIDE_MODULE_PRUNED_LINK_FLAGS if pruned else SIDE_MODULE_LINK_FLAGS
    )
    if not no_link_opt and opt in LINK_OPT_LEVELS:
        opt_flag = f"-{opt}"
        if opt_flag not in flags:
            flags.append(opt_flag)
    if wasm_exceptions and WASM_EXCEPTIONS_FLAG not in flags:
        flags.append(WASM_EXCEPTIONS_FLAG)
    if profiling_funcs and not strip:
        flags.append("--profiling-funcs")
    if strip and "-Wl,--strip-all" not in flags:
        flags.append("-Wl,--strip-all")
    return tuple(flags)

def check_v8_wasm_size(
    wasm_bytes: int,
    *,
    limit: int | None = None,
    module_name: str = RUNTIME_WASM,
) -> tuple[bool, str | None]:
    """Check whether a linked .wasm module exceeds Chrome/V8's 1 GiB module cap."""
    max_bytes = V8_MAX_WASM_MODULE_BYTES if limit is None else limit
    if wasm_bytes <= max_bytes:
        return False, None
    mib = wasm_bytes / (1024 * 1024)
    over_mib = (wasm_bytes - max_bytes) / (1024 * 1024)
    warning = (
        f"{module_name} size is {wasm_bytes} bytes ({mib:.2f} MiB), exceeding "
        f"Chrome/V8's 1 GiB ({max_bytes} bytes) WebAssembly.instantiate() module size limit "
        f"by {over_mib:.2f} MiB; rebuild with --strip, --opt Oz (or --opt Os), "
        f"and/or --split-modules N to keep every module under 1 GiB"
    )
    return True, warning

def build_side_module_link_argv(
    linker: Path | str,
    objects: Sequence[Path],
    *,
    output_wasm: Path,
    side_link_flags: Sequence[str] | None = None,
    response_file: Path | None = None,
    exports_response_file: Path | None = None,
    opt: str = "O2",
    strip: bool = False,
    no_link_opt: bool = False,
    wasm_exceptions: bool = False,
    pruned: bool = False,
) -> tuple[str, ...]:
    if side_link_flags is None:
        effective_flags = resolve_side_module_link_flags(
            opt=opt,
            strip=strip,
            no_link_opt=no_link_opt,
            wasm_exceptions=wasm_exceptions,
            pruned=pruned,
        )
    else:
        effective_flags = tuple(side_link_flags)
    argv: list[str] = [str(linker), *effective_flags]
    if exports_response_file is not None:
        exp_rsp_arg = str(exports_response_file).replace("\\", "/")
        argv.append(f"@{exp_rsp_arg}")
    if response_file is not None:
        rsp_arg = str(response_file).replace("\\", "/")
        argv.append(f"@{rsp_arg}")
    else:
        argv.extend(str(path) for path in objects)
    argv.extend(["-o", str(output_wasm)])
    return tuple(argv)

def split_filtered_archive_path(cache_dir: Path, archive: Path) -> Path:
    """Return the cache-dir copy path for a split-module filtered runtime archive."""
    return cache_dir / f"{archive.stem}_split{archive.suffix}"

def prepare_split_runtime_archive(
    archive: Path,
    *,
    cache_dir: Path,
    archiver: Path | str,
    excludes: Sequence[str] = SPLIT_RUNTIME_ARCHIVE_EXCLUDES,
    dry_run: bool = False,
    run_command: CommandRunner | None = None,
) -> tuple[Path, tuple[str, ...], CommandResult]:
    """Copy `archive` into `cache_dir` and strip boot members via `emar d`.

    Never mutates the original archive. Under `dry_run=True`, returns the planned
    cache copy path and `emar d` command without touching disk or running `emar`.
    """
    filtered_path = split_filtered_archive_path(cache_dir, archive)
    argv: tuple[str, ...] = (str(archiver), "d", str(filtered_path), *excludes)
    if dry_run:
        return filtered_path, argv, CommandResult(returncode=0)
    if not archive.is_file():
        return (
            filtered_path,
            argv,
            CommandResult(returncode=1, stderr=f"runtime archive not found: {archive.name}"),
        )
    filtered_path.parent.mkdir(parents=True, exist_ok=True)
    if filtered_path.exists():
        filtered_path.unlink()
    shutil.copyfile(archive, filtered_path)
    runner = run_command or default_run_command
    result = runner(argv)
    return filtered_path, argv, result

def build_link_argv(
    linker: Path | str,
    objects: Sequence[Path],
    *,
    output_js: Path,
    runtime_libs: Sequence[Path] = (),
    side_modules: Sequence[Path] = (),
    link_flags: Sequence[str] | None = None,
    extra_flags: Sequence[str] = (),
    response_file: Path | None = None,
    opt: str = "O2",
    strip: bool = False,
    pthread_pool_size: int | None = None,
    no_link_opt: bool = False,
    wasm_exceptions: bool = False,
    initial_memory: str | None = None,
    stack_size: str | None = None,
    assertions: int | None = None,
    browser_boot_exports: bool = False,
    main_module: bool = False,
    whole_archive_libs: bool = False,
    proxy_to_pthread: bool = False,
    emit_symbol_map: bool | None = None,
) -> tuple[str, ...]:
    if link_flags is None:
        effective_flags = resolve_link_flags(
            opt=opt,
            strip=strip,
            pthread_pool_size=pthread_pool_size,
            extra_link_flags=extra_flags,
            no_link_opt=no_link_opt,
            wasm_exceptions=wasm_exceptions,
            initial_memory=initial_memory,
            stack_size=stack_size,
            assertions=assertions,
            browser_boot_exports=browser_boot_exports,
            main_module=main_module,
            proxy_to_pthread=proxy_to_pthread,
            emit_symbol_map=emit_symbol_map,
        )
    else:
        effective_flags = (*link_flags, *extra_flags)
    use_whole_archive = whole_archive_libs or (link_flags is None and main_module)
    argv: list[str] = [str(linker), *effective_flags]
    if response_file is not None:
        rsp_arg = str(response_file).replace("\\", "/")
        argv.append(f"@{rsp_arg}")
    else:
        argv.extend(str(path) for path in objects)
    for lib in runtime_libs:
        if use_whole_archive and lib.suffix.lower() == ".a" and not _is_companion_static_lib(lib):
            argv.extend(["-Wl,--whole-archive", str(lib), "-Wl,--no-whole-archive"])
        else:
            argv.append(str(lib))
    argv.extend(str(path) for path in side_modules)
    argv.extend(["-o", str(output_js)])
    return tuple(argv)
