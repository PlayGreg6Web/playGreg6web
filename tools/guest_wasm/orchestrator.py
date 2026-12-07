"""Top-level guest Wasm64 build orchestrator (run_build and sample extrapolation)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import artifact_stamps  # noqa: E402

from .constants import (
    BOOT_LINKED_GUEST_DEFINE,
    BOOT_PROGRAM_DEFINE,
    COMPILE_WASM_FLAGS,
    CommandRunner,
    DEFAULT_CACHE_DIR_REL,
    DEFAULT_CAPPED_SIDE_MODULE_MIB,
    DEFAULT_GUEST_BOOT_ENTRY_REL,
    DEFAULT_LINK_JOBS,
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    DEFAULT_MAX_SIDE_MODULE_MIB,
    DEFAULT_OUT_DIR_REL,
    DEFAULT_REPO_ROOT,
    DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB,
    DEFAULT_SPLIT_STRATEGY,
    DEFAULT_WASM_BOOT_REL,
    GUEST_MANIFEST_FILE,
    INDIRECT_CALL_CACHE_SPLIT_WARNING,
    KEY_STAMP_FILE_NAME,
    PIC_FLAG,
    RESPONSE_FILE_NAME,
    RUNTIME_JS,
    RUNTIME_WASM,
    SHARED_MEMORY_COMPILE_FLAGS,
    SIDE_EXPORTS_RESPONSE_FILE_TEMPLATE,
    SIDE_MODULE_NAME_TEMPLATE,
    SIDE_MODULE_REQUIRED_EXPORT_NAMES,
    SIDE_RESPONSE_FILE_TEMPLATE,
    SPLIT_DEFAULT_INITIAL_MEMORY,
    WASM_METRICS_STAMP_FILE_NAME,
    WhichFn,
)
from .models import (
    BuildGuestWasmError,
    BuildReport,
    CommandResult,
    SideModuleResult,
    SourceUnit,
    UnitBuildResult,
)
from .options import (
    opt_level_for_unit,
    parse_assertions,
    parse_max_concurrent_pthread_loads,
    parse_max_side_module_mib,
    parse_node_max_old_space_mb,
    parse_opt_level,
    parse_opt_modules,
    parse_size_token,
    parse_split_modules,
    parse_split_strategy,
    parse_verify_max_table_imports,
    side_module_mode_for_strategy,
)
from .toolchain import (
    _has_node_max_old_space_size,
    _invoke_runner,
    _is_companion_static_lib,
    _object_bytes,
    _stat_file_size,
    build_link_env,
    default_run_command,
    discover_emscripten,
    posix_rel,
    resolve_runtime_libs,
    sanitize_argv,
    sanitize_text,
)
from .discovery import (
    detect_indirect_dispatch,
    discover_guest_dll_modules,
    discover_sources,
    extract_program_required_exports,
    is_program_build,
    is_registration_unit,
    is_shard_unit,
    is_side_shard_unit,
    resolve_source_root,
    sample_units,
    select_shrink_shards,
)
from .ir_compile import (
    IncludeClosure,
    KeyStampCache,
    _display_argv,
    _extra_fingerprint_for_unit,
    compile_argvs,
    cache_key_for,
    cache_object_path,
    compile_flags_for,
    compile_unit,
    compute_runtime_headers_fingerprint,
    run_verify,
    source_root_headers_fingerprint,
)
from .link_plan import (
    _partition_weight,
    build_link_argv,
    build_side_module_link_argv,
    check_side_module_not_empty,
    check_v8_wasm_size,
    compute_side_module_cross_exports,
    partition_shard_units,
    prepare_split_runtime_archive,
    resolve_link_flags,
    resolve_side_module_link_flags,
    should_use_response_file,
    split_filtered_archive_path,
    write_link_response_file,
    write_side_exports_response_file,
)
from .cache_store import (
    _link_cache_entry,
    cleanup_stale_side_modules,
    compute_side_modules_source_fingerprint,
    link_cache_key,
    prune_link_cache,
    restore_cached_link_output,
    side_modules_from_reused_manifest,
    store_link_output,
    validate_reusable_side_modules_from_source,
)
from .js_optimizer import patch_split_runtime_js_file
from .wasm_inspect import (
    check_v8_headroom_warnings,
    collect_wasm_metrics,
    verify_table_import_limits,
)
from .manifest import (
    guest_code_parts,
    write_guest_manifest,
)


def extrapolate_sample(
    all_units: Sequence[SourceUnit],
    sampled: Sequence[UnitBuildResult],
    *,
    jobs: int,
) -> dict[str, Any]:
    all_shards = [unit for unit in all_units if is_shard_unit(unit)]
    sampled_shards = [item for item in sampled if is_shard_unit(item.unit)]
    sample_count = len(sampled_shards) or 1
    total_shards = len(all_shards)
    sample_bytes = sum(item.object_bytes or _object_bytes(item.object_path) for item in sampled_shards)
    sample_cpu = sum(item.seconds for item in sampled_shards)
    all_instr = sum(unit.instructions for unit in all_shards)
    sample_instr = sum(item.unit.instructions for item in sampled_shards)
    if all_instr > 0 and sample_instr > 0:
        factor = all_instr / sample_instr
    else:
        factor = total_shards / sample_count if total_shards else 1.0
    cpu = sample_cpu * factor
    return {
        "sample_units": len(sampled_shards),
        "total_shards": total_shards,
        "object_bytes": int(sample_bytes * factor),
        "compile_seconds": round(cpu, 3),
        "wall_seconds_at_jobs": round(cpu / max(1, jobs), 3),
    }

def run_build(
    *,
    source_dir: Path | None,
    repo_root: Path = DEFAULT_REPO_ROOT,
    cache_dir: Path | None = None,
    out_dir: Path | None = None,
    jobs: int | None = None,
    opt: str = "O2",
    opt_modules: Sequence[str] | Mapping[str, str] | None = None,
    runtime_lib: Path | None = None,
    extra_objects: Sequence[Path] = (),
    extra_link_flags: Sequence[str] = (),
    strip: bool = False,
    pthread_pool_size: int | None = None,
    dry_run: bool = False,
    check_only: bool = False,
    verify: bool = False,
    run_command: CommandRunner | None = None,
    which_fn: WhichFn | None = None,
    env: Mapping[str, str] | None = None,
    sample: int = 0,
    response_file: bool | None = None,
    link_guest_boot: bool = False,
    guest_boot_entry: Path | None = None,
    no_link_opt: bool = False,
    shrink_largest_shards: int = 0,
    wasm_exceptions: bool = False,
    initial_memory: str | None = None,
    stack_size: str | None = None,
    assertions: int | None = None,
    browser_boot_exports: bool = False,
    split_modules: int = 1,
    split_strategy: str = DEFAULT_SPLIT_STRATEGY,
    max_side_module_mib: int = DEFAULT_MAX_SIDE_MODULE_MIB,
    collapse_single_side_module: bool = False,
    node_max_old_space_mb: int | None = None,
    proxy_to_pthread: bool = False,
    max_concurrent_pthread_loads: int = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    verify_max_table_imports: int | None = None,
    link_jobs: int = DEFAULT_LINK_JOBS,
    link_cache: bool = True,
    reuse_side_modules: bool = False,
    emit_symbol_map: bool | None = None,
) -> BuildReport:
    """Discover, compile (in parallel), and link guest shards into runtime.{js,wasm}."""
    opt_level = parse_opt_level(opt)
    opt_modules_map = parse_opt_modules(opt_modules)
    worker_count = jobs if jobs is not None else (os.cpu_count() or 1)
    if worker_count < 1:
        raise BuildGuestWasmError("--jobs must be >= 1")
    if sample < 0:
        raise BuildGuestWasmError("--sample must be >= 0")
    if isinstance(shrink_largest_shards, bool) or shrink_largest_shards < 0:
        raise BuildGuestWasmError("--shrink-largest-shards must be >= 0")
    split_count = parse_split_modules(split_modules)
    split_strat = parse_split_strategy(split_strategy)
    max_side_mib = parse_max_side_module_mib(max_side_module_mib)
    side_mode = side_module_mode_for_strategy(split_strat) if split_count > 1 else 1
    use_split = split_count > 1
    max_pthread_loads = parse_max_concurrent_pthread_loads(max_concurrent_pthread_loads)
    max_table_imports_limit = parse_verify_max_table_imports(verify_max_table_imports)
    explicit_node_mb = parse_node_max_old_space_mb(node_max_old_space_mb)
    base_link_env: Mapping[str, str] = os.environ if env is None else env
    link_env = build_link_env(
        base_link_env,
        split_modules=split_count,
        node_max_old_space_mb=explicit_node_mb,
    )
    effective_node_mb: int | None
    if explicit_node_mb is not None:
        effective_node_mb = explicit_node_mb
    elif use_split and not _has_node_max_old_space_size(base_link_env.get("NODE_OPTIONS", "")):
        effective_node_mb = DEFAULT_SPLIT_NODE_MAX_OLD_SPACE_MB
    else:
        effective_node_mb = None
    initial_memory_token = (
        parse_size_token(initial_memory, flag_name="--initial-memory")
        if initial_memory is not None
        else (SPLIT_DEFAULT_INITIAL_MEMORY if use_split else None)
    )
    stack_size_token = (
        parse_size_token(stack_size, flag_name="--stack-size")
        if stack_size is not None
        else None
    )
    assertions_val = parse_assertions(assertions)
    effective_link_flags = resolve_link_flags(
        opt=opt_level,
        strip=strip,
        pthread_pool_size=pthread_pool_size,
        extra_link_flags=extra_link_flags,
        no_link_opt=no_link_opt,
        wasm_exceptions=wasm_exceptions,
        initial_memory=initial_memory_token,
        stack_size=stack_size_token,
        assertions=assertions_val,
        browser_boot_exports=browser_boot_exports,
        main_module=use_split,
        proxy_to_pthread=proxy_to_pthread,
        emit_symbol_map=emit_symbol_map,
    )

    runner = run_command or default_run_command
    toolchain = discover_emscripten(repo_root=repo_root, env=env, which_fn=which_fn)
    if check_only:
        mode = "check-only"
    elif sample > 0:
        mode = "sample"
    elif dry_run:
        mode = "dry-run"
    else:
        mode = "build"
    base_compile_flags = (
        (*COMPILE_WASM_FLAGS, *SHARED_MEMORY_COMPILE_FLAGS, f"-{opt_level}", PIC_FLAG)
        if use_split
        else (*COMPILE_WASM_FLAGS, *SHARED_MEMORY_COMPILE_FLAGS, f"-{opt_level}")
    )
    report = BuildReport(
        ok=toolchain.ok,
        mode=mode,
        toolchain=toolchain,
        jobs=worker_count,
        opt=opt_level,
        opt_modules=dict(opt_modules_map),
        compile_flags=base_compile_flags,
        link_flags=effective_link_flags,
        linked_guest_boot=link_guest_boot,
        sample=sample,
        no_link_opt=no_link_opt,
        shrink_largest_shards=shrink_largest_shards,
        wasm_exceptions=wasm_exceptions,
        initial_memory=initial_memory_token,
        stack_size=stack_size_token,
        assertions=assertions_val,
        browser_boot_exports=browser_boot_exports,
        split_modules=split_count,
        split_strategy=split_strat,
        max_side_module_mib=max_side_mib,
        side_module_mode=side_mode,
        node_max_old_space_mb=effective_node_mb,
        proxy_to_pthread=proxy_to_pthread,
        max_concurrent_pthread_loads=max_pthread_loads,
        verify_max_table_imports=max_table_imports_limit,
        reuse_side_modules=reuse_side_modules,
    )

    if not toolchain.ok:
        report.errors.append(
            "emcc not found on PATH, EMSDK, or work/**/emsdk/upstream/emscripten"
        )
        return report

    if check_only:
        if toolchain.emxx is None:
            report.warnings.append("em++ not found; C++ shards would use emcc")
        return report

    if source_dir is None:
        report.ok = False
        report.errors.append("missing source directory (recomp build output)")
        return report

    source_root = resolve_source_root(source_dir)
    manifest_arg = source_dir if source_dir.is_file() else None
    all_units = discover_sources(source_dir)
    program_build = is_program_build(source_root, all_units)
    report.guest_dll_modules = discover_guest_dll_modules(
        source_root,
        manifest_path=manifest_arg,
    )
    dispatch_info = detect_indirect_dispatch(
        source_root,
        all_units,
        manifest_path=manifest_arg,
    )
    report.indirect_dispatch = dispatch_info.mode
    report.indirect_dispatch_source = dispatch_info.source
    if link_guest_boot:
        entry = guest_boot_entry or (repo_root / DEFAULT_GUEST_BOOT_ENTRY_REL)
        if not entry.is_file():
            report.ok = False
            report.errors.append(f"guest boot entrypoint not found: {entry.name}")
            return report

        def _make_boot_unit(path: Path) -> SourceUnit:
            resolved_path = path.resolve()
            resolved_repo = repo_root.resolve()
            boot_id = posix_rel(resolved_path, resolved_repo)
            if boot_id == resolved_path.name and resolved_path != (resolved_repo / resolved_path.name):
                boot_id = "runtime/" + resolved_path.name
            return SourceUnit(
                unit_id=boot_id.replace("\\", "/"),
                path=resolved_path,
                kind="cpp",
                module="boot",
            )

        entry_unit = _make_boot_unit(entry)
        all_units.append(entry_unit)

        wasm_boot = repo_root / DEFAULT_WASM_BOOT_REL
        if wasm_boot.is_file() and wasm_boot.resolve() != entry_unit.path:
            all_units.append(_make_boot_unit(wasm_boot))

        all_units.sort(key=lambda u: u.unit_id)

    if not all_units:
        report.ok = False
        report.errors.append("no .ll/.c/.cpp translation units found")
        return report

    units = sample_units(all_units, sample) if sample > 0 else all_units
    if sample > 0 and not units:
        report.ok = False
        report.errors.append("no shard-*.ll units available to sample")
        return report

    cache_root = (cache_dir or (repo_root / DEFAULT_CACHE_DIR_REL)).resolve()
    output_dir = (out_dir or (repo_root / DEFAULT_OUT_DIR_REL)).resolve()
    include_dirs = [repo_root / "runtime", source_root.resolve()]
    include_dirs = [p for p in include_dirs if p.is_dir()]

    boot_defines: tuple[str, ...] = (
        (BOOT_LINKED_GUEST_DEFINE, BOOT_PROGRAM_DEFINE)
        if program_build
        else (BOOT_LINKED_GUEST_DEFINE,)
    )
    shrink_ids: frozenset[str] = (
        select_shrink_shards(units, shrink_largest_shards)
        if shrink_largest_shards > 0 and opt_level != "Oz"
        else frozenset()
    )
    runtime_headers_fp = compute_runtime_headers_fingerprint(repo_root)
    include_closure = IncludeClosure(include_dirs)
    source_root_hdr_fp = source_root_headers_fingerprint(source_root)
    key_stamps = KeyStampCache(cache_root / KEY_STAMP_FILE_NAME)
    plan_started = time.monotonic()
    planned: list[UnitBuildResult] = []
    compile_tasks: list[tuple[SourceUnit, Path, tuple[str, ...], str, bytes | None]] = []
    flags_cache: dict[tuple[str, str, tuple[str, ...]], tuple[str, ...]] = {}

    # Phase 1: resolve flags and check KeyStampCache for `.ll` shards (collect cold misses for parallel hashing).
    unit_plan_entries: list[
        tuple[SourceUnit, Path, tuple[str, ...], str | None, bytes | None, tuple[str, int, int, Any] | None]
    ] = []
    cold_ll_indices: list[int] = []
    for unit in units:
        compiler = toolchain.compiler_for(unit.kind)
        if compiler is None:
            report.ok = False
            report.errors.append(f"no compiler for {unit.unit_id} ({unit.kind})")
            continue
        unit_opt = opt_level_for_unit(
            unit,
            default_opt=opt_level,
            opt_modules=opt_modules_map,
            shrink_ids=shrink_ids,
        )
        extra = boot_defines if link_guest_boot and unit.module == "boot" else ()
        fkey = (unit_opt, unit.kind, extra)
        flags = flags_cache.get(fkey)
        if flags is None:
            flags = compile_flags_for(
                opt=unit_opt,
                kind=unit.kind,
                include_dirs=include_dirs,
                extra_flags=extra,
                wasm_exceptions=wasm_exceptions,
                pic=use_split,
            )
            flags_cache[fkey] = flags
        if unit.kind == "ll":
            cached_key, stamp_id, fsize, fmtime, prefix = key_stamps.lookup_stamp(
                unit.path,
                flags,
                kind=unit.kind,
            )
            if cached_key is not None:
                unit_plan_entries.append((unit, compiler, flags, cached_key, None, None))
            else:
                cold_ll_indices.append(len(unit_plan_entries))
                unit_plan_entries.append(
                    (unit, compiler, flags, None, None, (stamp_id, fsize, fmtime, prefix))
                )
        else:
            content = unit.path.read_bytes()
            extra_fp = _extra_fingerprint_for_unit(
                unit,
                content=content,
                source_root=source_root,
                source_root_headers_fp=source_root_hdr_fp,
            )
            key = cache_key_for(
                content,
                flags,
                kind=unit.kind,
                extra_fingerprint=extra_fp,
                runtime_headers_fingerprint=include_closure.fingerprint(unit.path, content),
            )
            unit_plan_entries.append((unit, compiler, flags, key, content, None))

    # Phase 2: hash cold `.ll` stamp misses (in parallel when there are several misses and >1 worker).
    if cold_ll_indices:
        if len(cold_ll_indices) > 4 and worker_count > 1:
            tl = threading.local()

            def _hash_cold(entry_idx: int) -> tuple[int, str]:
                u, _c, _f, _k, _cnt, meta = unit_plan_entries[entry_idx]
                assert meta is not None
                buf = getattr(tl, "buf", None)
                if buf is None:
                    buf = bytearray(8 * 1024 * 1024)
                    tl.buf = buf
                return entry_idx, KeyStampCache.hash_file_with_prefix(u.path, meta[3], buf)

            hash_workers = min(worker_count, len(cold_ll_indices))
            with ThreadPoolExecutor(max_workers=hash_workers) as hash_pool:
                for entry_idx, computed_key in hash_pool.map(_hash_cold, cold_ll_indices):
                    u, c, f, _k, cnt, meta = unit_plan_entries[entry_idx]
                    assert meta is not None
                    key_stamps.record_key(meta[0], meta[1], meta[2], computed_key)
                    unit_plan_entries[entry_idx] = (u, c, f, computed_key, cnt, None)
        else:
            if key_stamps._read_buf is None:
                key_stamps._read_buf = bytearray(8 * 1024 * 1024)
            for entry_idx in cold_ll_indices:
                u, c, f, _k, cnt, meta = unit_plan_entries[entry_idx]
                assert meta is not None
                computed_key = KeyStampCache.hash_file_with_prefix(
                    u.path, meta[3], key_stamps._read_buf
                )
                key_stamps.record_key(meta[0], meta[1], meta[2], computed_key)
                unit_plan_entries[entry_idx] = (u, c, f, computed_key, cnt, None)

    if not dry_run:
        key_stamps.save()

    linker = toolchain.linker()
    assert linker is not None
    side_modules_fingerprint: str | None = None
    manifest_required_exports: frozenset[str] = frozenset()
    use_pruned_side = side_mode == 2
    side_link_flags: tuple[str, ...] = ()
    reused_side_modules = False
    reused_manifest: dict[str, Any] | None = None

    if use_split and sample == 0:
        side_link_flags = resolve_side_module_link_flags(
            opt=opt_level,
            strip=strip,
            no_link_opt=no_link_opt,
            wasm_exceptions=wasm_exceptions,
            pruned=use_pruned_side,
            # run_browser_boot.py --wasm-symbols names the runtime link; name the guest parts too.
            profiling_funcs="--profiling-funcs" in extra_link_flags,
        )
        manifest_required_exports = extract_program_required_exports(
            source_root,
            manifest_path=manifest_arg,
        )
        side_shard_keys: list[tuple[str, str]] = []
        registration_keys: list[tuple[str, str]] = []
        non_shard_guest_keys: list[tuple[str, str]] = []
        for u, _c, _f, k, _cnt, _meta in unit_plan_entries:
            assert k is not None
            if is_side_shard_unit(u):
                side_shard_keys.append((u.unit_id, k))
            elif is_registration_unit(u):
                registration_keys.append((u.unit_id, k))
            elif u.module != "boot":
                non_shard_guest_keys.append((u.unit_id, k))
        side_modules_fingerprint = compute_side_modules_source_fingerprint(
            linker=linker,
            side_link_flags=side_link_flags,
            indirect_dispatch=report.indirect_dispatch,
            split_modules=split_count,
            split_strategy=split_strat,
            max_side_module_mib=max_side_mib,
            side_module_mode=side_mode,
            collapse_single_side_module=collapse_single_side_module,
            guest_dll_modules=report.guest_dll_modules,
            source_root=source_root,
            manifest_path=manifest_arg,
            manifest_required_exports=sorted(manifest_required_exports),
            side_shard_keys=side_shard_keys,
            registration_keys=registration_keys,
            non_shard_guest_keys=non_shard_guest_keys,
            extra_objects=extra_objects,
        )
        if reuse_side_modules and not report.errors:
            can_reuse, reuse_reason, existing_manifest = validate_reusable_side_modules_from_source(
                output_dir=output_dir,
                expected_fingerprint=side_modules_fingerprint,
                split_count=split_count,
                split_strategy=split_strat,
                max_side_module_mib=max_side_mib,
                side_module_mode=side_mode,
                indirect_dispatch=report.indirect_dispatch,
                guest_dll_modules=report.guest_dll_modules,
                expected_side_shard_ids=[uid for uid, _ in side_shard_keys],
                expected_registration_ids=[uid for uid, _ in registration_keys],
                link_cache=link_cache,
            )
            report.side_modules_reused = can_reuse
            report.side_modules_reuse_reason = reuse_reason
            if can_reuse and existing_manifest is not None:
                reused_side_modules = True
                reused_manifest = existing_manifest
            elif not dry_run:
                report.warnings.append(
                    f"--reuse-side-modules: falling back to full split-module link ({reuse_reason})"
                )

    for unit, compiler, flags, key, content, _meta in unit_plan_entries:
        assert key is not None
        object_path = cache_object_path(cache_root, key, unit.unit_id)
        if reused_side_modules and (is_side_shard_unit(unit) or is_registration_unit(unit)):
            hit_size = _stat_file_size(object_path)
            planned.append(
                UnitBuildResult(
                    unit=unit,
                    cache_key=key,
                    cache_hit=True,
                    object_path=object_path if hit_size is not None else None,
                    argv=(),
                    status="reused",
                    object_bytes=hit_size or 0,
                )
            )
            continue
        argv = _display_argv(compile_argvs(compiler, unit.path, object_path, flags, kind=unit.kind))
        hit_size = _stat_file_size(object_path)
        if hit_size is not None:
            planned.append(
                UnitBuildResult(
                    unit=unit,
                    cache_key=key,
                    cache_hit=True,
                    object_path=object_path,
                    argv=argv,
                    status="hit",
                    object_bytes=hit_size,
                )
            )
        else:
            compile_tasks.append((unit, compiler, flags, key, content))
            planned.append(
                UnitBuildResult(
                    unit=unit,
                    cache_key=key,
                    cache_hit=False,
                    object_path=object_path,
                    argv=argv,
                    status="planned" if dry_run else "pending",
                )
            )

    report.stage_seconds["plan_cache_keys"] = round(time.monotonic() - plan_started, 3)
    compiled_by_id: dict[str, UnitBuildResult] = {item.unit.unit_id: item for item in planned}

    compile_started = time.monotonic()
    if not dry_run and compile_tasks:
        lock = threading.Lock()

        def _job(task: tuple[SourceUnit, Path, tuple[str, ...], str, bytes | None]) -> UnitBuildResult:
            unit, compiler, flags, pre_key, pre_content = task
            return compile_unit(
                unit,
                compiler=compiler,
                flags=flags,
                cache_dir=cache_root,
                dry_run=False,
                run_command=runner,
                source_root=source_root,
                source_root_headers_fp=source_root_hdr_fp,
                include_closure=include_closure,
                precomputed_key=pre_key,
                precomputed_content=pre_content,
            )

        workers = min(worker_count, len(compile_tasks))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_job, task) for task in compile_tasks]
            for fut in as_completed(futures):
                result = fut.result()
                with lock:
                    compiled_by_id[result.unit.unit_id] = result

    ordered = [compiled_by_id[u.unit_id] for u in units if u.unit_id in compiled_by_id]
    report.sources = ordered
    report.cache_hits = sum(1 for item in ordered if item.cache_hit)
    report.cache_misses = sum(1 for item in ordered if not item.cache_hit)
    report.compile_seconds = round(time.monotonic() - compile_started, 3)
    report.stage_seconds["wasm_shard_compile"] = report.compile_seconds
    report.object_bytes = sum(
        item.object_bytes or _object_bytes(item.object_path) for item in ordered
    )

    compile_errors = [item.error for item in ordered if item.status == "error" and item.error]
    report.errors.extend(compile_errors)

    if sample > 0:
        report.extrapolated = extrapolate_sample(all_units, ordered, jobs=worker_count)
        if compile_errors:
            report.ok = False
            return report
        report.ok = True
        return report

    objects = [item.object_path for item in ordered if item.object_path is not None]
    runtime_libs = resolve_runtime_libs(
        repo_root=repo_root,
        runtime_lib=runtime_lib,
        extra_objects=extra_objects,
    )
    if not runtime_libs:
        report.warnings.append("libplaygta6_core.a not found; link line omits the runtime archive")

    output_js = output_dir / RUNTIME_JS
    output_wasm = output_dir / RUNTIME_WASM

    if use_split:
        capped_mib = (
            DEFAULT_CAPPED_SIDE_MODULE_MIB
            if split_strat == "capped" and max_side_mib == DEFAULT_MAX_SIDE_MODULE_MIB
            else max_side_mib
        )
        max_bucket_bytes = (
            capped_mib * 1024 * 1024 if split_strat in ("asymmetric", "capped") else None
        )
        non_shard_items = [
            item
            for item in ordered
            if not is_side_shard_unit(item.unit) and not is_registration_unit(item.unit)
        ]
        side_plans: list[
            tuple[SideModuleResult, Path, list[Path], Path | None, Path | None, tuple[str, ...]]
        ] = []
        if reused_side_modules and reused_manifest is not None:
            reused_side_results = side_modules_from_reused_manifest(
                reused_manifest,
                output_dir=output_dir,
                side_module_mode=side_mode,
                use_response_file=(response_file is not False),
            )
            report.side_modules = reused_side_results
        else:
            buckets = partition_shard_units(
                ordered,
                split_count,
                strategy=split_strat,
                max_bucket_bytes=max_bucket_bytes,
                collapse_if_fits=collapse_single_side_module,
            )
            registration_items = [item for item in ordered if is_registration_unit(item.unit)]
            all_side_buckets: list[tuple[str, list[UnitBuildResult]]] = [
                ("shards", bucket) for bucket in buckets
            ]
            if registration_items:
                # Place `functions.ll` registration tables in the final side module (`guest_part_N.wasm`)
                # for both legacy `table` mode and `shard` mode: all shard side modules load first via
                # `Module.dynamicLibraries` and register their `__playgta6_dispatch_shard_*` exports in
                # `GOT.func` before `functions.o` applies its data relocations and exports
                # `__playgta6_shard_dispatch_*` to `runtime.wasm`'s `pg6_program.o`.
                all_side_buckets.append(("registration", registration_items))
            for idx, (bucket_role, bucket) in enumerate(all_side_buckets):
                side_name = SIDE_MODULE_NAME_TEMPLATE.format(index=idx)
                side_wasm_path = output_dir / side_name
                bucket_objects = [
                    item.object_path
                    if item.object_path is not None
                    else Path(item.unit.unit_id).with_suffix(".o")
                    for item in bucket
                ]
                estimated_bytes = sum(_partition_weight(item) for item in bucket)
                side_rsp_name = SIDE_RESPONSE_FILE_TEMPLATE.format(index=idx)
                side_rsp_path = None if response_file is False else (cache_root / side_rsp_name)
                side_exports_rsp_name = (
                    SIDE_EXPORTS_RESPONSE_FILE_TEMPLATE.format(index=idx) if use_pruned_side else None
                )
                side_exports_rsp_path = (
                    (cache_root / side_exports_rsp_name) if side_exports_rsp_name is not None else None
                )
                raw_side_link = build_side_module_link_argv(
                    linker,
                    bucket_objects,
                    output_wasm=side_wasm_path,
                    side_link_flags=side_link_flags,
                    response_file=side_rsp_path,
                    exports_response_file=side_exports_rsp_path,
                    pruned=use_pruned_side,
                )
                side_result = SideModuleResult(
                    index=idx,
                    name=side_name,
                    shards=tuple(item.unit.unit_id for item in bucket),
                    response_file=side_rsp_name if side_rsp_path is not None else None,
                    exports_response_file=side_exports_rsp_name,
                    link_argv=tuple(sanitize_argv(raw_side_link)),
                    role=bucket_role,
                    estimated_bytes=estimated_bytes,
                    side_module_mode=side_mode,
                )
                side_plans.append(
                    (
                        side_result,
                        side_wasm_path,
                        bucket_objects,
                        side_rsp_path,
                        side_exports_rsp_path,
                        raw_side_link,
                    )
                )
            report.side_modules = [plan[0] for plan in side_plans]

        archiver = toolchain.archiver()
        split_runtime_libs: list[Path] = []
        archive_filter_plans: list[tuple[Path, Path]] = []
        for lib in runtime_libs:
            if lib.suffix.lower() == ".a" and not _is_companion_static_lib(lib):
                filtered_lib = split_filtered_archive_path(cache_root, lib)
                split_runtime_libs.append(filtered_lib)
                archive_filter_plans.append((lib, filtered_lib))
            else:
                split_runtime_libs.append(lib)

        main_objects = [
            item.object_path
            if item.object_path is not None
            else Path(item.unit.unit_id).with_suffix(".o")
            for item in non_shard_items
        ]
        rsp_path: Path | None = None
        if should_use_response_file(len(main_objects), response_file):
            rsp_path = cache_root / RESPONSE_FILE_NAME
            report.response_file = RESPONSE_FILE_NAME
        raw_link = build_link_argv(
            linker,
            main_objects,
            output_js=output_js,
            runtime_libs=split_runtime_libs,
            link_flags=effective_link_flags,
            response_file=rsp_path,
            whole_archive_libs=True,
        )
        report.link_argv = tuple(sanitize_argv(raw_link))
        report.outputs = (RUNTIME_JS, RUNTIME_WASM, *(side.name for side in report.side_modules))

        if compile_errors:
            report.ok = False
            return report

        known_object_sizes: dict[Path, int] = {
            item.object_path: item.object_bytes
            for item in ordered
            if item.object_path is not None and item.object_bytes > 0
        }

        if dry_run:
            report.removed_stale_side_modules = cleanup_stale_side_modules(
                output_dir,
                [side.name for side in report.side_modules],
                dry_run=True,
            )
            report.ok = True
            return report

        if reused_side_modules:
            report.stage_seconds["cross_exports_nm"] = 0.0
            report.stage_seconds["side_module_links"] = 0.0
            output_dir.mkdir(parents=True, exist_ok=True)

        if not reused_side_modules:
            cross_exports_by_part: list[list[str]] = []
            cross_exports_started = time.monotonic()
            if use_pruned_side and side_plans:
                llvm_nm_path = toolchain.nm()
                if llvm_nm_path is None:
                    report.ok = False
                    report.errors.append(
                        "llvm-nm not found alongside em++/emcc (upstream/bin) or on PATH; "
                        "required to compute cross-module exports for --split-strategy asymmetric "
                        "(-sSIDE_MODULE=2)"
                    )
                    return report
                nm_main_objects = list(main_objects) + [
                    p for p in extra_objects if p.suffix.lower() == ".o" and p.is_file()
                ]
                effective_required_names = (
                    SIDE_MODULE_REQUIRED_EXPORT_NAMES | manifest_required_exports
                )
                try:
                    cross_exports_by_part = compute_side_module_cross_exports(
                        [plan[2] for plan in side_plans],
                        nm_main_objects,
                        llvm_nm_path,
                        run_command=runner,
                        required_names=effective_required_names,
                    )
                except BuildGuestWasmError as exc:
                    report.ok = False
                    report.errors.append(sanitize_text(str(exc)))
                    return report

            report.stage_seconds["cross_exports_nm"] = round(time.monotonic() - cross_exports_started, 3)
            output_dir.mkdir(parents=True, exist_ok=True)
            side_link_started = time.monotonic()

            def _link_side_part(idx: int) -> str | None:
                """Link (or restore from the link cache) one part; returns an error string or None."""
                (
                    side_result,
                    side_wasm_path,
                    bucket_objects,
                    side_rsp_path,
                    side_exports_rsp_path,
                    raw_side_link,
                ) = side_plans[idx]
                part_exports: list[str] = []
                if side_exports_rsp_path is not None:
                    part_exports = cross_exports_by_part[idx] if idx < len(cross_exports_by_part) else []
                    side_result.exported_symbol_count = len(part_exports)
                label = Path(side_result.name).stem
                cache_key = link_cache_key(
                    label,
                    linker=linker,
                    flags=side_link_flags,
                    objects=bucket_objects,
                    extra_text="\n".join(part_exports),
                    object_sizes=known_object_sizes,
                )
                cached_wasm = _link_cache_entry(cache_root, label, cache_key, ".wasm")
                restored = link_cache and restore_cached_link_output(
                    cached_wasm, side_wasm_path, hardlink=True
                )
                if restored:
                    side_result.link_cache_hit = True
                else:
                    if side_rsp_path is not None:
                        write_link_response_file(side_rsp_path, bucket_objects)
                    if side_exports_rsp_path is not None:
                        write_side_exports_response_file(side_exports_rsp_path, part_exports)
                    if side_wasm_path.exists():
                        # Never relink in place: the old file may be hard-linked into the link cache.
                        side_wasm_path.unlink()
                    side_link_result = runner(raw_side_link)
                    if side_link_result.returncode != 0:
                        err = sanitize_text(
                            (side_link_result.stderr or side_link_result.stdout or "side module link failed").strip()
                        )
                        return f"{side_result.name}: {err}"
                    if not side_wasm_path.is_file():
                        return f"missing side module link output: {side_result.name}"
                side_result.wasm_bytes = _object_bytes(side_wasm_path)
                input_obj_bytes = sum(
                    known_object_sizes.get(obj_path) or _object_bytes(obj_path)
                    for obj_path in bucket_objects
                )
                empty_err = check_side_module_not_empty(
                    side_result.wasm_bytes,
                    input_object_bytes=input_obj_bytes,
                    module_name=side_result.name,
                    side_module_mode=side_result.side_module_mode,
                )
                if empty_err is not None:
                    return empty_err
                if link_cache and not restored:
                    store_link_output(cached_wasm, side_wasm_path, hardlink=True)
                    prune_link_cache(cache_root, label)
                return None

            side_workers = max(1, min(link_jobs, len(side_plans)))
            if side_workers == 1:
                side_errors = [_link_side_part(i) for i in range(len(side_plans))]
            else:
                with ThreadPoolExecutor(max_workers=side_workers) as link_pool:
                    side_errors = list(link_pool.map(_link_side_part, range(len(side_plans))))
            first_side_error = next((e for e in side_errors if e), None)
            if first_side_error is not None:
                report.ok = False
                report.errors.append(first_side_error)
                return report

            report.stage_seconds["side_module_links"] = round(time.monotonic() - side_link_started, 3)
        if archive_filter_plans:
            assert archiver is not None
            for orig_archive, filtered_archive in archive_filter_plans:
                stamp_file = filtered_archive.with_name(filtered_archive.name + ".stamp")
                archive_cached = False
                orig_stamp: list[Any] | None = None
                if link_cache:
                    try:
                        orig_st = orig_archive.stat()
                        orig_stamp = [orig_st.st_size, orig_st.st_mtime_ns]
                        if filtered_archive.is_file() and stamp_file.is_file():
                            saved_stamp = json.loads(stamp_file.read_text(encoding="utf-8"))
                            if saved_stamp == orig_stamp:
                                archive_cached = True
                    except (OSError, ValueError):
                        archive_cached = False
                if not archive_cached:
                    _, _, ar_result = prepare_split_runtime_archive(
                        orig_archive,
                        cache_dir=cache_root,
                        archiver=archiver,
                        dry_run=False,
                        run_command=runner,
                    )
                    if ar_result.returncode != 0:
                        report.ok = False
                        err = sanitize_text(
                            (ar_result.stderr or ar_result.stdout or "emar d failed").strip()
                        )
                        report.errors.append(f"{filtered_archive.name}: {err}")
                        return report
                    if link_cache and orig_stamp is not None:
                        try:
                            stamp_file.write_text(json.dumps(orig_stamp), encoding="utf-8")
                        except OSError:
                            pass

        if rsp_path is not None:
            write_link_response_file(rsp_path, main_objects)
        runtime_link_started = time.monotonic()
        rt_key = link_cache_key(
            "runtime",
            linker=linker,
            flags=effective_link_flags,
            objects=main_objects,
            content_hashed_files=[p for p in runtime_libs if p.is_file()],
            object_sizes=known_object_sizes,
        )
        cached_rt_js = _link_cache_entry(cache_root, "runtime", rt_key, ".js")
        cached_rt_wasm = _link_cache_entry(cache_root, "runtime", rt_key, ".wasm")
        cached_rt_symbols = _link_cache_entry(cache_root, "runtime", rt_key, ".js.symbols")
        output_symbols = output_js.with_name(output_js.name + ".symbols")
        rt_restored = (
            link_cache
            and cached_rt_js.is_file()
            and cached_rt_wasm.is_file()
            and restore_cached_link_output(cached_rt_js, output_js, hardlink=False)
            and restore_cached_link_output(cached_rt_wasm, output_wasm, hardlink=False)
        )
        if rt_restored:
            if cached_rt_symbols.is_file():
                restore_cached_link_output(cached_rt_symbols, output_symbols, hardlink=False)
            link_result = CommandResult(returncode=0, stdout="", stderr="")
        else:
            link_result = _invoke_runner(runner, raw_link, env=link_env)
            if link_cache and link_result.returncode == 0:
                store_link_output(cached_rt_js, output_js, hardlink=False)
                store_link_output(cached_rt_wasm, output_wasm, hardlink=False)
                if output_symbols.is_file():
                    store_link_output(cached_rt_symbols, output_symbols, hardlink=False)
                prune_link_cache(cache_root, "runtime", keep=6)
        report.stage_seconds["runtime_link"] = round(time.monotonic() - runtime_link_started, 3)
        if link_result.returncode != 0:
            report.ok = False
            report.errors.append(
                sanitize_text((link_result.stderr or link_result.stdout or "link failed").strip())
            )
            return report

        missing_outputs = [
            name for name, path in ((RUNTIME_JS, output_js), (RUNTIME_WASM, output_wasm)) if not path.is_file()
        ]
        if missing_outputs:
            report.ok = False
            report.errors.append("missing link outputs: " + ", ".join(missing_outputs))
            return report

        report.split_runtime_js_patches = patch_split_runtime_js_file(
            output_js,
            max_concurrent_pthread_loads=max_pthread_loads,
        )

        report.wasm_bytes = _object_bytes(output_wasm)
        runtime_exceeds, runtime_warning = check_v8_wasm_size(
            report.wasm_bytes,
            module_name=RUNTIME_WASM,
        )
        if runtime_warning is not None:
            report.warnings.append(runtime_warning)
        any_exceeds = runtime_exceeds
        for side_result in report.side_modules:
            side_exceeds, side_warning = check_v8_wasm_size(
                side_result.wasm_bytes,
                module_name=side_result.name,
            )
            side_result.exceeds_v8_1gib_limit = side_exceeds
            if (
                split_strat == "capped"
                and max_bucket_bytes is not None
                and side_result.wasm_bytes > max_bucket_bytes
            ):
                report.ok = False
                report.errors.append(
                    f"{side_result.name} is {side_result.wasm_bytes / (1024 * 1024):.1f} MiB, over the "
                    f"{max_bucket_bytes // (1024 * 1024)} MiB per-part cap (linked size exceeds the "
                    f"object estimate); lower --max-side-module-mib to split into more parts"
                )
            if side_warning is not None:
                report.warnings.append(side_warning)
            any_exceeds = any_exceeds or side_exceeds
        report.exceeds_v8_1gib_limit = any_exceeds
        code_parts = guest_code_parts(report.side_modules)
        if code_parts > 1:
            report.warnings.append(INDIRECT_CALL_CACHE_SPLIT_WARNING.format(parts=code_parts))
        report.removed_stale_side_modules = cleanup_stale_side_modules(
            output_dir,
            [side_result.name for side_result in report.side_modules],
            dry_run=False,
        )
    else:
        if reuse_side_modules:
            report.side_modules_reused = False
            report.side_modules_reuse_reason = "not_split"
        planned_objects = objects if objects else [Path(item.unit.unit_id).with_suffix(".o") for item in ordered]
        rsp_path = None
        if should_use_response_file(len(planned_objects), response_file):
            rsp_path = cache_root / RESPONSE_FILE_NAME
            write_link_response_file(rsp_path, planned_objects)
            report.response_file = RESPONSE_FILE_NAME
        raw_link = build_link_argv(
            linker,
            planned_objects,
            output_js=output_js,
            runtime_libs=runtime_libs,
            link_flags=effective_link_flags,
            response_file=rsp_path,
        )
        report.link_argv = tuple(sanitize_argv(raw_link))
        report.outputs = (RUNTIME_JS, RUNTIME_WASM)

        if compile_errors:
            report.ok = False
            return report

        if dry_run:
            report.removed_stale_side_modules = cleanup_stale_side_modules(
                output_dir,
                (),
                dry_run=True,
            )
            report.ok = True
            return report

        output_dir.mkdir(parents=True, exist_ok=True)
        link_result = _invoke_runner(runner, raw_link, env=link_env)
        if link_result.returncode != 0:
            report.ok = False
            report.errors.append(
                sanitize_text((link_result.stderr or link_result.stdout or "link failed").strip())
            )
            return report

        missing_outputs = [name for name, path in ((RUNTIME_JS, output_js), (RUNTIME_WASM, output_wasm)) if not path.is_file()]
        if missing_outputs:
            report.ok = False
            report.errors.append("missing link outputs: " + ", ".join(missing_outputs))
            return report

        report.wasm_bytes = _object_bytes(output_wasm)
        exceeds_limit, size_warning = check_v8_wasm_size(report.wasm_bytes)
        report.exceeds_v8_1gib_limit = exceeds_limit
        if size_warning is not None:
            report.warnings.append(size_warning)
        report.removed_stale_side_modules = cleanup_stale_side_modules(
            output_dir,
            (),
            dry_run=False,
        )

    metrics_started = time.monotonic()
    side_wasm_pairs = [
        (side_result.name, output_dir / side_result.name) for side_result in report.side_modules
    ]
    report.wasm_metrics = collect_wasm_metrics(
        main_wasm=output_wasm,
        side_wasms=side_wasm_pairs,
        indirect_dispatch=report.indirect_dispatch,
        warnings=report.warnings,
        stamp_cache_path=cache_root / WASM_METRICS_STAMP_FILE_NAME if link_cache else None,
    )
    metrics_by_name = {m.name: m for m in report.wasm_metrics.modules}
    for side_result in report.side_modules:
        side_result.wasm_metrics = metrics_by_name.get(side_result.name)

    report.stage_seconds["wasm_inspect"] = round(time.monotonic() - metrics_started, 3)
    report.warnings.extend(
        check_v8_headroom_warnings(report.wasm_metrics, include_module_exceeded=False)
    )

    if report.indirect_dispatch == "shard" and report.wasm_metrics.got_func_sub_imports > 0:
        report.warnings.append(
            f"shard-dispatch build still has {report.wasm_metrics.got_func_sub_imports} "
            "GOT.func sub_* import(s); verify functions.ll and shard objects were all built "
            "with --indirect-dispatch shard"
        )

    write_guest_manifest(
        output_dir,
        indirect_dispatch=report.indirect_dispatch,
        split_modules=report.split_modules,
        split_strategy=report.split_strategy,
        side_modules=report.side_modules,
        wasm_metrics=report.wasm_metrics,
        max_side_module_mib=report.max_side_module_mib if report.split_modules > 1 else None,
        side_module_mode=report.side_module_mode if report.split_modules > 1 else None,
        guest_dll_modules=report.guest_dll_modules,
        side_modules_fingerprint=side_modules_fingerprint,
    )
    report.guest_manifest = GUEST_MANIFEST_FILE

    if max_table_imports_limit is not None:
        limit_errors = verify_table_import_limits(report.wasm_metrics, max_table_imports_limit)
        if limit_errors:
            report.ok = False
            report.errors.extend(limit_errors)
            return report

    if verify:
        report.verify = run_verify(
            output_wasm,
            run_command=run_command,
            tools_dir=repo_root / "tools",
        )
        if not report.verify.get("ok"):
            report.ok = False
            report.errors.extend(report.verify.get("errors") or ["wasm export verification failed"])
            return report

    if output_wasm.is_file() and not report.errors:
        artifact_stamps.write_wasm_stamp(
            output_dir,
            repo_root=repo_root,
            has_guest_modules=bool(report.side_modules or report.linked_guest_boot or report.sources),
        )

    report.ok = True
    return report
