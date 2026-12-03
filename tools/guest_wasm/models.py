"""Error types and immutable/mutable dataclass models for guest Wasm64 builds."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .constants import (
    DEFAULT_INDIRECT_DISPATCH,
    DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS,
    DEFAULT_MAX_SIDE_MODULE_MIB,
    DEFAULT_SPLIT_STRATEGY,
    LINK_FLAGS,
    SCHEMA_VERSION,
    V8_MAX_WASM_FUNCTION_BYTES,
    V8_MAX_WASM_FUNCTION_LOCALS,
    V8_MAX_WASM_MODULE_BYTES,
    _EMAR_NAMES,
    _LLVM_NM_NAMES,
)


class BuildGuestWasmError(Exception):
    """Raised for user-facing configuration or discovery failures."""

class WasmInspectError(ValueError):
    """Raised when a linked WebAssembly binary is truncated or malformed."""

@dataclass(frozen=True)
class IndirectDispatchDetection:
    """Result of auto-detecting `table` vs `shard` indirect-call dispatch mode."""

    mode: str  # "table" | "shard"
    source: str

    def to_dict(self) -> dict[str, str]:
        return {
            "mode": self.mode,
            "source": self.source,
        }

@dataclass(frozen=True)
class WasmModuleMetrics:
    """Numeric-only post-link section metrics for one built `.wasm` module."""

    name: str
    role: str  # "main" | "side"
    wasm_bytes: int
    func_imports: int = 0
    got_func_imports: int = 0
    got_mem_imports: int = 0
    func_exports: int = 0
    table_size: int = 0
    defined_table_size: int = 0
    dylink_table_size: int | None = None
    dylink_memory_size: int | None = None
    has_dylink: bool = False
    shard_dispatch_exports: int = 0
    shard_table_exports: int = 0
    sub_func_exports: int = 0
    sub_func_imports: int = 0
    got_func_sub_imports: int = 0
    got_func_shard_dispatch_imports: int = 0
    code_func_count: int = 0
    max_func_body_bytes: int = 0
    max_func_locals: int = 0
    large_func_bodies_over_1mib: int = 0

    @property
    def size_mib(self) -> float:
        return round(self.wasm_bytes / (1024 * 1024), 4)

    @property
    def v8_module_headroom_bytes(self) -> int:
        return V8_MAX_WASM_MODULE_BYTES - self.wasm_bytes

    @property
    def v8_module_headroom_mib(self) -> float:
        return round(self.v8_module_headroom_bytes / (1024 * 1024), 4)

    @property
    def v8_module_used_pct(self) -> float:
        return round((self.wasm_bytes / V8_MAX_WASM_MODULE_BYTES) * 100.0, 2)

    @property
    def max_func_body_mib(self) -> float:
        return round(self.max_func_body_bytes / (1024 * 1024), 4)

    @property
    def v8_func_body_headroom_bytes(self) -> int:
        return V8_MAX_WASM_FUNCTION_BYTES - self.max_func_body_bytes

    @property
    def v8_func_locals_headroom(self) -> int:
        return V8_MAX_WASM_FUNCTION_LOCALS - self.max_func_locals

    @property
    def exceeds_v8_module_limit(self) -> bool:
        return self.wasm_bytes > V8_MAX_WASM_MODULE_BYTES

    @property
    def exceeds_v8_func_size_limit(self) -> bool:
        return self.max_func_body_bytes > V8_MAX_WASM_FUNCTION_BYTES

    @property
    def exceeds_v8_locals_limit(self) -> bool:
        return self.max_func_locals > V8_MAX_WASM_FUNCTION_LOCALS

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "wasm_bytes": self.wasm_bytes,
            "size_mib": self.size_mib,
            "func_imports": self.func_imports,
            "got_func_imports": self.got_func_imports,
            "got_mem_imports": self.got_mem_imports,
            "func_exports": self.func_exports,
            "table_size": self.table_size,
            "defined_table_size": self.defined_table_size,
            "dylink_table_size": self.dylink_table_size,
            "dylink_memory_size": self.dylink_memory_size,
            "has_dylink": self.has_dylink,
            "shard_dispatch_exports": self.shard_dispatch_exports,
            "shard_table_exports": self.shard_table_exports,
            "sub_func_exports": self.sub_func_exports,
            "sub_func_imports": self.sub_func_imports,
            "got_func_sub_imports": self.got_func_sub_imports,
            "got_func_shard_dispatch_imports": self.got_func_shard_dispatch_imports,
            "code_func_count": self.code_func_count,
            "max_func_body_bytes": self.max_func_body_bytes,
            "max_func_body_mib": self.max_func_body_mib,
            "max_func_locals": self.max_func_locals,
            "large_func_bodies_over_1mib": self.large_func_bodies_over_1mib,
            "v8_module_headroom_bytes": self.v8_module_headroom_bytes,
            "v8_module_headroom_mib": self.v8_module_headroom_mib,
            "v8_module_used_pct": self.v8_module_used_pct,
            "v8_func_body_headroom_bytes": self.v8_func_body_headroom_bytes,
            "v8_func_locals_headroom": self.v8_func_locals_headroom,
            "exceeds_v8_module_limit": self.exceeds_v8_module_limit,
            "exceeds_v8_func_size_limit": self.exceeds_v8_func_size_limit,
            "exceeds_v8_locals_limit": self.exceeds_v8_locals_limit,
        }

    def to_manifest_dict(self) -> dict[str, Any]:
        """CamelCase numeric-only module metrics for `guest_manifest.json`."""
        return {
            "name": self.name,
            "role": self.role,
            "wasmBytes": self.wasm_bytes,
            "sizeMiB": self.size_mib,
            "funcImports": self.func_imports,
            "gotFuncImports": self.got_func_imports,
            "gotMemImports": self.got_mem_imports,
            "funcExports": self.func_exports,
            "tableSize": self.table_size,
            "definedTableSize": self.defined_table_size,
            "dylinkTableSize": self.dylink_table_size,
            "dylinkMemorySize": self.dylink_memory_size,
            "hasDylink": self.has_dylink,
            "shardDispatchExports": self.shard_dispatch_exports,
            "shardTableExports": self.shard_table_exports,
            "subFuncExports": self.sub_func_exports,
            "subFuncImports": self.sub_func_imports,
            "gotFuncSubImports": self.got_func_sub_imports,
            "gotFuncShardDispatchImports": self.got_func_shard_dispatch_imports,
            "codeFuncCount": self.code_func_count,
            "maxFuncBodyBytes": self.max_func_body_bytes,
            "maxFuncBodyMiB": self.max_func_body_mib,
            "maxFuncLocals": self.max_func_locals,
            "largeFuncBodiesOver1MiB": self.large_func_bodies_over_1mib,
            "v8ModuleHeadroomBytes": self.v8_module_headroom_bytes,
            "v8ModuleHeadroomMiB": self.v8_module_headroom_mib,
            "v8ModuleUsedPct": self.v8_module_used_pct,
            "v8FuncBodyHeadroomBytes": self.v8_func_body_headroom_bytes,
            "v8FuncLocalsHeadroom": self.v8_func_locals_headroom,
            "exceedsV8ModuleLimit": self.exceeds_v8_module_limit,
            "exceedsV8FuncSizeLimit": self.exceeds_v8_func_size_limit,
            "exceedsV8LocalsLimit": self.exceeds_v8_locals_limit,
        }

@dataclass(frozen=True)
class WasmBuildMetrics:
    """Aggregate post-link Wasm section metrics across main + all side modules."""

    indirect_dispatch: str
    modules: tuple[WasmModuleMetrics, ...]

    @property
    def total_wasm_bytes(self) -> int:
        return sum(m.wasm_bytes for m in self.modules)

    @property
    def total_size_mib(self) -> float:
        return round(self.total_wasm_bytes / (1024 * 1024), 4)

    @property
    def total_func_imports(self) -> int:
        return sum(m.func_imports for m in self.modules)

    @property
    def total_got_func_imports(self) -> int:
        return sum(m.got_func_imports for m in self.modules)

    @property
    def total_got_mem_imports(self) -> int:
        return sum(m.got_mem_imports for m in self.modules)

    @property
    def total_func_exports(self) -> int:
        return sum(m.func_exports for m in self.modules)

    @property
    def main_table_size(self) -> int:
        return sum(m.table_size for m in self.modules if m.role == "main")

    @property
    def side_table_size(self) -> int:
        return sum(m.table_size for m in self.modules if m.role == "side")

    @property
    def total_table_size(self) -> int:
        return self.main_table_size + self.side_table_size

    @property
    def side_module_count(self) -> int:
        return sum(1 for m in self.modules if m.role == "side")

    @property
    def shard_dispatch_exports(self) -> int:
        return sum(m.shard_dispatch_exports for m in self.modules)

    @property
    def shard_table_exports(self) -> int:
        return sum(m.shard_table_exports for m in self.modules)

    @property
    def got_func_sub_imports(self) -> int:
        return sum(m.got_func_sub_imports for m in self.modules)

    @property
    def got_func_shard_dispatch_imports(self) -> int:
        return sum(m.got_func_shard_dispatch_imports for m in self.modules)

    @property
    def max_module_bytes(self) -> int:
        return max((m.wasm_bytes for m in self.modules), default=0)

    @property
    def max_module_mib(self) -> float:
        return round(self.max_module_bytes / (1024 * 1024), 4)

    @property
    def max_module_name(self) -> str | None:
        if not self.modules:
            return None
        return max(self.modules, key=lambda m: m.wasm_bytes).name

    @property
    def min_module_headroom_bytes(self) -> int:
        return V8_MAX_WASM_MODULE_BYTES - self.max_module_bytes

    @property
    def min_module_headroom_mib(self) -> float:
        return round(self.min_module_headroom_bytes / (1024 * 1024), 4)

    @property
    def max_func_body_bytes(self) -> int:
        return max((m.max_func_body_bytes for m in self.modules), default=0)

    @property
    def max_func_body_mib(self) -> float:
        return round(self.max_func_body_bytes / (1024 * 1024), 4)

    @property
    def func_body_headroom_bytes(self) -> int:
        return V8_MAX_WASM_FUNCTION_BYTES - self.max_func_body_bytes

    @property
    def max_func_locals(self) -> int:
        return max((m.max_func_locals for m in self.modules), default=0)

    @property
    def func_locals_headroom(self) -> int:
        return V8_MAX_WASM_FUNCTION_LOCALS - self.max_func_locals

    @property
    def large_func_bodies_over_1mib(self) -> int:
        return sum(m.large_func_bodies_over_1mib for m in self.modules)

    @property
    def total_code_func_count(self) -> int:
        return sum(m.code_func_count for m in self.modules)

    @property
    def within_all_limits(self) -> bool:
        return all(
            not (
                m.exceeds_v8_module_limit
                or m.exceeds_v8_func_size_limit
                or m.exceeds_v8_locals_limit
            )
            for m in self.modules
        )

    def v8_headroom_dict(self) -> dict[str, Any]:
        return {
            "max_module_bytes": self.max_module_bytes,
            "max_module_mib": self.max_module_mib,
            "max_module_name": self.max_module_name,
            "min_module_headroom_bytes": self.min_module_headroom_bytes,
            "min_module_headroom_mib": self.min_module_headroom_mib,
            "v8_module_limit_bytes": V8_MAX_WASM_MODULE_BYTES,
            "v8_module_limit_mib": round(V8_MAX_WASM_MODULE_BYTES / (1024 * 1024), 4),
            "max_func_body_bytes": self.max_func_body_bytes,
            "max_func_body_mib": self.max_func_body_mib,
            "v8_func_body_limit_bytes": V8_MAX_WASM_FUNCTION_BYTES,
            "func_body_headroom_bytes": self.func_body_headroom_bytes,
            "max_func_locals": self.max_func_locals,
            "v8_func_locals_limit": V8_MAX_WASM_FUNCTION_LOCALS,
            "func_locals_headroom": self.func_locals_headroom,
            "large_func_bodies_over_1mib": self.large_func_bodies_over_1mib,
            "total_code_func_count": self.total_code_func_count,
            "total_got_func_imports": self.total_got_func_imports,
            "total_table_size": self.total_table_size,
            "main_table_size": self.main_table_size,
            "side_table_size": self.side_table_size,
            "within_all_limits": self.within_all_limits,
        }

    def v8_headroom_manifest_dict(self) -> dict[str, Any]:
        return {
            "maxModuleBytes": self.max_module_bytes,
            "maxModuleMiB": self.max_module_mib,
            "maxModuleName": self.max_module_name,
            "minModuleHeadroomBytes": self.min_module_headroom_bytes,
            "minModuleHeadroomMiB": self.min_module_headroom_mib,
            "v8ModuleLimitBytes": V8_MAX_WASM_MODULE_BYTES,
            "v8ModuleLimitMiB": round(V8_MAX_WASM_MODULE_BYTES / (1024 * 1024), 4),
            "maxFuncBodyBytes": self.max_func_body_bytes,
            "maxFuncBodyMiB": self.max_func_body_mib,
            "v8FuncBodyLimitBytes": V8_MAX_WASM_FUNCTION_BYTES,
            "funcBodyHeadroomBytes": self.func_body_headroom_bytes,
            "maxFuncLocals": self.max_func_locals,
            "v8FuncLocalsLimit": V8_MAX_WASM_FUNCTION_LOCALS,
            "funcLocalsHeadroom": self.func_locals_headroom,
            "largeFuncBodiesOver1MiB": self.large_func_bodies_over_1mib,
            "totalCodeFuncCount": self.total_code_func_count,
            "totalGotFuncImports": self.total_got_func_imports,
            "totalTableSize": self.total_table_size,
            "mainTableSize": self.main_table_size,
            "sideTableSize": self.side_table_size,
            "withinAllLimits": self.within_all_limits,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "indirect_dispatch": self.indirect_dispatch,
            "modules": [m.to_dict() for m in self.modules],
            "totals": {
                "module_count": len(self.modules),
                "side_module_count": self.side_module_count,
                "wasm_bytes": self.total_wasm_bytes,
                "size_mib": self.total_size_mib,
                "func_imports": self.total_func_imports,
                "got_func_imports": self.total_got_func_imports,
                "got_mem_imports": self.total_got_mem_imports,
                "func_exports": self.total_func_exports,
                "table_size": self.total_table_size,
                "main_table_size": self.main_table_size,
                "side_table_size": self.side_table_size,
                "shard_dispatch_exports": self.shard_dispatch_exports,
                "shard_table_exports": self.shard_table_exports,
                "got_func_sub_imports": self.got_func_sub_imports,
                "got_func_shard_dispatch_imports": self.got_func_shard_dispatch_imports,
            },
            "v8_headroom": self.v8_headroom_dict(),
        }

    def to_manifest_dict(self) -> dict[str, Any]:
        """CamelCase numeric-only summary for `guest_manifest.json`."""
        return {
            "indirectDispatch": self.indirect_dispatch,
            "modules": [m.to_manifest_dict() for m in self.modules],
            "totals": {
                "moduleCount": len(self.modules),
                "sideModuleCount": self.side_module_count,
                "wasmBytes": self.total_wasm_bytes,
                "sizeMiB": self.total_size_mib,
                "funcImports": self.total_func_imports,
                "gotFuncImports": self.total_got_func_imports,
                "gotMemImports": self.total_got_mem_imports,
                "funcExports": self.total_func_exports,
                "tableSize": self.total_table_size,
                "mainTableSize": self.main_table_size,
                "sideTableSize": self.side_table_size,
                "shardDispatchExports": self.shard_dispatch_exports,
                "shardTableExports": self.shard_table_exports,
                "gotFuncSubImports": self.got_func_sub_imports,
                "gotFuncShardDispatchImports": self.got_func_shard_dispatch_imports,
            },
            "v8Headroom": self.v8_headroom_manifest_dict(),
        }

@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

@dataclass(frozen=True)
class SourceUnit:
    """One translation unit discovered from a recomp output directory."""

    unit_id: str
    path: Path
    kind: str  # "ll" | "c" | "cpp"
    module: str | None = None
    instructions: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.unit_id, "kind": self.kind}
        if self.module:
            out["module"] = self.module
        if self.instructions:
            out["instructions"] = self.instructions
        return out

def _first_existing(directory: Path, names: Sequence[str]) -> Path | None:
    if not directory.is_dir():
        return None
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None

@dataclass(frozen=True)
class Toolchain:
    emcc: Path | None
    emxx: Path | None
    origin: str
    emar: Path | None = None
    llvm_nm: Path | None = None

    @property
    def ok(self) -> bool:
        return self.emcc is not None

    def compiler_for(self, kind: str) -> Path | None:
        if kind == "cpp" and self.emxx is not None:
            return self.emxx
        return self.emcc

    def linker(self) -> Path | None:
        if self.emxx is not None:
            return self.emxx
        return self.emcc

    def archiver(self) -> Path | None:
        if self.emar is not None:
            return self.emar
        base = self.emcc or self.emxx
        if base is not None:
            sibling = _first_existing(base.parent, _EMAR_NAMES)
            if sibling is not None:
                return sibling
            suffix = base.suffix if base.suffix.lower() in {".bat", ".cmd", ".exe", ".py"} else ""
            return base.parent / f"emar{suffix}"
        return None

    def nm(self) -> Path | None:
        if self.llvm_nm is not None:
            return self.llvm_nm
        base = self.emxx or self.emcc
        if base is not None:
            for directory in (base.parent.parent / "bin", base.parent):
                found = _first_existing(directory, _LLVM_NM_NAMES)
                if found is not None:
                    return found
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "emcc_found": self.emcc is not None,
            "emxx_found": self.emxx is not None,
            "llvm_nm_found": self.nm() is not None,
            "origin": self.origin,
        }

@dataclass
class UnitBuildResult:
    unit: SourceUnit
    cache_key: str
    cache_hit: bool
    object_path: Path | None
    argv: tuple[str, ...]
    status: str  # "hit" | "compiled" | "planned" | "error"
    returncode: int = 0
    error: str | None = None
    seconds: float = 0.0
    object_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.unit.unit_id,
            "kind": self.unit.kind,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "status": self.status,
            "returncode": self.returncode,
            "argv": list(self.argv),
        }
        if self.unit.module:
            out["module"] = self.unit.module
        if self.error:
            out["error"] = self.error
        return out

@dataclass
class SideModuleResult:
    index: int
    name: str
    shards: tuple[str, ...] = ()
    response_file: str | None = None
    exports_response_file: str | None = None
    exported_symbol_count: int | None = None
    link_argv: tuple[str, ...] = ()
    wasm_bytes: int = 0
    exceeds_v8_1gib_limit: bool = False
    role: str = "shards"  # "shards" | "registration"
    wasm_metrics: WasmModuleMetrics | None = None
    estimated_bytes: int = 0
    side_module_mode: int = 1
    link_cache_hit: bool = False
    reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "role": self.role,
            "shard_count": len(self.shards),
            "shards": list(self.shards),
            "response_file": self.response_file,
            "exports_response_file": self.exports_response_file,
            "exported_symbol_count": self.exported_symbol_count,
            "link_argv": list(self.link_argv),
            "estimated_bytes": self.estimated_bytes,
            "estimated_size_mib": round(self.estimated_bytes / (1024 * 1024), 4)
            if self.estimated_bytes
            else 0.0,
            "wasm_bytes": self.wasm_bytes,
            "exceeds_v8_1gib_limit": self.exceeds_v8_1gib_limit,
            "side_module_mode": self.side_module_mode,
            "reused": self.reused,
            "wasm_metrics": self.wasm_metrics.to_dict() if self.wasm_metrics is not None else None,
        }

    def to_manifest_dict(self) -> dict[str, Any]:
        """CamelCase side-module entry for `guest_manifest.json` telemetry."""
        out: dict[str, Any] = {
            "index": self.index,
            "name": self.name,
            "role": self.role,
            "shardCount": len(self.shards),
            "shards": list(self.shards),
            "estimatedBytes": self.estimated_bytes,
            "estimatedSizeMiB": round(self.estimated_bytes / (1024 * 1024), 4)
            if self.estimated_bytes
            else 0.0,
            "wasmBytes": self.wasm_bytes,
            "sizeMiB": round(self.wasm_bytes / (1024 * 1024), 4) if self.wasm_bytes else 0.0,
            "exceedsV8_1GiBLimit": self.exceeds_v8_1gib_limit,
            "sideModuleMode": self.side_module_mode,
        }
        if self.exported_symbol_count is not None:
            out["exportedSymbolCount"] = self.exported_symbol_count
        return out

@dataclass
class BuildReport:
    ok: bool
    mode: str
    schema_version: int = SCHEMA_VERSION
    toolchain: Toolchain | None = None
    jobs: int = 1
    opt: str = "O2"
    opt_modules: dict[str, str] = field(default_factory=dict)
    compile_flags: tuple[str, ...] = ()
    link_flags: tuple[str, ...] = LINK_FLAGS
    sources: list[UnitBuildResult] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    link_argv: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    verify: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    linked_guest_boot: bool = False
    response_file: str | None = None
    sample: int = 0
    extrapolated: dict[str, Any] | None = None
    compile_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    object_bytes: int = 0
    wasm_bytes: int = 0
    exceeds_v8_1gib_limit: bool = False
    no_link_opt: bool = False
    shrink_largest_shards: int = 0
    wasm_exceptions: bool = False
    initial_memory: str | None = None
    stack_size: str | None = None
    assertions: int | None = None
    browser_boot_exports: bool = False
    split_modules: int = 1
    split_strategy: str = DEFAULT_SPLIT_STRATEGY
    max_side_module_mib: int = DEFAULT_MAX_SIDE_MODULE_MIB
    side_module_mode: int = 1
    side_modules: list[SideModuleResult] = field(default_factory=list)
    node_max_old_space_mb: int | None = None
    proxy_to_pthread: bool = False
    max_concurrent_pthread_loads: int = DEFAULT_MAX_CONCURRENT_PTHREAD_LOADS
    split_runtime_js_patches: dict[str, bool] | None = None
    indirect_dispatch: str = DEFAULT_INDIRECT_DISPATCH
    indirect_dispatch_source: str = "default"
    verify_max_table_imports: int | None = None
    guest_manifest: str | None = None
    guest_dll_modules: tuple[str, ...] = ()
    wasm_metrics: WasmBuildMetrics | None = None
    removed_stale_side_modules: list[str] = field(default_factory=list)
    reuse_side_modules: bool = False
    side_modules_reused: bool = False
    side_modules_reuse_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "schema_version": self.schema_version,
            "toolchain": self.toolchain.to_dict() if self.toolchain else None,
            "jobs": self.jobs,
            "opt": self.opt,
            "opt_modules": dict(self.opt_modules),
            "no_link_opt": self.no_link_opt,
            "shrink_largest_shards": self.shrink_largest_shards,
            "wasm_exceptions": self.wasm_exceptions,
            "initial_memory": self.initial_memory,
            "stack_size": self.stack_size,
            "assertions": self.assertions,
            "browser_boot_exports": self.browser_boot_exports,
            "split_modules": self.split_modules,
            "split_strategy": self.split_strategy,
            "max_side_module_mib": self.max_side_module_mib,
            "side_module_mode": self.side_module_mode,
            "side_modules": [m.to_dict() for m in self.side_modules],
            "removed_stale_side_modules": list(self.removed_stale_side_modules),
            "reuse_side_modules": self.reuse_side_modules,
            "side_modules_reused": self.side_modules_reused,
            "side_modules_reuse_reason": self.side_modules_reuse_reason,
            "node_max_old_space_mb": self.node_max_old_space_mb,
            "proxy_to_pthread": self.proxy_to_pthread,
            "max_concurrent_pthread_loads": self.max_concurrent_pthread_loads,
            "split_runtime_js_patches": (
                dict(self.split_runtime_js_patches)
                if self.split_runtime_js_patches is not None
                else None
            ),
            "indirect_dispatch": self.indirect_dispatch,
            "indirect_dispatch_source": self.indirect_dispatch_source,
            "verify_max_table_imports": self.verify_max_table_imports,
            "guest_manifest": self.guest_manifest,
            "guest_dll_modules": list(self.guest_dll_modules),
            "wasm_metrics": self.wasm_metrics.to_dict() if self.wasm_metrics is not None else None,
            "compile_flags": list(self.compile_flags),
            "link_flags": list(self.link_flags),
            "sources": [u.to_dict() for u in self.sources],
            "source_count": len(self.sources),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "link_argv": list(self.link_argv),
            "outputs": list(self.outputs),
            "verify": self.verify,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "linked_guest_boot": self.linked_guest_boot,
            "response_file": self.response_file,
            "sample": self.sample,
            "extrapolated": self.extrapolated,
            "compile_seconds": self.compile_seconds,
            "stage_seconds": dict(self.stage_seconds),
            "object_bytes": self.object_bytes,
            "wasm_bytes": self.wasm_bytes,
            "exceeds_v8_1gib_limit": self.exceeds_v8_1gib_limit,
        }
