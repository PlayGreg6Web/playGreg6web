"""CLI option and token parsers/validators for guest Wasm64 builds."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from .constants import (
    MAX_SIDE_MODULE_MIB_LIMIT,
    OPT_LEVELS,
    SPLIT_STRATEGIES,
    _SIZE_TOKEN_RE,
)
from .models import (
    BuildGuestWasmError,
    SourceUnit,
)


def parse_opt_level(raw: str) -> str:
    text = raw.strip()
    if text.startswith("-"):
        text = text[1:]
    if text in OPT_LEVELS:
        return text
    if text in {"0", "1", "2", "3", "s", "z"}:
        return f"O{text}"
    raise BuildGuestWasmError(f"invalid --opt {raw!r}; expected O0, O1, O2, O3, Os, or Oz")

def parse_opt_modules(
    raw: Sequence[str] | Mapping[str, str] | None,
) -> dict[str, str]:
    """Parse repeatable `--opt-module MODULE=LEVEL` overrides into `{module: opt_level}`."""
    if raw is None:
        return {}
    out: dict[str, str] = {}
    if isinstance(raw, Mapping):
        for mod_raw, level_raw in raw.items():
            if not isinstance(mod_raw, str) or not isinstance(level_raw, str):
                raise BuildGuestWasmError(
                    f"invalid --opt-module entry ({mod_raw!r}={level_raw!r}); expected MODULE=LEVEL"
                )
            mod = mod_raw.strip()
            if not mod or any(ch.isspace() for ch in mod):
                raise BuildGuestWasmError(
                    f"invalid --opt-module {mod_raw!r}={level_raw!r}; module name must be non-empty"
                )
            try:
                level = parse_opt_level(level_raw)
            except BuildGuestWasmError as exc:
                raise BuildGuestWasmError(
                    f"invalid --opt-module {mod_raw}={level_raw!r}; "
                    "expected level O0, O1, O2, O3, Os, or Oz"
                ) from exc
            out[mod] = level
        return out
    items: Sequence[str] = (raw,) if isinstance(raw, str) else raw
    for entry in items:
        if not isinstance(entry, str) or "=" not in entry:
            raise BuildGuestWasmError(
                f"invalid --opt-module {entry!r}; expected MODULE=LEVEL (e.g. bink2scarlett=O3)"
            )
        mod_raw, level_raw = entry.split("=", 1)
        mod = mod_raw.strip()
        if not mod or any(ch.isspace() for ch in mod):
            raise BuildGuestWasmError(
                f"invalid --opt-module {entry!r}; module name must be non-empty (expected MODULE=LEVEL)"
            )
        try:
            level = parse_opt_level(level_raw)
        except BuildGuestWasmError as exc:
            raise BuildGuestWasmError(
                f"invalid --opt-module {entry!r}; expected level O0, O1, O2, O3, Os, or Oz"
            ) from exc
        out[mod] = level
    return out

def _unit_module_name(unit: SourceUnit) -> str | None:
    """Return the logical module name for `unit` (e.g. `bink2scarlett`, `main`)."""
    if unit.module:
        return unit.module
    uid = unit.unit_id.replace("\\", "/")
    if "/" in uid:
        head = uid.split("/", 1)[0]
        if head and head not in {"lift", "stubs", "exports"}:
            return head
    stem = Path(uid).stem
    if "__" in stem:
        prefix = stem.split("__", 1)[0]
        if prefix:
            return prefix
    return None

def opt_level_for_unit(
    unit: SourceUnit,
    *,
    default_opt: str,
    opt_modules: Mapping[str, str] | None = None,
    shrink_ids: frozenset[str] = frozenset(),
) -> str:
    """Resolve the optimization level for a single `SourceUnit`.

    Precedence: explicit `--opt-module` override > `--shrink-largest-shards` (`-Oz`) > `--opt`.
    """
    if opt_modules:
        mod = _unit_module_name(unit)
        if mod is not None and mod in opt_modules:
            return opt_modules[mod]
    if unit.unit_id in shrink_ids:
        return "Oz"
    return default_opt

def parse_size_token(raw: str, *, flag_name: str) -> str:
    if not isinstance(raw, str):
        raise BuildGuestWasmError(
            f"invalid {flag_name} {raw!r}; expected non-empty positive alphanumeric size token (e.g. 64MB)"
        )
    token = raw.strip()
    match = _SIZE_TOKEN_RE.match(token)
    if match is None or int(match.group(1)) <= 0:
        raise BuildGuestWasmError(
            f"invalid {flag_name} {raw!r}; expected non-empty positive alphanumeric size token (e.g. 64MB, 8MB, 8388608)"
        )
    return token

def parse_assertions(raw: int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw not in (0, 1):
        raise BuildGuestWasmError(f"invalid --assertions {raw!r}; expected 0 or 1")
    return raw

def parse_split_modules(raw: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise BuildGuestWasmError(f"invalid --split-modules {raw!r}; expected an integer >= 1")
    return raw

def parse_split_strategy(raw: str) -> str:
    if not isinstance(raw, str):
        raise BuildGuestWasmError(
            f"invalid --split-strategy {raw!r}; expected 'balanced', 'contiguous', 'asymmetric', or 'capped'"
        )
    token = raw.strip().lower()
    if token not in SPLIT_STRATEGIES:
        raise BuildGuestWasmError(
            f"invalid --split-strategy {raw!r}; expected 'balanced', 'contiguous', 'asymmetric', or 'capped'"
        )
    return token

def parse_max_side_module_mib(raw: int) -> int:
    if (
        isinstance(raw, bool)
        or not isinstance(raw, int)
        or raw < 1
        or raw > MAX_SIDE_MODULE_MIB_LIMIT
    ):
        raise BuildGuestWasmError(
            f"invalid --max-side-module-mib {raw!r}; expected an integer between 1 and "
            f"{MAX_SIDE_MODULE_MIB_LIMIT} (V8 1 GiB module limit)"
        )
    return raw

def side_module_mode_for_strategy(strategy: str) -> int:
    """Return 2 for asymmetric/capped (pruned) side modules, else 1 (legacy default)."""
    return 2 if parse_split_strategy(strategy) in ("asymmetric", "capped") else 1

def parse_node_max_old_space_mb(raw: int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise BuildGuestWasmError(
            f"invalid --node-max-old-space-mb {raw!r}; expected an integer >= 1"
        )
    return raw

def parse_max_concurrent_pthread_loads(raw: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise BuildGuestWasmError(
            f"invalid --max-concurrent-pthread-loads {raw!r}; "
            "expected an integer >= 0 (0 disables throttling)"
        )
    return raw

def parse_max_idle_pthread_workers(raw: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise BuildGuestWasmError(
            f"invalid --max-idle-pthread-workers {raw!r}; "
            "expected an integer >= 0 (0 disables idle worker reclamation)"
        )
    return raw

def parse_verify_max_table_imports(raw: int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise BuildGuestWasmError(
            f"invalid --verify-max-table-imports {raw!r}; expected an integer >= 0"
        )
    return raw
