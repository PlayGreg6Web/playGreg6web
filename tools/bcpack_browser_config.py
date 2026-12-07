#!/usr/bin/env python3
"""Shared browser BCPack (.pg6bcpak) configuration, validation, and server env helper.

Priority: explicit CLI (`--bcpack-tables`) > `PLAYGTA6_BCPACK_TABLES` env > `.env` > `local-data/bcpack.pg6bcpak`.
Validation reuses `tools/check_bcpack_tables.py` with strictly sanitized basename-only diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TextIO

BCPACK_TABLES_ENV = "PLAYGTA6_BCPACK_TABLES"
BOOT_OPTIONS_BCPACK_TABLES_KEY = "bcpack_tables"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BCPACK_TABLES_REL = Path("local-data") / "bcpack.pg6bcpak"
MAX_BCPACK_TABLES_BYTES = 4 * 1024 * 1024  # 4 MiB cap (docs/BCPACK.md)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_UNC_BS_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;()\[\]]+")
_WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|,;()\[\]]*")
_POSIX_PATH_RE = re.compile(r"/(?:Users|home|tmp|var|opt|root|mnt|private|etc|usr|Library|Volumes)/[^\s\"'<>|,;()\[\]]*")


def _sanitize_text(raw: str) -> str:
    text = _UNC_BS_PATH_RE.sub("<path>", raw).replace("\\", "/")
    return _POSIX_PATH_RE.sub("<path>", _WINDOWS_PATH_RE.sub("<path>", text))


def basename_label(source: str | Path | None) -> str:
    """Return a sanitized basename-only label (splits on `/` and `\\`)."""
    raw = "" if source is None else str(source).strip().rstrip("/\\")
    if not raw:
        return "<unknown>"
    base = re.split(r"[/\\]+", raw)[-1]
    return "<unknown>" if (not base or (len(base) == 2 and base[1] == ":")) else _sanitize_text(base)


def _load_check_bcpack_tables() -> Any:
    if "check_bcpack_tables" in sys.modules:
        return sys.modules["check_bcpack_tables"]
    try:
        import check_bcpack_tables as mod
        return mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("check_bcpack_tables", Path(__file__).resolve().parent / "check_bcpack_tables.py")
        if spec is None or spec.loader is None:
            raise ImportError("failed to load tools/check_bcpack_tables.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["check_bcpack_tables"] = mod
        spec.loader.exec_module(mod)
        return mod


def validate_boot_options_bcpack_tables(value: Any) -> tuple[bool, str | bool | None, str | None]:
    """Validate `boot-options.json` `"bcpack_tables"` (`""`, `False`, or safe `/data/*.pg6bcpak`)."""
    err = "invalid boot-options: 'bcpack_tables' must be '', false, or a safe '/data/*.pg6bcpak' path"
    if value is False:
        return True, False, None
    if not isinstance(value, str):
        return False, None, err
    if value == "":
        return True, "", None
    if (len(value) > 256 or not value.startswith("/data/")
            or any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() for c in value)
            or any(tok in value for tok in ("\\", ":", "?", "#", "..", "//"))):
        return False, None, err
    segments = value[len("/data/"):].split("/")
    if not segments or any(not s or s in (".", "..") or not _SAFE_SEGMENT_RE.fullmatch(s) for s in segments):
        return False, None, err
    leaf = segments[-1]
    if not leaf.lower().endswith(".pg6bcpak") or len(leaf) <= len(".pg6bcpak"):
        return False, None, err
    return True, value, None


def require_boot_options_bcpack_tables(value: Any, error_cls: type[Exception] = ValueError) -> str | bool:
    """Validate `bcpack_tables` and return normalized value or raise `error_cls`."""
    ok, normalized, err = validate_boot_options_bcpack_tables(value)
    if not ok or normalized is None:
        raise error_cls(err or "invalid boot-options: 'bcpack_tables'")
    return normalized


def load_dotenv_bcpack_tables(repo_root: Path, env_file: Path | None = None) -> str:
    """Read `PLAYGTA6_BCPACK_TABLES` from `<repo>/.env` (or `env_file`), or return `""`."""
    target = env_file if env_file is not None else (repo_root / ".env")
    if not target.is_file():
        return ""
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() == BCPACK_TABLES_ENV:
            val = val.strip()
            return val[1:-1].strip() if (len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"')) else val
    return ""


def _resolve_candidate(raw: Path | str, repo_root: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    repo_candidate = repo_root / path
    return repo_candidate if (repo_candidate.exists() or not path.exists()) else path


def _parse_formats_from_notes(notes: list[str]) -> tuple[str, ...]:
    for note in notes:
        if ":" in note:
            tail = note.rsplit(":", 1)[-1].strip()
            return () if (not tail or tail.lower() == "none") else tuple(t.strip() for t in tail.split(",") if t.strip())
    return ()


def validate_bcpack_tables_file(path: Path) -> tuple[bool, tuple[str, ...], int, str | None, str | None]:
    """Validate a `.pg6bcpak` file via `check_bcpack_tables.py` with basename-only errors."""
    label = basename_label(path)
    if not path.is_file():
        return False, (), 0, None, f"BCPack tables file not found: '{label}'"
    try:
        size_bytes = int(path.stat().st_size)
    except OSError as exc:
        return False, (), 0, None, f"cannot stat BCPack tables file '{label}': {_sanitize_text(exc.strerror or type(exc).__name__)}"
    if size_bytes > MAX_BCPACK_TABLES_BYTES:
        return False, (), size_bytes, None, f"BCPack tables file '{label}' exceeds 4 MiB limit ({size_bytes} bytes)"
    try:
        data = path.read_bytes()
    except OSError as exc:
        return False, (), size_bytes, None, f"cannot read BCPack tables file '{label}': {_sanitize_text(exc.strerror or type(exc).__name__)}"
    digest = hashlib.sha256(data).hexdigest()
    problems, notes = _load_check_bcpack_tables().check(data)
    if problems:
        return False, (), len(data), digest, f"invalid BCPack tables file '{label}': {_sanitize_text('; '.join(problems))}"
    return True, _parse_formats_from_notes(notes), len(data), digest, None


@dataclass(frozen=True)
class BcpackTablesResolution:
    path: Path | None
    label: str | None
    source: str  # "cli" | "env" | "dotenv" | "default" | "none"
    valid: bool
    formats: tuple[str, ...] = ()
    size_bytes: int = 0
    sha256: str | None = None
    error: str | None = None
    warning: str | None = None

    @property
    def active_path(self) -> Path | None:
        return self.path if (self.valid and self.path is not None) else None

    def to_sanitized_dict(self) -> dict[str, Any]:
        return {
            "configured": self.source != "none", "source": self.source, "label": self.label,
            "valid": self.valid, "formats": list(self.formats), "size_bytes": self.size_bytes,
            "sha256": self.sha256, "error": self.error, "warning": self.warning,
        }


def resolve_bcpack_tables(
    *, cli_path: Path | str | None = None, env: Mapping[str, str] | None = None,
    repo_root: Path | None = None, env_file: Path | None = None,
) -> BcpackTablesResolution:
    """Resolve and validate BCPack tables: CLI > env > .env > existing local-data/bcpack.pg6bcpak."""
    repo = (repo_root or DEFAULT_REPO_ROOT).resolve()
    env_map = os.environ if env is None else env
    candidate: Path | None = None
    source = "none"
    if cli_path is not None and str(cli_path).strip():
        candidate, source = _resolve_candidate(str(cli_path).strip(), repo), "cli"
    elif (env_str := (env_map.get(BCPACK_TABLES_ENV) or "").strip()):
        candidate, source = _resolve_candidate(env_str, repo), "env"
    elif (dotenv_str := load_dotenv_bcpack_tables(repo, env_file=env_file).strip()):
        candidate, source = _resolve_candidate(dotenv_str, repo), "dotenv"
    elif (default_path := repo / DEFAULT_BCPACK_TABLES_REL).is_file():
        candidate, source = default_path, "default"
    if candidate is None:
        return BcpackTablesResolution(path=None, label=None, source="none", valid=False)
    ok, formats, size_bytes, digest, err = validate_bcpack_tables_file(candidate)
    label = basename_label(candidate)
    if ok:
        return BcpackTablesResolution(
            path=candidate.resolve(), label=label, source=source, valid=True,
            formats=formats, size_bytes=size_bytes, sha256=digest,
        )
    return BcpackTablesResolution(
        path=None, label=label, source=source, valid=False, size_bytes=size_bytes,
        sha256=digest, error=err, warning=None if source == "cli" else err,
    )


def resolve_for_browser_boot(
    cli_path: Path | str | None, env: Mapping[str, str] | None, repo_root: Path,
    error_cls: type[Exception] = ValueError, warn_stream: TextIO | None = None,
) -> BcpackTablesResolution:
    """Resolve tables for `run_browser_boot.py`; raise on bad CLI flag, warn on bad env/default."""
    res = resolve_bcpack_tables(cli_path=cli_path, env=env, repo_root=repo_root)
    if res.source == "cli" and not res.valid:
        raise error_cls(res.error or "invalid --bcpack-tables file")
    if res.warning and warn_stream is not None:
        print(f"[bcpack] warning ({res.source}): {res.warning}", file=warn_stream, flush=True)
    return res


def server_popen_kwargs(bcpack_tables_path: Path | None, base_env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return `subprocess.Popen` kwargs injecting `PLAYGTA6_BCPACK_TABLES` when a valid path is set."""
    if bcpack_tables_path is None:
        return {}
    child_env = dict(os.environ if base_env is None else base_env)
    child_env[BCPACK_TABLES_ENV] = str(bcpack_tables_path.resolve())
    return {"env": child_env}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve and validate browser BCPack tables.")
    parser.add_argument("--bcpack-tables", type=Path, default=None, metavar="FILE")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--print-path", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    res = resolve_bcpack_tables(cli_path=args.bcpack_tables, repo_root=args.repo)
    if args.as_json:
        print(json.dumps(res.to_sanitized_dict(), indent=2))
    elif args.print_path and res.active_path is not None:
        print(str(res.active_path))
    if res.source == "cli" and not res.valid:
        print(res.error or "invalid --bcpack-tables file", file=sys.stderr)
        return 1
    if res.warning:
        print(f"[bcpack] warning ({res.source}): {res.warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
