#!/usr/bin/env python3
"""Enforce source file line-count ceilings and a no-growth ratchet on legacy monoliths.

Rules:
- New production source files (.js, .mjs, .rs, .cpp, .h, .hpp, .py, .html, .css)
  under web/, runtime/, shaders/, recomp/, tools/, server/ must be <= 1,500 lines.
- New test source files under tests/ (or Rust *_tests.rs / tests.rs) must be <= 2,500 lines.
- Legacy files already above those ceilings are tracked in tools/file_line_budgets.json
  and may not grow past their recorded line budget.
- Run `python tools/check_file_budgets.py --update-ratchet` after shrinking or splitting
  a legacy file to tighten its budget downward (entries <= default limit are removed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "tools" / "file_line_budgets.json"

DEFAULT_PROD_MAX_LINES = 1500
DEFAULT_TEST_MAX_LINES = 2500

SCANNED_TOP_DIRS = ("web", "runtime", "shaders", "recomp", "tools", "server", "tests")
SCANNED_EXTENSIONS = frozenset({".js", ".mjs", ".rs", ".cpp", ".h", ".hpp", ".py", ".html", ".css"})
EXCLUDED_PREFIXES = (
    "web/dist/",
    "work/",
    "local-data/",
    "third_party/",
    "target/",
    ".git/",
)


def is_test_source(rel_posix: str) -> bool:
    if rel_posix.startswith("tests/"):
        return True
    name = rel_posix.rsplit("/", 1)[-1]
    return name == "tests.rs" or name.endswith("_tests.rs") or name.startswith("test_")


def is_scanned_source(rel_posix: str) -> bool:
    if any(rel_posix.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return False
    top = rel_posix.split("/", 1)[0]
    if top not in SCANNED_TOP_DIRS:
        return False
    suffix = Path(rel_posix).suffix.lower()
    return suffix in SCANNED_EXTENSIONS


def iter_tracked_sources(repo_root: Path) -> List[str]:
    """Return sorted POSIX-relative tracked (or fallback filesystem) source paths."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", *SCANNED_TOP_DIRS],
            cwd=str(repo_root),
            capture_output=True,
            check=True,
        )
        raw = proc.stdout.decode("utf-8", errors="replace")
        rels = [p for p in raw.split("\0") if p and is_scanned_source(p)]
        # Also include untracked new files inside scanned dirs so local checks catch them early.
        proc_untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *SCANNED_TOP_DIRS],
            cwd=str(repo_root),
            capture_output=True,
            check=True,
        )
        raw_u = proc_untracked.stdout.decode("utf-8", errors="replace")
        for p in raw_u.split("\0"):
            if p and is_scanned_source(p):
                rels.append(p)
        return sorted(set(rels))
    except Exception:
        found: List[str] = []
        for top in SCANNED_TOP_DIRS:
            base = repo_root / top
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if not path.is_file():
                    continue
                rel = path.relative_to(repo_root).as_posix()
                if is_scanned_source(rel):
                    found.append(rel)
        return sorted(found)


def count_lines(path: Path) -> int:
    data = path.read_bytes()
    if not data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def load_manifest(manifest_path: Path) -> Dict[str, object]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {manifest_path}")
    return data


def default_limit_for(rel_posix: str, prod_limit: int, test_limit: int) -> int:
    return test_limit if is_test_source(rel_posix) else prod_limit


def check_budgets(
    repo_root: Path,
    manifest_path: Path,
    rel_paths: Iterable[str] | None = None,
) -> Tuple[List[str], List[str]]:
    manifest = load_manifest(manifest_path)
    prod_limit = int(manifest.get("default_prod_max_lines", DEFAULT_PROD_MAX_LINES))
    test_limit = int(manifest.get("default_test_max_lines", DEFAULT_TEST_MAX_LINES))
    budgets: Dict[str, int] = {
        str(k): int(v) for k, v in dict(manifest.get("budgets", {})).items()
    }

    paths = list(rel_paths) if rel_paths is not None else iter_tracked_sources(repo_root)
    violations: List[str] = []
    shrinkable: List[str] = []

    for rel in paths:
        full = repo_root / rel
        if not full.is_file():
            continue
        lines = count_lines(full)
        base_limit = default_limit_for(rel, prod_limit, test_limit)
        if rel in budgets:
            budget = budgets[rel]
            if lines > budget:
                violations.append(
                    f"{rel}: {lines} lines exceeds legacy budget of {budget} lines "
                    f"(extract a <= {base_limit}-line module instead of growing this monolith)"
                )
            elif lines <= base_limit:
                shrinkable.append(
                    f"{rel}: {lines} lines is now <= {base_limit} (run --update-ratchet to remove legacy budget)"
                )
            elif budget - lines >= 150:
                shrinkable.append(
                    f"{rel}: {lines} lines is {budget - lines} lines below budget {budget} (run --update-ratchet)"
                )
        elif lines > base_limit:
            kind = "test" if is_test_source(rel) else "production"
            violations.append(
                f"{rel}: {lines} lines exceeds {kind} file ceiling of {base_limit} lines "
                f"(split into cohesive <= {base_limit}-line modules)"
            )

    return violations, shrinkable


def build_manifest(
    repo_root: Path,
    existing_manifest_path: Path | None,
    *,
    init_headroom_prod: int = 0,
    init_headroom_test: int = 0,
    custom_overrides: Dict[str, int] | None = None,
    ratchet_only: bool = False,
) -> Dict[str, object]:
    prod_limit = DEFAULT_PROD_MAX_LINES
    test_limit = DEFAULT_TEST_MAX_LINES
    existing_budgets: Dict[str, int] = {}
    if existing_manifest_path and existing_manifest_path.is_file():
        old = load_manifest(existing_manifest_path)
        prod_limit = int(old.get("default_prod_max_lines", DEFAULT_PROD_MAX_LINES))
        test_limit = int(old.get("default_test_max_lines", DEFAULT_TEST_MAX_LINES))
        existing_budgets = {str(k): int(v) for k, v in dict(old.get("budgets", {})).items()}

    new_budgets: Dict[str, int] = {}
    for rel in iter_tracked_sources(repo_root):
        full = repo_root / rel
        if not full.is_file():
            continue
        lines = count_lines(full)
        base_limit = default_limit_for(rel, prod_limit, test_limit)
        if lines <= base_limit:
            continue
        if ratchet_only:
            prev = existing_budgets.get(rel)
            if prev is not None:
                # Tightens downward whenever the file shrank; never raises an existing budget.
                new_budgets[rel] = min(prev, lines)
            else:
                new_budgets[rel] = lines
        else:
            headroom = init_headroom_test if is_test_source(rel) else init_headroom_prod
            new_budgets[rel] = lines + headroom

    if custom_overrides:
        for rel, cap in custom_overrides.items():
            if rel in new_budgets:
                new_budgets[rel] = cap

    return {
        "schema": "playgta6-file-line-budgets-v1",
        "default_prod_max_lines": prod_limit,
        "default_test_max_lines": test_limit,
        "budgets": dict(sorted(new_budgets.items())),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or ratchet source file line-count budgets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--update-ratchet",
        action="store_true",
        help="Tighten legacy budgets downward to current line counts (removes files <= default limit).",
    )
    parser.add_argument(
        "--init-baseline",
        action="store_true",
        help="Generate initial baseline manifest for existing legacy >1,500-line files.",
    )
    parser.add_argument("--prod-headroom", type=int, default=100)
    parser.add_argument("--test-headroom", type=int, default=200)
    args = parser.parse_args(argv)

    if args.init_baseline:
        data = build_manifest(
            REPO_ROOT,
            None,
            init_headroom_prod=args.prod_headroom,
            init_headroom_test=args.test_headroom,
            custom_overrides={"web/workers/wgpu_worker.js": 4500},
            ratchet_only=False,
        )
        args.manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline manifest with {len(data['budgets'])} legacy budgets to {args.manifest}")
        return 0

    if args.update_ratchet:
        data = build_manifest(REPO_ROOT, args.manifest, ratchet_only=True)
        args.manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Ratcheted manifest ({len(data['budgets'])} legacy budgets) at {args.manifest}")
        return 0

    violations, shrinkable = check_budgets(REPO_ROOT, args.manifest)
    if shrinkable:
        for note in shrinkable[:10]:
            print(f"[ratchet-tip] {note}")
    if violations:
        print("FILE LINE-BUDGET VIOLATIONS:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(f"OK: all source files satisfy line budgets ({args.manifest.name}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
