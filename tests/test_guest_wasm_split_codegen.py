"""Lifted shards at -O1 compile as -O1 IR + -O2 wasm codegen (tools/guest_wasm/ir_compile.py, #2419).

The mocked tests pin the commands and the cache key. The tool-gated test compiles synthetic IR (a recursive
function with many short-lived values, like a giant lifted function) both ways with the real emcc and runs it
under node: -O1 codegen keeps one wasm local per value, so the same host stack holds far fewer levels.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_guest_wasm as bgw  # noqa: E402


class FakeCompiler:
    """Records argv and writes each command's `-o` output."""

    def __init__(self, fail_call: int | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.fail_call = fail_call

    def __call__(self, argv: Sequence[str]) -> bgw.CommandResult:
        tokens = tuple(str(a) for a in argv)
        self.calls.append(tokens)
        if self.fail_call == len(self.calls):
            return bgw.CommandResult(returncode=1, stderr="boom")
        out = Path(tokens[tokens.index("-o") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00asm\x01\x00\x00\x00")
        return bgw.CommandResult(returncode=0)


class SplitCodegenCommandTests(unittest.TestCase):
    def _compile(self, root: Path, *, opt: str, kind: str = "ll", runner: FakeCompiler) -> bgw.UnitBuildResult:
        source = root / ("shard.ll" if kind == "ll" else "unit.cpp")
        if not source.exists():
            source.write_text('target triple = "wasm64-unknown-unknown"\n', encoding="utf-8")
        unit = bgw.SourceUnit(unit_id=f"main/{source.name}", path=source, kind=kind, module="main")
        return bgw.compile_unit(
            unit,
            compiler=Path("emcc"),
            flags=bgw.compile_flags_for(opt=opt, kind=kind),
            cache_dir=root / "cache",
            dry_run=False,
            run_command=runner,
        )

    def test_o1_shard_compiles_ir_at_o1_then_codegen_at_o2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeCompiler()
            result = self._compile(Path(tmp), opt="O1", runner=runner)
            self.assertEqual(result.status, "compiled")
            self.assertEqual(len(runner.calls), 2)
            ir_step, codegen_step = runner.calls
            self.assertIn("-O1", ir_step)
            self.assertIn("-emit-llvm", ir_step)
            bitcode = ir_step[ir_step.index("-o") + 1]
            self.assertIn(bitcode, codegen_step)
            self.assertNotIn("-O1", codegen_step)
            self.assertIn("-O2", codegen_step)
            self.assertIn("-disable-llvm-optzns", codegen_step)
            self.assertEqual(codegen_step[codegen_step.index("-o") + 1], str(result.object_path))
            self.assertFalse(Path(bitcode).exists(), "the intermediate bitcode is removed")
            self.assertIn("&&", result.argv)

    def test_other_levels_and_kinds_stay_one_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for opt, kind in (("O2", "ll"), ("O0", "ll"), ("O1", "cpp")):
                runner = FakeCompiler()
                self._compile(Path(tmp), opt=opt, kind=kind, runner=runner)
                self.assertEqual(len(runner.calls), 1, (opt, kind))
                self.assertNotIn("-emit-llvm", runner.calls[0])

    def test_split_is_part_of_the_cache_key(self) -> None:
        o1 = bgw.compile_flags_for(opt="O1", kind="ll")
        o2 = bgw.compile_flags_for(opt="O2", kind="ll")
        split_o1 = bgw.cache_key_for(b"ir", o1, kind="ll")
        plain_o2 = bgw.cache_key_for(b"ir", o2, kind="ll")
        with mock.patch("guest_wasm.ir_compile.splits_codegen", return_value=False):
            self.assertNotEqual(bgw.cache_key_for(b"ir", o1, kind="ll"), split_o1)
            self.assertEqual(bgw.cache_key_for(b"ir", o2, kind="ll"), plain_o2)

    def test_failed_ir_step_stops_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeCompiler(fail_call=1)
            result = self._compile(Path(tmp), opt="O1", runner=runner)
            self.assertEqual(result.status, "error")
            self.assertEqual(len(runner.calls), 1)
            bitcode = Path(runner.calls[0][runner.calls[0].index("-o") + 1])
            self.assertFalse(bitcode.exists())


REGISTERS = 16
LOOPS = 20
UPDATES = 64
V128 = "<2 x i64>"


def synthetic_ir() -> str:
    """`rec(n, p)` shaped like lifted SSE code after -O1: REGISTERS v128 values (guest XMM registers)
    carried through LOOPS loops by phis, each loop conditionally updating them UPDATES times, then a
    non-tail recursive call. Without the register coalescer every phi copy keeps its own local."""
    lines = ['target triple = "wasm64-unknown-unknown"', "", "define i64 @rec(i64 %n, ptr %p) {", "entry:"]
    lines += [f"  %e{r} = load volatile {V128}, ptr %p" for r in range(REGISTERS)]
    lines.append("  br label %l0")
    cur = [f"%e{r}" for r in range(REGISTERS)]
    pred = "entry"
    for loop in range(LOOPS):
        body: list[str] = []
        regs = [f"%h{loop}_{r}" for r in range(REGISTERS)]
        block = f"l{loop}"
        for u in range(UPDATES):
            k = (u * 5 + loop) % REGISTERS
            tag = f"{loop}_{u}"
            body += [
                f"  %c{tag} = load volatile i64, ptr %p",
                f"  %b{tag} = trunc i64 %c{tag} to i1",
                f"  br i1 %b{tag}, label %t{tag}, label %j{tag}",
                f"t{tag}:",
                f"  %n{tag} = add {V128} {regs[k]}, {regs[(k + 3) % REGISTERS]}",
                f"  store volatile {V128} %n{tag}, ptr %p",
                f"  br label %j{tag}",
                f"j{tag}:",
                f"  %m{tag} = phi {V128} [ %n{tag}, %t{tag} ], [ {regs[k]}, %{block} ]",
            ]
            regs[k] = f"%m{tag}"
            block = f"j{tag}"
        lines.append(f"l{loop}:")
        lines += [
            f"  %h{loop}_{r} = phi {V128} [ {cur[r]}, %{pred} ], [ {regs[r]}, %{block} ]"
            for r in range(REGISTERS)
        ]
        lines += body
        lines += [
            f"  %q{loop} = load volatile i64, ptr %p",
            f"  %again{loop} = trunc i64 %q{loop} to i1",
            f"  br i1 %again{loop}, label %l{loop}, label %x{loop}",
            f"x{loop}:",
            f"  br label %{'l' + str(loop + 1) if loop + 1 < LOOPS else 'fin'}",
        ]
        cur, pred = regs, f"x{loop}"
    lines += [
        "fin:",
        "  %done = icmp eq i64 %n, 0",
        "  br i1 %done, label %base, label %go",
        "base:",
        "  ret i64 0",
        "go:",
        "  %n1 = sub i64 %n, 1",
        "  %r = call i64 @rec(i64 %n1, ptr %p)",
        "  store volatile i64 %r, ptr %p",
    ]
    acc = "%r"
    for r in range(REGISTERS):
        lines += [f"  %w{r} = extractelement {V128} {cur[r]}, i32 0", f"  %z{r} = sub i64 %w{r}, {acc}"]
        acc = f"%z{r}"
    lines += [f"  ret i64 {acc}", "}", ""]
    return "\n".join(lines)


def _leb(data: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def max_local_bytes(wasm: bytes) -> int:
    """Largest declared-locals size (8 bytes per scalar, 16 per v128) of any function in a wasm object."""
    i, best = 8, 0
    while i < len(wasm):
        section = wasm[i]
        size, i = _leb(wasm, i + 1)
        if section == 10:
            count, j = _leb(wasm, i)
            for _ in range(count):
                body, j = _leb(wasm, j)
                groups, k = _leb(wasm, j)
                total = 0
                for _ in range(groups):
                    n, k = _leb(wasm, k)
                    total += n * (16 if wasm[k] == 0x7B else 8)
                    k += 1
                best = max(best, total)
                j += body
        i += size
    return best


DEPTH_JS = r"""
const fs = require('fs');
const mod = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const depth = (n) => {
  try {
    new WebAssembly.Instance(mod, {}).exports.rec(BigInt(n), 1024n);
    return true;
  } catch (e) {
    if (e instanceof RangeError) return false;
    throw e;
  }
};
let lo = 1, hi = 1 << 20;
while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (depth(mid)) lo = mid; else hi = mid - 1; }
process.stdout.write(String(lo));
"""


class SplitCodegenStackDepthTest(unittest.TestCase):
    def test_split_codegen_fits_deeper_recursion_in_the_same_host_stack(self) -> None:
        toolchain = bgw.discover_emscripten(repo_root=REPO_ROOT)
        node = shutil.which("node")
        if toolchain.emcc is None or node is None:
            self.skipTest("needs emcc and node")
        bin_dir = Path(toolchain.emcc).resolve().parent.parent / "bin"
        wasm_ld = next((p for p in (bin_dir / "wasm-ld.exe", bin_dir / "wasm-ld") if p.is_file()), None)
        if wasm_ld is None:
            self.skipTest("no wasm-ld next to emcc")
        flags = ("-sMEMORY64=1", "-O1", "-x", "ir", "-c")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "rec.ll"
            source.write_text(bgw.retarget_wasm64_ir(synthetic_ir()), encoding="utf-8")
            script = root / "depth.js"
            script.write_text(DEPTH_JS, encoding="utf-8")
            results = {}
            for name, split in (("o1", False), ("split", True)):
                obj = root / f"{name}.o"
                argvs = (
                    bgw.compile_argvs(toolchain.emcc, source, obj, flags, kind="ll")
                    if split
                    else (bgw.build_compile_argv(toolchain.emcc, source, obj, flags),)
                )
                self.assertEqual(len(argvs), 2 if split else 1)
                for argv in argvs:
                    subprocess.run(argv, check=True, capture_output=True, env=os.environ)
                wasm = root / f"{name}.wasm"
                subprocess.run(
                    [str(wasm_ld), "-mwasm64", "--no-entry", "--export=rec", "-o", str(wasm), str(obj)],
                    check=True,
                    capture_output=True,
                )
                depth = None
                for node_flags in (["--experimental-wasm-memory64"], []):
                    run = subprocess.run(
                        [node, *node_flags, str(script), str(wasm)], capture_output=True, text=True
                    )
                    if run.returncode == 0:
                        depth = int(run.stdout)
                        break
                if depth is None:
                    self.skipTest(f"node cannot run wasm64: {run.stderr.strip()[:200]}")
                results[name] = (max_local_bytes(obj.read_bytes()), depth)
            (o1_bytes, o1_depth), (split_bytes, split_depth) = results["o1"], results["split"]
            print(f"local bytes {o1_bytes} -> {split_bytes}, recursion depth {o1_depth} -> {split_depth}")
            self.assertLess(split_bytes * 3, o1_bytes * 2)
            self.assertGreater(split_depth * 10, o1_depth * 14)

if __name__ == "__main__":
    unittest.main()
