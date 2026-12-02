"""tools/check_shader_pack.py end to end on synthetic WGSL packs (no game bytes). Needs cargo (builds the debug example)."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_shader_pack as csp  # noqa: E402
import inspect_wgsl_pack as wgpk  # noqa: E402

GOOD = "@compute @workgroup_size(1) fn main() { var x: u32 = 1u; x = x << 2u; }"
BAD_UNRESOLVED = "@compute @workgroup_size(1) fn main() { var x: u32 = 1u; x = x << ident_7; }"
BAD_UNRESOLVED_OTHER = BAD_UNRESOLVED.replace("ident_7", "ident_42")
BAD_SYNTAX = "@compute @workgroup_size(1) fn main( { }"
# Calls a runtime-owned RT helper without defining it: the runtime prepends the prelude at load time (a boot never sees
# this as undefined), so the gate must not report it. The same module with a typo'd helper must still fail.
CALLS_RT_HELPER = (
    "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n"
    "@compute @workgroup_size(1) fn main() { o[0] = pg6_load32(vec2<u32>(0u, 0u)); }"
)
COMPUTE = 3
# A module nested past Tint's parser limit (128 open brackets): naga parses it, Tint does not.
DEEP = (
    "@compute @workgroup_size(1) fn main() { var s: array<u32, 2>; var x = "
    + "min(s[1], " * 130
    + "s[0]"
    + ")" * 130
    + "; }"
)
# Prefer compiling a tiny native fake_tint binary once in setUpClass (rustc is always present alongside cargo):
# on Windows this avoids cmd.exe + findstr.exe + Defender .bat-scan stalls that can exceed short probe timeouts
# under load, and avoids any grandchild process when killed on timeout. Script shims stay as a fallback.
FAKE_TINT_RS = """\
fn main() {
    let path = std::env::args().last().unwrap_or_default();
    let src = std::fs::read_to_string(&path).unwrap_or_default();
    if src.contains("tint_reject") {
        eprintln!("f.wgsl:1:1 error: fake rejection of 'zz'");
        std::process::exit(1);
    }
    if src.contains("tint_hang") {
        std::thread::sleep(std::time::Duration::from_secs(30));
    }
}
"""
FAKE_TINT_BAT = "\r\n".join(
    [
        "@echo off",
        'findstr /C:"tint_reject" /C:"tint_hang" "%~3" >nul || exit /b 0',
        'findstr /C:"tint_reject" "%~3" >nul && (echo f.wgsl:1:1 error: fake rejection of \'zz\' 1>&2 & exit /b 1)',
        ":hang",
        "goto hang",
        "",
    ]
)
FAKE_TINT_SH = "\n".join(
    [
        "#!/bin/sh",
        'for last; do :; done',
        'if grep -q tint_reject "$last"; then echo "f.wgsl:1:1 error: fake rejection of \'zz\'" >&2; exit 1; fi',
        'if grep -q tint_hang "$last"; then sleep 5; fi',
        "exit 0",
        "",
    ]
)


@unittest.skipUnless(shutil.which("cargo"), "cargo not available")
class CheckShaderPackTests(unittest.TestCase):
    _fake_tint_dir: tempfile.TemporaryDirectory[str] | None = None
    _fake_tint_exe: Path | None = None

    @classmethod
    def setUpClass(cls):
        csp.build("debug")
        cls._fake_tint_dir = None
        cls._fake_tint_exe = None
        rustc = shutil.which("rustc")
        if rustc:
            td = tempfile.TemporaryDirectory()
            src = Path(td.name) / "fake_tint.rs"
            exe = Path(td.name) / ("fake_tint.exe" if sys.platform == "win32" else "fake_tint")
            src.write_text(FAKE_TINT_RS, encoding="utf-8")
            proc = subprocess.run([rustc, str(src), "-o", str(exe)], capture_output=True)
            if proc.returncode == 0 and exe.is_file():
                cls._fake_tint_dir = td
                cls._fake_tint_exe = exe
            else:
                td.cleanup()

    @classmethod
    def tearDownClass(cls):
        if cls._fake_tint_dir is not None:
            cls._fake_tint_dir.cleanup()
            cls._fake_tint_dir = None
            cls._fake_tint_exe = None

    def run_check(self, entries, version=None, extra=()):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "t.wgsl.pack"
            pack.write_bytes(wgpk.build_wgpk(entries, version=version))
            report = Path(d) / "report.json"
            out = io.StringIO()
            # The example writes to the inherited stdout handle, so capture through the report file instead.
            with contextlib.redirect_stdout(out):
                code = csp.main([str(pack), "--debug", "--no-build", "--json-out", str(report), *extra])
            self.assertTrue(report.is_file(), f"check_shader_pack exited {code} without writing report.json")
            rep = json.loads(report.read_text())
            # The report echoes the pack path, whose random temp-dir name can contain any substring a test asserts
            # is absent from the report (e.g. "zz"); nothing here checks it.
            rep.pop("pack", None)
            return code, rep

    def test_good_pack_exits_zero_for_v1_and_v2(self):
        for version in (1, 2):
            code, rep = self.run_check([(1, COMPUTE, GOOD), (2, COMPUTE, GOOD + "\n")], version=version)
            self.assertEqual(code, 0)
            self.assertEqual((rep["total"], rep["failed"], rep["version"]), (2, 0, version))

    def test_bad_modules_fail_grouped_by_class_with_samples_and_no_source(self):
        entries = [
            (1, COMPUTE, GOOD),
            (2, COMPUTE, BAD_UNRESOLVED),
            (3, COMPUTE, BAD_UNRESOLVED_OTHER),
            (4, COMPUTE, BAD_SYNTAX),
        ]
        code, rep = self.run_check(entries, extra=("--samples", "1"))
        self.assertEqual(code, 1)
        self.assertEqual((rep["total"], rep["failed"]), (4, 3))
        counts = sorted(c["count"] for c in rep["classes"])
        self.assertEqual(counts, [1, 2])  # same defect with other names/numbers is one class
        for c in rep["classes"]:
            self.assertEqual(len(c["samples"]), 1)
            self.assertRegex(c["samples"][0], r"^0x[0-9a-f]{16}$")
        dump = json.dumps(rep)
        self.assertNotIn("ident_7", dump)
        self.assertNotIn("ident_42", dump)

    def test_runtime_rt_helpers_are_not_reported_undefined(self):
        code, rep = self.run_check([(1, COMPUTE, CALLS_RT_HELPER)])
        self.assertEqual((code, rep["failed"]), (0, 0))
        code, rep = self.run_check([(1, COMPUTE, CALLS_RT_HELPER.replace("pg6_load32", "pg6_load33"))])
        self.assertEqual((code, rep["failed"]), (1, 1))

    def make_fake_tint(self, d):
        if self._fake_tint_exe is not None and self._fake_tint_exe.is_file():
            return self._fake_tint_exe
        win = sys.platform == "win32"
        exe = Path(d) / ("fake_tint.bat" if win else "fake_tint.sh")
        exe.write_bytes((FAKE_TINT_BAT if win else FAKE_TINT_SH).encode())
        exe.chmod(0o755)
        return exe

    def run_tint_check(self, entries, *extra):
        with tempfile.TemporaryDirectory() as d:
            detail = Path(d) / "detail.tsv"
            code, rep = self.run_check(
                entries, extra=("--tint", str(self.make_fake_tint(d)), "--detail-out", str(detail), *extra)
            )
            return code, rep, detail.read_text().splitlines()

    def test_tint_reports_naga_vs_tint_disagreements_as_their_own_classes(self):
        entries = [
            (1, COMPUTE, GOOD),  # both accept
            (2, COMPUTE, GOOD + "\n// tint_reject ident_1"),  # naga accepts, Tint rejects
            (3, COMPUTE, BAD_SYNTAX),  # naga rejects, Tint accepts
            (4, COMPUTE, BAD_SYNTAX + "\n// tint_reject"),  # both reject
        ]
        code, rep, rows = self.run_tint_check(entries)
        self.assertEqual(code, 1)
        t = rep["tint"]
        self.assertEqual((t["ok"], t["rejected"], t["unavailable"], t["both_reject"]), (2, 2, 0, 1))
        self.assertEqual([c["count"] for c in t["tint_only"]], [1])
        self.assertEqual([c["count"] for c in t["naga_only"]], [1])
        self.assertEqual(sum(c["count"] for c in t["rejected_classes"]), 2)
        self.assertEqual(t["tint_only"][0]["samples"], ["0x%016x" % 2])
        self.assertEqual(t["naga_only"][0]["samples"], ["0x%016x" % 3])
        self.assertNotIn("zz", json.dumps(rep))  # the classes mask quoted names
        # --detail-out: every module naga rejects or Tint does not accept, with the agreement; never source.
        self.assertEqual(rows[0].split("\t"), ["hash", "stage", "message", "tint", "agreement"])
        by_hash = {r.split("\t")[0]: r.split("\t") for r in rows[1:]}
        self.assertEqual(sorted(by_hash), ["0x%016x" % h for h in (2, 3, 4)])
        self.assertEqual(by_hash["0x%016x" % 2][3:], ["fake rejection of 'zz'", "tint-only"])
        self.assertEqual(by_hash["0x%016x" % 3][4], "naga-only")
        self.assertEqual(by_hash["0x%016x" % 4][4], "both-reject")
        self.assertNotIn("ident_1", "\n".join(rows))

    def test_tint_accepting_everything_exits_zero(self):
        code, rep, rows = self.run_tint_check([(1, COMPUTE, GOOD), (2, COMPUTE, GOOD + "\n")])
        self.assertEqual(code, 0)
        self.assertEqual((rep["tint"]["ok"], rep["tint"]["rejected"]), (2, 0))
        self.assertEqual(len(rows), 1)  # header only

    def test_tint_replaces_the_nesting_heuristic(self):
        # The built-in stand-in gate rejects DEEP; with a Tint on the line, Tint is the judge (the fake accepts it).
        code, rep = self.run_check([(1, COMPUTE, DEEP)])
        self.assertEqual((code, rep["failed"]), (1, 1))
        code, rep, _ = self.run_tint_check([(1, COMPUTE, DEEP)])
        self.assertEqual((code, rep["failed"], rep["tint"]["rejected"]), (0, 0, 0))

    def test_tint_timeout_is_no_verdict_not_a_rejection(self):
        timeout_arg = "0.5" if self._fake_tint_exe is not None else "1.5"
        t0 = time.monotonic()
        code, rep, rows = self.run_tint_check([(1, COMPUTE, GOOD + "\n// tint_hang")], "--tint-timeout", timeout_arg)
        elapsed = time.monotonic() - t0
        self.assertEqual(code, 1)
        t = rep["tint"]
        self.assertEqual((t["ok"], t["rejected"], t["unavailable"]), (0, 0, 1))
        self.assertEqual((t["tint_only"], t["naga_only"]), ([], []))
        self.assertTrue(rows[1].endswith("tint-unavailable"))
        # Killing the timed-out shim must not leave an orphaned grandchild blocking exit for 5+ seconds.
        self.assertLess(elapsed, 4.5)

    def test_without_tint_the_report_has_no_tint_section(self):
        code, rep = self.run_check([(1, COMPUTE, GOOD)])
        self.assertEqual(code, 0)
        self.assertNotIn("tint", rep)

    def test_missing_or_broken_tint_exits_two(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "t.wgsl.pack"
            pack.write_bytes(wgpk.build_wgpk([(1, COMPUTE, GOOD)]))
            base = [str(pack), "--debug", "--no-build", "--tint"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(csp.main([*base, str(Path(d) / "nope.exe")]), 2)
                # exists but is no tint: the probe module fails, so the run stops instead of rejecting every module
                junk = Path(d) / "junk.exe"
                junk.write_bytes(b"not an executable")
                self.assertEqual(csp.main([*base, str(junk)]), 2)

    @unittest.skipUnless(os.environ.get("PG6_TINT"), "set PG6_TINT=<Dawn's tint> to run against the real Tint")
    def test_real_tint(self):
        entries = [(1, COMPUTE, GOOD), (2, COMPUTE, DEEP), (3, COMPUTE, BAD_UNRESOLVED)]
        code, rep = self.run_check(entries, extra=("--tint", os.environ["PG6_TINT"]))
        t = rep["tint"]
        self.assertEqual((code, t["ok"], t["rejected"], t["both_reject"]), (1, 1, 2, 1))
        self.assertEqual(t["tint_only"][0]["samples"], ["0x%016x" % 2])
        self.assertIn("maximum parser recursive depth reached", t["tint_only"][0]["class"])

    def test_bad_pack_file_exits_two(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "junk.pack"
            pack.write_bytes(b"not a pack at all, really")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(csp.main([str(pack), "--debug", "--no-build"]), 2)

    def test_missing_pack_exits_two(self):
        self.assertEqual(csp.main([str(Path(tempfile.gettempdir()) / "nope.wgsl.pack"), "--no-build"]), 2)


class CheckShaderPackSubprocessTests(unittest.TestCase):
    def test_invalid_tint_timeout_exits_two(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "t.wgsl.pack"
            pack.write_bytes(wgpk.build_wgpk([(1, COMPUTE, GOOD)]))
            for bad in ("0", "-1.5", "nan", "inf"):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    rc = csp.main([str(pack), "--no-build", "--tint-timeout", bad])
                self.assertEqual(rc, 2)
                self.assertIn("invalid --tint-timeout", stderr.getvalue())

    def test_run_subprocess_handles_missing_executable_without_oserror(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = csp._run_subprocess([str(Path(tempfile.gettempdir()) / "definitely_missing_binary_pg6.exe")])
        self.assertEqual(rc, 2)
        self.assertIn("failed to run", stderr.getvalue())

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Object descendant cleanup test")
    def test_windows_job_object_reaps_orphaned_grandchild_on_exit(self):
        with tempfile.TemporaryDirectory() as d:
            pid_file = Path(d) / "grandchild.pid"
            # Parent spawns a sleeping Python grandchild and exits immediately; the kill-on-close
            # Job Object must terminate the grandchild so no orphan survives.
            parent_code = (
                "import pathlib, subprocess, sys; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')"
            )
            t0 = time.monotonic()
            rc = csp._run_subprocess([sys.executable, "-c", parent_code])
            elapsed = time.monotonic() - t0
            self.assertEqual(rc, 0)
            self.assertLess(elapsed, 5.0)
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Confirm the grandchild is no longer running (WaitForSingleObject on process handle).
            import ctypes

            SYNCHRONIZE = 0x00100000
            WAIT_OBJECT_0 = 0x00000000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(SYNCHRONIZE, False, child_pid)
            if handle:
                try:
                    wait_rc = kernel32.WaitForSingleObject(handle, 2000)
                    self.assertEqual(wait_rc, WAIT_OBJECT_0, "grandchild process was not reaped by Job Object")
                finally:
                    kernel32.CloseHandle(handle)


if __name__ == "__main__":
    unittest.main()
