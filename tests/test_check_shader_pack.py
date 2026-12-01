"""tools/check_shader_pack.py end to end on synthetic WGSL packs (no game bytes). Needs cargo (builds the debug example)."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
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
# A stand-in for Dawn's tint (CI has none): reads the module path (last argument), exits 1 with a Tint-style diagnostic
# on stderr when the module contains "tint_reject", sleeps when it contains "tint_hang", else exits 0.
FAKE_TINT_BAT = "\r\n".join(
    [
        "@echo off",
        'findstr /C:"tint_reject" "%~3" >nul && (echo f.wgsl:1:1 error: fake rejection of \'zz\' 1>&2 & exit /b 1)',
        'findstr /C:"tint_hang" "%~3" >nul && ping -n 6 127.0.0.1 >nul',
        "exit /b 0",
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
    @classmethod
    def setUpClass(cls):
        csp.build("debug")

    def run_check(self, entries, version=None, extra=()):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "t.wgsl.pack"
            pack.write_bytes(wgpk.build_wgpk(entries, version=version))
            report = Path(d) / "report.json"
            out = io.StringIO()
            # The example writes to the inherited stdout handle, so capture through the report file instead.
            with contextlib.redirect_stdout(out):
                code = csp.main([str(pack), "--debug", "--no-build", "--json-out", str(report), *extra])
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
        code, rep, rows = self.run_tint_check([(1, COMPUTE, GOOD + "\n// tint_hang")], "--tint-timeout", "0.5")
        self.assertEqual(code, 1)
        t = rep["tint"]
        self.assertEqual((t["ok"], t["rejected"], t["unavailable"]), (0, 0, 1))
        self.assertEqual((t["tint_only"], t["naga_only"]), ([], []))
        self.assertTrue(rows[1].endswith("tint-unavailable"))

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


if __name__ == "__main__":
    unittest.main()
