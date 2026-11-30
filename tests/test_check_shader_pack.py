"""tools/check_shader_pack.py end to end on synthetic WGSL packs (no game bytes). Needs cargo (builds the debug example)."""

import contextlib
import io
import json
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
            return code, json.loads(report.read_text())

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
