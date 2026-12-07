import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_wgsl_pack as wgpk  # noqa: E402
import merge_wgsl_packs as mp  # noqa: E402


def _stage(stage_name: str = "vertex") -> dict:
    return {
        "stage": stage_name,
        "bindings": [{"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8}}],
    }


def _write_pack(d: Path, name: str, entries, stages=None, version: int = 2) -> Path:
    p = d / name
    p.write_bytes(wgpk.build_wgpk(entries, version=version))
    if stages is not None:
        (d / (name + ".reflect.json")).write_text(
            json.dumps({"schema": "playgta6-stage-reflection", "version": 3, "stages": stages}),
            encoding="utf-8",
        )
    return p


class MergeSidecarGuardTests(unittest.TestCase):
    def test_mixed_merge_with_verify_fails_cleanly_with_actionable_sanitized_error(self):
        secret = "secret_host_sidecar_guard_4411"
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / secret / "packs"
            d.mkdir(parents=True)
            delta = _write_pack(d, "delta.wgsl.pack", [(0x10, "vertex", "@vertex fn v() {}")])
            base = _write_pack(
                d,
                "base.wgsl.pack",
                [(0x20, "fragment", "@fragment fn f() {}")],
                {"0x0000000000000020": _stage("fragment")},
            )
            out = d / "merged.wgsl.pack"

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = mp.main([str(delta), str(base), "--out", str(out), "--verify"])

            self.assertEqual(rc, 1)
            err = stderr.getvalue()
            self.assertIn("delta.wgsl.pack.reflect.json", err)
            self.assertIn("tools/stage_reflection_sidecar.py", err)
            self.assertIn("--allow-missing-sidecars", err)
            self.assertNotIn(secret, err)
            self.assertNotIn(str(t), err)
            self.assertFalse(out.exists())
            self.assertFalse((d / "merged.wgsl.pack.reflect.json").exists())

            # Direct Python API also raises ValueError with actionable message.
            with self.assertRaises(ValueError) as ctx:
                mp.merge([delta, base], out, verify=True)
            self.assertIn("delta.wgsl.pack.reflect.json", str(ctx.exception))
            self.assertIn("tools/stage_reflection_sidecar.py", str(ctx.exception))

    def test_mixed_merge_with_verify_and_allow_missing_sidecars_succeeds_with_warning(self):
        secret = "secret_host_allow_missing_5522"
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / secret
            d.mkdir(parents=True)
            delta = _write_pack(d, "delta.wgsl.pack", [(0x10, "vertex", "@vertex fn v() {}")])
            base = _write_pack(
                d,
                "base.wgsl.pack",
                [(0x20, "fragment", "@fragment fn f() {}")],
                {"0x0000000000000020": _stage("fragment")},
            )
            out = d / "merged.wgsl.pack"

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = mp.main([str(delta), str(base), "--out", str(out), "--verify", "--allow-missing-sidecars", "--json"])

            self.assertEqual(rc, 0)
            warn = stderr.getvalue()
            self.assertIn("warning:", warn)
            self.assertIn("delta.wgsl.pack.reflect.json", warn)
            self.assertIn("tools/stage_reflection_sidecar.py", warn)
            self.assertNotIn(secret, warn + stdout.getvalue())
            summary = json.loads(stdout.getvalue())
            self.assertTrue(summary["verified"])
            self.assertEqual(summary["merged_entries"], 2)
            self.assertEqual(summary["sidecar_entries"], 1)
            self.assertEqual(summary["missing_sidecars"], ["delta.wgsl.pack.reflect.json"])
            self.assertTrue(out.exists())
            self.assertTrue((d / "merged.wgsl.pack.reflect.json").exists())

    def test_mixed_merge_without_verify_warns_and_require_sidecars_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            delta = _write_pack(d, "delta.wgsl.pack", [(0x10, "vertex", "@vertex fn v() {}")])
            base = _write_pack(
                d,
                "base.wgsl.pack",
                [(0x20, "fragment", "@fragment fn f() {}")],
                {"0x0000000000000020": _stage("fragment")},
            )
            out_warn = d / "warned.wgsl.pack"
            stderr_warn = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_warn):
                rc_warn = mp.main([str(delta), str(base), "--out", str(out_warn)])
            self.assertEqual(rc_warn, 0)
            self.assertIn("warning:", stderr_warn.getvalue())
            self.assertIn("delta.wgsl.pack.reflect.json", stderr_warn.getvalue())
            self.assertIn("tools/stage_reflection_sidecar.py", stderr_warn.getvalue())

            out_req = d / "required.wgsl.pack"
            stderr_req = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_req):
                rc_req = mp.main([str(delta), str(base), "--out", str(out_req), "--require-sidecars"])
            self.assertEqual(rc_req, 1)
            self.assertIn("delta.wgsl.pack.reflect.json", stderr_req.getvalue())
            self.assertFalse(out_req.exists())

    def test_homogeneous_all_reflected_with_verify_and_require_sidecars_succeeds_cleanly(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            a = _write_pack(
                d,
                "a.wgsl.pack",
                [(0x10, "vertex", "@vertex fn v() {}")],
                {"0x0000000000000010": _stage("vertex")},
            )
            b = _write_pack(
                d,
                "b.wgsl.pack",
                [(0x20, "fragment", "@fragment fn f() {}")],
                {"0x0000000000000020": _stage("fragment")},
            )
            out = d / "merged.wgsl.pack"

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = mp.main([str(a), str(b), "--out", str(out), "--verify", "--require-sidecars", "--json"])

            self.assertEqual(rc, 0)
            self.assertEqual(stderr.getvalue(), "")
            summary = json.loads(stdout.getvalue())
            self.assertTrue(summary["verified"])
            self.assertEqual(summary["sidecar_entries"], 2)
            self.assertNotIn("missing_sidecars", summary)

    def test_homogeneous_all_unreflected_without_sibling_summary_succeeds_unless_require_sidecars(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            a = _write_pack(d, "a.wgsl.pack", [(0x10, "vertex", "@vertex fn v() {}")])
            b = _write_pack(d, "b.wgsl.pack", [(0x20, "fragment", "@fragment fn f() {}")])
            out_ok = d / "ok.wgsl.pack"

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = mp.main([str(a), str(b), "--out", str(out_ok), "--verify", "--json"])

            self.assertEqual(rc, 0)
            self.assertEqual(stderr.getvalue(), "")
            summary = json.loads(stdout.getvalue())
            self.assertTrue(summary["verified"])
            self.assertIsNone(summary["sidecar_entries"])
            self.assertNotIn("missing_sidecars", summary)

            out_fail = d / "fail.wgsl.pack"
            stderr_req = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_req):
                rc_req = mp.main([str(a), str(b), "--out", str(out_fail), "--require-sidecars"])

            self.assertEqual(rc_req, 1)
            err = stderr_req.getvalue()
            self.assertIn("a.wgsl.pack.reflect.json", err)
            self.assertIn("b.wgsl.pack.reflect.json", err)
            self.assertIn("tools/stage_reflection_sidecar.py", err)
            self.assertFalse(out_fail.exists())

    def test_unreflected_pack_with_sibling_pack_summary_warns_without_leaking_host_path(self):
        secret = "secret_host_sibling_summary_6633"
        for sibling_name in ("pack-summary.json", "pack.json"):
            with self.subTest(sibling=sibling_name), tempfile.TemporaryDirectory() as t:
                d = Path(t) / secret / "parts"
                d.mkdir(parents=True)
                p = _write_pack(d, "std.wgsl.pack", [(0x30, "compute", "@compute @workgroup_size(1) fn c() {}")])
                (d / sibling_name).write_text("{}", encoding="utf-8")
                out = d / "merged.wgsl.pack"

                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    rc = mp.main([str(p), "--out", str(out), "--verify", "--json"])

                self.assertEqual(rc, 0)
                warn = stderr.getvalue()
                self.assertIn("warning:", warn)
                self.assertIn("std.wgsl.pack.reflect.json", warn)
                self.assertIn(sibling_name, warn)
                self.assertIn("tools/stage_reflection_sidecar.py", warn)
                self.assertNotIn(secret, warn + stdout.getvalue())
                self.assertNotIn(str(t), warn + stdout.getvalue())

                # With --require-sidecars, the same input fails cleanly.
                out_req = d / "req.wgsl.pack"
                stderr_req = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_req):
                    rc_req = mp.main([str(p), "--out", str(out_req), "--require-sidecars"])
                self.assertEqual(rc_req, 1)
                self.assertIn(sibling_name, stderr_req.getvalue())
                self.assertFalse(out_req.exists())


if __name__ == "__main__":
    unittest.main()
