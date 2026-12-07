import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_browser_boot as rbb  # noqa: E402
import shader_pack_guard as spg  # noqa: E402


def write_pack(path: Path, entries: int, pad: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"WGPK" + struct.pack("<III", 1, entries, 0) + b"\0" * pad)
    return path


class StagingTests(unittest.TestCase):
    def test_pack_is_staged_under_canonical_name_with_sidecars(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            pack = write_pack(src / "my_study.wgsl.pack", 7, 100)
            for name in (
                "my_study.wgsl.pack.reflect.json",
                "my_study.wgsl.pack.prewarm.pg6w",
                "my_study.wgsl.pack.wgslmeta.json",
                "README.md",
                "reflection-manifest.json",
            ):
                (src / name).write_text("{}")
            # a sibling pack makes in-place serving ambiguous only when it would shadow; staging never cares
            stage = root / "stage"
            stage.mkdir()
            write_pack(stage / "old.wgsl.pack", 1)
            (stage / "old.wgsl.pack.prewarm.pg6w").write_text("stale")

            served_dir, staged = rbb.prepare_shader_serving_dir(pack, stage, prefer_in_place=False)

            self.assertEqual(served_dir, stage)
            self.assertEqual(
                sorted(p.name for p in stage.iterdir()),
                [
                    "README.md",
                    "reflection-manifest.json",
                    "splash.wgsl.pack",
                    "splash.wgsl.pack.prewarm.pg6w",
                    "splash.wgsl.pack.reflect.json",
                    "splash.wgsl.pack.wgslmeta.json",
                ],
            )
            self.assertEqual(staged[0]["name"], "splash.wgsl.pack")
            self.assertEqual((stage / "splash.wgsl.pack").read_bytes(), pack.read_bytes())
            self.assertEqual(spg.read_pack_identity(pack, staged[0]["name"]).served_name, "splash.wgsl.pack")

    def test_stem_named_sidecar_is_found_and_in_place_keeps_names(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = write_pack(root / "a.wgsl.pack", 1)
            (root / "a.reflect.json").write_text("{}")
            staged = [p["name"] for p in spg.plan_staging(pack, root / "stage")]
            self.assertEqual(staged, ["splash.wgsl.pack", "splash.wgsl.pack.reflect.json"])
            in_place = spg.plan_staging(pack, root / "stage", in_place=True)
            self.assertEqual([p["name"] for p in in_place], ["a.wgsl.pack", "a.reflect.json"])
            self.assertTrue(all(Path(p["dst"]).parent == root for p in in_place))

    def test_invalid_pack_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(spg.PackGuardError, "unreadable"):
                spg.read_pack_identity(root / "nope.wgsl.pack")
            bad = root / "bad.wgsl.pack"
            bad.write_bytes(b"NOTAPACK" + b"\0" * 20)
            with self.assertRaisesRegex(spg.PackGuardError, "not a WGPK"):
                spg.read_pack_identity(bad)
            short = root / "short.wgsl.pack"
            short.write_bytes(b"WGPK")
            with self.assertRaisesRegex(spg.PackGuardError, "not a WGPK"):
                spg.read_pack_identity(short)
            ok = write_pack(root / "ok.wgsl.pack", 5, 3)
            ident = spg.read_pack_identity(ok)
            self.assertEqual((ident.entries, ident.bytes), (5, ok.stat().st_size))


class EvaluateRunTests(unittest.TestCase):
    EXPECTED = spg.PackIdentity(name="study.wgsl.pack", bytes=4096, entries=120)

    def evaluate(self, console=(), probe=None, expected=EXPECTED, smoke=False):
        return spg.evaluate_run(expected=expected, console_lines=list(console), probe=probe, smoke_requested=smoke)

    def test_matching_probe_stats_are_verified(self):
        probe = {"bootState": {"bootMode": "wasm-guest", "shaderPackStats": {"shaderCount": 120, "totalPackBytes": 4096}}}
        result = self.evaluate(probe=probe)
        self.assertIsNone(result.status)
        self.assertEqual(result.verified, "verified")

    def test_other_entry_count_is_a_mismatch(self):
        probe = {"bootState": {"bootMode": "wasm-guest", "shaderPackStats": {"shaderCount": 33, "totalPackBytes": 4096}}}
        result = self.evaluate(probe=probe)
        self.assertEqual(result.status, "pack_mismatch")
        self.assertIn("120", result.detail)
        self.assertIn("33", result.detail)

    def test_other_pack_name_in_log_is_a_mismatch(self):
        result = self.evaluate(console=["[loader] fetching /shaders/fallback.wgsl.pack (HTTP 200)"])
        self.assertEqual(result.status, "pack_mismatch")
        self.assertIn("fallback.wgsl.pack", result.detail)

    def test_in_place_served_name_is_expected(self):
        expected = spg.PackIdentity("study.wgsl.pack", 4096, 120, served_name="study.wgsl.pack")
        ok = self.evaluate(console=["[loader] fetching /shaders/study.wgsl.pack"], expected=expected)
        self.assertIsNone(ok.status)
        self.assertEqual(ok.verified, "verified")
        self.assertEqual(self.evaluate(console=["[loader] fetching /shaders/study.wgsl.pack"]).status, "pack_mismatch")

    def test_log_size_mismatch_and_multi_pack_tolerance(self):
        line = "[wgpu_worker] loaded shader pack: 99 shaders, 777 bytes"
        self.assertEqual(self.evaluate(console=[line]).status, "pack_mismatch")
        probe = {"shaderPackStats": {"packCount": 2, "shaderCount": 99, "totalPackBytes": 777}}
        self.assertIsNone(self.evaluate(probe=probe).status)

    def test_stall_line_fields_are_not_pack_counts(self):
        line = ("[wgpu_worker] GPU stall: op=asyncPipeline(compute) durationMs=1592 id=1289 frame=94750 "
                "shaders=cs=0x1:17484 wgslBytes=17484")
        self.assertIsNone(self.evaluate(console=[line]).status)

    def test_unidentified_pack_stays_ok_but_unverified(self):
        result = self.evaluate(console=["[boot] done"], probe={"bootState": {"bootMode": "wasm-guest"}})
        self.assertIsNone(result.status)
        self.assertEqual(result.verified, "unverified")

    def test_smoke_demo_when_not_requested(self):
        probe = {"bootState": {"bootMode": "smoke-demo", "sessionState": "running_smoke"}}
        result = self.evaluate(probe=probe, expected=None)
        self.assertEqual(result.status, "smoke_demo")
        self.assertIn("!!! SMOKE_DEMO", result.banner())
        self.assertEqual(self.evaluate(console=["Starting WebGPU smoke demo..."], expected=None).status, "smoke_demo")
        self.assertIsNone(self.evaluate(probe=probe, expected=None, smoke=True).status)

    def test_no_pack_given_is_not_checked(self):
        result = self.evaluate(console=["fetching /shaders/fallback.wgsl.pack"], expected=None)
        self.assertIsNone(result.status)
        self.assertEqual(result.verified, "not_applicable")

    def test_guard_session_downgrades_ok_status_only(self):
        def session(status):
            return SimpleNamespace(
                status=status,
                ok=status == "ok",
                exit_code=0,
                message="",
                console_lines=["fetching /shaders/fallback.wgsl.pack"],
                final_probe={},
            )

        ok = session("ok")
        result = spg.guard_session(ok, self.EXPECTED, False)
        self.assertEqual((ok.status, ok.ok, ok.exit_code), ("pack_mismatch", False, 1))
        self.assertTrue(ok.message.startswith("pack_mismatch: "))
        self.assertEqual(result.status, "pack_mismatch")
        fault = session("fault")
        spg.guard_session(fault, self.EXPECTED, False)
        self.assertEqual(fault.status, "fault")


if __name__ == "__main__":
    unittest.main()
