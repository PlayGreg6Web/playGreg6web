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

    def test_large_non_canonical_pack_is_staged_not_served_in_place(self):
        # #2419 real-game run: a big `full.wgsl.pack` alone in its directory was served in place; the
        # loader asked for splash/fallback only and booted the bundled pack while the run said `ok`.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = write_pack(root / "src" / "full.wgsl.pack", 40171, 4096)
            stage = root / "stage"
            served_dir, staged = rbb.prepare_shader_serving_dir(pack, stage, prefer_in_place=True)
            self.assertEqual(served_dir, stage)
            self.assertEqual(staged[0]["name"], "splash.wgsl.pack")
            self.assertEqual((stage / "splash.wgsl.pack").stat().st_size, pack.stat().st_size)
            canon = write_pack(root / "canon" / "splash.wgsl.pack", 3, 10)
            served_dir, staged = rbb.prepare_shader_serving_dir(canon, root / "stage2", prefer_in_place=True)
            self.assertEqual((served_dir, staged[0]["method"]), (canon.parent, "in_place"))

    def test_staging_is_verified_by_file_size(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = write_pack(root / "src" / "full.wgsl.pack", 9, 100)
            stage = root / "stage"
            stage.mkdir()
            with self.assertRaisesRegex(spg.PackGuardError, "not staged"):
                spg.verify_staged(stage, pack)
            write_pack(stage / "splash.wgsl.pack", 2)
            with self.assertRaisesRegex(spg.PackGuardError, "bytes"):
                spg.verify_staged(stage, pack)

            def truncating_copy(src: Path, dst: Path) -> None:
                dst.write_bytes(src.read_bytes()[:20])

            def no_link(_src: Path, _dst: Path) -> None:
                raise OSError("EXDEV")

            with self.assertRaisesRegex(rbb.RunnerError, "bytes"):
                rbb.prepare_shader_serving_dir(pack, root / "stage3", link_fn=no_link, copy_fn=truncating_copy)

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
        probe["bootState"]["frameStats"] = {"shaderCount": 3}  # an unrelated `shaderCount` is ignored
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

    def test_probe_size_mismatch_and_multi_pack_tolerance(self):
        probe = {"shaderPackStats": {"mode": "buffer", "packCount": 1, "shaderCount": 120, "totalPackBytes": 777}}
        self.assertEqual(self.evaluate(probe=probe).status, "pack_mismatch")
        ranged = {"shaderPackStats": {"mode": "ranged", "packCount": 1, "shaderCount": 120, "totalPackBytes": 777}}
        self.assertIsNone(self.evaluate(probe=ranged).status, "ranged packs only hold fetched ranges")
        multi = {"shaderPackStats": {"packCount": 2, "shaderCount": 99, "totalPackBytes": 777}}
        self.assertIsNone(self.evaluate(probe=multi).status)

    # Shapes from the #2419 real-game run (40171-key pack staged as splash.wgsl.pack, run was valid).
    REAL_STALL_LINES = (
        "[wgpu_worker] GPU stall: op=asyncPipeline(compute) durationMs=1592 id=1289 frame=94750 "
        "shaders=cs=0x1:17484 wgslBytes=17484",
        "[wgpu_worker] GPU stall: op=submit durationMs=9512 frame=2411 draws=0 dispatches=3 "
        "shaders=vs=0x2a:812,fs=0x2b:1290 wgslBytes=2102",
        "[wgpu_worker] GPU stall: op=shaderCompilationInfo durationMs=812 id=77 stage=fragment "
        "shader=0x3c bytes=48211 frame=3120",
        "[wgpu_worker] GPU stall progress: elapsedMs=1200 offset=10/20 curOp=draw 120 shaders 33 bytes",
        "[wgpu_worker] Loaded shader pack (40171 shaders) has 0 FSSM inter-stage reflection stages; ",
    )

    def test_console_counts_are_never_pack_counts(self):
        expected = spg.PackIdentity("full.wgsl.pack", 812_345_678, 40171)
        probe = {
            "bootState": {"bootMode": "wasm-guest", "shaderPackUrl": "/shaders/splash.wgsl.pack"},
            "diagnostics": {"shaderPackStats": {"mode": "ranged", "packCount": 1, "shaderCount": 40388}},
            # reflection stats reuse `shaderCount`; they are not the pack's entry count
            "reflection": {"shaderCount": 5120, "stagesIndexed": 5120},
        }
        result = self.evaluate(console=list(self.REAL_STALL_LINES), probe=probe, expected=expected)
        self.assertIsNone(result.status, result.detail)
        self.assertEqual(result.verified, "verified")

    def test_bundled_pack_after_404_is_a_mismatch_by_entry_count(self):
        expected = spg.PackIdentity("full.wgsl.pack", 812_345_678, 40171)
        console = [
            "GET /shaders/splash.wgsl.pack 404",
            "[wgpu_worker] GPU stall: op=submit durationMs=900 frame=40171 draws=1 dispatches=0",
        ]
        probe = {"bootState": {"shaderPackStats": {"mode": "buffer", "packCount": 1, "shaderCount": 1883}}}
        result = self.evaluate(console=console, probe=probe, expected=expected)
        self.assertEqual(result.status, "pack_mismatch")
        self.assertIn("1883", result.detail)
        self.assertIn("40171", result.detail)
        self.assertNotIn("splash.wgsl.pack instead", result.detail, "a 404 line is not a loaded pack")

    def test_static_count_is_exact_and_dynamic_shaders_do_not_mismatch(self):
        stats = {"mode": "buffer", "packCount": 1, "shaderCount": 140, "staticShaderCount": 120, "dynamicCount": 20}
        self.assertIsNone(self.evaluate(probe={"shaderPackStats": stats}).status)
        stats = dict(stats, staticShaderCount=130)
        self.assertEqual(self.evaluate(probe={"shaderPackStats": stats}).status, "pack_mismatch")
        bigger = {"mode": "buffer", "packCount": 1, "shaderCount": 500, "dynamicCount": 0}
        self.assertEqual(self.evaluate(probe={"shaderPackStats": bigger}).status, "pack_mismatch")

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
