import io
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "server"))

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


class ServedLocationTests(unittest.TestCase):
    """Whatever the web tree looks like, the staged pack is what `/shaders/splash.wgsl.pack` serves."""

    @staticmethod
    def server_url(web_dir: Path, shaders_dir: Path) -> str | None:
        cmd = rbb.build_server_cmd(
            repo=REPO_ROOT, host="127.0.0.1", port=1, web_dir=web_dir, data_dir=web_dir / "data",
            boot_dir=None, game_dir=None, shaders_dir=shaders_dir,
        )
        assert cmd[cmd.index("--web") + 1] == str(web_dir) and cmd[cmd.index("--shaders") + 1] == str(shaders_dir)
        import serve_local

        return serve_local._discover_shader_pack_url(shaders_dir)

    def stage(self, root: Path, pack: Path, web_dir: Path, *, no_link: bool = False):
        decoy = write_pack(web_dir / "shaders" / "splash.wgsl.pack", 3, 8)  # the tree's own pack must not win
        link_fn = (lambda _s, _d: (_ for _ in ()).throw(OSError("EXDEV"))) if no_link else os.link
        served_dir, staged = rbb.prepare_shader_serving_dir(pack, root / "stage", link_fn=link_fn)
        ident = spg.read_pack_identity(pack, staged[0]["name"])
        url = self.server_url(web_dir, served_dir)
        spg.check_server_status(ident, {"preferredShaderPackUrl": url})
        self.assertEqual(url, "/shaders/splash.wgsl.pack")
        self.assertEqual((served_dir / "splash.wgsl.pack").stat().st_size, pack.stat().st_size)
        self.assertNotEqual(decoy.stat().st_size, pack.stat().st_size)
        return served_dir

    def test_full_web_tree_dist_dir_custom_name_and_other_drive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for label, web_dir, name, no_link in (
                ("full", root / "repo" / "web", "std.wgsl.pack", False),
                ("dist", root / "repo" / "web" / "dist", "dist_pack.wgsl.pack", False),
                ("custom", root / "elsewhere", "My Study v2.wgsl.pack", False),
                ("drive", root / "drive_c" / "web", "bigpack.wgsl.pack", True),  # no hardlink across volumes
            ):
                with self.subTest(label):
                    pack = write_pack(root / ("src_" + label) / name, 40, 500)
                    self.stage(root / label, pack, web_dir, no_link=no_link)

    def test_served_name_follows_the_mode_normal_and_v2_streaming(self):
        # Normal mode: the loader asks for splash.wgsl.pack. v2 streaming mode (v2 header + .reflect.json,
        # low-RAM): it streams from the server's /shaders/<name>, so the pack keeps its own name.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for label, version, sidecar, want in (
                ("normal", 1, True, "splash.wgsl.pack"),
                ("v2_without_sidecar", 2, False, "splash.wgsl.pack"),
                ("streaming", 2, True, "std.wgsl.pack"),
            ):
                with self.subTest(label):
                    pack = root / label / "std.wgsl.pack"
                    pack.parent.mkdir(parents=True)
                    pack.write_bytes(b"WGPK" + struct.pack("<III", version, 0, 0) + bytes(16))
                    if sidecar:
                        Path(str(pack) + ".reflect.json").write_text("{}")
                    stage = root / label / "stage"
                    served_dir, staged = rbb.prepare_shader_serving_dir(pack, stage)
                    self.assertEqual((served_dir, staged[0]["name"]), (stage, want))
                    self.assertEqual(sorted(p.name for p in stage.iterdir())[0], want)
                    ident = spg.read_pack_identity(pack, staged[0]["name"])
                    url = self.server_url(root / label / "web", served_dir)
                    self.assertEqual(url, f"/shaders/{want}")
                    spg.check_server_status(ident, {"preferredShaderPackUrl": url})
                    other = "splash.wgsl.pack" if want != "splash.wgsl.pack" else "std.wgsl.pack"
                    with self.assertRaises(spg.PackGuardError):
                        spg.check_server_status(ident, {"preferredShaderPackUrl": f"/shaders/{other}"})
                    probe = {"preferredShaderPackUrl": f"/shaders/{want}", "realPackDrawCount": 3}
                    ok = spg.evaluate_run(expected=ident, console_lines=[], probe=probe, smoke_requested=False)
                    self.assertIsNone(ok.status)
                    probe["preferredShaderPackUrl"] = f"/shaders/{other}"
                    bad = spg.evaluate_run(expected=ident, console_lines=[], probe=probe, smoke_requested=False)
                    self.assertEqual(bad.status, spg.STATUS_PACK_MISMATCH)
                    # in place only under the served name
                    in_dir, in_staged = rbb.prepare_shader_serving_dir(pack, root / label / "s2", prefer_in_place=True)
                    self.assertEqual(in_dir == pack.parent, want == "std.wgsl.pack")
                    self.assertEqual(in_staged[0]["name"], want)

    def test_server_pointing_at_another_pack_fails_before_chrome(self):
        ident = spg.PackIdentity("study.wgsl.pack", 100, 5)
        for bad in ("/shaders/std.wgsl.pack", "/shaders/fallback.wgsl.pack", "/web/shaders/splash.wgsl.pack", None):
            with self.assertRaisesRegex(spg.PackGuardError, "would serve"):
                spg.check_server_status(ident, {"preferredShaderPackUrl": bad})
        spg.check_server_status(ident, {"preferredShaderPackUrl": "http://h:1/shaders/Splash.wgsl.pack?x=1"})

        def ready(*_a, **_k):
            return {"api_status": {"preferredShaderPackUrl": "/shaders/std.wgsl.pack"}}

        with self.assertRaisesRegex(rbb.RunnerError, "would serve"):
            spg.checked_server_wait(ready, ident, rbb.RunnerError)("h", 1)
        self.assertIs(spg.checked_server_wait(ready, None, rbb.RunnerError), ready)


class PackUrlAndDrawTests(unittest.TestCase):
    EXPECTED = spg.PackIdentity(name="study.wgsl.pack", bytes=4096, entries=120)

    def run_guard(self, probe, **kw):
        return spg.evaluate_run(expected=self.EXPECTED, console_lines=[], probe=probe, smoke_requested=False, **kw)

    def probe(self, url="/shaders/splash.wgsl.pack", draws=12):
        stats = {"shaderPackStats": {"staticShaderCount": 120, "totalPackBytes": 4096}}
        return {"bootState": {"gpu": {"realPackDrawCount": draws}}, "loader": {"preferredShaderPackUrl": url, **stats}}

    def test_wrong_directory_for_the_loaded_pack_is_a_mismatch(self):
        self.assertIsNone(self.run_guard(self.probe()).status)
        result = self.run_guard(self.probe(url="http://127.0.0.1:9/boot/splash.wgsl.pack"))
        self.assertEqual(result.status, "pack_mismatch")
        self.assertIn("/boot/splash.wgsl.pack", result.detail)
        self.assertTrue(result.banner().startswith("!!! PACK_MISMATCH"))

    def test_entry_count_and_size_differences_are_mismatches(self):
        probe = self.probe()
        probe["loader"]["shaderPackStats"].update(staticShaderCount=3, totalPackBytes=8)
        self.assertEqual(self.run_guard(probe).status, "pack_mismatch")

    def test_loaded_but_never_drawn_is_not_ok(self):
        result = self.run_guard(self.probe(draws=0))
        self.assertEqual(result.status, "pack_no_draws")
        self.assertIn("0 real-pack draws", result.detail)
        black = self.run_guard(self.probe(draws=5), non_black_frames=0, captured_frames=4)
        self.assertEqual(black.status, "pack_no_draws")
        self.assertIsNone(self.run_guard(self.probe(draws=5), non_black_frames=2, captured_frames=4).status)
        self.assertIsNone(self.run_guard(self.probe(draws=5), non_black_frames=0, captured_frames=0).status)
        smoke = spg.evaluate_run(
            expected=self.EXPECTED, console_lines=[], probe=self.probe(draws=0), smoke_requested=True
        )
        self.assertIsNone(smoke.status)

    def test_no_draw_counter_stays_unjudged_and_mismatch_wins(self):
        probe = self.probe()
        del probe["bootState"]
        self.assertIsNone(self.run_guard(probe).status)
        wrong = self.probe(url="/shaders/other.wgsl.pack", draws=0)
        self.assertEqual(self.run_guard(wrong).status, "pack_mismatch")


class RunnerIntegrationTests(unittest.TestCase):
    """End-to-end `_run` checks for pack identity ordering, guard report writing, and warm-pass skipping."""

    @staticmethod
    def _make_repo(root: Path) -> tuple[Path, Path]:
        repo = root / "repo"
        (repo / "web" / "dist").mkdir(parents=True)
        (repo / "web" / "index.html").write_text("<!doctype html>\n", encoding="utf-8")
        (repo / "web" / "dist" / "runtime.wasm").write_bytes(b"\0asm")
        (repo / "work" / "recomp_build").mkdir(parents=True)
        (repo / "work" / "recomp_build" / "program-manifest.json").write_text("{}", encoding="utf-8")
        chrome = root / "chrome"
        chrome.write_bytes(b"bin")
        return repo, chrome

    @staticmethod
    def _run_cli(repo: Path, chrome: Path, argv: list[str], session_runner) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = rbb.main(
                argv,
                runner=lambda *_a, **_k: 0,
                session_runner=session_runner,
                chrome_discoverer=lambda explicit, **_k: explicit if explicit is not None else chrome,
                env={},
                repo_root=repo,
            )
        return code, out.getvalue(), err.getvalue()

    def test_read_pack_identity_runs_before_staging_and_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo, chrome = self._make_repo(root)
            stage_dir = repo / "work" / "browser-boot" / "staged-shaders"
            stage_dir.mkdir(parents=True)
            sentinel = stage_dir / "existing.wgsl.pack"
            sentinel.write_bytes(b"keep-me")

            # 1. Invalid pack fails before prepare_shader_serving_dir touches stage_dir
            bad_pack = root / "bad.wgsl.pack"
            bad_pack.write_bytes(b"NOT_WGPK_HEADER!")
            with mock.patch.object(rbb, "prepare_shader_serving_dir", wraps=rbb.prepare_shader_serving_dir) as prep:
                code, _out, err = self._run_cli(
                    repo,
                    chrome,
                    ["--trust-build", "--build-only", "--shader-pack", str(bad_pack)],
                    session_runner=lambda **_k: self.fail("session must not run on invalid pack"),
                )
            self.assertEqual(code, 2, err)
            self.assertIn("not a WGPK", err)
            prep.assert_not_called()
            self.assertTrue(sentinel.is_file(), "stage_dir must remain untouched when read_pack_identity fails")

            # 2. Valid pack reads identity strictly before prepare_shader_serving_dir
            good_pack = write_pack(root / "src" / "study.wgsl.pack", 12, 64)
            order: list[str] = []
            orig_read = spg.read_pack_identity
            orig_prep = rbb.prepare_shader_serving_dir

            def tracked_read(*a, **kw):
                order.append("read_pack_identity")
                return orig_read(*a, **kw)

            def tracked_prep(*a, **kw):
                order.append("prepare_shader_serving_dir")
                return orig_prep(*a, **kw)

            with (
                mock.patch.object(spg, "read_pack_identity", side_effect=tracked_read),
                mock.patch.object(rbb, "prepare_shader_serving_dir", side_effect=tracked_prep),
            ):
                code, _out, err = self._run_cli(
                    repo,
                    chrome,
                    ["--trust-build", "--build-only", "--shader-pack", str(good_pack)],
                    session_runner=lambda **_k: self.fail("session must not run in --build-only"),
                )
            self.assertEqual(code, 0, err)
            self.assertEqual(order, ["read_pack_identity", "prepare_shader_serving_dir"])

    def test_guard_failure_without_probe_writes_report_and_exits_4(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo, chrome = self._make_repo(root)
            pack = write_pack(root / "src" / "study.wgsl.pack", 120, 64)
            run_name = "guard-empty-probe"

            def fake_session(**_kwargs):
                return rbb.BrowserSessionResult(
                    ok=True,
                    exit_code=0,
                    elapsed_ms=100.0,
                    status="ok",
                    message="Running",
                    crashed=False,
                    server_ready={"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    final_probe={},
                    console_lines=["[loader] fetching /shaders/fallback.wgsl.pack (HTTP 200)"],
                    page_errors=[],
                    presents=[],
                    first_present_ms=None,
                )

            code, out, err = self._run_cli(
                repo,
                chrome,
                ["--trust-build", "--name", run_name, "--shader-pack", str(pack)],
                session_runner=fake_session,
            )
            self.assertEqual(code, 4, f"expected exit 4, got {code}\nout={out}\nerr={err}")
            run_dir = repo / "work" / "browser-boot" / "runs" / run_name
            report = json.loads((run_dir / "boot-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], spg.STATUS_PACK_MISMATCH)
            self.assertIn("!!! PACK_MISMATCH", (run_dir / "digest.txt").read_text(encoding="utf-8"))
            self.assertIn("!!! PACK_MISMATCH", err)

    def test_guard_failure_skips_warm_pass_and_exits_4(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo, chrome = self._make_repo(root)
            pack = write_pack(root / "src" / "study.wgsl.pack", 120, 64)
            run_name = "guard-skips-warm"
            session_calls: list[dict] = []

            def fake_session(**kwargs):
                session_calls.append(kwargs)
                return rbb.BrowserSessionResult(
                    ok=True,
                    exit_code=0,
                    elapsed_ms=100.0,
                    status="ok",
                    message="Running",
                    crashed=False,
                    server_ready={"status_code": 200, "coop": "same-origin", "coep": "require-corp"},
                    final_probe={
                        "bootState": {
                            "bootMode": "real-wasm64",
                            "sessionState": "running_wasm",
                            "shaderPackStats": {"mode": "buffer", "packCount": 1, "shaderCount": 12, "totalPackBytes": 8},
                        }
                    },
                    console_lines=["[loader] fetching /shaders/fallback.wgsl.pack (HTTP 200)"],
                    page_errors=[],
                    presents=[],
                    first_present_ms=None,
                )

            code, out, err = self._run_cli(
                repo,
                chrome,
                ["--trust-build", "--warm-boot-check", "--name", run_name, "--shader-pack", str(pack)],
                session_runner=fake_session,
            )
            self.assertEqual(code, 4, f"expected exit 4, got {code}\nout={out}\nerr={err}")
            self.assertEqual(len(session_calls), 1, "warm pass must be skipped when cold pass trips pack guard")
            run_dir = repo / "work" / "browser-boot" / "runs" / run_name
            self.assertTrue((run_dir / "boot-report.json").is_file())
            self.assertFalse((run_dir / "warm-boot-report.json").exists())
            report = json.loads((run_dir / "boot-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], spg.STATUS_PACK_MISMATCH)


if __name__ == "__main__":
    unittest.main()
