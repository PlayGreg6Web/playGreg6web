import csv
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import luma_sampler as ls  # noqa: E402
import run_browser_boot as rbb  # noqa: E402
from test_run_browser_boot import RepoFixture, make_sample_probe  # noqa: E402


def sample(mean: float, var: float = 100.0, *, doc: str = "a", hud: float = 1.0, scene: float = 2.0) -> dict[str, Any]:
    return {"id": doc, "ok": True, "mean": mean, "variance": var, "hud": hud, "scene": scene}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class ScriptedCdp:
    """Mock CDP client: replays scripted Runtime.evaluate values; an Exception instance is raised instead."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls = 0

    def send(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        assert method == "Runtime.evaluate" and params["expression"] == ls.LUMA_SAMPLE_JS
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"result": {"value": item}}


class LumaSamplerTests(unittest.TestCase):
    def test_sampling_summary_and_csv(self):
        cdp = ScriptedCdp([sample(2, 5), sample(4, 7), sample(90, 400, scene=60), sample(7.9, 3), sample(120, 900, scene=80)])
        sampler = ls.LumaSampler(1.0, threshold=8.0)
        in_game = {"bootState": {"playabilityState": "IN_GAME"}}
        for t in (0.0, 0.4, 1.0, 2.0, 3.0, 4.0):  # 0.4 is not due yet
            sampler.tick(t, cdp, in_game if t >= 1.0 else {})
        self.assertEqual(cdp.calls, 5)
        self.assertEqual(len(sampler.rows), 5)
        # IN_GAME at t=1 but that scene is still black: entry waits for real pixels at t=2.
        self.assertEqual(sampler.in_game_s, 1.0)
        self.assertEqual(sampler.entry_s, 2.0)
        self.assertEqual(sampler.entry_signal, "in_game_pixels")
        summary = sampler.summary()
        self.assertEqual(summary["samples"], 5)
        # before entry: t=0,1 (both black); after: t=2,3,4 -> 90 no, 7.9 black, 120 no
        self.assertEqual(summary["black_share"]["before_entry"], 1.0)
        self.assertAlmostEqual(summary["black_share"]["after_entry"], 0.3333, places=4)
        self.assertAlmostEqual(summary["black_share"]["overall"], 0.6)
        self.assertEqual(summary["variance"]["median"], 7.0)
        self.assertEqual(summary["variance"]["p90"], 700.0)
        self.assertEqual(summary["variance"]["after_entry"]["median"], 400.0)
        self.assertEqual(summary["hud_mean_median"], 1.0)
        self.assertEqual(summary["scene_mean_median"], 2.0)
        self.assertEqual(summary["in_game_reported_s"], 1.0)

        with tempfile.TemporaryDirectory() as d:
            out = sampler.finalize(Path(d))
            rows = read_csv(Path(d) / "luma.csv")
        self.assertEqual(out["samples"], 5)
        self.assertEqual(tuple(rows[0].keys()), ls.CSV_FIELDS)
        self.assertEqual([r["phase"] for r in rows], ["before", "before", "after", "after", "after"])
        self.assertEqual([r["black"] for r in rows], ["1", "1", "0", "1", "0"])

    def test_no_world_entry_leaves_after_entry_empty(self):
        cdp = ScriptedCdp([sample(1), sample(2)])
        sampler = ls.LumaSampler(1.0)
        sampler.tick(0.0, cdp)
        sampler.tick(1.0, cdp)
        summary = sampler.summary()
        self.assertIsNone(summary["world_entry_s"])
        self.assertEqual(summary["black_share"]["overall"], 1.0)
        self.assertEqual(summary["black_share"]["before_entry"], 1.0)
        self.assertIsNone(summary["black_share"]["after_entry"])
        self.assertIsNone(summary["variance"]["after_entry"]["median"])

    def test_world_entry_needs_in_game_and_non_black_scene_pixels(self):
        self.assertFalse(ls.reports_in_game(None))
        self.assertTrue(ls.reports_in_game({"bootState": {"playabilityState": "IN_GAME"}}))
        self.assertFalse(ls.reports_in_game({"bootState": {"playabilityState": "MAIN_MENU"}}))
        self.assertFalse(hasattr(ls, "WORLD_ENTRY_LIVE_TEXTURES"))
        # Texture counts are no world-entry signal at all, however large.
        cdp = ScriptedCdp([sample(90, scene=90), sample(1, scene=1), sample(70, scene=50), sample(80, scene=60)])
        sampler = ls.LumaSampler(1.0)
        sampler.tick(0.0, cdp, {"gpuMemory": {"liveTextures": 50000}})
        self.assertIsNone(sampler.entry_s)
        # IN_GAME with a black scene is not entry either; the first non-black scene after it is.
        sampler.tick(1.0, cdp, {"bootState": {"playabilityState": "IN_GAME"}})
        self.assertIsNone(sampler.entry_s)
        sampler.tick(2.0, cdp, {})
        sampler.tick(3.0, cdp, {"bootState": {"playabilityState": "IN_GAME"}})
        self.assertEqual((sampler.in_game_s, sampler.entry_s, sampler.entry_signal), (1.0, 2.0, "in_game_pixels"))

    def test_reload_is_counted_and_failed_sample_retries_soon(self):
        cdp = ScriptedCdp([sample(50, doc="a"), rbb.CdpError("Execution context was destroyed"), sample(60, doc="b")])
        sampler = ls.LumaSampler(10.0)
        self.assertTrue(sampler.tick(0.0, cdp))
        self.assertFalse(sampler.tick(10.0, cdp))  # navigation in flight: error, no row
        self.assertFalse(sampler.tick(10.3, cdp))  # retry window (RETRY_S) has not elapsed
        self.assertTrue(sampler.tick(10.5, cdp))  # sampling the reloaded document, not 10 s later
        summary = sampler.summary()
        self.assertEqual((summary["reloads"], summary["errors"], summary["samples"]), (1, 1, 2))

    def test_bad_samples_are_errors_not_values(self):
        cdp = ScriptedCdp([rbb.CdpError("gone"), {"id": "a", "ok": False, "err": "no-canvas"}, "garbage", sample(30)])
        sampler = ls.LumaSampler(1.0)
        self.assertFalse(sampler.tick(0.0, cdp))  # CDP error: no row at all
        self.assertFalse(sampler.tick(1.0, cdp))  # page has no canvas yet: row with ok=0
        self.assertFalse(sampler.tick(2.0, cdp))  # non-dict value
        self.assertTrue(sampler.tick(3.0, cdp))
        summary = sampler.summary()
        self.assertEqual((summary["samples"], summary["errors"]), (1, 3))
        self.assertEqual(len(sampler.rows), 2)
        self.assertIsNone(sampler.rows[0]["mean_luma"])
        with tempfile.TemporaryDirectory() as d:
            sampler.write_csv(Path(d) / "luma.csv")
            rows = read_csv(Path(d) / "luma.csv")
        self.assertEqual((rows[0]["ok"], rows[0]["mean_luma"], rows[0]["black"]), ("0", "", ""))

    def test_invalid_interval_rejected(self):
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ls.LumaSampler(bad)

    def test_js_is_a_small_stateless_downscale_without_image_export(self):
        self.assertNotIn("%", ls.LUMA_SAMPLE_JS)
        self.assertNotIn("toDataURL", ls.LUMA_SAMPLE_JS)
        self.assertNotIn("toBlob", ls.LUMA_SAMPLE_JS)
        self.assertIn(f"getImageData(0, 0, {ls.GRID_W}, {ls.GRID_H})", ls.LUMA_SAMPLE_JS)


class RunBrowserBootIntegrationTests(unittest.TestCase):
    def test_arg_parser_and_validation(self):
        args = rbb.build_arg_parser().parse_args(["--luma-sample-s", "2.5", "--luma-black-threshold", "12"])
        sampler = ls.from_args(args, rbb.RunnerError)
        self.assertEqual((sampler.interval_s, sampler.threshold), (2.5, 12.0))
        self.assertIsNone(ls.from_args(rbb.build_arg_parser().parse_args([]), rbb.RunnerError))
        with self.assertRaises(rbb.RunnerError):
            ls.from_args(rbb.build_arg_parser().parse_args(["--luma-sample-s", "0"]), rbb.RunnerError)

    def test_session_samples_luma_and_summary_is_finalized(self):
        class FakeProc:
            returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.returncode = -9

        class FakeCdp:
            def __init__(self, ws_url: str) -> None:
                self.luma_calls = 0

            def connect(self):
                return None

            def close(self):
                return None

            def send(self, method, params=None, timeout=None):
                if method != "Runtime.evaluate":
                    return {}
                if (params or {}).get("expression") == ls.LUMA_SAMPLE_JS:
                    self.luma_calls += 1
                    if self.luma_calls == 2:
                        raise rbb.CdpError("Execution context was destroyed")
                    return {"result": {"value": sample(40.0, 50.0, doc="a" if self.luma_calls < 4 else "b", scene=40.0)}}
                probe = make_sample_probe(presents=3)
                probe["gpuMemory"] = {"liveTextures": 2600}  # no longer a world-entry signal
                return {"result": {"value": probe}}

            def drain_events(self, timeout=0.0):
                return []

        luma = ls.LumaSampler(0.2)
        with tempfile.TemporaryDirectory() as d:
            fx = RepoFixture(Path(d))
            run_dir = fx.build / "runs" / "luma1"
            run_dir.mkdir(parents=True)
            rbb.run_browser_session(
                repo=fx.repo,
                run_dir=run_dir,
                chrome_path=fx.chrome,
                port=0,
                boot_dir=fx.boot_dir,
                game_dir=None,
                shaders_dir=None,
                duration_s=1.2,
                headless=True,
                smoke=True,
                send_input=False,
                capture_frames=False,
                frame_interval_s=0.5,
                encode_mp4=False,
                luma=luma,
                popen_fn=lambda cmd, **kw: FakeProc(),
                cdp_factory=FakeCdp,
                wait_server_fn=lambda *a, **k: {"status_code": 200},
                wait_cdp_fn=lambda *a, **k: "ws://127.0.0.1:9222/devtools/page/1",
                which_fn=lambda name: None,
            )
            summary = luma.finalize(run_dir)
            rows = read_csv(run_dir / "luma.csv")

        self.assertGreaterEqual(summary["samples"], 3)
        self.assertEqual(len(rows), summary["samples"])
        self.assertEqual((summary["errors"], summary["reloads"]), (1, 1))
        self.assertIsNone(summary["world_entry_signal"])
        self.assertIsNone(summary["world_entry_s"])
        self.assertEqual(summary["black_share"]["overall"], 0.0)
        self.assertEqual(summary["variance"]["median"], 50.0)


if __name__ == "__main__":
    unittest.main()
