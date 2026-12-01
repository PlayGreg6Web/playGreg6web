#!/usr/bin/env python3
"""Offline unit tests for `tools/browser_screenshots.py`."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import browser_screenshots as bs  # noqa: E402


def _make_rgb_png(width: int, height: int, pixel_fn) -> bytes:
    """Minimal pure-Python valid RGB PNG encoder for deterministic offline tests."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            raw.extend((r & 0xFF, g & 0xFF, b & 0xFF))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        bs.PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )


class TestScreenshotSpecParsing(unittest.TestCase):
    def test_parses_time_frame_present_and_named_events(self) -> None:
        triggers = bs.parse_screenshot_specs(
            "15s, 45s, 90s, 12.5s, 500ms, f1, f100, p500, 750, "
            "FIRST_VISIBLE_FRAME, start_screen, INTRO_VIDEO, MAIN_MENU, in_game, END"
        )
        self.assertEqual(
            [(t.kind, t.tag) for t in triggers],
            [
                ("time", "15s"),
                ("time", "45s"),
                ("time", "90s"),
                ("time", "12.5s"),
                ("time", "500ms"),
                ("frame", "f1"),
                ("frame", "f100"),
                ("present", "p500"),
                ("present", "p750"),
                ("event", "FIRST_VISIBLE_FRAME"),
                ("event", "START_SCREEN"),
                ("event", "INTRO_VIDEO"),
                ("event", "MAIN_MENU"),
                ("event", "IN_GAME"),
                ("event", "end"),
            ],
        )
        self.assertEqual(triggers[0].time_s, 15.0)
        self.assertEqual(triggers[3].time_s, 12.5)
        self.assertEqual(triggers[4].time_s, 0.5)
        self.assertEqual(triggers[5].count, 1)
        self.assertEqual(triggers[7].count, 500)
        self.assertEqual(triggers[8].count, 750)
        self.assertEqual(triggers[10].event, "START_SCREEN")
        self.assertEqual(triggers[-1].event, "end")

    def test_deduplicates_and_accepts_list_or_none(self) -> None:
        self.assertEqual(bs.parse_screenshot_specs(None), [])
        self.assertEqual(bs.parse_screenshot_specs(""), [])
        triggers = bs.parse_screenshot_specs(["15s,f1", "15.0s;F1", "START_SCREEN,start_screen"])
        self.assertEqual([t.tag for t in triggers], ["15s", "f1", "START_SCREEN"])

    def test_rejects_invalid_specs(self) -> None:
        for bad in ("-5s", "abc", "f-1", "p1.5", "UNKNOWN_MILESTONE", "15m"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bs.parse_screenshot_specs(bad)


class TestScreenshotClassifier(unittest.TestCase):
    def test_classifies_black_flat_gray_dim_and_visible_scene(self) -> None:
        black_png = _make_rgb_png(64, 36, lambda _x, _y: (0, 0, 0))
        flat_gray_png = _make_rgb_png(64, 36, lambda _x, _y: (32, 32, 32))
        dim_png = _make_rgb_png(
            64,
            36,
            lambda x, y: (
                int((x / 63.0) * 24),
                int((y / 35.0) * 20),
                int(((x + y) / 98.0) * 22),
            ),
        )
        scene_png = _make_rgb_png(
            64,
            36,
            lambda x, y: (
                int((x / 63.0) * 240),
                int((y / 35.0) * 220),
                int((((x ^ y) & 0x3F) / 63.0) * 255),
            ),
        )

        res_black = bs.classify_screenshot_png(black_png)
        self.assertTrue(res_black["classified"])
        self.assertEqual(res_black["width"], 64)
        self.assertEqual(res_black["height"], 36)
        self.assertEqual(res_black["visual_class"], "black")
        self.assertEqual(res_black["mean_luma"], 0.0)
        self.assertEqual(res_black["max_luma"], 0)
        self.assertEqual(res_black["non_black_pct"], 0.0)
        self.assertEqual(res_black["unique_color_buckets"], 1)

        res_gray = bs.classify_screenshot_png(flat_gray_png)
        self.assertEqual(res_gray["visual_class"], "flat_gray")
        self.assertEqual(res_gray["luma_stddev"], 0.0)
        self.assertEqual(res_gray["non_black_pct"], 100.0)
        self.assertEqual(res_gray["unique_color_buckets"], 1)

        res_dim = bs.classify_screenshot_png(dim_png)
        self.assertEqual(res_dim["visual_class"], "dim")
        self.assertLess(res_dim["mean_luma"], 12.0)

        res_scene = bs.classify_screenshot_png(scene_png)
        self.assertEqual(res_scene["visual_class"], "visible_scene")
        self.assertGreater(res_scene["mean_luma"], 50.0)
        self.assertGreater(res_scene["p95_luma"], 150.0)
        self.assertGreater(res_scene["unique_color_buckets"], 30)

    def test_crop_left_px_excludes_left_hud_sidebar(self) -> None:
        # Left 20px is a bright colorful HUD; right 44px canvas is pure black.
        png = _make_rgb_png(
            64,
            36,
            lambda x, y: (240, (y * 7) & 0xFF, (x * 11) & 0xFF) if x < 20 else (0, 0, 0),
        )
        uncropped = bs.classify_screenshot_png(png, crop_left_px=0)
        self.assertEqual(uncropped["visual_class"], "visible_scene")

        cropped = bs.classify_screenshot_png(png, crop_left_px=20)
        self.assertEqual(cropped["width"], 44)
        self.assertEqual(cropped["height"], 36)
        self.assertEqual(cropped["crop_left_px"], 20)
        self.assertEqual(cropped["visual_class"], "black")

    def test_accepts_file_path_and_handles_missing_or_corrupt_gracefully(self) -> None:
        scene_png = _make_rgb_png(32, 32, lambda x, y: (x * 8, y * 8, 128))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "frame.png"
            p.write_bytes(scene_png)
            res = bs.classify_screenshot_png(p)
            self.assertTrue(res["classified"])
            self.assertEqual(res["visual_class"], "visible_scene")

            missing = bs.classify_screenshot_png(Path(tmp) / "does_not_exist.png")
            self.assertFalse(missing["classified"])
            self.assertEqual(missing["visual_class"], "unknown")

        corrupt = bs.classify_screenshot_png(b"not a png at all")
        self.assertFalse(corrupt["classified"])
        self.assertEqual(corrupt["visual_class"], "unknown")

    def test_pillow_absent_fallback_preserves_ihdr_dimensions(self) -> None:
        png = _make_rgb_png(80, 45, lambda _x, _y: (120, 120, 120))
        with mock.patch.object(bs, "_import_pil_image", return_value=None):
            res = bs.classify_screenshot_png(png, crop_left_px=10)
        self.assertFalse(res["pillow_available"])
        self.assertFalse(res["classified"])
        self.assertEqual(res["width"], 70)
        self.assertEqual(res["height"], 45)
        self.assertEqual(res["visual_class"], "unknown")
        self.assertIsNone(res["mean_luma"])


class TestScreenshotScheduleAndSummary(unittest.TestCase):
    def test_schedule_stateful_triggers_no_duplicates_and_save_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_001"
            sched = bs.ScreenshotSchedule(
                "15s,45s,f1,p500,FIRST_VISIBLE_FRAME,START_SCREEN,end",
                run_dir=run_dir,
            )

            # Before anything is reached
            self.assertEqual(sched.due(5.0, 0, []), [])

            # Frame 1 + FIRST_VISIBLE_FRAME reached (also passed as tracerSummary-style dicts)
            due1 = sched.due(10.0, 1, [{"name": "FIRST_VISIBLE_FRAME", "ms": 9800}])
            self.assertEqual(due1, ["f1", "FIRST_VISIBLE_FRAME"])
            # Polling again with same state returns nothing (no duplicates)
            self.assertEqual(sched.due(10.5, 1, ["FIRST_VISIBLE_FRAME"]), [])

            # Time 15s + present 500 + START_SCREEN
            due2 = sched.due(16.0, 120, {"START_SCREEN": True}, present_count=500)
            self.assertEqual(due2, ["15s", "p500", "START_SCREEN"])

            # End trigger
            due3 = sched.due(46.0, 600, [], is_end=True)
            self.assertEqual(due3, ["45s", "end"])
            self.assertEqual(sched.pending_triggers(), [])

            # Save PNGs and verify paths, classification, summary, and digest
            black_png = _make_rgb_png(32, 18, lambda _x, _y: (0, 0, 0))
            gray_png = _make_rgb_png(32, 18, lambda _x, _y: (36, 36, 36))
            scene_png = _make_rgb_png(32, 18, lambda x, y: (x * 8, y * 14, 200))

            r1 = sched.save_screenshot("f1", black_png, elapsed_s=10.0, frame_count=1)
            r2 = sched.save_screenshot("15s", gray_png, elapsed_s=15.0, frame_count=120)
            r3 = sched.save_screenshot(
                "START_SCREEN",
                scene_png,
                elapsed_s=20.0,
                frame_count=500,
                milestone="START_SCREEN",
            )

            self.assertTrue((run_dir / "screenshots" / "shot_f1.png").is_file())
            self.assertTrue((run_dir / "screenshots" / "shot_15s.png").is_file())
            self.assertTrue((run_dir / "screenshots" / "shot_START_SCREEN.png").is_file())
            self.assertEqual(r1["path"], "screenshots/shot_f1.png")
            self.assertEqual(r1["visual_class"], "black")
            self.assertEqual(r2["visual_class"], "flat_gray")
            self.assertEqual(r3["visual_class"], "visible_scene")

            summary = sched.summary()
            self.assertEqual(summary["count"], 3)
            self.assertEqual(summary["by_class"], {"black": 1, "flat_gray": 1, "visible_scene": 1})
            self.assertTrue(summary["has_visible_scene"])
            self.assertFalse(summary["all_black"])
            self.assertEqual(summary["first_visible_tag"], "START_SCREEN")

            digest_lines = sched.format_digest()
            digest_text = "\n".join(digest_lines)
            self.assertIn("screenshots: count=3", digest_text)
            self.assertIn("first_visible=START_SCREEN", digest_text)
            self.assertIn("shot[f1]: black", digest_text)
            self.assertIn("shot[15s]: flat_gray", digest_text)
            self.assertIn("shot[START_SCREEN]: visible_scene", digest_text)
            self.assertNotIn(str(run_dir), digest_text)

    def test_all_black_and_empty_summaries(self) -> None:
        empty = bs.summarize_screenshots([])
        self.assertEqual(empty["count"], 0)
        self.assertEqual(bs.format_screenshot_digest(empty), [])
        self.assertEqual(bs.format_screenshot_digest(None), [])

        all_black = bs.summarize_screenshots(
            [
                {
                    "tag": "15s",
                    "path": "screenshots/shot_15s.png",
                    "visual_class": "black",
                    "width": 1280,
                    "height": 720,
                    "mean_luma": 0.0,
                    "max_luma": 0,
                    "p95_luma": 0.0,
                    "luma_stddev": 0.0,
                    "non_black_pct": 0.0,
                    "unique_color_buckets": 1,
                }
            ]
        )
        self.assertTrue(all_black["all_black"])
        self.assertFalse(all_black["has_visible_scene"])
        text = "\n".join(bs.format_screenshot_digest(all_black))
        self.assertIn("all_black=true", text)


if __name__ == "__main__":
    unittest.main()
