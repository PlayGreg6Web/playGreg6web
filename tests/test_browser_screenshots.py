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


def _make_png_custom(
    width: int,
    height: int,
    *,
    color_type: int,
    row_bytes_fn,
    filter_type_fn=lambda _y: 0,
    interlace: int = 0,
) -> bytes:
    """Pure-stdlib PNG encoder supporting RGB/RGBA/Grayscale/Gray+Alpha and filters 0..4."""
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    raw = bytearray()
    prev = bytearray(width * bpp)
    for y in range(height):
        cur = bytearray(row_bytes_fn(y))
        ftype = filter_type_fn(y)
        raw.append(ftype)
        if ftype == 0:
            raw.extend(cur)
        elif ftype == 1:  # Sub
            for i, v in enumerate(cur):
                left = cur[i - bpp] if i >= bpp else 0
                raw.append((v - left) & 0xFF)
        elif ftype == 2:  # Up
            for i, v in enumerate(cur):
                raw.append((v - prev[i]) & 0xFF)
        elif ftype == 3:  # Average
            for i, v in enumerate(cur):
                left = cur[i - bpp] if i >= bpp else 0
                raw.append((v - ((left + prev[i]) >> 1)) & 0xFF)
        elif ftype == 4:  # Paeth
            for i, v in enumerate(cur):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                raw.append((v - bs._paeth_predictor(left, up, up_left)) & 0xFF)
        prev = cur

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, interlace)
    return (
        bs.PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )


def _make_rgb_png(width: int, height: int, pixel_fn) -> bytes:
    """Minimal pure-Python valid RGB PNG encoder for deterministic offline tests."""
    return _make_png_custom(
        width,
        height,
        color_type=2,
        row_bytes_fn=lambda y: bytes(
            c & 0xFF for x in range(width) for c in pixel_fn(x, y)
        ),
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

    def test_no_pillow_stdlib_decoder_full_parity_and_filters(self) -> None:
        black_png = _make_rgb_png(32, 20, lambda _x, _y: (0, 0, 0))
        gray_png = _make_png_custom(
            32,
            20,
            color_type=0,  # Grayscale
            row_bytes_fn=lambda _y: bytes([40] * 32),
            filter_type_fn=lambda y: y % 5,  # Exercises all PNG filters 0..4
        )
        dim_png = _make_png_custom(
            32,
            20,
            color_type=4,  # Grayscale + Alpha
            row_bytes_fn=lambda y: bytes(v for x in range(32) for v in ((x // 2 + y // 3) & 0x1F, 255)),
            filter_type_fn=lambda y: (y + 1) % 5,
        )
        rgba_scene_png = _make_png_custom(
            48,
            24,
            color_type=6,  # RGBA (typical Chrome CDP screenshot format)
            row_bytes_fn=lambda y: bytes(
                c
                for x in range(48)
                for c in (
                    (x * 5) & 0xFF,
                    (y * 10) & 0xFF,
                    ((x ^ y) * 7) & 0xFF,
                    255,
                )
            ),
            filter_type_fn=lambda y: (y + 2) % 5,
        )
        hud_black_png = _make_rgb_png(
            64,
            24,
            lambda x, y: (240, (y * 9) & 0xFF, (x * 11) & 0xFF) if x < 20 else (0, 0, 0),
        )

        cases = [
            ("black", black_png, 0, "black"),
            ("flat_gray", gray_png, 0, "flat_gray"),
            ("dim", dim_png, 0, "dim"),
            ("rgba_scene", rgba_scene_png, 0, "visible_scene"),
            ("cropped_hud_black", hud_black_png, 20, "black"),
        ]
        compare_keys = (
            "classified",
            "width",
            "height",
            "crop_left_px",
            "mean_luma",
            "max_luma",
            "p95_luma",
            "luma_stddev",
            "non_black_pct",
            "unique_color_buckets",
            "visual_class",
        )
        has_pil = bs._import_pil_image() is not None
        for label, png, crop_px, expected_class in cases:
            with self.subTest(case=label):
                with mock.patch.object(bs, "_import_pil_image", return_value=None):
                    stdlib_res = bs.classify_screenshot_png(png, crop_left_px=crop_px)
                self.assertFalse(stdlib_res["pillow_available"])
                self.assertTrue(stdlib_res["classified"])
                self.assertEqual(stdlib_res["visual_class"], expected_class)

                if has_pil:
                    pil_res = bs.classify_screenshot_png(png, crop_left_px=crop_px)
                    self.assertTrue(pil_res["pillow_available"])
                    for key in compare_keys:
                        self.assertEqual(
                            stdlib_res[key],
                            pil_res[key],
                            f"mismatch on {label}.{key}: stdlib={stdlib_res[key]} pil={pil_res[key]}",
                        )

    def test_no_pillow_unsupported_interlaced_png_preserves_ihdr_dimensions(self) -> None:
        interlaced = _make_png_custom(
            80,
            45,
            color_type=2,
            row_bytes_fn=lambda _y: bytes([120] * (80 * 3)),
            interlace=1,
        )
        with mock.patch.object(bs, "_import_pil_image", return_value=None):
            res = bs.classify_screenshot_png(interlaced, crop_left_px=10)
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
