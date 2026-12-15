"""Golden 5-checkpoint verification (tools/golden_checkpoints.py via visual_frame_audit --golden).

Every image here is generated in-test (ZERO real game data): flat shapes standing in for the splash,
legal text, intro video, main menu and a 3D world, plus black frames and RGB static.
"""

import io
import math
import random
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import golden_checkpoints as gc  # noqa: E402
import visual_frame_audit as vfa  # noqa: E402

W, H = 160, 90


def _png(pixel) -> bytes:
    rows = bytearray()
    for y in range(H):
        rows.append(0)
        for x in range(W):
            rows.extend(bytes(max(0, min(255, int(c))) for c in pixel(x, y)))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


def splash(shift=0, gain=0):
    def px(x, y):
        inside = 60 + shift <= x < 100 + shift and 30 <= y < 60
        v = 230 + gain if inside else 8
        return (v, v, v)

    return px


def legal(gain=0):
    def px(x, y):
        line = 10 <= x < 150 and (y // 6) % 2 == 0 and 12 <= y < 78
        v = 200 + gain if line else 4
        return (v, v, v)

    return px


def intro(phase=0.0):
    def px(x, y):
        return (128 + 100 * math.sin(x / 18 + phase), 90 + 60 * math.cos(y / 12), 60 + x // 3)

    return px


def menu(gain=0):
    def px(x, y):
        button = 12 <= x < 60 and (y - 10) % 18 < 10 and 10 <= y < 82
        return (240 + gain, 240 + gain, 240 + gain) if button else (20, 40, 120 + gain)

    return px


def world(phase=0.0):
    def px(x, y):
        if y < 40:
            return (90 + y, 140 + y, 220)  # sky gradient
        g = 70 + 30 * math.sin(x / 9 + phase) * math.cos(y / 7)
        return (g + 20, g + 40, g * 0.6)  # textured ground

    return px


def black():
    return lambda x, y: (0, 0, 0)


def static(seed):
    rnd = random.Random(seed)
    cells = {}

    def px(x, y):
        key = (x // 5, y // 5)  # 5x5 blocks so the 32x18 thumbnail keeps the noise
        if key not in cells:
            cells[key] = (rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
        return cells[key]

    return px


def write_frames(root: Path, scenes) -> Path:
    frames = root / "frames"
    frames.mkdir(parents=True)
    for i, scene in enumerate(scenes):
        (frames / f"frame_{i:04d}.png").write_bytes(_png(scene))
    return frames


def write_goldens(root: Path, with_world=False) -> Path:
    gdir = root / "golden"
    gdir.mkdir()
    # Goldens come from "another run": slightly shifted / brighter than the frames under test.
    (gdir / "1_splash.png").write_bytes(_png(splash(shift=2, gain=6)))
    (gdir / "legal.png").write_bytes(_png(legal(gain=8)))
    (gdir / "3_intro").mkdir()
    (gdir / "3_intro" / "a.png").write_bytes(_png(intro(0.2)))
    (gdir / "4_menu.png").write_bytes(_png(menu(gain=5)))
    (gdir / "notes.txt").write_text("ignored")
    if with_world:
        (gdir / "5_world.png").write_bytes(_png(world(0.3)))
    return gdir


def audit(frames: Path, gdir: Path) -> dict:
    return vfa.audit_directory(frames, interval_sec=1.0, golden_dir=gdir, _auto_import_pil=False, _use_numpy=False)


FULL_RUN = [splash(), splash(), legal(), intro(0.0), intro(0.4), menu(), menu(), world(0.0), world(0.5), world(1.0)]


class GoldenCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_boot_reaches_all_five_in_order_with_world_from_pixels(self) -> None:
        cp = audit(write_frames(self.root, FULL_RUN), write_goldens(self.root))["checkpoints"]
        self.assertEqual(cp["golden_count"], 4)
        self.assertEqual(cp["frame_labels"], [1, 1, 2, 3, 3, 4, 4, 5, 5, None])
        self.assertEqual(cp["highest_contiguous"], 5)
        self.assertTrue(cp["in_order"])
        self.assertTrue(cp["world_reached"])
        world_item = cp["items"][4]
        self.assertEqual((world_item["source"], world_item["first_frame"], world_item["first_timestamp_s"]), ("pixels", 7, 7.0))
        self.assertEqual(cp["items"][0]["source"], "golden")

    def test_black_and_static_after_menu_are_not_the_world(self) -> None:
        scenes = [splash(), legal(), intro(), menu(), black(), black(), static(1), static(2), static(3)]
        cp = audit(write_frames(self.root, scenes), write_goldens(self.root))["checkpoints"]
        self.assertEqual(cp["highest_contiguous"], 4)
        self.assertFalse(cp["world_reached"])
        self.assertEqual(cp["frame_labels"][4:], [None] * 5)

    def test_world_pixels_need_the_menu_first_and_a_second_frame(self) -> None:
        cp = audit(write_frames(self.root, [splash(), world(0.0), world(0.5), menu(), world(1.0), black()]), write_goldens(self.root))["checkpoints"]
        self.assertFalse(cp["world_reached"])  # before the menu: no; after: a single frame is not confirmed
        self.assertEqual(cp["highest_reached"], 4)
        self.assertEqual(cp["highest_contiguous"], 1)

    def test_world_golden_matches_without_menu(self) -> None:
        cp = audit(write_frames(self.root, [splash(), world(0.0)]), write_goldens(self.root, with_world=True))["checkpoints"]
        self.assertTrue(cp["world_reached"])
        self.assertEqual(cp["items"][4]["source"], "golden")

    def test_out_of_order_is_flagged(self) -> None:
        cp = audit(write_frames(self.root, [menu(), splash(), legal()]), write_goldens(self.root))["checkpoints"]
        self.assertFalse(cp["in_order"])

    def test_flat_black_golden_never_matches_a_structured_frame(self) -> None:
        g = gc.Golden(1, bytes(32 * 18 * 3))
        self.assertTrue(gc.match_golden(bytes(32 * 18 * 3), g)[0])
        bright = bytes([200, 200, 200] * (32 * 9) + [0, 0, 0] * (32 * 9))
        self.assertFalse(gc.match_golden(bright, g)[0])

    def test_dark_backdrop_and_exposure_rules(self) -> None:
        n = 32 * 18
        backdrop = gc.Golden(1, bytes([32, 32, 42] * n))  # flat dark logo backdrop
        self.assertFalse(gc.match_golden(bytes(n * 3), backdrop)[0])  # black frame: no
        stars = bytearray([32, 32, 42] * n)
        for i in range(n // 2 - 3, n // 2 + 3):
            stars[i * 3 : i * 3 + 3] = bytes([230, 120, 220])  # a few bright pixels: not flat any more
        self.assertFalse(gc.match_golden(bytes(stars), backdrop)[0])  # plain backdrop golden lacks the logo
        logo = gc.Golden(1, bytes(stars))
        self.assertTrue(gc.match_golden(bytes(stars), logo)[0])
        self.assertFalse(gc.match_golden(bytes([32, 32, 42] * n), logo)[0])  # empty backdrop, logo missing
        # The same layout at ~60% exposure still matches (corr ~1, large MAD); a different layout does not.
        layout = bytes(((x * 7 + y * 13) % 200) + 20 for y in range(18) for x in range(32) for _ in range(3))
        dim = bytes(int(v * 0.6) for v in layout)
        ok, d, corr = gc.match_golden(dim, gc.Golden(4, layout))
        self.assertTrue(ok and d > 30 and corr > 0.99)
        other = bytes(((x * 31 + y * 5) % 200) + 20 for y in range(18) for x in range(32) for _ in range(3))
        self.assertFalse(gc.match_golden(other, gc.Golden(4, layout))[0])

    def test_checkpoint_names(self) -> None:
        self.assertEqual(gc.checkpoint_for_name("1_splash.png"), 1)
        self.assertEqual(gc.checkpoint_for_name("menu-02.png"), 4)
        self.assertEqual(gc.checkpoint_for_name("5_world"), 5)
        self.assertIsNone(gc.checkpoint_for_name("2_menu.png"))  # number and key disagree
        self.assertIsNone(gc.checkpoint_for_name("notes.txt"))

    def test_promote_copies_into_checkpoint_folder(self) -> None:
        frame = self.root / "f.png"
        frame.write_bytes(_png(menu()))
        gdir = self.root / "g"
        self.assertEqual(gc.promote(frame, "menu", gdir).relative_to(gdir).as_posix(), "4_menu/001.png")
        self.assertEqual(gc.promote(frame, "4", gdir).name, "002.png")
        with self.assertRaises(ValueError):
            gc.promote(frame, "lobby", gdir)

    def test_cli_expect_checkpoint_exit_codes(self) -> None:
        frames = write_frames(self.root, [splash(), legal(), intro(), menu(), black()])
        gdir = write_goldens(self.root)
        base = [str(frames), "--golden", str(gdir), "--interval-sec", "1"]
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(vfa.main(base + ["--expect-checkpoint", "4"]), 0)
            self.assertEqual(vfa.main(base + ["--expect-checkpoint", "5"]), 1)
            self.assertEqual(vfa.main(base + ["--expect-checkpoint", "5", "--markdown"]), 1)
            self.assertEqual(vfa.main([str(frames), "--expect-checkpoint", "3"]), 2)
        text = out.getvalue()
        self.assertIn("Golden checkpoints (4 local golden refs)", text)
        self.assertIn("First Visible 3D World Frame", text)
        self.assertIn("### Golden Checkpoints", text)
        self.assertNotIn(self.tmp.name, text)


if __name__ == "__main__":
    unittest.main()
