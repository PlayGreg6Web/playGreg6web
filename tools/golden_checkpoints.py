#!/usr/bin/env python3
"""Golden 5-checkpoint visual verification for `tools/visual_frame_audit.py --golden DIR`.

Classifies every captured boot frame (native `--screenshot-at` PNGs or browser `frames/`) against
the ROADMAP visual checkpoints:

  1 splash    2 legal    3 intro    4 menu    5 world (first visible 3D world frame)

Checkpoints 1-4 match LOCAL golden reference images (never committed: they are game output). A golden
dir holds `<key>*.png|jpg` files or `<key>/` subdirectories, keys as above (`1_splash`, `splash`, ...
all work); `promote` copies a frame in. Matching runs on the audit's 32x18 RGB thumbnails: a frame
matches a golden when the mean absolute difference is small AND the luma layout correlates, and it
is labelled with the closest matching checkpoint.

Checkpoint 5 has no fake shortcut (no texture counts, draw counts or milestones): a frame counts as
the 3D world only from its own pixels. Either it matches a `5_world` golden, or it comes after the
menu (checkpoint 4) and is mostly non-black, structured (luma spread), not static noise (neighbour
differences small next to the spread), matches no UI golden, and the next frame agrees.

Only numbers leave this module: checkpoint ids, frame indices, timestamps and distances.

Usage:
  python tools/visual_frame_audit.py <run> --golden local-data/golden [--expect-checkpoint 5]
  python tools/golden_checkpoints.py promote <frame.png> <checkpoint> [--golden local-data/golden]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Mapping, Sequence

CHECKPOINTS: tuple[tuple[int, str, str], ...] = (
    (1, "splash", "Splash / Boot"),
    (2, "legal", "Legal / License Text"),
    (3, "intro", "Loading & Intro Video"),
    (4, "menu", "Interactive Main Menu"),
    (5, "world", "First Visible 3D World Frame"),
)
CHECKPOINT_KEYS = {key: cid for cid, key, _ in CHECKPOINTS}
WORLD_ID = 5
DEFAULT_GOLDEN_DIR = Path("local-data") / "golden"

# Golden match thresholds on 32x18 thumbnails: MAD on 0..255 RGB, Pearson correlation of luma.
# The intro is video, so a golden only stands for its neighbourhood: looser MAD, looser layout.
MATCH_THRESHOLDS: dict[int, tuple[float, float]] = {
    1: (14.0, 0.80),
    2: (14.0, 0.80),
    3: (28.0, 0.55),
    4: (18.0, 0.75),
    5: (30.0, 0.50),
}
# Frames this flat cannot be told apart by layout (black / single colour): match on a tight MAD alone.
FLAT_LUMA_STD = 3.0
FLAT_MATCH_MAD = 6.0
FLAT_EMPTY_STD = 0.5  # below this both sides are one plain colour
# The same screen at another exposure (e.g. another shader pack / tone map): near-identical layout
# matches with a much looser MAD; colour/gamma regressions are the audit's other metrics' job.
SAME_LAYOUT_CORR = 0.95
SAME_LAYOUT_MAD = 64.0

# Pixel-only world rule (checkpoint 5 without a golden).
WORLD_MIN_MEAN_LUMA = 12.0
WORLD_MAX_NEAR_BLACK_FRACTION = 0.60
WORLD_MIN_LUMA_STD = 10.0
WORLD_MAX_NOISE_RATIO = 0.85  # mean |neighbour diff| / luma std; static noise sits near 1.1+
WORLD_CONFIRM_FRAMES = 2

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
_KEY_RE = re.compile(r"^(?:([1-5])[_-]?)?(splash|legal|intro|menu|world)", re.IGNORECASE)


@dataclass(frozen=True)
class Golden:
    checkpoint: int
    thumb: bytes


def checkpoint_for_name(name: str) -> int | None:
    """`1_splash.png`, `menu-02.png`, `world/` -> checkpoint id; a bare digit prefix must agree."""
    m = _KEY_RE.match(name)
    if not m:
        return None
    cid = CHECKPOINT_KEYS[m.group(2).lower()]
    if m.group(1) is not None and int(m.group(1)) != cid:
        return None
    return cid


def discover_golden_files(golden_dir: Path) -> list[tuple[int, Path]]:
    out: list[tuple[int, Path]] = []
    if not golden_dir.is_dir():
        return out
    for entry in sorted(golden_dir.iterdir()):
        cid = checkpoint_for_name(entry.name)
        if cid is None:
            continue
        if entry.is_dir():
            out.extend((cid, p) for p in sorted(entry.iterdir()) if p.suffix.lower() in _IMAGE_SUFFIXES)
        elif entry.suffix.lower() in _IMAGE_SUFFIXES:
            out.append((cid, entry))
    return out


def load_goldens(golden_dir: Path, thumb_of: Callable[[Path], bytes | None]) -> list[Golden]:
    """Load golden thumbnails; `thumb_of` decodes a path to the audit's RGB thumbnail (None = skip)."""
    goldens = []
    for cid, path in discover_golden_files(golden_dir):
        thumb = thumb_of(path)
        if thumb:
            goldens.append(Golden(cid, thumb))
    return goldens


def _luma(thumb: bytes) -> list[float]:
    return [0.2126 * thumb[i] + 0.7152 * thumb[i + 1] + 0.0722 * thumb[i + 2] for i in range(0, len(thumb) - 2, 3)]


def _std(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(max(0.0, sum((v - mean) ** 2 for v in vals) / len(vals)))


def mad(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    return sum(abs(a[i] - b[i]) for i in range(n)) / n if n else 255.0


def luma_correlation(a: bytes, b: bytes) -> float | None:
    """Pearson correlation of the two luma layouts; None when either is flat."""
    la, lb = _luma(a), _luma(b)
    n = min(len(la), len(lb))
    if n == 0:
        return None
    la, lb = la[:n], lb[:n]
    sa, sb = _std(la), _std(lb)
    if sa < FLAT_LUMA_STD or sb < FLAT_LUMA_STD:
        return None
    ma, mb = sum(la) / n, sum(lb) / n
    return sum((x - ma) * (y - mb) for x, y in zip(la, lb)) / (n * sa * sb)


def match_golden(thumb: bytes, golden: Golden) -> tuple[bool, float, float | None]:
    d = mad(thumb, golden.thumb)
    corr = luma_correlation(thumb, golden.thumb)
    mad_max, corr_min = MATCH_THRESHOLDS[golden.checkpoint]
    if corr is None:
        # No layout to compare (a black / single-colour side): only a near-identical image matches, so a
        # black golden never matches a menu and a dark logo backdrop never matches a black frame; the
        # small content on it (a logo) must be there too, so an empty backdrop does not match either.
        sa, sb = _std(_luma(thumb)), _std(_luma(golden.thumb))
        same_spread = max(sa, sb) < FLAT_EMPTY_STD or min(sa, sb) >= 0.5 * max(sa, sb)
        return d <= FLAT_MATCH_MAD and same_spread, d, corr
    ok = (d <= mad_max and corr >= corr_min) or (d <= SAME_LAYOUT_MAD and corr >= SAME_LAYOUT_CORR)
    return ok, d, corr


def noise_ratio(thumb: bytes, width: int) -> float:
    """Mean absolute horizontal+vertical neighbour luma difference over the luma std."""
    lum = _luma(thumb)
    std = _std(lum)
    if std <= 0 or width <= 1:
        return 0.0
    height = len(lum) // width
    diffs: list[float] = []
    for y in range(height):
        row = y * width
        for x in range(width):
            v = lum[row + x]
            if x + 1 < width:
                diffs.append(abs(v - lum[row + x + 1]))
            if y + 1 < height:
                diffs.append(abs(v - lum[row + width + x]))
    return (sum(diffs) / len(diffs)) / std if diffs else 0.0


def looks_like_world(thumb: bytes, width: int, metrics: Mapping[str, Any]) -> bool:
    mean = metrics.get("mean_luma")
    black = metrics.get("near_black_frac")
    if not isinstance(mean, (int, float)) or mean < WORLD_MIN_MEAN_LUMA:
        return False
    if isinstance(black, (int, float)) and black > WORLD_MAX_NEAR_BLACK_FRACTION:
        return False
    if _std(_luma(thumb)) < WORLD_MIN_LUMA_STD:
        return False
    return noise_ratio(thumb, width) <= WORLD_MAX_NOISE_RATIO


def classify_frames(
    thumbs: Sequence[bytes],
    records: Sequence[Mapping[str, Any]],
    goldens: Sequence[Golden],
    *,
    thumb_width: int,
) -> dict[str, Any]:
    """Label each frame with a checkpoint and summarize which checkpoints the run reached, in order."""
    labels: list[int | None] = []
    sources: list[str | None] = []
    best: dict[int, dict[str, Any]] = {}
    for i, thumb in enumerate(thumbs):
        label, label_mad = None, None
        for g in goldens:
            ok, d, corr = match_golden(thumb, g)
            cur = best.setdefault(g.checkpoint, {"mad": None, "corr": None})
            if cur["mad"] is None or d < cur["mad"]:
                cur["mad"], cur["corr"] = round(d, 2), None if corr is None else round(corr, 3)
            if ok and (label_mad is None or d < label_mad):
                label, label_mad = g.checkpoint, d
        labels.append(label)
        sources.append(None if label is None else "golden")

    seen_menu = False
    pixel_world = [False] * len(thumbs)
    for i, thumb in enumerate(thumbs):
        if labels[i] == 4:
            seen_menu = True
        elif seen_menu and labels[i] is None:
            pixel_world[i] = looks_like_world(thumb, thumb_width, records[i])
    for i in range(len(thumbs)):
        window = pixel_world[i : i + WORLD_CONFIRM_FRAMES]
        if labels[i] is None and len(window) == WORLD_CONFIRM_FRAMES and all(window):
            labels[i], sources[i] = WORLD_ID, "pixels"

    items = []
    for cid, key, title in CHECKPOINTS:
        hits = [i for i, lbl in enumerate(labels) if lbl == cid]
        first = hits[0] if hits else None
        items.append(
            {
                "id": cid,
                "key": key,
                "title": title,
                "reached": bool(hits),
                "frames": len(hits),
                "first_frame": None if first is None else records[first].get("frame_index", first),
                "first_timestamp_s": None if first is None else records[first].get("timestamp_s"),
                "goldens": sum(1 for g in goldens if g.checkpoint == cid),
                "best_mad": best.get(cid, {}).get("mad"),
                "best_corr": best.get(cid, {}).get("corr"),
                "source": None if first is None else sources[first],
            }
        )
    reached = [it for it in items if it["reached"]]
    firsts = [labels.index(it["id"]) for it in reached]
    highest = 0
    for it in items:
        if not it["reached"]:
            break
        highest = it["id"]
    return {
        "golden_count": len(goldens),
        "items": items,
        "highest_contiguous": highest,
        "highest_reached": max((it["id"] for it in reached), default=0),
        "in_order": firsts == sorted(firsts),
        "world_reached": items[WORLD_ID - 1]["reached"],
        "frame_labels": labels,
    }


def format_checkpoints_text(cp: Mapping[str, Any]) -> list[str]:
    lines = [f"Golden checkpoints ({cp['golden_count']} local golden refs):"]
    for it in cp["items"]:
        state = "REACHED" if it["reached"] else "missing"
        where = ""
        if it["reached"]:
            ts = it["first_timestamp_s"]
            where = f" first frame {it['first_frame']}" + (f" @ {ts}s" if ts is not None else "") + f" via {it['source']}, {it['frames']} frame(s)"
        dist = "" if it["best_mad"] is None else f" (best MAD {it['best_mad']}, corr {it['best_corr']})"
        lines.append(f"  {it['id']}. {it['title']:<30} {state}{where}{dist}")
    lines.append(
        f"  highest contiguous: {cp['highest_contiguous']}  in order: {'yes' if cp['in_order'] else 'NO'}"
        f"  world from real pixels: {'yes' if cp['world_reached'] else 'no'}"
    )
    return lines


def format_checkpoints_markdown(cp: Mapping[str, Any]) -> list[str]:
    lines = ["", "### Golden Checkpoints", "", "| # | Checkpoint | Result | First frame | Source | Best MAD / corr |", "|---|---|---|---|---|---|"]
    for it in cp["items"]:
        res = "✅ reached" if it["reached"] else "❌ missing"
        first = "" if it["first_frame"] is None else str(it["first_frame"]) + ("" if it["first_timestamp_s"] is None else f" @ {it['first_timestamp_s']}s")
        dist = "" if it["best_mad"] is None else f"{it['best_mad']} / {it['best_corr']}"
        lines.append(f"| {it['id']} | {it['title']} | {res} | {first} | {it['source'] or ''} | {dist} |")
    return lines


def promote(frame: Path, checkpoint: str, golden_dir: Path) -> Path:
    """Copy a captured frame into the local golden dir as `<id>_<key>/<n>.<ext>`."""
    cid = checkpoint_for_name(checkpoint) if not checkpoint.isdigit() else int(checkpoint)
    if cid not in {c for c, _, _ in CHECKPOINTS}:
        raise ValueError(f"unknown checkpoint {checkpoint!r} (1-5 or splash/legal/intro/menu/world)")
    if not frame.is_file() or frame.suffix.lower() not in _IMAGE_SUFFIXES:
        raise ValueError("frame must be an existing image file")
    key = next(k for c, k, _ in CHECKPOINTS if c == cid)
    dest_dir = golden_dir / f"{cid}_{key}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = 1 + sum(1 for p in dest_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    dest = dest_dir / f"{n:03d}{frame.suffix.lower()}"
    shutil.copyfile(frame, dest)
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("promote", help="copy a frame into the local golden dir for a checkpoint")
    pr.add_argument("frame", type=Path)
    pr.add_argument("checkpoint", help="1-5 or splash/legal/intro/menu/world")
    pr.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_DIR, help="golden dir (default %(default)s, gitignored)")
    args = ap.parse_args(argv)
    try:
        dest = promote(args.frame, args.checkpoint, args.golden)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"golden {dest.parent.name}/{dest.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
