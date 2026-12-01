#!/usr/bin/env python3
"""Browser screenshot schedule, saving, and visual pixel classification helpers.

Pure Python stdlib + optional Pillow (`PIL.Image`) helper module providing
Native-parity screenshot scheduling and automated visual classification for
Chrome Wasm64 boot/gameplay runs (`#2419`, `#663`):

  - `parse_screenshot_specs(...)`: parses `--screenshot-at` specs:
      * time offsets: `15s`, `45s`, `90s`, `12.5s`, `500ms`
      * frame/present triggers: `f1`, `f100`, `p500` (and bare integer `500` -> `p500`)
      * named events: `FIRST_VISIBLE_FRAME`, `START_SCREEN`, `INTRO_VIDEO`,
        `MAIN_MENU`, `IN_GAME`, `FIRST_PRESENT`, `end`
  - `ScreenshotSchedule`: stateful deduplicated trigger evaluator and PNG saver
    writing `<run>/screenshots/shot_<tag>.png` with sanitized relative metadata.
  - `classify_screenshot_png(png_bytes_or_path, crop_left_px=0)`: analyzes
    canvas pixels via Pillow (with clean fallback metadata when Pillow is absent)
    into `{"black", "flat_gray", "dim", "visible_scene"}`.
  - `summarize_screenshots(records)` + `format_screenshot_digest(summary)`.
"""

from __future__ import annotations

import io
import math
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

NAMED_SCREENSHOT_EVENTS: frozenset[str] = frozenset(
    {
        "FIRST_VISIBLE_FRAME",
        "FIRST_PRESENT",
        "START_SCREEN",
        "INTRO_VIDEO",
        "MAIN_MENU",
        "IN_GAME",
        "end",
    }
)

_NAMED_EVENT_CANONICAL: dict[str, str] = {name.lower(): name for name in NAMED_SCREENSHOT_EVENTS}

_TIME_SEC_RE = re.compile(r"^(\d+(?:\.\d+)?)s$", re.IGNORECASE)
_TIME_MS_RE = re.compile(r"^(\d+(?:\.\d+)?)ms$", re.IGNORECASE)
_FRAME_RE = re.compile(r"^f(\d+)$", re.IGNORECASE)
_PRESENT_RE = re.compile(r"^p(\d+)$", re.IGNORECASE)
_BARE_INT_RE = re.compile(r"^(\d+)$")
_SAFE_TAG_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")

VISUAL_CLASSES: frozenset[str] = frozenset({"black", "flat_gray", "dim", "visible_scene"})

# Luma threshold (0..255) above which a pixel counts as non-black.
NON_BLACK_LUMA_THRESHOLD = 3


def _import_pil_image() -> Any | None:
    """Import `PIL.Image` lazily; returns `None` when Pillow is not installed."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        return Image
    except ImportError:
        return None


def _sanitize_tag_for_filename(tag: str) -> str:
    cleaned = _SAFE_TAG_CHARS_RE.sub("_", str(tag).strip()).strip("._")
    return cleaned or "shot"


def _format_seconds_tag(seconds: float) -> str:
    if seconds.is_integer():
        return f"{int(seconds)}s"
    text = f"{seconds:.3f}".rstrip("0").rstrip(".")
    return f"{text}s"


@dataclass(frozen=True)
class ScreenshotTrigger:
    """One parsed `--screenshot-at` trigger."""

    kind: str  # "time" | "frame" | "present" | "event"
    tag: str
    raw: str
    time_s: float | None = None
    count: int | None = None
    event: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "tag": self.tag}
        if self.time_s is not None:
            out["time_s"] = self.time_s
        if self.count is not None:
            out["count"] = self.count
        if self.event is not None:
            out["event"] = self.event
        return out


def parse_screenshot_spec_token(raw: str) -> ScreenshotTrigger:
    """Parse a single `--screenshot-at` token into a `ScreenshotTrigger`."""
    if not isinstance(raw, str):
        raise ValueError(f"invalid screenshot spec token: {raw!r}")
    token = raw.strip()
    if not token:
        raise ValueError("empty screenshot spec token")

    m_ms = _TIME_MS_RE.match(token)
    if m_ms:
        ms = float(m_ms.group(1))
        if not math.isfinite(ms) or ms < 0.0:
            raise ValueError(f"invalid millisecond screenshot offset: {token!r}")
        tag = f"{int(ms)}ms" if ms.is_integer() else f"{f'{ms:.3f}'.rstrip('0').rstrip('.')}ms"
        return ScreenshotTrigger(kind="time", tag=tag, raw=token, time_s=round(ms / 1000.0, 6))

    m_sec = _TIME_SEC_RE.match(token)
    if m_sec:
        sec = float(m_sec.group(1))
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(f"invalid second screenshot offset: {token!r}")
        return ScreenshotTrigger(kind="time", tag=_format_seconds_tag(sec), raw=token, time_s=sec)

    m_frame = _FRAME_RE.match(token)
    if m_frame:
        count = int(m_frame.group(1))
        return ScreenshotTrigger(kind="frame", tag=f"f{count}", raw=token, count=count)

    m_present = _PRESENT_RE.match(token)
    if m_present:
        count = int(m_present.group(1))
        return ScreenshotTrigger(kind="present", tag=f"p{count}", raw=token, count=count)

    m_bare = _BARE_INT_RE.match(token)
    if m_bare:
        count = int(m_bare.group(1))
        return ScreenshotTrigger(kind="present", tag=f"p{count}", raw=token, count=count)

    canonical_event = _NAMED_EVENT_CANONICAL.get(token.lower())
    if canonical_event is not None:
        return ScreenshotTrigger(kind="event", tag=canonical_event, raw=token, event=canonical_event)

    raise ValueError(
        f"unsupported --screenshot-at spec {token!r}; expected time (e.g. 15s, 500ms), "
        f"frame/present (e.g. f1, f100, p500), or named event ({', '.join(sorted(NAMED_SCREENSHOT_EVENTS))})"
    )


def parse_screenshot_specs(
    specs: str | Sequence[str] | None,
) -> list[ScreenshotTrigger]:
    """Parse one or more `--screenshot-at` strings/lists, deduplicating by canonical tag."""
    if specs is None:
        return []
    raw_items: list[str]
    if isinstance(specs, str):
        raw_items = [specs]
    else:
        raw_items = [str(item) for item in specs]

    triggers: list[ScreenshotTrigger] = []
    seen_tags: set[str] = set()
    for item in raw_items:
        for piece in re.split(r"[,;\s]+", item.strip()):
            if not piece:
                continue
            trig = parse_screenshot_spec_token(piece)
            if trig.tag not in seen_tags:
                seen_tags.add(trig.tag)
                triggers.append(trig)
    return triggers


# Alias for callers preferring native-like naming.
parse_screenshot_at = parse_screenshot_specs


def _normalize_milestones(reached_milestones: Iterable[Any] | Mapping[str, Any] | None) -> set[str]:
    """Normalize milestone names from a set/list of strings, list of dicts, or mapping."""
    out: set[str] = set()
    if reached_milestones is None:
        return out
    if isinstance(reached_milestones, Mapping):
        for key, val in reached_milestones.items():
            if val is not None and val is not False and isinstance(key, str) and key.strip():
                out.add(key.strip().lower())
        return out
    for item in reached_milestones:
        if isinstance(item, str) and item.strip():
            out.add(item.strip().lower())
        elif isinstance(item, Mapping):
            for field in ("name", "stage", "milestone", "event"):
                val = item.get(field)
                if isinstance(val, str) and val.strip():
                    out.add(val.strip().lower())
                    break
    return out


# ---------------------------------------------------------------------------
# Visual pixel classifier
# ---------------------------------------------------------------------------


def _read_png_ihdr_dimensions(data: bytes) -> tuple[int, int] | None:
    """Extract `(width, height)` from a PNG IHDR chunk using pure stdlib."""
    if len(data) < 24 or data[:8] != PNG_SIGNATURE:
        return None
    if data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        return None
    return int(width), int(height)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb_stdlib(data: bytes) -> tuple[int, int, bytes] | None:
    """Pure-stdlib 8-bit non-interlaced PNG decoder returning `(width, height, rgb_bytes)`.

    Supports PNG color types 0 (Grayscale), 2 (RGB), 3 (Indexed/PLTE), 4 (Grayscale+Alpha),
    and 6 (RGBA) across all 5 PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth).
    Returns `None` for non-PNG, truncated, corrupt, interlaced, or non-8-bit inputs.
    """
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        return None

    view = memoryview(data)
    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = -1
    palette = b""
    idat_chunks: list[bytes] = []
    ihdr_seen = False

    while pos + 12 <= len(view):
        length = struct.unpack_from(">I", view, pos)[0]
        chunk_type = bytes(view[pos + 4 : pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(view):
            return None
        chunk_data = view[data_start:data_end]
        pos = data_end + 4

        if chunk_type == b"IHDR":
            if length < 13:
                return None
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack_from(
                ">IIBBBBB", chunk_data, 0
            )
            if (
                width <= 0
                or height <= 0
                or bit_depth != 8
                or comp != 0
                or filt != 0
                or interlace != 0
                or color_type not in (0, 2, 3, 4, 6)
            ):
                return None
            ihdr_seen = True
        elif chunk_type == b"PLTE":
            palette = bytes(chunk_data)
        elif chunk_type == b"IDAT":
            idat_chunks.append(bytes(chunk_data))
        elif chunk_type == b"IEND":
            break

    if not ihdr_seen or not idat_chunks:
        return None
    if color_type == 3 and len(palette) < 3:
        return None

    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    bpp = bpp_map[color_type]
    row_bytes = width * bpp
    expected_len = height * (1 + row_bytes)

    try:
        raw = zlib.decompress(b"".join(idat_chunks))
    except zlib.error:
        return None
    if len(raw) < expected_len:
        return None

    rgb = bytearray(width * height * 3)
    prev_row = bytearray(row_bytes)
    cur_row = bytearray(row_bytes)
    raw_pos = 0
    rgb_pos = 0

    for _y in range(height):
        filter_type = raw[raw_pos]
        raw_pos += 1
        src = raw[raw_pos : raw_pos + row_bytes]
        raw_pos += row_bytes

        if filter_type == 0:  # None
            cur_row[:] = src
        elif filter_type == 1:  # Sub
            for i in range(row_bytes):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (src[i] + left) & 0xFF
        elif filter_type == 2:  # Up
            for i in range(row_bytes):
                cur_row[i] = (src[i] + prev_row[i]) & 0xFF
        elif filter_type == 3:  # Average
            for i in range(row_bytes):
                left = cur_row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                cur_row[i] = (src[i] + ((left + up) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth
            for i in range(row_bytes):
                left = cur_row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (src[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            return None

        if color_type == 2:  # RGB
            rgb[rgb_pos : rgb_pos + row_bytes] = cur_row
            rgb_pos += row_bytes
        elif color_type == 6:  # RGBA
            for i in range(0, row_bytes, 4):
                rgb[rgb_pos] = cur_row[i]
                rgb[rgb_pos + 1] = cur_row[i + 1]
                rgb[rgb_pos + 2] = cur_row[i + 2]
                rgb_pos += 3
        elif color_type == 0:  # Grayscale
            for g in cur_row:
                rgb[rgb_pos] = g
                rgb[rgb_pos + 1] = g
                rgb[rgb_pos + 2] = g
                rgb_pos += 3
        elif color_type == 4:  # Grayscale+Alpha
            for i in range(0, row_bytes, 2):
                g = cur_row[i]
                rgb[rgb_pos] = g
                rgb[rgb_pos + 1] = g
                rgb[rgb_pos + 2] = g
                rgb_pos += 3
        elif color_type == 3:  # Palette
            max_idx = len(palette) // 3
            for idx in cur_row:
                if idx >= max_idx:
                    return None
                p_off = idx * 3
                rgb[rgb_pos] = palette[p_off]
                rgb[rgb_pos + 1] = palette[p_off + 1]
                rgb[rgb_pos + 2] = palette[p_off + 2]
                rgb_pos += 3

        prev_row, cur_row = cur_row, prev_row

    return width, height, bytes(rgb)


def _classify_from_histogram_and_buckets(
    *,
    width: int,
    height: int,
    crop_left_px: int,
    hist: Sequence[int],
    unique_color_buckets: int,
    pillow_available: bool,
) -> dict[str, Any]:
    total_pixels = width * height
    mean_luma = sum(i * c for i, c in enumerate(hist)) / float(total_pixels)
    max_luma = 0
    for i in range(255, -1, -1):
        if hist[i] > 0:
            max_luma = i
            break
    p95_luma = _percentile_from_histogram(hist, total_pixels, 0.95)
    variance = sum(c * ((i - mean_luma) ** 2) for i, c in enumerate(hist)) / float(total_pixels)
    luma_stddev = math.sqrt(max(0.0, variance))
    non_black_count = sum(hist[NON_BLACK_LUMA_THRESHOLD + 1 :])
    non_black_pct = (100.0 * non_black_count) / float(total_pixels)

    visual_class = classify_luma_metrics(
        mean_luma=mean_luma,
        max_luma=float(max_luma),
        p95_luma=p95_luma,
        luma_stddev=luma_stddev,
        non_black_pct=non_black_pct,
        unique_color_buckets=unique_color_buckets,
    )

    return {
        "pillow_available": pillow_available,
        "classified": True,
        "width": int(width),
        "height": int(height),
        "crop_left_px": int(crop_left_px),
        "mean_luma": round(mean_luma, 2),
        "max_luma": int(max_luma),
        "p95_luma": round(p95_luma, 2),
        "luma_stddev": round(luma_stddev, 2),
        "non_black_pct": round(non_black_pct, 2),
        "unique_color_buckets": int(unique_color_buckets),
        "visual_class": visual_class,
    }


def _analyze_rgb_bytes_stdlib(
    orig_w: int,
    orig_h: int,
    rgb_bytes: bytes,
    *,
    crop_left_px: int,
    pillow_available: bool,
) -> dict[str, Any]:
    effective_crop = min(crop_left_px, max(0, orig_w - 1)) if crop_left_px > 0 and orig_w > 1 else 0
    width = orig_w - effective_crop
    height = orig_h
    if width <= 0 or height <= 0:
        return {
            "pillow_available": pillow_available,
            "classified": False,
            "width": width,
            "height": height,
            "crop_left_px": effective_crop,
            "mean_luma": None,
            "max_luma": None,
            "p95_luma": None,
            "luma_stddev": None,
            "non_black_pct": None,
            "unique_color_buckets": None,
            "visual_class": "unknown",
            "error": "empty_image",
        }

    hist = [0] * 256
    buckets: set[int] = set()
    stride = orig_w * 3
    row_start_offset = effective_crop * 3
    row_end_offset = orig_w * 3

    for y in range(height):
        base = y * stride
        for off in range(base + row_start_offset, base + row_end_offset, 3):
            r = rgb_bytes[off]
            g = rgb_bytes[off + 1]
            b = rgb_bytes[off + 2]
            # Exact fixed-point ITU-R 601-2 luma matching Pillow's RGB -> L conversion.
            luma = (r * 19595 + g * 38470 + b * 7471 + 32768) >> 16
            hist[luma] += 1
            buckets.add(((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4))

    return _classify_from_histogram_and_buckets(
        width=width,
        height=height,
        crop_left_px=effective_crop,
        hist=hist,
        unique_color_buckets=len(buckets),
        pillow_available=pillow_available,
    )


def _percentile_from_histogram(hist: Sequence[int], total: int, quantile: float) -> float:
    if total <= 0 or not hist:
        return 0.0
    target = max(1, int(math.ceil(quantile * total)))
    acc = 0
    for idx, count in enumerate(hist):
        acc += count
        if acc >= target:
            return float(idx)
    return float(len(hist) - 1)


def classify_luma_metrics(
    *,
    mean_luma: float,
    max_luma: float,
    p95_luma: float,
    luma_stddev: float,
    non_black_pct: float,
    unique_color_buckets: int,
) -> str:
    """Classify pixel summary stats into `black`, `flat_gray`, `dim`, or `visible_scene`.

    Designed so automated Chrome boot loops distinguish:
      - `black`: pure black or near-black swapchain (no rendered content)
      - `flat_gray`: solid dark-gray / uniform fill or spinner background
      - `dim`: faint non-uniform dark content (e.g. fade-in or dim vignette)
      - `visible_scene`: real artwork, splash logo, menu UI, intro video, or 3D world
    """
    if max_luma <= 4.0 or (mean_luma < 2.0 and p95_luma <= 4.0 and non_black_pct < 1.0):
        return "black"

    if (luma_stddev < 4.0 and unique_color_buckets <= 4) or (
        luma_stddev < 2.5 and unique_color_buckets <= 8
    ):
        return "flat_gray"

    if (mean_luma < 12.0 and p95_luma < 32.0 and max_luma < 80.0) or (
        non_black_pct < 5.0 and p95_luma < 24.0 and luma_stddev < 10.0
    ):
        return "dim"

    return "visible_scene"


def classify_screenshot_png(
    png_bytes_or_path: bytes | bytearray | memoryview | str | Path,
    *,
    crop_left_px: int = 0,
) -> dict[str, Any]:
    """Analyze a PNG screenshot and classify its visual content.

    Uses Pillow (`PIL.Image`) when installed; returns clean fallback metadata
    (preserving PNG IHDR `width`/`height` when available) when Pillow is absent
    or input cannot be decoded.
    """
    crop_left = max(0, int(crop_left_px)) if not isinstance(crop_left_px, bool) else 0
    raw_bytes: bytes
    if isinstance(png_bytes_or_path, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(png_bytes_or_path)
    else:
        try:
            raw_bytes = Path(png_bytes_or_path).read_bytes()
        except OSError:
            return {
                "pillow_available": _import_pil_image() is not None,
                "classified": False,
                "width": None,
                "height": None,
                "crop_left_px": crop_left,
                "mean_luma": None,
                "max_luma": None,
                "p95_luma": None,
                "luma_stddev": None,
                "non_black_pct": None,
                "unique_color_buckets": None,
                "visual_class": "unknown",
                "error": "read_failed",
            }

    ihdr_dims = _read_png_ihdr_dimensions(raw_bytes)
    image_mod = _import_pil_image()
    if image_mod is None:
        decoded = decode_png_rgb_stdlib(raw_bytes)
        if decoded is not None:
            dec_w, dec_h, rgb_bytes = decoded
            return _analyze_rgb_bytes_stdlib(
                dec_w,
                dec_h,
                rgb_bytes,
                crop_left_px=crop_left,
                pillow_available=False,
            )
        fallback_w = ihdr_dims[0] if ihdr_dims else None
        fallback_h = ihdr_dims[1] if ihdr_dims else None
        effective_crop = min(crop_left, max(0, fallback_w - 1)) if fallback_w else 0
        return {
            "pillow_available": False,
            "classified": False,
            "width": (fallback_w - effective_crop) if fallback_w else None,
            "height": fallback_h,
            "crop_left_px": effective_crop,
            "mean_luma": None,
            "max_luma": None,
            "p95_luma": None,
            "luma_stddev": None,
            "non_black_pct": None,
            "unique_color_buckets": None,
            "visual_class": "unknown",
        }

    try:
        with image_mod.open(io.BytesIO(raw_bytes)) as opened:
            rgb = opened.convert("RGB")
    except Exception:
        decoded = decode_png_rgb_stdlib(raw_bytes)
        if decoded is not None:
            dec_w, dec_h, rgb_bytes = decoded
            return _analyze_rgb_bytes_stdlib(
                dec_w,
                dec_h,
                rgb_bytes,
                crop_left_px=crop_left,
                pillow_available=True,
            )
        return {
            "pillow_available": True,
            "classified": False,
            "width": ihdr_dims[0] if ihdr_dims else None,
            "height": ihdr_dims[1] if ihdr_dims else None,
            "crop_left_px": crop_left,
            "mean_luma": None,
            "max_luma": None,
            "p95_luma": None,
            "luma_stddev": None,
            "non_black_pct": None,
            "unique_color_buckets": None,
            "visual_class": "unknown",
            "error": "decode_failed",
        }

    orig_w, orig_h = rgb.size
    effective_crop = min(crop_left, max(0, orig_w - 1)) if crop_left > 0 and orig_w > 1 else 0
    if effective_crop > 0:
        rgb = rgb.crop((effective_crop, 0, orig_w, orig_h))

    width, height = rgb.size
    total_pixels = width * height
    if total_pixels <= 0:
        return {
            "pillow_available": True,
            "classified": False,
            "width": width,
            "height": height,
            "crop_left_px": effective_crop,
            "mean_luma": None,
            "max_luma": None,
            "p95_luma": None,
            "luma_stddev": None,
            "non_black_pct": None,
            "unique_color_buckets": None,
            "visual_class": "unknown",
            "error": "empty_image",
        }

    luma_img = rgb.convert("L")
    hist = luma_img.histogram()

    # Quantize RGB into 4-bit-per-channel (16x16x16 = max 4096) color buckets in C speed.
    lut = [i >> 4 for i in range(256)] * 3
    quantized = rgb.point(lut)
    colors = quantized.getcolors(maxcolors=4096)
    unique_color_buckets = len(colors) if colors is not None else 4096

    return _classify_from_histogram_and_buckets(
        width=width,
        height=height,
        crop_left_px=effective_crop,
        hist=hist,
        unique_color_buckets=unique_color_buckets,
        pillow_available=True,
    )


# ---------------------------------------------------------------------------
# Stateful schedule + saver
# ---------------------------------------------------------------------------


class ScreenshotSchedule:
    """Stateful `--screenshot-at` tracker and PNG saver for a Chrome run."""

    def __init__(
        self,
        specs: str | Sequence[str] | None = None,
        *,
        run_dir: Path | str | None = None,
        screenshots_dir: Path | str | None = None,
    ) -> None:
        self.triggers: list[ScreenshotTrigger] = parse_screenshot_specs(specs)
        self._fired: set[str] = set()
        self._records: list[dict[str, Any]] = []
        if screenshots_dir is not None:
            self.screenshots_dir: Path | None = Path(screenshots_dir)
        elif run_dir is not None:
            self.screenshots_dir = Path(run_dir) / "screenshots"
        else:
            self.screenshots_dir = None

    @property
    def fired_tags(self) -> frozenset[str]:
        return frozenset(self._fired)

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)

    def pending_triggers(self) -> list[ScreenshotTrigger]:
        return [t for t in self.triggers if t.tag not in self._fired]

    def due(
        self,
        elapsed_s: float = 0.0,
        frame_count: int = 0,
        reached_milestones: Iterable[Any] | Mapping[str, Any] | None = (),
        *,
        present_count: int | None = None,
        is_end: bool = False,
        mark_fired: bool = True,
    ) -> list[str]:
        """Return tags of triggers newly due for `(elapsed_s, frame_count, reached_milestones)`.

        Tags already fired are never returned again.
        """
        milestones_lower = _normalize_milestones(reached_milestones)
        if is_end:
            milestones_lower.add("end")

        eff_elapsed = float(elapsed_s) if math.isfinite(float(elapsed_s)) else 0.0
        eff_frames = max(0, int(frame_count))
        eff_presents = eff_frames if present_count is None else max(0, int(present_count))

        due_tags: list[str] = []
        for trig in self.triggers:
            if trig.tag in self._fired:
                continue
            matched = False
            if trig.kind == "time" and trig.time_s is not None:
                matched = eff_elapsed >= trig.time_s
            elif trig.kind == "frame" and trig.count is not None:
                matched = eff_frames >= trig.count
            elif trig.kind == "present" and trig.count is not None:
                matched = eff_presents >= trig.count
            elif trig.kind == "event" and trig.event is not None:
                matched = trig.event.lower() in milestones_lower

            if matched:
                due_tags.append(trig.tag)
                if mark_fired:
                    self._fired.add(trig.tag)
        return due_tags

    def save_screenshot(
        self,
        tag: str,
        png_bytes: bytes,
        *,
        run_dir: Path | str | None = None,
        screenshots_dir: Path | str | None = None,
        elapsed_s: float | None = None,
        frame_count: int | None = None,
        milestone: str | None = None,
        crop_left_px: int = 0,
    ) -> dict[str, Any]:
        """Save `png_bytes` to `<run>/screenshots/shot_<tag>.png`, classify it, and record metadata."""
        if screenshots_dir is not None:
            out_dir = Path(screenshots_dir)
        elif run_dir is not None:
            out_dir = Path(run_dir) / "screenshots"
        elif self.screenshots_dir is not None:
            out_dir = self.screenshots_dir
        else:
            raise ValueError("save_screenshot requires run_dir or screenshots_dir")

        safe_tag = _sanitize_tag_for_filename(tag)
        filename = f"shot_{safe_tag}.png"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        raw = bytes(png_bytes)
        out_path.write_bytes(raw)

        analysis = classify_screenshot_png(raw, crop_left_px=crop_left_px)
        record: dict[str, Any] = {
            "tag": str(tag),
            "filename": filename,
            "path": f"screenshots/{filename}",
            "bytes": len(raw),
            "elapsed_s": round(float(elapsed_s), 3) if elapsed_s is not None else None,
            "frame_count": int(frame_count) if frame_count is not None else None,
            "milestone": str(milestone) if milestone is not None else None,
            **analysis,
        }
        self._fired.add(str(tag))
        self._records.append(record)
        return record

    def summary(self) -> dict[str, Any]:
        return summarize_screenshots(self._records)

    def format_digest(self) -> list[str]:
        return format_screenshot_digest(self.summary())


# ---------------------------------------------------------------------------
# Summary + digest formatting
# ---------------------------------------------------------------------------


def summarize_screenshots(records: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """Build a compact sanitized summary from screenshot capture/classification records."""
    if not records:
        return {
            "count": 0,
            "by_class": {},
            "has_visible_scene": False,
            "all_black": False,
            "first_visible_tag": None,
            "max_mean_luma": None,
            "max_unique_color_buckets": None,
            "shots": [],
        }

    by_class: dict[str, int] = {}
    shots: list[dict[str, Any]] = []
    first_visible_tag: str | None = None
    max_mean_luma: float | None = None
    max_buckets: int | None = None
    classified_count = 0
    black_count = 0

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        tag = str(rec.get("tag") or "shot")
        vclass = str(rec.get("visual_class") or "unknown")
        by_class[vclass] = by_class.get(vclass, 0) + 1
        if vclass in VISUAL_CLASSES:
            classified_count += 1
        if vclass == "black":
            black_count += 1
        if vclass == "visible_scene" and first_visible_tag is None:
            first_visible_tag = tag

        mean_luma = rec.get("mean_luma")
        if isinstance(mean_luma, (int, float)) and not isinstance(mean_luma, bool) and math.isfinite(float(mean_luma)):
            ml = round(float(mean_luma), 2)
            max_mean_luma = ml if max_mean_luma is None else max(max_mean_luma, ml)
        else:
            ml = None

        buckets = rec.get("unique_color_buckets")
        if isinstance(buckets, int) and not isinstance(buckets, bool) and buckets >= 0:
            max_buckets = buckets if max_buckets is None else max(max_buckets, buckets)
        else:
            buckets = None

        raw_path = rec.get("path") or rec.get("filename")
        rel_path = f"screenshots/{Path(str(raw_path)).name}" if raw_path else None

        shots.append(
            {
                "tag": tag,
                "path": rel_path,
                "visual_class": vclass,
                "width": rec.get("width"),
                "height": rec.get("height"),
                "mean_luma": ml,
                "max_luma": rec.get("max_luma"),
                "p95_luma": rec.get("p95_luma"),
                "luma_stddev": rec.get("luma_stddev"),
                "non_black_pct": rec.get("non_black_pct"),
                "unique_color_buckets": buckets,
                "elapsed_s": rec.get("elapsed_s"),
                "frame_count": rec.get("frame_count"),
            }
        )

    return {
        "count": len(shots),
        "by_class": by_class,
        "has_visible_scene": first_visible_tag is not None,
        "all_black": classified_count > 0 and black_count == classified_count,
        "first_visible_tag": first_visible_tag,
        "max_mean_luma": max_mean_luma,
        "max_unique_color_buckets": max_buckets,
        "shots": shots,
    }


def format_screenshot_digest(summary: Mapping[str, Any] | None) -> list[str]:
    """Render concise human-readable digest lines for captured browser screenshots."""
    if not isinstance(summary, Mapping) or not summary:
        return []
    count = int(summary.get("count") or 0)
    shots = summary.get("shots")
    if count <= 0 or not isinstance(shots, list) or not shots:
        return []

    by_class = summary.get("by_class") if isinstance(summary.get("by_class"), Mapping) else {}
    class_order = ("visible_scene", "dim", "flat_gray", "black", "unknown")
    class_parts = [f"{cls}={by_class[cls]}" for cls in class_order if by_class.get(cls)]
    for cls, n in sorted(by_class.items()):
        if cls not in class_order and n:
            class_parts.append(f"{cls}={n}")

    header_parts = [f"count={count}"]
    if class_parts:
        header_parts.append(f"classes={{{', '.join(class_parts)}}}")
    first_vis = summary.get("first_visible_tag")
    if first_vis:
        header_parts.append(f"first_visible={first_vis}")
    elif summary.get("all_black"):
        header_parts.append("all_black=true")

    lines = [f"screenshots: {', '.join(header_parts)}"]
    for shot in shots:
        if not isinstance(shot, Mapping):
            continue
        tag = shot.get("tag", "shot")
        vclass = shot.get("visual_class", "unknown")
        details: list[str] = [str(vclass)]
        w = shot.get("width")
        h = shot.get("height")
        if isinstance(w, int) and isinstance(h, int):
            details.append(f"{w}x{h}")
        mean_luma = shot.get("mean_luma")
        if isinstance(mean_luma, (int, float)):
            details.append(f"luma={float(mean_luma):.1f}")
        p95 = shot.get("p95_luma")
        if isinstance(p95, (int, float)):
            details.append(f"p95={float(p95):.1f}")
        std = shot.get("luma_stddev")
        if isinstance(std, (int, float)):
            details.append(f"std={float(std):.1f}")
        nb = shot.get("non_black_pct")
        if isinstance(nb, (int, float)):
            details.append(f"non_black={float(nb):.1f}%")
        buckets = shot.get("unique_color_buckets")
        if isinstance(buckets, int):
            details.append(f"colors={buckets}")
        path = shot.get("path")
        if path:
            details.append(str(path))
        lines.append(f"  shot[{tag}]: {', '.join(details)}")
    return lines
