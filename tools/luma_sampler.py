"""Built-in canvas luma sampler for `tools/run_browser_boot.py` (`--luma-sample-s N`).

Every N seconds the runner evaluates a tiny in-page script that downscales the largest
`<canvas>` onto a 48x27 offscreen canvas and returns mean luma, luma variance, and the mean luma of
the HUD ring (outer band) vs the scene region (centre rectangle). No images are saved or returned.

Output: `luma.csv` (one row per sample) and a summary dict for the boot report with the black share
(mean luma < threshold) overall / before / after world entry plus median/p90 variance. World entry is
the first poll where the telemetry probe shows >= WORLD_ENTRY_LIVE_TEXTURES live textures or
`playabilityState == IN_GAME`.

The in-page script is stateless apart from a per-document id, so after a page reload the next sample
simply re-creates its offscreen canvas (counted in `reloads`); a sample that fails mid-navigation is
retried after RETRY_S instead of waiting a whole interval.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping

DEFAULT_BLACK_THRESHOLD = 8.0  # mean luma on a 0..255 scale below which a sample counts as black
WORLD_ENTRY_LIVE_TEXTURES = 2000
RETRY_S = 0.5
GRID_W = 48
GRID_H = 27
SCENE_MARGIN = 0.15  # scene = centre rectangle inside this margin; HUD = the ring around it
CSV_FIELDS = ("t_s", "phase", "ok", "mean_luma", "variance", "hud_mean", "scene_mean", "black")

_LIVE_TEXTURE_KEYS = frozenset({"liveTextures", "liveTextureCount", "live_textures", "texturesLive"})
_PROBE_ROOTS = ("gpuMemory", "diagnostics", "bootState", "rendererMemory")
_SEARCH_DEPTH = 5

LUMA_SAMPLE_JS = r"""(() => {
  const w = window;
  if (!w.__pg6LumaId) w.__pg6LumaId = Math.random().toString(36).slice(2);
  const out = { id: w.__pg6LumaId, ok: false };
  try {
    let src = null;
    let best = 0;
    for (const c of document.querySelectorAll('canvas')) {
      const area = c.width * c.height;
      if (area > best) { best = area; src = c; }
    }
    if (!src) { out.err = 'no-canvas'; return out; }
    if (!w.__pg6LumaCv) {
      w.__pg6LumaCv = document.createElement('canvas');
      w.__pg6LumaCv.width = %W%;
      w.__pg6LumaCv.height = %H%;
      w.__pg6LumaCtx = w.__pg6LumaCv.getContext('2d', { willReadFrequently: true });
    }
    const ctx = w.__pg6LumaCtx;
    ctx.drawImage(src, 0, 0, %W%, %H%);
    const px = ctx.getImageData(0, 0, %W%, %H%).data;
    const x0 = Math.floor(%W% * %M%), x1 = Math.ceil(%W% * (1 - %M%));
    const y0 = Math.floor(%H% * %M%), y1 = Math.ceil(%H% * (1 - %M%));
    let n = 0, s = 0, s2 = 0, hn = 0, hs = 0, sn = 0, ss = 0;
    for (let y = 0; y < %H%; y++) {
      for (let x = 0; x < %W%; x++) {
        const i = (y * %W% + x) * 4;
        const l = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
        n++; s += l; s2 += l * l;
        if (x >= x0 && x < x1 && y >= y0 && y < y1) { sn++; ss += l; } else { hn++; hs += l; }
      }
    }
    const mean = s / n;
    out.ok = true;
    out.mean = +mean.toFixed(3);
    out.variance = +Math.max(0, s2 / n - mean * mean).toFixed(3);
    out.hud = hn ? +(hs / hn).toFixed(3) : null;
    out.scene = sn ? +(ss / sn).toFixed(3) : null;
  } catch (e) {
    out.err = String((e && e.message) || e).slice(0, 80);
  }
  return out;
})()"""
LUMA_SAMPLE_JS = (
    LUMA_SAMPLE_JS.replace("%W%", str(GRID_W)).replace("%H%", str(GRID_H)).replace("%M%", str(SCENE_MARGIN))
)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and abs(value) != float("inf") else None


def _find_live_textures(node: Any, depth: int = _SEARCH_DEPTH, parent: str = "") -> float | None:
    if depth < 0 or not isinstance(node, Mapping):
        return None
    best: float | None = None
    for key, val in node.items():
        found = None
        if key in _LIVE_TEXTURE_KEYS or (parent == "countsByKind" and key == "texture"):
            found = _num(val)
        elif isinstance(val, Mapping):
            found = _find_live_textures(val, depth - 1, str(key))
        if found is not None and (best is None or found > best):
            best = found
    return best


def detect_world_entry(probe: Mapping[str, Any] | None) -> str | None:
    """Return the entry signal name seen in a telemetry probe, or None."""
    if not isinstance(probe, Mapping):
        return None
    for root in _PROBE_ROOTS:
        tex = _find_live_textures(probe.get(root))
        if tex is not None and tex >= WORLD_ENTRY_LIVE_TEXTURES:
            return "live_textures"
    boot = probe.get("bootState")
    state = boot.get("playabilityState") if isinstance(boot, Mapping) else None
    if isinstance(state, str) and state.strip().upper() == "IN_GAME":
        return "in_game"
    return None


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


class LumaSampler:
    """Periodic luma sampling over a CDP client (`cdp.send("Runtime.evaluate", ...)`)."""

    def __init__(self, interval_s: float, *, threshold: float = DEFAULT_BLACK_THRESHOLD) -> None:
        if not 0 < interval_s < float("inf"):
            raise ValueError("luma sample interval must be a positive finite number of seconds")
        self.interval_s = float(interval_s)
        self.threshold = float(threshold)
        self.rows: list[dict[str, Any]] = []
        self.errors = 0
        self.reloads = 0
        self.entry_s: float | None = None
        self.entry_signal: str | None = None
        self._next_s = 0.0
        self._doc_id: str | None = None

    def observe_probe(self, probe: Mapping[str, Any] | None, t_s: float) -> None:
        if self.entry_s is None:
            signal = detect_world_entry(probe)
            if signal is not None:
                self.entry_s, self.entry_signal = t_s, signal

    def _evaluate(self, cdp: Any) -> Any:
        params = {"expression": LUMA_SAMPLE_JS, "returnByValue": True}
        return ((cdp.send("Runtime.evaluate", params, timeout=5.0) or {}).get("result") or {}).get("value")

    def tick(self, t_s: float, cdp: Any, probe: Mapping[str, Any] | None = None) -> bool:
        """Observe the latest telemetry probe and sample if due; True when a good row was recorded."""
        self.observe_probe(probe, t_s)
        if t_s < self._next_s:
            return False
        self._next_s = t_s + self.interval_s
        try:
            val = self._evaluate(cdp)
        except Exception:  # navigation/reload in flight (context destroyed), timeout, closed socket
            self.errors += 1
            self._next_s = t_s + min(self.interval_s, RETRY_S)
            return False
        if not isinstance(val, Mapping):
            self.errors += 1
            return False
        doc_id = val.get("id")
        if self._doc_id is not None and doc_id != self._doc_id:
            self.reloads += 1
        self._doc_id = doc_id if isinstance(doc_id, str) else self._doc_id
        mean, var = _num(val.get("mean")), _num(val.get("variance"))
        ok = bool(val.get("ok")) and mean is not None and var is not None
        if not ok:
            self.errors += 1
        self.rows.append(
            {
                "t_s": round(t_s, 3),
                "ok": ok,
                "mean_luma": mean if ok else None,
                "variance": var if ok else None,
                "hud_mean": _num(val.get("hud")) if ok else None,
                "scene_mean": _num(val.get("scene")) if ok else None,
                "black": (mean < self.threshold) if ok else None,
            }
        )
        return ok

    def _phase(self, t_s: float) -> str:
        if self.entry_s is None:
            return "before"
        return "before" if t_s < self.entry_s else "after"

    def write_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in self.rows:
                out = {k: ("" if row.get(k) is None else row.get(k)) for k in CSV_FIELDS}
                out["phase"] = self._phase(row["t_s"])
                out["ok"] = int(bool(row["ok"]))
                if row["black"] is not None:
                    out["black"] = int(row["black"])
                writer.writerow(out)

    def summary(self) -> dict[str, Any]:
        good = [r for r in self.rows if r["ok"]]
        before = [r for r in good if self._phase(r["t_s"]) == "before"]
        after = [r for r in good if self._phase(r["t_s"]) == "after"] if self.entry_s is not None else []

        def share(rows: list[dict[str, Any]]) -> float | None:
            return round(sum(1 for r in rows if r["black"]) / len(rows), 4) if rows else None

        def spread(rows: list[dict[str, Any]]) -> dict[str, float | None]:
            vals = [r["variance"] for r in rows]
            if not vals:
                return {"median": None, "p90": None}
            return {"median": round(statistics.median(vals), 3), "p90": round(_percentile(vals, 0.9), 3)}

        return {
            "interval_s": self.interval_s,
            "black_threshold": self.threshold,
            "samples": len(good),
            "errors": self.errors,
            "reloads": self.reloads,
            "world_entry_s": None if self.entry_s is None else round(self.entry_s, 3),
            "world_entry_signal": self.entry_signal,
            "black_share": {
                "overall": share(good),
                "before_entry": share(before),
                "after_entry": share(after),
                "samples_before_entry": len(before),
                "samples_after_entry": len(after),
            },
            "variance": {**spread(good), "after_entry": spread(after)},
            "hud_mean_median": _median_of(good, "hud_mean"),
            "scene_mean_median": _median_of(good, "scene_mean"),
        }

    def finalize(self, run_dir: Path) -> dict[str, Any]:
        """Write `luma.csv` into `run_dir` and return the report summary."""
        self.write_csv(run_dir / "luma.csv")
        return self.summary()


def _median_of(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r[key] is not None]
    return round(statistics.median(vals), 3) if vals else None


def from_args(args: Any, error: type[Exception] = ValueError) -> LumaSampler | None:
    """Build the sampler for `--luma-sample-s` / `--luma-black-threshold`, or None when not requested."""
    interval = getattr(args, "luma_sample_s", None)
    if interval is None:
        return None
    if not 0 < interval < float("inf"):
        raise error("--luma-sample-s must be a positive finite number")
    return LumaSampler(interval, threshold=getattr(args, "luma_black_threshold", DEFAULT_BLACK_THRESHOLD))
