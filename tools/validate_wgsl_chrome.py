"""Standalone Chrome WebGPU / Tint WGSL batch validator (<8s for 500 shaders).

Validates a `.wgsl.pack` (WGPK v1 or v2) directly against Chrome's real Dawn/Tint WGSL
compiler using `device.createShaderModule()` + `getCompilationInfo()` without booting Wasm64.
Outputs only sanitized counts, error classes, and hashes (never raw shader source).
"""
from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

STAGE_MAP = {
    1: "vertex",
    2: "fragment",
    3: "compute",
    "vertex": "vertex",
    "fragment": "fragment",
    "compute": "compute",
    "vs": "vertex",
    "fs": "fragment",
    "cs": "compute",
}


def read_wgpk_toc(pack_path: Path) -> list[dict]:
    """Read the WGPK v1/v2 table of contents without loading shader bodies into RAM."""
    with pack_path.open("rb") as f:
        header = f.read(16)
        if len(header) < 16:
            raise ValueError(f"truncated WGPK header: {pack_path}")
        magic, version, count, _flags = struct.unpack("<4sIII", header)
        if magic != b"WGPK" or version not in (1, 2):
            raise ValueError(f"unsupported WGPK magic={magic!r} version={version}")
        entries: list[dict] = []
        if version == 1:
            raw = f.read(count * 20)
            if len(raw) < count * 20:
                raise ValueError(f"truncated WGPK v1 TOC: {pack_path}")
            for i in range(count):
                h, st, off, length = struct.unpack_from("<QIII", raw, i * 20)
                entries.append({
                    "hash": f"0x{h:016x}",
                    "stage": STAGE_MAP.get(st, str(st)),
                    "offset": off,
                    "length": length,
                })
        else:
            raw = f.read(count * 24)
            if len(raw) < count * 24:
                raise ValueError(f"truncated WGPK v2 TOC: {pack_path}")
            for i in range(count):
                h, st, off, length = struct.unpack_from("<QIQI", raw, i * 24)
                entries.append({
                    "hash": f"0x{h:016x}",
                    "stage": STAGE_MAP.get(st, str(st)),
                    "offset": off,
                    "length": length,
                })
    return entries


def filter_entries(
    entries: list[dict],
    *,
    hashes: list[str] | None = None,
    stage: str | None = None,
    limit: int = 0,
) -> list[dict]:
    """Filter WGPK TOC entries by hash set, stage name, and optional count cap."""
    out = entries
    if hashes:
        wanted = set()
        for raw in hashes:
            h = raw.strip().lower()
            if h and not h.startswith("#"):
                wanted.add(h if h.startswith("0x") else "0x" + h)
        if wanted:
            out = [e for e in out if e["hash"].lower() in wanted]
    if stage:
        norm_stage = STAGE_MAP[stage]
        out = [e for e in out if e["stage"] == norm_stage]
    if limit > 0:
        out = out[:limit]
    return out


def make_handler(pack_path: Path, html_bytes: bytes, prelude_bytes: bytes):
    pack_size = pack_path.stat().st_size

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/rt_bvh_prelude.js":
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(prelude_bytes)))
                self.end_headers()
                self.wfile.write(prelude_bytes)
                return
            if self.path == "/pack":
                rng = self.headers.get("Range", "")
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else pack_size - 1
                    end = min(end, pack_size - 1)
                    length = max(0, end - start + 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{pack_size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    with pack_path.open("rb") as pf:
                        pf.seek(start)
                        self.wfile.write(pf.read(length))
                    return
                self.send_response(400)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

    return Handler


CHECK_HTML = r"""<!doctype html><meta charset="utf-8"><title>WGSL Tint Validator</title>
<script type="module">
import { applyRtBvhPrelude } from '/rt_bvh_prelude.js';
window.__validatePackEntries = async function(entries, opts) {
  const t0 = performance.now();
  if (!navigator.gpu) return { error: 'WebGPU unavailable' };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { error: 'No WebGPU adapter' };
  const reqFeatures = [];
  for (const f of ['subgroups', 'shader-f16', 'texture-compression-bc', 'depth32float-stencil8', 'rg11b10ufloat-renderable', 'float32-filterable']) {
    if (adapter.features.has(f)) reqFeatures.push(f);
  }
  const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
  const dec = new TextDecoder('utf-8');
  const conc = opts.concurrency || 32;
  const addSubgDiag = opts.injectSubgroupDiag !== false;

  const sorted = entries.slice().sort((a, b) => a.offset - b.offset);
  const chunks = [];
  let cur = null;
  for (const e of sorted) {
    const end = e.offset + e.length;
    if (!cur || (end - cur.start) > 4 * 1024 * 1024 || (e.offset - cur.end) > 256 * 1024) {
      cur = { start: e.offset, end, items: [e] };
      chunks.push(cur);
    } else {
      cur.end = Math.max(cur.end, end);
      cur.items.push(e);
    }
  }

  let passed = 0;
  let failed = 0;
  const failures = [];
  const inFlight = new Set();

  async function checkOne(item, code) {
    let wgsl = applyRtBvhPrelude(code);
    if (addSubgDiag && wgsl.indexOf('enable subgroups;') >= 0 && wgsl.indexOf('subgroup_uniformity') < 0) {
      const idx = wgsl.indexOf('enable subgroups;') + 'enable subgroups;'.length;
      wgsl = wgsl.slice(0, idx) + '\ndiagnostic(off, subgroup_uniformity);' + wgsl.slice(idx);
    }
    const mod = device.createShaderModule({ label: item.hash, code: wgsl });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length === 0) {
      passed += 1;
    } else {
      failed += 1;
      failures.push({
        hash: item.hash,
        stage: item.stage,
        msg: errs[0].message.slice(0, 180),
        line: errs[0].lineNum,
      });
    }
  }

  for (const ch of chunks) {
    const resp = await fetch('/pack', { headers: { Range: `bytes=${ch.start}-${ch.end - 1}` } });
    const buf = new Uint8Array(await resp.arrayBuffer());
    for (const item of ch.items) {
      const slice = buf.subarray(item.offset - ch.start, item.offset - ch.start + item.length);
      const code = dec.decode(slice);
      const p = checkOne(item, code).finally(() => inFlight.delete(p));
      inFlight.add(p);
      if (inFlight.size >= conc) await Promise.race(inFlight);
    }
  }
  await Promise.all(inFlight);
  device.destroy();
  return {
    features: reqFeatures,
    total: entries.length,
    passed,
    failed,
    elapsedMs: Math.round(performance.now() - t0),
    failures: failures.slice(0, 200),
  };
};
</script>
"""


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fast Chrome WebGPU/Tint WGSL batch validator")
    ap.add_argument("pack", type=Path, help="Path to .wgsl.pack")
    ap.add_argument("--hashes", nargs="*", default=[], help="Specific shader hashes (0x...)")
    ap.add_argument("--hashes-file", type=Path, default=None, help="File with one hash per line")
    ap.add_argument("--stage", choices=["vertex", "fragment", "compute", "vs", "fs", "cs"], default=None)
    ap.add_argument("--limit", type=int, default=500, help="Max shaders to validate (0 = all)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--no-subgroup-diag", action="store_true", help="Do not inject diagnostic(off, subgroup_uniformity)")
    ap.add_argument("--json", action="store_true", help="Print JSON summary")
    return ap


def main(argv: list[str] | None = None) -> int:
    import run_browser_boot as rbb  # local import so unit tests run cleanly without browser deps

    args = build_arg_parser().parse_args(argv)
    hashes = list(args.hashes)
    if args.hashes_file:
        hashes.extend(args.hashes_file.read_text(encoding="utf-8").splitlines())
    entries = filter_entries(read_wgpk_toc(args.pack), hashes=hashes, stage=args.stage, limit=args.limit)
    if not entries:
        print("No matching entries to validate.")
        return 0

    prelude_bytes = (REPO_ROOT / "web" / "workers" / "rt_bvh_prelude.js").read_bytes()
    http_port = rbb.find_free_port()
    cdp_port = rbb.find_free_port()
    handler_cls = make_handler(args.pack, CHECK_HTML.encode("utf-8"), prelude_bytes)
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", http_port), handler_cls)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    chrome_path = rbb.discover_chrome()
    with tempfile.TemporaryDirectory(prefix="pg6_wgsl_val_") as tmp_dir:
        chrome_cmd = rbb.build_chrome_args(
            chrome_path,
            user_data_dir=Path(tmp_dir),
            cdp_port=cdp_port,
            headless=True,
            initial_url=f"http://127.0.0.1:{http_port}/",
            wasm_memory_saver=False,
        )
        proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ws_url = rbb.wait_for_cdp_page_ws(cdp_port, timeout_s=20.0, proc=proc)
            cdp = rbb.CdpClient(ws_url)
            cdp.connect()
            try:
                for _ in range(50):
                    chk = cdp.send(
                        "Runtime.evaluate",
                        {"expression": "typeof window.__validatePackEntries === 'function'", "returnByValue": True},
                    )
                    if chk.get("result", {}).get("value") is True:
                        break
                    time.sleep(0.1)
                expr = (
                    f"window.__validatePackEntries({json.dumps(entries)}, "
                    f"{json.dumps({'concurrency': args.concurrency, 'injectSubgroupDiag': not args.no_subgroup_diag})})"
                )
                res = cdp.send(
                    "Runtime.evaluate",
                    {"expression": expr, "awaitPromise": True, "returnByValue": True},
                    timeout=180.0,
                )
                val = res.get("result", {}).get("value")
            finally:
                cdp.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            httpd.shutdown()
            httpd.server_close()

    if args.json:
        print(json.dumps(val, indent=2))
    else:
        print(
            f"Chrome Tint validation: {val['passed']}/{val['total']} passed, "
            f"{val['failed']} failed in {val['elapsedMs']} ms (features={val.get('features')})"
        )
        if val.get("failures"):
            classes = Counter(re.sub(r"\d+", "N", f["msg"])[:110] for f in val["failures"])
            for msg, cnt in classes.most_common(10):
                print(f"  {cnt:4d}x  {msg}")
            print("  sample failing hashes:", [f["hash"] for f in val["failures"][:10]])
    return 0 if (val and val.get("failed") == 0 and not val.get("error")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
