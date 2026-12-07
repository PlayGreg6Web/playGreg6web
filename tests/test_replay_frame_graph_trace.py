"""Unit and integration tests for --frame-graph-trace in tools/replay_capture.py + tools/replay/replay.html."""

import base64
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.parse
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import replay_capture  # noqa: E402


def _pkt(op: int, payload: bytes = b"") -> bytes:
    return struct.pack("<HHI", op, 0, len(payload)) + payload


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I4s", len(data), chunk_type) + data + struct.pack(">I", crc)


def _make_solid_png_data_url(width: int = 4, height: int = 4, rgb=(10, 128, 220)) -> str:
    row = bytes(rgb) * width
    raw = b"".join(b"\x00" + row for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"".join([
        b"\x89PNG\r\n\x1a\n",
        _png_chunk(b"IHDR", ihdr),
        _png_chunk(b"IDAT", zlib.compress(raw)),
        _png_chunk(b"IEND", b""),
    ])
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _sample_trace_report(
    *,
    frame_index: int = 12,
    present_count: int = 12,
    pass_count: int = 19,
    chain_len: int = 4,
    non_zero_count: int = 2,
    first_zero_passes=None,
) -> dict:
    if first_zero_passes is None:
        first_zero_passes = [
            {
                "passIndex": 14,
                "depth": 1,
                "kind": "render",
                "pipelineId": 77,
                "vsHash": "0x11223344aabbccdd",
                "fsHash": "0x55667788eeff0011",
                "csHash": None,
                "reasons": ["all_zero_output"],
            },
            {
                "passIndex": 16,
                "depth": 2,
                "kind": "compute",
                "pipelineId": 91,
                "vsHash": None,
                "fsHash": None,
                "csHash": "0x99aabbccddeeff22",
                "reasons": ["all_zero_output", "dummy_bindings"],
            },
        ]
    return {
        "version": 1,
        "frameIndex": frame_index,
        "presentCount": present_count,
        "elapsedMs": 1234,
        "captureIndex": 1,
        "passCount": pass_count,
        "truncatedPasses": False,
        "probedTargetCount": 6,
        "swapchainTextureIds": ["swapchain"],
        "swapchainPassIndices": [pass_count - 1],
        "maxDepthReached": chain_len - 1 if chain_len > 0 else 0,
        "cyclesSkipped": 0,
        "firstZeroOutputPasses": first_zero_passes,
        "nonZeroProducers": [
            {"passIndex": i, "kind": "render", "vsHash": f"0x{i + 1:08x}", "fsHash": f"0x{i + 10:08x}"}
            for i in range(non_zero_count)
        ],
        "dagEdges": [],
        "swapchainChain": [{"passIndex": i} for i in range(chain_len)],
        "targetProbes": {},
        "passes": [{"index": i, "kind": "render"} for i in range(pass_count)],
    }


class TestFrameGraphTraceCliAndUrl(unittest.TestCase):
    def test_cli_flag_default_explicit_and_bare(self) -> None:
        base = [
            "--chrome", "chrome", "--replay-dir", "d", "--trace", "t.pg6trace",
            "--pack", "p.wgsl.pack", "--out", "o",
        ]
        args_default = replay_capture.build_parser().parse_args(base)
        self.assertIsNone(args_default.frame_graph_trace)

        args_explicit = replay_capture.build_parser().parse_args([*base, "--frame-graph-trace", "42"])
        self.assertEqual(args_explicit.frame_graph_trace, 42)

        args_bare = replay_capture.build_parser().parse_args([*base, "--frame-graph-trace"])
        self.assertEqual(args_bare.frame_graph_trace, 1)

    def test_build_replay_url_omits_param_by_default_and_forwards_when_set(self) -> None:
        url_off = replay_capture.build_replay_url(
            8123, trace="cap.pg6trace", pack="sh.pack", last_frame=5, thumbat=[0, 5], canvas="bgra8unorm"
        )
        qs_off = urllib.parse.parse_qs(urllib.parse.urlsplit(url_off).query)
        self.assertNotIn("frameGraphTrace", qs_off)
        self.assertEqual(qs_off["frames"], ["5"])

        url_on = replay_capture.build_replay_url(
            8123,
            trace="cap.pg6trace",
            pack="sh.pack",
            last_frame=11,
            thumbat=[0, 5],
            canvas="bgra8unorm",
            frame_graph_trace=12,
        )
        qs_on = urllib.parse.parse_qs(urllib.parse.urlsplit(url_on).query)
        self.assertEqual(qs_on["frameGraphTrace"], ["12"])
        self.assertEqual(qs_on["frames"], ["11"])

        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                replay_capture.build_replay_url(
                    8123, trace="cap.pg6trace", pack="sh.pack", last_frame=0, thumbat=[0], frame_graph_trace=bad
                )


class TestFrameGraphTraceParsingAndSummary(unittest.TestCase):
    def test_extract_console_line_from_cdp_event(self) -> None:
        line = "[frame_graph_trace] " + json.dumps(_sample_trace_report())
        ev = {
            "method": "Runtime.consoleAPICalled",
            "params": {"type": "log", "args": [{"type": "string", "value": line}]},
        }
        self.assertEqual(replay_capture.extract_console_line_from_cdp_event(ev), line)

        multi = {
            "method": "Runtime.consoleAPICalled",
            "params": {
                "type": "log",
                "args": [{"type": "string", "value": "tag"}, {"type": "object", "description": "Object"}],
            },
        }
        self.assertEqual(replay_capture.extract_console_line_from_cdp_event(multi), "tag Object")

        log_ev = {"method": "Log.entryAdded", "params": {"entry": {"text": "hello"}}}
        self.assertEqual(replay_capture.extract_console_line_from_cdp_event(log_ev), "hello")

        self.assertIsNone(replay_capture.extract_console_line_from_cdp_event({"method": "Page.loadEventFired"}))

    def test_cdp_call_collects_console_events_before_response(self) -> None:
        cdp = object.__new__(replay_capture.Cdp)
        cdp.next_id = 0
        cdp.console_lines = []
        sent = []
        cdp.sock = mock.Mock()
        cdp.sock.sendall = sent.append
        report_line = "[frame_graph_trace] " + json.dumps(_sample_trace_report())
        incoming = iter([
            json.dumps({
                "method": "Runtime.consoleAPICalled",
                "params": {"type": "log", "args": [{"type": "string", "value": report_line}]},
            }).encode("utf-8"),
            json.dumps({"id": 1, "result": {"ok": True}}).encode("utf-8"),
        ])
        cdp._read_message = lambda: next(incoming)
        res = cdp.call("Runtime.evaluate", expression="1+1")
        self.assertEqual(res, {"ok": True})
        self.assertEqual(cdp.console_lines, [report_line])

    def test_parse_deduplicates_sanitizes_and_writes_json(self) -> None:
        rep = _sample_trace_report()
        rep["debugHint"] = r"C:\Users\alice\secret\dump.bin"
        line = "[frame_graph_trace] " + json.dumps(rep)
        lines = [
            "trace: 20 frames",
            "[frame_graph_trace] not-valid-json",
            line,
            "prefix " + line,  # duplicate of the same record
            "RESULT: replayed 12 frame(s), 0 validation error(s)",
        ]
        parsed = replay_capture.parse_frame_graph_trace_lines(lines)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["passCount"], 19)
        self.assertNotIn("alice", json.dumps(parsed))
        self.assertNotRegex(json.dumps(parsed), r"[A-Za-z]:[\\/]")

        with tempfile.TemporaryDirectory() as td:
            out_prefix = str(Path(td) / "out")
            written = replay_capture.write_frame_graph_trace(out_prefix, parsed)
            self.assertEqual(written, Path(f"{out_prefix}.frame_graph_trace.json"))
            self.assertTrue(written.is_file())
            loaded = json.loads(written.read_text(encoding="utf-8"))
            self.assertEqual(loaded, parsed)

            self.assertIsNone(replay_capture.write_frame_graph_trace(out_prefix + "_none", None))
            self.assertFalse(Path(f"{out_prefix}_none.frame_graph_trace.json").exists())

    def test_parse_multiple_distinct_reports_and_format_summary(self) -> None:
        r1 = _sample_trace_report(frame_index=5, present_count=5, pass_count=10, chain_len=3, non_zero_count=1)
        r2 = _sample_trace_report(
            frame_index=6,
            present_count=6,
            pass_count=12,
            chain_len=5,
            non_zero_count=4,
            first_zero_passes=[],
        )
        parsed = replay_capture.parse_frame_graph_trace_lines(
            f"[frame_graph_trace] {json.dumps(r1)}\n[frame_graph_trace] {json.dumps(r2)}\n"
        )
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 2)

        summary_text = replay_capture.format_frame_graph_trace_summary(parsed)
        lines = summary_text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("passes=10", lines[0])
        self.assertIn("swapchain_chain=3", lines[0])
        self.assertIn("non_zero_producers=1", lines[0])
        self.assertIn("first_zero_output_passes=2", lines[0])
        self.assertIn("pass#14:vs=0x11223344aabbccdd,fs=0x55667788eeff0011", lines[0])
        self.assertIn("pass#16:cs=0x99aabbccddeeff22", lines[0])

        self.assertIn("passes=12", lines[1])
        self.assertIn("swapchain_chain=5", lines[1])
        self.assertIn("non_zero_producers=4", lines[1])
        self.assertIn("first_zero_output_passes=0", lines[1])
        self.assertIn("hashes=[]", lines[1])


class TestMainFrameGraphTraceIntegration(unittest.TestCase):
    def _run_mocked_main(self, *, console_lines, log_text, extra_args):
        navigated_urls = []

        class FakeProc:
            def kill(self):
                pass

            def wait(self):
                return 0

        class FakeCdp:
            def __init__(self, _ws_url):
                self.console_lines = list(console_lines)

            def call(self, method, **params):
                if method == "Page.navigate":
                    navigated_urls.append(params.get("url", ""))
                return {}

            def evaluate(self, expr):
                if "getElementById('log')" in expr:
                    return log_text
                if "window.__thumbs" in expr:
                    return json.dumps({"swap0": _make_solid_png_data_url()})
                if "window.__frameTimesMs" in expr:
                    return json.dumps([16.0])
                return ""

        fake_tabs = io.BytesIO(json.dumps([
            {"type": "page", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1"}
        ]).encode("utf-8"))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "cap.pg6trace").write_bytes(_pkt(7))
            (d / "shaders.wgsl.pack").write_bytes(b"WGPK" + struct.pack("<3I", 1, 0, 0))
            out_prefix = str(d / "out")
            argv = [
                "--chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                "--replay-dir", str(d),
                "--trace", "cap.pg6trace",
                "--pack", "shaders.wgsl.pack",
                "--out", out_prefix,
                "--thumbat", "0",
                "--web-root", str(d),
                *extra_args,
            ]
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(replay_capture.subprocess, "Popen", return_value=FakeProc()),
                mock.patch.object(replay_capture.urllib.request, "urlopen", return_value=fake_tabs),
                mock.patch.object(replay_capture, "Cdp", FakeCdp),
                mock.patch.object(replay_capture.time, "sleep", lambda _s: None),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = replay_capture.main(argv)
            fgt_file = Path(f"{out_prefix}.frame_graph_trace.json")
            fgt_json = json.loads(fgt_file.read_text(encoding="utf-8")) if fgt_file.is_file() else None
            return rc, stdout_buf.getvalue(), navigated_urls, fgt_json

    def test_main_forwards_query_saves_json_and_prints_summary(self) -> None:
        rep = _sample_trace_report(frame_index=12, present_count=12)
        log_text = (
            "swapchain frame 0 (960x540 bgra8unorm): non-black 100/100 (100.00%), distinct 1\n"
            "RESULT: replayed 12 frame(s), 0 validation error(s)\n"
        )
        rc, out, urls, fgt_json = self._run_mocked_main(
            console_lines=["[frame_graph_trace] " + json.dumps(rep)],
            log_text=log_text,
            extra_args=["--frame-graph-trace", "12"],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(urls), 1)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
        self.assertEqual(qs["frameGraphTrace"], ["12"])
        # --frames omitted -> auto-extended to 11 so present #12 is reached
        self.assertEqual(qs["frames"], ["11"])
        self.assertIsNotNone(fgt_json)
        self.assertEqual(fgt_json["passCount"], 19)
        self.assertEqual(len(fgt_json["swapchainChain"]), 4)
        self.assertIn("FRAME_GRAPH_TRACE:", out)
        self.assertIn("passes=19", out)
        self.assertIn("swapchain_chain=4", out)
        self.assertIn("non_zero_producers=2", out)
        self.assertIn("0x11223344aabbccdd", out)
        self.assertIn("0x99aabbccddeeff22", out)

    def test_main_json_mode_includes_frame_graph_trace_without_host_paths(self) -> None:
        rep = _sample_trace_report(frame_index=4, present_count=4)
        log_text = (
            "swapchain frame 0 (960x540 bgra8unorm): non-black 100/100 (100.00%), distinct 1\n"
            "RESULT: replayed 4 frame(s), 0 validation error(s)\n"
        )
        rc, out, urls, fgt_json = self._run_mocked_main(
            console_lines=["[frame_graph_trace] " + json.dumps(rep)],
            log_text=log_text,
            extra_args=["--frame-graph-trace", "4", "--frames", "10", "--json"],
        )
        self.assertEqual(rc, 0)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
        self.assertEqual(qs["frames"], ["10"])
        self.assertEqual(qs["frameGraphTrace"], ["4"])
        data = json.loads(out)
        self.assertIn("frame_graph_trace", data)
        self.assertEqual(data["frame_graph_trace"], fgt_json)
        self.assertNotRegex(out, r"[A-Za-z]:[\\/]")

    def test_main_without_flag_has_zero_overhead_and_no_fgt_artifact(self) -> None:
        log_text = (
            "swapchain frame 0 (960x540 bgra8unorm): non-black 100/100 (100.00%), distinct 1\n"
            "RESULT: replayed 1 frame(s), 0 validation error(s)\n"
        )
        rc, out, urls, fgt_json = self._run_mocked_main(
            console_lines=[],
            log_text=log_text,
            extra_args=["--json"],
        )
        self.assertEqual(rc, 0)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
        self.assertNotIn("frameGraphTrace", qs)
        self.assertIsNone(fgt_json)
        data = json.loads(out)
        self.assertNotIn("frame_graph_trace", data)

    def test_main_warns_when_requested_trace_not_captured(self) -> None:
        log_text = (
            "swapchain frame 0 (960x540 bgra8unorm): non-black 100/100 (100.00%), distinct 1\n"
            "RESULT: replayed 1 frame(s), 0 validation error(s)\n"
        )
        rc, out, _urls, fgt_json = self._run_mocked_main(
            console_lines=[],
            log_text=log_text,
            extra_args=["--frame-graph-trace", "50", "--frames", "0"],
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(fgt_json)
        self.assertIn("FRAME_GRAPH_TRACE: no trace captured (requested present #50)", out)


class TestReplayHtmlFrameGraphTracerWiring(unittest.TestCase):
    def test_replay_html_loads_and_wires_frame_graph_tracer(self) -> None:
        html = (REPO_ROOT / "tools" / "replay" / "replay.html").read_text(encoding="utf-8")
        self.assertIn('<script src="/workers/frame_graph_tracer.js"></script>', html)
        self.assertIn("PlayGta6FrameGraphTracer", html)
        self.assertIn("installIfEnabled", html)
        self.assertIn("frameGraphTrace", html)
        self.assertIn("_lastFrameGraphTracePromise", html)
        self.assertIn("importScripts", html)

        # Ensure script tags are in valid load order (tracer loaded after wgpu_worker.js)
        idx_worker = html.index('/workers/wgpu_worker.js')
        idx_tracer = html.index('/workers/frame_graph_tracer.js')
        self.assertLess(idx_worker, idx_tracer)

    @unittest.skipUnless(shutil.which("node"), "node executable not available")
    def test_replay_html_inline_scripts_valid_and_runtime_wiring_works(self) -> None:
        html = (REPO_ROOT / "tools" / "replay" / "replay.html").read_text(encoding="utf-8")
        inline_scripts = re.findall(r"<script>\s*(.*?)\s*</script>", html, flags=re.DOTALL)
        self.assertGreaterEqual(len(inline_scripts), 2)

        # Syntax-check every inline script block using `node --check`.
        with tempfile.TemporaryDirectory() as td:
            for idx, body in enumerate(inline_scripts):
                js_path = Path(td) / f"inline_{idx}.js"
                js_path.write_text(body, encoding="utf-8")
                chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, f"inline script #{idx} failed node --check: {chk.stderr}")

        # Run the actual replay.html inline app script against the real web/workers/wgpu_worker.js
        # and web/workers/frame_graph_tracer.js in a Node VM (both with and without ?frameGraphTrace=2).
        harness = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const repoRoot = process.argv[1];
const workersDir = path.join(repoRoot, 'web', 'workers');
const html = fs.readFileSync(path.join(repoRoot, 'tools', 'replay', 'replay.html'), 'utf8');
const scripts = [...html.matchAll(/<script>\s*([\s\S]*?)\s*<\/script>/g)].map((m) => m[1]);
const appScript = scripts[scripts.length - 1];

function makeSyntheticTrace() {
  const pkt = (op, payload = Buffer.alloc(0)) => {
    const h = Buffer.alloc(8 + payload.length);
    h.writeUInt16LE(op, 0);
    h.writeUInt16LE(0, 2);
    h.writeUInt32LE(payload.length, 4);
    payload.copy(h, 8);
    return h;
  };
  const clear = Buffer.alloc(16);
  clear.writeFloatLE(0.0, 0);
  clear.writeFloatLE(0.5, 4);
  clear.writeFloatLE(1.0, 8);
  clear.writeFloatLE(1.0, 12);
  const parts = [];
  for (let i = 0; i < 3; i += 1) {
    parts.push(pkt(1), pkt(2, clear), pkt(7));
  }
  const buf = Buffer.concat(parts);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function makeEmptyWgpk() {
  const b = Buffer.alloc(16);
  b.write('WGPK', 0, 'ascii');
  b.writeUInt32LE(1, 4);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

async function runReplay(search) {
  const loaded = new Set();
  const consoleLines = [];
  let logText = '';
  const swapTex = {
    width: 16, height: 16, format: 'bgra8unorm', usage: 0x11, dimension: '2d', sampleCount: 1,
    createView() { return { texture: swapTex }; },
  };
  const device = {
    features: new Set(),
    lost: new Promise(() => {}),
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
    createBuffer(desc) {
      const backing = new ArrayBuffer(desc.size);
      const u8 = new Uint8Array(backing);
      // Fill with non-zero cyan BGRA pixels so swapchain probe sees non-zero luma
      for (let i = 0; i + 3 < u8.length; i += 4) { u8[i] = 255; u8[i + 1] = 128; u8[i + 2] = 0; u8[i + 3] = 255; }
      return {
        size: desc.size, usage: desc.usage, destroyed: false,
        mapAsync: async () => {},
        getMappedRange: (off = 0, len = desc.size) => backing.slice(off, off + len),
        unmap() {},
        destroy() { this.destroyed = true; },
      };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
            setViewport() {}, setScissorRect() {}, setBlendConstant() {}, setStencilReference() {},
            draw() {}, drawIndexed() {}, drawIndirect() {}, drawIndexedIndirect() {}, end() {},
          };
        },
        beginComputePass() {
          return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
        },
        copyTextureToBuffer() {},
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish() { return {}; },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone: async () => {},
    },
  };
  const gpuCtx = {
    configure() {},
    getCurrentTexture() { return swapTex; },
  };
  const logEl = {
    get textContent() { return logText; },
    set textContent(v) { logText = v; },
  };
  let capturedProcessor = null;
  const ctx = {
    console: { log: (...a) => consoleLines.push(a.join(' ')), warn() {}, error() {}, info() {} },
    performance: { now: () => Date.now() },
    setTimeout, clearTimeout, setInterval, clearInterval,
    URL, URLSearchParams, TextDecoder, TextEncoder,
    ArrayBuffer, SharedArrayBuffer, DataView, Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, BigUint64Array,
    GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 },
    GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
    GPUMapMode: { READ: 1, WRITE: 2 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
    location: { origin: 'http://127.0.0.1:9999', search },
    navigator: {
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({ features: new Set(), requestDevice: async () => device }),
      },
    },
    document: {
      getElementById(id) {
        if (id === 'log') return logEl;
        if (id === 'c') return { getContext: () => gpuCtx };
        return null;
      },
      createElement() {
        return {
          width: 0, height: 0,
          getContext: () => ({ createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} }),
          toDataURL: () => 'data:image/png;base64,AA==',
        };
      },
    },
    fetch: async (url) => ({
      ok: true, status: 200,
      arrayBuffer: async () => (String(url).endsWith('.pack') ? makeEmptyWgpk() : makeSyntheticTrace()),
    }),
  };
  ctx.window = ctx;
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const u of urls) {
      const clean = String(u).replace(/^\.\//, '');
      if (loaded.has(clean)) continue;
      loaded.add(clean);
      const code = fs.readFileSync(path.join(workersDir, clean), 'utf8');
      vm.runInContext(code, ctx, { filename: clean });
    }
  };
  vm.createContext(ctx);
  for (const s of ['wgpu_worker.js', 'render_state_packets.js', 'texture_packets.js', 'frame_graph_tracer.js']) {
    ctx.importScripts('./' + s);
  }
  const OrigCtor = ctx.PlayGta6Wgpu.WgpuCommandProcessor;
  ctx.PlayGta6Wgpu = Object.assign({}, ctx.PlayGta6Wgpu, {
    WgpuCommandProcessor: function (...args) {
      capturedProcessor = new OrigCtor(...args);
      return capturedProcessor;
    },
  });
  vm.runInContext(appScript, ctx, { filename: 'replay.html' });
  const deadline = Date.now() + 10000;
  while (!logText.includes('RESULT:') && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 10));
  }
  return {
    logText,
    consoleLines,
    tracerAttached: Boolean(capturedProcessor && capturedProcessor._frameGraphTracer),
  };
}

(async () => {
  const off = await runReplay('?trace=t.pg6trace&pack=p.wgsl.pack&frames=2&thumbat=');
  const on = await runReplay('?trace=t.pg6trace&pack=p.wgsl.pack&frames=2&thumbat=&frameGraphTrace=2');
  process.stdout.write(JSON.stringify({ off, on }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run(["node", "-e", harness, str(REPO_ROOT)], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, f"node harness failed: {proc.stderr}")
        res = json.loads(proc.stdout)

        # Disabled path: zero tracer attached, zero [frame_graph_trace] output
        self.assertIn("RESULT: replayed 3 frame(s), 0 validation error(s)", res["off"]["logText"])
        self.assertFalse(res["off"]["tracerAttached"])
        self.assertIsNone(replay_capture.parse_frame_graph_trace_lines(res["off"]["consoleLines"]))
        self.assertIsNone(replay_capture.parse_frame_graph_trace_lines(res["off"]["logText"]))

        # Enabled path (?frameGraphTrace=2): emits valid [frame_graph_trace] report to console before RESULT:
        self.assertIn("RESULT: replayed 3 frame(s), 0 validation error(s)", res["on"]["logText"])
        parsed_console = replay_capture.parse_frame_graph_trace_lines(res["on"]["consoleLines"])
        self.assertIsInstance(parsed_console, dict)
        self.assertEqual(parsed_console["presentCount"], 2)
        self.assertGreaterEqual(parsed_console["passCount"], 1)
        self.assertIn("swapchain", parsed_console["swapchainTextureIds"])
        self.assertEqual(parsed_console, replay_capture.parse_frame_graph_trace_lines(res["on"]["logText"]))


if __name__ == "__main__":
    unittest.main()
