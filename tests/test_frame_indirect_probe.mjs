// #2419: unit tests for opt-in frame_indirect_probe.js (indirect dispatch/draw args + ms_out readback).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const require = createRequire(import.meta.url);
const MODULE_PATH = path.resolve(__dirname, '../web/workers/frame_indirect_probe.js');
const indirectMod = require('../web/workers/frame_indirect_probe.js');
const visualMod = require('../web/workers/frame_visual_probe.js');

const COPY_SRC = 0x0004;
const COPY_DST = 0x0008;
const MAP_READ = 0x0001;

function makeMockDevice(backingMap) {
  const copies = [];
  let destroyedCount = 0;
  return {
    copies,
    get destroyedCount() {
      return destroyedCount;
    },
    pushErrorScope() {},
    popErrorScope() {
      return Promise.resolve(null);
    },
    createBuffer(desc) {
      const ab = new ArrayBuffer(desc.size);
      const buf = {
        size: desc.size,
        usage: desc.usage,
        label: desc.label || '',
        _ab: ab,
        _mapped: false,
        destroyed: false,
        mapAsync(mode) {
          assert.equal(mode, MAP_READ);
          this._mapped = true;
          return Promise.resolve();
        },
        getMappedRange(off = 0, len = desc.size) {
          assert.equal(this._mapped, true);
          return this._ab.slice(off, off + len);
        },
        unmap() {
          this._mapped = false;
        },
        destroy() {
          this.destroyed = true;
          destroyedCount += 1;
        },
      };
      backingMap.set(buf, ab);
      return buf;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copies.push({ src, srcOff, dst, dstOff, size });
          const srcAb = backingMap.get(src);
          const dstAb = backingMap.get(dst);
          assert.ok(srcAb && dstAb, 'both src and dst backing buffers must exist');
          new Uint8Array(dstAb, dstOff, size).set(new Uint8Array(srcAb, srcOff, size));
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      submit() {},
    },
  };
}

function makeGpuBuf(backingMap, words, usage = COPY_SRC | COPY_DST) {
  const ab = new ArrayBuffer(words.length * 4);
  new Uint32Array(ab).set(words);
  const buf = { size: ab.byteLength, usage, destroyed: false };
  backingMap.set(buf, ab);
  return buf;
}

test('UMD classic Web Worker load and idempotent double-load', () => {
  const src = readFileSync(MODULE_PATH, 'utf8');
  const sandbox = { console, Uint32Array, Float32Array, Uint8Array, Map, Set, WeakMap, ArrayBuffer, Promise };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(src, ctx, { filename: 'frame_indirect_probe.js' });
  const first = ctx.PlayGta6FrameIndirectProbe;
  assert.ok(first && typeof first.createFrameIndirectProbe === 'function');
  vm.runInContext(src, ctx, { filename: 'frame_indirect_probe.js' });
  assert.equal(ctx.PlayGta6FrameIndirectProbe, first, 'double-load must be idempotent');
});

test('captures dispatchIndirect, drawIndirect, drawIndexedIndirect, and ms_out cleanly', async () => {
  const backing = new Map();
  const device = makeMockDevice(backing);
  const logs = [];
  const probe = indirectMod.createFrameIndirectProbe({ logFn: (l) => logs.push(l) });

  // Indirect buffers: 1 non-zero dispatch (4,1,1), 1 zero dispatch (0,0,0), 1 drawIndirect (192,1,0,0), 1 drawIndexedIndirect (36,1,0,0,0)
  const indBuf = makeGpuBuf(backing, [
    4, 1, 1, 0,          // off 0: dispatchIndirect non-zero
    0, 0, 0, 0,          // off 16: dispatchIndirect zero
    192, 1, 0, 0,        // off 32: drawIndirect
    36, 1, 0, 0, 0,      // off 48: drawIndexedIndirect
  ]);
  const noCopySrcBuf = makeGpuBuf(backing, [1, 1, 1], COPY_DST); // missing COPY_SRC -> safely skipped

  // ms_out buffer: header0 = [3, 1, 0, 0], v0 = (0.5, -0.25, 0.75, 1.0), indexBase 260 = [0, 1, 2]
  const msWords = new Uint32Array(1024);
  msWords[0] = 3;
  msWords[1] = 1;
  const fView = new Float32Array(msWords.buffer);
  fView[4] = 0.5;
  fView[5] = -0.25;
  fView[6] = 0.75;
  fView[7] = 1.0;
  msWords[260] = 0;
  msWords[261] = 1;
  msWords[262] = 2;
  const msOutBuf = makeGpuBuf(backing, msWords);

  const processor = {
    _diagnosticsTracker: {
      _computePipelines: new Map([[101, { csHash: 0xb9f301eabf978fa8n }]]),
      _renderPipelines: new Map([
        [201, { vsHash: 0x1434c19ef5bf7762n, fsHash: 0x1122334455667788n }],
        [202, { vsHash: 0xaaaaaaaaaaaaaaaaaan, fsHash: 0xbbbbbbbbbbbbbbbbn }],
      ]),
    },
  };
  const psWithMsOut = {
    activeGroupDescs: [null, null, null, { entries: [{ binding: 0, buffer: msOutBuf, offset: 0, size: msOutBuf.size }] }],
  };

  probe.noteIndirectDispatch('dispatch', 101, null, 0, psWithMsOut, processor, 8, 1, 1);
  probe.noteIndirectDispatch('dispatchIndirect', 101, indBuf, 0, psWithMsOut, processor);
  probe.noteIndirectDispatch('dispatchIndirect', 101, indBuf, 16, psWithMsOut, processor);
  probe.noteIndirectDispatch('dispatchIndirect', 101, noCopySrcBuf, 0, psWithMsOut, processor);
  probe.noteIndirectDraw('drawIndirect', 201, indBuf, 32, psWithMsOut, processor);
  probe.noteIndirectDraw('drawIndexedIndirect', 202, indBuf, 48, null, processor);

  const res = await probe.captureFrameIndirect(device, { frameIndex: 42 });
  assert.ok(res);
  assert.equal(res.frameIndex, 42);
  assert.equal(res.counts.dispatchDirect, 1);
  assert.equal(res.counts.dispatchIndirect, 3);
  assert.equal(res.counts.drawIndirect, 1);
  assert.equal(res.counts.drawIndexedIndirect, 1);
  assert.equal(res.summary.nonZeroDispatchIndirect, 1);
  assert.equal(res.summary.zeroDispatchIndirect, 1);
  assert.equal(res.summary.nonZeroDrawIndirect, 1);
  assert.equal(res.summary.nonZeroDrawIndexedIndirect, 1);
  assert.equal(res.indirectSamples.length, 4, 'noCopySrcBuf must be skipped safely');
  assert.equal(res.indirectSamples[0].cs, '0xb9f301eabf978fa8');
  assert.deepEqual(res.indirectSamples[0].args, [4, 1, 1]);
  assert.equal(res.indirectSamples[2].vs, '0x1434c19ef5bf7762');
  assert.deepEqual(res.indirectSamples[2].args, [192, 1, 0, 0]);
  assert.equal(res.msOut.length, 1);
  assert.equal(res.msOut[0].stats.verts0, 3);
  assert.equal(res.msOut[0].stats.prims0, 1);
  assert.deepEqual(res.msOut[0].stats.v0, [0.5, -0.25, 0.75, 1]);
  assert.deepEqual(res.msOut[0].stats.indexProbes['260'].slice(0, 3), [0, 1, 2]);
  assert.equal(device.destroyedCount, 1, 'staging buffer must be destroyed after readback');
  assert.equal(logs.length, 1);
  assert.ok(logs[0].startsWith('[visual_probe_indirect] '));
});

test('createFrameVisualProbe integrates indirect probe when enabled and stays no-op when disabled', async () => {
  const disabled = visualMod.createFrameVisualProbe({ enabled: false });
  assert.equal(typeof disabled.noteIndirectDispatch, 'function');
  assert.equal(typeof disabled.captureFrameIndirect, 'function');
  assert.equal(await disabled.captureFrameIndirect(null, {}), null);

  const logs = [];
  const enabled = visualMod.createFrameVisualProbe({ enabled: true, logFn: (l) => logs.push(l) });
  const backing = new Map();
  const device = makeMockDevice(backing);
  const indBuf = makeGpuBuf(backing, [16, 1, 1]);
  enabled.noteIndirectDispatch('dispatchIndirect', 7, indBuf, 0, null, null);
  const out = await enabled.captureFrameIndirect(device, { frameIndex: 99 });
  assert.equal(out.summary.nonZeroDispatchIndirect, 1);
  assert.equal(logs.length, 1);
});

test('ring-wrap overwrite regression: dispatchIndirect snapshots [4,1,1] in-stream before clamp.ring offset 0 is overwritten with [393222,0,0]', async () => {
  const backing = new Map();
  const device = makeMockDevice(backing);
  const logs = [];
  const probe = indirectMod.createFrameIndirectProbe({ logFn: (l) => logs.push(l) });

  // Simulate clamp.ring buffer at offset 0 initially holding [4, 1, 1] for dispatchIndirect.
  const clampRing = makeGpuBuf(backing, [4, 1, 1, 0, 0, 0, 0, 0]);
  const enc = device.createCommandEncoder();
  let passReopened = 0;
  const activePass = { end() {} };
  const ps = { encoder: enc, activePass, activePassKind: 'compute' };
  const processor = {
    device,
    _passDispatch: {
      _reopenComputePassAround(_proc, _rsExt, between) {
        ps.activePass = null;
        ps.activePassKind = null;
        const ok = between(ps.encoder);
        assert.equal(ok, true, 'between callback must return true so compute pass always reopens');
        passReopened += 1;
        ps.activePass = { end() {} };
        ps.activePassKind = 'compute';
        return ps.activePass;
      },
    },
    _diagnosticsTracker: {
      _computePipelines: new Map([[101, { csHash: 0xb9f301eabf978fa8n }]]),
    },
  };

  // In-stream capture right before dispatchWorkgroupsIndirect.
  probe.noteIndirectDispatch('dispatchIndirect', 101, clampRing, 0, ps, processor);
  assert.equal(passReopened, 1, 'active compute pass must end and reopen around in-stream copy');

  // Simulate clamp.ring wrapping ~27+ times later in the frame and overwriting offset 0 with culled Draw args.
  new Uint32Array(backing.get(clampRing)).set([393222, 0, 0, 0]);

  const res = await probe.captureFrameIndirect(device, { frameIndex: 10 });
  assert.ok(res);
  assert.equal(res.indirectSamples.length, 1);
  assert.equal(res.indirectSamples[0].kind, 'dispatchIndirect');
  assert.equal(res.indirectSamples[0].offset, 0);
  assert.deepEqual(
    res.indirectSamples[0].args,
    [4, 1, 1],
    'probe must report in-stream [4,1,1] snapshot, NOT post-wrap [393222,0,0]'
  );
  assert.equal(res.summary.nonZeroDispatchIndirect, 1);
  assert.equal(res.summary.zeroDispatchIndirect, 0);

  // destroy() cleanly destroys probeCaptureBuf.
  const destroyedBefore = device.destroyedCount;
  probe.destroy();
  assert.equal(device.destroyedCount, destroyedBefore + 1, 'probeCaptureBuf must be destroyed on destroy()');
});

test('render-pass drawIndirect and drawIndexedIndirect flush in-stream snapshots before subsequent clamp.ring overwrite', async () => {
  const backing = new Map();
  const device = makeMockDevice(backing);
  const logs = [];
  const probe = indirectMod.createFrameIndirectProbe({ logFn: (l) => logs.push(l) });

  // clamp.ring holds drawIndirect [192, 1, 0, 0] at offset 0 and drawIndexedIndirect [36, 1, 0, 0, 0] at offset 32.
  const clampRing = makeGpuBuf(backing, [
    192, 1, 0, 0, 0, 0, 0, 0,
    36, 1, 0, 0, 0, 0, 0, 0,
  ]);
  const enc = device.createCommandEncoder();
  const ps = { encoder: enc, activePass: { end() {} }, activePassKind: 'render' };
  const processor = { device };

  probe.noteIndirectDraw('drawIndirect', 201, clampRing, 0, ps, processor);
  probe.noteIndirectDraw('drawIndexedIndirect', 202, clampRing, 32, ps, processor);

  // Render pass ends -> pending snapshots flush onto encoder BEFORE next compute pass overwrites clamp.ring.
  ps.activePass = null;
  ps.activePassKind = null;
  probe.noteIndirectDispatch('flushPendingCopies', 0, null, 0, ps, processor);

  // Subsequent indirect_clamp compute pass wraps and overwrites clamp.ring offsets 0 and 32 with garbage/zeros.
  new Uint32Array(backing.get(clampRing)).set([
    393222, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
  ]);

  const res = await probe.captureFrameIndirect(device, { frameIndex: 11 });
  assert.ok(res);
  assert.equal(res.indirectSamples.length, 2);
  assert.deepEqual(res.indirectSamples[0].args, [192, 1, 0, 0]);
  assert.deepEqual(res.indirectSamples[1].args, [36, 1, 0, 0, 0]);
  assert.equal(res.summary.nonZeroDrawIndirect, 1);
  assert.equal(res.summary.nonZeroDrawIndexedIndirect, 1);

  probe.destroy();
});

test('probeCaptureBuf enforces maxReads cap, allocates lazily, and cleans up on device.lost', async () => {
  const backing = new Map();
  let triggerLost;
  const device = makeMockDevice(backing);
  device.lost = new Promise((resolve) => {
    triggerLost = resolve;
  });

  const probe = indirectMod.createFrameIndirectProbe({ maxReads: 2, logFn: () => {} });
  const ring = makeGpuBuf(backing, [7, 1, 1, 0, 8, 1, 1, 0, 9, 1, 1, 0]);
  const enc = device.createCommandEncoder();
  const ps = { encoder: enc, activePass: null, activePassKind: null };
  const processor = { device };

  probe.noteIndirectDispatch('dispatchIndirect', 1, ring, 0, ps, processor);
  probe.noteIndirectDispatch('dispatchIndirect', 2, ring, 16, ps, processor);
  probe.noteIndirectDispatch('dispatchIndirect', 3, ring, 32, ps, processor); // past maxReads=2 -> ignored

  // Overwrite ring before Present.
  new Uint32Array(backing.get(ring)).fill(0);

  const res = await probe.captureFrameIndirect(device, { frameIndex: 12 });
  assert.equal(res.counts.dispatchIndirect, 3);
  assert.equal(res.indirectSamples.length, 2, 'must cap captured samples at maxReads=2');
  assert.deepEqual(res.indirectSamples[0].args, [7, 1, 1]);
  assert.deepEqual(res.indirectSamples[1].args, [8, 1, 1]);

  // Simulate device loss -> probeCaptureBuf destroyed cleanly.
  const destroyedBeforeLoss = device.destroyedCount;
  triggerLost({ reason: 'destroyed', message: 'mock device lost' });
  await Promise.resolve();
  assert.equal(device.destroyedCount, destroyedBeforeLoss + 1, 'probeCaptureBuf must be destroyed on device.lost');
});
