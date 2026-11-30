import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

const gpuTimerMod = require('../web/workers/gpu_timer.js');
const gpuRecorderMod = require('../web/workers/gpu_recorder.js');
const enumTablesMod = require('../web/workers/wgpu_enum_tables.js');
const wgslCompatMod = require('../web/workers/pipeline_wgsl_compat.js');
const fallbackRouterMod = require('../web/workers/shader_fallback_router.js');

function referencePercentiles(samples) {
  const arr = [];
  for (const v of samples) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      arr.push(v);
    }
  }
  if (arr.length === 0) {
    return { count: 0, avgMs: 0, minMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0 };
  }
  arr.sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) sum += arr[i];
  const pct = (f) => arr[Math.min(arr.length - 1, Math.max(0, Math.ceil(f * arr.length) - 1))];
  return {
    count: arr.length,
    avgMs: sum / arr.length,
    minMs: arr[0],
    p50Ms: pct(0.5),
    p95Ms: pct(0.95),
    p99Ms: pct(0.99),
    maxMs: arr[arr.length - 1],
  };
}

function buildPacket(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const out = new Uint8Array(8 + bytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, flags, true);
  dv.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function concatUint8(chunks) {
  let total = 0;
  for (let i = 0; i < chunks.length; i += 1) total += chunks[i].byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (let i = 0; i < chunks.length; i += 1) {
    out.set(chunks[i], off);
    off += chunks[i].byteLength;
  }
  return out;
}

function buildFrameBytes(drawCount, extraUnknownOpcode = null) {
  const { OPCODES } = gpuRecorderMod;
  const parts = [buildPacket(OPCODES.BEGIN_FRAME)];
  const clearPayload = new Uint8Array(16);
  parts.push(buildPacket(OPCODES.CLEAR_COLOR, clearPayload));
  const drawPayload = new Uint8Array(16);
  const dv = new DataView(drawPayload.buffer);
  for (let i = 0; i < drawCount; i += 1) {
    dv.setUint32(0, 3 + i, true);
    dv.setUint32(4, 1, true);
    parts.push(buildPacket(OPCODES.DRAW, drawPayload.slice()));
  }
  if (extraUnknownOpcode !== null) {
    parts.push(buildPacket(extraUnknownOpcode, new Uint8Array([1, 2, 3, 4])));
  }
  parts.push(buildPacket(OPCODES.PRESENT));
  return concatUint8(parts);
}

function createMockTimestampDevice() {
  let nextTimestamps = [];
  const device = {
    features: new Set(['timestamp-query']),
    createQuerySet(desc) {
      return {
        values: new BigUint64Array(desc.count),
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createBuffer(desc) {
      return {
        size: desc.size,
        usage: desc.usage,
        _storage: new ArrayBuffer(desc.size),
        mapState: 'unmapped',
        destroyed: false,
        async mapAsync() {
          if (this.destroyed) throw new Error('destroyed');
          this.mapState = 'mapped';
        },
        getMappedRange(offset = 0, size = this.size - offset) {
          return this._storage.slice(offset, offset + size);
        },
        unmap() {
          this.mapState = 'unmapped';
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createCommandEncoder() {
      return {
        resolveQuerySet(qs, firstQuery, queryCount, dst, dstOffset) {
          const dstView = new BigUint64Array(dst._storage, dstOffset, queryCount);
          for (let i = 0; i < queryCount; i += 1) {
            const v = i < nextTimestamps.length ? BigInt(nextTimestamps[i]) : 0n;
            qs.values[firstQuery + i] = v;
            dstView[i] = v;
          }
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          new Uint8Array(dst._storage, dstOff, size).set(
            new Uint8Array(src._storage, srcOff, size)
          );
        },
      };
    },
  };
  return {
    device,
    setTimestamps(arr) {
      nextTimestamps = arr;
    },
  };
}

// ============================================================================
// 1. GpuPassTimer & GpuTimeTable & computePercentiles
// ============================================================================

test('gpu_timer: computePercentiles exact parity across sizes, non-finite filtering, iterables, and reusable out', () => {
  const { computePercentiles } = gpuTimerMod;

  const sizes = [0, 1, 2, 3, 10, 24, 25, 48, 120, 500, 4500];
  for (const n of sizes) {
    const data = [];
    for (let i = 0; i < n; i += 1) {
      // Deterministic pseudo-random spread including negative/zero/fractional values.
      const v = ((i * 2654435761) >>> 0) % 10000 / 100 - 10;
      data.push(v);
    }
    if (n > 2) {
      data.splice(1, 0, NaN, Infinity, -Infinity);
    }
    const copyBefore = data.slice();
    const expected = referencePercentiles(data);
    const actual = computePercentiles(data);
    assert.deepEqual(data, copyBefore, 'computePercentiles must not mutate input');
    assert.equal(actual.count, expected.count);
    assert.ok(Math.abs(actual.avgMs - expected.avgMs) < 1e-12);
    assert.equal(actual.minMs, expected.minMs);
    assert.equal(actual.p50Ms, expected.p50Ms);
    assert.equal(actual.p95Ms, expected.p95Ms);
    assert.equal(actual.p99Ms, expected.p99Ms);
    assert.equal(actual.maxMs, expected.maxMs);

    const out = {};
    const returned = computePercentiles(data, out);
    assert.equal(returned, out);
    assert.deepEqual(out, actual);
  }

  // Iterable Set input (no .length)
  const sampleSet = new Set([9.5, 1.25, 4.0, NaN, 12.75, 2.5]);
  assert.deepEqual(computePercentiles(sampleSet), referencePercentiles(sampleSet));

  // Empty / null input with reusable out
  const emptyOut = { count: 99, avgMs: 99, minMs: 99, p50Ms: 99, p95Ms: 99, p99Ms: 99, maxMs: 99 };
  assert.equal(computePercentiles(null, emptyOut), emptyOut);
  assert.deepEqual(emptyOut, {
    count: 0,
    avgMs: 0,
    minMs: 0,
    p50Ms: 0,
    p95Ms: 0,
    p99Ms: 0,
    maxMs: 0,
  });
});

test('gpu_timer: steady-state GPU & CPU frame timing, partial/full window stats, GpuTimeTable, reset & destroy', async () => {
  const { GpuPassTimer, GpuTimeTable } = gpuTimerMod;

  // Verify GpuTimeTable per-kind BigInt keying (zero string key concat on steady-state hits)
  const table = new GpuTimeTable({ maxKeys: 4 });
  for (let i = 0; i < 200; i += 1) {
    table.record(0x123456789abcdef0n, 'render', 500_000);
    table.record(0x123456789abcdef0n, 'compute', 250_000);
    table.record(0xdeadbeefn, 'copy', 100_000);
  }
  assert.equal(table.tracked, 3);
  const top = table.top(3);
  assert.equal(top[0].hash, '0x123456789abcdef0');
  assert.equal(top[0].kind, 'render');
  assert.equal(top[0].passes, 200);
  assert.equal(top[0].total_ns, 100_000_000);
  assert.equal(top[1].kind, 'compute');
  assert.equal(top[2].hash, '0x00000000deadbeef');
  assert.equal(top[2].kind, 'copy');
  table.destroy();
  assert.equal(table.tracked, 0);
  assert.equal(table.available, false);

  // GPU mode: verify exact parity with and without onComplete listeners across partial & full history windows
  const env = createMockTimestampDevice();
  const timer = new GpuPassTimer({
    device: env.device,
    maxPassesPerFrame: 8,
    readbackSlots: 3,
    historySize: 32,
  });

  const frameOut = {};
  const statsOut = {};
  const catOut = {};
  const expectedRenderSamples = [];
  const expectedComputeSamples = [];

  for (let frame = 0; frame < 60; frame += 1) {
    timer.beginFrame();
    const enc = env.device.createCommandEncoder();
    const ts0 = timer.beginPass('shadow_pass', 'render', 0xaaaabbbbccccddddn);
    assert.ok(ts0);
    timer.endPass();
    const ts1 = timer.beginPass('cull_compute', 'compute', 0x1111222233334444n);
    assert.ok(ts1);
    timer.endPass();

    const rNs = (1_000_000 + ((frame * 37) % 10) * 200_000);
    const cNs = (500_000 + ((frame * 13) % 7) * 100_000);
    env.setTimestamps([10_000_000, 10_000_000 + rNs, 20_000_000, 20_000_000 + cNs]);
    assert.equal(timer.resolveFrame(enc), true);

    const res = await timer.collectCompletedReadback();
    assert.ok(res);
    assert.equal(res.passes.length, 2);
    assert.ok(Math.abs(res.passes[0].durationMs - rNs / 1e6) < 1e-9);
    assert.ok(Math.abs(res.passes[1].durationMs - cNs / 1e6) < 1e-9);

    expectedRenderSamples.push(rNs / 1e6);
    expectedComputeSamples.push(cNs / 1e6);
    if (expectedRenderSamples.length > 32) expectedRenderSamples.shift();
    if (expectedComputeSamples.length > 32) expectedComputeSamples.shift();

    // Check reusable out objects during both partial (<32) and full (==32) windows
    if (frame === 5 || frame === 28 || frame === 59) {
      assert.equal(timer.getFrameSummary(frameOut), frameOut);
      assert.equal(timer.getStats(statsOut), statsOut);
      assert.equal(timer.getCategoryStats(catOut), catOut);
      const refR = referencePercentiles(expectedRenderSamples);
      const refC = referencePercentiles(expectedComputeSamples);
      assert.ok(Math.abs(statsOut.passStats.shadow_pass.p50Ms - refR.p50Ms) < 1e-12);
      assert.ok(Math.abs(statsOut.passStats.shadow_pass.p95Ms - refR.p95Ms) < 1e-12);
      assert.ok(Math.abs(statsOut.passStats.cull_compute.p50Ms - refC.p50Ms) < 1e-12);
      assert.ok(Math.abs(catOut.render.p95FrameMs - refR.p95Ms) < 1e-12);
      assert.ok(Math.abs(catOut.compute.p95FrameMs - refC.p95Ms) < 1e-12);
    }
  }

  // Listener still receives full detailed payload when subscribed
  const events = [];
  const unsub = timer.onComplete((ev) => events.push(ev));
  timer.beginFrame();
  const enc = env.device.createCommandEncoder();
  timer.beginPass('shadow_pass', 'render', 0xaaaabbbbccccddddn);
  timer.endPass();
  env.setTimestamps([1_000_000, 3_500_000]);
  timer.resolveFrame(enc);
  await timer.collectCompletedReadback();
  assert.equal(events.length, 1);
  assert.equal(events[0].passes[0].hash, '0xaaaabbbbccccdddd');
  assert.equal(events[0].passes[0].kind, 'render');
  assert.equal(events[0].passes[0].durationNs, 2_500_000);
  unsub();

  timer.reset();
  assert.equal(timer.getStats(statsOut).resolvedFrames, 0);
  assert.deepEqual(statsOut.passStats, {});
  assert.equal(timer.gpuTimeTable.tracked, 0);

  timer.destroy();
  timer.destroy();
  assert.equal(timer.isDestroyed, true);
  assert.equal(timer.getPassTimestampWrites('after_destroy'), undefined);
});

// ============================================================================
// 2. GpuFrameRecorder & GpuTraceReplayer
// ============================================================================

test('gpu_recorder: steady-state zero-alloc spike recording, split chunks, unknown opcodes, reset & destroy', () => {
  const { GpuFrameRecorder, GpuTraceReplayer, OPCODES, getOpcodeName } = gpuRecorderMod;

  assert.equal(getOpcodeName(OPCODES.BEGIN_FRAME), 'BeginFrame');
  assert.equal(getOpcodeName(OPCODES.READBACK_TEXTURE), 'ReadbackTexture');
  assert.equal(getOpcodeName(999), 'Unknown(999)');
  assert.equal(getOpcodeName(-1), 'Unknown(-1)');

  const rec = new GpuFrameRecorder({ maxRecordedBytes: 64 * 1024 });
  rec.enableSpikeTrigger({ budgetMs: 33.333, maxSnapshots: 3 });

  const normalFrame = buildFrameBytes(12);
  const spikeFrameA = buildFrameBytes(20, 777);
  const spikeFrameB = buildFrameBytes(8);
  const chunkOut = {};
  const endOut = {};

  // 200 steady-state non-spiking frames with reusable out objects
  for (let f = 0; f < 200; f += 1) {
    rec.beginFrame();
    const rChunk = rec.recordChunk(normalFrame, chunkOut);
    assert.equal(rChunk, chunkOut);
    assert.equal(rChunk.packetsParsed, 15);
    const rEnd = rec.endFrame(16.5, endOut);
    assert.equal(rEnd, endOut);
    assert.equal(rEnd.spiked, false);
    assert.equal(rEnd.captured, false);
  }
  assert.equal(rec.getStats().frameCount, 0);
  assert.equal(rec.getStats().spikeSnapshotsCaptured, 0);

  // Split-chunk spike frame with unknown opcode (777) must be captured byte-exact
  rec.beginFrame();
  const split1 = spikeFrameA.subarray(0, 11);
  const split2 = spikeFrameA.subarray(11, 53);
  const split3 = spikeFrameA.subarray(53);
  rec.recordChunk(split1, chunkOut);
  rec.recordChunk(split2, chunkOut);
  rec.recordChunk(split3, chunkOut);
  const resA = rec.endFrame(48.25, endOut);
  assert.equal(resA, endOut);
  assert.equal(resA.spiked, true);
  assert.equal(resA.captured, true);
  assert.equal(resA.byteLength, spikeFrameA.byteLength);
  assert.equal(resA.packetCount, 24);
  assert.deepEqual(rec.exportTraceBytes(), spikeFrameA);

  const metaA = rec.exportMetadata();
  assert.equal(metaA.opcodeCounts.Draw, 20);
  assert.equal(metaA.opcodeCounts['Unknown(777)'], 1);
  assert.equal(metaA.opcodeCounts.BeginFrame, 1);
  assert.equal(metaA.opcodeCounts.Present, 1);

  // Second spike frame + eviction check
  rec.beginFrame();
  rec.recordChunk(spikeFrameB);
  const resB = rec.endFrame(41.0);
  assert.equal(resB.captured, true);
  assert.deepEqual(rec.exportTraceBytes(), concatUint8([spikeFrameA, spikeFrameB]));

  // Replay exported trace cleanly & verify reset/destroy on replayer
  const replayer = new GpuTraceReplayer();
  replayer.loadTrace(rec.exportTraceBytes());
  assert.equal(replayer.getFrameCount(), 2);
  let batches = 0;
  const replaySummary = replayer.replayAll({
    executeBatch(slice) {
      batches += 1;
      assert.ok(slice.byteLength > 0);
    },
  });
  assert.equal(replaySummary.ok, true);
  assert.equal(batches, 2);
  replayer.reset();
  assert.equal(replayer.getFrameCount(), 0);
  replayer.destroy();
  assert.equal(replayer.getSummary().loaded, false);

  // Reset & destroy on recorder release staging buffer and reset all state
  rec.reset();
  assert.equal(rec.getStats().frameCount, 0);
  assert.equal(rec.getStats().recordedBytes, 0);
  assert.equal(rec._spikeStagingBuf, null);

  rec.destroy();
  rec.destroy();
  assert.equal(rec.isRecording(), false);
  assert.equal(rec.isSpikeTriggerEnabled(), false);
  assert.equal(rec._spikeStagingBuf, null);
});

// ============================================================================
// 3. wgpu_enum_tables.js
// ============================================================================

test('wgpu_enum_tables: exact enum decode parity, canonical fast paths, and frozen constant results', () => {
  const {
    TEXTURE_FORMAT_NAMES,
    VERTEX_FORMAT_NAMES,
    BLEND_FACTOR_NAMES,
    BLEND_OPERATION_NAMES,
    COMPARE_FUNCTION_NAMES,
    STENCIL_OPERATION_NAMES,
    CULL_MODE_NAMES,
    FRONT_FACE_NAMES,
    PRIMITIVE_TOPOLOGY_NAMES,
    INDEX_FORMAT_NAMES,
    VERTEX_STEP_MODE_NAMES,
    LOAD_OP_NAMES,
    STORE_OP_NAMES,
    TEXTURE_ASPECT_NAMES,
    VIEW_DIMENSION_NAMES,
    TEXTURE_DIMENSION_NAMES,
    ADDRESS_MODE_NAMES,
    FILTER_MODE_NAMES,
    BUFFER_BINDING_TYPE_NAMES,
    SAMPLER_BINDING_TYPE_NAMES,
    TEXTURE_SAMPLE_TYPE_NAMES,
    STORAGE_TEXTURE_ACCESS_NAMES,
    decodeTextureFormat,
    decodeVertexFormat,
    decodeBlendFactor,
    decodeBlendOperation,
    decodeCompareFunction,
    decodeStencilOperation,
    decodeCullMode,
    decodeFrontFace,
    decodePrimitiveTopology,
    decodeIndexFormat,
    decodeVertexStepMode,
    decodeLoadOp,
    decodeStoreOp,
    decodeTextureAspect,
    decodeViewDimension,
    decodeTextureDimension,
    decodeAddressMode,
    decodeFilterMode,
    decodeBufferBindingType,
    decodeSamplerBindingType,
    decodeTextureSampleType,
    decodeStorageTextureAccess,
    getSrgbSiblingFormat,
    isViewFormatCompatible,
    resolveCompatibleViewFormats,
    isIntegerTextureFormat,
    isBlendableTextureFormat,
    resolveStorageTextureFormat,
    isStorageBindingSupported,
    isRenderAttachmentSupported,
    isMultisampleSupported,
    resolveTextureSampleType,
    isStorageAccessCompatible,
  } = enumTablesMod;

  const decoderCases = [
    [decodeTextureFormat, TEXTURE_FORMAT_NAMES, true],
    [decodeVertexFormat, VERTEX_FORMAT_NAMES, true],
    [decodeBlendFactor, BLEND_FACTOR_NAMES, false],
    [decodeBlendOperation, BLEND_OPERATION_NAMES, false],
    [decodeCompareFunction, COMPARE_FUNCTION_NAMES, true],
    [decodeStencilOperation, STENCIL_OPERATION_NAMES, false],
    [decodeCullMode, CULL_MODE_NAMES, false],
    [decodeFrontFace, FRONT_FACE_NAMES, false],
    [decodePrimitiveTopology, PRIMITIVE_TOPOLOGY_NAMES, false],
    [decodeIndexFormat, INDEX_FORMAT_NAMES, true],
    [decodeVertexStepMode, VERTEX_STEP_MODE_NAMES, false],
    [decodeLoadOp, LOAD_OP_NAMES, true],
    [decodeStoreOp, STORE_OP_NAMES, true],
    [decodeTextureAspect, TEXTURE_ASPECT_NAMES, false],
    [decodeViewDimension, VIEW_DIMENSION_NAMES, true],
    [decodeTextureDimension, TEXTURE_DIMENSION_NAMES, false],
    [decodeAddressMode, ADDRESS_MODE_NAMES, false],
    [decodeFilterMode, FILTER_MODE_NAMES, false],
    [decodeBufferBindingType, BUFFER_BINDING_TYPE_NAMES, false],
    [decodeSamplerBindingType, SAMPLER_BINDING_TYPE_NAMES, false],
    [decodeTextureSampleType, TEXTURE_SAMPLE_TYPE_NAMES, false],
    [decodeStorageTextureAccess, STORAGE_TEXTURE_ACCESS_NAMES, false],
  ];

  for (const [fn, table, rejectZero] of decoderCases) {
    for (let i = 0; i < table.length; i += 1) {
      const expected = rejectZero && i === 0 ? undefined : table[i];
      assert.equal(fn(i), expected);
    }
    for (const bad of [-1, table.length, 1.5, NaN, Infinity, -Infinity, '1', null, undefined, 0x100000001]) {
      assert.equal(fn(bad), undefined);
    }
  }

  // Canonical lowercase vs mixed-case/trimmed parity across all format queries
  const bareDevice = { features: new Set() };
  const richDevice = {
    features: new Set([
      'float32-blendable',
      'float32-filterable',
      'rg11b10ufloat-renderable',
      'bgra8unorm-storage',
      'texture-formats-tier1',
      'texture-formats-tier2',
    ]),
  };

  for (let i = 1; i < TEXTURE_FORMAT_NAMES.length; i += 1) {
    const fmt = TEXTURE_FORMAT_NAMES[i];
    const upper = `  ${fmt.toUpperCase()}  `;
    assert.equal(getSrgbSiblingFormat(fmt), getSrgbSiblingFormat(upper));
    assert.equal(isIntegerTextureFormat(fmt), isIntegerTextureFormat(upper));
    assert.equal(isBlendableTextureFormat(fmt, bareDevice), isBlendableTextureFormat(upper, bareDevice));
    assert.equal(isBlendableTextureFormat(fmt, richDevice), isBlendableTextureFormat(upper, richDevice));
    assert.equal(
      isStorageAccessCompatible(fmt, 'read-write', bareDevice),
      isStorageAccessCompatible(upper, 'read-write', bareDevice)
    );
    assert.equal(
      isStorageAccessCompatible(fmt, 'read-write', richDevice),
      isStorageAccessCompatible(upper, 'read-write', richDevice)
    );
    assert.equal(isViewFormatCompatible(fmt, upper), true);
    assert.deepEqual(
      resolveStorageTextureFormat(fmt, bareDevice),
      resolveStorageTextureFormat(upper, bareDevice)
    );
    assert.deepEqual(
      resolveStorageTextureFormat(fmt, richDevice),
      resolveStorageTextureFormat(upper, richDevice)
    );
    assert.equal(
      isStorageBindingSupported(fmt, bareDevice),
      isStorageBindingSupported(upper, bareDevice)
    );
  }

  // Frozen singleton reuse for zero-alloc common cases
  const empty1 = resolveCompatibleViewFormats('rgba16float', []);
  const empty2 = resolveCompatibleViewFormats('r32float', null);
  assert.equal(empty1, empty2);
  assert.ok(Object.isFrozen(empty1));
  assert.deepEqual(empty1, { viewFormats: [], dropped: [] });

  const sib1 = resolveCompatibleViewFormats('rgba8unorm', null);
  const sib2 = resolveCompatibleViewFormats('rgba8unorm', []);
  assert.equal(sib1, sib2);
  assert.deepEqual(sib1, { viewFormats: ['rgba8unorm-srgb'], dropped: [] });

  const stor1 = resolveStorageTextureFormat('rgba8unorm', bareDevice, { resolveStorageCompatibleFormat: null });
  const stor2 = resolveStorageTextureFormat('rgba8unorm', bareDevice, { resolveStorageCompatibleFormat: null });
  assert.equal(stor1, stor2);
  assert.ok(Object.isFrozen(stor1));

  // Render attachment, multisample, and sampleType fast paths
  assert.equal(isRenderAttachmentSupported('rgba8unorm', bareDevice), true);
  assert.equal(isRenderAttachmentSupported('bc1-rgba-unorm', bareDevice), false);
  assert.equal(isRenderAttachmentSupported('rg11b10ufloat', bareDevice), false);
  assert.equal(isRenderAttachmentSupported('rg11b10ufloat', richDevice), true);
  assert.equal(isMultisampleSupported('rgba8unorm', bareDevice), true);
  assert.equal(isMultisampleSupported('rgba32float', bareDevice), false);
  assert.equal(resolveTextureSampleType('rgba8unorm', bareDevice), 'float');
  assert.equal(resolveTextureSampleType('depth32float', bareDevice), 'depth');
  assert.equal(resolveTextureSampleType('r32uint', bareDevice), 'uint');
  assert.equal(resolveTextureSampleType('r32sint', bareDevice), 'sint');
  assert.equal(resolveTextureSampleType('rgba32float', bareDevice), 'unfilterable-float');
  assert.equal(resolveTextureSampleType('rgba32float', richDevice), 'float');
});

// ============================================================================
// 4. pipeline_wgsl_compat.js
// ============================================================================

test('pipeline_wgsl_compat: fast paths, patching/remap parity, bounded parse LRU, and clean reset/destroy', () => {
  const {
    parseInterstageInterface,
    patchInterstageWgsl,
    remapPsInputLocationsWgsl,
    resetCompatCaches,
    reset,
    destroy,
  } = wgslCompatMod;

  resetCompatCaches();

  // 1) No-@location fast path returns patched: false cleanly
  const depthOnlyVs = '@vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const emptyPs = '@fragment fn fs_main() {}';
  const fastNoLoc = patchInterstageWgsl(depthOnlyVs, emptyPs);
  assert.equal(fastNoLoc.patched, false);
  assert.equal(fastNoLoc.vsCode, depthOnlyVs);
  assert.equal(fastNoLoc.psCode, emptyPs);
  assert.equal(fastNoLoc.analysis.compatible, true);

  // 2) Stage-attribute absence fast path returns null
  assert.equal(parseInterstageInterface(emptyPs, 'vertex'), null);
  assert.equal(parseInterstageInterface(depthOnlyVs, 'fragment'), null);

  // 3) No-@location remapPsInputLocationsWgsl fast path
  const noLocRemap = remapPsInputLocationsWgsl(emptyPs, [{ psLocation: 0, vsLocation: 1 }]);
  assert.equal(noLocRemap.patched, false);
  assert.equal(noLocRemap.psCode, emptyPs);

  // 4) Complex WGSL with comments, flat interpolation mismatch, missing location, and SPI remap
  const vsSrc = `
    // Leading comment with struct Fake { @location(9) x: f32 }
    /* nested /* block */ comment */
    struct VsOut {
      @builtin(position) pos: vec4<f32>,
      @location(0) color: vec4<f32>,
      @location(1) uv: vec2<f32>,
    };
    @vertex
    fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
      var out: VsOut;
      out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
      return out;
    }
  `;
  const psSrc = `
    struct FsIn {
      @location(0) uv: vec2<f32>,
      @location(2) @interpolate(flat) flags: vec4<u32>,
    };
    @fragment
    fn fs_main(inp: FsIn) -> @location(0) vec4<f32> {
      return vec4<f32>(inp.uv, f32(inp.flags.x), 1.0);
    }
  `;
  const combined = patchInterstageWgsl(vsSrc, psSrc, {
    vsOutputs: [
      { semantic_reg: 0, location: 0 },
      { semantic_reg: 5, location: 1 },
    ],
    psInputs: [
      { semantic_reg: 5, location: 0, mask: 0x3 },
      { semantic_reg: 9, location: 2, mask: 0xf },
    ],
  });
  assert.equal(combined.patched, true);
  assert.equal(combined.patchedStage, 'both');
  assert.equal(combined.locationRemapFixes, 1);
  assert.equal(combined.missingLocationFixes, 1);
  assert.ok(combined.psCode.includes('@location(1) uv: vec2<f32>'));
  assert.ok(combined.vsCode.includes('@location(2) @interpolate(flat)'));
  assert.ok(combined.vsCode.includes('vec4<u32>'));

  // 5) Repeat parse hits bounded LRU cleanly; >100 unique shaders never grow unbounded; >16 KiB skipped
  const iface1 = parseInterstageInterface(vsSrc, 'vertex');
  const iface2 = parseInterstageInterface(vsSrc, 'vertex');
  assert.equal(iface1, iface2);
  for (let i = 0; i < 100; i += 1) {
    const s = `struct V${i} { @builtin(position) p: vec4<f32>, @location(0) a: vec4<f32>, }; @vertex fn vs_main() -> V${i} { var o: V${i}; return o; }`;
    const parsed = parseInterstageInterface(s, 'vertex');
    assert.ok(parsed && parsed.locations.has(0));
  }
  const hugePadding = ' '.repeat(20000);
  const hugeVs = `${vsSrc}\n// ${hugePadding}`;
  const huge1 = parseInterstageInterface(hugeVs, 'vertex');
  const huge2 = parseInterstageInterface(hugeVs, 'vertex');
  assert.ok(huge1 && huge2);
  assert.notEqual(huge1, huge2, 'large >16 KiB WGSL must not be strongly pinned in small parse LRU');

  reset();
  destroy();
  const ifaceAfterReset = parseInterstageInterface(vsSrc, 'vertex');
  assert.notEqual(ifaceAfterReset, iface1);
});

// ============================================================================
// 5. shader_fallback_router.js
// ============================================================================

test('shader_fallback_router: fast paths, bounded interstage VS LRU, fallback hash cache, and reset/destroy', () => {
  const {
    ShaderFallbackRouter,
    normalizeFallbackProfile,
    normalizeStage,
    normalizeMissingReason,
    sanitizeCompileFailureReason,
    normalizeShaderHash,
    buildInterstageFallbackVertexWgsl,
    resetFallbackCaches,
  } = fallbackRouterMod;

  // Canonical vs mixed-case normalization parity
  assert.equal(normalizeFallbackProfile('splash_rect_24b'), 'splash_rect_24b');
  assert.equal(normalizeFallbackProfile('  SPLASH-RECT-24B  '), 'splash_rect_24b');
  assert.equal(normalizeStage('vertex'), 'vertex');
  assert.equal(normalizeStage('  PS '), 'fragment');
  assert.equal(normalizeMissingReason('not_in_pack'), 'not_in_pack');
  assert.equal(normalizeMissingReason('  Pack-Miss '), 'not_in_pack');
  assert.equal(sanitizeCompileFailureReason('tint_validation_failed'), 'tint_validation_failed');
  assert.equal(sanitizeCompileFailureReason('  Tint-Validation-Failed '), 'tint_validation_failed');
  assert.equal(normalizeShaderHash('0x00000000000000ff'), 0xffn);
  assert.equal(normalizeShaderHash('  00000000000000ff '), 0xffn);

  // buildInterstageFallbackVertexWgsl fast path (no @location in PS) + bounded LRU
  resetFallbackCaches();
  const noLocPs = '@fragment fn fs_main() {}';
  const vsEmptyA = buildInterstageFallbackVertexWgsl({ psWgsl: noLocPs });
  const vsEmptyB = buildInterstageFallbackVertexWgsl({ psWgsl: noLocPs });
  assert.equal(vsEmptyA, vsEmptyB);
  assert.ok(!vsEmptyA.includes('@location('));

  // Exercise >140 distinct signatures to confirm LRU eviction stays bounded and deterministic
  for (let i = 0; i < 140; i += 1) {
    const loc = i % 16;
    const type = i % 2 === 0 ? 'vec4<f32>' : 'vec4<u32>';
    const ep = `vs_${i}`;
    const wgsl = buildInterstageFallbackVertexWgsl({
      entryPoint: ep,
      locations: [{ location: loc, type }],
    });
    assert.ok(wgsl.includes(`fn ${ep}(`));
    assert.ok(wgsl.includes(`@location(${loc})`));
  }

  // Fallback hash cache & router destroy()
  const pack = new Map([
    [0xaaa1n, '@vertex fn vs_fb() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'],
    [0xbbb2n, '@vertex fn vs_real() -> @builtin(position) vec4<f32> { return vec4<f32>(1.0); }'],
  ]);
  const router = new ShaderFallbackRouter({
    packLoader: pack,
    fallbackHashes: { vertex: '0xaaa1' },
  });

  const hitReal = router.resolve(0xbbb2n, 'vertex');
  assert.equal(hitReal.source, 'pack');
  const hitFb = router.resolve(0xccc3n, 'vertex');
  assert.equal(hitFb.source, 'fallback');
  assert.equal(hitFb.resolvedHash, '0x000000000000aaa1');
  // Repeat hits hit fast path cleanly
  assert.equal(router.resolve(0xccc3n, 'vertex'), hitFb);
  assert.equal(router.getResolveCacheStats().hits, 1);

  router.setFallbackHashes({ vertex: '0x0000000000009999' });
  const hitBuiltin = router.resolve(0xccc3n, 'vertex');
  assert.equal(hitBuiltin.source, 'builtin');

  router.destroy();
  router.destroy();
  assert.equal(router.getStats().totalLookups, 0);
  assert.equal(router.getResolveCacheStats().entries, 0);
  assert.equal(router.hasRealShader(0xbbb2n, 'vertex'), false);
});

// ============================================================================
// 6. Classic Web Worker VM (importScripts) + Node CJS dual compatibility
// ============================================================================

test('classic Web Worker importScripts VM dual compatibility & clean reload with zero lexical leaks', () => {
  const modules = [
    { file: 'web/workers/gpu_timer.js', globalName: 'PlayGta6GpuTimer' },
    { file: 'web/workers/gpu_recorder.js', globalName: 'PlayGta6GpuRecorder' },
    { file: 'web/workers/wgpu_enum_tables.js', globalName: 'PlayGta6WgpuEnumTables' },
    { file: 'web/workers/pipeline_wgsl_compat.js', globalName: 'PlayGta6PipelineWgslCompat' },
    { file: 'web/workers/shader_fallback_router.js', globalName: 'PlayGta6ShaderFallbackRouter' },
  ];

  const sandbox = {
    console,
    performance,
    TextEncoder,
    TextDecoder,
    BigInt,
    BigUint64Array,
    Float64Array,
    Int32Array,
    Uint32Array,
    Uint8Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  const initialKeys = new Set(Object.keys(ctx));
  const expectedGlobals = new Set(modules.map((m) => m.globalName));

  // Load every module twice into the same classic Worker context (reload safety / zero top-level const/let leaks)
  for (let pass = 0; pass < 2; pass += 1) {
    for (const m of modules) {
      const fullPath = path.join(REPO_ROOT, m.file);
      const source = fs.readFileSync(fullPath, 'utf-8');
      assert.doesNotMatch(
        source,
        /^\s*(?:import|export)\s/m,
        `${m.file} must not contain ES module syntax`
      );
      vm.runInContext(source, ctx, { filename: m.file });
      assert.ok(ctx[m.globalName], `${m.globalName} must attach to globalThis in classic worker VM`);
    }
  }

  for (const key of Object.keys(ctx)) {
    if (!initialKeys.has(key)) {
      assert.ok(expectedGlobals.has(key), `unexpected global leak in classic worker VM: ${key}`);
    }
  }

  // Smoke-execute each module inside the classic Worker VM
  const vmResult = vm.runInContext(
    `(() => {
      const timer = new PlayGta6GpuTimer.GpuPassTimer({});
      timer.beginFrame();
      timer.beginPass('vm_pass', 'render');
      timer.endPass();
      timer.endFrame();
      const tStats = timer.getFrameSummary({});
      timer.destroy();

      const rec = new PlayGta6GpuRecorder.GpuFrameRecorder();
      rec.enableSpikeTrigger({ budgetMs: 33.333, maxSnapshots: 2 });
      rec.beginFrame();
      const eRes = rec.endFrame(10.0, {});
      rec.destroy();

      const fmt = PlayGta6WgpuEnumTables.decodeTextureFormat(22);
      const sib = PlayGta6WgpuEnumTables.getSrgbSiblingFormat(fmt);

      const patched = PlayGta6PipelineWgslCompat.patchInterstageWgsl(
        '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
        '@fragment fn fs_main() {}'
      );
      PlayGta6PipelineWgslCompat.resetCompatCaches();

      const router = new PlayGta6ShaderFallbackRouter.ShaderFallbackRouter();
      const resolved = router.resolve(0x1234n, 'vertex');
      router.destroy();

      return {
        timerResolved: tStats.resolvedFrames,
        recSpiked: eRes.spiked,
        fmt,
        sib,
        patched: patched.patched,
        routerSource: resolved.source,
      };
    })()`,
    ctx
  );

  assert.deepEqual({ ...vmResult }, {
    timerResolved: 1,
    recSpiked: false,
    fmt: 'rgba8unorm',
    sib: 'rgba8unorm-srgb',
    patched: false,
    routerSource: 'builtin',
  });
});
