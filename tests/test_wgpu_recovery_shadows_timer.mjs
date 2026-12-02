import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const replayShadowsMod = require('../web/workers/wgpu_replay_shadows.js');
const deviceRecoveryMod = require('../web/workers/wgpu_device_recovery.js');
const frameBreakdownMod = require('../web/workers/wgpu_frame_breakdown.js');
const gpuTimerMod = require('../web/workers/gpu_timer.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const { WgpuReplayShadows, createWgpuReplayShadows } = replayShadowsMod;
const { WgpuDeviceRecovery, requestNegotiatedDevice } = deviceRecoveryMod;
const {
  FRAME_BREAKDOWN_PHASE,
  PASS_CMD_KIND,
  FrameBreakdownTracker,
  MemoryTimeline,
  ShaderQuarantine,
} = frameBreakdownMod;
const {
  DEFAULT_MAX_PASS_HISTORIES,
  GPU_TIME_SUPPORT,
  MAP_MODE,
  GpuPassTimer,
} = gpuTimerMod;
const { WgpuCommandProcessor, OPCODES, BUFFER_USAGE } = wgpuWorkerMod;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function createPacket(opcode, payloadBytes, fillFn) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (typeof fillFn === 'function') {
    fillFn(view, 8);
  }
  return new Uint8Array(buf);
}

function createBufferPacket(id, usage, size) {
  return createPacket(OPCODES.CREATE_BUFFER, 16, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, usage, true);
    v.setBigUint64(o + 8, BigInt(size), true);
  });
}

function writeBufferPacket(id, dstOffset, bytes) {
  return createPacket(OPCODES.WRITE_BUFFER, 16 + bytes.byteLength, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, dstOffset, true);
    v.setUint32(o + 8, bytes.byteLength, true);
    new Uint8Array(v.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function concatBytes(...chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function createMockWebGpuDevice({
  label = 'mock-dev',
  timestampQuery = true,
  deferMap = false,
  withLostPromise = true,
} = {}) {
  const querySets = [];
  const buffers = [];
  const textures = [];
  const pendingMaps = [];
  const writeBufferCalls = [];
  let resolveLost = null;
  let rejectLost = null;
  const lost = withLostPromise
    ? new Promise((resolve, reject) => {
        resolveLost = resolve;
        rejectLost = reject;
      })
    : undefined;

  let nextFrameTimestamps = [];

  const device = {
    label,
    features: new Set(timestampQuery ? ['timestamp-query'] : []),
    limits: {},
    ...(withLostPromise ? { lost } : {}),
    createQuerySet(desc) {
      const qs = {
        kind: 'GPUQuerySet',
        device: label,
        desc: { ...desc },
        values: new BigUint64Array(desc.count),
        destroyed: false,
        destroyCalls: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      querySets.push(qs);
      return qs;
    },
    createBuffer(desc) {
      const storage = new ArrayBuffer(desc.size);
      const buf = {
        kind: 'GPUBuffer',
        device: label,
        size: desc.size,
        usage: desc.usage,
        _storage: storage,
        mapState: 'unmapped',
        mapCalls: 0,
        unmapCalls: 0,
        getMappedRangeCalls: 0,
        destroyed: false,
        destroyCalls: 0,
        mapAsync(mode) {
          this.mapCalls += 1;
          if (mode !== MAP_MODE.READ) {
            return Promise.reject(new Error(`Unexpected map mode ${mode}`));
          }
          if (this.destroyed) {
            return Promise.reject(new Error('Cannot map destroyed buffer'));
          }
          if (this.mapState !== 'unmapped') {
            return Promise.reject(new Error(`Invalid mapState ${this.mapState}`));
          }
          this.mapState = 'pending';
          if (deferMap) {
            return new Promise((resolve, reject) => {
              pendingMaps.push({
                buffer: this,
                resolve: () => {
                  this.mapState = 'mapped';
                  resolve();
                },
                reject: (err) => {
                  this.mapState = 'unmapped';
                  reject(err);
                },
              });
            });
          }
          return Promise.resolve().then(() => {
            if (this.destroyed) {
              throw new Error('Buffer destroyed while mapping');
            }
            this.mapState = 'mapped';
          });
        },
        getMappedRange(offset = 0, size = this.size - offset) {
          this.getMappedRangeCalls += 1;
          if (this.destroyed) {
            throw new Error('getMappedRange called on destroyed buffer');
          }
          if (this.mapState !== 'mapped') {
            throw new Error(`getMappedRange called while mapState=${this.mapState}`);
          }
          return this._storage.slice(offset, offset + size);
        },
        unmap() {
          this.unmapCalls += 1;
          if (this.destroyed) {
            throw new Error('unmap called on destroyed buffer');
          }
          this.mapState = 'unmapped';
        },
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        device: label,
        desc,
        destroyed: false,
        createView: () => ({ kind: 'GPUTextureView' }),
        destroy() {
          this.destroyed = true;
        },
      };
      textures.push(tex);
      return tex;
    },
    createSampler: (desc) => ({ kind: 'GPUSampler', device: label, desc }),
    createShaderModule: (desc) => ({ kind: 'GPUShaderModule', device: label, code: desc.code }),
    createBindGroupLayout: (desc) => ({ kind: 'GPUBindGroupLayout', device: label, desc }),
    createPipelineLayout: (desc) => ({ kind: 'GPUPipelineLayout', device: label, desc }),
    createRenderPipeline: (desc) => ({
      kind: 'GPURenderPipeline',
      device: label,
      desc,
      getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
    }),
    createComputePipeline: (desc) => ({
      kind: 'GPUComputePipeline',
      device: label,
      desc,
      getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
    }),
    createBindGroup: (desc) => ({ kind: 'GPUBindGroup', device: label, desc }),
    createCommandEncoder() {
      return {
        beginRenderPass: () => ({
          setPipeline() {},
          setBindGroup() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          draw() {},
          drawIndexed() {},
          end() {},
        }),
        beginComputePass: () => ({
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups() {},
          end() {},
        }),
        resolveQuerySet(querySet, firstQuery, queryCount, destination, destinationOffset) {
          if (querySet.destroyed) {
            throw new Error('resolveQuerySet called with destroyed GPUQuerySet');
          }
          const dstView = new BigUint64Array(destination._storage, destinationOffset, queryCount);
          for (let i = 0; i < queryCount; i += 1) {
            const val = i < nextFrameTimestamps.length ? BigInt(nextFrameTimestamps[i]) : 0n;
            querySet.values[firstQuery + i] = val;
            dstView[i] = val;
          }
        },
        copyBufferToBuffer(source, sourceOffset, destination, destinationOffset, size) {
          if (source.destroyed || destination.destroyed) {
            throw new Error('copyBufferToBuffer called with destroyed GPUBuffer');
          }
          new Uint8Array(destination._storage, destinationOffset, size).set(
            new Uint8Array(source._storage, sourceOffset, size)
          );
        },
        copyBufferToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer(buf, dstOffset, data, dataOffset = 0, size) {
        const view = data instanceof Uint8Array ? data : new Uint8Array(data.buffer || data);
        const len = size === undefined ? view.byteLength - dataOffset : size;
        writeBufferCalls.push({
          buf,
          dstOffset,
          bytes: view.slice(dataOffset, dataOffset + len),
        });
      },
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    addEventListener() {},
    removeEventListener() {},
    destroy() {
      if (resolveLost) {
        resolveLost({ reason: 'destroyed', message: 'Intentional destroy' });
      }
    },
  };

  return {
    device,
    querySets,
    buffers,
    textures,
    pendingMaps,
    writeBufferCalls,
    setFrameTimestamps(ts) {
      nextFrameTimestamps = ts.slice();
    },
    lose(info = { reason: 'unknown', message: 'GPU device lost' }) {
      if (resolveLost) resolveLost(info);
    },
    rejectLost(err = new Error('lost rejected')) {
      if (rejectLost) rejectLost(err);
    },
  };
}

function createMockCtx() {
  return {
    configured: [],
    configure(cfg) {
      this.configured.push(cfg);
    },
    getCurrentTexture: () => ({
      width: 1280,
      height: 720,
      format: 'bgra8unorm',
      createView: () => ({ kind: 'GPUTextureView' }),
    }),
  };
}

async function collectUnhandledRejections(fn) {
  const rejections = [];
  const onUnhandled = (reason) => rejections.push(reason);
  process.on('unhandledRejection', onUnhandled);
  try {
    await fn();
    for (let i = 0; i < 6; i += 1) {
      await new Promise((r) => setImmediate(r));
    }
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
  return rejections;
}

// ===========================================================================
// 1. WgpuReplayShadows: bounded byte eviction, destroyResource, stale drops,
//    bounds validation, ArrayBuffer release on reset/destroy
// ===========================================================================

test('WgpuReplayShadows: strictly bounds total bytes across sustained 3D streaming & releases ArrayBuffers on destroyResource/reset', () => {
  const shadows = createWgpuReplayShadows({
    maxEntryBytes: 512,
    maxTotalBytes: 2048,
  });

  // Stream 200 dynamic buffers of 256 bytes each -> totalBytes must NEVER exceed 2048.
  const payload = new Uint8Array(256);
  for (let id = 1; id <= 200; id += 1) {
    payload.fill(id & 0xff);
    assert.equal(shadows.recordWrite(id, 0, payload, 256), true);
    assert.ok(
      shadows.totalBytes <= 2048,
      `totalBytes (${shadows.totalBytes}) exceeded maxTotalBytes (2048) at id=${id}`
    );
    assert.ok(shadows.size <= 8);
  }
  assert.equal(shadows.size, 8);
  assert.equal(shadows.totalBytes, 2048);
  assert.equal(shadows.evictions, 192);
  assert.deepEqual(Array.from(shadows.keys()), [193, 194, 195, 196, 197, 198, 199, 200]);

  // Grab reference to a stored entry and call destroyResource(id): backing ArrayBuffer ref must be nulled.
  const heldEntry = shadows.get(195);
  assert.ok(heldEntry && heldEntry.data instanceof Uint8Array);
  assert.equal(shadows.destroyResource(195), true);
  assert.equal(shadows.destroyResource(195), false);
  assert.equal(heldEntry.data, null, 'destroyResource must drop entry.data so ArrayBuffer can be GCd');
  assert.equal(heldEntry.dirtyEnd, 0);
  assert.equal(shadows.has(195), false);
  assert.equal(shadows.totalBytes, 2048 - 256);

  // Overwrite an existing buffer with smaller size -> shrinks immediately & updates accounting.
  assert.equal(shadows.recordWrite(200, 0, new Uint8Array([1, 2, 3, 4]), 64), true);
  assert.equal(shadows.get(200).data.byteLength, 64);
  assert.equal(shadows.totalBytes, 2048 - 256 - 192);

  // Oversized write to an EXISTING buffer ID drops the stale smaller shadow instead of keeping corrupt data.
  const heldExisting = shadows.get(200);
  assert.equal(shadows.recordWrite(200, 0, new Uint8Array(16), 1024), false);
  assert.equal(shadows.has(200), false, 'oversized write to existing ID must evict stale shadow');
  assert.equal(heldExisting.data, null);
  assert.equal(shadows.totalBytes, 2048 - 256 - 256);

  // Oversized implicit-size write to an existing buffer ID also drops the stale shadow.
  const held199 = shadows.get(199);
  assert.equal(shadows.recordWrite(199, 500, new Uint8Array(64)), false);
  assert.equal(shadows.has(199), false);
  assert.equal(held199.data, null);

  // reset() clears all entries, nulls backing ArrayBuffer refs, and keeps store usable.
  const held198 = shadows.get(198);
  const resetInfo = shadows.reset({ resetStats: true });
  assert.equal(resetInfo.clearedCount, 5);
  assert.equal(held198.data, null);
  assert.equal(shadows.size, 0);
  assert.equal(shadows.totalBytes, 0);
  assert.equal(shadows.getStats().evictions, 0);
  assert.equal(shadows.recordWrite(500, 0, new Uint8Array([9, 8, 7, 6]), 16), true);
  assert.equal(shadows.totalBytes, 16);

  // destroy() clears entries and turns subsequent writes into safe no-ops.
  const held500 = shadows.get(500);
  shadows.destroy();
  assert.equal(shadows.destroyed, true);
  assert.equal(held500.data, null);
  assert.equal(shadows.totalBytes, 0);
  assert.equal(shadows.recordWrite(501, 0, new Uint8Array([1, 2, 3, 4]), 16), false);
});

test('WgpuReplayShadows: recordWriteView rejects out-of-bounds/invalid slices without mutating LRU or throwing', () => {
  const shadows = new WgpuReplayShadows({
    maxEntryBytes: 64,
    maxTotalBytes: 64,
  });

  assert.equal(shadows.recordWrite(1, 0, new Uint8Array(64).fill(0x55), 64), true);
  assert.equal(shadows.totalBytes, 64);

  const srcBuf = new ArrayBuffer(16);
  // Out-of-bounds offset + length must return false WITHOUT evicting buffer 1 or throwing RangeError!
  assert.equal(shadows.recordWriteView(2, 0, 64, srcBuf, 12, 8), false);
  assert.equal(shadows.recordWriteView(2, 0, 64, srcBuf, -4, 4), false);
  assert.equal(shadows.recordWriteView(2, 0, 64, new ArrayBuffer(0), 0, 4), false);
  assert.equal(shadows.recordWriteView(Number.NaN, 0, 64, srcBuf, 0, 8), false);
  assert.equal(shadows.recordWrite(Number.NaN, 0, new Uint8Array(8), 64), false);

  assert.equal(shadows.has(1), true, 'invalid write must not evict live entry');
  assert.equal(shadows.has(2), false);
  assert.equal(shadows.totalBytes, 64);
  assert.equal(shadows.evictions, 0);
});

// ===========================================================================
// 2. WgpuDeviceRecovery: re-entrancy guards, unhandled rejection prevention,
//    async replay race safety across back-to-back device losses, stale cleanup
// ===========================================================================

test('WgpuDeviceRecovery: guards re-entrant beginDeviceRecovery and signalDeviceLost loops without stack overflow', () => {
  const recovery = new WgpuDeviceRecovery();
  const env = createMockWebGpuDevice({ label: 'dev-reentrant' });
  const proc = new WgpuCommandProcessor(env.device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
  });

  // Re-entrant beginDeviceRecovery must return false when already recovering.
  assert.equal(recovery.beginDeviceRecovery(proc), true);
  assert.equal(recovery.beginDeviceRecovery(proc), false);
  assert.equal(proc.isDeviceRecovering, true);
  recovery.endDeviceRecovery(proc, true);
  assert.equal(proc.isDeviceRecovering, false);

  // Listener that synchronously re-triggers signalDeviceLost must NOT infinitely recurse!
  let listenerCalls = 0;
  let reentrantResult = null;
  proc.setDeviceLossListener(() => {
    listenerCalls += 1;
    reentrantResult = recovery.signalDeviceLost(proc, 'nested-loss', 'reentrant-test');
  });

  assert.equal(recovery.signalDeviceLost(proc, 'primary-loss', 'test'), true);
  assert.equal(listenerCalls, 1, 'listener must fire once without synchronous recursion');
  assert.equal(reentrantResult, false, 'nested signalDeviceLost must be suppressed');
  assert.equal(proc.getDeviceLossStats().deviceLostCount, 1);

  proc.destroy();
});

test('WgpuDeviceRecovery: hookDeviceLost never produces unhandled rejections and drops stale device refs', async () => {
  const recovery = new WgpuDeviceRecovery();
  const env1 = createMockWebGpuDevice({ label: 'dev-throw-handler' });
  const env2 = createMockWebGpuDevice({ label: 'dev-no-lost', withLostPromise: false });
  const env3 = createMockWebGpuDevice({ label: 'dev-reject-lost' });

  const rejections = await collectUnhandledRejections(async () => {
    const fakeProc = {
      _destroyed: false,
      _deviceGeneration: 0,
      _deviceLostHookedDevice: null,
      device: env1.device,
      _handleDeviceLostInfo() {
        throw new Error('simulated handler failure');
      },
    };

    assert.equal(recovery.hookDeviceLost(fakeProc, env1.device), true);
    assert.strictEqual(fakeProc._deviceLostHookedDevice, env1.device);
    env1.lose({ reason: 'unknown', message: 'boom' });
    await Promise.resolve();

    // Switching to a device without `.lost` must clear the old hooked device reference.
    assert.equal(recovery.hookDeviceLost(fakeProc, env2.device), false);
    assert.strictEqual(fakeProc._deviceLostHookedDevice, null);

    // Rejected `device.lost` promise must not cause an unhandled rejection.
    fakeProc.device = env3.device;
    assert.equal(recovery.hookDeviceLost(fakeProc, env3.device), true);
    env3.rejectLost(new Error('lost promise rejected'));
    await Promise.resolve();
  });

  assert.deepEqual(rejections, [], 'hookDeviceLost must never leak unhandled promise rejections');
});

test('WgpuDeviceRecovery: back-to-back device losses during async replay do not skip or clobber newer recovery', async () => {
  const env1 = createMockWebGpuDevice({ label: 'dev-1' });
  const env2 = createMockWebGpuDevice({ label: 'dev-2' });
  const env3 = createMockWebGpuDevice({ label: 'dev-3' });

  const proc = new WgpuCommandProcessor(env1.device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    enablePassTimer: true,
    logger: null,
  });

  // Record 6 buffers + writes so chunkSize=2 yields across macrotasks.
  const packets = [];
  for (let id = 1; id <= 6; id += 1) {
    packets.push(createBufferPacket(id, BUFFER_USAGE.COPY_DST | BUFFER_USAGE.UNIFORM, 64));
    packets.push(writeBufferPacket(id, 0, new Uint8Array([id, id + 1, id + 2, id + 3])));
  }
  proc.executeCommandBuffer(concatBytes(...packets));
  assert.equal(proc.buffers.size, 6);
  assert.equal(proc.replayShadows.size, 6);

  // First recovery onto dev-2 starts async replay with chunkSize=2 (yields after first 2 buffers).
  assert.equal(proc.beginDeviceRecovery(), true);
  proc.rebindDevice(env2.device, createMockCtx(), { format: 'bgra8unorm' });
  // Stale dev-1 passTimer query set & buffers must have been destroyed during rebindDevice!
  assert.equal(env1.querySets.every((qs) => qs.destroyed), true);
  assert.equal(env1.buffers.every((b) => b.destroyed), true);

  const replay1Promise = proc.replayRecordedResourcesAsync({ chunkSize: 2 });
  assert.equal(proc._replayAsyncActive, true);

  // BEFORE replay1 finishes its setTimeout(0) yield, dev-2 is ALSO lost and we rebind onto dev-3!
  proc.endDeviceRecovery(false);
  assert.equal(proc.beginDeviceRecovery(), true);
  proc.rebindDevice(env3.device, createMockCtx(), { format: 'bgra8unorm' });

  const replay2Promise = proc.replayRecordedResourcesAsync({ chunkSize: 2 });
  const [res1, res2] = await Promise.all([replay1Promise, replay2Promise]);
  proc.endDeviceRecovery(true);

  assert.equal(res1.aborted, true, 'stale dev-2 async replay must abort cleanly');
  assert.equal(res2.aborted, false, 'newer dev-3 async replay must complete');
  assert.equal(res2.replayedResources, 6, 'all 6 buffers must be replayed on dev-3');
  assert.equal(res2.replayedBufferWrites, 6, 'all 6 shadow buffer writes must be replayed on dev-3');
  assert.equal(proc.buffers.size, 6);
  assert.equal(proc._replayAsyncActive, false);

  // Verify dev-3 received the recreated buffers & shadow writes.
  for (let id = 1; id <= 6; id += 1) {
    assert.equal(proc.buffers.get(id).device, 'dev-3');
  }

  proc.destroy();
});

test('WgpuDeviceRecovery: evictOldestReplayBindGroup skips stale keys and requestNegotiatedDevice falls back cleanly across missing optional features', async () => {
  const recovery = new WgpuDeviceRecovery();
  const env = createMockWebGpuDevice({ label: 'dev-bg-evict', timestampQuery: false });
  const proc = new WgpuCommandProcessor(env.device, createMockCtx(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
  });

  // Inject one stale key ahead of one live bindGroup entry in _replayBindGroupKeys.
  proc._replayBindGroupKeys.set(9001, 'bindGroup:9001'); // absent from _replayLog!
  const payload = new Uint8Array(32);
  proc._replayLog.set('bindGroup:9002', { kind: 'bindGroup', id: 9002, opcode: 15, phase: 5, payload });
  proc._replayBindGroupKeys.set(9002, 'bindGroup:9002');
  proc._replayLogBytes = 32;
  proc._replayBindGroupBytes = 32;

  const trimmed = recovery.trimReplayBindGroupsToBytes(proc, 0);
  assert.equal(trimmed.evictedCount, 1, 'must skip stale key 9001 and evict live bindGroup 9002');
  assert.equal(trimmed.remainingCount, 0);
  assert.equal(trimmed.remainingBytes, 0);
  assert.equal(proc._replayLog.has('bindGroup:9002'), false);
  proc.destroy();

  // requestNegotiatedDevice handles missing adapter cleanly.
  await assert.rejects(() => requestNegotiatedDevice(null), /adapter unavailable/i);

  // requestNegotiatedDevice falls back cleanly from features+limits -> features-only -> bare device.
  const calls = [];
  const fakeAdapter = {
    features: new Set(['texture-compression-bc']),
    limits: { maxColorAttachmentBytesPerSample: 64 },
    async requestDevice(desc) {
      calls.push(desc || null);
      if (desc && desc.requiredFeatures) {
        throw new Error('optional feature unavailable on this driver');
      }
      return {
        features: new Set(),
        limits: {},
      };
    },
  };
  const negotiated = await requestNegotiatedDevice(fakeAdapter);
  assert.ok(negotiated.device);
  assert.deepEqual(negotiated.enabledFeatures, []);
  assert.equal(calls.length, 3); // [features+limits, features-only, bare]
  assert.equal(calls[2], null);
});

// ===========================================================================
// 3. GpuPassTimer: optional timestamp-query fallback, device-lost destruction
//    & mapAsync safety, bounded pass history recycling
// ===========================================================================

test('GpuPassTimer: degrades strictly without timestamp-query and destroys querySet/readback buffers on device.lost without mapping destroyed buffers', async () => {
  // Part A: Device without timestamp-query -> exact CPU fallback, zero GPU query/buffer allocations.
  let clockMs = 100;
  const noTsEnv = createMockWebGpuDevice({ label: 'no-ts', timestampQuery: false });
  const cpuTimer = new GpuPassTimer({
    device: noTsEnv.device,
    now: () => clockMs,
  });
  assert.equal(cpuTimer.supported, false);
  assert.equal(cpuTimer.mode, 'cpu');
  assert.equal(noTsEnv.querySets.length, 0);
  assert.equal(noTsEnv.buffers.length, 0);
  assert.equal(cpuTimer.getGpuTimeStats().available, false);
  assert.equal(cpuTimer.getGpuTimeStats().support, GPU_TIME_SUPPORT.UNAVAILABLE);

  cpuTimer.beginFrame();
  assert.equal(cpuTimer.beginPass('shadow_pass', 'render'), undefined);
  clockMs += 4.25;
  assert.equal(cpuTimer.endPass(), 4.25);
  assert.equal(cpuTimer.endFrame(), true);
  assert.equal(cpuTimer.getPassStats('shadow_pass').lastMs, 4.25);
  assert.equal(await cpuTimer.collectCompletedReadback(), null);
  cpuTimer.destroy();

  // Part B: Supported device -> device.lost destroys querySet + resolveBuffer + readback buffers
  // and handles in-flight mapAsync resolving AFTER device.lost without calling getMappedRange/unmap on destroyed buffer!
  const env = createMockWebGpuDevice({ label: 'ts-dev', timestampQuery: true, deferMap: true });
  const timer = new GpuPassTimer({
    device: env.device,
    maxPassesPerFrame: 4,
    readbackSlots: 2,
  });
  assert.equal(timer.supported, true);
  assert.equal(env.querySets.length, 1);
  assert.equal(env.buffers.length, 3); // 1 resolve + 2 readback

  // Queue 2 frames: start mapping slot 0, keep slot 1 pending.
  timer.beginFrame();
  const ts1 = timer.beginPass('gbuffer', 'render');
  assert.ok(ts1 && ts1.querySet === env.querySets[0]);
  timer.endPass();
  env.setFrameTimestamps([1_000_000n, 4_000_000n]);
  assert.equal(timer.resolveFrame(env.device.createCommandEncoder()), true);

  timer.beginFrame();
  timer.beginPass('lighting', 'render');
  timer.endPass();
  env.setFrameTimestamps([1_000_000n, 5_000_000n]);
  assert.equal(timer.resolveFrame(env.device.createCommandEncoder()), true);

  const inFlightReadback = timer.collectCompletedReadback();
  assert.equal(env.pendingMaps.length, 1);

  const rejections = await collectUnhandledRejections(async () => {
    env.lose({ reason: 'unknown', message: 'TDR reset' });
    await env.device.lost;
    await Promise.resolve();

    // Every GPUQuerySet and GPUBuffer must be destroyed immediately on device.lost!
    assert.equal(timer.isDeviceLost, true);
    assert.equal(env.querySets[0].destroyed, true, 'GPUQuerySet must be destroyed on device.lost');
    for (const buf of env.buffers) {
      assert.equal(buf.destroyed, true, 'resolve/readback GPUBuffers must be destroyed on device.lost');
    }

    // Subsequent calls after device loss MUST NEVER hand out a destroyed GPUQuerySet or map a destroyed buffer.
    timer.beginFrame();
    assert.equal(timer.getPassTimestampWrites('after_loss'), undefined);
    assert.equal(timer.resolveFrame(env.device.createCommandEncoder()), false);
    assert.equal(await timer.collectCompletedReadback(), null);
    assert.deepEqual(await timer.flushReadbacks(), []);

    // Even if the in-flight mapAsync resolves AFTER device.lost, timer must NOT call getMappedRange or unmap on destroyed buffer!
    env.pendingMaps.shift().resolve();
    const res = await inFlightReadback;
    assert.equal(res, null);
  });

  assert.deepEqual(rejections, []);
  assert.equal(env.buffers[1].getMappedRangeCalls, 0, 'must never call getMappedRange on destroyed buffer');
  assert.equal(env.buffers[1].unmapCalls, 0, 'must never call unmap on destroyed buffer');

  // reset({ destroyGpuResources: true }) also destroys query sets & buffers cleanly on a live device.
  const envReset = createMockWebGpuDevice({ label: 'ts-reset', timestampQuery: true });
  const resetTimer = new GpuPassTimer({ device: envReset.device, maxPassesPerFrame: 2, readbackSlots: 2 });
  assert.equal(resetTimer.supported, true);
  resetTimer.reset({ destroyGpuResources: true });
  assert.equal(resetTimer.supported, false);
  assert.equal(envReset.querySets[0].destroyed, true);
  assert.equal(envReset.buffers.every((b) => b.destroyed), true);

  timer.destroy();
  resetTimer.destroy();
});

test('GpuPassTimer: bounds _passHistories to maxPassHistories by recycling pre-allocated Float64Arrays in-place', () => {
  assert.equal(DEFAULT_MAX_PASS_HISTORIES, 256);

  let clockMs = 0;
  const timer = new GpuPassTimer({
    device: null,
    maxPassesPerFrame: 8,
    historySize: 8,
    maxPassHistories: 4,
    now: () => clockMs,
  });

  // Record 50 distinct dynamic pass labels across 50 frames.
  for (let i = 1; i <= 50; i += 1) {
    timer.beginFrame();
    timer.beginPass(`dynamic_rt_pass_${i}`, 'render');
    clockMs += 1.0 + (i % 5);
    timer.endPass();
    timer.endFrame();
    assert.ok(
      timer._passHistories.size <= 4,
      `_passHistories exceeded maxPassHistories=4 (got ${timer._passHistories.size})`
    );
    assert.ok(
      timer._passEntries.length <= 4,
      `_passEntries exceeded maxPassHistories=4 (got ${timer._passEntries.length})`
    );
  }

  // Only the 4 most recent dynamic passes remain, with exact stats and zero leak.
  assert.equal(timer._passHistories.size, 4);
  assert.equal(timer.getPassStats('dynamic_rt_pass_1'), null);
  assert.ok(timer.getPassStats('dynamic_rt_pass_47'));
  assert.ok(timer.getPassStats('dynamic_rt_pass_50'));

  timer.destroy();
});

// ===========================================================================
// 4. FrameBreakdownTracker & MemoryTimeline: zero-alloc hot paths, prototype
//    safety, aborted frame cleanup, bounded rings
// ===========================================================================

test('FrameBreakdownTracker & MemoryTimeline: zero-alloc bounded rings, prototype safety, and aborted-frame reset', () => {
  const tracker = new FrameBreakdownTracker({ rollingWindowFrames: 8 });

  // Prototype keys and non-integer indices must be safely ignored without mutating typed arrays.
  tracker.beginFrame(10, 100);
  tracker.recordPhase('constructor', 5.0);
  tracker.recordPhase('toString', 5.0);
  tracker.recordPhase(1.5, 5.0);
  tracker.recordPassCmd('constructor', 2.0, 3);
  tracker.recordPassCmd('__proto__', 2.0, 3);
  tracker.recordPassCmd(0.5, 2.0, 3);
  tracker.recordPhase(FRAME_BREAKDOWN_PHASE.PASS_ENCODE, 4.0);
  tracker.recordPassCmd(PASS_CMD_KIND.DRAWS, 1.0, 0); // explicit 0 count stays 0!

  // Aborted frame (calling beginFrame again without endFrame) discards incomplete frame accumulators!
  tracker.beginFrame(11, 200);
  tracker.recordPhase(FRAME_BREAKDOWN_PHASE.PASS_ENCODE, 2.0);
  tracker.recordPassCmd(PASS_CMD_KIND.DRAWS, 0.5, 3);
  // Passing null frameIndex in endFrame uses beginFrame's frame index (11).
  tracker.endFrame(null, 202.0);

  let summary = tracker.getFrameBreakdownSummary();
  assert.equal(summary.frames, 1);
  assert.equal(summary.lastFrame.frame, 11);
  assert.equal(summary.lastFrame.passEncodeMs, 2);
  assert.equal(summary.lastFrame.draws, 3);

  // Verify pre-allocated backing TypedArray references never reallocate across 500 frames.
  const curRef = tracker._curPhases;
  const ringRef = tracker._ringTotalMs;
  const ringPhasesRef = tracker._ringPhases;
  for (let f = 12; f < 512; f += 1) {
    tracker.beginFrame(f, f * 16);
    tracker.recordPhase(FRAME_BREAKDOWN_PHASE.PACKET_DECODE, 0.25);
    tracker.recordPhase(FRAME_BREAKDOWN_PHASE.PASS_ENCODE, (f % 10) + 0.5);
    tracker.recordPassCmd(PASS_CMD_KIND.DRAWS, 0.2, 5);
    tracker.endFrame(f, f * 16 + (f % 10) + 1.0);
  }
  assert.strictEqual(tracker._curPhases, curRef);
  assert.strictEqual(tracker._ringTotalMs, ringRef);
  assert.strictEqual(tracker._ringPhases, ringPhasesRef);

  summary = tracker.getFrameBreakdownSummary();
  assert.equal(summary.frames, 501);
  assert.equal(summary.rollingWindowFrames, 8, 'rolling ring must stay strictly bounded to rollingWindowFrames');

  // MemoryTimeline stays bounded and never overflows intervalMs to Infinity.
  const tl = new MemoryTimeline({ capacity: 8, intervalMs: 1000, frameStride: 10 });
  for (let i = 0; i < 600; i += 1) {
    tl.recordSample({
      tMs: i * 1000,
      frame: i * 10,
      liveBindGroups: 10,
      liveTextures: 5,
      liveBuffers: 20,
      liveViews: 5,
      liveDummies: 0,
      vramBytes: 1024 * (i + 1),
      jsHeapUsedBytes: 4096,
    });
    assert.ok(tl.length <= 8);
    assert.ok(Number.isFinite(tl.intervalMs));
    assert.ok(Number.isFinite(tl.frameStride));
  }
});

// ===========================================================================
// 5. Classic Web Worker VM (importScripts) dual compatibility
// ===========================================================================

test('Classic Web Worker VM loads all 4 hardened modules via importScripts with double-load safety', () => {
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    performance,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };

  assert.doesNotThrow(() => {
    ctx.importScripts(
      './wgpu_replay_shadows.js',
      './wgpu_device_recovery.js',
      './wgpu_frame_breakdown.js',
      './gpu_timer.js'
    );
    // Double importScripts must remain collision-free (zero top-level const/let leaks).
    ctx.importScripts(
      './wgpu_replay_shadows.js',
      './wgpu_device_recovery.js',
      './wgpu_frame_breakdown.js',
      './gpu_timer.js'
    );
  });

  assert.ok(ctx.PlayGta6WgpuReplayShadows && typeof ctx.PlayGta6WgpuReplayShadows.WgpuReplayShadows === 'function');
  assert.ok(ctx.PlayGta6WgpuDeviceRecovery && typeof ctx.PlayGta6WgpuDeviceRecovery.WgpuDeviceRecovery === 'function');
  assert.ok(ctx.PlayGta6WgpuFrameBreakdown && typeof ctx.PlayGta6WgpuFrameBreakdown.FrameBreakdownTracker === 'function');
  assert.ok(ctx.PlayGta6GpuTimer && typeof ctx.PlayGta6GpuTimer.GpuPassTimer === 'function');

  // Exercise each module inside the classic Worker VM.
  const shadows = new ctx.PlayGta6WgpuReplayShadows.WgpuReplayShadows({ maxEntryBytes: 64, maxTotalBytes: 128 });
  assert.equal(shadows.recordWrite(1, 0, new Uint8Array([1, 2, 3, 4]), 16), true);
  assert.equal(shadows.destroyResource(1), true);
  assert.equal(shadows.totalBytes, 0);

  const fb = new ctx.PlayGta6WgpuFrameBreakdown.FrameBreakdownTracker({ rollingWindowFrames: 4 });
  fb.beginFrame(1, 0);
  fb.recordPhase(0, 1.5);
  fb.endFrame(null, 2.0);
  assert.equal(fb.getFrameBreakdownSummary().lastFrame.frame, 1);

  const timer = new ctx.PlayGta6GpuTimer.GpuPassTimer({ device: null, maxPassHistories: 4 });
  assert.equal(timer.supported, false);
  timer.beginFrame();
  timer.beginPass('vm_pass', 'render');
  timer.endPass();
  timer.endFrame();
  assert.ok(timer.getPassStats('vm_pass'));
  timer.destroy();

  const q = new ctx.PlayGta6WgpuFrameBreakdown.ShaderQuarantine({ safeSkips: true });
  assert.equal(q.size, 1);
  q.resetRuntimeState();
  assert.equal(q.size, 1);
});
