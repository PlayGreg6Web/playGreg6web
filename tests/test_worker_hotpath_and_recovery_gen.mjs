import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
  buildGpuTelemetrySnapshot,
} = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { GpuRingBuffer, HEADER_INDEX } = require('../web/workers/gpu_ring.js');
const recoveryGenMod = require('../web/workers/wgpu_recovery_gen.js');
const { GpuPassTimestamps } = require('../web/workers/gpu_pass_timestamps.js');
const { installIfEnabled: installFrameGraphTracer } = require('../web/workers/frame_graph_tracer.js');

const OPCODES = Object.freeze({
  BEGIN_FRAME: 1,
  CREATE_BUFFER: 3,
  WRITE_BUFFER: 4,
  CREATE_SHADER_MODULE: 5,
  DRAW: 6,
  PRESENT: 7,
  CREATE_RENDER_PIPELINE: 8,
  SET_PIPELINE: 9,
  CREATE_BIND_GROUP: 15,
  SET_BIND_GROUP: 16,
  SET_INDEX_BUFFER: 17,
  DRAW_INDEXED: 18,
  CREATE_COMPUTE_PIPELINE: 19,
  SET_COMPUTE_PIPELINE: 20,
  DISPATCH_COMPUTE: 21,
  CREATE_BIND_GROUP_LAYOUT: V2_OPCODES.CREATE_BIND_GROUP_LAYOUT,
  CREATE_PIPELINE_LAYOUT: V2_OPCODES.CREATE_PIPELINE_LAYOUT,
  BEGIN_RENDER_PASS: V2_OPCODES.BEGIN_RENDER_PASS,
  END_RENDER_PASS: V2_OPCODES.END_RENDER_PASS,
  CREATE_BIND_GROUP2: V2_OPCODES.CREATE_BIND_GROUP2,
  SET_BIND_GROUP2: V2_OPCODES.SET_BIND_GROUP2,
});

const BUFFER_USAGE = Object.freeze({
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
});

class PacketBuilder {
  constructor() {
    this._chunks = [];
  }
  _push(opcode, payload) {
    const pkt = new Uint8Array(8 + payload.byteLength);
    const dv = new DataView(pkt.buffer);
    dv.setUint16(0, opcode, true);
    dv.setUint16(2, 0, true);
    dv.setUint32(4, payload.byteLength, true);
    pkt.set(payload, 8);
    this._chunks.push(pkt);
    return this;
  }
  beginFrame() { return this._push(OPCODES.BEGIN_FRAME, new Uint8Array(0)); }
  present() { return this._push(OPCODES.PRESENT, new Uint8Array(0)); }
  createBuffer(id, usage, byteSize) {
    const p = new Uint8Array(16);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, usage, true);
    dv.setBigUint64(8, BigInt(byteSize), true);
    return this._push(OPCODES.CREATE_BUFFER, p);
  }
  writeBuffer(id, dstOffset, bytes) {
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const p = new Uint8Array(16 + src.byteLength);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, dstOffset, true);
    dv.setUint32(8, src.byteLength, true);
    dv.setUint32(12, 0, true);
    p.set(src, 16);
    return this._push(OPCODES.WRITE_BUFFER, p);
  }
  createShaderModule(id, stage, wgsl) {
    const enc = new TextEncoder().encode(wgsl);
    const p = new Uint8Array(16 + enc.byteLength);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, stage, true);
    dv.setUint32(8, enc.byteLength, true);
    p.set(enc, 16);
    return this._push(OPCODES.CREATE_SHADER_MODULE, p);
  }
  createRenderPipeline(id, vsId, fsId, topology = 0, vertexStride = 0) {
    const p = new Uint8Array(24);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, vsId, true);
    dv.setUint32(8, fsId, true);
    dv.setUint32(12, topology, true);
    dv.setUint32(16, vertexStride, true);
    return this._push(OPCODES.CREATE_RENDER_PIPELINE, p);
  }
  createComputePipeline(id, csId) {
    const p = new Uint8Array(16);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, csId, true);
    return this._push(OPCODES.CREATE_COMPUTE_PIPELINE, p);
  }
  createBindGroup(id, pipelineId, groupIndex, entries) {
    const p = new Uint8Array(16 + entries.length * 32);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, pipelineId, true);
    dv.setUint32(8, groupIndex, true);
    dv.setUint32(12, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const off = 16 + i * 32;
      dv.setUint32(off, e.binding, true);
      dv.setUint32(off + 4, e.resourceType, true);
      dv.setUint32(off + 8, e.resourceId, true);
      dv.setBigUint64(off + 16, BigInt(e.offset || 0), true);
      dv.setBigUint64(off + 24, BigInt(e.size || 0), true);
    }
    return this._push(OPCODES.CREATE_BIND_GROUP, p);
  }
  createBindGroupLayout(id, entries) {
    const p = new Uint8Array(24 + entries.length * 32);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, entries.length, true);
    dv.setUint32(8, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const off = 24 + i * 32;
      dv.setUint32(off, e.binding, true);
      dv.setUint32(off + 4, e.visibility ?? 7, true);
      dv.setUint8(off + 8, e.kind ?? 0); // 0 = buffer
      dv.setUint8(off + 9, e.bufferType ?? 0); // 0 = uniform, 1 = storage, 2 = read-only-storage
      dv.setUint8(off + 10, e.hasDynamicOffset ? 1 : 0);
      dv.setBigUint64(off + 16, BigInt(e.minBindingSize || 0), true);
    }
    return this._push(OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
  }
  createBindGroup2(id, layoutId, entries) {
    const p = new Uint8Array(16 + entries.length * 48);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, id, true);
    dv.setUint32(4, layoutId, true);
    dv.setUint32(8, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const off = 16 + i * 48;
      dv.setUint32(off, e.binding, true);
      dv.setUint32(off + 4, e.resourceType ?? 0, true);
      dv.setUint32(off + 8, e.resourceId, true);
      dv.setBigUint64(off + 16, BigInt(e.offset || 0), true);
      dv.setBigUint64(off + 24, BigInt(e.size || 0), true);
    }
    return this._push(OPCODES.CREATE_BIND_GROUP2, p);
  }
  setPipeline(id) {
    const p = new Uint8Array(4);
    new DataView(p.buffer).setUint32(0, id, true);
    return this._push(OPCODES.SET_PIPELINE, p);
  }
  setComputePipeline(id) {
    const p = new Uint8Array(4);
    new DataView(p.buffer).setUint32(0, id, true);
    return this._push(OPCODES.SET_COMPUTE_PIPELINE, p);
  }
  setBindGroup(groupIndex, bgId) {
    const p = new Uint8Array(8);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, groupIndex, true);
    dv.setUint32(4, bgId, true);
    return this._push(OPCODES.SET_BIND_GROUP, p);
  }
  setBindGroup2(groupIndex, bgId, dynamicOffsets = []) {
    const p = new Uint8Array(16 + dynamicOffsets.length * 4);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, groupIndex, true);
    dv.setUint32(4, bgId, true);
    dv.setUint32(8, dynamicOffsets.length, true);
    for (let i = 0; i < dynamicOffsets.length; i += 1) {
      dv.setUint32(16 + i * 4, dynamicOffsets[i] >>> 0, true);
    }
    return this._push(OPCODES.SET_BIND_GROUP2, p);
  }
  setIndexBuffer(bufferId, formatCode = 0, offset = 0) {
    const p = new Uint8Array(16);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, bufferId, true);
    dv.setUint32(4, formatCode, true);
    dv.setBigUint64(8, BigInt(offset), true);
    return this._push(OPCODES.SET_INDEX_BUFFER, p);
  }
  draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
    const p = new Uint8Array(16);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, vertexCount, true);
    dv.setUint32(4, instanceCount, true);
    dv.setUint32(8, firstVertex, true);
    dv.setUint32(12, firstInstance, true);
    return this._push(OPCODES.DRAW, p);
  }
  drawIndexed(indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
    const p = new Uint8Array(20);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, indexCount, true);
    dv.setUint32(4, instanceCount, true);
    dv.setUint32(8, firstIndex, true);
    dv.setInt32(12, baseVertex, true);
    dv.setUint32(16, firstInstance, true);
    return this._push(OPCODES.DRAW_INDEXED, p);
  }
  dispatchCompute(x, y = 1, z = 1) {
    const p = new Uint8Array(12);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, x, true);
    dv.setUint32(4, y, true);
    dv.setUint32(8, z, true);
    return this._push(OPCODES.DISPATCH_COMPUTE, p);
  }
  beginRenderPassSwapchain() {
    const p = new Uint8Array(8 + 64);
    const dv = new DataView(p.buffer);
    dv.setUint32(0, 1, true); // 1 color attachment
    dv.setUint32(4, 0, true); // no depth
    dv.setUint32(8, 0xffffffff, true); // swapchain
    dv.setUint32(8 + 24, 1, true); // loadOp = clear
    dv.setUint32(8 + 28, 0, true); // storeOp = store
    return this._push(OPCODES.BEGIN_RENDER_PASS, p);
  }
  endRenderPass() {
    return this._push(OPCODES.END_RENDER_PASS, new Uint8Array(0));
  }
  finish() {
    let total = 0;
    for (const c of this._chunks) total += c.byteLength;
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this._chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }
}

function createRecordingDevice({
  label = 'dev0',
  supportsRangeWrite = false,
  timestampQuery = false,
} = {}) {
  let resolveLost;
  const lost = new Promise((r) => { resolveLost = r; });
  const ops = [];
  const writeBufferCalls = [];
  let nextHandle = 1;

  const queue = {
    submit(cbs) {
      ops.push({ op: 'submit', count: cbs.length });
    },
    onSubmittedWorkDone: () => Promise.resolve(),
  };

  if (supportsRangeWrite) {
    queue._supportsWriteBufferRange = true;
    queue.writeBuffer = function writeBuffer5(buffer, dstOffset, data, dataOffset, size) {
      const byteOff = dataOffset !== undefined ? dataOffset : 0;
      const byteLen = size !== undefined ? size : data.byteLength - byteOff;
      const copy = new Uint8Array(byteLen);
      const view = data instanceof Uint8Array
        ? data
        : new Uint8Array(data.buffer, data.byteOffset || 0, data.byteLength);
      copy.set(view.subarray(byteOff, byteOff + byteLen), 0);
      writeBufferCalls.push({ buffer, dstOffset, data, dataOffset, size, bytes: copy });
    };
  } else {
    queue.writeBuffer = function writeBuffer3(buffer, dstOffset, data) {
      const view = data instanceof Uint8Array
        ? data
        : new Uint8Array(data.buffer, data.byteOffset || 0, data.byteLength);
      writeBufferCalls.push({ buffer, dstOffset, data, bytes: view.slice() });
    };
  }

  const features = new Set(timestampQuery ? ['timestamp-query'] : []);
  const device = {
    label,
    features,
    limits: { maxBindGroups: 4, maxVertexBuffers: 8 },
    lost,
    queue,
    addEventListener() {},
    removeEventListener() {},
    destroy() {},
    createBuffer(desc) {
      const backing = new ArrayBuffer(Math.max(4, desc.size || 4));
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        label: desc.label || label,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        mapAsync: () => Promise.resolve(),
        getMappedRange: (o = 0, s = backing.byteLength) => backing.slice(o, o + s),
        unmap() {},
        destroy() { this.destroyed = true; },
      };
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        format: desc.format || 'rgba8unorm',
        width: (desc.size && desc.size.width) || 64,
        height: (desc.size && desc.size.height) || 64,
        usage: desc.usage || 0,
        destroyed: false,
        createView: (vd) => ({ kind: 'GPUTextureView', texture: tex, viewDesc: vd }),
        destroy() { this.destroyed = true; },
      };
      return tex;
    },
    createQuerySet(desc) {
      return { kind: 'GPUQuerySet', count: desc.count, destroy() {} };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false };
    },
    createRenderPipeline(desc) {
      const bgl0 = { kind: 'autoBgl', handle: nextHandle++ };
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        destroyed: false,
        getBindGroupLayout: (idx) => (idx === 0 ? bgl0 : { kind: 'autoBgl', index: idx }),
      };
    },
    createComputePipeline(desc) {
      const bgl0 = { kind: 'autoComputeBgl', handle: nextHandle++ };
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        destroyed: false,
        getBindGroupLayout: (idx) => (idx === 0 ? bgl0 : { kind: 'autoComputeBgl', index: idx }),
      };
    },
    createCommandEncoder() {
      return {
        beginRenderPass(desc) {
          ops.push({ op: 'beginRenderPass', hasTs: Boolean(desc && desc.timestampWrites) });
          return {
            setPipeline(p) { ops.push({ op: 'render.setPipeline', handle: p && p.handle }); },
            setBindGroup(slot, bg, dyn) {
              ops.push({
                op: 'render.setBindGroup',
                slot,
                handle: bg && bg.handle,
                dyn: dyn ? Array.from(dyn) : null,
              });
            },
            setIndexBuffer(buf, fmt, off) {
              ops.push({ op: 'render.setIndexBuffer', handle: buf && buf.handle, fmt, off });
            },
            draw(v, i, fv, fi) { ops.push({ op: 'render.draw', v, i, fv, fi }); },
            drawIndexed(ic, inst, fi, bv, finst) {
              ops.push({ op: 'render.drawIndexed', ic, inst, fi, bv, finst });
            },
            end() { ops.push({ op: 'render.end' }); },
          };
        },
        beginComputePass(desc) {
          ops.push({ op: 'beginComputePass', hasTs: Boolean(desc && desc.timestampWrites) });
          return {
            setPipeline(p) { ops.push({ op: 'compute.setPipeline', handle: p && p.handle }); },
            setBindGroup(slot, bg, dyn) {
              ops.push({
                op: 'compute.setBindGroup',
                slot,
                handle: bg && bg.handle,
                dyn: dyn ? Array.from(dyn) : null,
              });
            },
            dispatchWorkgroups(x, y, z) { ops.push({ op: 'compute.dispatch', x, y, z }); },
            end() { ops.push({ op: 'compute.end' }); },
          };
        },
        resolveQuerySet() {},
        copyBufferToBuffer() {},
        copyTextureToBuffer() {},
        finish() { return { kind: 'GPUCommandBuffer', label }; },
      };
    },
    lose(info = { reason: 'unknown', message: 'device lost' }) {
      resolveLost(info);
    },
  };

  const swapTex = {
    kind: 'GPUTexture',
    format: 'bgra8unorm',
    width: 640,
    height: 360,
    usage: 0x11,
    destroyed: false,
    createView: () => ({ kind: 'GPUTextureView', swapchain: true }),
  };
  const ctx = {
    configured: [],
    configure(cfg) { this.configured.push(cfg); },
    getCurrentTexture: () => swapTex,
  };

  return { device, ctx, ops, writeBufferCalls };
}

// ============================================================================
// 1. Worker -> Runtime Device-Loss Generation Counter (#3141)
// ============================================================================

test('RecoveryGen: SAB ring header slot (word 8 / offset 32) tracks monotonic generation without regressing on reset', () => {
  assert.equal(HEADER_INDEX.DEVICE_RECOVERY_GEN, 8);
  assert.equal(recoveryGenMod.GPU_RING_DEVICE_RECOVERY_GEN_INDEX, 8);
  assert.equal(recoveryGenMod.GPU_RING_DEVICE_RECOVERY_GEN_BYTE_OFFSET, 32);

  const ring = GpuRingBuffer.create(4096);
  const rawHeaderU32 = new Uint32Array(ring.sab, 0, 16);
  assert.equal(ring.deviceRecoveryGeneration, 0);
  assert.equal(Atomics.load(rawHeaderU32, 8), 0);

  assert.equal(ring.bumpDeviceRecoveryGeneration(), 1);
  assert.equal(ring.deviceRecoveryGeneration, 1);
  assert.equal(Atomics.load(rawHeaderU32, 8), 1);

  assert.equal(ring.setDeviceRecoveryGeneration(42), 42);
  assert.equal(Atomics.load(rawHeaderU32, 8), 42);

  // Ring reset must keep the monotonic recovery generation intact.
  ring.reset();
  assert.equal(ring.deviceRecoveryGeneration, 42);
  assert.equal(Atomics.load(rawHeaderU32, 8), 42);
  ring.destroy();
});

test('RecoveryGen: successful device recovery increments generation, updates SAB + external slot + telemetry, and notifies listeners', () => {
  const first = createRecordingDevice({ label: 'd1' });
  const second = createRecordingDevice({ label: 'd2' });
  const third = createRecordingDevice({ label: 'd3' });
  const ring = GpuRingBuffer.create(8192);
  const externalSlot = new Uint32Array(new SharedArrayBuffer(16));
  const eventsFromOpt = [];
  const eventsFromSub = [];

  const processor = new WgpuCommandProcessor(first.device, first.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    onDeviceRecovered: (ev) => eventsFromOpt.push(ev),
    deviceRecoveryGenSlot: externalSlot,
    deviceRecoveryGenIndex: 2,
  });
  processor.attachRing(ring);

  // Register a throwing listener plus a healthy listener to verify error isolation.
  processor.addDeviceRecoveryListener(() => { throw new Error('listener boom'); });
  const unsub = processor.addDeviceRecoveryListener((ev) => eventsFromSub.push(ev));

  assert.equal(processor.deviceGeneration, 0);
  assert.equal(processor.deviceRecoveryGeneration, 0);
  assert.equal(processor.deviceRecoveryCount, 0);
  assert.equal(ring.deviceRecoveryGeneration, 0);
  assert.equal(Atomics.load(externalSlot, 2), 0);

  // Failed recovery must NOT bump deviceRecoveryGeneration or invoke listeners.
  processor.beginDeviceRecovery();
  processor.endDeviceRecovery(false);
  assert.equal(processor.deviceRecoveryGeneration, 0);
  assert.equal(processor.deviceRecoveryCount, 0);
  assert.equal(ring.deviceRecoveryGeneration, 0);
  assert.equal(Atomics.load(externalSlot, 2), 0);
  assert.equal(eventsFromOpt.length, 0);
  assert.equal(eventsFromSub.length, 0);

  // First successful recovery.
  processor.beginDeviceRecovery();
  processor.rebindDevice(second.device, second.ctx);
  processor.endDeviceRecovery(true);

  assert.equal(processor.deviceGeneration, 1);
  assert.equal(processor.deviceRecoveryGeneration, 1);
  assert.equal(processor.deviceRecoveryCount, 1);
  assert.equal(ring.deviceRecoveryGeneration, 1);
  assert.equal(Atomics.load(new Uint32Array(ring.sab, 0, 16), HEADER_INDEX.DEVICE_RECOVERY_GEN), 1);
  assert.equal(Atomics.load(externalSlot, 2), 1);
  assert.equal(eventsFromOpt.length, 1);
  assert.deepEqual(eventsFromOpt[0], {
    deviceRecoveryGeneration: 1,
    deviceGeneration: 1,
    deviceRecoveredCount: 1,
    deviceRecoveryCount: 1,
  });
  assert.equal(eventsFromSub.length, 1);

  const lossStats = processor.getDeviceLossStats();
  assert.equal(lossStats.deviceGeneration, 1);
  assert.equal(lossStats.deviceRecoveryGeneration, 1);
  assert.equal(lossStats.deviceRecoveryCount, 1);

  const fullStats = processor.getStats();
  assert.equal(fullStats.deviceGeneration, 1);
  assert.equal(fullStats.deviceRecoveryGeneration, 1);
  assert.equal(fullStats.deviceRecoveryCount, 1);

  const snap = buildGpuTelemetrySnapshot(processor, { timestamp: 1234 });
  assert.equal(snap.deviceStats.deviceGeneration, 1);
  assert.equal(snap.deviceStats.deviceRecoveryGeneration, 1);
  assert.equal(snap.deviceStats.deviceRecoveryCount, 1);
  assert.equal(snap.deviceStats.deviceRecoveredCount, 1);

  // Unsubscribe prevents further callbacks; attaching a new ring syncs generation = 1 immediately.
  unsub();
  const ring2 = GpuRingBuffer.create(8192);
  processor.attachRing(ring2);
  assert.equal(ring2.deviceRecoveryGeneration, 1);

  // Second successful recovery increments monotonically to 2.
  processor.beginDeviceRecovery();
  processor.rebindDevice(third.device, third.ctx);
  processor.endDeviceRecovery(true);

  assert.equal(processor.deviceGeneration, 2);
  assert.equal(processor.deviceRecoveryGeneration, 2);
  assert.equal(ring2.deviceRecoveryGeneration, 2);
  assert.equal(Atomics.load(externalSlot, 2), 2);
  assert.equal(eventsFromOpt.length, 2);
  assert.equal(eventsFromSub.length, 1);

  processor.destroy();
  ring.destroy();
  ring2.destroy();
});

test('RecoveryGen: createWgpuWorkerHandler exposes generation counter and updates SAB + telemetry on device.lost', async () => {
  const first = createRecordingDevice({ label: 'h1' });
  const second = createRecordingDevice({ label: 'h2' });
  const ring = GpuRingBuffer.create(8192);
  const recoveredEvents = [];
  const posted = [];
  const devices = [first.device, second.device];
  let devIdx = 0;

  const prevNav = globalThis.navigator;
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({
          info: { vendor: 'test', architecture: 'mock', description: 'mock' },
          features: new Set(),
          limits: { maxBindGroups: 4 },
          requestDevice: async () => devices[Math.min(devIdx++, devices.length - 1)],
        }),
      },
    },
  });

  try {
    const handler = createWgpuWorkerHandler({
      postMessage: (m) => posted.push(m),
      enableSwapchain: false,
      logger: null,
      deviceRecoveryMinIntervalMs: 0,
      onDeviceRecovered: (ev) => recoveredEvents.push(ev),
    });
    const canvas = { width: 640, height: 360, getContext: () => first.ctx };
    await handler.handleMessage({ init: true, canvas, width: 640, height: 360 });
    handler.processor.attachRing(ring);

    assert.equal(handler.deviceRecoveryGeneration, 0);
    assert.equal(handler.deviceRecoveryCount, 0);
    assert.equal(ring.deviceRecoveryGeneration, 0);

    first.device.lose({ reason: 'unknown', message: 'simulated TDR' });
    for (let i = 0; i < 6; i += 1) {
      await new Promise((r) => setTimeout(r, 5));
    }

    assert.equal(handler.deviceRecoveryGeneration, 1);
    assert.equal(handler.deviceRecoveryCount, 1);
    assert.equal(ring.deviceRecoveryGeneration, 1);
    assert.equal(recoveredEvents.length, 1);
    assert.equal(recoveredEvents[0].deviceRecoveryGeneration, 1);

    const recoveredTelemetry = posted.find(
      (m) => m && m.type === 'gpu-telemetry' && m.deviceStats && m.deviceStats.deviceRecoveryGeneration === 1
    );
    assert.ok(recoveredTelemetry, 'telemetry snapshot includes deviceRecoveryGeneration === 1');
    handler.processor.destroy();
  } finally {
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: prevNav });
    ring.destroy();
  }
});

test('RecoveryGen: wgpu_recovery_gen.js is classic-worker importScripts double-load safe', () => {
  const src = readFileSync(`${WORKERS_DIR}wgpu_recovery_gen.js`, 'utf8');
  const ctx = vm.createContext({ globalThis: null, Atomics, Uint32Array, Int32Array, Set, Object, Number, TypeError });
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.runInContext(src, ctx);
  const firstRef = ctx.PlayGta6WgpuRecoveryGen;
  assert.ok(firstRef && typeof firstRef.recordSuccessfulDeviceRecovery === 'function');
  // Double-load must not throw SyntaxError or clobber the existing export.
  vm.runInContext(src, ctx);
  assert.strictEqual(ctx.PlayGta6WgpuRecoveryGen, firstRef);
});

// ============================================================================
// 2. Zero-Alloc Per-Packet Hot-Path Optimization & Exact Command Preservation
// ============================================================================

test('HotPath WriteBuffer: 5-arg GPUQueue range fast-path reuses cached source Uint8Array with exact bytes (ArrayBuffer + SAB + unaligned)', () => {
  const mock = createRecordingDevice({ supportsRangeWrite: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    enableResourceReplay: false,
  });

  const payload1 = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const payload2 = new Uint8Array([9, 10, 11, 12, 13, 14, 15, 16]);
  const payloadUnaligned = new Uint8Array([0xaa, 0xbb, 0xcc]); // 3 bytes -> padded to 4 bytes

  const stream = new PacketBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .writeBuffer(1, 0, payload1)
    .writeBuffer(1, 16, payload2)
    .writeBuffer(1, 32, payloadUnaligned)
    .finish();

  proc.executeCommandBuffer(stream);
  assert.equal(mock.writeBufferCalls.length, 3);

  // First two aligned writes must share the EXACT SAME cached full-buffer Uint8Array reference (zero per-packet alloc!).
  assert.strictEqual(mock.writeBufferCalls[0].data, mock.writeBufferCalls[1].data);
  assert.equal(mock.writeBufferCalls[0].size, 8);
  assert.equal(mock.writeBufferCalls[1].size, 8);
  assert.deepEqual(Array.from(mock.writeBufferCalls[0].bytes), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(Array.from(mock.writeBufferCalls[1].bytes), [9, 10, 11, 12, 13, 14, 15, 16]);

  // Unaligned 3-byte write pads cleanly to 4 bytes via scratch.
  assert.equal(mock.writeBufferCalls[2].dstOffset, 32);
  assert.equal(mock.writeBufferCalls[2].size, 4);
  assert.deepEqual(Array.from(mock.writeBufferCalls[2].bytes), [0xaa, 0xbb, 0xcc, 0]);

  // Also test SharedArrayBuffer (ring buffer) zero-alloc 5-arg path!
  mock.writeBufferCalls.length = 0;
  const ring = GpuRingBuffer.create(8192);
  proc.attachRing(ring);
  const sabWrites = new PacketBuilder()
    .writeBuffer(1, 64, payload1)
    .writeBuffer(1, 80, payload2)
    .finish();
  assert.equal(ring.writeBytes(sabWrites), true);
  proc.drainRing();
  assert.equal(mock.writeBufferCalls.length, 2);
  assert.strictEqual(mock.writeBufferCalls[0].data, mock.writeBufferCalls[1].data);
  assert.deepEqual(Array.from(mock.writeBufferCalls[0].bytes), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(Array.from(mock.writeBufferCalls[1].bytes), [9, 10, 11, 12, 13, 14, 15, 16]);

  // Device loss resets cached source buffer reference cleanly.
  proc._stagingHelper.resetForDeviceLoss();
  assert.equal(proc._stagingHelper._cachedWriteSrcBuf, null);
  assert.equal(proc._stagingHelper._cachedWriteSrcBytes, null);

  proc.destroy();
  ring.destroy();
});

test('HotPath WriteBuffer: legacy 3-arg mock queue falls back cleanly with exact bytes', () => {
  const mock = createRecordingDevice({ supportsRangeWrite: false });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    enableResourceReplay: false,
  });
  const payload = new Uint8Array([0x11, 0x22, 0x33, 0x44]);
  const stream = new PacketBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64)
    .writeBuffer(1, 8, payload)
    .finish();
  proc.executeCommandBuffer(stream);
  assert.equal(mock.writeBufferCalls.length, 1);
  assert.equal(mock.writeBufferCalls[0].dstOffset, 8);
  assert.deepEqual(Array.from(mock.writeBufferCalls[0].bytes), [0x11, 0x22, 0x33, 0x44]);
  proc.destroy();
});

test('HotPath drainInto: dispatchSingleRingPacket skips _recordReplayPacket on non-replay opcodes', () => {
  const mock = createRecordingDevice({ supportsRangeWrite: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    enableResourceReplay: true,
    enableShadowBufferReplay: false,
  });
  installRenderStatePackets(proc);
  const ring = GpuRingBuffer.create(64 * 1024);
  proc.attachRing(ring, { preferDrainInto: true });

  const recordedOpcodes = [];
  const origRecord = proc._recordReplayPacket.bind(proc);
  proc._recordReplayPacket = (opcode, view, payloadOffset, payloadBytes) => {
    recordedOpcodes.push(opcode);
    return origRecord(opcode, view, payloadOffset, payloadBytes);
  };

  const setup = new PacketBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64)
    .createShaderModule(10, 0, '@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0); }')
    .createShaderModule(11, 1, '@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }')
    .createRenderPipeline(20, 10, 11)
    .createBindGroupLayout(30, [{ binding: 0, visibility: 7, kind: 0, bufferType: 0 }])
    .createBindGroup2(40, 30, [{ binding: 0, resourceType: 0, resourceId: 1, offset: 0, size: 64 }])
    .finish();
  assert.equal(ring.writeBytes(setup), true);
  proc.drainRing();
  assert.equal(recordedOpcodes.length, 6, 'all 6 create opcodes recorded');

  recordedOpcodes.length = 0;
  const hotFrame = new PacketBuilder();
  hotFrame.beginFrame().beginRenderPassSwapchain();
  const data4 = new Uint8Array([1, 2, 3, 4]);
  for (let i = 0; i < 25; i += 1) {
    hotFrame.writeBuffer(1, 0, data4).setPipeline(20).setBindGroup2(0, 40).draw(3, 1, 0, 0);
  }
  hotFrame.endRenderPass().present();
  assert.equal(ring.writeBytes(hotFrame.finish()), true);
  proc.drainRing();

  assert.equal(
    recordedOpcodes.length,
    0,
    'non-replay hot opcodes (WriteBuffer w/ shadow off, SetPipeline, SetBindGroup2, Draw) must bypass _recordReplayPacket'
  );
  proc.destroy();
  ring.destroy();
});

test('HotPath deduplication: SetPipeline, SetComputePipeline, SetBindGroup2, and DispatchCompute preserve exact WebGPU commands across pass boundaries and device reset', () => {
  const mock1 = createRecordingDevice({ label: 'dev1', supportsRangeWrite: true });
  const mock2 = createRecordingDevice({ label: 'dev2', supportsRangeWrite: true });
  const proc = new WgpuCommandProcessor(mock1.device, mock1.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    enableResourceReplay: true,
  });
  installRenderStatePackets(proc);

  // Verify _applyBindGroupWithAutoLayoutGuard reuses a single scratch result object across calls.
  const applyResRefs = new Set();
  const origApply = proc._passDispatch._applyBindGroupWithAutoLayoutGuard.bind(proc._passDispatch);
  proc._passDispatch._applyBindGroupWithAutoLayoutGuard = function (...args) {
    const res = origApply(...args);
    applyResRefs.add(res);
    return res;
  };

  const setup = new PacketBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(2, BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST, 64)
    .createShaderModule(10, 0, '@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0); }')
    .createShaderModule(11, 1, '@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }')
    .createShaderModule(12, 2, '@compute @workgroup_size(1) fn cs_main() {}')
    .createRenderPipeline(20, 10, 11)
    .createComputePipeline(21, 12)
    .createBindGroupLayout(30, [{ binding: 0, visibility: 7, kind: 0, bufferType: 0 }])
    .createBindGroup2(40, 30, [{ binding: 0, resourceType: 0, resourceId: 1, offset: 0, size: 64 }])
    .finish();
  proc.executeCommandBuffer(setup);

  const buildFrame = () =>
    new PacketBuilder()
      .beginFrame()
      // Compute pass with redundant SetComputePipeline + 3 consecutive dispatches.
      .setComputePipeline(21)
      .setComputePipeline(21) // redundant inside same compute pass
      .setBindGroup2(0, 40)
      .dispatchCompute(2, 1, 1)
      .dispatchCompute(4, 1, 1)
      .dispatchCompute(8, 1, 1)
      // Render pass #1 with redundant SetPipeline + Draw + DrawIndexed.
      .beginRenderPassSwapchain()
      .setPipeline(20)
      .setPipeline(20) // redundant inside same render pass
      .setBindGroup2(0, 40)
      .setBindGroup2(0, 40) // redundant inside same render pass
      .draw(3, 1, 0, 0)
      .setIndexBuffer(2, 0, 0)
      .drawIndexed(6, 1, 0, 0, 0)
      .endRenderPass()
      // Render pass #2 (pass boundary): MUST re-emit setPipeline(20) on the new pass!
      .beginRenderPassSwapchain()
      .setPipeline(20)
      .draw(3, 1, 0, 0)
      .endRenderPass()
      // Compute pass #2 (pass boundary): MUST re-emit setPipeline(21) on the new compute pass!
      .setComputePipeline(21)
      .dispatchCompute(1, 1, 1)
      .present()
      .finish();

  mock1.ops.length = 0;
  proc.executeCommandBuffer(buildFrame());

  // Compute pass #1: setPipeline emitted ONCE despite 2 SetComputePipeline packets; all 3 dispatches emitted.
  const computePipeCalls = mock1.ops.filter((o) => o.op === 'compute.setPipeline');
  const computeDispatches = mock1.ops.filter((o) => o.op === 'compute.dispatch');
  assert.equal(computePipeCalls.length, 2, 'one setPipeline per compute pass boundary');
  assert.deepEqual(
    computeDispatches.map((d) => d.x),
    [2, 4, 8, 1],
    'all 4 compute dispatches preserved in exact order'
  );

  // Render passes: setPipeline emitted ONCE per pass (2 total across 2 render passes, NOT 3!).
  const renderPipeCalls = mock1.ops.filter((o) => o.op === 'render.setPipeline');
  assert.equal(renderPipeCalls.length, 2, 'redundant render SetPipeline skipped inside pass #1, re-emitted on pass #2');
  assert.equal(mock1.ops.filter((o) => o.op === 'render.draw').length, 2);
  assert.equal(mock1.ops.filter((o) => o.op === 'render.drawIndexed').length, 1);

  // Redundant pipeline calls counted in telemetry.
  const stats = proc.getStats();
  assert.ok(stats.redundantStateSkippedBreakdown.pipeline >= 2, 'redundant render + compute SetPipeline counted');
  // Single reusable scratch object returned by _applyBindGroupWithAutoLayoutGuard.
  assert.equal(applyResRefs.size, 1, '_applyBindGroupWithAutoLayoutGuard must reuse scratch result object');

  // After device-loss recovery + resource replay, exact command sequence must run cleanly on dev2!
  proc.beginDeviceRecovery();
  proc.rebindDevice(mock2.device, mock2.ctx);
  installRenderStatePackets(proc);
  proc.replayRecordedResources();
  proc.endDeviceRecovery(true);
  assert.equal(proc.deviceRecoveryGeneration, 1);

  mock2.ops.length = 0;
  proc.executeCommandBuffer(buildFrame());
  assert.equal(mock2.ops.filter((o) => o.op === 'compute.setPipeline').length, 2);
  assert.equal(mock2.ops.filter((o) => o.op === 'render.setPipeline').length, 2);
  assert.deepEqual(
    mock2.ops.filter((o) => o.op === 'compute.dispatch').map((d) => d.x),
    [2, 4, 8, 1]
  );
  assert.equal(mock2.ops.filter((o) => o.op === 'render.draw').length, 2);
  assert.equal(mock2.ops.filter((o) => o.op === 'render.drawIndexed').length, 1);

  proc.destroy();
});

test('HotPath compatibility: preserves gpu_pass_timestamps.js and frame_graph_tracer.js hooks', () => {
  const mock = createRecordingDevice({ supportsRangeWrite: true, timestampQuery: true });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    width: 640,
    height: 360,
    requireNonBlackFrame: false,
    enableResourceReplay: false,
  });
  installRenderStatePackets(proc);

  const ts = new GpuPassTimestamps({ slowPassMs: 50, log: () => {} });
  assert.equal(ts.install(mock.device, proc), true);

  const tracerLogs = [];
  const tracer = installFrameGraphTracer(mock.device, proc, {
    triggerPresent: 2,
    logFn: (line) => tracerLogs.push(line),
  });
  assert.ok(tracer && tracer.enabled);

  const setup = new PacketBuilder()
    .createShaderModule(10, 0, '@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(0.0); }')
    .createShaderModule(11, 1, '@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }')
    .createShaderModule(12, 2, '@compute @workgroup_size(1) fn cs_main() {}')
    .createRenderPipeline(20, 10, 11)
    .createComputePipeline(21, 12)
    .finish();
  proc.executeCommandBuffer(setup);

  const frame = new PacketBuilder()
    .beginFrame()
    .setComputePipeline(21)
    .setComputePipeline(21)
    .dispatchCompute(4, 1, 1)
    .dispatchCompute(2, 1, 1)
    .beginRenderPassSwapchain()
    .setPipeline(20)
    .setPipeline(20)
    .draw(3, 1, 0, 0)
    .endRenderPass()
    .present()
    .finish();

  proc.executeCommandBuffer(frame);
  proc.executeCommandBuffer(frame);

  assert.equal(proc.frameCount, 2);
  assert.ok(ts.submits >= 2, 'GpuPassTimestamps observed submissions');
  assert.ok(
    mock.ops.some((o) => o.op === 'beginComputePass' && o.hasTs),
    'GpuPassTimestamps attached timestampWrites to compute pass'
  );
  assert.ok(
    mock.ops.some((o) => o.op === 'beginRenderPass' && o.hasTs),
    'GpuPassTimestamps attached timestampWrites to render pass'
  );
  proc.destroy();
});
