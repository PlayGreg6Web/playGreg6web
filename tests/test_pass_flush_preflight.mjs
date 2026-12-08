import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, SWAPCHAIN_TEXTURE_ID } = require('../web/workers/render_state_packets.js');
const preflightMod = require('../web/workers/wgpu_pass_flush_preflight.js');

const BUF_USAGE = {
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
};

function makePacket(opcode, payloadBytes, writeFn) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writeFn) writeFn(view, 8);
  return new Uint8Array(buf);
}

function u32Packet(opcode, words) {
  return makePacket(opcode, words.length * 4, (v, o) => {
    for (let i = 0; i < words.length; i += 1) v.setUint32(o + i * 4, words[i] >>> 0, true);
  });
}

function concat(...chunks) {
  const total = chunks.reduce((s, c) => s + c.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  return out;
}

function createBufferPkt(id, usage, size) {
  return makePacket(OPCODES.CREATE_BUFFER, 16, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, usage, true);
    v.setBigUint64(o + 8, BigInt(size), true);
  });
}

function createShaderPkt(id, stage, wgsl) {
  const bytes = new TextEncoder().encode(wgsl);
  const padded = (bytes.byteLength + 3) & ~3;
  return makePacket(OPCODES.CREATE_SHADER_MODULE, 16 + padded, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, stage, true);
    v.setUint32(o + 8, bytes.byteLength, true);
    v.setUint32(o + 12, 0, true);
    new Uint8Array(v.buffer, o + 16, bytes.byteLength).set(bytes);
  });
}

function createBglPkt(id, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i], b = o + 24 + i * 24;
      v.setUint32(b, e.binding, true);
      v.setUint32(b + 4, e.visibility ?? 0x7, true);
      v.setUint8(b + 8, e.type ?? 0);
      v.setUint8(b + 9, e.subtype ?? 0);
      v.setUint8(b + 10, e.dimension ?? 0);
      v.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
      v.setUint32(b + 12, e.storageFormat ?? 0, true);
      v.setBigUint64(b + 16, BigInt(e.minBindingSize ?? 0), true);
    }
  });
}

function createPlPkt(id, bglIds) {
  return makePacket(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + bglIds.length * 4, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, bglIds.length, true);
    for (let i = 0; i < bglIds.length; i += 1) v.setUint32(o + 24 + i * 4, bglIds[i], true);
  });
}

function createRenderPipeline2Pkt(id, vsId, fsId, layoutId, colorFormat = 22) {
  return makePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, 24 + 376, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, vsId, true);
    v.setUint32(o + 8, fsId, true);
    v.setUint32(o + 12, layoutId, true);
    const k = o + 24;
    v.setUint8(k + 0, 1); // colorTargetCount
    v.setUint8(k + 1, colorFormat);
    v.setUint8(k + 9, 0x0f); // writeMask
    v.setUint8(k + 122, 3); // triangle-list
    v.setUint8(k + 126, 1); // sampleCount
  });
}

function createComputePipeline2Pkt(id, csId, layoutId) {
  return u32Packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, [id, csId, layoutId, 0, 0, 0, 0, 0]);
}

function createBg2Pkt(id, layoutId, entries) {
  return makePacket(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (v, o) => {
    v.setUint32(o, id, true);
    v.setUint32(o + 4, layoutId, true);
    v.setUint32(o + 8, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i], b = o + 16 + i * 48;
      v.setUint32(b, e.binding, true);
      v.setUint32(b + 4, e.type ?? 0, true);
      v.setUint32(b + 8, e.id, true);
      v.setBigUint64(b + 16, BigInt(e.offset ?? 0), true);
      v.setBigUint64(b + 24, BigInt(e.size ?? 0), true);
    }
  });
}

function setBg2Pkt(groupIndex, bgId, dynOffsets = []) {
  return u32Packet(V2_OPCODES.SET_BIND_GROUP2, [groupIndex, bgId, dynOffsets.length, 0, ...dynOffsets]);
}

function beginRenderPassPkt(texId = SWAPCHAIN_TEXTURE_ID) {
  return makePacket(V2_OPCODES.BEGIN_RENDER_PASS, 368, (v, o) => {
    v.setUint32(o, 1, true); // colorCount
    v.setUint32(o + 4, 0, true); // hasDepthStencil
    const c = o + 8;
    v.setUint32(c, texId, true);
    v.setUint8(c + 4, 1); // loadOp clear
    v.setUint8(c + 5, 0); // storeOp store
    v.setFloat32(c + 12, 0.0, true);
    v.setFloat32(c + 16, 0.0, true);
    v.setFloat32(c + 20, 0.0, true);
    v.setFloat32(c + 24, 1.0, true);
  });
}

function setIndexBufferPkt(bufId, offset = 0, fmtCode = 0) {
  return makePacket(OPCODES.SET_INDEX_BUFFER, 16, (v, o) => {
    v.setUint32(o, bufId, true);
    v.setUint32(o + 4, fmtCode, true);
    v.setBigUint64(o + 8, BigInt(offset), true);
  });
}

function indirectPkt(opcode, bufId, offset = 0) {
  return makePacket(opcode, 16, (v, o) => {
    v.setUint32(o, bufId, true);
    v.setUint32(o + 4, 0, true);
    v.setBigUint64(o + 8, BigInt(offset), true);
  });
}

function createMockGpu() {
  let nextHandle = 1;
  const ops = [];
  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxVertexBuffers: 8,
    },
    createBuffer(desc) { return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } }; },
    createTexture(desc) {
      return {
        handle: nextHandle++,
        width: desc.size?.width ?? 64,
        height: desc.size?.height ?? 64,
        format: desc.format,
        usage: desc.usage,
        createView() { return { handle: nextHandle++ }; },
        destroy() {},
      };
    },
    createSampler() { return { handle: nextHandle++ }; },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { handle: nextHandle++, desc }; },
    createRenderPipeline(desc) { return { handle: nextHandle++, desc, getBindGroupLayout() { return { handle: nextHandle++ }; } }; },
    createComputePipeline(desc) { return { handle: nextHandle++, desc, getBindGroupLayout() { return { handle: nextHandle++ }; } }; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline(p) { ops.push(['rp.setPipeline', p.handle]); },
            setBindGroup(g, bg, dyn) { ops.push(['rp.setBindGroup', g, bg.handle, dyn ? Array.from(dyn) : []]); },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            draw(vc) { ops.push(['rp.draw', vc]); },
            drawIndexed(ic) { ops.push(['rp.drawIndexed', ic]); },
            drawIndirect(b, off) { ops.push(['rp.drawIndirect', b.handle, off]); },
            drawIndexedIndirect(b, off) { ops.push(['rp.drawIndexedIndirect', b.handle, off]); },
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline(p) { ops.push(['cp.setPipeline', p.handle]); },
            setBindGroup(g, bg, dyn) { ops.push(['cp.setBindGroup', g, bg.handle, dyn ? Array.from(dyn) : []]); },
            dispatchWorkgroups(x, y, z) { ops.push(['cp.dispatch', x, y, z]); },
            dispatchWorkgroupsIndirect(b, off) { ops.push(['cp.dispatchIndirect', b.handle, off]); },
            end() {},
          };
        },
        copyBufferToBuffer() {},
        copyTextureToTexture() {},
        finish() { return { handle: nextHandle++ }; },
      };
    },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone() { return Promise.resolve(); } },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return { width: 1280, height: 720, format: 'bgra8unorm', createView() { return { handle: nextHandle++ }; } };
    },
  };
  return { device, ctx, ops };
}

function buildStandardResources() {
  const vs = '@group(0) @binding(0) var<uniform> u: vec4<f32>; @vertex fn vs_main() -> @builtin(position) vec4<f32> { return u; }';
  const fs = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const cs = '@group(0) @binding(0) var<storage, read_write> b: array<u32>; @compute @workgroup_size(1) fn cs_main() { b[0] = b[0] + 1u; }';
  return concat(
    createBufferPkt(1, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 1024),
    createBufferPkt(2, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | BUF_USAGE.COPY_SRC, 1024),
    createBufferPkt(3, BUF_USAGE.INDEX | BUF_USAGE.COPY_DST, 256),
    createBufferPkt(4, BUF_USAGE.INDIRECT | BUF_USAGE.COPY_DST, 256),
    createBufferPkt(5, BUF_USAGE.STORAGE, 256), // missing INDIRECT usage
    createShaderPkt(10, 0, vs),
    createShaderPkt(11, 1, fs),
    createShaderPkt(12, 2, cs),
    // Explicit render BGL (binding 0 uniform, dynamic offset)
    createBglPkt(20, [{ binding: 0, visibility: 0x3, type: 0, subtype: 0, hasDynamicOffset: true }]),
    createPlPkt(21, [20]),
    createRenderPipeline2Pkt(22, 10, 11, 21, 22),
    createBg2Pkt(23, 20, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
    // Explicit compute BGL (binding 0 storage rw)
    createBglPkt(30, [{ binding: 0, visibility: 0x4, type: 0, subtype: 1 }]),
    createPlPkt(31, [30]),
    createComputePipeline2Pkt(32, 12, 31),
    createBg2Pkt(33, 30, [{ binding: 0, type: 0, id: 2, offset: 0, size: 256 }])
  );
}

test('Clean steady-state frame fast-skips full _passCommands walk with 100% lossless draws, dispatches & diagnostics parity', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  const handler = installRenderStatePackets(proc);
  const diagCalls = [];
  proc._diagnosticsTracker = {
    recordDraw() {},
    recordComputeDispatch(pid, skipped) { diagCalls.push([pid, skipped]); },
    removeResource() {},
  };

  proc.executeCommandBuffer(buildStandardResources());
  assert.equal(handler.stats.errors, 0, handler.lastError);

  const pf = proc._framePreflightState;
  assert.ok(pf, 'processor._framePreflightState must be initialized');

  const frame = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [32]),
    setBg2Pkt(0, 33),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [4, 2, 1]),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [8, 1, 1]),
    beginRenderPassPkt(SWAPCHAIN_TEXTURE_ID),
    u32Packet(OPCODES.SET_PIPELINE, [22]),
    setBg2Pkt(0, 23, [0]),
    setIndexBufferPkt(3, 0, 0),
    u32Packet(OPCODES.DRAW_INDEXED, [6, 1, 0, 0, 0]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    makePacket(V2_OPCODES.END_RENDER_PASS, 0),
    makePacket(OPCODES.PRESENT, 0)
  );

  proc.executeCommandBuffer(frame);
  assert.equal(pf.fastSkips, 1, 'clean steady-state frame MUST fast-skip the full preflight walk');
  assert.equal(pf.fullWalks, 0, 'clean frame must perform 0 full preflight walks');
  assert.equal(handler.telemetry.computeDispatchCount, 2, 'computeDispatchCount preserved on fast-skip');
  assert.deepEqual(diagCalls, [[32, false], [32, false]], '_diagnosticsTracker.recordComputeDispatch preserved');
  assert.equal(gpu.ops.filter((x) => x[0] === 'cp.dispatch').length, 2);
  assert.equal(gpu.ops.filter((x) => x[0] === 'rp.drawIndexed').length, 1);
  assert.equal(gpu.ops.filter((x) => x[0] === 'rp.draw').length, 1);

  // Second clean frame also fast-skips cleanly.
  proc.executeCommandBuffer(frame);
  assert.equal(pf.fastSkips, 2);
  assert.equal(pf.fullWalks, 0);
  assert.equal(handler.telemetry.computeDispatchCount, 4);
  proc.destroy();
});

test('Dirty preflight flags trigger full walk for indirects (with _preflightCheckedGen), zero/clamped dispatches, auto-layout, invalid BG, pending pipe & mid-frame mutations', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  const handler = installRenderStatePackets(proc);
  proc.executeCommandBuffer(buildStandardResources());
  const pf = proc._framePreflightState;

  // 1. Indirect draw & dispatch: triggers PREFLIGHT_FLAG_INDIRECT, stamps _preflightCheckedGen, drops invalid indirect.
  const indFrame = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [32]),
    setBg2Pkt(0, 33),
    indirectPkt(OPCODES.DISPATCH_INDIRECT, 4, 0), // valid
    indirectPkt(OPCODES.DISPATCH_INDIRECT, 4, 16), // valid, same buffer (cached lookup)
    indirectPkt(OPCODES.DISPATCH_INDIRECT, 5, 0), // invalid (no INDIRECT usage) -> skipped
    beginRenderPassPkt(SWAPCHAIN_TEXTURE_ID),
    u32Packet(OPCODES.SET_PIPELINE, [22]),
    setBg2Pkt(0, 23, [0]),
    indirectPkt(OPCODES.DRAW_INDIRECT, 4, 0), // valid
    makePacket(V2_OPCODES.END_RENDER_PASS, 0)
  );
  proc.executeCommandBuffer(indFrame);
  assert.notEqual(proc._framePreflightFlags & preflightMod.PREFLIGHT_FLAG_INDIRECT, 0);
  const validIndCmd = proc._passCommands.find((c) => c && c.type === 'dispatchIndirect' && c.bufferId === 4);
  assert.equal(validIndCmd._preflightCheckedGen, 0);

  proc.executeCommandBuffer(makePacket(OPCODES.PRESENT, 0));
  assert.equal(pf.fullWalks, 1);
  assert.ok(validIndCmd._preflightCheckedGen > 0, 'validated indirect command must be stamped with _preflightCheckedGen');
  assert.equal(handler.telemetry.skippedInvalidIndirectOps, 1);
  assert.equal(gpu.ops.filter((x) => x[0] === 'cp.dispatchIndirect').length, 2);
  assert.equal(gpu.ops.filter((x) => x[0] === 'rp.drawIndirect').length, 1);
  assert.equal(proc._framePreflightFlags, 0, 'flags reset after present flush');

  // 2. Zero-workgroup & oversized compute dispatch -> triggers PREFLIGHT_FLAG_UNVALIDATED_DISPATCH.
  const badDispatchFrame = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [32]),
    setBg2Pkt(0, 33),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [0, 1, 1]), // skipped
    u32Packet(OPCODES.DISPATCH_COMPUTE, [70000, 1, 1]), // clamped to 65535
    makePacket(OPCODES.PRESENT, 0)
  );
  proc.executeCommandBuffer(badDispatchFrame);
  assert.equal(pf.fullWalks, 2);
  assert.equal(handler.telemetry.skippedComputeDispatchCount, 2); // 1 invalid indirect + 1 zero dispatch
  assert.equal(handler.telemetry.clampedComputeDispatchCount, 1);
  assert.deepEqual(gpu.ops[gpu.ops.length - 1], ['cp.dispatch', 65535, 1, 1]);

  // 3. Mid-frame DESTROY_RESOURCE -> sets PREFLIGHT_FLAG_RESOURCE_MUTATED and runs full walk.
  const mutateFrame = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    beginRenderPassPkt(SWAPCHAIN_TEXTURE_ID),
    u32Packet(OPCODES.SET_PIPELINE, [22]),
    setBg2Pkt(0, 23, [0]),
    u32Packet(OPCODES.DESTROY_RESOURCE, [999]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    makePacket(V2_OPCODES.END_RENDER_PASS, 0)
  );
  proc.executeCommandBuffer(mutateFrame);
  assert.notEqual(proc._framePreflightFlags & preflightMod.PREFLIGHT_FLAG_RESOURCE_MUTATED, 0);
  proc.executeCommandBuffer(makePacket(OPCODES.PRESENT, 0));
  assert.equal(pf.fullWalks, 3);

  // 4. External direct push into processor._passCommands is detected via syncedLen mismatch.
  proc._passCommands.push({ type: 'setComputePipeline', pipelineId: 32 });
  proc._passCommands.push({ type: 'dispatchCompute', workgroupX: 0, workgroupY: 1, workgroupZ: 1 });
  handler._preparePassCommandsForFlush();
  assert.equal(pf.fullWalks, 4);
  assert.equal(handler.telemetry.skippedComputeDispatchCount, 3);
  proc._passCommands.length = 0;

  // 5. After dirty frames, a clean frame immediately returns to fast-skip!
  const cleanAgain = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [32]),
    setBg2Pkt(0, 33),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
    makePacket(OPCODES.PRESENT, 0)
  );
  const fastBefore = pf.fastSkips;
  proc.executeCommandBuffer(cleanAgain);
  assert.equal(pf.fastSkips, fastBefore + 1, 'subsequent clean frame resumes O(1) fast-skip');
  proc.destroy();
});

test('SetBindGroup2Command.run avoids redundant dynamicOffsets re-sanitization and BeginRenderPassCommand.run skips redundant ctl.endPass()', () => {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    useAsyncPipelines: false,
  });
  const handler = installRenderStatePackets(proc);
  proc.executeCommandBuffer(buildStandardResources());

  let sanitizeCalls = 0;
  const origSanitize = handler._sanitizeExplicitDynamicOffsets.bind(handler);
  handler._sanitizeExplicitDynamicOffsets = (...args) => {
    sanitizeCalls += 1;
    return origSanitize(...args);
  };

  // Frame with 5 consecutive identical SetBindGroup2(g=0, bg=23, offsets=[256]) inside one pass:
  // only the FIRST command sanitizes; the next 4 hit the pre-sanitize redundancy check!
  const dynFrame = concat(
    makePacket(OPCODES.BEGIN_FRAME, 0),
    beginRenderPassPkt(SWAPCHAIN_TEXTURE_ID),
    u32Packet(OPCODES.SET_PIPELINE, [22]),
    setBg2Pkt(0, 23, [256]),
    setBg2Pkt(0, 23, [256]),
    setBg2Pkt(0, 23, [256]),
    setBg2Pkt(0, 23, [256]),
    setBg2Pkt(0, 23, [256]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    makePacket(V2_OPCODES.END_RENDER_PASS, 0),
    makePacket(OPCODES.PRESENT, 0)
  );
  proc.executeCommandBuffer(dynFrame);
  assert.equal(sanitizeCalls, 1, 'unchanged consecutive SetBindGroup2 must not re-sanitize dynamicOffsets');
  assert.equal(handler.telemetry.elidedBindGroupSets, 4);

  // Also test repeated run() / resolveForDeferredBind() on the exact same SetBindGroup2Command instance.
  const bg = proc.bindGroups.get(23);
  const desc = handler.bindGroupDescriptors.get(23);
  const sbgCmd = handler._acquireSetBindGroup2Command(0, 23, bg, desc, [256]);
  const mockPass = { setBindGroup() {} };
  const mockCtl = { pass: mockPass, passKind: 'render' };
  const beforeReuse = sanitizeCalls;
  sbgCmd.resolveForDeferredBind(mockCtl);
  sbgCmd.resolveForDeferredBind(mockCtl);
  sbgCmd.run(mockCtl);
  assert.equal(sanitizeCalls, beforeReuse + 1, 'same SetBindGroup2Command instance caches sanitized offsets');

  // BeginRenderPassCommand.run skips ctl.endPass() when no pass is active (ctl.pass == null && ctl.activePass == null).
  let endPassCalls = 0;
  const brpFrame = beginRenderPassPkt(SWAPCHAIN_TEXTURE_ID);
  proc.executeCommandBuffer(brpFrame);
  const brpCmd = proc._passCommands[proc._passCommands.length - 1];
  const fakeEncoder = gpu.device.createCommandEncoder();
  const inactiveCtl = {
    encoder: fakeEncoder,
    pass: null,
    activePass: null,
    swapchainView: { handle: 999 },
    endPass() { endPassCalls += 1; },
    beginRenderPass(d) { return fakeEncoder.beginRenderPass(d); },
  };
  brpCmd.run(inactiveCtl);
  assert.equal(endPassCalls, 0, 'BeginRenderPassCommand.run must NOT call ctl.endPass() when no pass is active');

  const activeCtl = {
    encoder: fakeEncoder,
    pass: null,
    activePass: { end() {} },
    swapchainView: { handle: 999 },
    endPass() { endPassCalls += 1; this.activePass = null; },
    beginRenderPass(d) { return fakeEncoder.beginRenderPass(d); },
  };
  brpCmd.run(activeCtl);
  assert.equal(endPassCalls, 1, 'BeginRenderPassCommand.run MUST call ctl.endPass() when a pass is active');

  proc.destroy();
});

test('wgpu_pass_flush_preflight.js supports classic Web Worker double importScripts with zero lexical leaks and CJS parity', () => {
  const sandbox = {
    console,
    ArrayBuffer, SharedArrayBuffer, DataView,
    Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, Float64Array, BigUint64Array, BigInt,
    Map, Set, WeakMap, WeakSet, Symbol, TextEncoder, TextDecoder, URL, performance, setTimeout, clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };
  ctx.importScripts('./wgpu_pass_flush_preflight.js');
  ctx.importScripts('./wgpu_pass_flush_preflight.js');
  assert.ok(ctx.PlayGta6WgpuPassFlushPreflight, 'globalThis.PlayGta6WgpuPassFlushPreflight exported');
  for (const key of Object.keys(preflightMod)) {
    assert.equal(typeof ctx.PlayGta6WgpuPassFlushPreflight[key], typeof preflightMod[key], `export parity for ${key}`);
  }
  // Load render_state_packets.js in the same classic worker VM twice.
  ctx.importScripts('./render_state_packets.js');
  ctx.importScripts('./render_state_packets.js');
  assert.ok(ctx.PlayGta6RenderState && typeof ctx.PlayGta6RenderState.installRenderStatePackets === 'function');
});
