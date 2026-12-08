'use strict';

// #2419: Regression tests for WebGPU Dawn validation error
// `texture used as TextureBinding + Storage(write-only) in one render-pass sync scope`
// under `?twinLazy=1`:
//   1. Draw 1 on a lazy render pass with both a stale twin and within-draw texture alias.
//   2. Draw 2 mid-pass with both a stale twin and within-draw texture alias (single atomic reopen).
//   3. Draw 2 mid-pass with a stale twin when `alreadyResolved === true` (re-applies alias remap).
//   4. Stale bind-group slot `g >= groupCount` holding Storage(write-only) during render-pass
//      reopen, lazy materialization, and deferred flush when a later draw uses `g`.
//   5. `LazyTwinRefresh.needsReadRefresh` cache respects increasing `groupCount` at same bgGen.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, TEXTURE_FORMAT_NAMES } = require('../web/workers/render_state_packets.js');
const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');
const { installIfEnabled } = require('../web/workers/wgpu_twin_lazy_refresh.js');
const { installWgpuPassAliasReopenOps } = require('../web/workers/wgpu_pass_alias_reopen_ops.js');
const aliasHelpers = require('../web/workers/wgpu_pass_alias_helpers.js');

const FMT = {
  RGBA8_UNORM: TEXTURE_FORMAT_NAMES.indexOf('rgba8unorm'),
  DEPTH32_FLOAT: TEXTURE_FORMAT_NAMES.indexOf('depth32float'),
};
const TEX_USAGE = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};

function concat(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) { out.set(a, off); off += a.byteLength; }
  return out;
}
function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}
function u32Packet(opcode, values) {
  const buf = new Uint8Array(values.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < values.length; i += 1) dv.setUint32(i * 4, values[i] >>> 0, true);
  return packet(opcode, buf);
}
function createTexture2Packet(id, { width = 32, height = 32, formatCode = FMT.RGBA8_UNORM, usage = TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST | TEX_USAGE.TEXTURE_BINDING } = {}) {
  const p = new Uint8Array(40);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, width, true); dv.setUint32(8, height, true); dv.setUint32(12, 1, true);
  dv.setUint32(16, 1, true); dv.setUint32(20, 1, true); dv.setUint32(24, usage, true);
  dv.setUint8(28, 1); // 2d
  dv.setUint8(29, formatCode);
  return packet(V2_OPCODES.CREATE_TEXTURE2, p);
}
function createShaderPacket(id, stage, wgsl) {
  const bytes = new TextEncoder().encode(wgsl);
  const p = new Uint8Array(16 + bytes.byteLength);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, stage, true); dv.setUint32(8, bytes.byteLength, true);
  p.set(bytes, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, p);
}
function createBindGroupLayoutPacket(id, entries) {
  const p = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = 24 + i * 24;
    dv.setUint32(b, e.binding, true); dv.setUint32(b + 4, e.visibility ?? 3, true);
    dv.setUint8(b + 8, e.type); dv.setUint8(b + 9, e.subtype || 0); dv.setUint8(b + 10, e.dimension || 0);
    dv.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
    dv.setUint32(b + 12, e.storageFormat || 0, true);
    dv.setBigUint64(b + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}
function createPipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(24 + bglIds.length * 4);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) dv.setUint32(24 + i * 4, bglIds[i], true);
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}
function createBindGroup2Packet(id, layoutId, entries) {
  const p = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, layoutId, true); dv.setUint32(8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = 16 + i * 48;
    dv.setUint32(b, e.binding, true); dv.setUint32(b + 4, e.type, true); dv.setUint32(b + 8, e.id, true);
    dv.setBigUint64(b + 16, BigInt(e.offset || 0), true); dv.setBigUint64(b + 24, BigInt(e.size || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, p);
}
function createRenderPipeline2Packet({ id, vsId, fsId = 0, layoutId = 0, targets = [{ format: FMT.RGBA8_UNORM }], depthFormat = 0 }) {
  const p = new Uint8Array(16 + 376);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, id, true); dv.setUint32(4, vsId, true); dv.setUint32(8, fsId, true); dv.setUint32(12, layoutId, true);
  const k = 16;
  dv.setUint32(k + 20, targets.length, true);
  for (let i = 0; i < targets.length; i += 1) {
    const tb = k + 24 + i * 12;
    dv.setUint8(tb, targets[i].format); dv.setUint8(tb + 1, 0); dv.setUint8(tb + 2, 0xf);
  }
  dv.setUint8(k + 120, depthFormat); dv.setUint8(k + 122, 2); dv.setUint8(k + 152, 3);
  dv.setUint32(k + 160, 1, true); dv.setUint32(k + 164, 0xffffffff, true);
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, p);
}
function beginRenderPassPacket({ colors = [], depthStencil = null }) {
  const p = new Uint8Array(368);
  const dv = new DataView(p.buffer);
  dv.setUint32(0, colors.length, true);
  for (let i = 0; i < colors.length; i += 1) {
    const c = colors[i], o = 8 + i * 40;
    dv.setUint32(o, c.textureId, true);
    dv.setUint8(o + 4, c.loadOp !== undefined ? c.loadOp : 1);
    dv.setUint8(o + 5, c.storeOp !== undefined ? c.storeOp : 1);
    const cv = c.clearValue || [0, 0, 0, 1];
    dv.setFloat32(o + 24, cv[0], true); dv.setFloat32(o + 28, cv[1], true);
    dv.setFloat32(o + 32, cv[2], true); dv.setFloat32(o + 36, cv[3], true);
  }
  if (depthStencil) {
    const d = 328;
    dv.setUint32(d, depthStencil.textureId, true);
    dv.setUint8(d + 4, depthStencil.depthLoadOp ?? 1); dv.setUint8(d + 5, depthStencil.depthStoreOp ?? 1);
    dv.setUint8(d + 6, depthStencil.stencilLoadOp ?? 0); dv.setUint8(d + 7, depthStencil.stencilStoreOp ?? 0);
    dv.setFloat32(d + 24, depthStencil.depthClearValue ?? 1.0, true);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, p);
}
function setBindGroup2Packet(groupIndex, bindGroupId) {
  return u32Packet(V2_OPCODES.SET_BIND_GROUP2, [groupIndex, bindGroupId, 0, 0]);
}

const SIMPLE_VS = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const SIMPLE_FS = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const TWIN_AND_ALIAS_FS =
  '@group(0) @binding(0) var t_depth: texture_2d<f32>;\n' +
  '@group(0) @binding(1) var t_in: texture_2d<f32>;\n' +
  '@group(0) @binding(2) var t_out: texture_storage_2d<rgba8unorm, write>;\n' +
  '@fragment fn fs_main() -> @location(0) vec4<f32> {\n' +
  '  let d = textureLoad(t_depth, vec2<i32>(0, 0), 0);\n' +
  '  let c = textureLoad(t_in, vec2<i32>(0, 0), 0);\n' +
  '  textureStore(t_out, vec2<i32>(0, 0), c + d);\n' +
  '  return c;\n' +
  '}';
const TWO_GROUP_READ_FS =
  '@group(0) @binding(0) var t_in: texture_2d<f32>;\n' +
  '@group(1) @binding(0) var t_aux: texture_2d<f32>;\n' +
  '@fragment fn fs_main() -> @location(0) vec4<f32> {\n' +
  '  return textureLoad(t_in, vec2<i32>(0, 0), 0) + textureLoad(t_aux, vec2<i32>(0, 0), 0);\n' +
  '}';
const THREE_GROUP_WRITE_FS =
  '@group(0) @binding(0) var t_in: texture_2d<f32>;\n' +
  '@group(1) @binding(0) var t_aux: texture_2d<f32>;\n' +
  '@group(2) @binding(0) var t_out: texture_storage_2d<rgba8unorm, write>;\n' +
  '@fragment fn fs_main() -> @location(0) vec4<f32> {\n' +
  '  let c = textureLoad(t_in, vec2<i32>(0, 0), 0) + textureLoad(t_aux, vec2<i32>(0, 0), 0);\n' +
  '  textureStore(t_out, vec2<i32>(0, 0), c);\n' +
  '  return c;\n' +
  '}';

/**
 * Dawn-strict mock GPU that enforces WebGPU render-pass synchronization scope on EVERY render
 * pass (including 0-draw passes!): binding the same GPUTexture as both `TextureBinding` and
 * `Storage(write-only)` (or writable attachment) in one render pass records a validation error.
 */
function createDawnStrictMockGpu() {
  let nextHandle = 1;
  const events = [];
  const renderPasses = [];
  const textureCopies = [];
  const validationErrors = [];

  function makeTexture(desc, isSwapchain = false) {
    const tex = {
      handle: nextHandle++,
      label: desc.label || '',
      width: desc.size?.width ?? 1280,
      height: desc.size?.height ?? 720,
      depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
      mipLevelCount: desc.mipLevelCount ?? 1,
      sampleCount: desc.sampleCount ?? 1,
      dimension: desc.dimension || '2d',
      format: desc.format || 'rgba8unorm',
      usage: desc.usage ?? 0x1f,
      destroyed: false,
      isSwapchain,
      createView(vDesc) {
        return { handle: nextHandle++, texture: tex, format: (vDesc && vDesc.format) || tex.format, viewDesc: vDesc || {}, isSwapchain };
      },
      destroy() { tex.destroyed = true; },
    };
    return tex;
  }

  const swapTex = makeTexture({ size: { width: 1280, height: 720 }, format: 'bgra8unorm', usage: 0x11 }, true);
  const swapView = swapTex.createView();
  swapTex.createView = () => swapView;

  const device = {
    limits: { maxBindGroups: 4, maxVertexBuffers: 8, maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32, maxTextureDimension2D: 8192 },
    features: new Set(['float32-filterable']),
    createBuffer(desc) {
      return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) { return makeTexture(desc); },
    createSampler(desc) { return { handle: nextHandle++, desc }; },
    createShaderModule(desc) { return { handle: nextHandle++, label: desc.label || '', code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, desc }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, desc }; },
    createBindGroup(desc) { return { handle: nextHandle++, desc, entries: desc.entries }; },
    createRenderPipeline(desc) {
      return {
        handle: nextHandle++,
        label: desc.label || '',
        desc,
        destroyed: false,
        getBindGroupLayout(g) { return { handle: nextHandle++, auto: true, group: g }; },
      };
    },
    createComputePipeline(desc) { return { handle: nextHandle++, desc, destroyed: false }; },
    createCommandEncoder() {
      let openPass = false;
      return {
        beginRenderPass(desc) {
          if (openPass) validationErrors.push('nested beginRenderPass');
          openPass = true;
          const sampledTexs = new Set();
          const storageTexs = new Set();
          const rec = { descriptor: desc, isTwinCopy: false, draws: 0, bindGroups: [], sampledTexs, storageTexs };
          renderPasses.push(rec);
          const beginEvt = { op: 'beginRenderPass', desc, rec };
          events.push(beginEvt);
          return {
            setPipeline(p) {
              rec.pipeline = p;
              if (p && typeof p.label === 'string' && p.label.includes('twin')) {
                rec.isTwinCopy = true;
                beginEvt.op = 'twinCopyPass';
              }
            },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            setBindGroup(g, bg) {
              rec.bindGroups.push({ g, bg });
              if (!bg || !bg.desc || !Array.isArray(bg.desc.entries)) return;
              const bglEntries = bg.desc.layout && bg.desc.layout.desc && Array.isArray(bg.desc.layout.desc.entries)
                ? bg.desc.layout.desc.entries
                : null;
              for (const ent of bg.desc.entries) {
                const res = ent && ent.resource;
                const tex = res && typeof res === 'object' ? res.texture : null;
                if (!tex) continue;
                const bglEnt = bglEntries ? bglEntries.find((le) => le.binding === ent.binding) : null;
                if (bglEnt && bglEnt.storageTexture) storageTexs.add(tex);
                else if (bglEnt && bglEnt.texture) sampledTexs.add(tex);
              }
            },
            draw(vc) { rec.draws += 1; events.push({ op: rec.isTwinCopy ? 'twinCopyDraw' : 'draw', vc, rec }); },
            drawIndexed(ic) { rec.draws += 1; events.push({ op: 'drawIndexed', ic, rec }); },
            end() {
              openPass = false;
              for (const tex of storageTexs) {
                if (sampledTexs.has(tex)) {
                  validationErrors.push(
                    `texture #${tex.handle} used as TextureBinding + Storage(write-only) in one render-pass sync scope (draws=${rec.draws})`
                  );
                }
              }
              events.push({ op: rec.isTwinCopy ? 'endTwinCopyPass' : 'endRenderPass', rec });
            },
          };
        },
        beginComputePass() {
          if (openPass) validationErrors.push('nested beginComputePass');
          openPass = true;
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() { openPass = false; },
          };
        },
        copyTextureToTexture(src, dst, size) {
          if (openPass) validationErrors.push('copyTextureToTexture inside open pass');
          textureCopies.push({ src, dst, size });
          events.push({ op: 'copyTextureToTexture', srcTex: src.texture, dstTex: dst.texture });
        },
        copyBufferToBuffer() {
          if (openPass) validationErrors.push('copyBufferToBuffer inside open pass');
        },
        finish() {
          if (openPass) validationErrors.push('finish with open pass');
          return { handle: nextHandle++ };
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {}, onSubmittedWorkDone() { return Promise.resolve(); } },
  };
  const ctx = { canvas: { width: 1280, height: 720 }, configure() {}, getCurrentTexture: () => swapTex };
  return { device, ctx, events, renderPasses, textureCopies, validationErrors };
}

test('Bug 2: Draw 1 on lazy render pass with stale twin + TextureBinding/Storage(write-only) alias refreshes twin pre-open with 0 intermediate passes', () => {
  const gpu = createDawnStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
    twinLazy: true,
  });
  const handler = installRenderStatePackets(proc);
  const lazy = installIfEnabled(proc, true);
  assert.ok(lazy, 'twinLazy must be installed');

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(11, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(12, { formatCode: FMT.DEPTH32_FLOAT, usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createShaderPacket(3, 1, TWIN_AND_ALIAS_FS),
    createBindGroupLayoutPacket(20, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }, // float sample on depth -> twin!
      { binding: 1, visibility: 2, type: 2, subtype: 0, dimension: 2 }, // TextureBinding on tex 11
      { binding: 2, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM }, // Storage(write-only) on tex 11
    ]),
    createPipelineLayoutPacket(30, [20]),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0, targets: [{ format: FMT.RGBA8_UNORM }], depthFormat: FMT.DEPTH32_FLOAT }),
    createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 3, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createBindGroup2Packet(50, 20, [
      { binding: 0, type: 1, id: 12 },
      { binding: 1, type: 1, id: 11 },
      { binding: 2, type: 1, id: 11 },
    ])
  ));

  const rawAliasedBg = proc.bindGroups.get(50);

  // Pass 1 writes depth 12 (twin stays dirty under twinLazy).
  // Pass 2 Draw 1 reads depth 12 twin AND aliases tex 11 (TextureBinding + Storage write-only).
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({
      colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0, 0, 0, 1] }],
      depthStencil: { textureId: 12, depthLoadOp: 2, depthStoreOp: 1, depthClearValue: 1.0 },
    }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn render-pass sync-scope validation errors');
  const guestPasses = gpu.renderPasses.filter((p) => !p.isTwinCopy);
  assert.equal(guestPasses.length, 2, 'Pass 1 + Pass 2 = 2 guest passes (0 Draw-1 splits / intermediate passes)');
  assert.equal(guestPasses[1].draws, 1);
  assert.equal(
    guestPasses.some((p) => p.bindGroups.some((b) => b.bg === rawAliasedBg)),
    false,
    'raw conflicting bind group must never be bound onto any render pass'
  );
  const twinCopyIdx = gpu.events.findIndex((e) => e.op === 'twinCopyPass');
  const texCopyIdx = gpu.events.findIndex((e) => e.op === 'copyTextureToTexture');
  const pass2BeginIdx = gpu.events.findIndex((e) => e.op === 'beginRenderPass' && e.rec === guestPasses[1]);
  assert.ok(twinCopyIdx >= 0 && texCopyIdx > twinCopyIdx && pass2BeginIdx > texCopyIdx,
    'twin copy must run before alias snapshot copy, and both before Pass 2 beginRenderPass');
  assert.equal(lazy.getStats().readSplits, 0, 'lazy pre-open refresh avoids Draw 1 read split');
  assert.equal(lazy.getStats().readRefreshes, 1);
  assert.equal(proc._textureTwins.dirtyCount, 0);

  handler.destroy();
  proc.destroy();
});

test('Bug 1: Draw 2 mid-pass with stale twin + TextureBinding/Storage(write-only) alias does a single atomic reopen with 0 un-aliased intermediate passes', () => {
  const gpu = createDawnStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
    twinLazy: true,
  });
  const handler = installRenderStatePackets(proc);
  const lazy = installIfEnabled(proc, true);
  assert.ok(lazy, 'twinLazy must be installed');

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(11, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(12, { formatCode: FMT.DEPTH32_FLOAT, usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, SIMPLE_FS),
    createShaderPacket(3, 1, TWIN_AND_ALIAS_FS),
    createBindGroupLayoutPacket(20, [
      { binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 },
      { binding: 1, visibility: 2, type: 2, subtype: 0, dimension: 2 },
      { binding: 2, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM },
    ]),
    createPipelineLayoutPacket(30, [20]),
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 0, targets: [{ format: FMT.RGBA8_UNORM }], depthFormat: FMT.DEPTH32_FLOAT }),
    createRenderPipeline2Packet({ id: 42, vsId: 1, fsId: 2, layoutId: 0, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 3, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createBindGroup2Packet(50, 20, [
      { binding: 0, type: 1, id: 12 },
      { binding: 1, type: 1, id: 11 },
      { binding: 2, type: 1, id: 11 },
    ])
  ));

  const rawAliasedBg = proc.bindGroups.get(50);

  // Pass 1 writes depth 12.
  // Pass 2 Draw 1 opens Pass 2 with clean pipeline 42 (no twin, no alias).
  // Pass 2 Draw 2 binds group 50 (stale depth 12 twin + TextureBinding/Storage(write-only) on tex 11).
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({
      colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0, 0, 0, 1] }],
      depthStencil: { textureId: 12, depthLoadOp: 2, depthStoreOp: 1, depthClearValue: 1.0 },
    }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [42]),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [6, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn render-pass sync-scope validation errors');
  const guestPasses = gpu.renderPasses.filter((p) => !p.isTwinCopy);
  // Pass 1 (1 draw) + Pass 2 half 1 (1 draw) + Pass 2 half 2 (1 draw) = 3 guest passes, ZERO 0-draw intermediate passes!
  assert.equal(guestPasses.length, 3, 'must perform exactly ONE atomic reopen for Draw 2 (no intermediate pass)');
  assert.deepEqual(guestPasses.map((p) => p.draws), [1, 1, 1], 'no 0-draw un-aliased intermediate pass');
  assert.equal(
    guestPasses.some((p) => p.bindGroups.some((b) => b.bg === rawAliasedBg)),
    false,
    'raw conflicting bind group must never be bound onto any render pass'
  );
  const pass2Half1EndIdx = gpu.events.findIndex((e) => e.op === 'endRenderPass' && e.rec === guestPasses[1]);
  const twinCopyIdx = gpu.events.findIndex((e) => e.op === 'twinCopyPass');
  const texCopyIdx = gpu.events.findIndex((e) => e.op === 'copyTextureToTexture');
  const pass2Half2BeginIdx = gpu.events.findIndex((e) => e.op === 'beginRenderPass' && e.rec === guestPasses[2]);
  assert.ok(
    pass2Half1EndIdx >= 0 && twinCopyIdx > pass2Half1EndIdx && texCopyIdx > twinCopyIdx && pass2Half2BeginIdx > texCopyIdx,
    'atomic reopen order: end half 1 -> twin copy -> alias copy -> begin half 2'
  );
  assert.equal(lazy.getStats().readSplits, 1);
  assert.equal(lazy.getStats().readRefreshes, 1);
  assert.equal(proc._textureTwins.dirtyCount, 0);

  handler.destroy();
  proc.destroy();
});

test('Bug 1b: mid-pass twin refresh when alreadyResolved===true still re-applies resolvePassAliases instead of binding raw conflicting groups', () => {
  const proto = {};
  installWgpuPassAliasReopenOps(proto, { ...aliasHelpers, canResolverHandleAliasOnEncoder: () => true });
  const target = Object.create(proto);
  Object.assign(target, {
    _scratchReopenResult: { pass: null, aliasRes: null },
    _scratchUnfixableBefore: new Int32Array(5),
    _warnedUnfixableTexMask: 0,
    _reopenSavedVbs: Array.from({ length: 8 }, () => ({ slot: 0, buffer: null, offset: 0, size: 0 })),
    _reopenSavedExtraVbs: [],
    _reopenSavedIb: { buffer: null, format: null, offset: 0, size: 0 },
    _reopenSavedVp: { x: 0, y: 0, w: 0, h: 0, minDepth: 0, maxDepth: 1 },
    _reopenSavedSc: { x: 0, y: 0, w: 0, h: 0 },
    _reopenSavedBc: { r: 0, g: 0, b: 0, a: 0 },
    _flushPendingPostPassMerges: () => {},
    _maybeFlushSubmitChunkAtPassBoundary: () => {},
    _rebindActiveComputeBindGroups: () => {},
    _canReusePassDescScratch: () => false,
    _sanitizeDynamicOffsetsForGroup: (_p, _r, _id, _d, dyn) => dyn,
    _passAliasResolutions: 0,
    _crossDrawPassSplits: 0,
  });

  const gpu = createDawnStrictMockGpu();
  const twins = new TextureTwinManager(gpu.device);
  const depthTex = gpu.device.createTexture({ format: 'depth32float', size: { width: 8, height: 8 }, usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.RENDER_ATTACHMENT });
  const sharedTex = gpu.device.createTexture({ format: 'rgba8unorm', size: { width: 8, height: 8 }, usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC });
  const scratchTex = gpu.device.createTexture({ format: 'rgba8unorm', size: { width: 8, height: 8 }, usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_DST });

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 2, texture: { sampleType: 'float' } },
      { binding: 1, visibility: 2, texture: { sampleType: 'float' } },
      { binding: 2, visibility: 2, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
    ],
  });
  const boundEvents = [];
  const callOrder = [];
  let resolveCalls = 0;

  const processor = {
    _textureTwins: twins,
    _getRenderStateExtension: () => null,
    _resetActivePassState() {},
    _recordOpValidationError(_op, err) { throw err; },
    _passSetPipeline() {},
    _passSetBindGroup(pass, g, bg, dyn) {
      boundEvents.push({ pass, g, bg });
      pass.setBindGroup(g, bg, dyn);
    },
  };
  const lazy = installIfEnabled(processor, true);
  const twinView = twins.getOrCreateTwinView(12, depthTex, null, {}, 'float');
  const origBetween = lazy.betweenFn;
  lazy.betweenFn = (enc) => {
    callOrder.push('betweenFn');
    return origBetween(enc);
  };

  const rawBg = gpu.device.createBindGroup({
    layout: bgl,
    entries: [
      { binding: 0, resource: twinView },
      { binding: 1, resource: sharedTex.createView() },
      { binding: 2, resource: sharedTex.createView() },
    ],
  });
  const remappedBg = gpu.device.createBindGroup({
    layout: bgl,
    entries: [
      { binding: 0, resource: twinView },
      { binding: 1, resource: scratchTex.createView() },
      { binding: 2, resource: sharedTex.createView() },
    ],
  });

  processor._passAliasResolver = {
    resolvePassAliases() {
      resolveCalls += 1;
      callOrder.push('resolvePassAliases');
      return { remappedBindGroups: new Map([[0, remappedBg]]), remappedDynamicOffsets: null, postPassMerges: null };
    },
  };

  const encoder = gpu.device.createCommandEncoder();
  twins.refreshPendingTwins(encoder); // stamps twin dirty for this pass serial
  const initialPass = encoder.beginRenderPass({ colorAttachments: [{ view: gpu.device.createTexture({ format: 'rgba8unorm', size: { width: 8, height: 8 }, usage: 0x10 }).createView(), loadOp: 'load', storeOp: 'store' }] });

  // Simulate alreadyResolved === true & passHasAppliedAliasRemap === true from Draw 1 / pre-open!
  processor._presentState = {
    encoder,
    activePass: initialPass,
    activePassKind: 'render',
    activeRenderPassDesc: { colorAttachments: [{ view: gpu.device.createTexture({ format: 'rgba8unorm', size: { width: 8, height: 8 }, usage: 0x10 }).createView(), loadOp: 'load', storeOp: 'store' }] },
    activeRenderPassAttachments: [],
    bindGroupStateGen: 7,
    aliasResolvedGen: 7,
    aliasResolvedGroups: 4,
    passHasAppliedAliasRemap: true,
    activeGroupBindGroups: [rawBg, null, null, null],
    activeGroupDescs: [
      {
        entries: [
          { binding: 0, isTwinView: true, boundResource: twinView, resource: twinView },
          { binding: 1, isSampledTexture: true, isWritableTexture: false, texture: sharedTex, textureId: 11 },
          { binding: 2, isSampledTexture: false, isWritableTexture: true, texture: sharedTex, textureId: 11 },
        ],
      },
      null,
      null,
      null,
    ],
    activeGroupDynamicOffsets: [null, null, null, null],
  };

  const reopened = target._prepareRenderDrawPassSyncAndAliases(processor);
  reopened.end();
  encoder.finish();

  assert.deepEqual(gpu.validationErrors, [], 'reopened pass must have 0 Dawn validation errors');
  assert.equal(resolveCalls, 1, 'resolvePassAliases must run even when alreadyResolved was true');
  assert.deepEqual(callOrder, ['betweenFn', 'resolvePassAliases'], 'twin refresh runs before alias resolution');
  assert.equal(boundEvents.length, 1);
  assert.equal(boundEvents[0].bg, remappedBg, 'reopened pass must bind remappedBg, never rawBg');
  assert.equal(processor._presentState.passHasAppliedAliasRemap, true);
  assert.equal(lazy.getStats().readSplits, 1);

  // Also verify !canReopen calls twinLazy.noteUnserved() even when needsWithinDrawAlias is true.
  twins.markTextureWritten(12);
  const enc2 = gpu.device.createCommandEncoder();
  twins.refreshPendingTwins(enc2);
  const unReopenablePass = enc2.beginRenderPass({ colorAttachments: [{ view: gpu.device.createTexture({ format: 'rgba8unorm', size: { width: 8, height: 8 }, usage: 0x10 }).createView(), loadOp: 'load', storeOp: 'store' }] });
  processor._presentState.encoder = enc2;
  processor._presentState.activePass = unReopenablePass;
  processor._presentState.activeRenderPassDesc = null;
  processor._presentState.activeRenderPassIsSwapchain = false;
  processor._presentState.bindGroupStateGen = 8;
  processor._presentState.aliasResolvedGen = -1;
  target._prepareRenderDrawPassSyncAndAliases(processor);
  unReopenablePass.end();
  enc2.finish();
  assert.equal(lazy.getStats().unservedReads, 1, '!canReopen must call noteUnserved()');
  assert.equal(twins._depthTwinSources.get(12).lazyEager, true);
});

test('Bug 3: stale slot g >= groupCount holding Storage(write-only) is NOT bound on reopen or lazy materialize, and flushes cleanly when later draw uses g', () => {
  const gpu = createDawnStrictMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
    twinLazy: true,
  });
  const handler = installRenderStatePackets(proc);
  const lazy = installIfEnabled(proc, true);
  assert.ok(lazy, 'twinLazy must be installed');

  proc.executeCommandBuffer(concat(
    createTexture2Packet(10, { usage: TEX_USAGE.RENDER_ATTACHMENT | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(11, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(12, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createTexture2Packet(13, { usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC | TEX_USAGE.COPY_DST }),
    createShaderPacket(1, 0, SIMPLE_VS),
    createShaderPacket(2, 1, TWO_GROUP_READ_FS),
    createShaderPacket(3, 1, THREE_GROUP_WRITE_FS),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]), // sampled
    createBindGroupLayoutPacket(21, [{ binding: 0, visibility: 2, type: 2, subtype: 0, dimension: 2 }]), // sampled
    createBindGroupLayoutPacket(22, [{ binding: 0, visibility: 2, type: 3, subtype: 0, dimension: 2, storageFormat: FMT.RGBA8_UNORM }]), // storage write-only
    createPipelineLayoutPacket(30, [20, 21]), // groupCount = 2
    createPipelineLayoutPacket(31, [20, 21, 22]), // groupCount = 3
    createRenderPipeline2Packet({ id: 40, vsId: 1, fsId: 2, layoutId: 30, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createRenderPipeline2Packet({ id: 41, vsId: 1, fsId: 3, layoutId: 31, targets: [{ format: FMT.RGBA8_UNORM }] }),
    createBindGroup2Packet(50, 20, [{ binding: 0, type: 1, id: 13 }]), // g0: read tex 13 (non-conflicting)
    createBindGroup2Packet(51, 20, [{ binding: 0, type: 1, id: 11 }]), // g0: read tex 11 (conflicts with g2!)
    createBindGroup2Packet(52, 21, [{ binding: 0, type: 1, id: 12 }]), // g1: read tex 12
    createBindGroup2Packet(53, 22, [{ binding: 0, type: 1, id: 11 }])  // g2: Storage(write-only) on tex 11
  ));

  const bgStorageG2 = proc.bindGroups.get(53);

  // Frame 1:
  //   Pass A:
  //     Draw 1: Pipeline 41 (groupCount=3) with g0=50(tex 13), g1=52(tex 12), g2=53(Storage write tex 11).
  //     Draw 2: Pipeline 40 (groupCount=2) with g0=51(TextureBinding tex 11) — stale g2=53 stays in slot 2!
  //             Cross-draw write->read on tex 11 splits Pass A. Reopened pass MUST NOT bind stale g2=53!
  //     Draw 3: Pipeline 41 (groupCount=3) with g0=50(tex 13) WITHOUT re-setting g2!
  //             Deferred g2=53 MUST flush cleanly for Draw 3 (after cross-draw read->write split on tex 11)!
  //   Pass B (lazy materialize Draw 1):
  //     Stale g2=53 is still in activeGroupBindGroups[2] from Pass A, while Pass B Draw 1 uses
  //     Pipeline 40 (groupCount=2) with g0=51(TextureBinding tex 11) -> MUST NOT bind stale g2=53!
  proc.executeCommandBuffer(concat(
    packet(OPCODES.BEGIN_FRAME),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0, 0, 0, 1] }] }),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    setBindGroup2Packet(0, 50),
    setBindGroup2Packet(1, 52),
    setBindGroup2Packet(2, 53),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 51),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    u32Packet(OPCODES.SET_PIPELINE, [41]),
    setBindGroup2Packet(0, 50),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    beginRenderPassPacket({ colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }] }),
    u32Packet(OPCODES.SET_PIPELINE, [40]),
    setBindGroup2Packet(0, 51),
    setBindGroup2Packet(1, 52),
    u32Packet(OPCODES.DRAW, [3, 1, 0, 0]),
    packet(V2_OPCODES.END_RENDER_PASS),
    packet(OPCODES.PRESENT)
  ));

  assert.deepEqual(gpu.validationErrors, [], 'zero Dawn render-pass sync-scope validation errors');
  const guestPasses = gpu.renderPasses.filter((p) => !p.isTwinCopy);
  assert.equal(guestPasses.length, 4, 'Pass A splits into 3 (Draw1 write -> Draw2 read -> Draw3 write) + Pass B (1)');
  // Pass A Draw 2 (guestPasses[1]) must NOT bind stale slot 2!
  assert.equal(
    guestPasses[1].bindGroups.some((b) => b.g === 2 || b.bg === bgStorageG2),
    false,
    'Draw 2 reopened pass (groupCount=2) must not bind stale slot 2'
  );
  // Pass A Draw 3 (guestPasses[2]) MUST have deferred slot 2 bound!
  assert.equal(
    guestPasses[2].bindGroups.some((b) => b.g === 2 && b.bg === bgStorageG2),
    true,
    'Draw 3 (groupCount=3) must receive deferred slot 2'
  );
  // Pass B Draw 1 (guestPasses[3]) must NOT bind stale slot 2!
  assert.equal(
    guestPasses[3].bindGroups.some((b) => b.g === 2 || b.bg === bgStorageG2),
    false,
    'Pass B lazy-materialized pass (groupCount=2) must not bind stale slot 2'
  );

  handler.destroy();
  proc.destroy();
});

test('LazyTwinRefresh.needsReadRefresh cache does not skip higher groupCount at the same bindGroupStateGen', () => {
  const gpu = createDawnStrictMockGpu();
  const twins = new TextureTwinManager(gpu.device);
  const processor = { _textureTwins: twins };
  const lazy = installIfEnabled(processor, true);
  const depthTex = gpu.device.createTexture({ format: 'depth32float', size: { width: 8, height: 8 }, usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.RENDER_ATTACHMENT });
  const twinView = twins.getOrCreateTwinView(99, depthTex, null, {}, 'float');
  const enc = gpu.device.createCommandEncoder();
  twins.refreshPendingTwins(enc);

  const ps = { bindGroupStateGen: 5 };
  const descs = [
    { entries: [] },
    { entries: [{ isTwinView: true, boundResource: twinView, resource: twinView }] },
  ];
  assert.equal(lazy.needsReadRefresh(ps, descs, 1), false, 'slot 0 has no dirty twins');
  assert.equal(lazy.needsReadRefresh(ps, descs, 2), true, 'increasing groupCount to 2 must detect dirty twin in slot 1');
  enc.finish();
});
