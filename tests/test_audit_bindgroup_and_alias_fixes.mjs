import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const codecMod = require('../web/workers/bind_group_packet_codec.js');
const aliasMod = require('../web/workers/wgpu_pass_alias_resolver.js');
const rsMod = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES: V1_OPCODES } = require('../web/workers/wgpu_worker.js');

const OPCODES = { ...V1_OPCODES, ...rsMod.V2_OPCODES };
const { TEXTURE_FORMAT_NAMES } = rsMod;
const { PassAliasResolver, hasRenderAttachmentTextureConflict } = aliasMod;

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const TEX_COPY_SRC = 0x01;
const TEX_COPY_DST = 0x02;
const TEX_TEXTURE_BINDING = 0x04;
const TEX_STORAGE_BINDING = 0x08;
const TEX_RENDER_ATTACHMENT = 0x10;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx >= 0, `unknown texture format ${name}`);
  return idx;
}

function concat(...chunks) {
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

function packet(opcode, payloadBytes) {
  const payload =
    payloadBytes instanceof Uint8Array
      ? payloadBytes
      : new Uint8Array(payloadBytes.buffer, payloadBytes.byteOffset, payloadBytes.byteLength);
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function u32Packet(opcode, words) {
  const buf = new Uint8Array(words.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return packet(opcode, buf);
}

function bufferPacket(id, usage, size) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, buf);
}

function destroyResourcePacket(id) {
  return u32Packet(OPCODES.DESTROY_RESOURCE, [id]);
}

function bindGroupLayoutPacket(id, entries, { flags = 0, contentId = 0n } = {}) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, flags, true);
  dv.setBigUint64(16, contentId, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.visibility ?? 0x7, true);
    dv.setUint8(o + 8, e.type);
    dv.setUint8(o + 9, e.subtype || 0);
    dv.setUint8(o + 10, e.dimension || 0);
    dv.setUint8(o + 11, e.flags || 0);
    dv.setUint8(o + 12, e.storageFormat || 0);
    dv.setUint16(o + 14, e.bindingArraySize || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.minBindingSize || 0), true);
  });
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function bindGroup2Packet(id, layoutId, entries, flags = 0) {
  const buf = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  dv.setUint32(12, flags, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.type || 0, true);
    dv.setUint32(o + 8, e.resourceId || 0, true);
    dv.setUint16(o + 12, e.arrayIndex || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(OPCODES.CREATE_BIND_GROUP2, buf);
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynamicOffsets = []) {
  const buf = new Uint8Array(16 + dynamicOffsets.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, groupIndex, true);
  dv.setUint32(4, bindGroupId, true);
  dv.setUint32(8, dynamicOffsets.length, true);
  for (let i = 0; i < dynamicOffsets.length; i += 1) {
    dv.setUint32(16 + i * 4, dynamicOffsets[i] >>> 0, true);
  }
  return packet(OPCODES.SET_BIND_GROUP2, buf);
}

function createStrictValidationDevice() {
  let nextHandle = 1;
  const validationErrors = [];
  const createdBindGroups = [];
  const createdTextures = [];
  const createdViews = [];
  const setBindGroupCalls = [];

  const limits = {
    maxBufferSize: 256 * 1024 * 1024,
    maxUniformBufferBindingSize: 65536,
    maxStorageBufferBindingSize: 134217728,
    minUniformBufferOffsetAlignment: 256,
    minStorageBufferOffsetAlignment: 256,
    maxComputeWorkgroupsPerDimension: 65535,
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 8,
    maxUniformBuffersPerShaderStage: 12,
  };

  const fail = (msg) => {
    validationErrors.push(msg);
  };

  const device = {
    limits,
    features: new Set(['depth32float-stencil8']),
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
    },
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const size = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] ?? 1, depthOrArrayLayers: desc.size[2] ?? 1 }
        : {
            width: desc.size?.width ?? 1,
            height: desc.size?.height ?? 1,
            depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
          };
      // Dawn forbids viewFormats on depth/stencil textures.
      if (
        desc.viewFormats &&
        desc.viewFormats.length > 0 &&
        aliasMod.isDepthOrStencilFormat(desc.format)
      ) {
        fail(`createTexture(${desc.format}) must not specify viewFormats`);
      }
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers,
        mipLevelCount: desc.mipLevelCount ?? 1,
        sampleCount: desc.sampleCount ?? 1,
        dimension: desc.dimension ?? '2d',
        format: desc.format,
        usage: desc.usage,
        desc: { ...desc, size },
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
        createView(vd = {}) {
          const aspect = vd.aspect || 'all';
          const baseMip = vd.baseMipLevel ?? 0;
          const mipCount = vd.mipLevelCount ?? tex.mipLevelCount - baseMip;
          const baseLayer = vd.baseArrayLayer ?? 0;
          const layerCount =
            vd.arrayLayerCount ??
            (tex.dimension === '3d' || tex.dimension === '1d'
              ? 1
              : tex.depthOrArrayLayers - baseLayer);
          if (
            aspect === 'depth-only' &&
            vd.format &&
            (vd.format === 'depth24plus-stencil8' || vd.format === 'depth32float-stencil8')
          ) {
            fail(`createView(${tex.format}) depth-only view cannot keep combined format ${vd.format}`);
          }
          const view = {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            format: vd.format || tex.format,
            dimension: vd.dimension || (tex.depthOrArrayLayers > 1 ? '2d-array' : '2d'),
            aspect,
            baseMipLevel: baseMip,
            mipLevelCount: mipCount,
            baseArrayLayer: baseLayer,
            arrayLayerCount: layerCount,
            viewDesc: { ...vd },
            destroyed: false,
          };
          createdViews.push(view);
          return view;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, entries: desc.entries || [] };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      const layoutEntries = new Map();
      if (desc.layout && Array.isArray(desc.layout.entries)) {
        for (const le of desc.layout.entries) layoutEntries.set(le.binding, le);
      }
      for (const e of desc.entries || []) {
        const le = layoutEntries.get(e.binding);
        if (le && le.buffer && e.resource && e.resource.buffer) {
          const buf = e.resource.buffer;
          if (buf.destroyed) {
            fail(`createBindGroup binding ${e.binding}: buffer is destroyed`);
          }
          const reqUsage = le.buffer.type === 'uniform' ? BUF_UNIFORM : BUF_STORAGE;
          if ((buf.usage & reqUsage) === 0) {
            fail(
              `createBindGroup binding ${e.binding}: buffer usage 0x${buf.usage.toString(16)} lacks 0x${reqUsage.toString(16)}`
            );
          }
          const off = e.resource.offset || 0;
          const sz = e.resource.size !== undefined ? e.resource.size : buf.size - off;
          if (off + sz > buf.size) {
            fail(`createBindGroup binding ${e.binding}: offset ${off} + size ${sz} > buf.size ${buf.size}`);
          }
        }
      }
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: (desc.entries || []).map((e) => ({ binding: e.binding, resource: e.resource })),
        destroyed: false,
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        ops,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
        },
        copyTextureToTexture(src, dst, copySize) {
          if (aliasMod.isDepthOrStencilFormat(src.texture.format)) {
            if (src.texture.sampleCount > 1 || dst.texture.sampleCount > 1) {
              fail(`copyTextureToTexture depth MSAA forbidden (${src.texture.format})`);
            }
            const mip = src.mipLevel || 0;
            const mipW = Math.max(1, src.texture.width >>> mip);
            const mipH = Math.max(1, src.texture.height >>> mip);
            if (
              (src.origin?.x || 0) !== 0 ||
              (src.origin?.y || 0) !== 0 ||
              copySize.width !== mipW ||
              copySize.height !== mipH
            ) {
              fail(
                `copyTextureToTexture depth partial-mip forbidden: got ${copySize.width}x${copySize.height}, expected ${mipW}x${mipH}`
              );
            }
            if (src.aspect && src.aspect !== 'all') {
              fail(`copyTextureToTexture depth source aspect must be 'all', got ${src.aspect}`);
            }
          }
          ops.push({ op: 'copyTextureToTexture', src, dst, copySize });
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(index, bg, dynOffsets = []) {
              // Validate dynamic offsets against GPUBindGroup buffer ranges per WebGPU spec.
              const layoutEntries = (bg.layout && bg.layout.entries) || [];
              let dynIdx = 0;
              for (const le of layoutEntries) {
                if (le.buffer && le.buffer.hasDynamicOffset) {
                  const entry = bg.entries.find((e) => e.binding === le.binding);
                  const dynOff = dynOffsets[dynIdx] || 0;
                  if (entry && entry.resource && entry.resource.buffer) {
                    const buf = entry.resource.buffer;
                    const baseOff = entry.resource.offset || 0;
                    const effSize =
                      entry.resource.size !== undefined ? entry.resource.size : buf.size - baseOff;
                    if (baseOff + dynOff + effSize > buf.size) {
                      fail(
                        `setBindGroup(${index}) dyn[${dynIdx}]: baseOff(${baseOff}) + dynOff(${dynOff}) + effSize(${effSize}) > buf.size(${buf.size})`
                      );
                    }
                  }
                  dynIdx += 1;
                }
              }
              setBindGroupCalls.push({ index, bg, dynOffsets: Array.from(dynOffsets) });
            },
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return { ops };
        },
      };
    },
  };

  const swapTex = device.createTexture({
    size: { width: 128, height: 128, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_RENDER_ATTACHMENT | TEX_COPY_DST,
  });
  const ctx = {
    getCurrentTexture() {
      return swapTex;
    },
  };

  return { device, ctx, validationErrors, createdBindGroups, createdTextures, createdViews, setBindGroupCalls };
}

function flushPassCommandsToComputePass(proc, device) {
  const pass = device.createCommandEncoder().beginComputePass();
  const ctl = { pass };
  const cmds = proc._passCommands.splice(0);
  for (const cmd of cmds) {
    if (cmd && typeof cmd.run === 'function') {
      cmd.run(ctl);
    }
  }
  pass.end();
}

// ============================================================================
// Fix 1: Whole-buffer dynamic-offset OOB fix (bind_group_packet_codec.js)
// ============================================================================

test('Fix 1: whole-buffer dynamic-offset binding records remaining buffer size and clamps non-zero dynamic offsets to 0', () => {
  const mock = createStrictValidationDevice();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(proc);

  // Layout 1: binding 0 = dynamic uniform (minBindingSize=64), binding 1 = dynamic storage (minBindingSize=64),
  //           binding 2 = dynamic uniform with explicit 256B slice (minBindingSize=64).
  const stream = concat(
    bufferPacket(10, BUF_UNIFORM | BUF_COPY_DST, 1024),
    bufferPacket(11, BUF_STORAGE | BUF_COPY_DST, 1024),
    bufferPacket(12, BUF_UNIFORM | BUF_COPY_DST, 1024),
    bindGroupLayoutPacket(1, [
      { binding: 0, type: 0, subtype: 0, flags: 1, minBindingSize: 64 }, // uniform + dynamic
      { binding: 1, type: 0, subtype: 1, flags: 1, minBindingSize: 64 }, // storage + dynamic
      { binding: 2, type: 0, subtype: 0, flags: 1, minBindingSize: 64 }, // uniform + dynamic
    ]),
    bindGroup2Packet(100, 1, [
      // Whole-buffer binding at offset 0 (size = 0 -> realResource.size omitted)
      { binding: 0, resourceId: 10, type: 0, offset: 0, size: 0 },
      // Whole-buffer binding at offset 256 (size = 0 -> realResource.size omitted; remaining = 768)
      { binding: 1, resourceId: 11, type: 0, offset: 256, size: 0 },
      // Explicit-size 256B binding at offset 0 (allows dynamicOffset up to 768)
      { binding: 2, resourceId: 12, type: 0, offset: 0, size: 256 },
    ])
  );

  proc.executeCommandBuffer(stream);
  const desc = handler.bindGroupDescriptors.get(100);
  assert.ok(desc && Array.isArray(desc.dynamicSlotMeta), 'dynamicSlotMeta must be populated');

  // Verify whole-buffer slots recorded bufferSize - baseOffset (NOT minBindingSize=64).
  assert.equal(desc.dynamicSlotMeta[0].baseOffset, 0);
  assert.equal(desc.dynamicSlotMeta[0].bindingSize, 1024);
  assert.equal(desc.dynamicSlotMeta[0].bufferSize, 1024);
  assert.equal(desc.dynamicSlotMeta[0].isDummy, false);

  assert.equal(desc.dynamicSlotMeta[1].baseOffset, 256);
  assert.equal(desc.dynamicSlotMeta[1].bindingSize, 768);
  assert.equal(desc.dynamicSlotMeta[1].bufferSize, 1024);
  assert.equal(desc.dynamicSlotMeta[1].isDummy, false);

  assert.equal(desc.dynamicSlotMeta[2].baseOffset, 0);
  assert.equal(desc.dynamicSlotMeta[2].bindingSize, 256);
  assert.equal(desc.dynamicSlotMeta[2].bufferSize, 1024);
  assert.equal(desc.dynamicSlotMeta[2].isDummy, false);

  // Sanitize dynamic offsets:
  // - slot 0 (whole-buffer 1024B): 256 -> clamped to 0
  // - slot 1 (whole-buffer from 256, remaining 768B): 256 -> clamped to 0
  // - slot 2 (explicit 256B slice in 1024B buffer): 512 -> kept at 512!
  const sanitized = codecMod.sanitizeExplicitDynamicOffsets(handler, 100, desc, [256, 256, 512]);
  assert.deepEqual(sanitized, [0, 0, 512]);

  // And explicit-size slot with OOB dynamic offset 1024 -> clamped to 768.
  const sanitizedOob = codecMod.sanitizeExplicitDynamicOffsets(handler, 100, desc, [512, 512, 1024]);
  assert.deepEqual(sanitizedOob, [0, 0, 768]);

  // Execute through SetBindGroup2 and flush pass commands against strict Dawn validator.
  proc.executeCommandBuffer(setBindGroup2Packet(0, 100, [256, 512, 512]));
  flushPassCommandsToComputePass(proc, mock.device);
  assert.deepEqual(mock.validationErrors, []);
  assert.equal(mock.setBindGroupCalls.length, 1);
  assert.deepEqual(mock.setBindGroupCalls[0].dynOffsets, [0, 0, 512]);
});

// ============================================================================
// Fix 2a & 2b: Recreated buffer usage gating & full dynamicSlotMeta refresh
// ============================================================================

test('Fix 2a: rebuildStaleBindGroupForSetBindGroup gates recreated buffers on required STORAGE/UNIFORM usage', () => {
  const mock = createStrictValidationDevice();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(proc);
  // Disable replay bind-group entry lookup so rebuildStaleBindGroupForSetBindGroup uses direct descriptor rebuild.
  if (proc._deviceRecovery) {
    proc._deviceRecovery.getReplayBindGroupEntry = () => null;
  }

  const initStream = concat(
    bufferPacket(10, BUF_STORAGE | BUF_COPY_DST, 1024),
    bufferPacket(11, BUF_UNIFORM | BUF_COPY_DST, 1024),
    bindGroupLayoutPacket(2, [
      { binding: 0, type: 0, subtype: 1, flags: 1, minBindingSize: 64 }, // storage + dynamic
      { binding: 1, type: 0, subtype: 0, flags: 1, minBindingSize: 64 }, // uniform + dynamic
    ]),
    bindGroup2Packet(101, 2, [
      { binding: 0, resourceId: 10, type: 0, offset: 0, size: 256 },
      { binding: 1, resourceId: 11, type: 0, offset: 0, size: 256 },
    ])
  );
  proc.executeCommandBuffer(initStream);

  // Recreate both buffers at the same IDs with INCOMPATIBLE usage bits (keep bind group 101 in
  // proc.bindGroups so SetBindGroup2 runs rebuildStaleBindGroupForSetBindGroup directly!).
  const oldBuf10 = proc.buffers.get(10);
  const oldBuf11 = proc.buffers.get(11);
  oldBuf10.destroy();
  oldBuf11.destroy();
  const wrongUsageForStorage = mock.device.createBuffer({
    size: 1024,
    usage: BUF_UNIFORM | BUF_COPY_DST, // lacks STORAGE (0x80)
  });
  const wrongUsageForUniform = mock.device.createBuffer({
    size: 1024,
    usage: BUF_STORAGE | BUF_COPY_DST, // lacks UNIFORM (0x40)
  });
  proc.buffers.set(10, wrongUsageForStorage);
  proc.buffers.set(11, wrongUsageForUniform);
  if (proc._bufferMeta) {
    proc._bufferMeta.set(10, { usage: wrongUsageForStorage.usage, byteSize: 1024 });
    proc._bufferMeta.set(11, { usage: wrongUsageForUniform.usage, byteSize: 1024 });
  }

  proc.executeCommandBuffer(setBindGroup2Packet(0, 101, [256, 256]));
  flushPassCommandsToComputePass(proc, mock.device);

  assert.deepEqual(mock.validationErrors, [], 'recreated wrong-usage buffers must never fail Dawn validation');
  const desc = handler.bindGroupDescriptors.get(101);
  assert.equal(desc.resources[0].isDummy, true, 'storage slot must fall back to dummy');
  assert.equal(desc.resources[1].isDummy, true, 'uniform slot must fall back to dummy');
  assert.equal(desc.dynamicSlotMeta[0].isDummy, true);
  assert.equal(desc.dynamicSlotMeta[1].isDummy, true);
  assert.deepEqual(mock.setBindGroupCalls[0].dynOffsets, [0, 0]);
});

test('Fix 2b: rebuildStaleBindGroupForSetBindGroup refreshes all dynamicSlotMeta fields on non-dummy rebuild', () => {
  const mock = createStrictValidationDevice();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(proc);
  if (proc._deviceRecovery) {
    proc._deviceRecovery.getReplayBindGroupEntry = () => null;
  }

  // Scenario A: buffer 20 starts at 2048B (explicit 256B slice), then is destroyed and recreated at 512B.
  // Scenario B: buffer 21 is initially missing (dummy), then materialized at 1024B as whole-buffer.
  // Scenario C: buffer 22 starts at 1024B (explicit 256B slice), then recreated undersized at 128B (zero-padded to 256B).
  const initStream = concat(
    bufferPacket(20, BUF_UNIFORM | BUF_COPY_DST, 2048),
    bufferPacket(22, BUF_UNIFORM | BUF_COPY_SRC | BUF_COPY_DST, 1024),
    bindGroupLayoutPacket(3, [
      { binding: 0, type: 0, subtype: 0, flags: 1, minBindingSize: 64 },
      { binding: 1, type: 0, subtype: 0, flags: 1, minBindingSize: 64 },
      { binding: 2, type: 0, subtype: 0, flags: 1, minBindingSize: 256 },
    ]),
    bindGroup2Packet(102, 3, [
      { binding: 0, resourceId: 20, type: 0, offset: 0, size: 256 },
      { binding: 1, resourceId: 21, type: 0, offset: 0, size: 0 }, // missing initially -> dummy
      { binding: 2, resourceId: 22, type: 0, offset: 0, size: 256 },
    ])
  );
  proc.executeCommandBuffer(initStream);

  const desc = handler.bindGroupDescriptors.get(102);
  assert.equal(desc.dynamicSlotMeta[0].bufferSize, 2048);
  assert.equal(desc.dynamicSlotMeta[1].isDummy, true);
  assert.equal(desc.dynamicSlotMeta[2].bufferSize, 1024);

  // Recreate buffer 20 smaller (512B), materialize buffer 21 (1024B), and recreate buffer 22 undersized (128B -> zero-padded 256B)
  // while keeping bind group 102 in proc.bindGroups so SetBindGroup2 invokes rebuildStaleBindGroupForSetBindGroup!
  proc.buffers.get(20).destroy();
  proc.buffers.get(22).destroy();
  const buf20Small = mock.device.createBuffer({ size: 512, usage: BUF_UNIFORM | BUF_COPY_DST });
  const buf21New = mock.device.createBuffer({ size: 1024, usage: BUF_UNIFORM | BUF_COPY_DST });
  const buf22Tiny = mock.device.createBuffer({
    size: 128,
    usage: BUF_UNIFORM | BUF_COPY_SRC | BUF_COPY_DST,
  });
  proc.buffers.set(20, buf20Small);
  proc.buffers.set(21, buf21New);
  proc.buffers.set(22, buf22Tiny);
  if (proc._bufferMeta) {
    proc._bufferMeta.set(20, { usage: buf20Small.usage, byteSize: 512 });
    proc._bufferMeta.set(21, { usage: buf21New.usage, byteSize: 1024 });
    proc._bufferMeta.set(22, { usage: buf22Tiny.usage, byteSize: 128 });
  }

  // Pass dynamic offsets that WOULD have OOB'd the shrunk/whole-buffer/zero-padded buffers if dynamicSlotMeta were stale!
  proc.executeCommandBuffer(setBindGroup2Packet(0, 102, [1024, 256, 256]));
  flushPassCommandsToComputePass(proc, mock.device);

  assert.deepEqual(mock.validationErrors, [], 'refreshed dynamicSlotMeta must prevent all Dawn OOB errors');

  const refreshedDesc = handler.bindGroupDescriptors.get(102);
  // Slot 0: shrunk from 2048 -> 512, bindingSize 256 -> dynamicOffset 1024 clamped to 256
  assert.equal(refreshedDesc.dynamicSlotMeta[0].isDummy, false);
  assert.equal(refreshedDesc.dynamicSlotMeta[0].baseOffset, 0);
  assert.equal(refreshedDesc.dynamicSlotMeta[0].bindingSize, 256);
  assert.equal(refreshedDesc.dynamicSlotMeta[0].bufferSize, 512);

  // Slot 1: materialized whole-buffer 1024B -> isDummy flipped to false, bindingSize=1024, bufferSize=1024 -> dynOffset 256 clamped to 0
  assert.equal(refreshedDesc.dynamicSlotMeta[1].isDummy, false);
  assert.equal(refreshedDesc.dynamicSlotMeta[1].baseOffset, 0);
  assert.equal(refreshedDesc.dynamicSlotMeta[1].bindingSize, 1024);
  assert.equal(refreshedDesc.dynamicSlotMeta[1].bufferSize, 1024);

  // Slot 2: zero-padded 256B copy -> bindingSize=256, bufferSize=256 -> dynOffset 256 clamped to 0
  assert.equal(refreshedDesc.dynamicSlotMeta[2].isDummy, false);
  assert.equal(refreshedDesc.dynamicSlotMeta[2].baseOffset, 0);
  assert.equal(refreshedDesc.dynamicSlotMeta[2].bindingSize, 256);
  assert.equal(refreshedDesc.dynamicSlotMeta[2].bufferSize, 256);

  assert.deepEqual(mock.setBindGroupCalls[0].dynOffsets, [256, 0, 0]);
});

// ============================================================================
// Fix 2c: remapPickResourceForBinding forces mipLevelCount: 1 on recreated storage-texture
// ============================================================================

test('Fix 2c: remapPickResourceForBinding forces mipLevelCount=1 on recreated storage-texture while preserving sampled mipchains', () => {
  const oldStorageTex = { kind: 'GPUTexture', id: 'old-st', mipLevelCount: 4, destroyed: false };
  const newStorageTex = { kind: 'GPUTexture', id: 'new-st', mipLevelCount: 4, destroyed: false };
  const oldSampledTex = { kind: 'GPUTexture', id: 'old-smp', mipLevelCount: 4, destroyed: false };
  const newSampledTex = { kind: 'GPUTexture', id: 'new-smp', mipLevelCount: 4, destroyed: false };

  const viewCalls = [];
  const textures = new Map([
    [50, newStorageTex],
    [51, newStorageTex],
    [52, newSampledTex],
  ]);

  const fakeHandler = {
    processor: { textures },
    _packetError: null,
    _textureView(texId, vd) {
      viewCalls.push({ texId, vd: vd ? { ...vd } : null });
      return {
        kind: 'GPUTextureView',
        texture: textures.get(texId),
        viewDesc: vd ? { ...vd } : {},
        destroyed: false,
      };
    },
  };

  // Case 1: recreated storage-texture with viewDesc unset -> must force mipLevelCount: 1.
  const used1 = new Set();
  const picked1 = codecMod.remapPickResourceForBinding(
    fakeHandler,
    { binding: 0, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba8unorm', access: 'write-only' },
    [
      {
        binding: 0,
        kind: 'storage-texture',
        resource: { kind: 'GPUTextureView', texture: oldStorageTex, destroyed: false },
        planeTextureId: 50,
        textureObj: oldStorageTex,
        textureUsage: TEX_STORAGE_BINDING,
        textureFormat: 'rgba8unorm',
        textureDimension: '2d',
        viewDimension: '2d',
        viewDesc: null,
        multisampled: false,
      },
    ],
    used1,
    null,
    1,
    true
  );
  assert.ok(picked1 && picked1.texture === newStorageTex);
  assert.equal(viewCalls[0].texId, 50);
  assert.equal(viewCalls[0].vd.mipLevelCount, 1);

  // Case 2: recreated storage-texture with viewDesc having baseMipLevel: 2 but no mipLevelCount -> must preserve baseMipLevel and force mipLevelCount: 1.
  const used2 = new Set();
  const picked2 = codecMod.remapPickResourceForBinding(
    fakeHandler,
    { binding: 1, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba8unorm', access: 'write-only' },
    [
      {
        binding: 1,
        kind: 'storage-texture',
        resource: { kind: 'GPUTextureView', texture: oldStorageTex, destroyed: false },
        planeTextureId: 51,
        textureObj: oldStorageTex,
        textureUsage: TEX_STORAGE_BINDING,
        textureFormat: 'rgba8unorm',
        textureDimension: '2d',
        viewDimension: '2d',
        viewDesc: { dimension: '2d', baseMipLevel: 2 },
        multisampled: false,
      },
    ],
    used2,
    null,
    1,
    true
  );
  assert.ok(picked2 && picked2.texture === newStorageTex);
  assert.equal(viewCalls[1].texId, 51);
  assert.equal(viewCalls[1].vd.baseMipLevel, 2);
  assert.equal(viewCalls[1].vd.mipLevelCount, 1);

  // Case 3: recreated sampled texture with viewDesc unset -> must NOT force mipLevelCount: 1 (lossless full mipchain!).
  const used3 = new Set();
  const picked3 = codecMod.remapPickResourceForBinding(
    fakeHandler,
    { binding: 2, kind: 'texture', viewDimension: '2d', sampleType: 'float' },
    [
      {
        binding: 2,
        kind: 'texture',
        resource: { kind: 'GPUTextureView', texture: oldSampledTex, destroyed: false },
        planeTextureId: 52,
        textureObj: oldSampledTex,
        textureUsage: TEX_TEXTURE_BINDING,
        textureFormat: 'rgba8unorm',
        textureDimension: '2d',
        viewDimension: '2d',
        viewDesc: null,
        multisampled: false,
      },
    ],
    used3,
    null,
    1,
    true
  );
  assert.ok(picked3 && picked3.texture === newSampledTex);
  assert.equal(viewCalls[2].texId, 52);
  assert.equal(viewCalls[2].vd.mipLevelCount, undefined, 'sampled texture refresh must preserve full mipchain');
});

// ============================================================================
// Fix 3: Render-pass attachment vs bind-group texture aliasing (wgpu_pass_alias_resolver.js)
// ============================================================================

test('Fix 3a: color render attachment aliasing sampled TextureBinding copies to scratch and respects disjoint mips/layers', () => {
  const mock = createStrictValidationDevice();
  const resolver = new PassAliasResolver(mock.device);

  const colorRT = mock.device.createTexture({
    size: { width: 512, height: 256, depthOrArrayLayers: 2 },
    mipLevelCount: 3,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: TEX_RENDER_ATTACHMENT | TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const otherTex = mock.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const bgl = mock.device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: 0x2, texture: { sampleType: 'float', viewDimension: '2d' } }],
  });

  // 1. Overlapping mip 0, layer 0 (matched by object identity): must copy and rebuild bind group!
  const mip0View = colorRT.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 });
  const groupsOverlap = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'texture',
          texture: colorRT,
          textureId: 100,
          resource: mip0View,
          boundResource: mip0View,
          viewDesc: { dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isSampledTexture: true,
        },
      ],
    },
  ];
  const colorAttMip0 = [
    {
      texture: colorRT,
      textureId: 100,
      format: 'rgba8unorm',
      width: 512,
      height: 256,
      depthOrArrayLayers: 2,
      sampleCount: 1,
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
      isColor: true,
      writableDepth: false,
      writableStencil: false,
    },
  ];

  assert.equal(hasRenderAttachmentTextureConflict(groupsOverlap, colorAttMip0), true);
  const enc1 = mock.device.createCommandEncoder();
  const res1 = resolver.resolvePassAliases(enc1, groupsOverlap, null, colorAttMip0);
  assert.ok(res1 !== null, 'overlapping color attachment alias must be resolved');
  assert.equal(res1.remappedGroupMask, 1);
  assert.ok(res1.remappedBindGroups[0]);
  const copies1 = enc1.ops.filter((o) => o.op === 'copyTextureToTexture');
  assert.equal(copies1.length, 1);
  assert.equal(copies1[0].src.texture, colorRT);
  assert.equal(copies1[0].src.mipLevel, 0);
  assert.deepEqual(copies1[0].copySize, { width: 512, height: 256, depthOrArrayLayers: 1 });
  assert.notEqual(res1.remappedBindGroups[0].entries[0].resource.texture, colorRT);
  assert.deepEqual(mock.validationErrors, []);

  // 2. Match by positive textureId ONLY (entry.texture omitted, attachment provides live texture).
  const groupsByIdOnly = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'texture',
          texture: null,
          textureId: 100,
          resource: mip0View,
          boundResource: mip0View,
          viewDesc: { dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
          isSampledTexture: true,
        },
      ],
    },
  ];
  assert.equal(hasRenderAttachmentTextureConflict(groupsByIdOnly, colorAttMip0), true);
  const encById = mock.device.createCommandEncoder();
  const resById = resolver.resolvePassAliases(encById, groupsByIdOnly, null, colorAttMip0);
  assert.ok(resById !== null && resById.remappedGroupMask === 1);
  assert.equal(encById.ops.filter((o) => o.op === 'copyTextureToTexture').length, 1);

  // 3. Disjoint mip (attachment writes mip 1, sampled reads mip 0): zero conflicts, zero copies!
  const colorAttMip1 = [{ ...colorAttMip0[0], baseMipLevel: 1, mipLevelCount: 1 }];
  assert.equal(hasRenderAttachmentTextureConflict(groupsOverlap, colorAttMip1), false);
  const encDisjointMip = mock.device.createCommandEncoder();
  assert.equal(resolver.resolvePassAliases(encDisjointMip, groupsOverlap, null, colorAttMip1), null);
  assert.equal(encDisjointMip.ops.length, 0);

  // 4. Disjoint layer (attachment writes layer 1, sampled reads layer 0): zero conflicts, zero copies!
  const colorAttLayer1 = [{ ...colorAttMip0[0], baseArrayLayer: 1, arrayLayerCount: 1 }];
  assert.equal(hasRenderAttachmentTextureConflict(groupsOverlap, colorAttLayer1), false);
  const encDisjointLayer = mock.device.createCommandEncoder();
  assert.equal(resolver.resolvePassAliases(encDisjointLayer, groupsOverlap, null, colorAttLayer1), null);
  assert.equal(encDisjointLayer.ops.length, 0);

  // 5. Non-writable attachment (read-only) and detached dummy/twin sampled entry: zero conflicts!
  const readOnlyAtt = [{ ...colorAttMip0[0], isColor: false, writableDepth: false, writableStencil: false }];
  assert.equal(hasRenderAttachmentTextureConflict(groupsOverlap, readOnlyAtt), false);
  const encReadOnly = mock.device.createCommandEncoder();
  assert.equal(resolver.resolvePassAliases(encReadOnly, groupsOverlap, null, readOnlyAtt), null);

  const dummyGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [{ ...groupsOverlap[0].entries[0], isDummy: true }],
    },
  ];
  assert.equal(hasRenderAttachmentTextureConflict(dummyGroups, colorAttMip0), false);
  assert.equal(resolver.resolvePassAliases(mock.device.createCommandEncoder(), dummyGroups, null, colorAttMip0), null);

  // 6. Fast-path when two sampled bindings share `otherTex` while attachment is `colorRT` (no conflict).
  const otherView = otherTex.createView();
  const fastHitsBefore = resolver.getStats().fastPathHits;
  const encNoConflict = mock.device.createCommandEncoder();
  const resNoConflict = resolver.resolvePassAliases(
    encNoConflict,
    [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          { binding: 0, type: 'texture', texture: otherTex, textureId: 200, resource: otherView, isSampledTexture: true },
          { binding: 1, type: 'texture', texture: otherTex, textureId: 200, resource: otherView, isSampledTexture: true },
        ],
      },
    ],
    null,
    colorAttMip0
  );
  assert.equal(resNoConflict, null);
  assert.equal(resolver.getStats().fastPathHits, fastHitsBefore + 1);
  assert.deepEqual(mock.validationErrors, []);
});

test('Fix 3b: 1x-MSAA whole-mip depth scratch copies succeed for all 5 depth formats and refuse MSAA/stencil/partial-mip', () => {
  const mock = createStrictValidationDevice();
  const resolver = new PassAliasResolver(mock.device);
  const bgl = mock.device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: 0x2, texture: { sampleType: 'depth', viewDimension: '2d' } }],
  });

  const validCases = [
    { format: 'depth32float', aspect: 'all', expectedViewFmt: 'depth32float' },
    { format: 'depth32float', aspect: 'depth-only', expectedViewFmt: 'depth32float' },
    { format: 'depth24plus', aspect: 'all', expectedViewFmt: 'depth24plus' },
    { format: 'depth16unorm', aspect: 'all', expectedViewFmt: 'depth16unorm' },
    { format: 'depth24plus-stencil8', aspect: 'depth-only', expectedViewFmt: 'depth24plus' },
    { format: 'depth32float-stencil8', aspect: 'depth-only', expectedViewFmt: 'depth32float' },
  ];

  for (let idx = 0; idx < validCases.length; idx += 1) {
    const tc = validCases[idx];
    const depthTex = mock.device.createTexture({
      size: { width: 320, height: 180, depthOrArrayLayers: 1 },
      mipLevelCount: 2,
      sampleCount: 1,
      dimension: '2d',
      format: tc.format,
      usage: TEX_RENDER_ATTACHMENT | TEX_TEXTURE_BINDING | TEX_COPY_SRC,
    });
    const viewDesc = { dimension: '2d', aspect: tc.aspect, baseMipLevel: 0, mipLevelCount: 1 };
    const view = depthTex.createView(viewDesc);
    const groups = [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          {
            binding: 0,
            type: 'texture',
            texture: depthTex,
            textureId: 300 + idx,
            resource: view,
            boundResource: view,
            viewDesc,
            isSampledTexture: true,
          },
        ],
      },
    ];
    const depthAtt = [
      {
        texture: depthTex,
        textureId: 300 + idx,
        format: tc.format,
        width: 320,
        height: 180,
        depthOrArrayLayers: 1,
        sampleCount: 1,
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        isColor: false,
        writableDepth: true,
        writableStencil: false,
      },
    ];
    assert.equal(hasRenderAttachmentTextureConflict(groups, depthAtt), true, `${tc.format}/${tc.aspect}`);
    const enc = mock.device.createCommandEncoder();
    const res = resolver.resolvePassAliases(enc, groups, null, depthAtt);
    assert.ok(res !== null && res.remappedGroupMask === 1, `expected resolved alias for ${tc.format}/${tc.aspect}`);
    const copies = enc.ops.filter((o) => o.op === 'copyTextureToTexture');
    assert.equal(copies.length, 1);
    assert.deepEqual(copies[0].copySize, { width: 320, height: 180, depthOrArrayLayers: 1 });
    const swappedView = res.remappedBindGroups[0].entries[0].resource;
    assert.notEqual(swappedView.texture, depthTex);
    assert.equal(swappedView.format, tc.expectedViewFmt);
    assert.equal(swappedView.aspect, tc.aspect);
  }
  assert.deepEqual(mock.validationErrors, [], 'all 5 1x-MSAA depth formats must pass strict Dawn validation');

  // Guardrail 1: MSAA 4x depth texture must be refused (unfixableTexMs += 1, 0 copies).
  const msaaDepth = mock.device.createTexture({
    size: { width: 128, height: 128, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 4,
    dimension: '2d',
    format: 'depth32float',
    usage: TEX_RENDER_ATTACHMENT | TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const msaaView = msaaDepth.createView({ dimension: '2d', aspect: 'depth-only' });
  const msBefore = resolver.getStats().unfixableTexMs;
  const encMsaa = mock.device.createCommandEncoder();
  const resMsaa = resolver.resolvePassAliases(
    encMsaa,
    [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          {
            binding: 0,
            type: 'texture',
            texture: msaaDepth,
            textureId: 400,
            resource: msaaView,
            viewDesc: { dimension: '2d', aspect: 'depth-only' },
            isSampledTexture: true,
          },
        ],
      },
    ],
    null,
    [
      {
        texture: msaaDepth,
        textureId: 400,
        format: 'depth32float',
        width: 128,
        height: 128,
        depthOrArrayLayers: 1,
        sampleCount: 4,
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        isColor: false,
        writableDepth: true,
        writableStencil: false,
      },
    ]
  );
  assert.equal(resMsaa, null);
  assert.equal(resolver.getStats().unfixableTexMs, msBefore + 1);
  assert.equal(encMsaa.ops.length, 0);

  // Guardrail 2: stencil-only view on 1x 2d depth32float-stencil8 whole-mip attachment is resolved
  // losslessly via whole-subresource copyTextureToTexture + stencil-only view on scratch texture (#2419).
  const d32s8 = mock.device.createTexture({
    size: { width: 128, height: 128, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'depth32float-stencil8',
    usage: TEX_RENDER_ATTACHMENT | TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const stencilView = d32s8.createView({ dimension: '2d', aspect: 'stencil-only' });
  const depthBefore = resolver.getStats().unfixableTexDepth;
  const encStencil = mock.device.createCommandEncoder();
  const resStencil = resolver.resolvePassAliases(
    encStencil,
    [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          {
            binding: 0,
            type: 'texture',
            texture: d32s8,
            textureId: 401,
            resource: stencilView,
            viewDesc: { dimension: '2d', aspect: 'stencil-only' },
            isSampledTexture: true,
          },
        ],
      },
    ],
    null,
    [
      {
        texture: d32s8,
        textureId: 401,
        format: 'depth32float-stencil8',
        width: 128,
        height: 128,
        depthOrArrayLayers: 1,
        sampleCount: 1,
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        isColor: false,
        writableDepth: true,
        writableStencil: true,
      },
    ]
  );
  assert.ok(resStencil && resStencil.remappedBindGroups[0], 'stencil-only depth32float-stencil8 alias must resolve via scratch copy');
  assert.equal(resolver.getStats().unfixableTexDepth, depthBefore);
  assert.equal(encStencil.ops.filter((o) => o.op === 'copyTextureToTexture').length, 1);
  const stencilScratchView = resStencil.remappedBindGroups[0].entries[0].resource;
  assert.equal(stencilScratchView.aspect, 'stencil-only');
  assert.equal(stencilScratchView.format, 'stencil8');

  // Guardrail 3: combined depth32float-stencil8 with untagged aspect:'all' resolves via whole-mip
  // copyTextureToTexture and narrows the sampled scratch view to depth-only (format: 'depth32float').
  const allView = d32s8.createView({ dimension: '2d', aspect: 'all' });
  const encAll = mock.device.createCommandEncoder();
  const resAll = resolver.resolvePassAliases(
    encAll,
    [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          {
            binding: 0,
            type: 'texture',
            texture: d32s8,
            textureId: 401,
            resource: allView,
            viewDesc: { dimension: '2d', aspect: 'all' },
            isSampledTexture: true,
          },
        ],
      },
    ],
    null,
    [
      {
        texture: d32s8,
        textureId: 401,
        format: 'depth32float-stencil8',
        width: 128,
        height: 128,
        depthOrArrayLayers: 1,
        sampleCount: 1,
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        isColor: false,
        writableDepth: true,
        writableStencil: false,
      },
    ]
  );
  assert.ok(resAll && resAll.remappedBindGroups[0], 'aspect:all depth32float-stencil8 alias must resolve via scratch copy');
  assert.equal(resolver.getStats().unfixableTexDepth, depthBefore);
  assert.equal(encAll.ops.filter((o) => o.op === 'copyTextureToTexture').length, 1);
  const allScratchView = resAll.remappedBindGroups[0].entries[0].resource;
  assert.equal(allScratchView.aspect, 'depth-only');
  assert.equal(allScratchView.format, 'depth32float');

  // Guardrail 4: partial-mip depth copy (textureMeta width < srcTex width) must be refused.
  const d32 = mock.device.createTexture({
    size: { width: 256, height: 256, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'depth32float',
    usage: TEX_RENDER_ATTACHMENT | TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const d32View = d32.createView({ dimension: '2d', aspect: 'depth-only' });
  const encPartial = mock.device.createCommandEncoder();
  const resPartial = resolver.resolvePassAliases(
    encPartial,
    [
      {
        groupIndex: 0,
        layout: bgl,
        entries: [
          {
            binding: 0,
            type: 'texture',
            texture: d32,
            textureId: 402,
            resource: d32View,
            textureMeta: { width: 128, height: 128, format: 'depth32float', mipLevelCount: 1, sampleCount: 1 },
            viewDesc: { dimension: '2d', aspect: 'depth-only' },
            isSampledTexture: true,
          },
        ],
      },
    ],
    null,
    [
      {
        texture: d32,
        textureId: 402,
        format: 'depth32float',
        width: 256,
        height: 256,
        depthOrArrayLayers: 1,
        sampleCount: 1,
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        isColor: false,
        writableDepth: true,
        writableStencil: false,
      },
    ]
  );
  assert.equal(resPartial, null);
  assert.equal(resolver.getStats().unfixableTexDepth, depthBefore + 1);
  assert.equal(encPartial.ops.length, 0);
  assert.deepEqual(mock.validationErrors, []);
});

test('Fix 3c: Classic Web Worker VM exposes hasRenderAttachmentTextureConflict on PlayGta6WgpuPassAliasResolver', () => {
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'wgpu_pass_alias_resolver.js'), 'utf8');
  const sandbox = {};
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_pass_alias_resolver.js' });
  assert.equal(typeof sandbox.PlayGta6WgpuPassAliasResolver.hasRenderAttachmentTextureConflict, 'function');
  assert.equal(sandbox.PlayGta6WgpuPassAliasResolver.hasRenderAttachmentTextureConflict([], []), false);
});
