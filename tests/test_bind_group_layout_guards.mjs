import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const guards = require('../web/workers/bind_group_layout_guards.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const { installRenderStatePackets, V2_OPCODES, TEXTURE_FORMAT_NAMES } = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES: V1_OPCODES } = require('../web/workers/wgpu_worker.js');
const OPCODES = { ...V1_OPCODES, ...V2_OPCODES };

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx >= 0, `unknown format ${name}`);
  return idx;
}

function concat(...parts) {
  const total = parts.reduce((n, p) => n + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function packet(opcode, payloadBytes) {
  const buf = new Uint8Array(8 + payloadBytes.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint32(0, opcode, true);
  v.setUint32(4, payloadBytes.byteLength, true);
  buf.set(payloadBytes, 8);
  return buf;
}

function createTexture2Packet({
  id,
  width = 16,
  height = 16,
  depthOrArrayLayers = 1,
  mipLevelCount = 1,
  sampleCount = 1,
  dimension = 1, // 0=1d, 1=2d, 2=3d
  format = formatCodeOf('rgba8unorm'),
  usage = 0x04, // TEXTURE_BINDING
}) {
  const p = new Uint8Array(40);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, width, true);
  v.setUint32(8, height, true);
  v.setUint32(12, depthOrArrayLayers, true);
  v.setUint32(16, mipLevelCount, true);
  v.setUint32(20, sampleCount, true);
  v.setUint32(24, usage, true);
  p[28] = dimension;
  p[29] = format;
  return packet(OPCODES.CREATE_TEXTURE2, p);
}

function bindGroupLayoutPacket(id, entries, { flags = 0, contentId = 0n } = {}) {
  const p = new Uint8Array(24 + entries.length * 24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, flags, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, contentId, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 24 + i * 24;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.visibility ?? 6, true);
    v.setUint8(o + 8, e.type ?? 0); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
    v.setUint8(o + 9, e.subtype ?? 0);
    v.setUint8(o + 10, e.dimension ?? 2); // 1=1d, 2=2d, 3=2d-array, 4=cube, 5=cube-array, 6=3d
    v.setUint8(o + 11, e.flags ?? 0);
    v.setUint32(o + 12, e.storageFormat ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
  }
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function pipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(24 + bglIds.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, 0, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(OPCODES.CREATE_PIPELINE_LAYOUT, p);
}

function bindGroup2Packet(id, layoutId, entries, { flags = 0 } = {}) {
  const p = new Uint8Array(16 + entries.length * 48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, flags, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 16 + i * 48;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.type ?? 1, true); // 0=buffer, 1=textureView, 2=sampler
    v.setUint32(o + 8, e.id ?? 0, true);
    v.setUint16(o + 12, e.arrayIndex ?? 0, true);
    v.setUint16(o + 14, 0, true);
    v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
    if (e.view) {
      v.setUint8(o + 32, e.view.format ?? 0);
      v.setUint8(o + 33, e.view.dimension ?? 0);
      v.setUint8(o + 34, e.view.aspect ?? 0);
      v.setUint8(o + 35, 0);
      v.setUint32(o + 36, e.view.baseMip ?? 0, true);
      v.setUint32(o + 40, e.view.mipCount ?? 0, true);
      v.setUint16(o + 44, e.view.baseLayer ?? 0, true);
      v.setUint16(o + 46, e.view.layerCount ?? 0, true);
    }
  }
  return packet(OPCODES.CREATE_BIND_GROUP2, p);
}

function setBindGroup2Packet(index, bindGroupId, dynamicOffsets = []) {
  const p = new Uint8Array(16 + dynamicOffsets.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, index, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynamicOffsets.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < dynamicOffsets.length; i += 1) {
    v.setUint32(16 + i * 4, dynamicOffsets[i], true);
  }
  return packet(OPCODES.SET_BIND_GROUP2, p);
}

function createShaderPacket(id, stage, code) {
  const bytes = new TextEncoder().encode(code);
  const p = new Uint8Array(16 + bytes.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, bytes.byteLength, true);
  p.set(bytes, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, p);
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function u32Packet(opcode, words) {
  const p = new Uint8Array(words.length * 4);
  const v = new DataView(p.buffer);
  for (let i = 0; i < words.length; i += 1) v.setUint32(i * 4, words[i], true);
  return packet(opcode, p);
}

function createStrictMockWebGpu({ limits = {} } = {}) {
  let nextHandle = 1;
  const validationErrors = [];
  const calls = {
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createBindGroup: [],
    createComputePipeline: [],
    dispatches: [],
    setBindGroups: [],
  };

  const deviceLimits = {
    minUniformBufferOffsetAlignment: 256,
    minStorageBufferOffsetAlignment: 256,
    maxUniformBufferBindingSize: 65536,
    maxStorageBufferBindingSize: 134217728,
    maxBindGroups: 4,
    maxSampledTexturesPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxUniformBuffersPerShaderStage: 12,
    maxSamplersPerShaderStage: 16,
    ...limits,
  };

  const device = {
    features: new Set(),
    limits: deviceLimits,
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
      const dim = desc.dimension || '2d';
      const layers = (desc.size && desc.size.depthOrArrayLayers) || 1;
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        format: desc.format,
        usage: desc.usage,
        dimension: dim,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: layers,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        desc,
        destroyed: false,
        createView(vd) {
          const effDim =
            (vd && vd.dimension) ||
            (dim === '3d' ? '3d' : dim === '1d' ? '1d' : layers > 1 ? '2d-array' : '2d');
          if (dim === '3d' && effDim !== '3d') {
            validationErrors.push(`createView: cannot create ${effDim} view of 3d texture`);
          }
          if (dim === '1d' && effDim !== '1d') {
            validationErrors.push(`createView: cannot create ${effDim} view of 1d texture`);
          }
          if (dim === '2d' && (effDim === '1d' || effDim === '3d')) {
            validationErrors.push(`createView: cannot create ${effDim} view of 2d texture`);
          }
          if ((effDim === 'cube' || effDim === 'cube-array') && layers < 6) {
            validationErrors.push(`createView: ${effDim} requires >= 6 layers, got ${layers}`);
          }
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            textureHandle: tex.handle,
            textureDimension: dim,
            dimension: effDim,
            viewDesc: vd || {},
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc: desc || {}, destroyed: false };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      const check = guards.checkPerStageBindingLimits(desc.entries, device);
      if (!check.ok) {
        validationErrors.push(`createBindGroupLayout: ${check.reason}`);
      }
      const obj = { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
      calls.createBindGroupLayout.push({ desc, result: obj });
      return obj;
    },
    createPipelineLayout(desc) {
      const bglDescs = (desc.bindGroupLayouts || []).map((b) => (b && b.desc ? b.desc : { entries: [] }));
      const check = guards.checkPerStageBindingLimits(bglDescs, device);
      if (!check.ok) {
        validationErrors.push(`createPipelineLayout: ${check.reason}`);
      }
      const obj = { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
      calls.createPipelineLayout.push({ desc, result: obj });
      return obj;
    },
    createBindGroup(desc) {
      if (!desc.layout) {
        validationErrors.push('createBindGroup: null layout');
      } else if (desc.layout.desc && Array.isArray(desc.layout.desc.entries)) {
        const byBinding = new Map(desc.layout.desc.entries.map((e) => [e.binding, e]));
        for (const e of desc.entries || []) {
          const le = byBinding.get(e.binding);
          if (!le) continue;
          if (le.texture) {
            const want = le.texture.viewDimension || '2d';
            if (!e.resource || e.resource.dimension !== want) {
              validationErrors.push(
                `createBindGroup binding ${e.binding}: view dimension ${e.resource && e.resource.dimension} !== ${want}`
              );
            }
          } else if (le.storageTexture) {
            const want = le.storageTexture.viewDimension || '2d';
            if (!e.resource || e.resource.dimension !== want) {
              validationErrors.push(
                `createBindGroup binding ${e.binding}: storageTexture dimension ${e.resource && e.resource.dimension} !== ${want}`
              );
            }
          }
        }
      }
      const obj = { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false };
      calls.createBindGroup.push({ desc, result: obj });
      return obj;
    },
    createComputePipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', auto: true, handle: nextHandle++ };
      let getBglCalls = 0;
      const obj = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout() {
          getBglCalls += 1;
          return autoBgl;
        },
        get getBindGroupLayoutCalls() {
          return getBglCalls;
        },
      };
      calls.createComputePipeline.push({ desc, result: obj });
      return obj;
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(idx, bg) {
              calls.setBindGroups.push({ index: idx, bindGroup: bg });
              if (!bg) validationErrors.push(`setBindGroup(${idx}): null bindGroup`);
            },
            dispatchWorkgroups(x, y, z) {
              calls.dispatches.push([x, y, z]);
            },
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            draw() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return device.createTexture({
        size: { width: 64, height: 64, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: 0x10,
      });
    },
  };

  return { device, ctx, validationErrors, calls };
}

// ---------------------------------------------------------------------------
// 1. UMD Dual Compatibility: Node CJS + Classic Web Worker VM (importScripts)
// ---------------------------------------------------------------------------

test('#2401/#2331 bind_group_layout_guards.js: Node CJS + classic Web Worker VM (vm.runInNewContext + importScripts), zero ES syntax, frozen exports', () => {
  const src = readWorkerSource('bind_group_layout_guards.js');
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(Object.isFrozen(guards), true, 'exported guards API must be frozen');
  assert.equal(globalThis.PlayGta6BindGroupLayoutGuards, guards);
  assert.equal(guards.MAX_VIEW_DIM_UNFIXABLE_KINDS, 64);

  // Classic Web Worker VM via vm.runInNewContext + importScripts (incl. double load)
  const imported = [];
  const sandbox = {
    console,
    Uint32Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    DataView,
    ArrayBuffer,
    Uint8Array,
    Uint16Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    Symbol,
    Promise,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const code = readFileSync(fullPath, 'utf8');
      vm.runInContext(code, ctx, { filename: fullPath });
    }
  };
  const ctx = vm.createContext(sandbox);

  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'bind_group_layout_guards.js' });
    ctx.importScripts('./bind_group_layout_guards.js');
  });
  assert.ok(ctx.PlayGta6BindGroupLayoutGuards);
  assert.equal(Object.isFrozen(ctx.PlayGta6BindGroupLayoutGuards), true);
  assert.equal(typeof ctx.PlayGta6BindGroupLayoutGuards.evaluateViewDimensionCompatibility, 'function');
  assert.equal(typeof ctx.PlayGta6BindGroupLayoutGuards.checkPerStageBindingLimits, 'function');

  // Verify zero leaked top-level lexical declarations
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const evaluateViewDimensionCompatibility = null;
      const checkPerStageBindingLimits = null;
      const exportedApi = {};
      `,
      ctx
    );
  });

  // Also test fresh vm.runInNewContext standalone load + bind_group_packet_codec.js auto-import
  const workerImports = [];
  const codecSandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
  };
  codecSandbox.self = codecSandbox;
  codecSandbox.globalThis = codecSandbox;
  codecSandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      workerImports.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInNewContext(readFileSync(fullPath, 'utf8'), codecSandbox, { filename: fullPath });
    }
  };
  codecSandbox.importScripts('./bind_group_packet_codec.js');
  assert.ok(workerImports.includes('./bind_group_layout_guards.js'));
  assert.ok(codecSandbox.PlayGta6BindGroupLayoutGuards);
  assert.ok(codecSandbox.PlayGta6BindGroupPacketCodec);
});

// ---------------------------------------------------------------------------
// 2. View-Dimension Compatibility Guard (#2401 Parity)
// ---------------------------------------------------------------------------

test('#2401 evaluateViewDimensionCompatibility covers all mismatch & valid combinations with zero-alloc out parity', () => {
  const { evaluateViewDimensionCompatibility, VIEW_FIT } = guards;
  const scratch = {};

  // 3d -> 2d (unfixable -> dummy)
  const r3dTo2d = evaluateViewDimensionCompatibility({
    textureDimension: '3d',
    depthOrArrayLayers: 4,
    viewDimension: null,
    entryViewDimension: '2d',
  });
  assert.equal(r3dTo2d.fit, VIEW_FIT.UNFIXABLE);
  assert.equal(r3dTo2d.compatible, false);
  assert.equal(r3dTo2d.useDummy, true);
  assert.equal(r3dTo2d.mismatchKind, '3d->2d');

  // 3d with explicit erroneous viewDimension:'2d' -> still '3d->2d'
  const r3dExplicit2d = evaluateViewDimensionCompatibility(
    {
      textureDimension: '3d',
      depthOrArrayLayers: 4,
      viewDimension: '2d',
      entryViewDimension: '2d',
    },
    scratch
  );
  assert.equal(r3dExplicit2d, scratch);
  assert.equal(r3dExplicit2d.useDummy, true);
  assert.equal(r3dExplicit2d.mismatchKind, '3d->2d');

  // 3d -> 2d-array (unfixable -> dummy)
  const r3dTo2dArray = evaluateViewDimensionCompatibility({
    textureDimension: '3d',
    depthOrArrayLayers: 8,
    viewDimension: '3d',
    entryViewDimension: '2d-array',
  });
  assert.equal(r3dTo2dArray.fit, VIEW_FIT.UNFIXABLE);
  assert.equal(r3dTo2dArray.useDummy, true);
  assert.equal(r3dTo2dArray.mismatchKind, '3d->2d-array');

  // 3d -> cube (unfixable -> dummy)
  const r3dToCube = evaluateViewDimensionCompatibility({
    textureDimension: '3d',
    depthOrArrayLayers: 6,
    entryViewDimension: 'cube',
  });
  assert.equal(r3dToCube.useDummy, true);
  assert.equal(r3dToCube.mismatchKind, '3d->cube');

  // 1d -> 3d and 1d -> 2d (unfixable -> dummy)
  const r1dTo3d = evaluateViewDimensionCompatibility({
    textureDimension: '1d',
    depthOrArrayLayers: 1,
    entryViewDimension: '3d',
  });
  assert.equal(r1dTo3d.useDummy, true);
  assert.equal(r1dTo3d.mismatchKind, '1d->3d');

  const r1dTo2d = evaluateViewDimensionCompatibility({
    textureDimension: '1d',
    depthOrArrayLayers: 1,
    entryViewDimension: '2d',
  });
  assert.equal(r1dTo2d.useDummy, true);
  assert.equal(r1dTo2d.mismatchKind, '1d->2d');

  // 2d -> 3d and 2d(6 layers) -> 3d (unfixable -> dummy)
  const r2dTo3d = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    entryViewDimension: '3d',
  });
  assert.equal(r2dTo3d.useDummy, true);
  assert.equal(r2dTo3d.mismatchKind, '2d->3d');

  const r2dArrTo3d = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 6,
    entryViewDimension: '3d',
  });
  assert.equal(r2dArrTo3d.useDummy, true);
  assert.equal(r2dArrTo3d.mismatchKind, '2d-array->3d');

  // 2d (1 layer) -> cube (unfixable -> dummy)
  const r2d1ToCube = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    width: 16,
    height: 16,
    entryViewDimension: 'cube',
  });
  assert.equal(r2d1ToCube.useDummy, true);
  assert.equal(r2d1ToCube.mismatchKind, '2d->cube');

  // 2d (4 layers) -> cube (unfixable -> dummy)
  const r2d4ToCube = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 4,
    width: 16,
    height: 16,
    entryViewDimension: 'cube',
  });
  assert.equal(r2d4ToCube.useDummy, true);
  assert.equal(r2d4ToCube.mismatchKind, '2d-array->cube');

  // 2d (6 layers, non-square) -> cube (unfixable -> dummy)
  const r2dNonSquareCube = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 6,
    width: 32,
    height: 16,
    entryViewDimension: 'cube',
  });
  assert.equal(r2dNonSquareCube.useDummy, true);
  assert.equal(r2dNonSquareCube.mismatchKind, '2d-array->cube');

  // 2d (7 layers, cube-array view) -> cube-array (unfixable: 7 % 6 !== 0)
  const r2d7CubeArr = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 7,
    width: 16,
    height: 16,
    viewDimension: 'cube-array',
    entryViewDimension: 'cube-array',
  });
  assert.equal(r2d7CubeArr.useDummy, true);
  assert.equal(r2d7CubeArr.mismatchKind, 'cube-array->cube-array');

  // Valid 2d -> 2d
  const r2dValid = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    viewDimension: '2d',
    entryViewDimension: '2d',
  });
  assert.equal(r2dValid.fit, VIEW_FIT.SAME);
  assert.equal(r2dValid.compatible, true);
  assert.equal(r2dValid.useDummy, false);
  assert.equal(r2dValid.mismatchKind, null);

  // Valid 2d (6 layers, square) -> cube (coerced from default 2d-array)
  const r2d6ToCube = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 6,
    width: 16,
    height: 16,
    viewDimension: null,
    entryViewDimension: 'cube',
  });
  assert.equal(r2d6ToCube.fit, VIEW_FIT.COERCED);
  assert.equal(r2d6ToCube.compatible, true);
  assert.equal(r2d6ToCube.useDummy, false);
  assert.equal(r2d6ToCube.coercedDimension, 'cube');
  assert.equal(r2d6ToCube.coercedArrayLayerCount, 6);

  // Valid 2d (6 layers, explicit cube view) -> cube (same)
  const r2d6CubeExact = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 6,
    width: 16,
    height: 16,
    viewDimension: 'cube',
    entryViewDimension: 'cube',
  });
  assert.equal(r2d6CubeExact.fit, VIEW_FIT.SAME);
  assert.equal(r2d6CubeExact.compatible, true);
  assert.equal(r2d6CubeExact.useDummy, false);

  // Valid 2d (6 layers, cube view) -> 2d (coerced to single slice, matching Native Dawn #2401)
  const rCubeTo2d = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 6,
    viewDimension: 'cube',
    entryViewDimension: '2d',
  });
  assert.equal(rCubeTo2d.fit, VIEW_FIT.COERCED);
  assert.equal(rCubeTo2d.compatible, true);
  assert.equal(rCubeTo2d.coercedDimension, '2d');
  assert.equal(rCubeTo2d.coercedArrayLayerCount, 1);

  // Valid 3d -> 3d & 1d -> 1d (also testing numeric ABI dimension codes)
  const r3dValid = evaluateViewDimensionCompatibility({
    textureDimension: 2, // 3d
    depthOrArrayLayers: 4,
    entryViewDimension: 6, // 3d
  });
  assert.equal(r3dValid.fit, VIEW_FIT.SAME);
  assert.equal(r3dValid.compatible, true);

  const r1dValid = evaluateViewDimensionCompatibility({
    textureDimension: 0, // 1d
    depthOrArrayLayers: 1,
    entryViewDimension: 1, // 1d
  });
  assert.equal(r1dValid.fit, VIEW_FIT.SAME);
  assert.equal(r1dValid.compatible, true);
});

test('#2401 viewDimUnfixableKinds telemetry map is strictly bounded at 64 entries', () => {
  const tracker = guards.createViewDimGuardTracker();
  assert.equal(tracker.maxKinds, 64);

  for (let i = 0; i < 80; i += 1) {
    const added = guards.recordViewDimUnfixable(tracker, `kind_${i}->2d`);
    assert.equal(added, i < 64, `kind_${i} should ${i < 64 ? '' : 'not '}be inserted`);
  }
  assert.equal(tracker.viewDimDummySubstitutions, 80);
  assert.equal(tracker.viewDimUnfixableKinds.size, 64);

  // Existing keys still increment even when map is full
  assert.equal(guards.recordViewDimUnfixable(tracker, 'kind_0->2d'), true);
  assert.equal(tracker.viewDimDummySubstitutions, 81);
  assert.equal(tracker.viewDimUnfixableKinds.get('kind_0->2d'), 2);
  assert.equal(tracker.viewDimUnfixableKinds.size, 64);

  const snap = guards.snapshotViewDimUnfixableKinds(tracker.viewDimUnfixableKinds);
  assert.equal(Object.keys(snap).length, 64);
  assert.equal(snap['kind_0->2d'], 2);
  assert.equal(snap['kind_79->2d'], undefined);
});

// ---------------------------------------------------------------------------
// 3. Per-Stage Binding-Limit Guard (#2331 Parity)
// ---------------------------------------------------------------------------

test('#2331 checkPerStageBindingLimits enforces WebGPU baseline defaults and custom device.limits', () => {
  const { checkPerStageBindingLimits, resolveStageBindingLimits, SHADER_STAGE } = guards;

  // Baseline defaults when device / device.limits are absent
  assert.deepEqual(resolveStageBindingLimits(null), {
    sampledTextures: 16,
    storageBuffers: 8,
    storageTextures: 4,
    uniformBuffers: 12,
    samplers: 16,
  });

  // Exact baseline boundary pass & +1 fail for all 5 resource categories
  const makeEntries = (n, template) =>
    Array.from({ length: n }, (_, i) => ({ binding: i, visibility: SHADER_STAGE.COMPUTE, ...template }));

  // Sampled textures (baseline 16)
  assert.equal(checkPerStageBindingLimits(makeEntries(16, { texture: { sampleType: 'float' } }), null).ok, true);
  const stFail = checkPerStageBindingLimits(makeEntries(17, { texture: { sampleType: 'float' } }), null);
  assert.equal(stFail.ok, false);
  assert.equal(stFail.category, 'sampledTextures');
  assert.equal(stFail.stage, 'compute');
  assert.equal(stFail.count, 17);
  assert.equal(stFail.limit, 16);
  assert.equal(stFail.reason, 'sampled textures 17 > 16 (compute)');

  // Storage buffers (baseline 8; read-only-storage counts as storage!)
  assert.equal(
    checkPerStageBindingLimits(makeEntries(8, { buffer: { type: 'read-only-storage' } }), null).ok,
    true
  );
  const sbFail = checkPerStageBindingLimits(
    [
      ...makeEntries(5, { buffer: { type: 'storage' } }),
      ...makeEntries(4, { buffer: { type: 'read-only-storage' } }).map((e, i) => ({
        ...e,
        binding: 10 + i,
      })),
    ],
    null
  );
  assert.equal(sbFail.ok, false);
  assert.equal(sbFail.category, 'storageBuffers');
  assert.equal(sbFail.count, 9);
  assert.equal(sbFail.limit, 8);

  // Storage textures (baseline 4)
  assert.equal(
    checkPerStageBindingLimits(makeEntries(4, { storageTexture: { format: 'rgba8unorm' } }), null).ok,
    true
  );
  const sTexFail = checkPerStageBindingLimits(
    makeEntries(5, { storageTexture: { format: 'rgba8unorm' } }),
    null
  );
  assert.equal(sTexFail.ok, false);
  assert.equal(sTexFail.category, 'storageTextures');
  assert.equal(sTexFail.count, 5);
  assert.equal(sTexFail.limit, 4);

  // Uniform buffers (baseline 12)
  assert.equal(checkPerStageBindingLimits(makeEntries(12, { buffer: { type: 'uniform' } }), null).ok, true);
  const ubFail = checkPerStageBindingLimits(makeEntries(13, { buffer: { type: 'uniform' } }), null);
  assert.equal(ubFail.ok, false);
  assert.equal(ubFail.category, 'uniformBuffers');
  assert.equal(ubFail.count, 13);
  assert.equal(ubFail.limit, 12);

  // Samplers (baseline 16)
  assert.equal(checkPerStageBindingLimits(makeEntries(16, { sampler: { type: 'filtering' } }), null).ok, true);
  const smpFail = checkPerStageBindingLimits(makeEntries(17, { sampler: { type: 'filtering' } }), null);
  assert.equal(smpFail.ok, false);
  assert.equal(smpFail.category, 'samplers');
  assert.equal(smpFail.count, 17);
  assert.equal(smpFail.limit, 16);

  // Custom raised device.limits allow higher counts
  const highDevice = {
    limits: {
      maxSampledTexturesPerShaderStage: 32,
      maxStorageBuffersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 16,
      maxSamplersPerShaderStage: 32,
    },
  };
  assert.equal(checkPerStageBindingLimits(makeEntries(17, { texture: { sampleType: 'float' } }), highDevice).ok, true);
  assert.equal(checkPerStageBindingLimits(makeEntries(16, { buffer: { type: 'uniform' } }), highDevice).ok, true);

  // Custom tightened device.limits reject lower counts
  const tightDevice = { limits: { maxUniformBuffersPerShaderStage: 4 } };
  const tightFail = checkPerStageBindingLimits(makeEntries(5, { buffer: { type: 'uniform' } }), tightDevice);
  assert.equal(tightFail.ok, false);
  assert.equal(tightFail.limit, 4);
  assert.equal(tightFail.count, 5);

  // Multi-group aggregation spans all groups, while per-stage counts stay independent
  const vs10 = Array.from({ length: 10 }, (_, i) => ({
    binding: i,
    visibility: SHADER_STAGE.VERTEX,
    buffer: { type: 'uniform' },
  }));
  const fs10 = Array.from({ length: 10 }, (_, i) => ({
    binding: i,
    visibility: SHADER_STAGE.FRAGMENT,
    buffer: { type: 'uniform' },
  }));
  assert.equal(
    checkPerStageBindingLimits([{ entries: vs10 }, { entries: fs10 }], null).ok,
    true,
    '10 vertex uniforms + 10 fragment uniforms stay under 12 per stage'
  );
  const fs3More = Array.from({ length: 3 }, (_, i) => ({
    binding: 20 + i,
    visibility: SHADER_STAGE.FRAGMENT,
    buffer: { type: 'uniform' },
  }));
  const multiGroupFail = checkPerStageBindingLimits([{ entries: fs10 }, { entries: fs3More }], null);
  assert.equal(multiGroupFail.ok, false);
  assert.equal(multiGroupFail.stage, 'fragment');
  assert.equal(multiGroupFail.count, 13);

  // WGSL parsed binding shape + bindingArraySize + zero-alloc scratch
  const wgslBindings = Array.from({ length: 16 }, (_, i) => ({ binding: i, kind: 'uniform' }));
  const scratch = {};
  const wgslRes = checkPerStageBindingLimits(
    wgslBindings,
    null,
    { defaultVisibility: SHADER_STAGE.COMPUTE },
    scratch
  );
  assert.equal(wgslRes, scratch);
  assert.equal(wgslRes.ok, false);
  assert.equal(wgslRes.reason, 'uniform buffers 16 > 12 (compute)');

  const bindArrayOk = checkPerStageBindingLimits(
    [{ binding: 0, visibility: SHADER_STAGE.FRAGMENT, texture: {}, bindingArraySize: 64 }],
    null
  );
  assert.equal(bindArrayOk.ok, true, 'bindless bindingArraySize entry occupies 1 layout slot');
});

// ---------------------------------------------------------------------------
// 4. End-to-End Integration with bind_group_packet_codec.js & RenderStatePackets
// ---------------------------------------------------------------------------

test('#2401 integration: CreateBindGroup2 substitutes matching dummy views for unfixable viewDimension mismatches without validation errors', () => {
  const gpu = createStrictMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    promote1DTo2D: false,
  });
  const handler = installRenderStatePackets(processor);

  const rgba8 = formatCodeOf('rgba8unorm');
  const stream = concat(
    // Textures: 10=3D, 11=1D, 12=2D(1 layer), 13=2D(6 layers square)
    createTexture2Packet({ id: 10, width: 8, height: 8, depthOrArrayLayers: 4, dimension: 2, format: rgba8, usage: 0x04 | 0x08 }),
    createTexture2Packet({ id: 11, width: 16, height: 1, depthOrArrayLayers: 1, dimension: 0, format: rgba8, usage: 0x04 }),
    createTexture2Packet({ id: 12, width: 16, height: 16, depthOrArrayLayers: 1, dimension: 1, format: rgba8, usage: 0x04 }),
    createTexture2Packet({ id: 13, width: 16, height: 16, depthOrArrayLayers: 6, dimension: 1, format: rgba8, usage: 0x04 }),
    // Layout 100 covering mismatch + valid entries
    bindGroupLayoutPacket(100, [
      { binding: 0, visibility: 6, type: 2, subtype: 0, dimension: 2 }, // 2d <- 3d texture (unfixable)
      { binding: 1, visibility: 6, type: 2, subtype: 0, dimension: 3 }, // 2d-array <- 3d texture (unfixable)
      { binding: 2, visibility: 6, type: 2, subtype: 0, dimension: 6 }, // 3d <- 1d texture (unfixable)
      { binding: 3, visibility: 6, type: 2, subtype: 0, dimension: 6 }, // 3d <- 2d texture (unfixable)
      { binding: 4, visibility: 6, type: 2, subtype: 0, dimension: 4 }, // cube <- 2d(1 layer) (unfixable)
      { binding: 5, visibility: 6, type: 2, subtype: 0, dimension: 2 }, // 2d <- 2d(1 layer) (valid!)
      { binding: 6, visibility: 6, type: 2, subtype: 0, dimension: 4 }, // cube <- 2d(6 layers) (valid!)
      { binding: 7, visibility: 4, type: 3, subtype: 0, dimension: 2, storageFormat: rgba8 }, // storage 2d <- 3d texture (unfixable)
    ]),
    bindGroup2Packet(200, 100, [
      { binding: 0, type: 1, id: 10 },
      { binding: 1, type: 1, id: 10 },
      { binding: 2, type: 1, id: 11 },
      { binding: 3, type: 1, id: 12 },
      { binding: 4, type: 1, id: 12 },
      { binding: 5, type: 1, id: 12 },
      { binding: 6, type: 1, id: 13 },
      { binding: 7, type: 1, id: 10 },
    ])
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors on strict mock');

  assert.equal(gpu.calls.createBindGroup.length, 1);
  const byB = new Map(gpu.calls.createBindGroup[0].desc.entries.map((e) => [e.binding, e.resource]));

  // Unfixable entries must be valid dummy views matching the layout entry's dimension
  assert.notEqual(byB.get(0).textureHandle, processor.textures.get(10).handle);
  assert.equal(byB.get(0).dimension, '2d');
  assert.notEqual(byB.get(1).textureHandle, processor.textures.get(10).handle);
  assert.equal(byB.get(1).dimension, '2d-array');
  assert.notEqual(byB.get(2).textureHandle, processor.textures.get(11).handle);
  assert.equal(byB.get(2).dimension, '3d');
  assert.notEqual(byB.get(3).textureHandle, processor.textures.get(12).handle);
  assert.equal(byB.get(3).dimension, '3d');
  assert.notEqual(byB.get(4).textureHandle, processor.textures.get(12).handle);
  assert.equal(byB.get(4).dimension, 'cube');
  assert.notEqual(byB.get(7).textureHandle, processor.textures.get(10).handle);
  assert.equal(byB.get(7).dimension, '2d');

  // Valid entries must keep their real texture views!
  assert.equal(byB.get(5).textureHandle, processor.textures.get(12).handle);
  assert.equal(byB.get(5).dimension, '2d');
  assert.equal(byB.get(6).textureHandle, processor.textures.get(13).handle);
  assert.equal(byB.get(6).dimension, 'cube');

  // Verify telemetry counters & per-kind map
  const stats = handler.getStats();
  assert.equal(stats.viewDimDummySubstitutions, 6);
  assert.equal(stats.viewDimCoercions, 1); // 2d(6 layers) -> cube coerced
  assert.equal(stats.viewDimUnfixableKinds['3d->2d'], 2); // bindings 0 & 7
  assert.equal(stats.viewDimUnfixableKinds['3d->2d-array'], 1);
  assert.equal(stats.viewDimUnfixableKinds['1d->3d'], 1);
  assert.equal(stats.viewDimUnfixableKinds['2d->3d'], 1);
  assert.equal(stats.viewDimUnfixableKinds['2d->cube'], 1);
});

test('#2401 integration: auto-layout remap rejects 3D texture for texture_2d WGSL binding and substitutes 2D dummy', () => {
  const gpu = createStrictMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const tex3d = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 4 },
    format: 'rgba8unorm',
    usage: 0x04,
    dimension: '3d',
  });
  const view3d = tex3d.createView({ dimension: '3d' });
  const fakePipe = gpu.device.createComputePipeline({});

  const wgslBindings = [{ binding: 0, kind: 'texture', viewDimension: '2d', sampleType: 'float' }];
  const bindGroupDesc = {
    id: 500,
    layoutId: 10,
    resources: [
      {
        binding: 0,
        kind: 'texture',
        resource: view3d,
        textureDimension: '3d',
        depthOrArrayLayers: 4,
        viewDimension: '3d',
        textureUsage: 0x04,
        textureFormat: 'rgba8unorm',
        isDummy: false,
      },
    ],
  };
  handler.bindGroupDescriptors.set(500, bindGroupDesc);

  const res = bindGroupCodec.getOrCreateRemappedBindGroup(
    handler,
    true,
    42,
    fakePipe,
    wgslBindings,
    500,
    bindGroupDesc,
    []
  );
  assert.equal(res.status, 'ok');
  assert.ok(res.bindGroup);
  const boundRes = gpu.calls.createBindGroup[0].desc.entries[0].resource;
  assert.notEqual(boundRes.textureHandle, tex3d.handle, 'must NOT bind 3D texture to texture_2d slot');
  assert.equal(boundRes.dimension, '2d');
  assert.equal(handler.getStats().viewDimDummySubstitutions, 1);
  assert.equal(handler.getStats().viewDimUnfixableKinds['3d->2d'], 1);
});

test('#2331 integration: over-limit reflected remap fails fast without calling getBindGroupLayout/createBindGroup and skips dispatch cleanly', () => {
  const gpu = createStrictMockWebGpu({
    limits: { maxUniformBuffersPerShaderStage: 12, maxStorageBuffersPerShaderStage: 8 },
  });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  // Compute WGSL declaring 14 uniform buffers (> 12 limit)
  const decls = [];
  const uses = [];
  for (let i = 0; i < 14; i += 1) {
    decls.push(`@group(0) @binding(${i}) var<uniform> ub${i}: vec4<f32>;`);
    uses.push(`acc += ub${i}.x;`);
  }
  const overLimitCs = `${decls.join('\n')}\n@compute @workgroup_size(1) fn cs_main() { var acc: f32 = 0.0; ${uses.join(' ')} }`;

  const stream = concat(
    createShaderPacket(10, 2, overLimitCs),
    bindGroupLayoutPacket(20, [{ binding: 0, visibility: 4, type: 0, subtype: 0 }]),
    pipelineLayoutPacket(30, [20]),
    createComputePipeline2Packet(40, 10, 30), // explicit layout incompatible with 14 WGSL bindings -> autoLayoutRemap!
    bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 0 }]),
    u32Packet(OPCODES.BEGIN_FRAME, []),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
    setBindGroup2Packet(0, 50, []),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    // Second dispatch on same pipeline hits cached over-limit sentinel
    setBindGroup2Packet(0, 50, []),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    u32Packet(OPCODES.PRESENT, [])
  );

  processor.executeCommandBuffer(stream);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors on over-limit remap');
  assert.equal(gpu.calls.dispatches.length, 0, 'dispatches with over-limit remap must be skipped');

  const pipe = processor.computePipelines.get(40);
  assert.ok(pipe);
  assert.equal(pipe.getBindGroupLayoutCalls, 0, 'must NOT call getBindGroupLayout(0) when over per-stage limits');
  // Only the initial valid bindGroup 50 was created (0 remapped createBindGroup calls)
  assert.equal(gpu.calls.createBindGroup.length, 1);

  const stats = handler.getStats();
  assert.equal(stats.remapLayoutsOverLimits, 1);
  assert.equal(stats.remapOverLimitSkips, 2);
  assert.ok(stats.skippedUnboundPassOps >= 2);
});

test('#2331 integration: over-limit CreateBindGroupLayout skips device.createBindGroupLayout while preserving descriptor for valid auto-layout remap', () => {
  const gpu = createStrictMockWebGpu({
    limits: { maxSampledTexturesPerShaderStage: 4 },
  });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const rgba8 = formatCodeOf('rgba8unorm');
  // BGL with 6 sampled textures exceeds tightened limit of 4
  const bglEntries = Array.from({ length: 6 }, (_, i) => ({
    binding: i,
    visibility: 4,
    type: 2,
    subtype: 0,
    dimension: 2,
  }));
  // Compute shader only references 2 of those textures (<= 4 limit!)
  const smallCs = `
    @group(0) @binding(0) var t0: texture_2d<f32>;
    @group(0) @binding(1) var t1: texture_2d<f32>;
    @compute @workgroup_size(1) fn cs_main() {
      _ = textureDimensions(t0);
      _ = textureDimensions(t1);
    }
  `;

  const stream = concat(
    createTexture2Packet({ id: 70, width: 16, height: 16, format: rgba8, usage: 0x04 }),
    createTexture2Packet({ id: 71, width: 16, height: 16, format: rgba8, usage: 0x04 }),
    createShaderPacket(72, 2, smallCs),
    bindGroupLayoutPacket(80, bglEntries),
    pipelineLayoutPacket(81, [80]),
    createComputePipeline2Packet(82, 72, 81),
    bindGroup2Packet(83, 80, [
      { binding: 0, type: 1, id: 70 },
      { binding: 1, type: 1, id: 71 },
    ]),
    u32Packet(OPCODES.BEGIN_FRAME, []),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [82]),
    setBindGroup2Packet(0, 83, []),
    u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
    u32Packet(OPCODES.PRESENT, [])
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero validation errors');
  assert.equal(gpu.calls.createBindGroupLayout.length, 0, 'over-limit BGL must NOT call device.createBindGroupLayout');
  assert.equal(gpu.calls.createPipelineLayout.length, 0, 'over-limit PipelineLayout must NOT call device.createPipelineLayout');
  assert.equal(handler.getStats().stageLimitLayoutSkips, 1);

  // Auto-layout remap succeeded with the 2 real textures and ran the dispatch cleanly!
  assert.equal(gpu.calls.dispatches.length, 1);
  assert.equal(gpu.calls.createBindGroup.length, 1);
  const remappedEntries = gpu.calls.createBindGroup[0].desc.entries;
  assert.equal(remappedEntries.length, 2);
  assert.equal(remappedEntries[0].resource.textureHandle, processor.textures.get(70).handle);
  assert.equal(remappedEntries[1].resource.textureHandle, processor.textures.get(71).handle);
});

test('#2331 integration: multi-group CreatePipelineLayout enforces combined stage limits and raised device.limits allows 14-uniform remap', () => {
  // Part A: Group 0 (8 uniform buffers) + Group 1 (5 uniform buffers) = 13 > 12 baseline
  const gpu1 = createStrictMockWebGpu({ limits: { maxUniformBuffersPerShaderStage: 12 } });
  const proc1 = new WgpuCommandProcessor(gpu1.device, gpu1.ctx, { format: 'rgba8unorm' });
  const h1 = installRenderStatePackets(proc1);

  const g0 = Array.from({ length: 8 }, (_, i) => ({ binding: i, visibility: 4, type: 0, subtype: 0 }));
  const g1 = Array.from({ length: 5 }, (_, i) => ({ binding: i, visibility: 4, type: 0, subtype: 0 }));
  proc1.executeCommandBuffer(
    concat(
      bindGroupLayoutPacket(1, g0),
      bindGroupLayoutPacket(2, g1),
      pipelineLayoutPacket(3, [1, 2])
    )
  );
  assert.equal(h1.stats.errors, 0, h1.lastError);
  assert.deepEqual(gpu1.validationErrors, []);
  assert.equal(gpu1.calls.createBindGroupLayout.length, 2, 'individual BGLs (8 and 5) are within limit 12');
  assert.equal(gpu1.calls.createPipelineLayout.length, 0, 'combined 13 > 12 must NOT call device.createPipelineLayout');
  assert.equal(h1.pipelineLayouts.get(3), 'auto');
  assert.equal(h1.pipelineLayoutMeta.get(3).overLimits, true);
  assert.equal(h1.getStats().stageLimitLayoutSkips, 1);

  // Part B: Raised device.limits (16 uniform buffers) permits 14-uniform compute remap cleanly
  const gpu2 = createStrictMockWebGpu({ limits: { maxUniformBuffersPerShaderStage: 16 } });
  const proc2 = new WgpuCommandProcessor(gpu2.device, gpu2.ctx, { format: 'rgba8unorm' });
  const h2 = installRenderStatePackets(proc2);

  const decls = [];
  const uses = [];
  for (let i = 0; i < 14; i += 1) {
    decls.push(`@group(0) @binding(${i}) var<uniform> ub${i}: vec4<f32>;`);
    uses.push(`acc += ub${i}.x;`);
  }
  const cs14 = `${decls.join('\n')}\n@compute @workgroup_size(1) fn cs_main() { var acc: f32 = 0.0; ${uses.join(' ')} }`;
  proc2.executeCommandBuffer(
    concat(
      createShaderPacket(10, 2, cs14),
      bindGroupLayoutPacket(20, [{ binding: 0, visibility: 4, type: 0, subtype: 0 }]),
      pipelineLayoutPacket(30, [20]),
      createComputePipeline2Packet(40, 10, 30),
      bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 0 }]),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
      setBindGroup2Packet(0, 50, []),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [2, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  assert.equal(h2.stats.errors, 0, h2.lastError);
  assert.deepEqual(gpu2.validationErrors, []);
  assert.equal(gpu2.calls.dispatches.length, 1, '14-uniform compute dispatch executes under raised limit=16');
  assert.equal(h2.getStats().remapLayoutsOverLimits, 0);
  assert.equal(h2.getStats().remapOverLimitSkips, 0);
});
