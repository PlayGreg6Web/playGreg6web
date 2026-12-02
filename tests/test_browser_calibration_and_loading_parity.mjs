import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const {
  WgpuCommandProcessor,
  OPCODES,
  SHADER_STAGE,
  DEFAULT_MAX_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
} = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { isExplicitLayoutCompatibleWithWgsl } = require('../web/workers/pipeline_packet_codec.js');
const { DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS } = require('../web/workers/wgpu_resource_ops.js');

class PacketBuilder {
  constructor() {
    this.chunks = [];
  }
  _push(opcode, payload) {
    const paddedLen = (payload.byteLength + 3) & ~3;
    const pkt = new Uint8Array(8 + paddedLen);
    const dv = new DataView(pkt.buffer);
    dv.setUint16(0, opcode, true);
    dv.setUint16(2, 0, true);
    dv.setUint32(4, paddedLen, true);
    pkt.set(new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength), 8);
    this.chunks.push(pkt);
    return this;
  }
  createBuffer(id, usage, byteSize) {
    const buf = new ArrayBuffer(16);
    const dv = new DataView(buf);
    dv.setUint32(0, id, true);
    dv.setUint32(4, usage, true);
    dv.setBigUint64(8, BigInt(byteSize), true);
    return this._push(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
  }
  writeBuffer(id, dstOffset, bytes) {
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const buf = new ArrayBuffer(16 + data.byteLength);
    const dv = new DataView(buf);
    dv.setUint32(0, id, true);
    dv.setUint32(4, dstOffset, true);
    dv.setUint32(8, data.byteLength, true);
    dv.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(data);
    return this._push(OPCODES.WRITE_BUFFER, new Uint8Array(buf));
  }
  destroyResource(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this._push(OPCODES.DESTROY_RESOURCE, new Uint8Array(buf));
  }
  createShaderModule(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const buf = new ArrayBuffer(16 + enc.byteLength);
    const dv = new DataView(buf);
    dv.setUint32(0, id, true);
    dv.setUint32(4, stage, true);
    dv.setUint32(8, enc.byteLength, true);
    dv.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(enc);
    return this._push(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
  }
  finish() {
    const total = this.chunks.reduce((a, c) => a + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out.buffer;
  }
}

function createMockGpu() {
  const createdModules = [];
  const createdRenderPipelines = [];
  const createdBuffers = [];
  const createdBindGroups = [];
  const bufferCopies = [];
  const bufferWrites = [];

  const device = {
    features: new Set(),
    limits: {
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createShaderModule(desc) {
      const mod = {
        __kind: 'shaderModule',
        label: desc.label || '',
        code: desc.code || '',
      };
      createdModules.push(mod);
      return mod;
    },
    createBuffer(desc) {
      const buf = {
        __kind: 'buffer',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createBindGroupLayout(desc) {
      return { __kind: 'bgl', desc };
    },
    createPipelineLayout(desc) {
      return { __kind: 'pl', desc };
    },
    createBindGroup(desc) {
      const bg = { __kind: 'bg', desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createRenderPipeline(desc) {
      const pipe = {
        __kind: 'renderPipeline',
        desc,
        getBindGroupLayout() {
          return { __kind: 'autoBgl' };
        },
      };
      createdRenderPipelines.push(pipe);
      return pipe;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          bufferCopies.push({ src, srcOff, dst, dstOff, size });
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {},
          };
        },
        finish() {
          return { __kind: 'cmdBuf' };
        },
      };
    },
    queue: {
      writeBuffer(buffer, dstOffset, data) {
        bufferWrites.push({ buffer, dstOffset, bytes: new Uint8Array(data) });
      },
      writeTexture() {},
      submit() {},
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return {
        width: 1280,
        height: 720,
        format: 'bgra8unorm',
        createView() {
          return { __kind: 'view' };
        },
      };
    },
  };

  return {
    device,
    ctx,
    createdModules,
    createdRenderPipelines,
    createdBuffers,
    createdBindGroups,
    bufferCopies,
    bufferWrites,
  };
}

function buildCreateRenderPipeline2Payload(id, vsId, fsId, layoutId) {
  const buf = new ArrayBuffer(16 + 376);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, vsId, true);
  view.setUint32(8, fsId, true);
  view.setUint32(12, layoutId, true);
  // RenderPipelineKey layout (376 bytes starting at offset 16):
  // [0] color_target_count, [1..7] reserved, [8..103] 8x12B color targets, [104..155] depthStencil,
  // [156..163] primitive (topology at +156), [164..175] multisample (count at +164, mask at +168).
  const keyBase = 16;
  view.setUint8(keyBase + 0, 1); // color_target_count = 1
  view.setUint8(keyBase + 8, 18); // color_targets[0].format = rgba8unorm (18)
  view.setUint8(keyBase + 10, 0x0f); // color_targets[0].write_mask = 0x0f
  view.setUint8(keyBase + 156, 2); // primitive.topology = triangle-list (2)
  view.setUint32(keyBase + 164, 1, true); // multisample.count = 1
  view.setUint32(keyBase + 168, 0xffffffff, true); // multisample.mask
  return view;
}

test('CreateRenderPipeline2 applies FSSM SPI_PS_INPUT_CNTL @location remap without enablePipelineCache and after WGSL compaction', () => {
  const mock = createMockGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enablePipelineCache: false,
    enableAsyncPipelines: false,
    enableShaderFallback: false,
  });
  const rs = installRenderStatePackets(proc);

  const VS_HASH = '0x5fe7a88d9cb680b3';
  const PS_HASH = '0x56214b8d3b10a108';
  proc.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 3,
    stages: {
      [VS_HASH]: {
        stage: 'vertex',
        bindings: [],
        vs_outputs: [
          { semantic_reg: 1, location: 0 },
          { semantic_reg: 2, location: 1 },
        ],
      },
      [PS_HASH]: {
        stage: 'fragment',
        bindings: [],
        ps_inputs: [{ semantic_reg: 2, location: 0, mask: 3 }],
      },
    },
  });

  const vsWgsl = [
    'struct VsOut {',
    '  @builtin(position) pos: vec4<f32>,',
    '  @location(0) color0: vec4<f32>,',
    '  @location(1) uv0: vec4<f32>,',
    '};',
    '@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {',
    '  var o: VsOut;',
    '  o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);',
    '  o.color0 = vec4<f32>(1.0);',
    '  o.uv0 = vec4<f32>(0.5, 0.5, 0.0, 1.0);',
    '  return o;',
    '}',
  ].join('\n');

  // Pad PS WGSL beyond compaction threshold (>4 KiB) to verify ranged-mode WGSL retention.
  const padComment = '// ' + 'x'.repeat(5000);
  const psWgsl = [
    padComment,
    '@fragment fn fs_main(@location(0) in_uv: vec4<f32>) -> @location(0) vec4<f32> {',
    '  return vec4<f32>(in_uv.xy, 0.0, 1.0);',
    '}',
  ].join('\n');

  proc.registerShaderReflectionKey(10, VS_HASH);
  proc.registerShaderReflectionKey(11, PS_HASH);
  proc.executeCommandBuffer(
    new PacketBuilder()
      .createShaderModule(10, SHADER_STAGE.VERTEX, vsWgsl)
      .createShaderModule(11, SHADER_STAGE.FRAGMENT, psWgsl)
      .finish()
  );

  // Confirm post-compile compaction ran on entry.code while _interstageCode was retained.
  const fsEntry = proc.shaderModules.get(11);
  assert.ok(fsEntry._interstageCode && fsEntry._interstageCode.includes('@location(0) in_uv'));
  assert.equal(proc.pipelineCache, null, 'test must verify pipelineCache === null real-browser path');

  const rpView = buildCreateRenderPipeline2Payload(55065, 10, 11, 0);
  assert.equal(rs.handlePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, rpView, 0, rpView.byteLength), true);

  assert.equal(mock.createdRenderPipelines.length, 1);
  const createdFragMod = mock.createdRenderPipelines[0].desc.fragment.module;
  assert.ok(
    createdFragMod.code.includes('@location(1) in_uv'),
    `expected PS @location(0) to be remapped to @location(1), got:\n${createdFragMod.code.slice(-200)}`
  );
  assert.equal(rs.getTelemetry().interstagePatchedPipelines, 1);
  assert.equal(rs.getTelemetry().interstageLocationRemapFixes, 1);

  // Second pipeline with the same pair hits the bounded interstage module cache without recompiling.
  const modulesBefore = mock.createdModules.length;
  const rpView2 = buildCreateRenderPipeline2Payload(55066, 10, 11, 0);
  assert.equal(rs.handlePacket(V2_OPCODES.CREATE_RENDER_PIPELINE2, rpView2, 0, rpView2.byteLength), true);
  assert.equal(mock.createdModules.length, modulesBefore);
  assert.equal(rs.getTelemetry().interstageRemapCacheHits, 1);

  rs.destroy();
  proc.destroy();
});

test('promoteStorageBufferUniform promotes STORAGE -> UNIFORM|COPY_SRC and CreateBindGroup2 zero-pads undersized CBVs instead of all-zero dummies', () => {
  const mock = createMockGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    promoteStorageBufferUniform: true,
  });
  const rs = installRenderStatePackets(proc);

  // Create a 64-byte STORAGE-only buffer (0x80 | 0x08 COPY_DST = 0x88).
  proc.executeCommandBuffer(new PacketBuilder().createBuffer(100, 0x88, 64).finish());
  const bufObj = proc.buffers.get(100);
  assert.ok((bufObj.usage & 0x40) !== 0, 'STORAGE buffer must gain UNIFORM usage (#2227 parity)');
  assert.ok((bufObj.usage & 0x04) !== 0, 'STORAGE buffer must gain COPY_SRC usage for zero-pad copies');

  // CreateBindGroupLayout: binding 0 = uniform buffer with minBindingSize = 256.
  const bglBuf = new ArrayBuffer(24 + 24);
  const bglView = new DataView(bglBuf);
  bglView.setUint32(0, 200, true); // id
  bglView.setUint32(4, 1, true); // entry_count
  bglView.setUint32(8, 0, true); // flags
  // entry 0 at offset 24: binding=0, visibility=3 (VS|FS), type=0 (Buffer), subtype=0 (Uniform), minBindingSize=256
  bglView.setUint32(24, 0, true);
  bglView.setUint32(28, 3, true);
  bglView.setUint8(32, 0);
  bglView.setUint8(33, 0);
  bglView.setBigUint64(40, 256n, true);
  assert.equal(rs.handlePacket(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, bglView, 0, bglView.byteLength), true);

  // CreateBindGroup2: bind our 64-byte buffer 100 into binding 0 (minBindingSize = 256).
  const bgBuf = new ArrayBuffer(16 + 48);
  const bgView = new DataView(bgBuf);
  bgView.setUint32(0, 201, true); // id
  bgView.setUint32(4, 200, true); // layout_id
  bgView.setUint32(8, 1, true); // entry_count
  bgView.setUint32(12, 0, true); // flags
  // entry 0 at offset 16: binding=0, resource_type=0 (Buffer), resource_id=100, offset=0, size=64
  bgView.setUint32(16, 0, true);
  bgView.setUint32(20, 0, true);
  bgView.setUint32(24, 100, true);
  bgView.setBigUint64(32, 0n, true);
  bgView.setBigUint64(40, 64n, true);
  assert.equal(rs.handlePacket(V2_OPCODES.CREATE_BIND_GROUP2, bgView, 0, bgView.byteLength), true);

  assert.equal(rs.getTelemetry().undersizedBufferZeroPads, 1);
  assert.equal(rs.getTelemetry().bindGroupValidationFallbacks, 0);
  assert.equal(mock.bufferCopies.length, 1);
  assert.equal(mock.bufferCopies[0].src, bufObj);
  assert.equal(mock.bufferCopies[0].size, 64);
  const paddedTwin = mock.bufferCopies[0].dst;
  assert.ok(paddedTwin.size >= 256);

  // Subsequent WriteBuffer updates to source buffer 100 must live-mirror into the cached zero-padded twin.
  const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  proc.executeCommandBuffer(new PacketBuilder().writeBuffer(100, 16, payload).finish());
  assert.equal(rs.getTelemetry().paddedBufferWriteSyncs, 1);
  const twinWrite = mock.bufferWrites.find((w) => w.buffer === paddedTwin);
  assert.ok(twinWrite, 'WriteBuffer to source buffer must mirror into zero-padded twin buffer');
  assert.equal(twinWrite.dstOffset, 16);
  assert.deepEqual(Array.from(twinWrite.bytes), Array.from(payload));

  // Destroying the source buffer must evict the twin immediately and retire/destroy it once submitted.
  proc.executeCommandBuffer(new PacketBuilder().destroyResource(100).finish());
  assert.equal(rs._paddedBufferCache.size, 0);
  assert.equal(rs._paddedBuffersBySourceId.size, 0);
  proc._flushPendingUploads();
  assert.equal(paddedTwin.destroyed, true, 'zero-padded twin must be destroyed once pending uploads flush');

  rs.destroy();
  proc.destroy();
});

test('isExplicitLayoutCompatibleWithWgsl rejects mismatched texture sampleType (depth/uint/sint vs float)', () => {
  const floatLayout = [{ binding: 0, texture: { sampleType: 'float', viewDimension: '2d' } }];
  assert.equal(isExplicitLayoutCompatibleWithWgsl(floatLayout, [{ binding: 0, kind: 'texture' }]), true);
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(floatLayout, [{ binding: 0, kind: 'texture', sampleType: 'depth' }]),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(floatLayout, [{ binding: 0, kind: 'texture', sampleType: 'uint' }]),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(floatLayout, [{ binding: 0, kind: 'texture', sampleType: 'sint' }]),
    false
  );
  const depthLayout = [{ binding: 0, texture: { sampleType: 'depth', viewDimension: '2d' } }];
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(depthLayout, [{ binding: 0, kind: 'texture', sampleType: 'depth' }]),
    true
  );
  assert.equal(isExplicitLayoutCompatibleWithWgsl(depthLayout, [{ binding: 0, kind: 'texture' }]), false);
});

test('default 4 MiB WGSL compile limits allow 1.5 MiB compute & graphics shaders while explicit overrides still cap per-stage', () => {
  assert.equal(DEFAULT_MAX_WGSL_COMPILE_BYTES, 4 * 1024 * 1024);
  assert.equal(DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES, 4 * 1024 * 1024);
  assert.equal(DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS, 15000);

  const mockDefault = createMockGpu();
  const procDefault = new WgpuCommandProcessor(mockDefault.device, mockDefault.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
  });
  assert.equal(procDefault._shaderCompileInfoTimeoutMs, 15000);

  const pad320KiB = '// ' + 'a'.repeat(320 * 1024);
  const pad1500KiB = '// ' + 'c'.repeat(1536 * 1024);
  const fs320KiB = `${pad320KiB}\n@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  const cs1500KiB = `${pad1500KiB}\n@compute @workgroup_size(8, 8, 1) fn cs_main() {}`;

  procDefault.executeCommandBuffer(
    new PacketBuilder()
      .createShaderModule(1, SHADER_STAGE.FRAGMENT, fs320KiB)
      .createShaderModule(2, SHADER_STAGE.COMPUTE, cs1500KiB)
      .finish()
  );

  assert.equal(
    mockDefault.createdModules.length,
    2,
    '320 KiB fragment and 1.5 MiB compute shaders must both compile under 4 MiB defaults'
  );
  assert.equal(procDefault.getStats().oversizedWgslFallbacks, 0);
  procDefault.destroy();

  // Explicit per-stage override: permit >256 KiB graphics while capping compute at 256 KiB.
  const mockOverride = createMockGpu();
  const procOverride = new WgpuCommandProcessor(mockOverride.device, mockOverride.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    maxWgslCompileBytes: 256 * 1024,
    maxGraphicsWgslCompileBytes: 2 * 1024 * 1024,
  });

  const cs320KiB = `${pad320KiB}\n@compute @workgroup_size(1) fn cs_main() {}`;
  procOverride.executeCommandBuffer(
    new PacketBuilder()
      .createShaderModule(1, SHADER_STAGE.FRAGMENT, fs320KiB)
      .createShaderModule(2, SHADER_STAGE.COMPUTE, cs320KiB)
      .finish()
  );

  assert.equal(
    mockOverride.createdModules.length,
    1,
    '320 KiB fragment shader should compile while 320 KiB compute is capped by explicit 256 KiB override'
  );
  assert.equal(procOverride.getStats().oversizedWgslFallbacks, 1);
  procOverride.destroy();
});
