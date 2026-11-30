import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const {
  DIRTY_BY,
  WRITE_CLEAR_ACTION,
  TEXTURE_USAGE_RENDER_ATTACHMENT,
  TEXTURE_USAGE_STORAGE_BINDING,
  PendingTextureClear,
  TextureClearTracker,
  createTextureClearTracker,
} = require('../web/workers/texture_clear_tracker.js');

const {
  WgpuCommandProcessor,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  OPCODE_CLEAR_TEXTURE,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_DIMENSION,
  SHADER_STAGE,
} = require('../web/workers/wgpu_worker.js');

const {
  installRenderStatePackets,
  TEXTURE_FORMAT_NAMES: V2_TEXTURE_FORMAT_NAMES,
} = require('../web/workers/render_state_packets.js');

function v2FormatCode(name) {
  const idx = V2_TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown v2 format ${name}`);
  return idx;
}

class StreamBuilder {
  constructor() {
    this._chunks = [];
  }

  packet(opcode, payload = new Uint8Array(0)) {
    const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
    const out = new Uint8Array(8 + bytes.byteLength);
    const view = new DataView(out.buffer);
    view.setUint16(0, opcode, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, bytes.byteLength, true);
    out.set(bytes, 8);
    this._chunks.push(out);
    return this;
  }

  beginFrame() {
    return this.packet(OPCODES.BEGIN_FRAME);
  }

  present() {
    return this.packet(OPCODES.PRESENT);
  }

  createTexture(
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    format = TEXTURE_FORMAT.RGBA8_UNORM,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension = TEXTURE_DIMENSION.DIM_2D
  ) {
    const buf = new ArrayBuffer(32);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevels, true);
    view.setUint32(20, format, true);
    view.setUint32(24, usage, true);
    view.setUint32(28, dimension, true);
    return this.packet(OPCODES.CREATE_TEXTURE, new Uint8Array(buf));
  }

  createTexture2({
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    sampleCount = 1,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension = TEXTURE_DIMENSION.DIM_2D,
    format = 'rgba8unorm',
  }) {
    const buf = new ArrayBuffer(40);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevels, true);
    view.setUint32(20, sampleCount, true);
    view.setUint32(24, usage, true);
    view.setUint8(28, dimension);
    view.setUint8(29, typeof format === 'number' ? format : v2FormatCode(format));
    return this.packet(OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
  }

  writeTexture({
    textureId,
    mipLevel = 0,
    originX = 0,
    originY = 0,
    originZ = 0,
    width,
    height,
    depthOrLayers = 1,
    bytesPerRow = 0,
    rowsPerImage = 0,
    bytes,
  }) {
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const buf = new ArrayBuffer(48 + data.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, textureId, true);
    view.setUint32(4, mipLevel, true);
    view.setUint32(8, originX, true);
    view.setUint32(12, originY, true);
    view.setUint32(16, originZ, true);
    view.setUint32(20, width, true);
    view.setUint32(24, height, true);
    view.setUint32(28, depthOrLayers, true);
    view.setUint32(32, bytesPerRow, true);
    view.setUint32(36, rowsPerImage, true);
    view.setUint32(40, data.byteLength, true);
    new Uint8Array(buf, 48).set(data);
    return this.packet(OPCODES.WRITE_TEXTURE, new Uint8Array(buf));
  }

  clearTexture(textureId) {
    const buf = new ArrayBuffer(8);
    new DataView(buf).setUint32(0, textureId, true);
    return this.packet(OPCODE_CLEAR_TEXTURE, new Uint8Array(buf));
  }

  copyTexture({
    dstId,
    srcId,
    dstMip = 0,
    srcMip = 0,
    dstX = 0,
    dstY = 0,
    dstZ = 0,
    srcX = 0,
    srcY = 0,
    srcZ = 0,
    width,
    height,
    depthOrLayers = 1,
  }) {
    const buf = new ArrayBuffer(56);
    const view = new DataView(buf);
    view.setUint32(0, dstId, true);
    view.setUint32(4, srcId, true);
    view.setUint32(8, dstMip, true);
    view.setUint32(12, srcMip, true);
    view.setUint32(16, dstX, true);
    view.setUint32(20, dstY, true);
    view.setUint32(24, dstZ, true);
    view.setUint32(28, srcX, true);
    view.setUint32(32, srcY, true);
    view.setUint32(36, srcZ, true);
    view.setUint32(40, width, true);
    view.setUint32(44, height, true);
    view.setUint32(48, depthOrLayers, true);
    return this.packet(OPCODE_COPY_TEXTURE, new Uint8Array(buf));
  }

  createShaderModule(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const buf = new ArrayBuffer(16 + enc.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, stage, true);
    view.setUint32(8, enc.byteLength, true);
    new Uint8Array(buf, 16).set(enc);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
  }

  createRenderPipeline(id, vsId, fsId = 0) {
    const buf = new ArrayBuffer(24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, vsId, true);
    view.setUint32(8, fsId, true);
    return this.packet(OPCODES.CREATE_RENDER_PIPELINE, new Uint8Array(buf));
  }

  setPipeline(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this.packet(OPCODES.SET_PIPELINE, new Uint8Array(buf));
  }

  draw(vertexCount) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, vertexCount, true);
    view.setUint32(4, 1, true);
    return this.packet(OPCODES.DRAW, new Uint8Array(buf));
  }

  finish() {
    const total = this._chunks.reduce((sum, c) => sum + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this._chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out.buffer;
  }
}

function createMockWebGpu() {
  let nextHandle = 1;
  let encodersCreated = 0;
  const submits = [];
  const events = [];
  const copyBufferToTextures = [];
  const copyTextureToTextures = [];
  const renderPasses = [];

  const device = {
    features: new Set(),
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const size = desc.size || {};
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        destroyed: false,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', handle: nextHandle++, textureHandle: tex.handle, viewDesc };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createRenderPipeline(desc) {
      return { kind: 'GPURenderPipeline', handle: nextHandle++, desc };
    },
    createCommandEncoder() {
      encodersCreated += 1;
      const encId = encodersCreated;
      const ops = [];
      return {
        encId,
        beginRenderPass(desc) {
          renderPasses.push(desc);
          ops.push({ op: 'beginRenderPass' });
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {
              ops.push({ op: 'draw' });
            },
            drawIndexed() {},
            end() {
              ops.push({ op: 'renderPass.end' });
            },
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        copyBufferToTexture(src, dst, copySize) {
          const rec = { op: 'copyBufferToTexture', src, dst, copySize };
          copyBufferToTextures.push(rec);
          ops.push(rec);
        },
        copyTextureToTexture(src, dst, copySize) {
          const rec = { op: 'copyTextureToTexture', src, dst, copySize };
          copyTextureToTextures.push(rec);
          ops.push(rec);
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encId, ops };
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        const firstByte = data && data.byteLength > 0 ? data[0] : -1;
        events.push({
          op: 'queue.writeTexture',
          texture: dst.texture,
          mipLevel: dst.mipLevel,
          firstByte,
          size: { ...size },
        });
      },
      submit(cbs) {
        submits.push(cbs);
        events.push({
          op: 'queue.submit',
          ops: cbs.flatMap((cb) => cb.ops.map((o) => o.op)),
        });
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };

  const ctx = {
    getCurrentTexture: () => ({
      createView: () => ({ kind: 'GPUTextureView', id: 'swapchain' }),
    }),
  };

  return {
    device,
    ctx,
    getEncodersCreated: () => encodersCreated,
    submits,
    events,
    copyBufferToTextures,
    copyTextureToTextures,
    renderPasses,
  };
}

test('TextureClearTracker & PendingTextureClear: #2530 clean/dirty rules and clear_model.h subresource coverage parity', () => {
  assert.equal(globalThis.PlayGta6TextureClearTracker.TextureClearTracker, TextureClearTracker);

  const tracker = createTextureClearTracker();

  // 1) Fresh non-RT/non-storage texture is clean -> skipped!
  tracker.registerTexture(1, { usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST });
  assert.equal(tracker.isClean(1), true);
  const geom1 = { width: 8, height: 8, depthOrArrayLayers: 1, mipLevelCount: 2, dimension: '2d', blockW: 1, blockH: 1, blockBytes: 4, usage: TEXTURE_USAGE.COPY_DST };
  const s1 = tracker.scheduleClear(1, geom1);
  assert.equal(s1.skipped, true);
  assert.equal(s1.bytesSkipped, 8 * 8 * 4 + 4 * 4 * 4);
  assert.equal(tracker.clearSkippedClean, 1);

  // 2) GPU-writable (RENDER_ATTACHMENT / STORAGE_BINDING) is NEVER provably clean.
  tracker.registerTexture(2, { usage: TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE.COPY_DST });
  tracker.registerTexture(3, { usage: TEXTURE_USAGE_STORAGE_BINDING | TEXTURE_USAGE.COPY_DST });
  assert.equal(tracker.isClean(2), false);
  assert.equal(tracker.isClean(3), false);
  assert.equal(tracker.getDirtyMask(2), DIRTY_BY.GPU_WRITABLE);
  assert.equal(tracker.getDirtyMask(3), DIRTY_BY.GPU_WRITABLE);

  // 3) CPU write marks texture 1 dirty -> next clear schedules pending clear.
  const wAction = tracker.noteWriteArgs(1, 0, 0, 0, 0, 8, 8, 1);
  assert.equal(wAction, WRITE_CLEAR_ACTION.NO_PENDING);
  assert.equal(tracker.isClean(1), false);
  assert.equal(tracker.getDirtyMask(1), DIRTY_BY.CPU_WRITE);

  const s2 = tracker.scheduleClear(1, geom1);
  assert.equal(s2.skipped, false);
  assert.equal(s2.scheduled, true);
  assert.equal(tracker.pendingCount, 1);

  // Full-subresource write to mip 0 elides mip 0 (partial pending remains for mip 1).
  const wMip0 = tracker.noteWriteArgs(1, 0, 0, 0, 0, 8, 8, 1, true);
  assert.equal(wMip0, WRITE_CLEAR_ACTION.ELIDED_PARTIAL);
  const remainingCopies = tracker.getPendingClear(1).planZeroCopies().copies;
  assert.equal(remainingCopies.length, 1);
  assert.equal(remainingCopies[0].mip, 1);

  // Full-subresource write to mip 1 completely elides the pending clear!
  const wMip1 = tracker.noteWriteArgs(1, 1, 0, 0, 0, 4, 4, 1, true);
  assert.equal(wMip1, WRITE_CLEAR_ACTION.ELIDED_ALL);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(tracker.clearsElidedByWrite, 1);

  // 4) 3D PendingTextureClear prefix slice coverage (clear_model.h parity).
  const pc3d = new PendingTextureClear({
    width: 8,
    height: 8,
    depthOrArrayLayers: 4,
    mipLevelCount: 2,
    dimension: '3d',
    blockW: 1,
    blockH: 1,
    blockBytes: 4,
  });
  assert.equal(pc3d.noteWrite(0, 0, 0, 0, 8, 8, 2, false), true); // covers slices 0..2 of mip 0
  assert.equal(pc3d.noteWrite(0, 0, 0, 3, 8, 8, 1, false), false); // gap at slice 2 -> needs flush
  const copies3d = pc3d.planZeroCopies().copies;
  assert.equal(copies3d.length, 2);
  assert.equal(copies3d[0].mip, 0);
  assert.equal(copies3d[0].z, 2);
  assert.equal(copies3d[0].depth, 2);
  assert.equal(copies3d[1].mip, 1);
  assert.equal(copies3d[1].depth, 2);

  // 5) CopyTexture dst marks dirty and signals flush if pending clear exists.
  tracker.registerTexture(4, { usage: TEXTURE_USAGE.COPY_DST });
  assert.equal(tracker.isClean(4), true);
  assert.equal(tracker.noteCopy(4, 1), false);
  assert.equal(tracker.getDirtyMask(4), DIRTY_BY.COPY_DST);
  assert.equal(tracker.isClean(4), false);

  tracker.destroy();
});

test('WgpuCommandProcessor: #2530 skips clean clears, elides full-subresource WriteTexture clears, and batches multiple clears onto one encoder', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx);
  installRenderStatePackets(proc);

  // 1) Freshly created non-RT/non-storage textures skip ClearTexture with ZERO submits/encoders.
  proc.executeCommandBuffer(
    new StreamBuilder()
      .createTexture2({ id: 10, width: 16, height: 16, mipLevels: 2, format: 'rgba8unorm' })
      .clearTexture(10)
      .finish()
  );
  assert.equal(mock.submits.length, 0);
  assert.equal(mock.copyBufferToTextures.length, 0);
  assert.equal(proc.getStats().clearTextureStats.skippedClean, 1);
  assert.equal(proc.getTextureClearStats().clearSkippedClean, 1);

  // 2) Dirty texture 10 -> ClearTexture -> full-subresource WriteTexture to both mips elides clear completely!
  proc.executeCommandBuffer(
    new StreamBuilder()
      .writeTexture({
        textureId: 10,
        mipLevel: 0,
        width: 16,
        height: 16,
        bytesPerRow: 64,
        rowsPerImage: 16,
        bytes: new Uint8Array(16 * 16 * 4).fill(0xaa),
      })
      .clearTexture(10)
      .writeTexture({
        textureId: 10,
        mipLevel: 0,
        width: 16,
        height: 16,
        bytesPerRow: 64,
        rowsPerImage: 16,
        bytes: new Uint8Array(16 * 16 * 4).fill(0xbb),
      })
      .writeTexture({
        textureId: 10,
        mipLevel: 1,
        width: 8,
        height: 8,
        bytesPerRow: 32,
        rowsPerImage: 8,
        bytes: new Uint8Array(8 * 8 * 4).fill(0xcc),
      })
      .finish()
  );
  assert.equal(mock.copyBufferToTextures.length, 0, 'full-subresource WriteTextures must elide pending clear completely');
  assert.equal(proc.getTextureClearStats().clearsElidedByWrite, 1);

  // 3) Multiple dirty ClearTextures + RenderAttachment ClearTextures before Present all batch onto ONE frame encoder/submit!
  const submitsBefore = mock.submits.length;
  const encodersBefore = mock.getEncodersCreated();
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .createTexture2({ id: 20, width: 8, height: 8, format: 'rgba8unorm', usage: TEXTURE_USAGE.COPY_DST })
      .createTexture2({ id: 21, width: 8, height: 8, format: 'rgba8unorm', usage: TEXTURE_USAGE.COPY_DST })
      .createTexture2({
        id: 22,
        width: 8,
        height: 8,
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.COPY_DST,
      })
      .writeTexture({ textureId: 20, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(1) })
      .writeTexture({ textureId: 21, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(2) })
      .clearTexture(20)
      .clearTexture(21)
      .clearTexture(22)
      .present()
      .finish()
  );

  assert.equal(mock.submits.length - submitsBefore, 1, '3 ClearTextures + Present must batch into ONE queue.submit');
  assert.equal(mock.getEncodersCreated() - encodersBefore, 1, '3 ClearTextures + Present must share ONE CommandEncoder');
  assert.equal(mock.copyBufferToTextures.length, 2);
  assert.equal(proc.getValidationErrors().length, 0);

  // 4) ClearTexture after open pass commands queues into _passCommands (ends pass before clear, zero extra submits).
  const submitsBeforeQueued = mock.submits.length;
  proc.executeCommandBuffer(
    new StreamBuilder()
      .createShaderModule(1, SHADER_STAGE.VERTEX, '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }')
      .createShaderModule(2, SHADER_STAGE.FRAGMENT, '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }')
      .createRenderPipeline(100, 1, 2)
      .beginFrame()
      .setPipeline(100)
      .draw(3)
      .clearTexture(22)
      .present()
      .finish()
  );
  assert.equal(mock.submits.length - submitsBeforeQueued, 1, 'ClearTexture inside pass stream must not submit a standalone encoder');
  const lastOps = mock.submits[mock.submits.length - 1][0].ops.map((o) => o.op);
  const drawIdx = lastOps.indexOf('draw');
  const endIdx = lastOps.indexOf('renderPass.end');
  assert.ok(drawIdx >= 0 && endIdx > drawIdx, `expected draw -> renderPass.end -> clear renderPass, got ${lastOps}`);

  proc.destroy();
});

test('CopyTexture: selective _pendingEncoder flush for unrelated textures, multi-copy batching, and #2553/#2556 write ordering', () => {
  const mock = createMockWebGpu();
  const fakeStagingPool = {
    _destroyed: false,
    stageTextureUpload(encoder, texture, _data, layout) {
      encoder.copyBufferToTexture(
        { buffer: { kind: 'StagingBuf' }, offset: 0, bytesPerRow: layout.bytesPerRow || 256 },
        { texture, mipLevel: layout.mipLevel || 0, origin: { x: 0, y: 0, z: 0 } },
        { width: layout.width, height: layout.height, depthOrArrayLayers: layout.depthOrArrayLayers || 1 }
      );
    },
    prepareSubmit() {},
  };
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { stagingPool: fakeStagingPool });

  // Create 4 textures: tex 1 (staged upload), tex 2 -> tex 3 -> tex 4 (unrelated copy chain).
  proc.executeCommandBuffer(
    new StreamBuilder()
      .createTexture(1, 8, 8)
      .createTexture(2, 8, 8)
      .createTexture(3, 8, 8)
      .createTexture(4, 8, 8)
      .finish()
  );

  // Stage an upload to tex 1, then run TWO copies on UNRELATED textures (2->3, 3->4) + Present:
  // Neither copy touches tex 1, so _pendingEncoder must NOT be flushed early — everything merges
  // into ONE encoder and ONE submit!
  const submitsBefore = mock.submits.length;
  const encodersBefore = mock.getEncodersCreated();
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .writeTexture({ textureId: 1, width: 8, height: 8, bytesPerRow: 256, rowsPerImage: 8, bytes: new Uint8Array(256 * 8).fill(0x11) })
      .copyTexture({ dstId: 3, srcId: 2, width: 8, height: 8 })
      .copyTexture({ dstId: 4, srcId: 3, width: 8, height: 8 })
      .present()
      .finish()
  );

  assert.equal(mock.submits.length - submitsBefore, 1, 'unrelated CopyTextures must batch onto _pendingEncoder without flushing');
  assert.equal(mock.getEncodersCreated() - encodersBefore, 1, 'staged upload + 2 copies + Present must share ONE CommandEncoder');
  assert.equal(mock.copyTextureToTextures.length, 2);

  // Overwrite-src ordering invariant: CopyTexture(dst=3, src=2) batched on _pendingEncoder,
  // followed by direct queue.writeTexture(2) MUST flush _pendingEncoder BEFORE overwriting src=2!
  const procDirect = new WgpuCommandProcessor(mock.device, mock.ctx);
  procDirect.executeCommandBuffer(
    new StreamBuilder()
      .createTexture(10, 4, 4)
      .createTexture(11, 4, 4)
      .finish()
  );
  mock.events.length = 0;
  procDirect.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .copyTexture({ dstId: 11, srcId: 10, width: 4, height: 4 })
      .writeTexture({ textureId: 10, width: 4, height: 4, bytesPerRow: 16, rowsPerImage: 4, bytes: new Uint8Array(64).fill(0x99) })
      .present()
      .finish()
  );
  const copySubmitIdx = mock.events.findIndex(
    (e) => e.op === 'queue.submit' && e.ops.includes('copyTextureToTexture')
  );
  const overwriteIdx = mock.events.findIndex(
    (e) => e.op === 'queue.writeTexture' && e.firstByte === 0x99
  );
  assert.ok(copySubmitIdx >= 0, 'batched CopyTexture must be flushed before src overwrite');
  assert.ok(overwriteIdx > copySubmitIdx, 'direct queue.writeTexture(src) must run strictly AFTER CopyTexture submit');

  procDirect.destroy();
  proc.destroy();
});

test('texture_clear_tracker.js loads cleanly via classic Web Worker importScripts twice with zero lexical collisions', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'texture_clear_tracker.js'), 'utf8');
  const vmCtx = vm.createContext({ console });
  vmCtx.self = vmCtx;
  assert.doesNotThrow(() => {
    vm.runInContext(src, vmCtx, { filename: 'texture_clear_tracker.js' });
    vm.runInContext(src, vmCtx, { filename: 'texture_clear_tracker.js' });
  });
  assert.ok(vmCtx.PlayGta6TextureClearTracker);
  assert.equal(typeof vmCtx.PlayGta6TextureClearTracker.TextureClearTracker, 'function');
  assert.equal(typeof vmCtx.PlayGta6TextureClearTracker.PendingTextureClear, 'function');
});
