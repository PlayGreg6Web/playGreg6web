import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));
const chunkerMod = require('../web/workers/texture_write_chunker.js');
const tp = require('../web/workers/texture_packets.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

const MiB = 1024 * 1024;
const FOUR_MIB = 4 * MiB;

function makePatternBytes(length, useSab = false) {
  const buf = useSab ? new SharedArrayBuffer(length) : new ArrayBuffer(length);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < length; i += 1) {
    bytes[i] = ((i * 31) ^ (i >>> 8) ^ (i >>> 16)) & 0xff;
  }
  return bytes;
}

/**
 * Recording mock WebGPU queue that reconstructs every written texel/block into a
 * tight destination image and verifies zero gaps, zero overlaps, and <= maxChunkBytes.
 */
function createReconstructingQueue({ width, height, depth = 1, bw = 1, bh = 1, blockBytes = 4, rejectSab = true }) {
  const blocksX = Math.ceil(width / bw);
  const blocksY = Math.ceil(height / bh);
  const rowBytes = blocksX * blockBytes;
  const output = new Uint8Array(depth * blocksY * rowBytes);
  const coverage = new Uint8Array(depth * blocksY * blocksX);
  const calls = [];

  const queue = {
    writeTexture(dst, data, layout, size) {
      const isSab = typeof SharedArrayBuffer !== 'undefined' && data.buffer instanceof SharedArrayBuffer;
      if (rejectSab && isSab) {
        throw new TypeError('legacy WebGPU queue rejects SharedArrayBuffer');
      }
      const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      const ox = dst.origin ? dst.origin.x || 0 : 0;
      const oy = dst.origin ? dst.origin.y || 0 : 0;
      const oz = dst.origin ? dst.origin.z || 0 : 0;
      const w = size.width;
      const h = size.height !== undefined ? size.height : 1;
      const d = size.depthOrArrayLayers !== undefined ? size.depthOrArrayLayers : 1;
      const copyBx = Math.ceil(w / bw);
      const copyBy = Math.ceil(h / bh);
      const copyRowBytes = copyBx * blockBytes;
      const pitch = layout && layout.bytesPerRow !== undefined ? layout.bytesPerRow : copyRowBytes;
      const rpi = layout && layout.rowsPerImage !== undefined ? layout.rowsPerImage : copyBy;
      const baseOff = layout && layout.offset ? layout.offset : 0;

      for (let z = 0; z < d; z += 1) {
        for (let by = 0; by < copyBy; by += 1) {
          const srcOff = baseOff + (z * rpi + by) * pitch;
          const dstBx = ox / bw;
          const dstBy = oy / bh + by;
          const dstOff = ((oz + z) * blocksY + dstBy) * rowBytes + dstBx * blockBytes;
          output.set(bytes.subarray(srcOff, srcOff + copyRowBytes), dstOff);
          for (let bx = 0; bx < copyBx; bx += 1) {
            coverage[((oz + z) * blocksY + dstBy) * blocksX + dstBx + bx] += 1;
          }
        }
      }

      calls.push({
        origin: { x: ox, y: oy, z: oz },
        size: { width: w, height: h, depthOrArrayLayers: d },
        layout: {
          offset: baseOff,
          bytesPerRow: layout ? layout.bytesPerRow : undefined,
          rowsPerImage: layout ? layout.rowsPerImage : undefined,
        },
        byteLength: bytes.byteLength,
        bufferRef: data.buffer,
        isSab,
      });
    },
  };
  return { queue, output, coverage, calls, blocksX, blocksY, rowBytes };
}

function assertExactCoverage(coverage) {
  for (let i = 0; i < coverage.length; i += 1) {
    if (coverage[i] !== 1) {
      assert.fail(`expected exact single write at block ${i}, saw count ${coverage[i]}`);
    }
  }
}

function makeMockDevice(queue) {
  return {
    features: new Set(['texture-compression-bc']),
    queue,
    createTexture(desc) {
      return {
        desc,
        width: desc.size.width,
        height: desc.size.height || 1,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage,
        createView: () => ({}),
        destroy() {},
      };
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ end() {} }),
      beginComputePass: () => ({ end() {} }),
      finish: () => ({}),
    }),
  };
}

test('DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES is 4 MiB in both modules', () => {
  assert.equal(chunkerMod.DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES, FOUR_MIB);
  assert.equal(tp.DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES, FOUR_MIB);
});

test('6 MiB 2D rgba8unorm upload splits into 2 <= 4 MiB calls with exact byte coverage', () => {
  const width = 1024;
  const height = 1536; // 1024 * 1536 * 4 = 6 MiB
  const bpr = width * 4;
  const src = makePatternBytes(bpr * height, false);
  const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4 });
  const device = makeMockDevice(rec.queue);
  const proc = new WgpuCommandProcessor(device, null);
  const handler = tp.installTexturePackets(proc);
  const tex = device.createTexture({ size: { width, height, depthOrArrayLayers: 1 }, format: 'rgba8unorm', usage: 0x06 });
  const res = handler.writeTexture(
    { texture: tex, mipLevel: 0 }, src,
    { offset: 0, bytesPerRow: bpr, rowsPerImage: height }, { width, height, depthOrArrayLayers: 1 }
  );

  assert.equal(res.uploaded, true);
  assert.equal(res.zeroCopy, true);
  assert.equal(rec.calls.length, 2, '6 MiB upload at default 4 MiB cap must split into 2 strips');
  assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
  assert.ok(rec.calls.every((c) => c.bufferRef === src.buffer), 'non-SAB strips remain zero-copy');
  assert.deepEqual(rec.calls.map((c) => c.origin.y), [0, 1024]);
  assert.deepEqual(rec.calls.map((c) => c.size.height), [1024, 512]);
  assertExactCoverage(rec.coverage);
  assert.deepEqual(rec.output, src);
  assert.equal(handler.getStats().chunkedWrites, 1);
});

test('7.91 MiB 4K r8unorm Bink2 Y upload splits into 2 <= 4 MiB strips', () => {
  const width = 3840;
  const height = 2160; // 8,294,400 bytes = 7.91 MiB
  const src = makePatternBytes(width * height, false);
  const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 1 });
  const device = makeMockDevice(rec.queue);
  const proc = new WgpuCommandProcessor(device, null);
  const handler = tp.installTexturePackets(proc);
  const tex = device.createTexture({ size: { width, height, depthOrArrayLayers: 1 }, format: 'r8unorm', usage: 0x06 });
  handler.writeTexture(
    { texture: tex, mipLevel: 0 }, src,
    { bytesPerRow: width, rowsPerImage: height }, { width, height, depthOrArrayLayers: 1 }
  );

  assert.equal(rec.calls.length, 2);
  assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
  assert.deepEqual(rec.calls.map((c) => c.size.height), [1092, 1068]);
  assert.deepEqual(rec.calls.map((c) => c.origin.y), [0, 1092]);
  assertExactCoverage(rec.coverage);
  assert.deepEqual(rec.output, src);
});

test('8 MiB BC7 2D texture including non-block-multiple logical mip (2049x2049 & 1026x2050) aligns strips to 4-row BC blocks', () => {
  const blockInfo = tp.getTextureFormatBlockInfo('bc7-rgba-unorm');

  // A) Full 4096x2048 BC7 = 8 MiB via TexturePackets (block-multiple)
  {
    const width = 4096;
    const height = 2048;
    const blocksX = width / 4;
    const blocksY = height / 4;
    const bpr = blocksX * 16; // 16384 bytes/block-row
    const src = makePatternBytes(bpr * blocksY, false);
    const rec = createReconstructingQueue({ width, height, bw: 4, bh: 4, blockBytes: 16 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    const tex = device.createTexture({ size: { width, height, depthOrArrayLayers: 1 }, format: 'bc7-rgba-unorm', usage: 0x06 });
    handler.writeTexture(
      { texture: tex, mipLevel: 0 }, src,
      { bytesPerRow: bpr, rowsPerImage: blocksY }, { width, height, depthOrArrayLayers: 1 }
    );
    assert.equal(rec.calls.length, 2);
    assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
    assert.ok(rec.calls.every((c) => c.origin.y % 4 === 0 && c.size.height % 4 === 0));
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }

  // B) Non-block-multiple logical mip dimensions (2049x2049 and 1026x2050) dispatched directly:
  // intermediate strips use 4-row-aligned physical heights; final strip preserves exact logical copySize.
  for (const [width, height, cap] of [[2049, 2049, 2 * MiB], [1026, 2050, 1 * MiB]]) {
    const blocksX = Math.ceil(width / 4);
    const blocksY = Math.ceil(height / 4);
    const bpr = blocksX * 16;
    const src = makePatternBytes(bpr * blocksY, false);
    const rec = createReconstructingQueue({ width, height, bw: 4, bh: 4, blockBytes: 16 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc, { maxWriteChunkBytes: cap });
    const tex = { width, height, depthOrArrayLayers: 1, mipLevelCount: 1, dimension: '2d', format: 'bc7-rgba-unorm', usage: 0x06, sampleCount: 1 };

    const res = handler._dispatchDirectWriteTexture(
      rec.queue, tex, 'bc7-rgba-unorm', blockInfo, 0, 0, 0, 0,
      src, 0, bpr, blocksY, width, height, 1, 'all', true, null
    );
    assert.equal(res.chunked, true);
    assert.ok(rec.calls.length >= 2);
    assert.ok(rec.calls.every((c) => c.byteLength <= cap));
    for (let i = 0; i < rec.calls.length - 1; i += 1) {
      assert.equal(rec.calls[i].origin.y % 4, 0, 'strip origin.y must be 4-row BC aligned');
      assert.equal(rec.calls[i].size.height % 4, 0, 'intermediate strip height must be 4-row BC aligned');
      assert.equal(rec.calls[i].size.width, width);
    }
    const last = rec.calls[rec.calls.length - 1];
    assert.equal(last.origin.y % 4, 0);
    assert.equal(last.origin.y + last.size.height, height, 'final strip must reach exact logical height');
    assert.equal(last.size.width, width, 'final strip must preserve exact logical width');
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }
});

test('6 MiB 3D and 2D-array textures chunk cleanly across slices with origin.z advancing', () => {
  // 1) 3D texture: 512x512x6 rgba8unorm = 6 MiB (each slice = 1 MiB -> batched 4 + 2 slices)
  {
    const width = 512;
    const height = 512;
    const depth = 6;
    const bpr = width * 4;
    const src = makePatternBytes(bpr * height * depth, false);
    const rec = createReconstructingQueue({ width, height, depth, bw: 1, bh: 1, blockBytes: 4 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    const tex = device.createTexture({ size: { width, height, depthOrArrayLayers: depth }, dimension: '3d', format: 'rgba8unorm', usage: 0x06 });
    handler.writeTexture(
      { texture: tex, mipLevel: 0 }, src,
      { bytesPerRow: bpr, rowsPerImage: height }, { width, height, depthOrArrayLayers: depth }
    );
    assert.equal(rec.calls.length, 2);
    assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
    assert.deepEqual(rec.calls.map((c) => c.origin.z), [0, 4]);
    assert.deepEqual(rec.calls.map((c) => c.size.depthOrArrayLayers), [4, 2]);
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }

  // 2) 2D-array texture where EACH slice is 6 MiB (> 4 MiB) -> row-strip chunked within each slice!
  {
    const width = 1024;
    const height = 1536;
    const depth = 2;
    const bpr = width * 4;
    const src = makePatternBytes(bpr * height * depth, false);
    const rec = createReconstructingQueue({ width, height, depth, bw: 1, bh: 1, blockBytes: 4 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    const tex = device.createTexture({ size: { width, height, depthOrArrayLayers: depth }, dimension: '2d', format: 'rgba8unorm', usage: 0x06 });
    handler.writeTexture(
      { texture: tex, mipLevel: 0 }, src,
      { bytesPerRow: bpr, rowsPerImage: height }, { width, height, depthOrArrayLayers: depth }
    );
    assert.equal(rec.calls.length, 4, '2 layers x 6 MiB must split into 4 <= 4 MiB strips');
    assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
    assert.deepEqual(rec.calls.map((c) => c.origin.z), [0, 0, 1, 1]);
    assert.deepEqual(rec.calls.map((c) => c.origin.y), [0, 1024, 0, 1024]);
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }
});

test('omitted bytesPerRow (tight pitch) and untracked texture objects (extractTextureGeometry .usage & textureId lookup) chunk cleanly', () => {
  // 1) Omitted bytesPerRow on a 6 MiB tightly-packed texture NOT in _textureObjMeta (only desc.usage present!)
  {
    const width = 1024;
    const height = 1536;
    const src = makePatternBytes(width * height * 4, false);
    const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    // Deliberately omit top-level tex.usage so extractTextureGeometry must pull usage from tex.desc.usage!
    const untrackedTex = {
      desc: { size: { width, height, depthOrArrayLayers: 1 }, mipLevelCount: 1, dimension: '2d', format: 'rgba8unorm', usage: 0x02 },
    };

    handler.writeTexture(
      { texture: untrackedTex, mipLevel: 0 },
      src,
      { offset: 0 }, // bytesPerRow & rowsPerImage intentionally omitted!
      { width, height, depthOrArrayLayers: 1 }
    );
    assert.equal(rec.calls.length, 2, 'omitted bytesPerRow + untracked desc.usage texture must chunk <= 4 MiB');
    assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }

  // 2) Single-row wide upload (> chunkMax) with omitted bytesPerRow splits cleanly along X columns
  {
    const width = 2048;
    const height = 1;
    const src = makePatternBytes(width * 4, false);
    const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc, { maxWriteChunkBytes: 4096 });
    const tex = { width, height, depthOrArrayLayers: 1, mipLevelCount: 1, dimension: '2d', format: 'rgba8unorm', usage: 0x02 };

    handler.writeTexture({ texture: tex, mipLevel: 0 }, src, {}, { width, height, depthOrArrayLayers: 1 });
    assert.equal(rec.calls.length, 2);
    assert.ok(rec.calls.every((c) => c.byteLength === 4096 && c.layout.bytesPerRow === undefined));
    assert.deepEqual(rec.calls.map((c) => c.origin.x), [0, 1024]);
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }

  // 3) Texture whose .usage lives ONLY in handler._textureMeta keyed by textureId (not on tex object)
  {
    const width = 1024;
    const height = 1536;
    const src = makePatternBytes(width * height * 4, false);
    const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4 });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    const opaqueTex = {};
    handler._textureMeta.set(777, {
      width, height, depthOrArrayLayers: 1, mipLevelCount: 1,
      dimension: '2d', format: 'rgba8unorm', usage: 0x02, sampleCount: 1,
    });
    handler._textureFormats.set(777, 'rgba8unorm');

    handler.writeTexture(
      { texture: opaqueTex, mipLevel: 0 },
      src,
      { bytesPerRow: width * 4, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
      777
    );
    assert.equal(rec.calls.length, 2, 'textureId lookup in _dispatchDirectWriteTexture must find tracked metadata');
    assert.ok(rec.calls.every((c) => c.byteLength <= FOUR_MIB));
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, src);
  }
});

test('SAB-backed > 4 MiB upload reuses bounded <= 4 MiB scratch without full-image allocation', () => {
  const width = 1024;
  const height = 2560; // 10 MiB > 4 MiB
  const bpr = width * 4;
  const src = makePatternBytes(bpr * height, true);

  // A) Via TexturePackets (reuses slot0 scratch capped at 4 MiB instead of 10 MiB)
  {
    const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4, rejectSab: true });
    const device = makeMockDevice(rec.queue);
    const proc = new WgpuCommandProcessor(device, null);
    const handler = tp.installTexturePackets(proc);
    const tex = device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: 0x06,
    });

    const res = handler.writeTexture(
      { texture: tex, mipLevel: 0 },
      src,
      { bytesPerRow: bpr, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 }
    );
    assert.equal(res.uploaded, true);
    assert.equal(res.copiedFromSab, true);
    assert.equal(rec.calls.length, 3, '10 MiB SAB upload splits into 4 + 4 + 2 MiB strips');
    assert.ok(rec.calls.every((c) => !c.isSab && c.byteLength <= FOUR_MIB));
    assert.equal(handler._scratchBuffer.byteLength, FOUR_MIB, 'scratch never grows beyond 4 MiB chunk cap');
    assert.equal(handler.getStats().scratchBufferAllocations, 1);
    assert.equal(handler.getStats().scratchBufferReuses, 2);
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, new Uint8Array(src));
  }

  // B) Standalone TextureWriteChunker bounded scratch reuse + trimScratch + destroy
  {
    const rec = createReconstructingQueue({ width, height, bw: 1, bh: 1, blockBytes: 4, rejectSab: true });
    const chunker = new chunkerMod.TextureWriteChunker({ maxChunkBytes: FOUR_MIB });
    const texMeta = { width, height, depthOrArrayLayers: 1, mipLevelCount: 1, dimension: '2d', format: 'rgba8unorm', usage: 0x02, sampleCount: 1 };
    const result = chunker.dispatch(rec.queue, src, {
      chunkMax: FOUR_MIB, srcAvailBytes: src.byteLength, hasSize: true, texture: texMeta, texMeta,
      textureFormat: 'rgba8unorm', blockInfo: tp.getTextureFormatBlockInfo('rgba8unorm'),
      effMipLevel: 0, effOx: 0, effOy: 0, effOz: 0, effW: width, effH: height, effD: 1,
      dstAspect: 'all', layoutOffset: 0, layoutBytesPerRow: bpr, layoutRowsPerImage: height,
    });
    assert.equal(result.handled, true);
    assert.equal(result.chunked, true);
    assert.equal(result.chunkCount, 3);
    assert.equal(chunker.getStats().scratchBufferBytes, FOUR_MIB);
    assert.equal(chunker.getStats().scratchAllocations, 1);
    assert.equal(chunker.getStats().scratchReuses, 2);
    assertExactCoverage(rec.coverage);
    assert.deepEqual(rec.output, new Uint8Array(src));
    assert.equal(chunker.trimScratch(), FOUR_MIB);
    assert.equal(chunker.getStats().scratchBufferBytes, 0);
    chunker.destroy();
  }
});

test('classic Web Worker VM importScripts double-load is idempotent with zero lexical leaks', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'texture_write_chunker.js'), 'utf8');
  assert.ok(!/^\s*import\s+/m.test(src), 'must not use ES module import syntax');
  assert.ok(!/^\s*export\s+/m.test(src), 'must not use ES module export syntax');

  const imported = [];
  const sandbox = {
    console, ArrayBuffer, SharedArrayBuffer, DataView, Uint8Array, Uint16Array, Uint32Array,
    Int32Array, Float32Array, BigUint64Array, Map, Set, WeakMap, WeakSet, Symbol, Math, Number, Object,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  assert.doesNotThrow(() => {
    ctx.importScripts('./texture_write_chunker.js');
    ctx.importScripts('./texture_write_chunker.js');
    ctx.importScripts('./texture_packets.js');
    ctx.importScripts('./texture_packets.js');
  });

  assert.doesNotThrow(() => {
    vm.runInContext(`
      const DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES = 0;
      const MIN_WRITE_TEXTURE_CHUNK_BYTES = 0;
      class TextureWriteChunker {}
    `, ctx);
  }, 'texture_write_chunker.js must leak zero top-level lexical declarations');

  assert.equal(ctx.PlayGta6TextureWriteChunker.DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES, FOUR_MIB);
  assert.equal(typeof ctx.PlayGta6TextureWriteChunker.TextureWriteChunker, 'function');
  assert.equal(ctx.PlayGta6TexturePackets.DEFAULT_MAX_WRITE_TEXTURE_CHUNK_BYTES, FOUR_MIB);
  assert.equal(globalThis.PlayGta6TextureWriteChunker, chunkerMod);
});
