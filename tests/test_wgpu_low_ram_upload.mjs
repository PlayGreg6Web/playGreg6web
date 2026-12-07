import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { WgpuStagingPool } = require('../web/workers/wgpu_staging_pool.js');
const { TexturePackets, getTextureFormatBlockInfo } = require('../web/workers/texture_packets.js');

function checkTexture({ width, height, depth, block, blockBytes, bytesPerRow, rowsPerImage, cap, shared, extension = false, origin = {x:0,y:0,z:0}, prefix = 0 }) {
  const rows = Math.ceil(height / block);
  const rowBytes = Math.ceil(width / block) * blockBytes;
  const length = (depth - 1) * rowsPerImage * bytesPerRow + (rows - 1) * bytesPerRow + rowBytes;
  const source = new Uint8Array(shared ? new SharedArrayBuffer(length + prefix) : new ArrayBuffer(length + prefix));
  for (let i = 0; i < source.length; i++) source[i] = (i * 13 + (i >>> 8)) % 251;
  const output = new Uint8Array(depth * rows * rowBytes);
  const writes = [];
  const device = { queue: { writeTexture(dst, data, layout, size) {
    if (typeof SharedArrayBuffer !== 'undefined' && data.buffer instanceof SharedArrayBuffer) {
      throw new TypeError('WebGPU legacy runtime: queue.writeTexture rejects SharedArrayBuffer view');
    }
    writes.push(data.byteLength);
    const writeRows = Math.ceil(size.height / block);
    const writeRowBytes = Math.ceil(size.width / block) * blockBytes;
    const pitch = layout.bytesPerRow || writeRowBytes;
    const slicePitch = (layout.rowsPerImage || writeRows) * pitch;
    for (let z = 0; z < size.depthOrArrayLayers; z++) {
      for (let y = 0; y < writeRows; y++) {
        const from = z * slicePitch + y * pitch;
        const to = ((dst.origin.z - origin.z + z) * rows + (dst.origin.y - origin.y) / block + y) * rowBytes + (dst.origin.x - origin.x) / block * blockBytes;
        output.set(data.subarray(from, from + writeRowBytes), to);
      }
    }
  } } };
  const format = block === 4 ? 'bc7-rgba-unorm' : 'rgba8unorm';
  if (extension) {
    const handler = new TexturePackets({device}, null, {maxWriteChunkBytes: cap || 1024 * 1024});
    handler._dispatchDirectWriteTexture(device.queue, {format, width:width + origin.x, height:height + origin.y, depthOrArrayLayers:depth + origin.z, mipLevelCount:1, dimension:'2d', usage:2, sampleCount:1}, format, getTextureFormatBlockInfo(format), 0, origin.x, origin.y, origin.z,
      source, prefix, bytesPerRow, rowsPerImage, width, height, depth, 'all', true, null);
  } else {
    const pool = new WgpuStagingPool({ device, memoryProfile: 'low', ...(cap ? { maxDirectWriteTextureChunkBytes: cap, maxWriteBufferChunkBytes: cap } : {}) });
    pool.writeTexture({ device, _textureMeta: new Map([[1, { format, width: width + origin.x, height: height + origin.y, depthOrArrayLayers: depth + origin.z, mipLevelCount: 1, dimension: '2d', usage:2, sampleCount:1 }]]) }, {}, 1, source.subarray(prefix),
      { mipLevel: 0, originX: origin.x, originY: origin.y, originZ: origin.z, width, height, depthOrArrayLayers: depth, bytesPerRow, rowsPerImage });
  }
  const expected = new Uint8Array(output.length);
  for (let z = 0; z < depth; z++) for (let y = 0; y < rows; y++)
    expected.set(source.subarray(prefix + (z * rowsPerImage + y) * bytesPerRow, prefix + (z * rowsPerImage + y) * bytesPerRow + rowBytes), (z * rows + y) * rowBytes);
  assert.ok(writes.length > 1);
  assert.ok(writes.every((n) => n <= (cap || 1024 * 1024)), `oversized writes: ${writes}`);
  assert.deepEqual(output, expected);
}

test('low profile bounds layered RGBA uploads without losing rows or final padding', () => {
  for (const shared of [false, true]) checkTexture({width:1024,height:1024,depth:2,block:1,blockBytes:4,bytesPerRow:4096,rowsPerImage:1030,shared});
});
test('chunked compressed layers preserve block rows and padded slice strides', () => {
  checkTexture({width:32,height:20,depth:3,block:4,blockBytes:16,bytesPerRow:160,rowsPerImage:7,cap:256,shared:true});
});
test('oversized rows split across block-aligned columns', () => {
  checkTexture({width:128,height:3,depth:2,block:1,blockBytes:4,bytesPerRow:640,rowsPerImage:4,cap:256,shared:true});
});

test('live texture extension bounds wide and compressed rows', () => {
  checkTexture({width:128,height:3,depth:2,block:1,blockBytes:4,bytesPerRow:640,rowsPerImage:4,cap:256,shared:true,extension:true});
  checkTexture({width:128,height:20,depth:3,block:4,blockBytes:16,bytesPerRow:640,rowsPerImage:7,cap:256,shared:true,extension:true});
});

test('nonzero aligned origins and source offsets preserve block output', () => {
  for (const extension of [false, true]) checkTexture({width:128,height:20,depth:3,block:4,blockBytes:16,bytesPerRow:640,rowsPerImage:7,cap:256,shared:true,extension,origin:{x:8,y:4,z:2},prefix:32});
});

test('invalid footprints are not partially uploaded by the chunker', () => {
  const writes = [];
  const device = { queue: { writeTexture(dst, data) { writes.push(data.byteLength); } } };
  const pool = new WgpuStagingPool({ device, memoryProfile: 'low', maxDirectWriteTextureChunkBytes: 256 });
  const meta = { format: 'rgba8unorm', width: 16, height: 16, depthOrArrayLayers: 2, mipLevelCount: 1, usage: 2, sampleCount: 1 };
  const host = { device, _textureMeta: new Map([[1, meta]]) };
  const params = { mipLevel: 0, originX: 0, originY: 0, originZ: 0, width: 16, height: 16, depthOrArrayLayers: 1, bytesPerRow: 64, rowsPerImage: 16 };
  pool.writeTexture(host, {}, 1, new Uint8Array(1020), params); // four bytes short
  pool.writeTexture(host, {}, 1, new Uint8Array(1024), { ...params, originX: 1 }); // out of bounds
  pool.writeTexture(host, {}, 1, new Uint8Array(2048), { ...params, depthOrArrayLayers: 2, rowsPerImage: 0 }); // missing rowsPerImage
  assert.deepEqual(writes, [1020, 1024, 2048]);
});

test('valid odd bytesPerRow is split within the limit', () => {
  for (const extension of [false, true]) checkTexture({width:1024,height:512,depth:2,block:1,blockBytes:4,bytesPerRow:4097,rowsPerImage:512,shared:true,extension});
});
