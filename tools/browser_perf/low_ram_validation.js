'use strict';
(async () => {
  const result = { ok: false, cases: [], errors: [] };
  const publish = () => { window.lowRamValidation = result; document.querySelector('#result').textContent = JSON.stringify(result, null, 2); };
  try {
    if (!crossOriginIsolated || !navigator.gpu) throw Error('COOP/COEP and WebGPU are required');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw Error('WebGPU adapter unavailable');
    result.adapter = { vendor: adapter.info.vendor, architecture: adapter.info.architecture };
    if (!adapter.features.has('texture-compression-bc')) throw Error('texture-compression-bc unavailable');
    const device = await adapter.requestDevice({ requiredFeatures: ['texture-compression-bc'] });
    const { WgpuStagingPool } = globalThis.PlayGta6WgpuStagingPool;
    const { TexturePackets, getTextureFormatBlockInfo } = globalThis.PlayGta6TexturePackets;
    const queue = device.queue;
    const originalWriteTexture = GPUQueue.prototype.writeTexture;
    let writeSizes = [];
    GPUQueue.prototype.writeTexture = function(dst, data, layout, size) {
      writeSizes.push(data.byteLength);
      return originalWriteTexture.call(this, dst, data, layout, size);
    };
    async function run(owner, kind) {
      const badBc = kind === 'invalid_bc_extent';
      const missingRows = kind === 'missing_rows_per_image';
      const width = badBc ? 64 : 1024, height = badBc ? 64 : 512, depth = badBc ? 1 : 2;
      const bpr = badBc ? 128 : (kind === 'odd_stride' ? 4097 : 4096);
      const rpi = badBc ? 16 : 512;
      const blockRows = badBc ? 16 : height;
      const rowBytes = badBc ? 128 : width * 4;
      const sourceLength = (depth - 1) * rpi * bpr + (blockRows - 1) * bpr + rowBytes;
      const source = new Uint8Array(new SharedArrayBuffer(sourceLength));
      for (let i = 0; i < source.length; i++) source[i] = (i * 17 + (i >>> 8) + 1) % 251;
      const format = badBc ? 'bc1-rgba-unorm' : 'rgba8unorm';
      const texture = device.createTexture({ size: {width,height,depthOrArrayLayers:depth}, format, usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
      const cap = badBc ? 256 : 1024 * 1024;
      const copyHeight = badBc ? 63 : height;
      writeSizes = [];
      device.pushErrorScope('validation');
      if (owner === 'helper') {
        const pool = new WgpuStagingPool({ device, memoryProfile:'low', maxWriteBufferChunkBytes:cap, maxDirectWriteTextureChunkBytes:cap });
        pool.writeTexture({device, _textureMeta:new Map()}, texture, 1, source,
          {mipLevel:0,originX:0,originY:0,originZ:0,width,height:copyHeight,depthOrArrayLayers:depth,bytesPerRow:bpr,rowsPerImage:missingRows ? 0 : rpi});
      } else {
        const handler = new TexturePackets({device}, null, {maxWriteChunkBytes:cap});
        handler._dispatchDirectWriteTexture(queue, texture, format, getTextureFormatBlockInfo(format),
          0,0,0,0,source,0,bpr,missingRows ? undefined : rpi,width,copyHeight,depth,'all',true,null);
      }
      const error = await device.popErrorScope();
      const dstPitch = Math.ceil(rowBytes / 256) * 256;
      const output = device.createBuffer({size:dstPitch * blockRows * depth, usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({texture},{buffer:output,bytesPerRow:dstPitch,rowsPerImage:blockRows},{width,height,depthOrArrayLayers:depth});
      queue.submit([encoder.finish()]);
      await output.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(output.getMappedRange());
      let mismatch = -1;
      const invalid = badBc || missingRows;
      outer: for (let z = 0; z < depth; z++) for (let y = 0; y < blockRows; y++) for (let x = 0; x < rowBytes; x++) {
        const expected = invalid ? 0 : source[(z * rpi + y) * bpr + x];
        if (bytes[(z * blockRows + y) * dstPitch + x] !== expected) { mismatch = (z * blockRows + y) * rowBytes + x; break outer; }
      }
      const actualWrites = writeSizes.slice();
      output.unmap(); output.destroy(); texture.destroy();
      const pass = mismatch === -1 && (invalid ? !!error && actualWrites.length === 1 : !error && actualWrites.length > 1 && actualWrites.every(n => n <= cap));
      result.cases.push({owner,kind,pass,mismatch,validationError:!!error,writeSizes:actualWrites});
    }
    for (const owner of ['helper','extension']) for (const kind of ['odd_stride','missing_rows_per_image','invalid_bc_extent']) await run(owner,kind);
    result.ok = result.cases.length === 6 && result.cases.every((item) => item.pass);
    device.destroy();
  } catch (error) { result.errors.push(String(error)); }
  publish();
})();
