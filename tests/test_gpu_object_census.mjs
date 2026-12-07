// Opt-in WebGPU object census (#2419): web/workers/gpu_object_census.js. Fake WebGPU classes only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { GpuObjectCensus, installIfEnabled, textureBytes } = require('../web/workers/gpu_object_census.js');

function fakeGlobals() {
  class GPUBuffer { destroy() {} mapAsync() { return Promise.resolve(); } }
  class GPUTexture { destroy() {} }
  class GPUQueue { writeBuffer() {} writeTexture() {} }
  class GPUDevice {
    createBuffer() { return new GPUBuffer(); }
    createTexture() { return new GPUTexture(); }
    createShaderModule() { return {}; }
    createRenderPipelineAsync() { return Promise.resolve({}); }
  }
  return { GPUDevice, GPUBuffer, GPUTexture, GPUQueue };
}

test('off unless enabled', () => {
  assert.equal(installIfEnabled(null, false), null);
});

test('counts created, destroyed and live bytes per kind', async () => {
  const g = fakeGlobals();
  const lines = [];
  const census = installIfEnabled(null, true, { globals: g, log: (l) => lines.push(l), everyMs: 1e9 });
  clearInterval(census.timer);
  const dev = new g.GPUDevice();
  const a = dev.createBuffer({ size: 4096 });
  dev.createBuffer({ size: 1024 });
  dev.createTexture({ size: [16, 16, 1], format: 'rgba8unorm' });
  dev.createShaderModule({ code: '' });
  await dev.createRenderPipelineAsync({});
  a.destroy();
  a.destroy();
  new g.GPUQueue().writeBuffer(a, 0, new Uint32Array(4));
  const s = census.snapshot();
  assert.deepEqual([s.buffer.c, s.buffer.d, s.buffer.live], [2, 1, 1]);
  assert.equal(s.texture.live, 1);
  assert.equal(s.shaderModule.c, 1);
  assert.equal(s.renderPipeline.c, 1);
  assert.equal(s.asyncPending.renderPipeline, 0);
  assert.ok(s.writeBufferMB >= 0);
  assert.ok(census.maybeLog(true));
  assert.match(lines.at(-1), /^\[gpu_obj\] \{/);
});

test('collected objects leave the live count once', () => {
  const census = new GpuObjectCensus({ log: () => {} });
  const obj = {};
  census.track('buffer', obj, 100);
  census.markDestroyed(obj);
  census._onCollected(census.records.get(obj));
  assert.deepEqual([census.kinds.buffer.live, census.kinds.buffer.liveBytes], [0, 0]);
});

test('texture byte estimate', () => {
  assert.equal(textureBytes({ size: [4, 4, 1], format: 'rgba8unorm' }), 64);
  assert.equal(textureBytes({ size: { width: 4, height: 4 }, format: 'bc1-rgba-unorm' }), 8);
});
