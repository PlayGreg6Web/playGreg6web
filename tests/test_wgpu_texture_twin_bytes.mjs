// #2419: texture twins are not in _liveTextureBytes; getStats() reports their bytes instead.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { TextureTwinManager, estimateTwinBytes } = require('../web/workers/wgpu_texture_twins.js');

function mockDevice(features) {
  const set = new Set(features);
  return {
    features: { has: (name) => set.has(name) },
    createTexture(desc) {
      return {
        format: desc.format,
        dimension: desc.dimension || '2d',
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        usage: desc.usage,
        destroyed: false,
        destroy() { this.destroyed = true; },
        createView(viewDesc) { return { ...viewDesc, texture: this }; },
      };
    },
  };
}

test('estimateTwinBytes sums the mip chain; 3D halves depth, arrays keep layers', () => {
  assert.equal(estimateTwinBytes('rg32float', '2d', 32, 32, 3, 2), (32 * 32 + 16 * 16) * 3 * 8);
  assert.equal(estimateTwinBytes('rgba32float', '3d', 4, 4, 4, 2), (4 * 4 * 4 + 2 * 2 * 2) * 16);
  assert.equal(estimateTwinBytes('r16float', '2d', 1, 1, 1, 1), 2);
  assert.equal(estimateTwinBytes('unknown-format', '2d', 2, 2, 1, 1), 16);
});

test('activeTwinBytes grows on twin creation, drops on destroy, keeps the peak', () => {
  const device = mockDevice(['float32-filterable']);
  const mgr = new TextureTwinManager(device);
  const meta = {
    format: 'rg16unorm', dimension: '2d', width: 32, height: 32,
    depthOrArrayLayers: 3, mipLevelCount: 2, sampleCount: 1, usage: 0x04 | 0x02,
  };
  const src = device.createTexture({
    format: 'rg16unorm', dimension: '2d', size: { width: 32, height: 32, depthOrArrayLayers: 3 },
    mipLevelCount: 2, usage: 0x04 | 0x02,
  });
  assert.equal(mgr.getStats().activeTwinBytes, 0);
  assert.ok(mgr.getOrCreateTwinView(10, src, meta, { dimension: '2d-array' }, 'float'));
  const expected = estimateTwinBytes('rg32float', '2d', 32, 32, 3, 2);
  assert.equal(mgr.getStats().activeTwinBytes, expected);
  // A cached hit does not count twice.
  mgr.getOrCreateTwinView(10, src, meta, { dimension: '2d-array' }, 'float');
  assert.equal(mgr.getStats().activeTwinBytes, expected);

  mgr.destroyTexture(10);
  assert.equal(mgr.getStats().activeTwinBytes, 0);
  assert.equal(mgr.getStats().peakTwinBytes, expected);
});
