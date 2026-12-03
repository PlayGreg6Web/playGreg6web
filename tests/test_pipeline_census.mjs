import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { PipelineCensus, KEY_OFFSET, KEY_SIZE } = require('../web/workers/pipeline_census.js');

// One CreateRenderPipeline2 payload: header (id, vs, fs, layout) + 376-byte key.
function renderPacket({ id, vs = 10, fs = 11, layout = 5, vsHash = 0xaaaa, psHash = 0xbbbb, color0 = 18, depth = 0, topology = 4, stride0 = 32, blend = 0 }) {
  const buf = new ArrayBuffer(KEY_OFFSET + KEY_SIZE);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vs, true);
  dv.setUint32(8, fs, true);
  dv.setUint32(12, layout, true);
  const k = KEY_OFFSET;
  dv.setUint32(k + 0, vsHash, true);
  dv.setUint32(k + 8, psHash, true);
  dv.setUint32(k + 16, 7, true); // root signature
  dv.setUint32(k + 20, 1, true);
  dv.setUint8(k + 24, color0);
  dv.setUint8(k + 25, blend);
  dv.setUint8(k + 26, 0xf);
  dv.setUint8(k + 120, depth);
  dv.setUint8(k + 152, topology);
  dv.setUint32(k + 160, 1, true);
  dv.setUint32(k + 164, 1, true);
  dv.setUint32(k + 172, 1, true);
  dv.setUint32(k + 180, stride0, true);
  return dv;
}

test('pipeline census classifies new PSOs, per-draw variants, duplicates and re-creates', () => {
  const c = new PipelineCensus();
  assert.equal(c.recordRender(renderPacket({ id: 1 }), 0).kind, 'newPso');
  // Same PSO, other bound RTV format -> variant(colorFormats).
  const v = c.recordRender(renderPacket({ id: 2, color0: 23 }), 0);
  assert.equal(v.kind, 'variant');
  assert.equal(v.reason, 'colorFormats');
  // Same PSO, other topology and stride at once.
  assert.equal(c.recordRender(renderPacket({ id: 3, topology: 5, stride0: 48 }), 0).reason, 'topology+vertexStrides');
  // Same PSO and per-draw state, other layout id -> moduleOrLayoutId.
  assert.equal(c.recordRender(renderPacket({ id: 4, layout: 6 }), 0).reason, 'moduleOrLayoutId');
  // Byte-identical request under a new id -> duplicate; same id again -> recreate.
  assert.equal(c.recordRender(renderPacket({ id: 5 }), 0).kind, 'duplicate');
  assert.equal(c.recordRender(renderPacket({ id: 1 }), 0).kind, 'recreate');
  // Blend state is part of the PSO identity.
  assert.equal(c.recordRender(renderPacket({ id: 6, blend: 1 }), 0).kind, 'newPso');

  const s = c.snapshot().render;
  assert.equal(s.requests, 7);
  assert.equal(s.psoIdentities, 2);
  assert.equal(s.distinctIds, 6);
  assert.equal(s.distinctDescriptors, 5);
  assert.deepEqual(
    { newPso: s.newPso, variant: s.variant, duplicate: s.duplicate, recreate: s.recreate },
    { newPso: 2, variant: 3, duplicate: 1, recreate: 1 }
  );
  assert.deepEqual(s.variantReasons, { colorFormats: 1, 'topology+vertexStrides': 1, moduleOrLayoutId: 1 });
  assert.deepEqual(s.requestsPerPsoTop, [5]);
});

test('pipeline census groups compute pipelines by shader hash and counts pass variants', () => {
  const c = new PipelineCensus();
  const pkt = (id, cs, layout, hash) => {
    const dv = new DataView(new ArrayBuffer(32));
    dv.setUint32(0, id, true);
    dv.setUint32(4, cs, true);
    dv.setUint32(8, layout, true);
    dv.setUint32(16, hash, true);
    dv.setUint32(24, 3, true);
    return dv;
  };
  assert.equal(c.recordComputeV2(pkt(1, 20, 4, 0x1234), 0).kind, 'newPso');
  assert.equal(c.recordComputeV2(pkt(2, 21, 4, 0x1234), 0).kind, 'variant');
  assert.equal(c.recordComputeV2(pkt(3, 20, 4, 0x1234), 0).kind, 'duplicate');
  assert.equal(c.recordCompute(9, 30).kind, 'newPso');
  c.recordPassVariant(['srgb']);
  c.recordPassVariant(['srgb']);
  c.recordPassVariant(['depthFormat', 'depthReadOnly']);
  const s = c.snapshot();
  assert.equal(s.compute.psoIdentities, 2);
  assert.deepEqual(s.passVariants, { created: 3, reasons: { srgb: 2, 'depthFormat+depthReadOnly': 1 } });
});

test('pipeline census stops tracking new entries at its bound', () => {
  const c = new PipelineCensus({ maxEntries: 4 });
  for (let id = 1; id <= 6; id += 1) c.recordRender(renderPacket({ id, color0: id }), 0);
  const s = c.snapshot();
  assert.equal(s.render.requests, 6);
  assert.ok(s.overflow > 0);
});
