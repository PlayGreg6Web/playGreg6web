import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const dedupe = require('../web/workers/pipeline_layout_dedupe.js');
const layoutCodec = require('../web/workers/bind_group_layout_codec.js');

function createDevice() {
  let next = 1;
  const device = {
    limits: { maxBindGroups: 4 },
    pipelineLayoutCreates: 0,
    createBindGroupLayout(desc) {
      return { kind: 'bgl', id: next++, entries: desc.entries };
    },
    createPipelineLayout(desc) {
      device.pipelineLayoutCreates += 1;
      return { kind: 'pl', id: next++, bindGroupLayouts: desc.bindGroupLayouts };
    },
  };
  return device;
}

function createHandler(device = createDevice(), layoutDedupe = true) {
  const handler = {
    device,
    processor: { _layoutDedupe: layoutDedupe },
    bindGroupLayouts: new Map(),
    pipelineLayouts: new Map(),
    pipelineLayoutMeta: new Map(),
    _packetError: null,
    _emptyBindGroupLayout() {
      if (!handler.emptyLayout) handler.emptyLayout = device.createBindGroupLayout({ entries: [] });
      return handler.emptyLayout;
    },
    _recordTelemetryWarningOnce() {},
  };
  handler.processor.handler = handler;
  return handler;
}

const storage = (binding) => ({ binding, visibility: 4, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 0 } });
const uniform = (binding) => ({ binding, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0 } });

function addBgl(handler, id, entries) {
  handler.bindGroupLayouts.set(id, { layout: handler.device.createBindGroupLayout({ entries }), entries });
}

function pipelineLayoutPacket(id, bglIds) {
  const bytes = new Uint8Array(24 + bglIds.length * 4);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, bglIds.length, true);
  bglIds.forEach((bgl, i) => view.setUint32(24 + i * 4, bgl, true));
  return { view, payloadBytes: bytes.byteLength };
}

function createLayout(handler, id, bglIds) {
  const { view, payloadBytes } = pipelineLayoutPacket(id, bglIds);
  assert.equal(layoutCodec.createPipelineLayout(handler, view, 0, payloadBytes), true, handler._packetError);
  return handler.pipelineLayouts.get(id);
}

test('struct keys ignore entry order and object identity but see every field', () => {
  const a = { entries: [storage(1), uniform(0)] };
  const b = { entries: [{ ...uniform(0) }, { ...storage(1) }] };
  const c = { entries: [uniform(0), { ...storage(1), visibility: 6 }] };
  assert.equal(dedupe.bindGroupLayoutStructKey(a), dedupe.bindGroupLayoutStructKey(b));
  assert.notEqual(dedupe.bindGroupLayoutStructKey(a), dedupe.bindGroupLayoutStructKey(c));
  assert.equal(dedupe.bindGroupLayoutStructKey(null), dedupe.bindGroupLayoutStructKey({ entries: [] }));
  const manifest1 = { entries: null, layout: {} };
  const manifest2 = { entries: null, layout: {} };
  assert.notEqual(dedupe.bindGroupLayoutStructKey(manifest1), dedupe.bindGroupLayoutStructKey(manifest2));
  assert.notEqual(dedupe.pipelineLayoutStructKey([a]), dedupe.pipelineLayoutStructKey([a, null]));
});

test('guest layouts with equal bind group layout structure share one GPUPipelineLayout', () => {
  const handler = createHandler();
  addBgl(handler, 10, [uniform(0), storage(1)]);
  addBgl(handler, 11, [uniform(0), storage(1)]); // separate guest BGL, same structure
  addBgl(handler, 12, [storage(0)]);
  const l1 = createLayout(handler, 100, [10]);
  const l2 = createLayout(handler, 101, [11]);
  const l3 = createLayout(handler, 102, [10, 0, 12]);
  const l4 = createLayout(handler, 103, [11, 0, 12]);
  const l5 = createLayout(handler, 104, [12]);
  assert.equal(l1, l2);
  assert.equal(l3, l4);
  assert.notEqual(l1, l3);
  assert.notEqual(l1, l5);
  assert.equal(handler.device.pipelineLayoutCreates, 3);
  // Per-id metadata stays per guest layout id.
  assert.deepEqual(handler.pipelineLayoutMeta.get(103).groupBglIds, [11, 0, 12]);
  const snap = dedupe.snapshot(handler.processor, 0);
  assert.equal(snap.layoutCreates, 5);
  assert.equal(snap.layoutReuses, 2);
});

test('without ?layoutDedupe=1 every guest layout keeps its own GPUPipelineLayout', () => {
  const handler = createHandler(createDevice(), null);
  addBgl(handler, 10, [uniform(0)]);
  const l1 = createLayout(handler, 100, [10]);
  const l2 = createLayout(handler, 101, [10]);
  assert.notEqual(l1, l2);
  assert.equal(handler.device.pipelineLayoutCreates, 2);
});

test('a new device never gets a layout from the old one', () => {
  const handler = createHandler();
  addBgl(handler, 10, [uniform(0)]);
  const l1 = createLayout(handler, 100, [10]);
  handler.device = createDevice();
  addBgl(handler, 10, [uniform(0)]);
  const l2 = createLayout(handler, 100, [10]);
  assert.notEqual(l1, l2);
});

test('census counts distinct shaders vs layout objects vs layout structures and the queue', () => {
  const handler = createHandler();
  handler.processor._layoutDedupe = false;
  addBgl(handler, 10, [uniform(0)]);
  const la = createLayout(handler, 100, [10]);
  const lb = createLayout(handler, 101, [10]); // distinct object, same structure
  dedupe.noteComputeRequest(handler, 1, 'P:a', la);
  dedupe.noteComputeRequest(handler, 2, 'P:a', lb);
  dedupe.noteComputeRequest(handler, 3, 'P:b', la);
  dedupe.noteComputeRequest(handler, 3, 'P:b', la); // re-created id
  dedupe.noteComputeBound(handler.processor, 3);
  dedupe.noteComputeBound(handler.processor, 3);
  handler.processor.asyncPipelineCache = {
    _queue: [
      { kind: 'compute', ids: new Set([1]), drawn: false, enqueuedAtMs: 0 },
      { kind: 'compute', ids: new Set([2]), drawn: false, enqueuedAtMs: 50000 },
      { kind: 'compute', ids: new Set([3]), drawn: true, enqueuedAtMs: 0 },
      { kind: 'render', ids: new Set([9]), drawn: false, enqueuedAtMs: 0 },
    ],
  };
  const s = dedupe.snapshot(handler.processor, 70000);
  assert.equal(s.requests, 4);
  assert.equal(s.ids, 3);
  assert.equal(s.shaders, 2);
  assert.equal(s.shaderLayoutObj, 3);
  assert.equal(s.shaderLayoutStruct, 2);
  assert.equal(s.boundIds, 1);
  assert.equal(s.queued, 3);
  assert.equal(s.queuedStuck, 2);
  assert.equal(s.queuedDemand, 1);
  assert.equal(s.queuedBound, 1);
  assert.equal(s.queuedStructKeys, 2);
  assert.equal(s.queuedStructDup, 1);
  const line = dedupe.formatLine(s);
  assert.match(line, /^\[compute_census\] req=4 ids=3 shaders=2 /);
  assert.doesNotMatch(line, /P:a|P:b/);
  const logged = [];
  assert.equal(dedupe.maybeLog(handler.processor, (l) => logged.push(l), 1000), true);
  assert.equal(dedupe.maybeLog(handler.processor, (l) => logged.push(l), 2000), false);
  assert.equal(logged.length, 1);
});
