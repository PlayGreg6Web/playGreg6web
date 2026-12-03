// Opt-in bind-group id lifecycle trace (#2419): web/workers/bind_group_lifecycle_trace.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  BindGroupLifecycleTrace,
  installIfEnabled,
  isEnabled,
} = require('../web/workers/bind_group_lifecycle_trace.js');

function makeTrace(lines) {
  return new BindGroupLifecycleTrace({ log: (l) => lines.push(l), summaryEveryFrames: 0 });
}

test('installIfEnabled only installs for an explicit on value', () => {
  const p = {};
  assert.equal(installIfEnabled(p, undefined), null);
  assert.equal(installIfEnabled(p, false), null);
  assert.equal(p._bgTrace, undefined);
  assert.ok(installIfEnabled(p, true) instanceof BindGroupLifecycleTrace);
  assert.ok(p._bgTrace instanceof BindGroupLifecycleTrace);
  assert.equal(isEnabled('1'), true);
  assert.equal(isEnabled('0'), false);
});

test('unknown ids are classified by their history', () => {
  const lines = [];
  const t = makeTrace(lines);
  const p = { frameCount: 10 };
  t.noteCreate(5, true, true, p);
  t.noteCreate(6, true, true, p);
  t.noteCreate(7, false, false, p, 'bind group 7: unknown bind group layout 44');
  t.noteCreate(8, true, false, p);
  t.noteCreate(9, true, true, p);
  t.noteCreate(20, true, true, p);
  p.frameCount = 12;
  t.noteDestroy(5, p);
  t.noteWorkerEvict(6, false, p);
  t.noteRebuild(6, false, p);
  t.noteWorkerEvict(9, true, p);
  t.noteDestroy(999, p); // never created: ignored
  p.frameCount = 15;
  assert.equal(t.noteUnknown(5, p), 'destroyed');
  assert.equal(t.noteUnknown(6, p), 'worker_evicted');
  assert.equal(t.noteUnknown(7, p), 'create_failed');
  assert.equal(t.noteUnknown(8, p), 'descriptor_only');
  assert.equal(t.noteUnknown(9, p), 'worker_pruned');
  assert.equal(t.noteUnknown(11, p), 'never_created');
  assert.equal(t.noteUnknown(30, p), 'not_created_yet');
  // A repeat keeps the first cause and counts the set, not a new id.
  assert.equal(t.noteUnknown(5, p), 'destroyed');
  const s = t.summary();
  assert.equal(s.unknownSets, 8);
  assert.equal(s.unknownByCause.destroyed, 2);
  assert.equal(s.unknownIdsByCause.destroyed, 1);
  assert.equal(s.destroyedSetDelayFrames['2_10'], 1);
  assert.equal(s.events.destroy, 1);
  assert.equal(s.trackedIds, 8);
  assert.deepEqual(s.createFailReasons, { 'bind group N: unknown bind group layout N': 1 });
  const first = JSON.parse(lines[0].replace('[bg_trace] ', ''));
  assert.equal(first.unknown, 5);
  assert.deepEqual(first.history, ['create@10', 'destroy@12']);
});

test('a create after an unknown set is counted and clears the cause', () => {
  const t = makeTrace([]);
  const p = { frameCount: 1 };
  t.noteCreate(3, true, true, p);
  assert.equal(t.noteUnknown(4, p), 'not_created_yet');
  t.noteCreate(4, true, true, p);
  assert.equal(t.summary().createdAfterUnknown, 1);
  t.noteDestroy(4, p);
  assert.equal(t.noteUnknown(4, p), 'destroyed');
});

test('the id map stays bounded', () => {
  const t = new BindGroupLifecycleTrace({ maxIds: 64, log: () => {}, summaryEveryFrames: 0 });
  const p = { frameCount: 0 };
  for (let id = 1; id <= 1000; id += 1) t.noteCreate(id, true, true, p);
  assert.ok(t.summary().trackedIds <= 64);
  assert.ok(t.summary().trimmedIds > 0);
});

test('noteFrame logs a summary every N frames or every M ms', () => {
  const lines = [];
  let now = 0;
  const t = new BindGroupLifecycleTrace({
    log: (l) => lines.push(l),
    summaryEveryFrames: 10,
    summaryEveryMs: 1000,
    now: () => now,
    logUnknown: 0,
  });
  const p = { frameCount: 0 };
  t.noteCreate(1, true, true, p);
  for (p.frameCount = 1; p.frameCount <= 25; p.frameCount += 1) t.noteFrame(p);
  assert.equal(lines.length, 2);
  assert.match(lines[0], /^\[bg_trace\] \{"summary":/);
  // A slow frame rate still gets a summary once the wall-time interval passed.
  now = 1500;
  p.frameCount = 26;
  t.noteFrame(p);
  assert.equal(lines.length, 3);
});

test('the summary names the ids hit most', () => {
  const t = makeTrace([]);
  const p = { frameCount: 1 };
  t.noteCreate(5, true, true, p);
  t.noteDestroy(5, p);
  for (let i = 0; i < 3; i += 1) t.noteUnknown(5, p);
  t.noteUnknown(9, p);
  assert.deepEqual(t.summary().topUnknownIds, [
    { id: 5, sets: 3, cause: 'destroyed' },
    { id: 9, sets: 1, cause: 'not_created_yet' },
  ]);
});

test('unknown layout references are classified by the layout history', () => {
  const lines = [];
  const t = makeTrace(lines);
  const p = { frameCount: 3 };
  t.noteLayoutCreate('bgl', 10, true, p);
  t.noteLayoutCreate('bgl', 11, false, p, 'bind group layout 11: bad entry 2');
  t.noteLayoutCreate('bgl', 12, true, p);
  t.noteLayoutCreate('pl', 20, true, p);
  t.noteLayoutDestroy(12, p);
  t.noteLayoutDestroy(999, p); // not a layout: ignored
  p.frameCount = 7;
  assert.equal(t.noteUnknownLayout('bgl', 11, 'bind_group', 100, p), 'create_failed');
  assert.equal(t.noteUnknownLayout('bgl', 12, 'pipeline_layout', 21, p), 'destroyed');
  assert.equal(t.noteUnknownLayout('bgl', 5, 'bind_group', 101, p), 'never_created');
  assert.equal(t.noteUnknownLayout('pl', 30, 'pipeline', 0, p), 'not_created_yet');
  assert.equal(t.noteUnknownLayout('bgl', 5, 'bind_group', 102, p), 'never_created');
  t.notePipelineCreateFail('unknown pipeline layout 30');
  const s = t.summary().layouts;
  assert.deepEqual(s.events, { bgl_ok: 2, bgl_fail: 1, pl_ok: 1, pl_fail: 0, destroyed: 1 });
  assert.deepEqual(s.failReasons, { 'bgl: bind group layout N: bad entry N': 1 });
  assert.equal(s.unknownRefs, 5);
  assert.equal(s.unknownByCause['bgl:never_created'], 2);
  assert.equal(s.unknownIdsByCause['bgl:never_created'], 1);
  assert.deepEqual(s.topUnknownIds[0], { id: 5, refs: 2, kind: 'bgl', cause: 'never_created' });
  assert.deepEqual(s.pipelineFailReasons, { 'unknown pipeline layout N': 1 });
  assert.equal(lines.length, 4); // one line per id
  const first = JSON.parse(lines[0].replace('[bg_trace] ', ''));
  assert.equal(first.unknownLayout, 11);
  assert.equal(first.ref, 'bind_group:100');
  assert.equal(first.reason, 'bind group layout N: bad entry N');
});
