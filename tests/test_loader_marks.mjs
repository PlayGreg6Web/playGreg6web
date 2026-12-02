import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

import { createWorkerTelemetryRouter } from '../web/bootstrap/worker_telemetry_router.js';

const require = createRequire(import.meta.url);
const loaderMarks = require('../web/workers/loader_marks.js');

test('mark records epoch-based entries with sanitized flat detail', () => {
  loaderMarks.reset();
  loaderMarks.mark('wasm.compile_start', { m: 'guest_part_0.wasm', bytes: 12, streaming: true, bad: { x: 1 }, nan: NaN });
  const [entry] = loaderMarks.getMarks();
  assert.equal(entry.n, 'wasm.compile_start');
  assert.equal(entry.m, 'guest_part_0.wasm');
  assert.equal(entry.bytes, 12);
  assert.equal(entry.streaming, true);
  assert.equal('bad' in entry, false);
  assert.equal('nan' in entry, false);
  assert.ok(Math.abs(entry.t - Date.now()) < 60_000, 'timestamp is epoch ms');
  loaderMarks.reset();
});

test('markOnce keeps the first occurrence and the buffer is bounded', () => {
  loaderMarks.reset();
  loaderMarks.markOnce('pthread.spawn_start');
  loaderMarks.markOnce('pthread.spawn_start');
  assert.equal(loaderMarks.getMarks().length, 1);
  for (let i = 0; i < 400; i += 1) loaderMarks.mark('pthread.spawn', { c: i });
  assert.equal(loaderMarks.getMarks().length, 256);
  loaderMarks.reset();
});

test('flush posts one loader-marks message with all marks', () => {
  loaderMarks.reset();
  const sent = [];
  loaderMarks.configure({ send: (payload) => sent.push(payload) });
  loaderMarks.mark('runtime_js.load_start');
  loaderMarks.mark('runtime_js.load_end');
  assert.equal(loaderMarks.flush(), true);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, 'loader-marks');
  assert.deepEqual(sent[0].marks.map((m) => m.n), ['runtime_js.load_start', 'runtime_js.load_end']);
  loaderMarks.configure(null);
  loaderMarks.reset();
});

test('router re-bases loader marks onto the page timeline and exposes them on the window', () => {
  const windowObj = { performance: { timeOrigin: 1_000_000 } };
  const router = createWorkerTelemetryRouter({ windowObj, state: { destroyed: false }, actions: {} });
  const handled = router.handleWorkerMessage({
    type: 'loader-marks',
    marks: [
      { n: 'wasm.fetch_start', t: 1_000_250.04, m: 'guest_part_0.wasm' },
      { n: 'pthread.worker_ready', t: 1_000_900, c: 3 },
      { n: 7, t: 1 },
      { n: 'no.time' },
    ],
  });
  assert.equal(handled, true);
  assert.deepEqual(windowObj.__playgta6LoaderMarks, {
    schema: 1,
    events: [
      { n: 'wasm.fetch_start', t_ms: 250, m: 'guest_part_0.wasm' },
      { n: 'pthread.worker_ready', t_ms: 900, c: 3 },
    ],
  });
});
