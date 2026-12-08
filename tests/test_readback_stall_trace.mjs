// Opt-in read-back / ring-drain stall trace (#2419): web/workers/readback_stall_trace.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  ReadbackStallTrace,
  LatencyHistogram,
  installIfEnabled,
  isEnabled,
} = require('../web/workers/readback_stall_trace.js');

function fakeClock() {
  const clock = { t: 0 };
  clock.now = () => clock.t;
  return clock;
}

function fakeProcessor(clock) {
  const p = {
    frameCount: 0,
    ring: { used: 0, availableBytes() { return this.used; } },
    _inFlightReadbackMaps: 0,
    _recordedReadbacks: [],
    asyncPipelineCache: { _queue: [], _inFlight: 0 },
    readbackStats: { failed: 0 },
    drained: [],
    started: [],
  };
  p.drainRing = function drainRing(opts) {
    this.drained.push(opts);
    clock.t += 5;
    this.ring.used = this.leaveBytes || 0;
    return { frameCount: this.frameCount, presents: 0, bytesDrained: 4096 };
  };
  p._handleReadback = function _handleReadback() {
    this._recordedReadbacks.push({});
  };
  p._startRecordedReadbacks = function _startRecordedReadbacks(submitted) {
    this.started.push([this._recordedReadbacks.length, submitted]);
    this._recordedReadbacks = [];
  };
  return p;
}

test('installIfEnabled only installs for an explicit on value', () => {
  const p = fakeProcessor(fakeClock());
  const ownDrain = p.drainRing;
  assert.equal(installIfEnabled(p, undefined), null);
  assert.equal(installIfEnabled(p, false), null);
  assert.equal(p._rbTrace, undefined);
  assert.equal(p.drainRing, ownDrain);
  assert.ok(installIfEnabled(p, true, { summaryEveryMs: 0 }) instanceof ReadbackStallTrace);
  assert.ok(p._rbTrace instanceof ReadbackStallTrace);
  assert.notEqual(p.drainRing, ownDrain);
  assert.equal(isEnabled('1'), true);
  assert.equal(isEnabled('0'), false);
});

test('wrapped methods keep their behaviour and time each read-back leg', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  const trace = installIfEnabled(p, true, { now: clock.now, summaryEveryMs: 0 });
  const res = p.drainRing('opts');
  assert.deepEqual(p.drained, ['opts']);
  assert.equal(res.bytesDrained, 4096);

  clock.t = 100;
  p._handleReadback();
  clock.t = 103;
  p._handleReadback();
  clock.t = 110;
  p._startRecordedReadbacks(true);
  assert.deepEqual(p.started, [[2, true]]);
  clock.t = 150;
  trace.noteDelivered();
  clock.t = 190;
  trace.noteDelivered();
  trace.noteDelivered(); // more deliveries than submits are ignored

  const s = trace.takeSummary(p, clock.t);
  assert.equal(s.readbacks.decoded, 2);
  assert.equal(s.readbacks.submitted, 2);
  assert.equal(s.readbacks.delivered, 2);
  assert.equal(s.readbacks.decodeToSubmitMs.n, 2);
  assert.equal(s.readbacks.decodeToSubmitMs.max, 10);
  assert.equal(s.readbacks.submitToDeliverMs.n, 2);
  assert.equal(s.readbacks.submitToDeliverMs.max, 80);
  assert.equal(s.readbacks.submitToDeliverMs.avg, 60);
});

test('idle gaps are classified by what was outstanding when the worker went idle', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  const trace = installIfEnabled(p, true, { now: clock.now, summaryEveryMs: 0 });
  p.drainRing(); // t 0 -> 5, nothing outstanding
  clock.t = 25;
  p._inFlightReadbackMaps = 2;
  p.drainRing(); // gap 20 ms: none; ends with maps in flight
  clock.t = 130;
  p._inFlightReadbackMaps = 0;
  p.asyncPipelineCache._inFlight = 1;
  p.drainRing(); // gap 100 ms: maps; ends with a compile running
  clock.t = 165;
  p.asyncPipelineCache._inFlight = 0;
  // Leaves bytes behind: the next gap is backlog even with nothing else outstanding.
  p.leaveBytes = 512;
  p.drainRing(); // gap 30 ms: compiles
  clock.t = 200;
  trace.drainStart(p); // gap 30 ms: backlog
  const s = trace.takeSummary(p, clock.t);
  assert.deepEqual(s.gapMs, { backlog: 30, maps: 100, compiles: 30, none: 20 });
  assert.equal(s.drains, 4);
  assert.equal(s.busyMs, 20);
  assert.equal(s.readbacks.mapsInFlightMax, 2);
  assert.equal(s.compileBacklogMax, 1);
  assert.equal(s.ringUsedKB.max, 1);
  // The window resets after a summary.
  const s2 = trace.takeSummary(p, clock.t);
  assert.equal(s2.drains, 0);
  assert.deepEqual(s2.gapMs, { backlog: 0, maps: 0, compiles: 0, none: 0 });
});

test('a maps gap is re-classified once the last in-flight map lands', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  const trace = installIfEnabled(p, true, { now: clock.now, summaryEveryMs: 0 });
  p._handleReadback();
  p._handleReadback();
  p._startRecordedReadbacks(true);
  p._inFlightReadbackMaps = 2;
  p.drainRing(); // t 0 -> 5, idle with two maps in flight
  clock.t = 15;
  p._inFlightReadbackMaps = 1;
  trace.noteDelivered(); // one map still in flight: the gap stays maps
  clock.t = 25;
  p._inFlightReadbackMaps = 0;
  p.asyncPipelineCache._queue.push({});
  trace.noteDelivered(); // last map: 20 ms of maps, the rest waits on the producer (compiles queued)
  clock.t = 1025;
  trace.drainStart(p);
  const s = trace.takeSummary(p, clock.t);
  assert.deepEqual(s.gapMs, { backlog: 0, maps: 20, compiles: 1000, none: 0 });
  assert.equal(s.readbacks.delivered, 2);
});

test('a delivery during a drain does not split the gap', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  const trace = installIfEnabled(p, true, { now: clock.now, summaryEveryMs: 0 });
  p._handleReadback();
  p._startRecordedReadbacks(true);
  p._inFlightReadbackMaps = 1;
  p.drainRing(); // t 0 -> 5, idle with a map in flight
  clock.t = 50;
  trace.drainStart(p); // 45 ms maps
  p._inFlightReadbackMaps = 0;
  trace.noteDelivered(); // lands mid-drain: nothing to split
  clock.t = 60;
  trace.drainEnd(p, 50, 0);
  clock.t = 100;
  trace.drainStart(p); // 40 ms none
  assert.deepEqual(trace.takeSummary(p, clock.t).gapMs, { backlog: 0, maps: 45, compiles: 0, none: 40 });
});

test('a summary line is logged once per window', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  const lines = [];
  installIfEnabled(p, true, { now: clock.now, log: (l) => lines.push(l), summaryEveryMs: 1000 });
  p.drainRing();
  clock.t = 500;
  p.drainRing();
  assert.equal(lines.length, 0);
  clock.t = 1200;
  p.frameCount = 7;
  p.drainRing();
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^\[rb_trace\] \{/);
  const obj = JSON.parse(lines[0].slice('[rb_trace] '.length));
  assert.equal(obj.presents, 7);
  assert.equal(obj.drains, 3);
});

test('evicted read-backs do not desync the submit or delivery FIFO', () => {
  const clock = fakeClock();
  const trace = new ReadbackStallTrace({ now: clock.now, summaryEveryMs: 0 });
  trace.noteDecode();
  clock.t = 10;
  trace.noteSubmit(1, true); // seq 0, still mapping
  for (let i = 0; i < 5; i += 1) trace.noteDecode(); // seqs 1..5
  clock.t = 40;
  trace.noteSubmit(2, true); // seqs 1..3 were evicted before the flush
  assert.equal(trace.submitSeq, 6);
  clock.t = 50;
  trace.noteDelivered(); // seq 0: 40 ms
  trace.noteDelivered(); // seq 4 (steps over 1..3): 10 ms
  trace.noteDelivered(); // seq 5: 10 ms
  assert.equal(trace.deliverSeq, 6);
  const s = trace.takeSummary(null, clock.t).readbacks.submitToDeliverMs;
  assert.equal(s.n, 3);
  assert.equal(s.max, 40);
  assert.equal(s.avg, 20);
});

test('histogram quantiles report bucket upper bounds capped at the max', () => {
  const h = new LatencyHistogram();
  for (const v of [0.5, 3, 3, 3, 40, 300]) h.add(v);
  const s = h.summary();
  assert.equal(s.n, 6);
  assert.equal(s.p50, 4);
  assert.equal(s.p90, 300);
  assert.equal(s.max, 300);
  h.reset();
  assert.equal(h.summary().n, 0);
});

test('non-blocking speculative read-back maps classify idle as none, while blocking maps classify as maps and split when the last blocking map lands', () => {
  const clock = fakeClock();
  const p = fakeProcessor(clock);
  p._inFlightBlockingReadbackMaps = 0;
  const trace = installIfEnabled(p, true, { now: clock.now, summaryEveryMs: 0 });

  // Non-blocking speculative maps in flight (blocking === 0): idle classifies as `none`, NOT `maps`.
  p._inFlightReadbackMaps = 5;
  p._inFlightBlockingReadbackMaps = 0;
  p.drainRing(); // t 0 -> 5
  clock.t = 55; // 50 ms idle with 5 non-blocking maps in flight -> must be `none`

  // Now 1 blocking map joins alongside 4 non-blocking maps.
  p._handleReadback(0, null, 0, 0, true); // non-blocking
  p._handleReadback(0, null, 0, 0, false); // blocking
  p._startRecordedReadbacks(true);
  p._inFlightReadbackMaps = 5;
  p._inFlightBlockingReadbackMaps = 1;
  p.drainRing(); // t 55 -> 60 (books 50 ms as `none`), ends with 1 blocking map in flight

  // A non-blocking map lands at t=75: blocking count stays 1, so gap stays `maps`.
  clock.t = 75;
  p._inFlightReadbackMaps = 4;
  trace.noteDelivered();

  // The blocking map lands at t=90 while 3 non-blocking maps remain: splits 30 ms to `maps`, rest to `none`.
  clock.t = 90;
  p._inFlightReadbackMaps = 3;
  p._inFlightBlockingReadbackMaps = 0;
  trace.noteDelivered();

  clock.t = 190; // 100 ms idle with 3 non-blocking maps still in flight -> `none`
  trace.drainStart(p);

  const s = trace.takeSummary(p, clock.t);
  assert.deepEqual(s.gapMs, { backlog: 0, maps: 30, compiles: 0, none: 150 });
  assert.equal(s.readbacks.mapsInFlightMax, 5);
  assert.equal(s.readbacks.blockingMapsInFlightMax, 1);
  assert.equal(s.readbacks.blockingDecoded, 1);
  assert.equal(s.readbacks.nonBlockingDecoded, 1);
});
