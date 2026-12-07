import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const coalescer = require('../web/workers/wgpk_demand_coalescer.js');
const { coalesceEntryRanges } = require('../web/workers/wgsl_pack_loader.js');
const { installWgpuPassDrawOps } = require('../web/workers/wgpu_pass_draw_ops.js');

const {
  claimCoalescedDemandPeers,
  pickNextRangeFetchWaiter,
  promoteRangeFetchWaiter,
} = coalescer;

function makeWaiter(key, length, { ahead = false, priority = false, demandPromoted = false, settled = false, offset = 0 } = {}) {
  return {
    ahead,
    priority,
    demandPromoted,
    settled,
    demand: { key, start: offset, end: offset + length, length, generation: 1, resetGen: 0 },
  };
}

test('pickNextRangeFetchWaiter uses 4-tier demand+small-first ordering and strips leading settled/null entries', () => {
  const pack = {
    _consecutiveAheadFetches: 0,
    _rangeFetchWaiters: [
      null,
      makeWaiter('settled_lead', 1024, { ahead: true, settled: true }),
      makeWaiter('spec_large', 128 * 1024, { ahead: true }),
      makeWaiter('spec_small', 8 * 1024, { ahead: true }),
      makeWaiter('demand_large', 96 * 1024, { ahead: true, demandPromoted: true }),
      makeWaiter('demand_small_a', 16 * 1024, { ahead: true, demandPromoted: true }),
      makeWaiter('demand_small_b', 12 * 1024, { ahead: true, demandPromoted: true }),
    ],
  };

  const picked = [];
  while (pack._rangeFetchWaiters.length > 0) {
    const w = pickNextRangeFetchWaiter(pack);
    if (!w) break;
    picked.push(w.demand.key);
  }

  assert.deepEqual(picked, [
    'demand_small_a',
    'demand_small_b',
    'demand_large',
    'spec_small',
    'spec_large',
  ]);
});

test('pickNextRangeFetchWaiter interleaves compute waiters every 2 consecutive ahead fetches using 4-tier ranking', () => {
  const pack = {
    _consecutiveAheadFetches: 0,
    _rangeFetchWaiters: [
      makeWaiter('gfx_1', 4096, { ahead: true }),
      makeWaiter('gfx_2', 4096, { ahead: true }),
      makeWaiter('gfx_3', 4096, { ahead: true }),
      makeWaiter('comp_large', 256 * 1024, { ahead: false }),
      makeWaiter('comp_small', 8 * 1024, { ahead: false }),
    ],
  };

  const order = [];
  while (pack._rangeFetchWaiters.length > 0) {
    order.push(pickNextRangeFetchWaiter(pack).demand.key);
  }

  assert.deepEqual(order, ['gfx_1', 'gfx_2', 'comp_small', 'gfx_3', 'comp_large']);
});

test('promoteRangeFetchWaiter marks already-ahead waiters as demandPromoted and moves compute waiters into ahead band', () => {
  const pack = {
    _rangeFetchWaiters: [
      makeWaiter('ahead_spec', 64 * 1024, { ahead: true }),
      makeWaiter('comp_target', 16 * 1024, { ahead: false }),
    ],
  };

  // Already-ahead waiter gets marked demandPromoted on first call, then increments demandHits.
  assert.equal(promoteRangeFetchWaiter(pack, 'ahead_spec'), true);
  assert.equal(pack._rangeFetchWaiters[0].demandPromoted, true);
  assert.equal(pack._rangeFetchWaiters[0].demandHits, 1);
  assert.equal(promoteRangeFetchWaiter(pack, 'ahead_spec'), false);
  assert.equal(pack._rangeFetchWaiters[0].demandHits, 2);

  // Non-ahead compute waiter moves to ahead band with demandPromoted=true.
  assert.equal(promoteRangeFetchWaiter(pack, 'comp_target'), true);
  assert.equal(pack._rangeFetchWaiters[1].demand.key, 'comp_target');
  assert.equal(pack._rangeFetchWaiters[1].ahead, true);
  assert.equal(pack._rangeFetchWaiters[1].demandPromoted, true);
});

test('claimCoalescedDemandPeers widens gap/span caps only under high backlog (>= 32 waiters)', () => {
  const lead = { key: 'k0', start: 0, end: 4096, length: 4096, generation: 1, resetGen: 0 };
  const gap128kWaiter = makeWaiter('k1', 4096, { ahead: false, offset: 4096 + 128 * 1024 });

  // Below 32 waiters: default 64 KiB gap rejects a 128 KiB gap peer.
  const smallPack = { _rangeFetchWaiters: [gap128kWaiter] };
  assert.equal(claimCoalescedDemandPeers(smallPack, lead, false, coalesceEntryRanges), null);

  // At >= 32 waiters: high-backlog 256 KiB gap / 2 MiB span coalesces the 128 KiB gap peer.
  const manyWaiters = [makeWaiter('k1', 4096, { ahead: false, offset: 4096 + 128 * 1024 })];
  for (let i = 2; i <= 32; i += 1) {
    manyWaiters.push(makeWaiter(`pad_${i}`, 4096, { ahead: false, offset: 100 * 1024 * 1024 + i * 4096 }));
  }
  const bigPack = { _rangeFetchWaiters: manyWaiters };
  const batch = claimCoalescedDemandPeers(bigPack, lead, false, coalesceEntryRanges);
  assert.ok(batch !== null, 'high backlog should coalesce 128 KiB gap peer');
  const peers = batch.entries.filter((e) => e.waiter !== null);
  assert.equal(peers.length, 1);
  assert.equal(peers[0].waiter.demand.key, 'k1');
});

test('wgpu_pass_draw_ops retries promotePendingFetch on power-of-2 demand hits until promoted', () => {
  class DummyPassDispatch {}
  installWgpuPassDrawOps(DummyPassDispatch.prototype, {
    PIPELINE_KIND: { RENDER: 'render', COMPUTE: 'compute' },
  });
  const dispatch = new DummyPassDispatch();

  let promoteCalls = 0;
  let acceptOnCall = 2;
  const inflightRec = { hashHex: '0x1234567890abcdef' };
  const processor = {
    _pendingRangedPipelines: new Map([
      [42, { id: 42, kind: 'render', shaderIds: [7], demandHits: 0, promotedDemand: false }],
    ]),
    _inFlightRangedShaders: new Map([[7, inflightRec]]),
    wgslPackCache: {
      promotePendingFetch() {
        promoteCalls += 1;
        return promoteCalls >= acceptOnCall;
      },
    },
    _promoteRangedShaderCompileForPipeline() {},
    asyncPipelineCache: null,
  };

  // Hit 1 (firstDemand): calls promotePendingFetch -> returns false (not yet queued), so _fetchPromoted stays unset.
  dispatch._promotePendingAsyncPipeline(processor, 42, 'render');
  assert.equal(promoteCalls, 1);
  assert.equal(Boolean(inflightRec._fetchPromoted), false);

  // Hit 2 (power of 2): retries promotePendingFetch -> returns true -> latches _fetchPromoted.
  dispatch._promotePendingAsyncPipeline(processor, 42, 'render');
  assert.equal(promoteCalls, 2);
  assert.equal(inflightRec._fetchPromoted, true);

  // Hit 3 & Hit 4 (power of 2): already latched -> no redundant promotePendingFetch calls.
  dispatch._promotePendingAsyncPipeline(processor, 42, 'render');
  dispatch._promotePendingAsyncPipeline(processor, 42, 'render');
  assert.equal(promoteCalls, 2);
});
