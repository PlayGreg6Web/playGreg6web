import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const mpMod = require('../web/workers/memory_pressure.js');
const fbMod = require('../web/workers/wgpu_frame_breakdown.js');
const timerMod = require('../web/workers/gpu_timer.js');

const {
  DEFAULT_MAX_POOLS,
  DEFAULT_MAX_LISTENERS,
  PRESSURE_LEVEL,
  normalizePressureLevel,
  MemoryPressureController,
  createMemoryPressureController,
} = mpMod;

const {
  FRAME_BREAKDOWN_PHASE,
  PASS_CMD_KIND,
  ShaderQuarantine,
  FrameBreakdownTracker,
  MemoryTimeline,
  sampleProcessorMemory,
} = fbMod;

const {
  MAX_QUERY_SET_COUNT,
  MAX_PASSES_PER_FRAME,
  MAX_READBACK_SLOTS,
  MAX_QUERY_RING_SLOTS,
  MAX_COMPLETE_LISTENERS,
  GPU_TIME_SUPPORT,
  GpuTimeTable,
  GpuPassTimer,
} = timerMod;

function createMockWebGpuDevice({
  label = 'mock-gpu',
  timestampQuery = true,
  deferMap = false,
  throwOnCreateQuerySet = false,
} = {}) {
  let loseResolve = null;
  const querySets = [];
  const buffers = [];
  const pendingMaps = [];
  let nextTimestamps = new BigUint64Array(0);

  const lost = new Promise((resolve) => {
    loseResolve = resolve;
  });

  const features = new Set(timestampQuery ? ['timestamp-query'] : []);

  const device = {
    label,
    features,
    lost,
    createQuerySet(desc) {
      if (throwOnCreateQuerySet) {
        throw new Error('driver rejected timestamp query set');
      }
      const qs = {
        label: desc.label,
        type: desc.type,
        count: desc.count,
        destroyed: false,
        destroyCalls: 0,
        destroy() {
          qs.destroyed = true;
          qs.destroyCalls += 1;
        },
      };
      querySets.push(qs);
      return qs;
    },
    createBuffer(desc) {
      const backing = new ArrayBuffer(desc.size);
      const buf = {
        label: desc.label,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCalls: 0,
        mapState: 'unmapped',
        getMappedRangeCalls: 0,
        unmapCalls: 0,
        _backing: backing,
        mapAsync() {
          if (buf.destroyed) {
            return Promise.reject(new Error('cannot map destroyed buffer'));
          }
          buf.mapState = 'pending';
          if (deferMap) {
            return new Promise((resolve, reject) => {
              pendingMaps.push({
                buf,
                resolve: () => {
                  if (!buf.destroyed) {
                    buf.mapState = 'mapped';
                  }
                  resolve();
                },
                reject: (err) => {
                  if (!buf.destroyed) {
                    buf.mapState = 'unmapped';
                  }
                  reject(err);
                },
              });
            });
          }
          buf.mapState = 'mapped';
          return Promise.resolve();
        },
        getMappedRange(offset = 0, size = desc.size) {
          buf.getMappedRangeCalls += 1;
          if (buf.destroyed) {
            throw new Error('getMappedRange on destroyed buffer');
          }
          return buf._backing.slice(offset, offset + size);
        },
        unmap() {
          buf.unmapCalls += 1;
          if (!buf.destroyed) {
            buf.mapState = 'unmapped';
          }
        },
        destroy() {
          buf.destroyed = true;
          buf.destroyCalls += 1;
          buf.mapState = 'unmapped';
        },
      };
      buffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      return {
        resolveQuerySet(qs, firstQuery, queryCount, dstBuf) {
          if (qs.destroyed || dstBuf.destroyed) {
            throw new Error('resolveQuerySet on destroyed resource');
          }
          const view = new BigUint64Array(dstBuf._backing);
          for (let i = 0; i < queryCount && i < nextTimestamps.length; i += 1) {
            view[i] = nextTimestamps[i];
          }
        },
        copyBufferToBuffer(srcBuf, srcOffset, dstBuf, dstOffset, copyBytes) {
          if (srcBuf.destroyed || dstBuf.destroyed) {
            throw new Error('copyBufferToBuffer on destroyed buffer');
          }
          const src = new Uint8Array(srcBuf._backing, srcOffset, copyBytes);
          const dst = new Uint8Array(dstBuf._backing, dstOffset, copyBytes);
          dst.set(src);
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };

  return {
    device,
    querySets,
    buffers,
    pendingMaps,
    setFrameTimestamps(values) {
      nextTimestamps = BigUint64Array.from(values);
    },
    lose(info = { reason: 'unknown', message: 'simulated TDR' }) {
      if (loseResolve) {
        const fn = loseResolve;
        loseResolve = null;
        fn(info);
      }
    },
  };
}

// ---------------------------------------------------------------------------
// 1. MemoryPressureController: none/moderate/high/critical + cooldown/hysteresis
// ---------------------------------------------------------------------------

test('MemoryPressureController: none/moderate/high/critical transitions with cooldown & hysteresis anti-thrash', () => {
  assert.equal(normalizePressureLevel('none'), PRESSURE_LEVEL.NORMAL);
  assert.equal(normalizePressureLevel('nominal'), PRESSURE_LEVEL.NORMAL);
  assert.equal(normalizePressureLevel('low'), PRESSURE_LEVEL.NORMAL);
  assert.equal(normalizePressureLevel('moderate'), PRESSURE_LEVEL.MODERATE);
  assert.equal(normalizePressureLevel('elevated'), PRESSURE_LEVEL.MODERATE);
  assert.equal(normalizePressureLevel('high'), PRESSURE_LEVEL.HIGH);
  assert.equal(normalizePressureLevel('serious'), PRESSURE_LEVEL.HIGH);
  assert.equal(normalizePressureLevel('critical'), PRESSURE_LEVEL.CRITICAL);
  assert.throws(() => normalizePressureLevel('invalid-tier'), RangeError);

  let clockMs = 1000;
  let bytes = 0;
  let untrimmableFloor = 0;
  const trimLevelsSeen = [];
  const transitions = [];

  const mp = createMemoryPressureController({
    softLimitBytes: 10000,
    highLimitBytes: 14000,
    hardLimitBytes: 18000,
    moderateTargetBytes: 6000,
    highTargetBytes: 3000,
    criticalTargetBytes: 0,
    hysteresisRatio: 0.8,
    minRecoverySamples: 2,
    cooldownMs: 500,
    trimCooldownMs: 250,
    now: () => clockMs,
  });

  mp.onLevelChange((next, prev, total) => {
    transitions.push({ prev, next, total, t: clockMs });
  });

  mp.registerPool({
    name: 'gpu-cache',
    priority: 100,
    getBytes: () => bytes,
    trimToBytes(target, level) {
      trimLevelsSeen.push({ target, level, t: clockMs });
      const next = Math.max(untrimmableFloor, Math.min(bytes, target));
      const reclaimed = Math.max(0, bytes - next);
      bytes = next;
      return reclaimed;
    },
  });

  // 1) Escalate immediately NORMAL -> MODERATE -> HIGH -> CRITICAL (upward spikes never delayed).
  bytes = 11000;
  untrimmableFloor = 10500; // stays above softLimit
  assert.equal(mp.notifyAllocation(11000), 500);
  assert.equal(mp.level, PRESSURE_LEVEL.MODERATE);

  // Repeated notifyAllocation at same MODERATE tier within trimCooldownMs (250ms) skips redundant trim!
  clockMs += 50;
  assert.equal(mp.notifyAllocation(100), 0);
  assert.equal(mp.getStats().cooldownSkippedTrims, 1);

  // Escalating to HIGH bypasses trimCooldownMs immediately!
  bytes = 15000;
  untrimmableFloor = 13500;
  clockMs += 10;
  assert.equal(mp.notifyAllocation(4500), 1500);
  assert.equal(mp.level, PRESSURE_LEVEL.HIGH);
  assert.equal(trimLevelsSeen[trimLevelsSeen.length - 1].level, PRESSURE_LEVEL.HIGH);

  // Escalating to CRITICAL bypasses trimCooldownMs immediately!
  bytes = 19000;
  untrimmableFloor = 15000;
  clockMs += 10;
  assert.equal(mp.notifyAllocation(4000), 4000);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL);
  assert.equal(trimLevelsSeen[trimLevelsSeen.length - 1].level, PRESSURE_LEVEL.CRITICAL);

  // 2) Drop below all watermarks while cooldownMs (500ms) is still active -> de-escalation suppressed!
  untrimmableFloor = 0;
  bytes = 2000;
  clockMs += 100; // only 100ms elapsed since CRITICAL escalation
  mp.notifyAllocation(0);
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL, 'cooldownMs must suppress premature de-escalation');
  assert.ok(mp.getStats().cooldownSuppressedRecoveries >= 2);

  // Even noisy external applyPressure('none') is damped during cooldown unless { force: true }.
  const dampedNone = mp.applyPressure('none');
  assert.equal(dampedNone.level, PRESSURE_LEVEL.CRITICAL);

  // Once cooldownMs (500ms) elapses, 2 consecutive recovery samples step cleanly back to NORMAL!
  clockMs += 450; // 550ms total elapsed since CRITICAL escalation
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.CRITICAL, 'first post-cooldown sample holds for minRecoverySamples=2');
  mp.notifyAllocation(0);
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL, 'second post-cooldown sample recovers cleanly to NORMAL');

  // 3) Explicit applyPressure('high') trims to highTargetBytes (3000) and passes 'high' level.
  bytes = 9000;
  const highRes = mp.applyPressure('high');
  assert.equal(highRes.requestedLevel, PRESSURE_LEVEL.HIGH);
  assert.equal(highRes.bytesAfter, 3000);
  assert.equal(highRes.bytesReclaimed, 6000);
  assert.equal(trimLevelsSeen[trimLevelsSeen.length - 1].level, PRESSURE_LEVEL.HIGH);

  // Force flag overrides cooldown when caller explicitly demands immediate reset to 'none'.
  const forcedNone = mp.applyPressure('none', { force: true });
  assert.equal(forcedNone.level, PRESSURE_LEVEL.NORMAL);

  assert.equal(mp.getStats().losslessOnly, true);
  assert.equal(mp.getStats().visualDowngradeAllowed, false);
  mp.destroy();
});

// ---------------------------------------------------------------------------
// 2. MemoryPressureController: bounded registries & error-isolated listeners
// ---------------------------------------------------------------------------

test('MemoryPressureController: strictly bounds listeners & pools and isolates throwing listeners without blocking trims', () => {
  assert.equal(DEFAULT_MAX_POOLS, 64);
  assert.equal(DEFAULT_MAX_LISTENERS, 32);

  const mp = new MemoryPressureController({
    softLimitBytes: 1000,
    hardLimitBytes: 2000,
    maxPools: 3,
    maxListeners: 3,
  });

  const levelCalls = [];
  const trimCalls = [];
  const warnCalls = [];

  // Register a throwing level listener FIRST, followed by a self-unsubscribing listener and a healthy listener.
  const badLevel = () => {
    throw new Error('level listener exploded');
  };
  let unsubSelf = null;
  const selfUnsubLevel = (next, prev) => {
    levelCalls.push(`self:${prev}->${next}`);
    if (unsubSelf) unsubSelf();
  };
  const goodLevel = (next, prev) => {
    levelCalls.push(`good:${prev}->${next}`);
  };
  const overflowLevel = () => {
    levelCalls.push('overflow');
  };

  assert.equal(typeof mp.addListener(badLevel), 'function');
  unsubSelf = mp.onLevelChange(selfUnsubLevel);
  assert.equal(typeof unsubSelf, 'function');
  assert.equal(typeof mp.onLevelChange(goodLevel), 'function');
  // Duplicate registration returns unsubscribe without growing count.
  assert.equal(typeof mp.onLevelChange(goodLevel), 'function');
  assert.equal(mp.listenerCount, 3);
  // 4th distinct listener exceeds maxListeners=3 -> rejected cleanly without throwing!
  assert.equal(mp.onLevelChange(overflowLevel), null);
  assert.equal(mp.listenerCount, 3);

  // Register throwing trim listener BEFORE healthy trim listener.
  assert.equal(
    typeof mp.onTrim(() => {
      throw new Error('trim observer boom');
    }),
    'function'
  );
  assert.equal(
    typeof mp.onTrim((summary) => {
      trimCalls.push(summary.bytesReclaimed);
    }),
    'function'
  );

  // Register throwing warning listener BEFORE healthy warning listener.
  assert.equal(
    typeof mp.onWarning(() => {
      throw new Error('warning observer boom');
    }),
    'function'
  );
  assert.equal(
    typeof mp.onWarning((msg) => {
      warnCalls.push(msg);
    }),
    'function'
  );

  // Register pools up to maxPools=3: pool 1 throws on trim, pool 2 & 3 succeed; pool 4 rejected!
  let pool2Bytes = 1500;
  let pool3Bytes = 1000;
  assert.equal(
    mp.registerPool({
      name: 'p1-throws',
      priority: 300,
      getBytes: () => 500,
      trimToBytes() {
        throw new Error('pool trim failure');
      },
    }),
    true
  );
  assert.equal(
    mp.registerPool({
      name: 'p2-good',
      priority: 200,
      getBytes: () => pool2Bytes,
      trimToBytes(target) {
        const reclaimed = Math.max(0, pool2Bytes - target);
        pool2Bytes = Math.min(pool2Bytes, target);
        return reclaimed;
      },
    }),
    true
  );
  assert.equal(
    mp.registerPool({
      name: 'p3-good',
      priority: 100,
      getBytes: () => pool3Bytes,
      trimToBytes(target) {
        const reclaimed = Math.max(0, pool3Bytes - target);
        pool3Bytes = Math.min(pool3Bytes, target);
        return reclaimed;
      },
    }),
    true
  );
  assert.equal(
    mp.registerPool({
      name: 'p4-overflow',
      priority: 50,
      getBytes: () => 100,
      trimToBytes: () => 0,
    }),
    false,
    'pool beyond maxPools must be rejected cleanly'
  );
  assert.equal(mp.poolCount, 3);

  // Trigger critical pressure: throwing level listener MUST NOT block pool trims or subsequent listeners!
  const res = mp.applyPressure('critical');
  assert.equal(res.trimmed, true);
  assert.equal(res.bytesReclaimed, 2500);
  assert.equal(pool2Bytes, 0);
  assert.equal(pool3Bytes, 0);
  assert.deepEqual(trimCalls, [2500], 'healthy onTrim listener must run even after earlier onTrim threw');
  assert.ok(levelCalls.includes('self:normal->critical'));
  assert.ok(levelCalls.includes('good:normal->critical'), 're-entrant unsubscribe must not skip next listener');
  assert.ok(!levelCalls.includes('overflow'));
  assert.ok(warnCalls.some((m) => m.includes('p1-throws')));

  // After self-unsubscribe compacted, listenerCount dropped from 3 to 2 so a new listener can now register.
  assert.equal(mp.listenerCount, 2);
  const stats = mp.getStats();
  assert.ok(stats.listenerErrors >= 3, 'throwing level, trim, and warning listeners counted cleanly');
  assert.equal(stats.rejectedListeners, 1);
  assert.equal(stats.rejectedPools, 1);

  // onDeviceLost resets transient level while preserving pools & listeners; destroy releases everything.
  mp.onDeviceLost();
  assert.equal(mp.level, PRESSURE_LEVEL.NORMAL);
  assert.equal(mp.poolCount, 3);
  assert.equal(mp.listenerCount, 2);

  mp.destroy();
  assert.equal(mp.destroyed, true);
  assert.equal(mp.poolCount, 0);
  assert.equal(mp.listenerCount, 0);
  assert.equal(mp.trimListenerCount, 0);
  assert.equal(mp.warningListenerCount, 0);
  assert.equal(mp.addListener(() => {}), null);
});

// ---------------------------------------------------------------------------
// 3. FrameBreakdownTracker & MemoryTimeline: zero-alloc rings, aborted-frame
//    isolation, compact breakdown (bg/upload/encode/worst_ms), and teardown
// ---------------------------------------------------------------------------

test('FrameBreakdownTracker & MemoryTimeline: zero-alloc reusable out, aborted-frame isolation, bounded rings & teardown', () => {
  const fb = new FrameBreakdownTracker({ rollingWindowFrames: 4 });

  // Aborted frame must NOT leak partial phase timings into cumulativeMs or avgPerFrameMs!
  fb.beginFrame(1, 0);
  fb.recordPhase('bg', 99.0);
  fb.recordPhase('upload', 88.0);
  fb.recordPhase('encode', 77.0);
  // Abort by starting frame 2 without ending frame 1:
  fb.beginFrame(2, 100);
  assert.equal(fb.abortedFrames, 1);
  fb.recordPhase('bg', 1.5);
  fb.recordPhase('upload', 2.0);
  fb.recordPhase('encode', 3.5);
  fb.recordPassCmd(PASS_CMD_KIND.DRAWS, 1.0, 4);
  fb.endFrame(2, 107.0);

  const summaryOut = {};
  const passCmdOut = {};
  const compactOut = {};

  const s1 = fb.getFrameBreakdownSummary(summaryOut);
  assert.strictEqual(s1, summaryOut);
  assert.equal(s1.frames, 1);
  assert.equal(s1.cumulativeMs.bindGroupsMs, 1.5, 'aborted frame bg ms must not leak into cumulativeMs');
  assert.equal(s1.cumulativeMs.uploadsAndClearsMs, 2.0);
  assert.equal(s1.cumulativeMs.passEncodeMs, 3.5);
  assert.equal(s1.avgPerFrameMs.totalMs, 7.0);

  const c1 = fb.getCompactBreakdown(compactOut);
  assert.strictEqual(c1, compactOut);
  assert.equal(c1.bg_ms, 1.5);
  assert.equal(c1.upload_ms, 2.0);
  assert.equal(c1.encode_ms, 3.5);
  assert.equal(c1.worst_ms, 7.0);
  assert.equal(c1.rolling_worst_ms, 7.0);

  const p1 = fb.getPassCmdSummary(passCmdOut);
  assert.strictEqual(p1, passCmdOut);

  // Preserve nested object identities across repeated steady-state polls (zero allocations).
  const cumRef = summaryOut.cumulativeMs;
  const avgRef = summaryOut.avgPerFrameMs;
  const lastRef = summaryOut.lastFrame;
  const worstRef = summaryOut.worstFrame;
  const rollingRef = summaryOut.rollingWorstFrame;
  const drawsRef = passCmdOut.draws;

  // Pump 20 frames across rollingWindowFrames=4 ring wrap-around.
  for (let f = 3; f <= 22; f += 1) {
    fb.beginFrame(f, f * 16);
    const encMs = f === 5 ? 12.0 : f === 20 ? 4.5 : 1.0;
    fb.recordPhase('bg', 0.5);
    fb.recordPhase('upload', 0.5);
    fb.recordPhase('encode', encMs);
    fb.recordPassCmd(PASS_CMD_KIND.DRAWS, 0.25, 2);
    fb.endFrame(f, f * 16 + encMs + 1.0);

    fb.getFrameBreakdownSummary(summaryOut);
    fb.getPassCmdSummary(passCmdOut);
    fb.getCompactBreakdown(compactOut);
    assert.strictEqual(summaryOut.cumulativeMs, cumRef);
    assert.strictEqual(summaryOut.avgPerFrameMs, avgRef);
    assert.strictEqual(summaryOut.lastFrame, lastRef);
    assert.strictEqual(summaryOut.worstFrame, worstRef);
    assert.strictEqual(summaryOut.rollingWorstFrame, rollingRef);
    assert.strictEqual(passCmdOut.draws, drawsRef);
  }

  assert.equal(summaryOut.rollingWindowFrames, 4);
  assert.equal(compactOut.worst_ms, 13.0, 'session worst_ms retains frame 5 spike');
  assert.equal(compactOut.rolling_worst_ms, 5.5, 'rolling_worst_ms tracks bounded last-4-frame window (frame 20)');

  // onDeviceLost discards in-progress frame without corrupting completed history.
  fb.beginFrame(23, 500);
  fb.recordPhase('encode', 250.0);
  fb.onDeviceLost();
  fb.beginFrame(24, 600);
  fb.recordPhase('encode', 2.0);
  fb.endFrame(24, 602.0);
  assert.equal(fb.getCompactBreakdown(compactOut).last_ms, 2.0);
  assert.equal(compactOut.worst_ms, 13.0);

  fb.destroy();
  assert.equal(fb.destroyed, true);
  fb.beginFrame(25, 700);
  fb.recordPhase('encode', 50.0);
  fb.endFrame(25, 750.0);
  assert.equal(fb.getFrameBreakdownSummary(summaryOut).frames, 0);

  // MemoryTimeline typed-array zero-alloc thinning & sampleProcessorMemory reusable out.
  const tl = new MemoryTimeline({ capacity: 8, intervalMs: 100, frameStride: 10 });
  const sampleScratch = {};
  const fakeProcessor = {
    bindGroups: new Map([[1, {}]]),
    textures: new Map([[1, {}], [2, {}]]),
    buffers: new Map([[1, {}]]),
    textureViews: new Map(),
    getGpuMemoryStats: () => ({ vramBytes: 4096 }),
  };
  for (let i = 0; i < 64; i += 1) {
    const s = sampleProcessorMemory(fakeProcessor, i * 10, i * 100, sampleScratch);
    assert.strictEqual(s, sampleScratch);
    s.vramBytes = i === 17 ? 999999 : i * 1024;
    tl.recordSample(s);
    assert.ok(tl.length < 8, 'MemoryTimeline length must stay strictly < capacity after thinning');
  }
  const tlSummary = tl.getSummary();
  assert.equal(tlSummary.peak.vramBytes, 999999);
  assert.ok(tlSummary.thinnedCount > 0);
  tl.destroy();
  assert.equal(tl.destroyed, true);
  assert.equal(tl.recordSample(sampleScratch), false);

  const q = new ShaderQuarantine({ safeSkips: true });
  assert.equal(q.registerRenderPipeline(1, '0x1d5ef96dc60f41ea', '0x1111'), true);
  q.onDeviceLost();
  assert.equal(q.isRenderPipelineIdQuarantined(1), false, 'onDeviceLost clears transient pipeline IDs');
  assert.equal(q.isShaderQuarantined('0x1d5ef96dc60f41ea'), true, 'onDeviceLost preserves configured quarantine hashes');
  q.destroy();
  assert.equal(q.size, 0);
});

// ---------------------------------------------------------------------------
// 4. GpuPassTimer: strict bounds (4096-query WebGPU cap), ring wrap-around,
//    reusable readback out, bounded/isolated listeners & GpuTimeTable guards
// ---------------------------------------------------------------------------

test('GpuPassTimer: enforces WebGPU 4096-query cap, bounds listeners with error isolation, and supports zero-alloc readback out', async () => {
  const env = createMockWebGpuDevice({ label: 'bounded-gpu', timestampQuery: true });
  const timer = new GpuPassTimer({
    device: env.device,
    maxPassesPerFrame: 512, // 1024 queries per slice
    queryRingSlots: 16, // requested 16*1024 = 16384 > 4096 -> must clamp to 4 slices (4096 queries)!
    readbackSlots: 100, // clamped to MAX_READBACK_SLOTS (16)
    maxCompleteListeners: 2,
  });

  assert.equal(timer.supported, true);
  assert.equal(timer.readbackSlots, MAX_READBACK_SLOTS);
  assert.equal(timer.queryRingSlots, 4);
  assert.equal(env.querySets[0].count, MAX_QUERY_SET_COUNT);
  assert.ok(MAX_PASSES_PER_FRAME === 2048 && MAX_QUERY_RING_SLOTS === 64 && MAX_COMPLETE_LISTENERS === 32);

  // Bounded & error-isolated onComplete listeners.
  const delivered = [];
  const unsub1 = timer.onComplete(() => {
    throw new Error('listener 1 boom');
  });
  const unsub2 = timer.onComplete((ev) => {
    delivered.push(ev.totalGpuMs);
  });
  assert.equal(typeof unsub1, 'function');
  assert.equal(typeof unsub2, 'function');
  assert.equal(timer.onComplete(() => {}), null, '3rd listener rejected at maxCompleteListeners=2');
  assert.equal(timer.listenerCount, 2);
  assert.equal(timer.rejectedListeners, 1);

  // Zero-alloc reusable `out` in collectCompletedReadback(out) across 6 frames (wrapping 4-slice query ring!).
  const readbackOut = {};
  const summaryOut = {};
  let prevPassesArr = null;
  let prevPass0 = null;

  for (let frame = 0; frame < 6; frame += 1) {
    timer.beginFrame();
    const ts0 = timer.beginPass('shadow_csm', 'render', '0x1111222233334444');
    assert.ok(ts0);
    assert.ok(ts0.endOfPassWriteIndex < MAX_QUERY_SET_COUNT);
    timer.endPass();

    const ts1 = timer.beginPass('lighting', 'compute', '0x5555666677778888');
    assert.ok(ts1);
    timer.endPass();

    const dur0Ns = BigInt((frame + 1) * 2_000_000);
    const dur1Ns = BigInt(1_500_000);
    env.setFrameTimestamps([1_000_000n, 1_000_000n + dur0Ns, 20_000_000n, 20_000_000n + dur1Ns]);

    assert.equal(timer.resolveFrame(env.device.createCommandEncoder()), true);
    const res = await timer.collectCompletedReadback(readbackOut);
    assert.strictEqual(res, readbackOut);
    if (frame > 0) {
      assert.strictEqual(res.passes, prevPassesArr, 'reusable out.passes array identity must stay constant');
      assert.strictEqual(res.passes[0], prevPass0, 'reusable out.passes[0] object identity must stay constant');
    }
    prevPassesArr = res.passes;
    prevPass0 = res.passes[0];
  }

  assert.equal(delivered.length, 6, 'healthy listener must receive all 6 completions despite earlier throwing listener');
  assert.equal(timer.listenerErrors, 6);
  assert.ok(timer.getStats().querySlotWraps >= 1);
  assert.ok(timer.getStats().querySlotRecycles >= 2);
  const frameSummary = timer.getFrameSummary(summaryOut);
  assert.equal(frameSummary.worstFrameGpuMs, 13.5);

  // GpuTimeTable rejects non-integer numeric kind without crashing.
  const table = new GpuTimeTable({ maxKeys: 4 });
  assert.doesNotThrow(() => table.record(0xabcn, 1.5, 500));
  assert.equal(table.tracked, 1);

  unsub1();
  unsub2();
  assert.equal(timer.listenerCount, 0);
  timer.destroy();
  assert.equal(timer.onComplete(() => {}), null);
});

// ---------------------------------------------------------------------------
// 5. GpuPassTimer: unsupported timestamp-query fallback, createQuerySet failure,
//    onDeviceLost cleanup, and rebindDevice with stale device.lost isolation
// ---------------------------------------------------------------------------

test('GpuPassTimer: graceful fallback without timestamp-query, onDeviceLost cleanup, and safe rebindDevice recovery', async () => {
  // Part A: Adapter without timestamp-query (e.g. WARP / older Intel / restricted browser)
  let clockMs = 10;
  const noTs = createMockWebGpuDevice({ label: 'warp-no-ts', timestampQuery: false });
  const cpuTimer = new GpuPassTimer({ device: noTs.device, now: () => clockMs });
  assert.equal(cpuTimer.supported, false);
  assert.equal(cpuTimer.mode, 'cpu');
  assert.equal(noTs.querySets.length, 0);
  assert.equal(noTs.buffers.length, 0);
  assert.equal(cpuTimer.getGpuTimeStats().support, GPU_TIME_SUPPORT.UNAVAILABLE);

  cpuTimer.beginFrame();
  assert.equal(cpuTimer.beginPass('ui_pass', 'render'), undefined);
  clockMs += 3.25;
  assert.equal(cpuTimer.endPass(), 3.25);
  assert.equal(cpuTimer.endFrame(), true);
  assert.equal(cpuTimer.getFrameSummary().worstFrameGpuMs, 3.25);
  cpuTimer.destroy();

  // Part B: Adapter advertises timestamp-query but createQuerySet throws -> graceful CPU fallback!
  const flaky = createMockWebGpuDevice({
    label: 'flaky-driver',
    timestampQuery: true,
    throwOnCreateQuerySet: true,
  });
  const flakyTimer = new GpuPassTimer({ device: flaky.device, now: () => clockMs });
  assert.equal(flakyTimer.supported, false);
  assert.equal(flakyTimer.mode, 'cpu');
  assert.equal(flaky.buffers.length, 0);
  flakyTimer.destroy();

  // Part C: onDeviceLost() destroys all GPU objects, then rebindDevice() recovers cleanly
  // and a late stale device.lost from the OLD device never tears down the new device!
  const dev1 = createMockWebGpuDevice({ label: 'gpu-1', timestampQuery: true });
  const timer = new GpuPassTimer({ device: dev1.device, maxPassesPerFrame: 4, readbackSlots: 2 });
  assert.equal(timer.supported, true);
  assert.equal(dev1.querySets.length, 1);
  assert.equal(dev1.buffers.length, 3);

  timer.onDeviceLost();
  assert.equal(timer.isDeviceLost, true);
  assert.equal(dev1.querySets[0].destroyed, true);
  assert.ok(dev1.buffers.every((b) => b.destroyed));

  // Rebind to a new timestamp-capable device (dev2).
  const dev2 = createMockWebGpuDevice({ label: 'gpu-2', timestampQuery: true });
  assert.equal(timer.rebindDevice(dev2.device), true);
  assert.equal(timer.isDeviceLost, false);
  assert.equal(timer.supported, true);
  assert.equal(dev2.querySets.length, 1);
  assert.equal(dev2.buffers.length, 3);

  // Stale dev1.lost resolves AFTER rebind -> MUST NOT affect dev2!
  dev1.lose({ reason: 'unknown', message: 'late old device loss' });
  await dev1.device.lost;
  await Promise.resolve();
  assert.equal(timer.isDeviceLost, false, 'stale old device.lost must never clobber rebound device');
  assert.equal(dev2.querySets[0].destroyed, false);

  // Profiling works cleanly on rebound dev2.
  timer.beginFrame();
  const ts = timer.beginPass('recovered_pass', 'render');
  assert.ok(ts && ts.querySet === dev2.querySets[0]);
  timer.endPass();
  dev2.setFrameTimestamps([10_000_000n, 15_000_000n]);
  assert.equal(timer.resolveFrame(dev2.device.createCommandEncoder()), true);
  const res = await timer.collectCompletedReadback();
  assert.equal(res.totalGpuMs, 5.0);

  // Rebinding to a fallback device without timestamp-query destroys dev2 resources and switches to CPU mode.
  const dev3NoTs = createMockWebGpuDevice({ label: 'gpu-3-no-ts', timestampQuery: false });
  assert.equal(timer.rebindDevice(dev3NoTs.device), false);
  assert.equal(dev2.querySets[0].destroyed, true);
  assert.ok(dev2.buffers.every((b) => b.destroyed));
  assert.equal(timer.mode, 'cpu');

  timer.destroy();
});

// ---------------------------------------------------------------------------
// 6. Dual classic Web Worker (importScripts) + Node CommonJS compatibility
// ---------------------------------------------------------------------------

test('Classic Web Worker (importScripts) + Node CommonJS dual exports across memory_pressure, wgpu_frame_breakdown, and gpu_timer', () => {
  // Node CommonJS + globalThis parity
  assert.strictEqual(globalThis.PlayGta6MemoryPressure, mpMod);
  assert.strictEqual(globalThis.PlayGta6WgpuFrameBreakdown, fbMod);
  assert.strictEqual(globalThis.PlayGta6GpuTimer, timerMod);
  assert.ok(Object.isFrozen(mpMod));
  assert.ok(Object.isFrozen(fbMod));
  assert.ok(Object.isFrozen(timerMod));

  // Isolated classic WorkerGlobalScope VM with double importScripts (no require/module)
  const sandbox = {
    console,
    performance,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };

  assert.equal(typeof ctx.require, 'undefined');
  assert.equal(typeof ctx.module, 'undefined');

  const files = ['memory_pressure.js', 'wgpu_frame_breakdown.js', 'gpu_timer.js'];
  ctx.importScripts(...files);
  ctx.importScripts(...files); // double-load verifies strict IIFE isolation

  const result = vm.runInContext(
    `(() => {
      const mp = PlayGta6MemoryPressure.createMemoryPressureController({
        softLimitBytes: 2048,
        highLimitBytes: 3072,
        hardLimitBytes: 4096,
        maxListeners: 2,
      });
      const fb = new PlayGta6WgpuFrameBreakdown.FrameBreakdownTracker({ rollingWindowFrames: 4 });
      const tl = new PlayGta6WgpuFrameBreakdown.MemoryTimeline({ capacity: 8 });
      const timer = new PlayGta6GpuTimer.GpuPassTimer({ device: null, maxCompleteListeners: 2 });

      let seenHigh = false;
      mp.addListener((next) => { if (next === 'high') seenHigh = true; });
      mp.applyPressure('high');

      fb.beginFrame(1, 0);
      fb.recordPhase('bg', 1.0);
      fb.recordPhase('upload', 0.5);
      fb.recordPhase('encode', 2.5);
      fb.endFrame(1, 4.0);
      const compact = fb.getCompactBreakdown({});

      tl.recordSample({ tMs: 0, frame: 1, vramBytes: 1024 });

      timer.beginFrame();
      timer.beginPass('vm_render', 'render');
      timer.endPass();
      timer.endFrame();
      const summary = timer.getFrameSummary({});

      mp.destroy();
      fb.destroy();
      tl.destroy();
      timer.destroy();

      return {
        seenHigh,
        compactWorstMs: compact.worst_ms,
        compactBgMs: compact.bg_ms,
        timerMode: summary.mode,
        timerResolved: summary.resolvedFrames,
      };
    })()`,
    ctx
  );

  assert.equal(result.seenHigh, true);
  assert.equal(result.compactWorstMs, 4.0);
  assert.equal(result.compactBgMs, 1.0);
  assert.equal(result.timerMode, 'cpu');
  assert.equal(result.timerResolved, 1);
});
