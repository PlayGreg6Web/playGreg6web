// Stall poller for the runtime's per-thread state table (runtime/os/thread_state_table.h, #2419).
// Runs on the page, which never blocks on the runtime: every 2 s it reads the table straight from the
// shared wasm memory, plus the GPU packet ring header and the read-back counters, and logs a compact
// `[state-poll]` line (every 10 s, every poll while the coordinator's heartbeat is stale) and one
// `[state-poll-stack]` line per long futex wait. The coordinator only posts the table address once
// (`thread-state-table`); nothing here calls into the runtime or depends on a runtime thread.
// Pure ES module (browser page + Node tests).

export const THREAD_STATE_MAGIC = 0x54364750; // 'PG6T'
export const THREAD_STATE_HEADER_BYTES = 128;
export const THREAD_STATE_NAMES = Object.freeze(['free', 'running', 'wait', 'gpu_wait', 'gpu_submit', 'host_io']);
export const THREAD_STATE_TABLE_MESSAGE_TYPE = 'thread-state-table';
export const COORDINATOR_ACTIVITY_NAMES = Object.freeze(['idle', 'runtime_diagnostics']);
export const STATE_POLL_PREFIX = '[state-poll]';
export const STATE_POLL_STACK_PREFIX = '[state-poll-stack]';
export const DEFAULT_POLL_INTERVAL_MS = 2000;
export const DEFAULT_LOG_INTERVAL_MS = 10000;
export const STALE_HEARTBEAT_MS = 3000;
export const LONG_FUTEX_WAIT_MS = 10000;
export const MAX_SNAPSHOTS = 8;
const MAX_STACK_LINES_PER_POLL = 24;
const MAX_STACK_CHARS = 1024;
const FLAG_MAIN_RUNTIME_THREAD = 1;
const FLAG_STACK_VALID = 2;
const GPU_RING_HDR_CAPACITY = 2, GPU_RING_HDR_RESERVED0 = 3, GPU_RING_HDR_WRITE_POS = 4, GPU_RING_HDR_READ_POS = 5;
const GPU_RING_FLAG_SHUTDOWN = 1;

const hex = (v) => (v ? '0x' + v.toString(16) : '0');
const age = (now, t) => (t > 0 && Number.isFinite(t) ? Math.max(0, Math.round(now - t)) : null);

function readCString(u8, start, cap) {
  let s = '';
  for (let i = 0; i < cap; i += 1) {
    const c = u8[start + i];
    if (c === 0) break;
    s += String.fromCharCode(c);
  }
  return s;
}

// One line without quotes or backslashes, so the logged JSON survives the boot runner's path scrubbing.
function oneLine(stack) {
  return stack.replace(/\s*\n\s*/g, ' | ').replace(/["\\]/g, "'");
}

function toPtr(v) {
  const n = typeof v === 'bigint' ? Number(v) : v;
  return Number.isSafeInteger(n) && n > 0 ? n : 0;
}

/** Decodes the GPU packet ring header (web/workers/gpu_ring.js layout) or null. */
export function decodeGpuRing(sab) {
  if (!sab || typeof sab.byteLength !== 'number' || sab.byteLength < 64) return null;
  const u32 = new Uint32Array(sab, 0, 16);
  const cap = Atomics.load(u32, GPU_RING_HDR_CAPACITY);
  const w = Atomics.load(u32, GPU_RING_HDR_WRITE_POS);
  const r = Atomics.load(u32, GPU_RING_HDR_READ_POS);
  const used = (w - r) >>> 0;
  return {
    cap,
    w,
    r,
    used: used > cap ? cap : used,
    shutdown: (Atomics.load(u32, GPU_RING_HDR_RESERVED0) & GPU_RING_FLAG_SHUTDOWN) !== 0,
  };
}

/**
 * Decodes the table at `ptr` in `buffer` (the wasm memory's SharedArrayBuffer). Rows are read
 * without locks, so a row being rewritten can be torn; a poll two seconds later is consistent.
 * Returns null when the table is not there (wrong address or not initialized yet).
 */
export function decodeThreadStateTable(buffer, ptr, nowMs) {
  const base = toPtr(ptr);
  if (!buffer || !base || base + THREAD_STATE_HEADER_BYTES > buffer.byteLength) return null;
  const hdr = new DataView(buffer, base, THREAD_STATE_HEADER_BYTES);
  if (hdr.getUint32(0, true) !== THREAD_STATE_MAGIC) return null;
  const slotCount = hdr.getUint32(8, true);
  const slotBytes = hdr.getUint32(12, true);
  const stackBytes = hdr.getUint32(16, true);
  const used = Math.min(hdr.getUint32(20, true), slotCount);
  const tableBytes = THREAD_STATE_HEADER_BYTES + slotCount * slotBytes;
  if (base + tableBytes > buffer.byteLength) return null;
  // Views over the table only (the guest pool makes the whole memory larger than one view should be).
  const dv = new DataView(buffer, base, tableBytes);
  const u8 = new Uint8Array(buffer, base, tableBytes);
  const heartbeat = dv.getFloat64(32, true);
  const activity = dv.getUint32(40, true);
  const activitySince = dv.getFloat64(48, true);
  const rbIssued = Number(dv.getBigUint64(56, true));
  const rbDoneAddr = toPtr(dv.getBigUint64(64, true));
  let rbDone = null;
  if (rbDoneAddr && rbDoneAddr + 4 <= buffer.byteLength && rbDoneAddr % 4 === 0) {
    rbDone = Atomics.load(new Uint32Array(buffer, rbDoneAddr, 1), 0);
  }
  const threads = [];
  for (let i = 0; i < used; i += 1) {
    const b = THREAD_STATE_HEADER_BYTES + i * slotBytes;
    if (dv.getUint32(b, true) === 0) continue;
    const state = dv.getUint32(b + 4, true);
    const flags = dv.getUint32(b + 12, true);
    const futex = Number(dv.getBigUint64(b + 48, true));
    threads.push({
      slot: i,
      guestTid: dv.getUint32(b + 8, true),
      name: readCString(u8, b + 96, 32),
      main: (flags & FLAG_MAIN_RUNTIME_THREAD) !== 0,
      state: THREAD_STATE_NAMES[state] || `state${state}`,
      kind: readCString(u8, b + 80, 16),
      object: Number(dv.getBigUint64(b + 16, true)),
      caller: Number(dv.getBigUint64(b + 24, true)),
      stateMs: age(nowMs, dv.getFloat64(b + 32, true)),
      progressMs: age(nowMs, dv.getFloat64(b + 40, true)),
      futex,
      futexSince: futex ? dv.getFloat64(b + 56, true) : 0,
      futexMs: futex ? age(nowMs, dv.getFloat64(b + 56, true)) : null,
      entry: Number(dv.getBigUint64(b + 64, true)),
      transitions: dv.getUint32(b + 72, true),
      futexWaits: dv.getUint32(b + 76, true),
      stack: futex && (flags & FLAG_STACK_VALID) !== 0 ? oneLine(readCString(u8, b + 128, Math.min(stackBytes, MAX_STACK_CHARS))) : '',
    });
  }
  return {
    t: nowMs,
    coordinator: {
      heartbeatMs: age(nowMs, heartbeat),
      activity: COORDINATOR_ACTIVITY_NAMES[activity] || `activity${activity}`,
      activityMs: activity ? age(nowMs, activitySince) : null,
    },
    readback: { issued: rbIssued, done: rbDone, pending: rbDone === null ? null : Math.max(0, rbIssued - rbDone) },
    overflow: dv.getUint32(24, true),
    threads,
  };
}

/** One compact row per thread that is parked, in a futex wait, or not running. */
export function compactThreads(threads) {
  const rows = [];
  for (const t of threads) {
    if (t.state === 'running' && !t.futex) continue;
    rows.push([
      t.slot,
      t.guestTid,
      t.name || (t.main ? 'main' : ''),
      t.kind ? `${t.state}:${t.kind}` : t.state,
      hex(t.object),
      hex(t.caller),
      t.stateMs,
      t.futex ? hex(t.futex) : 0,
      t.futexMs,
      t.progressMs,
    ]);
  }
  return rows;
}

/** The `[state-poll]` line payload (rows: [slot, guestTid, name, state, object, caller, stateMs, futex, futexMs, progressMs]). */
export function formatSnapshot(snap, ring, stalled) {
  let running = 0;
  for (const t of snap.threads) if (t.state === 'running' && !t.futex) running += 1;
  return {
    stalled,
    coordinator: snap.coordinator,
    ring,
    readback: snap.readback,
    threadCount: snap.threads.length,
    running,
    overflow: snap.overflow,
    rows: compactThreads(snap.threads),
  };
}

/**
 * Polls the table every `intervalMs`. Options: buffer, ptr, gpuRingSab, log, now, setIntervalFn,
 * clearIntervalFn, intervalMs, logIntervalMs.
 */
export function createThreadStatePoller(options = {}) {
  const log = typeof options.log === 'function' ? options.log : (line) => console.log(line);
  const now = typeof options.now === 'function' ? options.now : Date.now;
  const intervalMs = options.intervalMs > 0 ? options.intervalMs : DEFAULT_POLL_INTERVAL_MS;
  const logIntervalMs = options.logIntervalMs > 0 ? options.logIntervalMs : DEFAULT_LOG_INTERVAL_MS;
  const setIntervalFn = options.setIntervalFn || (typeof setInterval === 'function' ? setInterval : null);
  const clearIntervalFn = options.clearIntervalFn || (typeof clearInterval === 'function' ? clearInterval : null);
  let buffer = options.buffer || null;
  let ptr = toPtr(options.ptr);
  let gpuRingSab = options.gpuRingSab || null;
  let timer = null;
  let lastLogAt = -Infinity;
  let wasStalled = false;
  const snapshots = [];
  const stackSeen = new Set();
  const stacks = new Map(); // slot -> latest long-wait stack record

  function poll() {
    const t = now();
    const snap = decodeThreadStateTable(buffer, ptr, t);
    if (!snap) return null;
    const ring = decodeGpuRing(gpuRingSab);
    const hb = snap.coordinator.heartbeatMs;
    const stalled = hb !== null && hb >= STALE_HEARTBEAT_MS;
    const line = formatSnapshot(snap, ring, stalled);
    line.t = t;
    snapshots.push(line);
    if (snapshots.length > MAX_SNAPSHOTS) snapshots.shift();
    if (stalled || wasStalled !== stalled || t - lastLogAt >= logIntervalMs) {
      lastLogAt = t;
      try { log(`${STATE_POLL_PREFIX} ${JSON.stringify(line)}`); } catch {}
    }
    wasStalled = stalled;
    let stackLines = 0;
    for (const th of snap.threads) {
      if (!th.stack || th.futexMs === null) continue;
      if (!stalled && th.futexMs < LONG_FUTEX_WAIT_MS) continue;
      const key = `${th.slot}:${th.futexSince}`;
      const rec = { slot: th.slot, guestTid: th.guestTid, name: th.name, main: th.main, state: th.state, kind: th.kind, futex: hex(th.futex), futexMs: th.futexMs, stack: th.stack };
      stacks.set(th.slot, rec);
      if (stackSeen.has(key) || stackLines >= MAX_STACK_LINES_PER_POLL) continue;
      stackSeen.add(key);
      stackLines += 1;
      try { log(`${STATE_POLL_STACK_PREFIX} ${JSON.stringify(rec)}`); } catch {}
    }
    if (stackSeen.size > 4096) stackSeen.clear();
    return line;
  }

  return {
    poll,
    start() {
      if (timer === null && setIntervalFn) timer = setIntervalFn(poll, intervalMs);
      return this;
    },
    stop() {
      if (timer !== null && clearIntervalFn) clearIntervalFn(timer);
      timer = null;
    },
    update(next) {
      if (next.buffer) buffer = next.buffer;
      if (next.ptr) ptr = toPtr(next.ptr);
      if (next.gpuRingSab) gpuRingSab = next.gpuRingSab;
    },
    getState() {
      return { snapshots: snapshots.slice(), stacks: Array.from(stacks.values()) };
    },
  };
}

/**
 * Handles the coordinator's `thread-state-table` message: starts (or re-targets) the page's poller and
 * exposes its last snapshots as `globalObj.__playgta6ThreadStatePoll` for the boot runner's probe.
 */
export function startThreadStatePoller(message, globalObj = globalThis) {
  if (!message || message.type !== THREAD_STATE_TABLE_MESSAGE_TYPE || !message.buffer) return null;
  const existing = globalObj.__playgta6ThreadStatePoller;
  if (existing) {
    existing.update(message);
    return existing;
  }
  const poller = createThreadStatePoller(message).start();
  globalObj.__playgta6ThreadStatePoller = poller;
  Object.defineProperty(globalObj, '__playgta6ThreadStatePoll', {
    configurable: true,
    get: () => poller.getState(),
  });
  return poller;
}
