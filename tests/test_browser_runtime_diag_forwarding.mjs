import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { CrashReporter } from '../web/telemetry/crash_report.js';

const require = createRequire(import.meta.url);
const loaderFaultDiagnostics = require('../web/workers/loader_fault_diagnostics.js');
const { readRuntimeDiagnostics } = loaderFaultDiagnostics;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

function makeFullWasmRuntimeDiagnosticsPayload() {
  return {
    dstorage: {
      requests_completed: 142,
      requests_failed: 2,
      requests_cancelled: 1,
      bytes_delivered: 8388608,
      file_reads: 140,
      coalesced_requests: 12,
      decompressed_requests: 35,
      submits: 19,
      live_queues: 2,
      physical_page_requests: 4,
      bcpack_requests: 11,
      bcpack_decoded: 10,
      bcpack_tables_loaded: true,
      bcpack_formats: 'BC1, BC3, BC4, BC5, BC6H, BC7',
      debug_state: 'queues=2 pending=1 last_err=0',
    },
    blocked_waits: [
      {
        thread_id: 201,
        blocked_ms: 2500.5,
        objects: [{ handle: '0x201', type: 'event' }],
      },
    ],
    blocked_sync: [
      { tid: 301, kind: 'srw_excl', key: '0x40001000', blocked_ms: 1400.2 },
    ],
    live_threads: [
      {
        thread_id: 105,
        rip: '0x141e100c0',
        rsp: '0x147000000',
        last_import: { name: 'KERNEL32.dll!SwitchToThread', seq: 9876 },
        stack_scan: ['0x141e10000'],
      },
    ],
    streaming_drain: {
      available: true,
      owner: '0x8016c0b00',
      all_sum: 7,
      all: [3, 4, 0, 0, 0],
      threads_in_drain: [105],
      pending_categories: [{ index: 4, counters: [3, 4, 0, 0, 0] }],
    },
    guest_window: {
      enabled: true,
      active_write_pins: 1,
      suspended_write_pins: 0,
      pin_waiters: 0,
      pin_wait_count: 5,
      max_pin_wait_ms: 3.25,
      current_max_pin_wait_ms: 0.0,
      suspended_pins: [],
    },
    texture_budget: {
      budget_mb: 2048,
      used_mb: 1536,
      peak_used_mb: 1792,
      pending_mb: 128,
      pending_textures: 42,
      lru_evictions: 19,
      lru_bytes_reclaimed_mb: 384,
      evictable_mb: 900,
      pinned_mb: 400,
      non_evictable_unpinned_mb: 236,
      evictable_count: 310,
      pinned_count: 14,
      non_evictable_unpinned_count: 88,
      base_cap: 1024,
      current_cap: 512,
      cap_changes: 3,
      textures_capped: 7,
      mips_dropped: 15,
      mb_not_uploaded: 64,
      textures_restored: 2,
      pressure_tier: 2,
      reclaim_active: true,
      bind_group_slots: {
        budget: 16384,
        peak_per_epoch: 1200,
        budget_overflows: 1,
        draws_dropped: 0,
      },
    },
    binding_fallbacks: {
      total: 77,
      tracked: 2,
      max_hashes: 512,
      evicted: 4,
      other: { draws: 5, dispatches: 1, reasons: { empty_slot: 6 } },
      entries: [
        {
          hash: '0xdeadbeefcafebabe',
          draws: 20,
          dispatches: 30,
          reasons: { unresolved_entry: 50 },
          undercount_max: 7,
        },
        {
          hash: '0x0000000000000111',
          draws: 10,
          dispatches: 2,
          reasons: { unresolved_entry: 9, empty_slot: 3 },
        },
      ],
      phases: [
        {
          name: 'menu',
          tracked: 1,
          draws: 20,
          dispatches: 30,
          evicted: 0,
          other: { draws: 0, dispatches: 0 },
          entries: [
            {
              hash: '0xdeadbeefcafebabe',
              draws: 20,
              dispatches: 30,
              reasons: { unresolved_entry: 50 },
            },
          ],
        },
      ],
      unresolved_reasons: {
        shader_call_clobber: 15,
        descriptor_loaded_from_cbv_or_buffer: 8,
      },
    },
    gpu_drop_table: {
      tracked: 1,
      max_hashes: 512,
      evicted: 2,
      other: { draws: 3, dispatches: 4, reasons: { no_shader_module: 7 } },
      entries: [
        {
          hash: '0x123456789abcdef0',
          draws: 40,
          dispatches: 5,
          reasons: { rect_list: 40, dropped_by_bridge: 5 },
          undercount_max: 3,
        },
      ],
      phases: [],
    },
    bridge_stats: {
      device_active: true,
      ro_pack: {
        buffers_created: 3,
        buffers_retired: 1,
        slices_allocated: 88,
        pool_wraps: 2,
        frame_resets: 45,
        live_slabs: 2,
        live_bytes: 4 * 1024 * 1024,
      },
      st_spill: {
        buffers_created: 1,
        buffers_retired: 0,
        slices_allocated: 12,
        pool_wraps: 0,
        frame_resets: 10,
        live_slabs: 1,
        live_bytes: 8 * 1024 * 1024,
      },
      rect_list_expanded: {
        pipeline_states: 5,
        draws_expanded: 42,
        draws_skipped: 3,
        draws_dropped: 1,
      },
    },
  };
}

function createMockWasmModule(jsonString, ptrOffset = 256) {
  const encoded = new TextEncoder().encode(`${jsonString}\0`);
  const heap = new Uint8Array(ptrOffset + encoded.byteLength + 128);
  heap.set(encoded, ptrOffset);
  return {
    HEAPU8: heap,
    _playgta6_runtime_diagnostics_json: () => BigInt(ptrOffset),
  };
}

test('#2419/#663 loader_fault_diagnostics.js preserves classic Web Worker + Node CommonJS dual compatibility', () => {
  const src = fs.readFileSync(
    new URL('../web/workers/loader_fault_diagnostics.js', import.meta.url),
    'utf8',
  );
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must contain zero ES module syntax');

  const sandbox = { globalThis: {}, TextDecoder };
  sandbox.self = sandbox.globalThis;
  const ctx = vm.createContext(sandbox);
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'loader_fault_diagnostics.js' });
    vm.runInContext(src, ctx, { filename: 'loader_fault_diagnostics.js' });
  });
  const api = ctx.globalThis.PlayGta6LoaderFaultDiagnostics;
  assert.ok(api);
  assert.equal(typeof api.readRuntimeDiagnostics, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const RUNTIME_DIAGNOSTICS_MAX_BYTES = 0;', ctx);
  });
});

test('#2419/#663 readRuntimeDiagnostics preserves all 4 Native-parity GPU sections verbatim and aliases bridge_stats', () => {
  const payload = makeFullWasmRuntimeDiagnosticsPayload();
  const diag = readRuntimeDiagnostics(createMockWasmModule(JSON.stringify(payload)));
  assert.ok(diag);

  // All 4 GPU sections preserved verbatim
  assert.deepEqual(diag.texture_budget, payload.texture_budget);
  assert.deepEqual(diag.binding_fallbacks, payload.binding_fallbacks);
  assert.deepEqual(diag.gpu_drop_table, payload.gpu_drop_table);
  assert.deepEqual(diag.bridge_stats, payload.bridge_stats);

  // Top-level aliases for browser_boot_diagnostics.py
  assert.deepEqual(diag.ro_pack, payload.bridge_stats.ro_pack);
  assert.deepEqual(diag.st_spill, payload.bridge_stats.st_spill);
  assert.equal(diag.rect_list.pipeline_states, 5);
  assert.equal(diag.rect_list.pipelines, 5);
  assert.equal(diag.rect_list.draws_expanded, 42);
  assert.equal(diag.rect_list.draws_skipped, 3);
  assert.equal(diag.rect_list.draws_dropped, 1);

  // Existing sections untouched
  assert.equal(diag.dstorage.bcpack_tables_loaded, true);
  assert.equal(diag.guest_window.pin_wait_count, 5);
  assert.equal(diag.live_threads.length, 1);
  assert.equal(diag.blocked_sync.length, 1);
});

test('#2419/#663 readRuntimeDiagnostics decodes large (>256 KiB) multi-phase GPU diagnostics without truncation', () => {
  const payload = makeFullWasmRuntimeDiagnosticsPayload();
  const entries = [];
  for (let i = 0; i < 32; i += 1) {
    entries.push({
      hash: `0x${i.toString(16).padStart(16, '0')}`,
      draws: 1000 - i,
      dispatches: i,
      reasons: { unresolved_entry: 1000 - i, empty_slot: i + 1 },
    });
  }
  payload.binding_fallbacks.phases = [];
  for (let p = 0; p < 80; p += 1) {
    payload.binding_fallbacks.phases.push({
      name: `phase_${p}`,
      tracked: 32,
      draws: 1000,
      dispatches: 50,
      evicted: 0,
      other: { draws: 0, dispatches: 0 },
      entries,
    });
  }
  const serialized = JSON.stringify(payload);
  assert.ok(serialized.length > 260 * 1024, `expected >260KiB payload, got ${serialized.length}`);
  assert.ok(serialized.length < 512 * 1024, `expected <512KiB payload, got ${serialized.length}`);

  const diag = readRuntimeDiagnostics(createMockWasmModule(serialized));
  assert.ok(diag, 'large runtime diagnostics JSON must decode cleanly');
  assert.equal(diag.binding_fallbacks.phases.length, 80);
  assert.deepEqual(diag.bridge_stats, payload.bridge_stats);
});

test('#2419/#663 CrashReporter preserves all Native-parity GPU sections in bootDiagnostics while redacting paths & dropping unknown keys', () => {
  const payload = makeFullWasmRuntimeDiagnosticsPayload();
  const reporter = new CrashReporter({ now: () => 1700000000000 });

  // Pass raw Wasm JSON directly (including disallowed keys + an embedded host path in a custom reason)
  const contaminated = {
    ...payload,
    binding_fallbacks: {
      ...payload.binding_fallbacks,
      unresolved_reasons: {
        ...payload.binding_fallbacks.unresolved_reasons,
        'C:\\Users\\alice\\shader.wgsl': 4,
      },
    },
    hostPath: 'C:\\Users\\alice\\GTA6',
    secretToken: 'top-secret-token',
    rawBytes: new Uint8Array([1, 2, 3, 4]),
  };

  const stored = reporter.setRuntimeDiagnostics(contaminated);
  assert.ok(stored);

  // Disallowed top-level keys dropped
  assert.equal('hostPath' in stored, false);
  assert.equal('secretToken' in stored, false);
  assert.equal('rawBytes' in stored, false);

  // Mutating returned clone must not mutate stored state
  stored.texture_budget.used_mb = 0;
  assert.equal(reporter.getRuntimeDiagnostics().texture_budget.used_mb, 1536);

  const report = reporter.buildReport();
  const rt = report.bootDiagnostics.runtimeDiagnostics;
  assert.ok(rt);

  // All 4 GPU sections preserved verbatim (except redacted host path)
  assert.deepEqual(rt.texture_budget, payload.texture_budget);
  assert.deepEqual(rt.gpu_drop_table, payload.gpu_drop_table);
  assert.deepEqual(rt.bridge_stats, payload.bridge_stats);
  assert.equal(rt.binding_fallbacks.total, 77);
  assert.equal(rt.binding_fallbacks.entries.length, 2);
  assert.equal(rt.binding_fallbacks.entries[0].hash, '0xdeadbeefcafebabe');
  assert.equal(rt.binding_fallbacks.entries[0].undercount_max, 7);
  assert.equal(rt.binding_fallbacks.phases.length, 1);
  assert.equal(rt.binding_fallbacks.unresolved_reasons.shader_call_clobber, 15);
  assert.equal(rt.binding_fallbacks.unresolved_reasons['[REDACTED_PATH]'], 4);

  // Hoisted bridge aliases present for summarize_runtime_diagnostics()
  assert.deepEqual(rt.ro_pack, payload.bridge_stats.ro_pack);
  assert.deepEqual(rt.st_spill, payload.bridge_stats.st_spill);
  assert.equal(rt.rect_list.draws_expanded, 42);
  assert.equal(rt.rect_list.draws_skipped, 3);
  assert.equal(rt.rect_list.pipelines, 5);

  // Existing OS/streaming sections preserved
  assert.equal(rt.dstorage.bcpack_tables_loaded, true);
  assert.equal(rt.dstorage.bcpack_formats, 'BC1, BC3, BC4, BC5, BC6H, BC7');
  assert.equal(rt.blocked_sync.length, 1);
  assert.equal(rt.live_threads.length, 1);
  assert.equal(rt.guest_window.pin_wait_count, 5);

  // Zero host path or secret leakage anywhere in exported JSON
  const jsonText = reporter.toJson({ pretty: false });
  assert.ok(!jsonText.includes('alice'));
  assert.ok(!jsonText.includes('top-secret-token'));
  assert.ok(!jsonText.includes('C:\\\\'));
});

test('#2419/#663 tools/browser_boot_diagnostics.py summarize_runtime_diagnostics reads forwarded payloads seamlessly', (t) => {
  const pythonBin = process.platform === 'win32' ? 'python' : 'python3';
  try {
    execFileSync(pythonBin, ['--version'], { stdio: 'ignore' });
  } catch {
    t.skip('python interpreter unavailable in PATH');
    return;
  }

  const payload = makeFullWasmRuntimeDiagnosticsPayload();
  const fromWorker = readRuntimeDiagnostics(createMockWasmModule(JSON.stringify(payload)));

  const reporter = new CrashReporter({ now: () => 1700000000000 });
  reporter.setRuntimeDiagnostics(fromWorker);
  const crashReport = reporter.buildReport();

  const pyScript = [
    'import json, sys',
    `sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'tools'))})`,
    'import browser_boot_diagnostics as bbd',
    'data = json.loads(sys.stdin.read())',
    'out = {',
    '  "from_boot_state": bbd.summarize_runtime_diagnostics(data["boot_state_payload"]),',
    '  "from_crash_report": bbd.summarize_runtime_diagnostics(data["crash_report"]),',
    '}',
    'out["digest"] = bbd.format_runtime_diagnostics_digest(out["from_crash_report"])',
    'print(json.dumps(out))',
  ].join('\n');

  const stdout = execFileSync(pythonBin, ['-c', pyScript], {
    input: JSON.stringify({
      boot_state_payload: { bootState: { runtimeDiagnostics: fromWorker } },
      crash_report: crashReport,
    }),
    encoding: 'utf8',
  });

  const result = JSON.parse(stdout);
  for (const label of ['from_boot_state', 'from_crash_report']) {
    const s = result[label];
    assert.ok(s, `${label} summary must not be null`);
    assert.equal(s.texture_budget.budget_mb, 2048);
    assert.equal(s.texture_budget.used_mb, 1536);
    assert.equal(s.texture_budget.lru_evictions, 19);
    assert.equal(s.texture_budget.non_evictable_unpinned_mb, 236);
    assert.equal(s.binding_fallbacks.tracked, 2);
    assert.equal(s.binding_fallbacks.total_draws, 35);
    assert.equal(s.binding_fallbacks.total_dispatches, 33);
    assert.equal(s.binding_fallbacks.unresolved_reasons.shader_call_clobber, 15);
    assert.equal(s.binding_fallbacks.unresolved_reasons.descriptor_loaded_from_cbv_or_buffer, 8);
    assert.equal(s.gpu_drop_table.tracked, 1);
    assert.equal(s.gpu_drop_table.total_draws, 43);
    assert.equal(s.gpu_drop_table.total_dispatches, 9);
    assert.equal(s.gpu_drop_table.top_entries[0].hash, '0x123456789abcdef0');
    assert.equal(s.ro_pack.slices_allocated, 88);
    assert.equal(s.ro_pack.live_mb, 4);
    assert.equal(s.st_spill.slices_allocated, 12);
    assert.equal(s.st_spill.live_mb, 8);
    assert.equal(s.rect_list.expanded, 42);
    assert.equal(s.rect_list.skipped, 3);
    assert.equal(s.rect_list.pipelines, 5);
    assert.equal(s.dstorage.requests_completed, 142);
    assert.equal(s.guest_window.pin_wait_count, 5);
    assert.equal(s.blocked_sync.total, 1);
    assert.equal(s.live_threads.total, 1);
  }

  const digestText = result.digest.join('\n');
  assert.ok(digestText.includes('texture_budget: used=1536.0/2048.0MB'));
  assert.ok(digestText.includes('binding_fallbacks: tracked=2, evicted=4'));
  assert.ok(digestText.includes('shader_call_clobber=15'));
  assert.ok(digestText.includes('gpu_drop_table: tracked=1, evicted=2, dropped=52'));
  assert.ok(digestText.includes('ro_pack: slices=88, live_slabs=2, live_mb=4.00'));
  assert.ok(digestText.includes('st_spill: slices=12, live_slabs=1, live_mb=8.00'));
  assert.ok(digestText.includes('rect_list: expanded=42, skipped=3, indirect_skipped=0, pipelines=5'));
});
