// WgpuReplayShadows: a buffer evicted for the total budget stops being shadowed instead of
// re-creating (and evicting another) shadow on every write.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuReplayShadows } = require('../web/workers/wgpu_replay_shadows.js');

function makeShadows(maxTotalBytes, warnings) {
  return new WgpuReplayShadows({
    maxEntryBytes: 1024,
    maxTotalBytes,
    warn: (msg) => warnings.push(msg),
  });
}

test('working set over budget: evicted buffers become unshadowed, no realloc per write', () => {
  const warnings = [];
  const shadows = makeShadows(4 * 256, warnings);
  const src = new Uint8Array(16);

  // 16 buffers of 256 B, budget fits 4. Round-robin writes, 10 rounds.
  for (let round = 0; round < 10; round += 1) {
    for (let id = 1; id <= 16; id += 1) {
      src.fill((round * 16 + id) & 0xff);
      shadows.recordWrite(id, round * 16, src, 256);
    }
  }

  const stats = shadows.getStats();
  assert.equal(stats.reallocs, 16, 'one allocation per buffer, not per write');
  assert.equal(stats.evictions, 12);
  assert.equal(stats.budgetUnshadowed, 12);
  assert.equal(stats.unshadowedCount, 12);
  assert.equal(stats.unshadowedWritesSkipped, 9 * 12);
  assert.equal(stats.count, 4);
  assert.equal(stats.totalBytes, 1024);
  assert.deepEqual(Array.from(shadows.keys()), [13, 14, 15, 16]);
  for (let id = 1; id <= 12; id += 1) {
    assert.equal(shadows.isUnshadowed(id), true);
    assert.equal(shadows.has(id), false);
  }
  assert.equal(warnings.length, 1, 'budget unshadow is logged once');

  // Shadowed buffers still hold every write, so recovery restores them exactly.
  const data = shadows.get(16).data;
  for (let round = 0; round < 10; round += 1) {
    assert.equal(data[round * 16], (round * 16 + 16) & 0xff);
  }
  assert.equal(shadows.get(16).dirtyEnd, 9 * 16 + 16);
});

test('recordWriteView skips unshadowed buffers too', () => {
  const shadows = makeShadows(512, []);
  const raw = new ArrayBuffer(64);
  assert.equal(shadows.recordWriteView(1, 0, 256, raw, 0, 16), true);
  assert.equal(shadows.recordWriteView(2, 0, 256, raw, 0, 16), true);
  assert.equal(shadows.recordWriteView(3, 0, 256, raw, 0, 16), true);
  assert.equal(shadows.isUnshadowed(1), true);
  assert.equal(shadows.recordWriteView(1, 0, 256, raw, 0, 16), false);
  assert.equal(shadows.has(1), false);
  assert.equal(shadows.getStats().reallocs, 3);
  assert.equal(shadows.getStats().unshadowedWritesSkipped, 1);
});

test('destroy, buffer re-create and device-loss clear give a buffer ID a fresh shadow', () => {
  const shadows = makeShadows(512, []);
  const src = new Uint8Array(16).fill(7);
  shadows.recordWrite(1, 0, src, 256);
  shadows.recordWrite(2, 0, src, 256);
  shadows.recordWrite(3, 0, src, 256);
  shadows.recordWrite(4, 0, src, 256);
  assert.equal(shadows.isUnshadowed(1), true);
  assert.equal(shadows.isUnshadowed(2), true);

  // Destroying buffer 1 frees its ID; a later buffer with that ID is shadowed again.
  shadows.delete(1);
  assert.equal(shadows.isUnshadowed(1), false);
  // recordCreateBuffer for a reused ID also clears the mark.
  shadows.recordCreateBuffer(2, 0x0008 | 0x0020, 256);
  assert.equal(shadows.isUnshadowed(2), false);

  shadows.recordWrite(5, 0, src, 256);
  shadows.recordWrite(6, 0, src, 256);
  assert.equal(shadows.isUnshadowed(3), true);

  // Device-loss reset clears all marks; stats survive unless resetStats is asked for.
  shadows.reset();
  assert.equal(shadows.getStats().unshadowedCount, 0);
  assert.ok(shadows.getStats().budgetUnshadowed > 0);
  assert.equal(shadows.recordWrite(3, 0, src, 256), true);
  shadows.reset({ resetStats: true });
  const stats = shadows.getStats();
  assert.equal(stats.budgetUnshadowed, 0);
  assert.equal(stats.unshadowedWritesSkipped, 0);
  assert.equal(stats.reallocs, 0);
});

test('memory-pressure trims do not unshadow buffers', () => {
  const shadows = makeShadows(1024, []);
  const src = new Uint8Array(16);
  shadows.recordWrite(1, 0, src, 256);
  shadows.recordWrite(2, 0, src, 256);
  shadows.trimToBytes(0);
  assert.equal(shadows.isUnshadowed(1), false);
  assert.equal(shadows.recordWrite(1, 0, src, 256), true);
  assert.equal(shadows.getStats().budgetUnshadowed, 0);
});
