import test from 'node:test';
import assert from 'node:assert/strict';
import { probePassed } from '../tools/browser_perf/check_shader_cache_lifetime.cjs';

function passingResult() {
  return {
    before: { values: [3, 4, 5, 6] }, after: { values: [5, 6, 7, 8] },
    upload: { mismatch: 0 }, error: null, deviceLost: false,
    replacementOldStampCount: 0, staleReferencedPackBytes: 0,
    clearStampCount: 0, clearReferencedPackBytes: 0,
  };
}

test('shader cache probe rejects each stale reference and missing measurement', () => {
  assert.equal(probePassed(passingResult()), true);
  for (const key of ['replacementOldStampCount', 'staleReferencedPackBytes', 'clearStampCount', 'clearReferencedPackBytes']) {
    assert.equal(probePassed({ ...passingResult(), [key]: 1 }), false, key);
    const missing = passingResult();
    delete missing[key];
    assert.equal(probePassed(missing), false, `missing ${key}`);
  }
});

test('shader cache probe rejects incorrect GPU output and errors', () => {
  for (const change of [
    { before: { values: [0] } }, { after: { values: [0] } },
    { upload: { mismatch: 1 } }, { error: 'validation' },
    { deviceLost: true }, { exception: 'failure' },
  ]) assert.equal(probePassed({ ...passingResult(), ...change }), false);
  assert.equal(probePassed(null), false);
});
