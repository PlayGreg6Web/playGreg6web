import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const loaderPath = path.join(here, '..', 'web', 'loader.js');

function overflowStack(frames) {
  const lines = ['RangeError: Maximum call stack size exceeded'];
  for (let i = 0; i < frames; i += 1) {
    lines.push(`    at sub_${i % 3} (wasm://wasm/guest_part_0-0001:wasm-function[${i % 3}]:0x${(i % 3).toString(16)})`);
  }
  return lines.join('\n');
}

test('#2419 loader raises Error.stackTraceLimit before the em-pthread early return', () => {
  const src = fs.readFileSync(loaderPath, 'utf8');
  const setAt = src.indexOf('Error.stackTraceLimit = 200');
  const pthreadReturnAt = src.indexOf('if (isEmscriptenPthreadWorker(initialWorkerScope)');
  assert.ok(setAt > 0, 'loader.js must raise Error.stackTraceLimit');
  assert.ok(pthreadReturnAt > setAt, 'the limit must be set before pthread workers return early');
  const prev = Error.stackTraceLimit;
  Error.stackTraceLimit = 10;
  try {
    delete require.cache[require.resolve(loaderPath)];
    require(loaderPath);
    assert.ok(Error.stackTraceLimit >= 200, `stackTraceLimit=${Error.stackTraceLimit}`);
  } finally {
    Error.stackTraceLimit = prev;
  }
});

test('#2419 formatPthreadWorkerErrorEvent keeps up to 200 frames for a stack overflow (bounded)', () => {
  const { formatPthreadWorkerErrorEvent } = require('../web/workers/loader_wasm_imports.js');
  const err = new RangeError('Maximum call stack size exceeded');
  err.stack = overflowStack(250);
  const out = formatPthreadWorkerErrorEvent({ reason: err }, 'em-pthread-7');
  const frames = out.stack.split(' <- ');
  assert.equal(frames.length, 200);
  assert.ok(out.stack.length <= 32000);
  assert.ok(out.formatted.includes('Maximum call stack size exceeded'));

  // Other errors still cap at 6 frames.
  const other = new RangeError('Array buffer allocation failed');
  other.stack = overflowStack(20).replace('Maximum call stack size exceeded', 'Array buffer allocation failed');
  assert.equal(formatPthreadWorkerErrorEvent(other, 'em-pthread-7').stack.split(' <- ').length, 6);
});
