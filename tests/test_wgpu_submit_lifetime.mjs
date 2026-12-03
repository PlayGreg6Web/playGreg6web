import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const lifetime = require('../web/workers/wgpu_submit_lifetime.js');
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');

const { SubmitLifetimeGuard, ensureSubmitLifetimeGuard, flushSubmitLifetimeGuard, callerTag } = lifetime;

// A GPUTexture stand-in whose prototype destroy() the guard patches, plus a queue that rejects a
// submit referencing a destroyed texture exactly like Dawn ("Destroyed texture used in a submit").
function createFakeGpu() {
  class FakeTexture {
    constructor(name) {
      this.name = name;
      this.label = '';
      this.destroyed = false;
    }
    destroy() {
      this.destroyed = true;
    }
  }
  const submitErrors = [];
  const queue = {
    submit(cmdBufs) {
      for (const cb of cmdBufs) {
        for (const tex of cb.textures) {
          if (tex.destroyed) submitErrors.push(`Destroyed texture ${tex.name} used in a submit`);
        }
      }
    },
  };
  return { FakeTexture, queue, submitErrors };
}

test('destroy while work is pending is held back until the guard flushes idle', () => {
  const { FakeTexture } = createFakeGpu();
  let pending = true;
  const guard = new SubmitLifetimeGuard(() => pending);
  assert.equal(guard.install(FakeTexture.prototype), true);
  try {
    const tex = new FakeTexture('a');
    tex.destroy();
    tex.destroy(); // a second destroy of a held-back texture is a no-op
    assert.equal(tex.destroyed, false);
    assert.equal(guard.pendingCount, 1);
    assert.equal(guard.flushIfIdle(), 0, 'no flush while unsubmitted work remains');
    assert.equal(tex.destroyed, false);

    pending = false;
    assert.equal(guard.flushIfIdle(), 1);
    assert.equal(tex.destroyed, true);
    assert.equal(tex.label, lifetime.LABEL_DESTROYED_DEFERRED);

    const idle = new FakeTexture('b');
    idle.destroy();
    assert.equal(idle.destroyed, true, 'idle destroys are immediate');
    assert.equal(idle.label, lifetime.LABEL_DESTROYED);

    const s = guard.getStats();
    assert.equal(s.deferred, 1);
    assert.equal(s.deferredDestroyed, 1);
    assert.equal(s.immediate, 1);
    assert.equal(s.pending, 0);
    assert.ok(s.topDeferCallers.length >= 1);
  } finally {
    guard.detach();
  }
});

test('mid-frame destroy no longer invalidates the frame submit (async-flush race)', async () => {
  const { FakeTexture, queue, submitErrors } = createFakeGpu();
  const processor = { _pendingEncoder: null, _passCommands: [], _presentState: { encoder: null } };
  const guard = ensureSubmitLifetimeGuard(processor, FakeTexture.prototype);
  assert.ok(guard);
  try {
    const streamed = new FakeTexture('streamed');
    // The frame records a pass whose bind group references the texture ...
    processor._passCommands.push({ textures: [streamed] });
    // ... then a retire path destroys it on an onSubmittedWorkDone() fence taken before Present.
    const earlyFence = Promise.resolve();
    await earlyFence.then(() => streamed.destroy());
    assert.equal(streamed.destroyed, false);

    // Present: encode + submit the recorded passes, then reset the frame state.
    processor._presentState.encoder = {};
    queue.submit([{ textures: processor._passCommands.flatMap((c) => c.textures) }]);
    processor._presentState.encoder = null;
    processor._passCommands.length = 0;
    assert.equal(flushSubmitLifetimeGuard(processor), 1);

    assert.deepEqual(submitErrors, []);
    assert.equal(streamed.destroyed, true);
  } finally {
    guard.detach();
  }
});

test('pending upload encoder and device loss gate the flush', () => {
  const { FakeTexture } = createFakeGpu();
  const processor = { _pendingEncoder: {}, _passCommands: [], _presentState: { encoder: null } };
  const guard = ensureSubmitLifetimeGuard(processor, FakeTexture.prototype);
  try {
    const tex = new FakeTexture('upload-dst');
    tex.destroy();
    assert.equal(flushSubmitLifetimeGuard(processor), 0);
    assert.equal(tex.destroyed, false);
    processor._deviceLost = true; // nothing will be submitted on a lost device
    assert.equal(flushSubmitLifetimeGuard(processor), 1);
    assert.equal(tex.destroyed, true);
    assert.equal(ensureSubmitLifetimeGuard(processor, FakeTexture.prototype), guard, 'install is idempotent');
  } finally {
    guard.detach();
  }
  const after = new FakeTexture('after-detach');
  after.destroy();
  assert.equal(after.destroyed, true, 'a detached guard forwards destroys unchanged');
  assert.equal(after.label, '');
});

test('WgpuPassDispatch.resetFrameState flushes held-back destroys after the frame', () => {
  const { FakeTexture } = createFakeGpu();
  const processor = {
    _pendingEncoder: null,
    _passCommands: [{}],
    _presentState: { encoder: null },
    _clearPassCommands() {
      this._passCommands.length = 0;
    },
    _resetPerFrameDrawCounters() {},
  };
  const guard = ensureSubmitLifetimeGuard(processor, FakeTexture.prototype);
  try {
    const tex = new FakeTexture('rt');
    tex.destroy();
    assert.equal(tex.destroyed, false);
    WgpuPassDispatch.prototype.resetFrameState.call({}, processor);
    assert.equal(tex.destroyed, true);
  } finally {
    guard.detach();
  }
});

test('callerTag keeps only a function name and file basename', () => {
  const stack = [
    'Error',
    '    at SubmitLifetimeGuard._noteCaller (http://127.0.0.1:1/dist/workers/wgpu_submit_lifetime.js:10:5)',
    '    at finalize (http://127.0.0.1:1/dist/workers/wgpu_resource_ops.js:2640:19)',
  ].join('\n');
  assert.equal(callerTag(stack), 'finalize@wgpu_resource_ops.js:2640');
  assert.equal(callerTag('Error\n    at C:\\x\\y\\file.js:3:1'), '<anon>@file.js:3');
  assert.equal(callerTag(undefined), 'unknown');
});
