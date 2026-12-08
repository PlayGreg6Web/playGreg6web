// #2419: a blocking read-back recorded mid-frame goes out in its own early submit. During frame
// replay the copy ends the open chunk (submit up to and including the copy) and its mapAsync starts
// right then, before the rest of the frame is encoded and submitted; also with ?submitBatch=K.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installIfEnabled: installSubmitBatch } = require('../web/workers/gpu_submit_batch.js');

const NON_BLOCKING_FLAG = 1;

function packet(opcode, payload = new Uint8Array(0), flags = 0) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload.buffer);
  const out = new Uint8Array(8 + bytes.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, flags, true);
  dv.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function concat(chunks) {
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.byteLength, 0));
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function u32s(...vals) {
  const v = new DataView(new ArrayBuffer(4 * vals.length));
  vals.forEach((x, i) => v.setUint32(4 * i, x, true));
  return v;
}

const setPipeline = (id) => packet(OPCODES.SET_PIPELINE, u32s(id));
const draw = (vc) => packet(OPCODES.DRAW, u32s(vc, 1, 0, 0));
const present = () => packet(OPCODES.PRESENT);

function readback(seq, bufferId, { nonBlocking = false } = {}) {
  const v = new DataView(new ArrayBuffer(40));
  v.setUint32(0, seq, true);
  v.setUint32(4, bufferId, true);
  v.setBigUint64(8, 0n, true);
  v.setBigUint64(16, 4n, true);
  v.setBigUint64(24, BigInt(256 + 16 * seq), true);
  v.setBigUint64(32, BigInt(64 + 4 * seq), true);
  return packet(OPCODES.READBACK_BUFFER, v, nonBlocking ? NON_BLOCKING_FLAG : 0);
}

// Logs draws, copies, submits and mapAsync calls in one ordered list.
function mockGpu() {
  const ops = [];
  const pendingMaps = [];
  let submits = 0;
  const device = {
    createBuffer(desc) {
      const b = {
        size: desc.size,
        usage: desc.usage,
        contents: new Uint8Array(desc.size),
        destroyed: false,
        mapAsync() {
          ops.push({ op: 'mapAsync' });
          return new Promise((resolve) => pendingMaps.push(resolve));
        },
        getMappedRange() {
          return b.contents.slice().buffer;
        },
        unmap() {},
        destroy() {
          b.destroyed = true;
        },
      };
      return b;
    },
    createCommandEncoder() {
      const pass = {
        setPipeline(p) {
          ops.push({ op: 'setPipeline', id: p.id });
        },
        setVertexBuffer() {},
        setIndexBuffer() {},
        setBindGroup() {},
        draw(vc) {
          ops.push({ op: 'draw', vc });
        },
        end() {},
      };
      return {
        beginRenderPass: () => pass,
        beginComputePass: () => pass,
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          ops.push({ op: 'copy' });
          dst.contents.set(src.contents.subarray(srcOffset, srcOffset + size), dstOffset);
        },
        finish: () => ({ finished: true }),
      };
    },
    queue: {
      submit(buffers) {
        submits += 1;
        ops.push({ op: 'submit', n: buffers.length });
      },
      writeBuffer() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  const ctx = {
    getCurrentTexture: () => ({ width: 64, height: 64, createView: () => ({}) }),
  };
  return { device, ctx, ops, getSubmits: () => submits, resolveMaps: () => pendingMaps.splice(0).forEach((r) => r()) };
}

function makeProcessor(gpu) {
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableStagingPool: false,
    enableUniformRing: false,
    enablePassTimer: false,
    enableRtPool: false,
    enableResourceReplay: false,
  });
  processor.attachGuestMemory(new SharedArrayBuffer(4096));
  for (const id of [10, 20, 30]) processor.pipelines.set(id, { id });
  for (const id of [5, 6]) {
    const b = gpu.device.createBuffer({ size: 64, usage: 0 });
    b.contents.set([id, id, id, id], 0);
    processor.buffers.set(id, b);
  }
  return processor;
}

/** Ops logged up to the first submit that follows the first copy, and everything after it. */
function splitAtCopySubmit(ops) {
  const copyIdx = ops.findIndex((e) => e.op === 'copy');
  assert.ok(copyIdx >= 0, 'the read-back copy was recorded');
  const submitIdx = ops.findIndex((e, i) => i > copyIdx && e.op === 'submit');
  assert.ok(submitIdx > copyIdx, 'the copy was submitted');
  return { copyIdx, submitIdx, before: ops.slice(0, submitIdx + 1), after: ops.slice(submitIdx + 1) };
}

test('a blocking read-back inside a frame ends its own submit; mapAsync starts before later work', () => {
  const gpu = mockGpu();
  const processor = makeProcessor(gpu);
  processor.executeCommandBuffer(
    concat([setPipeline(10), draw(3), readback(1, 5), setPipeline(20), draw(6), setPipeline(30), draw(9), present()])
  );

  const { copyIdx, submitIdx, after } = splitAtCopySubmit(gpu.ops);
  // Nothing is encoded between the copy and the submit that carries it.
  assert.equal(submitIdx, copyIdx + 1);
  // The map starts right after that submit, ahead of every later draw and the frame's last submit.
  assert.deepEqual(after[0], { op: 'mapAsync' });
  assert.deepEqual(
    after.filter((e) => e.op === 'draw').map((e) => e.vc),
    [6, 9]
  );
  assert.equal(after[after.length - 1].op, 'submit');
  assert.equal(processor.frameCount, 1);
  assert.equal(processor._earlyReadbackSubmits, 1);
  assert.equal(processor._validationErrorCount, 0);
});

test('the read-back result reaches guest memory once the early map resolves', async () => {
  const gpu = mockGpu();
  const processor = makeProcessor(gpu);
  processor.executeCommandBuffer(concat([draw(3), readback(1, 5), draw(6), present()]));
  gpu.resolveMaps();
  await new Promise((r) => setTimeout(r, 0));
  const mem = processor._guestMemory;
  assert.deepEqual([...new Uint8Array(mem, 256 + 16, 4)], [5, 5, 5, 5]);
  assert.equal(Atomics.load(new Uint32Array(mem, 64 + 4, 1), 0), 1);
  assert.equal(processor.readbackStats.delivered, 1);
});

test('back-to-back read-backs share one cut; a non-blocking read-back alone does not cut', () => {
  const gpu = mockGpu();
  const processor = makeProcessor(gpu);
  processor.executeCommandBuffer(
    concat([draw(3), readback(1, 5), readback(2, 6, { nonBlocking: true }), draw(6), present()])
  );
  const copies = gpu.ops.map((e, i) => (e.op === 'copy' ? i : -1)).filter((i) => i >= 0);
  assert.equal(copies.length, 2);
  assert.equal(gpu.ops[copies[1] + 1].op, 'submit');
  assert.equal(gpu.ops[copies[1] - 1].op, 'copy');
  assert.equal(processor._earlyReadbackSubmits, 1);

  const gpu2 = mockGpu();
  const processor2 = makeProcessor(gpu2);
  processor2.executeCommandBuffer(concat([draw(3), readback(1, 5, { nonBlocking: true }), draw(6), present()]));
  assert.equal(gpu2.getSubmits(), 1);
  assert.equal(processor2._earlyReadbackSubmits || 0, 0);
});

test('with ?submitBatch the chunk carrying a blocking read-back is not held for later chunks', () => {
  const gpu = mockGpu();
  const processor = makeProcessor(gpu);
  const batcher = installSubmitBatch(gpu.device, processor, 8, { log: () => {} });
  assert.ok(batcher);
  processor.executeCommandBuffer(
    concat([setPipeline(10), draw(3), readback(1, 5), setPipeline(20), draw(6), draw(7), present()])
  );
  const { copyIdx, submitIdx, after } = splitAtCopySubmit(gpu.ops);
  assert.equal(submitIdx, copyIdx + 1);
  assert.deepEqual(after[0], { op: 'mapAsync' });
  assert.ok(after.some((e) => e.op === 'draw' && e.vc === 7));
  assert.equal(batcher.pending.length, 0);
  assert.equal(batcher.totals.cuts.readback, 1);
});
