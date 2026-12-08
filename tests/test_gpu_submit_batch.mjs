// Opt-in submit batching of mid-frame chunks (#2419): web/workers/gpu_submit_batch.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const submitCapMod = require('../web/workers/gpu_submit_cap.js');
const { DEFAULT_SUBMIT_BATCH, resolveSubmitBatch, SubmitBatcher, installIfEnabled } = require('../web/workers/gpu_submit_batch.js');

const STAGE = Object.freeze({ COMPUTE: 4 });
const BUF_USAGE = Object.freeze({ COPY_SRC: 0x0004, COPY_DST: 0x0008, STORAGE: 0x0080 });

function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const dv = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return packet(opcode, new Uint8Array(buf));
}

function concat(...parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function createBufferPacket(id, usage, size) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage >>> 0, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function createShaderPacket(id, stage, wgsl) {
  const code = new TextEncoder().encode(wgsl);
  const buf = new ArrayBuffer(16 + code.byteLength);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, code.byteLength, true);
  dv.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(code);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 0, true);
  dv.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 24 + i * 24;
    dv.setUint32(b, e.binding, true);
    dv.setUint32(b + 4, e.visibility, true);
    dv.setUint8(b + 8, e.type);
    dv.setUint8(b + 9, e.subtype || 0);
    dv.setUint8(b + 10, e.dimension || 0);
    dv.setUint8(b + 11, e.hasDynamicOffset ? 1 : 0);
    dv.setUint32(b + 12, e.storageFormat || 0, true);
    dv.setBigUint64(b + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    dv.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
}

function createBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const b = 16 + i * 48;
    dv.setUint32(b, e.binding, true);
    dv.setUint32(b + 4, e.type, true);
    dv.setUint32(b + 8, e.id, true);
    dv.setBigUint64(b + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(b + 24, BigInt(e.size || 0), true);
  }
  return packet(OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

// Mock device whose queue logs every submit / write / fence in call order.
function createMockGpu() {
  let nextHandle = 1;
  const events = [];
  const dispatches = [];
  let submittedCbs = 0;
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, maxVertexBuffers: 8, maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456, maxComputeWorkgroupsPerDimension: 65535 },
    createBuffer(desc) {
      return { handle: nextHandle++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createShaderModule(desc) { return { handle: nextHandle++, code: desc.code }; },
    createBindGroupLayout(desc) { return { handle: nextHandle++, entries: (desc.entries || []).slice() }; },
    createPipelineLayout(desc) { return { handle: nextHandle++, bindGroupLayouts: (desc.bindGroupLayouts || []).slice() }; },
    createBindGroup(desc) { return { handle: nextHandle++, layout: desc.layout, entries: (desc.entries || []).slice(), desc }; },
    createComputePipeline(desc) {
      return { handle: nextHandle++, desc, getBindGroupLayout(g) { return desc.layout?.bindGroupLayouts?.[g] || { handle: 900 + g }; } };
    },
    createCommandEncoder() {
      const id = nextHandle++;
      return {
        id,
        beginComputePass() {
          const passId = nextHandle++;
          return { passId, setPipeline() {}, setBindGroup() {}, dispatchWorkgroups(x) { dispatches.push({ encoderId: id, x }); }, end() {} };
        },
        copyBufferToBuffer() {},
        finish() { return { encoderId: id }; },
      };
    },
    queue: {
      _noRetainSubmitList: true,
      submit(cbs) {
        submittedCbs += cbs.length;
        events.push({ kind: 'submit', ids: cbs.map((cb) => cb.encoderId) });
      },
      writeBuffer(buffer, offset) { events.push({ kind: 'write', offset }); },
      onSubmittedWorkDone() {
        const covered = submittedCbs;
        events.push({ kind: 'fence', covered });
        return Promise.resolve(covered);
      },
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return { width: 64, height: 64, format: 'bgra8unorm', createView() { return { handle: nextHandle++ }; } };
    },
  };
  return { device, ctx, events, dispatches };
}

function computeFrame(dispatchCount) {
  const cs = `
    @group(0) @binding(0) var<storage, read_write> buf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { buf[0] = buf[0] + 1u; }
  `;
  const parts = [
    createBufferPacket(1, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(10, 2, cs),
    createBindGroupLayoutPacket(20, [{ binding: 0, visibility: STAGE.COMPUTE, type: 0, subtype: 1 }]),
    createPipelineLayoutPacket(21, [20]),
    createComputePipeline2Packet(22, 10, 21),
    createBindGroup2Packet(23, 20, [{ binding: 0, type: 0, id: 1, offset: 0, size: 256 }]),
    packet(OPCODES.BEGIN_FRAME),
    u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [22]),
    u32Packet(OPCODES.SET_BIND_GROUP2, [0, 23, 0, 0]),
  ];
  for (let i = 1; i <= dispatchCount; i += 1) parts.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [i, 1, 1]));
  parts.push(packet(OPCODES.PRESENT));
  return concat(...parts);
}

function runFrame(submitBatch) {
  const gpu = createMockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false, useAsyncPipelines: false });
  installRenderStatePackets(proc);
  submitCapMod.installIfEnabled(proc, 8);
  const batcher = installIfEnabled(gpu.device, proc, submitBatch, { log: () => {} });
  proc.executeCommandBuffer(computeFrame(200));
  const submits = gpu.events.filter((e) => e.kind === 'submit');
  const order = submits.flatMap((e) => e.ids);
  const out = { gpu, proc, batcher, submits, order, chunks: proc._passDispatch.getGuardStats().midFrameSubmitChunks };
  proc.destroy();
  return out;
}

test('resolveSubmitBatch accepts 2..64 and rejects everything else', () => {
  assert.equal(resolveSubmitBatch(4), 4);
  assert.equal(resolveSubmitBatch('16'), 16);
  assert.equal(resolveSubmitBatch(500), 64);
  for (const v of [0, 1, -3, 1.5, 'abc', '', null, undefined, true, {}]) assert.equal(resolveSubmitBatch(v), 0);
});

test('submitCap=8 frame: submitBatch=4 cuts queue.submit calls ~4x and keeps every command buffer in order', () => {
  const base = runFrame(0);
  assert.equal(base.batcher, null);
  assert.ok(base.chunks >= 20, `submitCap=8 splits 200 dispatches into many chunks (${base.chunks})`);
  assert.equal(base.submits.length, base.chunks + 1, 'one submit per chunk plus the present');
  assert.ok(base.submits.every((s) => s.ids.length === 1));

  const batched = runFrame(4);
  assert.equal(batched.gpu.dispatches.length, 200, 'all dispatches recorded');
  assert.equal(batched.chunks, base.chunks, 'same chunk cuts (same GPU work per command buffer)');
  assert.equal(batched.order.length, base.order.length, 'same command buffers');
  const sorted = batched.order.slice().sort((a, b) => a - b);
  assert.deepEqual(batched.order, sorted, 'command buffers reach the queue in encoding order');
  assert.ok(batched.submits.length <= Math.ceil((base.chunks + 1) / 4) + 1, `${batched.submits.length} submits for ${base.chunks + 1} buffers`);
  assert.ok(batched.submits.every((s) => s.ids.length <= 4));
  assert.equal(batched.batcher.pending.length, 0, 'nothing held after the present');
  assert.equal(batched.batcher.totals.chunks, base.chunks);
});

function mockQueue() {
  const events = [];
  let submitted = 0;
  const queue = {
    submit(cbs) { submitted += cbs.length; events.push(`submit:${cbs.join(',')}`); },
    writeBuffer(_buf, offset) { events.push(`write:${offset}`); },
    writeTexture() { events.push('writeTexture'); },
    onSubmittedWorkDone() { const n = submitted; events.push(`fence:${n}`); return Promise.resolve(n); },
  };
  return { queue, events };
}

test('held chunks go out before any write, fence or other submit', async () => {
  const { queue, events } = mockQueue();
  const b = new SubmitBatcher(queue, 8);
  b.wrapQueue();
  b.defer('a');
  b.defer('b');
  queue.writeBuffer(null, 16);
  b.defer('c');
  queue.writeTexture();
  b.defer('d');
  const f1 = queue.onSubmittedWorkDone();
  b.defer('e');
  queue.submit(['present']);
  const f2 = queue.onSubmittedWorkDone();
  assert.deepEqual(events, ['submit:a,b', 'write:16', 'submit:c', 'writeTexture', 'submit:d', 'fence:4', 'submit:e,present', 'fence:6']);
  const done = [];
  await Promise.all([f1.then((n) => done.push(n)), f2.then((n) => done.push(n))]);
  assert.deepEqual(done, [4, 6], 'fences signal in submission order and cover the held chunks');
  assert.deepEqual(b.totals.cuts, { full: 0, submit: 1, write: 2, workDone: 1, destroy: 0, end: 0 });
});

test('a full batch submits on its own; writeAhead lets the chunk-cut uniform flush pass', () => {
  const { queue, events } = mockQueue();
  const b = new SubmitBatcher(queue, 3);
  b.wrapQueue();
  b.defer('a');
  b.writeAhead(() => queue.writeBuffer(null, 256));
  b.defer('b');
  b.defer('c');
  b.defer('d');
  assert.deepEqual(events, ['write:256', 'submit:a,b,c']);
  assert.deepEqual(b.pending, ['d']);
  assert.equal(b.ahead, false);
});

test('installIfEnabled: off with breadcrumbs; _flushPresent and deferred destroys leave nothing held', () => {
  const { queue, events } = mockQueue();
  assert.equal(installIfEnabled({ queue }, { _gpuBreadcrumbs: {} }, 4), null);
  assert.equal(installIfEnabled({ queue }, {}, 1), null);
  assert.equal(installIfEnabled({ queue }, {}, 0), null, '0 opts out of the default');
  assert.equal(DEFAULT_SUBMIT_BATCH, 8);
  const dflt = {};
  const db = installIfEnabled({ queue }, dflt);
  assert.equal(db && db.maxBuffers, 8, 'unset batches 8 chunks per submit');
  assert.equal(dflt._submitBatcher, db);
  assert.equal(installIfEnabled({ queue }, { _gpuBreadcrumbs: {} }, undefined), null, 'default is off with breadcrumbs');
  const proc = {
    frameCount: 0,
    _flushPresent() { proc._submitBatcher.defer('x'); proc._submitBatcher.defer('y'); },
    _drainDeferredGpuDestroys() { events.push('destroy'); return 0; },
  };
  const b = installIfEnabled({ queue }, proc, 4, { log: () => {} });
  assert.equal(proc._submitBatcher, b);
  proc._flushPresent({ readbackOnly: true });
  b.defer('z');
  proc._drainDeferredGpuDestroys();
  assert.deepEqual(events, ['submit:x,y', 'submit:z', 'destroy']);
  assert.equal(installIfEnabled({ queue }, proc, 4), null, 'installs once');
});

test('emits one [submit_batch] line per 10 s window with per-present counts', () => {
  const { queue } = mockQueue();
  const lines = [];
  let t = 0;
  let frame = 0;
  const b = new SubmitBatcher(queue, 4, { log: (l) => lines.push(l), now: () => t, getFrame: () => frame });
  b.wrapQueue();
  b.defer('a');
  b.flush('end');
  for (let i = 0; i < 41; i += 1) b.defer(`c${i}`);
  frame = 2;
  t = 10500;
  b.flush('end');
  assert.equal(lines.length, 1);
  assert.ok(lines[0].startsWith('[submit_batch] '));
  const obj = JSON.parse(lines[0].slice('[submit_batch] '.length));
  assert.equal(obj.presents, 2);
  assert.equal(obj.batch, 4);
  assert.equal(obj.chunksPerPresent, 21);
  assert.equal(obj.submitsPerPresent, 6);
  assert.equal(obj.cuts.full, 10);
});
