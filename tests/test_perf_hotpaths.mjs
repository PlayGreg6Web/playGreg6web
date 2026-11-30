import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { AudioMixerWorker } = require('../web/workers/audio_worker.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

test('AudioMixerWorker.drainTick clamps to available guest frames so idle ticks never inflate guestUnderruns', () => {
  const capacitySamples = 4096;
  const baseOffset = 64;
  const writeOffset = baseOffset + capacitySamples * 4;
  const readOffset = writeOffset + 4;
  const sab = new SharedArrayBuffer(readOffset + 64);
  let clock = 1000;
  const worker = new AudioMixerWorker({
    sampleRate: 48000,
    now: () => clock,
  });
  worker.attachGuestPcmRing({
    sab,
    base: baseOffset,
    capacity: capacitySamples,
    writeIndexByteOffset: writeOffset,
    readIndexByteOffset: readOffset,
    sampleRate: 48000,
    channels: 2,
  });

  // Advance 50 headless drain ticks (1 second) while guest ring is empty: must produce 0 phantom underruns.
  for (let i = 0; i < 50; i += 1) {
    clock += 20;
    worker.drainTick();
  }
  const stats = worker.getStats();
  assert.equal(stats.guestUnderruns, 0, 'empty headless drain ticks must not inflate guestUnderruns');
  worker.destroy();
});

test('WgpuCommandProcessor >= 512 KiB batch avoids eager per-packet stall timing and skips replay on draw/write packets', () => {
  let nowCalls = 0;
  const device = {
    features: new Set(),
    limits: {},
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 1280, height: 720, format: 'bgra8unorm', createView: () => ({}) }),
  };
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableResourceReplay: true,
    enableShadowBufferReplay: false,
    gpuStallWarnMs: 1000,
    now: () => {
      nowCalls += 1;
      return 100;
    },
  });

  // Build a >512 KiB command buffer containing 1 CreateBuffer + 1 large WriteBuffer (600 KiB) + 100 NOPs.
  const writeLen = 600 * 1024;
  const totalBytes = (8 + 16) + (8 + 16 + writeLen) + 100 * 8;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  let off = 0;
  // CreateBuffer(id=1, usage=0x48, size=writeLen)
  dv.setUint16(off, OPCODES.CREATE_BUFFER, true);
  dv.setUint32(off + 4, 16, true);
  dv.setUint32(off + 8, 1, true);
  dv.setUint32(off + 12, 0x48, true);
  dv.setBigUint64(off + 16, BigInt(writeLen), true);
  off += 24;
  // WriteBuffer(id=1, offset=0, len=writeLen)
  dv.setUint16(off, OPCODES.WRITE_BUFFER, true);
  dv.setUint32(off + 4, 16 + writeLen, true);
  dv.setUint32(off + 8, 1, true);
  dv.setUint32(off + 12, 0, true);
  dv.setUint32(off + 16, writeLen, true);
  off += 8 + 16 + writeLen;
  // 100 NOP packets
  for (let i = 0; i < 100; i += 1) {
    dv.setUint16(off, OPCODES.NOP, true);
    dv.setUint32(off + 4, 0, true);
    off += 8;
  }

  let replayCalls = 0;
  const origRecord = proc._recordReplayPacket.bind(proc);
  proc._recordReplayPacket = function wrappedReplay(opcode, view, payloadOffset, payloadBytes) {
    replayCalls += 1;
    return origRecord(opcode, view, payloadOffset, payloadBytes);
  };

  proc.executeCommandBuffer(buf);

  // Only CreateBuffer should invoke _recordReplayPacket (not WriteBuffer without shadow replay, not 100 NOPs).
  assert.equal(replayCalls, 1, 'REPLAY_OPCODE_MASK must skip replay dispatch for non-create/non-destroy packets');
  // Without eager detailedTiming on >=512 KiB buffers, now() is called only at batch start/end (~2-3 times, not 200+!).
  assert.ok(nowCalls <= 10, `expected <= 10 clock reads without eager per-packet profiling, got ${nowCalls}`);

  proc.destroy();
});
