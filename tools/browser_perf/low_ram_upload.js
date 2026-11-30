'use strict';
(async () => {
  const MiB = 1024 * 1024;
  const result = { ok: false, textureWriteBytes: [], errors: [] };
  const publish = () => { window.lowRamResult = result; document.querySelector('#result').textContent = JSON.stringify(result, null, 2); };
  let worker;
  try {
    if (!crossOriginIsolated || !navigator.gpu) throw Error('COOP/COEP and WebGPU are required');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw Error('WebGPU adapter unavailable');
    result.adapter = { vendor: adapter.info.vendor, architecture: adapter.info.architecture, isFallbackAdapter: adapter.isFallbackAdapter };
    worker = new Worker('low_ram_upload_worker.js');
    worker.onmessage = ({ data }) => {
      if (data.ready) result.ready = true;
      if (data.type === 'probe-texture-write') result.textureWriteBytes.push(data.bytes);
      if (data.error || data.type === 'gpu-validation-error') result.errors.push(data.error || data);
      if (data.type === 'gpu-telemetry') result.telemetry = data;
    };
    worker.onerror = (e) => result.errors.push(e.message);
    const canvas = new OffscreenCanvas(4, 4);
    worker.postMessage({ init: true, canvas, width: 4, height: 4, memoryProfile: 'low', enableSwapchain: false }, [canvas]);
    async function waitFor(predicate, label) {
      const until = performance.now() + 15000;
      while (!predicate() && performance.now() < until && !result.errors.length) await new Promise((r) => setTimeout(r, 20));
      if (!predicate()) throw Error(label + ' timed out or failed');
    }
    await waitFor(() => result.ready, 'worker initialization');
    const bufferBytes = 2 * MiB + 256;
    const width = 1024, height = 1024, depth = 2, rowBytes = width * 4;
    const textureBytes = rowBytes * height * depth;
    const memory = new SharedArrayBuffer(3 * MiB + textureBytes);
    worker.postMessage({ type: 'attach-guest-memory', buffer: memory });
    function packet(op, length, shared = false) {
      const bytes = shared ? new SharedArrayBuffer(8 + length) : new ArrayBuffer(8 + length);
      const view = new DataView(bytes);
      view.setUint16(0, op, true); view.setUint32(4, length, true);
      return { bytes, view, payload: 8 };
    }
    function send(p) { worker.postMessage({ cmdBuffer: p.bytes }); }
    let p = packet(3, 16); p.view.setUint32(8, 1, true); p.view.setUint32(12, 12, true); p.view.setBigUint64(16, BigInt(bufferBytes), true); send(p);
    p = packet(4, 16 + bufferBytes, true); p.view.setUint32(8, 1, true); p.view.setUint32(16, bufferBytes, true);
    let src = new Uint8Array(p.bytes, 24); for (let i = 0; i < src.length; i++) src[i] = i % 251; send(p);
    p = packet(35, 40); p.view.setUint32(8, 2, true); p.view.setUint32(12, width, true); p.view.setUint32(16, height, true); p.view.setUint32(20, depth, true); p.view.setUint32(24, 1, true); p.view.setUint32(28, 1, true); p.view.setUint32(32, 7, true); p.view.setUint8(36, 1); p.view.setUint8(37, 22); send(p);
    p = packet(13, 48 + textureBytes, true); p.view.setUint32(8, 2, true); p.view.setUint32(28, width, true); p.view.setUint32(32, height, true); p.view.setUint32(36, depth, true); p.view.setUint32(40, rowBytes, true); p.view.setUint32(44, height, true); p.view.setUint32(48, textureBytes, true);
    src = new Uint8Array(p.bytes, 56); for (let i = 0; i < src.length; i++) src[i] = (i * 13 + (i >>> 8)) % 251; send(p);
    p = packet(39, 40); p.view.setUint32(8, 1, true); p.view.setUint32(12, 1, true); p.view.setBigUint64(24, BigInt(bufferBytes), true); p.view.setBigUint64(32, 1024n, true); p.view.setBigUint64(40, 64n, true); send(p);
    p = packet(40, 72); p.view.setUint32(8, 2, true); p.view.setUint32(12, 2, true); p.view.setUint32(32, width, true); p.view.setUint32(36, height, true); p.view.setUint32(40, depth, true); p.view.setUint32(44, rowBytes, true); p.view.setUint32(48, height, true); p.view.setBigUint64(56, BigInt(3 * MiB), true); p.view.setBigUint64(64, 68n, true); p.view.setBigUint64(72, BigInt(textureBytes), true); send(p);
    const done = new Int32Array(memory, 64, 2);
    await waitFor(() => Atomics.load(done, 0) === 1 && Atomics.load(done, 1) === 1, 'GPU readbacks');
    const buffer = new Uint8Array(memory, 1024, bufferBytes);
    const texture = new Uint8Array(memory, 3 * MiB, textureBytes);
    result.bufferMismatch = buffer.findIndex((v, i) => v !== i % 251);
    result.textureMismatch = texture.findIndex((v, i) => v !== (i * 13 + (i >>> 8)) % 251);
    result.bufferBytes = bufferBytes; result.textureBytes = textureBytes;
    worker.postMessage({ type: 'request-gpu-telemetry', id: 1 });
    await waitFor(() => !!result.telemetry, 'telemetry');
    result.ok = result.bufferMismatch === -1 && result.textureMismatch === -1 && result.textureWriteBytes.length > 1 && result.textureWriteBytes.every((n) => n <= MiB) && result.errors.length === 0;
  } catch (error) { result.errors.push(String(error)); }
  if (worker) worker.terminate();
  publish();
})();
