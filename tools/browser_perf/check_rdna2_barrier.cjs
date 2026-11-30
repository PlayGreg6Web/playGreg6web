'use strict';
// Original synthetic RDNA2 barrier -> production translator -> Chrome WebGPU -> GPU readback.
// Usage: node tools/browser_perf/check_rdna2_barrier.cjs /path/to/chrome
// Requires Node 24+, Cargo and a working WebGPU adapter. No game data is used.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const chrome = process.argv[2];
if (!chrome) throw new Error('Provide Chrome executable path');
const root = path.resolve(__dirname, '../..');
const examples = {
  lds_exchange: 'compute_barrier_probe',
  storage_exchange: 'compute_storage_barrier_probe',
  atomic_reduction: 'compute_atomic_barrier_probe',
};
const sources = Object.fromEntries(Object.entries(examples).map(([mode, example]) => [mode,
  execFileSync('cargo', ['run', '-q', '-p', 'playgta6-shaders', '--example', example],
    {cwd: root, encoding: 'utf8'})]));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function main() {
  const server = http.createServer((req, res) => { res.writeHead(200, {'Content-Type': 'text/html'}); res.end('<html></html>'); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-barriers-'));
  const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--enable-unsafe-webgpu', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'], {stdio: 'ignore'});
  let ws;
  try {
    let port;
    for (let i = 0; i < 150 && !port; i++) {
      if (browser.exitCode !== null) throw new Error('Chrome exited before DevTools opened');
      try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw new Error('Chrome startup timed out');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    let nextId = 0;
    const pending = new Map();
    ws.onmessage = event => {
      const message = JSON.parse(event.data), pair = pending.get(message.id);
      if (!pair) return;
      pending.delete(message.id);
      message.error ? pair[1](new Error(JSON.stringify(message.error))) : pair[0](message.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++nextId; pending.set(id, [resolve, reject]);
      ws.send(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}));
    });
    const {targetId} = await send('Target.createTarget', {url: `http://127.0.0.1:${server.address().port}`});
    const {sessionId} = await send('Target.attachToTarget', {targetId, flatten: true});
    await send('Runtime.enable', {}, sessionId);
    await sleep(500);
    const expression = `(async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw Error('No WebGPU adapter');
      const device = await adapter.requestDevice();
      let lost = null;
      const uncaptured = [];
      device.lost.then(info => { lost = {reason: info.reason, message: info.message}; });
      device.addEventListener('uncapturederror', event => {
        uncaptured.push(event.error?.message || String(event.error));
      });
      const outputs = {};
      for (const [mode, source] of Object.entries(${JSON.stringify(sources)})) {
        device.pushErrorScope('validation');
        const module = device.createShaderModule({code: source});
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(m => m.type === 'error');
        if (errors.length) throw Error(errors.map(m => m.message).join('; '));
        const pipeline = await device.createComputePipelineAsync({layout: 'auto', compute: {module, entryPoint: 'cs_main'}});
        const buffer = device.createBuffer({size: 2048, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
        const input = device.createBuffer({size: mode === 'lds_exchange' ? 4 : 1032,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
        if (mode !== 'lds_exchange') device.queue.writeBuffer(input, 1024, new Uint32Array([4, 4]));
        const scratch = mode === 'lds_exchange' ? null : device.createBuffer({size: 2048, usage: GPUBufferUsage.STORAGE});
        const readback = device.createBuffer({size: 2048, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
        const entries = [{binding: 3, resource: {buffer}}, {binding: 4, resource: {buffer: input}}];
        if (scratch) entries.push({binding: 5, resource: {buffer: scratch}});
        const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries});
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(4); pass.end();
        encoder.copyBufferToBuffer(buffer, 0, readback, 0, 2048); device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        outputs[mode] = Array.from(new Uint32Array(readback.getMappedRange()));
        readback.unmap(); readback.destroy(); buffer.destroy(); input.destroy(); scratch?.destroy();
        const error = await device.popErrorScope(); if (error) throw Error(error.message);
      }
      return {adapter: {vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        device: adapter.info.device, description: adapter.info.description}, outputs, lost, uncaptured};
    })()`;
    const result = await Promise.race([
      send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true}, sessionId),
      new Promise((_, reject) => { const timer = setTimeout(() => reject(new Error('GPU execution timed out')), 30000); timer.unref(); })
    ]);
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    const value = result.result.value;
    const results = {};
    for (const [mode, data] of Object.entries(value.outputs)) {
      const mismatches = data.flatMap((actual, i) => {
        const partner = (i % 128) ^ 64;
        const expected = mode === 'atomic_reduction' ? 384 : partner + 1 +
          (mode === 'storage_exchange' && partner >= 64 ? 4 : 0);
        return actual === expected ? [] : [{i, actual, expected}];
      });
      results[mode] = {count: data.length, mismatches: mismatches.length, examples: mismatches.slice(0, 8)};
    }
    console.log(JSON.stringify({adapter: value.adapter, results, lost: value.lost, uncaptured: value.uncaptured}));
    if (value.lost || value.uncaptured.length) throw new Error('WebGPU device loss or uncaptured error');
    if (Object.values(results).some(r => r.count !== 512 || r.mismatches)) {
      throw new Error('GPU readback differs from independent oracle');
    }

  } finally {
    ws?.close(); browser.kill(); await sleep(500); server.close();
    fs.rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
  }
}
main().catch(err => { console.error(err); process.exitCode = 1; });
