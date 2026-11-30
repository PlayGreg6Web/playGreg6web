'use strict';
// Synthetic RDNA2 -> production translator -> Chrome WebGPU -> GPU readback.
// Usage: node tools/browser_perf/check_cvt_rpi.cjs /path/to/chrome [vop1|vop3|abs|neg|absneg|special]
// Requires Node 24+, Cargo and a working WebGPU adapter. No game data is used.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const chrome = process.argv[2];
if (!chrome) throw new Error('Provide Chrome executable path');
const root = path.resolve(__dirname, '../..');
const mode = process.argv[3] || 'vop1';
if (!['vop1', 'vop3', 'abs', 'neg', 'absneg', 'special'].includes(mode)) throw Error('invalid conversion mode');
const modes = mode === 'special' ? ['vop1', 'original'] : [mode];
const sources = Object.fromEntries(modes.map(m => [m, execFileSync('cargo', ['run', '-q', '-p', 'playgta6-shaders', '--example', 'cvt_rpi_probe', '--', m], {cwd: root, encoding: 'utf8'})]));
// Values near half-integer ties and selected exponents. The oracle performs
// the f32-to-f64 promotion before adding 0.5, avoiding shader f32 rounding.
let words = [0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3effffff, 0x3f000000, 0xbf000000, 0xbf000001,
  0x4effffff, 0xceffffff, 0xcf000000];
const bits = new DataView(new ArrayBuffer(4));
const f32bits = f => { bits.setFloat32(0, f, true); return bits.getUint32(0, true); };
for (const n of [-1048576,-1024,-16,-2,-1,0,1,2,16,1024,1048576]) {
  const b = f32bits(n + 0.5);
  for (let delta = -3; delta <= 3; delta++) words.push((b + delta) >>> 0);
}
let seed = 0x12345678;
while (words.length < 8192) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  bits.setUint32(0, seed, true);
  const n = bits.getFloat32(0, true);
  if (Number.isFinite(n) && n >= -2147483648 && n <= 2147483520) words.push(seed);
}
const modified = b => {
  bits.setUint32(0, b, true);
  let f = bits.getFloat32(0, true);
  if (mode === 'abs' || mode === 'absneg') f = Math.abs(f);
  if (mode === 'neg' || mode === 'absneg') f = -f;
  return f;
};
// The |−2^31| case is outside the corrected finite/in-range path.
words = words.filter(b => modified(b) >= -2147483648 && modified(b) <= 2147483520);
// For cases without an RPI hardware oracle, compare against the old lowering
// on this adapter. This is a regression check, not a claim of AMD semantics.
if (mode === 'special') words = [0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
  0x7f800001, 0xff800001, 0x4f000000, 0xcf000001, 0x7f7fffff, 0xff7fffff];
const expected = mode === 'special' ? null : words.map(b => Math.floor(modified(b) + 0.5));

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function main() {
  const server = http.createServer((req, res) => { res.writeHead(200, {'Content-Type': 'text/html'}); res.end('<html></html>'); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-cvt-rpi-'));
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
      let lost = null; device.lost.then(info => { lost = info.message || info.reason; });
      const uncaptured = [];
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
        const buffer = device.createBuffer({size: ${words.length * 4}, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
        const readback = device.createBuffer({size: ${words.length * 4}, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(buffer, 0, new Uint32Array(${JSON.stringify(words)}));
        const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [{binding: 3, resource: {buffer}}]});
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(${words.length}); pass.end();
        encoder.copyBufferToBuffer(buffer, 0, readback, 0, ${words.length * 4}); device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        outputs[mode] = Array.from(new Int32Array(readback.getMappedRange()));
        readback.unmap(); readback.destroy(); buffer.destroy();
        const error = await device.popErrorScope(); if (error) throw Error(error.message);
      }
      if (lost || uncaptured.length) throw Error('WebGPU device loss or uncaptured error: ' + JSON.stringify({lost, uncaptured}));
      return {adapter: {vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        device: adapter.info.device, description: adapter.info.description}, outputs, lost, uncaptured};
    })()`;
    const result = await Promise.race([
      send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true}, sessionId),
      new Promise((_, reject) => { const timer = setTimeout(() => reject(new Error('GPU execution timed out')), 30000); timer.unref(); })
    ]);
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
    const value = result.result.value;
    const actual = value.outputs[mode === 'special' ? 'vop1' : mode];
    const oracle = mode === 'special' ? value.outputs.original : expected;
    const mismatches = actual.flatMap((v, i) => v === oracle[i] ? [] : [{i, bits: words[i].toString(16), actual: v, expected: oracle[i]}]);
    console.log(JSON.stringify({adapter: value.adapter, mode, count: actual.length, mismatches, lost: value.lost, uncaptured: value.uncaptured}));
    if (actual.length !== words.length) throw Error(`${mode}: unexpected GPU readback size`);
    if (mismatches.length) throw new Error(`${mode}: GPU readback differs from the ${mode === 'special' ? 'old path' : 'independent oracle'}`);
  } finally {
    ws?.close(); browser.kill(); await sleep(500); server.close();
    fs.rmSync(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
  }
}
main().catch(err => { console.error(err); process.exitCode = 1; });
