'use strict';
// Original RDNA2/FSSM -> production pack/sidecar -> hash-only worker RP2 -> GPU.
// Usage: node tools/browser_perf/check_param15_interstage.cjs /path/to/chrome
// Requires Node 24+, Cargo, Python 3.10+, and WebGPU. No game data or timing claim.
// Optional PG6_PARAM15_TRANSLATOR / PG6_PARAM15_WORKER_ROOT permit matched A/B.
// Identity and absent-metadata legacy errors are reported, not claimed fixed.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const { spawn, execFileSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const chrome = process.argv[2];
if (!chrome) throw Error('Provide a Chrome executable');
const root = path.resolve(__dirname, '../..');
const workerRoot = path.resolve(process.env.PG6_PARAM15_WORKER_ROOT || root);
const python = process.env.PG6_PARAM15_PYTHON || 'python3';
const variants = ['default', 'reverse', 'budget'];
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const sha = file => createHash('sha256').update(fs.readFileSync(file)).digest('hex');

async function main() {
  const fixtures = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-param15-'));
  let server, browser, socket, profile;
  try {
    if (!process.env.PG6_PARAM15_TRANSLATOR) {
      execFileSync('cargo', ['build', '-q', '-p', 'playgta6-shaders'], { cwd: root, stdio: 'inherit' });
    }
    const target = path.resolve(root, process.env.CARGO_TARGET_DIR || 'target');
    const translator = process.env.PG6_PARAM15_TRANSLATOR ||
      path.join(target, 'debug', 'playgta6-shaders' + (process.platform === 'win32' ? '.exe' : ''));
    execFileSync(python, [path.join(__dirname, 'param15_fixture.py'), fixtures]);
    const artifacts = { translator: sha(translator) };
    for (const variant of variants) for (const mode of ['normal', 'identity']) {
      const directory = path.join(fixtures, variant, mode);
      const pack = path.join(directory, 'out.wgsl.pack');
      const summary = execFileSync(translator, ['pack-rdna2', '--manifest',
        path.join(directory, 'manifest.json'), '--out', pack, '--json'], { encoding: 'utf8' });
      const stats = JSON.parse(summary);
      if (stats.translated_ok !== 2 || stats.failed !== 0) throw Error('Synthetic pair failed translation');
      fs.writeFileSync(path.join(directory, 'summary.json'), summary);
      const report = JSON.parse(execFileSync(python, [path.join(root, 'tools/stage_reflection_sidecar.py'),
        path.join(directory, 'summary.json'), '--out', pack + '.reflect.json', '--verify-pack', pack, '--json'],
      { encoding: 'utf8' }));
      if (report.pack_verification.matched_hashes !== 2 || report.pack_verification.stage_mismatches !== 0) {
        throw Error('Generated sidecar does not match pack');
      }
      for (const name of ['vs.bin', 'ps.bin', 'stage.meta', 'out.wgsl.pack', 'out.wgsl.pack.reflect.json']) {
        artifacts[`${variant}/${mode}/${name}`] = sha(path.join(directory, name));
      }
    }
    server = http.createServer((request, response) => {
      const url = new URL(request.url, 'http://localhost');
      response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
      response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
      response.setHeader('Cache-Control', 'no-store');
      if (url.pathname === '/') {
        response.setHeader('Content-Type', 'text/html');
        response.end(`<script>window.result=null;(async()=>{const results={};
          for(const variant of ${JSON.stringify(variants)})results[variant]=await new Promise((resolve,reject)=>{
            const worker=new Worker('/workers/param15_probe.js');
            worker.onmessage=e=>{worker.terminate();resolve(e.data)};
            worker.onerror=e=>{worker.terminate();reject(Error(e.message))};worker.postMessage({variant});
          });window.result=results;})().catch(e=>window.result={exception:String(e)});</script>`);
        return;
      }
      const match = /^\/fixture\/(default|reverse|budget)\/(normal|identity)\/(pack|reflect)$/.exec(url.pathname);
      let file;
      if (match) {
        file = path.join(fixtures, match[1], match[2], 'out.wgsl.pack' + (match[3] === 'reflect' ? '.reflect.json' : ''));
      } else if (url.pathname === '/workers/param15_probe.js') {
        file = path.join(__dirname, 'param15_worker.js');
      } else {
        file = path.resolve(workerRoot, 'web', '.' + url.pathname);
        if (!file.startsWith(path.join(workerRoot, 'web') + path.sep)) {
          response.writeHead(404).end(); return;
        }
      }
      if (!fs.existsSync(file) || !fs.statSync(file).isFile()) { response.writeHead(404).end(); return; }
      response.setHeader('Content-Type', file.endsWith('.js') ? 'text/javascript' : 'application/octet-stream');
      fs.createReadStream(file).pipe(response);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-param15-chrome-'));
    browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
      '--enable-unsafe-webgpu', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'],
    { stdio: 'ignore' });
    await new Promise((resolve, reject) => { browser.once('spawn', resolve); browser.once('error', reject); });
    let port;
    for (let i = 0; i < 150 && !port; i++) {
      if (browser.exitCode !== null) throw Error('Chrome exited during startup');
      try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw Error('Chrome startup timed out');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    socket = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
    let nextId = 0;
    const pending = new Map();
    socket.onmessage = event => {
      const message = JSON.parse(event.data), pair = pending.get(message.id);
      if (!pair) return;
      pending.delete(message.id);
      message.error ? pair[1](Error(JSON.stringify(message.error))) : pair[0](message.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++nextId; pending.set(id, [resolve, reject]);
      socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
    const { targetId } = await send('Target.createTarget', { url: `http://127.0.0.1:${server.address().port}` });
    const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
    let results;
    for (let i = 0; i < 1500; i++) {
      const value = await send('Runtime.evaluate', { expression: 'JSON.stringify(window.result)', returnByValue: true }, sessionId);
      if (value.result.value && value.result.value !== 'null') { results = JSON.parse(value.result.value); break; }
      await sleep(100);
    }
    if (!results) throw Error('GPU probe timed out');
    const failures = [], knownUnfixed = [];
    if (results.exception) failures.push(results.exception);
    for (const variant of variants) {
      const modes = results[variant];
      if (!modes || modes.exception) { failures.push(`${variant}: ${modes?.exception || 'missing result'}`); continue; }
      for (const [mode, result] of Object.entries(modes)) {
        const legacyRed = variant === 'reverse' ? 64 : 191;
        const expected = [mode === 'identity' || mode === 'missing' ? legacyRed : 191, 0, 0, 255];
        if (!result.validPipeline || result.gpuError || result.errors.length || result.lost ||
            result.vertexCompatModules !== 0 ||
            result.uncaptured.length || result.shaderSources.some(source => source !== 'pack') ||
            JSON.stringify(result.pixel) !== JSON.stringify(expected)) failures.push(`${variant}/${mode}`);
        const guestRed = mode === 'identity' ? 64 : 191;
        if ((mode === 'identity' || mode === 'missing') && result.pixel[0] !== guestRed) {
          knownUnfixed.push({ variant, mode, actualRed: result.pixel[0], guestRed });
        }
      }
    }
    console.log(JSON.stringify({ browser: version.Browser, artifacts, results, failures, knownUnfixed }, null, 2));
    if (failures.length) process.exitCode = 1;
  } finally {
    socket?.close(); browser?.kill(); server?.close();
    await sleep(500);
    for (const directory of [profile, fixtures]) if (directory) fs.rmSync(directory,
      { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
