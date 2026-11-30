'use strict';
// Node 24+, Chrome with WebGPU. Usage: node run.cjs CHECKOUT CHROME
// Exercises the production IO worker with a generated synthetic PGIM header and buffer.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const root = path.resolve(process.argv[2] || '.');
const chrome = process.argv[3] || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

(async () => {
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, 'http://localhost');
    response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    response.setHeader('Cache-Control', 'no-store');
    if (url.pathname === '/') {
      response.setHeader('Content-Type', 'text/html');
      response.end(fs.readFileSync(path.join(__dirname, 'pgim_idle_expiry.html')));
      return;
    }
    const relative = url.pathname.slice(1);
    const file = url.pathname === '/workers/probe-worker.js'
      ? path.join(__dirname, 'worker.js') : path.resolve(root, 'web', relative);
    if (url.pathname !== '/workers/probe-worker.js' && !file.startsWith(path.join(root, 'web') + path.sep)) {
      response.writeHead(404).end(); return;
    }
    if (!fs.existsSync(file)) { response.writeHead(404).end(); return; }
    response.setHeader('Content-Type', 'text/javascript');
    fs.createReadStream(file).pipe(response);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-pgim-expiry-'));
  const browser = spawn(chrome, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--enable-unsafe-webgpu', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: 'ignore' });
  let socket;
  try {
    let port;
    for (let i = 0; i < 150 && !port; i++) {
      try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      await sleep(100);
    }
    if (!port) throw new Error('Chrome did not start DevTools');
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    socket = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
    let nextId = 0;
    const pending = new Map();
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      const pair = pending.get(message.id);
      if (pair) { pending.delete(message.id); message.error ? pair[1](message.error) : pair[0](message.result); }
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, [resolve, reject]);
      socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
    const target = await send('Target.createTarget', { url: `http://127.0.0.1:${server.address().port}` });
    const { sessionId } = await send('Target.attachToTarget', { targetId: target.targetId, flatten: true });
    await send('Runtime.enable', {}, sessionId);
    let result;
    for (let i = 0; i < 600; i++) {
      const value = await send('Runtime.evaluate', { expression: 'window.result', returnByValue: true }, sessionId);
      if (value.result.value) { result = value.result.value; break; }
      await sleep(100);
    }
    if (!result) throw new Error('IO worker test timed out');
    console.log(JSON.stringify({ browser: version.Browser, ...result }));
    if (result.error || result.detached !== 0 || result.initial?.activeBytes !== 8*1024*1024 || result.idle?.activeBytes !== 0) process.exitCode=1;

  } finally {
    if (socket) socket.close();
    browser.kill(); server.close(); await sleep(500);
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
