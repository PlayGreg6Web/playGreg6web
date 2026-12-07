// #2419: precomputed pack WGSL metadata (tools/wgsl_pack_meta.cjs -> <pack>.wgslmeta.json, read by
// web/workers/wgsl_pack_meta.js) must equal the worker's JS parse. Synthetic WGSL only.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const tool = path.join(here, '..', 'tools', 'wgsl_pack_meta.cjs');
const meta = require('../web/workers/wgsl_pack_meta.js');
const codec = require('../web/workers/bind_group_packet_codec.js');
const fallback = require('../web/workers/wgpu_fallback_shaders.js');
const { buildWgslPackBuffer } = require('../web/workers/wgpk_binary_format.js');

const pad = (n) => `// ${'x'.repeat(n)}\n`;
const SHADERS = [
  {
    hash: 0x1111n,
    stage: 'compute',
    wgsl:
      'struct S { a: vec4<f32>, b: array<u32, 3> }\n' +
      '@group(0) @binding(0) var<uniform> u0: S;\n' +
      '@group(0) @binding(1) var<storage, read> dead0: array<u32>;\n' +
      '@group(1) @binding(2) var<storage, read_write> rw: array<vec2<u32>>;\n' +
      '@group(2) @binding(0) var st: texture_storage_2d<rgba8unorm, write>;\n' +
      '@group(3) @binding(40) var<storage, read> inj: array<u32>;\n' +
      'fn helper(i: u32) -> u32 { return inj[i] + rw[i].x; }\n' +
      pad(3000) +
      '@compute @workgroup_size(8) fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n' +
      '  textureStore(st, vec2<i32>(0), u0.a); rw[0].y = helper(id.x);\n}\n',
  },
  {
    hash: 0x2222n,
    stage: 'fragment',
    wgsl:
      '@group(0) @binding(0) var t: texture_2d<f32>;\n' +
      '@group(0) @binding(1) var s: sampler;\n' +
      '@group(0) @binding(2) var sc: sampler_comparison;\n' +
      '@group(0) @binding(3) var dt: texture_depth_2d;\n' +
      '@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n' +
      '  return textureSample(t, s, uv) * textureSampleCompare(dt, sc, uv, 0.5);\n}\n',
  },
  {
    hash: 0x3333n,
    stage: 'vertex',
    wgsl:
      'enable subgroups;\n@group(0) @binding(0) var<uniform> m: mat4x4<f32>;\n' +
      pad(2500) +
      '@vertex fn vs_main(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return m * p; }\n',
  },
];

function writeSyntheticPack(dir) {
  const packPath = path.join(dir, 'synthetic.wgsl.pack');
  fs.writeFileSync(packPath, Buffer.from(buildWgslPackBuffer(SHADERS)));
  return packPath;
}

function liveParse(sh) {
  const stageCode = meta.STAGE_CODES[sh.stage];
  const ep = fallback.extractWgslEntryPoint(sh.wgsl, stageCode);
  return codec.parseWgslStaticReachableBindings(fallback.applyRtBvhPreludeIfNeeded(sh.wgsl), sh.stage, ep);
}

function loadedIndex(dir) {
  const packPath = writeSyntheticPack(dir);
  execFileSync(process.execPath, [tool, 'write', '--pack', packPath]);
  const doc = JSON.parse(fs.readFileSync(`${packPath}${meta.SIDECAR_SUFFIX}`, 'utf8'));
  return { packPath, doc, index: meta.loadIndex(doc) };
}

test('write + verify over a synthetic pack: every record matches the live JS parse', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-wgslmeta-'));
  try {
    const { packPath, doc, index } = loadedIndex(dir);
    assert.equal(doc.schema, meta.SCHEMA);
    assert.equal(doc.version, meta.VERSION);
    assert.equal(doc.entries.length, SHADERS.length);
    assert.ok(index);
    const out = execFileSync(process.execPath, [tool, 'verify', '--pack', packPath]).toString();
    assert.match(out, /checked 3 of 3 entries: 0 without a record, 0 binding mismatches, 0 stub mismatches/);

    for (const sh of SHADERS) {
      const ep = fallback.extractWgslEntryPoint(sh.wgsl, meta.STAGE_CODES[sh.stage]);
      const rec = index.lookup(`0x${sh.hash.toString(16)}`, sh.stage, ep, sh.wgsl);
      assert.ok(rec, sh.stage);
      assert.equal(meta.serializeParsed(rec.parsed), meta.serializeParsed(liveParse(sh)));
      assert.equal(rec.stub, sh.wgsl.length > 2048 ? fallback.compactWgslForMetadata(sh.wgsl) : null);
    }
    const cs = index.lookup('0x1111', 'compute', 'cs_main', SHADERS[0].wgsl).parsed;
    assert.ok(cs.hadDeadDeclsByGroup.has(0));
    assert.equal(cs.maxReachableGroup, 3);
    assert.ok(cs.byGroup.get(1)[0].minBindingSize > 0);
    assert.equal(cs.byGroup.get(2)[0].storageFormat, 'rgba8unorm');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('lookup rejects other stage, entry point, length or content', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-wgslmeta-'));
  try {
    const { index } = loadedIndex(dir);
    const code = SHADERS[1].wgsl;
    assert.ok(index.lookup('2222', 'fragment', 'fs_main', code));
    assert.equal(index.lookup('2222', 'vertex', 'fs_main', code), null);
    assert.equal(index.lookup('2222', 'fragment', 'other', code), null);
    assert.equal(index.lookup('2222', 'fragment', 'fs_main', `${code} `), null);
    assert.equal(index.lookup('2222', 'fragment', 'fs_main', code.replace('0.5', '0.6')), null);
    assert.equal(meta.loadIndex({ schema: meta.SCHEMA, version: meta.VERSION, parserVersion: -1, entries: [], parsed: [], stubs: [] }), null);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('resolveForEntry: on uses the record, verify parses and counts mismatches, off ignores it', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-wgslmeta-'));
  try {
    const { doc } = loadedIndex(dir);
    const sh = SHADERS[0];
    const entry = { source: 'pack', hashHex: '0x0000000000001111', entryPoint: 'cs_main', code: sh.wgsl };
    const proc = {};
    meta.installIfEnabled(proc, undefined);
    proc._wgslPackMeta = meta.loadIndex(doc);
    let parses = 0;
    const parseNow = () => {
      parses += 1;
      return liveParse(sh);
    };
    const compactNow = () => fallback.compactWgslForMetadata(sh.wgsl);
    const rec = meta.resolveForEntry(proc, entry, 'compute', parseNow, compactNow);
    assert.ok(rec && rec.stub);
    assert.equal(parses, 0);
    assert.equal(meta.resolveForEntry(proc, { ...entry, source: 'inline' }, 'compute', parseNow, compactNow), null);

    proc._wgslPackMetaMode = 'verify';
    assert.equal(meta.resolveForEntry(proc, entry, 'compute', parseNow, compactNow), null);
    assert.equal(parses, 1);
    assert.equal(proc._wgslPackMetaStats.verifyParsedMismatches, 0);
    assert.equal(proc._wgslPackMetaStats.verifyStubMismatches, 0);
    const tampered = JSON.parse(JSON.stringify(doc));
    tampered.parsed[tampered.entries.find((r) => r[0].endsWith('1111'))[5]][1] = 7;
    proc._wgslPackMeta = meta.loadIndex(tampered);
    meta.resolveForEntry(proc, entry, 'compute', parseNow, compactNow);
    assert.equal(proc._wgslPackMetaStats.verifyParsedMismatches, 1);

    proc._wgslPackMetaMode = meta.parseMode('0');
    assert.equal(meta.resolveForEntry(proc, entry, 'compute', parseNow, compactNow), null);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('loadForPack fetches <pack>.wgslmeta.json only after installIfEnabled', async () => {
  const urls = [];
  const doc = { schema: meta.SCHEMA, version: meta.VERSION, parserVersion: meta.PARSER_VERSION, entries: [], bindings: [], parsed: [], lines: [], stubs: [] };
  const fetchFn = async (url) => {
    urls.push(url);
    return { ok: true, json: async () => doc };
  };
  const bare = {};
  assert.equal(await meta.loadForPack(bare, '/shaders/a.wgsl.pack', fetchFn), false);
  assert.deepEqual(urls, []);
  const proc = {};
  meta.installIfEnabled(proc, '1');
  assert.equal(await meta.loadForPack(proc, '/shaders/a.wgsl.pack?v=2', fetchFn), true);
  assert.deepEqual(urls, ['/shaders/a.wgsl.pack.wgslmeta.json?v=2']);
  assert.equal(proc._wgslPackMetaApi, meta);
  const off = {};
  meta.installIfEnabled(off, 'off');
  assert.equal(await meta.loadForPack(off, '/shaders/a.wgsl.pack', fetchFn), false);
});

test('lookup uses byStage, caches decodedStubs, and reuses _hitScratch on synchronous hits', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-wgslmeta-'));
  try {
    const { index } = loadedIndex(dir);
    assert.equal(index.byStage.length, 3);
    assert.equal(index.byStage[0].size, 1);
    assert.equal(index.byStage[1].size, 1);
    assert.equal(index.byStage[2].size, 1);
    assert.equal(index.decodedStubs.size, 0);

    const hit1 = index.lookup('0000000000001111', 'compute', 'cs_main', SHADERS[0].wgsl);
    assert.ok(hit1 && hit1.stub);
    const stub1 = hit1.stub;
    assert.equal(index.decodedStubs.size, 1);

    const hit2 = index.lookup('0x0000000000001111', 'compute', 'cs_main', SHADERS[0].wgsl);
    assert.strictEqual(hit2, hit1, 'synchronous hit must reuse _hitScratch');
    assert.strictEqual(hit2.stub, stub1, 'stub must be served from decodedStubs cache');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('loadForPack ignores stale in-flight fetches after destroy, clearForProcessor, or newer load', async () => {
  const doc = { schema: meta.SCHEMA, version: meta.VERSION, parserVersion: meta.PARSER_VERSION, entries: [], bindings: [], parsed: [], lines: [], stubs: [] };

  // 1. Destroyed while fetch is in flight
  let resolveFetch1;
  const proc1 = {};
  meta.installIfEnabled(proc1, '1');
  const p1 = meta.loadForPack(proc1, '/shaders/a.wgsl.pack', () => new Promise((r) => { resolveFetch1 = r; }));
  proc1._destroyed = true;
  meta.clearForProcessor(proc1);
  resolveFetch1({ ok: true, json: async () => doc });
  assert.equal(await p1, false);
  assert.equal(proc1._wgslPackMeta, null);

  // 2. Overlapping loadForPack: earlier fetch resolving late must not overwrite newer generation
  let resolveSlow;
  let resolveFast;
  const proc2 = {};
  meta.installIfEnabled(proc2, '1');
  const slowDoc = { ...doc, entries: [['0000000000001111', 2, 'cs_main', 1, 1, 0, -1]], parsed: [[[], -1, [], false]] };
  const fastDoc = { ...doc };
  const pSlow = meta.loadForPack(proc2, '/shaders/old.wgsl.pack', () => new Promise((r) => { resolveSlow = r; }));
  const pFast = meta.loadForPack(proc2, '/shaders/new.wgsl.pack', () => new Promise((r) => { resolveFast = r; }));
  resolveFast({ ok: true, json: async () => fastDoc });
  assert.equal(await pFast, true);
  assert.equal(proc2._wgslPackMeta.size, 0);
  resolveSlow({ ok: true, json: async () => slowDoc });
  assert.equal(await pSlow, false);
  assert.equal(proc2._wgslPackMeta.size, 0);

  // 3. resolveForEntry bails when _destroyed is set
  proc2._destroyed = true;
  assert.equal(meta.resolveForEntry(proc2, { source: 'pack', hashHex: '0x1111', entryPoint: 'cs_main', code: 'x' }, 'compute'), null);
});

test('loadShaderPackUrl derives sidecar URL from actual loaded URL (result.url / subgroupsPackUrl)', async () => {
  const bridge = require('../web/workers/wgpu_shader_pack_bridge.js');
  const doc = { schema: meta.SCHEMA, version: meta.VERSION, parserVersion: meta.PARSER_VERSION, entries: [], bindings: [], parsed: [], lines: [], stubs: [] };

  const fetchedA = [];
  const procA = {
    _destroyed: false,
    wgslPackCache: {
      async loadPackUrl() {
        return { url: '/shaders/subgroups.wgsl.pack' };
      },
    },
  };
  meta.installIfEnabled(procA, '1');
  await bridge.loadShaderPackUrl(procA, '/shaders/default.wgsl.pack', {
    fetch: async (u) => {
      fetchedA.push(u);
      return { ok: true, json: async () => doc };
    },
  });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(fetchedA, ['/shaders/subgroups.wgsl.pack.wgslmeta.json']);

  const fetchedB = [];
  const procB = {
    _destroyed: false,
    wgslPackCache: {
      activePackVariant: 'subgroups',
      async loadPackUrl() {
        return { mode: 'buffer' };
      },
    },
  };
  meta.installIfEnabled(procB, '1');
  await bridge.loadShaderPackUrl(procB, '/shaders/default.wgsl.pack', {
    subgroupsPackUrl: '/shaders/sg-buf.wgsl.pack',
    fetch: async (u) => {
      fetchedB.push(u);
      return { ok: true, json: async () => doc };
    },
  });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(fetchedB, ['/shaders/sg-buf.wgsl.pack.wgslmeta.json']);
});
