#!/usr/bin/env node
'use strict';
// Precompute the worker's per-shader WGSL metadata for a WGPK pack (#2419), and check it.
//
//   node tools/wgsl_pack_meta.cjs write  --pack <x.wgsl.pack> [--out <x.wgsl.pack.wgslmeta.json>]
//   node tools/wgsl_pack_meta.cjs verify --pack <x.wgsl.pack> [--meta <file>] [--sample N] [--seed S]
//
// `write` runs the worker's own JS (wgsl_binding_parser.js via bind_group_packet_codec.js and
// wgpu_fallback_shaders.js) over every pack entry, with the same inputs the worker uses: entry point
// from extractWgslEntryPoint, RT BVH prelude and subgroup diagnostic applied before the parse, and the
// compaction stub from the untouched pack WGSL. The output is the sidecar wgsl_pack_meta.js loads.
// `verify` re-runs the JS parse in a fresh process, looks every entry up through the worker's lookup
// path, and reports mismatches. Output is aggregate counts only (no hashes or shader text).
const fs = require('node:fs');
const path = require('node:path');

const WORKERS = path.join(__dirname, '..', 'web', 'workers');
const wgpk = require(path.join(WORKERS, 'wgpk_binary_format.js'));
const codec = require(path.join(WORKERS, 'bind_group_packet_codec.js'));
const fallback = require(path.join(WORKERS, 'wgpu_fallback_shaders.js'));
const meta = require(path.join(WORKERS, 'wgsl_pack_meta.js'));

const STAGE_NAMES = ['vertex', 'fragment', 'compute'];

function parseArgs(argv) {
  const out = { cmd: argv[0] };
  for (let i = 1; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, '');
    out[key] = argv[i + 1];
  }
  return out;
}

function readExact(fd, length, position) {
  const buf = Buffer.allocUnsafe(length);
  let done = 0;
  while (done < length) {
    const n = fs.readSync(fd, buf, done, length - done, position + done);
    if (n === 0) throw new Error('pack truncated');
    done += n;
  }
  return buf;
}

function openPack(packPath) {
  const fd = fs.openSync(packPath, 'r');
  const size = fs.fstatSync(fd).size;
  const header = wgpk.parseWgpkHeader(new Uint8Array(readExact(fd, 16, 0)));
  const table = new Uint8Array(readExact(fd, header.dataStart, 0));
  const { rawEntries } = wgpk.parseWgpkEntryTable(table, header, size);
  return { fd, size, entries: rawEntries };
}

function hashHex(hash) {
  return BigInt.asUintN(64, BigInt(hash)).toString(16).padStart(16, '0');
}

/** The worker's inputs and outputs for one pack entry (see wgpu_resource_shader_compile_ops.js). */
function computeEntry(raw, stageCode) {
  const stageName = STAGE_NAMES[stageCode];
  const entryPoint = fallback.extractWgslEntryPoint(raw, stageCode);
  let code = fallback.applyRtBvhPreludeIfNeeded(raw);
  if (code.indexOf('enable subgroups;') >= 0 && code.indexOf('subgroup_uniformity') < 0) {
    const at = code.indexOf('enable subgroups;') + 'enable subgroups;'.length;
    code = code.slice(0, at) + '\ndiagnostic(off, subgroup_uniformity);' + code.slice(at);
  }
  const parsed = codec.parseWgslStaticReachableBindings(code, stageName, entryPoint || null);
  const stub = raw.length > fallback.COMPACT_WGSL_THRESHOLD_CHARS ? fallback.compactWgslForMetadata(raw) : null;
  return { stageName, entryPoint, parsed, stub };
}

function forEachEntry(pack, indices, fn) {
  const decoder = new TextDecoder('utf-8');
  const started = Date.now();
  for (let n = 0; n < indices.length; n += 1) {
    const e = pack.entries[indices[n]];
    if (!e || e.length === 0) continue;
    const raw = decoder.decode(readExact(pack.fd, e.length, e.offset));
    fn(e, raw);
    if ((n + 1) % 2000 === 0) {
      process.stderr.write(`  ${n + 1}/${indices.length} (${((Date.now() - started) / 1000).toFixed(0)} s)\n`);
    }
  }
}

// Worker SHADER_STAGE codes (vertex 0, fragment 1, compute 2); WGPK's own stage codes differ.
function stageCodeOf(e) {
  return meta.STAGE_CODES[e.stage];
}

function cmdWrite(args) {
  const pack = openPack(args.pack);
  const out = args.out || `${args.pack}${meta.SIDECAR_SUFFIX}`;
  const bindingIdx = new Map();
  const parsedIdx = new Map();
  const lineIdx = new Map();
  const stubIdx = new Map();
  const intern = (map, table, key, value) => {
    let i = map.get(key);
    if (i === undefined) {
      i = table.length;
      map.set(key, i);
      table.push(value);
    }
    return i;
  };
  const doc = {
    schema: meta.SCHEMA,
    version: meta.VERSION,
    parserVersion: meta.PARSER_VERSION,
    packBytes: pack.size,
    packEntries: pack.entries.length,
    compactThresholdChars: fallback.COMPACT_WGSL_THRESHOLD_CHARS,
    entries: [],
    bindings: [],
    parsed: [],
    lines: [],
    stubs: [],
  };
  let failed = 0;
  forEachEntry(pack, pack.entries.map((_, i) => i), (e, raw) => {
    const stageCode = stageCodeOf(e);
    let r;
    try {
      r = computeEntry(raw, stageCode);
    } catch (_) {
      failed += 1; // the worker would catch the same throw and leave the shader unparsed
      return;
    }
    const enc = meta.encodeParsed(r.parsed);
    enc[0] = enc[0].map(([g, list]) => [g, list.map((b) => intern(bindingIdx, doc.bindings, JSON.stringify(b), b))]);
    const p = intern(parsedIdx, doc.parsed, JSON.stringify(enc), enc);
    const s =
      r.stub === null
        ? -1
        : intern(stubIdx, doc.stubs, r.stub, r.stub.split('\n').map((l) => intern(lineIdx, doc.lines, l, l)));
    doc.entries.push([hashHex(e.hash), stageCode, r.entryPoint || '', raw.length, meta.contentFingerprint(raw), p, s]);
  });
  fs.closeSync(pack.fd);
  fs.writeFileSync(out, JSON.stringify(doc));
  const bytes = fs.statSync(out).size;
  console.log(
    `wrote ${doc.entries.length} records (${doc.parsed.length} distinct binding sets, ` +
      `${doc.stubs.length} distinct stubs, ${failed} parse failures), ${(bytes / 1048576).toFixed(1)} MiB`
  );
}

function sampleIndices(count, sample, seed) {
  const all = Array.from({ length: count }, (_, i) => i);
  if (!(sample > 0) || sample >= count) return all;
  let state = seed >>> 0 || 1;
  for (let i = count - 1; i > 0; i -= 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = state % (i + 1);
    [all[i], all[j]] = [all[j], all[i]];
  }
  return all.slice(0, sample).sort((a, b) => a - b);
}

function cmdVerify(args) {
  const pack = openPack(args.pack);
  const metaPath = args.meta || `${args.pack}${meta.SIDECAR_SUFFIX}`;
  const index = meta.loadIndex(JSON.parse(fs.readFileSync(metaPath, 'utf8')));
  if (index === null) throw new Error('sidecar schema/version/parserVersion does not match this checkout');
  const indices = sampleIndices(pack.entries.length, Number(args.sample || 0), Number(args.seed || 1));
  const c = { checked: 0, noRecord: 0, parsedMismatch: 0, stubMismatch: 0, parseThrows: 0, parseMs: 0, lookupMs: 0 };
  forEachEntry(pack, indices, (e, raw) => {
    c.checked += 1;
    const stageCode = stageCodeOf(e);
    let live;
    const t0 = performance.now();
    try {
      live = computeEntry(raw, stageCode);
    } catch (_) {
      c.parseThrows += 1;
      return;
    }
    const t1 = performance.now();
    const rec = index.lookup(hashHex(e.hash), live.stageName, live.entryPoint, raw);
    c.lookupMs += performance.now() - t1;
    c.parseMs += t1 - t0;
    if (rec === null) {
      c.noRecord += 1;
      return;
    }
    if (meta.serializeParsed(rec.parsed) !== meta.serializeParsed(live.parsed)) c.parsedMismatch += 1;
    if (rec.stub !== live.stub) c.stubMismatch += 1;
  });
  fs.closeSync(pack.fd);
  console.log(
    `checked ${c.checked} of ${pack.entries.length} entries: ${c.noRecord} without a record, ` +
      `${c.parsedMismatch} binding mismatches, ${c.stubMismatch} stub mismatches, ${c.parseThrows} parse throws; ` +
      `JS parse+compact ${c.parseMs.toFixed(0)} ms, sidecar lookup ${c.lookupMs.toFixed(0)} ms`
  );
  if (c.noRecord + c.parsedMismatch + c.stubMismatch > 0) process.exitCode = 1;
}

const args = parseArgs(process.argv.slice(2));
if (!args.pack || (args.cmd !== 'write' && args.cmd !== 'verify')) {
  console.error('usage: wgsl_pack_meta.cjs write|verify --pack <x.wgsl.pack> [--out|--meta <file>] [--sample N]');
  process.exit(2);
}
if (args.cmd === 'write') cmdWrite(args);
else cmdVerify(args);
