// #2419: collectReachableWgslNames (tracked-names walk used by parseWgslStaticReachableBindings)
// must give the same reachability as the full-token reference walk collectReachableWgslIdents,
// for every @group/@binding var name and function name. Synthetic WGSL only.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const parser = require('../web/workers/wgsl_binding_parser.js');
const { scanWgslModuleInfo, collectReachableWgslNames } = parser._internals;

// Reference: the previous full-token walk, verbatim from wgsl_binding_parser.js before #2419
// replaced it with collectReachableWgslNames.
const WGSL_NON_REF_KEYWORDS = new Set([
  'if', 'else', 'for', 'while', 'loop', 'switch', 'case', 'default', 'break', 'continue', 'continuing',
  'return', 'discard', 'true', 'false', 'struct', 'alias', 'fn', 'enable', 'requires', 'diagnostic',
]);
const isWgslWsCode = (c) => c === 32 || c === 9 || c === 10 || c === 13 || c === 12;
const isWgslIdentStartCode = (c) => (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
const isWgslIdentCharCode = (c) => isWgslIdentStartCode(c) || (c >= 48 && c <= 57);
function skipWgslWs(src, pos, len) {
  let i = pos;
  while (i < len && isWgslWsCode(src.charCodeAt(i))) i += 1;
  return i;
}
function isIdentShadowedInScopes(scopes, ident) {
  for (let s = scopes.length - 1; s >= 0; s -= 1) {
    const set = scopes[s];
    if (set && set.has(ident)) return true;
  }
  return false;
}
function collectReachableWgslIdents(cleaned, fnMap, roots) {
  const reachableIdents = new Set();
  const visitedFns = new Set();
  const queue = [];
  for (let r = 0; r < roots.length; r += 1) {
    const fn = roots[r];
    if (fn && !visitedFns.has(fn.name)) {
      visitedFns.add(fn.name);
      queue.push(fn);
    }
  }
  while (queue.length > 0) {
    const fn = queue.shift();
    const start = fn.bodyStart;
    const end = fn.bodyEnd;
    const scopes = [fn.paramNames || null, null];
    let pendingLocalName = null;
    let i = start;
    while (i < end) {
      const c = cleaned.charCodeAt(i);
      if (c === 123 /* '{' */) {
        scopes.push(null);
        i += 1;
        continue;
      }
      if (c === 125 /* '}' */) {
        if (scopes.length > 1) scopes.pop();
        pendingLocalName = null;
        i += 1;
        continue;
      }
      if (c === 59 /* ';' */) {
        if (pendingLocalName !== null) {
          const topIdx = scopes.length - 1;
          let topSet = scopes[topIdx];
          if (!topSet) {
            topSet = new Set();
            scopes[topIdx] = topSet;
          }
          topSet.add(pendingLocalName);
          pendingLocalName = null;
        }
        i += 1;
        continue;
      }
      if (isWgslIdentStartCode(c)) {
        const prevChar = i > start ? cleaned.charCodeAt(i - 1) : 0;
        const tokStart = i;
        i += 1;
        while (i < end && isWgslIdentCharCode(cleaned.charCodeAt(i))) i += 1;
        if (prevChar === 46 /* '.' */) continue;
        const tok = cleaned.slice(tokStart, i);
        if (tok === 'let' || tok === 'const' || tok === 'var') {
          let q = skipWgslWs(cleaned, i, end);
          if (tok === 'var' && q < end && cleaned.charCodeAt(q) === 60 /* '<' */) {
            const closeA = cleaned.indexOf('>', q + 1);
            if (closeA !== -1 && closeA < end) {
              q = skipWgslWs(cleaned, closeA + 1, end);
            }
          }
          if (q < end && isWgslIdentStartCode(cleaned.charCodeAt(q))) {
            const localStart = q;
            q += 1;
            while (q < end && isWgslIdentCharCode(cleaned.charCodeAt(q))) q += 1;
            pendingLocalName = cleaned.slice(localStart, q);
            i = q;
          }
          continue;
        }
        if (WGSL_NON_REF_KEYWORDS.has(tok)) continue;
        if (isIdentShadowedInScopes(scopes, tok)) continue;
        reachableIdents.add(tok);
        const targetFn = fnMap.get(tok);
        if (targetFn && !visitedFns.has(tok)) {
          const afterWs = skipWgslWs(cleaned, i, end);
          if (afterWs < end && cleaned.charCodeAt(afterWs) === 40 /* '(' */) {
            visitedFns.add(tok);
            queue.push(targetFn);
          }
        }
        continue;
      }
      i += 1;
    }
  }
  return reachableIdents;
}

function rootsFor(info, stage) {
  return info.fnList.filter((fn) => (stage ? fn.stage === stage : fn.stage !== null));
}

function trackedNames(info) {
  const names = new Set(info.fnMap.keys());
  for (const decl of info.varDecls) names.add(decl.varName);
  return names;
}

function assertSameReachability(src, stage = null) {
  const info = scanWgslModuleInfo(src);
  assert.ok(info, 'module scans');
  const roots = rootsFor(info, stage);
  const reference = collectReachableWgslIdents(info.cleaned, info.fnMap, roots);
  const names = trackedNames(info);
  const fast = collectReachableWgslNames(info.cleaned, info.fnMap, roots, names);
  for (const name of names) {
    assert.equal(fast.has(name), reference.has(name), `reachability of ${name}`);
  }
  for (const name of fast) assert.ok(names.has(name), `only tracked names are returned (${name})`);
  return fast;
}

test('helpers, shadowing, locals, field access and dead decls match the reference walk', () => {
  const src = `
struct S { a: vec4<f32>, u0: vec4<f32> };
@group(0) @binding(0) var<uniform> u0: S;
@group(0) @binding(1) var<uniform> u1: S;
@group(0) @binding(2) var t0: texture_2d<f32>;
@group(0) @binding(3) var s0: sampler;
@group(1) @binding(0) var<storage, read> sb: array<u32>;
@group(1) @binding(1) var<storage, read_write> dead_rw: array<u32>;
@group(2) @binding(0) var t1: texture_2d<f32>;
fn helper(t1: f32) -> f32 { let u1 = t1; return u1 + f32(sb[0]); }
fn unused() -> f32 { return f32(dead_rw[0]); }
fn passthrough() -> f32 { return helper(1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> {
  var<function> acc = u0.u0 + u0.a;
  { let t0 = 1.0; acc = acc * t0; }
  let x = passthrough;
  return acc + textureSample(t0, s0, vec2<f32>(0.0)) + vec4<f32>(passthrough());
}
@vertex fn vs_main() -> @builtin(position) vec4<f32> { return textureLoad(t1, vec2<i32>(0), 0); }
`;
  const frag = assertSameReachability(src, 'fragment');
  assert.ok(frag.has('u0') && frag.has('t0') && frag.has('s0') && frag.has('sb'));
  assert.ok(!frag.has('u1'), 'shadowed by a param/local in a helper');
  assert.ok(!frag.has('dead_rw') && !frag.has('t1'));
  const vert = assertSameReachability(src, 'vertex');
  assert.ok(vert.has('t1') && !vert.has('t0'));
  assertSameReachability(src, null);
});

test('names with colliding hashes are told apart', () => {
  // "Aa"/"BB" and "AaAa"/"BBBB" collide under the 31-multiplier string hash.
  const src = `
@group(0) @binding(0) var<uniform> Aa: vec4<f32>;
@group(0) @binding(1) var<uniform> BB: vec4<f32>;
@group(0) @binding(2) var<uniform> AaAa: vec4<f32>;
@group(0) @binding(3) var<uniform> BBBB: vec4<f32>;
@compute @workgroup_size(1) fn cs_main() { let BBBB = 1.0; _ = Aa + vec4<f32>(BBBB); _ = AaAa; }
`;
  const got = assertSameReachability(src, 'compute');
  assert.deepEqual([...got].filter((n) => n !== 'cs_main').sort(), ['Aa', 'AaAa']);
});

test('parseWgslStaticReachableBindings output is unchanged on a synthetic module', () => {
  const src = `
struct P { m: mat4x4<f32>, v: vec4<f32> };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(3) var<uniform> unused_cb: P;
@compute @workgroup_size(8) fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
  out_buf[id.x] = u32(dot(p.v, data[id.x]));
}
`;
  const res = parser.parseWgslStaticReachableBindings(src, 'compute', 'cs_main');
  const g0 = res.byGroup.get(0).map((e) => ({ ...e }));
  assert.deepEqual(g0, [
    { binding: 0, kind: 'uniform', minBindingSize: 80 },
    { binding: 1, kind: 'read-only-storage', minBindingSize: 16 },
    { binding: 2, kind: 'storage', minBindingSize: 4 },
  ]);
  assert.equal(res.maxReachableGroup, 0);
  assert.deepEqual([...res.hadDeadDeclsByGroup], [0]);
  assert.equal(res.hasFunctions, true);
});

test('randomized synthetic modules match the reference walk', () => {
  let seed = 0x2419;
  const rnd = (n) => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return seed % n;
  };
  const vars = ['a', 'b', 'Aa', 'BB', 'tex0', 'samp0', 'cb0', 'cb1', 'buf_x', 'buf_y'];
  for (let iter = 0; iter < 200; iter += 1) {
    const decls = vars.map((v, i) => `@group(${i % 4}) @binding(${i}) var<uniform> ${v}: vec4<f32>;`);
    const fnCount = 1 + rnd(5);
    const fns = [];
    for (let f = 0; f < fnCount; f += 1) {
      const stmts = [];
      for (let s = 0; s < 1 + rnd(6); s += 1) {
        const v = vars[rnd(vars.length)];
        switch (rnd(7)) {
          case 0: stmts.push(`let ${v} = 1.0;`); break;
          case 1: stmts.push(`var<function> ${v}: f32 = 0.0;`); break;
          case 2: stmts.push(`{ const ${v} = 2.0; _ = ${v}; }`); break;
          case 3: stmts.push(`_ = x.${v};`); break;
          case 4: stmts.push(f + 1 < fnCount ? `_ = h${f + 1 + rnd(fnCount - f - 1)}(${v});` : `_ = ${v};`); break;
          case 5: stmts.push(`_ = h${rnd(fnCount)};`); break;
          default: stmts.push(`_ = ${v} + ${vars[rnd(vars.length)]};`);
        }
      }
      const param = rnd(3) === 0 ? `${vars[rnd(vars.length)]}: f32` : 'q: f32';
      fns.push(`fn h${f}(${param}) -> f32 { ${stmts.join(' ')} return 0.0; }`);
    }
    fns.push(`@compute @workgroup_size(1) fn cs_main() { _ = h0(1.0); _ = ${vars[rnd(vars.length)]}; }`);
    assertSameReachability(`${decls.join('\n')}\n${fns.join('\n')}\n`, 'compute');
  }
});
