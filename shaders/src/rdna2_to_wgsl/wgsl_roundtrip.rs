//! Release-mode WGSL round-trip check (#3378, ROADMAP S4): the final WGSL text a stage ships
//! (header comments, minification and all) is parsed again with Naga's WGSL frontend and
//! validated before it may enter a pack. Pack runs report the time this costs
//! ([`roundtrip_stats`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::wave_emul::WGSL_SUBGROUPS_ENABLE;

use super::types::Rdna2TranslateError;
use super::wgsl_emit::webgpu_validator;

/// For `rt_arena` shaders, the runtime-owned v1 RT prelude is prepended before parsing, matching
/// runtime behavior.
const RT_PRELUDE_V1: &str = r#"// pg6 runtime prelude, version 1 (rt_bvh.h kPreludeVersion). Group 3, bindings 16-21: contract C3.
@group(3) @binding(16) var<storage, read_write> pg6_arena0: array<u32>;
@group(3) @binding(17) var<storage, read_write> pg6_arena1: array<u32>;
@group(3) @binding(18) var<storage, read_write> pg6_arena2: array<u32>;
@group(3) @binding(19) var<storage, read_write> pg6_arena3: array<u32>;
@group(3) @binding(20) var<storage, read> pg6_arena_dir: array<u32>;
@group(3) @binding(21) var<storage, read_write> pg6_rt_stats: array<atomic<u32>>;

fn pg6_load32(addr: vec2<u32>) -> u32 {
    let page = (addr.x >> 16u) | ((addr.y & 0xffu) << 16u);
    let t = pg6_arena_dir[page >> 12u];
    if (t == 0u) {
        atomicAdd(&pg6_rt_stats[0], 1u);
        return 0u;
    }
    let e = pg6_arena_dir[4096u + (t - 1u) * 4096u + (page & 0xfffu)];
    if ((e & 0x80000000u) == 0u) {
        atomicAdd(&pg6_rt_stats[0], 1u);
        return 0u;
    }
    let w = (e & 0x1fffffffu) * 16384u + ((addr.x & 0xffffu) >> 2u);
    switch ((e >> 29u) & 3u) {
        case 0u: { return pg6_arena0[w]; }
        case 1u: { return pg6_arena1[w]; }
        case 2u: { return pg6_arena2[w]; }
        default: { return pg6_arena3[w]; }
    }
}

fn pg6_add40(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    var carry = 0u;
    if (lo < a.x) { carry = 1u; }
    return vec2<u32>(lo, (a.y + b.y + carry) & 0xffu);
}

fn pg6_addr_off(a: vec2<u32>, off: u32) -> vec2<u32> {
    return pg6_add40(a, vec2<u32>(off, 0u));
}

fn pg6_f(a: vec2<u32>, off: u32) -> f32 {
    return bitcast<f32>(pg6_load32(pg6_addr_off(a, off)));
}

fn pg6_slab(mn: vec3<f32>, mx: vec3<f32>, o: vec3<f32>, inv: vec3<f32>, extent: f32) -> vec2<f32> {
    var lo = 0.0;
    var hi = extent;
    for (var a = 0u; a < 3u; a = a + 1u) {
        if (mn[a] > mx[a]) {
            return vec2<f32>(0.0, 0.0);
        }
        let t0 = (mn[a] - o[a]) * inv[a];
        let t1 = (mx[a] - o[a]) * inv[a];
        if (t0 != t0 || t1 != t1) {
            continue;
        }
        var a0 = t1;
        var a1 = t0;
        if (t0 < t1) {
            a0 = t0;
            a1 = t1;
        }
        if (a0 > lo) { lo = a0; }
        if (a1 < hi) { hi = a1; }
    }
    if (lo <= hi) {
        return vec2<f32>(1.0, lo);
    }
    return vec2<f32>(0.0, 0.0);
}

fn pg6_tri_miss() -> vec4<u32> {
    return vec4<u32>(0x7f800000u, 0x3f800000u, 0u, 0u);
}

fn pg6_vec_nan(v: vec3<f32>) -> bool {
    return v.x != v.x || v.y != v.y || v.z != v.z;
}

fn pg6_triangle(addr: vec2<u32>, kind: u32, o: vec3<f32>, d: vec3<f32>) -> vec4<u32> {
    var vi = vec3<u32>(0u, 1u, 2u);
    if (kind == 1u) { vi = vec3<u32>(1u, 3u, 2u); }
    if (kind == 2u) { vi = vec3<u32>(2u, 3u, 4u); }
    if (kind == 3u) { vi = vec3<u32>(2u, 4u, 0u); }
    var v: array<vec3<f32>, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let b = vi[i] * 12u;
        v[i] = vec3<f32>(pg6_f(addr, b), pg6_f(addr, b + 4u), pg6_f(addr, b + 8u)) - o;
    }
    var kz = 0u;
    var az = abs(d.x);
    if (abs(d.y) > az) { kz = 1u; az = abs(d.y); }
    if (abs(d.z) > az) { kz = 2u; }
    let dz = d[kz];
    if (dz == 0.0) {
        return pg6_tri_miss();
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kx + 1u) % 3u;
    if (dz < 0.0) {
        let t = kx;
        kx = ky;
        ky = t;
    }
    let sx = d[kx] / dz;
    let sy = d[ky] / dz;
    let sz = 1.0 / dz;
    var px: array<f32, 3>;
    var py: array<f32, 3>;
    var pz: array<f32, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        px[i] = v[i][kx] - sx * v[i][kz];
        py[i] = v[i][ky] - sy * v[i][kz];
        pz[i] = sz * v[i][kz];
    }
    let u = px[2] * py[1] - py[2] * px[1];
    let vv = px[0] * py[2] - py[0] * px[2];
    let w = px[1] * py[0] - py[1] * px[0];
    if ((u < 0.0 || vv < 0.0 || w < 0.0) && (u > 0.0 || vv > 0.0 || w > 0.0)) {
        return pg6_tri_miss();
    }
    let det = u + vv + w;
    let t_num = u * pz[0] + vv * pz[1] + w * pz[2];
    if (det == 0.0 || det != det || t_num != t_num || u != u || vv != vv || w != w) {
        return pg6_tri_miss();
    }
    let sel = (pg6_load32(pg6_addr_off(addr, 60u)) >> (8u * kind)) & 0xffu;
    var wt = array<f32, 4>(u, vv, w, 0.0);
    return vec4<u32>(bitcast<u32>(t_num), bitcast<u32>(det), bitcast<u32>(wt[sel & 3u]),
                     bitcast<u32>(wt[(sel >> 2u) & 3u]));
}

fn pg6_bvh_intersect(desc: vec4<u32>, node: vec2<u32>, extent: f32, origin: vec3<f32>, dir: vec3<f32>,
                     inv_dir: vec3<f32>) -> vec4<u32> {
    let kind = node.x & 7u;
    if (kind >= 6u) {
        return pg6_tri_miss();
    }
    let nan_ray = extent != extent || pg6_vec_nan(origin) || pg6_vec_nan(dir) || pg6_vec_nan(inv_dir);
    let base = vec2<u32>(desc.x << 8u, ((desc.y & 0xffu) << 8u) | (desc.x >> 24u));
    let idx = vec2<u32>((node.x >> 3u) | (node.y << 29u), node.y >> 3u);
    let off = vec2<u32>(idx.x << 6u, (idx.y << 6u) | (idx.x >> 26u));
    let addr = pg6_add40(base, off);
    if (kind < 4u) {
        if (nan_ray) {
            return pg6_tri_miss();
        }
        return pg6_triangle(addr, kind, origin, dir);
    }
    if (nan_ray) {
        return vec4<u32>(0xffffffffu);
    }
    var ptr: array<u32, 4>;
    var key: array<f32, 4>;
    var hit: array<bool, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        ptr[i] = pg6_load32(pg6_addr_off(addr, 4u * i));
        var mn: vec3<f32>;
        var mx: vec3<f32>;
        if (kind == 5u) {
            let b = 16u + 24u * i;
            mn = vec3<f32>(pg6_f(addr, b), pg6_f(addr, b + 4u), pg6_f(addr, b + 8u));
            mx = vec3<f32>(pg6_f(addr, b + 12u), pg6_f(addr, b + 16u), pg6_f(addr, b + 20u));
        } else {
            let b = 16u + 12u * i;
            let a = unpack2x16float(pg6_load32(pg6_addr_off(addr, b)));
            let bb = unpack2x16float(pg6_load32(pg6_addr_off(addr, b + 4u)));
            let c = unpack2x16float(pg6_load32(pg6_addr_off(addr, b + 8u)));
            mn = vec3<f32>(a.x, a.y, bb.x);
            mx = vec3<f32>(bb.y, c.x, c.y);
        }
        key[i] = 0.0;
        hit[i] = false;
        if (ptr[i] != 0xffffffffu) {
            let s = pg6_slab(mn, mx, origin, inv_dir, extent);
            hit[i] = s.x > 0.5;
            key[i] = s.y;
        }
    }
    var out = vec4<u32>(0xffffffffu);
    let sort = (desc.y >> 31u) != 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (!hit[i]) {
            continue;
        }
        var rank = i;
        if (sort) {
            rank = 0u;
            for (var j = 0u; j < 4u; j = j + 1u) {
                if (hit[j] && (key[j] < key[i] || (key[j] == key[i] && j < i))) {
                    rank = rank + 1u;
                }
            }
        }
        out[rank] = ptr[i];
    }
    return out;
}
"#;

static ROUNDTRIP_CHECKS: AtomicU64 = AtomicU64::new(0);
static ROUNDTRIP_NANOS: AtomicU64 = AtomicU64::new(0);

/// Process-wide count and total wall time (summed over worker threads) of round-trip checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RoundtripStats {
    pub checks: u64,
    pub nanos: u64,
}

pub fn roundtrip_stats() -> RoundtripStats {
    RoundtripStats {
        checks: ROUNDTRIP_CHECKS.load(Ordering::Relaxed),
        nanos: ROUNDTRIP_NANOS.load(Ordering::Relaxed),
    }
}

/// Parse `wgsl` with `naga::front::wgsl` and validate the result against baseline WebGPU
/// capabilities (plus `SUBGROUP` when `uses_subgroups`).
pub(super) fn roundtrip_validate_wgsl(
    wgsl: &str,
    uses_subgroups: bool,
    rt_arena: bool,
) -> Result<(), Rdna2TranslateError> {
    let started = Instant::now();
    let result = roundtrip_validate_inner(wgsl, uses_subgroups, rt_arena);
    ROUNDTRIP_CHECKS.fetch_add(1, Ordering::Relaxed);
    ROUNDTRIP_NANOS.fetch_add(
        u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
    result
}

fn roundtrip_validate_inner(
    wgsl: &str,
    uses_subgroups: bool,
    rt_arena: bool,
) -> Result<(), Rdna2TranslateError> {
    let stripped: String;
    let wgsl_for_naga = if uses_subgroups {
        // Naga 30's WGSL frontend parses subgroup builtins directly but rejects the
        // `enable subgroups;` and `diagnostic(off, subgroup_uniformity);` directives;
        // strip them solely for Naga round-trip validation.
        stripped = wgsl
            .replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
            .replacen("diagnostic(off, subgroup_uniformity);
", "", 1);
        &stripped
    } else {
        wgsl
    };
    let combined: String;
    let parse_src = if rt_arena {
        // Like the runtimes (`maybe_inject_rt_bvh_prelude`, web/workers/rt_bvh_prelude.js), insert
        // the prelude after the module's leading directives: a fragment stage's
        // `diagnostic(off, derivative_uniformity);` must stay ahead of every declaration.
        let (directives, body) = wgsl_for_naga.split_at(leading_directives_end(wgsl_for_naga));
        combined = format!("{directives}{RT_PRELUDE_V1}\n{body}");
        &combined
    } else {
        wgsl_for_naga
    };
    let reparsed = naga::front::wgsl::parse_str(parse_src)
        .map_err(|err| Rdna2TranslateError::WgslParse(err.emit_to_string(parse_src)))?;
    webgpu_validator(uses_subgroups)
        .validate(&reparsed)
        .map_err(|err| Rdna2TranslateError::NagaValidation(err.emit_to_string(parse_src)))?;
    Ok(())
}

/// Byte offset just past the module's leading lines that are blank, `//` comments, or global
/// directives (`enable`, `requires`, `diagnostic`); `0` when the module starts with a declaration.
pub(super) fn leading_directives_end(wgsl: &str) -> usize {
    let mut offset = 0;
    let mut end = 0;
    for line in wgsl.split_inclusive('\n') {
        offset += line.len();
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.starts_with("enable ") || t.starts_with("requires ") || t.starts_with("diagnostic") {
            end = offset;
            continue;
        }
        break;
    }
    end
}
