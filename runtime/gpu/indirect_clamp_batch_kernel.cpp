// Wave 6B: Multi-command batched indirect clamp compute WGSL builder (#2419).
#include "gpu/indirect_clamp_batch_kernel.h"

#include <string>

namespace playgta6::gpu::bridge {

const char* indirect_clamp_batched_wgsl() noexcept {
    // One invocation per BatchedClampEntry (up to 64 entries per @workgroup_size(64) workgroup).
    // Each thread `gid.x < params.entry_count` reads `params.entries[gid.x]` and clamps its
    // `max_count` commands (typically 1 for single-command ExecuteIndirect runs) from `src` into
    // `dst[entry.dst_word_offset ..]` with 100% bit-exact parity against indirect_clamp_wgsl().
    //
    // Bindings (group 0):
    //   0: var<storage, read>       params : BatchedClampParams (16B header + runtime-sized entries)
    //   1: var<storage, read>       src    : array<u32>         (guest indirect argument buffer)
    //   2: var<storage, read>       cnt    : array<u32>         (guest indirect count buffer)
    //   3: var<storage, read_write> dst    : array<u32>         (clamped indirect ring buffer)
    //   4: var<storage, read_write> stats  : array<atomic<u32>> (dispatch oversize/cut/split stats)
    return R"(const EXPECT_KIND: u32 = 0xFFFFFFFFu;
const MAX_DRAW_WORK: u32 = 67108864u;
const MAX_GROUPS: u32 = 262144u;
const MAX_DIM: u32 = 65535u;
const MAX_SPLIT_GROUPS: u32 = 4194304u;
const MAX_BOGUS_DIM: u32 = 16777216u;
const MAX_RECTLIST_START_RECTS: u32 = 715827882u;
const FLAG_HAS_COUNT: u32 = 1u;

struct BatchedClampEntry {
    src_word_offset: u32,
    dst_word_offset: u32,
    count_word_offset: u32,
    max_count: u32,
    stride_words: u32,
    index_limit: u32,
    group_limit: u32,
    flags: u32,
}

struct BatchedClampParams {
    entry_count: u32,
    kind: u32,
    batch_flags: u32,
    reserved: u32,
    entries: array<BatchedClampEntry>,
}

@group(0) @binding(0) var<storage, read> params: BatchedClampParams;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> cnt: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;

fn cut_instances(per_instance: u32, instances: u32) -> u32 {
    if (per_instance == 0u || instances <= MAX_DRAW_WORK / per_instance) {
        return instances;
    }
    return max(MAX_DRAW_WORK / per_instance, 1u);
}

fn note_dispatch(x: u32, y: u32, z: u32, gx: u32, gy: u32, gz: u32, tag: u32) {
    if (x == 0u || y == 0u || z == 0u) {
        return;
    }
    if (x > MAX_DIM || y > MAX_DIM || z > MAX_DIM) {
        atomicAdd(&stats[0], 1u);
        atomicMax(&stats[1], x);
        if (tag != 0u) {
            for (var s = 0u; s < 16u; s = s + 1u) {
                let idx = 4u + s * 2u;
                let cur = atomicLoad(&stats[idx]);
                if (cur == tag) {
                    atomicMax(&stats[idx + 1u], x);
                    break;
                }
                if (cur == 0u) {
                    let r = atomicCompareExchangeWeak(&stats[idx], 0u, tag);
                    if (r.exchanged || r.old_value == tag) {
                        atomicMax(&stats[idx + 1u], x);
                        break;
                    }
                }
            }
        }
    }
    if (gx < x || gy < y || gz < z) {
        atomicAdd(&stats[2], 1u);
    }
}

fn split_dispatch(out: u32, rx: u32, ry: u32, rz: u32, slots: u32, tag: u32) {
    let bogus = rx > MAX_BOGUS_DIM || ry > MAX_BOGUS_DIM || rz > MAX_BOGUS_DIM;
    var x = select(min(rx, slots * MAX_DIM), min(rx, MAX_DIM), bogus);
    var y = min(ry, MAX_DIM);
    var z = min(rz, MAX_DIM);
    if (x == 0u || y == 0u || z == 0u) {
        x = 0u;
        y = 1u;
        z = 1u;
    } else {
        if (x > MAX_SPLIT_GROUPS / (y * z)) {
            x = max(MAX_SPLIT_GROUPS / (y * z), 1u);
        }
        note_dispatch(rx, ry, rz, x, y, z, tag);
        if (x > MAX_DIM) {
            atomicAdd(&stats[3], 1u);
        }
    }
    let dst_len = arrayLength(&dst);
    for (var k = 0u; k < slots; k = k + 1u) {
        let s = out + k * 64u;
        if (s < out || s >= dst_len || 12u > dst_len - s) {
            return;
        }
        let b = k * MAX_DIM;
        var xk = 0u;
        if (b < x) {
            xk = min(x - b, MAX_DIM);
        }
        dst[s] = xk;
        dst[s + 1u] = y;
        dst[s + 2u] = z;
        dst[s + 3u] = 0u;
        dst[s + 4u] = b;
        dst[s + 5u] = 0u;
        dst[s + 6u] = 0u;
        dst[s + 7u] = 0u;
        dst[s + 8u] = x;
        dst[s + 9u] = y;
        dst[s + 10u] = z;
        dst[s + 11u] = 0u;
    }
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.entry_count || idx >= arrayLength(&params.entries)) {
        return;
    }
    let e = params.entries[idx];
    let kind = params.kind;
    var words = 4u;
    var out_words = 4u;
    if (kind == 1u) {
        words = 5u;
        out_words = 5u;
    } else if (kind == 6u) {
        words = 5u;
        out_words = 4u;
    } else if (kind == 2u || kind == 5u) {
        words = 3u;
        out_words = 3u;
    } else if (kind == 3u) {
        words = 3u;
        out_words = 7u;
    }
    var n = e.max_count;
    if ((e.flags & FLAG_HAS_COUNT) != 0u) {
        n = 0u;
        if (e.count_word_offset < arrayLength(&cnt)) {
            n = min(cnt[e.count_word_offset], e.max_count);
        }
    }
    let kind_ok = EXPECT_KIND == 0xFFFFFFFFu || kind == EXPECT_KIND;
    let slots = clamp(e.index_limit & 0xFFu, 1u, 32u);
    let shader_tag = e.index_limit >> 8u;
    let src_len = arrayLength(&src);
    let dst_len = arrayLength(&dst);
    for (var cmd = 0u; cmd < e.max_count; cmd = cmd + 1u) {
        let base = e.src_word_offset + cmd * e.stride_words;
        let src_ok = base >= e.src_word_offset && base < src_len && words <= src_len - base;
        let live = kind_ok && cmd < n && src_ok;
        var out = e.dst_word_offset + cmd * out_words;
        if (kind == 5u) {
            out = e.dst_word_offset + cmd * slots * 64u;
        }
        if (out < e.dst_word_offset || out >= dst_len || out_words > dst_len - out) {
            continue;
        }
        if (kind == 5u) {
            var rx = 0u;
            var ry = 0u;
            var rz = 0u;
            if (live) {
                rx = src[base];
                ry = src[base + 1u];
                rz = src[base + 2u];
            }
            split_dispatch(out, rx, ry, rz, slots, shader_tag);
            continue;
        }
        if (!live) {
            for (var k = 0u; k < out_words; k = k + 1u) {
                dst[out + k] = 0u;
            }
            continue;
        }
        if (kind == 0u) {
            let vertices = min(src[base], MAX_DRAW_WORK);
            dst[out] = vertices;
            dst[out + 1u] = cut_instances(vertices, src[base + 1u]);
            dst[out + 2u] = src[base + 2u];
            dst[out + 3u] = src[base + 3u];
        } else if (kind == 4u) {
            let rects = min(src[base] / 3u, MAX_DRAW_WORK / 6u);
            let vertices = rects * 6u;
            dst[out] = vertices;
            dst[out + 1u] = cut_instances(vertices, src[base + 1u]);
            let start_rects = min(src[base + 2u] / 3u, MAX_RECTLIST_START_RECTS);
            dst[out + 2u] = start_rects * 6u;
            dst[out + 3u] = src[base + 3u];
        } else if (kind == 6u) {
            let max_rects = e.index_limit / 3u;
            let start_rects = min(src[base + 2u] / 3u, min(max_rects, MAX_RECTLIST_START_RECTS));
            let avail_rects = max_rects - start_rects;
            let rects = min(src[base] / 3u, min(avail_rects, MAX_DRAW_WORK / 6u));
            let vertices = rects * 6u;
            dst[out] = vertices;
            dst[out + 1u] = cut_instances(vertices, src[base + 1u]);
            dst[out + 2u] = start_rects * 6u;
            dst[out + 3u] = src[base + 4u];
        } else if (kind == 1u) {
            let first = src[base + 2u];
            var indices = 0u;
            if (first < e.index_limit) {
                indices = min(src[base], e.index_limit - first);
            }
            indices = min(indices, MAX_DRAW_WORK);
            dst[out] = indices;
            dst[out + 1u] = cut_instances(indices, src[base + 1u]);
            dst[out + 2u] = first;
            dst[out + 3u] = src[base + 3u];
            dst[out + 4u] = src[base + 4u];
        } else if (kind == 2u) {
            let rx = src[base];
            let ry = src[base + 1u];
            let rz = src[base + 2u];
            var x = min(rx, e.group_limit);
            var y = min(ry, e.group_limit);
            var z = min(rz, e.group_limit);
            if (x == 0u || y == 0u || z == 0u) {
                x = 0u;
                y = 1u;
                z = 1u;
            } else {
                if (y > MAX_GROUPS / x) {
                    y = max(MAX_GROUPS / x, 1u);
                }
                if (z > MAX_GROUPS / (x * y)) {
                    z = max(MAX_GROUPS / (x * y), 1u);
                }
                note_dispatch(rx, ry, rz, x, y, z, shader_tag);
            }
            dst[out] = x;
            dst[out + 1u] = y;
            dst[out + 2u] = z;
        } else if (kind == 3u) {
            let total = min(e.group_limit, MAX_GROUPS);
            var x = min(min(src[base], MAX_DIM), total);
            var y = min(src[base + 1u], MAX_DIM);
            var z = min(src[base + 2u], MAX_DIM);
            if (x == 0u || y == 0u || z == 0u) {
                x = 0u;
                y = 1u;
                z = 1u;
            }
            if (x != 0u && y > total / x) {
                y = max(total / x, 1u);
            }
            if (x != 0u && z > total / (x * y)) {
                z = max(total / (x * y), 1u);
            }
            dst[out] = x;
            dst[out + 1u] = y;
            dst[out + 2u] = z;
            dst[out + 3u] = x * y * z * e.index_limit;
            dst[out + 4u] = 1u;
            dst[out + 5u] = 0u;
            dst[out + 6u] = 0u;
        } else {
            for (var k = 0u; k < out_words; k = k + 1u) {
                var v = 0u;
                if (k < words) {
                    v = src[base + k];
                }
                dst[out + k] = v;
            }
        }
    }
}
)";
}

std::string indirect_clamp_batched_wgsl_for_kind(uint32_t kind) {
    std::string wgsl = indirect_clamp_batched_wgsl();
    static constexpr char kAny[] = "const EXPECT_KIND: u32 = 0xFFFFFFFFu;";
    const size_t at = wgsl.find(kAny);
    if (at != std::string::npos) {
        wgsl.replace(at, sizeof(kAny) - 1, "const EXPECT_KIND: u32 = " + std::to_string(kind) + "u;");
    }
    return wgsl;
}

}  // namespace playgta6::gpu::bridge
