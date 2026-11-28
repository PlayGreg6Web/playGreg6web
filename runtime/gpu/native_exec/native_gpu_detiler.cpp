#include "gpu/native_exec/native_gpu_detiler.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace playgta6::gpu::native_exec {

namespace {

using gfx10::SwizzleMode;

// 256B micro-tile dimensions (log2 in elements/blocks) indexed by bpp_log2 in [0..4].
constexpr uint32_t kW256Log2[5] = {4u, 4u, 3u, 3u, 2u};
constexpr uint32_t kH256Log2[5] = {4u, 3u, 3u, 2u, 2u};

struct SwizzleInfo {
    bool valid = false;
    bool is_linear = false;
    bool is_display = false;
    bool is_xor = false;
    uint32_t blk_size_log2 = 0u;  // 0 for linear, 8 for 256B, 12 for 4KB, 16 for 64KB/Var
};

constexpr SwizzleInfo classify_swizzle(SwizzleMode mode) noexcept {
    switch (mode) {
        case SwizzleMode::Linear:
            return {true, true, false, false, 0u};
        case SwizzleMode::Sw256BS:
            return {true, false, false, false, 8u};
        case SwizzleMode::Sw256BD:
            return {true, false, true, false, 8u};
        case SwizzleMode::Sw4KBS:
            return {true, false, false, false, 12u};
        case SwizzleMode::Sw4KBD:
            return {true, false, true, false, 12u};
        case SwizzleMode::Sw64KBS:
        case SwizzleMode::SwVarS:
            return {true, false, false, false, 16u};
        case SwizzleMode::Sw64KBD:
        case SwizzleMode::SwVarD:
            return {true, false, true, false, 16u};
        case SwizzleMode::Sw64KBSX:
        case SwizzleMode::SwVarSX:
            return {true, false, false, true, 16u};
        case SwizzleMode::Sw64KBDX:
        case SwizzleMode::SwVarDX:
            return {true, false, true, true, 16u};
        default:
            return {false, false, false, false, 0u};
    }
}

constexpr uint32_t bpp_to_log2(uint32_t bytes_per_block) noexcept {
    switch (bytes_per_block) {
        case 1u:  return 0u;
        case 2u:  return 1u;
        case 4u:  return 2u;
        case 8u:  return 3u;
        case 16u: return 4u;
        default:  return 0xFFu;
    }
}

constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

constexpr bool checked_align_up_u64(uint64_t value, uint64_t alignment, uint64_t* out) noexcept {
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return false;
    }
    if (value == 0u) {
        *out = 0u;
        return true;
    }
    if (value > std::numeric_limits<uint64_t>::max() - (alignment - 1u)) {
        return false;
    }
    *out = (value + alignment - 1u) & ~(alignment - 1u);
    return true;
}

struct DetilePlan {
    bool valid = false;
    SwizzleInfo swizzle{};
    uint32_t blocks_x = 0u;
    uint32_t blocks_y = 0u;
    uint32_t pitch_in_blocks = 0u;
    uint32_t tiles_per_row = 0u;
    uint32_t workgroups_x = 0u;
    uint32_t workgroups_y = 0u;
    uint32_t tight_row_bytes = 0u;
    uint32_t dst_row_pitch_bytes = 0u;
    uint32_t pipe_bank_xor = 0u;
    uint64_t src_footprint_bytes = 0u;
    uint64_t src_min_required_bytes = 0u;
    uint64_t dst_footprint_bytes = 0u;
    uint64_t tight_total_bytes = 0u;
};

DetilePlan build_plan(const NativeGpuDetileRequest& req, const NativeGpuDetileLimits& limits) noexcept {
    DetilePlan p{};

    if (req.depth != 1u || req.sample_count != 1u || req.width == 0u || req.height == 0u) {
        return p;
    }

    p.swizzle = classify_swizzle(req.swizzle_mode);
    if (!p.swizzle.valid) {
        return p;
    }

    const uint32_t bpp_log2 = bpp_to_log2(req.bytes_per_block);
    if (bpp_log2 == 0xFFu) {
        return p;
    }

    const bool is_uncompressed = (req.block_width == 1u && req.block_height == 1u);
    const bool is_bc = (req.block_width == 4u && req.block_height == 4u &&
                        (req.bytes_per_block == 8u || req.bytes_per_block == 16u));
    if (!is_uncompressed && !is_bc) {
        return p;
    }

    const uint64_t bx64 = (uint64_t{req.width} + req.block_width - 1u) / req.block_width;
    const uint64_t by64 = (uint64_t{req.height} + req.block_height - 1u) / req.block_height;
    if (bx64 == 0u || by64 == 0u || bx64 > std::numeric_limits<uint32_t>::max() ||
        by64 > std::numeric_limits<uint32_t>::max()) {
        return p;
    }
    if (bx64 * req.block_width > std::numeric_limits<uint32_t>::max() ||
        by64 * req.block_height > std::numeric_limits<uint32_t>::max()) {
        return p;
    }
    p.blocks_x = static_cast<uint32_t>(bx64);
    p.blocks_y = static_cast<uint32_t>(by64);

    p.pitch_in_blocks = req.pitch_in_blocks != 0u ? req.pitch_in_blocks : p.blocks_x;
    if (p.pitch_in_blocks < p.blocks_x) {
        return p;
    }

    if (req.in_tail) {
        if (p.swizzle.is_linear || p.swizzle.blk_size_log2 < 12u) {
            return p;
        }
    } else if (req.tail_x != 0u || req.tail_y != 0u) {
        return p;
    }

    uint64_t tight_row64 = 0u;
    if (!checked_mul_u64(p.blocks_x, req.bytes_per_block, &tight_row64) ||
        tight_row64 > std::numeric_limits<uint32_t>::max()) {
        return p;
    }
    p.tight_row_bytes = static_cast<uint32_t>(tight_row64);
    p.dst_row_pitch_bytes = NativeGpuDetiler::align_bytes_per_row(p.tight_row_bytes);
    if (p.dst_row_pitch_bytes == 0u) {
        return p;
    }

    if (!checked_mul_u64(p.dst_row_pitch_bytes, p.blocks_y, &p.dst_footprint_bytes) ||
        !checked_mul_u64(p.tight_row_bytes, p.blocks_y, &p.tight_total_bytes)) {
        return p;
    }

    if (p.swizzle.is_linear) {
        uint64_t src_row_pitch = 0u;
        if (!checked_mul_u64(p.pitch_in_blocks, req.bytes_per_block, &src_row_pitch) ||
            !checked_mul_u64(src_row_pitch, p.blocks_y, &p.src_footprint_bytes)) {
            return p;
        }
        uint64_t leading_rows = 0u;
        if (!checked_mul_u64(src_row_pitch, p.blocks_y - 1u, &leading_rows) ||
            leading_rows > std::numeric_limits<uint64_t>::max() - p.tight_row_bytes) {
            return p;
        }
        p.src_min_required_bytes = leading_rows + p.tight_row_bytes;
        p.tiles_per_row = 0u;
    } else {
        const uint32_t extra_log2 = (p.swizzle.blk_size_log2 - 8u) >> 1u;
        const uint32_t w_log2 = kW256Log2[bpp_log2] + extra_log2;
        const uint32_t h_log2 = kH256Log2[bpp_log2] + extra_log2;
        const uint64_t tile_w = uint64_t{1} << w_log2;
        const uint64_t tile_h = uint64_t{1} << h_log2;
        const uint64_t block_bytes = uint64_t{1} << p.swizzle.blk_size_log2;

        if (req.in_tail) {
            if (uint64_t{req.tail_x} + p.blocks_x > tile_w ||
                uint64_t{req.tail_y} + p.blocks_y > tile_h) {
                return p;
            }
            p.tiles_per_row = 0u;
            p.src_footprint_bytes = block_bytes;
            p.src_min_required_bytes = block_bytes;
        } else {
            const uint64_t tiles_x = (uint64_t{p.pitch_in_blocks} + tile_w - 1u) >> w_log2;
            const uint64_t tiles_y = (uint64_t{p.blocks_y} + tile_h - 1u) >> h_log2;
            if (tiles_x == 0u || tiles_y == 0u || tiles_x > std::numeric_limits<uint32_t>::max() ||
                tiles_y > std::numeric_limits<uint32_t>::max()) {
                return p;
            }
            uint64_t total_tiles = 0u;
            if (!checked_mul_u64(tiles_x, tiles_y, &total_tiles) ||
                !checked_mul_u64(total_tiles, block_bytes, &p.src_footprint_bytes)) {
                return p;
            }
            p.tiles_per_row = static_cast<uint32_t>(tiles_x);
            p.src_min_required_bytes = p.src_footprint_bytes;
        }
    }

    const uint64_t threads_x = req.bytes_per_block == 1u
                                   ? (bx64 + 3u) / 4u
                                   : (req.bytes_per_block == 2u ? (bx64 + 1u) / 2u : bx64);
    const uint64_t wg_x = (threads_x + kDetileWorkgroupSizeX - 1u) / kDetileWorkgroupSizeX;
    const uint64_t wg_y = (by64 + kDetileWorkgroupSizeY - 1u) / kDetileWorkgroupSizeY;

    if (limits.max_compute_workgroups_per_dimension == 0u ||
        limits.max_storage_buffer_binding_size == 0u ||
        limits.max_buffer_size == 0u) {
        return p;
    }
    if (wg_x == 0u || wg_y == 0u ||
        wg_x > limits.max_compute_workgroups_per_dimension ||
        wg_y > limits.max_compute_workgroups_per_dimension) {
        return p;
    }

    uint64_t src_aligned4 = 0u;
    if (!checked_align_up_u64(p.src_footprint_bytes, 4u, &src_aligned4) || src_aligned4 == 0u) {
        return p;
    }

    const uint64_t max_buf = std::min<uint64_t>(
        {limits.max_storage_buffer_binding_size, limits.max_buffer_size, uint64_t{std::numeric_limits<uint32_t>::max()}});
    if (src_aligned4 > max_buf || p.dst_footprint_bytes > max_buf) {
        return p;
    }

    p.workgroups_x = static_cast<uint32_t>(wg_x);
    p.workgroups_y = static_cast<uint32_t>(wg_y);
    p.pipe_bank_xor = p.swizzle.is_xor ? (req.pipe_bank_xor & 0xFFu) : 0u;
    p.valid = true;
    return p;
}

// 100% standard WebGPU WGSL v1.0 compute kernel (zero vendor extensions).
// Bit-exact match with runtime/gpu/gfx10_detile.cpp AMD addrlib RB+ equations.
// Race-free on 1B and 2B formats: each thread packs 4x1B or 2x2B linear elements into one u32 store.
constexpr const char* kGfx10DetileWgsl = R"WGSL(
struct DetileParams {
  blocksX: u32,
  blocksY: u32,
  bytesPerBlock: u32,
  pitchInBlocks: u32,
  swizzleMode: u32,
  pipeBankXor: u32,
  srcByteOffset: u32,
  dstByteOffset: u32,
  dstRowPitchBytes: u32,
  srcByteLimit: u32,
  tilesPerRow: u32,
  inTail: u32,
  tailX: u32,
  tailY: u32,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: DetileParams;
@group(0) @binding(1) var<storage, read> srcWords: array<u32>;
@group(0) @binding(2) var<storage, read_write> dstWords: array<u32>;

fn readSrcByte(absOff: u32) -> u32 {
  if (absOff >= params.srcByteLimit) {
    return 0u;
  }
  let wordIdx = absOff >> 2u;
  if (wordIdx >= arrayLength(&srcWords)) {
    return 0u;
  }
  return (srcWords[wordIdx] >> ((absOff & 3u) * 8u)) & 0xFFu;
}

fn readSrcU16(absOff: u32) -> u32 {
  if (params.srcByteLimit < 2u || absOff > params.srcByteLimit - 2u) {
    return 0u;
  }
  let byteRem = absOff & 3u;
  let wordIdx = absOff >> 2u;
  let totalWords = arrayLength(&srcWords);
  if (byteRem <= 2u) {
    if (wordIdx >= totalWords) {
      return 0u;
    }
    return (srcWords[wordIdx] >> (byteRem * 8u)) & 0xFFFFu;
  }
  if (wordIdx + 1u >= totalWords) {
    return 0u;
  }
  let lo = (srcWords[wordIdx] >> 24u) & 0xFFu;
  let hi = srcWords[wordIdx + 1u] & 0xFFu;
  return lo | (hi << 8u);
}

fn readSrcU32(absOff: u32) -> u32 {
  if (params.srcByteLimit < 4u || absOff > params.srcByteLimit - 4u) {
    return 0u;
  }
  let wordIdx = absOff >> 2u;
  let byteRem = absOff & 3u;
  let totalWords = arrayLength(&srcWords);
  if (byteRem == 0u) {
    if (wordIdx >= totalWords) {
      return 0u;
    }
    return srcWords[wordIdx];
  }
  if (wordIdx + 1u >= totalWords) {
    return 0u;
  }
  let lo = srcWords[wordIdx];
  let hi = srcWords[wordIdx + 1u];
  let shift = byteRem * 8u;
  return (lo >> shift) | (hi << (32u - shift));
}

fn writeDstU32(wordIdx: u32, value: u32) {
  if (wordIdx < arrayLength(&dstWords)) {
    dstWords[wordIdx] = value;
  }
}

fn computeIntra256(isDisplay: bool, bpb: u32, lx: u32, ly: u32) -> u32 {
  if (bpb == 1u) {
    if (!isDisplay) {
      // SW_*_S 1B: X0 X1 X2 X3 Y0 Y1 Y2 Y3
      return (lx & 0xFu) | ((ly & 0xFu) << 4u);
    }
    // SW_*_D 1B: X0 X1 X2 Y1 Y0 Y2 X3 Y3
    return (lx & 7u)
      | (((ly >> 1u) & 1u) << 3u)
      | ((ly & 1u) << 4u)
      | (((ly >> 2u) & 1u) << 5u)
      | (((lx >> 3u) & 1u) << 6u)
      | (((ly >> 3u) & 1u) << 7u);
  }
  if (bpb == 2u) {
    // SW_*_S and SW_*_D 2B share bits 0..7: 0 X0 X1 X2 Y0 Y1 Y2 X3
    return ((lx & 7u) << 1u)
      | ((ly & 7u) << 4u)
      | (((lx >> 3u) & 1u) << 7u);
  }
  if (bpb == 4u) {
    if (!isDisplay) {
      // SW_*_S 4B: 0 0 X0 X1 Y0 Y1 Y2 X2
      return ((lx & 3u) << 2u)
        | ((ly & 7u) << 4u)
        | (((lx >> 2u) & 1u) << 7u);
    }
    // SW_*_D 4B: 0 0 X0 X1 Y0 Y1 X2 Y2
    return ((lx & 3u) << 2u)
      | ((ly & 3u) << 4u)
      | (((lx >> 2u) & 1u) << 6u)
      | (((ly >> 2u) & 1u) << 7u);
  }
  if (bpb == 8u) {
    if (!isDisplay) {
      // SW_*_S 8B: 0 0 0 X0 Y0 Y1 X1 X2
      return ((lx & 1u) << 3u)
        | ((ly & 3u) << 4u)
        | (((lx >> 1u) & 3u) << 6u);
    }
    // SW_*_D 8B: 0 0 0 X0 Y0 X1 X2 Y1
    return ((lx & 1u) << 3u)
      | ((ly & 1u) << 4u)
      | (((lx >> 1u) & 3u) << 5u)
      | (((ly >> 1u) & 1u) << 7u);
  }
  // 16B
  if (!isDisplay) {
    // SW_*_S 16B: 0 0 0 0 Y0 Y1 X0 X1
    return ((ly & 3u) << 4u) | ((lx & 3u) << 6u);
  }
  // SW_*_D 16B: 0 0 0 0 X0 Y0 X1 Y1
  return ((lx & 1u) << 4u)
    | ((ly & 1u) << 5u)
    | (((lx >> 1u) & 1u) << 6u)
    | (((ly >> 1u) & 1u) << 7u);
}

fn applyGfx10Xor64k(intra: u32, pipeBankXor: u32) -> u32 {
  let hi = (intra >> 12u) & 0xFu;
  let rev = ((hi & 1u) << 3u) | ((hi & 2u) << 1u) | ((hi & 4u) >> 1u) | ((hi & 8u) >> 3u);
  let seed = (pipeBankXor & 0xFFu) << 8u;
  return intra ^ (rev << 8u) ^ seed;
}

fn computeGfx10TiledOffset2D(bx: u32, by: u32) -> u32 {
  let mode = params.swizzleMode;
  let bpb = params.bytesPerBlock;
  if (mode == 0u) {
    return (by * params.pitchInBlocks + bx) * bpb;
  }

  let isDisplay = (mode == 2u) || (mode == 6u) || (mode == 10u) || (mode == 14u) || (mode == 26u) || (mode == 30u);
  let isXor = (mode == 25u) || (mode == 26u) || (mode == 29u) || (mode == 30u);

  var blkSizeLog2: u32 = 16u;
  if (mode == 1u || mode == 2u) {
    blkSizeLog2 = 8u;
  } else if (mode == 5u || mode == 6u) {
    blkSizeLog2 = 12u;
  }

  var w256: u32 = 2u;
  var h256: u32 = 2u;
  if (bpb == 1u) {
    w256 = 4u;
    h256 = 4u;
  } else if (bpb == 2u) {
    w256 = 4u;
    h256 = 3u;
  } else if (bpb == 4u) {
    w256 = 3u;
    h256 = 3u;
  } else if (bpb == 8u) {
    w256 = 3u;
    h256 = 2u;
  }

  let extraLog2 = (blkSizeLog2 - 8u) >> 1u;
  let wLog2 = w256 + extraLog2;
  let hLog2 = h256 + extraLog2;
  let tileWMask = (1u << wLog2) - 1u;
  let tileHMask = (1u << hLog2) - 1u;

  let tx = bx + params.tailX;
  let ty = by + params.tailY;
  let lx = tx & tileWMask;
  let ly = ty & tileHMask;

  var intra = computeIntra256(isDisplay, bpb, lx, ly);
  if (blkSizeLog2 >= 12u) {
    let hx = lx >> w256;
    let hy = ly >> h256;
    intra = intra
      | ((hy & 1u) << 8u)
      | ((hx & 1u) << 9u)
      | (((hy >> 1u) & 1u) << 10u)
      | (((hx >> 1u) & 1u) << 11u);
    if (blkSizeLog2 == 16u) {
      intra = intra
        | (((hy >> 2u) & 1u) << 12u)
        | (((hx >> 2u) & 1u) << 13u)
        | (((hy >> 3u) & 1u) << 14u)
        | (((hx >> 3u) & 1u) << 15u);
    }
  }
  if (isXor) {
    intra = applyGfx10Xor64k(intra, params.pipeBankXor);
  }

  var tileIndex: u32 = 0u;
  if (params.inTail == 0u) {
    let tileX = bx >> wLog2;
    let tileY = by >> hLog2;
    var tilesPerRow = params.tilesPerRow;
    if (tilesPerRow == 0u) {
      let tileW = 1u << wLog2;
      let effPitch = select(tileW, params.pitchInBlocks, params.pitchInBlocks > 0u);
      tilesPerRow = (effPitch + tileW - 1u) >> wLog2;
    }
    tileIndex = tileY * tilesPerRow + tileX;
  }
  return (tileIndex << blkSizeLog2) + intra;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let by = gid.y;
  let bpb = params.bytesPerBlock;
  var bx = gid.x;
  if (bpb == 1u) {
    bx = gid.x * 4u;
  } else if (bpb == 2u) {
    bx = gid.x * 2u;
  }

  if (bx >= params.blocksX || by >= params.blocksY) {
    return;
  }

  let dstRowWordBase = (params.dstByteOffset >> 2u) + by * (params.dstRowPitchBytes >> 2u);

  if (bpb == 1u) {
    var packed: u32 = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let cx = bx + i;
      if (cx < params.blocksX) {
        let tiledOff = computeGfx10TiledOffset2D(cx, by);
        let bVal = readSrcByte(params.srcByteOffset + tiledOff);
        packed = packed | (bVal << (i * 8u));
      }
    }
    writeDstU32(dstRowWordBase + gid.x, packed);
    return;
  }

  if (bpb == 2u) {
    var packed: u32 = 0u;
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
      let cx = bx + i;
      if (cx < params.blocksX) {
        let tiledOff = computeGfx10TiledOffset2D(cx, by);
        let hVal = readSrcU16(params.srcByteOffset + tiledOff);
        packed = packed | (hVal << (i * 16u));
      }
    }
    writeDstU32(dstRowWordBase + gid.x, packed);
    return;
  }

  let tiledOff = computeGfx10TiledOffset2D(bx, by);
  let srcBase = params.srcByteOffset + tiledOff;

  if (bpb == 4u) {
    writeDstU32(dstRowWordBase + bx, readSrcU32(srcBase));
    return;
  }

  if (bpb == 8u) {
    let dstWord = dstRowWordBase + bx * 2u;
    writeDstU32(dstWord, readSrcU32(srcBase));
    writeDstU32(dstWord + 1u, readSrcU32(srcBase + 4u));
    return;
  }

  // bpb == 16u (RGBA32F, BC2/BC3/BC5/BC6H/BC7)
  let dstWord = dstRowWordBase + bx * 4u;
  writeDstU32(dstWord, readSrcU32(srcBase));
  writeDstU32(dstWord + 1u, readSrcU32(srcBase + 4u));
  writeDstU32(dstWord + 2u, readSrcU32(srcBase + 8u));
  writeDstU32(dstWord + 3u, readSrcU32(srcBase + 12u));
}
)WGSL";

}  // namespace

NativeGpuDetileRequest NativeGpuDetileRequest::from_subresource(const gfx10::TextureLayoutDesc& desc,
                                                                uint32_t mip) noexcept {
    NativeGpuDetileRequest req{};
    req.depth = desc.depth;

    const gfx10::FormatGeometry fmt = gfx10::format_geometry(desc.dxgi_format);
    if (!fmt.supported || desc.width == 0u || desc.height == 0u || desc.depth != 1u) {
        return req;
    }

    const uint32_t effective_mips = desc.mip_levels == 0u ? 1u : desc.mip_levels;
    if (mip >= effective_mips) {
        return req;
    }

    const SwizzleMode mode = gfx10::decode_d3d12_layout(desc.d3d12_layout);
    if (!NativeGpuDetiler::is_swizzle_mode_supported(mode)) {
        return req;
    }

    const uint32_t mip_w = mip >= 32u ? 1u : std::max(1u, desc.width >> mip);
    const uint32_t mip_h = mip >= 32u ? 1u : std::max(1u, desc.height >> mip);
    const uint64_t bx64 = (uint64_t{mip_w} + fmt.block_width - 1u) / fmt.block_width;
    if (bx64 == 0u || bx64 > std::numeric_limits<uint32_t>::max()) {
        return req;
    }
    const uint32_t blocks_x = static_cast<uint32_t>(bx64);
    uint32_t pitch_in_blocks = blocks_x;
    if (desc.pitch_bytes != 0u) {
        uint64_t tight_row = 0u;
        if (!checked_mul_u64(blocks_x, fmt.bytes_per_block, &tight_row) ||
            desc.pitch_bytes < tight_row ||
            (desc.pitch_bytes % fmt.bytes_per_block) != 0u) {
            return req;
        }
        pitch_in_blocks = desc.pitch_bytes / fmt.bytes_per_block;
    }

    req.swizzle_mode = mode;
    req.width = mip_w;
    req.height = mip_h;
    req.depth = 1u;
    req.sample_count = 1u;
    req.block_width = fmt.block_width;
    req.block_height = fmt.block_height;
    req.bytes_per_block = fmt.bytes_per_block;
    req.pitch_in_blocks = pitch_in_blocks;
    req.pipe_bank_xor = desc.pipe_bank_xor & 0xFFu;
    req.src_byte_offset = 0u;
    req.tail_x = 0u;
    req.tail_y = 0u;
    req.in_tail = false;
    return req;
}

NativeGpuDetileRequest NativeGpuDetileRequest::from_surface_subresource(const gfx10::TextureLayoutDesc& desc,
                                                                        uint32_t mip,
                                                                        uint32_t array_slice) noexcept {
    NativeGpuDetileRequest invalid{};
    invalid.depth = desc.depth;

    if (desc.depth != 1u || desc.width == 0u || desc.height == 0u) {
        return invalid;
    }

    const SwizzleMode mode = gfx10::decode_d3d12_layout(desc.d3d12_layout);
    if (!NativeGpuDetiler::is_swizzle_mode_supported(mode)) {
        return invalid;
    }

    const gfx10::FormatGeometry fmt = gfx10::format_geometry(desc.dxgi_format);
    if (!fmt.supported) {
        return invalid;
    }

    const uint32_t layers = std::max(desc.array_size, 1u);
    if (array_slice >= layers) {
        return invalid;
    }

    const bool console_linear = (desc.d3d12_layout == gfx10::kConsoleLinearLayout && desc.pitch_bytes == 0u);
    const bool plain_linear = (mode == SwizzleMode::Linear && !console_linear);

    if (plain_linear) {
        if (mip != 0u) {
            return invalid;
        }
        NativeGpuDetileRequest req = from_subresource(desc, 0u);
        if (req.swizzle_mode == SwizzleMode::Unsupported) {
            return invalid;
        }
        if (array_slice > 0u) {
            const uint32_t blocks_x = (req.width + req.block_width - 1u) / req.block_width;
            uint64_t tight_row = 0u;
            if (!checked_mul_u64(blocks_x, req.bytes_per_block, &tight_row)) {
                return invalid;
            }
            if (std::max(desc.mip_levels, 1u) > 1u ||
                (desc.pitch_bytes == 0u && (tight_row % 256u) != 0u)) {
                return invalid;
            }
            const size_t slice_stride = gfx10::tiled_footprint_bytes(desc, 0u);
            uint64_t off64 = 0u;
            if (slice_stride == 0u || !checked_mul_u64(slice_stride, array_slice, &off64)) {
                return invalid;
            }
            req.src_byte_offset = off64;
        }
        return req;
    }

    const gfx10::MipPlacement mp = gfx10::mip_placement(desc, mip);
    if (!mp.ok) {
        return invalid;
    }

    const uint32_t mip_w = mip >= 32u ? 1u : std::max(1u, desc.width >> mip);
    const uint32_t mip_h = mip >= 32u ? 1u : std::max(1u, desc.height >> mip);
    const uint64_t bx64 = (uint64_t{mip_w} + fmt.block_width - 1u) / fmt.block_width;
    if (bx64 == 0u || bx64 > std::numeric_limits<uint32_t>::max()) {
        return invalid;
    }
    const uint32_t blocks_x = static_cast<uint32_t>(bx64);

    const uint64_t slice_stride = mp.surface_bytes / layers;
    uint64_t slice_off = 0u;
    if (!checked_mul_u64(slice_stride, array_slice, &slice_off)) {
        return invalid;
    }
    const uint64_t mip_off = console_linear ? mp.offset_bytes : mp.macro_block_offset;
    if (mip_off > std::numeric_limits<uint64_t>::max() - slice_off) {
        return invalid;
    }

    NativeGpuDetileRequest req{};
    req.swizzle_mode = mode;
    req.width = mip_w;
    req.height = mip_h;
    req.depth = 1u;
    req.sample_count = 1u;
    req.block_width = fmt.block_width;
    req.block_height = fmt.block_height;
    req.bytes_per_block = fmt.bytes_per_block;
    req.pitch_in_blocks = mp.in_tail ? std::max(blocks_x, mp.pitch_elements) : mp.pitch_elements;
    req.pipe_bank_xor = desc.pipe_bank_xor & 0xFFu;
    req.src_byte_offset = slice_off + mip_off;
    req.tail_x = mp.in_tail ? mp.tail_x : 0u;
    req.tail_y = mp.in_tail ? mp.tail_y : 0u;
    req.in_tail = mp.in_tail;
    return req;
}

NativeGpuDetiler::NativeGpuDetiler(wgpu::Device device,
                                   wgpu::Queue queue,
                                   uint64_t max_staging_bytes)
    : device_(std::move(device)),
      queue_(std::move(queue)),
      max_staging_bytes_(max_staging_bytes > 0u ? max_staging_bytes : kDefaultMaxDetileStagingBytes) {
    if (device_ && !queue_) {
        queue_ = device_.GetQueue();
    }
    if (device_) {
        wgpu::Limits dev_limits{};
        if (device_.GetLimits(&dev_limits) == wgpu::Status::Success) {
            if (dev_limits.maxStorageBufferBindingSize > 0u) {
                limits_.max_storage_buffer_binding_size = dev_limits.maxStorageBufferBindingSize;
            }
            if (dev_limits.maxBufferSize > 0u) {
                limits_.max_buffer_size = dev_limits.maxBufferSize;
            }
            if (dev_limits.maxComputeWorkgroupsPerDimension > 0u) {
                limits_.max_compute_workgroups_per_dimension = dev_limits.maxComputeWorkgroupsPerDimension;
            }
        }
    }
    const uint64_t aligned_cap = max_staging_bytes_ & ~uint64_t{3u};
    if (aligned_cap > 0u) {
        limits_.max_storage_buffer_binding_size =
            std::min(limits_.max_storage_buffer_binding_size, aligned_cap);
        limits_.max_buffer_size = std::min(limits_.max_buffer_size, aligned_cap);
    }
}

NativeGpuDetiler::~NativeGpuDetiler() {
    reset();
}

NativeGpuDetiler::NativeGpuDetiler(NativeGpuDetiler&& other) noexcept
    : device_(std::move(other.device_)),
      queue_(std::move(other.queue_)),
      max_staging_bytes_(other.max_staging_bytes_),
      limits_(other.limits_),
      shader_module_(std::move(other.shader_module_)),
      bind_group_layout_(std::move(other.bind_group_layout_)),
      pipeline_layout_(std::move(other.pipeline_layout_)),
      pipeline_(std::move(other.pipeline_)),
      uniform_buf_(std::move(other.uniform_buf_)),
      src_staging_(std::move(other.src_staging_)),
      src_staging_size_(other.src_staging_size_),
      dst_staging_(std::move(other.dst_staging_)),
      dst_staging_size_(other.dst_staging_size_),
      bind_group_(std::move(other.bind_group_)),
      stats_(other.stats_) {
    other.src_staging_size_ = 0u;
    other.dst_staging_size_ = 0u;
}

NativeGpuDetiler& NativeGpuDetiler::operator=(NativeGpuDetiler&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    reset();
    device_ = std::move(other.device_);
    queue_ = std::move(other.queue_);
    max_staging_bytes_ = other.max_staging_bytes_;
    limits_ = other.limits_;
    shader_module_ = std::move(other.shader_module_);
    bind_group_layout_ = std::move(other.bind_group_layout_);
    pipeline_layout_ = std::move(other.pipeline_layout_);
    pipeline_ = std::move(other.pipeline_);
    uniform_buf_ = std::move(other.uniform_buf_);
    src_staging_ = std::move(other.src_staging_);
    src_staging_size_ = other.src_staging_size_;
    dst_staging_ = std::move(other.dst_staging_);
    dst_staging_size_ = other.dst_staging_size_;
    bind_group_ = std::move(other.bind_group_);
    stats_ = other.stats_;
    other.src_staging_size_ = 0u;
    other.dst_staging_size_ = 0u;
    return *this;
}

bool NativeGpuDetiler::is_swizzle_mode_supported(gfx10::SwizzleMode mode) noexcept {
    return classify_swizzle(mode).valid;
}

uint32_t NativeGpuDetiler::align_bytes_per_row(uint32_t tight_row_bytes) noexcept {
    if (tight_row_bytes == 0u) {
        return 0u;
    }
    constexpr uint32_t kMask = kWebGpuBytesPerRowAlignment - 1u;
    if (tight_row_bytes > std::numeric_limits<uint32_t>::max() - kMask) {
        return 0u;
    }
    return (tight_row_bytes + kMask) & ~kMask;
}

bool NativeGpuDetiler::supports(const NativeGpuDetileRequest& req) noexcept {
    return build_plan(req, NativeGpuDetileLimits{}).valid;
}

bool NativeGpuDetiler::supports(const NativeGpuDetileRequest& req,
                                const NativeGpuDetileLimits& limits) noexcept {
    return build_plan(req, limits).valid;
}

const char* NativeGpuDetiler::wgsl_source() noexcept {
    return kGfx10DetileWgsl;
}

bool NativeGpuDetiler::supports_on_device(const NativeGpuDetileRequest& req) const noexcept {
    return device_ && queue_ && build_plan(req, limits_).valid;
}

bool NativeGpuDetiler::ensure_pipeline() {
    if (pipeline_ && bind_group_layout_ && uniform_buf_) {
        return true;
    }
    if (!device_ || !queue_) {
        return false;
    }

    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {kGfx10DetileWgsl, WGPU_STRLEN};
    wgpu::ShaderModuleDescriptor smd{};
    smd.nextInChain = &wgsl;
    smd.label = {"playgta6-native-gpu-detiler-wgsl", WGPU_STRLEN};
    wgpu::ShaderModule sm = device_.CreateShaderModule(&smd);
    if (!sm) {
        return false;
    }

    wgpu::BindGroupLayoutEntry entries[3]{};
    entries[0].binding = 0u;
    entries[0].visibility = wgpu::ShaderStage::Compute;
    entries[0].buffer.type = wgpu::BufferBindingType::Uniform;
    entries[0].buffer.minBindingSize = kDetileUniformByteSize;

    entries[1].binding = 1u;
    entries[1].visibility = wgpu::ShaderStage::Compute;
    entries[1].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;

    entries[2].binding = 2u;
    entries[2].visibility = wgpu::ShaderStage::Compute;
    entries[2].buffer.type = wgpu::BufferBindingType::Storage;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.label = {"playgta6-native-gpu-detiler-bgl", WGPU_STRLEN};
    bgld.entryCount = 3u;
    bgld.entries = entries;
    wgpu::BindGroupLayout bgl = device_.CreateBindGroupLayout(&bgld);
    if (!bgl) {
        return false;
    }

    wgpu::PipelineLayoutDescriptor pld{};
    pld.label = {"playgta6-native-gpu-detiler-pl", WGPU_STRLEN};
    pld.bindGroupLayoutCount = 1u;
    pld.bindGroupLayouts = &bgl;
    wgpu::PipelineLayout pl = device_.CreatePipelineLayout(&pld);
    if (!pl) {
        return false;
    }

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.label = {"playgta6-native-gpu-detiler-pipe", WGPU_STRLEN};
    cpd.layout = pl;
    cpd.compute.module = sm;
    cpd.compute.entryPoint = "main";
    wgpu::ComputePipeline pipe = device_.CreateComputePipeline(&cpd);
    if (!pipe) {
        return false;
    }

    wgpu::BufferDescriptor ubd{};
    ubd.label = {"playgta6-native-gpu-detiler-uniform", WGPU_STRLEN};
    ubd.size = kDetileUniformByteSize;
    ubd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer ub = device_.CreateBuffer(&ubd);
    if (!ub) {
        return false;
    }

    shader_module_ = std::move(sm);
    bind_group_layout_ = std::move(bgl);
    pipeline_layout_ = std::move(pl);
    pipeline_ = std::move(pipe);
    uniform_buf_ = std::move(ub);
    bind_group_ = nullptr;
    return true;
}

bool NativeGpuDetiler::ensure_staging_buffer(wgpu::Buffer& buf,
                                             uint64_t& current_size,
                                             uint64_t required_bytes,
                                             wgpu::BufferUsage usage,
                                             const char* label) {
    uint64_t aligned_req = 0u;
    if (!checked_align_up_u64(required_bytes, 4u, &aligned_req) || aligned_req == 0u) {
        return false;
    }

    const uint64_t cap = std::min<uint64_t>({
        max_staging_bytes_,
        limits_.max_storage_buffer_binding_size,
        limits_.max_buffer_size,
        uint64_t{std::numeric_limits<uint32_t>::max()},
    }) & ~uint64_t{3u};

    if (aligned_req > cap) {
        return false;
    }
    if (buf && current_size >= aligned_req) {
        return true;
    }

    uint64_t granular = 0u;
    if (!checked_align_up_u64(aligned_req, kDetileStagingGranularityBytes, &granular) || granular > cap) {
        granular = aligned_req;
    }
    uint64_t doubled = current_size <= cap / 2u ? current_size * 2u : cap;
    uint64_t next_size = std::min(cap, std::max(granular, doubled));
    if (next_size < aligned_req) {
        next_size = aligned_req;
    }
    next_size &= ~uint64_t{3u};
    if (next_size < aligned_req) {
        return false;
    }

    wgpu::BufferDescriptor bd{};
    bd.label = {label, WGPU_STRLEN};
    bd.size = next_size;
    bd.usage = usage;
    wgpu::Buffer next_buf = device_.CreateBuffer(&bd);
    if (!next_buf) {
        return false;
    }

    // Drop the old handle without calling Destroy() so any in-flight command buffer
    // referencing the previous staging buffer completes safely via Dawn refcounting.
    buf = std::move(next_buf);
    current_size = next_size;
    bind_group_ = nullptr;
    ++stats_.staging_reallocs;
    return true;
}

bool NativeGpuDetiler::ensure_bind_group() {
    if (bind_group_) {
        return true;
    }
    if (!device_ || !bind_group_layout_ || !uniform_buf_ || !src_staging_ || !dst_staging_) {
        return false;
    }

    wgpu::BindGroupEntry entries[3]{};
    entries[0].binding = 0u;
    entries[0].buffer = uniform_buf_;
    entries[0].offset = 0u;
    entries[0].size = kDetileUniformByteSize;

    entries[1].binding = 1u;
    entries[1].buffer = src_staging_;
    entries[1].offset = 0u;
    entries[1].size = src_staging_size_;

    entries[2].binding = 2u;
    entries[2].buffer = dst_staging_;
    entries[2].offset = 0u;
    entries[2].size = dst_staging_size_;

    wgpu::BindGroupDescriptor bgd{};
    bgd.label = {"playgta6-native-gpu-detiler-bg", WGPU_STRLEN};
    bgd.layout = bind_group_layout_;
    bgd.entryCount = 3u;
    bgd.entries = entries;
    bind_group_ = device_.CreateBindGroup(&bgd);
    return static_cast<bool>(bind_group_);
}

void NativeGpuDetiler::upload_source_bytes(const uint8_t* data, size_t byte_len) {
    const size_t aligned = byte_len & ~size_t{3u};
    if (aligned > 0u) {
        queue_.WriteBuffer(src_staging_, 0u, data, aligned);
    }
    const size_t rem = byte_len - aligned;
    if (rem > 0u) {
        uint8_t tail[4] = {0u, 0u, 0u, 0u};
        std::memcpy(tail, data + aligned, rem);
        queue_.WriteBuffer(src_staging_, static_cast<uint64_t>(aligned), tail, 4u);
    }
}

bool NativeGpuDetiler::detile_to_buffer(wgpu::CommandEncoder& enc,
                                        const NativeGpuDetileRequest& req,
                                        const uint8_t* tiled_bytes,
                                        size_t tiled_size,
                                        wgpu::Buffer* out_linear_buf,
                                        uint32_t* out_bytes_per_row) {
    if (!enc || !device_ || !queue_ || tiled_bytes == nullptr) {
        ++stats_.fallbacks;
        return false;
    }

    const DetilePlan plan = build_plan(req, limits_);
    if (!plan.valid) {
        ++stats_.fallbacks;
        return false;
    }

    if (req.src_byte_offset > tiled_size) {
        ++stats_.fallbacks;
        return false;
    }
    const uint64_t available = static_cast<uint64_t>(tiled_size) - req.src_byte_offset;
    if (available < plan.src_min_required_bytes) {
        ++stats_.fallbacks;
        return false;
    }

    const uint64_t upload_bytes = std::min(available, plan.src_footprint_bytes);
    if (upload_bytes == 0u || upload_bytes > std::numeric_limits<uint32_t>::max()) {
        ++stats_.fallbacks;
        return false;
    }

    if (!ensure_pipeline()) {
        ++stats_.fallbacks;
        return false;
    }
    if (!ensure_staging_buffer(src_staging_, src_staging_size_, upload_bytes,
                               wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
                               "playgta6-native-gpu-detiler-src")) {
        ++stats_.fallbacks;
        return false;
    }
    if (!ensure_staging_buffer(dst_staging_, dst_staging_size_, plan.dst_footprint_bytes,
                               wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
                               "playgta6-native-gpu-detiler-dst")) {
        ++stats_.fallbacks;
        return false;
    }
    if (!ensure_bind_group()) {
        ++stats_.fallbacks;
        return false;
    }

    upload_source_bytes(tiled_bytes + static_cast<size_t>(req.src_byte_offset),
                        static_cast<size_t>(upload_bytes));

    const uint32_t uniforms[kDetileUniformU32Count] = {
        plan.blocks_x,
        plan.blocks_y,
        req.bytes_per_block,
        plan.pitch_in_blocks,
        static_cast<uint32_t>(req.swizzle_mode),
        plan.pipe_bank_xor,
        0u,  // srcByteOffset: subresource slice was uploaded at offset 0 of src_staging_
        0u,  // dstByteOffset
        plan.dst_row_pitch_bytes,
        static_cast<uint32_t>(upload_bytes),  // srcByteLimit
        plan.tiles_per_row,
        req.in_tail ? 1u : 0u,
        req.in_tail ? req.tail_x : 0u,
        req.in_tail ? req.tail_y : 0u,
        0u,
        0u,
    };
    queue_.WriteBuffer(uniform_buf_, 0u, uniforms, sizeof(uniforms));

    wgpu::ComputePassDescriptor pass_desc{};
    pass_desc.label = {"playgta6-native-gpu-detiler-pass", WGPU_STRLEN};
    wgpu::ComputePassEncoder pass = enc.BeginComputePass(&pass_desc);
    pass.SetPipeline(pipeline_);
    pass.SetBindGroup(0u, bind_group_);
    pass.DispatchWorkgroups(plan.workgroups_x, plan.workgroups_y, 1u);
    pass.End();

    ++stats_.gpu_dispatches;
    stats_.bytes_detiled += plan.tight_total_bytes;

    if (out_linear_buf != nullptr) {
        *out_linear_buf = dst_staging_;
    }
    if (out_bytes_per_row != nullptr) {
        *out_bytes_per_row = plan.dst_row_pitch_bytes;
    }
    return true;
}

bool NativeGpuDetiler::detile_to_texture(wgpu::CommandEncoder& enc,
                                         const NativeGpuDetileRequest& req,
                                         const uint8_t* tiled_bytes,
                                         size_t tiled_size,
                                         wgpu::Texture dst_tex,
                                         uint32_t dst_mip,
                                         uint32_t dst_slice) {
    if (!enc || !dst_tex) {
        ++stats_.fallbacks;
        return false;
    }

    wgpu::Buffer linear_buf;
    uint32_t bytes_per_row = 0u;
    if (!detile_to_buffer(enc, req, tiled_bytes, tiled_size, &linear_buf, &bytes_per_row)) {
        return false;
    }

    const uint32_t blocks_x = (req.width + req.block_width - 1u) / req.block_width;
    const uint32_t blocks_y = (req.height + req.block_height - 1u) / req.block_height;
    const uint32_t copy_w = blocks_x * req.block_width;
    const uint32_t copy_h = blocks_y * req.block_height;

    wgpu::TexelCopyBufferInfo src{};
    src.buffer = linear_buf;
    src.layout.offset = 0u;
    src.layout.bytesPerRow = bytes_per_row;
    src.layout.rowsPerImage = blocks_y;

    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = std::move(dst_tex);
    dst.mipLevel = dst_mip;
    dst.origin = {0u, 0u, dst_slice};
    dst.aspect = wgpu::TextureAspect::All;

    const wgpu::Extent3D extent{copy_w, copy_h, 1u};
    enc.CopyBufferToTexture(&src, &dst, &extent);
    return true;
}

void NativeGpuDetiler::reset() {
    bind_group_ = nullptr;
    pipeline_ = nullptr;
    pipeline_layout_ = nullptr;
    bind_group_layout_ = nullptr;
    shader_module_ = nullptr;
    uniform_buf_ = nullptr;
    src_staging_ = nullptr;
    src_staging_size_ = 0u;
    dst_staging_ = nullptr;
    dst_staging_size_ = 0u;
}

}  // namespace playgta6::gpu::native_exec
