// Cross-GPU WebGPU compute-shader AMD GFX10 / RDNA2 2D texture detiler (Issue #2234).
// 100% lossless bit-exact match with runtime/gpu/gfx10_detile.cpp (AMD addrlib RB+ equations).
// Standard WebGPU WGSL v1.0 only (zero vendor extensions; works on NVIDIA, AMD, Intel, Apple Silicon).
// Zero external dependencies; runs in Web Workers (importScripts), browsers, and Node.js.

(function (root) {
  'use strict';

  const WEBGPU_BYTES_PER_ROW_ALIGNMENT = 256;
  const DETILE_WORKGROUP_SIZE_X = 8;
  const DETILE_WORKGROUP_SIZE_Y = 8;
  const DETILE_UNIFORM_U32_COUNT = 12;
  const DETILE_UNIFORM_BYTE_SIZE = DETILE_UNIFORM_U32_COUNT * 4; // 48 bytes (16-byte aligned)
  const DETILE_UNIFORM_RING_STRIDE = 256;
  const DETILE_UNIFORM_RING_SLOTS = 128; // 128 * 256 = 32 KiB
  const DETILE_UNIFORM_RING_BYTES = DETILE_UNIFORM_RING_STRIDE * DETILE_UNIFORM_RING_SLOTS;
  const MAX_RETIRED_UNIFORM_BUFFERS = 4;
  const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65535;
  const DEFAULT_STAGING_GRANULARITY = 4096;
  const DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES = 64;

  /**
   * Documented AMD GFX10 2D thin SWIZZLE_MODE_ENUM values matching runtime/gpu/gfx10_detile.h.
   * Only verified addrlib RB+ _S / _D modes (plus Linear and 64KB/Var _X XOR modes) are enabled
   * on the GPU compute path; all other modes return UNSUPPORTED for graceful CPU fallback.
   */
  const GFX10_SWIZZLE_MODE = Object.freeze({
    LINEAR: 0,
    SW_256B_S: 1,
    SW_256B_D: 2,
    SW_4KB_S: 5,
    SW_4KB_D: 6,
    SW_64KB_S: 9,
    SW_64KB_D: 10,
    SW_VAR_S: 13,
    SW_VAR_D: 14,
    SW_64KB_S_X: 25,
    SW_64KB_D_X: 26,
    SW_VAR_S_X: 29,
    SW_VAR_D_X: 30,
    UNSUPPORTED: 255,
  });

  // WebGPU GPUBufferUsage & GPUShaderStage constants with headless/Node fallbacks.
  const BUFFER_USAGE = Object.freeze({
    COPY_SRC:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_SRC === 'number'
        ? GPUBufferUsage.COPY_SRC
        : 0x0004,
    COPY_DST:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
        ? GPUBufferUsage.COPY_DST
        : 0x0008,
    UNIFORM:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.UNIFORM === 'number'
        ? GPUBufferUsage.UNIFORM
        : 0x0040,
    STORAGE:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.STORAGE === 'number'
        ? GPUBufferUsage.STORAGE
        : 0x0080,
  });

  const SHADER_STAGE = Object.freeze({
    COMPUTE:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number'
        ? GPUShaderStage.COMPUTE
        : 0x0004,
  });

  // 256B micro-tile coordinate widths/heights (log2 in elements/blocks) indexed by bppLog2 [0..4].
  const W256_LOG2 = Object.freeze([4, 4, 3, 3, 2]);
  const H256_LOG2 = Object.freeze([4, 3, 3, 2, 2]);

  // Exact AMD addrlib GFX10 RB+ 2D thin & 3D thick bit equations (mirrors kEqStandard / kEqDisplay /
  // kEqStandard3D in runtime/gpu/gfx10_detile.cpp). Entry i encodes bit source: 0 = intra-element
  // byte bit, 0x10|b = X bit b, 0x20|b = Y bit b, 0x30|b = Z bit b.
  const EQ_X = 0x10;
  const EQ_Y = 0x20;
  const EQ_Z = 0x30;
  const X = (b) => EQ_X | b;
  const Y = (b) => EQ_Y | b;
  const Z = (b) => EQ_Z | b;

  const EQ_STANDARD = Object.freeze([
    Object.freeze([X(0), X(1), X(2), X(3), Y(0), Y(1), Y(2), Y(3), Y(4), X(4), Y(5), X(5), Y(6), X(6), Y(7), X(7)]),
    Object.freeze([0, X(0), X(1), X(2), Y(0), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6), Y(6), X(7)]),
    Object.freeze([0, 0, X(0), X(1), Y(0), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)]),
    Object.freeze([0, 0, 0, X(0), Y(0), Y(1), X(1), X(2), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6)]),
    Object.freeze([0, 0, 0, 0, Y(0), Y(1), X(0), X(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)]),
  ]);

  const EQ_DISPLAY = Object.freeze([
    Object.freeze([X(0), X(1), X(2), Y(1), Y(0), Y(2), X(3), Y(3), Y(4), X(4), Y(5), X(5), Y(6), X(6), Y(7), X(7)]),
    Object.freeze([0, X(0), X(1), X(2), Y(0), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6), Y(6), X(7)]),
    Object.freeze([0, 0, X(0), X(1), Y(0), Y(1), X(2), Y(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)]),
    Object.freeze([0, 0, 0, X(0), Y(0), X(1), X(2), Y(1), Y(2), X(3), Y(3), X(4), Y(4), X(5), Y(5), X(6)]),
    Object.freeze([0, 0, 0, 0, X(0), Y(0), X(1), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)]),
  ]);

  // SW_4KB_S / SW_64KB_S on 3D surfaces (thick "S3", mirrors kEqStandard3D in gfx10_detile.cpp).
  const EQ_STANDARD_3D = Object.freeze([
    Object.freeze([X(0), X(1), Z(0), Y(0), Z(1), Y(1), X(2), Z(2), Y(2), X(3), Z(3), Y(3), X(4), Z(4), Y(4), X(5)]),
    Object.freeze([0, X(0), Z(0), Y(0), Z(1), Y(1), X(1), Z(2), Y(2), X(2), Z(3), Y(3), X(3), Z(4), Y(4), X(4)]),
    Object.freeze([0, 0, X(0), Y(0), Z(0), Y(1), X(1), Z(1), Y(2), X(2), Z(2), Y(3), X(3), Z(3), Y(4), X(4)]),
    Object.freeze([0, 0, 0, X(0), Z(0), Y(0), X(1), Z(1), Y(1), X(2), Z(2), Y(2), X(3), Z(3), Y(3), X(4)]),
    Object.freeze([0, 0, 0, 0, Z(0), Y(0), X(0), Z(1), Y(1), X(1), Z(2), Y(2), X(2), Z(3), Y(3), X(3)]),
  ]);

  /**
   * Convert bytesPerBlock in {1, 2, 4, 8, 16} to log2 in [0..4], or -1 if invalid.
   *
   * @param {number} bytesPerBlock
   * @returns {number}
   */
  function bppToLog2(bytesPerBlock) {
    if (bytesPerBlock === 1) return 0;
    if (bytesPerBlock === 2) return 1;
    if (bytesPerBlock === 4) return 2;
    if (bytesPerBlock === 8) return 3;
    return bytesPerBlock === 16 ? 4 : -1;
  }

  /**
   * Align a non-negative integer upward to a power-of-two alignment.
   *
   * @param {number} value
   * @param {number} alignment
   * @returns {number}
   */
  function alignUp(value, alignment) {
    if (!Number.isFinite(value) || value <= 0) {
      return 0;
    }
    if (!Number.isInteger(alignment) || alignment <= 1 || (alignment & (alignment - 1)) !== 0) {
      return Math.ceil(value);
    }
    const rem = value % alignment;
    return rem === 0 ? value : value + (alignment - rem);
  }

  /**
   * Align a row byte width up to WebGPU's 256-byte `copyBufferToTexture` bytesPerRow requirement.
   *
   * @param {number} rowBytes
   * @returns {number}
   */
  function alignBytesPerRow(rowBytes) {
    return alignUp(rowBytes, WEBGPU_BYTES_PER_ROW_ALIGNMENT);
  }

  /**
   * Decode a D3D12_TEXTURE_LAYOUT value into a supported GFX10_SWIZZLE_MODE.
   * Matches decode_d3d12_layout() in runtime/gpu/gfx10_detile.cpp for supported 2D thin modes.
   *
   * @param {number} d3d12Layout
   * @returns {number}
   */
  const D3D12_LOW5_TO_SWIZZLE = Object.freeze({
    0: GFX10_SWIZZLE_MODE.LINEAR, 1: GFX10_SWIZZLE_MODE.SW_256B_S, 2: GFX10_SWIZZLE_MODE.SW_256B_D,
    5: GFX10_SWIZZLE_MODE.SW_4KB_S, 6: GFX10_SWIZZLE_MODE.SW_4KB_D, 9: GFX10_SWIZZLE_MODE.SW_64KB_S,
    10: GFX10_SWIZZLE_MODE.SW_64KB_D, 13: GFX10_SWIZZLE_MODE.SW_VAR_S, 14: GFX10_SWIZZLE_MODE.SW_VAR_D,
    25: GFX10_SWIZZLE_MODE.SW_64KB_S_X, 26: GFX10_SWIZZLE_MODE.SW_64KB_D_X,
    29: GFX10_SWIZZLE_MODE.SW_VAR_S_X, 30: GFX10_SWIZZLE_MODE.SW_VAR_D_X,
  });

  function decodeD3d12Layout(d3d12Layout) {
    if (!Number.isInteger(d3d12Layout) || d3d12Layout < 0) return GFX10_SWIZZLE_MODE.UNSUPPORTED;
    if (d3d12Layout === 0 || d3d12Layout === 1) return GFX10_SWIZZLE_MODE.LINEAR;
    if (d3d12Layout >= 0x100 && d3d12Layout <= 0x11f) {
      const m = D3D12_LOW5_TO_SWIZZLE[d3d12Layout & 0x1f];
      return m !== undefined ? m : GFX10_SWIZZLE_MODE.UNSUPPORTED;
    }
    return GFX10_SWIZZLE_MODE.UNSUPPORTED;
  }

  const TRAITS_INVALID = Object.freeze({ valid: false, isLinear: false, isDisplay: false, blkSizeLog2: 0, isXor: false });
  const TRAITS_LINEAR = Object.freeze({ valid: true, isLinear: true, isDisplay: false, blkSizeLog2: 0, isXor: false });
  const TRAITS_256B_S = Object.freeze({ valid: true, isLinear: false, isDisplay: false, blkSizeLog2: 8, isXor: false });
  const TRAITS_256B_D = Object.freeze({ valid: true, isLinear: false, isDisplay: true, blkSizeLog2: 8, isXor: false });
  const TRAITS_4KB_S = Object.freeze({ valid: true, isLinear: false, isDisplay: false, blkSizeLog2: 12, isXor: false });
  const TRAITS_4KB_D = Object.freeze({ valid: true, isLinear: false, isDisplay: true, blkSizeLog2: 12, isXor: false });
  const TRAITS_64KB_S = Object.freeze({ valid: true, isLinear: false, isDisplay: false, blkSizeLog2: 16, isXor: false });
  const TRAITS_64KB_D = Object.freeze({ valid: true, isLinear: false, isDisplay: true, blkSizeLog2: 16, isXor: false });
  const TRAITS_64KB_S_X = Object.freeze({ valid: true, isLinear: false, isDisplay: false, blkSizeLog2: 16, isXor: true });
  const TRAITS_64KB_D_X = Object.freeze({ valid: true, isLinear: false, isDisplay: true, blkSizeLog2: 16, isXor: true });

  // O(1) zero-allocation lookup table indexed by swizzleMode in [0..31].
  const SWIZZLE_TRAITS_LUT = new Array(32).fill(TRAITS_INVALID);
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.LINEAR] = TRAITS_LINEAR;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_256B_S] = TRAITS_256B_S;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_256B_D] = TRAITS_256B_D;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_4KB_S] = TRAITS_4KB_S;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_4KB_D] = TRAITS_4KB_D;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_64KB_S] = TRAITS_64KB_S;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_VAR_S] = TRAITS_64KB_S;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_64KB_D] = TRAITS_64KB_D;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_VAR_D] = TRAITS_64KB_D;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_64KB_S_X] = TRAITS_64KB_S_X;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_VAR_S_X] = TRAITS_64KB_S_X;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_64KB_D_X] = TRAITS_64KB_D_X;
  SWIZZLE_TRAITS_LUT[GFX10_SWIZZLE_MODE.SW_VAR_D_X] = TRAITS_64KB_D_X;
  Object.freeze(SWIZZLE_TRAITS_LUT);

  function classifySwizzleMode(mode) {
    if (typeof mode === 'number' && mode >= 0 && mode <= 30 && (mode | 0) === mode) {
      return SWIZZLE_TRAITS_LUT[mode];
    }
    return TRAITS_INVALID;
  }

  const INVALID_TILE_SHAPE = Object.freeze({
    valid: false,
    isLinear: false,
    isDisplay: false,
    isXor: false,
    blkSizeLog2: 0,
    blockBytes: 0,
    wLog2: 0,
    hLog2: 0,
    tileW: 0,
    tileH: 0,
  });

  // Precomputed immutable tile-shape LUT indexed by (mode * 5 + bppLog2) for zero-alloc hot paths.
  const TILE_SHAPE_LUT = new Array(32 * 5).fill(INVALID_TILE_SHAPE);
  for (let m = 0; m < 32; m += 1) {
    const tr = SWIZZLE_TRAITS_LUT[m];
    if (!tr.valid) continue;
    for (let bppLog2 = 0; bppLog2 < 5; bppLog2 += 1) {
      const idx = m * 5 + bppLog2;
      if (tr.isLinear) {
        TILE_SHAPE_LUT[idx] = Object.freeze({
          valid: true,
          isLinear: true,
          isDisplay: false,
          isXor: false,
          blkSizeLog2: 0,
          blockBytes: 1 << bppLog2,
          wLog2: 0,
          hLog2: 0,
          tileW: 1,
          tileH: 1,
        });
      } else {
        const extraLog2 = (tr.blkSizeLog2 - 8) >> 1;
        const wLog2 = W256_LOG2[bppLog2] + extraLog2;
        const hLog2 = H256_LOG2[bppLog2] + extraLog2;
        TILE_SHAPE_LUT[idx] = Object.freeze({
          valid: true,
          isLinear: false,
          isDisplay: tr.isDisplay,
          isXor: tr.isXor,
          blkSizeLog2: tr.blkSizeLog2,
          blockBytes: 1 << tr.blkSizeLog2,
          wLog2,
          hLog2,
          tileW: 1 << wLog2,
          tileH: 1 << hLog2,
        });
      }
    }
  }
  Object.freeze(TILE_SHAPE_LUT);

  function getTileShapeFast(mode, bytesPerBlock) {
    const bppLog2 = bppToLog2(bytesPerBlock);
    if (bppLog2 < 0 || typeof mode !== 'number' || mode < 0 || mode > 30 || (mode | 0) !== mode) {
      return INVALID_TILE_SHAPE;
    }
    return TILE_SHAPE_LUT[mode * 5 + bppLog2];
  }

  const INVALID_TILE_SHAPE_3D = Object.freeze({
    valid: false,
    isLinear: false,
    isDisplay: false,
    isXor: false,
    thick3D: false,
    blkSizeLog2: 0,
    blockBytes: 0,
    wLog2: 0,
    hLog2: 0,
    dLog2: 0,
    tileW: 0,
    tileH: 0,
    tileD: 0,
  });

  // Precomputed immutable 3D tile-shape LUT indexed by (mode * 5 + bppLog2).
  // Matches compute_tile_shape_slow(..., is_3d=true) in runtime/gpu/gfx10_detile.cpp:
  // 4KB_S / 64KB_S / VAR_S (_X) use thick S3 blocks; 256B and _D modes stack 2D tiles along Z.
  const TILE_SHAPE_3D_LUT = new Array(32 * 5).fill(INVALID_TILE_SHAPE_3D);
  for (let m = 0; m < 32; m += 1) {
    const tr = SWIZZLE_TRAITS_LUT[m];
    if (!tr.valid) continue;
    for (let bppLog2 = 0; bppLog2 < 5; bppLog2 += 1) {
      const idx = m * 5 + bppLog2;
      if (tr.isLinear) {
        TILE_SHAPE_3D_LUT[idx] = Object.freeze({
          valid: true,
          isLinear: true,
          isDisplay: false,
          isXor: false,
          thick3D: false,
          blkSizeLog2: 0,
          blockBytes: 1 << bppLog2,
          wLog2: 0,
          hLog2: 0,
          dLog2: 0,
          tileW: 1,
          tileH: 1,
          tileD: 1,
        });
      } else {
        const thick3D = !tr.isDisplay && tr.blkSizeLog2 >= 12;
        if (thick3D) {
          const eq = EQ_STANDARD_3D[bppLog2];
          let wLog2 = 0;
          let hLog2 = 0;
          let dLog2 = 0;
          for (let i = 0; i < tr.blkSizeLog2; i += 1) {
            const term = eq[i];
            if (term === 0) continue;
            const axis = term >>> 4;
            const bit = (term & 0xf) + 1;
            if (axis === 1 && bit > wLog2) wLog2 = bit;
            else if (axis === 2 && bit > hLog2) hLog2 = bit;
            else if (axis === 3 && bit > dLog2) dLog2 = bit;
          }
          TILE_SHAPE_3D_LUT[idx] = Object.freeze({
            valid: true,
            isLinear: false,
            isDisplay: false,
            isXor: tr.isXor,
            thick3D: true,
            blkSizeLog2: tr.blkSizeLog2,
            blockBytes: 1 << tr.blkSizeLog2,
            wLog2,
            hLog2,
            dLog2,
            tileW: 1 << wLog2,
            tileH: 1 << hLog2,
            tileD: 1 << dLog2,
          });
        } else {
          const s2d = TILE_SHAPE_LUT[idx];
          TILE_SHAPE_3D_LUT[idx] = Object.freeze({
            valid: true,
            isLinear: false,
            isDisplay: s2d.isDisplay,
            isXor: s2d.isXor,
            thick3D: false,
            blkSizeLog2: s2d.blkSizeLog2,
            blockBytes: s2d.blockBytes,
            wLog2: s2d.wLog2,
            hLog2: s2d.hLog2,
            dLog2: 0,
            tileW: s2d.tileW,
            tileH: s2d.tileH,
            tileD: 1,
          });
        }
      }
    }
  }
  Object.freeze(TILE_SHAPE_3D_LUT);

  function getTileShape3DFast(mode, bytesPerBlock) {
    const bppLog2 = bppToLog2(bytesPerBlock);
    if (bppLog2 < 0 || typeof mode !== 'number' || mode < 0 || mode > 30 || (mode | 0) !== mode) {
      return INVALID_TILE_SHAPE_3D;
    }
    return TILE_SHAPE_3D_LUT[mode * 5 + bppLog2];
  }

  /**
   * Return 3D tile geometry for `(mode, bytesPerBlock)` (thick S3 for 4KB/64KB `_S`,
   * stacked 2D tiles for 256B and `_D` modes).
   *
   * @param {number} mode
   * @param {number} bytesPerBlock
   */
  function getGfx10TileShape3D(mode, bytesPerBlock) {
    const s = getTileShape3DFast(mode, bytesPerBlock);
    return {
      valid: s.valid,
      isLinear: s.isLinear,
      isDisplay: s.isDisplay,
      isXor: s.isXor,
      thick3D: s.thick3D,
      blkSizeLog2: s.blkSizeLog2,
      blockBytes: s.blockBytes,
      wLog2: s.wLog2,
      hLog2: s.hLog2,
      dLog2: s.dLog2,
      tileW: s.tileW,
      tileH: s.tileH,
      tileD: s.tileD,
    };
  }

  /**
   * True if `mode` is supported by the GPU compute detiler.
   *
   * @param {number} mode
   * @returns {boolean}
   */
  function isGfx10SwizzleSupported(mode) {
    return classifySwizzleMode(mode).valid;
  }

  /**
   * Return 2D tile geometry for `(mode, bytesPerBlock)`.
   *
   * @param {number} mode
   * @param {number} bytesPerBlock
   */
  function getGfx10TileShape2D(mode, bytesPerBlock) {
    const s = getTileShapeFast(mode, bytesPerBlock);
    return {
      valid: s.valid,
      isLinear: s.isLinear,
      isDisplay: s.isDisplay,
      isXor: s.isXor,
      blkSizeLog2: s.blkSizeLog2,
      blockBytes: s.blockBytes,
      wLog2: s.wLog2,
      hLog2: s.hLog2,
      tileW: s.tileW,
      tileH: s.tileH,
    };
  }

  /**
   * Exact GFX10 64KB/Var _X pipe-bank XOR matching apply_gfx10_xor_64k() in
   * runtime/gpu/gfx10_detile.cpp.
   *
   * @param {number} intra
   * @param {number} [pipeBankXor=0]
   * @returns {number}
   */
  function applyGfx10Xor64k(intra, pipeBankXor = 0) {
    const hi = (intra >>> 12) & 0xf;
    const rev = ((hi & 1) << 3) | ((hi & 2) << 1) | ((hi & 4) >>> 1) | ((hi & 8) >>> 3);
    const seed = (pipeBankXor & 0xff) << 8;
    return (intra ^ (rev << 8) ^ seed) >>> 0;
  }

  /**
   * Compute the exact byte offset of 2D block/texel `(bx, by)` in a GFX10 2D thin surface.
   * Matches `tiled_byte_offset_2d_xor()` in `runtime/gpu/gfx10_detile.cpp` bit-for-bit.
   * Returns -1 if `mode`, `bytesPerBlock`, or coordinates are invalid.
   *
   * @param {number} mode
   * @param {number} bx
   * @param {number} by
   * @param {number} bytesPerBlock
   * @param {number} pitchInBlocks
   * @param {number} [pipeBankXor=0]
   * @returns {number}
   */
  function computeGfx10TiledByteOffset2D(
    mode,
    bx,
    by,
    bytesPerBlock,
    pitchInBlocks,
    pipeBankXor = 0
  ) {
    const traits = classifySwizzleMode(mode);
    const bppLog2 = bppToLog2(bytesPerBlock);
    if (
      !traits.valid ||
      bppLog2 < 0 ||
      !Number.isInteger(bx) ||
      !Number.isInteger(by) ||
      bx < 0 ||
      by < 0 ||
      !Number.isInteger(pitchInBlocks) ||
      pitchInBlocks < 0
    ) {
      return -1;
    }

    if (traits.isLinear) {
      return (by * pitchInBlocks + bx) * bytesPerBlock;
    }

    const extraLog2 = (traits.blkSizeLog2 - 8) >> 1;
    const wLog2 = W256_LOG2[bppLog2] + extraLog2;
    const hLog2 = H256_LOG2[bppLog2] + extraLog2;
    const tileW = 1 << wLog2;
    const tileH = 1 << hLog2;

    const effPitch = pitchInBlocks > 0 ? pitchInBlocks : tileW;
    const tilesPerRow = Math.floor((effPitch + tileW - 1) / tileW);

    const tileX = Math.floor(bx / tileW);
    const tileY = Math.floor(by / tileH);
    const localX = bx & (tileW - 1);
    const localY = by & (tileH - 1);

    const eq = traits.isDisplay ? EQ_DISPLAY[bppLog2] : EQ_STANDARD[bppLog2];
    let intra = 0;
    for (let i = 0; i < traits.blkSizeLog2; i += 1) {
      const term = eq[i];
      if (term === 0) {
        continue;
      }
      const axis = term >>> 4;
      const bit = term & 0xf;
      const coord = axis === 1 ? localX : localY;
      if (((coord >>> bit) & 1) !== 0) {
        intra |= 1 << i;
      }
    }

    if (traits.isXor) {
      intra = applyGfx10Xor64k(intra, pipeBankXor);
    }

    const blockBytes = 1 << traits.blkSizeLog2;
    const tileIndex = tileY * tilesPerRow + tileX;
    return tileIndex * blockBytes + intra;
  }

  /**
   * Compute required source footprint in bytes for a 2D GFX10 tiled or linear subresource.
   * Returns 0 if any parameter is invalid.
   *
   * @param {number} mode
   * @param {number} blocksX
   * @param {number} blocksY
   * @param {number} bytesPerBlock
   * @param {number} [pitchInBlocks=0]
   * @returns {number}
   */
  function computeGfx10TiledFootprint2D(
    mode,
    blocksX,
    blocksY,
    bytesPerBlock,
    pitchInBlocks = 0
  ) {
    if (
      !Number.isInteger(blocksX) ||
      !Number.isInteger(blocksY) ||
      blocksX < 1 ||
      blocksY < 1 ||
      !Number.isInteger(pitchInBlocks) ||
      pitchInBlocks < 0
    ) {
      return 0;
    }
    const shape = getTileShapeFast(mode, bytesPerBlock);
    if (!shape.valid) {
      return 0;
    }
    const effPitch = pitchInBlocks > 0 ? pitchInBlocks : blocksX;
    if (effPitch < blocksX) {
      return 0;
    }
    if (shape.isLinear) {
      return effPitch * bytesPerBlock * blocksY;
    }
    const tilesX = Math.floor((effPitch + shape.tileW - 1) / shape.tileW);
    const tilesY = Math.floor((blocksY + shape.tileH - 1) / shape.tileH);
    return tilesX * tilesY * shape.blockBytes;
  }

  /**
   * Compute the exact byte offset of 3D block/texel `(bx, by, bz)` in a GFX10 3D volume
   * (thick S3 for 4KB/64KB `_S` modes, stacked 2D tiles for 256B / `_D` modes, or linear).
   * Matches `tiled_byte_offset_shape()` in `runtime/gpu/gfx10_detile.cpp` bit-for-bit.
   * Returns -1 if any parameter is invalid.
   *
   * @param {number} mode
   * @param {number} bx
   * @param {number} by
   * @param {number} bz
   * @param {number} bytesPerBlock
   * @param {number} pitchInBlocks
   * @param {number} heightInBlocks
   * @param {number} [pipeBankXor=0]
   * @returns {number}
   */
  function computeGfx10TiledByteOffset3D(
    mode,
    bx,
    by,
    bz,
    bytesPerBlock,
    pitchInBlocks,
    heightInBlocks,
    pipeBankXor = 0
  ) {
    const shape = getTileShape3DFast(mode, bytesPerBlock);
    if (
      !shape.valid ||
      !Number.isInteger(bx) ||
      !Number.isInteger(by) ||
      !Number.isInteger(bz) ||
      bx < 0 ||
      by < 0 ||
      bz < 0 ||
      !Number.isInteger(pitchInBlocks) ||
      pitchInBlocks < 0 ||
      !Number.isInteger(heightInBlocks) ||
      heightInBlocks < 1
    ) {
      return -1;
    }

    if (shape.isLinear) {
      return ((bz * heightInBlocks + by) * pitchInBlocks + bx) * bytesPerBlock;
    }

    const bppLog2 = bppToLog2(bytesPerBlock);
    const tileW = shape.tileW;
    const tileH = shape.tileH;
    const tileD = shape.tileD;
    const effPitch = pitchInBlocks > 0 ? pitchInBlocks : tileW;
    const tilesPerRow = Math.floor((effPitch + tileW - 1) / tileW);
    const tilesPerCol = Math.floor((heightInBlocks + tileH - 1) / tileH);

    const tileX = Math.floor(bx / tileW);
    const tileY = Math.floor(by / tileH);
    const tileZ = Math.floor(bz / tileD);
    const localX = bx & (tileW - 1);
    const localY = by & (tileH - 1);
    const localZ = bz & (tileD - 1);

    const eq = shape.thick3D
      ? EQ_STANDARD_3D[bppLog2]
      : shape.isDisplay
        ? EQ_DISPLAY[bppLog2]
        : EQ_STANDARD[bppLog2];
    let intra = 0;
    for (let i = 0; i < shape.blkSizeLog2; i += 1) {
      const term = eq[i];
      if (term === 0) continue;
      const axis = term >>> 4;
      const bit = term & 0xf;
      const coord = axis === 1 ? localX : axis === 2 ? localY : localZ;
      if (((coord >>> bit) & 1) !== 0) {
        intra |= 1 << i;
      }
    }

    if (shape.isXor) {
      intra = applyGfx10Xor64k(intra, pipeBankXor);
    }

    const tilesPerSlice = tilesPerRow * tilesPerCol;
    const tileIndex = tileZ * tilesPerSlice + tileY * tilesPerRow + tileX;
    return tileIndex * shape.blockBytes + intra;
  }

  /**
   * Compute required source footprint in bytes for a 3D GFX10 tiled or linear volume subresource.
   * Returns 0 if any parameter is invalid.
   *
   * @param {number} mode
   * @param {number} blocksX
   * @param {number} blocksY
   * @param {number} depth
   * @param {number} bytesPerBlock
   * @param {number} [pitchInBlocks=0]
   * @returns {number}
   */
  function computeGfx10TiledFootprint3D(
    mode,
    blocksX,
    blocksY,
    depth,
    bytesPerBlock,
    pitchInBlocks = 0
  ) {
    if (
      !Number.isInteger(blocksX) ||
      !Number.isInteger(blocksY) ||
      !Number.isInteger(depth) ||
      blocksX < 1 ||
      blocksY < 1 ||
      depth < 1 ||
      !Number.isInteger(pitchInBlocks) ||
      pitchInBlocks < 0
    ) {
      return 0;
    }
    const shape = getTileShape3DFast(mode, bytesPerBlock);
    if (!shape.valid) {
      return 0;
    }
    const effPitch = pitchInBlocks > 0 ? pitchInBlocks : blocksX;
    if (effPitch < blocksX) {
      return 0;
    }
    if (shape.isLinear) {
      return effPitch * bytesPerBlock * blocksY * depth;
    }
    const tilesX = Math.floor((effPitch + shape.tileW - 1) / shape.tileW);
    const tilesY = Math.floor((blocksY + shape.tileH - 1) / shape.tileH);
    const tilesZ = Math.floor((depth + shape.tileD - 1) / shape.tileD);
    return tilesX * tilesY * tilesZ * shape.blockBytes;
  }

  /**
   * Compute workgroup dispatch dimensions for `(blocksX, blocksY, bytesPerBlock)` matching the
   * race-free word-packed WGSL compute kernel (4×1B or 2×2B texels per thread, 1 block per thread
   * for 4B/8B/16B).
   *
   * @param {number} blocksX
   * @param {number} blocksY
   * @param {number} bytesPerBlock
   */
  function computeDetileDispatchGrid(blocksX, blocksY, bytesPerBlock) {
    const threadsX =
      bytesPerBlock === 1
        ? Math.ceil(blocksX / 4)
        : bytesPerBlock === 2
          ? Math.ceil(blocksX / 2)
          : blocksX;
    const threadsY = blocksY;
    return {
      threadsX,
      threadsY,
      workgroupsX: Math.ceil(threadsX / DETILE_WORKGROUP_SIZE_X),
      workgroupsY: Math.ceil(threadsY / DETILE_WORKGROUP_SIZE_Y),
    };
  }

  function toUint8View(buf) {
    if (buf instanceof Uint8Array) {
      return buf;
    }
    if (ArrayBuffer.isView(buf)) {
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    if (buf instanceof ArrayBuffer) {
      return new Uint8Array(buf);
    }
    return null;
  }

  // Lazily populated 1D separable X/Y intra-tile offset LUTs (exact: intra = xLut[lx] | yLut[ly]).
  const DETILE_2D_LUT_CACHE = new Array(32 * 5).fill(null);
  function getDetile2DLut(mode, bppLog2, shape) {
    const key = mode * 5 + bppLog2;
    let lut = DETILE_2D_LUT_CACHE[key];
    if (lut !== null) return lut;
    const eq = shape.isDisplay ? EQ_DISPLAY[bppLog2] : EQ_STANDARD[bppLog2];
    const blkSizeLog2 = shape.blkSizeLog2;
    const xLut = new Uint16Array(shape.tileW);
    const yLut = new Uint16Array(shape.tileH);
    for (let i = 0; i < blkSizeLog2; i += 1) {
      const term = eq[i];
      if (term === 0) continue;
      const axis = term >>> 4;
      const bitMask = 1 << (term & 0xf);
      const outBit = 1 << i;
      if (axis === 1) {
        for (let x = 0; x < shape.tileW; x += 1) if ((x & bitMask) !== 0) xLut[x] |= outBit;
      } else {
        for (let y = 0; y < shape.tileH; y += 1) if ((y & bitMask) !== 0) yLut[y] |= outBit;
      }
    }
    lut = { xLut, yLut };
    DETILE_2D_LUT_CACHE[key] = lut;
    return lut;
  }

  function packDetileModeInfo(shape, bppLog2, pipeBankXor) {
    return (
      0x80000000 |
      (pipeBankXor & 0xff) |
      (shape.isDisplay ? 1 << 8 : 0) |
      (shape.isXor ? 1 << 9 : 0) |
      ((shape.blkSizeLog2 & 0x1f) << 10) |
      ((W256_LOG2[bppLog2] & 7) << 15) |
      ((H256_LOG2[bppLog2] & 7) << 18) |
      ((shape.wLog2 & 0xf) << 21) |
      ((shape.hLog2 & 0xf) << 25)
    ) >>> 0;
  }

  function resolveDetileUniformStride(device) {
    const raw =
      device &&
      device.limits &&
      typeof device.limits.minUniformBufferOffsetAlignment === 'number' &&
      device.limits.minUniformBufferOffsetAlignment >= 32 &&
      (device.limits.minUniformBufferOffsetAlignment &
        (device.limits.minUniformBufferOffsetAlignment - 1)) ===
        0
        ? device.limits.minUniformBufferOffsetAlignment
        : DETILE_UNIFORM_RING_STRIDE;
    return Math.max(DETILE_UNIFORM_RING_STRIDE, alignUp(DETILE_UNIFORM_BYTE_SIZE, raw));
  }

  function resolveSwizzleMode(params) {
    if (!params || typeof params !== 'object') {
      return GFX10_SWIZZLE_MODE.UNSUPPORTED;
    }
    if (params.swizzleMode !== undefined) {
      return Number.isInteger(params.swizzleMode)
        ? params.swizzleMode
        : GFX10_SWIZZLE_MODE.UNSUPPORTED;
    }
    if (params.d3d12Layout !== undefined) {
      return decodeD3d12Layout(params.d3d12Layout);
    }
    return GFX10_SWIZZLE_MODE.UNSUPPORTED;
  }

  /**
   * Pure JS exact reference 2D detiler matching the WGSL compute shader and
   * `runtime/gpu/gfx10_detile.cpp` bit-for-bit.
   *
   * @param {object} params
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} srcBytes
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} [dstBytes]
   */
  function failDetile2D(error) {
    return { ok: false, error, bytesWritten: 0, rowPitchBytes: 0, dstBytes: null };
  }

  function detile2DReference(params, srcBytes, dstBytes) {
    if (!params || typeof params !== 'object') return failDetile2D('missing params');
    const src = toUint8View(srcBytes);
    if (!src) return failDetile2D('invalid srcBytes');

    const mode = resolveSwizzleMode(params);
    const blocksX = params.blocksX, blocksY = params.blocksY, bytesPerBlock = params.bytesPerBlock;
    const shape = getTileShapeFast(mode, bytesPerBlock);
    if (!shape.valid) return failDetile2D('unsupported swizzleMode or bytesPerBlock');
    if (!Number.isInteger(blocksX) || !Number.isInteger(blocksY) || blocksX < 1 || blocksY < 1) {
      return failDetile2D('blocksX and blocksY must be positive integers');
    }

    const pitchInBlocks = params.pitchInBlocks !== undefined && params.pitchInBlocks !== 0 ? params.pitchInBlocks : blocksX;
    if (!Number.isInteger(pitchInBlocks) || pitchInBlocks < blocksX) return failDetile2D('pitchInBlocks must be an integer >= blocksX');

    const srcByteOffset = params.srcByteOffset !== undefined ? params.srcByteOffset : 0;
    const dstByteOffset = params.dstByteOffset !== undefined ? params.dstByteOffset : 0;
    if (!Number.isInteger(srcByteOffset) || srcByteOffset < 0 || !Number.isInteger(dstByteOffset) || dstByteOffset < 0) {
      return failDetile2D('srcByteOffset and dstByteOffset must be non-negative integers');
    }

    const tightRowBytes = blocksX * bytesPerBlock;
    const dstRowPitchBytes = params.dstRowPitchBytes !== undefined && params.dstRowPitchBytes !== 0 ? params.dstRowPitchBytes : tightRowBytes;
    if (!Number.isInteger(dstRowPitchBytes) || dstRowPitchBytes < tightRowBytes) {
      return failDetile2D('dstRowPitchBytes must be an integer >= blocksX * bytesPerBlock');
    }

    const rawSrcLimit = params.srcByteLimit !== undefined ? params.srcByteLimit : src.byteLength;
    if (!Number.isInteger(rawSrcLimit) || rawSrcLimit < 0) return failDetile2D('srcByteLimit must be a non-negative integer');
    const tailX = params.tailX !== undefined ? params.tailX : 0;
    const tailY = params.tailY !== undefined ? params.tailY : 0;
    if (!Number.isInteger(tailX) || tailX < 0 || tailX > 0xffff || !Number.isInteger(tailY) || tailY < 0 || tailY > 0xffff) {
      return failDetile2D('tailX and tailY must be integers in [0, 65535]');
    }
    if ((tailX > 0 || tailY > 0) && (shape.isLinear || tailX + blocksX > shape.tileW || tailY + blocksY > shape.tileH)) {
      return failDetile2D('mip tail coordinates exceed single tiled block');
    }

    const srcByteLimit = Math.min(rawSrcLimit, src.byteLength);
    const pipeBankXor = shape.isXor ? (params.pipeBankXor || 0) & 0xff : 0;
    const requiredDstSize = dstByteOffset + dstRowPitchBytes * blocksY;
    let dst = dstBytes !== undefined && dstBytes !== null ? toUint8View(dstBytes) : null;
    if (dstBytes !== undefined && dstBytes !== null && !dst) return failDetile2D('invalid dstBytes');
    if (!dst) dst = new Uint8Array(requiredDstSize);
    else if (dst.byteLength < requiredDstSize) return failDetile2D('dstBytes too small for output footprint');

    if (shape.isLinear) {
      const srcRowStride = pitchInBlocks * bytesPerBlock;
      for (let by = 0; by < blocksY; by += 1) {
        const dstRowBase = dstByteOffset + by * dstRowPitchBytes;
        const srcRowBase = srcByteOffset + by * srcRowStride;
        if (srcRowBase + tightRowBytes <= srcByteLimit) {
          dst.set(src.subarray(srcRowBase, srcRowBase + tightRowBytes), dstRowBase);
        } else {
          for (let bx = 0; bx < blocksX; bx += 1) {
            const absSrcOff = srcRowBase + bx * bytesPerBlock;
            const dstOff = dstRowBase + bx * bytesPerBlock;
            if (absSrcOff + bytesPerBlock <= srcByteLimit) {
              for (let b = 0; b < bytesPerBlock; b += 1) dst[dstOff + b] = src[absSrcOff + b];
            } else {
              for (let b = 0; b < bytesPerBlock; b += 1) dst[dstOff + b] = 0;
            }
          }
        }
      }
    } else {
      const bppLog2 = bppToLog2(bytesPerBlock);
      const { xLut, yLut } = getDetile2DLut(mode, bppLog2, shape);
      const blockBytes = shape.blockBytes;
      const tileW = shape.tileW;
      const wLog2 = shape.wLog2;
      const hLog2 = shape.hLog2;
      const tileWMask = tileW - 1;
      const tileHMask = shape.tileH - 1;
      const effPitch = pitchInBlocks > 0 ? pitchInBlocks : tileW;
      const tilesPerRow = Math.floor((effPitch + tileW - 1) / tileW);
      const isXor = shape.isXor;
      const useU32 =
        bytesPerBlock >= 4 &&
        (src.byteOffset & 3) === 0 &&
        (dst.byteOffset & 3) === 0 &&
        (srcByteOffset & 3) === 0 &&
        (dstByteOffset & 3) === 0 &&
        (dstRowPitchBytes & 3) === 0 &&
        (src.byteLength & 3) === 0 &&
        (dst.byteLength & 3) === 0;
      const sU32 = useU32 ? new Uint32Array(src.buffer, src.byteOffset, src.byteLength >>> 2) : null;
      const dU32 = useU32 ? new Uint32Array(dst.buffer, dst.byteOffset, dst.byteLength >>> 2) : null;

      for (let by = 0; by < blocksY; by += 1) {
        const dstRowBase = dstByteOffset + by * dstRowPitchBytes;
        const sy = by + tailY;
        const tileY = sy >>> hLog2;
        const yBase = yLut[sy & tileHMask];
        const tileRowBase = tileY * tilesPerRow;
        if (useU32) {
          const dstRowW = dstRowBase >>> 2;
          const wordsPerBlk = bytesPerBlock >>> 2;
          for (let bx = 0; bx < blocksX; bx += 1) {
            const sx = bx + tailX;
            let intra = xLut[sx & tileWMask] | yBase;
            if (isXor) intra = applyGfx10Xor64k(intra, pipeBankXor);
            const absSrcOff = srcByteOffset + (tileRowBase + (sx >>> wLog2)) * blockBytes + intra;
            const dW = dstRowW + bx * wordsPerBlk;
            if (absSrcOff + bytesPerBlock <= srcByteLimit) {
              const sW = absSrcOff >>> 2;
              dU32[dW] = sU32[sW];
              if (wordsPerBlk > 1) {
                dU32[dW + 1] = sU32[sW + 1];
                if (wordsPerBlk === 4) {
                  dU32[dW + 2] = sU32[sW + 2];
                  dU32[dW + 3] = sU32[sW + 3];
                }
              }
            } else {
              dU32[dW] = 0;
              if (wordsPerBlk > 1) {
                dU32[dW + 1] = 0;
                if (wordsPerBlk === 4) {
                  dU32[dW + 2] = 0;
                  dU32[dW + 3] = 0;
                }
              }
            }
          }
        } else {
          for (let bx = 0; bx < blocksX; bx += 1) {
            const sx = bx + tailX;
            let intra = xLut[sx & tileWMask] | yBase;
            if (isXor) intra = applyGfx10Xor64k(intra, pipeBankXor);
            const absSrcOff = srcByteOffset + (tileRowBase + (sx >>> wLog2)) * blockBytes + intra;
            const dstOff = dstRowBase + bx * bytesPerBlock;
            if (absSrcOff + bytesPerBlock <= srcByteLimit) {
              if (bytesPerBlock === 1) {
                dst[dstOff] = src[absSrcOff];
              } else if (bytesPerBlock === 2) {
                dst[dstOff] = src[absSrcOff];
                dst[dstOff + 1] = src[absSrcOff + 1];
              } else {
                for (let b = 0; b < bytesPerBlock; b += 1) dst[dstOff + b] = src[absSrcOff + b];
              }
            } else {
              for (let b = 0; b < bytesPerBlock; b += 1) dst[dstOff + b] = 0;
            }
          }
        }
      }
    }

    return {
      ok: true,
      error: null,
      bytesWritten: tightRowBytes * blocksY,
      rowPitchBytes: dstRowPitchBytes,
      blocksX,
      blocksY,
      dstBytes: dst,
    };
  }

  /**
   * Pure JS inverse encoder for synthetic round-trip testing: tiles linear 2D blocks into the
   * exact GFX10 2D tiled layout consumed by `detile2DReference` and the WGSL compute shader.
   *
   * @param {object} params
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} linearBytes
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} [tiledOutBytes]
   */
  function tile2DReference(params, linearBytes, tiledOutBytes) {
    if (!params || typeof params !== 'object') {
      return { ok: false, error: 'missing params', tiledBytes: null, footprintBytes: 0 };
    }
    const lin = toUint8View(linearBytes);
    if (!lin) {
      return { ok: false, error: 'invalid linearBytes', tiledBytes: null, footprintBytes: 0 };
    }

    const mode = resolveSwizzleMode(params);
    const blocksX = params.blocksX;
    const blocksY = params.blocksY;
    const bytesPerBlock = params.bytesPerBlock;
    const pitchInBlocks =
      params.pitchInBlocks !== undefined && params.pitchInBlocks !== 0
        ? params.pitchInBlocks
        : blocksX;
    const footprintBytes = computeGfx10TiledFootprint2D(
      mode,
      blocksX,
      blocksY,
      bytesPerBlock,
      pitchInBlocks
    );
    if (footprintBytes <= 0) {
      return {
        ok: false,
        error: 'invalid layout, format, or dimensions',
        tiledBytes: null,
        footprintBytes: 0,
      };
    }

    const tightRowBytes = blocksX * bytesPerBlock;
    const linearRowPitchBytes =
      params.linearRowPitchBytes !== undefined && params.linearRowPitchBytes !== 0
        ? params.linearRowPitchBytes
        : tightRowBytes;
    const linearByteOffset = params.linearByteOffset !== undefined ? params.linearByteOffset : 0;
    const tiledByteOffset = params.tiledByteOffset !== undefined ? params.tiledByteOffset : 0;
    if (
      !Number.isInteger(linearRowPitchBytes) ||
      linearRowPitchBytes < tightRowBytes ||
      !Number.isInteger(linearByteOffset) ||
      linearByteOffset < 0 ||
      !Number.isInteger(tiledByteOffset) ||
      tiledByteOffset < 0
    ) {
      return { ok: false, error: 'invalid offsets or row pitch', tiledBytes: null, footprintBytes: 0 };
    }
    if (lin.byteLength < linearByteOffset + linearRowPitchBytes * blocksY) {
      return { ok: false, error: 'linearBytes truncated', tiledBytes: null, footprintBytes: 0 };
    }

    const shape = getTileShapeFast(mode, bytesPerBlock);
    const tailX = params.tailX !== undefined ? params.tailX : 0;
    const tailY = params.tailY !== undefined ? params.tailY : 0;
    if (
      !Number.isInteger(tailX) ||
      tailX < 0 ||
      tailX > 0xffff ||
      !Number.isInteger(tailY) ||
      tailY < 0 ||
      tailY > 0xffff
    ) {
      return { ok: false, error: 'invalid mip tail coordinates', tiledBytes: null, footprintBytes: 0 };
    }
    if ((tailX > 0 || tailY > 0) && (shape.isLinear || tailX + blocksX > shape.tileW || tailY + blocksY > shape.tileH)) {
      return { ok: false, error: 'mip tail coordinates exceed single tiled block', tiledBytes: null, footprintBytes: 0 };
    }
    const effFootprintBytes = tailX > 0 || tailY > 0 ? shape.blockBytes : footprintBytes;
    const pipeBankXor = shape.isXor ? (params.pipeBankXor || 0) & 0xff : 0;
    const requiredTiledSize = tiledByteOffset + effFootprintBytes;
    let out = tiledOutBytes !== undefined && tiledOutBytes !== null ? toUint8View(tiledOutBytes) : null;
    if (!out) {
      out = new Uint8Array(requiredTiledSize);
    } else if (out.byteLength < requiredTiledSize) {
      return { ok: false, error: 'tiledOutBytes too small', tiledBytes: null, footprintBytes: 0 };
    }

    if (shape.isLinear) {
      for (let by = 0; by < blocksY; by += 1) {
        const linRow = linearByteOffset + by * linearRowPitchBytes;
        const dstRow = tiledByteOffset + by * pitchInBlocks * bytesPerBlock;
        for (let bx = 0; bx < blocksX; bx += 1) {
          const dstOff = dstRow + bx * bytesPerBlock;
          const srcOff = linRow + bx * bytesPerBlock;
          for (let b = 0; b < bytesPerBlock; b += 1) {
            out[dstOff + b] = lin[srcOff + b];
          }
        }
      }
    } else {
      const bppLog2 = bppToLog2(bytesPerBlock);
      const { xLut, yLut } = getDetile2DLut(mode, bppLog2, shape);
      const blockBytes = shape.blockBytes;
      const tileW = shape.tileW;
      const wLog2 = shape.wLog2;
      const hLog2 = shape.hLog2;
      const tileWMask = tileW - 1;
      const tileHMask = shape.tileH - 1;
      const effPitch = pitchInBlocks > 0 ? pitchInBlocks : tileW;
      const tilesPerRow = Math.floor((effPitch + tileW - 1) / tileW);
      const isXor = shape.isXor;

      for (let by = 0; by < blocksY; by += 1) {
        const linRow = linearByteOffset + by * linearRowPitchBytes;
        const sy = by + tailY;
        const yBase = yLut[sy & tileHMask];
        const tileRowBase = (sy >>> hLog2) * tilesPerRow;
        for (let bx = 0; bx < blocksX; bx += 1) {
          const sx = bx + tailX;
          let intra = xLut[sx & tileWMask] | yBase;
          if (isXor) intra = applyGfx10Xor64k(intra, pipeBankXor);
          const dstOff = tiledByteOffset + (tileRowBase + (sx >>> wLog2)) * blockBytes + intra;
          const srcOff = linRow + bx * bytesPerBlock;
          for (let b = 0; b < bytesPerBlock; b += 1) out[dstOff + b] = lin[srcOff + b];
        }
      }
    }

    return {
      ok: true,
      error: null,
      tiledBytes: out,
      footprintBytes: effFootprintBytes,
    };
  }

  /**
   * Pure JS exact reference 3D volume / multi-slice 2D-array / cubemap detiler matching
   * `runtime/gpu/gfx10_detile.cpp` (`kEqStandard3D` thick S3 for 3D `_S` 4KB/64KB modes,
   * stacked 2D tiles for 3D `_D`/256B and 2D-array/cubemap slices when `isArray: true`).
   *
   * @param {object} params
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} srcBytes
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} [dstBytes]
   */
  function detile3DReference(params, srcBytes, dstBytes) {
    if (!params || typeof params !== 'object') {
      return { ok: false, error: 'missing params', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }
    const src = toUint8View(srcBytes);
    if (!src) {
      return { ok: false, error: 'invalid srcBytes', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    const mode = resolveSwizzleMode(params);
    const blocksX = params.blocksX;
    const blocksY = params.blocksY;
    const depth = params.depth !== undefined ? params.depth : params.depthOrArrayLayers !== undefined ? params.depthOrArrayLayers : 1;
    const bytesPerBlock = params.bytesPerBlock;
    const isArray = Boolean(params.isArray);
    const shape = isArray ? getTileShapeFast(mode, bytesPerBlock) : getTileShape3DFast(mode, bytesPerBlock);

    if (!shape.valid) {
      return { ok: false, error: 'unsupported swizzleMode or bytesPerBlock', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }
    if (
      !Number.isInteger(blocksX) ||
      !Number.isInteger(blocksY) ||
      !Number.isInteger(depth) ||
      blocksX < 1 ||
      blocksY < 1 ||
      depth < 1
    ) {
      return { ok: false, error: 'blocksX, blocksY, and depth must be positive integers', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    const pitchInBlocks =
      params.pitchInBlocks !== undefined && params.pitchInBlocks !== 0
        ? params.pitchInBlocks
        : blocksX;
    if (!Number.isInteger(pitchInBlocks) || pitchInBlocks < blocksX) {
      return { ok: false, error: 'pitchInBlocks must be an integer >= blocksX', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    const srcByteOffset = params.srcByteOffset !== undefined ? params.srcByteOffset : 0;
    const dstByteOffset = params.dstByteOffset !== undefined ? params.dstByteOffset : 0;
    if (
      !Number.isInteger(srcByteOffset) ||
      srcByteOffset < 0 ||
      !Number.isInteger(dstByteOffset) ||
      dstByteOffset < 0
    ) {
      return { ok: false, error: 'srcByteOffset and dstByteOffset must be non-negative integers', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    const tightRowBytes = blocksX * bytesPerBlock;
    const dstRowPitchBytes =
      params.dstRowPitchBytes !== undefined && params.dstRowPitchBytes !== 0
        ? params.dstRowPitchBytes
        : tightRowBytes;
    if (!Number.isInteger(dstRowPitchBytes) || dstRowPitchBytes < tightRowBytes) {
      return { ok: false, error: 'dstRowPitchBytes must be an integer >= blocksX * bytesPerBlock', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }
    const dstRowsPerImage =
      params.dstRowsPerImage !== undefined && params.dstRowsPerImage !== 0
        ? params.dstRowsPerImage
        : blocksY;
    if (!Number.isInteger(dstRowsPerImage) || dstRowsPerImage < blocksY) {
      return { ok: false, error: 'dstRowsPerImage must be an integer >= blocksY', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    const rawSrcLimit =
      params.srcByteLimit !== undefined ? params.srcByteLimit : src.byteLength;
    if (!Number.isInteger(rawSrcLimit) || rawSrcLimit < 0) {
      return { ok: false, error: 'srcByteLimit must be a non-negative integer', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }
    const srcByteLimit = Math.min(rawSrcLimit, src.byteLength);
    const pipeBankXor = shape.isXor ? (params.pipeBankXor || 0) & 0xff : 0;
    const dstSliceBytes = dstRowPitchBytes * dstRowsPerImage;
    const requiredDstSize = dstByteOffset + dstSliceBytes * depth;

    let dst = dstBytes !== undefined && dstBytes !== null ? toUint8View(dstBytes) : null;
    if (dstBytes !== undefined && dstBytes !== null && !dst) {
      return { ok: false, error: 'invalid dstBytes', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }
    if (!dst) {
      dst = new Uint8Array(requiredDstSize);
    } else if (dst.byteLength < requiredDstSize) {
      return { ok: false, error: 'dstBytes too small for 3D output footprint', bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
    }

    if (isArray || !shape.thick3D) {
      const defaultSliceStride = computeGfx10TiledFootprint2D(mode, blocksX, blocksY, bytesPerBlock, pitchInBlocks);
      const srcSliceStride =
        params.srcSliceStrideBytes !== undefined && params.srcSliceStrideBytes > 0
          ? params.srcSliceStrideBytes
          : defaultSliceStride;
      const tailX = params.tailX !== undefined ? params.tailX : 0;
      const tailY = params.tailY !== undefined ? params.tailY : 0;
      const sliceParams = {
        swizzleMode: mode,
        blocksX,
        blocksY,
        bytesPerBlock,
        pitchInBlocks,
        pipeBankXor,
        tailX,
        tailY,
        srcByteOffset,
        srcByteLimit,
        dstByteOffset,
        dstRowPitchBytes,
      };
      for (let z = 0; z < depth; z += 1) {
        sliceParams.srcByteOffset = srcByteOffset + z * srcSliceStride;
        sliceParams.dstByteOffset = dstByteOffset + z * dstSliceBytes;
        const res = detile2DReference(sliceParams, src, dst);
        if (!res.ok) {
          return { ok: false, error: res.error, bytesWritten: 0, rowPitchBytes: 0, rowsPerImage: 0, dstBytes: null };
        }
      }
      return {
        ok: true,
        error: null,
        bytesWritten: tightRowBytes * blocksY * depth,
        rowPitchBytes: dstRowPitchBytes,
        rowsPerImage: dstRowsPerImage,
        blocksX,
        blocksY,
        depth,
        dstBytes: dst,
      };
    }

    // Thick 3D S3 detile path (4KB_S / 64KB_S / VAR_S with optional _X XOR).
    const bppLog2 = bppToLog2(bytesPerBlock);
    const eq = EQ_STANDARD_3D[bppLog2];
    const blkSizeLog2 = shape.blkSizeLog2;
    const blockBytes = shape.blockBytes;
    const tileW = shape.tileW;
    const tileH = shape.tileH;
    const tileD = shape.tileD;
    const wLog2 = shape.wLog2;
    const hLog2 = shape.hLog2;
    const dLog2 = shape.dLog2;
    const tileWMask = tileW - 1;
    const tileHMask = tileH - 1;
    const tileDMask = tileD - 1;
    const tilesPerRow = Math.floor((pitchInBlocks + tileW - 1) / tileW);
    const tilesPerCol = Math.floor((blocksY + tileH - 1) / tileH);
    const tilesPerSlice = tilesPerRow * tilesPerCol;
    const isXor = shape.isXor;
    const tailX = params.tailX !== undefined ? params.tailX : 0;
    const tailY = params.tailY !== undefined ? params.tailY : 0;
    const tailZ = params.tailZ !== undefined ? params.tailZ : 0;

    for (let bz = 0; bz < depth; bz += 1) {
      const dstSliceBase = dstByteOffset + bz * dstSliceBytes;
      const sz = bz + tailZ;
      const tileZ = sz >>> dLog2;
      const localZ = sz & tileDMask;
      const tileZBase = tileZ * tilesPerSlice;
      for (let by = 0; by < blocksY; by += 1) {
        const dstRowBase = dstSliceBase + by * dstRowPitchBytes;
        const sy = by + tailY;
        const tileY = sy >>> hLog2;
        const localY = sy & tileHMask;
        const tileZYBase = tileZBase + tileY * tilesPerRow;
        for (let bx = 0; bx < blocksX; bx += 1) {
          const sx = bx + tailX;
          const tileX = sx >>> wLog2;
          const localX = sx & tileWMask;
          let intra = 0;
          for (let i = 0; i < blkSizeLog2; i += 1) {
            const term = eq[i];
            if (term === 0) continue;
            const axis = term >>> 4;
            const coord = axis === 1 ? localX : axis === 2 ? localY : localZ;
            if (((coord >>> (term & 0xf)) & 1) !== 0) {
              intra |= 1 << i;
            }
          }
          if (isXor) {
            intra = applyGfx10Xor64k(intra, pipeBankXor);
          }
          const absSrcOff = srcByteOffset + (tileZYBase + tileX) * blockBytes + intra;
          const dstOff = dstRowBase + bx * bytesPerBlock;
          if (absSrcOff + bytesPerBlock <= srcByteLimit) {
            for (let b = 0; b < bytesPerBlock; b += 1) {
              dst[dstOff + b] = src[absSrcOff + b];
            }
          } else {
            for (let b = 0; b < bytesPerBlock; b += 1) {
              dst[dstOff + b] = 0;
            }
          }
        }
      }
    }

    return {
      ok: true,
      error: null,
      bytesWritten: tightRowBytes * blocksY * depth,
      rowPitchBytes: dstRowPitchBytes,
      rowsPerImage: dstRowsPerImage,
      blocksX,
      blocksY,
      depth,
      dstBytes: dst,
    };
  }

  /**
   * Pure JS inverse encoder for synthetic 3D volume / 2D-array round-trip testing.
   *
   * @param {object} params
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} linearBytes
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} [tiledOutBytes]
   */
  function tile3DReference(params, linearBytes, tiledOutBytes) {
    if (!params || typeof params !== 'object') {
      return { ok: false, error: 'missing params', tiledBytes: null, footprintBytes: 0 };
    }
    const lin = toUint8View(linearBytes);
    if (!lin) {
      return { ok: false, error: 'invalid linearBytes', tiledBytes: null, footprintBytes: 0 };
    }

    const mode = resolveSwizzleMode(params);
    const blocksX = params.blocksX;
    const blocksY = params.blocksY;
    const depth = params.depth !== undefined ? params.depth : params.depthOrArrayLayers !== undefined ? params.depthOrArrayLayers : 1;
    const bytesPerBlock = params.bytesPerBlock;
    const isArray = Boolean(params.isArray);
    const pitchInBlocks =
      params.pitchInBlocks !== undefined && params.pitchInBlocks !== 0
        ? params.pitchInBlocks
        : blocksX;

    const shape = isArray ? getTileShapeFast(mode, bytesPerBlock) : getTileShape3DFast(mode, bytesPerBlock);
    if (!shape.valid || !Number.isInteger(depth) || depth < 1) {
      return { ok: false, error: 'invalid layout, format, or dimensions', tiledBytes: null, footprintBytes: 0 };
    }
    const footprintBytes = isArray
      ? computeGfx10TiledFootprint2D(mode, blocksX, blocksY, bytesPerBlock, pitchInBlocks) * depth
      : computeGfx10TiledFootprint3D(mode, blocksX, blocksY, depth, bytesPerBlock, pitchInBlocks);
    if (footprintBytes <= 0) {
      return { ok: false, error: 'invalid layout, format, or dimensions', tiledBytes: null, footprintBytes: 0 };
    }

    const tightRowBytes = blocksX * bytesPerBlock;
    const linearRowPitchBytes =
      params.linearRowPitchBytes !== undefined && params.linearRowPitchBytes !== 0
        ? params.linearRowPitchBytes
        : tightRowBytes;
    const linearRowsPerImage =
      params.linearRowsPerImage !== undefined && params.linearRowsPerImage !== 0
        ? params.linearRowsPerImage
        : blocksY;
    const linearByteOffset = params.linearByteOffset !== undefined ? params.linearByteOffset : 0;
    const tiledByteOffset = params.tiledByteOffset !== undefined ? params.tiledByteOffset : 0;
    const linSliceBytes = linearRowPitchBytes * linearRowsPerImage;
    if (lin.byteLength < linearByteOffset + linSliceBytes * depth) {
      return { ok: false, error: 'linearBytes truncated', tiledBytes: null, footprintBytes: 0 };
    }

    const requiredTiledSize = tiledByteOffset + footprintBytes;
    let out = tiledOutBytes !== undefined && tiledOutBytes !== null ? toUint8View(tiledOutBytes) : null;
    if (!out) {
      out = new Uint8Array(requiredTiledSize);
    } else if (out.byteLength < requiredTiledSize) {
      return { ok: false, error: 'tiledOutBytes too small', tiledBytes: null, footprintBytes: 0 };
    }

    const pipeBankXor = shape.isXor ? (params.pipeBankXor || 0) & 0xff : 0;

    if (isArray || !shape.thick3D) {
      const sliceFootprint = computeGfx10TiledFootprint2D(mode, blocksX, blocksY, bytesPerBlock, pitchInBlocks);
      const sliceParams = {
        swizzleMode: mode,
        blocksX,
        blocksY,
        bytesPerBlock,
        pitchInBlocks,
        pipeBankXor,
        linearRowPitchBytes,
        linearByteOffset,
        tiledByteOffset,
      };
      for (let z = 0; z < depth; z += 1) {
        sliceParams.linearByteOffset = linearByteOffset + z * linSliceBytes;
        sliceParams.tiledByteOffset = tiledByteOffset + z * sliceFootprint;
        const res = tile2DReference(sliceParams, lin, out);
        if (!res.ok) {
          return { ok: false, error: res.error, tiledBytes: null, footprintBytes: 0 };
        }
      }
      return { ok: true, error: null, tiledBytes: out, footprintBytes };
    }

    const bppLog2 = bppToLog2(bytesPerBlock);
    const eq = EQ_STANDARD_3D[bppLog2];
    const blkSizeLog2 = shape.blkSizeLog2;
    const blockBytes = shape.blockBytes;
    const tileW = shape.tileW;
    const tileH = shape.tileH;
    const tileD = shape.tileD;
    const wLog2 = shape.wLog2;
    const hLog2 = shape.hLog2;
    const dLog2 = shape.dLog2;
    const tileWMask = tileW - 1;
    const tileHMask = tileH - 1;
    const tileDMask = tileD - 1;
    const tilesPerRow = Math.floor((pitchInBlocks + tileW - 1) / tileW);
    const tilesPerCol = Math.floor((blocksY + tileH - 1) / tileH);
    const tilesPerSlice = tilesPerRow * tilesPerCol;
    const isXor = shape.isXor;

    for (let bz = 0; bz < depth; bz += 1) {
      const linSlice = linearByteOffset + bz * linSliceBytes;
      const tileZ = bz >>> dLog2;
      const localZ = bz & tileDMask;
      const tileZBase = tileZ * tilesPerSlice;
      for (let by = 0; by < blocksY; by += 1) {
        const linRow = linSlice + by * linearRowPitchBytes;
        const tileY = by >>> hLog2;
        const localY = by & tileHMask;
        const tileZYBase = tileZBase + tileY * tilesPerRow;
        for (let bx = 0; bx < blocksX; bx += 1) {
          const tileX = bx >>> wLog2;
          const localX = bx & tileWMask;
          let intra = 0;
          for (let i = 0; i < blkSizeLog2; i += 1) {
            const term = eq[i];
            if (term === 0) continue;
            const axis = term >>> 4;
            const coord = axis === 1 ? localX : axis === 2 ? localY : localZ;
            if (((coord >>> (term & 0xf)) & 1) !== 0) {
              intra |= 1 << i;
            }
          }
          if (isXor) {
            intra = applyGfx10Xor64k(intra, pipeBankXor);
          }
          const dstOff = tiledByteOffset + (tileZYBase + tileX) * blockBytes + intra;
          const srcOff = linRow + bx * bytesPerBlock;
          for (let b = 0; b < bytesPerBlock; b += 1) {
            out[dstOff + b] = lin[srcOff + b];
          }
        }
      }
    }

    return { ok: true, error: null, tiledBytes: out, footprintBytes };
  }

  // Cached immutable WGSL source string (100% standard WebGPU WGSL v1.0, zero vendor extensions).
  const GFX10_DETILE_WGSL = /* wgsl */ `
// Cross-GPU AMD GFX10 / RDNA2 2D thin texture detiler (standard WebGPU WGSL v1.0).
// Matches runtime/gpu/gfx10_detile.cpp AMD addrlib RB+ equations bit-for-bit.
// Race-free on 1B and 2B formats: each thread packs 4x1B or 2x2B linear texels into one u32 write.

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
  tailXY: u32,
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

  let modeInfo = params.pipeBankXor;
  var isDisplay: bool = false;
  var isXor: bool = false;
  var blkSizeLog2: u32 = 16u;
  var w256: u32 = 2u;
  var h256: u32 = 2u;
  var wLog2: u32 = 0u;
  var hLog2: u32 = 0u;
  if ((modeInfo & 0x80000000u) != 0u) {
    isDisplay = ((modeInfo >> 8u) & 1u) != 0u;
    isXor = ((modeInfo >> 9u) & 1u) != 0u;
    blkSizeLog2 = (modeInfo >> 10u) & 0x1Fu;
    w256 = (modeInfo >> 15u) & 7u;
    h256 = (modeInfo >> 18u) & 7u;
    wLog2 = (modeInfo >> 21u) & 0xFu;
    hLog2 = (modeInfo >> 25u) & 0xFu;
  } else {
    isDisplay = (mode == 2u) || (mode == 6u) || (mode == 10u) || (mode == 14u) || (mode == 26u) || (mode == 30u);
    isXor = (mode == 25u) || (mode == 26u) || (mode == 29u) || (mode == 30u);
    if (mode == 1u || mode == 2u) { blkSizeLog2 = 8u; } else if (mode == 5u || mode == 6u) { blkSizeLog2 = 12u; }
    if (bpb == 1u) { w256 = 4u; h256 = 4u; }
    else if (bpb == 2u) { w256 = 4u; h256 = 3u; }
    else if (bpb == 4u) { w256 = 3u; h256 = 3u; }
    else if (bpb == 8u) { w256 = 3u; h256 = 2u; }
    let extraLog2 = (blkSizeLog2 - 8u) >> 1u;
    wLog2 = w256 + extraLog2;
    hLog2 = h256 + extraLog2;
  }
  let tileWMask = (1u << wLog2) - 1u;
  let tileHMask = (1u << hLog2) - 1u;

  let tailX = params.tailXY & 0xFFFFu;
  let tailY = (params.tailXY >> 16u) & 0xFFFFu;
  let sx = bx + tailX;
  let sy = by + tailY;

  let tileX = sx >> wLog2;
  let tileY = sy >> hLog2;
  let lx = sx & tileWMask;
  let ly = sy & tileHMask;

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

  var tilesPerRow = params.tilesPerRow;
  if (tilesPerRow == 0u) {
    let tileW = 1u << wLog2;
    let effPitch = select(tileW, params.pitchInBlocks, params.pitchInBlocks > 0u);
    tilesPerRow = (effPitch + tileW - 1u) >> wLog2;
  }

  let tileIndex = tileY * tilesPerRow + tileX;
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
`.trim();

  /**
   * Return the standard WebGPU WGSL compute shader source for GFX10 2D texture detiling.
   *
   * @returns {string}
   */
  function buildGfx10DetileWgsl() {
    return GFX10_DETILE_WGSL;
  }

  function hasComputeDeviceCapabilities(device) {
    if (!device || typeof device !== 'object') {
      return false;
    }
    return (
      typeof device.createShaderModule === 'function' &&
      typeof device.createBindGroupLayout === 'function' &&
      typeof device.createPipelineLayout === 'function' &&
      typeof device.createComputePipeline === 'function' &&
      typeof device.createBuffer === 'function' &&
      typeof device.createBindGroup === 'function' &&
      device.queue !== null &&
      device.queue !== undefined &&
      typeof device.queue.writeBuffer === 'function'
    );
  }

  /**
   * Cross-GPU WebGPU compute-shader GFX10 2D texture detiler.
   *
   * Lazily compiles and caches a single standard-WGSL compute pipeline, reuses a 48-byte
   * uniform `GPUBuffer` + `Uint32Array(12)` scratch (zero steady-state per-dispatch allocations),
   * and provides `detileBufferToBuffer` + `detileToTexture` (256-byte `bytesPerRow` staging ready).
   */
  class GpuTextureDetiler {
    /**
     * @param {GPUDevice | { device: GPUDevice, labelPrefix?: string, maxStagingBytes?: number }} deviceOrOptions
     */
    constructor(deviceOrOptions) {
      let device = null;
      let labelPrefix = 'playgta6-gfx10-detile';
      let maxStagingBytes = 64 * 1024 * 1024;
      let maxBindGroupCacheEntries = DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES;
      let onRetireBuffer = null;
      let useDynamicRingOpt = undefined;
      let ringSlots = DETILE_UNIFORM_RING_SLOTS;

      if (deviceOrOptions && typeof deviceOrOptions === 'object') {
        if ('device' in deviceOrOptions) {
          device = deviceOrOptions.device || null;
          if (typeof deviceOrOptions.labelPrefix === 'string' && deviceOrOptions.labelPrefix.length > 0) {
            labelPrefix = deviceOrOptions.labelPrefix;
          }
          if (Number.isInteger(deviceOrOptions.maxStagingBytes) && deviceOrOptions.maxStagingBytes > 0) {
            maxStagingBytes = deviceOrOptions.maxStagingBytes;
          }
          if (Number.isInteger(deviceOrOptions.maxBindGroupCacheEntries) && deviceOrOptions.maxBindGroupCacheEntries > 0) {
            maxBindGroupCacheEntries = deviceOrOptions.maxBindGroupCacheEntries;
          }
          if (typeof deviceOrOptions.onRetireBuffer === 'function') {
            onRetireBuffer = deviceOrOptions.onRetireBuffer;
          }
          if (typeof deviceOrOptions.useDynamicUniformRing === 'boolean') {
            useDynamicRingOpt = deviceOrOptions.useDynamicUniformRing;
          }
          if (Number.isInteger(deviceOrOptions.uniformRingSlots) && deviceOrOptions.uniformRingSlots >= 1) {
            ringSlots = deviceOrOptions.uniformRingSlots;
          }
        } else {
          device = deviceOrOptions;
        }
      }

      this._device = device;
      this._labelPrefix = labelPrefix;
      this._maxStagingBytes = maxStagingBytes;
      this._maxBindGroupCacheEntries = maxBindGroupCacheEntries;
      this._onRetireBuffer = onRetireBuffer;
      this._useDynamicRingOpt = useDynamicRingOpt;
      this._uniformRingSlots = ringSlots;
      this._useDynamicUniformRing = this._resolveDynamicRingEnabled(device);
      this._uniformRingStride = resolveDetileUniformStride(device);
      this._uniformRingSlot = 0;
      this._retiredUniformBuffers = [];
      this._destroyed = false;

      // Lazily created WebGPU pipeline & reusable uniform/staging resources.
      this._shaderModule = null;
      this._bindGroupLayout = null;
      this._pipelineLayout = null;
      this._pipeline = null;
      this._uniformBuffer = null;
      this._pipelineCompiled = false;

      this._stagingBuffer = null;
      this._stagingBufferSize = 0;

      // Bounded O(1)-touch/evict LRU bind-group cache keyed by (src, srcSize, dst, dstSize).
      this._bgCacheSrc = new Array(maxBindGroupCacheEntries).fill(null);
      this._bgCacheSrcSize = new Float64Array(maxBindGroupCacheEntries).fill(-1);
      this._bgCacheDst = new Array(maxBindGroupCacheEntries).fill(null);
      this._bgCacheDstSize = new Float64Array(maxBindGroupCacheEntries).fill(-1);
      this._bgCacheGroup = new Array(maxBindGroupCacheEntries).fill(null);
      this._bgCachePrev = new Int32Array(maxBindGroupCacheEntries).fill(-1);
      this._bgCacheNext = new Int32Array(maxBindGroupCacheEntries).fill(-1);
      this._bgCacheHead = -1;
      this._bgCacheTail = -1;
      this._bgCacheCount = 0;

      // Pre-allocated scratch & descriptor objects (zero allocations per dispatch in steady state).
      this._checkedScratch = {
        ok: false, reason: null, swizzleMode: 0, bytesPerBlock: 0, blocksX: 0, blocksY: 0,
        pitchInBlocks: 0, pipeBankXor: 0, srcByteOffset: 0, dstByteOffset: 0, dstRowPitchBytes: 0,
        srcByteLimit: undefined, tilesPerRow: 0, tailX: 0, tailY: 0, workgroupsX: 0, workgroupsY: 0,
        tightRowBytes: 0, srcFootprintBytes: 0, dstFootprintBytes: 0,
      };
      this._uniformScratch = new Uint32Array(DETILE_UNIFORM_U32_COUNT);
      this._dynamicOffsetScratch = [0];
      this._computePassDesc = { label: `${this._labelPrefix}-pass` };
      this._bgEntry0 = { binding: 0, resource: { buffer: null } };
      this._bgEntry1 = { binding: 1, resource: { buffer: null } };
      this._bgEntry2 = { binding: 2, resource: { buffer: null } };
      this._bgDesc = {
        label: `${this._labelPrefix}-bg`,
        layout: null,
        entries: [this._bgEntry0, this._bgEntry1, this._bgEntry2],
      };
      this._copySrcDesc = { buffer: null, offset: 0, bytesPerRow: 0, rowsPerImage: 0 };
      this._copyOrigin = { x: 0, y: 0, z: 0 };
      this._copyDstDesc = { texture: null, mipLevel: 0, origin: this._copyOrigin, aspect: 'all' };
      this._copyExtent = { width: 0, height: 0, depthOrArrayLayers: 1 };
      this._dispatchScratch = {
        ok: false, fallback: false, reason: null, workgroupsX: 0, workgroupsY: 0,
        dstRowPitchBytes: 0, srcByteLimit: 0, bytesDetiled: 0, dynamicOffset: 0,
      };

      // Sanitized telemetry counters.
      this._gpuDetileDispatches = 0;
      this._gpuDetileBytes = 0;
      this._gpuDetileFallbackCount = 0;
      this._uniformRingOverflows = 0;
      this._bgCacheHits = 0;
      this._bgCacheMisses = 0;
      this._bgCacheEvictions = 0;
      this._deviceLostResets = 0;
    }

    _resolveDynamicRingEnabled(device) {
      if (this._useDynamicRingOpt === true) return true;
      if (this._useDynamicRingOpt === false) return false;
      return Boolean(
        device &&
          device.limits &&
          typeof device.limits.minUniformBufferOffsetAlignment === 'number' &&
          device.limits.minUniformBufferOffsetAlignment >= 32
      );
    }

    get isDestroyed() {
      return this._destroyed;
    }

    get pipelineCompiled() {
      return this._pipelineCompiled;
    }

    _getMaxWorkgroupsPerDimension() {
      const lim =
        this._device &&
        this._device.limits &&
        typeof this._device.limits.maxComputeWorkgroupsPerDimension === 'number' &&
        this._device.limits.maxComputeWorkgroupsPerDimension > 0
          ? this._device.limits.maxComputeWorkgroupsPerDimension
          : DEFAULT_MAX_WORKGROUPS_PER_DIM;
      return lim;
    }

    _validateDescInto(out, desc, requireBufferRowAlignment, force256RowAlign) {
      out.ok = false;
      if (this._destroyed) {
        out.reason = 'detiler destroyed';
        return false;
      }
      if (!hasComputeDeviceCapabilities(this._device)) {
        out.reason = 'device lacks WebGPU compute capabilities';
        return false;
      }
      if (!desc || typeof desc !== 'object') {
        out.reason = 'missing descriptor';
        return false;
      }
      if (desc.depth !== undefined && desc.depth !== 1) {
        out.reason = '3D textures are not supported by 2D thin GPU detiler';
        return false;
      }
      if (desc.dimension !== undefined && desc.dimension !== '2d' && desc.dimension !== 2) {
        out.reason = 'only 2D thin textures are supported';
        return false;
      }

      const swizzleMode = resolveSwizzleMode(desc);
      const bytesPerBlock = desc.bytesPerBlock;
      const shape = getTileShapeFast(swizzleMode, bytesPerBlock);
      if (!shape.valid) {
        out.reason = 'unsupported swizzleMode or bytesPerBlock';
        return false;
      }

      const blocksX = desc.blocksX;
      const blocksY = desc.blocksY;
      if (!Number.isInteger(blocksX) || !Number.isInteger(blocksY) || blocksX < 1 || blocksY < 1) {
        out.reason = 'blocksX and blocksY must be positive integers';
        return false;
      }

      const threadsX =
        bytesPerBlock === 1
          ? (blocksX + 3) >>> 2
          : bytesPerBlock === 2
            ? (blocksX + 1) >>> 1
            : blocksX;
      const workgroupsX = Math.ceil(threadsX / DETILE_WORKGROUP_SIZE_X);
      const workgroupsY = Math.ceil(blocksY / DETILE_WORKGROUP_SIZE_Y);
      const maxWg = this._getMaxWorkgroupsPerDimension();
      if (workgroupsX > maxWg || workgroupsY > maxWg) {
        out.reason = 'dispatch workgroup dimensions exceed device limit';
        return false;
      }

      const pitchInBlocks =
        desc.pitchInBlocks !== undefined && desc.pitchInBlocks !== 0
          ? desc.pitchInBlocks
          : blocksX;
      if (!Number.isInteger(pitchInBlocks) || pitchInBlocks < blocksX) {
        out.reason = 'pitchInBlocks must be an integer >= blocksX';
        return false;
      }

      const srcByteOffset = desc.srcByteOffset !== undefined ? desc.srcByteOffset : 0;
      const dstByteOffset = desc.dstByteOffset !== undefined ? desc.dstByteOffset : 0;
      if (
        !Number.isInteger(srcByteOffset) ||
        srcByteOffset < 0 ||
        !Number.isInteger(dstByteOffset) ||
        dstByteOffset < 0
      ) {
        out.reason = 'srcByteOffset and dstByteOffset must be non-negative integers';
        return false;
      }
      if ((dstByteOffset & 3) !== 0) {
        out.reason = 'dstByteOffset must be 4-byte aligned';
        return false;
      }

      const tightRowBytes = blocksX * bytesPerBlock;
      let dstRowPitchBytes;
      if (desc.dstRowPitchBytes !== undefined && desc.dstRowPitchBytes !== 0) {
        dstRowPitchBytes = desc.dstRowPitchBytes;
      } else if (force256RowAlign) {
        dstRowPitchBytes = alignBytesPerRow(tightRowBytes);
      } else {
        dstRowPitchBytes = tightRowBytes;
      }

      if (!Number.isInteger(dstRowPitchBytes) || dstRowPitchBytes < tightRowBytes) {
        out.reason = 'dstRowPitchBytes must be an integer >= blocksX * bytesPerBlock';
        return false;
      }
      if (force256RowAlign && (dstRowPitchBytes % WEBGPU_BYTES_PER_ROW_ALIGNMENT) !== 0) {
        out.reason = 'dstRowPitchBytes must be 256-byte aligned for texture copy';
        return false;
      }
      if (
        (requireBufferRowAlignment ||
          (desc.dstRowPitchBytes !== undefined && desc.dstRowPitchBytes !== 0)) &&
        (dstRowPitchBytes & 3) !== 0
      ) {
        out.reason = 'dstRowPitchBytes must be 4-byte aligned for race-free u32 writes';
        return false;
      }

      const tailX = desc.tailX !== undefined ? desc.tailX : 0;
      const tailY = desc.tailY !== undefined ? desc.tailY : 0;
      if (
        !Number.isInteger(tailX) ||
        tailX < 0 ||
        tailX > 0xffff ||
        !Number.isInteger(tailY) ||
        tailY < 0 ||
        tailY > 0xffff
      ) {
        out.reason = 'tailX and tailY must be integers in [0, 65535]';
        return false;
      }
      if ((tailX > 0 || tailY > 0) && (shape.isLinear || tailX + blocksX > shape.tileW || tailY + blocksY > shape.tileH)) {
        out.reason = 'mip tail coordinates exceed single tiled block';
        return false;
      }

      const pipeBankXor = shape.isXor ? (desc.pipeBankXor || 0) & 0xff : 0;
      const tilesPerRow = shape.isLinear
        ? 0
        : tailX > 0 || tailY > 0
          ? 1
          : Math.floor((pitchInBlocks + shape.tileW - 1) / shape.tileW);

      const srcFootprintBytes = shape.isLinear
        ? pitchInBlocks * bytesPerBlock * blocksY
        : tailX > 0 || tailY > 0
          ? shape.blockBytes
          : tilesPerRow * Math.floor((blocksY + shape.tileH - 1) / shape.tileH) * shape.blockBytes;
      const dstFootprintBytes = dstRowPitchBytes * blocksY;
      if (srcFootprintBytes <= 0 || dstFootprintBytes <= 0) {
        out.reason = 'invalid surface byte footprint';
        return false;
      }
      if (srcByteOffset + srcFootprintBytes > 0xffffffff || dstByteOffset + dstFootprintBytes > 0xffffffff) {
        out.reason = 'buffer offset exceeds 32-bit WGSL storage address space';
        return false;
      }

      const srcByteLimit = desc.srcByteLimit;
      if (srcByteLimit !== undefined) {
        if (!Number.isInteger(srcByteLimit) || srcByteLimit < 0 || srcByteLimit > 0xffffffff) {
          out.reason = 'srcByteLimit must be a valid uint32 byte count';
          return false;
        }
      }

      out.ok = true;
      out.reason = null;
      out.swizzleMode = swizzleMode;
      out.bytesPerBlock = bytesPerBlock;
      out.blocksX = blocksX;
      out.blocksY = blocksY;
      out.pitchInBlocks = pitchInBlocks;
      out.pipeBankXor = pipeBankXor;
      out.srcByteOffset = srcByteOffset;
      out.dstByteOffset = dstByteOffset;
      out.dstRowPitchBytes = dstRowPitchBytes;
      out.srcByteLimit = srcByteLimit;
      out.tilesPerRow = tilesPerRow;
      out.tailX = tailX;
      out.tailY = tailY;
      out.workgroupsX = workgroupsX;
      out.workgroupsY = workgroupsY;
      out.tightRowBytes = tightRowBytes;
      out.srcFootprintBytes = srcFootprintBytes;
      out.dstFootprintBytes = dstFootprintBytes;
      return true;
    }

    /**
     * Check whether `desc` can be detiled on the GPU compute path without falling back to CPU.
     *
     * @param {object} desc
     * @returns {boolean}
     */
    canDetile(desc) {
      return this._validateDescInto(this._checkedScratch, desc, false, false);
    }

    _ensurePipeline() {
      if (this._pipelineCompiled) {
        return true;
      }
      if (this._destroyed || !hasComputeDeviceCapabilities(this._device)) {
        return false;
      }

      const device = this._device;
      this._useDynamicUniformRing = this._resolveDynamicRingEnabled(device);
      this._uniformRingStride = resolveDetileUniformStride(device);
      const useDyn = this._useDynamicUniformRing;
      let uniformBuffer = null;
      try {
        const shaderModule = device.createShaderModule({ label: `${this._labelPrefix}-wgsl`, code: GFX10_DETILE_WGSL });
        const bindGroupLayout = device.createBindGroupLayout({
          label: `${this._labelPrefix}-bgl`,
          entries: [
            {
              binding: 0,
              visibility: SHADER_STAGE.COMPUTE,
              buffer: useDyn
                ? { type: 'uniform', hasDynamicOffset: true, minBindingSize: DETILE_UNIFORM_BYTE_SIZE }
                : { type: 'uniform' },
            },
            { binding: 1, visibility: SHADER_STAGE.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: SHADER_STAGE.COMPUTE, buffer: { type: 'storage' } },
          ],
        });
        const pipelineLayout = device.createPipelineLayout({
          label: `${this._labelPrefix}-layout`,
          bindGroupLayouts: [bindGroupLayout],
        });
        const pipeline = device.createComputePipeline({
          label: `${this._labelPrefix}-pipeline`,
          layout: pipelineLayout,
          compute: { module: shaderModule, entryPoint: 'main' },
        });
        uniformBuffer = device.createBuffer({
          label: useDyn ? `${this._labelPrefix}-uniform-ring` : `${this._labelPrefix}-uniform`,
          size: useDyn ? this._uniformRingStride * this._uniformRingSlots : DETILE_UNIFORM_BYTE_SIZE,
          usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
        });

        if (!shaderModule || !bindGroupLayout || !pipelineLayout || !pipeline || !uniformBuffer) {
          throw new Error('WebGPU compute pipeline initialization returned empty resource');
        }

        this._shaderModule = shaderModule;
        this._bindGroupLayout = bindGroupLayout;
        this._pipelineLayout = pipelineLayout;
        this._pipeline = pipeline;
        this._uniformBuffer = uniformBuffer;
        this._uniformRingSlot = 0;
        this._bgEntry0.resource = useDyn
          ? { buffer: uniformBuffer, offset: 0, size: DETILE_UNIFORM_BYTE_SIZE }
          : { buffer: uniformBuffer };
        this._bgDesc.layout = bindGroupLayout;
        this._pipelineCompiled = true;
        return true;
      } catch (_) {
        if (uniformBuffer && typeof uniformBuffer.destroy === 'function') {
          try { uniformBuffer.destroy(); } catch (__) { /* ignore cleanup error */ }
        }
        return false;
      }
    }

    _destroyRetiredUniformBuffers() {
      const retired = this._retiredUniformBuffers;
      for (let i = 0; i < retired.length; i += 1) {
        const b = retired[i];
        if (b && typeof b.destroy === 'function') {
          try { b.destroy(); } catch (_) { /* ignore */ }
        }
      }
      retired.length = 0;
    }

    _allocateUniformSlot() {
      if (!this._useDynamicUniformRing) return 0;
      if (this._uniformRingSlot < this._uniformRingSlots) {
        const offset = this._uniformRingSlot * this._uniformRingStride;
        this._uniformRingSlot += 1;
        return offset;
      }
      this._uniformRingOverflows += 1;
      let nextBuf = null;
      try {
        nextBuf = this._device.createBuffer({
          label: `${this._labelPrefix}-uniform-ring`,
          size: this._uniformRingStride * this._uniformRingSlots,
          usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
        });
      } catch (_) {
        return -1;
      }
      if (!nextBuf) return -1;
      if (this._uniformBuffer) {
        if (this._retiredUniformBuffers.length >= MAX_RETIRED_UNIFORM_BUFFERS) {
          const oldest = this._retiredUniformBuffers.shift();
          if (oldest && typeof oldest.destroy === 'function') {
            try { oldest.destroy(); } catch (_) { /* ignore */ }
          }
        }
        this._retiredUniformBuffers.push(this._uniformBuffer);
      }
      this._uniformBuffer = nextBuf;
      this._bgEntry0.resource.buffer = nextBuf;
      this._clearBindGroupCache();
      this._uniformRingSlot = 1;
      return 0;
    }

    flushUniformRing() {
      this._uniformRingSlot = 0;
      this._destroyRetiredUniformBuffers();
    }

    _bgCachePromoteToHead(idx) {
      if (this._bgCacheHead === idx) {
        return;
      }
      const prev = this._bgCachePrev[idx];
      const next = this._bgCacheNext[idx];
      if (prev !== -1) this._bgCacheNext[prev] = next;
      if (next !== -1) this._bgCachePrev[next] = prev;
      if (this._bgCacheTail === idx) this._bgCacheTail = prev;
      this._bgCachePrev[idx] = -1;
      this._bgCacheNext[idx] = this._bgCacheHead;
      if (this._bgCacheHead !== -1) {
        this._bgCachePrev[this._bgCacheHead] = idx;
      } else {
        this._bgCacheTail = idx;
      }
      this._bgCacheHead = idx;
    }

    _bgCacheUnlinkSlot(idx) {
      const prev = this._bgCachePrev[idx];
      const next = this._bgCacheNext[idx];
      if (prev !== -1) this._bgCacheNext[prev] = next;
      else if (this._bgCacheHead === idx) this._bgCacheHead = next;
      if (next !== -1) this._bgCachePrev[next] = prev;
      else if (this._bgCacheTail === idx) this._bgCacheTail = prev;
      this._bgCachePrev[idx] = -1;
      this._bgCacheNext[idx] = -1;
      this._bgCacheSrc[idx] = null;
      this._bgCacheSrcSize[idx] = -1;
      this._bgCacheDst[idx] = null;
      this._bgCacheDstSize[idx] = -1;
      this._bgCacheGroup[idx] = null;
      this._bgCacheCount -= 1;
    }

    _clearBindGroupCache() {
      this._bgCacheSrc.fill(null);
      this._bgCacheSrcSize.fill(-1);
      this._bgCacheDst.fill(null);
      this._bgCacheDstSize.fill(-1);
      this._bgCacheGroup.fill(null);
      this._bgCachePrev.fill(-1);
      this._bgCacheNext.fill(-1);
      this._bgCacheHead = -1;
      this._bgCacheTail = -1;
      this._bgCacheCount = 0;
    }

    /**
     * Evict any cached bind group referencing `buffer` (call when a caller-owned or internal
     * staging buffer is destroyed or reallocated).
     *
     * @param {object | null | undefined} buffer
     * @returns {number} Number of evicted bind group cache entries.
     */
    invalidateBuffer(buffer) {
      if (!buffer || this._bgCacheCount === 0) {
        return 0;
      }
      let evicted = 0;
      let idx = this._bgCacheHead;
      while (idx !== -1) {
        const next = this._bgCacheNext[idx];
        if (this._bgCacheSrc[idx] === buffer || this._bgCacheDst[idx] === buffer) {
          this._bgCacheUnlinkSlot(idx);
          evicted += 1;
        }
        idx = next;
      }
      return evicted;
    }

    _getOrCreateBindGroup(srcBuffer, dstBuffer) {
      const srcArr = this._bgCacheSrc;
      const dstArr = this._bgCacheDst;
      const srcSizeArr = this._bgCacheSrcSize;
      const dstSizeArr = this._bgCacheDstSize;
      const grpArr = this._bgCacheGroup;
      const nextArr = this._bgCacheNext;
      const srcSize = typeof srcBuffer.size === 'number' ? srcBuffer.size : -1;
      const dstSize = typeof dstBuffer.size === 'number' ? dstBuffer.size : -1;

      let idx = this._bgCacheHead;
      while (idx !== -1) {
        const next = nextArr[idx];
        const slotSrc = srcArr[idx];
        const slotDst = dstArr[idx];
        const cached = grpArr[idx];
        if (
          cached === null ||
          cached.destroyed === true ||
          (slotSrc && slotSrc.destroyed === true) ||
          (slotDst && slotDst.destroyed === true)
        ) {
          this._bgCacheUnlinkSlot(idx);
          idx = next;
          continue;
        }
        if (slotSrc === srcBuffer && slotDst === dstBuffer && srcSizeArr[idx] === srcSize && dstSizeArr[idx] === dstSize) {
          this._bgCachePromoteToHead(idx);
          this._bgCacheHits += 1;
          return cached;
        }
        idx = next;
      }

      this._bgCacheMisses += 1;
      this._bgEntry1.resource.buffer = srcBuffer;
      this._bgEntry2.resource.buffer = dstBuffer;
      let bindGroup = null;
      try {
        bindGroup = this._device.createBindGroup(this._bgDesc);
      } catch (_) {
        bindGroup = null;
      } finally {
        this._bgEntry1.resource.buffer = null;
        this._bgEntry2.resource.buffer = null;
      }
      if (!bindGroup) return null;

      const cap = this._maxBindGroupCacheEntries;
      let slot = -1;
      if (this._bgCacheCount < cap) {
        for (let i = 0; i < cap; i += 1) {
          if (grpArr[i] === null) { slot = i; break; }
        }
      } else {
        slot = this._bgCacheTail;
        if (slot !== -1) {
          this._bgCacheUnlinkSlot(slot);
          this._bgCacheEvictions += 1;
        }
      }

      if (slot !== -1 && bindGroup) {
        srcArr[slot] = srcBuffer;
        srcSizeArr[slot] = srcSize;
        dstArr[slot] = dstBuffer;
        dstSizeArr[slot] = dstSize;
        grpArr[slot] = bindGroup;
        this._bgCachePrev[slot] = -1;
        this._bgCacheNext[slot] = this._bgCacheHead;
        if (this._bgCacheHead !== -1) this._bgCachePrev[this._bgCacheHead] = slot;
        else this._bgCacheTail = slot;
        this._bgCacheHead = slot;
        this._bgCacheCount += 1;
      }
      return bindGroup;
    }

    _ensureStagingBuffer(requiredBytes, onRetireBuffer = null) {
      const maxStorageSize =
        this._device &&
        this._device.limits &&
        typeof this._device.limits.maxStorageBufferBindingSize === 'number' &&
        this._device.limits.maxStorageBufferBindingSize > 0
          ? this._device.limits.maxStorageBufferBindingSize
          : 0;
      const rawMaxStaging =
        maxStorageSize > 0
          ? Math.min(this._maxStagingBytes, maxStorageSize)
          : this._maxStagingBytes;
      const effectiveMaxStaging = Math.floor(rawMaxStaging / 4) * 4;
      if (requiredBytes > effectiveMaxStaging || effectiveMaxStaging < 4) {
        return null;
      }
      if (
        this._stagingBuffer !== null &&
        this._stagingBuffer.destroyed !== true &&
        this._stagingBufferSize >= requiredBytes &&
        (maxStorageSize === 0 || this._stagingBufferSize <= maxStorageSize)
      ) {
        return this._stagingBuffer;
      }
      const nextSize = Math.min(
        effectiveMaxStaging,
        Math.max(
          alignUp(requiredBytes, DEFAULT_STAGING_GRANULARITY),
          this._stagingBufferSize * 2
        )
      );
      let nextBuffer = null;
      try {
        nextBuffer = this._device.createBuffer({
          label: `${this._labelPrefix}-staging`,
          size: nextSize,
          usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC,
        });
      } catch (_) {
        return null;
      }
      if (!nextBuffer) {
        return null;
      }
      const prevStaging = this._stagingBuffer;
      const prevStagingSize = this._stagingBufferSize;
      if (prevStaging) {
        this.invalidateBuffer(prevStaging);
        const retireHook = typeof onRetireBuffer === 'function' ? onRetireBuffer : this._onRetireBuffer;
        if (retireHook) {
          retireHook(prevStaging, prevStagingSize);
        } else if (typeof prevStaging.destroy === 'function') {
          try {
            prevStaging.destroy();
          } catch (_) {
            // ignore cleanup error
          }
        }
      }
      this._stagingBuffer = nextBuffer;
      this._stagingBufferSize = nextSize;
      return nextBuffer;
    }

    /**
     * Release the internal staging buffer if its byte size exceeds `maxRetainedBytes` (default 0),
     * pruning bind-group cache entries referencing it while keeping the compiled compute pipeline.
     *
     * @param {number} [maxRetainedBytes=0]
     * @param {((buffer: object, size: number) => void) | null} [onRetireBuffer=null]
     * @returns {number} Bytes reclaimed.
     */
    trimStaging(maxRetainedBytes = 0, onRetireBuffer = null) {
      const cap =
        Number.isInteger(maxRetainedBytes) && maxRetainedBytes >= 0 ? maxRetainedBytes : 0;
      const prevStaging = this._stagingBuffer;
      const prevSize = this._stagingBufferSize;
      if (!prevStaging || prevSize <= cap) {
        return 0;
      }
      this.invalidateBuffer(prevStaging);
      this._stagingBuffer = null;
      this._stagingBufferSize = 0;
      const retireHook = typeof onRetireBuffer === 'function' ? onRetireBuffer : this._onRetireBuffer;
      if (retireHook) {
        retireHook(prevStaging, prevSize);
      } else if (typeof prevStaging.destroy === 'function') {
        try {
          prevStaging.destroy();
        } catch (_) {
          // ignore cleanup error
        }
      }
      return prevSize;
    }

    _recordFallbackInto(out, reason) {
      this._gpuDetileFallbackCount += 1;
      if (out) {
        out.ok = false;
        out.fallback = true;
        out.reason = reason;
        return out;
      }
      return {
        ok: false,
        fallback: true,
        reason,
      };
    }

    _recordFallback(reason) {
      return this._recordFallbackInto(null, reason);
    }

    _detileBufferToBufferCheckedInto(out, encoder, srcBuffer, dstBuffer, checked) {
      if (!srcBuffer || !dstBuffer) {
        return this._recordFallbackInto(out, 'missing srcBuffer or dstBuffer');
      }
      if (srcBuffer.destroyed === true || dstBuffer.destroyed === true) {
        this.invalidateBuffer(srcBuffer);
        this.invalidateBuffer(dstBuffer);
        return this._recordFallbackInto(out, 'srcBuffer or dstBuffer is destroyed');
      }

      const dstRequiredSize = checked.dstByteOffset + checked.dstFootprintBytes;
      if (typeof srcBuffer.size === 'number' && srcBuffer.size < 4) {
        return this._recordFallbackInto(out, 'srcBuffer smaller than 4-byte WGSL storage minimum');
      }
      if (typeof dstBuffer.size === 'number' && (dstBuffer.size < 4 || dstBuffer.size < dstRequiredSize)) {
        return this._recordFallbackInto(out, 'dstBuffer smaller than required linear output footprint');
      }
      if (
        typeof srcBuffer.usage === 'number' &&
        srcBuffer.usage !== 0 &&
        (srcBuffer.usage & BUFFER_USAGE.STORAGE) === 0
      ) {
        return this._recordFallbackInto(out, 'srcBuffer lacks STORAGE usage');
      }
      if (
        typeof dstBuffer.usage === 'number' &&
        dstBuffer.usage !== 0 &&
        (dstBuffer.usage & BUFFER_USAGE.STORAGE) === 0
      ) {
        return this._recordFallbackInto(out, 'dstBuffer lacks STORAGE usage');
      }

      const maxStorageSize =
        this._device &&
        this._device.limits &&
        typeof this._device.limits.maxStorageBufferBindingSize === 'number'
          ? this._device.limits.maxStorageBufferBindingSize
          : 0;
      if (maxStorageSize > 0) {
        if (
          (typeof srcBuffer.size === 'number' && srcBuffer.size > maxStorageSize) ||
          (typeof dstBuffer.size === 'number' && dstBuffer.size > maxStorageSize)
        ) {
          return this._recordFallbackInto(out, 'buffer size exceeds maxStorageBufferBindingSize');
        }
      }

      const srcBufferSize =
        typeof srcBuffer.size === 'number' && Number.isInteger(srcBuffer.size) && srcBuffer.size >= 0
          ? srcBuffer.size
          : checked.srcByteOffset + checked.srcFootprintBytes;
      const srcByteLimit =
        checked.srcByteLimit !== undefined
          ? Math.min(checked.srcByteLimit, srcBufferSize)
          : srcBufferSize;

      if (!this._ensurePipeline()) {
        return this._recordFallbackInto(out, 'failed to compile WebGPU detile compute pipeline');
      }

      const dynamicOffset = this._allocateUniformSlot();
      if (dynamicOffset < 0) {
        return this._recordFallbackInto(out, 'failed to allocate detile uniform ring slot');
      }
      const bindGroup = this._getOrCreateBindGroup(srcBuffer, dstBuffer);
      if (!bindGroup) {
        return this._recordFallbackInto(out, 'failed to create detile bind group');
      }

      this._writeDetileUniforms(checked, srcByteLimit, dynamicOffset);

      const pass = encoder.beginComputePass(this._computePassDesc);
      pass.setPipeline(this._pipeline);
      if (this._useDynamicUniformRing) {
        this._dynamicOffsetScratch[0] = dynamicOffset;
        pass.setBindGroup(0, bindGroup, this._dynamicOffsetScratch);
      } else {
        pass.setBindGroup(0, bindGroup);
      }
      pass.dispatchWorkgroups(checked.workgroupsX, checked.workgroupsY, 1);
      pass.end();

      const bytesDetiled = checked.tightRowBytes * checked.blocksY;
      this._gpuDetileDispatches += 1;
      this._gpuDetileBytes += bytesDetiled;

      if (out) {
        out.ok = true;
        out.fallback = false;
        out.reason = null;
        out.workgroupsX = checked.workgroupsX;
        out.workgroupsY = checked.workgroupsY;
        out.dstRowPitchBytes = checked.dstRowPitchBytes;
        out.srcByteLimit = srcByteLimit;
        out.bytesDetiled = bytesDetiled;
        out.dynamicOffset = dynamicOffset;
        return out;
      }

      return {
        ok: true, fallback: false, workgroupsX: checked.workgroupsX, workgroupsY: checked.workgroupsY,
        dstRowPitchBytes: checked.dstRowPitchBytes, srcByteLimit, bytesDetiled, dynamicOffset,
      };
    }

    _writeDetileUniforms(checked, srcByteLimit, dynamicOffset) {
      const shape = getTileShapeFast(checked.swizzleMode, checked.bytesPerBlock);
      const bppLog2 = bppToLog2(checked.bytesPerBlock);
      const u = this._uniformScratch;
      u[0] = checked.blocksX >>> 0;
      u[1] = checked.blocksY >>> 0;
      u[2] = checked.bytesPerBlock >>> 0;
      u[3] = checked.pitchInBlocks >>> 0;
      u[4] = checked.swizzleMode >>> 0;
      u[5] = shape.isLinear
        ? checked.pipeBankXor >>> 0
        : packDetileModeInfo(shape, bppLog2, checked.pipeBankXor);
      u[6] = checked.srcByteOffset >>> 0;
      u[7] = checked.dstByteOffset >>> 0;
      u[8] = checked.dstRowPitchBytes >>> 0;
      u[9] = srcByteLimit >>> 0;
      u[10] = checked.tilesPerRow >>> 0;
      u[11] = ((checked.tailX & 0xffff) | ((checked.tailY & 0xffff) << 16)) >>> 0;
      this._device.queue.writeBuffer(this._uniformBuffer, dynamicOffset, u);
    }

    _detileBufferToBufferChecked(encoder, srcBuffer, dstBuffer, checked) {
      return this._detileBufferToBufferCheckedInto(null, encoder, srcBuffer, dstBuffer, checked);
    }

    /**
     * Encode a GPU compute pass that detiles a 2D GFX10 tiled source buffer into a linear
     * destination buffer. Zero steady-state allocations (pass optional `out` to avoid return-object
     * allocation).
     *
     * @param {GPUCommandEncoder} encoder
     * @param {object} params
     * @param {object | null} [out=null]
     */
    detileBufferToBuffer(encoder, params, out = null) {
      const targetOut = out && typeof out === 'object' ? out : null;
      if (!encoder || typeof encoder.beginComputePass !== 'function') {
        return this._recordFallbackInto(targetOut, 'invalid GPUCommandEncoder');
      }
      const checked = this._checkedScratch;
      if (!this._validateDescInto(checked, params, true, false)) {
        return this._recordFallbackInto(targetOut, checked.reason);
      }
      return this._detileBufferToBufferCheckedInto(
        targetOut,
        encoder,
        params.srcBuffer,
        params.dstBuffer,
        checked
      );
    }

    /**
     * Dispatch compute detiling into a 256-byte-row-aligned linear staging buffer, and optionally
     * encode `copyBufferToTexture` into `params.dstTexture`. Pass optional `out` for zero-alloc
     * return writes.
     *
     * @param {GPUCommandEncoder} encoder
     * @param {object} params
     * @param {object | null} [out=null]
     */
    detileToTexture(encoder, params, out = null) {
      const targetOut = out && typeof out === 'object' ? out : null;
      if (!encoder || typeof encoder.beginComputePass !== 'function') {
        return this._recordFallbackInto(targetOut, 'invalid GPUCommandEncoder');
      }
      const checked = this._checkedScratch;
      if (!this._validateDescInto(checked, params, true, true)) {
        return this._recordFallbackInto(targetOut, checked.reason);
      }
      if (!params.srcBuffer) {
        return this._recordFallbackInto(targetOut, 'missing srcBuffer');
      }

      const dstTexture = params.dstTexture || null;
      if (dstTexture && typeof encoder.copyBufferToTexture !== 'function') {
        return this._recordFallbackInto(targetOut, 'encoder lacks copyBufferToTexture');
      }

      let copyWidth = 0;
      let copyHeight = 0;
      let copyOriginX = 0;
      let copyOriginY = 0;
      let copyOriginZ = 0;
      let copyMipLevel = 0;
      let copyAspect = 'all';
      if (dstTexture) {
        const blockWidth =
          Number.isInteger(params.blockWidth) && params.blockWidth > 0 ? params.blockWidth : 1;
        const blockHeight =
          Number.isInteger(params.blockHeight) && params.blockHeight > 0 ? params.blockHeight : 1;
        const maxCopyWidth = checked.blocksX * blockWidth;
        const maxCopyHeight = checked.blocksY * blockHeight;
        const rawCopyWidth =
          Number.isInteger(params.copyWidth) && params.copyWidth > 0
            ? params.copyWidth
            : maxCopyWidth;
        const rawCopyHeight =
          Number.isInteger(params.copyHeight) && params.copyHeight > 0
            ? params.copyHeight
            : maxCopyHeight;
        // Align BCn copy extents up to block multiples (e.g. 1x1/2x2/3x3 tail mip -> 4x4)
        // and verify they never exceed the detiled staging footprint.
        copyWidth =
          blockWidth > 1 ? Math.ceil(rawCopyWidth / blockWidth) * blockWidth : rawCopyWidth;
        copyHeight =
          blockHeight > 1 ? Math.ceil(rawCopyHeight / blockHeight) * blockHeight : rawCopyHeight;
        if (copyWidth > maxCopyWidth || copyHeight > maxCopyHeight) {
          return this._recordFallbackInto(targetOut, 'copy extent exceeds detiled block dimensions');
        }
        const origin = params.origin;
        copyOriginX = origin && Number.isInteger(origin.x) ? origin.x : 0;
        copyOriginY = origin && Number.isInteger(origin.y) ? origin.y : 0;
        copyOriginZ =
          origin && Number.isInteger(origin.z)
            ? origin.z
            : Number.isInteger(params.arrayLayer) && params.arrayLayer >= 0
              ? params.arrayLayer
              : 0;
        if (copyOriginX < 0 || copyOriginY < 0 || copyOriginZ < 0) {
          return this._recordFallbackInto(targetOut, 'negative texture copy origin');
        }
        if (
          (blockWidth > 1 && copyOriginX % blockWidth !== 0) ||
          (blockHeight > 1 && copyOriginY % blockHeight !== 0)
        ) {
          return this._recordFallbackInto(
            targetOut,
            'compressed texture copy origin is not block aligned'
          );
        }
        copyMipLevel =
          Number.isInteger(params.mipLevel) && params.mipLevel >= 0 ? params.mipLevel : 0;
        copyAspect = typeof params.aspect === 'string' ? params.aspect : 'all';
      }

      const requiredStagingBytes = checked.dstByteOffset + checked.dstFootprintBytes;
      let stagingBuffer = params.stagingBuffer || null;
      if (stagingBuffer) {
        if (stagingBuffer.destroyed === true) {
          this.invalidateBuffer(stagingBuffer);
          return this._recordFallbackInto(targetOut, 'provided stagingBuffer is destroyed');
        }
        if (typeof stagingBuffer.size === 'number' && stagingBuffer.size < requiredStagingBytes) {
          return this._recordFallbackInto(targetOut, 'provided stagingBuffer is too small');
        }
      } else {
        stagingBuffer = this._ensureStagingBuffer(requiredStagingBytes, params.onRetireBuffer);
        if (!stagingBuffer) {
          return this._recordFallbackInto(targetOut, 'failed to allocate internal staging buffer');
        }
      }

      const dispatchRes = this._detileBufferToBufferCheckedInto(
        this._dispatchScratch,
        encoder,
        params.srcBuffer,
        stagingBuffer,
        checked
      );
      if (!dispatchRes.ok) {
        if (targetOut) {
          targetOut.ok = false;
          targetOut.fallback = true;
          targetOut.reason = dispatchRes.reason;
          return targetOut;
        }
        return {
          ok: false,
          fallback: true,
          reason: dispatchRes.reason,
        };
      }

      let copiedToTexture = false;
      if (dstTexture) {
        this._copySrcDesc.buffer = stagingBuffer;
        this._copySrcDesc.offset = checked.dstByteOffset;
        this._copySrcDesc.bytesPerRow = checked.dstRowPitchBytes;
        this._copySrcDesc.rowsPerImage = checked.blocksY;

        this._copyOrigin.x = copyOriginX;
        this._copyOrigin.y = copyOriginY;
        this._copyOrigin.z = copyOriginZ;

        this._copyDstDesc.texture = dstTexture;
        this._copyDstDesc.mipLevel = copyMipLevel;
        this._copyDstDesc.aspect = copyAspect;

        this._copyExtent.width = copyWidth;
        this._copyExtent.height = copyHeight;
        this._copyExtent.depthOrArrayLayers = 1;

        try {
          encoder.copyBufferToTexture(this._copySrcDesc, this._copyDstDesc, this._copyExtent);
        } finally {
          this._copySrcDesc.buffer = null;
          this._copyDstDesc.texture = null;
        }
        copiedToTexture = true;
      }

      if (targetOut) {
        targetOut.ok = true;
        targetOut.fallback = false;
        targetOut.reason = null;
        targetOut.stagingBuffer = stagingBuffer;
        targetOut.bytesPerRow = checked.dstRowPitchBytes;
        targetOut.rowsPerImage = checked.blocksY;
        targetOut.copiedToTexture = copiedToTexture;
        targetOut.workgroupsX = dispatchRes.workgroupsX;
        targetOut.workgroupsY = dispatchRes.workgroupsY;
        targetOut.bytesDetiled = dispatchRes.bytesDetiled;
        return targetOut;
      }

      return {
        ok: true,
        fallback: false,
        stagingBuffer,
        bytesPerRow: checked.dstRowPitchBytes,
        rowsPerImage: checked.blocksY,
        copiedToTexture,
        workgroupsX: dispatchRes.workgroupsX,
        workgroupsY: dispatchRes.workgroupsY,
        bytesDetiled: dispatchRes.bytesDetiled,
      };
    }

    detileBatchToTexture(encoder, items, outResults = null) {
      const results = Array.isArray(outResults) ? outResults : [];
      results.length = 0;
      if (!Array.isArray(items) || items.length === 0) {
        return { ok: true, count: 0, dispatches: 0, computePasses: 0, results };
      }
      if (
        !this._useDynamicUniformRing ||
        items.length === 1 ||
        !encoder ||
        typeof encoder.beginComputePass !== 'function' ||
        !this._ensurePipeline()
      ) {
        let dispatches = 0;
        for (let i = 0; i < items.length; i += 1) {
          const r = this.detileToTexture(encoder, items[i]);
          results.push(r);
          if (r.ok) dispatches += 1;
        }
        return { ok: dispatches === items.length, count: items.length, dispatches, computePasses: dispatches, results };
      }

      // Pack all batch items into non-overlapping 256B-aligned staging regions for 1 compute pass.
      const plan = [];
      let totalInternalBytes = 0;
      for (let i = 0; i < items.length; i += 1) {
        const params = items[i];
        const c = { ...this._checkedScratch };
        if (!this._validateDescInto(c, params, true, true) || !params.srcBuffer) {
          plan.push({ ok: false, reason: !params || !params.srcBuffer ? 'missing srcBuffer' : c.reason });
          continue;
        }
        const dstTexture = params.dstTexture || null;
        if (dstTexture && typeof encoder.copyBufferToTexture !== 'function') {
          plan.push({ ok: false, reason: 'encoder lacks copyBufferToTexture' });
          continue;
        }
        let copyW = 0, copyH = 0, ox = 0, oy = 0, oz = 0, mip = 0, aspect = 'all';
        if (dstTexture) {
          const bw = Number.isInteger(params.blockWidth) && params.blockWidth > 0 ? params.blockWidth : 1;
          const bh = Number.isInteger(params.blockHeight) && params.blockHeight > 0 ? params.blockHeight : 1;
          const maxW = c.blocksX * bw, maxH = c.blocksY * bh;
          const rw = Number.isInteger(params.copyWidth) && params.copyWidth > 0 ? params.copyWidth : maxW;
          const rh = Number.isInteger(params.copyHeight) && params.copyHeight > 0 ? params.copyHeight : maxH;
          copyW = bw > 1 ? Math.ceil(rw / bw) * bw : rw;
          copyH = bh > 1 ? Math.ceil(rh / bh) * bh : rh;
          const o = params.origin;
          ox = o && Number.isInteger(o.x) ? o.x : 0;
          oy = o && Number.isInteger(o.y) ? o.y : 0;
          oz = o && Number.isInteger(o.z) ? o.z : Number.isInteger(params.arrayLayer) && params.arrayLayer >= 0 ? params.arrayLayer : 0;
          if (copyW > maxW || copyH > maxH || ox < 0 || oy < 0 || oz < 0 || (bw > 1 && ox % bw !== 0) || (bh > 1 && oy % bh !== 0)) {
            plan.push({ ok: false, reason: 'invalid batch texture copy geometry' });
            continue;
          }
          mip = Number.isInteger(params.mipLevel) && params.mipLevel >= 0 ? params.mipLevel : 0;
          aspect = typeof params.aspect === 'string' ? params.aspect : 'all';
        }
        const customStaging = params.stagingBuffer || null;
        if (!customStaging) {
          c.dstByteOffset = totalInternalBytes;
          totalInternalBytes += alignUp(c.dstFootprintBytes, WEBGPU_BYTES_PER_ROW_ALIGNMENT);
        }
        plan.push({ ok: true, params, checked: c, customStaging, dstTexture, copyW, copyH, ox, oy, oz, mip, aspect });
      }

      const internalStaging = totalInternalBytes > 0 ? this._ensureStagingBuffer(totalInternalBytes) : null;
      if (totalInternalBytes > 0 && !internalStaging) {
        let dispatches = 0;
        for (let i = 0; i < items.length; i += 1) {
          const r = this.detileToTexture(encoder, items[i]);
          results.push(r);
          if (r.ok) dispatches += 1;
        }
        return { ok: dispatches === items.length, count: items.length, dispatches, computePasses: dispatches, results };
      }

      let pass = null;
      let dispatches = 0;
      const copies = [];
      for (let i = 0; i < plan.length; i += 1) {
        const entry = plan[i];
        if (!entry.ok) {
          results.push(this._recordFallback(entry.reason));
          continue;
        }
        const srcBuf = entry.params.srcBuffer;
        const dstBuf = entry.customStaging || internalStaging;
        const c = entry.checked;
        const srcBufSize = typeof srcBuf.size === 'number' && Number.isInteger(srcBuf.size) && srcBuf.size >= 0
          ? srcBuf.size : c.srcByteOffset + c.srcFootprintBytes;
        const srcLimit = c.srcByteLimit !== undefined ? Math.min(c.srcByteLimit, srcBufSize) : srcBufSize;
        const dynOff = this._allocateUniformSlot();
        const bg = dynOff >= 0 ? this._getOrCreateBindGroup(srcBuf, dstBuf) : null;
        if (dynOff < 0 || !bg) {
          results.push(this._recordFallback('failed to prepare batch detile dispatch'));
          continue;
        }
        this._writeDetileUniforms(c, srcLimit, dynOff);
        if (!pass) {
          pass = encoder.beginComputePass(this._computePassDesc);
          pass.setPipeline(this._pipeline);
        }
        this._dynamicOffsetScratch[0] = dynOff;
        pass.setBindGroup(0, bg, this._dynamicOffsetScratch);
        pass.dispatchWorkgroups(c.workgroupsX, c.workgroupsY, 1);
        const bytesDetiled = c.tightRowBytes * c.blocksY;
        this._gpuDetileDispatches += 1;
        this._gpuDetileBytes += bytesDetiled;
        dispatches += 1;
        if (entry.dstTexture) copies.push({ entry, dstBuf });
        results.push({
          ok: true, fallback: false, stagingBuffer: dstBuf, bytesPerRow: c.dstRowPitchBytes,
          rowsPerImage: c.blocksY, copiedToTexture: Boolean(entry.dstTexture),
          workgroupsX: c.workgroupsX, workgroupsY: c.workgroupsY, bytesDetiled, dynamicOffset: dynOff,
        });
      }
      if (pass) pass.end();
      for (let i = 0; i < copies.length; i += 1) {
        const { entry, dstBuf } = copies[i];
        this._copySrcDesc.buffer = dstBuf;
        this._copySrcDesc.offset = entry.checked.dstByteOffset;
        this._copySrcDesc.bytesPerRow = entry.checked.dstRowPitchBytes;
        this._copySrcDesc.rowsPerImage = entry.checked.blocksY;
        this._copyOrigin.x = entry.ox;
        this._copyOrigin.y = entry.oy;
        this._copyOrigin.z = entry.oz;
        this._copyDstDesc.texture = entry.dstTexture;
        this._copyDstDesc.mipLevel = entry.mip;
        this._copyDstDesc.aspect = entry.aspect;
        this._copyExtent.width = entry.copyW;
        this._copyExtent.height = entry.copyH;
        this._copyExtent.depthOrArrayLayers = 1;
        try {
          encoder.copyBufferToTexture(this._copySrcDesc, this._copyDstDesc, this._copyExtent);
        } finally {
          this._copySrcDesc.buffer = null;
          this._copyDstDesc.texture = null;
        }
      }
      return { ok: dispatches === items.length, count: items.length, dispatches, computePasses: pass ? 1 : 0, results };
    }

    getStats() {
      return {
        gpuDetileDispatches: this._gpuDetileDispatches,
        gpuDetileBytes: this._gpuDetileBytes,
        gpuDetileFallbackCount: this._gpuDetileFallbackCount,
        pipelineCompiled: this._pipelineCompiled,
        useDynamicUniformRing: this._useDynamicUniformRing,
        uniformRingSlot: this._uniformRingSlot,
        uniformRingSlots: this._uniformRingSlots,
        uniformRingOverflows: this._uniformRingOverflows,
        stagingBufferBytes: this._stagingBufferSize,
        maxStagingBytes: this._maxStagingBytes,
        bindGroupCacheSize: this._bgCacheCount,
        maxBindGroupCacheEntries: this._maxBindGroupCacheEntries,
        bindGroupCacheHits: this._bgCacheHits,
        bindGroupCacheMisses: this._bgCacheMisses,
        bindGroupCacheEvictions: this._bgCacheEvictions,
        deviceLostResets: this._deviceLostResets,
        destroyed: this._destroyed,
      };
    }

    resetStats() {
      this._gpuDetileDispatches = 0;
      this._gpuDetileBytes = 0;
      this._gpuDetileFallbackCount = 0;
      this._uniformRingOverflows = 0;
      this._bgCacheHits = 0;
      this._bgCacheMisses = 0;
      this._bgCacheEvictions = 0;
    }

    _releaseGpuResources() {
      if (this._uniformBuffer && typeof this._uniformBuffer.destroy === 'function') {
        try { this._uniformBuffer.destroy(); } catch (_) { /* ignore */ }
      }
      this._destroyRetiredUniformBuffers();
      if (this._stagingBuffer && typeof this._stagingBuffer.destroy === 'function') {
        try { this._stagingBuffer.destroy(); } catch (_) { /* ignore */ }
      }
      this._shaderModule = null;
      this._bindGroupLayout = null;
      this._pipelineLayout = null;
      this._pipeline = null;
      this._uniformBuffer = null;
      this._uniformRingSlot = 0;
      this._stagingBuffer = null;
      this._stagingBufferSize = 0;
      this._pipelineCompiled = false;
      this._clearBindGroupCache();
      this._bgEntry0.resource = { buffer: null };
      this._bgEntry1.resource.buffer = null;
      this._bgEntry2.resource.buffer = null;
      this._bgDesc.layout = null;
      this._copySrcDesc.buffer = null;
      this._copyDstDesc.texture = null;
    }

    onDeviceLost(newDevice) {
      this._releaseGpuResources();
      this._deviceLostResets += 1;
      this._device = arguments.length > 0 ? newDevice || null : null;
      this._useDynamicUniformRing = this._resolveDynamicRingEnabled(this._device);
      this._uniformRingStride = resolveDetileUniformStride(this._device);
      this._destroyed = false;
    }

    reset(newDevice) {
      this._releaseGpuResources();
      this.resetStats();
      if (arguments.length > 0) {
        this._device = newDevice || null;
        this._useDynamicUniformRing = this._resolveDynamicRingEnabled(this._device);
        this._uniformRingStride = resolveDetileUniformStride(this._device);
        this._destroyed = false;
      }
    }

    destroy() {
      if (this._destroyed) return;
      this._destroyed = true;
      this._releaseGpuResources();
      this._device = null;
    }
  }

  const exportedApi = {
    WEBGPU_BYTES_PER_ROW_ALIGNMENT,
    DETILE_WORKGROUP_SIZE_X,
    DETILE_WORKGROUP_SIZE_Y,
    DETILE_UNIFORM_U32_COUNT,
    DETILE_UNIFORM_BYTE_SIZE,
    DETILE_UNIFORM_RING_STRIDE,
    DETILE_UNIFORM_RING_SLOTS,
    DETILE_UNIFORM_RING_BYTES,
    DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES,
    GFX10_SWIZZLE_MODE,
    BUFFER_USAGE,
    SHADER_STAGE,
    bppToLog2,
    alignUp,
    alignBytesPerRow,
    decodeD3d12Layout,
    isGfx10SwizzleSupported,
    getGfx10TileShape2D,
    getGfx10TileShape3D,
    applyGfx10Xor64k,
    computeGfx10TiledByteOffset2D,
    computeGfx10TiledByteOffset3D,
    computeGfx10TiledFootprint2D,
    computeGfx10TiledFootprint3D,
    computeDetileDispatchGrid,
    detile2DReference,
    tile2DReference,
    detile3DReference,
    tile3DReference,
    buildGfx10DetileWgsl,
    GpuTextureDetiler,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6GpuDetiler = exportedApi;
  } else if (root) {
    root.PlayGta6GpuDetiler = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
