import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);

const mod = require('../web/workers/wgpu_pass_alias_resolver.js');
const {
  PassAliasResolver,
  AliasBufferScratchPool,
  AliasTextureScratchPool,
  classifyScratchSize,
  computeMergeDispatchDims,
  rangesOverlap,
  texRangesOverlap,
  estimateTextureBytes,
  isDepthOrStencilFormat,
  isCompressedFormat,
  MERGE_KERNEL_WGSL,
  SCRATCH_BUFFER_USAGE,
  SCRATCH_TEXTURE_USAGE,
  DEFAULT_BUFFER_SOFT_BUDGET_BYTES,
  DEFAULT_TEXTURE_SOFT_BUDGET_BYTES,
  DEFAULT_MAX_WORKGROUPS_PER_DIM,
} = mod;

// WebGPU usage bitmasks for tests
const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const TEX_COPY_SRC = 0x01;
const TEX_COPY_DST = 0x02;
const TEX_TEXTURE_BINDING = 0x04;
const TEX_STORAGE_BINDING = 0x08;

// ---- Strict WebGPU Mock Device with optional backing Uint32Array memory simulation ----

function createStrictAliasMockGpu(opts = {}) {
  const limits = {
    maxBufferSize: opts.maxBufferSize ?? 256 * 1024 * 1024,
    maxStorageBufferBindingSize: opts.maxStorageBufferBindingSize ?? 134217728,
    maxUniformBufferBindingSize: opts.maxUniformBufferBindingSize ?? 65536,
    minStorageBufferOffsetAlignment: opts.minStorageBufferOffsetAlignment ?? 256,
    minUniformBufferOffsetAlignment: opts.minUniformBufferOffsetAlignment ?? 256,
    maxComputeWorkgroupsPerDimension: opts.maxComputeWorkgroupsPerDimension ?? 65535,
  };
  const simulateMemory = opts.simulateMemory === true;
  let nextHandle = 1;
  const validationErrors = [];
  const createdBuffers = [];
  const createdTextures = [];
  const createdBindGroups = [];
  const createdPipelines = [];
  const createdShaderModules = [];

  const fail = (msg) => {
    validationErrors.push(msg);
  };

  const makeView = (tex, desc) => {
    const d = desc ? { ...desc } : {};
    const baseMip = d.baseMipLevel ?? 0;
    const mipCount = d.mipLevelCount ?? tex.mipLevelCount - baseMip;
    const baseLayer = d.baseArrayLayer ?? 0;
    const layerCount =
      d.arrayLayerCount ??
      (tex.dimension === '3d' || tex.dimension === '1d' ? 1 : tex.depthOrArrayLayers - baseLayer);
    return {
      kind: 'GPUTextureView',
      handle: nextHandle++,
      texture: tex,
      format: d.format || tex.format,
      dimension:
        d.dimension ||
        (tex.dimension === '3d'
          ? '3d'
          : tex.dimension === '1d'
            ? '1d'
            : tex.depthOrArrayLayers > 1
              ? '2d-array'
              : '2d'),
      aspect: d.aspect || 'all',
      baseMipLevel: baseMip,
      mipLevelCount: mipCount,
      baseArrayLayer: baseLayer,
      arrayLayerCount: layerCount,
      viewDesc: d,
      destroyed: false,
    };
  };

  const device = {
    limits,
    createBuffer(desc) {
      if (!desc || typeof desc.size !== 'number' || desc.size <= 0) {
        fail(`createBuffer invalid size: ${desc?.size}`);
      }
      if (desc.size > limits.maxBufferSize) {
        fail(`createBuffer size ${desc.size} exceeds maxBufferSize ${limits.maxBufferSize}`);
      }
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage || 0,
        destroyed: false,
        destroyCalls: 0,
        data: simulateMemory && desc.size <= 16 * 1024 * 1024 ? new Uint32Array(Math.ceil(desc.size / 4)) : null,
        destroy() {
          if (this.destroyed) {
            fail(`double destroy on buffer ${this.handle}`);
          }
          this.destroyCalls += 1;
          this.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const size = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] ?? 1, depthOrArrayLayers: desc.size[2] ?? 1 }
        : {
            width: desc.size?.width ?? 1,
            height: desc.size?.height ?? 1,
            depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
          };
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        label: desc.label || '',
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        viewFormats: desc.viewFormats ? [...desc.viewFormats] : [],
        desc: { ...desc, size },
        destroyed: false,
        destroyCalls: 0,
        viewsCreated: [],
        createView(vDesc) {
          if (tex.destroyed) {
            fail(`createView on destroyed texture ${tex.handle}`);
          }
          const v = makeView(tex, vDesc);
          tex.viewsCreated.push(v);
          return v;
        },
        destroy() {
          if (tex.destroyed) {
            fail(`double destroy on texture ${tex.handle}`);
          }
          tex.destroyCalls += 1;
          tex.destroyed = true;
          for (const v of tex.viewsCreated) v.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createShaderModule(desc) {
      const sm = {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        label: desc?.label || '',
        code: desc?.code || '',
      };
      createdShaderModules.push(sm);
      return sm;
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        label: desc?.label || '',
        entries: (desc?.entries || []).map((e) => ({ ...e })),
      };
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        handle: nextHandle++,
        label: desc?.label || '',
        bindGroupLayouts: desc?.bindGroupLayouts || [],
      };
    },
    createComputePipeline(desc) {
      const bgl0 =
        desc?.layout && desc.layout !== 'auto' && Array.isArray(desc.layout.bindGroupLayouts)
          ? desc.layout.bindGroupLayouts[0]
          : device.createBindGroupLayout({ entries: [] });
      const pipe = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        label: desc?.label || '',
        desc,
        getBindGroupLayout(idx) {
          return idx === 0 ? bgl0 : device.createBindGroupLayout({ entries: [] });
        },
      };
      createdPipelines.push(pipe);
      return pipe;
    },
    createBindGroup(desc) {
      const layoutEntries = desc?.layout?.entries || [];
      const bglByBinding = new Map(layoutEntries.map((e) => [e.binding, e]));
      for (const entry of desc?.entries || []) {
        const res = entry.resource;
        const le = bglByBinding.get(entry.binding);
        if (res && res.buffer) {
          if (res.buffer.destroyed) {
            fail(`createBindGroup binding ${entry.binding}: destroyed buffer`);
          }
          const off = res.offset ?? 0;
          const sz = res.size ?? res.buffer.size - off;
          if (off + sz > res.buffer.size) {
            fail(`createBindGroup binding ${entry.binding}: range [${off}, ${off + sz}) exceeds buffer.size ${res.buffer.size}`);
          }
          if (le && le.buffer) {
            const bt = le.buffer.type || 'uniform';
            if (bt === 'uniform') {
              if (off % limits.minUniformBufferOffsetAlignment !== 0) {
                fail(`uniform offset ${off} misaligned`);
              }
              if (sz > limits.maxUniformBufferBindingSize) {
                fail(`uniform size ${sz} exceeds maxUniformBufferBindingSize ${limits.maxUniformBufferBindingSize}`);
              }
              if ((res.buffer.usage & BUF_UNIFORM) === 0) {
                fail(`uniform binding missing UNIFORM usage`);
              }
            } else {
              if (off % limits.minStorageBufferOffsetAlignment !== 0) {
                fail(`storage offset ${off} misaligned`);
              }
              if (sz > limits.maxStorageBufferBindingSize) {
                fail(`storage size ${sz} exceeds maxStorageBufferBindingSize ${limits.maxStorageBufferBindingSize}`);
              }
              if ((res.buffer.usage & BUF_STORAGE) === 0) {
                fail(`storage binding missing STORAGE usage`);
              }
            }
          }
        } else if (res && res.kind === 'GPUTextureView') {
          if (res.destroyed || (res.texture && res.texture.destroyed)) {
            fail(`createBindGroup binding ${entry.binding}: destroyed texture/view`);
          }
          if (le && le.texture) {
            const expectedSampleType = le.texture.sampleType || 'float';
            const texFmt = (res.texture && res.texture.format) || res.format || '';
            const aspect = res.aspect || (res.viewDesc && res.viewDesc.aspect) || 'all';
            const isStencil = texFmt === 'stencil8' || (texFmt.endsWith('-stencil8') && aspect === 'stencil-only');
            const isDepth =
              !isStencil &&
              (texFmt === 'depth16unorm' ||
                texFmt === 'depth24plus' ||
                texFmt === 'depth24plus-stencil8' ||
                texFmt === 'depth32float' ||
                texFmt === 'depth32float-stencil8');
            if (expectedSampleType === 'float' && isStencil) {
              fail(
                `None of the supported sample types (Uint) of [Texture (${texFmt})] match the expected sample types (Float) at binding ${entry.binding}`
              );
            } else if (expectedSampleType === 'float' && isDepth) {
              fail(
                `None of the supported sample types (Depth) of [Texture (${texFmt})] match the expected sample types (Float) at binding ${entry.binding}`
              );
            }
          }
        }
      }
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        label: desc?.label || '',
        layout: desc.layout,
        entries: (desc.entries || []).map((e) => ({ binding: e.binding, resource: e.resource })),
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      const ops = [];
      const passes = [];
      const enc = {
        kind: 'GPUCommandEncoder',
        ops,
        passes,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          if (!src || src.destroyed) fail('copyBufferToBuffer: missing/destroyed src');
          if (!dst || dst.destroyed) fail('copyBufferToBuffer: missing/destroyed dst');
          if ((src.usage & BUF_COPY_SRC) === 0) fail(`copyBufferToBuffer: src missing COPY_SRC`);
          if ((dst.usage & BUF_COPY_DST) === 0) fail(`copyBufferToBuffer: dst missing COPY_DST`);
          if (srcOff % 4 !== 0 || dstOff % 4 !== 0 || size % 4 !== 0) {
            fail(`copyBufferToBuffer: unaligned (${srcOff}, ${dstOff}, ${size})`);
          }
          if (srcOff + size > src.size) {
            fail(`copyBufferToBuffer: src overflow (${srcOff}+${size} > ${src.size})`);
          }
          if (dstOff + size > dst.size) {
            fail(`copyBufferToBuffer: dst overflow (${dstOff}+${size} > ${dst.size})`);
          }
          if (simulateMemory && src.data && dst.data) {
            const words = size / 4;
            const sWord = srcOff / 4;
            const dWord = dstOff / 4;
            for (let i = 0; i < words; i += 1) {
              dst.data[dWord + i] = src.data[sWord + i];
            }
          }
          ops.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
        },
        copyTextureToTexture(src, dst, copySize) {
          const st = src?.texture;
          const dt = dst?.texture;
          if (!st || st.destroyed) fail('copyTextureToTexture: missing/destroyed src');
          if (!dt || dt.destroyed) fail('copyTextureToTexture: missing/destroyed dst');
          if ((st.usage & TEX_COPY_SRC) === 0) fail('copyTextureToTexture: src missing COPY_SRC');
          if ((dt.usage & TEX_COPY_DST) === 0) fail('copyTextureToTexture: dst missing COPY_DST');
          if (st.format !== dt.format) fail(`copyTextureToTexture: format mismatch ${st.format} vs ${dt.format}`);
          const sm = src.mipLevel ?? 0;
          const dm = dst.mipLevel ?? 0;
          const mw = Math.max(1, st.width >>> sm);
          const mh = st.dimension === '1d' ? 1 : Math.max(1, st.height >>> sm);
          if (copySize.width > mw || copySize.height > mh) {
            fail(`copyTextureToTexture: extent ${copySize.width}x${copySize.height} exceeds mip ${sm} (${mw}x${mh})`);
          }
          ops.push({
            op: 'copyTextureToTexture',
            src: { texture: st, mipLevel: sm, origin: { ...(src.origin || {}) } },
            dst: { texture: dt, mipLevel: dm, origin: { ...(dst.origin || {}) } },
            copySize: { ...copySize },
          });
        },
        beginComputePass(desc) {
          const rec = {
            kind: 'compute',
            label: desc?.label || '',
            pipeline: null,
            bindGroups: new Map(),
            dispatches: [],
            ended: false,
          };
          passes.push(rec);
          ops.push({ op: 'beginComputePass', pass: rec });
          return {
            setPipeline(p) {
              rec.pipeline = p;
            },
            setBindGroup(idx, bg) {
              rec.bindGroups.set(idx, bg);
            },
            dispatchWorkgroups(x, y = 1, z = 1) {
              if (
                x < 1 ||
                y < 1 ||
                z < 1 ||
                x > limits.maxComputeWorkgroupsPerDimension ||
                y > limits.maxComputeWorkgroupsPerDimension ||
                z > limits.maxComputeWorkgroupsPerDimension
              ) {
                fail(
                  `dispatchWorkgroups(${x}, ${y}, ${z}) exceeds maxComputeWorkgroupsPerDimension=${limits.maxComputeWorkgroupsPerDimension}`
                );
              }
              const bg0 = rec.bindGroups.get(0);
              rec.dispatches.push({ x, y, z, bg0 });
              // Simulate the exact WGSL merge kernel when running the merge pipeline!
              if (
                simulateMemory &&
                rec.pipeline &&
                rec.pipeline.label === 'playgta6-pass-alias-merge-pipeline' &&
                bg0 &&
                bg0.entries.length === 3
              ) {
                const dstE = bg0.entries[0].resource;
                const curE = bg0.entries[1].resource;
                const baseE = bg0.entries[2].resource;
                const dstBuf = dstE.buffer;
                const curBuf = curE.buffer;
                const baseBuf = baseE.buffer;
                if (dstBuf.data && curBuf.data && baseBuf.data) {
                  const dstW0 = (dstE.offset || 0) / 4;
                  const curW0 = (curE.offset || 0) / 4;
                  const baseW0 = (baseE.offset || 0) / 4;
                  const dstLen = (dstE.size ?? dstBuf.size - (dstE.offset || 0)) / 4;
                  const curLen = (curE.size ?? curBuf.size - (curE.offset || 0)) / 4;
                  const baseLen = (baseE.size ?? baseBuf.size - (baseE.offset || 0)) / 4;
                  const maxIdx = Math.min(dstLen, curLen, baseLen);
                  const totalInvocations = x * y * 64;
                  const limit = Math.min(totalInvocations, maxIdx);
                  for (let i = 0; i < limit; i += 1) {
                    const c = curBuf.data[curW0 + i];
                    if (c !== baseBuf.data[baseW0 + i]) {
                      dstBuf.data[dstW0 + i] = c;
                    }
                  }
                }
              }
            },
            end() {
              rec.ended = true;
            },
          };
        },
      };
      return enc;
    },
  };

  return {
    device,
    validationErrors,
    createdBuffers,
    createdTextures,
    createdBindGroups,
    createdPipelines,
    createdShaderModules,
  };
}

/**
 * Simulates Dawn's pass-scope validation on the FINAL bound groups (applying `remappedBindGroups`
 * and `remappedDynamicOffsets` over `activeGroupDescs`). Returns an array of violation strings.
 */
function validateFinalPassScope(activeGroupDescs, resolution, dynamicOffsetsByGroup = null) {
  const errors = [];
  const bufs = [];
  const texs = [];

  for (let g = 0; g < activeGroupDescs.length; g += 1) {
    const gd = activeGroupDescs[g];
    if (!gd) continue;
    const remappedBg = resolution && resolution.remappedBindGroups ? resolution.remappedBindGroups[g] : null;
    const dynOffs =
      (resolution && resolution.remappedDynamicOffsets && resolution.remappedDynamicOffsets[g]) ||
      (dynamicOffsetsByGroup && dynamicOffsetsByGroup[g]) ||
      null;

    for (let i = 0; i < gd.entries.length; i += 1) {
      const orig = gd.entries[i];
      const finalEntry = remappedBg ? remappedBg.entries[i] : { binding: orig.binding, resource: orig.resource };
      const res = finalEntry.resource;

      if (orig.isWritableBuffer || orig.isReadOnlyBuffer || orig.buffer || (res && res.buffer)) {
        const buf = (res && res.buffer) || orig.buffer;
        const baseOff = res && res.offset !== undefined ? res.offset : orig.offset || 0;
        const dynIdx =
          typeof orig.dynamicOffsetIndex === 'number'
            ? orig.dynamicOffsetIndex
            : typeof orig.dynRank === 'number'
              ? orig.dynRank
              : -1;
        const dynDelta = dynIdx >= 0 && dynOffs ? dynOffs[dynIdx] || 0 : 0;
        const off = baseOff + dynDelta;
        const sz =
          res && res.size !== undefined
            ? res.size
            : orig.size !== undefined
              ? orig.size
              : buf.size - off;
        bufs.push({
          group: g,
          binding: orig.binding,
          buffer: buf,
          offset: off,
          size: sz,
          writable: Boolean(orig.isWritableBuffer || orig.type === 'storage'),
        });
      } else if (orig.isWritableTexture || orig.isSampledTexture || orig.texture || (res && res.kind === 'GPUTextureView')) {
        const tex = (res && res.texture) || orig.texture;
        texs.push({
          group: g,
          binding: orig.binding,
          texture: tex,
          baseMip: (res && res.baseMipLevel) ?? orig.viewDesc?.baseMipLevel ?? 0,
          mipCount: (res && res.mipLevelCount) ?? orig.viewDesc?.mipLevelCount ?? tex.mipLevelCount ?? 1,
          baseLayer: (res && res.baseArrayLayer) ?? orig.viewDesc?.baseArrayLayer ?? 0,
          layerCount: (res && res.arrayLayerCount) ?? orig.viewDesc?.arrayLayerCount ?? tex.depthOrArrayLayers ?? 1,
          writable: Boolean(orig.isWritableTexture || orig.type === 'storage-texture'),
        });
      }
    }
  }

  for (let i = 0; i < bufs.length; i += 1) {
    for (let j = i + 1; j < bufs.length; j += 1) {
      const a = bufs[i];
      const b = bufs[j];
      if (a.buffer !== b.buffer) continue;
      if (a.writable !== b.writable) {
        errors.push(
          `RwBuffer conflict on buf ${a.buffer.handle}: g${a.group}b${a.binding} vs g${b.group}b${b.binding}`
        );
      } else if (a.writable && b.writable && rangesOverlap(a.offset, a.size, b.offset, b.size)) {
        errors.push(
          `WritableStorageAlias on buf ${a.buffer.handle}: g${a.group}b${a.binding} [${a.offset}..${a.offset + a.size}) vs g${b.group}b${b.binding} [${b.offset}..${b.offset + b.size})`
        );
      }
    }
  }

  for (let i = 0; i < texs.length; i += 1) {
    for (let j = i + 1; j < texs.length; j += 1) {
      const a = texs[i];
      const b = texs[j];
      if (a.texture !== b.texture) continue;
      if (!a.writable && !b.writable) continue;
      if (texRangesOverlap(a, b)) {
        errors.push(
          `TextureAlias on tex ${a.texture.handle}: g${a.group}b${a.binding} vs g${b.group}b${b.binding}`
        );
      }
    }
  }

  return errors;
}

// ============================================================================
// 1. Pure Helpers & Size-Class Model
// ============================================================================

test('classifyScratchSize: exact 1/4-step buckets (<= 25% overhead) including 182 MB Iter 10 buffer', () => {
  assert.deepEqual(classifyScratchSize(0), { index: 0, bytes: 256 });
  assert.deepEqual(classifyScratchSize(1), { index: 0, bytes: 256 });
  assert.deepEqual(classifyScratchSize(256), { index: 0, bytes: 256 });
  assert.deepEqual(classifyScratchSize(257), { index: 1, bytes: 512 });
  assert.deepEqual(classifyScratchSize(768), { index: 2, bytes: 768 });
  assert.deepEqual(classifyScratchSize(1024), { index: 3, bytes: 1024 });
  assert.deepEqual(classifyScratchSize(1025), { index: 4, bytes: 1280 });
  assert.deepEqual(classifyScratchSize(1536), { index: 5, bytes: 1536 });
  assert.deepEqual(classifyScratchSize(1792), { index: 6, bytes: 1792 });
  assert.deepEqual(classifyScratchSize(2048), { index: 7, bytes: 2048 });

  // 64 MiB + 1 -> 80 MiB (saves 48 MiB vs power-of-2 128 MiB!)
  const sixtyFourM = 64 * 1024 * 1024;
  assert.equal(classifyScratchSize(sixtyFourM + 1).bytes, 80 * 1024 * 1024);

  // Chrome Iter 10 giant storage buffer: 182,452,224 B (~174 MiB) -> 192 MiB (saves 64 MiB vs 256 MiB!)
  const iter10Cls = classifyScratchSize(182452224);
  assert.equal(iter10Cls.bytes, 192 * 1024 * 1024);
  assert.ok(iter10Cls.bytes >= 182452224);
  assert.ok((iter10Cls.bytes - 182452224) / 182452224 < 0.25);

  // Verify <= 25% overhead invariant across wide range above 1 KiB.
  for (const sz of [1025, 4097, 65537, 1000000, 17 * 1024 * 1024, 182452224, 512 * 1024 * 1024 + 123]) {
    const c = classifyScratchSize(sz);
    assert.ok(c.bytes >= sz, `bucket ${c.bytes} must cover ${sz}`);
    assert.equal(c.bytes % 256, 0, `bucket ${c.bytes} must be 256B aligned`);
    assert.ok(c.bytes - sz < sz * 0.25, `overhead for ${sz} -> ${c.bytes} must be < 25%`);
  }

  // Zero-alloc `out` parameter reuse
  const out = { index: -1, bytes: -1 };
  const ret = classifyScratchSize(4096, out);
  assert.equal(ret, out);
  assert.equal(out.bytes, 4096);

  // Overflow / invalid sizes return { index: 0, bytes: 0 }
  assert.deepEqual(classifyScratchSize(-1), { index: 0, bytes: 0 });
  assert.deepEqual(classifyScratchSize(Number.POSITIVE_INFINITY), { index: 0, bytes: 0 });
  assert.deepEqual(classifyScratchSize(Number.MAX_SAFE_INTEGER), { index: 0, bytes: 0 });
});

test('computeMergeDispatchDims: stays within maxComputeWorkgroupsPerDimension (65535) via 2D grid', () => {
  assert.deepEqual(computeMergeDispatchDims(0), { gx: 0, gy: 0, gz: 1, groups: 0 });
  assert.deepEqual(computeMergeDispatchDims(1), { gx: 1, gy: 1, gz: 1, groups: 1 });
  assert.deepEqual(computeMergeDispatchDims(64), { gx: 1, gy: 1, gz: 1, groups: 1 });
  assert.deepEqual(computeMergeDispatchDims(65), { gx: 2, gy: 1, gz: 1, groups: 2 });

  // Exact 65535 workgroups fits in 1D
  const exact1d = computeMergeDispatchDims(65535 * 64, 65535);
  assert.deepEqual(exact1d, { gx: 65535, gy: 1, gz: 1, groups: 65535 });

  // 182,452,224 bytes = 45,613,056 u32 words -> 712,704 groups -> 65535 x 11 x 1
  const iter10Dims = computeMergeDispatchDims(182452224 / 4, DEFAULT_MAX_WORKGROUPS_PER_DIM);
  assert.equal(iter10Dims.groups, 712704);
  assert.equal(iter10Dims.gx, 65535);
  assert.equal(iter10Dims.gy, 11);
  assert.equal(iter10Dims.gz, 1);
  assert.ok(iter10Dims.gx <= 65535 && iter10Dims.gy <= 65535);
  assert.ok(iter10Dims.gx * iter10Dims.gy * 64 >= 182452224 / 4);

  // WGSL kernel contains exact 2D indexing and bit-exact diff write
  assert.ok(MERGE_KERNEL_WGSL.includes('(w.y * n.x + w.x) * 64u + l'));
  assert.ok(MERGE_KERNEL_WGSL.includes('if (c != base[i]) { dst[i] = c; }'));
});

test('Pure overlap & format helpers', () => {
  assert.equal(rangesOverlap(0, 1024, 1024, 1024), false);
  assert.equal(rangesOverlap(0, 1024, 1023, 1024), true);
  assert.equal(rangesOverlap(512, 256, 0, 1024), true);
  assert.equal(rangesOverlap(0, 0, 0, 1024), false);

  assert.equal(
    texRangesOverlap(
      { baseMip: 0, mipCount: 1, baseLayer: 0, layerCount: 1 },
      { baseMip: 1, mipCount: 1, baseLayer: 0, layerCount: 1 }
    ),
    false
  );
  assert.equal(
    texRangesOverlap(
      { baseMip: 0, mipCount: 2, baseLayer: 0, layerCount: 1 },
      { baseMip: 1, mipCount: 1, baseLayer: 0, layerCount: 1 }
    ),
    true
  );

  assert.equal(estimateTextureBytes(1280, 720, 1, 1, 'rgba8unorm', '2d'), 1280 * 720 * 4);
  assert.equal(isDepthOrStencilFormat('depth32float'), true);
  assert.equal(isDepthOrStencilFormat('rgba8unorm'), false);
  assert.equal(isCompressedFormat('bc7-rgba-unorm'), true);
  assert.equal(isCompressedFormat('rgba16float'), false);
});

// ============================================================================
// 2. Zero-Alloc Steady-State Fast Path
// ============================================================================

test('Zero-alloc fast path: returns null when no writable aliasing exists', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
    ],
  });
  const bufU = gpu.device.createBuffer({ size: 256, usage: BUF_UNIFORM | BUF_COPY_SRC });
  const bufR = gpu.device.createBuffer({ size: 1024, usage: BUF_STORAGE | BUF_COPY_SRC });
  const bufW = gpu.device.createBuffer({ size: 1024, usage: BUF_STORAGE | BUF_COPY_SRC });
  const texA = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const texB = gpu.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });

  // Case A: Distinct resources across all bindings
  const distinctGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'uniform', buffer: bufU, offset: 0, size: 256, isReadOnlyBuffer: true },
        { binding: 1, type: 'read-only-storage', buffer: bufR, offset: 0, size: 1024, isReadOnlyBuffer: true },
        { binding: 2, type: 'storage', buffer: bufW, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 3, type: 'texture', texture: texA, resource: texA.createView(), isSampledTexture: true },
        { binding: 4, type: 'storage-texture', texture: texB, resource: texB.createView(), isWritableTexture: true },
      ],
    },
    null,
    null,
    null,
  ];

  // Case B: Same buffer bound 3x as read-only (uniform + 2x read-only-storage), zero writable -> NO conflict!
  const allReadOnlyDup = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'uniform', buffer: bufR, offset: 0, size: 256, isReadOnlyBuffer: true },
        { binding: 1, type: 'read-only-storage', buffer: bufR, offset: 0, size: 512, isReadOnlyBuffer: true },
        { binding: 2, type: 'read-only-storage', buffer: bufR, offset: 512, size: 512, isReadOnlyBuffer: true },
        { binding: 3, type: 'texture', texture: texA, resource: texA.createView(), isSampledTexture: true },
        { binding: 4, type: 'texture', texture: texA, resource: texA.createView(), isSampledTexture: true },
      ],
    },
    null,
    null,
    null,
  ];

  const baseBufCount = gpu.createdBuffers.length;
  const baseTexCount = gpu.createdTextures.length;
  const baseBgCount = gpu.createdBindGroups.length;

  for (let iter = 0; iter < 500; iter += 1) {
    assert.equal(resolver.resolvePassAliases(enc, distinctGroups), null);
    assert.equal(resolver.resolvePassAliases(enc, allReadOnlyDup), null);
  }

  assert.equal(gpu.createdBuffers.length, baseBufCount, 'fast path must create 0 scratch buffers');
  assert.equal(gpu.createdTextures.length, baseTexCount, 'fast path must create 0 scratch textures');
  assert.equal(gpu.createdBindGroups.length, baseBgCount, 'fast path must create 0 bind groups');
  assert.equal(enc.ops.length, 0, 'fast path must record 0 encoder ops');
  assert.equal(resolver.getStats().fastPathHits, 1000);
  assert.equal(resolver.getStats().passesResolved, 0);

  // Verify scan scratch arrays cleared their references (no GC leaks).
  for (let i = 0; i < 8; i += 1) {
    assert.equal(resolver._scanBufs[i], null);
    assert.equal(resolver._scanTexs[i], null);
  }
});

// ============================================================================
// 3. Read-Only + Writable Buffer Aliasing + Shared Copies + Dynamic Offsets
// ============================================================================

test('Read-Only + Writable Buffer Aliasing: Storage(rw)|Storage(ro) and Uniform|Storage(rw) + shared copy', () => {
  const gpu = createStrictAliasMockGpu({ simulateMemory: true });
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const sharedBuf = gpu.device.createBuffer({
    size: 4096,
    usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_SRC | BUF_COPY_DST,
  });
  sharedBuf.data.fill(0xdeadbeef);
  sharedBuf.data[0] = 0x11223344;
  sharedBuf.data[64] = 0x55667788; // byte offset 256

  const bgl0 = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
    ],
  });
  const bgl1 = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } },
    ],
  });

  // Group 0 has:
  //   b0: uniform [0..256)
  //   b1: read-only-storage [0..256)  <-- identical range to b0: MUST share 1 copy!
  //   b2: storage (rw) [2048..4096)   <-- disjoint bytes, still conflicts at whole-buffer scope!
  // Group 1 has:
  //   b0: read-only-storage [256..512) <-- touches [0..256) at 256B align: coalesces into 1 512B copy!
  const activeGroups = [
    {
      groupIndex: 0,
      layout: bgl0,
      entries: [
        { binding: 0, type: 'uniform', buffer: sharedBuf, offset: 0, size: 256, isReadOnlyBuffer: true },
        { binding: 1, type: 'read-only-storage', buffer: sharedBuf, offset: 0, size: 256, isReadOnlyBuffer: true },
        { binding: 2, type: 'storage', buffer: sharedBuf, offset: 2048, size: 2048, isWritableBuffer: true },
      ],
    },
    {
      groupIndex: 1,
      layout: bgl1,
      entries: [
        { binding: 0, type: 'read-only-storage', buffer: sharedBuf, offset: 256, size: 256, isReadOnlyBuffer: true },
      ],
    },
    null,
    null,
  ];

  const res = resolver.resolvePassAliases(enc, activeGroups);
  assert.ok(res, 'must resolve read-only + writable buffer alias');
  assert.equal(res.postPassMerges.length, 0, 'read-only alias needs no post-pass merge');
  assert.ok(res.remappedBindGroups[0], 'group 0 remapped');
  assert.ok(res.remappedBindGroups[1], 'group 1 remapped');
  assert.equal(res.remappedBindGroups[2], null);
  assert.equal(res.remappedBindGroups[3], null);

  // Only ONE copyBufferToBuffer emitted covering [0..512) shared across all 3 read-only slots!
  const copies = enc.ops.filter((o) => o.op === 'copyBufferToBuffer');
  assert.equal(copies.length, 1, 'identical + touching read-only slots must share 1 scratch copy');
  assert.equal(copies[0].src, sharedBuf);
  assert.equal(copies[0].srcOff, 0);
  assert.equal(copies[0].dstOff, 0);
  assert.equal(copies[0].size, 512);

  const scratchBuf = copies[0].dst;
  assert.equal(scratchBuf.usage, SCRATCH_BUFFER_USAGE);
  assert.equal(scratchBuf.data[0], 0x11223344);
  assert.equal(scratchBuf.data[64], 0x55667788);

  // Verify remapped entries: b0 & b1 read scratchBuf@0, g1b0 reads scratchBuf@256, b2 stays on sharedBuf!
  assert.equal(res.remappedBindGroups[0].entries[0].resource.buffer, scratchBuf);
  assert.equal(res.remappedBindGroups[0].entries[0].resource.offset, 0);
  assert.equal(res.remappedBindGroups[0].entries[0].resource.size, 256);
  assert.equal(res.remappedBindGroups[0].entries[1].resource.buffer, scratchBuf);
  assert.equal(res.remappedBindGroups[0].entries[1].resource.offset, 0);
  assert.equal(res.remappedBindGroups[0].entries[1].resource.size, 256);
  assert.equal(res.remappedBindGroups[0].entries[2].resource.buffer, sharedBuf);
  assert.equal(res.remappedBindGroups[1].entries[0].resource.buffer, scratchBuf);
  assert.equal(res.remappedBindGroups[1].entries[0].resource.offset, 256);
  assert.equal(res.remappedBindGroups[1].entries[0].resource.size, 256);

  assert.deepEqual(gpu.validationErrors, []);
  assert.deepEqual(validateFinalPassScope(activeGroups, res), []);

  const stats = resolver.getStats();
  assert.equal(stats.roBufferCopies, 1);
  assert.equal(stats.roBufferAliases, 3);
  assert.equal(stats.roBufferSharedReuses, 2);
});

test('Read-Only + Writable Buffer Aliasing with dynamic offsets zeroes remapped dynamic offset', () => {
  const gpu = createStrictAliasMockGpu({ simulateMemory: true });
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const buf = gpu.device.createBuffer({
    size: 2048,
    usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_SRC | BUF_COPY_DST,
  });
  buf.data[128] = 0xcafebabe; // byte offset 512

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 1, visibility: 4, buffer: { type: 'storage' } },
    ],
  });

  const activeGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'uniform',
          buffer: buf,
          offset: 256,
          size: 256,
          dynamicOffsetIndex: 0,
          isReadOnlyBuffer: true,
        },
        { binding: 1, type: 'storage', buffer: buf, offset: 1024, size: 1024, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];

  // Effective uniform offset = base 256 + dynamic 256 = 512.
  const dynOffsets = [[256], null, null, null];
  const res = resolver.resolvePassAliases(enc, activeGroups, dynOffsets);
  assert.ok(res);
  assert.equal(enc.ops.length, 1);
  assert.equal(enc.ops[0].srcOff, 512, 'copy must start at baseOffset + dynamicOffset');
  assert.equal(enc.ops[0].size, 256);
  assert.equal(enc.ops[0].dst.data[0], 0xcafebabe);
  assert.deepEqual(res.remappedDynamicOffsets[0], [0], 'remapped dynamic offset must be zeroed');
  assert.deepEqual(gpu.validationErrors, []);
  assert.deepEqual(validateFinalPassScope(activeGroups, res, dynOffsets), []);
});

// ============================================================================
// 4. Writable + Writable Overlapping Storage Buffer Aliasing & Bit-Exact Merge
// ============================================================================

test('Writable + Writable overlapping storage buffers: cur+base twin + bit-exact u32 post-pass merge', () => {
  const gpu = createStrictAliasMockGpu({ simulateMemory: true });
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const buf = gpu.device.createBuffer({
    size: 1024,
    usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
  });
  // Seed initial buffer contents
  for (let i = 0; i < 256; i += 1) {
    buf.data[i] = 0xa0000000 + i;
  }

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 3, visibility: 4, buffer: { type: 'storage' } },
      { binding: 4, visibility: 4, buffer: { type: 'storage' } },
    ],
  });

  // Mirror Chrome Iter 10: binding 3 [0..1024) and binding 4 [256..1024) both writable storage!
  const activeGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 3, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 4, type: 'storage', buffer: buf, offset: 256, size: 768, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];

  const res = resolver.resolvePassAliases(enc, activeGroups);
  assert.ok(res);
  assert.equal(res.postPassMerges.length, 1);
  assert.ok(res.remappedBindGroups[0]);
  assert.equal(res.remappedBindGroups[0].entries[0].resource.buffer, buf, 'first writer stays direct');
  const curBuf = res.remappedBindGroups[0].entries[1].resource.buffer;
  assert.notEqual(curBuf, buf, 'second overlapping writer must bind scratch cur');

  const merge = res.postPassMerges[0];
  assert.equal(merge.dst, buf);
  assert.equal(merge.dstOffset, 256);
  assert.equal(merge.cur, curBuf);
  assert.notEqual(merge.base, curBuf);
  assert.equal(merge.byteSize, 768);

  // Two pre-pass copies (src -> cur, src -> base)
  const preCopies = enc.ops.filter((o) => o.op === 'copyBufferToBuffer');
  assert.equal(preCopies.length, 2);
  assert.deepEqual(gpu.validationErrors, []);
  assert.deepEqual(validateFinalPassScope(activeGroups, res), []);

  // Simulate pass execution:
  // - Writer 0 (binding 3 -> buf direct) writes edge-case bit patterns at words 0, 64 (byte 256), 66
  buf.data[0] = 0x12345678;
  buf.data[64] = 0x80000000; // -0.0 / INT_MIN bit pattern
  buf.data[66] = 0x7fc00001; // signaling/payload NaN bit pattern

  // - Writer 1 (binding 4 -> curBuf offset 0 == buf byte 256 == word 64) writes words 1, 3, 191
  curBuf.data[1] = 0x00000000; // writing zero over non-zero baseline!
  curBuf.data[3] = 0xffffffff;
  curBuf.data[191] = 0x7f800000; // +Infinity

  // Run post-pass merge!
  const dispatches = resolver.runPostPassMerges(enc, res.postPassMerges);
  assert.equal(dispatches, 1);
  assert.deepEqual(gpu.validationErrors, []);

  // Verify 100% bit-exact lossless preservation of BOTH writers AND untouched words!
  assert.equal(buf.data[0], 0x12345678, 'writer 0 below overlap preserved');
  assert.equal(buf.data[64], 0x80000000, 'writer 0 -0.0/INT_MIN inside overlap preserved (not clobbered by unchanged cur[0])');
  assert.equal(buf.data[65], 0x00000000, 'writer 1 zero-overwrite merged bit-exact');
  assert.equal(buf.data[66], 0x7fc00001, 'writer 0 NaN payload inside overlap preserved');
  assert.equal(buf.data[67], 0xffffffff, 'writer 1 0xffffffff merged bit-exact');
  assert.equal(buf.data[68], 0xa0000000 + 68, 'untouched word preserved');
  assert.equal(buf.data[255], 0x7f800000, 'writer 1 last word merged bit-exact');

  const stats = resolver.getStats();
  assert.equal(stats.rwBufferAliases, 1);
  assert.equal(stats.postPassMergeCalls, 1);
  assert.equal(stats.postPassMergeDispatches, 1);
});

test('Writable + Writable cross-group (Group 0 vs Group 3) only rebuilds conflicting group', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const buf = gpu.device.createBuffer({ size: 2048, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  const bgl = gpu.device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: 4, buffer: { type: 'storage' } }],
  });

  const activeGroups = [
    { groupIndex: 0, layout: bgl, entries: [{ binding: 0, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true }] },
    null,
    null,
    { groupIndex: 3, layout: bgl, entries: [{ binding: 0, type: 'storage', buffer: buf, offset: 512, size: 1024, isWritableBuffer: true }] },
  ];

  const res = resolver.resolvePassAliases(enc, activeGroups);
  assert.ok(res);
  assert.equal(res.remappedBindGroups[0], null, 'group 0 stays direct and must not be rebuilt');
  assert.ok(res.remappedBindGroups[3], 'only group 3 is rebuilt');
  assert.equal(res.remappedGroupMask, 1 << 3);
  assert.equal(res.postPassMerges.length, 1);
  assert.deepEqual(gpu.validationErrors, []);
  assert.deepEqual(validateFinalPassScope(activeGroups, res), []);
});

test('Combined Read-Only + 2x Writable on same range reuses immutable RO snapshot as twin base', () => {
  const gpu = createStrictAliasMockGpu({ simulateMemory: true });
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const buf = gpu.device.createBuffer({ size: 1024, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  buf.data[0] = 0x11111111;
  buf.data[1] = 0x22222222;

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: 4, buffer: { type: 'storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
    ],
  });
  const activeGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'read-only-storage', buffer: buf, offset: 0, size: 1024, isReadOnlyBuffer: true },
        { binding: 1, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 2, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];

  const res = resolver.resolvePassAliases(enc, activeGroups);
  assert.ok(res);
  assert.equal(res.postPassMerges.length, 1);
  // Only 2 scratch buffers needed (roSnap reused as `base`, plus `cur`), only 2 copies!
  assert.equal(enc.ops.filter((o) => o.op === 'copyBufferToBuffer').length, 2);
  assert.equal(res.postPassMerges[0].base, res.remappedBindGroups[0].entries[0].resource.buffer);
  assert.equal(resolver.getStats().rwBufferTwinBaseReuses, 1);

  // Simulate writes + merge
  buf.data[0] = 0xaaaaaaaa;
  res.postPassMerges[0].cur.data[1] = 0xbbbbbbbb;
  resolver.runPostPassMerges(enc, res.postPassMerges);
  assert.equal(buf.data[0], 0xaaaaaaaa);
  assert.equal(buf.data[1], 0xbbbbbbbb);
  assert.deepEqual(gpu.validationErrors, []);
});

test('Large 182 MB storage buffer: 2D workgroup chunking (>65535 groups) & maxStorageBufferBindingSize slicing', () => {
  // Case A: High-limit GPU (256 MiB storage binding, 256 MiB maxBufferSize)
  const gpuHigh = createStrictAliasMockGpu({
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
  });
  const resHigh = new PassAliasResolver(gpuHigh.device);
  const encHigh = gpuHigh.device.createCommandEncoder();

  const giantSize = 182452224; // exact Chrome Iter 10 size!
  const giantBuf = gpuHigh.device.createBuffer({
    size: giantSize,
    usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
  });
  const bgl = gpuHigh.device.createBindGroupLayout({
    entries: [
      { binding: 3, visibility: 4, buffer: { type: 'storage' } },
      { binding: 4, visibility: 4, buffer: { type: 'storage' } },
    ],
  });
  const groups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 3, type: 'storage', buffer: giantBuf, offset: 0, size: giantSize, isWritableBuffer: true },
        { binding: 4, type: 'storage', buffer: giantBuf, offset: 0, size: giantSize, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];

  const planHigh = resHigh.resolvePassAliases(encHigh, groups);
  assert.ok(planHigh);
  assert.equal(planHigh.postPassMerges.length, 1);
  assert.equal(planHigh.postPassMerges[0].cur.size, 192 * 1024 * 1024, '1/4-step bucket uses 192 MiB not 256 MiB');

  const dHigh = resHigh.runPostPassMerges(encHigh, planHigh.postPassMerges);
  assert.equal(dHigh, 1);
  assert.equal(encHigh.passes.length, 1);
  assert.equal(encHigh.passes[0].dispatches[0].x, 65535);
  assert.equal(encHigh.passes[0].dispatches[0].y, 11);
  assert.equal(encHigh.passes[0].dispatches[0].z, 1);
  assert.deepEqual(gpuHigh.validationErrors, []);

  // Case B: Standard 128 MiB maxStorageBufferBindingSize device — runPostPassMerges must chunk!
  const gpu128 = createStrictAliasMockGpu({
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
  });
  const res128 = new PassAliasResolver(gpu128.device);
  const enc128 = gpu128.device.createCommandEncoder();

  const dst128 = gpu128.device.createBuffer({ size: giantSize, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  const cur128 = gpu128.device.createBuffer({ size: giantSize, usage: SCRATCH_BUFFER_USAGE });
  const base128 = gpu128.device.createBuffer({ size: giantSize, usage: SCRATCH_BUFFER_USAGE });

  const d128 = res128.runPostPassMerges(enc128, [
    { dst: dst128, dstOffset: 0, cur: cur128, base: base128, baseOffset: 0, byteSize: giantSize },
  ]);
  assert.equal(d128, 2, '174 MiB merge on 128 MiB limit device must split into 2 aligned chunks');
  assert.equal(enc128.passes[0].dispatches[0].bg0.entries[0].resource.offset, 0);
  assert.equal(enc128.passes[0].dispatches[0].bg0.entries[0].resource.size, 128 * 1024 * 1024);
  assert.equal(enc128.passes[0].dispatches[1].bg0.entries[0].resource.offset, 128 * 1024 * 1024);
  assert.equal(enc128.passes[0].dispatches[1].bg0.entries[0].resource.size, giantSize - 128 * 1024 * 1024);
  assert.deepEqual(gpu128.validationErrors, []);
});

// ============================================================================
// 5. Non-Overlapping Writable Ranges -> NO False Positive Aliasing
// ============================================================================

test('Non-overlapping writable storage ranges on the same buffer produce ZERO false positives', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const buf = gpu.device.createBuffer({ size: 4096, usage: BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST });
  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'storage' } },
      { binding: 1, visibility: 4, buffer: { type: 'storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
    ],
  });

  // Adjacent touching ranges [0..1024), [1024..2048), [2048..4096) — strictly non-overlapping!
  const disjointGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: buf, offset: 1024, size: 1024, isWritableBuffer: true },
        { binding: 2, type: 'storage', buffer: buf, offset: 2048, size: 2048, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];

  assert.equal(resolver.resolvePassAliases(enc, disjointGroups), null);
  assert.equal(enc.ops.length, 0);
  assert.deepEqual(validateFinalPassScope(disjointGroups, null), []);

  // Partial overlap: #0 [0..1024) and #1 [1024..2048) stay direct, ONLY #2 [512..1536) is twinned!
  const partialOverlap = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'storage', buffer: buf, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: buf, offset: 1024, size: 1024, isWritableBuffer: true },
        { binding: 2, type: 'storage', buffer: buf, offset: 512, size: 1024, isWritableBuffer: true },
      ],
    },
    null,
    null,
    null,
  ];
  const res = resolver.resolvePassAliases(enc, partialOverlap);
  assert.ok(res);
  assert.equal(res.postPassMerges.length, 1);
  assert.equal(res.remappedBindGroups[0].entries[0].resource.buffer, buf);
  assert.equal(res.remappedBindGroups[0].entries[1].resource.buffer, buf);
  assert.notEqual(res.remappedBindGroups[0].entries[2].resource.buffer, buf);
  assert.deepEqual(validateFinalPassScope(partialOverlap, res), []);
});

// ============================================================================
// 6. Texture Read + Write Aliasing (TextureBinding | Storage(write-only))
// ============================================================================

test('Texture Read + Write Aliasing (1280x720 rgba8unorm): copyTextureToTexture to pooled scratch texture', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const tex = gpu.device.createTexture({
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    mipLevelCount: 2,
    usage: TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING | TEX_COPY_SRC | TEX_COPY_DST,
  });
  const sampledView = tex.createView({ format: 'rgba8unorm', dimension: '2d', baseMipLevel: 0, mipLevelCount: 2 });
  const storageView = tex.createView({ format: 'rgba8unorm', dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 });

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: 4, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });

  const activeGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'texture',
          texture: tex,
          textureId: 42,
          resource: sampledView,
          viewDesc: { format: 'rgba8unorm', dimension: '2d', baseMipLevel: 0, mipLevelCount: 2 },
          textureMeta: { width: 1280, height: 720, depthOrArrayLayers: 1, mipLevelCount: 2, format: 'rgba8unorm', dimension: '2d' },
          isSampledTexture: true,
        },
        {
          binding: 1,
          type: 'storage-texture',
          texture: tex,
          textureId: 42,
          resource: storageView,
          viewDesc: { format: 'rgba8unorm', dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 },
          textureMeta: { width: 1280, height: 720, depthOrArrayLayers: 1, mipLevelCount: 2, format: 'rgba8unorm', dimension: '2d' },
          isWritableTexture: true,
        },
      ],
    },
    null,
    null,
    null,
  ];

  const res = resolver.resolvePassAliases(enc, activeGroups);
  assert.ok(res);
  assert.equal(res.postPassMerges.length, 0);
  assert.ok(res.remappedBindGroups[0]);

  const texCopies = enc.ops.filter((o) => o.op === 'copyTextureToTexture');
  assert.equal(texCopies.length, 2, 'must copy both mip 0 (1280x720) and mip 1 (640x360)');
  assert.deepEqual(texCopies[0].copySize, { width: 1280, height: 720, depthOrArrayLayers: 1 });
  assert.deepEqual(texCopies[1].copySize, { width: 640, height: 360, depthOrArrayLayers: 1 });

  const scratchTex = texCopies[0].dst.texture;
  assert.equal(scratchTex.usage, SCRATCH_TEXTURE_USAGE);
  assert.equal(scratchTex.width, 1280);
  assert.equal(scratchTex.height, 720);
  assert.equal(scratchTex.format, 'rgba8unorm');

  // Binding 0 swapped to scratchTex view; binding 1 stays direct on original storageView!
  const remappedView = res.remappedBindGroups[0].entries[0].resource;
  assert.equal(remappedView.texture, scratchTex);
  assert.equal(remappedView.baseMipLevel, 0);
  assert.equal(remappedView.mipLevelCount, 2);
  assert.equal(res.remappedBindGroups[0].entries[1].resource, storageView);

  assert.deepEqual(gpu.validationErrors, []);
  assert.deepEqual(validateFinalPassScope(activeGroups, res), []);

  // Disjoint mip levels (mip 0 sampled, mip 1 storage write-only) -> NO false positive!
  const enc2 = gpu.device.createCommandEncoder();
  const disjointMipGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'texture',
          texture: tex,
          resource: tex.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
          viewDesc: { baseMipLevel: 0, mipLevelCount: 1 },
          isSampledTexture: true,
        },
        {
          binding: 1,
          type: 'storage-texture',
          texture: tex,
          resource: tex.createView({ baseMipLevel: 1, mipLevelCount: 1 }),
          viewDesc: { baseMipLevel: 1, mipLevelCount: 1 },
          isWritableTexture: true,
        },
      ],
    },
    null,
    null,
    null,
  ];
  assert.equal(resolver.resolvePassAliases(enc2, disjointMipGroups), null);
  assert.equal(enc2.ops.length, 0);
});

test('Texture aliasing guardrails: uncopyable formats / missing COPY_SRC / dual writable textures handled safely', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();
  const bgl = gpu.device.createBindGroupLayout({ entries: [] });

  const texNoCopySrc = gpu.device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING, // missing COPY_SRC
  });
  const res1 = resolver.resolvePassAliases(enc, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, texture: texNoCopySrc, resource: texNoCopySrc.createView(), isSampledTexture: true },
        { binding: 1, texture: texNoCopySrc, resource: texNoCopySrc.createView(), isWritableTexture: true },
      ],
    },
  ]);
  assert.equal(res1, null);
  assert.equal(resolver.getStats().unfixableTexCopySrc, 1);

  const texDualWrite = gpu.device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });
  const dualGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, texture: texDualWrite, resource: texDualWrite.createView(), isWritableTexture: true },
        { binding: 1, texture: texDualWrite, resource: texDualWrite.createView(), isWritableTexture: true },
      ],
    },
  ];
  const res2 = resolver.resolvePassAliases(enc, dualGroups);
  assert.ok(res2 && res2.remappedBindGroups[0], 'dual writable rgba8unorm storage texture is now resolved via scratch storage texture');
  assert.equal(resolver.getStats().rwTexAliases, 1);
  assert.deepEqual(validateFinalPassScope(dualGroups, res2), []);
  assert.deepEqual(gpu.validationErrors, []);

  // Truly unfixable dual-writable texture (e.g. multisampled sampleCount: 4) still handled safely.
  const texDualMs = gpu.device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    sampleCount: 4,
    usage: TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });
  const res3 = resolver.resolvePassAliases(enc, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, texture: texDualMs, resource: texDualMs.createView(), isWritableTexture: true },
        { binding: 1, texture: texDualMs, resource: texDualMs.createView(), isWritableTexture: true },
      ],
    },
  ]);
  assert.equal(res3, null);
  assert.equal(resolver.getStats().unfixableTexWriters, 1);
  assert.deepEqual(gpu.validationErrors, []);
});

test('Chrome Iter 11 regression: Depth32FloatStencil8 dummy/twin view in Float compute slot preserved verbatim on playgta6-pass-alias-bg-g0', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device);
  const enc = gpu.device.createCommandEncoder();

  const sharedBuf = gpu.device.createBuffer({
    size: 1024,
    usage: BUF_UNIFORM | BUF_STORAGE | BUF_COPY_SRC | BUF_COPY_DST,
  });
  const d32s8Tex = gpu.device.createTexture({
    size: { width: 128, height: 128, depthOrArrayLayers: 1 },
    format: 'depth32float-stencil8',
    usage: TEX_TEXTURE_BINDING | TEX_COPY_SRC,
  });
  const rawStencilView = d32s8Tex.createView({ aspect: 'stencil-only', dimension: '2d' });
  const dummyFloatTex = gpu.device.createTexture({
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING,
  });
  const dummyFloatView = dummyFloatTex.createView({ dimension: '2d' });
  const twinFloatTex = gpu.device.createTexture({
    size: { width: 128, height: 128, depthOrArrayLayers: 1 },
    format: 'r32float',
    usage: TEX_TEXTURE_BINDING,
  });
  const twinFloatView = twinFloatTex.createView({ dimension: '2d' });

  const bgl = gpu.device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 1, visibility: 4, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } },
      { binding: 2, visibility: 4, buffer: { type: 'storage' } },
    ],
  });

  // Case A: binding 1 fell back to dummy rgba8unorm view (`boundResource`) while `resource` still holds
  // the raw Depth32FloatStencil8 stencil-only (Uint) view saved for auto-layout remapping!
  const dummyGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          kind: 'uniform',
          buffer: sharedBuf,
          offset: 0,
          size: 256,
          resource: { buffer: sharedBuf, offset: 0, size: 256 },
          boundResource: { buffer: sharedBuf, offset: 0, size: 256 },
          isReadOnlyBuffer: true,
          isWritableBuffer: false,
        },
        {
          binding: 1,
          kind: 'texture',
          resource: rawStencilView,
          boundResource: dummyFloatView,
          entryUsedDummy: true,
          isDummy: false,
          planeTextureId: 77,
          textureObj: d32s8Tex,
          texture: null,
          textureId: 0,
          viewDesc: { aspect: 'stencil-only' },
          isSampledTexture: false,
          isWritableTexture: false,
        },
        {
          binding: 2,
          kind: 'storage',
          buffer: sharedBuf,
          offset: 256,
          size: 768,
          resource: { buffer: sharedBuf, offset: 256, size: 768 },
          boundResource: { buffer: sharedBuf, offset: 256, size: 768 },
          isReadOnlyBuffer: false,
          isWritableBuffer: true,
        },
      ],
    },
    null,
    null,
    null,
  ];

  const resDummy = resolver.resolvePassAliases(enc, dummyGroups);
  assert.ok(resDummy && resDummy.remappedBindGroups[0], 'group 0 must rebuild for buffer alias');
  assert.equal(resDummy.remappedBindGroups[0].label, 'playgta6-pass-alias-bg-g0');
  assert.equal(
    resDummy.remappedBindGroups[0].entries[1].resource,
    dummyFloatView,
    'non-aliased binding 1 must preserve valid dummy boundResource, NEVER raw Depth32FloatStencil8 Uint view'
  );
  assert.deepEqual(gpu.validationErrors, []);

  // Case B: binding 1 uses a depth twin (`r32float`) — must preserve twinView verbatim with 0 texture copies!
  const enc2 = gpu.device.createCommandEncoder();
  const twinGroups = [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        dummyGroups[0].entries[0],
        {
          binding: 1,
          kind: 'texture',
          resource: twinFloatView,
          boundResource: twinFloatView,
          entryUsedDummy: false,
          isDummy: false,
          isTwinView: true,
          planeTextureId: 77,
          textureObj: d32s8Tex,
          texture: null,
          textureId: 0,
          viewDesc: { aspect: 'depth-only' },
          isSampledTexture: false,
          isWritableTexture: false,
        },
        dummyGroups[0].entries[2],
      ],
    },
    null,
    null,
    null,
  ];

  const resTwin = resolver.resolvePassAliases(enc2, twinGroups);
  assert.ok(resTwin && resTwin.remappedBindGroups[0]);
  assert.equal(
    resTwin.remappedBindGroups[0].entries[1].resource,
    twinFloatView,
    'rebuilt bind group must preserve r32float depth twin view verbatim'
  );
  assert.equal(enc2.ops.filter((o) => o.op === 'copyTextureToTexture').length, 0);
  assert.deepEqual(gpu.validationErrors, []);

  // Case C: numeric textureId=0 on dummy/v1 entries must NEVER false-collide (`0 === 0`),
  // and depth/stencil aspect views must NEVER trigger a depth/stencil scratch texture copy!
  const enc3 = gpu.device.createCommandEncoder();
  const writableColorTex = gpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });
  const resZeroId = resolver.resolvePassAliases(enc3, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          kind: 'texture',
          texture: null,
          textureId: 0,
          resource: dummyFloatView,
          boundResource: dummyFloatView,
          entryUsedDummy: true,
          isSampledTexture: false,
          isWritableTexture: false,
        },
        {
          binding: 1,
          kind: 'storage-texture',
          texture: writableColorTex,
          textureId: 0,
          resource: writableColorTex.createView(),
          boundResource: writableColorTex.createView(),
          isSampledTexture: false,
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.equal(resZeroId, null, 'textureId=0 must never false-alias with another textureId=0 entry');

  const enc4 = gpu.device.createCommandEncoder();
  const depthBefore = resolver.getStats().unfixableTexDepth;
  const resDepth = resolver.resolvePassAliases(enc4, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        {
          binding: 0,
          type: 'texture',
          texture: d32s8Tex,
          textureId: 88,
          resource: rawStencilView,
          boundResource: rawStencilView,
          viewDesc: { aspect: 'stencil-only', dimension: '2d' },
          isSampledTexture: true,
        },
        {
          binding: 1,
          type: 'storage-texture',
          texture: d32s8Tex,
          textureId: 88,
          resource: d32s8Tex.createView({ aspect: 'depth-only', dimension: '2d' }),
          isWritableTexture: true,
        },
      ],
    },
  ]);
  assert.equal(resDepth, null, 'depth32float-stencil8 texture must never be scratch-copied');
  assert.equal(resolver.getStats().unfixableTexDepth, depthBefore + 1);
  assert.equal(enc4.ops.filter((o) => o.op === 'copyTextureToTexture').length, 0);
  assert.deepEqual(gpu.validationErrors, []);
});

// ============================================================================
// 7. Pool Reuse, 2x Upsized Reuse, LRU Eviction, Device Lost & Destroy
// ============================================================================

test('Pool reuse, 2x upsized reuse, and soft-cap LRU + idle-age eviction in endFrame()', () => {
  const gpu = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu.device, {
    bufferSoftBudgetBytes: 2048,
    textureSoftBudgetBytes: 8192,
    idleFrames: 3,
  });

  const bgl = gpu.device.createBindGroupLayout({ entries: [] });
  const bufA = gpu.device.createBuffer({ size: 4096, usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_SRC });
  const bufB = gpu.device.createBuffer({ size: 4096, usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_SRC });

  const makeRoAlias = (buf, size) => [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'read-only-storage', buffer: buf, offset: 0, size, isReadOnlyBuffer: true },
        { binding: 1, type: 'storage', buffer: buf, offset: 0, size, isWritableBuffer: true },
      ],
    },
  ];

  // Pass 1: 2048 B -> creates 2048 B scratch buffer (miss)
  const enc1 = gpu.device.createCommandEncoder();
  const r1 = resolver.resolvePassAliases(enc1, makeRoAlias(bufA, 2048));
  const scratch2k = r1.remappedBindGroups[0].entries[0].resource.buffer;
  assert.equal(scratch2k.size, 2048);
  assert.equal(resolver.getStats().bufferPool.misses, 1);

  // Pass 2: 1280 B -> 2x upsized hit reuses the idle 2048 B buffer (2048 <= 1280 * 2)!
  const enc2 = gpu.device.createCommandEncoder();
  const r2 = resolver.resolvePassAliases(enc2, makeRoAlias(bufA, 1280));
  assert.equal(r2.remappedBindGroups[0].entries[0].resource.buffer, scratch2k, '2x upsized reuse must hit');
  assert.equal(resolver.getStats().bufferPool.upsizedHits, 1);
  assert.equal(resolver.getStats().bufferPool.liveCount, 1);

  // Pass 3: TWO distinct buffers aliased in the SAME pass (2048 B + 1024 B = 3072 B > 2048 B soft budget!)
  const enc3 = gpu.device.createCommandEncoder();
  const r3 = resolver.resolvePassAliases(enc3, [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, type: 'read-only-storage', buffer: bufA, offset: 0, size: 2048, isReadOnlyBuffer: true },
        { binding: 1, type: 'storage', buffer: bufA, offset: 0, size: 2048, isWritableBuffer: true },
        { binding: 2, type: 'read-only-storage', buffer: bufB, offset: 0, size: 1024, isReadOnlyBuffer: true },
        { binding: 3, type: 'storage', buffer: bufB, offset: 0, size: 1024, isWritableBuffer: true },
      ],
    },
  ]);
  assert.ok(r3);
  const scratch1k = r3.remappedBindGroups[0].entries[2].resource.buffer;
  assert.equal(scratch1k.size, 1024);
  assert.equal(resolver.getStats().bufferPool.liveBytes, 3072);

  // endFrame() trims oldest LRU entry (`scratch2k` was used before `scratch1k`) down to <= 2048 B!
  resolver.endFrame();
  assert.equal(scratch2k.destroyed, true, 'LRU buffer exceeding soft budget must be evicted');
  assert.equal(scratch2k.destroyCalls, 1);
  assert.equal(scratch1k.destroyed, false, 'more recently used 1 KiB buffer stays resident');
  assert.equal(resolver.getStats().bufferPool.liveBytes, 1024);
  assert.equal(resolver.getStats().bufferPool.evictions, 1);

  // Advance idleFrames (frameCount is now 1; frame 2 has age=2 < 3, frame 3 has age=3 >= 3 -> evicted!)
  resolver.endFrame();
  assert.equal(scratch1k.destroyed, false);
  resolver.endFrame();
  assert.equal(scratch1k.destroyed, true, 'idle buffer evicted after idleFrames');
  assert.equal(resolver.getStats().bufferPool.liveCount, 0);

  // Texture pool reuse + soft-budget LRU eviction (budget = 8192 B):
  // Create two 32x32 rgba8unorm textures (4096 B each) + one 64x32 rgba8unorm (8192 B).
  const tex1 = gpu.device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });
  const tex2 = gpu.device.createTexture({
    size: { width: 64, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });
  const makeTexAlias = (t) => [
    {
      groupIndex: 0,
      layout: bgl,
      entries: [
        { binding: 0, texture: t, resource: t.createView(), isSampledTexture: true },
        { binding: 1, texture: t, resource: t.createView(), isWritableTexture: true },
      ],
    },
  ];

  const encT1 = gpu.device.createCommandEncoder();
  const rt1 = resolver.resolvePassAliases(encT1, makeTexAlias(tex1));
  const scratchTex1 = rt1.remappedBindGroups[0].entries[0].resource.texture;
  // Re-run tex1 -> pool hit!
  const encT1b = gpu.device.createCommandEncoder();
  const rt1b = resolver.resolvePassAliases(encT1b, makeTexAlias(tex1));
  assert.equal(rt1b.remappedBindGroups[0].entries[0].resource.texture, scratchTex1);
  assert.equal(resolver.getStats().texturePool.hits, 1);

  // Alias tex2 (8192 B) -> liveTextureBytes = 4096 + 8192 = 12288 > 8192 soft budget!
  const encT2 = gpu.device.createCommandEncoder();
  const rt2 = resolver.resolvePassAliases(encT2, makeTexAlias(tex2));
  const scratchTex2 = rt2.remappedBindGroups[0].entries[0].resource.texture;
  assert.equal(resolver.getStats().texturePool.liveBytes, 12288);

  resolver.endFrame();
  assert.equal(scratchTex1.destroyed, true, 'older scratch texture evicted by soft budget');
  assert.equal(scratchTex2.destroyed, false, 'newer 8 KiB scratch texture stays within 8 KiB budget');
  assert.equal(resolver.getStats().texturePool.liveBytes, 8192);

  assert.deepEqual(gpu.validationErrors, []);
});

test('onDeviceLost(), setDevice(), and idempotent destroy() with zero double-destroy', () => {
  const gpu1 = createStrictAliasMockGpu();
  const resolver = new PassAliasResolver(gpu1.device);
  const enc1 = gpu1.device.createCommandEncoder();

  const bgl1 = gpu1.device.createBindGroupLayout({ entries: [] });
  const buf1 = gpu1.device.createBuffer({ size: 1024, usage: BUF_STORAGE | BUF_COPY_SRC });
  const tex1 = gpu1.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_TEXTURE_BINDING | TEX_STORAGE_BINDING | TEX_COPY_SRC,
  });

  const res1 = resolver.resolvePassAliases(enc1, [
    {
      groupIndex: 0,
      layout: bgl1,
      entries: [
        { binding: 0, type: 'storage', buffer: buf1, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: buf1, offset: 0, size: 1024, isWritableBuffer: true },
        { binding: 2, texture: tex1, resource: tex1.createView(), isSampledTexture: true },
        { binding: 3, texture: tex1, resource: tex1.createView(), isWritableTexture: true },
      ],
    },
  ]);
  assert.ok(res1);
  resolver.runPostPassMerges(enc1, res1.postPassMerges);

  const cur1 = res1.postPassMerges[0].cur;
  const base1 = res1.postPassMerges[0].base;
  const scratchTex1 = res1.remappedBindGroups[0].entries[2].resource.texture;

  // Trigger device loss — everything destroyed once and cleared!
  resolver.onDeviceLost();
  assert.equal(cur1.destroyed, true);
  assert.equal(cur1.destroyCalls, 1);
  assert.equal(base1.destroyed, true);
  assert.equal(base1.destroyCalls, 1);
  assert.equal(scratchTex1.destroyed, true);
  assert.equal(scratchTex1.destroyCalls, 1);
  assert.equal(resolver.getStats().bufferPool.liveCount, 0);
  assert.equal(resolver.getStats().texturePool.liveCount, 0);

  // Calling onDeviceLost() again does NOT double-destroy!
  resolver.onDeviceLost();
  assert.equal(cur1.destroyCalls, 1);
  assert.equal(base1.destroyCalls, 1);
  assert.equal(scratchTex1.destroyCalls, 1);

  // Attach new device via setDevice() — resolver works cleanly again!
  const gpu2 = createStrictAliasMockGpu();
  resolver.setDevice(gpu2.device);
  const enc2 = gpu2.device.createCommandEncoder();
  const bgl2 = gpu2.device.createBindGroupLayout({ entries: [] });
  const buf2 = gpu2.device.createBuffer({ size: 512, usage: BUF_STORAGE | BUF_COPY_SRC });
  const res2 = resolver.resolvePassAliases(enc2, [
    {
      groupIndex: 0,
      layout: bgl2,
      entries: [
        { binding: 0, type: 'storage', buffer: buf2, offset: 0, size: 512, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: buf2, offset: 0, size: 512, isWritableBuffer: true },
      ],
    },
  ]);
  assert.ok(res2);
  assert.equal(resolver.runPostPassMerges(enc2, res2.postPassMerges), 1);
  assert.equal(gpu2.createdPipelines.length, 1, 'merge pipeline recreated on new device');

  // Idempotent destroy()
  const cur2 = res2.postPassMerges[0].cur;
  resolver.destroy();
  resolver.destroy();
  assert.equal(cur2.destroyed, true);
  assert.equal(cur2.destroyCalls, 1);

  // Operations after destroy() safely no-op
  assert.equal(resolver.resolvePassAliases(enc2, []), null);
  assert.equal(resolver.runPostPassMerges(enc2, res2.postPassMerges), 0);
  resolver.endFrame();

  assert.deepEqual(gpu1.validationErrors, []);
  assert.deepEqual(gpu2.validationErrors, []);
});

// ============================================================================
// 8. Classic Web Worker VM Double-Load Idempotency & CommonJS Dual Compatibility
// ============================================================================

test('Classic Web Worker VM (importScripts) double-load idempotency & Node CommonJS dual compatibility', () => {
  const src = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/wgpu_pass_alias_resolver.js'), 'utf8');
  assert.equal(/\bexport\s+(default|const|function|class)\b/.test(src), false, 'zero ES module export syntax');
  assert.equal(/\bimport\s+/.test(src), false, 'zero ES module import syntax');

  const sandbox = {
    Map,
    Set,
    WeakMap,
    Uint8Array,
    Uint16Array,
    Math,
    Number,
    Array,
    Object,
    console,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (rel) => {
    const filePath = path.join(REPO_ROOT, 'web/workers', rel);
    vm.runInContext(fs.readFileSync(filePath, 'utf8'), ctx, { filename: filePath });
  };
  const ctx = vm.createContext(sandbox);

  // Load twice via importScripts — must be idempotent with zero redeclaration errors.
  sandbox.importScripts('./wgpu_pass_alias_resolver.js');
  const firstExport = sandbox.PlayGta6WgpuPassAliasResolver;
  assert.ok(firstExport && typeof firstExport.PassAliasResolver === 'function');
  assert.equal(firstExport.DEFAULT_BUFFER_SOFT_BUDGET_BYTES, DEFAULT_BUFFER_SOFT_BUDGET_BYTES);
  assert.equal(firstExport.DEFAULT_TEXTURE_SOFT_BUDGET_BYTES, DEFAULT_TEXTURE_SOFT_BUDGET_BYTES);

  sandbox.importScripts('./wgpu_pass_alias_resolver.js');
  assert.equal(
    sandbox.PlayGta6WgpuPassAliasResolver,
    firstExport,
    'double-load must return identical frozen export'
  );

  // Verify class instantiated inside Worker VM runs cleanly
  const gpu = createStrictAliasMockGpu();
  const workerResolver = new firstExport.PassAliasResolver(gpu.device);
  assert.equal(workerResolver.resolvePassAliases(gpu.device.createCommandEncoder(), [null, null, null, null]), null);
  workerResolver.destroy();
});
