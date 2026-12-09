
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use naga::StorageFormat;

use crate::binding_pack::BindingPackStats;
use crate::convert::{ShaderStage, format_shader_hash};
use crate::ir_opt::IrOptStats;
use crate::pack::write_json_string;
use crate::wave_emul::WaveEmulMode;

/// Default minimum number of `vec4<u32>` slots in a statically-sized uniform CBV (`cb0`, `cb1`, ...).
/// Tightly sized to `1` (`16` bytes) so small Xbox Series CBVs (e.g. 48 B / 96 B) are never
/// over-declared as 256 B uniform blocks in WebGPU.
pub const DEFAULT_MIN_CBV_VEC4_COUNT: u32 = 1;

/// Minimum number of `vec4<u32>` slots (`256` bytes) emitted for a CBV that uses a dynamic/unknown
/// `soffset` where no upper bound is statically known.
pub const DEFAULT_DYNAMIC_CBV_VEC4_COUNT: u32 = 16;

/// Upper bound on `vec4<u32>` slots in a single CBV (1024 * 16B = 16 KiB, within WebGPU 64 KiB baseline).
pub const MAX_CBV_VEC4_COUNT: u32 = 1024;

/// Maximum inter-stage location count under WebGPU baseline limits.
pub(super) const MAX_WEBGPU_LOCATIONS: u8 = 16;

/// Legacy modulo count and maximum user inter-stage output count, reserving one
/// slot under `MAX_WEBGPU_LOCATIONS` for built-ins (`MAX_MESH_ATTRIBUTES = 15`).
/// Mesh/PS retain locations `0..=14`. A VS with spare capacity may additionally
/// preserve the real PARAM15 value at location 15, within the same output count.
pub(super) const MAX_INTER_STAGE_LOCATIONS: u8 = MAX_WEBGPU_LOCATIONS - 1;

/// Maximum color attachment count under WebGPU baseline limits.
pub(super) const MAX_WEBGPU_MRTS: u8 = 8;

/// WebGPU texture format enum code for `rgba8unorm` (`pso::WgpuTextureFormat::Rgba8Unorm`,
/// `docs/gpu_commands.md` / `runtime/gpu/stage_reflection.h`).
pub const WGPU_STORAGE_FORMAT_RGBA8_UNORM: u8 = 22;

/// Binding number offset applied to v3-sidecar-eligible fragment-stage bindings in `@group(0)` so
/// independently translated vertex (`0..127`) and fragment (`128..`) stages never collide on the
/// same `@group(0) @binding(N)` with different descriptor-table sources during `join_pipeline_layout`.
/// Runtime-owned `RT_ARENA` (`@group(3) @binding(16..21)`) and mesh output (`@group(3) @binding(0)`)
/// live in `@group(3)`, so `@group(0) @binding(128..)` has zero conflicts and clears real vertex
/// stages allocating up to `@binding(80)`.
pub(super) const FRAGMENT_REFLECTED_BINDING_OFFSET: u32 = 128;

/// First extra binding index (`cb1`, `tex1`, `samp1`, `sbuf*`, `uav_tex*`) for unreflected
/// fragment stages, kept disjoint from vertex extra bindings (`3..15`) so `layout:'auto'`
/// never hits a vertex-vs-fragment binding type mismatch (e.g. buffer vs texture at `@binding(4)`).
pub(super) const FRAGMENT_EXTRA_BINDING_BASE: u32 = 16;

/// Returns `true` iff `f` can be emitted directly as a WGSL `Literal::F32` without
/// risking Naga decimal rounding overflow past `f32::MAX` (which Chrome/Dawn Tint
/// rejects as unrepresentable), losing `-0.0`, or emitting subnormals / NaN / Inf.
///
/// Naga prints `f32::MAX` (`0x7f7fffff`, `3.4028234663852886e38`) rounded up to
/// `340282350000000000000000000000000000000f` (`3.4028235e38 > f32::MAX`), which
/// Tint rejects. Any finite float with `|f| >= 3.4e38` (including `f32::MAX`,
/// `-f32::MAX`, `0x7f7ffffe`, etc.) routes through `pg6_u32_bits_to_float(bits)`
/// for an exact IEEE-754 bitcast that Tint accepts unconditionally.
#[inline]
pub(super) fn is_safe_wgsl_f32_literal(f: f32) -> bool {
    f.to_bits() == 0 || (f.is_finite() && f.is_normal() && f.abs() < 3.4e38_f32)
}

/// Pack-key XOR salt for mesh shaders translated to WebGPU compute (`"MSCS"`, matching
/// `runtime/gpu/state_bridge.h` `bridge::kMeshComputeKeySalt`).
pub const MESH_COMPUTE_KEY_SALT: u64 = 0x4d53_4353_0000_0000;

/// Compute the WGPK v1 / sidecar pack key of a mesh stage's compute translation
/// (`ms_key ^ MESH_COMPUTE_KEY_SALT`, matching `bridge::mesh_compute_pack_key`).
#[inline]
pub const fn mesh_compute_pack_key(mesh_stage_key: u64) -> u64 {
    mesh_stage_key ^ MESH_COMPUTE_KEY_SALT
}

/// Maximum vertices per mesh workgroup supported by the runtime contract (`state_bridge.h`).
pub const MAX_MESH_VERTICES: u32 = 256;

/// Maximum triangle primitives per mesh workgroup supported by the runtime contract (`state_bridge.h`).
pub const MAX_MESH_PRIMITIVES: u32 = 256;

/// Maximum per-vertex `vec4<f32>` attribute locations after `SV_Position` (`bridge::kMaxMeshAttributes`).
pub const MAX_MESH_ATTRIBUTES: u32 = 15;

/// Runtime-owned bind group reserved for the mesh output buffer (`bridge::kMeshOutputGroup`).
pub const MESH_OUTPUT_GROUP: u32 = 3;

/// Per-group output record layout for a mesh stage translated to compute (`state_bridge.h`
/// `bridge::MeshOutputLayout`, `stage_reflection.cpp` `"mesh_output"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshOutputLayout {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub vertex_words: u32,
    pub root_len_phase: bool, // `binding_pack::decode_root_view_phase`; JSON only when true
}

impl MeshOutputLayout {
    /// Validate bounds matching `bridge::valid_mesh_output_layout` (`state_bridge.cpp`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.max_vertices >= 1
            && self.max_vertices <= MAX_MESH_VERTICES
            && self.max_primitives >= 1
            && self.max_primitives <= MAX_MESH_PRIMITIVES
            && self.vertex_words >= 4
            && self.vertex_words.is_multiple_of(4)
            && self.vertex_words <= 4 + 4 * MAX_MESH_ATTRIBUTES
    }

    /// Total `u32` words in one mesh group's output record (`bridge::mesh_group_record_words`).
    #[inline]
    pub const fn group_record_words(self) -> u32 {
        4 + self.max_vertices * self.vertex_words + self.max_primitives * 3
    }

    /// Word offset of the triangle index table within a group record (`INDEX_BASE`).
    #[inline]
    pub const fn index_base_words(self) -> u32 {
        4 + self.max_vertices * self.vertex_words
    }

    /// Number of `vec4<f32>` attribute locations carried after `SV_Position` (`0..=15`).
    #[inline]
    pub const fn attribute_count(self) -> u32 {
        if self.vertex_words >= 4 {
            (self.vertex_words - 4) / 4
        } else {
            0
        }
    }
}

/// Write a `MeshOutputLayout` as compact JSON matching `stage_reflection.cpp` `"mesh_output"`.
pub(crate) fn write_mesh_output_json(out: &mut String, layout: MeshOutputLayout) {
    let phase = if layout.root_len_phase { ", \"root_len_phase\": true" } else { "" };
    let _ = write!(
        out,
        "{{\"max_vertices\": {}, \"max_primitives\": {}, \"vertex_words\": {}{phase}}}",
        layout.max_vertices, layout.max_primitives, layout.vertex_words
    );
}

/// Stage override option for [`translate_rdna2_to_wgsl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rdna2StageOverride {
    #[default]
    Auto,
    Vertex,
    Pixel,
    Compute,
    Mesh,
}

impl Rdna2StageOverride {
    /// Parse a CLI stage flag value (`auto`, `vertex`, `pixel`, `fragment`, `compute`, `mesh`).
    pub fn parse_str(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vertex" | "vs" => Ok(Self::Vertex),
            "pixel" | "fragment" | "ps" | "fs" => Ok(Self::Pixel),
            "compute" | "cs" => Ok(Self::Compute),
            "mesh" | "ms" => Ok(Self::Mesh),
            other => Err(format!(
                "invalid --stage value '{other}' (expected 'auto', 'vertex', 'pixel', 'compute', or 'mesh')"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Vertex => "vertex",
            Self::Pixel => "pixel",
            Self::Compute => "compute",
            Self::Mesh => "mesh",
        }
    }
}

impl fmt::Display for Rdna2StageOverride {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Default compute workgroup dimensions (`@workgroup_size(64, 1, 1)`).
pub const DEFAULT_COMPUTE_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];

/// LDS workgroup shared memory size in 32-bit dwords (`4096 * 4 = 16 KiB`).
pub(super) const LDS_WORKGROUP_DWORDS: u32 = 4096;

/// Mask applied to LDS dword indices (`4095 = 0x0FFF`) so workgroup memory accesses never trap.
pub(super) const LDS_WORKGROUP_INDEX_MASK: u32 = LDS_WORKGROUP_DWORDS - 1;

/// One vertex input element entry parsed from an Xbox Series `FSSM` VS metadata table
/// (`vs_rec + 0x54 + 0x24`, 5 bytes/entry, count at `vs_rec + 0x54 + 0xc4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FssmVertexInput {
    /// DXBC `ISG1` input signature register index (`rec[1]`).
    pub semantic_reg: u8,
    /// 4-bit active component bitmask (`rec[2]`, e.g. `0x7` = xyz, `0xf` = xyzw, `0x3` = xy).
    pub mask: u8,
    /// Starting VGPR populated by the driver-generated fetch shader (`rec[3]`, e.g. `4`, `8`, `12`).
    pub base_vgpr: u8,
    /// Highest active component index `0..=3` (`rec[4]`).
    pub max_comp: u8,
}

/// Inter-stage parameter semantic mapping entry extracted from Xbox Series `FSSM` stage metadata
/// (used for `OSG1` <-> `ISG1` / `SPI_PS_INPUT_CNTL` `@location` remapping).
///
/// * On a vertex stage (`vs_outputs`): maps `OSG1` `semantic_reg` -> `exp param<location>`.
/// * On a fragment stage (`ps_inputs`): maps `ISG1` `semantic_reg` -> `v_interp attr<location>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct WgslStageParamInfo {
    pub semantic_reg: u8,
    pub location: u32,
    pub mask: Option<u8>,
}

/// Parsed Xbox Series `FSSM` stage metadata (from a `.meta` sidecar or embedded native blob).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FssmStageMetadata {
    /// FSSM VS fetch-shader input assignments (`s_swappc_b64`).
    pub vs_inputs: Vec<FssmVertexInput>,
    /// FSSM VS output parameter semantic map (`OSG1` `semantic_reg` -> `exp param<location>`).
    pub vs_outputs: Vec<WgslStageParamInfo>,
    /// FSSM PS input parameter semantic map (`ISG1` `semantic_reg` -> `v_interp attr<location>`).
    pub ps_inputs: Vec<WgslStageParamInfo>,
    /// Optional GFX10.3 `SPI_PS_INPUT_ENA` hardware register mask parsed from `ps_rec + 0x188`
    /// (`ext + 0x134`), defining the exact input VGPR packing order for PS built-ins.
    pub ps_input_ena: Option<u32>,
    /// GFX10.3 `COMPUTE_PGM_RSRC2` of the compute record (`cs_rec + 0x54 + 0x24`): the user-data
    /// SGPR count and the `TGID_*_EN` / `TG_SIZE_EN` system SGPRs the hardware seeds after it.
    pub cs_pgm_rsrc2: Option<u32>,
    /// `COMPUTE_NUM_THREAD_X/Y/Z` of the compute record (`cs_rec + 0x54 + 0x28..0x34`).
    pub cs_num_threads: Option<[u32; 3]>,
    /// Mesh-stage threads per workgroup from FSSM slot `0x48` (`ext + 0x44c & 0xFFFF`),
    /// clamped to `1..=MAX_MESH_VERTICES` (ignoring `0`).
    pub ms_num_threads: Option<u32>,
    /// Mesh-stage max output vertices from FSSM slot `0x48` (`ext + 0x448 & 0xFFFF`),
    /// clamped to `1..=MAX_MESH_VERTICES` (ignoring `0`).
    pub ms_max_vertices: Option<u32>,
    /// Mesh-stage max output primitives from FSSM slot `0x48` (`(ext + 0x448) >> 16`),
    /// clamped to `1..=MAX_MESH_PRIMITIVES` (ignoring `0`).
    pub ms_max_primitives: Option<u32>,
}

/// Parse an Xbox Series `FSSM` (`version == 0x101`) metadata blob into [`FssmStageMetadata`].
///
/// Strictly bounds-checked and panic-free on arbitrary, truncated, or non-FSSM inputs; returns
/// `None` if the bytes do not form a valid `FSSM` v0x101 container.
pub fn parse_fssm_stage_metadata(bytes: &[u8]) -> Option<FssmStageMetadata> {
    const FSSM_HEADER: usize = 0x10;
    const FSSM_VERSION: u32 = 0x101;
    const FSSM_GRAPHICS_SLOTS: u64 = 6;
    const FSSM_ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const FSSM_RECORD_BYTES: usize = 0x54;
    const FSSM_MAX_TABLE_ENTRIES: usize = 32;

    let read_u32 = |buf: &[u8], off: usize| -> Option<u32> {
        let slice = buf.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let read_u64 = |buf: &[u8], off: usize| -> Option<u64> {
        let slice = buf.get(off..off.checked_add(8)?)?;
        Some(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    };

    if bytes.len() < FSSM_HEADER + 0x68 || bytes.get(0..4)? != b"FSSM" {
        return None;
    }
    if read_u32(bytes, 4)? != FSSM_VERSION {
        return None;
    }
    let pl = bytes.get(FSSM_HEADER..)?;
    if read_u64(bytes, 8)? != pl.len() as u64 {
        return None;
    }
    if read_u64(pl, 0)? != FSSM_GRAPHICS_SLOTS {
        return None;
    }

    let mut meta = FssmStageMetadata::default();
    let parse_stage_outputs = |ext: usize, out: &mut Vec<WgslStageParamInfo>| {
        if let Some(cnt_off) = ext.checked_add(0x188)
            && let Some(out_cnt_raw) = read_u32(pl, cnt_off)
        {
            let out_cnt = (out_cnt_raw as usize).min(FSSM_MAX_TABLE_ENTRIES);
            if let Some(table_start) = ext.checked_add(0xc8)
                && let Some(table_end) = table_start.checked_add(out_cnt * 6)
                && let Some(table) = pl.get(table_start..table_end)
            {
                for chunk in table.chunks_exact(6) {
                    if chunk[0] == 0 {
                        continue;
                    }
                    out.push(WgslStageParamInfo {
                        semantic_reg: chunk[1],
                        location: u32::from(chunk[2]),
                        mask: None,
                    });
                }
            }
        }
    };

    // VS slot at pl + 0x28
    let vs_rec_u64 = read_u64(pl, 0x28)?;
    if vs_rec_u64 != FSSM_ABSENT
        && let Ok(vs_rec) = usize::try_from(vs_rec_u64)
        && let Some(ext) = vs_rec.checked_add(FSSM_RECORD_BYTES)
    {
        if let Some(in_cnt_off) = ext.checked_add(0xc4)
            && let Some(in_cnt_raw) = read_u32(pl, in_cnt_off)
        {
            let in_cnt = (in_cnt_raw as usize).min(FSSM_MAX_TABLE_ENTRIES);
            if let Some(table_start) = ext.checked_add(0x24)
                && let Some(table_end) = table_start.checked_add(in_cnt * 5)
                && let Some(table) = pl.get(table_start..table_end)
            {
                for chunk in table.chunks_exact(5) {
                    let mask = chunk[2] & 0x0F;
                    if chunk[0] == 0 && mask == 0 {
                        continue;
                    }
                    meta.vs_inputs.push(FssmVertexInput {
                        semantic_reg: chunk[1],
                        mask,
                        base_vgpr: chunk[3],
                        max_comp: chunk[4].min(3),
                    });
                }
            }
        }
        parse_stage_outputs(ext, &mut meta.vs_outputs);
    }

    // PS slot at pl + 0x30
    let ps_rec_u64 = read_u64(pl, 0x30)?;
    if ps_rec_u64 != FSSM_ABSENT
        && let Ok(ps_rec) = usize::try_from(ps_rec_u64)
        && let Some(ext) = ps_rec.checked_add(FSSM_RECORD_BYTES)
    {
        if let Some(in_cnt_off) = ext.checked_add(0x124)
            && let Some(in_cnt_raw) = read_u32(pl, in_cnt_off)
        {
            let in_cnt = (in_cnt_raw as usize).min(FSSM_MAX_TABLE_ENTRIES);
            if let Some(table_start) = ext.checked_add(0x24)
                && let Some(table_end) = table_start.checked_add(in_cnt * 8)
                && let Some(table) = pl.get(table_start..table_end)
            {
                for chunk in table.chunks_exact(8) {
                    if chunk[0] == 0 {
                        continue;
                    }
                    meta.ps_inputs.push(WgslStageParamInfo {
                        semantic_reg: chunk[1],
                        location: u32::from(chunk[3]),
                        mask: Some(chunk[2] & 0x0F),
                    });
                }
            }
        }
        if let Some(ena_off) = ext.checked_add(0x134)
            && let Some(ena) = read_u32(pl, ena_off)
            && ena != 0
        {
            meta.ps_input_ena = Some(ena);
        }
    }

    // Mesh slot at pl + 0x48
    let ms_rec_u64 = read_u64(pl, 0x48)?;
    if ms_rec_u64 != FSSM_ABSENT
        && let Ok(ms_rec) = usize::try_from(ms_rec_u64)
        && let Some(ext) = ms_rec.checked_add(FSSM_RECORD_BYTES)
    {
        if vs_rec_u64 == FSSM_ABSENT {
            parse_stage_outputs(ext, &mut meta.vs_outputs);
        }
        if let Some(off) = ext.checked_add(0x448)
            && let Some(packed) = read_u32(pl, off)
        {
            let max_verts = packed & 0xFFFF;
            if max_verts != 0 {
                meta.ms_max_vertices = Some(max_verts.min(MAX_MESH_VERTICES));
            }
            let max_prims = packed >> 16;
            if max_prims != 0 {
                meta.ms_max_primitives = Some(max_prims.min(MAX_MESH_PRIMITIVES));
            }
        }
        if let Some(off) = ext.checked_add(0x44c)
            && let Some(word) = read_u32(pl, off)
        {
            let threads = word & 0xFFFF;
            if threads != 0 {
                meta.ms_num_threads = Some(threads.min(MAX_MESH_VERTICES));
            }
        }
    }

    // Compute slot at pl + 0x60
    if let Some(cs_rec_u64) = read_u64(pl, 0x60)
        && cs_rec_u64 != FSSM_ABSENT
        && let Ok(cs_rec) = usize::try_from(cs_rec_u64)
        && let Some(ext) = cs_rec.checked_add(FSSM_RECORD_BYTES)
        && let Some(rsrc2) = read_u32(pl, ext.checked_add(0x24)?)
    {
        meta.cs_pgm_rsrc2 = Some(rsrc2);
        let threads = [
            read_u32(pl, ext.checked_add(0x28)?),
            read_u32(pl, ext.checked_add(0x2c)?),
            read_u32(pl, ext.checked_add(0x30)?),
        ];
        if let [Some(x), Some(y), Some(z)] = threads {
            meta.cs_num_threads = Some([x, y, z]);
        }
    }

    Some(meta)
}

/// Scalar output component type of a fragment MRT color target (`@location(N)` in `PsOut`),
/// matching the D3D12 `DXGI_FORMAT` / RDNA2 `SPI_SHADER_COL_FORMAT` base type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum MrtOutputType {
    /// Floating-point / normalized render target (`vec4<f32>`).
    #[default]
    Float,
    /// Unsigned integer render target (`vec4<u32>`, e.g. `R16Uint`/`R32Uint`/`RG32Uint`/`RGBA32Uint`).
    Uint,
    /// Signed integer render target (`vec4<i32>`, e.g. `R16Sint`/`R32Sint`/`RG32Sint`/`RGBA32Sint`).
    Sint,
}

/// Map a public `DXGI_FORMAT` numeric code (as recorded in `manifest.json` `pipelines[].rtv_formats`)
/// to its WebGPU fragment output [`MrtOutputType`].
///
/// Returns `None` for `DXGI_FORMAT_UNKNOWN` (`0`).
#[inline]
pub const fn dxgi_format_mrt_output_type(dxgi_format: u32) -> Option<MrtOutputType> {
    match dxgi_format {
        0 => None,
        // DXGI_FORMAT_*_UINT (public D3D12/DXGI enum values)
        3   // R32G32B32A32_UINT
        | 7 // R32G32B32_UINT
        | 12 // R16G16B16A16_UINT
        | 17 // R32G32_UINT
        | 25 // R10G10B10A2_UINT
        | 30 // R8G8B8A8_UINT
        | 36 // R16G16_UINT
        | 42 // R32_UINT
        | 50 // R8G8_UINT
        | 57 // R16_UINT
        | 62 // R8_UINT
        => Some(MrtOutputType::Uint),
        // DXGI_FORMAT_*_SINT (public D3D12/DXGI enum values)
        4   // R32G32B32A32_SINT
        | 8 // R32G32B32_SINT
        | 14 // R16G16B16A16_SINT
        | 18 // R32G32_SINT
        | 32 // R8G8B8A8_SINT
        | 38 // R16G16_SINT
        | 43 // R32_SINT
        | 52 // R8G8_SINT
        | 59 // R16_SINT
        | 64 // R8_SINT
        => Some(MrtOutputType::Sint),
        _ => Some(MrtOutputType::Float),
    }
}

/// Options controlling RDNA2 -> WGSL translation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2TranslateOptions {
    /// Pipeline stage selection (`Auto` infers from `EXP`/`VINTRP`/memory instructions).
    pub stage: Rdna2StageOverride,
    /// Optional explicit WGSL entry-point name (defaults to `vs_main`/`fs_main`/`cs_main`).
    pub entry_point: Option<String>,
    /// Minimum number of `vec4<u32>` entries emitted when `cb0` uniform buffer is needed.
    pub min_cbv_vec4_count: u32,
    /// Workgroup size `(X, Y, Z)` for `ShaderStage::Compute` (defaults to `[64, 1, 1]`).
    pub workgroup_size: [u32; 3],
    /// Optional base SGPR index for seeding `(wg_id.x, wg_id.y, wg_id.z)` in compute shaders.
    /// When `None`, defaults to `s0`/`s1`/`s2` for SGPRs read before being written.
    pub workgroup_id_sgpr_base: Option<u8>,
    /// Preserve per-attribute RDNA2 `v_interp_*` interpolation qualifiers (`@interpolate(flat)`,
    /// `linear`, `centroid`) on `FragIn` `vec4<f32>` inputs.
    ///
    /// Defaults to `false` for WebGPU `CreateRenderPipeline` compatibility: RDNA2 vertex shaders
    /// carry no interpolation metadata, so independently translated `VsOut` (and mesh draw VS)
    /// always emits default `perspective, center` interpolation. Emitting non-default `@interpolate`
    /// on `FragIn` causes Dawn/Tint to reject the VS↔PS pipeline interface.
    pub preserve_fragment_interpolation: bool,
    /// Optional parsed Xbox Series `FSSM` stage metadata (from a `.meta` sidecar) supplying exact
    /// `s_swappc_b64` vertex fetch VGPR assignments and inter-stage `OSG1`/`ISG1` semantic maps.
    pub fssm_meta: Option<FssmStageMetadata>,
    /// Wave lowering mode for RDNA2 cross-lane operations (`#2178`).
    ///
    /// Defaults to [`WaveEmulMode::WorkgroupLds`] so baseline WebGPU adapters without the
    /// optional `subgroups` feature remain 100% supported.
    pub wave_emul_mode: WaveEmulMode,
    /// Optional per-MRT fragment output component types (`mrt_index -> Float/Uint/Sint`), inferred
    /// from `manifest.json` `pipelines[].rtv_formats` or DXIL `OSG1` (`#2340`, Refs `#663`).
    /// Any MRT absent from this map defaults to [`MrtOutputType::Float`].
    pub ps_mrt_types: BTreeMap<u8, MrtOutputType>,
    /// Component types (`Uint`/`Sint`) of integer SRV textures keyed by their descriptor-table
    /// source `(user_sgpr, table_byte_offset)`, from the runtime's sample-type hints
    /// (`pack-rdna2 --sample-type-hints`, Refs `#663`). Such a texture is declared `texture_*<u32>` /
    /// `<i32>`; its samples / gathers become point-filtered `textureLoad`s. Depth / compare and
    /// sampled cube textures, and absent keys, stay `f32`.
    pub tex_component_types: BTreeMap<(u32, u32), MrtOutputType>,
    /// Component types (`Uint`/`Sint`) of integer SRV textures keyed by non-table binding source
    /// (such as `CbvIndexedResourceHeap`, `Cbv2IndexedResourceHeap`, or `ResourceHeap`), matched
    /// canonically alongside [`Self::tex_component_types`] by `pack-rdna2 --sample-type-hints`.
    pub tex_component_types_by_source: BTreeMap<WgslBindingSource, MrtOutputType>,
    /// Explicit [`naga::StorageFormat`] overrides for write-only storage texture UAVs keyed by
    /// their descriptor-table source `(user_sgpr, table_byte_offset)`, from the runtime's
    /// storage-format hints (`pack-rdna2 --storage-format-hints`). Absent keys default to
    /// [`naga::StorageFormat::Rgba8Unorm`].
    pub storage_tex_formats: BTreeMap<(u32, u32), StorageFormat>,
    /// Explicit [`naga::StorageFormat`] overrides for non-table storage texture UAVs (`--storage-format-hints`).
    pub storage_tex_formats_by_source: BTreeMap<WgslBindingSource, StorageFormat>,
    /// Translator-side SRV component-mapping swizzle overrides (`pack-rdna2 --swizzle-hints`).
    pub srv_swizzles: super::srv_swizzle::SrvSwizzleOverrides,
    /// Additional zero-initialized `@location(N)` `vec4<f32>` inter-stage outputs to emit on
    /// `VsOut` when a paired fragment shader reads an unwritten param (`#2340`, Refs `#663`).
    pub extra_vs_output_params: BTreeSet<u8>,
    /// Reject compute shaders whose `s_barrier`s cannot be proven to sit in workgroup-uniform
    /// control flow. When `false` (default), unproven `s_barrier`s are skipped as before and
    /// counted in [`Rdna2WgslOutput::barriers_dropped`].
    pub strict_barrier_uniformity: bool,
    /// When `true` and translating a procedural (`@builtin(vertex_index)`, no per-vertex buffer
    /// attributes) `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` vertex shader, wrap it into a 6-vertex
    /// 2-triangle quad expansion entry point and set [`Rdna2WgslOutput::rect_list_expanded`].
    pub expand_rect_list: bool,
    /// Browser packs: drop runtime-array index clamps Tint's robustness repeats (`ir_opt::tint_robust_clamps`).
    pub tint_robust_indexing: bool,
    pub bisect: crate::ir_opt::ShaderBisectOptions,
}

impl Default for Rdna2TranslateOptions {
    fn default() -> Self {
        Self {
            stage: Rdna2StageOverride::Auto,
            entry_point: None,
            min_cbv_vec4_count: DEFAULT_MIN_CBV_VEC4_COUNT,
            workgroup_size: DEFAULT_COMPUTE_WORKGROUP_SIZE,
            workgroup_id_sgpr_base: None,
            preserve_fragment_interpolation: false,
            fssm_meta: None,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            ps_mrt_types: BTreeMap::new(),
            tex_component_types: BTreeMap::new(),
            tex_component_types_by_source: BTreeMap::new(),
            storage_tex_formats: BTreeMap::new(),
            storage_tex_formats_by_source: BTreeMap::new(),
            srv_swizzles: super::srv_swizzle::SrvSwizzleOverrides::default(),
            extra_vs_output_params: BTreeSet::new(),
            strict_barrier_uniformity: false,
            expand_rect_list: false,
            tint_robust_indexing: false,
            bisect: crate::ir_opt::ShaderBisectOptions::default(),
        }
    }
}

/// Maximum descriptor-window size for per-lane bindless heap reflection (`stage_reflection.h`
/// `kMaxLaneIndexedWindow`, `stage_reflection_sidecar.py` `MAX_LANE_INDEXED_WINDOW`).
pub const MAX_LANE_INDEXED_WINDOW: u32 = 256;

/// Conservative default descriptor-window size when a per-lane VGPR heap index has no statically
/// inferable bitmask/clamp upper bound (strictly within `1..=MAX_LANE_INDEXED_WINDOW`).
pub const DEFAULT_LANE_INDEXED_WINDOW: u32 = 64;

/// Constant-buffer origin holding a 32-bit bindless descriptor-heap index dword
/// (`cbv_indexed_resource_heap` / `cbv_indexed_sampler_heap`, G62 / #482 / #1383).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CbvRefSource {
    /// 64-bit Root CBV GPU VA starting at `user_sgpr`.
    RootDescriptor { user_sgpr: u32 },
    /// CBV V# in a CBV_SRV_UAV descriptor table at `user_sgpr` + `table_byte_offset` (multiple of 32).
    Table {
        user_sgpr: u32,
        table_byte_offset: u32,
    },
    /// Root constants starting at `user_sgpr`.
    RootConstants { user_sgpr: u32 },
}

/// Optional root-constant-indexed byte offset added inside a CBV struct array or byte-addressed CBV
/// (`#663`, `#2419`):
/// - When `stride` is a positive multiple of 4 (e.g. `336`), the effective byte offset is
///   `byte_offset + root_const(user_sgpr) * stride`.
/// - When `stride == 1`, the root constant is a byte offset masked down to dword alignment:
///   `byte_offset + (root_const(user_sgpr) & !3)` (matching RDNA2 `s_and_b32 sRC, sRC, -4`
///   feeding `s_buffer_load_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CbvRootIndexOffset {
    /// Console user-data SGPR carrying the 32-bit root-constant index or byte offset.
    pub user_sgpr: u32,
    /// Element stride in bytes: either `1` (dword-masked byte offset) or a positive multiple of 4
    /// (e.g. `336`).
    pub stride: u32,
}

impl CbvRootIndexOffset {
    /// Whether `stride` is valid under the shared sidecar/runtime ABI: `1` (dword-masked byte
    /// offset) or a positive multiple of 4 (`stride % 4 == 0`).
    #[inline]
    pub const fn is_valid_stride(stride: u32) -> bool {
        stride == 1 || (stride > 0 && stride % 4 == 0)
    }
}

/// Constant-buffer 32-bit dword origin (`(dword_at(cbv, eff_byte_offset) >> bit_offset) & mask`),
/// used as the optional `window_base` of [`LaneIndexedHeapSource`] (G62 / S63 / #482 / #1394)
/// and as the outer CBV descriptor of a 2-level `cbv_index_offset` indirection (#663 / #2419).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CbvDwordSource {
    pub cbv: CbvRefSource,
    pub byte_offset: u32,
    pub bit_offset: u32,
    pub mask: u32,
    pub index_offset: Option<CbvRootIndexOffset>,
}

impl CbvDwordSource {
    /// Whether `(byte_offset, bit_offset, mask, index_offset)` satisfy the shared sidecar/runtime
    /// ABI (`byte_offset % 4 == 0`, `bit_offset < 32`, `mask != 0`, valid optional `index_offset`).
    #[inline]
    pub const fn is_valid_dword_fields(
        byte_offset: u32,
        bit_offset: u32,
        mask: u32,
        index_offset: Option<CbvRootIndexOffset>,
    ) -> bool {
        byte_offset % 4 == 0
            && bit_offset < 32
            && mask != 0
            && match index_offset {
                Some(io) => CbvRootIndexOffset::is_valid_stride(io.stride),
                None => true,
            }
    }

    /// Whether this CBV dword descriptor and `stride` satisfy the shared 2-level
    /// `cbv_index_offset` ABI (#663, #2419): dword-aligned `byte_offset`, `bit_offset < 32`,
    /// non-zero `mask`, valid `stride` (`1` or positive multiple of 4), 32-byte-aligned table CBV
    /// offset when `cbv` is a descriptor table, and valid optional root-constant `index_offset`
    /// (strictly max depth 1 — no recursion).
    #[inline]
    pub const fn is_valid_cbv_index_offset(self, stride: u32) -> bool {
        Self::is_valid_dword_fields(
            self.byte_offset,
            self.bit_offset,
            self.mask,
            self.index_offset,
        ) && CbvRootIndexOffset::is_valid_stride(stride)
            && match self.cbv {
                CbvRefSource::Table {
                    table_byte_offset, ..
                } => table_byte_offset % 32 == 0,
                CbvRefSource::RootDescriptor { .. } | CbvRefSource::RootConstants { .. } => true,
            }
    }

    /// Write this outer CBV dword descriptor and `stride` as a `"cbv_index_offset"` JSON object
    /// (`{"cbv": ..., "byte_offset": ..., ...}`), matching `runtime/gpu/stage_reflection.cpp`
    /// and `tools/stage_reflection_sidecar.py`.
    pub fn write_cbv_index_offset_json(self, out: &mut String, stride: u32) {
        out.push_str("{\"cbv\": ");
        write_cbv_ref_json(out, self.cbv);
        let _ = write!(out, ", \"byte_offset\": {}", self.byte_offset);
        if self.bit_offset != 0 {
            let _ = write!(out, ", \"bit_offset\": {}", self.bit_offset);
        }
        if self.mask != u32::MAX {
            let _ = write!(out, ", \"mask\": {}", self.mask);
        }
        let _ = write!(out, ", \"stride\": {stride}");
        if let Some(idx_off) = self.index_offset {
            let _ = write!(
                out,
                ", \"index_offset\": {{\"user_sgpr\": {}, \"stride\": {}}}",
                idx_off.user_sgpr, idx_off.stride
            );
        }
        out.push('}');
    }
}

/// SM 6.6 CB-indexed descriptor-heap binding origin (`#482` / `#1383` / `#663`).
///
/// The runtime computes the 32-bit wrapping heap byte offset as
/// `((dword_at(cbv, eff_byte_offset) >> bit_offset) & mask) * eff_stride`
/// where `eff_byte_offset` is:
/// - `byte_offset` when `index_offset` is `None`,
/// - `byte_offset + (root_const(user_sgpr) & !3)` when `index_offset.stride == 1`,
/// - `byte_offset + root_const(user_sgpr) * index_offset.stride` when `index_offset.stride % 4 == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CbvIndexedHeapSource {
    pub cbv: CbvRefSource,
    pub byte_offset: u32,
    pub shift: u32,
    pub bit_offset: u32,
    pub mask: u32,
    pub stride: u32,
    pub index_offset: Option<CbvRootIndexOffset>,
}

/// SM 6.6 per-lane (VGPR / `v_readfirstlane_b32` waterfall) descriptor-heap binding origin
/// (`lane_indexed_resource_heap` / `lane_indexed_sampler_heap`, G62 / S63 / #482 / #1394).
///
/// Element `k` of the window (`0 <= k < max_count`) is the descriptor at byte offset
/// `(window_base + k) << shift` of the bound heap (`window_base = 0` when `None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LaneIndexedHeapSource {
    pub max_count: u32,
    pub shift: u32,
    pub stride: u32,
    pub window_base: Option<CbvDwordSource>,
}

/// Origin of a reflected binding in console user-data SGPRs or static samplers
/// (`runtime/gpu/stage_reflection.h` / `tools/stage_reflection_sidecar.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WgslBindingSource {
    /// Descriptor loaded from a descriptor table whose 32-bit pointer lives in `user_sgpr`
    /// (s8+ for graphics, s4+ for compute) at `table_byte_offset` bytes into the table.
    Table {
        user_sgpr: u32,
        table_byte_offset: u32,
    },
    /// Root constants starting at `user_sgpr`.
    RootConstants { user_sgpr: u32 },
    /// Root CBV/SRV/UAV descriptor (64-bit GPU VA) starting at `user_sgpr`, with optional
    /// v2 `table_byte_offset` (multiple of 32) when the user SGPR is a 32-bit descriptor-table
    /// pointer loading a specific table slot (#482 / #1471).
    RootDescriptor {
        user_sgpr: u32,
        table_byte_offset: Option<u32>,
    },
    /// Inline static sampler S# materialized directly in SGPRs (0-based index in stage order;
    /// fallback when any of the 4 S# descriptor words is not statically known).
    StaticSampler { index: u32 },
    /// Inline GFX10 S# sampler whose 4 descriptor dwords are statically known constants (#482 / #950).
    InlineSampler { sdwords: [u32; 4] },
    /// SM 6.6 `SamplerDescriptorHeap[index]` (`SAMPLER_HEAP_DIRECTLY_INDEXED`, 0x800):
    /// 16-byte S# loaded from heap base in `base_user_sgpr` at byte offset derived from `index_user_sgpr`.
    SamplerHeap {
        base_user_sgpr: u32,
        stride: u32,
        index_user_sgpr: u32,
        index_shift: u32,
    },
    /// SM 6.6 `ResourceDescriptorHeap[index]` (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`, 0x400):
    /// V#/T# loaded from heap base in `base_user_sgpr` at byte offset derived from `index_user_sgpr`.
    ResourceHeap {
        base_user_sgpr: u32,
        stride: u32,
        index_user_sgpr: u32,
        index_shift: u32,
    },
    /// SM 6.6 `ResourceDescriptorHeap[cb[byte_offset]]` (G62 / #482 / #1383).
    CbvIndexedResourceHeap(CbvIndexedHeapSource),
    /// SM 6.6 `SamplerDescriptorHeap[cb[byte_offset]]` (G62 / #482 / #1383).
    CbvIndexedSamplerHeap(CbvIndexedHeapSource),
    /// SM 6.6 2-level CBV-to-CBV indexed `ResourceDescriptorHeap` (`cbv_index_offset`, #663, #2419).
    /// Mutually exclusive with `heap.index_offset`; strictly max depth 1.
    Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// SM 6.6 2-level CBV-to-CBV indexed `SamplerDescriptorHeap` (`cbv_index_offset`, #663, #2419).
    /// Mutually exclusive with `heap.index_offset`; strictly max depth 1.
    Cbv2IndexedSamplerHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// SM 6.6 `ResourceDescriptorHeap[NonUniformResourceIndex(i)]` (G62 / S63 / #482 / #1394).
    LaneIndexedResourceHeap(LaneIndexedHeapSource),
    /// SM 6.6 `SamplerDescriptorHeap[NonUniformResourceIndex(i)]` (G62 / S63 / #482 / #1394).
    LaneIndexedSamplerHeap(LaneIndexedHeapSource),
    /// SM 6.6 per-lane `ResourceDescriptorHeap` whose `window_base` uses 2-level CBV-to-CBV
    /// indirection (`cbv_index_offset`, #663, #2419).
    LaneIndexedResourceHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// SM 6.6 per-lane `SamplerDescriptorHeap` whose `window_base` uses 2-level CBV-to-CBV
    /// indirection (`cbv_index_offset`, #663, #2419).
    LaneIndexedSamplerHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// Runtime-managed read-only buffer compaction arena (`@group(3) @binding(5)` `pg6_ro_pack`).
    RoPack,
    /// Runtime-managed over-limit storage-texture spill arena (`@group(3) @binding(6)` `pg6_st_spill`).
    StSpill,
    /// `{"index_chain": ...}` JSON of a per-draw heap offset chain (`index_chain.rs`, #2419 N4).
    IndexChain(&'static str),
}

/// Reflected vertex input attribute fetched by a vertex stage (`stage_reflection.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslVertexInputInfo {
    pub location: u32,
    pub vb_slot: u32,
    pub byte_offset: u32,
    pub components: u8,
    pub component_type: &'static str,
    pub fetch_format: Option<&'static str>,
    /// `true` for unlinked Xbox Series `FSSM` `s_swappc_b64` attributes that join positionally
    /// against `D3D12_INPUT_ELEMENT_DESC[location]` instead of matching by guessed `(vb_slot, byte_offset)`.
    pub positional: bool,
}

/// Explicit WebGPU `@group(group) @binding(binding)` resource declaration emitted in a
/// translated WGSL module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslBindingInfo {
    pub group: u32,
    pub binding: u32,
    pub kind: &'static str,
    pub name: String,
    /// Texture view dimension (`"2d"`, `"2d-array"`, etc.) for texture/storage-texture bindings.
    pub view_dimension: Option<&'static str>,
    /// WebGPU texture format enum code for storage textures (e.g. `22` = `rgba8unorm`).
    pub storage_format: Option<u8>,
    /// Minimum WebGPU uniform buffer binding size in bytes (`Some(N * 16)` for `"uniform"`
    /// bindings, `None` for non-buffer bindings such as textures and samplers).
    pub min_binding_size_bytes: Option<u32>,
    /// Highest `vec4` index statically read from this uniform CBV (`Some(max_vec4_index)` for
    /// `"uniform"` bindings, `None` for non-buffer bindings).
    pub highest_vec4_offset: Option<u32>,
    /// Descriptor origin in console user-data SGPRs or static samplers when statically known.
    pub source: Option<WgslBindingSource>,
    /// Sanitized diagnostic reason tag explaining why `source` is `None` (emitted as
    /// `{"unresolved": "<reason>"}` in v3 reflection sidecars, `None` when `source.is_some()`).
    pub unresolved_reason: Option<&'static str>,
    /// WebGPU texture sample type (`"depth"` / `"uint"` / `"sint"`) of a depth or integer sampled
    /// texture; `None` for `f32` textures and non-texture bindings (Refs `#2419`, `#663`).
    pub sample_type: Option<&'static str>,
}

pub(super) fn write_cbv_ref_json(out: &mut String, cbv: CbvRefSource) {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true}}"
            );
        }
        CbvRefSource::Table {
            user_sgpr,
            table_byte_offset,
        } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"table_byte_offset\": {table_byte_offset}}}"
            );
        }
        CbvRefSource::RootConstants { user_sgpr } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"root_constants\": true}}"
            );
        }
    }
}

/// Write a JSON array of [`WgslBindingInfo`] entries with the given leading indentation.
pub(crate) fn write_wgsl_bindings_json(
    out: &mut String,
    bindings: &[WgslBindingInfo],
    indent: &str,
) {
    if bindings.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, b) in bindings.iter().enumerate() {
        let _ = write!(
            out,
            "{indent}  {{\"group\": {}, \"binding\": {}, \"kind\": ",
            b.group, b.binding
        );
        write_json_string(out, b.kind);
        out.push_str(", \"name\": ");
        write_json_string(out, &b.name);
        if let Some(dim) = b.view_dimension {
            out.push_str(", \"view_dimension\": ");
            write_json_string(out, dim);
        }
        if let Some(st) = b.sample_type {
            out.push_str(", \"sample_type\": ");
            write_json_string(out, st);
        }
        if let Some(fmt) = b.storage_format {
            let _ = write!(out, ", \"storage_format\": {fmt}");
        }
        if let Some(min_bytes) = b.min_binding_size_bytes {
            let _ = write!(out, ", \"min_binding_size_bytes\": {min_bytes}");
        }
        if let Some(highest_vec4) = b.highest_vec4_offset {
            let _ = write!(out, ", \"highest_vec4_offset\": {highest_vec4}");
        }
        if let Some(src) = b.source {
            out.push_str(", \"source\": ");
            match src {
                WgslBindingSource::Table {
                    user_sgpr,
                    table_byte_offset,
                } => {
                    let _ = write!(
                        out,
                        "{{\"user_sgpr\": {user_sgpr}, \"table_byte_offset\": {table_byte_offset}}}"
                    );
                }
                WgslBindingSource::RootConstants { user_sgpr } => {
                    let _ = write!(
                        out,
                        "{{\"user_sgpr\": {user_sgpr}, \"root_constants\": true}}"
                    );
                }
                WgslBindingSource::RootDescriptor {
                    user_sgpr,
                    table_byte_offset,
                } => {
                    if let Some(off) = table_byte_offset {
                        let _ = write!(
                            out,
                            "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true, \"table_byte_offset\": {off}}}"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true}}"
                        );
                    }
                }
                WgslBindingSource::StaticSampler { index } => {
                    let _ = write!(out, "{{\"static_sampler\": {index}}}");
                }
                WgslBindingSource::InlineSampler { sdwords } => {
                    let _ = write!(
                        out,
                        "{{\"inline_sampler\": {{\"sdwords\": [{}, {}, {}, {}]}}}}",
                        sdwords[0], sdwords[1], sdwords[2], sdwords[3]
                    );
                }
                WgslBindingSource::SamplerHeap {
                    base_user_sgpr,
                    stride,
                    index_user_sgpr,
                    index_shift,
                } => {
                    let _ = write!(
                        out,
                        "{{\"sampler_heap\": {{\"base_user_sgpr\": {base_user_sgpr}, \"stride\": {stride}, \"index\": {{\"user_sgpr\": {index_user_sgpr}, \"shift\": {index_shift}}}}}}}"
                    );
                }
                WgslBindingSource::ResourceHeap {
                    base_user_sgpr,
                    stride,
                    index_user_sgpr,
                    index_shift,
                } => {
                    let _ = write!(
                        out,
                        "{{\"resource_heap\": {{\"base_user_sgpr\": {base_user_sgpr}, \"stride\": {stride}, \"index\": {{\"user_sgpr\": {index_user_sgpr}, \"shift\": {index_shift}}}}}}}"
                    );
                }
                WgslBindingSource::CbvIndexedResourceHeap(h)
                | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
                    let key_name = if matches!(src, WgslBindingSource::CbvIndexedSamplerHeap(_)) {
                        "cbv_indexed_sampler_heap"
                    } else {
                        "cbv_indexed_resource_heap"
                    };
                    let _ = write!(out, "{{\"{key_name}\": {{\"cbv\": ");
                    write_cbv_ref_json(out, h.cbv);
                    let _ = write!(
                        out,
                        ", \"byte_offset\": {}, \"shift\": {}",
                        h.byte_offset, h.shift
                    );
                    if h.bit_offset != 0 {
                        let _ = write!(out, ", \"bit_offset\": {}", h.bit_offset);
                    }
                    if h.mask != u32::MAX {
                        let _ = write!(out, ", \"mask\": {}", h.mask);
                    }
                    if h.stride != 0 {
                        let _ = write!(out, ", \"stride\": {}", h.stride);
                    }
                    if let Some(idx_off) = h.index_offset {
                        let _ = write!(
                            out,
                            ", \"index_offset\": {{\"user_sgpr\": {}, \"stride\": {}}}",
                            idx_off.user_sgpr, idx_off.stride
                        );
                    }
                    out.push_str("}}");
                }
                WgslBindingSource::Cbv2IndexedResourceHeap {
                    heap: h,
                    cbv_index_offset,
                    cbv_index_stride,
                }
                | WgslBindingSource::Cbv2IndexedSamplerHeap {
                    heap: h,
                    cbv_index_offset,
                    cbv_index_stride,
                } => {
                    let key_name = if matches!(src, WgslBindingSource::Cbv2IndexedSamplerHeap { .. })
                    {
                        "cbv_indexed_sampler_heap"
                    } else {
                        "cbv_indexed_resource_heap"
                    };
                    let _ = write!(out, "{{\"{key_name}\": {{\"cbv\": ");
                    write_cbv_ref_json(out, h.cbv);
                    let _ = write!(
                        out,
                        ", \"byte_offset\": {}, \"shift\": {}",
                        h.byte_offset, h.shift
                    );
                    if h.bit_offset != 0 {
                        let _ = write!(out, ", \"bit_offset\": {}", h.bit_offset);
                    }
                    if h.mask != u32::MAX {
                        let _ = write!(out, ", \"mask\": {}", h.mask);
                    }
                    if h.stride != 0 {
                        let _ = write!(out, ", \"stride\": {}", h.stride);
                    }
                    out.push_str(", \"cbv_index_offset\": ");
                    cbv_index_offset.write_cbv_index_offset_json(out, cbv_index_stride);
                    out.push_str("}}");
                }
                WgslBindingSource::LaneIndexedResourceHeap(h)
                | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
                    let key_name = if matches!(src, WgslBindingSource::LaneIndexedSamplerHeap(_)) {
                        "lane_indexed_sampler_heap"
                    } else {
                        "lane_indexed_resource_heap"
                    };
                    let _ = write!(
                        out,
                        "{{\"{key_name}\": {{\"max_count\": {}, \"shift\": {}",
                        h.max_count, h.shift
                    );
                    if h.stride != 0 {
                        let _ = write!(out, ", \"stride\": {}", h.stride);
                    }
                    if let Some(base) = h.window_base {
                        out.push_str(", \"window_base\": {\"cbv\": ");
                        write_cbv_ref_json(out, base.cbv);
                        let _ = write!(out, ", \"byte_offset\": {}", base.byte_offset);
                        if base.bit_offset != 0 {
                            let _ = write!(out, ", \"bit_offset\": {}", base.bit_offset);
                        }
                        if base.mask != u32::MAX {
                            let _ = write!(out, ", \"mask\": {}", base.mask);
                        }
                        if let Some(idx_off) = base.index_offset {
                            let _ = write!(
                                out,
                                ", \"index_offset\": {{\"user_sgpr\": {}, \"stride\": {}}}",
                                idx_off.user_sgpr, idx_off.stride
                            );
                        }
                        out.push('}');
                    }
                    out.push_str("}}");
                }
                WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                    heap: h,
                    cbv_index_offset,
                    cbv_index_stride,
                }
                | WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                    heap: h,
                    cbv_index_offset,
                    cbv_index_stride,
                } => {
                    let key_name = if matches!(
                        src,
                        WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset { .. }
                    ) {
                        "lane_indexed_sampler_heap"
                    } else {
                        "lane_indexed_resource_heap"
                    };
                    let _ = write!(
                        out,
                        "{{\"{key_name}\": {{\"max_count\": {}, \"shift\": {}",
                        h.max_count, h.shift
                    );
                    if h.stride != 0 {
                        let _ = write!(out, ", \"stride\": {}", h.stride);
                    }
                    if let Some(base) = h.window_base {
                        out.push_str(", \"window_base\": {\"cbv\": ");
                        write_cbv_ref_json(out, base.cbv);
                        let _ = write!(out, ", \"byte_offset\": {}", base.byte_offset);
                        if base.bit_offset != 0 {
                            let _ = write!(out, ", \"bit_offset\": {}", base.bit_offset);
                        }
                        if base.mask != u32::MAX {
                            let _ = write!(out, ", \"mask\": {}", base.mask);
                        }
                        out.push_str(", \"cbv_index_offset\": ");
                        cbv_index_offset.write_cbv_index_offset_json(out, cbv_index_stride);
                        out.push('}');
                    }
                    out.push_str("}}");
                }
                WgslBindingSource::RoPack => {
                    out.push_str("{\"ro_pack\": true}");
                }
                WgslBindingSource::StSpill => {
                    out.push_str("{\"st_spill\": true}");
                }
                WgslBindingSource::IndexChain(json) => out.push_str(json),
            }
        } else if let Some(reason) = b.unresolved_reason
            && !reason.is_empty()
        {
            out.push_str(", \"unresolved_reason\": ");
            write_json_string(out, reason);
        }
        out.push('}');
        if i + 1 < bindings.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str(indent);
    out.push(']');
}

/// Write a JSON array of [`WgslVertexInputInfo`] entries with the given leading indentation.
pub(crate) fn write_wgsl_vertex_inputs_json(
    out: &mut String,
    inputs: &[WgslVertexInputInfo],
    indent: &str,
) {
    if inputs.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, v) in inputs.iter().enumerate() {
        let _ = write!(
            out,
            "{indent}  {{\"location\": {}, \"vb_slot\": {}, \"byte_offset\": {}, \"components\": {}, \"component_type\": ",
            v.location, v.vb_slot, v.byte_offset, v.components
        );
        write_json_string(out, v.component_type);
        if let Some(fmt) = v.fetch_format {
            out.push_str(", \"fetch_format\": ");
            write_json_string(out, fmt);
        }
        if v.positional {
            out.push_str(", \"positional\": true");
        }
        out.push('}');
        if i + 1 < inputs.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str(indent);
    out.push(']');
}

/// Write a JSON array of [`WgslStageParamInfo`] entries with the given leading indentation.
pub(crate) fn write_wgsl_stage_params_json(
    out: &mut String,
    params: &[WgslStageParamInfo],
    indent: &str,
) {
    if params.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, p) in params.iter().enumerate() {
        let _ = write!(
            out,
            "{indent}  {{\"semantic_reg\": {}, \"location\": {}",
            p.semantic_reg, p.location
        );
        if let Some(mask) = p.mask {
            let _ = write!(out, ", \"mask\": {mask}");
        }
        out.push('}');
        if i + 1 < params.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str(indent);
    out.push(']');
}

/// Summary of WebGPU bindings and stage I/O synthesized for a translated RDNA2 shader.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rdna2BindingSummary {
    pub has_cbv: bool,
    pub cbv_vec4_count: u32,
    pub has_texture_2d: bool,
    pub has_sampler: bool,
    pub has_storage_buffer: bool,
    pub has_storage_texture: bool,
    pub has_lds: bool,
    pub vertex_input_mode: String,
    pub fragment_input_locations: Vec<u32>,
    pub output_locations: Vec<u32>,
    pub exports_position: bool,
    pub exports_depth: bool,
}

/// Runtime-owned RT WGSL prelude contract version (`runtime/gpu/rt_bvh.h::kPreludeVersion`).
pub const RT_PRELUDE_VERSION: u32 = 1;

/// Result of translating an RDNA2 binary shader into validated WebGPU WGSL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2WgslOutput {
    pub wgsl: String,
    pub stage: ShaderStage,
    pub entry_point: String,
    pub hash_fnv1a64: u64,
    pub translated_op_count: usize,
    pub unsupported_op_count: usize,
    pub naga_validated: bool,
    pub bindings: Vec<WgslBindingInfo>,
    pub vertex_inputs: Vec<WgslVertexInputInfo>,
    /// Optional VS inter-stage output semantic mapping (`OSG1` `semantic_reg` -> `@location(N)`).
    pub vs_outputs: Vec<WgslStageParamInfo>,
    /// Optional PS inter-stage input semantic mapping (`ISG1` `semantic_reg` -> `@location(N)`).
    pub ps_inputs: Vec<WgslStageParamInfo>,
    pub mesh_output: Option<MeshOutputLayout>,
    pub rt_arena: bool,
    /// Reflected RT arena address sources (empty for non-RT stages).
    pub address_sources: Vec<crate::reflect::RtAddressSource>,
    /// Optional read-only buffer pack descriptor (`@group(3) @binding(5)` `pg6_ro_pack`).
    pub ro_pack: Option<crate::reflect::StageRoPack>,
    /// Optional storage-texture spill descriptor (`@group(3) @binding(6)` `pg6_st_spill`).
    pub st_spill: Option<crate::reflect::StageStSpill>,
    pub rt_prelude_version: Option<u32>,
    pub bvh_ops: u32,
    pub raw_address: bool,
    pub atomic64: bool,
    /// `true` when hardware WebGPU `subgroups` (`enable subgroups;`) operations were emitted.
    pub uses_subgroups: bool,
    /// `true` when this procedural `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` vertex shader was expanded
    /// from 3 vertices per rect into 6 vertices (2 triangles) per rect (`#663`).
    pub rect_list_expanded: bool,
    pub binding_summary: Rdna2BindingSummary,
    /// Fragment locations statically accessed after IR optimization, for manifest pair checks.
    /// Unlike the declared interface summary, this excludes unused or unreachable inputs.
    pub active_fragment_input_locations: Vec<u32>,
    pub binding_pack: BindingPackStats,
    pub ir_opt: IrOptStats,
    /// Branch-paired `s_barrier`s hoisted out of divergent `if`/`else` arms.
    pub barriers_split: usize,
    /// `s_barrier`s skipped because their control flow is not proven workgroup-uniform
    /// (always 0 with [`Rdna2TranslateOptions::strict_barrier_uniformity`]).
    pub barriers_dropped: usize,
}

impl Rdna2WgslOutput {
    /// Render a strictly sanitized deterministic JSON summary (zero host paths, zero raw bytes).
    pub fn to_json(&self) -> String {
        self.to_json_with_source(None)
    }

    /// Render a strictly sanitized deterministic JSON summary with an optional sanitized source basename.
    pub fn to_json_with_source(&self, source_name: Option<&str>) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"isa\": \"rdna2_gfx10_3\",\n");
        if let Some(src) = source_name {
            out.push_str("  \"source\": ");
            write_json_string(&mut out, src);
            out.push_str(",\n");
        }
        out.push_str("  \"hash_fnv1a64\": ");
        write_json_string(&mut out, &format_shader_hash(self.hash_fnv1a64));
        out.push_str(",\n");
        out.push_str("  \"stage\": ");
        write_json_string(&mut out, self.stage.as_str());
        out.push_str(",\n");
        out.push_str("  \"entry_point\": ");
        write_json_string(&mut out, &self.entry_point);
        out.push_str(",\n");
        let _ = writeln!(
            out,
            "  \"translated_op_count\": {},",
            self.translated_op_count
        );
        let _ = writeln!(
            out,
            "  \"unsupported_op_count\": {},",
            self.unsupported_op_count
        );
        let _ = writeln!(out, "  \"naga_validated\": {},", self.naga_validated);
        let _ = writeln!(out, "  \"wgsl_byte_len\": {},", self.wgsl.len());

        // Explicit WGSL @group/@binding map
        out.push_str("  \"bindings\": ");
        write_wgsl_bindings_json(&mut out, &self.bindings, "  ");
        out.push_str(",\n");

        if !self.vertex_inputs.is_empty() {
            out.push_str("  \"vertex_inputs\": ");
            write_wgsl_vertex_inputs_json(&mut out, &self.vertex_inputs, "  ");
            out.push_str(",\n");
        }
        if !self.vs_outputs.is_empty() {
            out.push_str("  \"vs_outputs\": ");
            write_wgsl_stage_params_json(&mut out, &self.vs_outputs, "  ");
            out.push_str(",\n");
        }
        if !self.ps_inputs.is_empty() {
            out.push_str("  \"ps_inputs\": ");
            write_wgsl_stage_params_json(&mut out, &self.ps_inputs, "  ");
            out.push_str(",\n");
        }

        if let Some(mesh_output) = self.mesh_output {
            out.push_str("  \"mesh_output\": ");
            write_mesh_output_json(&mut out, mesh_output);
            out.push_str(",\n");
        }
        if self.rt_arena {
            out.push_str("  \"rt_arena\": true,\n");
        }
        if !self.address_sources.is_empty() {
            out.push_str("  \"address_sources\": ");
            crate::reflect::write_address_sources_json(&mut out, &self.address_sources, "  ");
            out.push_str(",\n");
        }
        if let Some(ref rp) = self.ro_pack
            && !rp.entries.is_empty()
        {
            out.push_str("  \"ro_pack\": ");
            rp.write_json(&mut out, "  ");
            out.push_str(",\n");
        }
        if let Some(ref sp) = self.st_spill
            && !sp.entries.is_empty()
        {
            out.push_str("  \"st_spill\": ");
            sp.write_json(&mut out, "  ");
            out.push_str(",\n");
        }
        if let Some(ver) = self.rt_prelude_version {
            let _ = writeln!(out, "  \"rt_prelude_version\": {ver},");
        }
        if self.bvh_ops > 0 {
            let _ = writeln!(out, "  \"bvh_ops\": {},", self.bvh_ops);
        }
        if self.raw_address {
            out.push_str("  \"raw_address\": true,\n");
        }
        if self.atomic64 {
            out.push_str("  \"atomic64\": true,\n");
        }
        if self.uses_subgroups {
            out.push_str("  \"uses_subgroups\": true,\n");
        }
        if self.rect_list_expanded {
            out.push_str("  \"rect_list_expanded\": true,\n");
        }
        if !self.binding_pack.is_zero() {
            let bp = self.binding_pack;
            let _ = writeln!(
                out,
                "  \"binding_pack\": {{\"dead_bindings_pruned\": {}, \"duplicate_bindings_folded\": {}, \"cbv_merged_into_storage\": {}, \"uniform_promoted_to_storage\": {}}},",
                bp.dead_bindings_pruned,
                bp.duplicate_bindings_folded,
                bp.cbv_merged_into_storage,
                bp.uniform_promoted_to_storage
            );
        }
        if !self.ir_opt.is_zero() {
            let opt = self.ir_opt;
            let _ = writeln!(
                out,
                "  \"ir_opt\": {{\"bitcasts_cancelled\": {}, \"casts_folded\": {}, \"constants_folded\": {}, \"math_ops_folded\": {}, \"identities_simplified\": {}, \"strength_reductions\": {}, \"vector_extracts_folded\": {}, \"dead_branches_folded\": {}, \"locals_forwarded\": {}, \"cse_eliminated\": {}, \"readonly_loads_cse\": {}, \"dead_locals_removed\": {}, \"dead_emits_trimmed\": {}}},",
                opt.bitcasts_cancelled,
                opt.casts_folded,
                opt.constants_folded,
                opt.math_ops_folded,
                opt.identities_simplified,
                opt.strength_reductions,
                opt.vector_extracts_folded,
                opt.dead_branches_folded,
                opt.locals_forwarded,
                opt.cse_eliminated,
                opt.readonly_loads_cse,
                opt.dead_locals_removed,
                opt.dead_emits_trimmed
            );
        }
        if self.barriers_split > 0 || self.barriers_dropped > 0 {
            let _ = writeln!(
                out,
                "  \"barriers\": {{\"split\": {}, \"dropped_unproven\": {}}},",
                self.barriers_split, self.barriers_dropped
            );
        }

        // binding_summary
        let bs = &self.binding_summary;
        out.push_str("  \"binding_summary\": {\n");
        let _ = writeln!(out, "    \"has_cbv\": {},", bs.has_cbv);
        let _ = writeln!(out, "    \"cbv_vec4_count\": {},", bs.cbv_vec4_count);
        let _ = writeln!(out, "    \"has_texture_2d\": {},", bs.has_texture_2d);
        let _ = writeln!(out, "    \"has_sampler\": {},", bs.has_sampler);
        let _ = writeln!(out, "    \"has_storage_buffer\": {},", bs.has_storage_buffer);
        let _ = writeln!(
            out,
            "    \"has_storage_texture\": {},",
            bs.has_storage_texture
        );
        let _ = writeln!(out, "    \"has_lds\": {},", bs.has_lds);
        out.push_str("    \"vertex_input_mode\": ");
        write_json_string(&mut out, &bs.vertex_input_mode);
        out.push_str(",\n");

        out.push_str("    \"fragment_input_locations\": [");
        for (i, loc) in bs.fragment_input_locations.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{loc}");
        }
        out.push_str("],\n");

        out.push_str("    \"output_locations\": [");
        for (i, loc) in bs.output_locations.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{loc}");
        }
        out.push_str("],\n");

        let _ = writeln!(out, "    \"exports_position\": {},", bs.exports_position);
        let _ = writeln!(out, "    \"exports_depth\": {}", bs.exports_depth);
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }
}

/// Errors produced during RDNA2 -> WGSL translation or Naga verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rdna2TranslateError {
    NagaValidation(String),
    WgslEmit(String),
    WgslParse(String),
}

impl fmt::Display for Rdna2TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NagaValidation(msg) => write!(f, "Naga WGSL validation failed: {msg}"),
            Self::WgslEmit(msg) => write!(f, "Naga WGSL emission failed: {msg}"),
            Self::WgslParse(msg) => write!(f, "Naga WGSL parse check failed: {msg}"),
        }
    }
}

impl std::error::Error for Rdna2TranslateError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_wgsl_bindings_json_emits_unresolved_reason_only_when_source_is_none() {
        let bindings = vec![
            WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "cb0".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(1),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0,
                }),
                // Even if manually populated alongside Some(source), must be omitted.
                unresolved_reason: Some("should_not_appear"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "texture_2d",
                name: "tex0".to_string(),
                view_dimension: Some("2d"),
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: None,
                unresolved_reason: Some("dynamic_offset_unbounded"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "sampler",
                name: "samp0".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: None,
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 3,
                kind: "sampler",
                name: "samp1".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: None,
                unresolved_reason: Some(""),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 4,
                kind: "read-only-storage",
                name: "sbuf0".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: None,
                unresolved_reason: Some("escape\"quote\\slash"),
                sample_type: None,
            },
        ];

        let mut out = String::new();
        write_wgsl_bindings_json(&mut out, &bindings, "  ");
        assert!(
            out.contains(
                "    {\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 32, \"highest_vec4_offset\": 1, \"source\": {\"user_sgpr\": 8, \"table_byte_offset\": 0}},"
            ),
            "JSON:\n{out}"
        );
        assert!(
            !out.contains("should_not_appear"),
            "resolved binding must omit unresolved_reason:\n{out}"
        );
        assert!(
            out.contains(
                "    {\"group\": 0, \"binding\": 1, \"kind\": \"texture_2d\", \"name\": \"tex0\", \"view_dimension\": \"2d\", \"unresolved_reason\": \"dynamic_offset_unbounded\"},"
            ),
            "JSON:\n{out}"
        );
        assert!(
            out.contains("    {\"group\": 0, \"binding\": 2, \"kind\": \"sampler\", \"name\": \"samp0\"},"),
            "None unresolved_reason must be omitted:\n{out}"
        );
        assert!(
            out.contains("    {\"group\": 0, \"binding\": 3, \"kind\": \"sampler\", \"name\": \"samp1\"},"),
            "empty unresolved_reason must be omitted:\n{out}"
        );
        assert!(
            out.contains(
                "    {\"group\": 0, \"binding\": 4, \"kind\": \"read-only-storage\", \"name\": \"sbuf0\", \"unresolved_reason\": \"escape\\\"quote\\\\slash\"}\n"
            ),
            "unresolved_reason must be JSON-escaped:\n{out}"
        );
    }

    #[test]
    fn rdna2_wgsl_output_to_json_emits_ro_pack_and_st_spill_and_omits_when_none_or_empty() {
        use crate::reflect::{
            RO_PACK_BIND_GROUP, RO_PACK_BINDING, RoPackEntry, ST_SPILL_BIND_GROUP,
            ST_SPILL_BINDING, SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions,
            SidecarStageInput, StSpillEntry, StageReflectionSidecar, StageRoPack, StageStSpill,
        };

        let ro_pack = StageRoPack {
            group: RO_PACK_BIND_GROUP, binding: RO_PACK_BINDING, direct: Vec::new(),
            entries: vec![RoPackEntry {
                slot: 0,
                kind: SidecarBindingKind::Uniform,
                min_binding_size_bytes: 48,
                source: SidecarBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 64,
                },
            }],
        };
        let st_spill = StageStSpill {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            entries: vec![StSpillEntry {
                slot: 0,
                view_dimension: "2d",
                storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                source: Some(SidecarBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 128,
                }),
            }],
        };

        let make_output = |rp: Option<StageRoPack>,
                           sp: Option<StageStSpill>,
                           rect_list_expanded: bool| Rdna2WgslOutput {
            wgsl: "@compute @workgroup_size(64, 1, 1) fn cs_main() {}".to_string(),
            stage: ShaderStage::Compute,
            entry_point: "cs_main".to_string(),
            hash_fnv1a64: 0xabcd_ef01_2345_6789,
            translated_op_count: 5,
            unsupported_op_count: 0,
            naga_validated: true,
            bindings: vec![
                WgslBindingInfo {
                    group: RO_PACK_BIND_GROUP,
                    binding: RO_PACK_BINDING,
                    kind: "read-only-storage",
                    name: "pg6_ro_pack".to_string(),
                    view_dimension: None,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source: Some(WgslBindingSource::RoPack),
                    unresolved_reason: None,
                    sample_type: None,
                },
                WgslBindingInfo {
                    group: ST_SPILL_BIND_GROUP,
                    binding: ST_SPILL_BINDING,
                    kind: "storage",
                    name: "pg6_st_spill".to_string(),
                    view_dimension: None,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source: Some(WgslBindingSource::StSpill),
                    unresolved_reason: None,
                    sample_type: None,
                },
            ],
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            address_sources: Vec::new(),
            ro_pack: rp,
            st_spill: sp,
            rt_prelude_version: None,
            bvh_ops: 0,
            raw_address: false,
            atomic64: false,
            uses_subgroups: false,
            rect_list_expanded,
            binding_summary: Rdna2BindingSummary {
                vertex_input_mode: "none".to_string(),
                ..Rdna2BindingSummary::default()
            },
            active_fragment_input_locations: Vec::new(),
            binding_pack: BindingPackStats::default(),
            ir_opt: IrOptStats::default(),
            barriers_split: 0,
            barriers_dropped: 0,
        };

        // 1) Present: emits ro_pack, st_spill, and rect_list_expanded with exact fields.
        let with_both = make_output(Some(ro_pack.clone()), Some(st_spill.clone()), true);
        let json_both = with_both.to_json();
        assert!(
            json_both.contains("  \"ro_pack\": {\n    \"group\": 3,\n    \"binding\": 5,\n    \"entries\": [\n      {\"slot\": 0, \"kind\": \"uniform\", \"min_binding_size_bytes\": 48, \"source\": {\"user_sgpr\": 4, \"table_byte_offset\": 64}}\n    ]\n  },\n"),
            "missing or malformed ro_pack in translate-rdna2 JSON:\n{json_both}"
        );
        assert!(
            json_both.contains("  \"st_spill\": {\n    \"group\": 3,\n    \"binding\": 6,\n    \"entries\": [\n      {\"slot\": 0, \"view_dimension\": \"2d\", \"storage_format\": 22, \"source\": {\"user_sgpr\": 4, \"table_byte_offset\": 128}}\n    ]\n  },\n"),
            "missing or malformed st_spill in translate-rdna2 JSON:\n{json_both}"
        );
        assert!(
            json_both.contains("  \"rect_list_expanded\": true,\n"),
            "missing rect_list_expanded in translate-rdna2 JSON:\n{json_both}"
        );

        // Verify StageReflectionSidecar render_json / parse_json round-trip compatibility.
        let sidecar = StageReflectionSidecar::build(
            &[SidecarStageInput {
                hash: with_both.hash_fnv1a64,
                stage: with_both.stage,
                bindings: &with_both.bindings,
                vertex_inputs: &with_both.vertex_inputs,
                vertex_input_mode: &with_both.binding_summary.vertex_input_mode,
                vs_outputs: &with_both.vs_outputs,
                ps_inputs: &with_both.ps_inputs,
                mesh_output: with_both.mesh_output,
                rt_arena: with_both.rt_arena,
                rect_list_expanded: false,
                ro_pack: with_both.ro_pack.as_ref(),
                st_spill: with_both.st_spill.as_ref(),
            }],
            &SidecarBuildOptions::default(),
        );
        assert!(
            sidecar.validate().is_empty(),
            "sidecar errors: {:?}",
            sidecar.validate()
        );
        let reparsed = StageReflectionSidecar::parse_json(&sidecar.render_json())
            .expect("sidecar render_json must round-trip cleanly");
        assert_eq!(
            reparsed.stages[&with_both.hash_fnv1a64].ro_pack.as_ref(),
            Some(&ro_pack)
        );
        assert_eq!(
            reparsed.stages[&with_both.hash_fnv1a64].st_spill.as_ref(),
            Some(&st_spill)
        );

        // 2) None: omits stage-level ro_pack, st_spill, and rect_list_expanded.
        let mut with_none = make_output(None, None, false);
        with_none.bindings.clear();
        let json_none = with_none.to_json();
        assert!(
            !json_none.contains("\"ro_pack\""),
            "None ro_pack must be omitted:\n{json_none}"
        );
        assert!(
            !json_none.contains("\"st_spill\""),
            "None st_spill must be omitted:\n{json_none}"
        );
        assert!(
            !json_none.contains("\"rect_list_expanded\""),
            "false rect_list_expanded must be omitted:\n{json_none}"
        );

        // 3) Empty entries: omits stage-level ro_pack and st_spill.
        let mut with_empty = make_output(
            Some(StageRoPack {
                group: RO_PACK_BIND_GROUP, binding: RO_PACK_BINDING, direct: Vec::new(), entries: Vec::new(),
            }),
            Some(StageStSpill { group: ST_SPILL_BIND_GROUP, binding: ST_SPILL_BINDING, entries: Vec::new() }),
            false,
        );
        with_empty.bindings.clear();
        let json_empty = with_empty.to_json();
        assert!(
            !json_empty.contains("\"ro_pack\""),
            "empty ro_pack must be omitted:\n{json_empty}"
        );
        assert!(
            !json_empty.contains("\"st_spill\""),
            "empty st_spill must be omitted:\n{json_empty}"
        );
    }
}

