//! Mesh-compute WGSL output layout, indirect-draw argument helpers, and amplification queue.

use std::collections::{BTreeSet, HashSet};
use std::fmt::{self, Write as _};

use super::ir_plan::round_up;
use super::types::WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
// ---------------------------------------------------------------------------
// Mesh-compute lowering helpers
// ---------------------------------------------------------------------------

/// D3D12 mesh shader limit on `max_vertices`.
pub const D3D_MAX_MESH_OUTPUT_VERTICES: u32 = 256;
/// D3D12 mesh shader limit on `max_primitives`.
pub const D3D_MAX_MESH_OUTPUT_PRIMITIVES: u32 = 256;
/// D3D12 limit on mesh/amplification threads per group.
pub const D3D_MAX_MESH_THREADS: u32 = 128;

// Indirect-argument layouts follow the WebGPU spec and match `web/workers/indirect_draw.js`
// (`wgslStructSource` / `wgslArrayStride`): same field order, snake_case names and strides
// (16 / 20 / 12 bytes, `instance_count` at byte offset 4). The only difference is that
// `{prefix}DrawIndexedIndirectArgs.index_count` is declared `atomic<u32>` because the mesh
// lowering allocates indices with `atomicAdd`; `atomic<u32>` has the same size, alignment and
// offset as `u32`, so the buffer bytes are identical. The lowering emits a single record (not an
// array), at buffer offset 0.

/// `drawIndirect` arguments: `vertexCount, instanceCount, firstVertex, firstInstance`.
pub const DRAW_INDIRECT_ARGS_BYTES: u32 = 16;
/// `drawIndexedIndirect` arguments: `indexCount, instanceCount, firstIndex, baseVertex (i32),
/// firstInstance`.
pub const DRAW_INDEXED_INDIRECT_ARGS_BYTES: u32 = 20;
/// `dispatchWorkgroupsIndirect` arguments: `x, y, z`.
pub const DISPATCH_INDIRECT_ARGS_BYTES: u32 = 12;
/// Words to write into the draw-argument buffer before each mesh-compute dispatch.
pub const DRAW_INDEXED_INDIRECT_RESET: [u32; 5] = [0, 1, 0, 0, 0];
/// Byte offset of `indexCount` (the atomic allocation counter) in the draw-argument buffer.
pub const DRAW_INDEXED_INDEX_COUNT_OFFSET: u32 = 0;

/// Output primitive topology of a mesh shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeshTopology {
    Points,
    Lines,
    Triangles,
}

impl MeshTopology {
    pub const fn indices_per_primitive(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::Triangles => 3,
        }
    }

    /// WebGPU `GPUPrimitiveTopology` used to draw the lowered output.
    pub const fn webgpu_topology(self) -> &'static str {
        match self {
            Self::Points => "point-list",
            Self::Lines => "line-list",
            Self::Triangles => "triangle-list",
        }
    }
}

/// Format of one mesh output attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshAttributeFormat {
    F32,
    Vec2F32,
    Vec3F32,
    Vec4F32,
    U32,
    Vec2U32,
    Vec3U32,
    Vec4U32,
    I32,
    Vec2I32,
    Vec3I32,
    Vec4I32,
}

impl MeshAttributeFormat {
    const fn components(self) -> u32 {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 1,
            Self::Vec2F32 | Self::Vec2U32 | Self::Vec2I32 => 2,
            Self::Vec3F32 | Self::Vec3U32 | Self::Vec3I32 => 3,
            Self::Vec4F32 | Self::Vec4U32 | Self::Vec4I32 => 4,
        }
    }

    const fn scalar(self) -> &'static str {
        match self {
            Self::F32 | Self::Vec2F32 | Self::Vec3F32 | Self::Vec4F32 => "f32",
            Self::U32 | Self::Vec2U32 | Self::Vec3U32 | Self::Vec4U32 => "u32",
            Self::I32 | Self::Vec2I32 | Self::Vec3I32 | Self::Vec4I32 => "i32",
        }
    }

    /// WGSL type spelling.
    pub fn wgsl_type(self) -> String {
        match self.components() {
            1 => self.scalar().to_string(),
            n => format!("vec{n}<{}>", self.scalar()),
        }
    }

    /// Byte size (WGSL `SizeOf`).
    pub const fn size(self) -> u32 {
        4 * self.components()
    }

    /// Byte alignment (WGSL `AlignOf`: vec3 aligns to 16).
    pub const fn align(self) -> u32 {
        match self.components() {
            1 => 4,
            2 => 8,
            _ => 16,
        }
    }

    /// WebGPU `GPUVertexFormat` for binding the vertex buffer directly.
    pub const fn vertex_format(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::Vec2F32 => "float32x2",
            Self::Vec3F32 => "float32x3",
            Self::Vec4F32 => "float32x4",
            Self::U32 => "uint32",
            Self::Vec2U32 => "uint32x2",
            Self::Vec3U32 => "uint32x3",
            Self::Vec4U32 => "uint32x4",
            Self::I32 => "sint32",
            Self::Vec2I32 => "sint32x2",
            Self::Vec3I32 => "sint32x3",
            Self::Vec4I32 => "sint32x4",
        }
    }
}

/// A named per-vertex or per-primitive mesh output attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshAttribute {
    pub name: String,
    pub format: MeshAttributeFormat,
}

impl MeshAttribute {
    pub fn new(name: &str, format: MeshAttributeFormat) -> Self {
        Self {
            name: name.to_string(),
            format,
        }
    }
}

/// Declared output signature of a mesh shader (`[outputtopology]`, `[numthreads]`, `out
/// vertices/indices/primitives` array sizes and element structs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshOutputSignature {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub topology: MeshTopology,
    pub vertex_attributes: Vec<MeshAttribute>,
    pub primitive_attributes: Vec<MeshAttribute>,
    /// Mesh threadgroup size; maps 1:1 to `@workgroup_size`.
    pub threads_per_meshlet: [u32; 3],
}

/// One field of a laid-out output struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshFieldLayout {
    pub name: String,
    pub format: MeshAttributeFormat,
    pub offset: u32,
}

/// WGSL host-shareable layout of an output struct (also its array stride).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshStructLayout {
    pub fields: Vec<MeshFieldLayout>,
    pub size: u32,
    pub align: u32,
}

impl MeshStructLayout {
    fn compute(attributes: &[MeshAttribute]) -> Self {
        let mut fields = Vec::with_capacity(attributes.len());
        let mut end = 0u32;
        let mut align = 4u32;
        for attribute in attributes {
            let offset = round_up(attribute.format.align(), end);
            fields.push(MeshFieldLayout {
                name: attribute.name.clone(),
                format: attribute.format,
                offset,
            });
            end = offset + attribute.format.size();
            align = align.max(attribute.format.align());
        }
        Self {
            fields,
            size: round_up(align, end),
            align,
        }
    }

    /// `(GPUVertexFormat, offset, shaderLocation)` per field for a `GPUVertexBufferLayout` with
    /// `arrayStride = size`.
    pub fn vertex_formats(&self) -> Vec<(&'static str, u32, u32)> {
        self.fields
            .iter()
            .enumerate()
            .map(|(location, f)| (f.format.vertex_format(), f.offset, location as u32))
            .collect()
    }
}

/// Buffer layout of a lowered mesh shader's outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshOutputLayout {
    pub vertex: MeshStructLayout,
    pub primitive: Option<MeshStructLayout>,
    pub indices_per_primitive: u32,
    /// Bytes per index (`u32` indices, `GPUIndexFormat "uint32"`).
    pub index_stride: u32,
    pub vertices_per_meshlet: u32,
    pub primitives_per_meshlet: u32,
    pub workgroup_size: [u32; 3],
    pub topology: MeshTopology,
}

impl MeshOutputLayout {
    /// Vertex buffer size for `meshlets` mesh workgroups (fixed per-meshlet slots).
    pub fn vertex_buffer_bytes(&self, meshlets: u32) -> u64 {
        u64::from(meshlets) * u64::from(self.vertices_per_meshlet) * u64::from(self.vertex.size)
    }

    /// Worst-case compacted index buffer size.
    pub fn index_buffer_bytes(&self, meshlets: u32) -> u64 {
        u64::from(meshlets)
            * u64::from(self.primitives_per_meshlet)
            * u64::from(self.indices_per_primitive)
            * u64::from(self.index_stride)
    }

    /// Worst-case compacted per-primitive buffer size (0 without primitive attributes).
    pub fn primitive_buffer_bytes(&self, meshlets: u32) -> u64 {
        self.primitive.as_ref().map_or(0, |p| {
            u64::from(meshlets) * u64::from(self.primitives_per_meshlet) * u64::from(p.size)
        })
    }

    /// Absolute vertex slot (and value stored in the index buffer) of a meshlet-local vertex.
    pub fn vertex_slot(&self, meshlet: u32, local_vertex: u32) -> u64 {
        u64::from(meshlet) * u64::from(self.vertices_per_meshlet) + u64::from(local_vertex)
    }
}

/// Bind group slots of the lowered mesh outputs (all `var<storage, read_write>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshBindings {
    pub group: u32,
    pub vertices: u32,
    pub indices: u32,
    /// Used only when the signature has primitive attributes.
    pub primitives: u32,
    pub draw_args: u32,
    /// `(dispatch_args, task_queue)` bindings for amplification (task) emission, if lowered.
    pub amplification: Option<(u32, u32)>,
}

impl Default for MeshBindings {
    fn default() -> Self {
        Self {
            group: 0,
            vertices: 0,
            indices: 1,
            primitives: 2,
            draw_args: 3,
            amplification: None,
        }
    }
}

/// Invalid mesh output signature or dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshLoweringError {
    OutOfRange {
        what: &'static str,
        value: u64,
        max: u64,
    },
    NoVertexAttributes,
    InvalidAttributeName(String),
    DuplicateAttribute(String),
    DuplicateBinding(u32),
    InvalidPrefix(String),
}

impl fmt::Display for MeshLoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { what, value, max } => {
                write!(f, "{what} = {value} is outside 1..={max}")
            }
            Self::NoVertexAttributes => f.write_str("mesh output declares no vertex attributes"),
            Self::InvalidAttributeName(name) => {
                write!(f, "'{name}' is not a valid WGSL identifier")
            }
            Self::DuplicateAttribute(name) => write!(f, "attribute '{name}' is declared twice"),
            Self::DuplicateBinding(binding) => {
                write!(
                    f,
                    "binding {binding} is used by more than one mesh output buffer"
                )
            }
            Self::InvalidPrefix(prefix) => write!(f, "'{prefix}' is not a valid identifier prefix"),
        }
    }
}

impl std::error::Error for MeshLoweringError {}

pub(super) const WGSL_RESERVED: &[&str] = &[
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    "array",
    "atomic",
    "bool",
    "f16",
    "f32",
    "i32",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    "ptr",
    "sampler",
    "sampler_comparison",
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_depth_2d",
    "texture_multisampled_2d",
    "texture_storage_2d",
    "u32",
    "vec2",
    "vec2f",
    "vec2h",
    "vec2i",
    "vec2u",
    "vec3",
    "vec3f",
    "vec3h",
    "vec3i",
    "vec3u",
    "vec4",
    "vec4f",
    "vec4h",
    "vec4i",
    "vec4u",
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "async",
    "await",
    "class",
    "enum",
    "macro",
    "module",
    "mut",
    "null",
    "ref",
    "self",
    "static",
    "super",
    "trait",
    "type",
    "use",
    "where",
    "yield",
];

pub(super) fn is_wgsl_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.starts_with("__")
        && name != "_"
        && !WGSL_RESERVED.contains(&name)
}

fn check_range(what: &'static str, value: u64, max: u64) -> Result<(), MeshLoweringError> {
    if value == 0 || value > max {
        Err(MeshLoweringError::OutOfRange { what, value, max })
    } else {
        Ok(())
    }
}

/// Validate a signature against D3D12 mesh limits and compute its output buffer layout.
pub fn mesh_output_layout(
    signature: &MeshOutputSignature,
) -> Result<MeshOutputLayout, MeshLoweringError> {
    check_range(
        "max_vertices",
        u64::from(signature.max_vertices),
        u64::from(D3D_MAX_MESH_OUTPUT_VERTICES),
    )?;
    check_range(
        "max_primitives",
        u64::from(signature.max_primitives),
        u64::from(D3D_MAX_MESH_OUTPUT_PRIMITIVES),
    )?;
    let [x, y, z] = signature.threads_per_meshlet;
    for (what, value) in [("threads_x", x), ("threads_y", y), ("threads_z", z)] {
        check_range(what, u64::from(value), u64::from(D3D_MAX_MESH_THREADS))?;
    }
    check_range(
        "threads_per_meshlet",
        u64::from(x) * u64::from(y) * u64::from(z),
        u64::from(D3D_MAX_MESH_THREADS),
    )?;
    if signature.vertex_attributes.is_empty() {
        return Err(MeshLoweringError::NoVertexAttributes);
    }
    for attributes in [
        &signature.vertex_attributes,
        &signature.primitive_attributes,
    ] {
        let mut seen = HashSet::new();
        for attribute in attributes {
            if !is_wgsl_identifier(&attribute.name) {
                return Err(MeshLoweringError::InvalidAttributeName(
                    attribute.name.clone(),
                ));
            }
            if !seen.insert(attribute.name.as_str()) {
                return Err(MeshLoweringError::DuplicateAttribute(
                    attribute.name.clone(),
                ));
            }
        }
    }
    Ok(MeshOutputLayout {
        vertex: MeshStructLayout::compute(&signature.vertex_attributes),
        primitive: (!signature.primitive_attributes.is_empty())
            .then(|| MeshStructLayout::compute(&signature.primitive_attributes)),
        indices_per_primitive: signature.topology.indices_per_primitive(),
        index_stride: 4,
        vertices_per_meshlet: signature.max_vertices,
        primitives_per_meshlet: signature.max_primitives,
        workgroup_size: signature.threads_per_meshlet,
        topology: signature.topology,
    })
}

/// Split `meshlets` mesh workgroups into a dispatch grid that respects
/// `maxComputeWorkgroupsPerDimension` (65535). Padding groups are rejected in the shader by
/// `{prefix}meshlet_index`.
pub fn mesh_dispatch_grid(meshlets: u64) -> Result<[u32; 3], MeshLoweringError> {
    let max = u64::from(WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    if meshlets == 0 {
        return Ok([0, 1, 1]);
    }
    if meshlets > max * max * max {
        return Err(MeshLoweringError::OutOfRange {
            what: "meshlets",
            value: meshlets,
            max: max * max * max,
        });
    }
    let x = meshlets.min(max);
    let rows = meshlets.div_ceil(x);
    let y = rows.min(max);
    let z = rows.div_ceil(y);
    Ok([x as u32, y as u32, z as u32])
}

fn write_struct(out: &mut String, name: &str, layout: &MeshStructLayout) {
    let _ = writeln!(out, "struct {name} {{");
    for field in &layout.fields {
        let _ = writeln!(
            out,
            "    {}: {}, // offset {}",
            field.name,
            field.format.wgsl_type(),
            field.offset
        );
    }
    let _ = writeln!(out, "}}");
}

/// Individual WGSL helper functions emitted by [`mesh_output_wgsl_selective`].
///
/// Selecting only the helpers referenced by a mesh, amplification, or finalize kernel prunes
/// unused WGSL functions, storage buffer bindings, and `var<workgroup>` shared memory
/// (`{prefix}primitive_base`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeshHelper {
    /// `{prefix}meshlet_index`: flatten a 2D/3D-split dispatch grid and reject padding groups.
    MeshletIndex,
    /// `{prefix}vertex_slot`: compute clamped absolute vertex slot for `(meshlet, local_vertex)`.
    VertexSlot,
    /// `{prefix}allocate_primitives`: `SetMeshOutputCounts` compacted index-stream allocation
    /// (requires `var<workgroup> {prefix}primitive_base`).
    AllocatePrimitives,
    /// `{prefix}write_vertex`: bounds- and overflow-checked vertex output store.
    WriteVertex,
    /// `{prefix}write_triangle` / `{prefix}write_line` / `{prefix}write_point` for the topology.
    WriteTopologyPrimitive,
    /// `{prefix}write_primitive`: per-primitive attribute store (emitted when signature has them).
    WritePrimitive,
    /// `{prefix}sphere_in_frustum`: 6-plane bounding-sphere frustum test.
    SphereInFrustum,
    /// `{prefix}emit_mesh_tasks`: amplification `DispatchMesh` task queue append.
    EmitMeshTasks,
    /// `{prefix}mesh_task_parent`: read parent task group ID for a dispatched mesh group.
    MeshTaskParent,
    /// `{prefix}finalize_mesh_dispatch`: clamp task queue count into `dispatchWorkgroupsIndirect`.
    FinalizeMeshDispatch,
}

impl MeshHelper {
    pub const ALL: [Self; 10] = [
        Self::MeshletIndex,
        Self::VertexSlot,
        Self::AllocatePrimitives,
        Self::WriteVertex,
        Self::WriteTopologyPrimitive,
        Self::WritePrimitive,
        Self::SphereInFrustum,
        Self::EmitMeshTasks,
        Self::MeshTaskParent,
        Self::FinalizeMeshDispatch,
    ];

    /// Function name without prefix for the given output topology.
    pub const fn function_suffix(self, topology: MeshTopology) -> &'static str {
        match self {
            Self::MeshletIndex => "meshlet_index",
            Self::VertexSlot => "vertex_slot",
            Self::AllocatePrimitives => "allocate_primitives",
            Self::WriteVertex => "write_vertex",
            Self::WriteTopologyPrimitive => match topology {
                MeshTopology::Triangles => "write_triangle",
                MeshTopology::Lines => "write_line",
                MeshTopology::Points => "write_point",
            },
            Self::WritePrimitive => "write_primitive",
            Self::SphereInFrustum => "sphere_in_frustum",
            Self::EmitMeshTasks => "emit_mesh_tasks",
            Self::MeshTaskParent => "mesh_task_parent",
            Self::FinalizeMeshDispatch => "finalize_mesh_dispatch",
        }
    }

    pub fn function_name(self, prefix: &str, topology: MeshTopology) -> String {
        format!("{prefix}{}", self.function_suffix(topology))
    }
}

/// Optional direct declarations referenced by a kernel outside helper calls.
#[derive(Default)]
struct DirectMeshRefs {
    vertices: bool,
    indices: bool,
    primitives: bool,
    draw_args: bool,
    mesh_dispatch: bool,
    mesh_tasks: bool,
    max_vertices: bool,
    max_primitives: bool,
    indices_per_primitive: bool,
    max_mesh_groups: bool,
}

fn emit_mesh_output_wgsl_impl(
    signature: &MeshOutputSignature,
    bindings: &MeshBindings,
    prefix: &str,
    selected: &BTreeSet<MeshHelper>,
    direct: &DirectMeshRefs,
    emit_all_standard_decls: bool,
) -> Result<String, MeshLoweringError> {
    let layout = mesh_output_layout(signature)?;
    if !prefix.is_empty() && !is_wgsl_identifier(prefix.trim_end_matches('_')) {
        return Err(MeshLoweringError::InvalidPrefix(prefix.to_string()));
    }
    let mut used = BTreeSet::new();
    let mut slots = vec![bindings.vertices, bindings.indices, bindings.draw_args];
    if layout.primitive.is_some() {
        slots.push(bindings.primitives);
    }
    if let Some((dispatch, queue)) = bindings.amplification {
        slots.extend([dispatch, queue]);
    }
    for slot in slots {
        if !used.insert(slot) {
            return Err(MeshLoweringError::DuplicateBinding(slot));
        }
    }

    let p = prefix;
    let g = bindings.group;
    let ipp = layout.indices_per_primitive;

    let has = |h: MeshHelper| selected.contains(&h);
    let has_amp = bindings.amplification.is_some();
    let emit_alloc = has(MeshHelper::AllocatePrimitives);
    let emit_write_vertex = has(MeshHelper::WriteVertex);
    let emit_write_topo = has(MeshHelper::WriteTopologyPrimitive);
    let emit_write_prim = layout.primitive.is_some() && has(MeshHelper::WritePrimitive);
    let emit_meshlet_index = has(MeshHelper::MeshletIndex);
    let emit_vertex_slot = has(MeshHelper::VertexSlot);
    let emit_frustum = has(MeshHelper::SphereInFrustum);
    let emit_tasks = has_amp && has(MeshHelper::EmitMeshTasks);
    let emit_task_parent = has_amp && has(MeshHelper::MeshTaskParent);
    let emit_finalize = has_amp && has(MeshHelper::FinalizeMeshDispatch);

    let need_vertices = emit_all_standard_decls || emit_write_vertex || direct.vertices;
    let need_indices = emit_all_standard_decls || emit_write_topo || direct.indices;
    let need_primitives =
        layout.primitive.is_some() && (emit_all_standard_decls || emit_write_prim || direct.primitives);
    let need_draw_args = emit_all_standard_decls || emit_alloc || direct.draw_args;
    let need_prim_base = emit_alloc;
    let need_mesh_dispatch = has_amp && (emit_all_standard_decls || emit_finalize || direct.mesh_dispatch);
    let need_mesh_tasks =
        has_amp && (emit_all_standard_decls || emit_tasks || emit_task_parent || emit_finalize || direct.mesh_tasks);

    let need_max_vertices = emit_all_standard_decls
        || emit_vertex_slot
        || emit_write_vertex
        || emit_write_topo
        || direct.max_vertices;
    let need_max_primitives = emit_all_standard_decls
        || emit_alloc
        || emit_write_topo
        || emit_write_prim
        || direct.max_primitives;
    let need_ipp_const = emit_all_standard_decls
        || (emit_alloc && ipp == 3)
        || direct.indices_per_primitive;
    let need_max_mesh_groups =
        has_amp && (emit_all_standard_decls || emit_tasks || emit_finalize || direct.max_mesh_groups);

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "// mesh-compute outputs: one workgroup per meshlet, {} x {} x {} threads",
        layout.workgroup_size[0], layout.workgroup_size[1], layout.workgroup_size[2]
    );
    if need_max_vertices {
        let _ = writeln!(
            out,
            "const {p}MAX_VERTICES: u32 = {}u;",
            layout.vertices_per_meshlet
        );
    }
    if need_max_primitives {
        let _ = writeln!(
            out,
            "const {p}MAX_PRIMITIVES: u32 = {}u;",
            layout.primitives_per_meshlet
        );
    }
    if need_ipp_const {
        let _ = writeln!(out, "const {p}INDICES_PER_PRIMITIVE: u32 = {ipp}u;");
    }
    if need_max_vertices || need_max_primitives || need_ipp_const {
        out.push('\n');
    }

    if need_vertices {
        write_struct(&mut out, &format!("{p}Vertex"), &layout.vertex);
    }
    if need_primitives && let Some(primitive) = &layout.primitive {
        write_struct(&mut out, &format!("{p}Primitive"), primitive);
    }
    if need_draw_args {
        let _ = writeln!(
            out,
            "struct {p}DrawIndexedIndirectArgs {{\n    index_count: atomic<u32>,\n    instance_count: u32,\n    first_index: u32,\n    base_vertex: i32,\n    first_instance: u32,\n}}\n"
        );
    }
    if need_vertices {
        let _ = writeln!(
            out,
            "@group({g}) @binding({}) var<storage, read_write> {p}vertices: array<{p}Vertex>;",
            bindings.vertices
        );
    }
    if need_indices {
        let _ = writeln!(
            out,
            "@group({g}) @binding({}) var<storage, read_write> {p}indices: array<u32>;",
            bindings.indices
        );
    }
    if need_primitives {
        let _ = writeln!(
            out,
            "@group({g}) @binding({}) var<storage, read_write> {p}primitives: array<{p}Primitive>;",
            bindings.primitives
        );
    }
    if need_draw_args {
        let _ = writeln!(
            out,
            "@group({g}) @binding({}) var<storage, read_write> {p}draw_args: {p}DrawIndexedIndirectArgs;",
            bindings.draw_args
        );
    }
    if need_prim_base {
        let _ = writeln!(out, "var<workgroup> {p}primitive_base: u32;");
    }
    if need_vertices || need_indices || need_primitives || need_draw_args || need_prim_base {
        out.push('\n');
    }

    if emit_meshlet_index {
        let _ = writeln!(
            out,
            "// Flattened meshlet index of a (possibly 2D/3D-split) dispatch; 0xffffffffu marks padding groups.
fn {p}meshlet_index(workgroup_id: vec3<u32>, num_workgroups: vec3<u32>, meshlet_count: u32) -> u32 {{
    let flat = workgroup_id.x + num_workgroups.x * (workgroup_id.y + num_workgroups.y * workgroup_id.z);
    return select(0xffffffffu, flat, flat < meshlet_count);
}}
"
        );
    }

    if emit_vertex_slot {
        let _ = writeln!(
            out,
            "fn {p}vertex_slot(meshlet: u32, local_vertex: u32) -> u32 {{
    return meshlet * {p}MAX_VERTICES + min(local_vertex, {p}MAX_VERTICES - 1u);
}}
"
        );
    }

    if emit_alloc {
        let alloc_expr = match layout.topology {
            MeshTopology::Points => {
                format!("atomicAdd(&{p}draw_args.index_count, count)")
            }
            MeshTopology::Lines => {
                format!("atomicAdd(&{p}draw_args.index_count, count << 1u) >> 1u")
            }
            MeshTopology::Triangles => {
                format!(
                    "atomicAdd(&{p}draw_args.index_count, count * {p}INDICES_PER_PRIMITIVE) / {p}INDICES_PER_PRIMITIVE"
                )
            }
        };
        let _ = writeln!(
            out,
            "// SetMeshOutputCounts: call from every invocation in workgroup-uniform control flow.
// Returns the meshlet's first primitive in the compacted index stream.
fn {p}allocate_primitives(local_index: u32, primitive_count: u32) -> u32 {{
    if (local_index == 0u) {{
        let count = min(primitive_count, {p}MAX_PRIMITIVES);
        if (count > 0u) {{
            {p}primitive_base = {alloc_expr};
        }} else {{
            {p}primitive_base = 0u;
        }}
    }}
    return workgroupUniformLoad(&{p}primitive_base);
}}
"
        );
    }

    if emit_write_vertex {
        let _ = writeln!(
            out,
            "fn {p}write_vertex(meshlet: u32, local_vertex: u32, vertex: {p}Vertex) {{
    if (meshlet != 0xffffffffu && local_vertex < {p}MAX_VERTICES) {{
        let v_len = arrayLength(&{p}vertices);
        if (local_vertex < v_len && meshlet <= (v_len - 1u - local_vertex) / {p}MAX_VERTICES) {{
            {p}vertices[meshlet * {p}MAX_VERTICES + local_vertex] = vertex;
        }}
    }}
}}
"
        );
    }

    if emit_write_topo {
        match layout.topology {
            MeshTopology::Triangles => {
                let _ = writeln!(
                    out,
                    "// SV_CullPrimitive is lowered to a degenerate (zero-area) triangle.
fn {p}write_triangle(meshlet: u32, primitive_base: u32, primitive: u32, primitive_count: u32, local_indices: vec3<u32>, culled: bool) {{
    if (meshlet != 0xffffffffu && primitive < min(primitive_count, {p}MAX_PRIMITIVES)) {{
        let prim_idx = primitive_base + primitive;
        if (prim_idx >= primitive_base && prim_idx < arrayLength(&{p}indices) / 3u) {{
            let first = prim_idx * 3u;
            let vbase = meshlet * {p}MAX_VERTICES;
            let slots = vec3<u32>(vbase) + min(local_indices, vec3<u32>({p}MAX_VERTICES - 1u));
            let written = select(slots, vec3<u32>(slots.x), culled);
            {p}indices[first] = written.x;
            {p}indices[first + 1u] = written.y;
            {p}indices[first + 2u] = written.z;
        }}
    }}
}}
"
                );
            }
            MeshTopology::Lines => {
                let _ = writeln!(
                    out,
                    "fn {p}write_line(meshlet: u32, primitive_base: u32, primitive: u32, primitive_count: u32, local_indices: vec2<u32>) {{
    if (meshlet != 0xffffffffu && primitive < min(primitive_count, {p}MAX_PRIMITIVES)) {{
        let prim_idx = primitive_base + primitive;
        if (prim_idx >= primitive_base && prim_idx < (arrayLength(&{p}indices) >> 1u)) {{
            let first = prim_idx << 1u;
            let vbase = meshlet * {p}MAX_VERTICES;
            let slots = vec2<u32>(vbase) + min(local_indices, vec2<u32>({p}MAX_VERTICES - 1u));
            {p}indices[first] = slots.x;
            {p}indices[first + 1u] = slots.y;
        }}
    }}
}}
"
                );
            }
            MeshTopology::Points => {
                let _ = writeln!(
                    out,
                    "fn {p}write_point(meshlet: u32, primitive_base: u32, primitive: u32, primitive_count: u32, local_index_value: u32) {{
    if (meshlet != 0xffffffffu && primitive < min(primitive_count, {p}MAX_PRIMITIVES)) {{
        let prim_idx = primitive_base + primitive;
        if (prim_idx >= primitive_base && prim_idx < arrayLength(&{p}indices)) {{
            {p}indices[prim_idx] = meshlet * {p}MAX_VERTICES + min(local_index_value, {p}MAX_VERTICES - 1u);
        }}
    }}
}}
"
                );
            }
        }
    }

    if emit_write_prim {
        let _ = writeln!(
            out,
            "fn {p}write_primitive(primitive_base: u32, primitive: u32, primitive_count: u32, value: {p}Primitive) {{
    if (primitive < min(primitive_count, {p}MAX_PRIMITIVES)) {{
        let prim_idx = primitive_base + primitive;
        if (prim_idx >= primitive_base && prim_idx < arrayLength(&{p}primitives)) {{
            {p}primitives[prim_idx] = value;
        }}
    }}
}}
"
        );
    }

    if emit_frustum {
        let _ = writeln!(
            out,
            "// Meshlet culling: bounding sphere (xyz = center, w = radius) against 6 inward-facing planes (n.p + d >= 0 inside).
fn {p}sphere_in_frustum(sphere: vec4<f32>, planes: array<vec4<f32>, 6>) -> bool {{
    let p4 = vec4<f32>(sphere.xyz, 1.0);
    let r = -sphere.w;
    return dot(planes[0], p4) >= r
        && dot(planes[1], p4) >= r
        && dot(planes[2], p4) >= r
        && dot(planes[3], p4) >= r
        && dot(planes[4], p4) >= r
        && dot(planes[5], p4) >= r;
}}
"
        );
    }

    if let Some((dispatch, queue)) = bindings.amplification {
        if need_mesh_dispatch {
            let _ = writeln!(
                out,
                "struct {p}DispatchIndirectArgs {{
    x: u32,
    y: u32,
    z: u32,
}}
"
            );
        }
        if need_mesh_tasks {
            let _ = writeln!(
                out,
                "struct {p}MeshTaskQueue {{
    count: atomic<u32>,
    parents: array<u32>,
}}
"
            );
        }
        if need_max_mesh_groups {
            let _ = writeln!(
                out,
                "const {p}MAX_MESH_GROUPS: u32 = {WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION}u;\n"
            );
        }
        if need_mesh_dispatch {
            let _ = writeln!(
                out,
                "@group({g}) @binding({dispatch}) var<storage, read_write> {p}mesh_dispatch: {p}DispatchIndirectArgs;"
            );
        }
        if need_mesh_tasks {
            let _ = writeln!(
                out,
                "@group({g}) @binding({queue}) var<storage, read_write> {p}mesh_tasks: {p}MeshTaskQueue;"
            );
        }
        if need_mesh_dispatch || need_mesh_tasks {
            out.push('\n');
        }
        if emit_tasks {
            let _ = writeln!(
                out,
                "// DispatchMesh from an amplification workgroup: call from one invocation; appends `count` mesh
// groups whose parent is `task_group` and returns the first mesh group index.
fn {p}emit_mesh_tasks(task_group: u32, count: u32) -> u32 {{
    let limit = min({p}MAX_MESH_GROUPS, arrayLength(&{p}mesh_tasks.parents));
    let clamped = min(count, limit);
    if (clamped == 0u) {{
        return atomicLoad(&{p}mesh_tasks.count);
    }}
    let current = atomicLoad(&{p}mesh_tasks.count);
    if (current >= limit) {{
        return current;
    }}
    let base = atomicAdd(&{p}mesh_tasks.count, clamped);
    if (base < limit) {{
        let write_count = min(clamped, limit - base);
        for (var i = 0u; i < write_count; i = i + 1u) {{
            {p}mesh_tasks.parents[base + i] = task_group;
        }}
    }}
    return base;
}}
"
            );
        }
        if emit_task_parent {
            let _ = writeln!(
                out,
                "fn {p}mesh_task_parent(mesh_group: u32) -> u32 {{
    let limit = arrayLength(&{p}mesh_tasks.parents);
    if (limit == 0u) {{
        return 0u;
    }}
    return {p}mesh_tasks.parents[min(mesh_group, limit - 1u)];
}}
"
            );
        }
        if emit_finalize {
            let _ = writeln!(
                out,
                "// Run in a single invocation between the amplification and mesh passes; mesh groups beyond
// {p}MAX_MESH_GROUPS are dropped.
fn {p}finalize_mesh_dispatch() {{
    let limit = min({p}MAX_MESH_GROUPS, arrayLength(&{p}mesh_tasks.parents));
    let count = min(atomicLoad(&{p}mesh_tasks.count), limit);
    {p}mesh_dispatch = {p}DispatchIndirectArgs(count, 1u, 1u);
}}"
            );
        }
    }
    Ok(out)
}

/// WGSL declarations and helpers for a `--mesh-compute` mesh shader's outputs (see the module
/// documentation for the buffer contract). All identifiers start with `prefix`.
///
/// Emitted: `{p}Vertex` / `{p}Primitive` structs, the four storage bindings, the
/// `drawIndexedIndirect` argument struct, `{p}meshlet_index`, `{p}vertex_slot`,
/// `{p}allocate_primitives` (`SetMeshOutputCounts`; must be called by every invocation in
/// workgroup-uniform control flow), `{p}write_vertex`, the topology's primitive writer
/// (`{p}write_triangle` with `SV_CullPrimitive`, `{p}write_line`, or `{p}write_point`),
/// `{p}write_primitive`, the frustum test `{p}sphere_in_frustum`, and, with
/// [`MeshBindings::amplification`], `{p}emit_mesh_tasks` / `{p}mesh_task_parent` /
/// `{p}finalize_mesh_dispatch`.
pub fn mesh_output_wgsl(
    signature: &MeshOutputSignature,
    bindings: &MeshBindings,
    prefix: &str,
) -> Result<String, MeshLoweringError> {
    let selected: BTreeSet<MeshHelper> = MeshHelper::ALL.into_iter().collect();
    emit_mesh_output_wgsl_impl(
        signature,
        bindings,
        prefix,
        &selected,
        &DirectMeshRefs::default(),
        true,
    )
}

/// Emit only the requested [`MeshHelper`] subset together with the minimal constants, structs,
/// storage bindings, and `var<workgroup>` declarations required by those helpers.
pub fn mesh_output_wgsl_selective(
    signature: &MeshOutputSignature,
    bindings: &MeshBindings,
    prefix: &str,
    helpers: &[MeshHelper],
) -> Result<String, MeshLoweringError> {
    let selected: BTreeSet<MeshHelper> = helpers.iter().copied().collect();
    emit_mesh_output_wgsl_impl(
        signature,
        bindings,
        prefix,
        &selected,
        &DirectMeshRefs::default(),
        false,
    )
}

/// Scan a mesh/amplification/finalize WGSL kernel body for `{prefix}*` references and emit ONLY
/// the referenced [`MeshHelper`] functions, storage bindings, structs, constants, and
/// `var<workgroup>` declarations.
pub fn mesh_output_wgsl_for_source(
    signature: &MeshOutputSignature,
    bindings: &MeshBindings,
    prefix: &str,
    wgsl_body: &str,
) -> Result<String, MeshLoweringError> {
    let mut selected = BTreeSet::new();
    let mut direct = DirectMeshRefs::default();
    let topo = signature.topology;

    for token in wgsl_body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let Some(suffix) = token.strip_prefix(prefix) else {
            continue;
        };
        if suffix.is_empty() {
            continue;
        }
        for helper in MeshHelper::ALL {
            if suffix == helper.function_suffix(topo) {
                selected.insert(helper);
            }
        }
        match suffix {
            "Vertex" | "vertices" => direct.vertices = true,
            "indices" => direct.indices = true,
            "Primitive" | "primitives" => direct.primitives = true,
            "DrawIndexedIndirectArgs" | "draw_args" => direct.draw_args = true,
            "DispatchIndirectArgs" | "mesh_dispatch" => direct.mesh_dispatch = true,
            "MeshTaskQueue" | "mesh_tasks" => direct.mesh_tasks = true,
            "MAX_VERTICES" => direct.max_vertices = true,
            "MAX_PRIMITIVES" => direct.max_primitives = true,
            "INDICES_PER_PRIMITIVE" => direct.indices_per_primitive = true,
            "MAX_MESH_GROUPS" => direct.max_mesh_groups = true,
            _ => {}
        }
    }

    emit_mesh_output_wgsl_impl(signature, bindings, prefix, &selected, &direct, false)
}
