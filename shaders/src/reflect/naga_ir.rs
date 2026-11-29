//! Reflection of validated Naga IR and SPIR-V modules into [`EntryPointReflection`] and [`ShaderReflection`].

use std::collections::{BTreeMap, BTreeSet};

use naga::front::spv;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, Binding, ImageClass, ImageDimension, ScalarKind, StorageAccess,
    StorageFormat, TypeInner,
};

use crate::compat::sanitize_spirv_bytes;
use crate::convert::{ConvertOptions, ShaderStage, convert_spirv_bytes_with_options};
use crate::lower::{LoweringReport, lower_module_for_webgpu};

use super::types::{
    BindingArraySize, BindingLayout, BindingSide, BufferBindingType, EntryPointReflection,
    LoweringKind, LoweringNeed, MAX_REFLECTED_GROUPS, ReflectError, ReflectedBinding,
    RegisterClass, RegisterConvention, ResourceKind, SamplerBindingType, ShaderIo,
    ShaderReflection, SpirvBinding, StorageTextureAccess, TextureSampleType, TextureViewDimension,
    binding_side_for,
};

/// Reflect every entry point of a validated module.
///
/// `lowering` is the report of S4's `lower_module_for_webgpu` run on this module (if any); it is
/// used to recover original SPIR-V sets/bindings and to flag lowered root constants.
pub fn reflect_module(
    module: &naga::Module,
    info: &ModuleInfo,
    lowering: Option<&LoweringReport>,
    convention: &RegisterConvention,
) -> Result<Vec<EntryPointReflection>, ReflectError> {
    (0..module.entry_points.len())
        .map(|index| reflect_entry_point(module, info, index, lowering, convention))
        .collect()
}

/// Maximum recursion depth when flattening nested structs for stage IO reflection.
const MAX_IO_STRUCT_DEPTH: usize = 32;

fn lookup_type(module: &naga::Module, handle: naga::Handle<naga::Type>) -> Option<&naga::Type> {
    (handle.index() < module.types.len()).then(|| &module.types[handle])
}

/// Reflect entry point `index` of a validated module (see [`reflect_module`]).
pub fn reflect_entry_point(
    module: &naga::Module,
    info: &ModuleInfo,
    index: usize,
    lowering: Option<&LoweringReport>,
    convention: &RegisterConvention,
) -> Result<EntryPointReflection, ReflectError> {
    let Some(ep) = module.entry_points.get(index) else {
        return Err(ReflectError::EntryPointIndexOutOfRange {
            index,
            count: module.entry_points.len(),
        });
    };
    let stage = match ep.stage {
        naga::ShaderStage::Vertex => ShaderStage::Vertex,
        naga::ShaderStage::Fragment => ShaderStage::Fragment,
        naga::ShaderStage::Compute => ShaderStage::Compute,
        other => {
            return Err(ReflectError::UnsupportedStage {
                entry_point: ep.name.clone(),
                stage: format!("{other:?}"),
            });
        }
    };
    let ep_info = info.get_entry_point(index);
    let gctx = module.to_ctx();

    let sampled_images: BTreeSet<usize> = ep_info
        .sampling_set
        .iter()
        .map(|key| key.image.index())
        .collect();

    let mut original_bindings: BTreeMap<(u32, u32), SpirvBinding> = BTreeMap::new();
    let mut root_constant_slots: BTreeSet<(u32, u32)> = BTreeSet::new();
    if let Some(report) = lowering {
        for remap in &report.bind_group_remaps {
            let candidate = SpirvBinding {
                set: remap.old_group,
                binding: remap.old_binding,
            };
            original_bindings
                .entry((remap.new_group, remap.new_binding))
                .and_modify(|existing| {
                    if candidate < *existing {
                        *existing = candidate;
                    }
                })
                .or_insert(candidate);
        }
        for remap in &report.push_constant_remaps {
            root_constant_slots.insert((remap.new_group, remap.new_binding));
        }
    }

    let mut bindings = Vec::new();
    let mut requires_lowering = Vec::new();

    for (handle, var) in module.global_variables.iter() {
        if ep_info[handle].is_empty() {
            continue;
        }
        let label = var.name.as_deref().unwrap_or("<unnamed>");

        if var.space == AddressSpace::Immediate {
            let size = lookup_type(module, var.ty)
                .and_then(|ty| ty.inner.try_size(gctx))
                .unwrap_or(0);
            requires_lowering.push(LoweringNeed {
                kind: LoweringKind::PushConstants,
                group: None,
                binding: None,
                detail: format!(
                    "push-constant block '{label}' ({size} bytes) must be lowered to a uniform buffer"
                ),
            });
            continue;
        }
        let Some(res_binding) = var.binding else {
            continue;
        };
        let (group, binding) = (res_binding.group, res_binding.binding);
        if group >= MAX_REFLECTED_GROUPS {
            return Err(ReflectError::GroupIndexTooLarge {
                group,
                max: MAX_REFLECTED_GROUPS,
            });
        }
        let Some(var_ty) = lookup_type(module, var.ty) else {
            return Err(ReflectError::FrontEnd(format!(
                "global variable '{label}' references out-of-range type handle"
            )));
        };

        let (element_ty, binding_array) = match var_ty.inner {
            TypeInner::BindingArray { base, size } => (
                base,
                Some(match size {
                    ArraySize::Constant(n) => BindingArraySize::Fixed(n.get()),
                    ArraySize::Pending(_) | ArraySize::Dynamic => BindingArraySize::Unbounded,
                }),
            ),
            _ => (var.ty, None),
        };
        let Some(element_type) = lookup_type(module, element_ty) else {
            return Err(ReflectError::FrontEnd(format!(
                "global variable '{label}' references out-of-range element type handle"
            )));
        };
        let element = &element_type.inner;

        let (resource, class, mut layout) = match var.space {
            AddressSpace::Uniform => (
                ResourceKind::Buffer,
                Some(RegisterClass::B),
                buffer_layout(BufferBindingType::Uniform, element, gctx),
            ),
            AddressSpace::Storage { access } => {
                let writable = access.intersects(StorageAccess::STORE | StorageAccess::ATOMIC);
                let buffer_ty = if writable {
                    BufferBindingType::Storage
                } else {
                    BufferBindingType::ReadOnlyStorage
                };
                (
                    ResourceKind::Buffer,
                    Some(if writable {
                        RegisterClass::U
                    } else {
                        RegisterClass::T
                    }),
                    buffer_layout(buffer_ty, element, gctx),
                )
            }
            AddressSpace::Handle => match *element {
                TypeInner::Sampler { comparison } => (
                    ResourceKind::Sampler,
                    Some(RegisterClass::S),
                    Ok(BindingLayout::Sampler {
                        ty: if comparison {
                            SamplerBindingType::Comparison
                        } else {
                            SamplerBindingType::Filtering
                        },
                    }),
                ),
                TypeInner::Image {
                    dim,
                    arrayed,
                    class,
                } => image_layout(
                    dim,
                    arrayed,
                    class,
                    sampled_images.contains(&handle.index()),
                ),
                TypeInner::AccelerationStructure { .. } => (
                    ResourceKind::AccelerationStructure,
                    Some(RegisterClass::T),
                    Err((
                        LoweringKind::UnsupportedResource,
                        "acceleration structures are not available in WebGPU".to_string(),
                    )),
                ),
                _ => continue,
            },
            _ => continue,
        };

        if let Some(size) = binding_array {
            let (kind, count) = match size {
                BindingArraySize::Fixed(n) => (LoweringKind::BindingArray, n.to_string()),
                BindingArraySize::Unbounded => {
                    (LoweringKind::UnboundedBindingArray, "unbounded".to_string())
                }
            };
            layout = Err((
                kind,
                format!(
                    "binding_array ({count} elements) has no baseline WebGPU layout; lower to bounded individual bindings or a texture array"
                ),
            ));
        }

        let root_constants = root_constant_slots.contains(&(group, binding));
        let spirv = if root_constants {
            None
        } else {
            Some(
                original_bindings
                    .get(&(group, binding))
                    .copied()
                    .unwrap_or(SpirvBinding {
                        set: group,
                        binding,
                    }),
            )
        };
        let register = match (spirv, class) {
            (Some(spirv), Some(class)) => convention.register_for(class, spirv.set, spirv.binding),
            _ => None,
        };

        let layout = match layout {
            Ok(layout) => Some(layout),
            Err((kind, detail)) => {
                requires_lowering.push(LoweringNeed {
                    kind,
                    group: Some(group),
                    binding: Some(binding),
                    detail: format!("'{label}': {detail}"),
                });
                None
            }
        };

        bindings.push(ReflectedBinding {
            group,
            binding,
            name: var.name.clone(),
            resource,
            layout,
            binding_array,
            register,
            spirv,
            root_constants,
        });
    }

    bindings.sort();

    let mut seen_slots: BTreeMap<(u32, u32), BindingSide> = BTreeMap::new();
    for b in &bindings {
        let side = binding_side_for(stage, &ep.name, b);
        if let Some(first) = seen_slots.get(&(b.group, b.binding)) {
            return Err(ReflectError::BindingConflict {
                group: b.group,
                binding: b.binding,
                first: Box::new(first.clone()),
                second: Box::new(side),
            });
        }
        seen_slots.insert((b.group, b.binding), side);
    }

    let mut vertex_inputs = Vec::new();
    let mut fragment_outputs = Vec::new();
    match stage {
        ShaderStage::Vertex => {
            for arg in &ep.function.arguments {
                collect_io(module, arg.ty, arg.binding.as_ref(), 0, &mut vertex_inputs);
            }
            vertex_inputs.sort();
            for io in &vertex_inputs {
                if io.vertex_format.is_none() {
                    requires_lowering.push(LoweringNeed {
                        kind: LoweringKind::VertexInputFormat,
                        group: None,
                        binding: None,
                        detail: format!(
                            "vertex input @location({}) of type {} has no GPUVertexFormat",
                            io.location, io.wgsl_type
                        ),
                    });
                }
            }
        }
        ShaderStage::Fragment => {
            if let Some(result) = &ep.function.result {
                collect_io(
                    module,
                    result.ty,
                    result.binding.as_ref(),
                    0,
                    &mut fragment_outputs,
                );
            }
            fragment_outputs.sort();
            for io in &mut fragment_outputs {
                io.vertex_format = None;
            }
        }
        ShaderStage::Compute => {}
    }

    let workgroup_size = if stage == ShaderStage::Compute {
        if ep.workgroup_size_overrides.is_some() {
            requires_lowering.push(LoweringNeed {
                kind: LoweringKind::OverridableWorkgroupSize,
                group: None,
                binding: None,
                detail: "workgroup_size depends on pipeline-overridable constants".to_string(),
            });
            None
        } else {
            Some(ep.workgroup_size)
        }
    } else {
        None
    };

    requires_lowering.sort();
    requires_lowering.dedup();

    Ok(EntryPointReflection {
        name: ep.name.clone(),
        stage,
        bindings,
        vertex_inputs,
        fragment_outputs,
        workgroup_size,
        requires_lowering,
    })
}

type LayoutResult = Result<BindingLayout, (LoweringKind, String)>;

fn buffer_layout(
    ty: BufferBindingType,
    element: &TypeInner,
    gctx: naga::proc::GlobalCtx<'_>,
) -> LayoutResult {
    match element.try_size(gctx) {
        Some(size) if size > 0 => Ok(BindingLayout::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: u64::from(size),
        }),
        Some(_) => Err((
            LoweringKind::UnsupportedResource,
            format!(
                "zero-size {} buffer binding has no valid WebGPU buffer layout",
                ty.as_str()
            ),
        )),
        None => Err((
            LoweringKind::UnsupportedResource,
            format!(
                "unsized or overflowing {} buffer binding has no valid WebGPU buffer layout",
                ty.as_str()
            ),
        )),
    }
}

fn image_layout(
    dim: ImageDimension,
    arrayed: bool,
    class: ImageClass,
    sampled_with_sampler: bool,
) -> (ResourceKind, Option<RegisterClass>, LayoutResult) {
    let view_dimension = match (dim, arrayed) {
        (ImageDimension::D1, false) => Some(TextureViewDimension::D1),
        (ImageDimension::D2, false) => Some(TextureViewDimension::D2),
        (ImageDimension::D2, true) => Some(TextureViewDimension::D2Array),
        (ImageDimension::Cube, false) => Some(TextureViewDimension::Cube),
        (ImageDimension::Cube, true) => Some(TextureViewDimension::CubeArray),
        (ImageDimension::D3, false) => Some(TextureViewDimension::D3),
        (ImageDimension::D1 | ImageDimension::D3, true) => None,
    };
    let unsupported_dim = || {
        (
            LoweringKind::UnsupportedViewDimension,
            format!(
                "{dim:?}{} texture has no WebGPU view dimension",
                if arrayed { " array" } else { "" }
            ),
        )
    };

    match class {
        ImageClass::Sampled { kind, multi } => {
            let sample_type = match kind {
                ScalarKind::Float if sampled_with_sampler && !multi => TextureSampleType::Float,
                ScalarKind::Float => TextureSampleType::UnfilterableFloat,
                ScalarKind::Sint => TextureSampleType::Sint,
                ScalarKind::Uint => TextureSampleType::Uint,
                other => {
                    return (
                        ResourceKind::Texture,
                        Some(RegisterClass::T),
                        Err((
                            LoweringKind::UnsupportedResource,
                            format!("texture sample kind {other:?} has no GPUTextureSampleType"),
                        )),
                    );
                }
            };
            (
                ResourceKind::Texture,
                Some(RegisterClass::T),
                texture_layout(sample_type, view_dimension, multi).ok_or_else(unsupported_dim),
            )
        }
        ImageClass::Depth { multi } => (
            ResourceKind::Texture,
            Some(RegisterClass::T),
            texture_layout(TextureSampleType::Depth, view_dimension, multi)
                .ok_or_else(unsupported_dim),
        ),
        ImageClass::Storage { format, access } => {
            let layout = if access.contains(StorageAccess::ATOMIC) {
                Err((
                    LoweringKind::UnsupportedResource,
                    "atomic storage textures are not available in WebGPU".to_string(),
                ))
            } else {
                let access = match (
                    access.contains(StorageAccess::LOAD),
                    access.contains(StorageAccess::STORE),
                ) {
                    (true, true) => StorageTextureAccess::ReadWrite,
                    (false, true) => StorageTextureAccess::WriteOnly,
                    _ => StorageTextureAccess::ReadOnly,
                };
                match view_dimension {
                    Some(
                        view_dimension @ (TextureViewDimension::D1
                        | TextureViewDimension::D2
                        | TextureViewDimension::D2Array
                        | TextureViewDimension::D3),
                    ) => {
                        if storage_format_supported(format, access) {
                            Ok(BindingLayout::StorageTexture {
                                access,
                                format: storage_format_name(format),
                                view_dimension,
                            })
                        } else {
                            Err((
                                LoweringKind::StorageTextureFormat,
                                format!(
                                    "storage texture format {} with {} access is not supported by WebGPU core",
                                    storage_format_name(format),
                                    access.as_str()
                                ),
                            ))
                        }
                    }
                    _ => Err(unsupported_dim()),
                }
            };
            (ResourceKind::StorageTexture, Some(RegisterClass::U), layout)
        }
        ImageClass::External => (
            ResourceKind::ExternalTexture,
            Some(RegisterClass::T),
            Err((
                LoweringKind::UnsupportedResource,
                "external textures are not produced for D3D shaders".to_string(),
            )),
        ),
    }
}

fn texture_layout(
    sample_type: TextureSampleType,
    view_dimension: Option<TextureViewDimension>,
    multisampled: bool,
) -> Option<BindingLayout> {
    let view_dimension = view_dimension?;
    if multisampled && view_dimension != TextureViewDimension::D2 {
        return None;
    }
    Some(BindingLayout::Texture {
        sample_type,
        view_dimension,
        multisampled,
    })
}

/// WebGPU core storage texture formats (`read-write` only for the `r32*` formats).
fn storage_format_supported(format: StorageFormat, access: StorageTextureAccess) -> bool {
    use StorageFormat as F;
    if access == StorageTextureAccess::ReadWrite {
        return matches!(format, F::R32Uint | F::R32Sint | F::R32Float);
    }
    matches!(
        format,
        F::Rgba8Unorm
            | F::Rgba8Snorm
            | F::Rgba8Uint
            | F::Rgba8Sint
            | F::Rgba16Uint
            | F::Rgba16Sint
            | F::Rgba16Float
            | F::R32Uint
            | F::R32Sint
            | F::R32Float
            | F::Rg32Uint
            | F::Rg32Sint
            | F::Rg32Float
            | F::Rgba32Uint
            | F::Rgba32Sint
            | F::Rgba32Float
    )
}

/// `GPUTextureFormat` name of a Naga storage format.
fn storage_format_name(format: StorageFormat) -> &'static str {
    use StorageFormat as F;
    match format {
        F::R8Unorm => "r8unorm",
        F::R8Snorm => "r8snorm",
        F::R8Uint => "r8uint",
        F::R8Sint => "r8sint",
        F::R16Uint => "r16uint",
        F::R16Sint => "r16sint",
        F::R16Float => "r16float",
        F::Rg8Unorm => "rg8unorm",
        F::Rg8Snorm => "rg8snorm",
        F::Rg8Uint => "rg8uint",
        F::Rg8Sint => "rg8sint",
        F::R32Uint => "r32uint",
        F::R32Sint => "r32sint",
        F::R32Float => "r32float",
        F::Rg16Uint => "rg16uint",
        F::Rg16Sint => "rg16sint",
        F::Rg16Float => "rg16float",
        F::Rgba8Unorm => "rgba8unorm",
        F::Rgba8Snorm => "rgba8snorm",
        F::Rgba8Uint => "rgba8uint",
        F::Rgba8Sint => "rgba8sint",
        F::Bgra8Unorm => "bgra8unorm",
        F::Rgb10a2Uint => "rgb10a2uint",
        F::Rgb10a2Unorm => "rgb10a2unorm",
        F::Rg11b10Ufloat => "rg11b10ufloat",
        F::R64Uint => "r64uint",
        F::Rg32Uint => "rg32uint",
        F::Rg32Sint => "rg32sint",
        F::Rg32Float => "rg32float",
        F::Rgba16Uint => "rgba16uint",
        F::Rgba16Sint => "rgba16sint",
        F::Rgba16Float => "rgba16float",
        F::Rgba32Uint => "rgba32uint",
        F::Rgba32Sint => "rgba32sint",
        F::Rgba32Float => "rgba32float",
        F::R16Unorm => "r16unorm",
        F::R16Snorm => "r16snorm",
        F::Rg16Unorm => "rg16unorm",
        F::Rg16Snorm => "rg16snorm",
        F::Rgba16Unorm => "rgba16unorm",
        F::Rgba16Snorm => "rgba16snorm",
    }
}

fn collect_io(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    binding: Option<&Binding>,
    depth: usize,
    out: &mut Vec<ShaderIo>,
) {
    if depth > MAX_IO_STRUCT_DEPTH {
        return;
    }
    let Some(resolved_ty) = lookup_type(module, ty) else {
        return;
    };
    match binding {
        Some(Binding::Location { location, .. }) => {
            let (wgsl_type, vertex_format) = io_type(&resolved_ty.inner);
            out.push(ShaderIo {
                location: *location,
                wgsl_type,
                vertex_format,
            });
        }
        Some(Binding::BuiltIn(_)) => {}
        None => {
            if let TypeInner::Struct { members, .. } = &resolved_ty.inner {
                for member in members {
                    collect_io(module, member.ty, member.binding.as_ref(), depth + 1, out);
                }
            }
        }
    }
}

fn io_type(inner: &TypeInner) -> (String, Option<&'static str>) {
    let (scalar, components) = match *inner {
        TypeInner::Scalar(scalar) => (scalar, 1u32),
        TypeInner::Vector { size, scalar } => (scalar, size as u32),
        _ => return ("unknown".to_string(), None),
    };
    let scalar_name = match (scalar.kind, scalar.width) {
        (ScalarKind::Float, 4) => "f32",
        (ScalarKind::Float, 2) => "f16",
        (ScalarKind::Sint, 4) => "i32",
        (ScalarKind::Uint, 4) => "u32",
        (ScalarKind::Bool, _) => "bool",
        _ => return ("unknown".to_string(), None),
    };
    let wgsl_type = if components == 1 {
        scalar_name.to_string()
    } else {
        format!("vec{components}<{scalar_name}>")
    };
    let format = match (scalar_name, components) {
        ("f32", 1) => Some("float32"),
        ("f32", 2) => Some("float32x2"),
        ("f32", 3) => Some("float32x3"),
        ("f32", 4) => Some("float32x4"),
        ("f16", 2) => Some("float16x2"),
        ("f16", 4) => Some("float16x4"),
        ("u32", 1) => Some("uint32"),
        ("u32", 2) => Some("uint32x2"),
        ("u32", 3) => Some("uint32x3"),
        ("u32", 4) => Some("uint32x4"),
        ("i32", 1) => Some("sint32"),
        ("i32", 2) => Some("sint32x2"),
        ("i32", 3) => Some("sint32x3"),
        ("i32", 4) => Some("sint32x4"),
        _ => None,
    };
    (wgsl_type, format)
}

/// Convert SPIR-V exactly like `convert` and reflect the converted entry point.
///
/// The shader must convert successfully (errors are `convert`'s own classification), so the
/// reflected set always matches what `shader-index.json` lists. The returned hash is the same
/// FNV-1a 64 hash `convert` uses.
pub fn reflect_spirv_bytes(
    spirv_bytes: &[u8],
    options: &ConvertOptions,
    convention: &RegisterConvention,
) -> Result<ShaderReflection, ReflectError> {
    let converted =
        convert_spirv_bytes_with_options(spirv_bytes, options).map_err(ReflectError::Conversion)?;

    // `convert` only returns WGSL, so re-run its front end to obtain the validated Naga IR.
    let (sanitized, _) = sanitize_spirv_bytes(spirv_bytes, &options.sanitize_options())
        .map_err(|err| ReflectError::FrontEnd(err.to_string()))?;
    let spv_options = spv::Options {
        adjust_coordinate_space: true,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    let mut module = spv::parse_u8_slice(&sanitized, &spv_options)
        .map_err(|err| ReflectError::FrontEnd(err.to_string()))?;
    let lowering = if options.lower_for_webgpu {
        lower_module_for_webgpu(&mut module)
    } else {
        LoweringReport::default()
    };
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .map_err(|err| ReflectError::FrontEnd(err.emit_to_string("")))?;

    // `convert` emits the first entry point.
    let entry = reflect_entry_point(&module, &info, 0, Some(&lowering), convention)?;
    debug_assert_eq!(entry.name, converted.entry_point);
    Ok(ShaderReflection {
        hash: converted.hash,
        entry,
    })
}
