//! Structural deduplication of aliased Naga `@group/@binding` globals.

use naga::{
    AddressSpace, ArraySize, GlobalVariable, Handle, ImageClass, Module, Scalar, StorageAccess,
    Type, TypeInner,
};

use super::{
    GlobalAction, KnownTableSgprs, RUNTIME_OWNED_GROUP, SlotIndex, dedup_alias_source,
    merge_lane_max_count,
    rebuild_globals_with_remap, sync_bindings_with_module,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

/// Structural element-type key for deduplicating uniform buffer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum UniformElemKey {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }`.
    CbvVec4U32Struct,
    /// Exact Naga type handle for general uniform buffers.
    TypeHandle(Handle<naga::Type>),
}

/// Structural element-type key for deduplicating storage buffer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum StorageElemKey {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }` (promoted CBV layout).
    CbvVec4U32Struct,
    /// `struct S* { data: array<u32> }` (runtime-sized single-field `u32` buffer struct).
    RuntimeU32Struct,
    /// Exact Naga type handle (e.g. `array<u32>`, `array<atomic<u32>>`).
    TypeHandle(Handle<naga::Type>),
}

/// Deduplication key for compatible bound [`GlobalVariable`] declarations in a [`naga::Module`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ModuleDedupKey {
    Uniform {
        source: WgslBindingSource,
        elem_key: UniformElemKey,
    },
    Storage {
        source: WgslBindingSource,
        elem_key: StorageElemKey,
    },
    SampledImage {
        source: WgslBindingSource,
        dim: naga::ImageDimension,
        arrayed: bool,
        class: ImageClass,
    },
    StorageImage {
        source: WgslBindingSource,
        dim: naga::ImageDimension,
        arrayed: bool,
        format: naga::StorageFormat,
        access: StorageAccess,
    },
    Sampler {
        source: WgslBindingSource,
        comparison: bool,
    },
}

pub(super) fn is_rdna2_cbv_vec4_u32_struct(module: &Module, ty: Handle<naga::Type>) -> Option<u32> {
    let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        return None;
    };
    if members.len() != 1 || members[0].offset != 0 {
        return None;
    }
    let TypeInner::Array {
        base,
        size: naga::ArraySize::Constant(count),
        stride: 16,
    } = module.types[members[0].ty].inner
    else {
        return None;
    };
    match module.types[base].inner {
        TypeInner::Vector {
            size: naga::VectorSize::Quad,
            scalar: naga::Scalar::U32,
        } => Some(count.get()),
        _ => None,
    }
}

pub(super) fn is_runtime_u32_struct(module: &Module, ty: Handle<naga::Type>) -> bool {
    let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        return false;
    };
    if members.len() != 1 || members[0].offset != 0 {
        return false;
    }
    is_runtime_u32_storage_array(module, members[0].ty)
}

pub(super) struct DedupEntry {
    key: ModuleDedupKey,
    slot: (u32, u32),
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    storage_access: StorageAccess,
    ty: Handle<naga::Type>,
    cbv_vec4_count: u32,
}

/// Deduplicate bound `@group/@binding` globals in `module` (and matching `bindings`) that refer
/// to the exact same canonical [`WgslBindingSource`] and have compatible WGSL resource types.
///
/// * Never merges unresolved (`source: None`) bindings.
/// * Never merges runtime-owned group-3 bindings.
/// * For duplicate storage buffers with the same source and element type, upgrades the surviving
///   global to `LOAD | STORE` (`kind: "storage"`) if either copy is writable.
/// * For duplicate `Rdna2Cbv` uniform structs with the same source, keeps the larger `vec4`
///   array type and max `min_binding_size_bytes` / `highest_vec4_offset`.
///
/// Returns the number of folded duplicate bindings.
pub fn deduplicate_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    if bindings.len() < 2 || module.global_variables.len() < 2 {
        return 0;
    }

    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let mut entries: Vec<DedupEntry> = Vec::with_capacity(module.global_variables.len());
    {
        let slot_index = SlotIndex::new(bindings);
        for (handle, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            let canon_src =
                dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            let (dedup_key, storage_access, cbv_vec4_count) = match var.space {
                AddressSpace::Uniform => {
                    let (elem_key, cnt) =
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (UniformElemKey::CbvVec4U32Struct, cnt)
                        } else {
                            (UniformElemKey::TypeHandle(var.ty), 0)
                        };
                    (
                        Some(ModuleDedupKey::Uniform {
                            source: canon_src,
                            elem_key,
                        }),
                        StorageAccess::empty(),
                        cnt,
                    )
                }
                AddressSpace::Storage { access } => {
                    let (elem_key, cnt) =
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (StorageElemKey::CbvVec4U32Struct, cnt)
                        } else if is_runtime_u32_struct(module, var.ty) {
                            (StorageElemKey::RuntimeU32Struct, 0)
                        } else {
                            (StorageElemKey::TypeHandle(var.ty), 0)
                        };
                    (
                        Some(ModuleDedupKey::Storage {
                            source: canon_src,
                            elem_key,
                        }),
                        access,
                        cnt,
                    )
                }
                AddressSpace::Handle => {
                    let key = match module.types[var.ty].inner {
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Storage { format, access },
                        } => Some(ModuleDedupKey::StorageImage {
                            source: canon_src,
                            dim,
                            arrayed,
                            format,
                            access,
                        }),
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class,
                        } => Some(ModuleDedupKey::SampledImage {
                            source: canon_src,
                            dim,
                            arrayed,
                            class,
                        }),
                        TypeInner::Sampler { comparison } => Some(ModuleDedupKey::Sampler {
                            source: canon_src,
                            comparison,
                        }),
                        _ => None,
                    };
                    (key, StorageAccess::empty(), 0)
                }
                _ => (None, StorageAccess::empty(), 0),
            };
            let Some(key) = dedup_key else {
                continue;
            };
            entries.push(DedupEntry {
                key,
                slot: (rb.group, rb.binding),
                handle,
                b_idx,
                storage_access,
                ty: var.ty,
                cbv_vec4_count,
            });
        }
    }

    if entries.len() < 2 {
        return 0;
    }

    // Group identical keys with ascending `(group, binding)` so the first entry of each run is
    // deterministically the lowest-slot primary.
    entries.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.slot.cmp(&b.slot)));

    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut folded = 0usize;
    let mut primary_idx = 0usize;

    for i in 1..entries.len() {
        let (left, right) = entries.split_at_mut(i);
        let primary = &mut left[primary_idx];
        let dup = &right[0];
        if dup.key != primary.key {
            primary_idx = i;
            continue;
        }

        if actions.is_empty() {
            actions.resize(module.global_variables.len(), GlobalAction::Keep);
        }
        actions[dup.handle.index()] = GlobalAction::Redirect(primary.handle);
        folded += 1;
        let dup_src = bindings[dup.b_idx].source;
        merge_lane_max_count(&mut bindings[primary.b_idx].source, dup_src);

        match primary.key {
            ModuleDedupKey::Storage { elem_key, .. } => {
                let merged = primary.storage_access | dup.storage_access;
                if merged != primary.storage_access {
                    primary.storage_access = merged;
                    if let AddressSpace::Storage {
                        access: ref mut cur,
                    } = module.global_variables[primary.handle].space
                    {
                        *cur = merged;
                    }
                }
                if merged.contains(StorageAccess::STORE) {
                    bindings[primary.b_idx].kind = "storage";
                }
                if elem_key == StorageElemKey::CbvVec4U32Struct
                    && dup.cbv_vec4_count > primary.cbv_vec4_count
                {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
            }
            ModuleDedupKey::Uniform { elem_key, .. } => {
                if elem_key == UniformElemKey::CbvVec4U32Struct
                    && dup.cbv_vec4_count > primary.cbv_vec4_count
                {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
                let dup_min = bindings[dup.b_idx].min_binding_size_bytes;
                let dup_high = bindings[dup.b_idx].highest_vec4_offset;
                if let Some(d_min) = dup_min {
                    let p_min = bindings[primary.b_idx].min_binding_size_bytes.unwrap_or(0);
                    bindings[primary.b_idx].min_binding_size_bytes = Some(p_min.max(d_min));
                }
                if let Some(d_hi) = dup_high {
                    let p_hi = bindings[primary.b_idx].highest_vec4_offset.unwrap_or(0);
                    bindings[primary.b_idx].highest_vec4_offset = Some(p_hi.max(d_hi));
                }
            }
            _ => {}
        }
    }

    if folded > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }

    folded
}


#[inline]
pub(super) fn is_runtime_u32_storage_array(module: &Module, ty: Handle<Type>) -> bool {
    let Some(t) = (ty.index() < module.types.len()).then(|| &module.types[ty]) else {
        return false;
    };
    let TypeInner::Array {
        base,
        size: ArraySize::Dynamic,
        stride: 4,
    } = t.inner
    else {
        return false;
    };
    base.index() < module.types.len()
        && matches!(module.types[base].inner, TypeInner::Scalar(Scalar::U32))
}
