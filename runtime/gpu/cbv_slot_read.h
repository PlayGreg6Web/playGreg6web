#pragma once

// RDNA2 SMEM (s_buffer_load_dword) constant-buffer descriptor (V#) decoding, fine-grained
// CbvUnavailable diagnostics, and ExecuteCommandLists-time CBV/index-chain heap-slot refresh (#2419).
//
// On GFX10/RDNA2, scalar buffer loads read base[47:0], stride[13:0], num_records[31:0],
// oob_select[1:0], and type[1:0] == 0, while completely ignoring dst_sel, format (BUF_FMT),
// index_stride, add_tid_enable, resource_level, and reserved MUBUF bits.

#include <bit>
#include <cstdint>
#include <span>
#include <vector>

#include "gpu/dyn_index_join.h"
#include "gpu/gfx10_descriptors.h"

namespace playgta6::gpu::cbv_slot_read {

// Decodes a 4-dword (16-byte) RDNA2 V# descriptor for scalar buffer loads (`s_buffer_load_*`).
// Returns false for zero slots, non-buffer descriptors (image T# / BVH where type != 0),
// zero base addresses, or disabled-offset-OOB descriptors with num_records == 0.
// On success sets `*gpu_va` to the 48-bit buffer base and `*byte_size` to the byte bound
// (`0` means unbounded, e.g. `Oob::NumRecords0` or `Oob::IndexOnly` with `stride == 0` and
// `num_records != 0`, since SMEM has no vector index).
inline bool decode_smem_buffer_va_and_size(const uint32_t words[gfx10::kBufferDwords],
                                           uint64_t* gpu_va,
                                           uint64_t* byte_size) noexcept {
    if (words == nullptr || gpu_va == nullptr || byte_size == nullptr) {
        return false;
    }
    if ((words[0] | words[1] | words[2] | words[3]) == 0u) {
        return false;
    }
    // Buffer V# has SQ_BUF_RSRC_WORD3[31:30] == 0; image T# (type 8..15) and BVH (type 8)
    // have bit 31 set, so checking (words[3] >> 30) != 0 rejects all non-buffer descriptors.
    if ((words[3] >> 30) != 0u) {
        return false;
    }
    const gfx10::BufferResource b = gfx10::decode_buffer(words);
    const bool no_offset_oob = (b.oob_select == gfx10::Oob::NumRecords0) ||
                               (b.oob_select == gfx10::Oob::IndexOnly && b.stride == 0u);
    if (b.base == 0 || (no_offset_oob && b.num_records == 0u)) {
        return false;
    }
    *gpu_va = b.base;
    if (no_offset_oob) {
        *byte_size = 0ull;
    } else if (b.stride != 0u) {
        *byte_size = uint64_t{b.num_records} * uint64_t{b.stride};
    } else {
        *byte_size = uint64_t{b.num_records};
    }
    return true;
}

// Fine-grained failure sub-reasons for `dyn_index::Fallback::CbvUnavailable` (failure-path-only).
enum class CbvFailReason : uint8_t {
    None = 0,
    ConstUnset,
    ConstOob,
    RootUnset,
    RootUnreadable,
    TableUnset,
    TableBadDesc,
    TableOob,
    TableUnreadable,
    Count
};

inline const char* cbv_fail_reason_name(CbvFailReason r) noexcept {
    switch (r) {
    case CbvFailReason::ConstUnset: return "const_unset";
    case CbvFailReason::ConstOob: return "const_oob";
    case CbvFailReason::RootUnset: return "root_unset";
    case CbvFailReason::RootUnreadable: return "root_unreadable";
    case CbvFailReason::TableUnset: return "table_unset";
    case CbvFailReason::TableBadDesc: return "table_bad_desc";
    case CbvFailReason::TableOob: return "table_oob";
    case CbvFailReason::TableUnreadable: return "table_unreadable";
    default: return "none";
    }
}

// Defined in `dyn_index_join.cpp` alongside `dyn_index::report_json()` and `reset_counters()`.
void note_cbv_unavailable_reason(CbvFailReason reason) noexcept;
void note_refresh_resolved(uint64_t count = 1) noexcept;

// CbvRefreshArg::kind encoding stored inside `CachedBindGroup::CbvHeapRefresh::args`.
inline constexpr uint8_t kRefreshArgTable = 1u;
inline constexpr uint8_t kRefreshArgRootVa = 2u;
inline constexpr uint8_t kRefreshArgConsts = 3u;

inline bool is_cbv_driven_heap_entry(const d3d12_state::PlanEntry& p) noexcept {
    if (p.source != d3d12_state::PlanSource::HeapIndexed) {
        return false;
    }
    if (p.index_chain != 0u) {
        const dyn_index::JoinedChain* c = dyn_index::joined_chain(p.index_chain);
        return c != nullptr && !c->cbvs.empty();
    }
    return p.heap_index_source != d3d12_state::HeapIndexSource::RootConstantIndex &&
           p.heap_index_source != d3d12_state::HeapIndexSource::Constant;
}

inline uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

// Mixes the root arguments referenced by one CBV-driven HeapIndexed PlanEntry into a key hash.
// Used on recording-time misses (CbvUnavailable) or slot 0 so draws with distinct CBV tables or
// root addresses do not collide onto a single CachedBindGroup before ExecuteCommandLists refresh.
inline uint64_t hash_cbv_entry_inputs(const d3d12_state::RootArgumentState& state,
                                      d3d12_state::BindPoint bind_point,
                                      const d3d12_state::PlanEntry& p) noexcept {
    using namespace d3d12_state;
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix_param = [&](uint32_t param, HeapIndexSource src) {
        if (param == kNoIndex) {
            return;
        }
        const RootArgument& arg = state.argument(bind_point, param);
        h = mix_u64(h, (uint64_t{param} << 8) | (arg.is_set ? 1ull : 0ull));
        if (!arg.is_set) {
            return;
        }
        if (src == HeapIndexSource::CbTable && arg.heap != nullptr) {
            h = mix_u64(h, arg.heap->gpu_handle(arg.base_index).ptr);
        } else if (src == HeapIndexSource::CbRootDescriptor) {
            h = mix_u64(h, arg.gpu_address);
        } else if (src == HeapIndexSource::CbRootConstants) {
            for (uint32_t v : state.root_constants(bind_point, param)) {
                h = mix_u64(h, v);
            }
        }
    };
    if (p.index_chain != 0u) {
        if (const dyn_index::JoinedChain* chain = dyn_index::joined_chain(p.index_chain)) {
            for (const dyn_index::CbvRef& c : chain->cbvs) {
                mix_param(c.parameter, c.source);
            }
            for (const dyn_index::SgprRef& s : chain->sgprs) {
                const auto vals = state.root_constants(bind_point, s.parameter);
                const uint32_t v = s.dword < vals.size() ? vals[s.dword] : 0u;
                h = mix_u64(h, (uint64_t{s.parameter} << 32) | (uint64_t{s.dword} << 16) ^ v);
            }
        }
        return h;
    }
    mix_param(p.root_parameter_index, p.heap_index_source);
    if (p.cb_index_stride != 0u && p.cb_index_parameter != kNoIndex) {
        const auto vals = state.root_constants(bind_point, p.cb_index_parameter);
        h = mix_u64(h, p.cb_index_dword < vals.size() ? vals[p.cb_index_dword] : 0u);
    }
    if (p.cb_outer_stride != 0u) {
        mix_param(p.cb_outer_parameter, p.cb_outer_source);
        if (p.cb_outer_index_stride != 0u && p.cb_outer_index_parameter != kNoIndex) {
            const auto vals = state.root_constants(bind_point, p.cb_outer_index_parameter);
            h = mix_u64(h, p.cb_outer_index_dword < vals.size() ? vals[p.cb_outer_index_dword] : 0u);
        }
    }
    return h;
}

// Captures the minimal root-argument + bound-heap snapshot needed to re-evaluate CBV-driven
// HeapIndexed entries at ExecuteCommandLists time. Zero DescriptorSlotSource reads here.
inline void capture_cbv_heap_refresh(const d3d12_state::RootArgumentState& state,
                                     d3d12_state::BindPoint bind_point,
                                     const d3d12_state::BindGroupPlan& plan,
                                     d3d12_state::CachedBindGroup::CbvHeapRefresh* out) {
    using namespace d3d12_state;
    out->clear();
    if (!plan.has_heap_indexed()) {
        return;
    }
    bool any = false;
    for (const PlanEntry& p : plan.entries()) {
        if (is_cbv_driven_heap_entry(p)) {
            any = true;
            break;
        }
    }
    if (!any) {
        return;
    }
    out->active = true;
    if (const DescriptorHeap* rh = state.bound_heap(DescriptorHeapType::CbvSrvUav)) {
        out->res_heap = rh->gpu_handle(0).ptr;
    }
    if (const DescriptorHeap* sh = state.bound_heap(DescriptorHeapType::Sampler)) {
        out->smp_heap = sh->gpu_handle(0).ptr;
    }
    auto add_param = [&](uint32_t param, uint8_t want_kind) {
        if (param == kNoIndex) {
            return;
        }
        for (const auto& existing : out->args) {
            if (existing.param == param) {
                return;
            }
        }
        const RootArgument& arg = state.argument(bind_point, param);
        CachedBindGroup::CbvRefreshArg ra{};
        ra.param = param;
        if (want_kind == kRefreshArgConsts) {
            const auto vals = state.root_constants(bind_point, param);
            ra.kind = kRefreshArgConsts;
            ra.val = out->consts.size();
            ra.count = static_cast<uint32_t>(vals.size());
            // Encode arg.is_set in bit 31 of count (root constants <= 64 dwords).
            if (arg.is_set) {
                ra.count |= 0x80000000u;
            }
            out->consts.insert(out->consts.end(), vals.begin(), vals.end());
            out->args.push_back(ra);
            return;
        }
        if (!arg.is_set) {
            out->args.push_back(ra);
            return;
        }
        if (want_kind == kRefreshArgTable && arg.heap != nullptr) {
            ra.kind = kRefreshArgTable;
            ra.val = arg.heap->gpu_handle(arg.base_index).ptr;
        } else if (want_kind == kRefreshArgRootVa) {
            ra.kind = kRefreshArgRootVa;
            ra.val = arg.gpu_address;
        }
        out->args.push_back(ra);
    };
    auto kind_for = [](HeapIndexSource s) -> uint8_t {
        if (s == HeapIndexSource::CbTable) return kRefreshArgTable;
        if (s == HeapIndexSource::CbRootDescriptor) return kRefreshArgRootVa;
        if (s == HeapIndexSource::CbRootConstants) return kRefreshArgConsts;
        return 0u;
    };
    for (const PlanEntry& p : plan.entries()) {
        if (!is_cbv_driven_heap_entry(p)) {
            continue;
        }
        if (p.index_chain != 0u) {
            if (const dyn_index::JoinedChain* chain = dyn_index::joined_chain(p.index_chain)) {
                for (const dyn_index::CbvRef& c : chain->cbvs) {
                    add_param(c.parameter, kind_for(c.source));
                }
                for (const dyn_index::SgprRef& s : chain->sgprs) {
                    add_param(s.parameter, kRefreshArgConsts);
                }
            }
            continue;
        }
        add_param(p.root_parameter_index, kind_for(p.heap_index_source));
        if (p.cb_index_stride != 0u) {
            add_param(p.cb_index_parameter, kRefreshArgConsts);
        }
        if (p.cb_outer_stride != 0u) {
            add_param(p.cb_outer_parameter, kind_for(p.cb_outer_source));
            if (p.cb_outer_index_stride != 0u) {
                add_param(p.cb_outer_index_parameter, kRefreshArgConsts);
            }
        }
    }
}

// Re-evaluates CBV-driven HeapIndexed entries at ExecuteCommandLists time using live descriptor
// heap memory and live guest CBV memory. Updates `group->heap_slots` in place and returns true
// if any HeapIndexed slot's resolved GPU handle changed (e.g. recording-time CbvUnavailable -> live slot).
inline bool reevaluate_cbv_heap_slots(const d3d12_state::DescriptorHeapRegistry& heaps,
                                      const d3d12_state::DescriptorSlotSource& source,
                                      const d3d12_state::BindGroupPlan& plan,
                                      d3d12_state::CachedBindGroup* group) {
    using namespace d3d12_state;
    const CachedBindGroup::CbvHeapRefresh& snap = group->cbv_heap_refresh;
    if (!snap.active || group->heap_slots.empty()) {
        return false;
    }
    // Batch-resolve the saved bound heap handles and any table-argument GPU handles under one shared_lock.
    thread_local std::vector<uint64_t> handles;
    thread_local std::vector<ResolvedDescriptor> resolved;
    thread_local std::vector<uint8_t> ok_flags;
    handles.clear();
    handles.push_back(snap.res_heap);
    handles.push_back(snap.smp_heap);
    for (const auto& a : snap.args) {
        if (a.kind == kRefreshArgTable && a.val != 0u) {
            handles.push_back(a.val);
        }
    }
    resolved.resize(handles.size());
    ok_flags.resize(handles.size());
    heaps.resolve_gpu_batch(handles, resolved.data(), ok_flags.data());

    const DescriptorHeap* res_heap = ok_flags[0] != 0u ? resolved[0].heap : nullptr;
    const DescriptorHeap* smp_heap = ok_flags[1] != 0u ? resolved[1].heap : nullptr;

    struct SnapMemo {
        struct T { bool valid = false, ok = false; uint32_t param = kNoIndex, off = 0; uint64_t va = 0, sz = 0; };
        struct D { bool valid = false, ok = false; HeapIndexSource src = HeapIndexSource::Constant; uint32_t param = kNoIndex, off = 0, val = 0; uint64_t eff = 0; };
        T tables[16]{}; uint8_t nt = 0;
        D dwords[32]{}; uint8_t nd = 0;
    } memo{};

    auto find_arg = [&](uint32_t param, ResolvedDescriptor* tbl_out) -> const CachedBindGroup::CbvRefreshArg* {
        size_t tbl_cursor = 2u;
        for (const auto& a : snap.args) {
            const size_t my_tbl = tbl_cursor;
            if (a.kind == kRefreshArgTable && a.val != 0u) {
                ++tbl_cursor;
            }
            if (a.param == param) {
                if (tbl_out != nullptr && a.kind == kRefreshArgTable && a.val != 0u && ok_flags[my_tbl] != 0u) {
                    *tbl_out = resolved[my_tbl];
                }
                return &a;
            }
        }
        return nullptr;
    };

    auto read_const = [&](uint32_t param, uint32_t dword, bool require_set, uint32_t* out_val) -> bool {
        const auto* a = find_arg(param, nullptr);
        if (a == nullptr || a->kind != kRefreshArgConsts) {
            return false;
        }
        const bool is_set = (a->count & 0x80000000u) != 0u;
        const uint32_t len = a->count & 0x7FFFFFFFu;
        if ((require_set && !is_set) || dword >= len) {
            return false;
        }
        const size_t idx = static_cast<size_t>(a->val) + dword;
        if (idx >= snap.consts.size()) {
            return false;
        }
        *out_val = snap.consts[idx];
        return true;
    };

    auto read_cbv = [&](HeapIndexSource src, uint32_t param, uint32_t table_off, uint64_t eff_off,
                        uint32_t* out_val) -> bool {
        if (src == HeapIndexSource::CbRootConstants) {
            return param != kNoIndex && read_const(param, static_cast<uint32_t>(eff_off / 4u), true, out_val);
        }
        if (src == HeapIndexSource::CbRootDescriptor) {
            for (const auto& d : memo.dwords) {
                if (d.valid && d.src == src && d.param == param && d.eff == eff_off) {
                    *out_val = d.val;
                    return d.ok;
                }
            }
            const auto* a = param != kNoIndex ? find_arg(param, nullptr) : nullptr;
            uint32_t val = 0;
            const bool ok = a != nullptr && a->kind == kRefreshArgRootVa && a->val != 0u &&
                            eff_off <= UINT64_MAX - a->val && source.read_gpu_memory(a->val + eff_off, &val, 4);
            memo.dwords[memo.nd++ & 31u] = {true, ok, src, param, 0u, val, eff_off};
            if (ok) *out_val = val;
            return ok;
        }
        if (src == HeapIndexSource::CbTable) {
            for (const auto& d : memo.dwords) {
                if (d.valid && d.src == src && d.param == param && d.off == table_off && d.eff == eff_off) {
                    *out_val = d.val;
                    return d.ok;
                }
            }
            bool tok = false, found = false;
            uint64_t va = 0, sz = 0;
            for (const auto& t : memo.tables) {
                if (t.valid && t.param == param && t.off == table_off) {
                    tok = t.ok; va = t.va; sz = t.sz; found = true; break;
                }
            }
            if (!found) {
                const DescriptorHeap* h = nullptr;
                uint64_t slot = table_off;
                if (param == kNoIndex) {
                    h = res_heap;
                } else {
                    ResolvedDescriptor td{};
                    const auto* a = find_arg(param, &td);
                    if (a != nullptr && a->kind == kRefreshArgTable && td.heap != nullptr) {
                        h = td.heap;
                        slot += td.index;
                    }
                }
                if (h != nullptr && slot < h->capacity()) {
                    if (source.reads(*h)) {
                        tok = source.buffer_va_and_size(*h, static_cast<uint32_t>(slot), &va, &sz);
                    } else if (const ViewDescriptor* r = h->view(static_cast<uint32_t>(slot));
                               r != nullptr && r->kind == DescriptorKind::Cbv && r->first_element_or_address != 0u) {
                        tok = true;
                        va = r->first_element_or_address;
                        sz = r->num_elements_or_size;
                    }
                }
                memo.tables[memo.nt++ & 15u] = {true, tok, param, table_off, va, sz};
            }
            uint32_t val = 0;
            const bool ok = tok && va != 0u && eff_off <= UINT64_MAX - 4u && (sz == 0u || eff_off + 4u <= sz) &&
                            eff_off <= UINT64_MAX - va && source.read_gpu_memory(va + eff_off, &val, 4);
            memo.dwords[memo.nd++ & 31u] = {true, ok, src, param, table_off, val, eff_off};
            if (ok) *out_val = val;
            return ok;
        }
        return false;
    };

    struct SnapChainReads final : dyn_index::ChainReads {
        decltype(read_const)& rc;
        decltype(read_cbv)& cbv;
        SnapChainReads(decltype(read_const)& r, decltype(read_cbv)& c) : rc(r), cbv(c) {}
        bool root_constant(uint32_t param, uint32_t dword, uint32_t* val) const override {
            return rc(param, dword, false, val);
        }
        bool cbv_dword(const dyn_index::CbvRef& c, uint64_t byte_off, uint32_t* val) const override {
            return cbv(c.source, c.parameter, c.table_slot, byte_off, val);
        }
    } chain_reads(read_const, read_cbv);

    auto add_rc_off = [&](uint32_t rc_param, uint32_t rc_dword, uint32_t rc_stride, uint64_t* eff) -> bool {
        if (rc_stride == 0u) return true;
        uint32_t rc_val = 0;
        if (!read_const(rc_param, rc_dword, true, &rc_val)) return false;
        const uint64_t scaled = rc_stride == 1u ? uint64_t{rc_val & ~3u} : uint64_t{rc_val} * uint64_t{rc_stride};
        if (scaled > UINT64_MAX - *eff) return false;
        *eff += scaled;
        return *eff <= UINT64_MAX - 4u;
    };

    bool any_changed = false;
    uint64_t recovered_chains = 0;
    size_t hs_cursor = 0;
    const auto& entries = plan.entries();
    for (size_t i = 0; i < entries.size(); ++i) {
        const PlanEntry& p = entries[i];
        if (p.source != PlanSource::HeapIndexed) continue;
        while (hs_cursor < group->heap_slots.size() && group->heap_slots[hs_cursor].entry < i) ++hs_cursor;
        if (hs_cursor >= group->heap_slots.size() || group->heap_slots[hs_cursor].entry != i) continue;
        CachedBindGroup::HeapSlot& hs = group->heap_slots[hs_cursor++];
        if (!is_cbv_driven_heap_entry(p)) continue;

        uint64_t byte_off = 0;
        bool has_off = false;
        if (p.index_chain != 0u) {
            if (const dyn_index::JoinedChain* chain = dyn_index::joined_chain(p.index_chain)) {
                uint32_t off32 = 0;
                has_off = dyn_index::heap_byte_offset(*chain, chain_reads, &off32) == dyn_index::Fallback::None;
                byte_off = off32;
            }
        } else {
            uint64_t eff = p.cb_byte_offset;
            bool ok_off = true;
            if (p.cb_outer_stride != 0u) {
                uint64_t outer_eff = p.cb_outer_byte_offset;
                uint32_t outer_dw = 0;
                ok_off = (p.cb_index_stride == 0u) &&
                         add_rc_off(p.cb_outer_index_parameter, p.cb_outer_index_dword, p.cb_outer_index_stride, &outer_eff) &&
                         read_cbv(p.cb_outer_source, p.cb_outer_parameter, p.cb_outer_table_slot, outer_eff, &outer_dw);
                if (ok_off) {
                    const uint32_t ov = (outer_dw >> p.cb_outer_bit_offset) & p.cb_outer_mask;
                    const uint64_t sc = p.cb_outer_stride == 1u ? uint64_t{ov & ~3u} : uint64_t{ov} * uint64_t{p.cb_outer_stride};
                    ok_off = sc <= UINT64_MAX - eff && (eff += sc) <= UINT64_MAX - 4u;
                }
            } else {
                ok_off = add_rc_off(p.cb_index_parameter, p.cb_index_dword, p.cb_index_stride, &eff);
            }
            uint32_t dw = 0;
            if (ok_off && read_cbv(p.heap_index_source, p.root_parameter_index, p.table_offset, eff, &dw)) {
                const uint32_t idx_val = ((dw >> p.cb_bit_offset) & p.cb_mask) + p.heap_index_bias;
                byte_off = p.heap_stride != 0u ? (idx_val * p.heap_stride) : (idx_val << p.heap_shift);
                has_off = true;
            }
        }

        const DescriptorHeap* target = (p.register_class == DescriptorRangeType::Sampler) ? smp_heap : res_heap;
        uint64_t new_handle = 0;
        uint64_t new_gen = 0;
        if (has_off && target != nullptr) {
            const uint32_t inc = target->increment();
            if (inc != 0u && (byte_off & (inc - 1u)) == 0u) {
                const uint64_t idx = byte_off >> static_cast<uint32_t>(std::countr_zero(inc));
                if (idx < target->capacity()) {
                    new_handle = target->gpu_handle(static_cast<uint32_t>(idx)).ptr;
                    new_gen = target->generation();
                }
            }
        }
        if (new_handle != hs.gpu_handle) {
            if (p.index_chain != 0u && hs.gpu_handle == 0u && new_handle != 0u) {
                ++recovered_chains;
            }
            hs.gpu_handle = new_handle;
            hs.generation = new_gen;
            any_changed = true;
        }
    }
    if (recovered_chains != 0u) {
        note_refresh_resolved(recovered_chains);
    }
    return any_changed;
}

}  // namespace playgta6::gpu::cbv_slot_read
