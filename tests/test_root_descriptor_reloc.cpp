#include "gpu/root_descriptor_reloc.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace playgta6;
using namespace playgta6::gpu;
using namespace playgta6::gpu::bridge;

namespace {

void test_aligned_raw_root_storage_uses_shared_512k_slab() {
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    BridgeOptions opts{};
    opts.relocate_storage = [&](uint64_t va, uint64_t size, uint32_t* out_id, uint64_t* out_offset) -> bool {
        calls.emplace_back(va, size);
        *out_id = 77;
        *out_offset = 512;
        return true;
    };

    // Two 256B-aligned VAs in the same 256 KiB aligned window share the same 512 KiB slab base.
    const uint64_t va1 = 0x1'0004'0200ULL;  // slab_base = 0x1'0004'0000, rel = 0x200
    const uint64_t va2 = 0x1'0007'FF00ULL;  // slab_base = 0x1'0004'0000, rel = 0x3FF00

    RawRootStorageBinding b1{};
    assert(try_relocate_raw_root_storage(va1, opts, &b1));
    assert(b1.used_slab);
    assert(b1.buffer_id == 77);
    assert(b1.reloc_va == 0x1'0004'0000ULL);
    assert(b1.reloc_size == kRawRootSlabBytes);
    assert(b1.bind_offset == 512 + 0x200);
    assert(b1.bind_size == kRawRootSlabBytes - 0x200);

    RawRootStorageBinding b2{};
    assert(try_relocate_raw_root_storage(va2, opts, &b2));
    assert(b2.used_slab);
    assert(b2.reloc_va == 0x1'0004'0000ULL);
    assert(b2.bind_offset == 512 + 0x3FF00);
    assert(b2.bind_size == kRawRootSlabBytes - 0x3FF00);
    assert(b2.bind_size >= kMaxRootStorageRelocBytes);
    assert(calls.size() == 2);
    assert(calls[0].first == calls[1].first);
    assert(calls[0].second == kRawRootSlabBytes);
}

void test_unaligned_raw_root_storage_falls_back_to_256k_direct_reloc() {
    uint64_t seen_va = 0;
    uint64_t seen_size = 0;
    BridgeOptions opts{};
    opts.relocate_storage = [&](uint64_t va, uint64_t size, uint32_t* out_id, uint64_t* out_offset) -> bool {
        seen_va = va;
        seen_size = size;
        *out_id = 88;
        *out_offset = 1024;
        return true;
    };

    const uint64_t va = 0x2'0000'0040ULL;  // 64B-aligned, not 256B-aligned
    RawRootStorageBinding b{};
    assert(try_relocate_raw_root_storage(va, opts, &b));
    assert(!b.used_slab);
    assert(seen_va == va);
    assert(seen_size == kMaxRootStorageRelocBytes);
    assert(b.buffer_id == 88);
    assert(b.bind_offset == 1024);
    assert(b.bind_size == kMaxRootStorageRelocBytes);
}

void test_raw_root_descriptor_relocates_uniform_and_storage_layouts() {
    BridgeOptions opts{};
    opts.relocate_uniform = [](uint64_t va, uint64_t view_bytes, uint64_t home_bytes,
                               uint32_t* out_id, uint64_t* out_offset) -> bool {
        assert(va == 0x3'0000'1000ULL);
        assert(view_bytes == 128);
        assert(home_bytes == 128);
        *out_id = 101;
        *out_offset = 256;
        return true;
    };
    opts.relocate_storage = [](uint64_t va, uint64_t size, uint32_t* out_id, uint64_t* out_offset) -> bool {
        assert(va == 0x3'0000'0000ULL);
        assert(size == kRawRootSlabBytes);
        *out_id = 102;
        *out_offset = 0;
        return true;
    };

    d3d::BindGroupEntry entry{};
    entry.kind = d3d::BindResourceKind::Null;
    entry.offset = 0x3'0000'1000ULL;

    // Uniform buffer layout (e.g. mesh vertex header cb5_ aliased onto a root SRV).
    GpuBindGroupLayoutEntry uni_layout{};
    uni_layout.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    uni_layout.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    uni_layout.min_binding_size = 128;

    GpuBindGroupEntry2 uni_out{};
    bool saw_cb = false;
    assert(try_relocate_raw_root_descriptor(
        entry, uni_layout, opts, &uni_out,
        [&](bool storage, uint64_t va, uint64_t sz, uint64_t bind_sz, uint32_t id, uint64_t off) {
            saw_cb = true;
            assert(!storage);
            assert(va == 0x3'0000'1000ULL);
            assert(sz == 128);
            assert(bind_sz == 128);
            assert(id == 101);
            assert(off == 256);
        }));
    assert(saw_cb);
    assert(uni_out.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer));
    assert(uni_out.resource_id == 101);
    assert(uni_out.offset == 256);
    assert(uni_out.size == 256);  // aligned up to kUniformOffsetAlignment

    // Read-only storage buffer layout (e.g. streamed mesh vertices sbuf1_).
    GpuBindGroupLayoutEntry sto_layout{};
    sto_layout.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    sto_layout.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);

    GpuBindGroupEntry2 sto_out{};
    bool saw_sto_cb = false;
    assert(try_relocate_raw_root_descriptor(
        entry, sto_layout, opts, &sto_out,
        [&](bool storage, uint64_t va, uint64_t sz, uint64_t bind_sz, uint32_t id, uint64_t off) {
            saw_sto_cb = true;
            assert(storage);
            assert(va == 0x3'0000'0000ULL);
            assert(sz == kRawRootSlabBytes);
            assert(bind_sz == 0);
            assert(id == 102);
            assert(off == 0);
        }));
    assert(saw_sto_cb);
    assert(sto_out.resource_id == 102);
    assert(sto_out.offset == 0x1000ULL);
    assert(sto_out.size == kRawRootSlabBytes - 0x1000ULL);

    // Zero VA or non-buffer layout must not relocate.
    entry.offset = 0;
    assert(!try_relocate_raw_root_descriptor(entry, sto_layout, opts, &sto_out,
                                             [](bool, uint64_t, uint64_t, uint64_t, uint32_t, uint64_t) {}));
    entry.offset = 0x3'0000'1000ULL;
    sto_layout.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    assert(!try_relocate_raw_root_descriptor(entry, sto_layout, opts, &sto_out,
                                             [](bool, uint64_t, uint64_t, uint64_t, uint32_t, uint64_t) {}));
}

void test_root_phase_view_size_carries_the_phase_in_the_low_bits() {
    // Size == phase (mod 256), as large as fits, with at least 256 bytes past the phase.
    assert(root_phase_view_size(4096, 0) == 4096);
    assert(root_phase_view_size(4096, 0x40) == 0xF40);
    assert(root_phase_view_size(0xF3F, 0x40) == 0xE40);  // one byte short of 0xF40
    assert((root_phase_view_size(1u << 20, 0xF0) / 4u & 63u) == 0xF0 / 4u);
    assert(root_phase_view_size(0x13F, 0x40) == 0);  // nothing past the phase
    assert(root_phase_view_size(4096, 0x42) == 0);   // not a whole word
    assert(root_phase_view_size(4096, 0x100) == 0);  // not a phase
    const uint64_t big = root_phase_view_size(uint64_t{1} << 30, 0x10);
    assert(big <= kMaxRootPhaseViewBytes && big % kRootPhaseAlign == 0x10);
}

void test_len_phase_raw_root_storage_shares_the_slab_from_the_aligned_address() {
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    BridgeOptions opts{};
    opts.relocate_storage = [&](uint64_t va, uint64_t size, uint32_t* out_id, uint64_t* out_offset) -> bool {
        calls.emplace_back(va, size);
        *out_id = 99;
        *out_offset = 2048;
        return true;
    };
    // Two 16-byte aligned VAs in one 32 MiB window: one wide region, each bound from the 256-byte
    // aligned address below it, with the phase in the size.
    const uint64_t va1 = 0x4'0004'0210ULL;  // view 0x200, phase 0x10
    const uint64_t va2 = 0x4'0004'1FF0ULL;  // view 0x1F00, phase 0xF0
    RawRootStorageBinding b1{};
    RawRootStorageBinding b2{};
    assert(try_relocate_raw_root_storage(va1, opts, &b1, /*len_phase=*/true));
    assert(try_relocate_raw_root_storage(va2, opts, &b2, /*len_phase=*/true));
    assert(calls.size() == 2 && calls[0] == calls[1]);
    assert(calls[0].first == 0x4'0000'0000ULL && calls[0].second == kRawRootWideBytes);
    assert(b1.used_slab && b2.used_slab);
    assert(b1.bind_offset == 2048 + 0x40200 && b1.bind_offset % kRootPhaseAlign == 0);
    assert(b1.bind_size % kRootPhaseAlign == 0x10);
    assert(b1.bind_size <= kRawRootWideBytes - 0x40200 && b1.bind_size >= kRawRootWideAlign);
    assert(b2.bind_offset == 2048 + 0x41F00);
    assert(b2.bind_size % kRootPhaseAlign == 0xF0);
    // The word the shader reads first (phase words in) is the VA's.
    assert(b1.reloc_va + (b1.bind_offset - b1.reloc_offset) + b1.bind_size % kRootPhaseAlign == va1);
    assert(b2.reloc_va + (b2.bind_offset - b2.reloc_offset) + b2.bind_size % kRootPhaseAlign == va2);

    // Not word aligned: no phase can express it, so it keeps the narrow copy at the VA (phase 0).
    RawRootStorageBinding b3{};
    assert(try_relocate_raw_root_storage(0x4'0004'0212ULL, opts, &b3, /*len_phase=*/true));
    assert(!b3.used_slab && b3.bind_size % kRootPhaseAlign == 0);
}

void test_len_phase_raw_root_storage_takes_the_slab_when_the_wide_region_is_refused() {
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    BridgeOptions opts{};
    opts.relocate_storage = [&](uint64_t va, uint64_t size, uint32_t* out_id, uint64_t* out_offset) -> bool {
        calls.emplace_back(va, size);
        *out_id = 7;
        *out_offset = 512;
        return size != kRawRootWideBytes;  // wide budget full
    };
    const uint64_t va = 0x4'0104'0210ULL;  // phase 0x10
    RawRootStorageBinding b{};
    assert(try_relocate_raw_root_storage(va, opts, &b, /*len_phase=*/true));
    assert(calls.size() == 2 && calls[0].second == kRawRootWideBytes);
    assert(calls[1].first == (va & ~(kRawRootSlabAlign - 1u)) && calls[1].second == kRawRootSlabBytes);
    assert(b.used_slab && b.reloc_size == kRawRootSlabBytes && b.bind_size % kRootPhaseAlign == 0x10);
    assert(b.reloc_va + (b.bind_offset - b.reloc_offset) + b.bind_size % kRootPhaseAlign == va);
}

}  // namespace

int main() {
    test_aligned_raw_root_storage_uses_shared_512k_slab();
    test_unaligned_raw_root_storage_falls_back_to_256k_direct_reloc();
    test_raw_root_descriptor_relocates_uniform_and_storage_layouts();
    test_root_phase_view_size_carries_the_phase_in_the_low_bits();
    test_len_phase_raw_root_storage_shares_the_slab_from_the_aligned_address();
    test_len_phase_raw_root_storage_takes_the_slab_when_the_wide_region_is_refused();
    std::printf("test_root_descriptor_reloc: OK\n");
    return 0;
}
