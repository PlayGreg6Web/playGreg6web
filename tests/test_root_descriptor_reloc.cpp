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

}  // namespace

int main() {
    test_aligned_raw_root_storage_uses_shared_512k_slab();
    test_unaligned_raw_root_storage_falls_back_to_256k_direct_reloc();
    test_raw_root_descriptor_relocates_uniform_and_storage_layouts();
    std::printf("test_root_descriptor_reloc: OK\n");
    return 0;
}
