#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/pipeline_draw_table.h"
#include "gpu/pso_cache.h"
#include "gpu/storage_texture_census.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_storage_texture_census.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu;

CensusTexture tex(uint32_t id, uint64_t va, uint64_t bytes, bool storage, uint32_t w = 64, uint32_t fmt = 1) {
    CensusTexture t;
    t.id = id;
    t.va = va;
    t.bytes = bytes;
    t.storage = storage;
    t.width = w;
    t.height = w;
    t.format = fmt;
    return t;
}

void test_counts_storage_only() {
    std::vector<CensusTexture> v{tex(1, 0, 100, true), tex(2, 0, 50, false)};
    CensusTexture rt = tex(3, 0, 70, true);
    rt.render_target = true;
    CensusTexture ds = tex(4, 0, 30, true);
    ds.depth_stencil = true;
    CensusTexture addr = tex(5, 0, 20, true, 8);
    addr.address_texture = true;
    addr.mips = 3;
    v.push_back(rt);
    v.push_back(ds);
    v.push_back(addr);
    const StorageTextureCensus c = build_storage_census(v);
    CHECK(c.textures == 2);
    CHECK(c.bytes == 120);
    CHECK(c.address_textures == 1 && c.address_bytes == 20);
    CHECK(c.mip_chained == 1);
    CHECK(c.all_textures == 5 && c.all_bytes == 270);
    CHECK(c.aliased == 0);
    CHECK(c.top.size() == 2 && c.top[0].bytes == 100 && c.top[1].bytes == 20);
}

void test_aliasing() {
    // 1 and 2: same shape at one address; 3 overlaps 2's tail and is sampled; 4 is apart; 5 has no memory.
    std::vector<CensusTexture> v{tex(1, 0x1000, 0x100, true), tex(2, 0x1000, 0x100, true),
                                 tex(3, 0x10f0, 0x10, false, 4), tex(4, 0x2000, 0x100, true), tex(5, 0, 0x100, true)};
    const StorageTextureCensus c = build_storage_census(v);
    CHECK(c.textures == 4);
    CHECK(c.aliased == 2 && c.aliased_bytes == 0x200);
    CHECK(c.aliased_same_shape == 2);
    CHECK(c.aliased_non_storage == 2);  // both overlap texture 3
    CHECK(c.top.size() == 1 && c.top[0].textures == 4 && c.top[0].aliased == 2);
}

void test_format_bits() {
    CHECK(census_format_bits("r32uint") == 32);
    CHECK(census_format_bits("rgba16float") == 64);
    CHECK(census_format_bits("rgba32float") == 128);
    CHECK(census_format_bits("rg11b10ufloat") == 32);
    CHECK(census_format_bits("rgb10a2unorm") == 32);
    CHECK(census_format_bits("bgra8unorm") == 32);
    CHECK(census_format_bits("r8uint") == 8);
    CHECK(census_format_bits("depth32float") == 0);
    CHECK(census_format_bits("bc7-rgba-unorm") == 0);
    CHECK(census_format_bits(nullptr) == 0);
}

void test_intermediates() {
    CensusTexture conv = tex(10, 0, 400, true);
    conv.intermediate = true;
    conv.source = 1;
    conv.used_bytes = 300;
    CensusTexture twin = tex(11, 0, 200, true);
    twin.intermediate = twin.depth_twin = true;
    twin.source = 2;
    twin.used_bytes = 200;
    twin.idle_samples = 1;
    conv.idle_samples = 7;
    CensusTexture orphan = tex(12, 0, 0, true);
    orphan.intermediate = true;
    const StorageTextureCensus c = build_storage_census({conv, twin, orphan});
    CHECK(c.intermediates == 3 && c.intermediate_bytes == 600);
    CHECK(c.depth_twins == 1 && c.depth_twin_bytes == 200);
    CHECK(c.intermediate_unused_bytes == 100);
    CHECK(c.intermediate_sources_released == 1);
    CHECK(c.intermediate_idle == 2 && c.intermediate_idle_bytes == 600);
    CHECK(c.intermediate_idle_long == 1 && c.intermediate_idle_long_bytes == 400);
    CHECK(c.top.size() == 1 && c.top[0].intermediates == 3);
}

void test_peak_keeps_largest() {
    CHECK(storage_census_peak_json() == "{}");
    note_storage_census(build_storage_census({tex(1, 0, 10, true)}));
    note_storage_census(build_storage_census({tex(1, 0, 30, true)}));
    note_storage_census(build_storage_census({tex(1, 0, 20, true)}));
    const std::string j = storage_census_peak_json();
    CHECK(j.find("\"samples\": 3") != std::string::npos);
    CHECK(j.find("\"bytes\": 30") != std::string::npos);
}

// pack-rdna2 matches storage-format hints by pack key; a hint recorded under a D3D12 shader id that resolved
// to a pack stage is reported under that key (the id kept as dxil_hash), an unresolved one unchanged.
void test_hints_report_pack_key() {
    reset_storage_format_hints();
    pipeline_draw_table().note_alias(0x1111, 0x2222);
    StorageFormatHint h;
    h.shader_hash = 0x1111;
    h.stage = playgta6::GpuShaderStageBits::Compute;
    h.binding = 3;
    h.kind = StorageFormatHintKind::DepthUntwinned;
    note_storage_format_hint(h);
    h.shader_hash = 0x3333;
    h.binding = 4;
    note_storage_format_hint(h);
    const std::string j = storage_format_hints_json();
    CHECK(j.find("\"shader_hash\": \"0x2222\", \"dxil_hash\": \"0x1111\"") != std::string::npos);
    CHECK(j.find("\"shader_hash\": \"0x3333\", \"stage\"") != std::string::npos);
    CHECK(j.find("\"shader_hash\": \"0x1111\"") == std::string::npos);
    reset_storage_format_hints();
}

void test_hints_pack_json_padded_and_deduped() {
    reset_storage_format_hints();
    pipeline_draw_table().note_alias(0xabcd, 0x0c08839a8eaf88f2ull);
    StorageFormatHint a;
    a.shader_hash = 0xabcd;
    a.stage = playgta6::GpuShaderStageBits::Compute;
    a.group = 0;
    a.binding = 39;
    a.wgpu_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint);
    a.recommended_storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint);
    a.hits = 37;
    note_storage_format_hint(a);
    // Lower-hit conflict on the same (pack_key, group, binding) must lose to the higher-hit format.
    StorageFormatHint b = a;
    b.wgpu_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba16Float);
    b.recommended_storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba16Float);
    b.hits = 2;
    note_storage_format_hint(b);
    CHECK(storage_format_hint_count() == 2);
    const std::string pack = storage_format_hints_pack_json();
    CHECK(pack.find("\"version\":1") != std::string::npos);
    CHECK(pack.find("\"hash\":\"0x0c08839a8eaf88f2\"") != std::string::npos);
    CHECK(pack.find("\"stage\":\"compute\",\"group\":0,\"binding\":39,\"format\":\"r32uint\"") != std::string::npos);
    CHECK(pack.find("rgba16float") == std::string::npos);
    reset_storage_format_hints();
}
}  // namespace

int main() {
    test_counts_storage_only();
    test_aliasing();
    test_format_bits();
    test_intermediates();
    test_peak_keeps_largest();
    test_hints_report_pack_key();
    test_hints_pack_json_padded_and_deduped();
    if (g_failures == 0) std::printf("test_storage_texture_census: all passed\n");
    return g_failures == 0 ? 0 : 1;
}
