#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "gpu/d3d12_uniform_home_share.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/mesh_interstage_remap.h"
#include "gpu/state_bridge.h"
#include "gpu/xbox_embedded_native.h"

namespace {

using namespace playgta6::gpu;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void write_u32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}

void write_u64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}

void test_depth24_and_unorm16_helpers() {
    using F = pso::WgpuTextureFormat;
    CHECK(bridge::is_unorm24_depth_wgpu_format(static_cast<uint8_t>(F::Depth24Plus)));
    CHECK(bridge::is_unorm24_depth_wgpu_format(static_cast<uint8_t>(F::Depth24PlusStencil8)));
    CHECK(!bridge::is_unorm24_depth_wgpu_format(static_cast<uint8_t>(F::Depth32Float)));

    const std::string enc24 =
        bridge::depth_twin_encode(static_cast<uint8_t>(F::Depth24PlusStencil8), static_cast<uint8_t>(F::R32Uint));
    CHECK(enc24.find("16777215.0") != std::string::npos);

    const std::string out24 =
        bridge::depth_twin_out_wgsl(static_cast<uint8_t>(F::Depth24PlusStencil8), static_cast<uint8_t>(F::R32Uint));
    CHECK(out24.find("0xFFFFFFu") != std::string::npos);
    CHECK(out24.find("16777215.0") != std::string::npos);

    const std::string out16 =
        bridge::depth_twin_out_wgsl(static_cast<uint8_t>(F::Depth16Unorm), static_cast<uint8_t>(F::R32Uint));
    CHECK(out16.find("0x37800080u") != std::string::npos);

    const std::string enc32 =
        bridge::depth_twin_encode(static_cast<uint8_t>(F::Depth32Float), static_cast<uint8_t>(F::R32Uint));
    CHECK(enc32 == "bitcast<u32>(d)");
}

void test_parse_fssm_stage_params_and_mesh_remap() {
    using d3d12_guest::xbox::EmbeddedStage;
    using d3d12_guest::xbox::FssmStageParam;
    using d3d12_guest::xbox::parse_fssm_stage_params;

    constexpr size_t kHeader = 0x10;
    constexpr size_t kPayloadLen = 0x500;
    std::vector<uint8_t> fssm(kHeader + kPayloadLen, 0);
    write_u32(fssm, 0, 0x4d535346u);  // "FSSM"
    write_u32(fssm, 4, 0x101u);       // kFssmVersion
    write_u64(fssm, 8, kPayloadLen);

    constexpr size_t kPl = kHeader;
    write_u64(fssm, kPl + 0x00, 6u);      // kGraphicsSlots
    write_u64(fssm, kPl + 0x30, 0x300u);  // PS record offset
    write_u64(fssm, kPl + 0x48, 0x80u);   // MS record offset

    const size_t ms_ext = kPl + 0x80u + 0x54u;
    write_u32(fssm, ms_ext + 0x188u, 2u);
    fssm[ms_ext + 0xc8u + 0] = 1u;
    fssm[ms_ext + 0xc8u + 1] = 7u;
    fssm[ms_ext + 0xc8u + 2] = 0u;
    fssm[ms_ext + 0xc8u + 6] = 1u;
    fssm[ms_ext + 0xc8u + 7] = 3u;
    fssm[ms_ext + 0xc8u + 8] = 1u;

    const size_t ps_ext = kPl + 0x300u + 0x54u;
    write_u32(fssm, ps_ext + 0x124u, 2u);
    fssm[ps_ext + 0x24u + 0] = 1u;
    fssm[ps_ext + 0x24u + 1] = 3u;
    fssm[ps_ext + 0x24u + 2] = 0x0Fu;
    fssm[ps_ext + 0x24u + 3] = 0u;
    fssm[ps_ext + 0x24u + 8] = 1u;
    fssm[ps_ext + 0x24u + 9] = 7u;
    fssm[ps_ext + 0x24u + 10] = 0x0Fu;
    fssm[ps_ext + 0x24u + 11] = 2u;

    FssmStageParam ms_p[8]{};
    FssmStageParam ps_p[8]{};
    uint32_t ms_cnt = 0;
    uint32_t ps_cnt = 0;
    CHECK(parse_fssm_stage_params(fssm.data(), fssm.size(), EmbeddedStage::Ms, ms_p, 8, &ms_cnt));
    CHECK(ms_cnt == 2 && ms_p[0].semantic_reg == 7 && ms_p[0].location == 0);
    CHECK(parse_fssm_stage_params(fssm.data(), fssm.size(), EmbeddedStage::Ps, ps_p, 8, &ps_cnt));
    CHECK(ps_cnt == 2 && ps_p[0].semantic_reg == 3 && ps_p[0].location == 0);

    bridge::MeshInterstageRemap remap{};
    const bool remapped = bridge::build_mesh_interstage_remap(
        ms_p, static_cast<uint8_t>(ms_cnt), ps_p, static_cast<uint8_t>(ps_cnt), 2u, &remap);
    CHECK(remapped);
    CHECK(remap.count == 3);
    CHECK(remap.slot[0] == 1);
    CHECK(remap.slot[1] == 1);
    CHECK(remap.slot[2] == 0);

    const bridge::MeshOutputLayout layout{64, 64, 12};
    const uint64_t id_plain = bridge::mesh_draw_vertex_identity(layout);
    const uint64_t id_remap = bridge::mesh_draw_vertex_identity(layout, &remap);
    CHECK(id_plain != id_remap);

    const std::string wgsl = bridge::mesh_draw_vertex_wgsl(layout, &remap);
    CHECK(wgsl.find("o.a0 = load4(v + 8u);") != std::string::npos);
    CHECK(wgsl.find("o.a2 = load4(v + 4u);") != std::string::npos);

    uint32_t bad_cnt = 99;
    CHECK(!parse_fssm_stage_params(fssm.data(), 16, EmbeddedStage::Ms, ms_p, 8, &bad_cnt));
    CHECK(bad_cnt == 0);
}

void test_shared_storage_home_for_uniform() {
    struct FakeKey {
        uint64_t va = 0;
        uint64_t size = 0;
        bool dedicated = false;
        bool operator<(const FakeKey& o) const {
            if (va != o.va) return va < o.va;
            if (size != o.size) return size < o.size;
            return dedicated < o.dedicated;
        }
    };
    struct FakeHome {
        uint32_t buffer_id = 0;
        uint64_t offset = 0;
        uint64_t slot_capacity = 0;
        int touches = 0;
    };

    using HomeMap = std::map<FakeKey, FakeHome>;
    HomeMap homes;
    const FakeKey base_key{0x85f63cc00ull, 4096, false};
    homes[base_key] = FakeHome{7199u, 512u, 4096u, 0};

    uint32_t out_buf = 0;
    uint64_t out_off = 0;
    const bool hit_exact = d3d12_guest::find_shared_storage_home_for_uniform<HomeMap, FakeKey>(
        homes, 0x85f63cc00ull, 256u, 256u, [](FakeHome& h) { ++h.touches; }, &out_buf, &out_off);
    CHECK(hit_exact);
    CHECK(out_buf == 7199u && out_off == 512u);
    CHECK(homes[base_key].touches == 1);

    const bool hit_sub = d3d12_guest::find_shared_storage_home_for_uniform<HomeMap, FakeKey>(
        homes, 0x85f63ce00ull, 256u, 256u, [](FakeHome& h) { ++h.touches; }, &out_buf, &out_off);
    CHECK(hit_sub);
    CHECK(out_buf == 7199u && out_off == 1024u);
    CHECK(homes[base_key].touches == 2);

    const bool miss_unaligned = d3d12_guest::find_shared_storage_home_for_uniform<HomeMap, FakeKey>(
        homes, 0x85f63cc40ull, 256u, 256u, [](FakeHome& h) { ++h.touches; }, &out_buf, &out_off);
    CHECK(!miss_unaligned);

    const bool miss_oob = d3d12_guest::find_shared_storage_home_for_uniform<HomeMap, FakeKey>(
        homes, 0x85f63dc00ull, 256u, 256u, [](FakeHome& h) { ++h.touches; }, &out_buf, &out_off);
    CHECK(!miss_oob);
}

}  // namespace

int main() {
    test_depth24_and_unorm16_helpers();
    test_parse_fssm_stage_params_and_mesh_remap();
    test_shared_storage_home_for_uniform();
    std::cout << "test_mesh_remap_and_depth24: PASS\n";
    return 0;
}
