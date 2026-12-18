// Unit tests for Wave 10 Track 4: Standard WebGPU 1.0 Bindless Texture & Sampler Bank Runtime
// (`tex_bank_heap.h`, `stage_reflection`, `descriptor_heap`, `reflection_model.h`, `prewarm_pipeline_desc`).

#include "gpu/cube_array_heap.h"
#include "gpu/descriptor_heap.h"
#include "gpu/dynamic_cbv_offsets.h"
#include "gpu/native_exec/reflection_model.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/stage_reflection.h"
#include "gpu/tex_bank_heap.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                                   \
    do {                                                                                                    \
        if (!(cond)) {                                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++g_failures;                                                                                   \
        }                                                                                                   \
    } while (0)

#define EXPECT_EQ(a, b)                                                                                     \
    do {                                                                                                    \
        const auto _a = (a);                                                                                \
        const auto _b = (b);                                                                                \
        if (!(_a == _b)) {                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b);                     \
            ++g_failures;                                                                                   \
        }                                                                                                   \
    } while (0)

using namespace playgta6::gpu;
using namespace playgta6::gpu::tex_bank_heap;

void test_tags_and_no_cube_collision() {
    EXPECT_EQ(parse_bank_kind("2d"), BankKind::Tex2d);
    EXPECT_EQ(parse_bank_kind("2d-array"), BankKind::Tex2dArray);
    EXPECT_EQ(parse_bank_kind("depth-2d-array"), BankKind::Depth2dArray);
    EXPECT_EQ(parse_bank_kind("cube-array"), BankKind::CubeArray);
    EXPECT_EQ(parse_bank_kind("sampler"), BankKind::Sampler);
    EXPECT_EQ(parse_bank_kind("comparison-sampler"), BankKind::ComparisonSampler);
    EXPECT_EQ(parse_bank_kind("invalid"), BankKind::None);

    // Zero collision with cube_array_heap tags (`1u` on CubeArray `view_dim=5`, LUT `view_dim=5, sf=0`).
    EXPECT_TRUE(!is_slot_tag(0u));
    EXPECT_TRUE(!is_slot_tag(cube_array_heap::kCubeArrayHeapStorageFormatTag));
    EXPECT_EQ(bank_kind_from_layout_slot(2u, 0u, 5u, cube_array_heap::kCubeArrayHeapStorageFormatTag), BankKind::None);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, 0u), BankKind::None);

    for (uint32_t s = 0; s < kMaxTexBankSlots; ++s) {
        const uint8_t tag = encode_slot_tag(s);
        EXPECT_TRUE(is_slot_tag(tag));
        EXPECT_EQ(decode_slot_tag(tag), s);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 0u, 2u, tag), BankKind::Tex2d);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 1u, 2u, tag), BankKind::Tex2d);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 0u, 3u, tag), BankKind::Tex2dArray);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 2u, 3u, tag), BankKind::Depth2dArray);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 0u, 5u, tag), BankKind::CubeArray);
        EXPECT_EQ(bank_kind_from_layout_slot(2u, 1u, 5u, tag), BankKind::CubeArray);
        if (s < kMaxSamplerBankSlots) {
            EXPECT_EQ(bank_kind_from_layout_slot(1u, 0u, 2u, tag), BankKind::Sampler);
            EXPECT_EQ(bank_kind_from_layout_slot(1u, 2u, 2u, tag), BankKind::ComparisonSampler);
        } else {
            EXPECT_EQ(bank_kind_from_layout_slot(1u, 0u, 2u, tag), BankKind::None);
        }
    }
    EXPECT_EQ(encode_slot_tag(kMaxTexBankSlots), 0u);
    EXPECT_EQ(decode_slot_tag(0u), kUnmappedSlot);

    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::Tex2d)), BankKind::Tex2d);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::Tex2dArray)), BankKind::Tex2dArray);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::Depth2dArray)), BankKind::Depth2dArray);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::CubeArray)), BankKind::CubeArray);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::Sampler)), BankKind::Sampler);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 2u, lut_tag_for_kind(BankKind::ComparisonSampler)),
              BankKind::ComparisonSampler);
    // UBO-backed LUTs (`kind == 0`, `subtype == 0` Uniform) are supported seamlessly for 16-SB stages.
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 0u, kLutTagTex2d), BankKind::Tex2d);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 0u, kLutTagCubeArray), BankKind::CubeArray);
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 0u, 0u), BankKind::None);   // normal UBO (sf==0) untouched
    EXPECT_EQ(bank_kind_from_layout_lut(0u, 1u, kLutTagTex2d), BankKind::None);  // writable storage rejected
}

void test_tsharp_and_ssharp_hashers() {
    constexpr uint32_t kSlots = 8;
    constexpr uint32_t kTexStride = 32;
    std::vector<uint8_t> raw_tex(kSlots * kTexStride, 0u);

    auto write_tsharp = [&](uint32_t slot, uint32_t img_type, uint32_t w0, uint32_t w2_top2 = 2u) {
        uint32_t w[8] = {w0, 0x100u, (w2_top2 << 30) | 0x00ff00ffu, (img_type << 28) | 0x1u, 0u, 0u, 0u, 0u};
        std::memcpy(raw_tex.data() + static_cast<size_t>(slot) * kTexStride, w, sizeof(w));
    };

    write_tsharp(1, kGfx10ImageType2D, 0x1111u);
    write_tsharp(3, kGfx10ImageType2DArray, 0x2222u);
    write_tsharp(4, cube_array_heap::kGfx10ImageTypeCube, 0x3333u);  // cube: excluded from tex2d/2da
    write_tsharp(5, kGfx10ImageType2D, 0x4444u, 1u);                 // bad plausible_image bits: excluded
    write_tsharp(6, kGfx10ImageType2D, 0x5555u);

    std::vector<uint32_t> c2d, c2da, cca;
    const uint64_t h1 = hash_tex_tsharp_words(raw_tex.data(), kSlots, kTexStride, &c2d, &c2da, &cca);
    EXPECT_EQ(c2d.size(), 2u);
    EXPECT_EQ(c2d[0], 1u);
    EXPECT_EQ(c2d[1], 6u);
    EXPECT_EQ(c2da.size(), 1u);
    EXPECT_EQ(c2da[0], 3u);
    EXPECT_EQ(cca.size(), 1u);
    EXPECT_EQ(cca[0], 4u);

    write_tsharp(6, kGfx10ImageType2D, 0x6666u);
    const uint64_t h2 = hash_tex_tsharp_words(raw_tex.data(), kSlots, kTexStride, &c2d, &c2da, &cca);
    EXPECT_TRUE(h1 != h2);

    // Sampler S# placed heap hashing.
    constexpr uint32_t kSampStride = 16;
    std::vector<uint8_t> raw_samp(6 * kSampStride, 0u);
    auto write_ssharp = [&](uint32_t slot, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        uint32_t w[4] = {w0, w1, w2, w3};
        std::memcpy(raw_samp.data() + static_cast<size_t>(slot) * kSampStride, w, sizeof(w));
    };
    write_ssharp(0, 0u, 0u, 0u, 0u);                     // zero -> skipped
    write_ssharp(1, 0x00000000u, 0x0fff0000u, 0u, 0u);   // valid S#
    write_ssharp(2, 0u, 0u, 0u, 0x00010000u);            // reserved w3 bit set -> invalid
    write_ssharp(4, 0x00000200u, 0x0fff0000u, 0x01500000u, 0u);

    std::vector<uint32_t> csamp;
    const uint64_t sh1 = hash_sampler_ssharp_words(raw_samp.data(), 6u, kSampStride, &csamp);
    EXPECT_EQ(csamp.size(), 2u);
    EXPECT_EQ(csamp[0], 1u);
    EXPECT_EQ(csamp[1], 4u);
    write_ssharp(4, 0x00000400u, 0x0fff0000u, 0x01500000u, 0u);
    const uint64_t sh2 = hash_sampler_ssharp_words(raw_samp.data(), 6u, kSampStride, &csamp);
    EXPECT_TRUE(sh1 != sh2);
}

void test_registry_lifecycle() {
    auto& reg = TexBankHeapRegistry::global();
    reg.reset();
    EXPECT_EQ(reg.combined_generation(), 0ull);
    EXPECT_TRUE(reg.latest_textures() == nullptr);
    EXPECT_TRUE(reg.latest_samplers() == nullptr);

    std::vector<TexHeapSlot> s2d{{10u, 100u, 71u, 0u, 8u, 0u, 1u, false}};
    std::vector<TexHeapSlot> s2da{{20u, 200u, 45u, 0u, 1u, 0u, 4u, true}};
    const uint64_t g1 = reg.publish_textures(7u, s2d, s2da);
    EXPECT_TRUE(g1 > 0u);
    // Identical publish does not bump generation.
    const uint64_t g2 = reg.publish_textures(7u, s2d, s2da);
    EXPECT_EQ(g1, g2);

    reg.mark_tex_placed_scanned(7u, 0xdeadbeefull);
    EXPECT_TRUE(reg.tex_placed_hash_matches(7u, 0xdeadbeefull));
    reg.invalidate_placed_scan();
    EXPECT_TRUE(!reg.tex_placed_hash_matches(7u, 0xdeadbeefull));
    EXPECT_TRUE(reg.latest_textures() != nullptr);  // invalidate preserves published snapshot

    auto snap = reg.latest_textures();
    EXPECT_EQ(snap->max_2d_slot, 10u);
    EXPECT_EQ(snap->max_2da_slot, 20u);

    std::vector<SamplerHeapSlot> samps{{3u, 0x15u, 1u, 1u, 1u, 1u, 0u, 0u, 0x42000000u}};
    const uint64_t sg1 = reg.publish_samplers(9u, samps);
    EXPECT_TRUE(sg1 > 0u);
    EXPECT_EQ(reg.publish_samplers(9u, samps), sg1);
    EXPECT_EQ(reg.latest_samplers()->max_slot, 3u);
    reg.reset();
}

void test_candidate_prioritization_and_sampler_canon() {
    // When count <= capacity, preserves exact discovery order.
    std::vector<TexBankCandidate> small;
    small.push_back({0u, 5u, 10u, 64u, 64u, 1u, 1u, false, true, false});
    small.push_back({1u, 2u, 99u, 1024u, 1024u, 10u, 4u, true, true, false});
    std::vector<uint32_t> out;
    select_tex_bank_candidates(small, 4u, &out);
    EXPECT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 0u);
    EXPECT_EQ(out[1], 1u);

    // When count > capacity, active_draw_hint & populated mipmapped assets win over empty/1x1 placeholders.
    std::vector<TexBankCandidate> many;
    many.push_back({0u, 0u, 1u, 1u, 1u, 1u, 1u, false, true, false});        // empty 1x1 placeholder
    many.push_back({1u, 1u, 2u, 1024u, 1024u, 9u, 1u, true, true, false});   // older populated asset
    many.push_back({2u, 2u, 500u, 1024u, 1024u, 9u, 1u, true, true, false}); // newer populated asset (higher resource_id)
    many.push_back({3u, 3u, 50u, 256u, 256u, 1u, 1u, true, false, false});   // RT without mips
    many.push_back({4u, 4u, 12u, 4u, 4u, 1u, 1u, true, true, true});         // active draw hint
    select_tex_bank_candidates(many, 3u, &out);
    EXPECT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0], 4u);  // active draw hint
    EXPECT_EQ(out[1], 2u);  // newer populated mipmapped asset
    EXPECT_EQ(out[2], 1u);  // older populated mipmapped asset

    // Sampler canonicalization: anisotropic forces linear + clamps anisotropy 1..16.
    SamplerHeapSlot aniso{};
    aniso.filter = 0x55u;  // D3D12_FILTER_ANISOTROPIC
    aniso.address_u = 1u;  // Wrap
    aniso.address_v = 2u;  // Mirror
    aniso.address_w = 3u;  // Clamp
    aniso.max_anisotropy = 32u;
    aniso.min_lod_bits = float_bits_canon(-5.0f);
    aniso.max_lod_bits = float_bits_canon(100.0f);
    const auto cs = canonicalize_sampler_slot(aniso, false);
    EXPECT_EQ(cs.address_u, 1u);
    EXPECT_EQ(cs.address_v, 2u);
    EXPECT_EQ(cs.address_w, 0u);
    EXPECT_EQ(cs.mag_filter, 1u);
    EXPECT_EQ(cs.min_filter, 1u);
    EXPECT_EQ(cs.mipmap_filter, 1u);
    EXPECT_EQ(cs.max_anisotropy, 16u);
    EXPECT_EQ(cs.compare, 0u);
    EXPECT_EQ(cs.lod_min_bits, float_bits_canon(0.0f));
    EXPECT_EQ(cs.lod_max_bits, float_bits_canon(32.0f));

    SamplerHeapSlot cmp{};
    cmp.filter = 0x95u;  // comparison linear
    cmp.comparison_func = 7u;  // GreaterEqual
    const auto cs_cmp = canonicalize_sampler_slot(cmp, true);
    EXPECT_EQ(cs_cmp.compare, 7u);
}

void test_wave16_depth2darray_1d_lut_and_active_hints() {
    // 1. Depth2dArray: true depth shadow maps (render attachments, mip_count==1, low resource_id)
    // must unconditionally outrank FloatDepthTwin streamed color arrays (high resource_id, mipmapped,
    // even if active_draw_hint is set on a color array).
    std::vector<TexBankCandidate> depth_cands;
    // 5 high-resource_id FloatDepthTwin color arrays (is_true_depth = false).
    for (uint32_t i = 0; i < 5u; ++i) {
        TexBankCandidate c{};
        c.candidate_idx = i;
        c.first_heap_slot = i;
        c.resource_id = 130000u + i;
        c.width = 1024u;
        c.height = 1024u;
        c.mip_count = 9u;
        c.heap_ref_count = 2u;
        c.has_content = true;
        c.is_asset = true;
        c.active_draw_hint = (i == 4u);
        c.is_true_depth = false;
        depth_cands.push_back(c);
    }
    // 3 real render-attachment depth shadow maps (tex 8958/8955/8994: is_asset=false, mip_count=1).
    for (uint32_t i = 0; i < 3u; ++i) {
        TexBankCandidate c{};
        c.candidate_idx = 5u + i;
        c.first_heap_slot = 100u + i;
        c.resource_id = 8955u + i * 3u;
        c.width = 1024u;
        c.height = 1024u;
        c.mip_count = 1u;
        c.heap_ref_count = 1u;
        c.has_content = true;
        c.is_asset = false;
        c.active_draw_hint = false;
        c.is_true_depth = true;
        depth_cands.push_back(c);
    }
    std::vector<uint32_t> out;
    select_tex_bank_candidates(depth_cands, 4u, &out, BankKind::Depth2dArray);
    EXPECT_EQ(out.size(), 4u);
    // Slots 0..2 MUST be all 3 true depth shadow maps (descending resource_id: 7, 6, 5).
    EXPECT_EQ(out[0], 7u);
    EXPECT_EQ(out[1], 6u);
    EXPECT_EQ(out[2], 5u);
    // Remaining slot 3 goes to the active_draw_hint FloatDepthTwin candidate (idx 4).
    EXPECT_EQ(out[3], 4u);
    EXPECT_TRUE(compute_tex_bank_priority(depth_cands[5], BankKind::Depth2dArray) >
                compute_tex_bank_priority(depth_cands[4], BankKind::Depth2dArray));
    // In a color bank (Tex2d), is_true_depth must NOT get the +2000 boost over color assets.
    EXPECT_TRUE(compute_tex_bank_priority(depth_cands[0], BankKind::Tex2d) >
                compute_tex_bank_priority(depth_cands[5], BankKind::Tex2d));

    // 2. Tex2d: active-draw textures win first (tie-broken by active_draw_refs), followed by
    // populated height==1 1D/LUT textures (no -250 penalty), beating idle high-resource_id assets.
    std::vector<TexBankCandidate> color_cands;
    // 0..3: idle background streamed 2D assets with very high resource_ids (146900..146903).
    for (uint32_t i = 0; i < 4u; ++i) {
        TexBankCandidate c{};
        c.candidate_idx = i;
        c.first_heap_slot = i;
        c.resource_id = 146900u + i;
        c.width = 1024u;
        c.height = 1024u;
        c.mip_count = 10u;
        c.has_content = true;
        c.is_asset = true;
        color_cands.push_back(c);
    }
    // 4: RTGI 1D/LUT (256x1, low startup resource_id, mip_count==1).
    {
        TexBankCandidate c{};
        c.candidate_idx = 4u;
        c.first_heap_slot = 50u;
        c.resource_id = 500u;
        c.width = 256u;
        c.height = 1u;
        c.mip_count = 1u;
        c.has_content = true;
        c.is_asset = true;
        color_cands.push_back(c);
    }
    // 5: GPU-computed 1D/LUT (32x1, is_asset=false, has_content=true).
    {
        TexBankCandidate c{};
        c.candidate_idx = 5u;
        c.first_heap_slot = 51u;
        c.resource_id = 600u;
        c.width = 32u;
        c.height = 1u;
        c.mip_count = 1u;
        c.has_content = true;
        c.is_asset = false;
        color_cands.push_back(c);
    }
    // 6: Empty unpopulated 256x1 placeholder (has_content=false) must NOT beat real assets.
    {
        TexBankCandidate c{};
        c.candidate_idx = 6u;
        c.first_heap_slot = 52u;
        c.resource_id = 150000u;
        c.width = 256u;
        c.height = 1u;
        c.mip_count = 1u;
        c.has_content = false;
        c.is_asset = true;
        color_cands.push_back(c);
    }
    // 7: Active-draw character fabric (low resource_id, bound by 43 draws).
    {
        TexBankCandidate c{};
        c.candidate_idx = 7u;
        c.first_heap_slot = 60u;
        c.resource_id = 87600u;
        c.width = 512u;
        c.height = 512u;
        c.mip_count = 9u;
        c.has_content = true;
        c.is_asset = true;
        c.active_draw_hint = true;
        c.active_draw_refs = 43u;
        color_cands.push_back(c);
    }
    // 8: Active-draw prop texture (higher resource_id, bound by only 2 draws -> loses tie to idx 7).
    {
        TexBankCandidate c{};
        c.candidate_idx = 8u;
        c.first_heap_slot = 61u;
        c.resource_id = 140000u;
        c.width = 512u;
        c.height = 512u;
        c.mip_count = 9u;
        c.has_content = true;
        c.is_asset = true;
        c.active_draw_hint = true;
        c.active_draw_refs = 2u;
        color_cands.push_back(c);
    }
    select_tex_bank_candidates(color_cands, 5u, &out, BankKind::Tex2d);
    EXPECT_EQ(out.size(), 5u);
    EXPECT_EQ(out[0], 7u);  // active draw, 43 refs
    EXPECT_EQ(out[1], 8u);  // active draw, 2 refs
    EXPECT_EQ(out[2], 4u);  // populated 256x1 LUT (score 900)
    EXPECT_EQ(out[3], 5u);  // populated 32x1 LUT (score 800)
    EXPECT_EQ(out[4], 3u);  // highest-resource_id idle asset (score 750)

    // 3. ActiveFrameTexTracker: 2-frame rolling retention, cached BG reuse, stable steady-state epoch.
    ActiveFrameTexTracker tracker;
    const int dev1 = 1;
    const int dev2 = 2;
    tracker.ensure_device(&dev1);
    tracker.begin_bind_group(10u, 1u);
    tracker.note_bind_group_sampled_texture(10u, 87601u, 1u);
    const uint64_t ep1 = tracker.epoch();
    EXPECT_EQ(tracker.active_refs(87601u, 1u), 1u);
    // Repeated use in the same frame increments refs without bumping epoch.
    tracker.note_sampled_texture(87601u, 1u);
    EXPECT_EQ(tracker.active_refs(87601u, 1u), 2u);
    EXPECT_EQ(tracker.epoch(), ep1);
    // At the start of frame 2 (before frame-2 G-buffer draws), frame-1 textures remain active.
    EXPECT_EQ(tracker.active_refs(87601u, 2u), 2u);
    // Reusing cached BG 10 on frame 2 rolls frame once and does NOT double-bump epoch for known tex.
    tracker.note_bind_group_used(10u, 2u);
    const uint64_t ep2 = tracker.epoch();
    EXPECT_EQ(ep2, ep1 + 1u);
    EXPECT_EQ(tracker.active_refs(87601u, 2u), 3u);  // 1 in frame 2 + 2 in frame 1
    // Introducing a genuinely new active texture on frame 2 bumps epoch immediately.
    tracker.note_sampled_texture(99001u, 2u);
    EXPECT_EQ(tracker.epoch(), ep2 + 1u);
    EXPECT_EQ(tracker.active_refs(99001u, 2u), 1u);
    // Advancing to frame 4 expires frame 2 textures.
    EXPECT_EQ(tracker.active_refs(87601u, 4u), 0u);
    // Device change resets all tracked hints.
    tracker.ensure_device(&dev2);
    EXPECT_EQ(tracker.active_refs(87601u, 2u), 0u);
    EXPECT_EQ(tracker.epoch(), 0u);
}

void test_adaptive_bgl_caps() {
    struct MockLe {
        uint8_t kind;
        uint8_t subtype;
        uint8_t view_dim;
        uint8_t storage_format;
    };
    std::vector<MockLe> entries;
    entries.push_back({0u, 2u, 2u, kLutTagTex2d});
    for (uint32_t s = 0; s < 12u; ++s) entries.push_back({2u, 0u, 2u, encode_slot_tag(s)});
    entries.push_back({0u, 2u, 2u, kLutTagTex2dArray});
    for (uint32_t s = 0; s < 6u; ++s) entries.push_back({2u, 0u, 3u, encode_slot_tag(s)});
    entries.push_back({0u, 2u, 2u, kLutTagDepth2dArray});
    for (uint32_t s = 0; s < 4u; ++s) entries.push_back({2u, 2u, 3u, encode_slot_tag(s)});
    entries.push_back({0u, 0u, 2u, kLutTagCubeArray});  // UBO-backed CubeArray LUT
    for (uint32_t s = 0; s < 3u; ++s) entries.push_back({2u, 0u, 5u, encode_slot_tag(s)});
    entries.push_back({0u, 2u, 2u, kLutTagSampler});
    for (uint32_t s = 0; s < 5u; ++s) entries.push_back({1u, 0u, 2u, encode_slot_tag(s)});
    entries.push_back({0u, 0u, 2u, kLutTagComparisonSampler});  // UBO-backed ComparisonSampler LUT
    for (uint32_t s = 0; s < 2u; ++s) entries.push_back({1u, 2u, 2u, encode_slot_tag(s)});

    const BglBankCaps caps = detect_bgl_bank_caps(entries);
    EXPECT_TRUE(caps.any);
    EXPECT_EQ(caps.capacity_of(BankKind::Tex2d), 12u);
    EXPECT_EQ(caps.capacity_of(BankKind::Tex2dArray), 6u);
    EXPECT_EQ(caps.capacity_of(BankKind::Depth2dArray), 4u);
    EXPECT_EQ(caps.capacity_of(BankKind::CubeArray), 3u);
    EXPECT_EQ(caps.capacity_of(BankKind::Sampler), 5u);
    EXPECT_EQ(caps.capacity_of(BankKind::ComparisonSampler), 2u);
}

void test_stage_reflection_and_prewarm_roundtrip() {
    static constexpr const char* kJson = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0000000000001234": {
          "stage": "fragment",
          "bindings": [
            {"group": 0, "binding": 128, "kind": "read_only_storage", "min_binding_size_bytes": 4, "source": {"tex_bank_lut": "2d"}},
            {"group": 0, "binding": 129, "kind": "texture", "view_dimension": "2d", "sample_type": "float", "source": {"tex_bank_slot": {"kind": "2d", "slot": 0}}},
            {"group": 0, "binding": 130, "kind": "texture", "view_dimension": "2d", "sample_type": "float", "source": {"tex_bank_slot": {"kind": "2d", "slot": 7}}},
            {"group": 0, "binding": 131, "kind": "read_only_storage", "min_binding_size_bytes": 4, "source": {"tex_bank_lut": "2d-array"}},
            {"group": 0, "binding": 132, "kind": "texture", "view_dimension": "2d-array", "sample_type": "float", "source": {"tex_bank_slot": {"kind": "2d-array", "slot": 3}}},
            {"group": 0, "binding": 133, "kind": "read_only_storage", "min_binding_size_bytes": 4, "source": {"tex_bank_lut": "depth-2d-array"}},
            {"group": 0, "binding": 134, "kind": "texture", "view_dimension": "2d-array", "sample_type": "depth", "source": {"tex_bank_slot": {"kind": "depth-2d-array", "slot": 1}}},
            {"group": 0, "binding": 135, "kind": "read_only_storage", "min_binding_size_bytes": 4, "source": {"tex_bank_lut": "sampler"}},
            {"group": 0, "binding": 136, "kind": "sampler", "source": {"tex_bank_slot": {"kind": "sampler", "slot": 2}}},
            {"group": 0, "binding": 137, "kind": "uniform", "min_binding_size_bytes": 8192, "source": {"tex_bank_lut": "comparison-sampler"}},
            {"group": 0, "binding": 138, "kind": "comparison_sampler", "source": {"tex_bank_slot": {"kind": "comparison-sampler", "slot": 0}}},
            {"group": 0, "binding": 139, "kind": "uniform", "min_binding_size_bytes": 65536, "source": {"tex_bank_lut": "cube-array"}},
            {"group": 0, "binding": 140, "kind": "texture", "view_dimension": "cube-array", "sample_type": "float", "source": {"tex_bank_slot": {"kind": "cube-array", "slot": 2}}}
          ]
        }
      }
    })";

    // 1. Parse via `stage_reflection.cpp`.
    StageReflectionIndex tbl;
    std::string err;
    const bool parsed = parse_stage_reflection_json(kJson, &tbl, &err);
    EXPECT_TRUE(parsed);
    if (!parsed) std::fprintf(stderr, "parse error: %s\n", err.c_str());
    const auto st_it = tbl.find(0x1234ull);
    EXPECT_TRUE(st_it != tbl.end());
    if (st_it == tbl.end()) return;
    const StageReflection* st = &st_it->second;
    EXPECT_EQ(st->bindings.size(), 13u);
    EXPECT_EQ(st->bindings[0].source, ReflectedSource::TexBankLut);
    EXPECT_EQ(st->bindings[0].tex_bank_kind(), static_cast<uint8_t>(BankKind::Tex2d));
    EXPECT_EQ(st->bindings[2].source, ReflectedSource::TexBankSlot);
    EXPECT_EQ(st->bindings[2].tex_bank_kind(), static_cast<uint8_t>(BankKind::Tex2d));
    EXPECT_EQ(st->bindings[2].tex_bank_slot(), 7u);
    EXPECT_EQ(st->bindings[11].kind, ReflectedBindingKind::Uniform);
    EXPECT_EQ(st->bindings[11].source, ReflectedSource::TexBankLut);
    EXPECT_EQ(st->bindings[11].tex_bank_kind(), static_cast<uint8_t>(BankKind::CubeArray));
    EXPECT_EQ(st->bindings[12].source, ReflectedSource::TexBankSlot);
    EXPECT_EQ(st->bindings[12].tex_bank_kind(), static_cast<uint8_t>(BankKind::CubeArray));
    EXPECT_EQ(st->bindings[12].tex_bank_slot(), 2u);

    // 2. Join against an empty root signature — bank bindings must succeed with zero unresolved entries!
    d3d12_state::RootSignatureDesc rs{};
    std::vector<ReflectedStageRef> inputs = {{playgta6::GpuShaderStageBits::Fragment, st, 0u}};
    bridge::PipelineLayoutDesc joined{};
    JoinStats jstats{};
    std::string report;
    const bool join_ok = join_pipeline_layout(rs, false, inputs, &joined, &report, &jstats);
    EXPECT_TRUE(join_ok);
    if (!join_ok) std::fprintf(stderr, "join error: %s\n", report.c_str());
    EXPECT_EQ(jstats.unresolved_bindings, 0u);
    EXPECT_EQ(joined.groups.size(), 1u);
    EXPECT_EQ(joined.groups[0].bindings.size(), 13u);

    using playgta6::GpuBufferBindingType;
    using playgta6::GpuTextureViewDimension;
    namespace EntryFlags = playgta6::GpuBindGroupLayoutEntryFlags;
    // Dynamic-offset promotion must NEVER mark UBO or ReadOnlyStorage TexBank LUTs as HasDynamicOffset!
    std::vector<uint8_t> group_mod;
    dynamic_cbv::promote_layout_dynamic_buffers(joined.groups, true, true, &group_mod);
    const auto& bs = joined.groups[0].bindings;
    EXPECT_EQ(bs[0].entry.storage_format, kLutTagTex2d);
    EXPECT_TRUE(bs[0].join.cube_array_lut);
    EXPECT_EQ(bs[0].entry.flags & EntryFlags::HasDynamicOffset, 0u);
    EXPECT_EQ(bs[1].entry.storage_format, encode_slot_tag(0u));
    EXPECT_EQ(bs[2].entry.storage_format, encode_slot_tag(7u));
    EXPECT_EQ(bs[3].entry.storage_format, kLutTagTex2dArray);
    EXPECT_EQ(bs[4].entry.storage_format, encode_slot_tag(3u));
    EXPECT_EQ(bs[5].entry.storage_format, kLutTagDepth2dArray);
    EXPECT_EQ(bs[6].entry.storage_format, encode_slot_tag(1u));
    EXPECT_EQ(bs[7].entry.storage_format, kLutTagSampler);
    EXPECT_EQ(bs[8].entry.storage_format, encode_slot_tag(2u));
    EXPECT_EQ(bs[9].entry.storage_format, kLutTagComparisonSampler);
    EXPECT_EQ(bs[9].entry.binding_type, static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    EXPECT_EQ(bs[9].entry.flags & EntryFlags::HasDynamicOffset, 0u);
    EXPECT_EQ(bs[10].entry.storage_format, encode_slot_tag(0u));
    EXPECT_EQ(bs[11].entry.storage_format, kLutTagCubeArray);
    EXPECT_EQ(bs[11].entry.binding_type, static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    EXPECT_EQ(bs[11].entry.min_binding_size, 65536u);
    EXPECT_EQ(bs[11].entry.flags & EntryFlags::HasDynamicOffset, 0u);
    EXPECT_EQ(bs[12].entry.storage_format, encode_slot_tag(2u));
    EXPECT_EQ(bs[12].entry.view_dimension, static_cast<uint8_t>(GpuTextureViewDimension::CubeArray));

    // 3. Parse the exact same JSON via `native_exec/reflection_model.h` (DOM + streaming loader).
    bool model_ok = true;
    try {
        native_exec::reflect::Json root;
        native_exec::reflect::parse_json(kJson, &root);
        const auto parsed_model = native_exec::reflect::parse_stage_reflection_sidecar(root);
        EXPECT_EQ(parsed_model.size(), 1u);
        native_exec::reflect::ReflectionRegistry loader;
        const std::string lerr = loader.load(kJson);
        EXPECT_TRUE(lerr.empty());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "reflection_model error: %s\n", ex.what());
        model_ok = false;
    }
    EXPECT_TRUE(model_ok);

    // 4. Reject mismatched binding shape (e.g. `2d-array` slot on `2d` texture).
    static constexpr const char* kBadJson = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0000000000005678": {
          "stage": "fragment",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d", "sample_type": "float", "source": {"tex_bank_slot": {"kind": "2d-array", "slot": 0}}}
          ]
        }
      }
    })";
    StageReflectionIndex bad_tbl;
    std::string bad_err;
    EXPECT_TRUE(!parse_stage_reflection_json(kBadJson, &bad_tbl, &bad_err));

    // 5. Verify prewarm binary serialize/deserialize preserves `storage_format` tags & `cube_array_lut`.
    PrewarmPipelineDesc pdesc{};
    pdesc.kind = kPrewarmKindGraphics;
    pdesc.has_layout = true;
    pdesc.layout = joined;
    const std::vector<uint8_t> blob = encode_prewarm_pipeline_desc(pdesc);
    EXPECT_TRUE(!blob.empty());
    PrewarmPipelineDesc roundtrip{};
    EXPECT_TRUE(decode_prewarm_pipeline_desc(blob.data(), blob.size(), &roundtrip));
    EXPECT_TRUE(roundtrip.has_layout);
    EXPECT_EQ(roundtrip.layout.groups.size(), 1u);
    EXPECT_EQ(roundtrip.layout.groups[0].bindings.size(), 13u);
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[0].entry.storage_format, kLutTagTex2d);
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[2].entry.storage_format, encode_slot_tag(7u));
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[10].entry.storage_format, encode_slot_tag(0u));
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[11].entry.storage_format, kLutTagCubeArray);
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[11].entry.binding_type,
              static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    EXPECT_EQ(roundtrip.layout.groups[0].bindings[12].entry.storage_format, encode_slot_tag(2u));
    EXPECT_TRUE(roundtrip.layout.groups[0].bindings[2].join.cube_array_lut);
}

void test_bind_group_cache_scans_heaps() {
    using namespace d3d12_state;
    TexBankHeapRegistry::global().reset();

    DescriptorHeapRegistry heaps;
    DescriptorHeap* tex_heap = nullptr;
    DescriptorHeap* samp_heap = nullptr;
    EXPECT_EQ(heaps.create_heap({DescriptorHeapType::CbvSrvUav, 32u, DescriptorHeapFlags::ShaderVisible}, &tex_heap),
              Status::Ok);
    EXPECT_EQ(heaps.create_heap({DescriptorHeapType::Sampler, 16u, DescriptorHeapFlags::ShaderVisible}, &samp_heap),
              Status::Ok);

    ViewDesc v2d{};
    v2d.format = 71u;  // BC1_UNORM
    v2d.dimension = ViewDimension::Texture2D;
    v2d.first_mip = 0u;
    v2d.mip_levels = 5u;
    EXPECT_EQ(heaps.create_shader_resource_view(1001u, &v2d, tex_heap->cpu_handle(4u)), Status::Ok);

    ViewDesc v2da{};
    v2da.format = 45u;  // D32_FLOAT
    v2da.dimension = ViewDimension::Texture2DArray;
    v2da.first_array_slice = 0u;
    v2da.array_size = 4u;
    EXPECT_EQ(heaps.create_shader_resource_view(2002u, &v2da, tex_heap->cpu_handle(9u)), Status::Ok);

    ViewDesc vca{};
    vca.format = 10u;  // R16G16B16A16_FLOAT
    vca.dimension = ViewDimension::TextureCubeArray;
    vca.first_array_slice = 0u;
    vca.array_size = 3u;  // 3 cubes = 18 slices
    EXPECT_EQ(heaps.create_shader_resource_view(3003u, &vca, tex_heap->cpu_handle(12u)), Status::Ok);

    SamplerDesc sd{};
    sd.filter = 0x15u;
    sd.address_u = 1u;
    sd.address_v = 1u;
    sd.address_w = 1u;
    EXPECT_EQ(heaps.create_sampler(sd, samp_heap->cpu_handle(2u)), Status::Ok);

    RootSignature rs;
    EXPECT_TRUE(RootSignature::build(RootSignatureDesc{}, &rs).ok());

    ShaderBinding lut_bind{};
    lut_bind.binding = 128u;
    lut_bind.register_class = DescriptorRangeType::Srv;
    lut_bind.cube_array_lut = true;

    const BindGroupPlan plan =
        BindGroupPlan::build(rs, std::span<const ShaderBinding>(&lut_bind, 1u), WebGpuStage::Fragment);
    EXPECT_TRUE(plan.has_heap_indexed());

    RootArgumentState state;
    EXPECT_EQ(state.set_root_signature(BindPoint::Graphics, &rs), Status::Ok);
    DescriptorHeap* bound[2] = {tex_heap, samp_heap};
    EXPECT_EQ(state.set_descriptor_heaps(2u, bound), Status::Ok);

    BindGroupCache cache;
    const auto r1 = cache.get_or_build(state, BindPoint::Graphics, plan, 1u, nullptr, nullptr);
    EXPECT_EQ(r1.status, Status::Ok);
    EXPECT_TRUE(r1.rebuilt);
    EXPECT_TRUE(r1.bind_group != nullptr);
    EXPECT_EQ(r1.bind_group->null_entries, 0u);  // runtime bank entry is not counted as null/unresolved

    auto tsnap = TexBankHeapRegistry::global().latest_textures();
    auto ssnap = TexBankHeapRegistry::global().latest_samplers();
    EXPECT_TRUE(tsnap != nullptr);
    EXPECT_TRUE(ssnap != nullptr);
    EXPECT_EQ(tsnap->tex2d_slots.size(), 1u);
    EXPECT_EQ(tsnap->tex2d_slots[0].slot, 4u);
    EXPECT_EQ(tsnap->tex2d_slots[0].resource_id, 1001u);
    EXPECT_EQ(tsnap->tex2da_slots.size(), 1u);
    EXPECT_EQ(tsnap->tex2da_slots[0].slot, 9u);
    EXPECT_EQ(tsnap->tex2da_slots[0].resource_id, 2002u);
    EXPECT_EQ(tsnap->cubearr_slots.size(), 1u);
    EXPECT_EQ(tsnap->cubearr_slots[0].slot, 12u);
    EXPECT_EQ(tsnap->cubearr_slots[0].resource_id, 3003u);
    EXPECT_EQ(tsnap->cubearr_slots[0].layer_count, 18u);
    EXPECT_EQ(ssnap->slots.size(), 1u);
    EXPECT_EQ(ssnap->slots[0].slot, 2u);

    // Second lookup hits cache with zero rescan.
    const auto r2 = cache.get_or_build(state, BindPoint::Graphics, plan, 1u, nullptr, nullptr);
    EXPECT_EQ(r2.status, Status::Ok);
    EXPECT_TRUE(!r2.rebuilt);

    // Writing a new 2D SRV into the heap bumps generation and invalidates the bind group cache!
    EXPECT_EQ(heaps.create_shader_resource_view(1002u, &v2d, tex_heap->cpu_handle(11u)), Status::Ok);
    const auto r3 = cache.get_or_build(state, BindPoint::Graphics, plan, 1u, nullptr, nullptr);
    EXPECT_EQ(r3.status, Status::Ok);
    EXPECT_TRUE(r3.rebuilt);
    auto tsnap2 = TexBankHeapRegistry::global().latest_textures();
    EXPECT_EQ(tsnap2->tex2d_slots.size(), 2u);

    TexBankHeapRegistry::global().reset();
}

}  // namespace

int main() {
    test_tags_and_no_cube_collision();
    test_tsharp_and_ssharp_hashers();
    test_registry_lifecycle();
    test_candidate_prioritization_and_sampler_canon();
    test_wave16_depth2darray_1d_lut_and_active_hints();
    test_adaptive_bgl_caps();
    test_stage_reflection_and_prewarm_roundtrip();
    test_bind_group_cache_scans_heaps();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_tex_bank_heap: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_tex_bank_heap: all tests passed\n");
    return 0;
}
