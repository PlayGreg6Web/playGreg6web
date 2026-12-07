// Opt-in breakdown of why bind groups are created (#2419): gpu/bind_group_create_log.h.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/bind_group_create_log.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_bind_group_create_log.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace cl = playgta6::gpu::bind_group_create_log;
using Src = cl::Source;

GpuBindGroupEntry2 buffer(uint32_t binding, uint32_t id, uint64_t offset, uint64_t size = 256) {
    GpuBindGroupEntry2 e{};
    e.binding = binding;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e.resource_id = id;
    e.offset = offset;
    e.size = size;
    return e;
}

GpuBindGroupEntry2 texture(uint32_t binding, uint32_t id, uint16_t base_mip = 0) {
    GpuBindGroupEntry2 e{};
    e.binding = binding;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
    e.resource_id = id;
    e.view.base_mip_level = base_mip;
    return e;
}

void test_diff_classifies_entry_changes() {
    const std::vector<GpuBindGroupEntry2> a = {buffer(0, 10, 0), texture(1, 20)};
    const std::vector<Src> src = {Src::Root, Src::Table};
    CHECK(cl::diff_entries(true, {}, a, src) == cl::kFirst);
    CHECK(cl::diff_entries(false, a, a, src) == cl::kSame);
    std::vector<GpuBindGroupEntry2> b = a;
    b[0].offset = 256;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kBufferOffset | cl::kSrcRoot | cl::kBuffersOnly));
    b = a;
    b[0].resource_id = 11;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kBufferId | cl::kSrcRoot | cl::kBuffersOnly));
    b = a;
    b[0].size = 512;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kBufferSize | cl::kSrcRoot | cl::kBuffersOnly));
    // Every changed buffer entry relocated: kBuffersOnlyRelocated too.
    b = a;
    b[0].resource_id = 12;
    b[0].offset = 512;
    const std::vector<Src> reloc = {static_cast<Src>(static_cast<uint8_t>(Src::Table) |
                                                     static_cast<uint8_t>(Src::kRelocated)),
                                    Src::Table};
    CHECK(cl::diff_entries(false, a, b, reloc) == (cl::kBufferId | cl::kBufferOffset | cl::kSrcTable |
                                                   cl::kBuffersOnly | cl::kBuffersOnlyRelocated));
    b[1].resource_id = 23;  // a texture changed too: not buffers-only
    CHECK(cl::diff_entries(false, a, b, reloc) == (cl::kBufferId | cl::kBufferOffset | cl::kTexture | cl::kSrcTable));
    b = a;
    b[1].resource_id = 21;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kTexture | cl::kSrcTable));
    b = a;
    b[1].view.base_mip_level = 2;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kView | cl::kSrcTable));
    b = a;
    b[1].resource_id = 0;
    CHECK(cl::diff_entries(false, a, b, src) == (cl::kNullToggle | cl::kSrcTable));
    b.pop_back();
    CHECK(cl::diff_entries(false, a, b, src) == cl::kCount);
    // A missing source counts as Other.
    b = a;
    b[1].resource_id = 22;
    CHECK(cl::diff_entries(false, a, b, {}) == (cl::kTexture | cl::kSrcOther));
}

void test_off_records_nothing() {
    cl::disable();
    cl::note_create(cl::kFirst, 1);
    CHECK(cl::stats().creates == 0);
    const std::pair<const char*, uint64_t> totals[] = {{"x", 1}};
    CHECK(!cl::maybe_log(totals, true));
}

void test_counts_and_windowed_lines() {
    std::vector<std::string> lines;
    cl::enable([&](const std::string& l) { lines.push_back(l); }, 3600000);
    cl::note_create(cl::kFirst, 7);
    cl::note_create(cl::kBufferOffset | cl::kSrcRoot, 8);
    cl::note_create(cl::kBufferOffset | cl::kSrcRoot, 7);  // content created before
    const cl::Stats s = cl::stats();
    CHECK(s.creates == 3);
    CHECK(s.by_bit[0] == 1);
    CHECK(s.by_bit[3] == 2);
    CHECK(s.by_bit[9] == 2);
    CHECK(s.content_seen_before == 1);
    CHECK(s.offsetless_seen_before == 0);  // not passed
    cl::note_create(cl::kBufferOffset, 10, 55, 66);
    cl::note_create(cl::kBufferOffset, 11, 55, 67);
    CHECK(cl::stats().offsetless_seen_before == 1);
    CHECK(cl::stats().rangeless_seen_before == 0);
    CHECK(cl::stats().creates == 5);
    const std::pair<const char*, uint64_t> t1[] = {{"dispatches", 100}};
    CHECK(!cl::maybe_log(t1));  // the window has not elapsed
    CHECK(cl::maybe_log(t1, true));
    CHECK(lines.size() == 2 && lines[1].rfind("[bg_refresh_class]", 0) == 0);
    CHECK(lines[0].find("\"creates\": 5") != std::string::npos);
    CHECK(lines[0].find("\"content_seen_before\": 1") != std::string::npos);
    CHECK(lines[0].find("\"buffer_offset\": 4") != std::string::npos);
    CHECK(lines[0].find("\"offsetless_seen_before\": 1") != std::string::npos);
    CHECK(lines[0].find("\"dispatches\": 100") != std::string::npos);
    // The next line carries deltas.
    cl::note_create(cl::kSame, 9);
    const std::pair<const char*, uint64_t> t2[] = {{"dispatches", 130}};
    CHECK(cl::maybe_log(t2, true));
    CHECK(lines.size() == 4);
    CHECK(lines[2].find("\"creates\": 1") != std::string::npos);
    CHECK(lines[2].find("\"same\": 1") != std::string::npos);
    CHECK(lines[2].find("\"dispatches\": 30") != std::string::npos);
    cl::disable();
}

GpuBindGroupEntry2 buffer_entry(uint32_t binding, uint32_t id, uint64_t offset) {
    GpuBindGroupEntry2 e{};
    e.binding = binding;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e.resource_id = id;
    e.offset = offset;
    e.size = 256;
    return e;
}

void test_aligned_offsetless_hash() {
    std::vector<GpuBindGroupEntry2> a = {buffer_entry(0, 5, 0), buffer_entry(1, 6, 512)};
    std::vector<GpuBindGroupEntry2> b = a;
    // Offsets on the 256 grid could be dynamic offsets: same hash.
    b[0].offset = 256 * 7;
    b[1].offset = 256 * 9;
    CHECK(cl::aligned_offsetless_hash(a, 1) == cl::aligned_offsetless_hash(b, 1));
    CHECK(cl::aligned_offsetless_hash(a, 1) != cl::aligned_offsetless_hash(a, 2));  // another layout
    CHECK(cl::aligned_offsetless_hash(a, 1) != 0);
    // A 16-byte aligned CBV offset cannot: it stays in the hash.
    b[1].offset = 512 + 16;
    CHECK(cl::aligned_offsetless_hash(a, 1) != cl::aligned_offsetless_hash(b, 1));
    std::vector<GpuBindGroupEntry2> c = b;
    c[1].offset = 1024 + 16;
    CHECK(cl::aligned_offsetless_hash(b, 1) != cl::aligned_offsetless_hash(c, 1));
    // Another buffer or size is never folded.
    c = a;
    c[0].resource_id = 99;
    CHECK(cl::aligned_offsetless_hash(a, 1) != cl::aligned_offsetless_hash(c, 1));
    c = a;
    c[0].size = 512;
    CHECK(cl::aligned_offsetless_hash(a, 1) != cl::aligned_offsetless_hash(c, 1));
    // Past kMaxDynamicBufferEntries aligned entries the offsets stay in the hash.
    std::vector<GpuBindGroupEntry2> many, moved;
    for (uint32_t i = 0; i <= cl::kMaxDynamicBufferEntries; ++i) {
        many.push_back(buffer_entry(i, 10 + i, 0));
    }
    moved = many;
    moved[0].offset = 256;
    CHECK(cl::aligned_offsetless_hash(many, 1) == cl::aligned_offsetless_hash(moved, 1));
    moved = many;
    moved.back().offset = 256;
    CHECK(cl::aligned_offsetless_hash(many, 1) != cl::aligned_offsetless_hash(moved, 1));

    std::vector<std::string> lines;
    cl::enable([&](const std::string& l) { lines.push_back(l); }, 3600000);
    cl::note_create(cl::kBufferOffset, 20, 30, 40, 50);
    cl::note_create(cl::kBufferOffset, 21, 31, 41, 50);
    cl::note_create(cl::kBufferOffset, 22, 32, 42);  // not passed
    CHECK(cl::stats().aligned_offsetless_seen_before == 1);
    const std::pair<const char*, uint64_t> t[] = {{"x", 1}};
    CHECK(cl::maybe_log(t, true));
    CHECK(lines.size() == 2 && lines[0].find("\"aligned_offsetless_seen_before\": 1") != std::string::npos);
    cl::disable();
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, GpuBufferBindingType type) {
    GpuBindGroupLayoutEntry l{};
    l.binding = binding;
    l.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    l.binding_type = static_cast<uint8_t>(type);
    return l;
}

GpuBindGroupEntry2 sampler(uint32_t binding, uint32_t id) {
    GpuBindGroupEntry2 e{};
    e.binding = binding;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler);
    e.resource_id = id;
    return e;
}

void test_classify_refresh() {
    using RC = cl::RefreshClass;
    // 0, 1: uniform buffers; 2: storage buffer; 3: texture; 4: sampler.
    const std::vector<GpuBindGroupLayoutEntry> layout = {
        layout_entry(0, GpuBufferBindingType::Uniform), layout_entry(1, GpuBufferBindingType::Uniform),
        layout_entry(2, GpuBufferBindingType::ReadOnlyStorage), {}, {}};
    const std::vector<GpuBindGroupEntry2> a = {buffer(0, 10, 0, 64), buffer(1, 11, 0, 64), buffer(2, 12, 0, 4096),
                                               texture(3, 20), sampler(4, 30)};
    CHECK(cl::classify_refresh(true, {}, a, layout) == RC::First);
    CHECK(cl::classify_refresh(false, a, a, layout) == RC::Same);
    std::vector<GpuBindGroupEntry2> b = a;
    b[0].offset = 256;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::CbvOnly);
    b[1].resource_id = 99;  // another CBV buffer and a CBV size: still CBV only
    b[1].size = 128;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::CbvOnly);
    b = a;
    b[3].resource_id = 21;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::TexSampler);
    b = a;
    b[3].view.base_mip_level = 1;  // a view change of the same texture
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::TexSampler);
    b = a;
    b[4].resource_id = 31;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::TexSampler);
    b = a;
    b[2].offset = 4096;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::Storage);
    b = a;
    b[0].offset = 256;
    b[2].offset = 4096;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::Mixed);
    b = a;
    b[0].offset = 256;
    b[3].resource_id = 21;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::Mixed);
    // Another entry count or binding order.
    b = a;
    b.pop_back();
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::Mixed);
    b = a;
    b[0].binding = 7;
    CHECK(cl::classify_refresh(false, a, b, layout) == RC::Mixed);
    // A buffer entry without a layout entry counts as storage.
    CHECK(cl::classify_refresh(false, a, std::vector<GpuBindGroupEntry2>{buffer(0, 10, 256, 64), a[1], a[2], a[3], a[4]},
                               std::span<const GpuBindGroupLayoutEntry>{}) == RC::Storage);

    std::vector<std::string> lines;
    cl::enable([&](const std::string& l) { lines.push_back(l); }, 3600000);
    cl::note_refresh(RC::CbvOnly, true);
    cl::note_refresh(RC::CbvOnly, false);
    cl::note_refresh(RC::Mixed, true);
    cl::note_layout(2, 1);  // 3
    cl::note_layout(8, 0);  // 8
    cl::note_layout(6, 3);  // 9
    cl::note_layout(0, 0);
    const cl::Stats st = cl::stats();
    CHECK(st.refreshes[static_cast<size_t>(RC::CbvOnly)] == 2 && st.refresh_creates[static_cast<size_t>(RC::CbvOnly)] == 1);
    CHECK(st.layouts == 4 && st.layouts_le8 == 3 && st.layout_max == 9);
    const std::pair<const char*, uint64_t> t[] = {{"x", 1}};
    CHECK(cl::maybe_log(t, true));
    CHECK(lines.size() == 2);
    const std::string& c = lines[1];
    CHECK(c.rfind("[bg_refresh_class] {", 0) == 0);
    CHECK(c.find("\"refreshes\": 3, \"created\": 2") != std::string::npos);
    CHECK(c.find("\"class\": {\"first\": 0, \"same\": 0, \"cbv_only\": 2, \"tex_sampler\": 0, \"storage\": 0, \"mixed\": 1}") !=
          std::string::npos);
    CHECK(c.find("\"class_created\": {\"first\": 0, \"same\": 0, \"cbv_only\": 1") != std::string::npos);
    CHECK(c.find("\"layouts\": 4, \"layouts_le8\": 3, \"layouts_gt8\": 1") != std::string::npos);
    CHECK(c.find("\"layout_need\": {\"0\": 1, \"1-4\": 1, \"5-8\": 1, \"9-12\": 1, \"13+\": 0}") != std::string::npos);
    // The refresh counts are per window: the next line starts from zero.
    CHECK(cl::maybe_log(t, true));
    CHECK(lines[3].find("\"refreshes\": 0, \"created\": 0") != std::string::npos);
    cl::disable();
    cl::note_refresh(RC::Same, true);  // off: nothing recorded
    cl::note_layout(1, 1);
    CHECK(cl::stats().refreshes[static_cast<size_t>(RC::Same)] == 0 && cl::stats().layouts == 4);
}

}  // namespace

int main() {
    test_classify_refresh();
    test_diff_classifies_entry_changes();
    test_off_records_nothing();
    test_counts_and_windowed_lines();
    test_aligned_offsetless_hash();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_bind_group_create_log: ok");
    return 0;
}
