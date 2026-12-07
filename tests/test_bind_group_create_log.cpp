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
    CHECK(lines.size() == 1);
    CHECK(lines[0].find("\"creates\": 5") != std::string::npos);
    CHECK(lines[0].find("\"content_seen_before\": 1") != std::string::npos);
    CHECK(lines[0].find("\"buffer_offset\": 4") != std::string::npos);
    CHECK(lines[0].find("\"offsetless_seen_before\": 1") != std::string::npos);
    CHECK(lines[0].find("\"dispatches\": 100") != std::string::npos);
    // The next line carries deltas.
    cl::note_create(cl::kSame, 9);
    const std::pair<const char*, uint64_t> t2[] = {{"dispatches", 130}};
    CHECK(cl::maybe_log(t2, true));
    CHECK(lines.size() == 2);
    CHECK(lines[1].find("\"creates\": 1") != std::string::npos);
    CHECK(lines[1].find("\"same\": 1") != std::string::npos);
    CHECK(lines[1].find("\"dispatches\": 30") != std::string::npos);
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
    CHECK(lines.size() == 1 && lines[0].find("\"aligned_offsetless_seen_before\": 1") != std::string::npos);
    cl::disable();
}

}  // namespace

int main() {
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
