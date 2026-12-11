// Synthetic tests: ranged binary stage reflection (`.reflect.bin`, ROADMAP B3). The fixture bytes
// are what tools/reflect_bin.py writes for the document in tests/test_reflect_bin.py
// (test_cpp_fixture_bytes), so the Python writer and this reader agree on the layout.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gpu/stage_reflection_bin.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_stage_reflection_bin.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu;

// Stages 0xa1 (vertex), 0xb2 (fragment) and 0x4d535343000000d7 (compute, mesh_output); source
// `.reflect.json` size 1234.
const char* kFixtureHex =
    "5047365242494e00010000000100000003000000010000008800000000000000f101000000000000d204000000000000"
    "01020304050607080000000000000000a10000000000000000000000000000000001000000000000b200000000000000"
    "00010000000000009500000000000000d70000004353534d95010000000000005c000000010000007b22737461676522"
    "3a22766572746578222c227665727465785f696e70757473223a5b7b226c6f636174696f6e223a302c2276625f736c6f"
    "74223a302c22627974655f6f6666736574223a382c22636f6d706f6e656e7473223a322c22636f6d706f6e656e745f74"
    "797065223a22663332227d5d2c2262696e64696e6773223a5b7b2267726f7570223a302c2262696e64696e67223a302c"
    "226b696e64223a22726561645f6f6e6c795f73746f72616765222c226d696e5f62696e64696e675f73697a655f627974"
    "6573223a36342c22736f75726365223a7b22757365725f73677072223a382c227461626c655f627974655f6f66667365"
    "74223a307d7d5d7d7b227374616765223a22667261676d656e74222c2262696e64696e6773223a5b7b2267726f757022"
    "3a302c2262696e64696e67223a312c226b696e64223a22756e69666f726d222c226d696e5f62696e64696e675f73697a"
    "655f6279746573223a31362c22736f75726365223a7b22757365725f73677072223a392c22726f6f745f636f6e737461"
    "6e7473223a747275657d7d5d7d7b227374616765223a22636f6d70757465222c226d6573685f6f7574707574223a7b22"
    "6d61785f7665727469636573223a36342c226d61785f7072696d697469766573223a3132362c227665727465785f776f"
    "726473223a31327d7d";

std::vector<uint8_t> fixture() {
    std::vector<uint8_t> out;
    const std::string hex = kFixtureHex;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

struct Reads {
    std::shared_ptr<std::vector<uint8_t>> bytes;
    std::shared_ptr<std::atomic<int>> calls = std::make_shared<std::atomic<int>>(0);
    StageReflectionRangeRead fn() const {
        return [b = bytes, c = calls](uint64_t offset, void* dst, size_t len) {
            c->fetch_add(1);
            if (offset > b->size() || len > b->size() - offset) {
                return false;
            }
            std::memcpy(dst, b->data() + offset, len);
            return true;
        };
    }
};

std::span<const uint8_t> index_bytes(const std::vector<uint8_t>& bin) {
    return std::span<const uint8_t>(bin).subspan(kStageReflectionBinHeaderBytes, 3 * kStageReflectionBinEntryBytes);
}

void test_header_and_index() {
    const std::vector<uint8_t> bin = fixture();
    StageReflectionBinHeader h;
    std::string error;
    CHECK(parse_stage_reflection_bin_header(bin, &h, &error));
    CHECK(h.schema_version == 1 && h.stage_count == 3 && h.source_json_bytes == 1234);
    CHECK(h.records_offset == kStageReflectionBinHeaderBytes + 3 * kStageReflectionBinEntryBytes);
    CHECK(h.records_offset + h.records_size == bin.size());
    std::vector<StageReflectionBinEntry> index;
    CHECK(parse_stage_reflection_bin_index(h, index_bytes(bin), &index, &error));
    CHECK(index.size() == 3 && index[0].key == 0xa1 && index[1].key == 0xb2 && index[2].key == 0x4d535343000000d7ull);
    CHECK(index[2].flags == kStageReflectionBinMeshOutput && index[0].flags == 0);

    // Rejected: bad magic, unknown format, truncated, keys out of order, a record past the end.
    std::vector<uint8_t> bad = bin;
    bad[0] = 'X';
    CHECK(!parse_stage_reflection_bin_header(bad, &h, &error) && error == "bad magic");
    bad = bin;
    bad[8] = 2;
    CHECK(!parse_stage_reflection_bin_header(bad, &h, &error));
    CHECK(!parse_stage_reflection_bin_header(std::span<const uint8_t>(bin).first(10), &h, &error));
    CHECK(parse_stage_reflection_bin_header(bin, &h, &error));
    bad = bin;
    std::swap_ranges(bad.begin() + 64, bad.begin() + 72, bad.begin() + 88);  // swap the first two keys
    CHECK(!parse_stage_reflection_bin_index(h, index_bytes(bad), &index, &error));
    bad = bin;
    bad[64 + 2 * 24 + 17] = 0xff;  // last record size
    CHECK(!parse_stage_reflection_bin_index(h, index_bytes(bad), &index, &error));
}

void test_lazy_index() {
    Reads reads{std::make_shared<std::vector<uint8_t>>(fixture())};
    StageReflectionIndex index;
    std::string error;
    StageReflectionBinHeader h;
    std::vector<std::string> errors;
    uint64_t resident = 0;
    CHECK(load_stage_reflection_bin(
        reads.fn(), &index, &error, &h, [&](std::string_view m) { errors.emplace_back(m); },
        [&](uint64_t b) { resident = b; }));
    CHECK(index.lazy() && index.size() == 3 && index.lazy_loaded() == 0);
    CHECK(reads.calls->load() == 2);  // header + index only
    // Iteration sees seeds; the mesh flag comes from the index.
    int mesh = 0;
    for (const auto& kv : index) {
        mesh += kv.second.has_mesh_output ? 1 : 0;
        CHECK(kv.second.bindings.empty());
    }
    CHECK(mesh == 1);

    const auto vs = index.find(0xa1);
    CHECK(vs != index.end() && vs->second.stage == ReflectedStage::Vertex);
    CHECK(vs->second.vertex_inputs.size() == 1 && vs->second.vertex_inputs[0].byte_offset == 8);
    CHECK(vs->second.bindings.size() == 1 && vs->second.bindings[0].kind == ReflectedBindingKind::ReadOnlyStorage &&
          vs->second.bindings[0].min_binding_size == 64 && vs->second.bindings[0].user_sgpr() == 8);
    CHECK(index.lazy_loaded() == 1 && reads.calls->load() == 3 && resident > 0);
    CHECK(index.find(0xa1) == vs && reads.calls->load() == 3);           // parsed once
    CHECK(index.find(0xa2) == index.end() && reads.calls->load() == 3);  // unknown keys read nothing

    // Same stage as an eager parse of the JSON.
    StageReflectionIndex eager;
    CHECK(parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0xb2":{"stage":"fragment","bindings":[)"
        R"({"group":0,"binding":1,"kind":"uniform","min_binding_size_bytes":16,)"
        R"("source":{"user_sgpr":9,"root_constants":true}}]}}})",
        &eager, &error));
    const auto ps = index.find(0xb2);
    CHECK(ps != index.end() && ps->second.stage == ReflectedStage::Fragment && ps->second.bindings.size() == 1);
    CHECK(ps->second.bindings[0].source == eager.at(0xb2).bindings[0].source &&
          ps->second.bindings[0].user_sgpr() == eager.at(0xb2).bindings[0].user_sgpr() &&
          ps->second.bindings[0].min_binding_size == 16);
    const auto ms = index.find(0x4d535343000000d7ull);
    CHECK(ms != index.end() && ms->second.has_mesh_output && ms->second.mesh_output.max_vertices == 64 &&
          ms->second.mesh_output.vertex_words == 12);
    CHECK(index.contains(0xb2) && index.lazy_loaded() == 3 && index.lazy_failed() == 0 && errors.empty());
}

void test_failed_record_is_absent() {
    auto bytes = std::make_shared<std::vector<uint8_t>>(fixture());
    StageReflectionBinHeader h;
    std::string error;
    CHECK(parse_stage_reflection_bin_header(*bytes, &h, &error));
    (*bytes)[h.records_offset] = '[';  // 0xa1's record is no longer an object
    Reads reads{bytes};
    StageReflectionIndex index;
    std::vector<std::string> errors;
    CHECK(load_stage_reflection_bin(reads.fn(), &index, &error, nullptr,
                                    [&](std::string_view m) { errors.emplace_back(m); }));
    CHECK(index.find(0xa1) == index.end() && index.lazy_failed() == 1 && errors.size() == 1);
    CHECK(index.find(0xa1) == index.end() && errors.size() == 1);  // not retried
    CHECK(index.find(0xb2) != index.end());
}

void test_concurrent_first_lookups() {
    Reads reads{std::make_shared<std::vector<uint8_t>>(fixture())};
    StageReflectionIndex index;
    std::string error;
    CHECK(load_stage_reflection_bin(reads.fn(), &index, &error));
    const StageReflectionIndex& shared = index;
    std::atomic<int> found{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (uint64_t key : {0xa1ull, 0xb2ull, 0x4d535343000000d7ull}) {
                const auto it = shared.find(key);
                found += (it != shared.end() && (key != 0xa1 || it->second.vertex_inputs.size() == 1)) ? 1 : 0;
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(found.load() == 24 && index.lazy_loaded() == 3 && reads.calls->load() == 2 + 3);
}

// A slow record read (a ranged fetch) must not hold up the first lookup of another stage: the
// title's PSO job threads all load reflection at once (B3 boot stall, #3423).
void test_slow_load_does_not_block_other_stages() {
    Reads reads{std::make_shared<std::vector<uint8_t>>(fixture())};
    StageReflectionBinHeader h;
    std::string error;
    CHECK(parse_stage_reflection_bin_header(*reads.bytes, &h, &error));
    const uint64_t first_record = h.records_offset;  // 0xa1's record comes first
    auto other_loaded = std::make_shared<std::atomic<bool>>(false);
    auto a_entered = std::make_shared<std::atomic<bool>>(false);
    const StageReflectionRangeRead plain = reads.fn();
    StageReflectionRangeRead slow = [plain, first_record, other_loaded, a_entered](uint64_t offset, void* dst,
                                                                                   size_t len) {
        if (offset == first_record) {
            a_entered->store(true);
            for (int i = 0; i < 2000 && !other_loaded->load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        return plain(offset, dst, len);
    };
    StageReflectionIndex index;
    CHECK(load_stage_reflection_bin(std::move(slow), &index, &error));
    const StageReflectionIndex& shared = index;
    bool a_found = false;
    std::thread a([&] { a_found = shared.find(0xa1) != shared.end(); });
    while (!a_entered->load()) {
        std::this_thread::yield();
    }
    const auto start = std::chrono::steady_clock::now();
    const bool b_found = shared.find(0xb2) != shared.end();
    other_loaded->store(true);
    const auto waited = std::chrono::steady_clock::now() - start;
    // A second lookup of the stage being loaded waits for it and sees the same result.
    const bool a_again = shared.find(0xa1) != shared.end();
    a.join();
    CHECK(b_found && waited < std::chrono::milliseconds(1000));
    CHECK(a_found && a_again && index.lazy_loaded() == 2 && reads.calls->load() == 2 + 2);
}

// The prefetch fills every stage not looked up yet from chunked reads; lookups then read nothing.
void test_prefetch() {
    for (size_t chunk : {size_t{1}, size_t{300}, kStageReflectionBinPrefetchChunkBytes}) {
        Reads reads{std::make_shared<std::vector<uint8_t>>(fixture())};
        StageReflectionIndex index;
        std::string error;
        std::function<size_t(size_t)> prefetch;
        CHECK(load_stage_reflection_bin(reads.fn(), &index, &error, nullptr, {}, {}, &prefetch));
        CHECK(prefetch && index.lazy_loaded() == 0);
        CHECK(index.find(0xb2) != index.end() && reads.calls->load() == 3);  // looked up before the prefetch
        const size_t chunk_reads = chunk == 1 ? 3 : chunk == 300 ? 2 : 1;  // records of 256, 149, 92 bytes
        CHECK(prefetch(chunk) == 2 && index.lazy_loaded() == 3 && reads.calls->load() == 3 + int(chunk_reads));
        const auto vs = index.find(0xa1);
        CHECK(vs != index.end() && vs->second.vertex_inputs.size() == 1 && vs->second.vertex_inputs[0].byte_offset == 8);
        const auto ms = index.find(0x4d535343000000d7ull);
        CHECK(ms != index.end() && ms->second.mesh_output.vertex_words == 12);
        CHECK(reads.calls->load() == 3 + int(chunk_reads) && prefetch(chunk) == 0);
    }
    // A record that fails to parse is absent and not retried by a lookup.
    auto bytes = std::make_shared<std::vector<uint8_t>>(fixture());
    StageReflectionBinHeader h;
    std::string error;
    CHECK(parse_stage_reflection_bin_header(*bytes, &h, &error));
    (*bytes)[h.records_offset] = '[';
    Reads reads{bytes};
    StageReflectionIndex index;
    std::vector<std::string> errors;
    std::function<size_t(size_t)> prefetch;
    CHECK(load_stage_reflection_bin(reads.fn(), &index, &error, nullptr,
                                    [&](std::string_view m) { errors.emplace_back(m); }, {}, &prefetch));
    CHECK(prefetch(kStageReflectionBinPrefetchChunkBytes) == 2 && index.lazy_failed() == 1 && errors.size() == 1);
    CHECK(index.find(0xa1) == index.end() && index.find(0xb2) != index.end() && reads.calls->load() == 3);
}

void test_open_file() {
    auto bytes = std::make_shared<std::vector<uint8_t>>(fixture());
    int opens = 0;
    int closes = 0;
    int64_t json_size = 1234;
    std::vector<std::string> logs;
    StageReflectionBinFile io{
        [&](std::string_view p) -> int32_t {
            if (p != "shaders/x.wgsl.pack.reflect.bin") {
                return -2;
            }
            ++opens;
            return 7;
        },
        [bytes](int32_t h, uint64_t o, void* d, size_t n) -> int64_t {
            if (h != 7 || o >= bytes->size()) {
                return -5;
            }
            const size_t k = std::min<size_t>({n, bytes->size() - static_cast<size_t>(o), size_t{50}});  // short reads
            std::memcpy(d, bytes->data() + o, k);
            return static_cast<int64_t>(k);
        },
        [&](int32_t h) { closes += h == 7 ? 1 : 0; },
        [&](std::string_view p) -> int64_t { return p == "shaders/x.wgsl.pack.reflect.json" ? json_size : -2; },
        [&](std::string_view m) { logs.emplace_back(m); }};
    std::shared_ptr<StageReflectionIndex> out;
    CHECK(open_stage_reflection_bin(io, "shaders/x.wgsl.pack", &out));
    CHECK(out && out->size() == 3 && opens == 1 && closes == 0);
    CHECK(!logs.empty() && logs.back().find("indexed (3 stage(s)") != std::string::npos);
    CHECK(out->find(0xb2) != out->end());
    out.reset();
    CHECK(closes == 1);  // the index owned the handle

    // A `.reflect.json` of another size beside it: stale, not used.
    json_size = 999;
    CHECK(!open_stage_reflection_bin(io, "shaders/x.wgsl.pack", &out) && !out && closes == 2);
    CHECK(logs.back().find("stale") != std::string::npos);
    // No `.reflect.bin`: false, nothing logged.
    const size_t n = logs.size();
    CHECK(!open_stage_reflection_bin(io, "shaders/y.wgsl.pack", &out) && logs.size() == n);
}

}  // namespace

int main() {
    test_header_and_index();
    test_lazy_index();
    test_failed_record_is_absent();
    test_concurrent_first_lookups();
    test_slow_load_does_not_block_other_stages();
    test_prefetch();
    test_open_file();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_stage_reflection_bin: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_stage_reflection_bin: ok\n");
    return 0;
}
