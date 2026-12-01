#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "guest/audio_probes.h"
#include "guest/hash_registry_scan.h"
#include "guest/streaming_drain_probe.h"
#include "os/audio_file_stats.h"
#include "os/audio_stream_log.h"

namespace {
int g_failures = 0;
#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL [test_audio_probes.cpp:%d]: %s\n", __LINE__, #expr); \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

using namespace playgta6::guest;

void test_stream_log() {
    namespace asl = playgta6::os::audio_stream_log;
    asl::Log l;
    l.set_sources([]() -> uint64_t { return 1500; }, []() -> uint64_t { return 7; });
    for (int i = 0; i < 100; ++i) {
        l.record("xapu_voice_start", 1, static_cast<uint64_t>(i), 1);
    }
    l.record("probe_entry_stream_decoder_create", 0x10);
    CHECK(l.count("xapu_voice_start") == 100);
    CHECK(l.count("missing") == 0);
    const std::string j = l.to_json();
    CHECK(j.find("\"count\": 100, \"first_ms\": 1500, \"first_present\": 7") != std::string::npos);
    CHECK(j.find("probe_entry_stream_decoder_create") != std::string::npos);
    l.reset();
    CHECK(l.count("xapu_voice_start") == 0);
}

void test_probes() {
    AudioProbes p;
    CHECK(!p.active());
    const uint64_t none[4] = {0, 0, 0, 0};
    CHECK(p.hit(0x1000, none) == -1);
    p.configure({{"factory", 0x5000}, {"init", 0x2000}, {"dup", 0x2000}, {"zero", 0}});
    CHECK(p.active() && p.size() == 2);
    CHECK(p.find("factory") >= 0 && p.find("zero") == -1);
    const uint64_t opus[4] = {0x7ff00000, 11, 2, 0x100000000ull};
    const uint64_t xma[4] = {0x7ff00000, 5, 2, 0};
    bool first = false;
    const long f = p.hit(0x5000, opus, &first);
    CHECK(f == p.find("factory") && first);
    CHECK(p.hit(0x5000, opus, &first) == f && !first);
    p.hit(0x5000, xma);
    CHECK(p.hit(0x5001, opus) == -1 && p.hit(0x1fff, opus) == -1 && p.hit(0x9000, opus) == -1);
    const size_t fi = static_cast<size_t>(f);
    CHECK(p.calls(fi) == 3);
    CHECK(p.small_value(fi, 1, 11) == 2 && p.small_value(fi, 1, 5) == 1);
    CHECK(p.small_value(fi, 2, 2) == 3);
    CHECK(p.small_value(fi, 3, 0) == 1);  // xma call; the 1<<32 value is not tallied
    CHECK(p.calls(static_cast<size_t>(p.find("init"))) == 0);
    const std::string j = p.to_json();
    CHECK(j.find("\"name\": \"factory\"") != std::string::npos);
    CHECK(j.find("\"calls\": 3") != std::string::npos);
    CHECK(j.find("\"rdx\": {\"5\": 1, \"11\": 2}") != std::string::npos);
    CHECK(j.find("\"indirect_calls_only\": true") != std::string::npos);

    // Entry counters (lifter-emitted probes) are separate from the dispatch counts.
    const uint64_t init_args[4] = {1, 0x7ff00000, 3, 0};
    bool efirst = false;
    const long e = p.entry_hit(0x2000, init_args, &efirst);
    CHECK(e == p.find("init") && efirst);
    CHECK(p.entry_hit(0x2000, init_args, &efirst) == e && !efirst);
    CHECK(p.entry_hit(0x2001, init_args) == -1);
    const size_t ei = static_cast<size_t>(e);
    CHECK(p.entry_calls(ei) == 2 && p.calls(ei) == 0);
    CHECK(p.entry_small_value(ei, 0, 1) == 2 && p.entry_small_value(ei, 2, 3) == 2);
    CHECK(p.entry_calls(fi) == 0);
    CHECK(p.to_json().find("\"entry_calls\": 2") != std::string::npos);

    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) {
        ts.emplace_back([&] {
            for (int i = 0; i < 5000; ++i) p.hit(0x2000, none);
        });
    }
    for (auto& t : ts) t.join();
    CHECK(p.calls(static_cast<size_t>(p.find("init"))) == 20000);
    p.clear();
    CHECK(!p.active() && p.hit(0x5000, opus) == -1);
}

// The bloom pre-filter must never hide a probe: every configured address hits (dispatch and entry
// counters), and a sweep of other addresses (near misses, the whole range, random 64-bit values)
// matches a plain sorted-array reference.
void test_prefilter() {
    std::vector<AudioProbe> defs;
    std::vector<uint64_t> addrs;
    uint64_t x = 0x243F6A8885A308D3ull;
    auto next = [&] {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    };
    for (int i = 0; i < 6; ++i) {
        const uint64_t a = 0x140000000ull + (next() % 0xb06d000ull);
        addrs.push_back(a);
        defs.push_back({"p" + std::to_string(i), a});
    }
    AudioProbes p;
    p.configure(defs);
    CHECK(p.size() == addrs.size());
    const uint64_t args[4] = {1, 2, 3, 4};
    for (uint64_t a : addrs) {
        CHECK(p.may_hit(a));
        CHECK(p.hit(a, args) >= 0 && p.entry_hit(a, args) >= 0);
    }
    auto is_probe = [&](uint64_t t) {
        for (uint64_t a : addrs) {
            if (a == t) return true;
        }
        return false;
    };
    uint64_t hits = 0;
    uint64_t maybe = 0;
    auto probe = [&](uint64_t t) {
        const bool want = is_probe(t);
        const bool may = p.may_hit(t);
        CHECK(!want || may);
        maybe += may ? 1 : 0;
        const long got = p.hit(t, args);
        CHECK((got >= 0) == want);
        CHECK((p.entry_hit(t, args) >= 0) == want);
        hits += got >= 0 ? 1 : 0;
    };
    for (uint64_t a : addrs) {
        for (int64_t d = -3; d <= 3; ++d) probe(a + static_cast<uint64_t>(d));
    }
    for (uint64_t t = 0x140000000ull; t < 0x140000000ull + 0x40000; ++t) probe(t);
    for (int i = 0; i < 200000; ++i) probe(0x140000000ull + (next() % 0xb06d000ull));
    for (int i = 0; i < 20000; ++i) probe(next());
    CHECK(hits >= addrs.size());
    CHECK(maybe < 3000);  // the filter rejects nearly everything (about 6 of 1024 bits are set)
    for (uint64_t a : addrs) {
        const size_t i = static_cast<size_t>(p.hit(a, args));
        CHECK(p.address(i) == a);
        CHECK(p.calls(i) >= 2 && p.entry_calls(i) >= 2);
        CHECK(p.small_value(i, 0, 1) == p.calls(i) && p.small_value(i, 3, 4) == p.calls(i));
    }
    p.configure({});
    CHECK(!p.active() && !p.may_hit(addrs[0]) && p.hit(addrs[0], args) == -1);
    p.configure(defs);
    p.clear();
    CHECK(!p.may_hit(addrs[0]) && p.hit(addrs[0], args) == -1 && p.entry_hit(addrs[0], args) == -1);
}

void test_files() {
    namespace af = playgta6::os::audio_files;
    CHECK(af::path_names_audio("x:/Game/Audio/sfx.rpf"));
    CHECK(af::path_names_audio("pack/AUDIO_music.rpf"));
    CHECK(!af::path_names_audio("x/common.rpf") && !af::path_names_audio("aud"));
    af::Stats s;
    s.record("a/common.rpf", af::Outcome::Ok);
    s.record("a/audio1.rpf", af::Outcome::Ok);
    s.record("a/audio2.rpf", af::Outcome::Failed);
    CHECK(s.opens_total == 3 && s.audio_opens == 2 && s.audio_open_ok == 1 && s.audio_open_failed == 1);
    CHECK(s.opens_failed == 1 && s.opens_not_found == 0 && s.audio_open_not_found == 0);
    CHECK(s.failed_hash_count == 1 && s.failed_hash[0] == af::fnv1a("a/audio2.rpf"));
    // Probe misses are not failures: counted apart, per path hash, never in failed_path_hashes.
    s.record("pack/story000/data/audio/x.rpf", af::Outcome::NotFound);
    s.record("pack/story000/data/audio/x.rpf", af::Outcome::NotFound);
    s.record("changesets/a.meta", af::Outcome::NotFound);
    CHECK(s.opens_total == 6 && s.opens_not_found == 3 && s.opens_failed == 1);
    CHECK(s.audio_opens == 4 && s.audio_open_not_found == 2 && s.audio_open_failed == 1);
    CHECK(s.failed_hash_count == 1);
    CHECK(s.not_found_count(af::fnv1a("pack/story000/data/audio/x.rpf")) == 2);
    CHECK(s.not_found_count(af::fnv1a("changesets/a.meta")) == 1 && s.not_found_count(1) == 0);
    const std::string j = s.to_json();
    CHECK(j.find("\"audio_open_failed\": 1") != std::string::npos && j.find("audio2") == std::string::npos);
    CHECK(j.find("\"audio_open_not_found\": 2") != std::string::npos);
    CHECK(j.find("\"opens_not_found\": 3") != std::string::npos && j.find("\"count\": 2}") != std::string::npos);
    CHECK(j.find("\"not_found_overflow\": 0") != std::string::npos);
    for (int i = 0; i < 100; ++i) s.record("probe/" + std::to_string(i), af::Outcome::NotFound);
    CHECK(s.opens_not_found == 103 && s.to_json().find("\"not_found_overflow\": 38") != std::string::npos);
    s.reset();
    CHECK(s.audio_opens == 0 && s.failed_hash_count == 0 && s.opens_not_found == 0);
    CHECK(s.not_found_count(af::fnv1a("changesets/a.meta")) == 0);
}
}  // namespace

// The registry scan reads groups of 16 control bytes + 16 {key, value} slots; a high control bit
// marks an empty slot (its key is ignored even if it matches).
void test_hash_registry_scan() {
    std::vector<uint8_t> mem(2 * kHashRegistryGroupBytes, 0);
    for (int s = 0; s < 16; ++s) {
        mem[s] = 0x80;
        mem[kHashRegistryGroupBytes + s] = 0x80;
    }
    auto put = [&](size_t group, int slot, uint8_t ctrl, uint32_t key, uint64_t value) {
        uint8_t* g = mem.data() + group * kHashRegistryGroupBytes;
        g[slot] = ctrl;
        uint8_t* e = g + 0x10 + slot * 0x10;
        for (int i = 0; i < 4; ++i) e[i] = static_cast<uint8_t>(key >> (8 * i));
        for (int i = 0; i < 8; ++i) e[8 + i] = static_cast<uint8_t>(value >> (8 * i));
    };
    put(0, 3, 0x21, 0x11111111u, 0x7ff000001000ull);
    put(1, 15, 0x05, 0x22222222u, 0);
    put(1, 0, 0x80, 0x33333333u, 0x1234);  // empty: not counted
    const uint64_t base = 0x10000;
    auto read = [&](uint64_t va, void* dst, size_t len) {
        if (va < base || va + len > base + mem.size()) return false;
        std::memcpy(dst, mem.data() + (va - base), len);
        return true;
    };
    const auto r = scan_hash_registry(read, base, 2, {0x11111111u, 0x22222222u, 0x33333333u});
    CHECK(r.readable && r.full_slots == 2);
    CHECK(r.present[0] && !r.value_null[0]);
    CHECK(r.present[1] && r.value_null[1]);
    CHECK(!r.present[2]);
    CHECK(!scan_hash_registry(read, base, 3, {1}).readable);  // third group unreadable
    const auto empty = scan_hash_registry(read, 0, 0, {1});
    CHECK(empty.readable && empty.full_slots == 0 && !empty.present[0]);
}

// Streaming-drain probe: counters read through the owner pointer, only non-zero categories listed,
// bad pointers and unreadable blocks report unavailable, thread detection by rip or frame function.
void test_streaming_drain() {
    const uint64_t singleton = 0x5000, owner = 0x20000;
    std::vector<uint8_t> glob(8, 0), blk(kDrainBlockOffset + kDrainBlockBytes, 0);
    auto put64 = [](uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i)); };
    put64(glob.data(), owner);
    uint8_t* block = blk.data() + kDrainBlockOffset;
    put64(block + kDrainEntriesOffset + 3 * kDrainEntryStride + 0x18, 7);   // category 3, counter 1
    put64(block + kDrainEntriesOffset + 48 * kDrainEntryStride + 0x60, 2);  // category 48, counter 4
    put64(block + kDrainAllOffset + 0x30, 5);                               // aggregate counter 2
    auto read = [&](uint64_t va, void* dst, size_t len) {
        if (va >= singleton && va + len <= singleton + glob.size()) { std::memcpy(dst, glob.data() + (va - singleton), len); return true; }
        if (va >= owner && va + len <= owner + blk.size()) { std::memcpy(dst, blk.data() + (va - owner), len); return true; }
        return false;
    };
    const auto st = read_streaming_drain(read, singleton);
    CHECK(st.available && st.owner == owner && st.pending.size() == 2);
    CHECK(st.pending[0].index == 3 && st.pending[0].counters[1] == 7);
    CHECK(st.pending[1].index == 48 && st.pending[1].counters[4] == 2);
    CHECK(st.all[2] == 5 && st.all_sum == 5);
    const std::string j = streaming_drain_json(st, {4, 9});
    CHECK(j.find("\"all_sum\": 5") != std::string::npos && j.find("\"threads_in_drain\": [4, 9]") != std::string::npos);
    put64(glob.data(), 0xdead0000);  // bad pointer: no fault, just unavailable
    const auto bad = read_streaming_drain(read, singleton);
    CHECK(!bad.available && bad.owner == 0xdead0000);
    put64(glob.data(), 0);
    CHECK(!read_streaming_drain(read, singleton).available);
    CHECK(!read_streaming_drain(read, 0x9000).available);
    const uint64_t fn = 0x7000;
    CHECK(thread_in_drain(fn + 0x120, {}, fn) && thread_in_drain(1, {5, fn}, fn));
    CHECK(!thread_in_drain(fn + kDrainFunctionBytes, {fn - 1}, fn));
}

int main() {
    test_streaming_drain();
    test_probes();
    test_stream_log();
    test_hash_registry_scan();
    test_prefilter();
    test_files();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_audio_probes FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("test_audio_probes PASSED\n");
    return 0;
}
