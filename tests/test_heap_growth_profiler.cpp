// Unit tests for Wave 4 / R13 Task 3 (#2419):
// - Stripped `wasm-function[N]` allocator-frame skipping & calibration-pair prefix extraction
// - 256 KiB per-thread heap-growth sampling gate & 100% byte/call conservation
// - Lock-free HostOwner gauges & Wasm64 `linear_memory.host_owners` diagnostics JSON integration
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "os/host_memory.h"
#include "wasm_boot.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

using namespace playgta6::os;

void test_frame_normalization_and_id_parsing() {
    CHECK(normalize_heap_growth_frame_name("").empty());
    CHECK(normalize_heap_growth_frame_name("   \r\n").empty());
    CHECK(normalize_heap_growth_frame_name("Error").empty());
    CHECK(normalize_heap_growth_frame_name("Error: synthetic trace").empty());

    // Named unstripped C++ and JS frames preserve symbol names.
    CHECK(normalize_heap_growth_frame_name(
              "    at playgta6::gpu::DescriptorHeap::allocate_page (wasm://wasm/00a:wasm-function[501]:0x9100)") ==
          "playgta6::gpu::DescriptorHeap::allocate_page");
    CHECK(normalize_heap_growth_frame_name(
              "    at operator new(unsigned long) (wasm://wasm/00a:wasm-function[89]:0x1200)") ==
          "operator new(unsigned long)");
    CHECK(normalize_heap_growth_frame_name(
              "    at foo(void (*)(int)) (wasm://wasm/00a:wasm-function[777]:0x20)") ==
          "foo(void (*)(int))");
    CHECK(normalize_heap_growth_frame_name("    at operator new(unsigned long)") ==
          "operator new(unsigned long)");
    CHECK(normalize_heap_growth_frame_name(
              "    at _emscripten_get_callstack (http://127.0.0.1:8080/dist/runtime.js:4120:15)") ==
          "_emscripten_get_callstack");

    // Stripped Wasm frames across Chrome/V8, Emscripten EM_LOG_NO_PATHS, and Firefox formats.
    CHECK(normalize_heap_growth_frame_name(
              "    at runtime.wasm.wasm-function[412] (wasm://wasm/00a1b2c3:wasm-function[412]:0x12340)") ==
          "wasm-function[412]");
    CHECK(normalize_heap_growth_frame_name(
              "    at wasm://wasm/00a1b2c3:wasm-function[412]:0x12340") ==
          "wasm-function[412]");
    CHECK(normalize_heap_growth_frame_name(
              "    at http://127.0.0.1:8080/dist/runtime.wasm:wasm-function[412]:0x12340") ==
          "wasm-function[412]");
    CHECK(normalize_heap_growth_frame_name("    at wasm-function[412]:0x12340") ==
          "wasm-function[412]");
    CHECK(normalize_heap_growth_frame_name(
              "    at <anonymous> (wasm://wasm/00a1b2c3:wasm-function[412]:0x12340)") ==
          "wasm-function[412]");
    CHECK(normalize_heap_growth_frame_name("wasm-function[412]@wasm://wasm/00a1b2c3:1:1234") ==
          "wasm-function[412]");

    // ID parser validation.
    uint32_t id = 0;
    CHECK(parse_wasm_function_frame_id("wasm-function[0]", &id) && id == 0);
    CHECK(parse_wasm_function_frame_id("wasm-function[412]", &id) && id == 412);
    CHECK(parse_wasm_function_frame_id("wasm-function[4294967295]", &id) && id == 4294967295u);
    CHECK(!parse_wasm_function_frame_id("wasm-function[]", &id));
    CHECK(!parse_wasm_function_frame_id("wasm-function[4294967296]", &id));
    CHECK(!parse_wasm_function_frame_id("wasm-function[12a]", &id));
    CHECK(!parse_wasm_function_frame_id("foo::bar", &id));
}

void test_stripped_calibration_and_bucket_separation() {
    // Realistic stripped V8 callstacks where:
    //   wasm-function[412] = capture_raw_growth_stack
    //   wasm-function[413] = note_heap_growth
    //   wasm-function[414] = __wrap_sbrk
    //   wasm-function[88]  = dlmalloc
    //   wasm-function[89]  = operator new(size_t)
    //   wasm-function[90]  = calloc
    const std::string cal_malloc_a =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x400\n"
        "    at wasm://wasm/00a:wasm-function[9001]:0x500\n"
        "    at wasm://wasm/00a:wasm-function[9999]:0x600\n";
    const std::string cal_malloc_b =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x448\n"
        "    at wasm://wasm/00a:wasm-function[9002]:0x510\n"
        "    at wasm://wasm/00a:wasm-function[9999]:0x600\n";

    const std::string cal_new_a =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x400\n"
        "    at wasm://wasm/00a:wasm-function[89]:0x490\n"
        "    at wasm://wasm/00a:wasm-function[9003]:0x520\n"
        "    at wasm://wasm/00a:wasm-function[9999]:0x600\n";
    const std::string cal_new_b =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x400\n"
        "    at wasm://wasm/00a:wasm-function[89]:0x498\n"
        "    at wasm://wasm/00a:wasm-function[9004]:0x530\n"
        "    at wasm://wasm/00a:wasm-function[9999]:0x600\n";

    const std::string cal_calloc_a =
        "Error\n"
        "    at runtime.wasm.wasm-function[412] (wasm://wasm/00a:wasm-function[412]:0x100)\n"
        "    at runtime.wasm.wasm-function[413] (wasm://wasm/00a:wasm-function[413]:0x200)\n"
        "    at runtime.wasm.wasm-function[414] (wasm://wasm/00a:wasm-function[414]:0x300)\n"
        "    at runtime.wasm.wasm-function[88] (wasm://wasm/00a:wasm-function[88]:0x400)\n"
        "    at runtime.wasm.wasm-function[90] (wasm://wasm/00a:wasm-function[90]:0x4a0)\n"
        "    at runtime.wasm.wasm-function[9005] (wasm://wasm/00a:wasm-function[9005]:0x540)\n";
    const std::string cal_calloc_b =
        "Error\n"
        "    at runtime.wasm.wasm-function[412] (wasm://wasm/00a:wasm-function[412]:0x100)\n"
        "    at runtime.wasm.wasm-function[413] (wasm://wasm/00a:wasm-function[413]:0x200)\n"
        "    at runtime.wasm.wasm-function[414] (wasm://wasm/00a:wasm-function[414]:0x300)\n"
        "    at runtime.wasm.wasm-function[88] (wasm://wasm/00a:wasm-function[88]:0x400)\n"
        "    at runtime.wasm.wasm-function[90] (wasm://wasm/00a:wasm-function[90]:0x4a0)\n"
        "    at runtime.wasm.wasm-function[9006] (wasm://wasm/00a:wasm-function[9006]:0x550)\n";

    HeapGrowthAllocatorSkipSet skip;
    // Identical non-diverging stacks must not poison the skip set.
    CHECK(record_allocator_skip_ids_from_pair(cal_malloc_a, cal_malloc_a, &skip) == 0);
    CHECK(skip.count == 0);

    CHECK(record_allocator_skip_ids_from_pair(cal_malloc_a, cal_malloc_b, &skip) == 4);
    CHECK(record_allocator_skip_ids_from_pair(cal_new_a, cal_new_b, &skip) == 1);
    CHECK(record_allocator_skip_ids_from_pair(cal_calloc_a, cal_calloc_b, &skip) == 1);
    CHECK(skip.count == 6);
    CHECK(skip.contains(412) && skip.contains(413) && skip.contains(414));
    CHECK(skip.contains(88) && skip.contains(89) && skip.contains(90));
    // Probe anchors and shared calibration caller must NOT be in the skip set.
    CHECK(!skip.contains(9001) && !skip.contains(9002) && !skip.contains(9003));
    CHECK(!skip.contains(9004) && !skip.contains(9005) && !skip.contains(9006));
    CHECK(!skip.contains(9999));

    // Two distinct real callers allocating through operator new -> dlmalloc -> __wrap_sbrk.
    const std::string caller_shader_pack =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x410\n"
        "    at wasm://wasm/00a:wasm-function[89]:0x490\n"
        "    at wasm://wasm/00a:wasm-function[1500]:0x9a100\n"
        "    at wasm://wasm/00a:wasm-function[1501]:0x9b200\n"
        "    at wasm://wasm/00a:wasm-function[1502]:0x9c300\n"
        "    at wasm://wasm/00a:wasm-function[1503]:0x9d400\n";
    const std::string caller_descriptor_heap =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x410\n"
        "    at wasm://wasm/00a:wasm-function[89]:0x490\n"
        "    at wasm://wasm/00a:wasm-function[2100]:0xaa100\n"
        "    at wasm://wasm/00a:wasm-function[2101]:0xab200\n"
        "    at wasm://wasm/00a:wasm-function[2102]:0xac300\n"
        "    at wasm://wasm/00a:wasm-function[2103]:0xad400\n";
    // Same top-3 caller frames as caller_shader_pack, different 4th frame -> MUST share hash.
    const std::string caller_shader_pack_alt_root =
        "Error\n"
        "    at _emscripten_get_callstack (runtime.js:100:10)\n"
        "    at wasm://wasm/00a:wasm-function[412]:0x100\n"
        "    at wasm://wasm/00a:wasm-function[413]:0x200\n"
        "    at wasm://wasm/00a:wasm-function[414]:0x300\n"
        "    at wasm://wasm/00a:wasm-function[88]:0x410\n"
        "    at wasm://wasm/00a:wasm-function[89]:0x490\n"
        "    at wasm://wasm/00a:wasm-function[1500]:0x9a100\n"
        "    at wasm://wasm/00a:wasm-function[1501]:0x9b200\n"
        "    at wasm://wasm/00a:wasm-function[1502]:0x9c300\n"
        "    at wasm://wasm/00a:wasm-function[7777]:0xee400\n";

    // Without skip set: stripped frames collapse into the same allocator bucket.
    char buf_a[480], buf_b[480], buf_c[480];
    const HeapGrowthCallerKey uncal_a = extract_heap_growth_caller_key(caller_shader_pack, nullptr, buf_a, sizeof(buf_a));
    const HeapGrowthCallerKey uncal_b = extract_heap_growth_caller_key(caller_descriptor_heap, nullptr, buf_b, sizeof(buf_b));
    CHECK(uncal_a.hash == uncal_b.hash);
    CHECK(std::string_view(buf_a, uncal_a.key_len) == "wasm-function[412] < wasm-function[413] < wasm-function[414]");

    // With calibrated skip set: allocator frames are skipped and callers separate cleanly.
    const HeapGrowthCallerKey cal_a = extract_heap_growth_caller_key(caller_shader_pack, &skip, buf_a, sizeof(buf_a));
    const HeapGrowthCallerKey cal_b = extract_heap_growth_caller_key(caller_descriptor_heap, &skip, buf_b, sizeof(buf_b));
    const HeapGrowthCallerKey cal_c = extract_heap_growth_caller_key(caller_shader_pack_alt_root, &skip, buf_c, sizeof(buf_c));
    CHECK(cal_a.skipped_frames == 6 && cal_a.kept_frames == 4);
    CHECK(cal_b.skipped_frames == 6 && cal_b.kept_frames == 4);
    CHECK(std::string_view(buf_a, cal_a.frames_len) ==
          "wasm-function[1500] < wasm-function[1501] < wasm-function[1502] < wasm-function[1503]");
    CHECK(std::string_view(buf_a, cal_a.key_len) ==
          "wasm-function[1500] < wasm-function[1501] < wasm-function[1502]");
    CHECK(std::string_view(buf_b, cal_b.key_len) ==
          "wasm-function[2100] < wasm-function[2101] < wasm-function[2102]");
    CHECK(cal_a.hash != cal_b.hash);
    CHECK(cal_a.hash == cal_c.hash);

    // Unstripped named stacks still skip allocator wrappers by symbol name (including Itanium _Znw).
    const std::string named_stack =
        "Error\n"
        "    at jsStackTrace (runtime.js:12:3)\n"
        "    at __wrap_sbrk (wasm://wasm/00a:wasm-function[10]:0x10)\n"
        "    at dlmalloc (wasm://wasm/00a:wasm-function[11]:0x20)\n"
        "    at _Znwm (wasm://wasm/00a:wasm-function[12]:0x30)\n"
        "    at playgta6::gpu::ShaderPackIndex::load (wasm://wasm/00a:wasm-function[500]:0x40)\n"
        "    at playgta6::boot::run_wasm_program_boot (wasm://wasm/00a:wasm-function[501]:0x50)\n";
    const HeapGrowthCallerKey named = extract_heap_growth_caller_key(named_stack, &skip, buf_a, sizeof(buf_a));
    CHECK(named.skipped_frames == 4 && named.kept_frames == 2);
    CHECK(std::string_view(buf_a, named.frames_len) ==
          "playgta6::gpu::ShaderPackIndex::load < playgta6::boot::run_wasm_program_boot");

    // Stack truncated inside allocator produces clean "(allocator)" label, and unsafe JSON chars are sanitized.
    const std::string only_alloc =
        "Error\n"
        "    at __wrap_sbrk\n"
        "    at dlmalloc\n";
    const HeapGrowthCallerKey alloc_only = extract_heap_growth_caller_key(only_alloc, nullptr, buf_a, sizeof(buf_a));
    CHECK(alloc_only.kept_frames == 0 && alloc_only.skipped_frames == 2);
    CHECK(std::string_view(buf_a, alloc_only.frames_len) == "(allocator)");

    const std::string unsafe_chars = "    at bad\"name\\here\x01" "frame\n";
    const HeapGrowthCallerKey sanitized = extract_heap_growth_caller_key(unsafe_chars, nullptr, buf_a, sizeof(buf_a));
    CHECK(std::string_view(buf_a, sanitized.frames_len) == "bad?name?here?frame");
}

void test_256kib_sampling_threshold_accounting() {
    CHECK(kHeapGrowthSampleThresholdBytes == (uint64_t{256} << 10));

    HeapGrowthThreadSampler sampler;
    // Zero increment never triggers.
    const HeapGrowthSampleDecision d0 = sampler.observe(0);
    CHECK(!d0.should_capture && d0.attributed_bytes == 0 && d0.attributed_calls == 0);

    // 4 x 64 KiB = 256 KiB -> captures once on the 4th call with full 256 KiB and 4 calls.
    for (int i = 0; i < 3; ++i) {
        const HeapGrowthSampleDecision d = sampler.observe(64u << 10);
        CHECK(!d.should_capture && d.attributed_bytes == 0 && d.attributed_calls == 0);
    }
    CHECK(sampler.pending_bytes == (192u << 10) && sampler.pending_calls == 3);
    const HeapGrowthSampleDecision d4 = sampler.observe(64u << 10);
    CHECK(d4.should_capture && d4.attributed_bytes == (256u << 10) && d4.attributed_calls == 4);
    CHECK(sampler.pending_bytes == 0 && sampler.pending_calls == 0);

    // Large increment >= 256 KiB captures immediately WITHOUT polluting prior small pending bytes.
    CHECK(!sampler.observe(100u << 10).should_capture);
    const HeapGrowthSampleDecision big = sampler.observe(512u << 10);
    CHECK(big.should_capture && big.attributed_bytes == (512u << 10) && big.attributed_calls == 1);
    CHECK(sampler.pending_bytes == (100u << 10) && sampler.pending_calls == 1);

    // Exact 256 KiB increment captures immediately too.
    const HeapGrowthSampleDecision exact = sampler.observe(256u << 10);
    CHECK(exact.should_capture && exact.attributed_bytes == (256u << 10) && exact.attributed_calls == 1);
    CHECK(sampler.pending_bytes == (100u << 10) && sampler.pending_calls == 1);

    // Next small grow crossing 256 KiB flushes the accumulated small pending bytes cleanly.
    const HeapGrowthSampleDecision flush = sampler.observe(200u << 10);
    CHECK(flush.should_capture && flush.attributed_bytes == (300u << 10) && flush.attributed_calls == 2);
    CHECK(sampler.pending_bytes == 0 && sampler.pending_calls == 0);

    // Simulate boot workload: 12,359 sbrk calls averaging ~44 KiB (~535 MiB) across 65 threads.
    constexpr uint64_t kTotalCalls = 12359;
    constexpr uint64_t kThreads = 65;
    std::vector<HeapGrowthThreadSampler> samplers(kThreads);
    uint64_t total_seen_bytes = 0;
    uint64_t total_sampled_bytes = 0;
    uint64_t total_sampled_calls = 0;
    uint64_t js_captures = 0;
    for (uint64_t i = 0; i < kTotalCalls; ++i) {
        // Mix of 16 KiB, 32 KiB, 64 KiB small grows and occasional 512 KiB large grows.
        const uint64_t inc = (i % 40 == 0) ? (512u << 10)
                           : (i % 3 == 0)  ? (64u << 10)
                           : (i % 3 == 1)  ? (32u << 10)
                                           : (16u << 10);
        total_seen_bytes += inc;
        const HeapGrowthSampleDecision d = samplers[i % kThreads].observe(inc);
        if (d.should_capture) {
            ++js_captures;
            total_sampled_bytes += d.attributed_bytes;
            total_sampled_calls += d.attributed_calls;
        }
    }
    uint64_t residual_pending_bytes = 0;
    uint64_t residual_pending_calls = 0;
    for (const auto& s : samplers) {
        CHECK(s.pending_bytes < kHeapGrowthSampleThresholdBytes);
        residual_pending_bytes += s.pending_bytes;
        residual_pending_calls += s.pending_calls;
    }
    // 100% exact accounting conservation and dramatic capture reduction (~5x-10x fewer JS stack walks).
    CHECK(total_sampled_bytes + residual_pending_bytes == total_seen_bytes);
    CHECK(total_sampled_calls + residual_pending_calls == kTotalCalls);
    CHECK(js_captures < kTotalCalls / 4);
}

void test_host_owner_gauges_and_linear_memory_json() {
    // Pure formatter: all zero -> "{}"
    uint64_t zero[static_cast<size_t>(HostOwner::kCount)] = {};
    CHECK(format_host_memory_nonzero_owners_json(zero) == "{}");

    // Partial non-zero -> compact JSON with only non-zero entries in canonical order.
    uint64_t partial[static_cast<size_t>(HostOwner::kCount)] = {};
    partial[static_cast<size_t>(HostOwner::kShaderWgsl)] = 4096;
    partial[static_cast<size_t>(HostOwner::kCmdEncoders)] = 1048576;
    partial[static_cast<size_t>(HostOwner::kDescriptorMirrors)] = 262144;
    CHECK(format_host_memory_nonzero_owners_json(partial) ==
          "{\"shader_wgsl\":4096,\"cmd_encoders\":1048576,\"descriptor_mirrors\":262144}");

    // Signed underflow value clamps safely to 0 and is omitted.
    uint64_t underflow[static_cast<size_t>(HostOwner::kCount)] = {};
    underflow[static_cast<size_t>(HostOwner::kLiveQueue)] = static_cast<uint64_t>(-64ll);
    underflow[static_cast<size_t>(HostOwner::kCmdEncoders)] = 128;
    CHECK(format_host_memory_nonzero_owners_json(underflow) == "{\"cmd_encoders\":128}");

    // Out-of-range enum is a safe no-op / returns 0.
    host_memory_set_owner_bytes(HostOwner::kCount, 999);
    host_memory_add_owner_bytes(HostOwner::kCount, 999);
    CHECK(host_memory_owner_bytes(HostOwner::kCount) == 0);

    // Concurrent multi-threaded atomic add/sub stress test.
    const uint64_t base_enc = host_memory_owner_bytes(HostOwner::kCmdEncoders);
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([] {
                for (int i = 0; i < 1000; ++i) {
                    host_memory_add_owner_bytes(HostOwner::kCmdEncoders, 1024);
                    host_memory_add_owner_bytes(HostOwner::kCmdEncoders, -512);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    CHECK(host_memory_owner_bytes(HostOwner::kCmdEncoders) == base_enc + 4ull * 1000ull * 512ull);
    host_memory_set_owner_bytes(HostOwner::kCmdEncoders, base_enc);

    // Live integration with playgta6_runtime_diagnostics_json() -> linear_memory.host_owners.
    uint64_t saved[static_cast<size_t>(HostOwner::kCount)] = {};
    host_memory_owner_snapshot(saved);
    for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
        host_memory_set_owner_bytes(static_cast<HostOwner>(i), 0);
    }
    CHECK(host_memory_nonzero_owners_json() == "{}");

    // When all HostOwners are 0, linear_memory omits host_owners for backward compatibility.
    const std::string diag_zero(playgta6_runtime_diagnostics_json());
    const size_t lm_zero_pos = diag_zero.find("\"linear_memory\":");
    CHECK(lm_zero_pos != std::string::npos);
    CHECK(diag_zero.find("\"host_owners\":", lm_zero_pos) == std::string::npos);

    // When gauges are non-zero, linear_memory emits non-zero host_owners alongside existing fields.
    host_memory_set_owner_bytes(HostOwner::kCmdEncoders, 123456);
    host_memory_set_owner_bytes(HostOwner::kDescriptorMirrors, 654321);
    const std::string diag_nonzero(playgta6_runtime_diagnostics_json());
    const size_t lm_pos = diag_nonzero.find("\"linear_memory\":");
    CHECK(lm_pos != std::string::npos);
    CHECK(diag_nonzero.find("\"heap_size\":", lm_pos) != std::string::npos);
    CHECK(diag_nonzero.find("\"runtime\":", lm_pos) != std::string::npos);
    CHECK(diag_nonzero.find("\"pool\":", lm_pos) != std::string::npos);
    CHECK(diag_nonzero.find("\"owners\":", lm_pos) != std::string::npos);
    CHECK(diag_nonzero.find("\"heap_growth\":", lm_pos) != std::string::npos);
    CHECK(diag_nonzero.find("\"host_owners\":{\"cmd_encoders\":123456,\"descriptor_mirrors\":654321}", lm_pos) !=
          std::string::npos);
    // Zero-valued owners must not appear inside host_owners.
    const size_t ho_pos = diag_nonzero.find("\"host_owners\":", lm_pos);
    const size_t ho_end = diag_nonzero.find('}', ho_pos);
    CHECK(ho_pos != std::string::npos && ho_end != std::string::npos);
    const std::string_view ho_slice(diag_nonzero.data() + ho_pos, ho_end - ho_pos + 1);
    CHECK(ho_slice.find("shader_wgsl") == std::string_view::npos);
    CHECK(ho_slice.find("live_queue") == std::string_view::npos);

    // Wasm64-specific HostOwners appear alongside existing gauges in linear_memory.host_owners.
    host_memory_set_owner_bytes(HostOwner::kStageReflection, 9876543);
    host_memory_set_owner_bytes(HostOwner::kShaderPackIndex, 432100);
    host_memory_set_owner_bytes(HostOwner::kHttpfsBlockCache, 33554432);
    host_memory_set_owner_bytes(HostOwner::kVmemMetadata, 2097152);
    host_memory_set_owner_bytes(HostOwner::kXmemMetadata, 1048576);
    const std::string diag_wasm_owners(playgta6_runtime_diagnostics_json());
    const size_t lm_wasm_pos = diag_wasm_owners.find("\"linear_memory\":");
    CHECK(lm_wasm_pos != std::string::npos);
    CHECK(diag_wasm_owners.find(
              "\"host_owners\":{\"cmd_encoders\":123456,\"descriptor_mirrors\":654321,"
              "\"stage_reflection\":9876543,\"shader_pack_index\":432100,"
              "\"httpfs_block_cache\":33554432,\"vmem_metadata\":2097152,\"xmem_metadata\":1048576}",
              lm_wasm_pos) != std::string::npos);

    // Restore original gauges and verify calibrate_heap_growth_profiler() is safe to call on native.
    for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
        host_memory_set_owner_bytes(static_cast<HostOwner>(i), saved[i]);
    }
    calibrate_heap_growth_profiler();
}

}  // namespace

int main() {
    test_frame_normalization_and_id_parsing();
    test_stripped_calibration_and_bucket_separation();
    test_256kib_sampling_threshold_accounting();
    test_host_owner_gauges_and_linear_memory_json();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_heap_growth_profiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_heap_growth_profiler: PASS\n");
    return 0;
}
