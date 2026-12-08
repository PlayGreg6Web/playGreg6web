// Unit tests for Wave 6E-2 (R23 P1-A runtime + P2-B):
//  1. Lossless float32 downmix headroom preservation (no pre-limiter hard-clip) + LFE -6 dB fold.
//  2. Lock-free XApu hot-path decode counting (audio_stream_log capped to first 8 decode events,
//     fast/extra voice slot concurrency, and lock-free queue-limit pre-check).
//  3. AudioPacer bounded catch-up across brief 40-120 ms frame stalls without discarding audio
//     clock time, while still strictly clamping longer stalls (> 120 ms).

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/com_bridge.h"
#include "os/audio_downmix.h"
#include "os/audio_stream_log.h"
#include "os/vmem.h"
#include "os/xbox_scarlett_guest.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_audio_downmix_and_pacing.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace ad = playgta6::os::audio_downmix;
namespace asl = playgta6::os::audio_stream_log;
namespace com = playgta6::guest::com;
namespace ga = playgta6::os::scarlett::guest_api;

bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

// Minimal direct-thunk caller for pg6_gthunk_xapu_* using VirtualMemoryArena + COM bridge memory.
struct XApuThunkHarness {
    playgta6::os::VirtualMemoryArena arena;
    uint64_t stack_top = 0;

    XApuThunkHarness() {
        com::reset_com_bridge();
        com::set_guest_memory(&arena);
        const uint64_t stack_base = com::guest_alloc(4096);
        CHECK(stack_base != 0);
        stack_top = stack_base + 4096 - 64;
    }

    ~XApuThunkHarness() {
        com::reset_com_bridge();
        com::set_guest_memory(nullptr);
    }

    uint64_t call(void (*thunk)(void*), uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0, uint64_t a4 = 0) {
        playgta6::GuestState st{};
        st.mxcsr = playgta6::kGuestMxcsrDefault;
        st.gpr[1] = a1;            // rcx
        st.gpr[2] = a2;            // rdx
        st.gpr[8] = a3;            // r8
        st.gpr[9] = a4;            // r9
        st.gpr[4] = stack_top;     // rsp
        const uint64_t ret_addr = 0x12345678ull;
        CHECK(com::write_guest(st.gpr[4], ret_addr));
        thunk(&st);
        return st.gpr[0];          // rax
    }
};

void test_lossless_headroom_and_lfe_fold() {
    ad::reset();

    // LFE folds symmetrically at -6 dB (0.5f, 0.5f).
    const ad::StereoGain lfe = ad::downmix_gain(ad::kLowFrequency);
    CHECK(lfe.left == 0.5f && lfe.right == 0.5f);

    // Bit-exact within [-1.0, 1.0] and full headroom preserved above 1.0 / below -1.0.
    constexpr uint32_t kFrames = 8;
    const float fl[kFrames] = {0.75f, 1.0f, -1.0f, 0.0f, 0.9f, -0.9f, 0.125f, -0.25f};
    const float lfe_buf[kFrames] = {0.5f, 1.0f, -1.0f, 0.8f, 1.5f, -1.5f, 0.0f, 0.5f};
    const uint32_t types[2] = {ad::kFrontLeft, ad::kLowFrequency};
    const float* bufs[2] = {fl, lfe_buf};
    ad::push_spatial_pass(types, bufs, 2, kFrames);

    // Add stereo render stream on top to create peaks well beyond [-1.0, 1.0] plus NaN/Inf checks.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float render[kFrames * 2] = {
        0.0f, 0.0f,    // frame 0: L = 0.75 + 0.25 = 1.0,  R = 0.25
        0.6f, 0.8f,    // frame 1: L = 1.0 + 0.5 + 0.6 = 2.1, R = 0.5 + 0.8 = 1.3
        -0.6f, -0.8f,  // frame 2: L = -2.1, R = -1.3
        0.0f, 0.0f,    // frame 3: L = 0.4,  R = 0.4 (pure LFE)
        qnan, inf,     // frame 4: non-finite render -> sanitized to 0.0f
        -inf, 0.0f,    // frame 5: L sanitized to 0.0f, R = -0.75
        0.0f, 0.0f,    // frame 6: L = 0.125 exact, R = 0.0 exact
        0.0f, 0.0f,    // frame 7: L = 0.0, R = 0.25
    };
    ad::push_render_stereo(render, kFrames);
    CHECK(ad::flush_period(kFrames) == kFrames);

    float out[kFrames * 2] = {};
    CHECK(ad::ring_pop(ad::runtime_ring(), out, kFrames * 2) == kFrames * 2);

    CHECK(out[0] == 1.0f && out[1] == 0.25f);
    CHECK(near(out[2], 2.1f) && near(out[3], 1.3f));
    CHECK(near(out[4], -2.1f) && near(out[5], -1.3f));
    CHECK(near(out[6], 0.4f) && near(out[7], 0.4f));
    CHECK(out[8] == 0.0f && out[9] == 0.0f);
    CHECK(out[10] == 0.0f && near(out[11], -0.75f));
    CHECK(out[12] == 0.125f && out[13] == 0.0f);
    CHECK(out[14] == 0.0f && out[15] == 0.25f);
    CHECK(ad::stats().non_finite_clamped == 3);

    ad::reset();
}

void test_xapu_lockfree_decode_logging_and_fast_voices() {
    XApuThunkHarness fx;
    asl::log().reset();

    const uint64_t params = com::guest_alloc(0x18);
    const uint64_t shared_out = com::guest_alloc(0x10);
    const uint64_t handle_out = com::guest_alloc(8);
    CHECK(params != 0 && shared_out != 0 && handle_out != 0);

    // Connect with explicit outstanding result limit = 8 * 2 = 16 and no result event.
    const uint32_t connect_words[6] = {1u, 8u, 2u, 0x104000u, 0u, 1u};
    CHECK(com::write_guest(params, connect_words, sizeof(connect_words)));
    CHECK(static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_connect, params, shared_out, handle_out)) == 0);

    uint64_t handle = 0;
    uint64_t shared = 0;
    CHECK(com::read_guest(handle_out, handle) && handle != 0);
    CHECK(com::read_guest(shared_out, shared) && shared != 0);

    const ga::XApuStats before = ga::xapu_stats();
    const uint64_t cmd_va = com::guest_alloc(0x40);
    const uint64_t res_va = com::guest_alloc(0x38);
    CHECK(cmd_va != 0 && res_va != 0);

    auto submit_decode = [&](uint32_t voice) -> int32_t {
        uint8_t cmd[0x40] = {};
        const uint32_t type = 3u;
        const float rate = 48000.0f;
        const uint32_t frames = 960u;
        const uint32_t pkt_bytes = 0u;  // empty packet still exercises the full hot path & queues type-3 result
        const uint64_t input = shared;
        const uint32_t cap = 0xF00u;
        const uint64_t output = shared + 0x14000u;
        std::memcpy(cmd + 0x00, &type, 4);
        std::memcpy(cmd + 0x04, &voice, 4);
        std::memcpy(cmd + 0x1C, &rate, 4);
        std::memcpy(cmd + 0x24, &frames, 4);
        std::memcpy(cmd + 0x28, &pkt_bytes, 4);
        std::memcpy(cmd + 0x2C, &input, 8);
        std::memcpy(cmd + 0x34, &cap, 4);
        std::memcpy(cmd + 0x38, &output, 8);
        CHECK(com::write_guest(cmd_va, cmd, sizeof(cmd)));
        return static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_enqueue_command, handle, cmd_va, 0));
    };

    // Submit 24 decode commands across fast slots (0, 1) and an extra slot (140), draining along the way.
    constexpr uint32_t kTotalPackets = 24;
    for (uint32_t i = 0; i < kTotalPackets; ++i) {
        const uint32_t voice = (i == 23) ? 140u : (i & 1u);
        CHECK(submit_decode(voice) == 0);
        CHECK(static_cast<uint32_t>(fx.call(&pg6_gthunk_xapu_get_result_count, handle, 0)) == 1u);
        CHECK(static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_dequeue_result, handle, res_va)) == 0);
    }

    // Boot diagnostics log records exactly the first 8 decode events (never called per packet after 8).
    CHECK(asl::log().count("xapu_decode") == 8u);

    // Atomic stats still count all 24 type-3 commands and results accurately.
    const ga::XApuStats after = ga::xapu_stats();
    CHECK(after.type3_commands - before.type3_commands == kTotalPackets);
    CHECK(after.type3_results - before.type3_results == kTotalPackets);

    // Verify lock-free queue limit pre-check rejects once outstanding results reach limit (16).
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(submit_decode(0u) == 0);
    }
    CHECK(submit_decode(0u) != 0);  // queue full
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_dequeue_result, handle, res_va)) == 0);
    }
    // After draining, enqueue succeeds again.
    CHECK(submit_decode(0u) == 0);
    CHECK(static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_dequeue_result, handle, res_va)) == 0);

    CHECK(static_cast<int32_t>(fx.call(&pg6_gthunk_xapu_disconnect, handle)) == 0);
    // Disconnected handle fails cleanly on lock-free fast-fail path.
    CHECK(submit_decode(0u) != 0);
}

void test_audio_pacer_brief_stall_bounded_catchup() {
    // 1. 80 ms brief stall (behind_us = 70 ms -> 8 periods due): caught up in two bounded 4-quantum
    //    steps with ZERO audio clock time discarded (stalls_clamped == 0) and exact phase lock.
    {
        ga::AudioPacer pacer{};
        CHECK(pacer.step(0) == 0);
        CHECK(pacer.next_deadline_us == 10000);

        const int64_t t_after_stall = 80000;  // 70 ms behind deadline -> 8 periods due
        CHECK(pacer.step(t_after_stall) == ga::kAudioMaxCatchupPeriods);
        CHECK(pacer.next_deadline_us == 50000);
        CHECK(pacer.stalls_clamped == 0);
        CHECK(pacer.catchup_bursts == 1);

        // Next loop iteration finishes catching up the remaining 4 periods cleanly.
        CHECK(pacer.step(t_after_stall + 500) == ga::kAudioMaxCatchupPeriods);
        CHECK(pacer.next_deadline_us == 90000);
        CHECK(pacer.stalls_clamped == 0);
        CHECK(pacer.periods_emitted == 8);
        CHECK(pacer.step(t_after_stall + 1000) == 0);
    }

    // 2. 120 ms brief stall past deadline (behind_us = 120 ms -> 13 periods due): caught up across
    //    bounded steps (4 + 4 + 4 + 1 = 13) without clamping or losing clock phase.
    {
        ga::AudioPacer pacer{};
        CHECK(pacer.step(0) == 0);
        CHECK(pacer.step(10000) == 1);  // next_deadline_us = 20000

        const int64_t t_120ms_late = pacer.next_deadline_us + 120000;  // 140000 us
        uint32_t caught_up = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const uint32_t due = pacer.step(t_120ms_late);
            CHECK(due <= ga::kAudioMaxCatchupPeriods);
            caught_up += due;
            if (due == 0) {
                break;
            }
        }
        CHECK(caught_up == 13);
        CHECK(pacer.stalls_clamped == 0);
        CHECK(pacer.next_deadline_us == t_120ms_late + ga::kAudioPeriodUs);
    }

    // 3. Long stall (> 120 ms past deadline, e.g. 130 ms and 500 ms): strictly clamped to
    //    kAudioMaxCatchupPeriods (4), increments stalls_clamped, and resets next_deadline_us.
    {
        ga::AudioPacer pacer{};
        CHECK(pacer.step(0) == 0);

        const int64_t t_130ms_late = pacer.next_deadline_us + 130000;
        CHECK(pacer.step(t_130ms_late) == ga::kAudioMaxCatchupPeriods);
        CHECK(pacer.stalls_clamped == 1);
        CHECK(pacer.next_deadline_us == t_130ms_late + ga::kAudioPeriodUs);

        const int64_t t_500ms_late = pacer.next_deadline_us + 500000;
        CHECK(pacer.step(t_500ms_late) == ga::kAudioMaxCatchupPeriods);
        CHECK(pacer.stalls_clamped == 2);
        CHECK(pacer.next_deadline_us == t_500ms_late + ga::kAudioPeriodUs);
    }
}

// #2419: with a live consumer the output position, not wall time, paces the guest audio clock.
void test_output_pacer_follows_consumption() {
    using P = ga::OutputPacer;
    // No consumer ever read the ring (native sink, headless): wall-clock periods pass unchanged.
    {
        P p{};
        CHECK(p.adjust(1, 0, 0, 0) == 1);
        CHECK(p.adjust(2, 0, 100000, 10000) == 2);
        CHECK(p.ticks_withheld == 0 && p.periods_refilled == 0);
    }
    // A consumer reads: an over-full buffer withholds ticks, a low one refills, the band passes.
    {
        P p{};
        CHECK(p.adjust(1, 0, 0, 0) == 1);
        CHECK(p.adjust(1, 960, P::kHighFrames + 1, 10000) == 0);  // output behind: guest waits
        CHECK(p.adjust(1, 1920, P::kLowFrames - 1, 20000) == 2);  // buffer low: one extra period
        CHECK(p.adjust(1, 2880, (P::kLowFrames + P::kHighFrames) / 2, 30000) == 1);
        CHECK(p.adjust(0, 3840, 0, 35000) == 0);  // no tick owed: nothing credited
        CHECK(p.adjust(ga::kAudioMaxCatchupPeriods, 4800, 0, 40000) == ga::kAudioMaxCatchupPeriods);
        CHECK(p.ticks_withheld == 1 && p.periods_refilled == 1);
    }
    // The consumer stops (tab suspended, worker gone): back to wall time after kConsumerIdleUs.
    {
        P p{};
        CHECK(p.adjust(1, 0, 0, 0) == 1);
        CHECK(p.adjust(1, 960, P::kHighFrames + 1, 10000) == 0);
        CHECK(p.adjust(1, 960, P::kHighFrames + 1, 10000 + P::kConsumerIdleUs + 1) == 1);
    }
}


// Synthetic timeline at 1 ms resolution: the output consumes 48 frames/ms, the producer runs every
// 10 ms except inside the stalls. Returns the underrun episodes after `after_ms`.
struct Stall {
    int start_ms;
    int length_ms;
};
int simulate_output(ga::OutputPacer& p, const std::vector<Stall>& stalls, int end_ms, int after_ms,
                    bool fixed_target, std::vector<size_t>* targets = nullptr) {
    size_t buffered = ga::OutputPacer::kLowFrames;
    uint32_t read_index = 0;
    bool in_underrun = false;
    int episodes = 0;
    for (int t = 0; t < end_ms; ++t) {
        if (buffered >= 48) {
            buffered -= 48;
            read_index += 96;
            in_underrun = false;
        } else if (!in_underrun) {
            in_underrun = true;
            episodes += t >= after_ms ? 1 : 0;
        }
        bool stalled = false;
        for (const Stall& s : stalls) {
            stalled = stalled || (t >= s.start_ms && t < s.start_ms + s.length_ms);
        }
        if (t % 10 != 0 || stalled) {
            continue;
        }
        if (fixed_target) {
            p.target_frames = ga::OutputPacer::kLowFrames;  // the #3266 fixed 30-60 ms band
        }
        buffered += static_cast<size_t>(p.adjust(1, read_index, buffered, int64_t{t} * 1000)) * 480;
        if (targets != nullptr) {
            targets->push_back(p.target_frames);
        }
    }
    return episodes;
}

// #2419: a stall raises the target, so the shorter stalls after it no longer underrun; it decays
// back after a calm period and never exceeds the cap (which the ring holds).
void test_output_pacer_adaptive_target() {
    using P = ga::OutputPacer;
    static_assert(P::kMaxTargetFrames + P::kBandFrames <= ad::kRingSamples / ad::kChannels / 2);
    const std::vector<Stall> stalls = {{1000, 500}, {2500, 100}, {3500, 100}, {4500, 100}, {5500, 100}};
    {
        P fixed{};
        P adaptive{};
        const int fixed_after = simulate_output(fixed, stalls, 7000, 2000, true);
        const int adaptive_after = simulate_output(adaptive, stalls, 7000, 2000, false);
        CHECK(fixed_after == 4);     // every 100 ms stall drains a 30-60 ms buffer
        CHECK(adaptive_after == 0);  // the raised target covers them
        CHECK(adaptive.underruns >= 1 && adaptive.target_frames >= P::kStallTargetFrames);
        CHECK(adaptive.target_frames <= P::kMaxTargetFrames);
    }
    // Decay: held for kCalmUs after the stall, then down by kDecayFrames per second to kLowFrames.
    {
        P p{};
        std::vector<size_t> targets;
        simulate_output(p, {{1000, 500}}, 40000, 0, false, &targets);
        const size_t raised = targets[110];  // calls run every 10 ms except in the stall: t = 1600 ms
        CHECK(raised >= P::kStallTargetFrames);
        CHECK(targets[1050] == raised);  // t = 11 s, inside the calm period
        CHECK(targets[1250] < raised);   // t = 13 s, decaying
        CHECK(p.target_frames == P::kLowFrames);
        for (size_t i = 111; i < targets.size(); ++i) {
            CHECK(targets[i] <= targets[i - 1]);
        }
    }
    // Cap: repeated underruns step the target up to kMaxTargetFrames and no further.
    {
        P p{};
        CHECK(p.adjust(1, 0, P::kLowFrames, 0) == 1);
        for (int i = 1; i <= 10; ++i) {
            p.adjust(1, static_cast<uint32_t>(i) * 96, 0, int64_t{i} * 600000);  // 600 ms gaps, empty buffer
        }
        CHECK(p.underruns == 10);
        CHECK(p.target_frames == P::kMaxTargetFrames);
        // Above the old 60 ms ceiling the guest still runs ahead until target + band.
        CHECK(p.adjust(1, 2000, P::kHighFrames + 1, 6000000 + 5000) > 1);
        CHECK(p.adjust(1, 2100, P::kMaxTargetFrames + P::kBandFrames + 1, 6000000 + 10000) == 0);
    }
    // Window line every kWindowUs.
    {
        P p{};
        char line[192];
        p.adjust(1, 96, P::kLowFrames, 0);
        CHECK(!p.take_window_line(P::kWindowUs - 1, line, sizeof(line)));
        CHECK(p.take_window_line(P::kWindowUs, line, sizeof(line)));
        CHECK(std::strstr(line, "[audio] window") != nullptr && std::strstr(line, "target_ms=30") != nullptr);
    }
}

// The underrun counter counts real dropouts only: not the late wake of a 10 ms tick, not an idle title.
void test_output_pacer_underruns_only_real_dropouts() {
    using P = ga::OutputPacer;
    // 10.05 ms wakes with a near-empty buffer (every tick "late" by the gap > 10 ms test used to count).
    {
        P p{};
        int64_t t = 0;
        uint32_t read_index = 96;
        p.adjust(1, read_index, 480, t);
        for (int i = 0; i < 1000; ++i) {
            t += 10050;
            read_index += 96;
            p.adjust(1, read_index, 100, t);
        }
        CHECK(p.underruns == 0 && p.window_underruns == 0);
        CHECK(p.target_frames == P::kLowFrames);
    }
    // No started stream: an empty buffer and a long producer gap are not an underrun.
    {
        P p{};
        p.adjust(1, 96, 480, 0, false);
        CHECK(p.adjust(1, 192, 0, 600000, false) >= 1);
        CHECK(p.adjust(1, 288, 0, 1200000, false) >= 1);
        CHECK(p.underruns == 0 && p.target_frames == P::kLowFrames);
    }
    // A started stream whose producer was away for 30 ms beyond what the buffer covered still counts once.
    {
        P p{};
        p.adjust(1, 96, 480, 0);
        p.adjust(1, 192, 480, 10000);
        p.adjust(1, 288, 480, 40000);
        CHECK(p.underruns == 1 && p.window_underruns == 1);
        CHECK(p.target_frames >= P::kStallTargetFrames);
    }
}

}  // namespace

int main() {
    test_lossless_headroom_and_lfe_fold();
    test_xapu_lockfree_decode_logging_and_fast_voices();
    test_audio_pacer_brief_stall_bounded_catchup();
    test_output_pacer_follows_consumption();
    test_output_pacer_adaptive_target();
    test_output_pacer_underruns_only_real_dropouts();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_audio_downmix_and_pacing failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_audio_downmix_and_pacing: all checks passed\n");
    return 0;
}
