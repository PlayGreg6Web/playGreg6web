// --audio-out: resampler, jitter buffer and underrun accounting (no device needed).

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "os/audio_out.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_audio_out.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
}  // namespace

int main() {
    namespace ao = playgta6::os::audio_out;

    {  // classifier with synthetic timelines (48 kHz, 1 frame = ~20.8 us)
        using C = ao::UnderrunCause;
        const uint64_t U = UINT64_MAX;
        CHECK(ao::classify_underrun(U, 0, U) == C::GuestStalled);                 // never pushed
        CHECK(ao::classify_underrun(5000, 20000, U) == C::HostStarved);           // pushing, ring still had time
        CHECK(ao::classify_underrun(20000, 20000, U) == C::GuestStalled);         // ring drained by itself
        CHECK(ao::classify_underrun(60000, 500000, U) == C::GuestStalled);        // long push gap
        CHECK(ao::classify_underrun(5000, 20000, 150000) == C::GuestStalled);     // frame hitch overlaps
        CHECK(ao::classify_underrun(5000, 20000, 16000) == C::HostStarved);       // frames fine
    }

    {  // jitter buffer: events, host starved (render thread missed), then guest stalled (guest stopped)
        ao::JitterBuffer jb;
        jb.configure(48000, 100, 48000);  // 100 frames = 2083 us
        std::vector<float> in(2 * 4800, 0.1f), out(2 * 4800);
        jb.note_present(7, 1000000);
        jb.push(in.data(), 4800, 1000000);  // 100 ms of audio buffered
        CHECK(jb.pop(out.data(), 2400, 1010000) == 2400);
        CHECK(jb.pop(out.data(), 3000, 1020000) == 2400);  // render thread asked for too much: 600 missing
        CHECK(jb.stats().underruns == 1 && jb.stats().underruns_host_starved == 1);  // 20 ms gap < 100 ms fill
        const auto& e0 = jb.stats().events;
        CHECK(e0.size() == 1 && e0[0].frames_missing == 600 && e0[0].fill_frames == 2400 && e0[0].present_index == 7);
        CHECK(e0[0].cause == ao::UnderrunCause::HostStarved && e0[0].gap_us == 20000);
        jb.push(in.data(), 4800, 2000000);
        jb.note_present(8, 2000000);
        CHECK(jb.pop(out.data(), 4800, 2010000) == 4800);
        CHECK(jb.pop(out.data(), 100, 2400000) == 0);  // guest stopped pushing 400 ms ago (hitch)
        CHECK(jb.stats().underruns == 2 && jb.stats().underruns_guest_stalled == 1);
        const auto& e1 = jb.stats().events;
        CHECK(e1.size() == 2 && e1[1].cause == ao::UnderrunCause::GuestStalled && e1[1].present_index == 8 &&
              e1[1].gap_us == 400000);
        const std::string j2 = ao::report_json(true, 48000, jb.stats(), "", 0, 0, 1000000);
        CHECK(j2.find("\"underruns_host_starved\": 1") != std::string::npos);
        CHECK(j2.find("\"underruns_guest_stalled\": 1") != std::string::npos);
        CHECK(j2.find("\"cause\": \"guest_stalled\"") != std::string::npos);
        CHECK(j2.find("\"at_ms\": 1400.0") != std::string::npos);
        CHECK(j2.find("\"ms_since_push\": 400.0") != std::string::npos);
        CHECK(j2.find("\"present_index\": 8") != std::string::npos);
    }

    {  // event list is bounded
        ao::JitterBuffer jb;
        jb.configure(1000, 10, 48000);
        std::vector<float> in(2 * 10, 0.1f), out(2 * 10);
        uint64_t t = 1000000;
        for (int i = 0; i < 40; ++i) {
            jb.push(in.data(), 10, t);
            jb.pop(out.data(), 10, t + 100);
            jb.pop(out.data(), 10, t + 200);
            t += 1000000;
        }
        CHECK(jb.stats().underruns == 40);
        CHECK(jb.stats().events.size() == ao::kMaxUnderrunEvents);
        CHECK(jb.stats().events_dropped == 40 - ao::kMaxUnderrunEvents);
    }

    {  // passthrough keeps samples
        ao::Resampler r;
        r.configure(48000, 48000);
        std::vector<float> in = {1, 2, 3, 4}, out;
        r.process(in.data(), 2, out);
        CHECK(out == in);
    }
    {  // 48k -> 44.1k yields ~ratio frames across chunked input, and a constant stays constant
        ao::Resampler r;
        r.configure(48000, 44100);
        std::vector<float> in(2 * 480, 0.5f), out;
        for (int i = 0; i < 100; ++i) r.process(in.data(), 480, out);
        const double frames = static_cast<double>(out.size() / 2);
        CHECK(std::fabs(frames - 48000.0 * 44100.0 / 48000.0) < 4.0);
        bool flat = true;
        for (size_t i = 2; i < out.size(); ++i) flat = flat && std::fabs(out[i] - 0.5f) < 1e-5f;
        CHECK(flat);
    }
    {  // 48k -> 96k doubles
        ao::Resampler r;
        r.configure(48000, 96000);
        std::vector<float> in(2 * 100, 0.25f), out;
        r.process(in.data(), 100, out);
        CHECK(out.size() / 2 == 200);
    }
    {  // jitter buffer: no output before prebuffer, no underrun counted while priming
        ao::JitterBuffer jb;
        jb.configure(100, 20);
        std::vector<float> a(2 * 10, 1.0f), o(2 * 10, 9.0f);
        jb.push(a.data(), 10);
        CHECK(jb.pop(o.data(), 10) == 0);
        CHECK(o[0] == 0.0f);
        CHECK(jb.stats().underruns == 0);
        jb.push(a.data(), 10);  // now primed (20 frames)
        CHECK(jb.pop(o.data(), 10) == 10);
        CHECK(o[0] == 1.0f && o[19] == 1.0f);
        CHECK(jb.pop(o.data(), 10) == 10);
        // drained: next pop underruns, silence inserted and counted once
        CHECK(jb.pop(o.data(), 10) == 0);
        CHECK(o[0] == 0.0f);
        CHECK(jb.stats().underruns == 1);
        CHECK(jb.stats().underrun_frames == 10);
        // re-priming: a small push is not enough, still silence but not a new underrun event
        jb.push(a.data(), 10);
        CHECK(jb.pop(o.data(), 10) == 0);
        CHECK(jb.stats().underruns == 1);
        CHECK(jb.stats().underrun_frames == 20);
    }
    {  // partial underrun: real frames then silence
        ao::JitterBuffer jb;
        jb.configure(100, 5);
        std::vector<float> a(2 * 5, 1.0f), o(2 * 8, 9.0f);
        jb.push(a.data(), 5);
        CHECK(jb.pop(o.data(), 8) == 5);
        CHECK(o[9] == 1.0f && o[10] == 0.0f && o[15] == 0.0f);
        CHECK(jb.stats().underruns == 1 && jb.stats().underrun_frames == 3);
    }
    {  // overrun drops, wrap-around keeps order
        ao::JitterBuffer jb;
        jb.configure(8, 1);
        std::vector<float> a(2 * 12);
        for (size_t i = 0; i < 12; ++i) a[2 * i] = a[2 * i + 1] = static_cast<float>(i);
        jb.push(a.data(), 12);
        CHECK(jb.stats().overrun_frames == 4 && jb.buffered() == 8);
        std::vector<float> o(2 * 5);
        CHECK(jb.pop(o.data(), 5) == 5);
        jb.push(a.data() + 2 * 8, 4);
        std::vector<float> o2(2 * 7);
        CHECK(jb.pop(o2.data(), 7) == 7);
        CHECK(o[8] == 4.0f && o2[0] == 5.0f && o2[4] == 7.0f && o2[6] == 8.0f && o2[12] == 11.0f);
    }
    {  // feed: wrong rate ignored, right rate lands in the buffer
        ao::Feed f;
        f.configure(44100, 200, 10);
        std::vector<float> a(2 * 480, 0.1f);
        f.push(a.data(), 480, 44100);
        CHECK(f.buffer().stats().frames_in == 0);
        f.push(a.data(), 480, 48000);
        CHECK(f.buffer().stats().frames_in > 400);
    }
    {
        const std::string j = ao::report_json(false, 0, ao::Stats{}, "no \"device\"");
        CHECK(j.find("\"underruns\": 0") != std::string::npos);
        CHECK(j.find("\"device_open\": false") != std::string::npos);
        CHECK(j.find("\"render_channels\": 2") != std::string::npos);
        const std::string k = ao::report_json(true, 48000, ao::Stats{}, "", 6, 0x3F);
        CHECK(k.find("\"device_channels\": 6") != std::string::npos);
        CHECK(k.find("\"device_channel_mask\": 63") != std::string::npos);
    }

    {
        ao::MmcssMode m = ao::MmcssMode::Off;
        CHECK(ao::parse_mmcss_mode("pro-audio", &m) && m == ao::MmcssMode::ProAudio);
        CHECK(ao::parse_mmcss_mode("Audio", &m) && m == ao::MmcssMode::Audio);
        CHECK(ao::parse_mmcss_mode("OFF", &m) && m == ao::MmcssMode::Off);
        m = ao::MmcssMode::Audio;
        CHECK(!ao::parse_mmcss_mode("loud", &m) && m == ao::MmcssMode::Audio);
        CHECK(!ao::parse_mmcss_mode("", &m));
        const std::string d = ao::report_json(true, 48000, ao::Stats{}, "");
        CHECK(d.find("\"mmcss_mode\": \"pro-audio\"") != std::string::npos);
        CHECK(d.find("\"mmcss_registered\": false") != std::string::npos);
        const std::string r = ao::report_json(true, 48000, ao::Stats{}, "", 2, 3, 0, ao::MmcssMode::Off, true);
        CHECK(r.find("\"mmcss_mode\": \"off\"") != std::string::npos);
        CHECK(r.find("\"mmcss_registered\": true") != std::string::npos);
    }

    {  // 48 kHz passthrough Feed::push + contiguous memcpy JitterBuffer wrap-around byte parity
        ao::Feed f;
        f.configure(48000, 30, 10);  // 1440-frame ring, 480-frame prebuffer
        static std::atomic<uint64_t> present_counter{10};
        f.set_present_source([]() -> uint64_t { return present_counter.load(std::memory_order_relaxed); });

        // Prime with 2 periods (960 frames), then push/pop 400 periods of varying sizes so
        // both push and pop wrap around the 1440-frame ring dozens of times.
        std::vector<float> expected;
        std::vector<float> actual;
        uint32_t seq = 0;
        auto push_block = [&](uint32_t frames) {
            std::vector<float> block(static_cast<size_t>(frames) * 2);
            for (uint32_t i = 0; i < frames; ++i) {
                const float l = static_cast<float>(seq) * 0.0001f;
                const float r = -static_cast<float>(seq) * 0.0002f;
                block[2 * i] = l;
                block[2 * i + 1] = r;
                expected.push_back(l);
                expected.push_back(r);
                ++seq;
            }
            present_counter.fetch_add(1, std::memory_order_relaxed);
            f.push(block.data(), frames, 48000);
        };
        push_block(480);
        push_block(480);
        std::vector<float> out(480 * 2);
        for (uint32_t iter = 0; iter < 400; ++iter) {
            const uint32_t n = 113 + (iter * 37) % 367;  // odd non-divisor sizes to hit every wrap offset
            const uint32_t got = f.buffer().pop(out.data(), n);
            CHECK(got == n);
            actual.insert(actual.end(), out.begin(), out.begin() + static_cast<ptrdiff_t>(got * 2));
            push_block(n);
        }
        // Drain remaining 960 frames.
        const uint32_t rem = f.buffer().buffered();
        CHECK(rem == 960);
        out.resize(static_cast<size_t>(rem) * 2);
        CHECK(f.buffer().pop(out.data(), rem) == rem);
        actual.insert(actual.end(), out.begin(), out.end());
        CHECK(actual.size() == expected.size());
        bool exact = (actual.size() == expected.size());
        for (size_t i = 0; exact && i < actual.size(); ++i) {
            if (actual[i] != expected[i]) exact = false;
        }
        CHECK(exact);
        CHECK(f.buffer().stats().underruns == 0);
        CHECK(f.buffer().stats().overrun_frames == 0);
    }

    {  // concurrent producer (Feed::push) + consumer (JitterBuffer::pop) stress & clean teardown
        ao::Feed f;
        f.configure(48000, 100, 10);
        std::atomic<bool> done{false};
        constexpr uint32_t kPeriods = 300;
        std::thread producer([&] {
            std::vector<float> period(480 * 2, 0.25f);
            for (uint32_t i = 0; i < kPeriods; ++i) {
                f.push(period.data(), 480, 48000);
                if ((i & 7u) == 0u) {
                    std::this_thread::yield();
                }
            }
            done.store(true, std::memory_order_release);
        });
        uint64_t total_popped = 0;
        std::vector<float> out(256 * 2);
        while (!done.load(std::memory_order_acquire) || f.buffer().buffered() > 0) {
            const uint32_t got = f.buffer().pop(out.data(), 256);
            total_popped += got;
            if (got == 0) {
                std::this_thread::yield();
            }
        }
        producer.join();
        const ao::Stats st = f.buffer().stats();
        CHECK(st.frames_in + st.overrun_frames == uint64_t{kPeriods} * 480u);
        CHECK(st.frames_played == total_popped);
        CHECK(st.frames_played + f.buffer().buffered() == st.frames_in);
    }

    if (g_failures == 0) std::printf("test_audio_out: all passed\n");
    return g_failures == 0 ? 0 : 1;
}
