// Synthetic tests for the GPU address watch (gpu/gpu_va_watch.h, harness --watch-gpu-va).
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "gpu/gpu_va_watch.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_gpu_va_watch.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace w = playgta6::gpu::va_watch;

void test_spec() {
    std::string error;
    w::reset();
    CHECK(!w::active());
    CHECK(w::configure("", &error) && !w::active());
    CHECK(w::configure("0x1000-0x2000,0x8000+0x100,textures:3840x2160/1920x1080", &error) && w::active());
    CHECK(!w::configure("0x2000-0x1000", &error) && error.find("bad range") != std::string::npos);
    CHECK(!w::configure("0x1000", &error));
    CHECK(!w::configure("textures:12", &error) && error.find("bad texture size") != std::string::npos);
    CHECK(!w::configure("0xZZ+4", &error));
    w::reset();
}

void test_ranges() {
    std::string error;
    w::reset();
    CHECK(w::configure("0x1000-0x2000,0x8000+256", &error));
    w::set_frame(7);
    w::touch("root SRV (graphics)", 0x1800, 16, "root parameter 2");
    w::touch("root SRV (graphics)", 0x1800, 16, "root parameter 2");  // counted, logged once
    w::touch("root CBV (graphics)", 0x0fff, 2, "overlaps the start");
    w::touch("table slot (image)", 0x2000, 1, "just past the end");  // not watched
    w::touch("upload", 0x8080, 0, "size 0 counts as one byte");
    w::touch("upload", 0, 4096, "address 0 is never watched");
    const auto ev = w::events();
    CHECK(ev.size() == 3);
    if (ev.size() == 3) {
        CHECK(ev[0].kind == "root SRV (graphics)" && ev[0].count == 2 && ev[0].first_frame == 7 &&
              ev[0].range == "0x1000-0x2000");
        CHECK(ev[1].kind == "root CBV (graphics)" && ev[1].va == 0x0fff);
        CHECK(ev[2].kind == "upload" && ev[2].range == "0x8000+256");
    }
    const std::string s = w::summary();
    CHECK(s.find("3 distinct reference(s)") != std::string::npos && s.find("2x, first frame 7") != std::string::npos);
    w::reset();
    CHECK(w::summary().find("nothing referenced") != std::string::npos);
}

void test_texture_selector() {
    std::string error;
    w::reset();
    CHECK(w::configure("textures:64x32", &error));
    w::touch("upload", 0x40000, 16, "before any texture: nothing watched");
    w::note_texture(0x40000, 8192, 64, 32, 61, 12);  // watched from now on
    w::note_texture(0x90000, 8192, 32, 32, 61, 13);  // other size: not watched
    w::touch("descriptor SRV", 0x40000, 8192, "CreateShaderResourceView");
    w::touch("descriptor SRV", 0x90000, 8192, "CreateShaderResourceView");
    const auto ev = w::events();
    CHECK(ev.size() == 2);
    if (ev.size() == 2) {
        CHECK(ev[0].kind == "texture" && ev[0].range == "texture 64x32 id 12" &&
              ev[0].detail.find("DXGI format 61") != std::string::npos);
        CHECK(ev[1].kind == "descriptor SRV" && ev[1].va == 0x40000);
    }
    // A texture created over an explicitly watched range is reported too.
    w::reset();
    CHECK(w::configure("0x50000+0x1000", &error));
    w::note_texture(0x50000, 0x1000, 16, 16, 28, 5);
    CHECK(w::events().size() == 1 && w::events()[0].detail.find("created over the range") != std::string::npos);
    w::reset();
}

void test_descriptor_copies() {
    std::string error;
    w::reset();
    CHECK(w::configure("0x10000+0x1000", &error));
    w::watch_handle(0xA000, 0x10000);
    w::descriptor_copied(0xB000, 0xC000);  // unwatched source: nothing
    w::descriptor_copied(0xA000, 0xD000);
    w::descriptor_copied(0xD000, 0xE000);  // the copy is watched too
    w::descriptor_copied(0xB000, 0xD000);  // overwritten: no longer watched
    w::descriptor_copied(0xD000, 0xF000);
    const auto ev = w::events();
    CHECK(ev.size() == 2 && ev[0].kind == "descriptor copy" && ev[0].detail == "handle 0xa000 -> 0xd000" &&
          ev[1].detail == "handle 0xd000 -> 0xe000" && ev[1].range == "0x10000+0x1000");
    w::reset();
}

void test_scoped_work() {
    std::string error;
    w::reset();
    CHECK(w::configure("0x10000+0x1000", &error));
    {
        const w::ScopedWork work("Dispatch", 0xabc);
        w::touch("table slot (buffer)", 0x10000, 16, "UAV slot at 0x1");
        {
            const w::ScopedWork inner("ExecuteIndirect", 0xdef);
            w::touch("table slot (buffer)", 0x10000, 16, "UAV slot at 0x1");
        }
        w::touch("table slot (buffer)", 0x10000, 16, "UAV slot at 0x1");  // same event again
    }
    w::touch("table slot (buffer)", 0x10000, 16, "UAV slot at 0x1");
    const auto ev = w::events();
    CHECK(ev.size() == 3 && ev[0].detail == "UAV slot at 0x1, Dispatch pipeline 0xabc" && ev[0].count == 2 &&
          ev[1].detail == "UAV slot at 0x1, ExecuteIndirect pipeline 0xdef" && ev[2].detail == "UAV slot at 0x1");
    w::reset();
}

void test_fast_paths_bounds_and_concurrency() {
    std::string error;
    w::reset();

    // Null error pointer on malformed specs must not crash.
    CHECK(!w::configure("0x2000-0x1000", nullptr));
    CHECK(!w::configure("textures:bad", nullptr));
    CHECK(!w::active());

    // Bounding-box fast-reject misses (below min, above max, in gap, saturating end near UINT64_MAX).
    CHECK(w::configure("0x10000-0x20000,0x80000-0x90000", &error));
    CHECK(!w::touch("upload", 0x1000, 0x100, "below min"));
    CHECK(!w::touch("upload", 0x30000, 0x100, "in gap"));
    CHECK(!w::touch("upload", 0x90000, 0x100, "at/above max"));
    CHECK(!w::touch("upload", UINT64_MAX - 16, 0x1000, "saturating overflow miss"));
    CHECK(w::events().empty());

    // Long (>512 byte) detail + ScopedWork heap-fallback formatting + transparent zero-alloc dedup.
    const std::string long_detail(600, 'd');
    {
        const w::ScopedWork work("DrawIndexedInstanced", 0x123456789abcdef0ull);
        CHECK(w::touch("root SRV", 0x10000, 64, long_detail));
        CHECK(w::touch("root SRV", 0x10000, 64, long_detail));
    }
    {
        const auto ev = w::events();
        CHECK(ev.size() == 1 && ev[0].count == 2 &&
              ev[0].detail == long_detail + ", DrawIndexedInstanced pipeline 0x123456789abcdef0");
    }

    // Handle table empty fast-reject -> watch -> overwrite -> empty fast-reject again.
    w::descriptor_copied(0x100, 0x200);  // no handles watched yet
    w::watch_handle(0x100, 0x10000);
    w::descriptor_copied(0x100, 0x200);
    w::descriptor_copied(0x999, 0x100);  // clear 0x100
    w::descriptor_copied(0x999, 0x200);  // clear 0x200 -> handles table empty again
    w::descriptor_copied(0x200, 0x300);  // must NOT trigger copy event
    CHECK(w::events().size() == 2);

    // Concurrent touches + misses + descriptor copies across 4 threads.
    w::reset();
    CHECK(w::configure("0x40000+0x2000,textures:128x64", &error));
    w::set_frame(42);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([t]() {
            const w::ScopedWork work("Dispatch", 0x1000u + static_cast<uint64_t>(t));
            for (int i = 0; i < 200; ++i) {
                w::touch("miss", 0x1000, 64, "out of range");
                w::touch("hit", 0x40000, 16, "same slot");
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    const auto ev = w::events();
    CHECK(ev.size() == 4);
    uint64_t total_hits = 0;
    for (const auto& e : ev) {
        total_hits += e.count;
        CHECK(e.first_frame == 42);
    }
    CHECK(total_hits == 800);
    w::reset();
}

}  // namespace

int main() {
    test_spec();
    test_ranges();
    test_texture_selector();
    test_descriptor_copies();
    test_scoped_work();
    test_fast_paths_bounds_and_concurrency();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_gpu_va_watch: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_gpu_va_watch: all checks passed\n");
    return 0;
}
