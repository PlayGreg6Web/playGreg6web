// WebGPU device generation (runtime/gpu/device_generation.h): monotonic reads, listeners told once per bump,
// and eager_pso's undrawn pipelines marked for a re-request at their first draw after a bump.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "gpu/device_generation.h"
#include "gpu/eager_pso.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_device_generation.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace gen = playgta6::gpu::device_generation;
namespace eager = playgta6::gpu::eager_pso;

std::vector<uint32_t> g_a;
std::vector<uint32_t> g_b;
void listener_a(uint32_t g) { g_a.push_back(g); }
void listener_b(uint32_t g) { g_b.push_back(g); }

// A lower or equal read is not a bump (a thread whose host env has no ring reads 0).
void test_monotonic() {
    gen::reset_for_tests();
    CHECK(gen::current() == 0);
    CHECK(!gen::note(0));
    CHECK(gen::note(2));
    CHECK(gen::current() == 2);
    CHECK(!gen::note(1));
    CHECK(!gen::note(0));
    CHECK(!gen::note(2));
    CHECK(gen::current() == 2);
    CHECK(gen::note(3));
    CHECK(gen::current() == 3);
    CHECK(!gen::poll());  // native: os::wgpu_device_generation() is 0
}

// Each listener runs once per bump with the new generation; adding one twice does not double it.
void test_listeners_once_per_bump() {
    gen::reset_for_tests();
    g_a.clear();
    g_b.clear();
    gen::add_listener(listener_a);
    gen::add_listener(listener_a);
    gen::add_listener(listener_b);
    gen::add_listener(nullptr);
    gen::note(1);
    gen::note(1);
    gen::note(0);
    gen::note(4);
    gen::note(3);
    CHECK((g_a == std::vector<uint32_t>{1, 4}));
    CHECK((g_b == std::vector<uint32_t>{1, 4}));
}

// eager_pso::configure registers its listener: a bump starts a new recovery generation, so a PSO sent
// before it and not yet drawn claims one re-request at its next use; one sent after does not.
void test_eager_rerequest_marking() {
    gen::reset_for_tests();
    eager::reset_stats();
    eager::configure({true, nullptr});
    const uint32_t before = eager::recovery_generation();
    eager::Mark old_mark;
    CHECK(eager::try_reserve());
    old_mark.set(7, nullptr, true);
    gen::note(1);
    CHECK(eager::recovery_generation() == before + 1);
    gen::note(1);  // same generation: no second recovery
    CHECK(eager::recovery_generation() == before + 1);
    eager::Mark new_mark;
    CHECK(eager::try_reserve());
    new_mark.set(8, nullptr, true);
    CHECK(old_mark.claim_rerequest(7));
    CHECK(!old_mark.claim_rerequest(7));  // once per recovery
    CHECK(!new_mark.claim_rerequest(8));
    CHECK(eager::stats().recoveries == 1);
    eager::configure({false, nullptr});
}

}  // namespace

int main() {
    test_monotonic();
    test_listeners_once_per_bump();
    test_eager_rerequest_marking();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_device_generation: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_device_generation: all passed\n");
    return 0;
}
