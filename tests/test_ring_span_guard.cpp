// Root-constant ring reuse inside one executor span (#2419, gpu/ring_span_guard.h): a model of the
// web executor (every ring write of a span lands before the span's passes) reproduces the overwrite
// and shows that splitting where RingSpanGuard says gives every pass its own values.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "gpu/ring_span_guard.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using playgta6::gpu::RingLapRange;
using playgta6::gpu::RingSpanGuard;

// StateBridgeDevice::allocate_root_constants with one-slot allocations.
struct Ring {
    uint32_t slots;
    uint32_t cursor = 0;
    uint64_t lap = 0;
    uint32_t allocate(uint64_t* out_lap) {
        if (cursor + 1 > slots) {
            cursor = 0;
            ++lap;
        }
        *out_lap = lap;
        return cursor++;
    }
};

// A recorded command list: per draw, the ring write and the pass that reads it.
struct Draw {
    uint32_t slot;
    uint32_t value;
};
struct List {
    std::vector<Draw> draws;
    RingLapRange laps;
};

List record(Ring& ring, uint32_t draws, uint32_t* next_value) {
    List l;
    for (uint32_t i = 0; i < draws; ++i) {
        uint64_t lap = 0;
        const uint32_t slot = ring.allocate(&lap);
        l.draws.push_back({slot, (*next_value)++});
        l.laps.add(lap);
    }
    return l;
}

// The web executor: writes apply as their packets arrive, passes run at the span's submit.
struct Executor {
    std::vector<uint32_t> ring;
    std::vector<Draw> queued;
    uint32_t wrong_reads = 0;
    uint32_t submits = 0;
    explicit Executor(uint32_t slots) : ring(slots, 0) {}
    void run(const List& l) {
        for (const Draw& d : l.draws) {
            ring[d.slot] = d.value;
            queued.push_back(d);
        }
    }
    void submit() {
        for (const Draw& d : queued) {
            wrong_reads += ring[d.slot] != d.value ? 1u : 0u;
        }
        queued.clear();
        ++submits;
    }
};

uint32_t execute(const std::vector<const List*>& order, uint32_t slots, bool split, RingSpanGuard* guard) {
    Executor ex(slots);
    for (const List* l : order) {
        if (guard->admit(l->laps) && split) {
            ex.submit();
        }
        ex.run(*l);
    }
    ex.submit();  // Present
    guard->end_span();
    return ex.wrong_reads;
}

void test_wrap_inside_span_overwrites_without_split() {
    Ring ring{4};
    uint32_t v = 1;
    const List a = record(ring, 3, &v);  // slots 0..2, lap 0
    const List b = record(ring, 3, &v);  // slot 3 lap 0, slots 0..1 lap 1: straddles
    const List c = record(ring, 2, &v);  // slots 2..3, lap 1
    RingSpanGuard off;
    CHECK(execute({&a, &b, &c}, 4, false, &off) > 0);  // the #2419 overwrite
    RingSpanGuard on;
    CHECK(execute({&a, &b, &c}, 4, true, &on) == 0);
    CHECK(on.stats().splits == 2);
    CHECK(on.stats().straddling_lists == 1);
    CHECK(on.stats().max_span_laps == 2);
}

void test_lists_recorded_concurrently_and_executed_out_of_order() {
    // Two recording threads interleave allocations; the queue executes them in another order.
    Ring ring{6};
    uint32_t v = 1;
    std::vector<List> lists(4);
    for (int round = 0; round < 3; ++round) {
        for (List& l : lists) {
            uint64_t lap = 0;
            const uint32_t slot = ring.allocate(&lap);
            l.draws.push_back({slot, v++});
            l.laps.add(lap);
        }
    }
    const std::vector<const List*> order{&lists[3], &lists[1], &lists[0], &lists[2]};
    RingSpanGuard off;
    CHECK(execute(order, 6, false, &off) > 0);
    RingSpanGuard on;
    CHECK(execute(order, 6, true, &on) == 0);
}

void test_reexecuted_old_list_gets_its_own_span() {
    Ring ring{4};
    uint32_t v = 1;
    const List old_list = record(ring, 2, &v);  // lap 0, slots 0..1
    List filler = record(ring, 2, &v);          // lap 0, slots 2..3
    const List fresh = record(ring, 2, &v);     // lap 1, slots 0..1 (same slots as old_list)
    (void)filler;
    RingSpanGuard off;
    CHECK(execute({&fresh, &old_list}, 4, false, &off) > 0);
    RingSpanGuard on;
    CHECK(execute({&fresh, &old_list}, 4, true, &on) == 0);
    CHECK(on.stats().splits == 1);
}

void test_one_lap_needs_no_split_and_present_ends_the_span() {
    Ring ring{8};
    uint32_t v = 1;
    const List a = record(ring, 3, &v);
    const List b = record(ring, 3, &v);
    RingSpanGuard guard;
    CHECK(execute({&a, &b}, 8, true, &guard) == 0);
    CHECK(guard.stats().splits == 0);
    const List c = record(ring, 3, &v);  // wraps, next frame: Present already ended the span
    CHECK(execute({&c}, 8, true, &guard) == 0);
    CHECK(guard.stats().splits == 0);
    CHECK(guard.stats().spans == 2);
}

void test_lists_without_ring_writes_are_neutral() {
    RingSpanGuard guard;
    CHECK(!guard.admit(RingLapRange{}));
    RingLapRange r;
    r.add(5);
    CHECK(!guard.admit(r));
    CHECK(!guard.admit(RingLapRange{}));
    CHECK(!guard.admit(r));
    RingLapRange next;
    next.add(6);
    CHECK(guard.admit(next));
}

}  // namespace

int main() {
    test_wrap_inside_span_overwrites_without_split();
    test_lists_recorded_concurrently_and_executed_out_of_order();
    test_reexecuted_old_list_gets_its_own_span();
    test_one_lap_needs_no_split_and_present_ends_the_span();
    test_lists_without_ring_writes_are_neutral();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("ring_span_guard tests passed");
    return 0;
}
