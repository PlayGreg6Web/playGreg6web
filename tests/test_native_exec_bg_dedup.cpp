// Content-keyed bind group reuse (gpu/native_exec/bind_group_dedup.h): key exhaustiveness, per-id
// references, retired-resource purge and capacity eviction. No GPU involved.
#include <cstdio>
#include <memory>
#include <unordered_set>
#include <vector>

#include "gpu/native_exec/bind_group_dedup.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_bg_dedup.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using playgta6::gpu::native_exec::BgDedupEntry;

// A stand-in for wgpu::BindGroup: a shared object whose address is the handle.
struct FakeGroup {
    std::shared_ptr<int> p;
    const void* Get() const { return p.get(); }
    explicit operator bool() const { return p != nullptr; }
};
FakeGroup make_group() { return FakeGroup{std::make_shared<int>(0)}; }
using Dedup = playgta6::gpu::native_exec::BindGroupDedup<FakeGroup>;

// Distinct fake object addresses.
int g_objs[16];
const void* obj(int i) { return &g_objs[i]; }

BgDedupEntry buf_entry(uint32_t binding, int buffer, uint64_t offset, uint64_t size) {
    BgDedupEntry e;
    e.binding = binding;
    e.buffer = obj(buffer);
    e.offset = offset;
    e.size = size;
    return e;
}
BgDedupEntry view_entry(uint32_t binding, int view) {
    BgDedupEntry e;
    e.binding = binding;
    e.view = obj(view);
    return e;
}
BgDedupEntry sampler_entry(uint32_t binding, int sampler) {
    BgDedupEntry e;
    e.binding = binding;
    e.sampler = obj(sampler);
    return e;
}

// The standard group: layout 0, a buffer range, a view and a sampler; `mutate` changes one key part.
void key(Dedup& d, int mutate = -1) {
    d.begin(obj(mutate == 0 ? 9 : 0), 3);
    d.add(buf_entry(mutate == 1 ? 5 : 0, mutate == 2 ? 10 : 1, mutate == 3 ? 256 : 0, mutate == 4 ? 128 : 64));
    d.add(view_entry(1, mutate == 5 ? 11 : 2));
    d.add(sampler_entry(2, mutate == 6 ? 12 : 3));
    d.add_dep(obj(mutate == 2 ? 10 : 1));  // the buffer
    d.add_dep(obj(4));                      // the texture behind the view
}
auto nop = [](const FakeGroup&) {};

void test_hit_and_exhaustive_key() {
    Dedup d;
    key(d);
    CHECK(!d.find(1, 0));
    const FakeGroup g = make_group();
    CHECK(d.insert(1, g, 0, nop));
    key(d);
    CHECK(d.find(2, 0).Get() == g.Get());
    // every part of the key matters: layout, binding, buffer, offset, size, view, sampler
    for (int m = 0; m <= 6; ++m) {
        key(d, m);
        CHECK(!d.find(100 + static_cast<uint32_t>(m), 0));
    }
    // an extra entry, or one fewer, is another key
    d.begin(obj(0), 2);
    d.add(buf_entry(0, 1, 0, 64));
    d.add(view_entry(1, 2));
    CHECK(!d.find(200, 0));
    CHECK(d.stats().hits == 1);
}

void test_refs_and_release() {
    Dedup d;
    std::vector<const void*> dropped;
    auto drop = [&](const FakeGroup& g) { dropped.push_back(g.Get()); };
    key(d);
    const FakeGroup g = make_group();
    CHECK(d.insert(1, g, 0, drop));
    key(d);
    CHECK(d.find(2, 0));
    CHECK(d.release(1, drop));   // tracked: the cache owns the handle's records
    CHECK(d.release(2, drop));
    CHECK(!d.release(2, drop));  // already released
    CHECK(!d.release(77, drop)); // never tracked
    CHECK(dropped.empty());      // unreferenced, but still cached
    CHECK(d.size() == 1);
    key(d);
    CHECK(d.find(3, 1).Get() == g.Get());  // reused by a later frame's id
}

void test_purge_on_retired_resource() {
    Dedup d;
    std::vector<const void*> dropped;
    auto drop = [&](const FakeGroup& g) { dropped.push_back(g.Get()); };
    const FakeGroup g = make_group();
    key(d);
    CHECK(d.insert(1, g, 0, drop));
    // an unrelated resource retires: nothing goes
    CHECK(d.purge([](const void* r) { return r == obj(13); }, drop) == 0);
    // the texture behind the view retires while id 1 still holds the group: marked, no more hits
    CHECK(d.purge([](const void* r) { return r == obj(4); }, drop) == 1);
    CHECK(dropped.empty());
    key(d);
    CHECK(!d.find(2, 0));
    // a group created again for the same key is not cached while the dead one is referenced
    const FakeGroup g2 = make_group();
    key(d);
    CHECK(!d.insert(2, g2, 0, drop));
    CHECK(d.stats().collisions == 1);
    // the last reference takes the dead entry with it
    CHECK(d.release(1, drop));
    CHECK(dropped.size() == 1 && dropped[0] == g.Get());
    CHECK(d.size() == 0);
    // now the new group is cached; an unreferenced entry goes at once when its buffer retires
    key(d);
    CHECK(d.insert(3, g2, 0, drop));
    CHECK(d.release(3, drop));
    CHECK(d.purge([](const void* r) { return r == obj(1); }, drop) == 1);
    CHECK(dropped.size() == 2 && dropped[1] == g2.Get());
    CHECK(d.size() == 0);
}

void test_reinsert_same_id() {
    // An id created again releases its old reference first (as create_bind_group2 does).
    Dedup d;
    key(d);
    const FakeGroup g = make_group();
    CHECK(d.insert(1, g, 0, nop));
    CHECK(d.release(1, nop));
    key(d, 5);
    const FakeGroup g2 = make_group();
    CHECK(d.insert(1, g2, 0, nop));
    CHECK(d.tracked_ids() == 1);
    CHECK(d.size() == 2);
}

void test_trim_lru_unreferenced_only() {
    Dedup d(4);
    std::unordered_set<const void*> dropped;
    auto drop = [&](const FakeGroup& g) { dropped.insert(g.Get()); };
    std::vector<FakeGroup> gs;
    for (uint32_t i = 0; i < 6; ++i) {
        d.begin(obj(0), 1);
        d.add(buf_entry(0, 1, i * 256, 64));
        gs.push_back(make_group());
        CHECK(d.insert(i, gs.back(), i, drop));
    }
    // ids 0 and 1 (the oldest) stay referenced; 2..5 are released
    for (uint32_t i = 2; i < 6; ++i) CHECK(d.release(i, nop));
    CHECK(d.trim(drop) == 3);  // 6 entries down to 3 (3/4 of 4), oldest unreferenced first
    CHECK(d.size() == 3);
    CHECK(!dropped.count(gs[0].Get()) && !dropped.count(gs[1].Get()));
    CHECK(dropped.count(gs[2].Get()) && dropped.count(gs[3].Get()) && dropped.count(gs[4].Get()));
    CHECK(!dropped.count(gs[5].Get()));
    CHECK(d.trim(drop) == 0);  // under the capacity
    // all referenced: nothing can go even over the capacity
    Dedup full(1);
    for (uint32_t i = 0; i < 3; ++i) {
        full.begin(obj(0), 1);
        full.add(buf_entry(0, 1, i * 256, 64));
        CHECK(full.insert(i, make_group(), i, nop));
    }
    CHECK(full.trim(nop) == 0);
    CHECK(full.size() == 3);
}

void test_invalid_group_never_shared() {
    // A creation that failed validation: the group stays with its own id and goes when that id does.
    Dedup d;
    std::vector<const void*> dropped;
    auto drop = [&](const FakeGroup& g) { dropped.push_back(g.Get()); };
    key(d);
    const FakeGroup bad = make_group();
    CHECK(d.insert(1, bad, 0, drop));
    d.invalidate(1);
    d.invalidate(99);  // untracked: nothing
    key(d);
    CHECK(!d.find(2, 0));
    CHECK(d.release(1, drop));
    CHECK(dropped.size() == 1 && dropped[0] == bad.Get());
    CHECK(d.size() == 0);
}

void test_disabled_and_null() {
    Dedup off(0);
    CHECK(!off.enabled());
    Dedup d;
    key(d);
    CHECK(!d.insert(1, FakeGroup{}, 0, nop));  // a null group is never cached
    CHECK(d.size() == 0);
    CHECK(!d.release(1, nop));
}
}  // namespace

int main() {
    test_hit_and_exhaustive_key();
    test_refs_and_release();
    test_purge_on_retired_resource();
    test_reinsert_same_id();
    test_trim_lru_unreferenced_only();
    test_invalid_group_never_shared();
    test_disabled_and_null();
    if (g_failures) return 1;
    std::printf("test_native_exec_bg_dedup: ok\n");
    return 0;
}
