// Reuse of already-built ro_pack sets (#2419, gpu/ro_pack_reuse.h), on synthetic packet streams: the
// Store hands the same slice to the same plan; the submit side leaves a segment out only while its
// slice still holds the same build and nothing wrote a source range or the slice since, and any
// write (WriteBuffer, writable storage binding at a draw / dispatch, buffer re-create / destroy,
// unknown opcode) to a source range sends it again.
// Per copy: a new key with a known layout takes over that entry, and only the copies whose source
// moved or was written, or whose slice range was written, go out (and the header if its range was).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/copy_params_cache.h"
#include "gpu/empty_pass_elision.h"
#include "gpu/ro_pack_reuse.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;
using namespace playgta6::gpu;
using ro_pack_reuse::Placement;
using ro_pack_reuse::Segments;
using ro_pack_reuse::Store;
using ro_pack_reuse::SubmitState;
using ro_pack_reuse::WriteTracker;

constexpr uint32_t kSrc = 10;
constexpr uint32_t kOther = 11;
constexpr uint32_t kRing = 12;
constexpr uint32_t kSlab = 20;
constexpr uint32_t kRwLayout = 30;
constexpr uint32_t kRwGroup = 31;
constexpr uint32_t kCopyLayout = 32;
constexpr uint32_t kCopyGroup = 33;
constexpr uint32_t kPipeLayout1 = 34;
constexpr uint32_t kPipe1 = 35;
constexpr uint32_t kDynGroup = 36;

void feed(WriteTracker& t, const CommandEncoder& e) { t.note_stream(e.data(), e.size()); }

void write(CommandEncoder& e, uint32_t id, uint32_t offset, uint32_t bytes) {
    std::vector<uint8_t> data(bytes, 0x5a);
    e.write_buffer(id, offset, data.data(), bytes);
}

// Layout: binding 0 storage (read_write), binding 1 uniform, binding 2 storage with dynamic offset.
void create_rw_layout(CommandEncoder& e, uint32_t id) {
    GpuBindGroupLayoutEntry entries[3] = {};
    const uint8_t types[3] = {static_cast<uint8_t>(GpuBufferBindingType::Storage),
                              static_cast<uint8_t>(GpuBufferBindingType::Uniform),
                              static_cast<uint8_t>(GpuBufferBindingType::Storage)};
    for (uint32_t i = 0; i < 3; ++i) {
        entries[i].binding = i;
        entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entries[i].binding_type = types[i];
    }
    entries[2].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
    GpuCreateBindGroupLayoutPayload l{};
    l.id = id;
    l.entry_count = 3;
    e.emit_packet(GpuOpcode::CreateBindGroupLayout, &l, sizeof(l), entries, sizeof(entries));
}

GpuBindGroupEntry2 buffer_entry(uint32_t binding, uint32_t id, uint64_t offset, uint64_t size) {
    GpuBindGroupEntry2 e{};
    e.binding = binding;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e.resource_id = id;
    e.offset = offset;
    e.size = size;
    return e;
}

void create_group(CommandEncoder& e, uint32_t id, uint32_t layout, std::vector<GpuBindGroupEntry2> entries) {
    GpuCreateBindGroup2Payload g{};
    g.id = id;
    g.layout_id = layout;
    g.entry_count = static_cast<uint32_t>(entries.size());
    e.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), entries.data(),
                  static_cast<uint32_t>(entries.size() * sizeof(GpuBindGroupEntry2)));
}

void set_group(CommandEncoder& e, uint32_t index, uint32_t group, std::vector<uint32_t> offsets = {}) {
    const GpuSetBindGroup2Payload set{index, group, static_cast<uint32_t>(offsets.size()), 0u};
    e.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, offsets.data(),
                         static_cast<uint32_t>(offsets.size() * sizeof(uint32_t)));
}

// Device objects every stream test starts from: a 1 MiB source, another buffer, the slab, the
// read_write layout and a group writing kSrc [64 KiB, 68 KiB) through binding 0 (binding 1 reads
// kOther), and a copy group writing the whole slab.
CommandEncoder prelude() {
    CommandEncoder e;
    e.create_buffer(kSrc, GpuBufferUsage::Storage, 1u << 20);
    e.create_buffer(kOther, GpuBufferUsage::Uniform, 1u << 16);
    e.create_buffer(kSlab, GpuBufferUsage::Storage, 1u << 20);
    create_rw_layout(e, kRwLayout);
    create_group(e, kRwGroup, kRwLayout, {buffer_entry(0, kSrc, 64u << 10, 4096), buffer_entry(1, kOther, 0, 0)});
    create_rw_layout(e, kCopyLayout);
    create_group(e, kCopyGroup, kCopyLayout, {buffer_entry(0, kSlab, 0, 0)});
    create_group(e, kDynGroup, kRwLayout, {buffer_entry(2, kSrc, 0, 256)});
    return e;
}

void test_store() {
    Store store(64u << 10, 1, 8);  // one 64 KiB slab
    uint32_t slabs_made = 0;
    auto new_slab = [&]() { return ++slabs_made == 1 ? kSlab : 0u; };
    const std::vector<uint32_t> a = {1, 2, 3}, b = {1, 2, 4}, c = {9};
    Placement pa{}, pb{}, pa2{}, pc{};
    // Present 1: 256 B aligned, tightly packed ranges (20000 -> 20224 bytes).
    CHECK(store.place(a, 20000, 1, new_slab, &pa));
    CHECK(!pa.hit && pa.buffer_id == kSlab && pa.size == 20000 && pa.offset % ro_pack_reuse::kSliceAlign == 0);
    CHECK(store.place(b, 20000, 1, new_slab, &pb));
    CHECK(!pb.hit && pb.gen != pa.gen && pb.offset == 20224);
    CHECK(store.place(a, 20000, 1, new_slab, &pa2));
    CHECK(pa2.hit && pa2.gen == pa.gen && pa2.offset == pa.offset);
    CHECK(store.stats().live_bytes == 2 * 20224);
    CHECK(store.stats().distinct == 2 && store.stats().distinct_bytes == 40000 &&
          store.stats().distinct_pow2_bytes == 2 * 32768);
    // No room and every entry was used in this present: refused, nothing evicted.
    CHECK(!store.place(c, 30000, 1, new_slab, &pc));
    CHECK(store.stats().refused == 1 && store.stats().evictions == 0);
    // Two presents later both are stale: the least recently used (b) gives its range to c.
    CHECK(store.place(a, 20000, 3, new_slab, &pa2) && pa2.hit);
    CHECK(store.place(c, 30000, 3, new_slab, &pc));
    CHECK(!pc.hit && pc.offset == pb.offset && store.stats().evictions == 1);
    CHECK(store.stats().distinct == 4);  // a and c in present 3
    Placement again{};
    CHECK(store.place(a, 20000, 3, new_slab, &again) && again.hit);
    // b: evicted, its key comes back as a new entry (a reinsert); a and c are in use: refused.
    CHECK(!store.place(b, 20000, 3, new_slab, &again));
    CHECK(store.place(b, 20000, 5, new_slab, &again) && !again.hit && again.gen != pb.gen);
    CHECK(store.stats().reinserts == 1);
    CHECK(!store.place(c, (64u << 10) + 1, 5, new_slab, &again));  // larger than a slab
    CHECK(slabs_made == 1);
    // Freed ranges coalesce: one 64 KiB set fits after evicting the smaller ones.
    Placement big{};
    CHECK(store.place(std::vector<uint32_t>{7}, 64u << 10, 7, new_slab, &big) && big.offset == 0);
    CHECK(store.free_bytes() == 0 && store.stats().live_bytes == 64u << 10);
}

// Mixed sizes in a slab, frees in a scattered order: free ranges merge with both neighbours, best
// fit takes the smallest hole, and a set that fits no hole while every entry is current is refused.
void test_store_fragmentation() {
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    Placement p[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(store.place(std::vector<uint32_t>{100 + i}, 4096, i < 8 ? 1 : 2, new_slab, &p[i]));
        CHECK(p[i].offset == uint64_t{i} * 4096);
    }
    CHECK(store.free_bytes() == 0);
    // Present 4: re-use the odd entries; the even ones (presents 1 and 2) are stale.
    for (uint32_t i = 1; i < 16; i += 2) {
        Placement h{};
        CHECK(store.place(std::vector<uint32_t>{100 + i}, 4096, 4, new_slab, &h) && h.hit);
    }
    // 6000 bytes fit no single 4 KiB hole: stale entries are evicted (least recently used first)
    // until two neighbours merge... but the even ones alternate with live odd ones, so no hole grows
    // past 4 KiB and, once the stale ones are gone, the set is refused.
    Placement r{};
    CHECK(!store.place(std::vector<uint32_t>{200}, 6000, 4, new_slab, &r));
    CHECK(store.stats().evictions == 8 && store.free_bytes() == 8 * 4096 && store.largest_free() == 4096);
    // A small set takes the smallest fitting hole (best fit, lowest offset on ties).
    CHECK(store.place(std::vector<uint32_t>{201}, 1000, 4, new_slab, &r) && r.offset == 0);
    CHECK(store.place(std::vector<uint32_t>{202}, 3000, 4, new_slab, &r) && r.offset == 1024);
    // Present 6: the odd entries are stale too; evicting 101 merges [4 KiB, 12 KiB) into one hole.
    Placement big{};
    CHECK(store.place(std::vector<uint32_t>{201}, 1000, 6, new_slab, &big) && big.hit);
    CHECK(store.place(std::vector<uint32_t>{202}, 3000, 6, new_slab, &big) && big.hit);
    CHECK(store.place(std::vector<uint32_t>{203}, 12000, 6, new_slab, &big));
    CHECK(big.offset == 4096 && !big.hit);
    CHECK(store.stats().live_bytes + store.free_bytes() == 64u << 10);
}

// A working set larger than the cap: a stable subset stays cached across presents (no eviction
// cycle), and the cap grows one slab at a time before the previous present's entries are evicted.
void test_store_presents() {
    Store store(64u << 10, 2, 64);
    uint32_t slabs = 0;
    auto new_slab = [&]() { return kSlab + slabs++; };
    auto run_present = [&](uint64_t present, uint32_t sets, uint32_t* hits) {
        *hits = 0;
        for (uint32_t i = 0; i < sets; ++i) {
            Placement pl{};
            if (store.place(std::vector<uint32_t>{i}, 20000, present, new_slab, &pl) && pl.hit) {
                ++*hits;
            }
        }
    };
    uint32_t hits = 0;
    run_present(1, 10, &hits);  // 3 sets per slab, 2 slabs: 6 cached, 4 refused
    CHECK(hits == 0 && slabs == 2 && store.stats().entries == 6 && store.stats().refused == 4);
    for (uint64_t present = 2; present < 6; ++present) {
        run_present(present, 10, &hits);
        CHECK(hits == 6);
    }
    CHECK(store.stats().evictions == 0 && store.stats().inserts == 6);
    // Stale entries (not used in this present or the previous one) go before the cap grows; the
    // previous present's go only at the cap.
    Store s2(64u << 10, 2, 64);
    slabs = 0;
    Placement x{};
    CHECK(s2.place(std::vector<uint32_t>{1}, 30000, 1, new_slab, &x));
    CHECK(s2.place(std::vector<uint32_t>{2}, 30000, 1, new_slab, &x));
    CHECK(s2.place(std::vector<uint32_t>{2}, 30000, 3, new_slab, &x) && x.hit);
    CHECK(s2.place(std::vector<uint32_t>{3}, 30000, 3, new_slab, &x));  // 1 is stale: its range
    CHECK(slabs == 1 && s2.stats().evictions == 1 && x.offset == 0);
    CHECK(s2.place(std::vector<uint32_t>{4}, 30000, 4, new_slab, &x));  // 2 and 3: previous present
    CHECK(slabs == 2 && s2.stats().evictions == 1 && x.buffer_id == kSlab + 1);
    CHECK(s2.place(std::vector<uint32_t>{5}, 30000, 4, new_slab, &x));
    CHECK(s2.place(std::vector<uint32_t>{6}, 30000, 4, new_slab, &x));  // at the cap: 2 (LRU) goes
    CHECK(s2.stats().evictions == 1 + 1 && x.buffer_id == kSlab);
    CHECK(s2.place(std::vector<uint32_t>{7}, 30000, 4, new_slab, &x));  // 3, the last previous-present one
    CHECK(s2.stats().evictions == 3 && x.buffer_id == kSlab && x.offset == 0);
    CHECK(!s2.place(std::vector<uint32_t>{8}, 30000, 4, new_slab, &x));  // all of present 4: refused
    CHECK(s2.stats().evictions == 3);
}

void test_tracker_ranges() {
    WriteTracker t;
    CommandEncoder e = prelude();
    feed(t, e);
    const uint64_t s0 = t.seq();
    CommandEncoder w;
    write(w, kSrc, 8192, 16);  // page 2
    feed(t, w);
    CHECK(t.unchanged_since(kSrc, 0, 8192, s0));
    CHECK(!t.unchanged_since(kSrc, 8000, 400, s0));
    CHECK(t.unchanged_since(kSrc, 12288, 1u << 16, s0));
    CHECK(t.unchanged_since(kOther, 0, 4096, s0));
    // A write covering whole 1 MiB chunks.
    const uint64_t s1 = t.seq();
    CommandEncoder big;
    write(big, kSrc, 0, 1u << 20);
    feed(t, big);
    CHECK(!t.unchanged_since(kSrc, 900000, 4, s1));
    // Destroy and re-create change the contents.
    const uint64_t s2 = t.seq();
    CommandEncoder d;
    d.destroy_resource(kOther);
    feed(t, d);
    CHECK(!t.unchanged_since(kOther, 0, 4, s2));
    const uint64_t s3 = t.seq();
    CommandEncoder c;
    c.create_buffer(kOther, GpuBufferUsage::Uniform, 4096);
    feed(t, c);
    CHECK(!t.unchanged_since(kOther, 0, 4, s3));
    // A CopyBuffer packet writes its destination range only (#2419).
    const uint64_t s5 = t.seq();
    CommandEncoder cb;
    const GpuCopyBufferPayload copy{kSrc, kOther, 8192, 0, 64};
    cb.emit_packet(kGpuOpcodeCopyBuffer, &copy, sizeof(copy));
    feed(t, cb);
    CHECK(!t.unchanged_since(kSrc, 8192 + 60, 4, s5));
    CHECK(t.unchanged_since(kSrc, 0, 8192, s5));
    CHECK(t.unchanged_since(kOther, 0, 4096, s5));
    // An opcode the tracker does not know invalidates everything.
    const uint64_t s4 = t.seq();
    CHECK(t.unchanged_since(kSrc, 0, 4, s4));
    CommandEncoder u;
    u.emit_empty(static_cast<GpuOpcode>(50));
    feed(t, u);
    CHECK(!t.unchanged_since(kSrc, 0, 4, s4));
}

void test_tracker_bindings() {
    WriteTracker t;
    CommandEncoder e = prelude();
    // Pipeline layout with one group: a pipeline using it writes only through group 0.
    GpuCreatePipelineLayoutPayload pl{};
    pl.id = kPipeLayout1;
    pl.bind_group_layout_count = 1;
    e.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &kRwLayout, sizeof(uint32_t));
    GpuCreateComputePipeline2Payload cp{};
    cp.id = kPipe1;
    cp.pipeline_layout_id = kPipeLayout1;
    e.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
    feed(t, e);

    // Binding a writable group is not a write; the dispatch is.
    const uint64_t s0 = t.seq();
    CommandEncoder b;
    set_group(b, 1, kRwGroup);
    feed(t, b);
    CHECK(t.unchanged_since(kSrc, 64u << 10, 4096, s0));
    CommandEncoder d;
    d.dispatch_compute(1);  // no pipeline set yet: every bound group counts
    feed(t, d);
    CHECK(!t.unchanged_since(kSrc, 64u << 10, 16, s0));
    CHECK(t.unchanged_since(kSrc, 0, 64u << 10, s0));  // outside the bound range
    CHECK(t.unchanged_since(kOther, 0, 4096, s0));     // uniform binding: read only

    // A pipeline with one group does not write through group 1.
    const uint64_t s1 = t.seq();
    CommandEncoder p;
    p.set_compute_pipeline(kPipe1);
    p.dispatch_compute(1);
    feed(t, p);
    CHECK(t.unchanged_since(kSrc, 64u << 10, 4096, s1));
    // Each later dispatch writes again while the group stays bound.
    CommandEncoder p8;
    p8.set_compute_pipeline(999);  // unknown pipeline: all groups
    p8.dispatch_compute(1);
    feed(t, p8);
    CHECK(!t.unchanged_since(kSrc, 64u << 10, 4096, s1));

    // Dynamic offset: the write lands at entry offset + dynamic offset.
    const uint64_t s2 = t.seq();
    CommandEncoder dy;
    set_group(dy, 1, 0);
    set_group(dy, 0, kDynGroup, {512u << 10});
    dy.dispatch_compute(1);
    feed(t, dy);
    CHECK(!t.unchanged_since(kSrc, 512u << 10, 256, s2));
    CHECK(t.unchanged_since(kSrc, 0, 256, s2));

    // A group whose layout the tracker cannot read (no entries): a dynamic offset may move its
    // bindings anywhere, so a dispatch with offsets writes all of each buffer.
    const uint64_t s4 = t.seq();
    CommandEncoder ul;
    GpuCreateBindGroupLayoutPayload ref{};
    ref.id = 40;
    ul.emit_packet(GpuOpcode::CreateBindGroupLayout, &ref, sizeof(ref));
    create_group(ul, 41, 40, {buffer_entry(0, kSrc, 0, 256)});
    set_group(ul, 0, 41, {768u << 10});
    ul.dispatch_compute(1);
    feed(t, ul);
    CHECK(!t.unchanged_since(kSrc, 768u << 10, 256, s4));
    // Without dynamic offsets the entry's own range is the write.
    const uint64_t s5 = t.seq();
    CommandEncoder un0;
    set_group(un0, 0, 41);
    un0.dispatch_compute(1);
    feed(t, un0);
    CHECK(!t.unchanged_since(kSrc, 0, 256, s5));
    CHECK(t.unchanged_since(kSrc, 768u << 10, 256, s5));

    // A bind group the tracker never saw created: a draw with it invalidates everything.
    const uint64_t s3 = t.seq();
    CommandEncoder un;
    un.emit_pod(GpuOpcode::BeginRenderPass, GpuBeginRenderPassPayload{});
    set_group(un, 0, 777);
    un.emit_pod(GpuOpcode::Draw, GpuDrawPayload{});
    feed(t, un);
    CHECK(!t.unchanged_since(kOther, 0, 4, s3));
}

// A list stream: [prefix packets][segment: copies into the slab][a draw]. Returns the segments.
struct ListStream {
    CommandEncoder enc;
    Segments segs;
};

ListStream list_stream(const Placement& place, uint64_t src_offset) {
    ListStream l;
    l.enc.emit_pod(GpuOpcode::SetViewport, GpuSetViewportPayload{});
    const size_t begin = l.enc.size();
    l.enc.set_compute_pipeline(kPipe1);
    set_group(l.enc, 0, kCopyGroup);
    l.enc.dispatch_compute(4);
    ro_pack::PackPlan plan;
    plan.total_bytes = place.size;
    ro_pack::CopyOp op{};
    op.src_buffer_id = kSrc;
    op.src_byte_offset = src_offset;
    op.word_len = 64;
    plan.copies.push_back(op);
    l.segs.add(begin, l.enc.size(), place, plan);
    l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{});
    return l;
}

std::vector<uint8_t> submit(SubmitState& st, const ListStream& l) {
    std::vector<uint8_t> out;
    ro_pack_reuse::emit_with_segments(st, l.enc.data(), l.enc.size(), l.segs, [&](const uint8_t* p, size_t n) {
        st.note_stream(p, n);
        out.insert(out.end(), p, p + n);
    });
    return out;
}

// The prelude plus the copy pipeline (layout: the copy group only), fed to `st`.
void setup(SubmitState& st) {
    CommandEncoder e = prelude();
    GpuCreatePipelineLayoutPayload pl{};
    pl.id = kPipeLayout1;
    pl.bind_group_layout_count = 1;
    e.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &kCopyLayout, sizeof(uint32_t));
    GpuCreateComputePipeline2Payload cp{};
    cp.id = kPipe1;
    cp.pipeline_layout_id = kPipeLayout1;
    e.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
    st.note_stream(e.data(), e.size());
}

void test_segments() {
    SubmitState st;
    setup(st);

    const Placement a{kSlab, 0, 4096, 1, false};
    const ListStream l = list_stream(a, 128u << 10);
    const size_t full = l.enc.size();
    const size_t seg_bytes = l.segs.segs[0].end - l.segs.segs[0].begin;

    CHECK(submit(st, l).size() == full);  // first build
    CHECK(st.stats().miss_unbuilt == 1);
    CHECK(submit(st, l).size() == full - seg_bytes);  // unchanged: left out
    CHECK(st.stats().skipped == 1 && st.stats().skipped_copies == 1 && st.stats().skipped_copy_bytes == 256);

    // The segment's own copy dispatch (managed slab, inside the segment) did not invalidate the slice,
    // and the bytes kept around the segment still go out in order.
    const std::vector<uint8_t> out = submit(st, l);
    CHECK(out.size() == full - seg_bytes);
    CHECK(std::memcmp(out.data(), l.enc.data(), l.segs.segs[0].begin) == 0);

    // A write to another page of the source: still left out.
    CommandEncoder w1;
    write(w1, kSrc, 0, 64);
    st.note_stream(w1.data(), w1.size());
    CHECK(submit(st, l).size() == full - seg_bytes);
    // A write into the source range: sent, then left out again.
    CommandEncoder w2;
    write(w2, kSrc, (128u << 10) + 100, 4);
    st.note_stream(w2.data(), w2.size());
    CHECK(submit(st, l).size() == full);
    CHECK(st.stats().miss_source == 1);
    CHECK(submit(st, l).size() == full - seg_bytes);

    // A GPU write through a writable storage binding of the source range at a dispatch: sent.
    CommandEncoder g;
    create_group(g, 40, kRwLayout, {buffer_entry(0, kSrc, 128u << 10, 256)});
    g.set_compute_pipeline(999);
    set_group(g, 2, 40);
    g.dispatch_compute(1);
    set_group(g, 2, 0);
    st.note_stream(g.data(), g.size());
    CHECK(submit(st, l).size() == full);

    // A dispatch writing the slab outside a segment invalidates the slice.
    CHECK(submit(st, l).size() == full - seg_bytes);
    CommandEncoder s;
    s.set_compute_pipeline(kPipe1);
    set_group(s, 0, kCopyGroup);
    s.dispatch_compute(1);
    set_group(s, 0, 0);
    st.note_stream(s.data(), s.size());
    CHECK(submit(st, l).size() == full);
    CHECK(st.stats().miss_slice == 1);

    // Another entry built over an overlapping range replaces the build: the first is sent again.
    const Placement b{kSlab, 0, 8192, 2, false};
    const ListStream lb = list_stream(b, 0);
    CHECK(submit(st, lb).size() == lb.enc.size());
    CHECK(submit(st, l).size() == full);
    // A disjoint range does not disturb it.
    const Placement c{kSlab, 65536, 4096, 3, false};
    const ListStream lc = list_stream(c, 4096);
    CHECK(submit(st, lc).size() == lc.enc.size());
    CHECK(submit(st, l).size() == full - seg_bytes);

    // Re-creating the source buffer (same id) sends it.
    CommandEncoder rc;
    rc.destroy_resource(kSrc);
    rc.create_buffer(kSrc, GpuBufferUsage::Storage, 1u << 20);
    st.note_stream(rc.data(), rc.size());
    CHECK(submit(st, l).size() == full);

    // Same-present attribution and the report line.
    CHECK(st.stats().skipped_same_present == st.stats().skipped);
    CommandEncoder pr;
    pr.present();
    st.note_stream(pr.data(), pr.size());
    CHECK(submit(st, l).size() == full - seg_bytes);
    CHECK(st.stats().skipped_prev_present == 1);
    CHECK(st.report_window(1, {}).empty());
    CHECK(st.report_window(2, {}).find("[ro_pack_reuse] presents=1") == 0);
}

void present(SubmitState& st) {
    CommandEncoder pr;
    pr.present();
    st.note_stream(pr.data(), pr.size());
}

// Store + submit across presents: a set placed again in a later present is left out against the
// previous present's build; once its entry is evicted and the range handed to another set, neither
// the old list nor the re-placed entry is left out until it is built again.
void test_cross_present() {
    SubmitState st;
    setup(st);
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    const std::vector<uint32_t> ka = {1}, kb = {2};

    Placement a{};
    CHECK(store.place(ka, 4096, 1, new_slab, &a) && !a.hit);
    const ListStream la = list_stream(a, 128u << 10);
    const size_t seg = la.segs.segs[0].end - la.segs.segs[0].begin;
    CHECK(submit(st, la).size() == la.enc.size());  // first build
    present(st);
    for (uint64_t p = 2; p < 4; ++p) {  // the next presents: same slice, left out
        Placement again{};
        CHECK(store.place(ka, 4096, p, new_slab, &again) && again.hit && again.gen == a.gen);
        CHECK(submit(st, list_stream(again, 128u << 10)).size() == la.enc.size() - seg);
        present(st);
    }
    // One against the previous present's build, one against the build two presents back.
    CHECK(st.stats().skipped == 2 && st.stats().skipped_prev_present == 1 && st.stats().skipped_same_present == 0);

    // Present 5: a stale; a set that needs the whole slab evicts it and is built over its range.
    Placement b{};
    CHECK(store.place(kb, 64u << 10, 5, new_slab, &b) && !b.hit && b.offset == 0);
    CHECK(store.stats().evictions == 1);
    const ListStream lb = list_stream(b, 0);
    CHECK(submit(st, lb).size() == lb.enc.size());
    // The list recorded with a's old placement still executes: its build was overwritten, sent.
    const uint64_t unbuilt = st.stats().miss_unbuilt;
    CHECK(submit(st, la).size() == la.enc.size());
    CHECK(st.stats().miss_unbuilt == unbuilt + 1);
    // ...which overwrote b's build: b is sent again too.
    CHECK(submit(st, lb).size() == lb.enc.size());
    present(st);

    // Present 7: b stale, a placed again: a new entry (new generation) at the same offset.
    Placement a2{};
    CHECK(store.place(ka, 4096, 7, new_slab, &a2) && !a2.hit && a2.gen != a.gen && a2.offset == a.offset);
    CHECK(store.stats().reinserts == 1);
    const ListStream la2 = list_stream(a2, 128u << 10);
    CHECK(submit(st, la2).size() == la2.enc.size());  // not built under this generation
    CHECK(submit(st, la).size() == la.enc.size());    // the old generation never matches
    CHECK(submit(st, la2).size() == la2.enc.size());  // the old list overwrote it
    present(st);
    CHECK(submit(st, la2).size() == la2.enc.size() - seg);
    // A source write in a later present still sends it.
    present(st);
    CommandEncoder w;
    write(w, kSrc, (128u << 10) + 8, 4);
    st.note_stream(w.data(), w.size());
    const uint64_t source = st.stats().miss_source;
    CHECK(submit(st, la2).size() == la2.enc.size());
    CHECK(st.stats().miss_source == source + 1);
}

// Per-copy reuse: a set of three copies of 16 words, one per 4 KiB page after the header (the
// tracker is page-granular).
ro_pack::PackPlan three_copies(uint32_t buffer0, uint64_t offset1) {
    ro_pack::PackPlan p;
    p.total_bytes = 16384;
    p.header_words = {1024, 16, 2048, 16, 3072, 16, 0, 0};
    for (uint32_t i = 0; i < 3; ++i) {
        ro_pack::CopyOp op{};
        op.src_buffer_id = i == 0 ? buffer0 : kSrc;
        op.src_byte_offset = i == 1 ? offset1 : (256u << 10) + 4096u * i;
        op.dst_buffer_id = kSlab;
        op.word_offset = 1024 + 1024 * i;
        op.word_len = 16;
        p.copies.push_back(op);
    }
    return p;
}

// A split segment as prepare_ro_pack records it: the header copy, then the copies' params uploads
// and SetComputePipeline, then one SetBindGroup2 + DispatchCompute per copy (CopyParamsCache).
ListStream split_stream(const Placement& place, ro_pack::PackPlan plan) {
    ListStream l;
    l.enc.emit_pod(GpuOpcode::SetViewport, GpuSetViewportPayload{});
    const size_t begin = l.enc.size();
    write(l.enc, kRing, 0, 32);
    l.enc.set_compute_pipeline(kPipe1);
    set_group(l.enc, 0, kCopyGroup, {0});
    l.enc.dispatch_compute(1);
    const size_t header_end = l.enc.size();
    for (ro_pack::CopyOp& op : plan.copies) {
        op.dst_byte_offset = place.offset + uint64_t{op.word_offset} * 4u;
    }
    CopyParamsCache cache;
    std::vector<std::pair<size_t, size_t>> ranges;
    uint32_t next = 256;
    cache.emit_batch(
        l.enc,
        [&](uint32_t) {
            next += 256;
            return next;
        },
        kPipe1, kRing, 256, plan.copies, [](const ro_pack::CopyOp&) { return kCopyGroup; }, &ranges);
    l.segs.add(begin, header_end, l.enc.size(), place, plan, ranges);
    l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{});
    return l;
}

// The bytes a partial send of `l`'s segment puts out: the stream around it, the header if `header`,
// then the params and the copies in `copies` (bit i: copy i).
std::vector<uint8_t> expected(const ListStream& l, bool header, uint32_t copies) {
    const ro_pack_reuse::Segment& s = l.segs.segs[0];
    const uint8_t* d = l.enc.data();
    std::vector<uint8_t> out(d, d + s.begin);
    if (header) {
        out.insert(out.end(), d + s.begin, d + s.header_end);
    }
    if (copies != 0) {
        out.insert(out.end(), d + s.header_end, d + s.copies_at);
    }
    for (uint32_t i = 0; i < s.src_count; ++i) {
        if ((copies >> i) & 1u) {
            const auto [b, e] = l.segs.ranges[s.src_begin + i];
            out.insert(out.end(), d + b, d + e);
        }
    }
    out.insert(out.end(), d + s.end, d + l.enc.size());
    return out;
}

void test_per_copy() {
    SubmitState st;
    setup(st);
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    auto place = [&](const ro_pack::PackPlan& p, uint64_t present, Placement* out) {
        std::vector<uint32_t> k;
        ro_pack_reuse::build_key(p, &k);
        return store.place(k, p.total_bytes, present, new_slab, out);
    };

    // The segment's shape: each copy's range stands alone after the params and the pipeline.
    const ro_pack::PackPlan p1 = three_copies(kSrc, 128u << 10);
    Placement a{};
    CHECK(place(p1, 1, &a) && !a.hit);
    const ListStream l1 = split_stream(a, p1);
    const ro_pack_reuse::Segment& seg = l1.segs.segs[0];
    CHECK(seg.header_end > seg.begin && seg.copies_at > seg.header_end && seg.src_count == 3);
    CHECK(l1.segs.ranges[0].first == seg.copies_at && l1.segs.ranges[2].second == seg.end);
    CHECK(submit(st, l1) == expected(l1, true, 7));   // first build: all of it
    CHECK(submit(st, l1) == expected(l1, false, 0));  // unchanged: left out
    present(st);

    // Next present, copy 1 reads another offset: the new key adopts a's entry (same slice and
    // generation) and only copy 1 goes out, after the params; the header is left out.
    const ro_pack::PackPlan p2 = three_copies(kSrc, 192u << 10);
    Placement b{};
    CHECK(place(p2, 2, &b) && !b.hit && b.gen == a.gen && b.offset == a.offset);
    CHECK(store.stats().adopted == 1 && store.stats().adopted_copies == 3 && store.stats().adopted_same == 2);
    const ListStream l2 = split_stream(b, p2);
    CHECK(submit(st, l2) == expected(l2, false, 2));
    CHECK(st.stats().partial == 1 && st.stats().copy_moved == 1 && st.stats().header_skipped == 1);
    CHECK(submit(st, l2) == expected(l2, false, 0));
    // The same layout again in this present with other sources: a's entry is in use, a new entry.
    Placement c{};
    CHECK(place(three_copies(kSrc, 320u << 10), 2, &c) && c.gen != a.gen && store.stats().adopted == 1);

    // A write into copy 2's source range: only copy 2.
    CommandEncoder w;
    write(w, kSrc, (256u << 10) + 8192u + 64u, 4);
    st.note_stream(w.data(), w.size());
    CHECK(submit(st, l2) == expected(l2, false, 4));
    CHECK(st.stats().copy_written == 1);
    present(st);

    // Next present, copy 0 reads another buffer: adopted again, only copy 0.
    const ro_pack::PackPlan p3 = three_copies(kOther, 192u << 10);
    Placement d{};
    CHECK(place(p3, 3, &d) && d.gen == a.gen && store.stats().adopted == 2);
    const ListStream l3 = split_stream(d, p3);
    CHECK(submit(st, l3) == expected(l3, false, 1));

    // A dispatch writing copy 1's slice range outside a segment: copy 1 goes out again (its source
    // is unchanged); the header and copies 0 and 2 stay left out.
    CommandEncoder g;
    create_group(g, 41, kRwLayout, {buffer_entry(0, kSlab, a.offset + 8192u, 64)});
    g.set_compute_pipeline(999);
    set_group(g, 2, 41);
    g.dispatch_compute(1);
    set_group(g, 2, 0);
    st.note_stream(g.data(), g.size());
    CHECK(submit(st, l3) == expected(l3, false, 2));
    CHECK(st.stats().copy_dest == 1);
    // A write over the header's range: the header alone.
    CommandEncoder h;
    create_group(h, 42, kRwLayout, {buffer_entry(0, kSlab, a.offset, 16)});
    h.set_compute_pipeline(999);
    set_group(h, 2, 42);
    h.dispatch_compute(1);
    set_group(h, 2, 0);
    st.note_stream(h.data(), h.size());
    CHECK(submit(st, l3) == expected(l3, true, 0));

    // The list recorded in present 1 executes again: its differing copies (0 and 1) go out, and
    // l3 then sends them back.
    CHECK(submit(st, l1) == expected(l1, false, 3));
    CHECK(submit(st, l3) == expected(l3, false, 3));
    CHECK(submit(st, l3) == expected(l3, false, 0));

    // An unknown opcode invalidates everything: the whole segment.
    CommandEncoder u;
    u.emit_empty(static_cast<GpuOpcode>(0x7ff0));
    st.note_stream(u.data(), u.size());
    CHECK(submit(st, l3) == expected(l3, true, 7));

    // Another entry's build over the range: the whole segment again.
    const ListStream lo = list_stream(Placement{kSlab, a.offset, 4096, 999, false}, 0);
    submit(st, lo);
    CHECK(submit(st, l3) == expected(l3, true, 7));
    CHECK(submit(st, l3) == expected(l3, false, 0));
}

// A WebGPU device-loss recovery recreates the slabs zeroed: when the worker's device generation
// grows, every set's next use sends all of its copies (whole and per-copy builds alike).
void test_device_generation() {
    SubmitState st;
    setup(st);
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    std::vector<uint32_t> k;
    const ro_pack::PackPlan p1 = three_copies(kSrc, 128u << 10);
    ro_pack_reuse::build_key(p1, &k);
    Placement a{};
    CHECK(store.place(k, p1.total_bytes, 1, new_slab, &a));
    const ListStream l1 = split_stream(a, p1);
    const ListStream whole = list_stream(Placement{kSlab, a.offset + (32u << 10), 4096, 999, false}, 0);
    const std::vector<uint8_t> whole_all(whole.enc.data(), whole.enc.data() + whole.enc.size());
    CHECK(submit(st, l1) == expected(l1, true, 7));
    CHECK(submit(st, l1) == expected(l1, false, 0));
    submit(st, whole);
    CHECK(submit(st, whole).size() < whole_all.size());

    st.note_device_generation(0);  // unchanged: still left out
    CHECK(submit(st, l1) == expected(l1, false, 0));
    st.note_device_generation(1);
    CHECK(st.stats().device_resets == 1);
    CHECK(submit(st, l1) == expected(l1, true, 7));
    CHECK(submit(st, whole) == whole_all);
    CHECK(submit(st, l1) == expected(l1, false, 0));  // built again on the new device
    st.note_device_generation(0);  // a thread with no ring reads 0: not a bump
    st.note_device_generation(1);
    CHECK(st.stats().device_resets == 1);
    CHECK(submit(st, l1) == expected(l1, false, 0));
}

// A new key with an earlier key's layout: its copies are told apart by what changed.
void test_layout_stats() {
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    ro_pack::PackPlan p;
    p.total_bytes = 512;
    p.header_words = {4, 16, 20, 16};
    for (uint32_t i = 0; i < 2; ++i) {
        ro_pack::CopyOp op{};
        op.src_buffer_id = kSrc;
        op.src_byte_offset = 256u * i;
        op.word_offset = 4 + 16 * i;
        op.word_len = 16;
        p.copies.push_back(op);
    }
    std::vector<uint32_t> k;
    Placement pl{};
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 1, new_slab, &pl));
    CHECK(store.stats().layout_matches == 0);
    p.copies[1].src_byte_offset += 4096;  // one source moved
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 2, new_slab, &pl) && !pl.hit);
    CHECK(store.stats().layout_matches == 1 && store.stats().layout_copies == 2 &&
          store.stats().layout_copies_offset == 1 && store.stats().layout_one_copy == 1 &&
          store.stats().layout_changed_bytes == 64);
    p.copies[0].src_buffer_id = kOther;  // compared with the previous key: one buffer change
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 3, new_slab, &pl));
    CHECK(store.stats().layout_matches == 2 && store.stats().layout_copies_buffer == 1);
    p.copies[0].word_len = 8;  // another layout
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 3, new_slab, &pl) && store.stats().layout_matches == 2);
}

void test_key() {
    ro_pack::PackPlan p;
    p.total_bytes = 64;
    p.header_words = {8, 4, 0, 0};
    ro_pack::CopyOp op{};
    op.src_buffer_id = 5;
    op.src_byte_offset = 256;
    op.word_len = 4;
    op.word_offset = 8;
    p.copies.push_back(op);
    std::vector<uint32_t> k1, k2;
    ro_pack_reuse::build_key(p, &k1);
    p.copies[0].src_byte_offset = 512;
    ro_pack_reuse::build_key(p, &k2);
    CHECK(k1 != k2);
    p.copies[0].src_byte_offset = 256;
    p.copies[0].dst_buffer_id = 99;  // the slice is not part of the identity
    p.copies[0].dst_byte_offset = 4096;
    ro_pack_reuse::build_key(p, &k2);
    CHECK(k1 == k2);
}

// WriteTracker fast paths: flat-ID + high-ID (>= 65536) tables, ID reuse generation check,
// >4 writable entries overflow, >8 dynamic offsets overflow, and same-group dynamic-offset rebind.
void test_tracker_fast_paths() {
    WriteTracker t;
    CommandEncoder init = prelude();
    constexpr uint32_t kHighBuf = 0x100000u;      // >= kFlatIdLimit (overflow map)
    constexpr uint32_t kBoundaryBuf = 65536u;     // exact kFlatIdLimit boundary
    constexpr uint32_t kHighLayout = 0x100010u;
    constexpr uint32_t kHighGroup = 0x100011u;
    constexpr uint32_t kHighPipeLayout = 0x100012u;
    constexpr uint32_t kHighPipe = 0x100013u;
    constexpr uint32_t kReuseGroup = 50u;
    constexpr uint32_t kOverflowLayout = 51u;
    constexpr uint32_t kOverflowGroup = 52u;
    constexpr uint32_t kDyn10Layout = 53u;
    constexpr uint32_t kDyn10Group = 54u;

    init.create_buffer(kHighBuf, GpuBufferUsage::Storage, 1u << 16);
    init.create_buffer(kBoundaryBuf, GpuBufferUsage::Storage, 1u << 16);
    create_rw_layout(init, kHighLayout);
    create_group(init, kHighGroup, kHighLayout, {buffer_entry(0, kHighBuf, 8192, 4096)});
    {
        GpuCreatePipelineLayoutPayload pl{};
        pl.id = kHighPipeLayout;
        pl.bind_group_layout_count = 1;
        init.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &kHighLayout, sizeof(uint32_t));
        GpuCreateComputePipeline2Payload cp{};
        cp.id = kHighPipe;
        cp.pipeline_layout_id = kHighPipeLayout;
        init.emit_packet(GpuOpcode::CreateComputePipeline2, &cp, sizeof(cp));
    }
    create_group(init, kReuseGroup, kRwLayout, {buffer_entry(0, kSrc, 0, 4096)});
    // Layout with 6 writable storage bindings (>4 inline capacity).
    {
        GpuBindGroupLayoutEntry entries[6] = {};
        for (uint32_t i = 0; i < 6; ++i) {
            entries[i].binding = i;
            entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[i].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
        }
        GpuCreateBindGroupLayoutPayload l{};
        l.id = kOverflowLayout;
        l.entry_count = 6;
        init.emit_packet(GpuOpcode::CreateBindGroupLayout, &l, sizeof(l), entries, sizeof(entries));
        std::vector<GpuBindGroupEntry2> bg;
        for (uint32_t i = 0; i < 6; ++i) {
            bg.push_back(buffer_entry(i, kSrc, uint64_t{i} * 4096u, 256));
        }
        create_group(init, kOverflowGroup, kOverflowLayout, std::move(bg));
    }
    // Layout with 10 dynamic writable storage bindings (>8 inline offset capacity).
    {
        GpuBindGroupLayoutEntry entries[10] = {};
        for (uint32_t i = 0; i < 10; ++i) {
            entries[i].binding = i;
            entries[i].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entries[i].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
            entries[i].flags = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
        }
        GpuCreateBindGroupLayoutPayload l{};
        l.id = kDyn10Layout;
        l.entry_count = 10;
        init.emit_packet(GpuOpcode::CreateBindGroupLayout, &l, sizeof(l), entries, sizeof(entries));
        std::vector<GpuBindGroupEntry2> bg;
        for (uint32_t i = 0; i < 10; ++i) {
            bg.push_back(buffer_entry(i, kSrc, 0, 256));
        }
        create_group(init, kDyn10Group, kDyn10Layout, std::move(bg));
    }
    feed(t, init);

    // High-ID (>= 65536) buffer, layout, bind group, pipeline layout, and managed-buffer checks.
    const uint64_t s0 = t.seq();
    CommandEncoder hi;
    write(hi, kBoundaryBuf, 4096, 32);
    hi.set_compute_pipeline(kHighPipe);
    set_group(hi, 0, kHighGroup);
    set_group(hi, 1, kRwGroup);  // ignored by 1-group kHighPipe
    hi.dispatch_compute(1);
    feed(t, hi);
    CHECK(!t.unchanged_since(kBoundaryBuf, 4096, 32, s0));
    CHECK(t.unchanged_since(kBoundaryBuf, 0, 4096, s0));
    CHECK(!t.unchanged_since(kHighBuf, 8192, 4096, s0));
    CHECK(t.unchanged_since(kHighBuf, 0, 4096, s0));
    CHECK(t.unchanged_since(kSrc, 64u << 10, 4096, s0));

    // Managed high-ID buffer skipped inside segment, written outside segment.
    t.note_managed(kHighBuf);
    const uint64_t s_seg = t.seq();
    t.set_in_segment(true);
    CommandEncoder seg_disp;
    set_group(seg_disp, 0, kHighGroup);
    seg_disp.dispatch_compute(1);
    feed(t, seg_disp);
    t.set_in_segment(false);
    CHECK(t.unchanged_since(kHighBuf, 8192, 4096, s_seg));
    CommandEncoder nonseg_disp;
    set_group(nonseg_disp, 0, kHighGroup);
    nonseg_disp.dispatch_compute(1);
    feed(t, nonseg_disp);
    CHECK(!t.unchanged_since(kHighBuf, 8192, 4096, s_seg));

    // ID reuse after DestroyResource: same group ID recreated with different writable buffer
    // must bypass the same-group fast path via generation check.
    const uint64_t s1 = t.seq();
    CommandEncoder r1;
    set_group(r1, 0, kReuseGroup);
    r1.dispatch_compute(1);
    feed(t, r1);
    CHECK(!t.unchanged_since(kSrc, 0, 4096, s1));
    CHECK(t.unchanged_since(kOther, 0, 4096, s1));

    const uint64_t s2 = t.seq();
    CommandEncoder r2;
    r2.destroy_resource(kReuseGroup);
    create_group(r2, kReuseGroup, kRwLayout, {buffer_entry(0, kOther, 0, 4096)});
    set_group(r2, 0, kReuseGroup);
    r2.dispatch_compute(1);
    feed(t, r2);
    CHECK(t.unchanged_since(kSrc, 0, 4096, s2));
    CHECK(!t.unchanged_since(kOther, 0, 4096, s2));

    // >4 writable entries overflow (inline 4 + overflow 2), then rebind smaller group.
    const uint64_t s3 = t.seq();
    CommandEncoder ov;
    set_group(ov, 0, kOverflowGroup);
    ov.dispatch_compute(1);
    feed(t, ov);
    for (uint32_t i = 0; i < 6; ++i) {
        CHECK(!t.unchanged_since(kSrc, uint64_t{i} * 4096u, 256, s3));
    }
    CHECK(t.unchanged_since(kSrc, 6u * 4096u, 256, s3));

    const uint64_t s4 = t.seq();
    CommandEncoder shrink;
    set_group(shrink, 0, kReuseGroup);  // only writes kOther; overflow entries must be cleared
    shrink.dispatch_compute(1);
    feed(t, shrink);
    CHECK(!t.unchanged_since(kOther, 0, 4096, s4));
    CHECK(t.unchanged_since(kSrc, 4u * 4096u, 256, s4));
    CHECK(t.unchanged_since(kSrc, 5u * 4096u, 256, s4));

    // >8 dynamic offsets overflow + repeated SetBindGroup2 with same bind_group_id and new offsets.
    const uint64_t s5 = t.seq();
    CommandEncoder d1;
    std::vector<uint32_t> off1;
    for (uint32_t i = 0; i < 10; ++i) {
        off1.push_back((10u + i) * 4096u);
    }
    set_group(d1, 0, kDyn10Group, off1);
    d1.dispatch_compute(1);
    feed(t, d1);
    for (uint32_t i = 0; i < 10; ++i) {
        CHECK(!t.unchanged_since(kSrc, uint64_t{10u + i} * 4096u, 256, s5));
    }
    CHECK(t.unchanged_since(kSrc, 20u * 4096u, 256, s5));

    const uint64_t s6 = t.seq();
    CommandEncoder d2;
    std::vector<uint32_t> off2;
    for (uint32_t i = 0; i < 10; ++i) {
        off2.push_back((25u + i) * 4096u);
    }
    set_group(d2, 0, kDyn10Group, off2);  // exact same group ID, updated dynamic offsets
    d2.dispatch_compute(1);
    feed(t, d2);
    for (uint32_t i = 0; i < 10; ++i) {
        CHECK(t.unchanged_since(kSrc, uint64_t{10u + i} * 4096u, 256, s6));
        CHECK(!t.unchanged_since(kSrc, uint64_t{25u + i} * 4096u, 256, s6));
    }

    // Binding a destroyed (now unknown) group ID on the same slot must invalidate all on dispatch.
    const uint64_t s7 = t.seq();
    CommandEncoder destroyed;
    destroyed.destroy_resource(kDyn10Group);
    set_group(destroyed, 0, kDyn10Group);
    destroyed.dispatch_compute(1);
    feed(t, destroyed);
    CHECK(!t.unchanged_since(kBoundaryBuf, 0, 4, s7));
}

// Layout stats with >8 copies (exercises LayoutRecord::overflow_src in Store::note_layout).
void test_layout_stats_overflow() {
    Store store(64u << 10, 1, 64);
    auto new_slab = []() { return kSlab; };
    ro_pack::PackPlan p;
    p.total_bytes = 2048;
    p.header_words = {10, 0, 0, 0};
    for (uint32_t i = 0; i < 10; ++i) {
        ro_pack::CopyOp op{};
        op.src_buffer_id = kSrc;
        op.src_byte_offset = 256u * i;
        op.word_offset = 16u + 16u * i;
        op.word_len = 16;
        p.copies.push_back(op);
    }
    std::vector<uint32_t> k;
    Placement pl{};
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 1, new_slab, &pl));
    CHECK(store.stats().layout_matches == 0);

    // Mutate copy 9 (in overflow_src): offset change only.
    p.copies[9].src_byte_offset += 4096;
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 2, new_slab, &pl) && !pl.hit);
    CHECK(store.stats().layout_matches == 1 && store.stats().layout_copies == 10 &&
          store.stats().layout_copies_offset == 1 && store.stats().layout_one_copy == 1 &&
          store.stats().layout_changed_bytes == 64);

    // Mutate copy 8 (in overflow_src): buffer change.
    p.copies[8].src_buffer_id = kOther;
    ro_pack_reuse::build_key(p, &k);
    CHECK(store.place(k, p.total_bytes, 3, new_slab, &pl));
    CHECK(store.stats().layout_matches == 2 && store.stats().layout_copies_buffer == 1 &&
          store.stats().layout_one_copy == 2);
}

// Concurrent Store placement & stats reads serialized via Store::mutex().
void test_store_concurrent_mutex() {
    constexpr uint64_t kTestSlabBytes = 64u << 10;
    Store store(kTestSlabBytes, 4, 256);
    std::atomic<uint32_t> next_slab{kSlab};
    std::atomic<uint64_t> placed_ok{0};
    std::atomic<uint64_t> stats_reads{0};

    constexpr uint32_t kThreads = 4;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            ro_pack::PackPlan p;
            p.total_bytes = 1024;
            p.header_words = {4, 16};
            ro_pack::CopyOp op{};
            op.src_buffer_id = kSrc;
            op.word_offset = 4;
            op.word_len = 16;
            p.copies.push_back(op);
            std::vector<uint32_t> key;
            for (uint32_t iter = 0; iter < 64; ++iter) {
                const uint64_t present = 1u + (iter / 16u);
                // Half shared keys across threads, half thread-local keys.
                p.copies[0].src_byte_offset = (iter % 2u == 0u ? (iter % 8u) : (100u + tid * 8u + (iter % 8u))) * 256u;
                ro_pack_reuse::build_key(p, &key);
                Placement pl{};
                {
                    std::lock_guard<std::mutex> lock(store.mutex());
                    if (store.place(key, p.total_bytes, present,
                                    [&]() { return next_slab.fetch_add(1u, std::memory_order_relaxed); }, &pl)) {
                        placed_ok.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                if (iter % 4u == 0u) {
                    std::lock_guard<std::mutex> lock(store.mutex());
                    const ro_pack_reuse::StoreStats st = store.stats();
                    if (st.slabs > 0) {
                        stats_reads.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (std::thread& th : workers) {
        th.join();
    }
    CHECK(placed_ok.load() == kThreads * 64u);
    CHECK(stats_reads.load() > 0);
    std::lock_guard<std::mutex> lock(store.mutex());
    const ro_pack_reuse::StoreStats st = store.stats();
    CHECK(st.hits > 0 && st.inserts > 0);
    CHECK(st.live_bytes + store.free_bytes() == st.slabs * kTestSlabBytes);
}

GpuBeginRenderPassPayload make_rp_payload(uint32_t color_tex, GpuLoadOp load_op, uint32_t ds_tex = 0,
                                          GpuLoadOp ds_load_op = GpuLoadOp::Load, bool ds_ro = false) {
    GpuBeginRenderPassPayload p{};
    p.color_count = 1;
    p.color[0].texture_id = color_tex;
    p.color[0].load_op = static_cast<uint8_t>(load_op);
    p.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    p.color[0].view.format = 1;
    p.color[0].view.dimension = 2;
    p.color[0].view.mip_level_count = 1;
    p.color[0].view.array_layer_count = 1;
    if (ds_tex != 0) {
        p.depth_stencil.texture_id = ds_tex;
        p.depth_stencil.depth_load_op = static_cast<uint8_t>(ds_ro ? GpuLoadOp::Undefined : ds_load_op);
        p.depth_stencil.depth_store_op = static_cast<uint8_t>(ds_ro ? GpuStoreOp::Undefined : GpuStoreOp::Store);
        p.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Undefined);
        p.depth_stencil.stencil_store_op = static_cast<uint8_t>(GpuStoreOp::Undefined);
        p.depth_stencil.depth_read_only = ds_ro ? 1u : 0u;
        p.depth_stencil.view.format = 2;
        p.depth_stencil.view.dimension = 2;
        p.depth_stencil.view.mip_level_count = 1;
        p.depth_stencil.view.array_layer_count = 1;
    }
    return p;
}

struct StreamOpcodeSummary {
    uint32_t begin_rp = 0;
    uint32_t end_rp = 0;
    uint32_t draws = 0;
    uint32_t dispatches = 0;
    uint32_t create_bg2 = 0;
    uint32_t dispatches_in_rp = 0;
    uint32_t balanced_errors = 0;
    bool open_at_end = false;
};

StreamOpcodeSummary summarize_stream(const std::vector<uint8_t>& bytes) {
    StreamOpcodeSummary s{};
    bool in_rp = false;
    size_t at = 0;
    while (bytes.size() - at >= sizeof(GpuPacketHeader)) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes.data() + at, sizeof(h));
        if (h.payload_bytes > bytes.size() - at - sizeof(h)) {
            ++s.balanced_errors;
            break;
        }
        switch (static_cast<GpuOpcode>(h.opcode)) {
        case GpuOpcode::BeginRenderPass:
            if (in_rp) {
                ++s.balanced_errors;
            }
            in_rp = true;
            ++s.begin_rp;
            break;
        case GpuOpcode::EndRenderPass:
            if (!in_rp) {
                ++s.balanced_errors;
            }
            in_rp = false;
            ++s.end_rp;
            break;
        case GpuOpcode::Draw:
        case GpuOpcode::DrawIndexed:
        case GpuOpcode::DrawIndirect:
        case GpuOpcode::DrawIndexedIndirect:
            if (!in_rp) {
                ++s.balanced_errors;
            }
            ++s.draws;
            break;
        case GpuOpcode::DispatchCompute:
        case GpuOpcode::DispatchIndirect:
            ++s.dispatches;
            if (in_rp) {
                ++s.dispatches_in_rp;
            }
            break;
        case GpuOpcode::CreateBindGroup2:
            ++s.create_bg2;
            break;
        default:
            break;
        }
        at += sizeof(h) + h.payload_bytes;
    }
    s.open_at_end = in_rp;
    return s;
}

// Same-target render-pass split elision on Send::None vs Send::All / Send::Part and chained splits.
void test_split_elision_hit_and_miss() {
    SubmitState st;
    setup(st);

    const Placement place{kSlab, 0, 16384, 1, false};
    const ro_pack::PackPlan plan = three_copies(kSrc, 128u << 10);
    auto build_split_list = [&](bool include_mid_create_bg, uint32_t extra_chained_draws) {
        ListStream l;
        const size_t rp1_begin = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Clear, 101, GpuLoadOp::Clear));
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});

        size_t prev_begin = rp1_begin;
        for (uint32_t step = 0; step < 1u + extra_chained_draws; ++step) {
            const size_t split_end_begin = l.enc.size();
            l.enc.emit_empty(GpuOpcode::EndRenderPass);
            const size_t split_end_end = l.enc.size();

            const size_t seg_begin = l.enc.size();
            write(l.enc, kRing, 0, 32);
            l.enc.set_compute_pipeline(kPipe1);
            set_group(l.enc, 0, kCopyGroup, {0});
            l.enc.dispatch_compute(1);
            const size_t header_end = l.enc.size();
            ro_pack::PackPlan p = plan;
            for (ro_pack::CopyOp& op : p.copies) {
                op.dst_byte_offset = place.offset + uint64_t{op.word_offset} * 4u;
            }
            CopyParamsCache cache;
            std::vector<std::pair<size_t, size_t>> ranges;
            uint32_t next = 256;
            cache.emit_batch(
                l.enc,
                [&](uint32_t) {
                    next += 256;
                    return next;
                },
                kPipe1, kRing, 256, p.copies, [](const ro_pack::CopyOp&) { return kCopyGroup; }, &ranges);
            const size_t seg_idx = l.segs.segs.size();
            l.segs.add(seg_begin, header_end, l.enc.size(), place, p, ranges);

            if (include_mid_create_bg) {
                create_group(l.enc, 200u + step, kRwLayout, {buffer_entry(1, kOther, 0, 64)});
            }

            const size_t reopen_begin = l.enc.size();
            l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load, 101, GpuLoadOp::Load));
            const size_t reopen_end = l.enc.size();
            CHECK(l.segs.attach_render_pass_split(seg_idx, l.enc.data(), l.enc.size(), prev_begin, split_end_begin,
                                                  split_end_end, reopen_begin, reopen_end));
            if (include_mid_create_bg) {
                set_group(l.enc, 0, 200u + step);
            }
            l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
            prev_begin = reopen_begin;
        }
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        return l;
    };

    const ListStream list = build_split_list(/*include_mid_create_bg=*/true, /*extra_chained_draws=*/0);
    // Submit 1 (Send::All miss): EndRenderPass, segment copies, CreateBindGroup2, and BeginRenderPass all go out.
    const StreamOpcodeSummary s_miss = summarize_stream(submit(st, list));
    CHECK(s_miss.begin_rp == 2 && s_miss.end_rp == 2 && s_miss.draws == 2 && s_miss.dispatches == 4 &&
          s_miss.create_bg2 == 1 && s_miss.dispatches_in_rp == 0 && s_miss.balanced_errors == 0 &&
          !s_miss.open_at_end);
    CHECK(st.stats().splits_elided == 0);

    // Submit 2 (Send::None hit): EndRenderPass, segment copies, AND BeginRenderPass are elided;
    // the intervening CreateBindGroup2 between seg.end and reopen_begin is STILL emitted.
    const StreamOpcodeSummary s_hit = summarize_stream(submit(st, list));
    CHECK(s_hit.begin_rp == 1 && s_hit.end_rp == 1 && s_hit.draws == 2 && s_hit.dispatches == 0 &&
          s_hit.create_bg2 == 1 && s_hit.dispatches_in_rp == 0 && s_hit.balanced_errors == 0 &&
          !s_hit.open_at_end);
    CHECK(st.stats().splits_elided == 1);

    // Mutate one source range -> Send::Part partial send: MUST keep EndRenderPass + partial copies + BeginRenderPass.
    CommandEncoder w;
    write(w, kSrc, (128u << 10) + 16u, 4u);
    st.note_stream(w.data(), w.size());
    const StreamOpcodeSummary s_part = summarize_stream(submit(st, list));
    CHECK(s_part.begin_rp == 2 && s_part.end_rp == 2 && s_part.draws == 2 && s_part.dispatches == 1 &&
          s_part.dispatches_in_rp == 0 && s_part.balanced_errors == 0 && !s_part.open_at_end);
    CHECK(st.stats().partial == 1 && st.stats().splits_elided == 1);

    // Chained splits: 3 draws separated by 2 cached ro_pack segments -> collapses into 1 render pass!
    const ListStream chained = build_split_list(/*include_mid_create_bg=*/true, /*extra_chained_draws=*/1);
    const StreamOpcodeSummary s_chain = summarize_stream(submit(st, chained));
    CHECK(s_chain.begin_rp == 1 && s_chain.end_rp == 1 && s_chain.draws == 3 && s_chain.dispatches == 0 &&
          s_chain.create_bg2 == 2 && s_chain.dispatches_in_rp == 0 && s_chain.balanced_errors == 0 &&
          !s_chain.open_at_end);
    CHECK(st.stats().splits_elided == 3);
}

// Safety bailouts: Nop'd reopen (empty_pass_elision), Clear loadOp, forbidden intervening packet,
// WriteBuffer between split_end and seg.begin, and mismatched targets must NEVER elide the split.
void test_split_elision_safety_bailouts() {
    SubmitState st;
    setup(st);
    const Placement place{kSlab, 0, 4096, 1, false};
    ro_pack::PackPlan plan;
    plan.total_bytes = place.size;
    ro_pack::CopyOp op{};
    op.src_buffer_id = kSrc;
    op.src_byte_offset = 128u << 10;
    op.word_len = 64;
    plan.copies.push_back(op);

    // Warm the slice so subsequent submits decide Send::None.
    CHECK(submit(st, list_stream(place, 128u << 10)).size() > 0);

    // 1) Reopen Nop'd by empty_pass_elision after attach -> EndRenderPass MUST stay so pass 1 closes!
    {
        ListStream l;
        const size_t rp1 = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        const size_t end_b = l.enc.size();
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        const size_t end_e = l.enc.size();
        const size_t seg_b = l.enc.size();
        l.enc.set_compute_pipeline(kPipe1);
        set_group(l.enc, 0, kCopyGroup);
        l.enc.dispatch_compute(1);
        l.segs.add(seg_b, l.enc.size(), place, plan);
        const size_t reopen_b = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        const size_t reopen_e = l.enc.size();
        CHECK(l.segs.attach_render_pass_split(0, l.enc.data(), l.enc.size(), rp1, end_b, end_e, reopen_b, reopen_e));
        // Simulate empty_pass_elision eliding the drawless reopened pass (no EndRenderPass emitted for pass 2).
        CHECK(empty_pass_elision::try_elide(l.enc, reopen_b));

        const StreamOpcodeSummary s = summarize_stream(submit(st, l));
        CHECK(s.begin_rp == 1 && s.end_rp == 1 && s.draws == 1 && s.dispatches == 0 && s.balanced_errors == 0 &&
              !s.open_at_end);
        CHECK(st.stats().splits_elided == 0);
    }

    // 2) Reopen with loadOp == Clear (color or depth) -> rejected at attach AND submit time.
    for (const bool clear_depth : {false, true}) {
        ListStream l;
        const size_t rp1 = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load, 101, GpuLoadOp::Load));
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        const size_t end_b = l.enc.size();
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        const size_t end_e = l.enc.size();
        const size_t seg_b = l.enc.size();
        l.enc.dispatch_compute(1);
        l.segs.add(seg_b, l.enc.size(), place, plan);
        const size_t reopen_b = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass,
                       make_rp_payload(100, clear_depth ? GpuLoadOp::Load : GpuLoadOp::Clear, 101,
                                       clear_depth ? GpuLoadOp::Clear : GpuLoadOp::Load));
        const size_t reopen_e = l.enc.size();
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        CHECK(!l.segs.attach_render_pass_split(0, l.enc.data(), l.enc.size(), rp1, end_b, end_e, reopen_b, reopen_e));
        // Even if forced on Segment, submit-time check rejects Clear loadOp.
        l.segs.segs[0].split_end_begin = end_b;
        l.segs.segs[0].split_end_end = end_e;
        l.segs.segs[0].reopen_begin = reopen_b;
        l.segs.segs[0].reopen_end = reopen_e;
        const StreamOpcodeSummary s = summarize_stream(submit(st, l));
        CHECK(s.begin_rp == 2 && s.end_rp == 2 && s.balanced_errors == 0 && !s.open_at_end);
        CHECK(st.stats().splits_elided == 0);
    }

    // 3) Intervening pass-forbidden packet (CopyBuffer or DispatchCompute) between seg.end and reopen_begin.
    for (const bool use_copy : {true, false}) {
        ListStream l;
        const size_t rp1 = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        const size_t end_b = l.enc.size();
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        const size_t end_e = l.enc.size();
        const size_t seg_b = l.enc.size();
        l.enc.dispatch_compute(1);
        l.segs.add(seg_b, l.enc.size(), place, plan);
        if (use_copy) {
            const GpuCopyBufferPayload cp{kOther, kSrc, 0, 0, 64};
            l.enc.emit_packet(kGpuOpcodeCopyBuffer, &cp, sizeof(cp));
        } else {
            l.enc.dispatch_compute(1);
        }
        const size_t reopen_b = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        const size_t reopen_e = l.enc.size();
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        CHECK(!l.segs.attach_render_pass_split(0, l.enc.data(), l.enc.size(), rp1, end_b, end_e, reopen_b, reopen_e));
        l.segs.segs[0].split_end_begin = end_b;
        l.segs.segs[0].split_end_end = end_e;
        l.segs.segs[0].reopen_begin = reopen_b;
        l.segs.segs[0].reopen_end = reopen_e;
        const StreamOpcodeSummary s = summarize_stream(submit(st, l));
        CHECK(s.begin_rp == 2 && s.end_rp == 2 && s.dispatches_in_rp == 0 && s.balanced_errors == 0);
        CHECK(st.stats().splits_elided == 0);
    }

    // 4) WriteBuffer between split_end_end and seg.begin must NOT elide (WriteTracker must see it before decide).
    {
        ListStream l;
        const size_t rp1 = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        const size_t end_b = l.enc.size();
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        const size_t end_e = l.enc.size();
        write(l.enc, kSrc, 128u << 10, 16u);  // writes the segment's source!
        const size_t seg_b = l.enc.size();
        l.enc.set_compute_pipeline(kPipe1);
        set_group(l.enc, 0, kCopyGroup);
        l.enc.dispatch_compute(1);
        l.segs.add(seg_b, l.enc.size(), place, plan);
        const size_t reopen_b = l.enc.size();
        l.enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load));
        const size_t reopen_e = l.enc.size();
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{3, 1, 0, 0});
        l.enc.emit_empty(GpuOpcode::EndRenderPass);
        CHECK(!l.segs.attach_render_pass_split(0, l.enc.data(), l.enc.size(), rp1, end_b, end_e, reopen_b, reopen_e));
        l.segs.segs[0].split_end_begin = end_b;
        l.segs.segs[0].split_end_end = end_e;
        l.segs.segs[0].reopen_begin = reopen_b;
        l.segs.segs[0].reopen_end = reopen_e;
        const StreamOpcodeSummary s = summarize_stream(submit(st, l));
        // Because the WriteBuffer went out before decide(), the segment was invalidated and re-sent!
        CHECK(s.begin_rp == 2 && s.end_rp == 2 && s.dispatches == 1 && s.dispatches_in_rp == 0);
        CHECK(st.stats().splits_elided == 0);
    }

    // 5) Different targets (color texture ID or depth read-only mismatch) -> attach rejected.
    {
        CommandEncoder enc;
        const size_t rp1 = enc.size();
        enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load, 101, GpuLoadOp::Load, false));
        const size_t rp2 = enc.size();
        enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(102, GpuLoadOp::Load, 101, GpuLoadOp::Load, false));
        const size_t rp3 = enc.size();
        enc.emit_pod(GpuOpcode::BeginRenderPass, make_rp_payload(100, GpuLoadOp::Load, 101, GpuLoadOp::Load, true));
        CHECK(!ro_pack_reuse::same_render_pass_targets_and_loads_only(enc.data(), enc.size(), rp1, rp2));
        CHECK(!ro_pack_reuse::same_render_pass_targets_and_loads_only(enc.data(), enc.size(), rp1, rp3));
    }
}

// End-to-end CommandListBridge graphics test:
// - 2 draws in the same render pass with identical ro_pack -> 2nd draw hits Send::None and elides the split (1 RP total).
// - OMSetRenderTargets target switch between Draw 1 and Draw 2 -> 2 render passes ARE emitted.
void test_split_elision_command_list_bridge_e2e() {
    namespace d3d = playgta6::gpu::d3d12_state;
    struct ReuseGuard {
        bool prev;
        ReuseGuard() : prev(ro_pack_reuse::enabled()) { ro_pack_reuse::set_enabled(true); }
        ~ReuseGuard() { ro_pack_reuse::set_enabled(prev); }
    } guard;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    auto next_id = std::make_shared<std::atomic<uint32_t>>(5000u);
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1u); };
    opts.ro_pack_pool.initial_slab_bytes = 4096;
    opts.ro_pack_pool.max_slab_bytes = 8192;
    opts.ro_pack_pool.max_slabs = 2;
    opts.ro_pack_pool.max_total_bytes = 16384;
    bridge::StateBridgeDevice device(heaps, opts, &states);

    d3d::DescriptorHeap* rtv_heap = nullptr;
    {
        d3d::DescriptorHeapDesc hd{};
        hd.type = d3d::DescriptorHeapType::Rtv;
        hd.num_descriptors = 4;
        CHECK(heaps.create_heap(hd, &rtv_heap) == d3d::Status::Ok);
    }

    constexpr uint32_t kRt0 = 1001;
    constexpr uint32_t kRt1 = 1002;
    constexpr uint32_t kSrvBuf = 1003;
    constexpr uint64_t kSrvVa = 0x500000ull;
    device.register_texture(
        kRt0, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_texture(
        kRt1, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_buffer(kSrvBuf, kSrvVa, 256u);

    d3d::ViewDesc rtv_desc{};
    rtv_desc.format = 87;  // B8G8R8A8_UNORM
    rtv_desc.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_render_target_view(kRt0, &rtv_desc, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kRt1, &rtv_desc, rtv_heap->cpu_handle(1)) == d3d::Status::Ok);

    constexpr uint64_t kVs = 0xAA10ull;
    constexpr uint64_t kPs = 0xBB20ull;
    device.register_shader_module(kVs, 2001);
    device.register_shader_module(kPs, 2002);

    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::Cbv;
    rp.shader_register = 0;
    rp.register_space = 0;
    d3d::RootSignatureDesc rs_desc{};
    rs_desc.parameters.push_back(rp);
    d3d::RootSignature root_sig;
    CHECK(d3d::RootSignature::build(rs_desc, &root_sig).ok());

    bridge::PipelineLayoutDesc pl{};
    pl.groups.resize(1);
    pl.ro_pack = true;
    pl.ro_pack_visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
    bridge::LayoutBinding lb{};
    lb.entry.binding = 0;
    lb.entry.visibility = pl.ro_pack_visibility;
    lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    lb.join.binding = 0;
    lb.join.register_class = d3d::DescriptorRangeType::Cbv;
    lb.join.shader_register = 0;
    lb.join.register_space = 0;
    pl.ro_pack_entries.push_back(lb);
    device.register_pipeline_layout(kVs, kPs, pl);

    pso::D3D12GraphicsPsoDesc gdesc{};
    gdesc.vs = kVs;
    gdesc.ps = kPs;
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    auto pso_state = device.create_graphics_pipeline_state(gdesc, &root_sig);
    CHECK(pso_state != nullptr && pso_state->diagnostics() == 0);

    SubmitState submit_state;
    {
        CommandEncoder init;
        init.create_buffer(kSrvBuf, GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst, 256u);
        submit_state.note_stream(init.data(), init.size());
    }
    auto submit_list = [&](const CommandEncoder& enc, const Segments& segs) {
        std::vector<uint8_t> out;
        ro_pack_reuse::emit_with_segments(submit_state, enc.data(), enc.size(), segs, [&](const uint8_t* p, size_t n) {
            submit_state.note_stream(p, n);
            out.insert(out.end(), p, p + n);
        });
        return out;
    };

    // Case A: 2 draws in the same render pass with identical ro_pack -> 2nd draw hits Send::None and elides the split!
    {
        CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        list.SetGraphicsRootSignature(&root_sig);
        list.SetGraphicsRootConstantBufferView(0, kSrvVa);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        list.SetPipelineState(pso_state.get());
        list.DrawInstanced(3, 1, 0, 0);
        list.DrawInstanced(3, 1, 0, 0);
        list.Close();

        CHECK(list.ro_pack_segments().segs.size() == 2u);
        CHECK(list.ro_pack_segments().segs[1].reopen_end > list.ro_pack_segments().segs[1].reopen_begin);

        const StreamOpcodeSummary s = summarize_stream(submit_list(enc, list.ro_pack_segments()));
        CHECK(s.begin_rp == 1 && s.end_rp == 1 && s.draws == 2 && s.dispatches_in_rp == 0 && s.balanced_errors == 0 &&
              !s.open_at_end);
        CHECK(submit_state.stats().splits_elided == 1);
    }

    // Case B: OMSetRenderTargets changes target from RT0 to RT1 between Draw 1 and Draw 2 -> MUST emit 2 render passes!
    {
        CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        const d3d::CpuDescriptorHandle rtv1 = rtv_heap->cpu_handle(1);
        list.SetGraphicsRootSignature(&root_sig);
        list.SetGraphicsRootConstantBufferView(0, kSrvVa);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        list.SetPipelineState(pso_state.get());
        list.DrawInstanced(3, 1, 0, 0);
        list.OMSetRenderTargets(1, &rtv1, false, nullptr);
        list.DrawInstanced(3, 1, 0, 0);
        list.Close();

        CHECK(list.ro_pack_segments().segs.size() == 2u);
        CHECK(list.ro_pack_segments().segs[1].reopen_end == 0u);  // targets changed: split NOT attached

        const uint64_t elided_before = submit_state.stats().splits_elided;
        const StreamOpcodeSummary s = summarize_stream(submit_list(enc, list.ro_pack_segments()));
        CHECK(s.begin_rp == 2 && s.end_rp == 2 && s.draws == 2 && s.dispatches == 0 && s.dispatches_in_rp == 0 &&
              s.balanced_errors == 0 && !s.open_at_end);
        CHECK(submit_state.stats().splits_elided == elided_before);
    }

    // Case C: ClearRenderTargetView + 2 draws with identical ro_pack + ResourceBarrier on kSrvBuf
    // (bound in Draw 1) -> Draw 1 & Draw 2 merge into the Clear pass (1 RP), then the barrier closes
    // it because pass_resources_ was preserved across the elided split, and Draw 3 opens RP 2!
    {
        CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        const float clear_rgba[4] = {0.1f, 0.2f, 0.3f, 1.0f};
        list.SetGraphicsRootSignature(&root_sig);
        list.SetGraphicsRootConstantBufferView(0, kSrvVa);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);
        list.ClearRenderTargetView(rtv0, clear_rgba, 0, nullptr);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        list.SetPipelineState(pso_state.get());
        list.DrawInstanced(3, 1, 0, 0);
        list.DrawInstanced(3, 1, 0, 0);
        d3d::ResourceBarrier bar{};
        bar.type = d3d::ResourceBarrierType::Transition;
        bar.resource_id = kRt0;
        bar.state_before = d3d::ResourceStates::RenderTarget;
        bar.state_after = d3d::ResourceStates::PixelShaderResource;
        list.ResourceBarrier(1, &bar);
        list.DrawInstanced(3, 1, 0, 0);
        list.Close();

        const uint64_t elided_before = submit_state.stats().splits_elided;
        const StreamOpcodeSummary s = summarize_stream(submit_list(enc, list.ro_pack_segments()));
        CHECK(s.begin_rp == 2 && s.end_rp == 2 && s.draws == 3 && s.dispatches == 0 && s.dispatches_in_rp == 0 &&
              s.balanced_errors == 0 && !s.open_at_end);
        CHECK(submit_state.stats().splits_elided == elided_before + 1u);
    }
}

// Regression test: CopyBuffer packets inside a managed reuse segment must NOT mark the slab's
// 4 KiB page dirty and poison adjacent 256B-aligned slices (or unchanged copies during Send::Part),
// while an external CopyBuffer into the slab outside a segment MUST still invalidate it.
void test_copy_buffer_inside_segment_does_not_poison_adjacent_slices() {
    SubmitState st;
    setup(st);

    auto make_copy_packet_list = [](const Placement& place, uint64_t src_off0, uint64_t src_off1,
                                    bool split_segment) {
        ListStream l;
        l.enc.emit_pod(GpuOpcode::SetViewport, GpuSetViewportPayload{});
        const size_t begin = l.enc.size();
        write(l.enc, kRing, 0, 32);
        const GpuCopyBufferPayload hdr_copy{place.buffer_id, kRing, place.offset, 0, 32};
        l.enc.emit_packet(kGpuOpcodeCopyBuffer, &hdr_copy, sizeof(hdr_copy));
        const size_t header_end = l.enc.size();

        ro_pack::PackPlan plan;
        plan.total_bytes = place.size;
        plan.header_words = {8, 16, 24, 16};
        std::vector<std::pair<size_t, size_t>> ranges;
        const uint64_t offs[2] = {src_off0, src_off1};
        for (uint32_t i = 0; i < 2u; ++i) {
            ro_pack::CopyOp op{};
            op.src_buffer_id = kSrc;
            op.dst_buffer_id = place.buffer_id;
            op.src_byte_offset = offs[i];
            op.word_offset = 8u + 16u * i;
            op.word_len = 16u;
            op.dst_byte_offset = place.offset + uint64_t{op.word_offset} * 4u;
            plan.copies.push_back(op);
            const size_t cb_begin = l.enc.size();
            ro_pack::emit_copy_buffer(l.enc, op);
            ranges.emplace_back(cb_begin, l.enc.size());
        }
        if (split_segment) {
            l.segs.add(begin, header_end, l.enc.size(), place, plan, ranges);
        } else {
            l.segs.add(begin, l.enc.size(), place, plan);
        }
        l.enc.emit_pod(GpuOpcode::Draw, GpuDrawPayload{});
        return l;
    };

    // Two adjacent 256B-aligned slices sharing the same 4 KiB page (page 0 of kSlab).
    const Placement slice_a{kSlab, 0, 256, 1, false};
    const Placement slice_b{kSlab, 256, 256, 2, false};
    const ListStream la = make_copy_packet_list(slice_a, 128u << 10, 132u << 10, /*split_segment=*/true);
    const ListStream lb = make_copy_packet_list(slice_b, 140u << 10, 144u << 10, /*split_segment=*/true);
    const size_t seg_a = la.segs.segs[0].end - la.segs.segs[0].begin;
    const size_t seg_b = lb.segs.segs[0].end - lb.segs.segs[0].begin;

    // First builds go out in full.
    CHECK(submit(st, la).size() == la.enc.size());
    CHECK(submit(st, lb).size() == lb.enc.size());

    // Neither slice may have poisoned the other even though both live in 4 KiB page 0!
    CHECK(submit(st, la).size() == la.enc.size() - seg_a);
    CHECK(submit(st, lb).size() == lb.enc.size() - seg_b);
    CHECK(st.stats().skipped == 2u && st.stats().miss_slice == 0u && st.stats().copy_dest == 0u);

    // Partial update of slice_a (copy 1 moves): sends ONLY copy 1 via CopyBuffer, leaving slice_a's
    // header + copy 0 AND adjacent slice_b completely unpoisoned on the next submit.
    const ListStream la_moved = make_copy_packet_list(slice_a, 128u << 10, 160u << 10, /*split_segment=*/true);
    CHECK(submit(st, la_moved) == expected(la_moved, false, 2));
    CHECK(st.stats().partial == 1u && st.stats().header_skipped == 1u);
    CHECK(submit(st, la_moved) == expected(la_moved, false, 0));
    CHECK(submit(st, lb).size() == lb.enc.size() - seg_b);
    CHECK(st.stats().miss_slice == 0u && st.stats().copy_dest == 0u);

    // An external CopyBuffer writing kSlab OUTSIDE a segment MUST still invalidate slice_a.
    CommandEncoder ext;
    const GpuCopyBufferPayload ext_copy{kSlab, kOther, 0, 0, 32};
    ext.emit_packet(kGpuOpcodeCopyBuffer, &ext_copy, sizeof(ext_copy));
    st.note_stream(ext.data(), ext.size());
    CHECK(submit(st, la_moved).size() == la_moved.enc.size());
    CHECK(st.stats().miss_slice == 1u);
}

}  // namespace

int main() {
    test_store();
    test_store_fragmentation();
    test_store_presents();
    test_tracker_ranges();
    test_tracker_bindings();
    test_tracker_fast_paths();
    test_segments();
    test_cross_present();
    test_key();
    test_layout_stats();
    test_layout_stats_overflow();
    test_store_concurrent_mutex();
    test_per_copy();
    test_device_generation();
    test_split_elision_hit_and_miss();
    test_split_elision_safety_bailouts();
    test_split_elision_command_list_bridge_e2e();
    test_copy_buffer_inside_segment_does_not_poison_adjacent_slices();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ro_pack_reuse tests passed\n");
    return 0;
}
