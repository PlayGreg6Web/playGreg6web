#include "gpu/ring_byte_stats.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::ring_bytes {

void OpcodeCounters::note_stream(const uint8_t* bytes, size_t n) noexcept {
    if (bytes == nullptr) {
        return;
    }
    total_bytes_ += n;
    size_t off = 0;
    while (n - off >= sizeof(GpuPacketHeader)) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + off, sizeof(h));
        const size_t len = sizeof(GpuPacketHeader) + static_cast<size_t>(h.payload_bytes);
        if (len > n - off) {
            break;
        }
        OpTotals& t = ops_[h.opcode < kOpcodeSlots ? h.opcode : 0];
        ++t.packets;
        t.bytes += len;
        off += len;
    }
    if (off < n) {
        ops_[0].bytes += n - off;
    }
}

namespace {

struct Site {
    std::atomic<uint64_t> key{0};
    std::atomic<const char*> file{nullptr};
    std::atomic<uint32_t> line{0};
    std::atomic<uint16_t> opcode{0};
    std::atomic<uint64_t> packets{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> sampled_bytes{0};
    std::atomic<uint64_t> repeat_dst_bytes{0};
    std::atomic<uint64_t> repeat_content_bytes{0};
};

std::array<Site, kSiteSlots> g_sites;
std::atomic<uint32_t> g_sample_state{0};  // 0 off, 1 recording hashes, 2 recording and counting

struct DstKey {
    uint32_t id;
    uint32_t size;
    uint64_t offset;
    bool operator==(const DstKey& o) const noexcept { return id == o.id && size == o.size && offset == o.offset; }
};
struct DstKeyHash {
    size_t operator()(const DstKey& k) const noexcept {
        uint64_t x = (static_cast<uint64_t>(k.id) << 32 | k.size) ^ (k.offset * 0x9E3779B97F4A7C15ull);
        x ^= x >> 29;
        return static_cast<size_t>(x * 0xBF58476D1CE4E5B9ull);
    }
};

constexpr size_t kSampleMaxEntries = size_t{1} << 18;

std::mutex g_sample_mutex;
std::unordered_map<DstKey, uint64_t, DstKeyHash> g_last_by_dst;     // under g_sample_mutex
std::array<std::unordered_set<uint64_t>, kSiteSlots> g_site_contents;  // under g_sample_mutex
size_t g_site_content_entries = 0;                                  // under g_sample_mutex

uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ull;
    x ^= x >> 33;
    return x;
}

uint64_t hash_bytes(const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x84222325CBF29CE4ull ^ (n * 0x9E3779B97F4A7C15ull);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h = (h ^ mix64(w)) * 0x9E3779B97F4A7C15ull;
    }
    uint64_t tail = 0;
    if (i < n) {
        std::memcpy(&tail, p + i, n - i);
        h = (h ^ mix64(tail)) * 0x9E3779B97F4A7C15ull;
    }
    return mix64(h);
}

const char* basename_of(const char* path) noexcept {
    const char* base = path;
    for (const char* c = path; *c != '\0'; ++c) {
        if (*c == '/' || *c == '\\') {
            base = c + 1;
        }
    }
    return base;
}

Site* find_site(const std::source_location& loc, uint16_t opcode) noexcept {
    const uint64_t key =
        mix64(reinterpret_cast<uintptr_t>(loc.file_name()) ^ (static_cast<uint64_t>(loc.line()) << 40) ^
              (static_cast<uint64_t>(opcode) << 56)) |
        1u;
    size_t slot = static_cast<size_t>(key) & (kSiteSlots - 1);
    for (size_t probe = 0; probe < kSiteSlots; ++probe, slot = (slot + 1) & (kSiteSlots - 1)) {
        Site& s = g_sites[slot];
        uint64_t cur = s.key.load(std::memory_order_acquire);
        if (cur == key) {
            return &s;
        }
        if (cur == 0) {
            if (s.key.compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
                s.line.store(loc.line(), std::memory_order_relaxed);
                s.opcode.store(opcode, std::memory_order_relaxed);
                s.file.store(basename_of(loc.file_name()), std::memory_order_release);
                return &s;
            }
            if (cur == key) {
                return &s;
            }
        }
    }
    return nullptr;  // table full: the site is only in the per-opcode totals
}

void note_sample(Site& site, size_t slot, uint32_t state, uint32_t dst_id, uint64_t dst_offset, const void* data,
                 uint32_t data_bytes) noexcept {
    const uint64_t h = hash_bytes(data, data_bytes);
    bool repeat_dst = false;
    bool repeat_content = false;
    {
        std::lock_guard<std::mutex> lock(g_sample_mutex);
        const DstKey key{dst_id, data_bytes, dst_offset};
        auto it = g_last_by_dst.find(key);
        if (it != g_last_by_dst.end()) {
            repeat_dst = it->second == h;
            it->second = h;
        } else if (g_last_by_dst.size() < kSampleMaxEntries) {
            g_last_by_dst.emplace(key, h);
        }
        std::unordered_set<uint64_t>& contents = g_site_contents[slot];
        if (contents.count(h) != 0) {
            repeat_content = true;
        } else if (g_site_content_entries < kSampleMaxEntries) {
            contents.insert(h);
            ++g_site_content_entries;
        }
    }
    if (state != 2) {
        return;
    }
    site.sampled_bytes.fetch_add(data_bytes, std::memory_order_relaxed);
    if (repeat_dst) {
        site.repeat_dst_bytes.fetch_add(data_bytes, std::memory_order_relaxed);
    }
    if (repeat_content) {
        site.repeat_content_bytes.fetch_add(data_bytes, std::memory_order_relaxed);
    }
}

}  // namespace

void note_site(const std::source_location& loc, uint16_t opcode, uint32_t dst_id, uint64_t dst_offset,
               const void* data, uint32_t data_bytes) noexcept {
    Site* site = find_site(loc, opcode);
    if (site == nullptr) {
        return;
    }
    site->packets.fetch_add(1, std::memory_order_relaxed);
    site->bytes.fetch_add(data_bytes, std::memory_order_relaxed);
    const uint32_t state = g_sample_state.load(std::memory_order_relaxed);
    if (state != 0 && data != nullptr && data_bytes != 0) [[unlikely]] {
        note_sample(*site, static_cast<size_t>(site - g_sites.data()), state, dst_id, dst_offset, data, data_bytes);
    }
}

size_t snapshot_sites(std::array<SiteTotals, kSiteSlots>& out) noexcept {
    size_t n = 0;
    for (const Site& s : g_sites) {
        const char* file = s.file.load(std::memory_order_acquire);
        if (s.key.load(std::memory_order_acquire) == 0 || file == nullptr) {
            continue;
        }
        SiteTotals& t = out[n++];
        t.file = file;
        t.line = s.line.load(std::memory_order_relaxed);
        t.opcode = s.opcode.load(std::memory_order_relaxed);
        t.packets = s.packets.load(std::memory_order_relaxed);
        t.bytes = s.bytes.load(std::memory_order_relaxed);
        t.sampled_bytes = s.sampled_bytes.load(std::memory_order_relaxed);
        t.repeat_dst_bytes = s.repeat_dst_bytes.load(std::memory_order_relaxed);
        t.repeat_content_bytes = s.repeat_content_bytes.load(std::memory_order_relaxed);
    }
    return n;
}

void on_present(uint64_t presents) noexcept {
    const uint64_t phase = presents % kSampleCycle;
    if (phase == kSampleCycle - 2) {
        {
            std::lock_guard<std::mutex> lock(g_sample_mutex);
            g_last_by_dst.clear();
            for (auto& c : g_site_contents) {
                c.clear();
            }
            g_site_content_entries = 0;
        }
        g_sample_state.store(1, std::memory_order_relaxed);
    } else if (phase == kSampleCycle - 1) {
        g_sample_state.store(2, std::memory_order_relaxed);
    } else {
        g_sample_state.store(0, std::memory_order_relaxed);
    }
}

void reset_for_test() noexcept {
    for (Site& s : g_sites) {
        s.key.store(0);
        s.file.store(nullptr);
        s.line.store(0);
        s.opcode.store(0);
        s.packets.store(0);
        s.bytes.store(0);
        s.sampled_bytes.store(0);
        s.repeat_dst_bytes.store(0);
        s.repeat_content_bytes.store(0);
    }
    g_sample_state.store(0);
    std::lock_guard<std::mutex> lock(g_sample_mutex);
    g_last_by_dst.clear();
    for (auto& c : g_site_contents) {
        c.clear();
    }
    g_site_content_entries = 0;
}

const char* opcode_name(size_t opcode) noexcept {
    static constexpr const char* kNames[] = {
        "Nop", "BeginFrame", "ClearColor", "CreateBuffer", "WriteBuffer", "CreateShaderModule", "Draw", "Present",
        "CreateRenderPipeline", "SetPipeline", "SetVertexBuffer", "DestroyResource", "CreateTexture", "WriteTexture",
        "CreateSampler", "CreateBindGroup", "SetBindGroup", "SetIndexBuffer", "DrawIndexed", "CreateComputePipeline",
        "SetComputePipeline", "DispatchCompute", "CreateBindGroupLayout", "CreatePipelineLayout",
        "CreateRenderPipeline2", "CreateComputePipeline2", "BeginRenderPass", "EndRenderPass", "SetViewport",
        "SetScissorRect", "SetBlendConstant", "SetStencilReference", "CreateBindGroup2", "SetBindGroup2",
        "CreateSampler2", "CreateTexture2", "DrawIndirect", "DrawIndexedIndirect", "DispatchIndirect",
        "ReadbackBuffer", "ReadbackTexture"};
    constexpr size_t kNamed = sizeof(kNames) / sizeof(kNames[0]);
    if (opcode < kNamed) {
        return kNames[opcode];
    }
    switch (opcode) {
    case 57: return "CopyBuffer";
    case 58: return "SubmitSplit";
    case 59: return "ResolveQuery";
    case 60: return "Query";
    case 61: return "CreateQuerySet";
    case 62: return "CopyTexture";
    case 63: return "ClearTexture";
    default: return "op?";
    }
}

namespace {

double mb(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

}  // namespace

std::string WindowReporter::on_present(uint64_t presents, uint64_t now_ms, const OpcodeCounters& ops) {
    if (!armed_) {
        armed_ = true;
        start_ms_ = now_ms;
        start_presents_ = presents;
        for (size_t i = 0; i < kOpcodeSlots; ++i) {
            prev_ops_[i] = ops.op(i);
        }
        prev_total_ = ops.total_bytes();
        prev_site_count_ = snapshot_sites(prev_sites_);
        return {};
    }
    if (now_ms - start_ms_ < window_ms_) {
        return {};
    }
    const uint64_t n_presents = presents - start_presents_;
    const uint64_t total = ops.total_bytes() - prev_total_;
    const double per_present = n_presents != 0 ? mb(total) / static_cast<double>(n_presents) : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "[ring_bytes] presents %llu-%llu (%llu) %.1fs: %.1f MB, %.2f MB/present; ops:",
                  static_cast<unsigned long long>(start_presents_), static_cast<unsigned long long>(presents),
                  static_cast<unsigned long long>(n_presents), static_cast<double>(now_ms - start_ms_) / 1000.0,
                  mb(total), per_present);
    std::string line = buf;

    struct Delta {
        size_t index;
        uint64_t packets;
        uint64_t bytes;
    };
    std::vector<Delta> deltas;
    deltas.reserve(kOpcodeSlots);
    for (size_t i = 0; i < kOpcodeSlots; ++i) {
        const OpTotals& cur = ops.op(i);
        if (cur.bytes != prev_ops_[i].bytes) {
            deltas.push_back({i, cur.packets - prev_ops_[i].packets, cur.bytes - prev_ops_[i].bytes});
        }
        prev_ops_[i] = cur;
    }
    std::sort(deltas.begin(), deltas.end(), [](const Delta& a, const Delta& b) { return a.bytes > b.bytes; });
    for (size_t i = 0; i < deltas.size() && i < 8; ++i) {
        std::snprintf(buf, sizeof(buf), " %s %.1f MB/%llu", opcode_name(deltas[i].index), mb(deltas[i].bytes),
                      static_cast<unsigned long long>(deltas[i].packets));
        line += buf;
    }

    std::array<SiteTotals, kSiteSlots> cur_sites{};
    const size_t site_count = snapshot_sites(cur_sites);
    struct SiteDelta {
        const SiteTotals* site;
        uint64_t packets, bytes, sampled, rep_dst, rep_content;
    };
    std::vector<SiteDelta> site_deltas;
    site_deltas.reserve(site_count);
    for (size_t i = 0; i < site_count; ++i) {
        const SiteTotals& c = cur_sites[i];
        SiteTotals p{};
        for (size_t j = 0; j < prev_site_count_; ++j) {
            if (prev_sites_[j].file == c.file && prev_sites_[j].line == c.line && prev_sites_[j].opcode == c.opcode) {
                p = prev_sites_[j];
                break;
            }
        }
        if (c.bytes != p.bytes) {
            site_deltas.push_back({&c, c.packets - p.packets, c.bytes - p.bytes, c.sampled_bytes - p.sampled_bytes,
                                   c.repeat_dst_bytes - p.repeat_dst_bytes,
                                   c.repeat_content_bytes - p.repeat_content_bytes});
        }
    }
    std::sort(site_deltas.begin(), site_deltas.end(),
              [](const SiteDelta& a, const SiteDelta& b) { return a.bytes > b.bytes; });
    line += "; sites:";
    for (size_t i = 0; i < site_deltas.size() && i < 10; ++i) {
        const SiteDelta& d = site_deltas[i];
        const double s = d.sampled != 0 ? 100.0 / static_cast<double>(d.sampled) : 0.0;
        std::snprintf(buf, sizeof(buf), " %s:%u %s %.1f MB/%llu rep %.0f%%/%.0f%%", d.site->file, d.site->line,
                      d.site->opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture) ? "WT" : "WB", mb(d.bytes),
                      static_cast<unsigned long long>(d.packets), static_cast<double>(d.rep_dst) * s,
                      static_cast<double>(d.rep_content) * s);
        line += buf;
    }

    prev_sites_ = cur_sites;
    prev_site_count_ = site_count;
    prev_total_ = ops.total_bytes();
    start_ms_ = now_ms;
    start_presents_ = presents;
    return line;
}

}  // namespace playgta6::gpu::ring_bytes
