#include "gpu/pipeline_prewarm.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace playgta6::gpu {

namespace {
void put32(uint8_t* dst, uint32_t x) noexcept {
    std::memcpy(dst, &x, sizeof(x));
}
void put64(uint8_t* dst, uint64_t x) noexcept {
    std::memcpy(dst, &x, sizeof(x));
}
uint32_t get32(const uint8_t* p) noexcept {
    uint32_t x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}
uint64_t get64(const uint8_t* p) noexcept {
    uint64_t x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}
// FNV-1a over the detail bytes, never 0 (0 marks a module-only entry).
uint64_t hash_detail(const std::vector<uint8_t>& d) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t b : d) {
        h ^= b;
        h *= 0x100000001b3ull;
    }
    return h == 0 ? 1 : h;
}

struct ShaderTriple {
    uint32_t kind;
    uint64_t k0;
    uint64_t k1;
    bool operator==(const ShaderTriple& o) const noexcept {
        return kind == o.kind && k0 == o.k0 && k1 == o.k1;
    }
};
struct ShaderTripleHash {
    size_t operator()(const ShaderTriple& t) const noexcept {
        uint64_t h = t.k0 * 0x9E3779B97F4A7C15ull;
        h ^= (t.k1 + 0x7F4A7C15ull + (h << 6) + (h >> 2));
        return static_cast<size_t>(h ^ t.kind);
    }
};

size_t latency_bucket_for_ns(uint64_t ns) noexcept {
    if (ns < 1'000'000ull) return 0;
    if (ns < 10'000'000ull) return 1;
    if (ns < 50'000'000ull) return 2;
    if (ns < 200'000'000ull) return 3;
    return 4;
}

// Extracts a canonical fingerprint of (kind, pack_key0, pack_key1, non-shader PSO state) from a
// v1..v5 PrewarmPipelineDesc detail blob so stale duplicates carrying an obsolete layout or
// superseded DXIL-vs-native shader identity for the same pack shader + state are pruned on both
// load_warm_list() and save_warm_list(). Returns false for opaque/non-desc blobs.
bool pipeline_key_fingerprint(uint32_t kind, const PrewarmDetail& detail, std::string* out) {
    if (!detail || detail->size() < 32u) return false;
    const uint8_t* p = detail->data();
    const uint32_t ver = get32(p);
    const uint32_t blob_kind = get32(p + 4);
    const uint32_t key_bytes = get32(p + 24);
    if (ver < 1u || ver > 5u || blob_kind != kind || key_bytes < 16u ||
        detail->size() - 28u < static_cast<size_t>(key_bytes) + 4u) {
        return false;
    }
    const uint32_t has_layout = get32(p + 28u + key_bytes);
    if (has_layout > 1u) return false;
    out->clear();
    if (kind == kPrewarmKindCompute) {
        // ComputePipelineKey = {u64 cs_shader (volatile), u64 root_signature_id, ...}.
        // Replace volatile cs_shader with stable pack_key0 (bytes 8..16 of desc).
        out->reserve(1u + key_bytes);
        out->push_back(static_cast<char>(kind));
        out->append(reinterpret_cast<const char*>(p + 8u), 8u);
        out->append(reinterpret_cast<const char*>(p + 28u + 8u), key_bytes - 8u);
    } else if (ver == 5u) {
        // v5 mesh-draw graphics pipeline: pack_key0 = fragment pack key, key[0..8] = mesh_draw_vs identity
        // (encodes mesh output layout + interstage remap), key[8..16] = volatile ps_shader, key[16..] = state.
        out->reserve(2u + key_bytes);
        out->push_back(static_cast<char>(kind));
        out->push_back(static_cast<char>(1));
        out->append(reinterpret_cast<const char*>(p + 8u), 8u);
        out->append(reinterpret_cast<const char*>(p + 28u), 8u);
        out->append(reinterpret_cast<const char*>(p + 28u + 16u), key_bytes - 16u);
    } else {
        // v1..v4 graphics pipeline: key[0..16] = volatile (vs_shader, ps_shader); replace with
        // stable (pack_key0, pack_key1) from bytes 8..24 of desc, keeping all state bytes [16..key_bytes].
        out->reserve(2u + key_bytes);
        out->push_back(static_cast<char>(kind));
        out->push_back(static_cast<char>(0));
        out->append(reinterpret_cast<const char*>(p + 8u), 16u);
        out->append(reinterpret_cast<const char*>(p + 28u + 16u), key_bytes - 16u);
    }
    return true;
}
}  // namespace

void PipelinePrewarm::adjust_state_counters(const Slot& s, State state, int32_t delta) noexcept {
    const bool full = s.id.k2 != 0;
    switch (state) {
        case State::Queued:
            queued_count_ = static_cast<uint32_t>(static_cast<int32_t>(queued_count_) + delta);
            break;
        case State::InFlight:
            in_flight_ = static_cast<uint32_t>(static_cast<int32_t>(in_flight_) + delta);
            break;
        case State::Done:
            done_count_ = static_cast<uint32_t>(static_cast<int32_t>(done_count_) + delta);
            if (full) {
                full_done_ = static_cast<uint32_t>(static_cast<int32_t>(full_done_) + delta);
            } else {
                mod_done_ = static_cast<uint32_t>(static_cast<int32_t>(mod_done_) + delta);
            }
            break;
        case State::Used:
            done_count_ = static_cast<uint32_t>(static_cast<int32_t>(done_count_) + delta);
            if (full) {
                full_used_ = static_cast<uint32_t>(static_cast<int32_t>(full_used_) + delta);
            } else {
                mod_used_ = static_cast<uint32_t>(static_cast<int32_t>(mod_used_) + delta);
            }
            break;
        case State::Failed:
            failed_count_ = static_cast<uint32_t>(static_cast<int32_t>(failed_count_) + delta);
            break;
        case State::Skipped:
            skipped_count_ = static_cast<uint32_t>(static_cast<int32_t>(skipped_count_) + delta);
            break;
    }
}

void PipelinePrewarm::set_slot_state(Slot& s, State next) noexcept {
    if (s.state == next) return;
    adjust_state_counters(s, s.state, -1);
    s.state = next;
    adjust_state_counters(s, next, +1);
}

void PipelinePrewarm::set_pack_index(std::shared_ptr<const ShaderPackIndex> index) {
    std::lock_guard<std::mutex> lock(mu_);
    pack_ = std::move(index);
}

void PipelinePrewarm::set_pack_sizes(std::shared_ptr<const ShaderPackSizes> sizes) {
    std::lock_guard<std::mutex> lock(mu_);
    pack_sizes_ = std::move(sizes);
}

void PipelinePrewarm::set_max_in_flight(uint32_t n) {
    std::lock_guard<std::mutex> lock(mu_);
    max_in_flight_ = std::max<uint32_t>(n, 1);
}

bool PipelinePrewarm::resolvable(const Identity& i) const {
    if (!pack_) return true;
    if (pack_->find(i.k0) == pack_->end()) return false;
    return i.k1 == 0 || pack_->find(i.k1) != pack_->end();
}

bool PipelinePrewarm::load_warm_list(const uint8_t* data, size_t size, std::string* error, uint32_t* queued) {
    auto fail = [&](const char* msg) {
        if (error) *error = msg;
        return false;
    };
    if (queued) *queued = 0;
    if (data == nullptr || size < kPrewarmListHeaderBytes) return fail("warm list too short");
    if (std::memcmp(data, "PG6W", 4) != 0) return fail("warm list bad magic");
    const uint32_t version = get32(data + 4);
    if (version != kPrewarmListVersionModules && version != kPrewarmListVersionPipelines) {
        return fail("warm list unsupported version");
    }
    const uint32_t count = get32(data + 8);
    const uint32_t header_reached = get32(data + 12);
    if (count > kPrewarmMaxEntries) return fail("warm list too many entries");
    if (size < kPrewarmListHeaderBytes + uint64_t{count} * kPrewarmListEntryBytes) return fail("warm list truncated");
    const uint32_t reached_limit =
        (version == kPrewarmListVersionPipelines && header_reached > 0u && header_reached < count) ? header_reached
                                                                                                   : count;
    struct Parsed {
        Identity id;
        PrewarmDetail detail;
        bool reached = true;
    };
    std::vector<Parsed> parsed;
    parsed.reserve(count);
    size_t pos = kPrewarmListHeaderBytes;
    for (uint32_t i = 0; i < count; ++i) {
        if (size - pos < kPrewarmListEntryBytes) return fail("warm list truncated");
        const uint8_t* e = data + pos;
        pos += kPrewarmListEntryBytes;
        Parsed p{Identity{e[0], get64(e + 8), get64(e + 16), 0}, nullptr, i < reached_limit};
        if (p.id.kind > kPrewarmKindCompute || p.id.k0 == 0) return fail("warm list bad entry");
        if (version == kPrewarmListVersionPipelines) {
            const uint32_t detail_len = get32(e + 4);
            if (detail_len > kPrewarmMaxDetailBytes) return fail("warm list bad entry");
            if (size - pos < detail_len) return fail("warm list truncated");
            if (detail_len != 0) {
                auto d = std::make_shared<std::vector<uint8_t>>(data + pos, data + pos + detail_len);
                p.id.k2 = hash_detail(*d);
                p.detail = std::move(d);
            }
            pos += detail_len;
        }
        parsed.push_back(std::move(p));
    }
    std::lock_guard<std::mutex> lock(mu_);
    slots_.reserve(slots_.size() + parsed.size());
    by_identity_.reserve(by_identity_.size() + parsed.size());
    std::unordered_set<std::string> seen_pipeline_keys;
    seen_pipeline_keys.reserve(observed_.size() + slots_.size() + parsed.size());
    std::string fp;
    for (size_t i = 0; i < observed_.size(); ++i) {
        if (pipeline_key_fingerprint(observed_[i].kind, observed_detail_[i], &fp)) {
            seen_pipeline_keys.insert(fp);
        }
    }
    for (const Slot& s : slots_) {
        if (s.state != State::Failed && pipeline_key_fingerprint(s.id.kind, s.detail, &fp)) {
            seen_pipeline_keys.insert(fp);
        }
    }
    struct AddedTask {
        uint32_t task;
        bool reached;
    };
    uint32_t added = 0;
    std::vector<AddedTask> added_tasks;
    if (pack_sizes_) added_tasks.reserve(parsed.size());
    for (Parsed& p : parsed) {
        const Identity id = p.id;
        if (by_identity_.count(id) != 0) continue;
        // First occurrence in the warm list wins for a given PSO key (observed entries from the
        // latest run precede the unreached tail, so later duplicates carry superseded layouts).
        if (pipeline_key_fingerprint(id.kind, p.detail, &fp) && !seen_pipeline_keys.insert(fp).second) {
            continue;
        }
        const bool seen = observed_set_.count(id) != 0;
        const bool can_resolve = seen || resolvable(id);
        const State initial_state = (seen || !can_resolve) ? State::Skipped : State::Queued;
        slots_.push_back({id, initial_state, std::move(p.detail), false, p.reached});
        adjust_state_counters(slots_.back(), initial_state, +1);
        const uint32_t task = static_cast<uint32_t>(slots_.size());
        by_identity_.emplace(id, task);
        if (!can_resolve) {
            ++pack_skipped_;
            continue;
        }
        if (seen) continue;
        if (pack_sizes_) {
            added_tasks.push_back({task, p.reached});
        } else {
            queue_.push_back(task);
        }
        ++added;
    }
    if (pack_sizes_ && !added_tasks.empty()) {
        constexpr uint64_t kHeavyShaderBytes = 128u * 1024u;
        auto combined_bytes = [&](const Identity& id) -> uint64_t {
            uint64_t total = 0;
            if (auto it = pack_sizes_->find(id.k0); it != pack_sizes_->end()) total += it->second;
            if (id.k1 != 0) {
                if (auto it = pack_sizes_->find(id.k1); it != pack_sizes_->end()) total += it->second;
            }
            return total;
        };
        struct HeavyTask {
            uint32_t task;
            uint64_t bytes;
            uint32_t kind;
            size_t order;
        };
        std::vector<HeavyTask> reached_heavy_full;
        std::vector<uint32_t> reached_other_full;
        std::vector<HeavyTask> unreached_heavy_full;
        std::vector<uint32_t> unreached_other_full;
        std::vector<uint32_t> mod_only_reached;
        std::vector<uint32_t> mod_only_unreached;
        for (size_t idx = 0; idx < added_tasks.size(); ++idx) {
            const uint32_t task = added_tasks[idx].task;
            const bool reached = added_tasks[idx].reached;
            const Identity& id = slots_[task - 1].id;
            if (id.k2 == 0) {
                (reached ? mod_only_reached : mod_only_unreached).push_back(task);
            } else {
                const uint64_t bytes = combined_bytes(id);
                if (bytes >= kHeavyShaderBytes) {
                    (reached ? reached_heavy_full : unreached_heavy_full).push_back({task, bytes, id.kind, idx});
                } else {
                    (reached ? reached_other_full : unreached_other_full).push_back(task);
                }
            }
        }
        auto sort_heavy = [](std::vector<HeavyTask>& v) {
            std::sort(v.begin(), v.end(), [](const HeavyTask& a, const HeavyTask& b) {
                if (a.bytes != b.bytes) return a.bytes > b.bytes;
                if (a.kind != b.kind) return a.kind > b.kind;  // compute before graphics
                return a.order < b.order;
            });
        };
        sort_heavy(reached_heavy_full);
        sort_heavy(unreached_heavy_full);
        for (const HeavyTask& h : reached_heavy_full) queue_.push_back(h.task);
        for (uint32_t t : reached_other_full) queue_.push_back(t);
        for (const HeavyTask& h : unreached_heavy_full) queue_.push_back(h.task);
        for (uint32_t t : unreached_other_full) queue_.push_back(t);
        for (uint32_t t : mod_only_reached) queue_.push_back(t);
        for (uint32_t t : mod_only_unreached) queue_.push_back(t);
    }
    if (queued) *queued = added;
    return true;
}

bool PipelinePrewarm::keep_unreached(const Slot& s) const {
    if (observed_set_.count(s.id) != 0) return false;  // reached: already in the observed list
    return s.state == State::Queued || s.state == State::InFlight || s.state == State::Done ||
           (s.state == State::Skipped && !resolvable(s.id));  // a pack that cannot resolve it today may tomorrow
}

std::vector<uint8_t> PipelinePrewarm::save_warm_list() const {
    std::lock_guard<std::mutex> lock(mu_);
    // This run's creations in first-use order, then the loaded entries it never reached.
    std::vector<const Identity*> ids;
    std::vector<const PrewarmDetail*> details;
    ids.reserve(observed_.size());
    details.reserve(observed_.size());
    std::unordered_set<std::string> seen_pipeline_keys;
    seen_pipeline_keys.reserve(observed_.size() + slots_.size());
    std::string fp;
    for (size_t i = 0; i < observed_.size(); ++i) {
        if (pipeline_key_fingerprint(observed_[i].kind, observed_detail_[i], &fp)) {
            seen_pipeline_keys.insert(fp);
        }
        ids.push_back(&observed_[i]);
        details.push_back(&observed_detail_[i]);
    }
    const size_t observed_end = ids.size();
    for (const Slot& s : slots_) {
        if (ids.size() >= kPrewarmMaxEntries) break;
        if (!keep_unreached(s)) continue;
        if (pipeline_key_fingerprint(s.id.kind, s.detail, &fp) && !seen_pipeline_keys.insert(fp).second) {
            continue;
        }
        ids.push_back(&s.id);
        details.push_back(&s.detail);
    }
    // A module-only entry is redundant when the list carries a full pipeline for the same shaders
    // (building the pipeline builds the modules).
    std::unordered_set<ShaderTriple, ShaderTripleHash> full;
    full.reserve(ids.size());
    for (const Identity* id : ids) {
        if (id->k2 != 0) full.insert(ShaderTriple{id->kind, id->k0, id->k1});
    }
    std::vector<size_t> keep;
    keep.reserve(ids.size());
    bool any_detail = false;
    size_t detail_bytes_total = 0;
    uint32_t reached_kept = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const Identity& id = *ids[i];
        if (id.k2 == 0 && full.find(ShaderTriple{id.kind, id.k0, id.k1}) != full.end()) continue;
        if (id.k2 != 0) {
            any_detail = true;
            if (*details[i]) detail_bytes_total += (*details[i])->size();
        }
        if (i < observed_end) ++reached_kept;
        keep.push_back(i);
    }
    const size_t total_bytes =
        kPrewarmListHeaderBytes + keep.size() * kPrewarmListEntryBytes + (any_detail ? detail_bytes_total : 0);
    std::vector<uint8_t> out(total_bytes);
    uint8_t* dst = out.data();
    std::memcpy(dst, "PG6W", 4);
    put32(dst + 4, any_detail ? kPrewarmListVersionPipelines : kPrewarmListVersionModules);
    put32(dst + 8, static_cast<uint32_t>(keep.size()));
    // Header word 3 carries the reached/observed prefix count on v2 lists when an unreached tail
    // follows (0 = legacy / all reached, keeping v1 and all-reached v2 binaries unchanged).
    put32(dst + 12, (any_detail && reached_kept > 0u && reached_kept < keep.size()) ? reached_kept : 0u);
    dst += kPrewarmListHeaderBytes;
    for (size_t i : keep) {
        const Identity& id = *ids[i];
        const PrewarmDetail& detail = *details[i];
        dst[0] = static_cast<uint8_t>(id.kind);
        if (any_detail) {
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
            put32(dst + 4, detail ? static_cast<uint32_t>(detail->size()) : 0);
        } else {
            std::memset(dst + 1, 0, 7);
        }
        put64(dst + 8, id.k0);
        put64(dst + 16, id.k1);
        dst += kPrewarmListEntryBytes;
        if (any_detail && detail && !detail->empty()) {
            std::memcpy(dst, detail->data(), detail->size());
            dst += detail->size();
        }
    }
    return out;
}

bool PipelinePrewarm::note_locked(const Identity& id, PrewarmDetail detail) {
    if (!observed_set_.emplace(id, static_cast<uint32_t>(observed_.size())).second) return false;
    if (observed_.size() < kPrewarmMaxEntries) {
        observed_.push_back(id);
        observed_detail_.push_back(std::move(detail));
    }
    auto it = by_identity_.find(id);
    if (it != by_identity_.end()) {
        Slot& s = slots_[it->second - 1];
        if (s.state == State::Queued) {
            set_slot_state(s, State::Skipped);  // the title got there first; dropped from the queue on take()
            ++retired_queued_;
        } else if (s.state == State::Done) {
            set_slot_state(s, State::Used);  // built ahead of the title's first use
        }
        promote_ahead_locked(it->second - 1);
    }
    return true;
}

void PipelinePrewarm::promote_ahead_locked(size_t index) {
    // The list is in the order earlier runs first used the pipelines, so the title is about to ask for the
    // entries right after the one it reached: build those before the rest of the speculative queue (which
    // may still start with entries the title has already passed or will not need for a while).
    const size_t end = std::min(slots_.size(), index + 1 + kPrewarmLookahead);
    for (size_t i = index + 1; i < end; ++i) {
        Slot& s = slots_[i];
        if (s.state != State::Queued || s.in_priority) continue;
        // When pack_sizes_ prioritizes reached full pipelines ahead of unreached/module-only tail,
        // never let lookahead promote module-only stubs or unreached tail entries ahead of them.
        if (pack_sizes_ && (s.id.k2 == 0 || !s.reached)) continue;
        s.in_priority = true;
        priority_queue_.push_back(static_cast<uint32_t>(i + 1));
        ++priority_queued_;
    }
}

bool PipelinePrewarm::note_title_pipeline(uint32_t kind, uint64_t key0, uint64_t key1) {
    if (key0 == 0 || kind > kPrewarmKindCompute) return false;
    std::lock_guard<std::mutex> lock(mu_);
    return note_locked(Identity{kind, key0, key1, 0}, nullptr);
}

bool PipelinePrewarm::note_title_pipeline_full(uint32_t kind, uint64_t key0, uint64_t key1,
                                               std::vector<uint8_t> detail) {
    if (detail.empty()) return note_title_pipeline(kind, key0, key1);
    if (key0 == 0 || kind > kPrewarmKindCompute || detail.size() > kPrewarmMaxDetailBytes) return false;
    const Identity id{kind, key0, key1, hash_detail(detail)};
    std::lock_guard<std::mutex> lock(mu_);
    if (observed_set_.find(id) != observed_set_.end()) return false;
    auto d = std::make_shared<const std::vector<uint8_t>>(std::move(detail));
    return note_locked(id, std::move(d));
}

bool PipelinePrewarm::note_task_used(uint32_t task_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (task_id == 0 || task_id > slots_.size()) return false;
    const Slot& s = slots_[task_id - 1];
    return note_locked(s.id, s.detail);
}

PrewarmDetail PipelinePrewarm::detail_of(uint32_t task_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (task_id == 0 || task_id > slots_.size()) return nullptr;
    return slots_[task_id - 1].detail;
}

bool PipelinePrewarm::enqueue_priority(uint32_t kind, uint64_t key0, uint64_t key1, std::vector<uint8_t> detail) {
    if (key0 == 0 || kind > kPrewarmKindCompute || detail.size() > kPrewarmMaxDetailBytes) return false;
    const uint64_t k2 = detail.empty() ? 0 : hash_detail(detail);
    const Identity id{kind, key0, key1, k2};
    std::lock_guard<std::mutex> lock(mu_);
    if (observed_set_.find(id) != observed_set_.end()) return false;
    auto it = by_identity_.find(id);
    if (it != by_identity_.end()) {
        const uint32_t task_id = it->second;
        Slot& s = slots_[task_id - 1];
        if (s.state != State::Queued) return false;
        if (!s.in_priority) {
            s.in_priority = true;
            priority_queue_.push_back(task_id);
            ++priority_queued_;
        }
        return true;
    }
    if (!resolvable(id) || slots_.size() >= kPrewarmMaxEntries) return false;
    PrewarmDetail d =
        detail.empty() ? nullptr : std::make_shared<const std::vector<uint8_t>>(std::move(detail));
    slots_.push_back({id, State::Queued, std::move(d), true, true});
    adjust_state_counters(slots_.back(), State::Queued, +1);
    const uint32_t task_id = static_cast<uint32_t>(slots_.size());
    by_identity_.emplace(id, task_id);
    priority_queue_.push_back(task_id);
    ++priority_queued_;
    return true;
}

size_t PipelinePrewarm::take(PrewarmTask* out, size_t max) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t n = 0;
    auto drain_queue = [&](std::deque<uint32_t>& q) {
        while (n < max && in_flight_ < max_in_flight_ && !q.empty()) {
            const uint32_t task = q.front();
            q.pop_front();
            Slot& s = slots_[task - 1];
            if (s.state != State::Queued) continue;
            set_slot_state(s, State::InFlight);
            out[n++] = PrewarmTask{task, s.id.kind, s.id.k0, s.id.k1};
        }
    };
    drain_queue(priority_queue_);
    drain_queue(queue_);
    return n;
}

size_t PipelinePrewarm::take_full_reached(PrewarmTask* out, size_t max) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t n = 0;
    auto drain_queue = [&](std::deque<uint32_t>& q) {
        while (n < max && in_flight_ < max_in_flight_ && !q.empty()) {
            const uint32_t task = q.front();
            q.pop_front();
            Slot& s = slots_[task - 1];
            if (s.state != State::Queued || s.id.k2 == 0 || !s.reached) continue;
            set_slot_state(s, State::InFlight);
            out[n++] = PrewarmTask{task, s.id.kind, s.id.k0, s.id.k1};
        }
    };
    drain_queue(priority_queue_);
    drain_queue(queue_);
    return n;
}

bool PipelinePrewarm::has_full_entries() const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const Slot& s : slots_) {
        if (s.id.k2 != 0) return true;
    }
    return false;
}

bool PipelinePrewarm::complete(uint32_t id, bool ok, uint64_t build_ns) {
    std::lock_guard<std::mutex> lock(mu_);
    if (id == 0 || id > slots_.size()) return false;
    Slot& s = slots_[id - 1];
    if (s.state != State::InFlight) return false;
    const State next = !ok ? State::Failed : (observed_set_.count(s.id) != 0 ? State::Used : State::Done);
    set_slot_state(s, next);
    longest_ns_ = std::max(longest_ns_, build_ns);
    total_ns_ += build_ns;
    ++builds_completed_;
    ++latency_buckets_[latency_bucket_for_ns(build_ns)];
    return true;
}

void PipelinePrewarm::note_unrecorded(PrewarmUnrecorded why, uint64_t key0, uint64_t key1) {
    std::lock_guard<std::mutex> lock(mu_);
    if (why == PrewarmUnrecorded::NoPackKey) {
        ++unrecorded_no_key_;
        return;
    }
    ++unrecorded_layout_;
    if (layout_unreplayable_.size() < kPrewarmMaxEntries) {
        if (key0 != 0) layout_unreplayable_.insert(key0);
        if (key1 != 0) layout_unreplayable_.insert(key1);
    }
}

void PipelinePrewarm::note_fail_cause(PrewarmFailCause cause) {
    std::lock_guard<std::mutex> lock(mu_);
    ++fail_by_cause_[static_cast<size_t>(cause)];
}

const char* prewarm_fail_cause_name(PrewarmFailCause c) noexcept {
    switch (c) {
        case PrewarmFailCause::Desc: return "desc";
        case PrewarmFailCause::LegacyLayout: return "legacy_layout";
        case PrewarmFailCause::Pack: return "pack";
        case PrewarmFailCause::Module: return "module";
        case PrewarmFailCause::Layout: return "layout";
        case PrewarmFailCause::Create: return "create";
        case PrewarmFailCause::Count: break;
    }
    return "unknown";
}

void PipelinePrewarm::note_no_key(PrewarmNoKey cause, uint64_t identity) {
    std::lock_guard<std::mutex> lock(mu_);
    ++unrecorded_no_key_;
    ++no_key_by_cause_[static_cast<size_t>(cause)];
    if (identity != 0 && no_key_identities_.size() < kNoKeyIdentities &&
        std::find(no_key_identities_.begin(), no_key_identities_.end(), identity) == no_key_identities_.end()) {
        no_key_identities_.push_back(identity);
    }
}

std::vector<uint64_t> PipelinePrewarm::no_key_identities() const {
    std::lock_guard<std::mutex> lock(mu_);
    return no_key_identities_;
}

const char* prewarm_provenance_name(PrewarmProvenance p) noexcept {
    switch (p) {
        case PrewarmProvenance::Prewarmed: return "prewarmed";
        case PrewarmProvenance::TitleFirst: return "title_first";
        case PrewarmProvenance::QueuedUnbuilt: return "queued_unbuilt";
        case PrewarmProvenance::ModuleOnly: return "module_only";
        case PrewarmProvenance::LayoutNotReplayable: return "layout_not_replayable";
        case PrewarmProvenance::Failed: return "failed";
        case PrewarmProvenance::RuntimeNew: return "runtime_new";
        case PrewarmProvenance::Unknown: break;
    }
    return "unknown";
}

PrewarmProvenance PipelinePrewarm::provenance_of(uint64_t key) const {
    if (key == 0) return PrewarmProvenance::Unknown;  // no shader identity (compute entries carry key1 = 0)
    std::lock_guard<std::mutex> lock(mu_);
    // Best explanation wins: a built-ahead pipeline, then the title-first race, then the unbuilt rest.
    bool prewarmed = false, title_first = false, queued = false, module_only = false, failed = false;
    for (const Slot& s : slots_) {
        if (s.id.k0 != key && s.id.k1 != key) continue;
        if (s.id.k2 == 0) {
            module_only = true;
            continue;
        }
        switch (s.state) {
            case State::Done:
            case State::Used: prewarmed = true; break;
            case State::Skipped: title_first = title_first || observed_set_.count(s.id) != 0; break;
            case State::Queued:
            case State::InFlight: queued = true; break;
            case State::Failed: failed = true; break;
        }
    }
    if (prewarmed) return PrewarmProvenance::Prewarmed;
    if (title_first) return PrewarmProvenance::TitleFirst;
    if (queued) return PrewarmProvenance::QueuedUnbuilt;
    if (failed) return PrewarmProvenance::Failed;
    if (module_only) return PrewarmProvenance::ModuleOnly;
    if (layout_unreplayable_.count(key) != 0) return PrewarmProvenance::LayoutNotReplayable;
    for (const Identity& id : observed_) {
        if (id.k0 == key || id.k1 == key) return PrewarmProvenance::RuntimeNew;
    }
    return PrewarmProvenance::Unknown;
}

void PipelinePrewarm::note_layout_rebuild(uint32_t task_id) {
    std::lock_guard<std::mutex> lock(mu_);
    ++layout_rebuilds_;
    if (task_id != 0 && task_id <= slots_.size()) {
        Slot& s = slots_[task_id - 1];
        if (s.state == State::Done) {
            set_slot_state(s, State::Skipped);
        }
    }
}

bool PipelinePrewarm::complete_lost(uint32_t id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (id == 0 || id > slots_.size()) return false;
    Slot& s = slots_[id - 1];
    if (s.state != State::InFlight) return false;
    set_slot_state(s, State::Skipped);
    ++races_lost_;
    return true;
}

PrewarmProgress PipelinePrewarm::progress() const {
    std::lock_guard<std::mutex> lock(mu_);
    PrewarmProgress p;
    p.total = static_cast<uint32_t>(slots_.size());
    p.queued = queued_count_;
    p.in_flight = in_flight_;
    p.done = done_count_;
    p.failed = failed_count_;
    p.skipped = skipped_count_;
    p.observed = static_cast<uint32_t>(observed_.size());
    p.longest_ns = longest_ns_;
    p.total_ns = total_ns_;
    return p;
}

PrewarmUse PipelinePrewarm::use_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    PrewarmUse u;
    u.wasted = mod_done_;
    u.hit = mod_used_;
    u.prewarmed = mod_used_ + mod_done_;
    u.pipelines_wasted = full_done_;
    u.pipelines_hit = full_used_;
    u.pipelines_prewarmed = full_used_ + full_done_;
    return u;
}

PrewarmDiagnostics PipelinePrewarm::diagnostics() const {
    std::lock_guard<std::mutex> lock(mu_);
    PrewarmDiagnostics d;
    d.races_lost = races_lost_;
    d.layout_rebuilds = layout_rebuilds_;
    d.retired_queued = retired_queued_;
    d.pack_skipped = pack_skipped_;
    d.priority_queued = priority_queued_;
    d.unrecorded_no_key = unrecorded_no_key_;
    d.unrecorded_layout = unrecorded_layout_;
    for (size_t i = 0; i < 3; ++i) d.no_key_by_cause[i] = no_key_by_cause_[i];
    for (size_t i = 0; i < static_cast<size_t>(PrewarmFailCause::Count); ++i) d.fail_by_cause[i] = fail_by_cause_[i];
    for (const Slot& s : slots_) d.kept_unreached += keep_unreached(s) ? 1u : 0u;
    d.builds_completed = builds_completed_;
    d.avg_build_ns = builds_completed_ != 0 ? (total_ns_ / builds_completed_) : 0;
    d.longest_build_ns = longest_ns_;
    for (size_t i = 0; i < 5; ++i) d.latency_buckets[i] = latency_buckets_[i];
    return d;
}

void PipelinePrewarm::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    slots_.clear();
    by_identity_.clear();
    priority_queue_.clear();
    queue_.clear();
    observed_.clear();
    observed_detail_.clear();
    observed_set_.clear();
    queued_count_ = 0;
    in_flight_ = 0;
    done_count_ = 0;
    failed_count_ = 0;
    skipped_count_ = 0;
    mod_done_ = 0;
    mod_used_ = 0;
    full_done_ = 0;
    full_used_ = 0;
    races_lost_ = 0;
    layout_rebuilds_ = 0;
    retired_queued_ = 0;
    pack_skipped_ = 0;
    priority_queued_ = 0;
    unrecorded_no_key_ = 0;
    unrecorded_layout_ = 0;
    for (uint32_t& n : no_key_by_cause_) n = 0;
    for (uint32_t& n : fail_by_cause_) n = 0;
    no_key_identities_.clear();
    layout_unreplayable_.clear();
    builds_completed_ = 0;
    for (size_t i = 0; i < 5; ++i) latency_buckets_[i] = 0;
    longest_ns_ = 0;
    total_ns_ = 0;
}

PipelinePrewarm& pipeline_prewarm() {
    static PipelinePrewarm instance;
    return instance;
}

}  // namespace playgta6::gpu
