#include "gpu/dyn_index_join.h"
#include "gpu/cbv_slot_read.h"

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace playgta6::gpu::dyn_index {

namespace {

std::atomic<bool> g_enabled{true};

// ---------------------------------------------------------------------------------------------
// Minimal JSON reader for one `index_chain` value (objects, arrays, strings, u32 numbers, bools).

class Json {
public:
    explicit Json(std::string_view s) : s_(s) {}

    void ws() {
        while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\n' || s_[at_] == '\r' || s_[at_] == '\t')) {
            ++at_;
        }
    }
    bool eat(char c) {
        ws();
        if (at_ < s_.size() && s_[at_] == c) {
            ++at_;
            return true;
        }
        return false;
    }
    char peek() {
        ws();
        return at_ < s_.size() ? s_[at_] : '\0';
    }
    bool done() {
        ws();
        return at_ == s_.size();
    }
    bool string(std::string* out) {
        if (!eat('"')) {
            return false;
        }
        out->clear();
        while (at_ < s_.size() && s_[at_] != '"') {
            if (s_[at_] == '\\') {
                return false;  // names and ops never need escapes
            }
            out->push_back(s_[at_++]);
        }
        return at_++ < s_.size();
    }
    bool u32(uint32_t* out) {
        ws();
        uint64_t v = 0;
        const size_t start = at_;
        while (at_ < s_.size() && s_[at_] >= '0' && s_[at_] <= '9') {
            v = v * 10u + static_cast<uint64_t>(s_[at_++] - '0');
            if (v > UINT32_MAX) {
                return false;
            }
        }
        *out = static_cast<uint32_t>(v);
        return at_ != start;
    }
    bool boolean(bool* out) {
        ws();
        if (s_.substr(at_, 4) == "true") {
            at_ += 4;
            *out = true;
            return true;
        }
        if (s_.substr(at_, 5) == "false") {
            at_ += 5;
            *out = false;
            return true;
        }
        return false;
    }
    // Calls `member(key)` for each member of an object.
    template <class F>
    bool object(F&& member) {
        if (!eat('{')) {
            return false;
        }
        if (eat('}')) {
            return true;
        }
        do {
            std::string key;
            if (!string(&key) || !eat(':') || !member(key)) {
                return false;
            }
        } while (eat(','));
        return eat('}');
    }
    template <class F>
    bool array(F&& element) {
        if (!eat('[')) {
            return false;
        }
        if (eat(']')) {
            return true;
        }
        do {
            if (!element()) {
                return false;
            }
        } while (eat(','));
        return eat(']');
    }

private:
    std::string_view s_;
    size_t at_ = 0;
};

bool parse_cbv(Json& j, ReflectedCbvRef* out, std::string* err) {
    bool has_sgpr = false, root_descriptor = false, root_constants = false;
    const bool ok = j.object([&](const std::string& key) {
        if (key == "user_sgpr") {
            has_sgpr = true;
            return j.u32(&out->user_sgpr);
        }
        if (key == "table_byte_offset") {
            out->table_offset_given = true;
            return j.u32(&out->table_byte_offset);
        }
        if (key == "root_descriptor") {
            return j.boolean(&root_descriptor);
        }
        if (key == "root_constants") {
            return j.boolean(&root_constants);
        }
        return false;
    });
    if (!ok || !has_sgpr || (root_descriptor && root_constants) ||
        (root_constants && out->table_offset_given) ||
        (!root_descriptor && !root_constants && !out->table_offset_given)) {
        *err = "cbv ref needs user_sgpr and one of root_descriptor, table_byte_offset, root_constants";
        return false;
    }
    out->shape = root_constants    ? CbvShape::RootConstants
                 : root_descriptor ? CbvShape::RootDescriptor
                                   : CbvShape::Table;
    return true;
}

bool parse_insn(Json& j, Insn* out) {
    std::string name;
    if (j.peek() == '"') {
        return j.string(&name) && parse_op(name, &out->op) && out->op != Op::Const && out->op != Op::Sgpr &&
               out->op != Op::Cbv;
    }
    return j.eat('[') && j.string(&name) && parse_op(name, &out->op) &&
           (out->op == Op::Const || out->op == Op::Sgpr || out->op == Op::Cbv) && j.eat(',') && j.u32(&out->arg) &&
           j.eat(']');
}

bool same_program(const Program& a, const Program& b) {
    if (a.cbv_refs != b.cbv_refs || a.insns.size() != b.insns.size()) {
        return false;
    }
    for (size_t i = 0; i < a.insns.size(); ++i) {
        if (a.insns[i].op != b.insns[i].op || a.insns[i].arg != b.insns[i].arg) {
            return false;
        }
    }
    return true;
}

uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

uint64_t hash_program(uint64_t h, const Program& p) {
    h = mix(h, p.cbv_refs);
    for (const Insn& i : p.insns) {
        h = mix(h, (static_cast<uint64_t>(i.op) << 32) | i.arg);
    }
    return h;
}

bool same(const ReflectedChain& a, const ReflectedChain& b) {
    if (a.sampler_heap != b.sampler_heap || !same_program(a.program, b.program) || a.cbvs.size() != b.cbvs.size()) {
        return false;
    }
    for (size_t i = 0; i < a.cbvs.size(); ++i) {
        const ReflectedCbvRef &x = a.cbvs[i], &y = b.cbvs[i];
        if (x.shape != y.shape || x.user_sgpr != y.user_sgpr || x.table_byte_offset != y.table_byte_offset ||
            x.table_offset_given != y.table_offset_given) {
            return false;
        }
    }
    return true;
}

uint64_t hash(const ReflectedChain& c) {
    uint64_t h = hash_program(0xcbf29ce484222325ull ^ c.sampler_heap, c.program);
    for (const ReflectedCbvRef& r : c.cbvs) {
        h = mix(h, (static_cast<uint64_t>(r.shape) << 40) | (uint64_t{r.table_offset_given} << 32) | r.user_sgpr);
        h = mix(h, r.table_byte_offset);
    }
    return h;
}

bool same(const JoinedChain& a, const JoinedChain& b) {
    if (a.sampler_heap != b.sampler_heap || !same_program(a.program, b.program) || a.sgprs.size() != b.sgprs.size() ||
        a.cbvs.size() != b.cbvs.size()) {
        return false;
    }
    for (size_t i = 0; i < a.sgprs.size(); ++i) {
        if (a.sgprs[i].parameter != b.sgprs[i].parameter || a.sgprs[i].dword != b.sgprs[i].dword) {
            return false;
        }
    }
    for (size_t i = 0; i < a.cbvs.size(); ++i) {
        const CbvRef &x = a.cbvs[i], &y = b.cbvs[i];
        if (x.source != y.source || x.parameter != y.parameter || x.table_slot != y.table_slot ||
            x.byte_base != y.byte_base) {
            return false;
        }
    }
    return true;
}

uint64_t hash(const JoinedChain& c) {
    uint64_t h = hash_program(0x84222325cbf29ce4ull ^ c.sampler_heap, c.program);
    for (const SgprRef& s : c.sgprs) {
        h = mix(h, (uint64_t{s.parameter} << 32) | s.dword);
    }
    for (const CbvRef& r : c.cbvs) {
        h = mix(h, (static_cast<uint64_t>(r.source) << 32) | r.parameter);
        h = mix(h, (uint64_t{r.table_slot} << 32) | r.byte_base);
    }
    return h;
}

// Append-only pool: chunks are never moved or freed, so a published id reads without a lock.
template <class T>
class Pool {
public:
    static constexpr uint32_t kChunk = 256;
    static constexpr uint32_t kChunks = 256;

    uint32_t intern(const T& v) {
        const uint64_t h = hash(v);
        std::lock_guard lock(mutex_);
        auto [lo, hi] = by_hash_.equal_range(h);
        for (auto it = lo; it != hi; ++it) {
            if (same(*get(it->second), v)) {
                return it->second;
            }
        }
        const uint32_t n = count_.load(std::memory_order_relaxed);
        if (n >= kChunk * kChunks) {
            return 0;
        }
        std::unique_ptr<T[]>& chunk = chunks_[n / kChunk];
        if (!chunk) {
            chunk = std::make_unique<T[]>(kChunk);
        }
        chunk[n % kChunk] = v;
        count_.store(n + 1u, std::memory_order_release);
        by_hash_.emplace(h, n + 1u);
        return n + 1u;
    }

    const T* get(uint32_t id) const {
        if (id == 0 || id > count_.load(std::memory_order_acquire)) {
            return nullptr;
        }
        return &chunks_[(id - 1u) / kChunk][(id - 1u) % kChunk];
    }

private:
    std::mutex mutex_;
    std::array<std::unique_ptr<T[]>, kChunks> chunks_{};
    std::atomic<uint32_t> count_{0};
    std::unordered_multimap<uint64_t, uint32_t> by_hash_;
};

Pool<ReflectedChain>& reflected_pool() {
    static Pool<ReflectedChain> pool;
    return pool;
}

Pool<JoinedChain>& joined_pool() {
    static Pool<JoinedChain> pool;
    return pool;
}

// Counters: relaxed atomics, bumped on the record thread(s), read by the reports.
struct AtomicCounters {
    std::atomic<uint64_t> joined{0}, join_failed{0}, resolved{0}, frames{0};
    std::atomic<uint64_t> fallback[static_cast<size_t>(Fallback::Count)] = {};
    std::atomic<uint64_t> cbv_fail[static_cast<size_t>(cbv_slot_read::CbvFailReason::Count)] = {};
    std::atomic<uint64_t> refresh_resolved{0};
    std::atomic<uint64_t> frame_resolved{0}, frame_unresolved{0};
    std::atomic<uint64_t> last_frame_resolved{0}, last_frame_unresolved{0}, max_frame_resolved{0};
};

AtomicCounters& g_counters() {
    static AtomicCounters c;
    return c;
}

}  // namespace

void configure(const Options& options) { g_enabled.store(options.enabled, std::memory_order_release); }

bool enabled() { return g_enabled.load(std::memory_order_acquire); }

bool parse_reflected_chain(std::string_view json, ReflectedChain* out, std::string* err) {
    *out = ReflectedChain{};
    Json j(json);
    uint32_t version = 0;
    bool has_heap = false, has_ops = false;
    std::string text;
    const bool ok = j.object([&](const std::string& key) {
        if (key == "version") {
            return j.u32(&version);
        }
        if (key == "heap") {
            has_heap = j.string(&text) && (text == "resource" || text == "sampler");
            out->sampler_heap = text == "sampler";
            return has_heap;
        }
        if (key == "cbvs") {
            return j.array([&] {
                ReflectedCbvRef r;
                if (out->cbvs.size() >= kMaxCbvRefs || !parse_cbv(j, &r, err)) {
                    return false;
                }
                out->cbvs.push_back(r);
                return true;
            });
        }
        if (key == "ops") {
            has_ops = true;
            return j.array([&] {
                Insn i;
                if (out->program.insns.size() >= kMaxInsns || !parse_insn(j, &i)) {
                    return false;
                }
                out->program.insns.push_back(i);
                return true;
            });
        }
        return false;
    });
    if (!ok || !j.done()) {
        if (err->empty()) {
            *err = "index_chain: malformed (unknown member, bad op or over the limits)";
        }
        return false;
    }
    if (version != 1 || !has_heap || !has_ops) {
        *err = "index_chain needs version 1, heap and ops";
        return false;
    }
    out->program.cbv_refs = static_cast<uint32_t>(out->cbvs.size());
    if (const ProgramError e = validate(out->program); e != ProgramError::None) {
        *err = std::string("index_chain program: ") + program_error_name(e);
        return false;
    }
    return true;
}

bool join_chain(const ReflectedChain& chain, const SgprJoin& sgpr, const CbvJoin& cbv, JoinedChain* out,
                std::string* why) {
    *out = JoinedChain{};
    out->sampler_heap = chain.sampler_heap;
    out->program = chain.program;
    for (Insn& i : out->program.insns) {
        if (i.op != Op::Sgpr) {
            continue;
        }
        SgprRef r;
        if (!sgpr(i.arg, &r, why)) {
            return false;
        }
        uint32_t k = 0;
        while (k < out->sgprs.size() && (out->sgprs[k].parameter != r.parameter || out->sgprs[k].dword != r.dword)) {
            ++k;
        }
        if (k == out->sgprs.size()) {
            out->sgprs.push_back(r);
        }
        i.arg = k;
    }
    for (const ReflectedCbvRef& ref : chain.cbvs) {
        CbvRef r;
        if (!cbv(ref, &r, why)) {
            return false;
        }
        out->cbvs.push_back(r);
    }
    return true;
}

uint32_t intern_reflected_chain(const ReflectedChain& chain) { return reflected_pool().intern(chain); }
const ReflectedChain* reflected_chain(uint32_t id) { return reflected_pool().get(id); }
uint32_t intern_joined_chain(const JoinedChain& chain) { return joined_pool().intern(chain); }
const JoinedChain* joined_chain(uint32_t id) { return joined_pool().get(id); }

namespace {

class JoinedInputs final : public Inputs {
public:
    JoinedInputs(const JoinedChain& chain, const ChainReads& reads) : chain_(chain), reads_(reads) {}
    Read sgpr(uint32_t index, uint32_t* value) const override {
        if (index >= chain_.sgprs.size()) {
            return Read::Unavailable;
        }
        const SgprRef& s = chain_.sgprs[index];
        return reads_.root_constant(s.parameter, s.dword, value) ? Read::Ok : Read::Unavailable;
    }
    Read cbv_dword(uint32_t ref, uint64_t byte_offset, uint32_t* value) const override {
        if (ref >= chain_.cbvs.size()) {
            return Read::Unavailable;
        }
        const CbvRef& c = chain_.cbvs[ref];
        return reads_.cbv_dword(c, c.byte_base + byte_offset, value) ? Read::Ok : Read::Unavailable;
    }

private:
    const JoinedChain& chain_;
    const ChainReads& reads_;
};

}  // namespace

Fallback heap_byte_offset(const JoinedChain& chain, const ChainReads& reads, uint32_t* byte_offset) {
    return evaluate(chain.program, JoinedInputs(chain, reads), byte_offset);
}

void note_draw(Fallback outcome) {
    AtomicCounters& c = g_counters();
    if (outcome == Fallback::None) {
        c.resolved.fetch_add(1, std::memory_order_relaxed);
        c.frame_resolved.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (outcome < Fallback::Count) {
        c.fallback[static_cast<size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
    }
    c.frame_unresolved.fetch_add(1, std::memory_order_relaxed);
}

void note_join(bool ok) { (ok ? g_counters().joined : g_counters().join_failed).fetch_add(1, std::memory_order_relaxed); }

void note_frame() {
    AtomicCounters& c = g_counters();
    const uint64_t r = c.frame_resolved.exchange(0, std::memory_order_relaxed);
    c.last_frame_resolved.store(r, std::memory_order_relaxed);
    c.last_frame_unresolved.store(c.frame_unresolved.exchange(0, std::memory_order_relaxed), std::memory_order_relaxed);
    if (r > c.max_frame_resolved.load(std::memory_order_relaxed)) {
        c.max_frame_resolved.store(r, std::memory_order_relaxed);
    }
    c.frames.fetch_add(1, std::memory_order_relaxed);
}

Counters counters() {
    const AtomicCounters& a = g_counters();
    Counters c;
    c.joined = a.joined.load(std::memory_order_relaxed);
    c.join_failed = a.join_failed.load(std::memory_order_relaxed);
    c.resolved = a.resolved.load(std::memory_order_relaxed);
    for (size_t i = 0; i < static_cast<size_t>(Fallback::Count); ++i) {
        c.fallback[i] = a.fallback[i].load(std::memory_order_relaxed);
        c.unresolved += c.fallback[i];
    }
    c.frames = a.frames.load(std::memory_order_relaxed);
    c.last_frame_resolved = a.last_frame_resolved.load(std::memory_order_relaxed);
    c.last_frame_unresolved = a.last_frame_unresolved.load(std::memory_order_relaxed);
    c.max_frame_resolved = a.max_frame_resolved.load(std::memory_order_relaxed);
    return c;
}

void reset_counters() {
    AtomicCounters& a = g_counters();
    for (std::atomic<uint64_t>* v : {&a.joined, &a.join_failed, &a.resolved, &a.frames, &a.refresh_resolved,
                                     &a.frame_resolved, &a.frame_unresolved, &a.last_frame_resolved,
                                     &a.last_frame_unresolved, &a.max_frame_resolved}) {
        v->store(0, std::memory_order_relaxed);
    }
    for (std::atomic<uint64_t>& v : a.fallback) {
        v.store(0, std::memory_order_relaxed);
    }
    for (std::atomic<uint64_t>& v : a.cbv_fail) {
        v.store(0, std::memory_order_relaxed);
    }
}

std::string report_json() {
    const Counters c = counters();
    const AtomicCounters& a = g_counters();
    std::ostringstream o;
    o << "{\"enabled\": " << (enabled() ? "true" : "false") << ", \"joined\": " << c.joined
      << ", \"join_failed\": " << c.join_failed << ", \"resolved\": " << c.resolved
      << ", \"unresolved\": " << c.unresolved << ", \"fallback\": {";
    bool first = true;
    for (size_t i = 0; i < static_cast<size_t>(Fallback::Count); ++i) {
        if (c.fallback[i] != 0) {
            o << (first ? "" : ", ") << '"' << fallback_name(static_cast<Fallback>(i)) << "\": " << c.fallback[i];
            first = false;
        }
    }
    o << "}, \"frames\": " << c.frames << ", \"last_frame\": {\"resolved\": " << c.last_frame_resolved
      << ", \"unresolved\": " << c.last_frame_unresolved << "}, \"max_frame_resolved\": " << c.max_frame_resolved;
    const uint64_t rr = a.refresh_resolved.load(std::memory_order_relaxed);
    if (rr != 0) {
        o << ", \"refresh_resolved\": " << rr;
    }
    bool any_reason = false;
    for (size_t i = 1; i < static_cast<size_t>(cbv_slot_read::CbvFailReason::Count); ++i) {
        if (a.cbv_fail[i].load(std::memory_order_relaxed) != 0) {
            any_reason = true;
            break;
        }
    }
    if (any_reason) {
        o << ", \"cbv_unavailable_reasons\": {";
        bool rfirst = true;
        for (size_t i = 1; i < static_cast<size_t>(cbv_slot_read::CbvFailReason::Count); ++i) {
            const uint64_t n = a.cbv_fail[i].load(std::memory_order_relaxed);
            if (n != 0) {
                o << (rfirst ? "" : ", ") << '"'
                  << cbv_slot_read::cbv_fail_reason_name(static_cast<cbv_slot_read::CbvFailReason>(i)) << "\": " << n;
                rfirst = false;
            }
        }
        o << "}";
    }
    o << "}";
    return o.str();
}

}  // namespace playgta6::gpu::dyn_index

namespace playgta6::gpu::cbv_slot_read {

void note_cbv_unavailable_reason(CbvFailReason reason) noexcept {
    const size_t idx = static_cast<size_t>(reason);
    if (idx < static_cast<size_t>(CbvFailReason::Count)) {
        dyn_index::g_counters().cbv_fail[idx].fetch_add(1, std::memory_order_relaxed);
    }
}

void note_refresh_resolved(uint64_t count) noexcept {
    dyn_index::g_counters().refresh_resolved.fetch_add(count, std::memory_order_relaxed);
}

}  // namespace playgta6::gpu::cbv_slot_read
