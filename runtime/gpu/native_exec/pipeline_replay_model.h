// Native executor: pipeline descriptor replay (#663). The Dawn render / compute pipeline descriptors the
// title's pipelines were actually created with (after every executor fix-up: layout fit, interstage
// patches, write masks, ...) are recorded in a run and stored next to the Dawn blob cache, keyed by the
// shader pack's identity; the next boot with the same pack recreates them on background threads before the
// title asks, so its own creations find them in Dawn's in-memory pipeline cache (and the blob cache warm)
// instead of waiting on a cold compile. Pure logic, no GPU: the descriptor shape, its encoding, the
// replay file and the recorder. The Dawn side (capture / rebuild) is pipeline_replay_dawn.h.
//
// File (little endian): {char magic[4] "PG6R", u32 format version, u32 layout version, u32 0, u64 pack
// identity, u32 module_count, u32 record_count}, modules, records, u64 FNV-1a 64 of everything before.
//   module: u64 key, u8 kind (0 pack shader, 1 WGSL text), pack: {u64 pack hash, u32 group0 shift},
//           text: {u32 length, bytes}.
//   record: u32 length, the encoded ReplayPipeline (encode_replay_pipeline).
// A file of another format / layout version or pack, or a damaged one, is ignored (the run starts cold
// and the next save replaces it). No game bytes in the repo: the file lives in the user's cache only.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::native_exec {

inline constexpr uint32_t kReplayFormatVersion = 1;
// Bump when the executor changes how it derives a pipeline descriptor from the title's packets, so the
// files of older builds (whose descriptors the title no longer produces) are dropped instead of replayed.
inline constexpr uint32_t kReplayLayoutVersion = 1;
inline constexpr size_t kReplayMaxRecords = 32768;
inline constexpr size_t kReplayMaxRecordBytes = 64 * 1024;
inline constexpr size_t kReplayMaxTextBytes = size_t{96} << 20;  // inline / patched WGSL kept in one file
inline constexpr uint8_t kReplayModulePack = 0;
inline constexpr uint8_t kReplayModuleText = 1;
inline constexpr uint8_t kReplayRender = 0;
inline constexpr uint8_t kReplayCompute = 1;

inline uint64_t replay_fnv1a64(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Module keys: a pack shader (its text is the pack's, renumbered by `shift`) or a WGSL text by content.
inline uint64_t replay_pack_module_key(uint64_t pack_hash, uint32_t shift) {
    uint8_t b[13] = {'P'};
    std::memcpy(b + 1, &pack_hash, 8);
    std::memcpy(b + 9, &shift, 4);
    return replay_fnv1a64(b, sizeof b);
}
inline uint64_t replay_text_module_key(const std::string& text) {
    return replay_fnv1a64("T", 1, replay_fnv1a64(text.data(), text.size()));
}

struct ReplayModule {
    uint64_t key = 0;
    uint8_t kind = kReplayModulePack;
    uint64_t pack_hash = 0;
    uint32_t shift = 0;
    std::string text;
};

// One wgpu::BindGroupLayoutEntry, every field as its raw enum / flag value (so the rebuild is exact).
struct ReplayBglEntry {
    uint32_t binding = 0;
    uint64_t visibility = 0;
    uint32_t binding_array_size = 0;
    uint32_t buffer_type = 0;
    uint8_t buffer_dynamic = 0;
    uint64_t buffer_min_size = 0;
    uint32_t sampler_type = 0;
    uint32_t texture_sample_type = 0;
    uint32_t texture_view_dimension = 0;
    uint8_t texture_multisampled = 0;
    uint32_t storage_access = 0;
    uint32_t storage_format = 0;
    uint32_t storage_view_dimension = 0;
};

// An explicit pipeline layout: per group, the bind group layout's entries (nullopt = a null slot).
struct ReplayLayout {
    uint32_t immediate_size = 0;
    std::vector<std::optional<std::vector<ReplayBglEntry>>> groups;
};

struct ReplayStage {
    uint64_t module = 0;
    uint8_t null_entry = 0;  // entry point left null ("the only one"), not an empty string
    std::string entry;
};
struct ReplayVertexAttr {
    uint32_t format = 0;
    uint64_t offset = 0;
    uint32_t location = 0;
};
struct ReplayVertexBuffer {
    uint32_t step_mode = 0;
    uint64_t stride = 0;
    std::vector<ReplayVertexAttr> attrs;
};
struct ReplayBlendComp {
    uint32_t op = 0, src = 0, dst = 0;
};
struct ReplayTarget {
    uint32_t format = 0;
    uint64_t write_mask = 0;
    uint8_t has_blend = 0;
    ReplayBlendComp color, alpha;
};
struct ReplayStencilFace {
    uint32_t compare = 0, fail = 0, depth_fail = 0, pass = 0;
};
struct ReplayDepthStencil {
    uint32_t format = 0;
    uint32_t depth_write = 0;  // wgpu::OptionalBool
    uint32_t depth_compare = 0;
    ReplayStencilFace front, back;
    uint32_t read_mask = 0, write_mask = 0;
    int32_t bias = 0;
    uint32_t slope_bits = 0, clamp_bits = 0;
};

struct ReplayPipeline {
    uint8_t kind = kReplayRender;
    uint8_t has_layout = 0;  // 0 = layout "auto"
    ReplayLayout layout;
    ReplayStage stage;  // render: vertex; compute: compute
    // Render only.
    std::vector<ReplayVertexBuffer> buffers;
    uint32_t topology = 0, strip_index_format = 0, front_face = 0, cull_mode = 0;
    uint8_t unclipped_depth = 0;
    uint8_t has_depth_stencil = 0;
    ReplayDepthStencil depth_stencil;
    uint32_t sample_count = 1, sample_mask = 0xFFFFFFFFu;
    uint8_t alpha_to_coverage = 0;
    uint8_t has_fragment = 0;
    ReplayStage fragment;
    std::vector<ReplayTarget> targets;
};

namespace replay_detail {

class Writer {
public:
    explicit Writer(std::vector<uint8_t>* out) : out_(out) {}
    template <class T>
    void put(T v) {
        uint8_t b[sizeof(T)];
        std::memcpy(b, &v, sizeof(T));
        out_->insert(out_->end(), b, b + sizeof(T));
    }
    void str(const std::string& s) {
        put<uint32_t>(static_cast<uint32_t>(s.size()));
        out_->insert(out_->end(), s.begin(), s.end());
    }

private:
    std::vector<uint8_t>* out_;
};

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    template <class T>
    bool get(T* v) {
        if (n_ - pos_ < sizeof(T) || pos_ > n_) return ok_ = false;
        std::memcpy(v, p_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }
    bool str(std::string* s, size_t max) {
        uint32_t len = 0;
        if (!get(&len) || len > max || n_ - pos_ < len) return ok_ = false;
        s->assign(reinterpret_cast<const char*>(p_ + pos_), len);
        pos_ += len;
        return true;
    }
    bool count(uint32_t* c, uint32_t max) { return get(c) && (*c <= max || (ok_ = false)); }
    bool ok() const { return ok_; }
    bool done() const { return ok_ && pos_ == n_; }
    size_t pos() const { return pos_; }
    const uint8_t* at() const { return p_ + pos_; }
    bool skip(size_t k) {
        if (n_ - pos_ < k) return ok_ = false;
        pos_ += k;
        return true;
    }

private:
    const uint8_t* p_;
    size_t n_;
    size_t pos_ = 0;
    bool ok_ = true;
};

inline void put_stage(Writer& w, const ReplayStage& s) {
    w.put(s.module);
    w.put(s.null_entry);
    w.str(s.entry);
}
inline bool get_stage(Reader& r, ReplayStage* s) { return r.get(&s->module) && r.get(&s->null_entry) && r.str(&s->entry, 1024); }

}  // namespace replay_detail

inline std::vector<uint8_t> encode_replay_pipeline(const ReplayPipeline& p) {
    using namespace replay_detail;
    std::vector<uint8_t> out;
    Writer w(&out);
    w.put(p.kind);
    w.put(p.has_layout);
    if (p.has_layout) {
        w.put(p.layout.immediate_size);
        w.put<uint32_t>(static_cast<uint32_t>(p.layout.groups.size()));
        for (const auto& g : p.layout.groups) {
            w.put<uint8_t>(g ? 1 : 0);
            if (!g) continue;
            w.put<uint32_t>(static_cast<uint32_t>(g->size()));
            for (const ReplayBglEntry& e : *g) {
                w.put(e.binding);
                w.put(e.visibility);
                w.put(e.binding_array_size);
                w.put(e.buffer_type);
                w.put(e.buffer_dynamic);
                w.put(e.buffer_min_size);
                w.put(e.sampler_type);
                w.put(e.texture_sample_type);
                w.put(e.texture_view_dimension);
                w.put(e.texture_multisampled);
                w.put(e.storage_access);
                w.put(e.storage_format);
                w.put(e.storage_view_dimension);
            }
        }
    }
    put_stage(w, p.stage);
    if (p.kind == kReplayCompute) return out;
    w.put<uint32_t>(static_cast<uint32_t>(p.buffers.size()));
    for (const ReplayVertexBuffer& b : p.buffers) {
        w.put(b.step_mode);
        w.put(b.stride);
        w.put<uint32_t>(static_cast<uint32_t>(b.attrs.size()));
        for (const ReplayVertexAttr& a : b.attrs) {
            w.put(a.format);
            w.put(a.offset);
            w.put(a.location);
        }
    }
    w.put(p.topology);
    w.put(p.strip_index_format);
    w.put(p.front_face);
    w.put(p.cull_mode);
    w.put(p.unclipped_depth);
    w.put(p.has_depth_stencil);
    if (p.has_depth_stencil) {
        const ReplayDepthStencil& d = p.depth_stencil;
        w.put(d.format);
        w.put(d.depth_write);
        w.put(d.depth_compare);
        for (const ReplayStencilFace* f : {&d.front, &d.back}) {
            w.put(f->compare);
            w.put(f->fail);
            w.put(f->depth_fail);
            w.put(f->pass);
        }
        w.put(d.read_mask);
        w.put(d.write_mask);
        w.put(d.bias);
        w.put(d.slope_bits);
        w.put(d.clamp_bits);
    }
    w.put(p.sample_count);
    w.put(p.sample_mask);
    w.put(p.alpha_to_coverage);
    w.put(p.has_fragment);
    if (p.has_fragment) {
        put_stage(w, p.fragment);
        w.put<uint32_t>(static_cast<uint32_t>(p.targets.size()));
        for (const ReplayTarget& t : p.targets) {
            w.put(t.format);
            w.put(t.write_mask);
            w.put(t.has_blend);
            for (const ReplayBlendComp* c : {&t.color, &t.alpha}) {
                w.put(c->op);
                w.put(c->src);
                w.put(c->dst);
            }
        }
    }
    return out;
}

// False when truncated, oversized or trailing bytes remain.
inline bool decode_replay_pipeline(const uint8_t* data, size_t size, ReplayPipeline* out) {
    using namespace replay_detail;
    Reader r(data, size);
    ReplayPipeline p;
    if (!r.get(&p.kind) || p.kind > kReplayCompute || !r.get(&p.has_layout)) return false;
    if (p.has_layout) {
        uint32_t groups = 0;
        if (!r.get(&p.layout.immediate_size) || !r.count(&groups, 8)) return false;
        p.layout.groups.resize(groups);
        for (auto& g : p.layout.groups) {
            uint8_t present = 0;
            if (!r.get(&present)) return false;
            if (!present) continue;
            uint32_t n = 0;
            if (!r.count(&n, 1024)) return false;
            g.emplace(n);
            for (ReplayBglEntry& e : *g) {
                r.get(&e.binding);
                r.get(&e.visibility);
                r.get(&e.binding_array_size);
                r.get(&e.buffer_type);
                r.get(&e.buffer_dynamic);
                r.get(&e.buffer_min_size);
                r.get(&e.sampler_type);
                r.get(&e.texture_sample_type);
                r.get(&e.texture_view_dimension);
                r.get(&e.texture_multisampled);
                r.get(&e.storage_access);
                r.get(&e.storage_format);
                r.get(&e.storage_view_dimension);
            }
            if (!r.ok()) return false;
        }
    }
    if (!get_stage(r, &p.stage)) return false;
    if (p.kind == kReplayRender) {
        uint32_t nb = 0;
        if (!r.count(&nb, 16)) return false;
        p.buffers.resize(nb);
        for (ReplayVertexBuffer& b : p.buffers) {
            uint32_t na = 0;
            if (!r.get(&b.step_mode) || !r.get(&b.stride) || !r.count(&na, 32)) return false;
            b.attrs.resize(na);
            for (ReplayVertexAttr& a : b.attrs) {
                r.get(&a.format);
                r.get(&a.offset);
                r.get(&a.location);
            }
        }
        r.get(&p.topology);
        r.get(&p.strip_index_format);
        r.get(&p.front_face);
        r.get(&p.cull_mode);
        r.get(&p.unclipped_depth);
        if (!r.get(&p.has_depth_stencil)) return false;
        if (p.has_depth_stencil) {
            ReplayDepthStencil& d = p.depth_stencil;
            r.get(&d.format);
            r.get(&d.depth_write);
            r.get(&d.depth_compare);
            for (ReplayStencilFace* f : {&d.front, &d.back}) {
                r.get(&f->compare);
                r.get(&f->fail);
                r.get(&f->depth_fail);
                r.get(&f->pass);
            }
            r.get(&d.read_mask);
            r.get(&d.write_mask);
            r.get(&d.bias);
            r.get(&d.slope_bits);
            r.get(&d.clamp_bits);
        }
        r.get(&p.sample_count);
        r.get(&p.sample_mask);
        r.get(&p.alpha_to_coverage);
        if (!r.get(&p.has_fragment)) return false;
        if (p.has_fragment) {
            uint32_t nt = 0;
            if (!get_stage(r, &p.fragment) || !r.count(&nt, 8)) return false;
            p.targets.resize(nt);
            for (ReplayTarget& t : p.targets) {
                r.get(&t.format);
                r.get(&t.write_mask);
                r.get(&t.has_blend);
                for (ReplayBlendComp* c : {&t.color, &t.alpha}) {
                    r.get(&c->op);
                    r.get(&c->src);
                    r.get(&c->dst);
                }
            }
        }
    }
    if (!r.done()) return false;
    *out = std::move(p);
    return true;
}

// The stage modules a pipeline references.
inline std::vector<uint64_t> replay_module_keys(const ReplayPipeline& p) {
    std::vector<uint64_t> keys{p.stage.module};
    if (p.has_fragment && p.fragment.module != p.stage.module) keys.push_back(p.fragment.module);
    return keys;
}

struct ReplayFile {
    uint64_t pack_id = 0;
    std::vector<ReplayModule> modules;
    std::vector<std::vector<uint8_t>> records;  // encoded ReplayPipeline, first-use order
};

inline std::vector<uint8_t> encode_replay_file(const ReplayFile& f) {
    using namespace replay_detail;
    std::vector<uint8_t> out;
    Writer w(&out);
    out.insert(out.end(), {'P', 'G', '6', 'R'});
    w.put(kReplayFormatVersion);
    w.put(kReplayLayoutVersion);
    w.put<uint32_t>(0);
    w.put(f.pack_id);
    w.put<uint32_t>(static_cast<uint32_t>(f.modules.size()));
    w.put<uint32_t>(static_cast<uint32_t>(f.records.size()));
    for (const ReplayModule& m : f.modules) {
        w.put(m.key);
        w.put(m.kind);
        if (m.kind == kReplayModulePack) {
            w.put(m.pack_hash);
            w.put(m.shift);
        } else {
            w.str(m.text);
        }
    }
    for (const auto& rec : f.records) {
        w.put<uint32_t>(static_cast<uint32_t>(rec.size()));
        out.insert(out.end(), rec.begin(), rec.end());
    }
    w.put(replay_fnv1a64(out.data(), out.size()));
    return out;
}

// False + *error for a foreign / damaged file, another version or another pack (`pack_id`, unless
// `require_pack_match` is false for cross-delta-pack fallback reuse by shader hash).
inline bool decode_replay_file(const uint8_t* data, size_t size, uint64_t pack_id, ReplayFile* out, std::string* error,
                               bool require_pack_match = true) {
    using namespace replay_detail;
    auto fail = [&](const char* m) {
        if (error) *error = m;
        return false;
    };
    if (size < 40 || std::memcmp(data, "PG6R", 4) != 0) return fail("not a pipeline replay file");
    uint64_t sum = 0;
    std::memcpy(&sum, data + size - 8, 8);
    if (sum != replay_fnv1a64(data, size - 8)) return fail("checksum mismatch (damaged file)");
    Reader r(data + 4, size - 12);
    uint32_t fmt = 0, layout = 0, reserved = 0, modules = 0, records = 0;
    ReplayFile f;
    r.get(&fmt);
    r.get(&layout);
    r.get(&reserved);
    r.get(&f.pack_id);
    if (fmt != kReplayFormatVersion) return fail("other format version");
    if (layout != kReplayLayoutVersion) return fail("other runtime layout version");
    if (require_pack_match && f.pack_id != pack_id) return fail("recorded with another shader pack");
    if (!r.count(&modules, 1u << 20) || !r.count(&records, static_cast<uint32_t>(kReplayMaxRecords)))
        return fail("bad counts");
    f.modules.resize(modules);
    for (ReplayModule& m : f.modules) {
        if (!r.get(&m.key) || !r.get(&m.kind)) return fail("truncated module");
        if (m.kind == kReplayModulePack) {
            if (!r.get(&m.pack_hash) || !r.get(&m.shift)) return fail("truncated module");
        } else if (m.kind != kReplayModuleText || !r.str(&m.text, kReplayMaxTextBytes)) {
            return fail("bad module");
        }
    }
    f.records.resize(records);
    for (auto& rec : f.records) {
        uint32_t len = 0;
        if (!r.count(&len, static_cast<uint32_t>(kReplayMaxRecordBytes))) return fail("bad record length");
        const uint8_t* p = r.at();
        if (!r.skip(len)) return fail("truncated record");
        rec.assign(p, p + len);
    }
    if (!r.done()) return fail("trailing bytes");
    *out = std::move(f);
    return true;
}

// Finds the most recently modified `pipeline-replay-*.pg6r` sibling in the same directory as
// `exact_path`, so a new delta shader pack can reuse the ~99% unchanged pipeline descriptors from
// the previous pack instead of starting cold.
inline std::string find_fallback_replay_file(const std::string& exact_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path exact(exact_path);
    const fs::path dir = exact.parent_path();
    if (dir.empty() || !fs::is_directory(dir, ec)) return {};
    const std::string exact_name = exact.filename().string();
    fs::path best;
    fs::file_time_type best_time{};
    bool found = false;
    for (const fs::directory_entry& de : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec)) continue;
        const std::string name = de.path().filename().string();
        if (name == exact_name) continue;
        constexpr const char kPrefix[] = "pipeline-replay-";
        constexpr const char kSuffix[] = ".pg6r";
        if (name.size() <= sizeof(kPrefix) - 1 + sizeof(kSuffix) - 1) continue;
        if (name.compare(0, sizeof(kPrefix) - 1, kPrefix) != 0) continue;
        if (name.compare(name.size() - (sizeof(kSuffix) - 1), sizeof(kSuffix) - 1, kSuffix) != 0) continue;
        const auto mtime = de.last_write_time(ec);
        if (ec) { ec.clear(); continue; }
        if (!found || mtime > best_time || (mtime == best_time && name > best.filename().string())) {
            best = de.path();
            best_time = mtime;
            found = true;
        }
    }
    return found ? best.string() : std::string();
}

// Filters a fallback ReplayFile to records whose pack-shader dependencies all exist in the active
// pack (`has_pack_hash(hash) == true`) and drops unreferenced modules. Returns kept record count.
template <class HasPackHash>
inline size_t filter_replay_file_for_pack(ReplayFile* f, HasPackHash&& has_pack_hash) {
    if (!f) return 0;
    std::unordered_map<uint64_t, const ReplayModule*> by_key;
    by_key.reserve(f->modules.size());
    for (const ReplayModule& m : f->modules) by_key.emplace(m.key, &m);
    std::vector<std::vector<uint8_t>> kept;
    kept.reserve(f->records.size());
    std::unordered_set<uint64_t> used_keys;
    for (auto& rec : f->records) {
        ReplayPipeline p;
        if (!decode_replay_pipeline(rec.data(), rec.size(), &p)) continue;
        const std::vector<uint64_t> keys = replay_module_keys(p);
        bool ok = true;
        for (uint64_t k : keys) {
            auto it = by_key.find(k);
            if (it == by_key.end()) { ok = false; break; }
            if (it->second->kind == kReplayModulePack && !has_pack_hash(it->second->pack_hash)) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (uint64_t k : keys) used_keys.insert(k);
        kept.push_back(std::move(rec));
    }
    std::vector<ReplayModule> kept_mods;
    kept_mods.reserve(used_keys.size());
    for (ReplayModule& m : f->modules) {
        if (used_keys.count(m.key)) kept_mods.push_back(std::move(m));
    }
    f->records = std::move(kept);
    f->modules = std::move(kept_mods);
    return f->records.size();
}

// Writes through a temporary file and a rename (a crash never leaves a torn file); creates the directory.
inline bool write_replay_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path target(path);
    if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
    const fs::path tmp(path + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) {
            out.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, target, ec);
    if (ec) fs::remove(tmp, ec);
    return !ec;
}

inline bool read_replay_file(const std::string& path, std::vector<uint8_t>* out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff size = in.tellg();
    if (size < 0) return false;
    out->resize(static_cast<size_t>(size));
    in.seekg(0);
    return size == 0 || static_cast<bool>(in.read(reinterpret_cast<char*>(out->data()), size));
}

// What this run's title created (first-use order) plus what the loaded file holds. Thread-safe: the
// executor notes creations, the replay workers read the loaded list and mark progress.
class ReplayRecorder {
public:
    // Loaded file: its records are replayed and, if this run does not reach them, kept by snapshot().
    void load(ReplayFile f) {
        std::lock_guard<std::mutex> lock(mu_);
        for (ReplayModule& m : f.modules) {
            if (m.kind == kReplayModuleText) text_bytes_ += m.text.size();
            else pack_hashes_.insert(m.pack_hash);
            modules_.try_emplace(m.key, std::move(m));
        }
        for (auto& rec : f.records) {
            const uint64_t h = replay_fnv1a64(rec.data(), rec.size());
            if (!loaded_index_.try_emplace(h, loaded_.size()).second) continue;
            loaded_.push_back(std::move(rec));
        }
        loaded_state_.assign(loaded_.size(), 0);
    }

    // The title created a pipeline with this descriptor (its modules' sources in `modules`). True when it
    // is new this run. False also when the record does not fit the bounds (then it is not kept).
    bool note(const ReplayPipeline& p, const std::vector<ReplayModule>& modules) {
        std::vector<uint8_t> rec = encode_replay_pipeline(p);
        const uint64_t h = replay_fnv1a64(rec.data(), rec.size());
        std::lock_guard<std::mutex> lock(mu_);
        if (!seen_.insert(h).second) return false;
        if (auto it = loaded_index_.find(h); it != loaded_index_.end()) {
            ++hits_;
            if (loaded_state_[it->second] == 2) ++ready_hits_;
        }
        for (const ReplayModule& m : modules)
            if (m.kind == kReplayModulePack) pack_hashes_.insert(m.pack_hash);
        if (order_.size() >= kReplayMaxRecords || rec.size() > kReplayMaxRecordBytes) return false;
        for (const ReplayModule& m : modules) {
            if (modules_.count(m.key)) continue;
            if (m.kind == kReplayModuleText) {
                if (text_bytes_ + m.text.size() > kReplayMaxTextBytes) return false;
                text_bytes_ += m.text.size();
            }
            modules_.emplace(m.key, m);
        }
        order_.push_back(std::move(rec));
        dirty_ = true;
        return true;
    }

    // True when a pipeline built from shader pack entry `pack_hash` was created, in this run or in the run that
    // wrote the loaded file (only successful creations are noted): Dawn's blob cache then holds that compile.
    bool has_pack_module(uint64_t pack_hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        return pack_hashes_.count(pack_hash) != 0;
    }

    size_t loaded_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return loaded_.size();
    }
    // Loaded record `i` with its modules (false past the end or for an undecodable record).
    bool loaded_record(size_t i, ReplayPipeline* p, std::vector<ReplayModule>* modules) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (i >= loaded_.size() || !decode_replay_pipeline(loaded_[i].data(), loaded_[i].size(), p)) return false;
        modules->clear();
        for (uint64_t k : replay_module_keys(*p)) {
            auto it = modules_.find(k);
            if (it == modules_.end()) return false;
            modules->push_back(it->second);
        }
        return true;
    }
    // Replay progress of loaded record `i`: 1 building, 2 built, 3 failed.
    void mark_loaded(size_t i, uint8_t state) {
        std::lock_guard<std::mutex> lock(mu_);
        if (i < loaded_state_.size()) loaded_state_[i] = state;
    }

    // This run's records in first-use order, then the loaded ones it did not reach (bounded).
    ReplayFile snapshot(uint64_t pack_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        ReplayFile f;
        f.pack_id = pack_id;
        f.records = order_;
        for (size_t i = 0; i < loaded_.size() && f.records.size() < kReplayMaxRecords; ++i) {
            if (loaded_state_[i] == 3) continue;  // failed to build: do not carry it on
            if (!seen_.count(replay_fnv1a64(loaded_[i].data(), loaded_[i].size()))) f.records.push_back(loaded_[i]);
        }
        std::unordered_set<uint64_t> used;
        for (const auto& rec : f.records) {
            ReplayPipeline p;
            if (!decode_replay_pipeline(rec.data(), rec.size(), &p)) continue;
            for (uint64_t k : replay_module_keys(p))
                if (used.insert(k).second)
                    if (auto it = modules_.find(k); it != modules_.end()) f.modules.push_back(it->second);
        }
        return f;
    }

    // True once since the last call when something new was noted.
    bool take_dirty() {
        std::lock_guard<std::mutex> lock(mu_);
        const bool d = dirty_;
        dirty_ = false;
        return d;
    }

    struct Counts {
        uint64_t recorded = 0;    // distinct descriptors the title created this run
        uint64_t hits = 0;        // ... that the loaded file held (the replay would build the same one)
        uint64_t ready_hits = 0;  // ... whose replay build had finished when the title created it
    };
    Counts counts() const {
        std::lock_guard<std::mutex> lock(mu_);
        return {seen_.size(), hits_, ready_hits_};
    }
    // Module text held (the boot report's host_memory owners).
    size_t text_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return text_bytes_;
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, ReplayModule> modules_;
    std::vector<std::vector<uint8_t>> loaded_;
    std::vector<uint8_t> loaded_state_;
    std::unordered_map<uint64_t, size_t> loaded_index_;
    std::vector<std::vector<uint8_t>> order_;
    std::unordered_set<uint64_t> seen_;
    std::unordered_set<uint64_t> pack_hashes_;  // pack entries of loaded and noted pipelines
    size_t text_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t ready_hits_ = 0;
    bool dirty_ = false;
};

}  // namespace playgta6::gpu::native_exec
