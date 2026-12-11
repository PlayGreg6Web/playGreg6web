#include "gpu/stage_reflection_bin.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>

#include "os/host_memory.h"

namespace playgta6::gpu {

namespace {

uint32_t load_u32(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}

uint64_t load_u64(const uint8_t* p) { return uint64_t{load_u32(p)} | (uint64_t{load_u32(p + 4)} << 32); }

uint64_t stage_heap_bytes(const StageReflection& r) {
    return r.vertex_inputs.heap_bytes() + r.bindings.heap_bytes() + r.vs_outputs.heap_bytes() +
           r.ps_inputs.heap_bytes() + r.address_sources.heap_bytes();
}

void report_record_error(const std::function<void(std::string_view)>& on_error, uint64_t key, const std::string& err) {
    if (on_error) {
        char key_text[24];
        std::snprintf(key_text, sizeof(key_text), "0x%016" PRIx64, key);
        on_error(std::string("stage ") + key_text + ": " + err);
    }
}

}  // namespace

void StageReflectionIndex::make_lazy(std::function<bool(size_t, uint64_t, StageReflection*)> load,
                                     std::function<void(uint64_t)> on_resident) {
    auto state = std::make_unique<StageReflectionLazyState>();
    state->load = std::move(load);
    state->on_resident = std::move(on_resident);
    state->slot_state = std::make_unique<std::atomic<uint8_t>[]>(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        state->slot_state[i].store(0u, std::memory_order_relaxed);
    }
    lazy_ = std::move(state);
}

bool StageReflectionIndex::load_slot(size_t slot) const noexcept {
    const StageReflectionLazyState& st = *lazy_;
    const uint64_t key = entries_[slot].first;
    return fill_slot(slot, [&](StageReflection* out) { return st.load && st.load(slot, key, out); }, /*wait=*/true);
}

bool StageReflectionIndex::prefill_slot(size_t slot,
                                        const std::function<bool(StageReflection* out)>& parse) const noexcept {
    return lazy_ != nullptr && slot < entries_.size() && fill_slot(slot, parse, /*wait=*/false);
}

bool StageReflectionIndex::fill_slot(size_t slot, const std::function<bool(StageReflection* out)>& parse,
                                     bool wait) const noexcept {
    StageReflectionLazyState& st = *lazy_;
    std::atomic<uint8_t>& state = st.slot_state[slot];
    uint8_t cur = 0u;
    if (!state.compare_exchange_strong(cur, 3u, std::memory_order_acquire)) {
        if (!wait) {
            return false;
        }
        if (cur == 3u) {  // another thread is loading this stage
            std::unique_lock<std::mutex> lock(st.mu);
            st.loaded_cv.wait(lock, [&] { return state.load(std::memory_order_acquire) != 3u; });
            cur = state.load(std::memory_order_acquire);
        }
        return cur == 1u;
    }
    // This thread owns the slot until it publishes 1 or 2; the read and parse run without `mu`, so
    // first lookups of other stages (the title's PSO job threads) load in parallel. The index
    // object itself is never const (it is created mutable and shared as const).
    auto& entry = const_cast<value_type&>(entries_[slot]);
    StageReflection parsed;
    const bool ok = parse(&parsed);
    if (ok) {
        entry.second = std::move(parsed);
    }
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (ok) {
            st.resident_bytes += sizeof(value_type) + stage_heap_bytes(entry.second);
            st.loaded.fetch_add(1, std::memory_order_relaxed);
            if (st.on_resident) {
                st.on_resident(st.resident_bytes);
            }
        } else {
            st.failed.fetch_add(1, std::memory_order_relaxed);
        }
        state.store(ok ? 1u : 2u, std::memory_order_release);
    }
    st.loaded_cv.notify_all();
    return ok;
}

bool parse_stage_reflection_bin_header(std::span<const uint8_t> bytes, StageReflectionBinHeader* out,
                                       std::string* error) {
    if (bytes.size() < kStageReflectionBinHeaderBytes) {
        *error = "truncated header";
        return false;
    }
    const uint8_t* p = bytes.data();
    if (std::memcmp(p, kStageReflectionBinMagic, sizeof(kStageReflectionBinMagic)) != 0) {
        *error = "bad magic";
        return false;
    }
    const uint32_t format = load_u32(p + 8);
    const uint32_t encoding = load_u32(p + 20);
    if (format != kStageReflectionBinFormat || encoding != kStageReflectionBinRecordJson) {
        *error = "unsupported format " + std::to_string(format) + " / record encoding " + std::to_string(encoding);
        return false;
    }
    StageReflectionBinHeader h;
    h.schema_version = load_u32(p + 12);
    h.stage_count = load_u32(p + 16);
    h.records_offset = load_u64(p + 24);
    h.records_size = load_u64(p + 32);
    h.source_json_bytes = load_u64(p + 40);
    if (h.schema_version < kStageReflectionVersion || h.schema_version > kStageReflectionMaxVersion) {
        *error = "unsupported reflection version " + std::to_string(h.schema_version);
        return false;
    }
    if (h.stage_count > kStageReflectionBinMaxStages) {
        *error = "too many stages";
        return false;
    }
    if (h.records_offset != kStageReflectionBinHeaderBytes + uint64_t{h.stage_count} * kStageReflectionBinEntryBytes) {
        *error = "records offset does not follow the index";
        return false;
    }
    *out = h;
    return true;
}

bool parse_stage_reflection_bin_index(const StageReflectionBinHeader& header, std::span<const uint8_t> bytes,
                                      std::vector<StageReflectionBinEntry>* out, std::string* error) {
    if (bytes.size() != size_t{header.stage_count} * kStageReflectionBinEntryBytes) {
        *error = "index size does not match the stage count";
        return false;
    }
    out->clear();
    out->reserve(header.stage_count);
    for (uint32_t i = 0; i < header.stage_count; ++i) {
        const uint8_t* p = bytes.data() + size_t{i} * kStageReflectionBinEntryBytes;
        StageReflectionBinEntry e{load_u64(p), load_u64(p + 8), load_u32(p + 16), load_u32(p + 20)};
        if (!out->empty() && e.key <= out->back().key) {
            *error = "index keys are not strictly ascending";
            return false;
        }
        if (e.size == 0 || e.size > kStageReflectionBinMaxRecordBytes || e.offset > header.records_size ||
            e.size > header.records_size - e.offset) {
            *error = "record " + std::to_string(i) + " lies outside the records";
            return false;
        }
        out->push_back(e);
    }
    return true;
}

bool parse_stage_reflection_record(uint64_t key, uint32_t schema_version, std::string_view record,
                                   StageReflection* out, std::string* error) {
    char key_text[24];
    std::snprintf(key_text, sizeof(key_text), "0x%016" PRIx64, key);
    std::string doc;
    doc.reserve(record.size() + 96);
    doc += R"({"schema":"playgta6-stage-reflection","version":)";
    doc += std::to_string(schema_version);
    doc += R"(,"stages":{")";
    doc += key_text;
    doc += "\":";
    doc += record;
    doc += "}}";
    StageReflectionIndex one;
    if (!parse_stage_reflection_json(doc, &one, error)) {
        return false;
    }
    auto it = one.find(key);
    if (one.size() != 1 || it == one.end()) {
        *error = "record did not parse to its stage";
        return false;
    }
    *out = std::move(it->second);
    return true;
}

bool load_stage_reflection_bin(StageReflectionRangeRead read, StageReflectionIndex* out, std::string* error,
                               StageReflectionBinHeader* header_out, std::function<void(std::string_view)> on_error,
                               std::function<void(uint64_t)> on_resident,
                               std::function<size_t(size_t chunk_bytes)>* prefetch) {
    uint8_t head[kStageReflectionBinHeaderBytes];
    if (!read || !read(0, head, sizeof(head))) {
        *error = "cannot read the header";
        return false;
    }
    StageReflectionBinHeader header;
    if (!parse_stage_reflection_bin_header(head, &header, error)) {
        return false;
    }
    std::vector<uint8_t> index_bytes(size_t{header.stage_count} * kStageReflectionBinEntryBytes);
    if (!index_bytes.empty() && !read(kStageReflectionBinHeaderBytes, index_bytes.data(), index_bytes.size())) {
        *error = "cannot read the index";
        return false;
    }
    auto entries = std::make_shared<std::vector<StageReflectionBinEntry>>();
    if (!parse_stage_reflection_bin_index(header, index_bytes, entries.get(), error)) {
        return false;
    }
    std::vector<uint8_t>().swap(index_bytes);

    out->clear();
    out->reserve(entries->size());
    for (const StageReflectionBinEntry& e : *entries) {
        StageReflection seed;
        seed.has_mesh_output = (e.flags & kStageReflectionBinMeshOutput) != 0;
        out->append_unsorted(e.key, std::move(seed));
    }
    // Keys are strictly ascending, so slot i of the index is entry i.
    const uint64_t records_offset = header.records_offset;
    const uint32_t schema_version = header.schema_version;
    if (prefetch != nullptr) {
        *prefetch = [index = out, read, entries, records_offset, schema_version, on_error](size_t chunk_bytes) {
            // Records in file order, read in chunks of about `chunk_bytes` and parsed from memory.
            std::vector<uint32_t> order(entries->size());
            for (uint32_t i = 0; i < order.size(); ++i) {
                order[i] = i;
            }
            std::sort(order.begin(), order.end(),
                      [&](uint32_t a, uint32_t b) { return (*entries)[a].offset < (*entries)[b].offset; });
            std::vector<char> chunk;
            size_t filled = 0;
            for (size_t i = 0; i < order.size();) {
                const uint64_t start = (*entries)[order[i]].offset;
                uint64_t end = start + (*entries)[order[i]].size;
                size_t j = i + 1;
                for (; j < order.size(); ++j) {
                    const StageReflectionBinEntry& e = (*entries)[order[j]];
                    if (e.offset + e.size - start > chunk_bytes) {
                        break;
                    }
                    end = std::max<uint64_t>(end, e.offset + e.size);
                }
                chunk.resize(static_cast<size_t>(end - start));
                if (!read(records_offset + start, chunk.data(), chunk.size())) {
                    return filled;  // the rest loads on first lookup
                }
                for (; i < j; ++i) {
                    const StageReflectionBinEntry& e = (*entries)[order[i]];
                    const std::string_view record(chunk.data() + (e.offset - start), e.size);
                    const bool ok = index->prefill_slot(order[i], [&](StageReflection* dst) {
                        std::string err;
                        if (parse_stage_reflection_record(e.key, schema_version, record, dst, &err)) {
                            return true;
                        }
                        report_record_error(on_error, e.key, err);
                        return false;
                    });
                    filled += ok ? 1u : 0u;
                }
            }
            return filled;
        };
    }
    out->make_lazy(
        [read = std::move(read), entries, records_offset, schema_version, on_error = std::move(on_error)](
            size_t slot, uint64_t key, StageReflection* dst) -> bool {
            const StageReflectionBinEntry& e = (*entries)[slot];
            std::string record(e.size, '\0');
            std::string err;
            if (e.key != key) {
                err = "index slot mismatch";
            } else if (!read(records_offset + e.offset, record.data(), record.size())) {
                err = "cannot read the record";
            } else if (parse_stage_reflection_record(key, schema_version, record, dst, &err)) {
                return true;
            }
            report_record_error(on_error, key, err);
            return false;
        },
        std::move(on_resident));
    if (header_out != nullptr) {
        *header_out = header;
    }
    return true;
}

bool open_stage_reflection_bin(const StageReflectionBinFile& io, const std::string& pack_path,
                               std::shared_ptr<StageReflectionIndex>* out) {
    const std::string bin_path = pack_path + ".reflect.bin";
    const auto log = [&io](const std::string& m) {
        if (io.log) {
            io.log(m);
        }
    };
    const int32_t handle = io.open ? io.open(bin_path) : -1;
    if (handle < 0) {
        return false;
    }
    std::shared_ptr<int32_t> file(new int32_t(handle), [close = io.close](int32_t* h) {
        if (close) {
            close(*h);
        }
        delete h;
    });
    auto read = [read_fn = io.read, file](uint64_t offset, void* dst, size_t len) {
        for (auto* p = static_cast<uint8_t*>(dst); len > 0;) {
            const int64_t n = read_fn(*file, offset, p, len);
            if (n <= 0 || static_cast<uint64_t>(n) > len) {
                return false;
            }
            p += n;
            offset += static_cast<uint64_t>(n);
            len -= static_cast<size_t>(n);
        }
        return true;
    };
    auto reflection = std::make_shared<StageReflectionIndex>();
    auto slot_bytes = std::make_shared<uint64_t>(0);
    StageReflectionBinHeader header;
    std::string error;
    std::function<size_t(size_t)> prefetch;
    const bool ok = load_stage_reflection_bin(
        read, reflection.get(), &error, &header,
        [log_fn = io.log, bin_path](std::string_view m) {
            if (log_fn) {
                log_fn(bin_path + ": " + std::string(m));
            }
        },
        [slot_bytes](uint64_t loaded) {
            os::host_memory_set_owner_bytes(os::HostOwner::kStageReflection, *slot_bytes + loaded);
        },
        io.prefetch_chunk_bytes != 0 ? &prefetch : nullptr);
    if (!ok) {
        log(bin_path + " invalid: " + error);
        return false;
    }
    const int64_t json_bytes = io.stat ? io.stat(pack_path + ".reflect.json") : -1;
    if (json_bytes >= 0 && static_cast<uint64_t>(json_bytes) != header.source_json_bytes) {
        log(bin_path + " is stale (made from another .reflect.json); not used");
        return false;
    }
    *slot_bytes = uint64_t{reflection->capacity()} * sizeof(StageReflectionIndex::value_type) +
                  uint64_t{header.stage_count} * sizeof(StageReflectionBinEntry);
    os::host_memory_set_owner_bytes(os::HostOwner::kStageReflection, *slot_bytes);
    log(bin_path + " indexed (" + std::to_string(reflection->size()) + " stage(s), each loaded on first use)");
    if (prefetch) {
        // One-by-one first-use loads cost a host round trip each, and the title creates thousands of
        // PSOs while it loads; fill the index from bulk reads in the background instead.
        std::thread([index = reflection, prefetch = std::move(prefetch), chunk = io.prefetch_chunk_bytes,
                     log_fn = io.log, bin_path] {
            const auto start = std::chrono::steady_clock::now();
            const size_t filled = prefetch(chunk);
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
            if (log_fn) {
                log_fn(bin_path + " prefetched " + std::to_string(filled) + " of " + std::to_string(index->size()) +
                       " stage(s) in " + std::to_string(ms) + " ms");
            }
        }).detach();
    }
    *out = std::move(reflection);
    return true;
}

}  // namespace playgta6::gpu
