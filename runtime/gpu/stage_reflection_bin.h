// Ranged binary stage reflection (`<pack>.reflect.bin`, ROADMAP B3).
//
// The browser used to read the whole `<pack>.reflect.json` (~200 MB for the full game) into Wasm
// memory and parse all ~40k stages up front, although a boot looks up only the stages it draws
// with. `.reflect.bin` (written by tools/reflect_bin.py, which documents the layout) carries the
// same stages behind a sorted 24-byte-per-stage index: the loader reads the header and the index
// once, and a stage's record is read by byte range and parsed on its first lookup. The browser boot
// also prefetches all records in the background from a few large sequential reads (a lookup costs a
// host round trip, and the title creates thousands of PSOs while it loads), never holding more than
// one chunk of raw records.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/stage_reflection.h"

namespace playgta6::gpu {

inline constexpr char kStageReflectionBinMagic[8] = {'P', 'G', '6', 'R', 'B', 'I', 'N', '\0'};
inline constexpr uint32_t kStageReflectionBinFormat = 1;
inline constexpr uint32_t kStageReflectionBinRecordJson = 1;  // one compact JSON stage object per record
inline constexpr size_t kStageReflectionBinHeaderBytes = 64;
inline constexpr size_t kStageReflectionBinEntryBytes = 24;
inline constexpr uint32_t kStageReflectionBinMeshOutput = 1u;  // index flag: the stage has "mesh_output"
inline constexpr uint32_t kStageReflectionBinMaxStages = 1u << 22;
inline constexpr uint32_t kStageReflectionBinMaxRecordBytes = 16u << 20;
inline constexpr size_t kStageReflectionBinPrefetchChunkBytes = size_t{4} << 20;

struct StageReflectionBinHeader {
    uint32_t schema_version = 0;
    uint32_t stage_count = 0;
    uint64_t records_offset = 0;
    uint64_t records_size = 0;
    uint64_t source_json_bytes = 0;  // size of the `.reflect.json` it was made from
};

struct StageReflectionBinEntry {
    uint64_t key = 0;
    uint64_t offset = 0;  // relative to records_offset
    uint32_t size = 0;
    uint32_t flags = 0;
};

bool parse_stage_reflection_bin_header(std::span<const uint8_t> bytes, StageReflectionBinHeader* out,
                                       std::string* error);

// Index entries must be strictly ascending by key, and every record must lie inside the records.
bool parse_stage_reflection_bin_index(const StageReflectionBinHeader& header, std::span<const uint8_t> bytes,
                                      std::vector<StageReflectionBinEntry>* out, std::string* error);

// Parses one record (a stage object of sidecar version `schema_version`) into `out`.
bool parse_stage_reflection_record(uint64_t key, uint32_t schema_version, std::string_view record,
                                   StageReflection* out, std::string* error);

// Reads exactly `len` bytes of the `.reflect.bin` at file offset `offset`.
using StageReflectionRangeRead = std::function<bool(uint64_t offset, void* dst, size_t len)>;

// Reads the header and index through `read` and fills `out` (empty) as a lazy index: every key is
// present at once, and a stage's record is read through `read` (kept for the index's lifetime,
// called concurrently for different stages) and parsed on its first lookup. `on_error` gets a
// message for each record that fails to load (that stage is then reported absent). With
// `prefetch`, it receives a function that loads every stage not looked up yet from reads of about
// `chunk_bytes` and returns how many it loaded; `out` must outlive the call.
bool load_stage_reflection_bin(StageReflectionRangeRead read, StageReflectionIndex* out, std::string* error,
                               StageReflectionBinHeader* header_out = nullptr,
                               std::function<void(std::string_view)> on_error = {},
                               std::function<void(uint64_t resident_bytes)> on_resident = {},
                               std::function<size_t(size_t chunk_bytes)>* prefetch = nullptr);

// File access for open_stage_reflection_bin (the browser boot passes its HTTPFS callbacks).
struct StageReflectionBinFile {
    std::function<int32_t(std::string_view path)> open;  // < 0: missing
    std::function<int64_t(int32_t handle, uint64_t offset, void* dst, size_t len)> read;
    std::function<void(int32_t handle)> close;
    std::function<int64_t(std::string_view path)> stat;  // < 0: missing or unknown
    std::function<void(std::string_view message)> log;
    size_t prefetch_chunk_bytes = 0;  // > 0: prefetch all records on a background thread (logged)
};

// Opens `<pack_path>.reflect.bin` as a lazy index (above), keeping the file open for the index's
// lifetime, and reports the index's resident bytes as os::HostOwner::kStageReflection. False when
// the file is missing, invalid (logged), or stale: made from another `.reflect.json` than the one
// beside it (logged; the caller then reads the JSON).
bool open_stage_reflection_bin(const StageReflectionBinFile& io, const std::string& pack_path,
                               std::shared_ptr<StageReflectionIndex>* out);

}  // namespace playgta6::gpu
