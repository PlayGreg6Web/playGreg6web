#pragma once

// Shader pack index (G47): which shader identities a WGSL pack (.wgsl.pack, "WGPK", read on the
// WebGPU side by web/workers/wgsl_pack_loader.js) can resolve. The native layer never compiles
// WGSL: it only needs the keys, to decide which pipeline stages are resolved and to emit
// CreateShaderModule packets whose code is the hash-only string "0x%016x", which the WebGPU worker
// resolves from its loaded pack.
//
// WGPK layout (little endian): header {char magic[4] "WGPK", u32 version (1), u32 entry_count,
// u32 flags}, then entry_count entries {u64 hash, u8 stage (1 vertex, 2 fragment, 3 compute),
// u8 reserved[3], u32 offset, u32 length} (20 bytes each); payloads are UTF-8 WGSL.
//
// WGPK v2 (packs larger than 4 GiB): identical 16-byte header with version == 2; entries are 24
// bytes {u64 hash, u8 stage, u8 reserved[3], u32 length, u64 offset}. Per-shader payloads stay
// below 4 GiB (u32 length) while the file offset is 64-bit. v1 packs stay valid unchanged.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace playgta6::gpu {

inline constexpr size_t kShaderPackHeaderBytes = 16;
inline constexpr size_t kShaderPackEntryBytes = 20;     // v1 entry size
inline constexpr size_t kShaderPackEntryBytesV2 = 24;    // v2 entry size (64-bit offset)

// Entry record size for a WGPK version (20 for v1, 24 for v2); 0 for unsupported versions.
size_t shader_pack_entry_bytes(uint32_t version);

enum class PackStage : uint8_t { Vertex = 1, Fragment = 2, Compute = 3 };

// Inspection only: these records are not accepted by the runtime pack index.
enum class V3RecordStatus : uint8_t { Wgsl = 0, Rejected = 1 };
struct V3InspectionEntry {
    uint64_t hash;
    PackStage stage;
    V3RecordStatus status;
    uint16_t reason;
    std::string text;
};
bool inspect_shader_pack_v3(const uint8_t* data, size_t size,
                            std::vector<V3InspectionEntry>* out, std::string* error);

// Pack key -> stage. A key present for several stages keeps the first.
using ShaderPackIndex = std::unordered_map<uint64_t, PackStage>;
// Pack key -> WGSL byte length from the WGPK TOC (used to prioritize heavy shaders during prewarm).
using ShaderPackSizes = std::unordered_map<uint64_t, uint32_t>;

// Parses and validates the 16-byte WGPK header ("WGPK" magic, version 1 or 2) and writes the entry
// count to `out_count` and, when non-null, the version to `out_version`. False + message when
// malformed.
bool parse_shader_pack_header(const uint8_t* data,
                              size_t size,
                              uint32_t* out_count,
                              std::string* error,
                              uint32_t* out_version = nullptr);

// Parses the header and entry table from a TOC-only (or full-file) buffer without reading WGSL
// payloads. Validates magic, version 1/2, `toc_size >= 16 + count * entry_bytes(version)`, entry stages in 1..3, zero reserved bytes,
// non-overflowing `offset + length` (32-bit for v1, 64-bit for v2), and `offset >= toc bytes` (unless `length == 0`).
// When `total_file_size > 0`, also validates `uint64_t{offset} + length <= total_file_size`.
// When `out_sizes` is non-null, also records each key's WGSL byte length.
bool parse_shader_pack_index_toc(const uint8_t* toc_data,
                                 size_t toc_size,
                                 uint64_t total_file_size,
                                 ShaderPackIndex* out,
                                 std::string* error,
                                 ShaderPackSizes* out_sizes = nullptr);

// Parses the header and entry table of a complete in-memory pack (payloads are not read).
// Equivalent to `parse_shader_pack_index_toc(data, size, size, out, error, out_sizes)`.
bool parse_shader_pack_index(const uint8_t* data,
                             size_t size,
                             ShaderPackIndex* out,
                             std::string* error,
                             ShaderPackSizes* out_sizes = nullptr);

// The hash-only CreateShaderModule code for a pack key ("0x" + 16 lowercase hex digits).
std::string pack_key_code(uint64_t key);
// The same with a @group(0) binding renumbering (StageReflection::group0_binding_shift): with a
// nonzero shift, `wgpk:0x<16 hex>;group0_binding_shift=<n>`, which the native executor resolves
// from its pack and renumbers (shift_wgsl_group0_bindings); shift 0 is pack_key_code(key).
std::string pack_key_code(uint64_t key, uint32_t group0_binding_shift);

// Deterministic CreateShaderModule ids for pack modules. A pack key's id is kPackModuleIdBase + its rank
// among the pack's keys in ascending order, so it does not depend on which thread (the pipeline prewarm
// thread or the title) reaches the module first: captures of two runs carry the same module ids.
// Ids below kPackModuleIdBase belong to the Device's sequential allocator.
inline constexpr uint32_t kPackModuleIdBase = 0x40000000u;

class PackModuleTable {
public:
    explicit PackModuleTable(const ShaderPackIndex& pack);
    // Id of `key`'s module, building it with `create(id)` exactly once (the first caller runs it, a
    // concurrent caller waits and gets the same id). 0 when `key` is not a pack key.
    uint32_t get_or_create(uint64_t key, const std::function<void(uint32_t id)>& create);
    // Deterministic id of `key` without creating it; 0 when not a pack key.
    uint32_t id_of(uint64_t key) const;
    // Pack key of module id `id` (the inverse of id_of); 0 when `id` is not a pack module id.
    uint64_t key_of(uint32_t id) const;
    size_t created() const;

private:
    std::vector<uint64_t> keys_;      // ascending: keys_[id - kPackModuleIdBase]
    std::vector<uint32_t> index_table_;  // open-addressed: slot holds (index + 1), 0 = empty
    size_t index_mask_ = 0;
    std::unique_ptr<std::atomic<uint8_t>[]> built_flags_;  // 0 = unbuilt, 1 = built (release/acquire)
    std::atomic<size_t> created_count_{0};
    mutable std::mutex mutex_;
};

}  // namespace playgta6::gpu
