#pragma once

// Census of the guest's storage textures (#2419): which live host textures carry STORAGE_BINDING
// without being a render target or depth target, grouped by shape, and how many of them share guest
// memory with another live texture (a placed resource aliasing another in one heap range, or an
// address texture made for a UAV descriptor over a resource's memory). The texture budget cannot
// evict these, so the census says which are duplicates and which are the title's own targets.
//
// Pure bookkeeping over a snapshot (Device::census_textures): no locks, no GPU objects.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::gpu {

struct CensusTexture {
    uint32_t id = 0;
    uint64_t va = 0;      // guest memory the texture lives in (0: none / a fake descriptor range)
    uint64_t bytes = 0;   // host bytes of the whole chain
    uint32_t format = 0;  // created WebGPU format (pso::WgpuTextureFormat)
    uint32_t dxgi_format = 0;
    uint32_t width = 0, height = 0, depth = 1, mips = 1;
    uint8_t dimension = 0;     // GpuTextureDimension
    bool storage = false;      // STORAGE_BINDING
    bool render_target = false;
    bool depth_stencil = false;
    bool address_texture = false;  // made for a descriptor at an address, not by a CreateResource
    // A bridge intermediate (state_bridge storage redirect): a storage copy of texture `source` in another
    // format, or the colour twin of a depth / stencil plane (`depth_twin`). `used_bytes`: the bytes of the
    // levels it was used at (the rest of its chain was never stored to).
    bool intermediate = false;
    bool depth_twin = false;
    uint32_t source = 0;
    uint64_t used_bytes = 0;
    uint32_t idle_samples = 0;  // intermediates: census samples (kCensusPresents apart) since last bound
};

// Bits per texel of an uncompressed WebGPU format, from its name ("rgba16float" 64, "rg11b10ufloat" 32);
// 0 for names it cannot read (block-compressed, depth).
uint32_t census_format_bits(const char* name) noexcept;

struct CensusShape {
    uint32_t format = 0, dxgi_format = 0, width = 0, height = 0, depth = 1, mips = 1;
    uint8_t dimension = 0;
    uint64_t textures = 0, bytes = 0;
    uint64_t aliased = 0;  // of them, sharing guest memory with another live texture
    uint64_t intermediates = 0;
};

struct StorageTextureCensus {
    uint64_t textures = 0, bytes = 0;  // storage-only textures (no render target / depth)
    uint64_t address_textures = 0, address_bytes = 0;
    // Bridge intermediates among them; the depth / stencil twins of those; and the bytes of the levels
    // no redirect ever stored to.
    uint64_t intermediates = 0, intermediate_bytes = 0;
    uint64_t depth_twins = 0, depth_twin_bytes = 0;
    uint64_t intermediate_unused_bytes = 0;
    uint64_t intermediate_sources_released = 0;  // intermediates whose source texture is no longer registered
    // Intermediates no dispatch / draw bound since the previous sample (kCensusPresents presents), and
    // since kCensusIdleLongSamples samples: what releasing idle ones (re-made on the next use) would free.
    uint64_t intermediate_idle = 0, intermediate_idle_bytes = 0;
    uint64_t intermediate_idle_long = 0, intermediate_idle_long_bytes = 0;
    uint64_t mip_chained = 0;  // with 2+ levels
    // Sharing guest memory with another live texture: any, one of the identical shape, one that is
    // not a storage texture (a sampled / render target texture over the same memory).
    uint64_t aliased = 0, aliased_bytes = 0;
    uint64_t aliased_same_shape = 0, aliased_same_shape_bytes = 0;
    uint64_t aliased_non_storage = 0, aliased_non_storage_bytes = 0;
    uint64_t all_textures = 0, all_bytes = 0;  // every texture in the snapshot, for scale
    std::vector<CensusShape> top;              // largest shapes by bytes
    std::string json() const;
};

StorageTextureCensus build_storage_census(std::vector<CensusTexture> textures, size_t top_n = 16);

// The run's census with the most storage bytes (the device samples one every kCensusPresents
// presents): note_storage_census keeps it, storage_census_peak_json reports it ("{}" before any).
inline constexpr uint64_t kCensusPresents = 120;
inline constexpr uint32_t kCensusIdleLongSamples = 5;
void note_storage_census(StorageTextureCensus census);
std::string storage_census_peak_json();

// Bounded table of storage-texture format mismatches (`storage_views_format_mismatch`) and
// untwinned depth UAVs (`storage_views_depth_untwinned`), keyed by
// (shader_hash, stage, group, binding, guest_dxgi, wgpu_format, declared_storage_format, kind).
enum class StorageFormatHintKind : uint8_t {
    FormatMismatch = 0,
    DepthUntwinned = 1,
};

struct StorageFormatHint {
    uint64_t shader_hash = 0;
    uint8_t stage = 0;                       // GpuShaderStageBits (1=vs, 2=ps, 4=cs)
    uint8_t group = 0;                       // bind group index (0..3)
    uint32_t binding = 0;                    // @binding(N)
    uint32_t guest_dxgi = 0;                 // guest DXGI_FORMAT
    uint8_t wgpu_format = 0;                 // actual host WgpuTextureFormat
    uint8_t declared_storage_format = 0;     // shader's declared WgpuTextureFormat
    uint8_t recommended_storage_format = 0;  // recommended WgpuTextureFormat for offline hints
    StorageFormatHintKind kind = StorageFormatHintKind::FormatMismatch;
    uint64_t hits = 0;
};

inline constexpr size_t kMaxStorageFormatHints = 4096;

void note_storage_format_hint(const StorageFormatHint& hint);
void reset_storage_format_hints();
std::vector<StorageFormatHint> snapshot_storage_format_hints();
// Empty string when zero hints were recorded; JSON object otherwise. Each entry's "shader_hash" is the
// stage's pack key (what `pack-rdna2 --storage-format-hints` matches): a recorded D3D12 shader id that
// resolved to a pack stage (pipeline_draw_table note_alias) is reported as that key, with the id kept in
// "dxil_hash".
std::string storage_format_hints_json();
// Count of distinct tracked storage-format hint entries (for change detection in boot_main).
size_t storage_format_hint_count();
// `storage_format_hints.json` document (`{"version":1,"hints":[...]}`) consumed directly by
// `playgta6-shaders pack-rdna2 --storage-format-hints`, deduplicated by (pack_key, group, binding)
// selecting the highest-hit valid recommended storage format with 16-hex zero-padded hashes.
std::string storage_format_hints_pack_json();

}  // namespace playgta6::gpu
