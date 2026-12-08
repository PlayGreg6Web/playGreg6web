#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/pso_cache.h"
#include "gpu/stage_reflection.h"

struct Pg6Program;

namespace playgta6::guest {
struct BootConfig;
}  // namespace playgta6::guest

namespace playgta6::boot {

inline constexpr char kPgimMagic[4] = {'P', 'G', 'I', 'M'};
inline constexpr size_t kPgimMagicBytes = 4;

// Default pso::WgpuFeature bitmask matching the optional WebGPU adapter features negotiated by
// web/workers/wgpu_device_recovery.js (OPTIONAL_ADAPTER_FEATURES) that the C++ GPU bridge gates
// on. Browser workers safely strip/fallback DepthClipControl, Float32Blendable, and
// DualSourceBlending per-device on GPUs lacking any of those optional features.
inline constexpr uint32_t kDefaultWasmWgpuFeatures =
    gpu::pso::WgpuFeature::TextureCompressionBc |
    gpu::pso::WgpuFeature::Depth32FloatStencil8 |
    gpu::pso::WgpuFeature::Rg11b10UfloatRenderable |
    gpu::pso::WgpuFeature::TextureFormatsTier1 |
    gpu::pso::WgpuFeature::Bgra8UnormStorage |
    gpu::pso::WgpuFeature::Float32Filterable |
    gpu::pso::WgpuFeature::DepthClipControl |
    gpu::pso::WgpuFeature::Float32Blendable |
    gpu::pso::WgpuFeature::DualSourceBlending;
// DirectStorage worker thread bounds and browser default (#2419, #663).
// Base steady-state default is 4 workers (keeping long-lived idle pthreads minimal under
// SPLIT_DEFAULT_PTHREAD_POOL_SIZE=16) with budget-gated burst scaling up to 6 workers under
// __EMSCRIPTEN__ (driving 6 of 8 HTTPFS mailbox lanes concurrently while keeping 2 lanes free
// for synchronous Win32 reads and enforcing exact total Wasm thread count <= 64, 3 pthreads
// below Chrome's 67-pthread crash wall; excess burst workers fast-retire in 250 ms).
// Explicit overrides allow up to 8 workers under __EMSCRIPTEN__ (matching all 8 HTTPFS lanes).
inline constexpr uint32_t kMinDStorageWorkerThreads = 1;
#ifdef __EMSCRIPTEN__
inline constexpr uint32_t kMaxDStorageWorkerThreads = 8;
#else
inline constexpr uint32_t kMaxDStorageWorkerThreads = 16;
#endif
inline constexpr uint32_t kDefaultDStorageWorkerThreads = 4;

constexpr uint32_t clamp_dstorage_worker_threads(uint32_t count) noexcept {
    if (count < kMinDStorageWorkerThreads) {
        return kMinDStorageWorkerThreads;
    }
    if (count > kMaxDStorageWorkerThreads) {
        return kMaxDStorageWorkerThreads;
    }
    return count;
}

// Default boot-time HTTPFS streaming chunk size (1 MiB) for manifest, PGIM, shader-pack TOC,
// and stage-reflection sidecar reads (#2419, #663). Keeps transient scratch bounded to 1 MiB
// while cutting Wasm->JS / SAB lane acquire cycles 16x vs 64 KiB on large sidecars.
inline constexpr size_t kDefaultHttpfsReadChunkBytes = 1024u * 1024u;

// Default direct-mode chunk cap for ScopedWin32HttpfsBridge (4 MiB, matching DirectStorage's
// 4 MiB coalesced span). Underlying HTTPFS transports (browser JS HttpfsMailboxClient and
// C++ HttpfsMailbox) still clamp each SAB transfer to the lane's actual payload_capacity
// (64 KiB by default, or smaller in custom mailbox tests) without overflowing (#2419, #663).
inline constexpr size_t kDefaultWin32HttpfsBridgeChunkBytes = 4u * 1024u * 1024u;
// Default HTTPFS shader pack probe paths (#2419, #663).
inline constexpr const char* kDefaultShaderPackPath = "shaders/splash.wgsl.pack";
inline constexpr const char* kDefaultMergedShaderPackPath = "shaders/merged.wgsl.pack";
inline constexpr const char* kDefaultFallbackShaderPackPath = "shaders/fallback.wgsl.pack";
// Default HTTPFS path for user-supplied BCPack texture tables (docs/BCPACK.md).
inline constexpr const char* kDefaultWasmBcpackTablesPath = "/data/bcpack.pg6bcpak";
// Hard upper bound for browser BCPack table reads (real v1 files are ~78 KiB).
inline constexpr size_t kMaxWasmBcpackTablesBytes = 4u * 1024u * 1024u;

using HttpfsOpenFn = std::function<int32_t(std::string_view rel_path)>;
using HttpfsReadFn = std::function<int64_t(int32_t handle, uint64_t offset, void* dst, size_t len)>;
using HttpfsCloseFn = std::function<void(int32_t handle)>;
using HttpfsStatFn = std::function<int64_t(std::string_view rel_path)>;
using LogFn = std::function<void(std::string_view message)>;

// Browser HTTPFS guest program loader. Streams `program-manifest.json` and `.pgim` images
// through `playgta6::os::httpfs_*` (or injected callbacks) and emits W40 BootTracer lines.
struct WasmBootConfig {
    std::string manifest_path = "boot/program-manifest.json";
    std::string fallback_pgim_path = "boot/guest.pgim";
    std::string shader_pack_path = kDefaultShaderPackPath;
    std::string fallback_shader_pack_path = kDefaultFallbackShaderPackPath;
    size_t read_chunk_bytes = kDefaultHttpfsReadChunkBytes;
    size_t max_file_bytes = 512 * 1024 * 1024;
    HttpfsOpenFn open_fn;   // empty: playgta6::os::httpfs_open
    HttpfsReadFn read_fn;   // empty: playgta6::os::httpfs_read
    HttpfsCloseFn close_fn; // empty: playgta6::os::httpfs_close
    LogFn log_fn;           // empty: playgta6::os::log
    // Opt-in pipeline dump directory (empty: disabled unless PG6_DUMP_PIPELINES env
    // or HTTPFS `shaders/dump_pipelines.flag` is present). Kept trailing for ABI safety.
    std::string dump_pipelines_dir;
    // Optional WebGPU device features (gpu::pso::WgpuFeature bits) forwarded to
    // DeviceOptions::bridge.features. Kept trailing for ABI safety.
    uint32_t wgpu_features = kDefaultWasmWgpuFeatures;
    // DirectStorage worker thread count (clamped to [kMinDStorageWorkerThreads,
    // kMaxDStorageWorkerThreads] by set_dstorage_worker_threads).
    uint32_t dstorage_worker_threads = kDefaultDStorageWorkerThreads;
    // Title arguments appended to the guest command line (a relaunch passes the title's new ones).
    std::string title_args;
    // Optional fast 1-roundtrip stat callback (empty: playgta6::os::httpfs_stat). Kept trailing.
    HttpfsStatFn stat_fn;
    // Optional HTTPFS path for user-supplied BCPack texture tables (default: "/data/bcpack.pg6bcpak";
    // empty string disables probing). Overridden by `bcpack_tables` in boot-options.json. Kept trailing.
    std::string bcpack_tables_path = kDefaultWasmBcpackTablesPath;
    // Optional explicit override for guest::BootConfig::present_pacing (-1: keep BootConfig /
    // boot-options.json default, which is false under __EMSCRIPTEN__ and true natively; 0: force
    // off; 1: force on, e.g. via --present-pacing=1). Kept trailing for ABI safety.
    int8_t present_pacing_override = -1;
    // Optional GPU texture residency budget override in MiB (0: keep BootConfig / boot-options.json
    // default; >0: applied when gpu_memory_budget_force is true or BootConfig has no explicit
    // budget, via --gpu-budget-mb=<N> / --gpu-budget-mb-force=<N>). Kept trailing for ABI safety.
    uint32_t gpu_memory_budget_mb_override = 0;
    bool gpu_memory_budget_force = false;
};

inline constexpr uint32_t kMinGpuMemoryBudgetMb = 256;
inline constexpr uint32_t kMaxGpuMemoryBudgetMb = 16384;

// Parses "--gpu-budget-mb=<N>" (adaptive default; boot-options.json wins) or
// "--gpu-budget-mb-force=<N>" (hard override, e.g. from ?gpuBudgetMb=). Clamps positive values to
// [kMinGpuMemoryBudgetMb, kMaxGpuMemoryBudgetMb]; returns false without mutating outputs otherwise.
constexpr bool parse_gpu_budget_mb_arg(std::string_view arg,
                                       uint32_t& mb_out,
                                       bool& force_out) noexcept {
    constexpr std::string_view kSoftPrefix = "--gpu-budget-mb=";
    constexpr std::string_view kForcePrefix = "--gpu-budget-mb-force=";
    bool force = false;
    std::string_view val;
    if (arg.size() > kForcePrefix.size() && arg.substr(0, kForcePrefix.size()) == kForcePrefix) {
        force = true;
        val = arg.substr(kForcePrefix.size());
    } else if (arg.size() > kSoftPrefix.size() && arg.substr(0, kSoftPrefix.size()) == kSoftPrefix) {
        force = false;
        val = arg.substr(kSoftPrefix.size());
    } else {
        return false;
    }
    uint64_t parsed = 0;
    for (const char ch : val) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        if (parsed <= kMaxGpuMemoryBudgetMb) {
            parsed = parsed * 10u + static_cast<uint64_t>(ch - '0');
        }
    }
    if (parsed == 0) {
        return false;
    }
    if (parsed < kMinGpuMemoryBudgetMb) {
        parsed = kMinGpuMemoryBudgetMb;
    } else if (parsed > kMaxGpuMemoryBudgetMb) {
        parsed = kMaxGpuMemoryBudgetMb;
    }
    mb_out = static_cast<uint32_t>(parsed);
    force_out = force;
    return true;
}

// Applies WasmBootConfig CLI/policy overrides (present pacing + GPU texture budget) onto BootConfig.
void apply_wasm_boot_overrides(guest::BootConfig& dst, const WasmBootConfig& src) noexcept;

struct WasmBootResult {
    bool ok = false;
    bool linked_guest_available = false;
    std::string stage;
    std::string error;
    size_t modules_loaded = 0;
    uint64_t total_bytes_loaded = 0;
    int32_t exit_code = 0;
    // XLaunchNewGame: the title asked for a restart (exit_code is kRelaunchSelfExitCode) with these
    // new arguments; the host re-execs (native) or tears the worker down and boots again (browser).
    bool relaunch_requested = false;
    std::string relaunch_args;
    // Active BCPack texture table status observed for this boot (docs/BCPACK.md).
    bool bcpack_tables_loaded = false;
    std::string bcpack_formats;
};

// Reads `rel_path` in bounded chunks. Always closes a successfully opened handle.
bool load_file_via_httpfs(const WasmBootConfig& cfg,
                          const std::string& rel_path,
                          std::vector<uint8_t>& out,
                          std::string& error_out);

// W40 BootTracer-compatible line: `[boot] <MILESTONE>` or `[boot] <MILESTONE>: <detail>`.
void emit_boot_milestone(const WasmBootConfig& cfg,
                         const char* milestone,
                         const std::string& detail = "");

struct ShaderPackCandidate {
    std::string path;
    bool is_fallback = false;
};

// Sanitizes a PLAYGTA6_SHADER_PACK override value into a safe relative HTTPFS path
// (e.g. "custom.wgsl.pack" -> "shaders/custom.wgsl.pack", "/shaders/merged.wgsl.pack" ->
// "shaders/merged.wgsl.pack"). Rejects host absolute paths, drive letters, `..`, and control chars.
std::string sanitize_shader_pack_env_path(std::string_view raw);

// Builds the ordered, deduplicated HTTPFS shader pack probe list for `cfg`.
// When `cfg.shader_pack_path` is left at `kDefaultShaderPackPath`:
//   - If `env_override` (typically from `PLAYGTA6_SHADER_PACK`) sanitizes to a non-empty path,
//     it replaces the default primary candidates.
//   - Otherwise both `kDefaultShaderPackPath` and `kDefaultMergedShaderPackPath` are probed
//     as primary candidates before `cfg.fallback_shader_pack_path`.
std::vector<ShaderPackCandidate> resolve_shader_pack_candidates(
    const WasmBootConfig& cfg,
    std::string_view env_override = {});

// Optional stage-reflection sidecar (G62/G63): reads `<pack_path>.reflect.json` over HTTPFS and
// parses it into a gpu::StageReflectionIndex. Missing/unreadable sidecar: false, silently.
// Malformed sidecar: false plus a `SHADER_PACK` warning milestone (boot continues with the
// layer's conventions). Valid: true, a `SHADER_PACK` loaded milestone, and `out_reflection` set.
bool try_load_stage_reflection(const WasmBootConfig& cfg,
                               const std::string& pack_path,
                               std::shared_ptr<gpu::StageReflectionIndex>& out_reflection);

// Resolves the effective BCPack table HTTPFS path from `cfg.bcpack_tables_path` and optional
// `boot-options.json` text (optional `"bcpack_tables"` string, or `""` / `false` to disable).
// Returns false when BCPack table probing is disabled; otherwise true with `path_out` populated.
bool resolve_bcpack_tables_path(const WasmBootConfig& cfg,
                                std::string_view boot_options_json,
                                std::string& path_out);

// Probes and loads user-supplied BCPack texture tables over HTTPFS (bounded to
// kMaxWasmBcpackTablesBytes). Missing or corrupt files log cleanly and never fail boot.
bool try_load_bcpack_tables(const WasmBootConfig& cfg,
                            std::string_view boot_options_json = {});

// Zero-dependency scan of a program-manifest.json buffer for `.pgim` path strings
// (not `.pgim.json`). Order is first-seen; duplicates are dropped.
std::vector<std::string> extract_pgim_paths_from_manifest(std::string_view json);

bool has_pgim_magic(std::span<const uint8_t> bytes);

// Matches a Pg6ProgramModule::module build name (e.g. "main", "msvcp140", "vcruntime140_1")
// against manifest `.pgim` paths like "boot/main/image/guest.pgim" or "main/image/guest.pgim",
// falling back to "boot/<module_name>/image/guest.pgim".
std::string resolve_module_pgim_path(std::string_view module_name,
                                     std::span<const std::string> manifest_pgim_paths);

// Multi-module `Pg6Program` HTTPFS boot: validates `program`, streams every module's `.pgim`
// over HTTPFS, prepares `guest::ProgramBoot`, and invokes `guest::run_boot`.
WasmBootResult run_wasm_program_boot(const WasmBootConfig& cfg, const Pg6Program& program);

// Returns the 64-byte-aligned static InputState block in linear memory (40 bytes, docs/wasm_abi.md)
// updated by the browser loader from InputBridge's inputSab.
playgta6::InputState* input_state_ptr() noexcept;

// Attaches the static wasm_boot InputState block to Xbox Scarlett GameInput with
// SeqlockMode::MonotonicSeq so live and scripted browser inputs reach the guest.
void attach_default_input_state();

// Streams the manifest / fallback `.pgim` over HTTPFS, validates PGIM magic, emits
// `PGIM_LOAD`, and either hooks the linked guest boot (`PG6_BOOT_LINKED_GUEST` /
// `PG6_BOOT_PROGRAM`) or returns a smoke-shell diagnostic when shards are not linked.
WasmBootResult run_wasm_guest_boot(const WasmBootConfig& cfg);

// BootConfig::off_thread_fault of the wasm boot: the boot has already recorded the fault of a
// non-boot guest thread (report + `[fault-record]` line are logged); this logs a marker and ends the
// run (std::abort by default). Public so the wasm64 tests can drive it with `exit` replaced.
void wasm_off_thread_fault();
using WasmFaultExit = void (*)();
// Replaces what wasm_off_thread_fault() does last (null restores std::abort). Test hook.
void set_wasm_off_thread_fault_exit(WasmFaultExit exit_fn);

// playgta6_runtime_diagnostics_json() waits at most this long for a fresh snapshot before it returns the
// previous one marked stale (default 250 ms; os/nonblocking_snapshot.h). Test hook.
void set_runtime_diagnostics_wait_budget_ms(int64_t ms);
// Runs at the start of every diagnostics collection, on the collector thread (null clears). Test hook:
// a hook that blocks stands in for a section lock held by another thread.
void set_runtime_diagnostics_collect_hook(std::function<void()> hook);

}  // namespace playgta6::boot

// C-ABI / Emscripten export returning the linear-memory address of the static InputState struct.
extern "C" uintptr_t playgta6_get_input_state_ptr(void);

// C-ABI / Emscripten export returning a NUL-terminated sanitized JSON runtime diagnostics snapshot.
extern "C" const char* playgta6_runtime_diagnostics_json(void);

// C-ABI / Emscripten export loading user-supplied BCPack texture tables from linear memory.
// Returns 1 if tables were parsed and activated, 0 if invalid/oversized or when unloading via (nullptr, 0).
extern "C" int32_t pg6_wasm_load_bcpack_tables(const uint8_t* data, uint32_t size);
