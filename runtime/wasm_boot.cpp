#include "wasm_boot.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>

#include "abi/playgta6_abi.h"
#include "gpu/browser_diag_json.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/shader_pack_index.h"
#include "gpu/small_texture_pool.h"
#include "gpu/stage_reflection.h"
#include "guest/boot.h"
#include "guest/program_loader.h"
#include "guest/streaming_drain_probe.h"
#include "os/bcpack.h"
#include "os/blocked_sync_diag.h"
#include "os/guest_window.h"
#include "os/host_memory.h"
#include "os/httpfs_mailbox.h"
#include "os/httpfs_pgim_reader.h"
#include "os/guest_heap.h"
#include "os/image_loader.h"
#include "os/io_timeline.h"
#include "os/linear_memory_report.h"
#include "os/nonblocking_snapshot.h"
#include "os/os_shim.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"
#include "os/xgamesave_local.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <malloc.h>
#include <unistd.h>
#define PG6_WASM_BOOT_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define PG6_WASM_BOOT_EXPORT
#endif

// Build metadata for the report's `build` block (runtime/CMakeLists.txt sets the PG6_BUILD_* defines).
namespace {
#ifndef PG6_BUILD_COMMIT
#define PG6_BUILD_COMMIT "unknown"
#endif
#ifndef PG6_BUILD_DIRTY
#define PG6_BUILD_DIRTY 0
#endif
#ifndef PG6_BUILD_PROFILE
#define PG6_BUILD_PROFILE "unknown"
#endif
[[maybe_unused]] const bool g_build_info_set = [] {
    playgta6::guest::set_build_info_json(
        std::string("{\"source_commit\": \"") + PG6_BUILD_COMMIT + "\", \"dirty\": " +
        (PG6_BUILD_DIRTY ? "true" : "false") + ", \"profile\": \"" + PG6_BUILD_PROFILE +
        "\", \"target\": \"wasm\", \"executor\": false}");
    return true;
}();
}  // namespace

#if defined(PG6_BOOT_LINKED_GUEST) && defined(PG6_BOOT_PROGRAM)
extern "C" const Pg6Program pg6_program;
#elif defined(PG6_BOOT_LINKED_GUEST)
#ifndef PG6_BOOT_MODULE
#define PG6_BOOT_MODULE main
#endif
#define PG6_CAT2(a, b) a##b
#define PG6_CAT(a, b) PG6_CAT2(a, b)
extern "C" const Pg6LiftedFunctionEntry PG6_CAT(__playgta6_lifted_functions_, PG6_BOOT_MODULE)[];
extern "C" const int64_t PG6_CAT(__playgta6_lifted_function_count_, PG6_BOOT_MODULE);
extern "C" const Pg6BootImport pg6_import_thunks[];
extern "C" const size_t pg6_import_thunk_count;
#endif

namespace playgta6::boot {
namespace {

int32_t open_path(const WasmBootConfig& cfg, std::string_view rel_path) {
    if (cfg.open_fn) {
        return cfg.open_fn(rel_path);
    }
    return os::httpfs_open(rel_path);
}

int64_t read_path(const WasmBootConfig& cfg,
                  int32_t handle,
                  uint64_t offset,
                  void* dst,
                  size_t len) {
    if (cfg.read_fn) {
        return cfg.read_fn(handle, offset, dst, len);
    }
    return os::httpfs_read(handle, offset, dst, len);
}

// Concurrent batch read; false when this config has no batch path (custom read_fn callbacks) or
// the host cannot run one, so the caller reads the ranges one by one.
bool readv_path(const WasmBootConfig& cfg, os::HttpfsReadvItem* items, size_t n) {
    return !cfg.read_fn && os::httpfs_readv(items, n);
}

void close_path(const WasmBootConfig& cfg, int32_t handle) {
    if (cfg.close_fn) {
        cfg.close_fn(handle);
        return;
    }
    os::httpfs_close(handle);
}

int64_t stat_path(const WasmBootConfig& cfg, std::string_view rel_path) {
    if (cfg.stat_fn) {
        return cfg.stat_fn(rel_path);
    }
    if (cfg.open_fn) {
        // Custom test callbacks without an explicit stat_fn fall back to legacy probing.
        return -38;
    }
    return os::httpfs_stat(rel_path);
}

void write_log(const WasmBootConfig& cfg, std::string_view message) {
    if (cfg.log_fn) {
        cfg.log_fn(message);
        return;
    }
    os::log(message);
}

struct HandleCloser {
    const WasmBootConfig* cfg = nullptr;
    int32_t handle = -1;

    HandleCloser(const WasmBootConfig& config, int32_t fd) : cfg(&config), handle(fd) {}
    HandleCloser(const HandleCloser&) = delete;
    HandleCloser& operator=(const HandleCloser&) = delete;
    HandleCloser(HandleCloser&& other) noexcept : cfg(other.cfg), handle(other.handle) {
        other.handle = -1;
    }
    HandleCloser& operator=(HandleCloser&& other) noexcept {
        if (this != &other) {
            reset();
            cfg = other.cfg;
            handle = other.handle;
            other.handle = -1;
        }
        return *this;
    }
    ~HandleCloser() { reset(); }

    void reset() {
        if (cfg != nullptr && handle >= 0) {
            close_path(*cfg, handle);
            handle = -1;
        }
    }
};

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

// Decode one JSON string starting at the opening quote. `at` is the index of `"`.
bool parse_json_string(std::string_view json, size_t& at, std::string& out) {
    if (at >= json.size() || json[at] != '"') {
        return false;
    }
    ++at;
    out.clear();
    while (at < json.size()) {
        const char c = json[at++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (at >= json.size()) {
                return false;
            }
            const char e = json[at++];
            switch (e) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(e);
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u': {
                    if (at + 4 > json.size()) {
                        return false;
                    }
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int n = hex_nibble(json[at++]);
                        if (n < 0) {
                            return false;
                        }
                        code = (code << 4) | static_cast<unsigned>(n);
                    }
                    if (code <= 0x7F) {
                        out.push_back(static_cast<char>(code));
                    } else if (code <= 0x7FF) {
                        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default:
                    return false;
            }
            continue;
        }
        out.push_back(c);
    }
    return false;
}

bool ends_with_pgim(std::string_view path) {
    constexpr std::string_view kExt = ".pgim";
    if (path.size() < kExt.size()) {
        return false;
    }
    const std::string_view tail = path.substr(path.size() - kExt.size());
    for (size_t i = 0; i < kExt.size(); ++i) {
        const char a = tail[i];
        const char al = (a >= 'A' && a <= 'Z') ? static_cast<char>(a - 'A' + 'a') : a;
        if (al != kExt[i]) {
            return false;
        }
    }
    return true;
}

void normalize_rel_path(std::string& path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    while (path.size() >= 2 && path[0] == '.' && path[1] == '/') {
        path.erase(0, 2);
    }
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string normalize_match_path(std::string_view raw) {
    std::string out(raw);
    normalize_rel_path(out);
    while (!out.empty() && out.front() == '/') {
        out.erase(0, 1);
    }
    return to_lower_ascii(out);
}

bool starts_with_ascii_icase(std::string_view text, std::string_view lower_prefix) noexcept {
    if (text.size() < lower_prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < lower_prefix.size(); ++i) {
        const char c = text[i];
        const char cl = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        if (cl != lower_prefix[i]) {
            return false;
        }
    }
    return true;
}

bool starts_with_boot_prefix(std::string_view path) noexcept {
    return path.size() > 5 && starts_with_ascii_icase(path, "boot/");
}

os::HttpfsReaderOps make_httpfs_ops(const WasmBootConfig& cfg) {
    os::HttpfsReaderOps ops;
    ops.open = [&cfg](std::string_view rel_path) { return open_path(cfg, rel_path); };
    ops.read = [&cfg](int32_t handle, uint64_t offset, void* dst, size_t len) {
        return read_path(cfg, handle, offset, dst, len);
    };
    ops.close = [&cfg](int32_t handle) { close_path(cfg, handle); };
    ops.stat = [&cfg](std::string_view rel_path) { return stat_path(cfg, rel_path); };
    return ops;
}

os::HttpfsLoadOptions make_httpfs_load_options(const WasmBootConfig& cfg) {
    os::HttpfsLoadOptions opts;
    opts.chunk_bytes = cfg.read_chunk_bytes == 0 ? kDefaultHttpfsReadChunkBytes : cfg.read_chunk_bytes;
    opts.max_file_bytes = cfg.max_file_bytes;
    return opts;
}

os::PgimOpenStatus open_module_pgim_reader(const WasmBootConfig& cfg,
                                           const std::string& resolved_path,
                                           os::HttpfsPgimReader& reader,
                                           std::string& loaded_path_out,
                                           std::string& error_out) {
    const os::HttpfsReaderOps ops = make_httpfs_ops(cfg);
    const os::HttpfsLoadOptions load_opts = make_httpfs_load_options(cfg);

    const os::PgimOpenStatus status = reader.open(ops, resolved_path, load_opts, error_out);
    if (status == os::PgimOpenStatus::Ok || status == os::PgimOpenStatus::BadMagic) {
        loaded_path_out = resolved_path;
        return status;
    }

    const std::string alt = starts_with_boot_prefix(resolved_path)
                                ? resolved_path.substr(5)
                                : ("boot/" + resolved_path);
    if (!alt.empty() && alt != resolved_path) {
        std::string alt_error;
        const os::PgimOpenStatus alt_status = reader.open(ops, alt, load_opts, alt_error);
        if (alt_status == os::PgimOpenStatus::Ok || alt_status == os::PgimOpenStatus::BadMagic) {
            loaded_path_out = alt;
            if (alt_status == os::PgimOpenStatus::Ok) {
                error_out.clear();
            } else {
                error_out = std::move(alt_error);
            }
            return alt_status;
        }
        if (error_out.find("httpfs_open failed") != std::string::npos &&
            alt_error.find("httpfs_open failed") == std::string::npos) {
            error_out = std::move(alt_error);
            return alt_status;
        }
    }
    return status;
}

WasmBootResult fail_result(std::string stage, std::string error) {
    WasmBootResult r;
    r.ok = false;
    r.linked_guest_available = false;
    r.stage = std::move(stage);
    r.error = std::move(error);
    return r;
}

std::atomic<const WasmBootConfig*> g_active_boot_cfg{nullptr};
struct alignas(64) AlignedWasmInputState {
    playgta6::InputState state{};
};
AlignedWasmInputState g_wasm_input_state{};
static_assert(sizeof(playgta6::InputState) == 40, "InputState layout must stay 40 bytes");
static_assert(alignof(AlignedWasmInputState) == 64,
              "g_wasm_input_state must be 64-byte aligned");
static_assert(offsetof(AlignedWasmInputState, state) == 0,
              "InputState must sit at offset 0 of AlignedWasmInputState");

std::atomic<WasmFaultExit> g_fault_exit{nullptr};
std::atomic<bool> g_bcpack_loaded_via_export{false};

void log_wasm_boot(std::string_view message) {
    const WasmBootConfig* active = g_active_boot_cfg.load(std::memory_order_acquire);
    if (active != nullptr) {
        write_log(*active, message);
    } else {
        os::log(message);
    }
}

void skip_json_ws(std::string_view json, size_t& i) {
    while (i < json.size() &&
           (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) {
        ++i;
    }
}

bool match_json_literal(std::string_view json, size_t i, std::string_view lit) {
    if (i + lit.size() > json.size() || json.substr(i, lit.size()) != lit) {
        return false;
    }
    if (i + lit.size() == json.size()) {
        return true;
    }
    const char next = json[i + lit.size()];
    return next == ' ' || next == '\t' || next == '\r' || next == '\n' ||
           next == ',' || next == '}' || next == ']';
}

// Scans top-level keys of a JSON object for `"bcpack_tables"`.
// Supports string path, empty string `""` (disable), `false` / `null` (disable).
void extract_boot_options_bcpack_tables(std::string_view json,
                                        bool& found_out,
                                        bool& disabled_out,
                                        std::string& path_out) {
    found_out = false;
    disabled_out = false;
    path_out.clear();

    size_t i = 0;
    skip_json_ws(json, i);
    if (i >= json.size() || json[i] != '{') {
        return;
    }
    int depth = 0;
    std::string str;
    while (i < json.size()) {
        const char c = json[i];
        if (c == '"') {
            if (!parse_json_string(json, i, str)) {
                return;
            }
            if (depth == 1) {
                size_t look = i;
                skip_json_ws(json, look);
                if (look < json.size() && json[look] == ':') {
                    ++look;
                    skip_json_ws(json, look);
                    if (str == "bcpack_tables") {
                        if (look < json.size() && json[look] == '"') {
                            std::string val;
                            if (!parse_json_string(json, look, val)) {
                                return;
                            }
                            found_out = true;
                            if (val.empty()) {
                                disabled_out = true;
                                path_out.clear();
                            } else {
                                disabled_out = false;
                                path_out = std::move(val);
                            }
                            return;
                        }
                        if (match_json_literal(json, look, "false") ||
                            match_json_literal(json, look, "null")) {
                            found_out = true;
                            disabled_out = true;
                            path_out.clear();
                            return;
                        }
                        // Unknown or `true` value: keep default probing behavior.
                        return;
                    }
                    i = look;
                    continue;
                }
            }
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth <= 0) {
                return;
            }
        }
        ++i;
    }
}

struct ScopedActiveBootConfig {
    const WasmBootConfig* prev = nullptr;

    explicit ScopedActiveBootConfig(const WasmBootConfig* cfg)
        : prev(g_active_boot_cfg.exchange(cfg, std::memory_order_acq_rel)) {}
    ~ScopedActiveBootConfig() {
        g_active_boot_cfg.store(prev, std::memory_order_release);
    }
    ScopedActiveBootConfig(const ScopedActiveBootConfig&) = delete;
    ScopedActiveBootConfig& operator=(const ScopedActiveBootConfig&) = delete;
};

// Bridges Win32 CreateFile/GetFileAttributes and Xbox DirectStorage (XCRDAPI) onto
// open_path/read_path/close_path whenever no Win32 HTTPFS client is already installed.
// Concurrent multi-lane direct mode (O46/W368, #2419, #663): reads go straight into the
// caller's buffer in up to kDefaultWin32HttpfsBridgeChunkBytes (4 MiB, matching DirectStorage's
// coalesced span) without holding a global C++ lock, letting multiple pthreads drive the 8-lane
// browser HTTPFS pool in parallel with a single Wasm->JS / lane-claim round-trip per 4 MiB span.
// Underlying SAB transports (JS HttpfsMailboxClient and C++ HttpfsMailbox) still clamp each wire
// transfer to the lane's actual payload_capacity so smaller custom mailbox buffers never overflow.
class ScopedWin32HttpfsBridge {
public:
    explicit ScopedWin32HttpfsBridge(const WasmBootConfig& cfg) : cfg_(&cfg) {
        previous_ = os::win32::get_httpfs_client();
        if (previous_ != nullptr) {
            return;
        }
        os::HttpfsDirectBackend backend;
        backend.open = [this](std::string_view rel) { return open_rel(rel); };
        backend.read = [this](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            return handle < 0 ? -9 : read_path(*cfg_, handle, offset, dst, len);
        };
        backend.readv = [this](os::HttpfsReadvItem* items, size_t n) { return readv_path(*cfg_, items, n); };
        backend.close = [this](int32_t handle) {
            if (handle < 0) {
                return false;
            }
            close_path(*cfg_, handle);
            return true;
        };
        backend.stat = [this](std::string_view rel) { return stat_rel(rel); };
        backend.concurrent = true;
        backend.max_chunk_bytes = kDefaultWin32HttpfsBridgeChunkBytes;
        client_ = std::make_unique<os::HttpfsMailboxClient>(std::move(backend));
        os::win32::set_httpfs_client(client_.get());
        installed_ = true;
    }

    ~ScopedWin32HttpfsBridge() {
        if (installed_) {
            os::win32::set_httpfs_client(previous_);
        }
    }

    ScopedWin32HttpfsBridge(const ScopedWin32HttpfsBridge&) = delete;
    ScopedWin32HttpfsBridge& operator=(const ScopedWin32HttpfsBridge&) = delete;

private:
    // Normalizes `raw` in one pass with a single allocation (optionally prepending "game/") so
    // callers can try "game/<rel>" and `<rel>` (via substr(5)) without redundant copies or
    // lowercase heap allocations.
    static bool prepare_bridge_path(std::string_view raw,
                                    std::string& buf_out,
                                    bool& has_root_prefix_out) {
        size_t pos = 0;
        const size_t n = raw.size();
        while (pos < n) {
            const char c = raw[pos];
            if (c == '/' || c == '\\') {
                ++pos;
            } else if (c == '.' && pos + 1 < n && (raw[pos + 1] == '/' || raw[pos + 1] == '\\')) {
                pos += 2;
            } else {
                break;
            }
        }
        if (pos >= n) {
            return false;
        }
        const std::string_view trimmed = raw.substr(pos);
        // Check case-insensitive "game/" or "boot/" (accepting '\' as separator before replacement).
        auto has_prefix = [&](std::string_view lower_name) noexcept -> bool {
            if (trimmed.size() < lower_name.size() + 1) {
                return false;
            }
            for (size_t i = 0; i < lower_name.size(); ++i) {
                const char c = trimmed[i];
                const char cl = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
                if (cl != lower_name[i]) {
                    return false;
                }
            }
            const char sep = trimmed[lower_name.size()];
            return sep == '/' || sep == '\\';
        };
        has_root_prefix_out = has_prefix("game") || has_prefix("boot");
        buf_out.clear();
        buf_out.reserve((has_root_prefix_out ? 0u : 5u) + trimmed.size());
        if (!has_root_prefix_out) {
            buf_out.append("game/", 5);
        }
        for (char c : trimmed) {
            buf_out.push_back(c == '\\' ? '/' : c);
        }
        return true;
    }

    int32_t open_rel(std::string_view raw) {
        std::string buf;
        bool has_root_prefix = false;
        if (!prepare_bridge_path(raw, buf, has_root_prefix)) {
            return -2;
        }
        if (has_root_prefix) {
            return open_path(*cfg_, buf);
        }
        int32_t handle = open_path(*cfg_, buf);
        if (handle < 0) {
            handle = open_path(*cfg_, std::string_view(buf).substr(5));
        }
        return handle;
    }

    int64_t stat_rel(std::string_view raw) {
        std::string buf;
        bool has_root_prefix = false;
        if (!prepare_bridge_path(raw, buf, has_root_prefix)) {
            return -2;
        }
        if (has_root_prefix) {
            return stat_path(*cfg_, buf);
        }
        const int64_t res = stat_path(*cfg_, buf);
        if (res >= 0 || res == -38) {
            return res;
        }
        const int64_t fallback = stat_path(*cfg_, std::string_view(buf).substr(5));
        return fallback >= 0 ? fallback : (fallback == -38 ? -38 : res);
    }

    const WasmBootConfig* cfg_ = nullptr;
    os::HttpfsMailboxClient* previous_ = nullptr;
    bool installed_ = false;
    std::unique_ptr<os::HttpfsMailboxClient> client_;
};

// The bundled browser worker implements ClearTexture (opcode 63). Enable its
// producer path only for this boot, preserving the embedding host's prior mode.
struct ScopedGpuTextureClear {
    bool previous = gpu::gpu_texture_clear();
    ScopedGpuTextureClear() { gpu::set_gpu_texture_clear(true); }
    ~ScopedGpuTextureClear() { gpu::set_gpu_texture_clear(previous); }
};

// The bundled browser worker implements CopyTexture (opcode 62), including
// kCopyTextureTranscode (BCn <-> uncompressed via scratch buffer). Enable both
// producer paths only for this boot, preserving the embedding host's prior mode.
struct ScopedGpuTextureCopy {
    bool previous = gpu::gpu_texture_copy();
    bool previous_transcode = gpu::gpu_texture_copy_transcode();
    ScopedGpuTextureCopy() {
        gpu::set_gpu_texture_copy(true);
        gpu::set_gpu_texture_copy_transcode(true);
    }
    ~ScopedGpuTextureCopy() {
        gpu::set_gpu_texture_copy(previous);
        gpu::set_gpu_texture_copy_transcode(previous_transcode);
    }
};

// The bundled browser worker implements CopyBuffer (opcode 57): runtime copies go out as one
// copyBufferToBuffer packet instead of a compute copy. Only for this boot, like the two above.
struct ScopedGpuBufferCopy {
    bool previous = gpu::ro_pack::copy_buffer_packet();
    ScopedGpuBufferCopy() { gpu::ro_pack::set_copy_buffer_packet(true); }
    ~ScopedGpuBufferCopy() { gpu::ro_pack::set_copy_buffer_packet(previous); }
};

struct ScopedDeviceOptions {
    bool installed = false;
    // The stage reflection sidecar load reads through the boot's httpfs callbacks and logs through
    // its log_fn; a device can keep the future alive past the boot, so wait for it here.
    std::shared_future<std::shared_ptr<const gpu::StageReflectionIndex>> pending_stage_reflection;

    void install(gpu::d3d12_guest::DeviceOptions options) {
        pending_stage_reflection = options.pending_stage_reflection;
        gpu::d3d12_xs_exports::set_device_options(std::move(options));
        installed = true;
    }

    ~ScopedDeviceOptions() {
        if (pending_stage_reflection.valid()) {
            pending_stage_reflection.wait();
        }
        if (installed) {
            gpu::d3d12_xs_exports::set_device_options(gpu::d3d12_guest::DeviceOptions{});
        }
    }

    ScopedDeviceOptions() = default;
    ScopedDeviceOptions(const ScopedDeviceOptions&) = delete;
    ScopedDeviceOptions& operator=(const ScopedDeviceOptions&) = delete;
};

struct ScopedDStorageWorkerThreads {
    explicit ScopedDStorageWorkerThreads(uint32_t count) {
        os::scarlett::guest_api::set_dstorage_worker_threads(clamp_dstorage_worker_threads(count));
    }

    ~ScopedDStorageWorkerThreads() {
        os::scarlett::guest_api::set_dstorage_worker_threads(1);
    }

    ScopedDStorageWorkerThreads(const ScopedDStorageWorkerThreads&) = delete;
    ScopedDStorageWorkerThreads& operator=(const ScopedDStorageWorkerThreads&) = delete;
};

constexpr uint64_t kMaxShaderPackTocBytes = 64ULL * 1024 * 1024;

enum class ExactReadStatus {
    Ok,
    IoError,
    UnexpectedEof,
};

ExactReadStatus read_exact_from_handle(const WasmBootConfig& cfg,
                                       int32_t handle,
                                       uint64_t offset,
                                       uint8_t* dst,
                                       size_t want_bytes,
                                       size_t* bytes_read_out = nullptr) {
    const size_t chunk = cfg.read_chunk_bytes == 0 ? kDefaultHttpfsReadChunkBytes : cfg.read_chunk_bytes;
    size_t got_total = 0;
    while (got_total < want_bytes) {
        const size_t step = std::min(chunk, want_bytes - got_total);
        const int64_t n = read_path(cfg, handle, offset + got_total, dst + got_total, step);
        if (n < 0 || static_cast<uint64_t>(n) > step) {
            if (bytes_read_out != nullptr) {
                *bytes_read_out = got_total;
            }
            return ExactReadStatus::IoError;
        }
        if (n == 0) {
            if (bytes_read_out != nullptr) {
                *bytes_read_out = got_total;
            }
            return ExactReadStatus::UnexpectedEof;
        }
        got_total += static_cast<size_t>(n);
    }
    if (bytes_read_out != nullptr) {
        *bytes_read_out = got_total;
    }
    return ExactReadStatus::Ok;
}

bool try_load_shader_pack(const WasmBootConfig& cfg,
                          const std::string& path,
                          bool is_fallback,
                          std::shared_ptr<gpu::ShaderPackIndex>& out_index) {
    if (path.empty()) {
        return false;
    }

    const int32_t handle = open_path(cfg, path);
    if (handle < 0) {
        return false;
    }
    HandleCloser closer(cfg, handle);

    uint8_t header[gpu::kShaderPackHeaderBytes]{};
    size_t header_got = 0;
    const ExactReadStatus header_status = read_exact_from_handle(
        cfg, handle, 0, header, gpu::kShaderPackHeaderBytes, &header_got);
    if (header_status == ExactReadStatus::IoError) {
        return false;
    }

    uint32_t entry_count = 0;
    uint32_t pack_version = 1;
    std::string parse_error;
    if (!gpu::parse_shader_pack_header(header, header_got, &entry_count, &parse_error, &pack_version)) {
        emit_boot_milestone(cfg, "SHADER_PACK", path + " invalid: " + parse_error);
        return false;
    }

    const uint64_t entries_bytes =
        uint64_t{entry_count} * uint64_t{gpu::shader_pack_entry_bytes(pack_version)};
    const uint64_t toc_bytes = uint64_t{gpu::kShaderPackHeaderBytes} + entries_bytes;
    const uint64_t toc_cap =
        (cfg.max_file_bytes != 0 && cfg.max_file_bytes < kMaxShaderPackTocBytes)
            ? static_cast<uint64_t>(cfg.max_file_bytes)
            : kMaxShaderPackTocBytes;
    if (toc_bytes > toc_cap) {
        emit_boot_milestone(cfg, "SHADER_PACK",
                            path + " invalid: WGPK TOC exceeds " + std::to_string(toc_cap) +
                                " byte limit (" + std::to_string(toc_bytes) + " bytes)");
        return false;
    }

    std::vector<uint8_t> toc(static_cast<size_t>(toc_bytes));
    std::memcpy(toc.data(), header, gpu::kShaderPackHeaderBytes);
    if (entries_bytes > 0) {
        size_t entries_got = 0;
        const ExactReadStatus toc_status = read_exact_from_handle(
            cfg,
            handle,
            gpu::kShaderPackHeaderBytes,
            toc.data() + gpu::kShaderPackHeaderBytes,
            static_cast<size_t>(entries_bytes),
            &entries_got);
        if (toc_status == ExactReadStatus::IoError) {
            return false;
        }
        if (toc_status == ExactReadStatus::UnexpectedEof) {
            toc.resize(gpu::kShaderPackHeaderBytes + entries_got);
        }
    }

    // Close the HTTPFS handle immediately; WGSL payloads are never read into Wasm64 memory.
    closer.reset();

    auto index = std::make_shared<gpu::ShaderPackIndex>();
    if (!gpu::parse_shader_pack_index_toc(
            toc.data(), toc.size(), /*total_file_size=*/0, index.get(), &parse_error)) {
        emit_boot_milestone(cfg, "SHADER_PACK", path + " invalid: " + parse_error);
        return false;
    }
    os::host_memory_set_owner_bytes(
        os::HostOwner::kShaderPackIndex,
        uint64_t{index->bucket_count()} * sizeof(void*) + uint64_t{index->size()} * 32u);
    const char* mode = is_fallback ? "fallback" : "primary";
    emit_boot_milestone(cfg, "SHADER_PACK",
                        path + " loaded (" + std::to_string(index->size()) + " key(s), " + mode +
                            ")");
    out_index = std::move(index);
    return true;
}

std::string resolve_pipeline_dump_dir(const WasmBootConfig& cfg) {
    if (!cfg.dump_pipelines_dir.empty()) {
        return cfg.dump_pipelines_dir;
    }
    if (const char* env_dir = std::getenv("PG6_DUMP_PIPELINES");
        env_dir != nullptr && env_dir[0] != '\0') {
        return std::string(env_dir);
    }
    const int32_t flag_handle = open_path(cfg, "shaders/dump_pipelines.flag");
    if (flag_handle >= 0) {
        close_path(cfg, flag_handle);
        return "/pg6_dump";
    }
    return {};
}

}  // namespace

void set_wasm_off_thread_fault_exit(WasmFaultExit exit_fn) {
    g_fault_exit.store(exit_fn, std::memory_order_release);
}

void wasm_off_thread_fault() {
    const WasmBootConfig* active = g_active_boot_cfg.load(std::memory_order_acquire);
    if (active != nullptr) {
        write_log(*active, "[boot] off-thread guest fault captured");
    } else {
        os::log("[boot] off-thread guest fault captured");
    }
    if (const WasmFaultExit exit_fn = g_fault_exit.load(std::memory_order_acquire)) {
        exit_fn();
        return;
    }
    std::abort();
}


std::string sanitize_shader_pack_env_path(std::string_view raw) {
    size_t start = 0;
    while (start < raw.size() &&
           (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start &&
           (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' ||
            raw[end - 1] == '\n')) {
        --end;
    }
    if (start >= end) {
        return {};
    }

    std::string path(raw.substr(start, end - start));
    for (unsigned char c : path) {
        if (c < 0x20u || c == 0x7Fu || c == ':') {
            return {};
        }
    }

    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.size() >= 2 && path[0] == '/' && path[1] == '/') {
        return {};
    }

    if (!path.empty() && path.front() == '/') {
        constexpr std::string_view kShadersPrefix = "/shaders/";
        if (path.size() <= kShadersPrefix.size() ||
            to_lower_ascii(std::string_view(path).substr(0, kShadersPrefix.size())) !=
                kShadersPrefix) {
            return {};
        }
        path.replace(0, kShadersPrefix.size(), "shaders/");
    }

    while (path.size() >= 2 && path[0] == '.' && path[1] == '/') {
        path.erase(0, 2);
    }
    if (path.empty() || path.back() == '/') {
        return {};
    }

    size_t pos = 0;
    bool has_slash = false;
    while (pos <= path.size()) {
        const size_t slash = path.find('/', pos);
        const std::string_view seg = (slash == std::string::npos)
                                         ? std::string_view(path).substr(pos)
                                         : std::string_view(path).substr(pos, slash - pos);
        if (seg.empty() || seg == "." || seg == "..") {
            return {};
        }
        if (slash == std::string::npos) {
            break;
        }
        has_slash = true;
        pos = slash + 1;
    }

    if (!has_slash) {
        return "shaders/" + path;
    }
    return path;
}

std::vector<ShaderPackCandidate> resolve_shader_pack_candidates(const WasmBootConfig& cfg,
                                                                std::string_view env_override) {
    std::vector<ShaderPackCandidate> candidates;
    auto push_unique = [&candidates](const std::string& path, bool is_fallback) {
        if (path.empty()) {
            return;
        }
        for (const ShaderPackCandidate& existing : candidates) {
            if (existing.path == path) {
                return;
            }
        }
        candidates.push_back(ShaderPackCandidate{path, is_fallback});
    };

    const bool using_default_primary = (cfg.shader_pack_path == kDefaultShaderPackPath);
    const std::string sanitized_env =
        using_default_primary ? sanitize_shader_pack_env_path(env_override) : std::string();

    if (!sanitized_env.empty()) {
        push_unique(sanitized_env, /*is_fallback=*/false);
    } else if (!cfg.shader_pack_path.empty()) {
        push_unique(cfg.shader_pack_path, /*is_fallback=*/false);
        if (using_default_primary &&
            cfg.fallback_shader_pack_path != kDefaultMergedShaderPackPath) {
            push_unique(kDefaultMergedShaderPackPath, /*is_fallback=*/false);
        }
    }

    push_unique(cfg.fallback_shader_pack_path, /*is_fallback=*/true);
    return candidates;
}

bool try_load_stage_reflection(const WasmBootConfig& cfg,
                               const std::string& pack_path,
                               std::shared_ptr<gpu::StageReflectionIndex>& out_reflection) {
    if (pack_path.empty()) {
        return false;
    }
    const std::string sidecar_path = pack_path + ".reflect.json";
    std::vector<uint8_t> bytes;
    std::string read_error;
    if (!load_file_via_httpfs(cfg, sidecar_path, bytes, read_error)) {
        return false;  // The sidecar is optional.
    }
    const std::string_view json_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    auto reflection = std::make_shared<gpu::StageReflectionIndex>();
    std::string parse_error;
    const bool ok = gpu::parse_stage_reflection_json(json_view, reflection.get(), &parse_error);
    // Release the multi-MiB raw JSON buffer immediately before guest boot allocates memory.
    std::vector<uint8_t>().swap(bytes);
    if (!ok) {
        emit_boot_milestone(cfg, "SHADER_PACK", sidecar_path + " invalid: " + parse_error);
        return false;
    }
    uint64_t reflection_bytes = uint64_t{reflection->capacity()} * sizeof(gpu::StageReflectionIndex::value_type);
    for (const auto& kv : *reflection) {
        const auto& sr = kv.second;
        auto cv = [](size_t cap, size_t sz) { return cap != 0 ? (8u + uint64_t{cap} * sz) : 0u; };
        reflection_bytes += cv(sr.vertex_inputs.capacity(), sizeof(gpu::ReflectedVertexInput)) +
                            cv(sr.bindings.capacity(), sizeof(gpu::ReflectedBinding)) +
                            cv(sr.vs_outputs.capacity(), sizeof(gpu::ReflectedStageParam)) +
                            cv(sr.ps_inputs.capacity(), sizeof(gpu::ReflectedStageParam)) +
                            cv(sr.address_sources.capacity(), sizeof(sr.address_sources[0]));
    }
    os::host_memory_set_owner_bytes(os::HostOwner::kStageReflection, reflection_bytes);
    emit_boot_milestone(cfg, "SHADER_PACK",
                        sidecar_path + " loaded (" + std::to_string(reflection->size()) +
                            " stage(s))");
    out_reflection = std::move(reflection);
    return true;
}

bool resolve_bcpack_tables_path(const WasmBootConfig& cfg,
                                std::string_view boot_options_json,
                                std::string& path_out) {
    bool opt_found = false;
    bool opt_disabled = false;
    std::string opt_path;
    extract_boot_options_bcpack_tables(boot_options_json, opt_found, opt_disabled, opt_path);
    if (opt_found) {
        if (opt_disabled || opt_path.empty()) {
            path_out.clear();
            return false;
        }
        path_out = std::move(opt_path);
        return true;
    }
    if (cfg.bcpack_tables_path.empty()) {
        path_out.clear();
        return false;
    }
    path_out = cfg.bcpack_tables_path;
    return true;
}

bool try_load_bcpack_tables(const WasmBootConfig& cfg, std::string_view boot_options_json) {
    bool opt_found = false;
    bool opt_disabled = false;
    std::string opt_path;
    extract_boot_options_bcpack_tables(boot_options_json, opt_found, opt_disabled, opt_path);

    if (opt_found && opt_disabled) {
        os::bcpack::set_active_tables(nullptr);
        g_bcpack_loaded_via_export.store(false, std::memory_order_release);
        write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
        return false;
    }

    if (!opt_found && g_bcpack_loaded_via_export.load(std::memory_order_acquire)) {
        if (const auto active = os::bcpack::active_tables()) {
            write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(active.get(), ""));
            return true;
        }
        g_bcpack_loaded_via_export.store(false, std::memory_order_release);
    }

    const std::string path = opt_found ? opt_path : cfg.bcpack_tables_path;
    os::bcpack::set_active_tables(nullptr);
    g_bcpack_loaded_via_export.store(false, std::memory_order_release);
    if (path.empty()) {
        write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
        return false;
    }

    const int32_t handle = open_path(cfg, path);
    if (handle < 0) {
        write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
        return false;
    }
    HandleCloser closer(cfg, handle);

    const size_t max_bytes =
        (cfg.max_file_bytes != 0 && cfg.max_file_bytes < kMaxWasmBcpackTablesBytes)
            ? cfg.max_file_bytes
            : kMaxWasmBcpackTablesBytes;
    const size_t requested_chunk =
        cfg.read_chunk_bytes == 0 ? kDefaultHttpfsReadChunkBytes : cfg.read_chunk_bytes;
    const size_t chunk = std::min<size_t>(
        requested_chunk, std::min<size_t>(kDefaultHttpfsReadChunkBytes, max_bytes + 1));

    // Read directly into `bytes` (zero 1 MiB transient scratch or extra copy). When stat gives a
    // valid size hint <= max_bytes, reserve exact (hint + 1) bytes so normal ~78 KiB tables fit in
    // one allocation with zero reallocations while still catching lying/oversized files.
    const int64_t stat_sz = stat_path(cfg, path);
    const bool has_stat_hint =
        stat_sz > 0 && static_cast<uint64_t>(stat_sz) <= static_cast<uint64_t>(max_bytes);
    const size_t stat_hint = has_stat_hint ? static_cast<size_t>(stat_sz) : 0u;

    std::vector<uint8_t> bytes;
    if (has_stat_hint) {
        bytes.reserve(stat_hint + 1u);
    }
    size_t step_cap = has_stat_hint ? std::min<size_t>(chunk, stat_hint + 1u)
                                    : std::min<size_t>(chunk, 64u * 1024u);
    if (step_cap == 0) {
        step_cap = 1;
    }

    uint64_t offset = 0;
    for (;;) {
        const size_t base = bytes.size();
        const size_t remaining = max_bytes - base;
        size_t step = std::min<size_t>(step_cap, remaining + 1u);
        if (has_stat_hint && base == stat_hint && remaining > 0) {
            // Confirm EOF using the single already-reserved trailing byte (zero reallocation).
            step = 1u;
        }
        bytes.resize(base + step);
        const int64_t n = read_path(cfg, handle, offset, bytes.data() + base, step);
        if (n < 0 || static_cast<uint64_t>(n) > step) {
            write_log(cfg, "[wasm_boot] warning: BCPack tables not loaded: " + path +
                               ": httpfs_read failed");
            write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
            return false;
        }
        if (n == 0) {
            bytes.resize(base);
            break;
        }
        const size_t got = static_cast<size_t>(n);
        if (got > remaining) {
            write_log(cfg, "[wasm_boot] warning: BCPack tables not loaded: " + path +
                               ": exceeds " + std::to_string(max_bytes) + " byte limit");
            write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
            return false;
        }
        bytes.resize(base + got);
        offset += got;
        if (step_cap < chunk) {
            step_cap = (step_cap <= chunk / 2u) ? (step_cap * 2u) : chunk;
        }
    }
    closer.reset();

    std::string parse_error;
    if (!os::bcpack::load_tables_from_memory(bytes.data(), bytes.size(), &parse_error)) {
        write_log(cfg, "[wasm_boot] warning: BCPack tables not loaded: " + path + ": " +
                           parse_error);
        write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
        return false;
    }
    const auto active = os::bcpack::active_tables();
    write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(active.get(), path));
    return true;
}

bool has_pgim_magic(std::span<const uint8_t> bytes) {
    if (bytes.size() < kPgimMagicBytes) {
        return false;
    }
    return std::memcmp(bytes.data(), kPgimMagic, kPgimMagicBytes) == 0;
}

std::string resolve_module_pgim_path(std::string_view module_name,
                                     std::span<const std::string> manifest_pgim_paths) {
    if (module_name.empty()) {
        return {};
    }

    const std::string target = to_lower_ascii(module_name);
    const std::string canonical_plain = target + "/image/guest.pgim";
    const std::string canonical_boot = "boot/" + canonical_plain;
    const std::string canonical_suffix = "/" + canonical_plain;
    const std::string prefix_plain = target + "/";
    const std::string prefix_boot = "boot/" + prefix_plain;
    const std::string segment = "/" + target + "/";

    const std::string* prefix_match = nullptr;
    const std::string* segment_match = nullptr;
    for (const std::string& path : manifest_pgim_paths) {
        const std::string norm = normalize_match_path(path);
        if (norm == canonical_boot || norm == canonical_plain ||
            (norm.size() >= canonical_suffix.size() &&
             norm.compare(norm.size() - canonical_suffix.size(), canonical_suffix.size(),
                          canonical_suffix) == 0)) {
            return path;
        }
        if (prefix_match == nullptr &&
            (norm.rfind(prefix_boot, 0) == 0 || norm.rfind(prefix_plain, 0) == 0)) {
            prefix_match = &path;
        }
        if (segment_match == nullptr && norm.find(segment) != std::string::npos) {
            segment_match = &path;
        }
    }
    if (prefix_match != nullptr) {
        return *prefix_match;
    }
    if (segment_match != nullptr) {
        return *segment_match;
    }

    return "boot/" + std::string(module_name) + "/image/guest.pgim";
}

std::vector<std::string> extract_pgim_paths_from_manifest(std::string_view json) {
    std::vector<std::string> paths;
    std::string value;
    size_t i = 0;
    while (i < json.size()) {
        if (json[i] != '"') {
            ++i;
            continue;
        }
        if (!parse_json_string(json, i, value)) {
            break;
        }
        if (!ends_with_pgim(value)) {
            continue;
        }
        normalize_rel_path(value);
        if (value.empty()) {
            continue;
        }
        if (std::find(paths.begin(), paths.end(), value) == paths.end()) {
            paths.push_back(value);
        }
    }
    return paths;
}

void emit_boot_milestone(const WasmBootConfig& cfg, const char* milestone, const std::string& detail) {
    if (milestone == nullptr || milestone[0] == '\0') {
        return;
    }
    std::string line = "[boot] ";
    line += milestone;
    if (!detail.empty()) {
        line += ": ";
        line += detail;
    }
    write_log(cfg, line);
}

bool load_file_via_httpfs(const WasmBootConfig& cfg,
                          const std::string& rel_path,
                          std::vector<uint8_t>& out,
                          std::string& error_out) {
    return os::load_httpfs_file_bounded(
        make_httpfs_ops(cfg), rel_path, make_httpfs_load_options(cfg), out, error_out);
}

namespace {
bool g_relaunch_pending = false;
std::string g_relaunch_args;  // last relaunch request, read by the browser loader through exports

#ifdef __EMSCRIPTEN__
// Align Emscripten MEMFS save root with web/workers/userdata.js (/userdata/ prefix) so restored
// IndexedDB saves are immediately visible to xgamesave_local and changed paths stay under /userdata/.
constexpr const char* kBrowserSaveDir = "/userdata/saves";

void ensure_browser_save_dir() {
    if (os::gdk::gamesave::save_dir() == os::gdk::gamesave::default_save_dir()) {
        os::gdk::gamesave::set_save_dir(kBrowserSaveDir);
    }
}

// #2419: size the linear memory once before the guest loads (see presize_linear_memory).
void presize_browser_memory() {
    if (!os::VirtualMemoryArena::presize_linear_memory()) {
        os::log("[boot] linear memory presize failed; guest commits grow it");
    }
}
#endif

std::string with_title_args(std::string base, const std::string& title_args) {
    if (!title_args.empty()) {
        base += ' ';
        base += title_args;
    }
    return base;
}

void finish_relaunch(WasmBootResult& result) {
    std::string args;
    result.relaunch_requested = os::win32::relaunch_requested(&args) &&
        static_cast<uint32_t>(result.exit_code) == os::win32::kRelaunchSelfExitCode;
    result.relaunch_args = result.relaunch_requested ? args : std::string();
    g_relaunch_args = result.relaunch_args;
    g_relaunch_pending = result.relaunch_requested;
}
}  // namespace

WasmBootResult run_wasm_program_boot(const WasmBootConfig& cfg, const Pg6Program& program) {
    os::calibrate_heap_growth_profiler();
    WasmBootResult result;
    result.linked_guest_available = true;
    result.stage = "PGIM_LOAD";

    if (const guest::ProgramError check_err = guest::check_program(program); !check_err.ok()) {
        result.ok = false;
        result.stage = "program_prepare";
        result.error =
            check_err.detail.empty() ? guest::program_error_name(check_err.code) : check_err.detail;
        return result;
    }
    for (uint32_t i = 0; i < program.module_count; ++i) {
        if (program.modules[i].module[0] == '\0') {
            result.ok = false;
            result.stage = "program_prepare";
            result.error = "empty module build name";
            return result;
        }
    }

    std::vector<std::string> manifest_pgim_paths;
    if (!cfg.manifest_path.empty()) {
        std::vector<uint8_t> manifest;
        std::string manifest_error;
        if (load_file_via_httpfs(cfg, cfg.manifest_path, manifest, manifest_error)) {
            manifest_pgim_paths = extract_pgim_paths_from_manifest(
                std::string_view(reinterpret_cast<const char*>(manifest.data()), manifest.size()));
        }
    }

    struct OpenedModuleReader {
        std::string module_name;
        std::unique_ptr<os::HttpfsPgimReader> reader;
    };
    std::vector<OpenedModuleReader> opened_readers;
    opened_readers.reserve(program.module_count);
    std::vector<os::HttpfsPgimReader*> reader_ptrs;
    reader_ptrs.reserve(program.module_count);
    for (uint32_t i = 0; i < program.module_count; ++i) {
        const Pg6ProgramModule& mod = program.modules[i];
        const std::string resolved_path =
            resolve_module_pgim_path(mod.module, manifest_pgim_paths);
        std::unique_ptr<os::HttpfsPgimReader> reader(new (std::nothrow) os::HttpfsPgimReader());
        if (!reader) {
            result.ok = false;
            result.stage = "httpfs";
            result.error = "out of memory allocating PGIM reader for " + resolved_path;
            return result;
        }
        std::string loaded_path;
        std::string error;
        const os::PgimOpenStatus status =
            open_module_pgim_reader(cfg, resolved_path, *reader, loaded_path, error);
        if (status != os::PgimOpenStatus::Ok) {
            result.ok = false;
            result.stage = (status == os::PgimOpenStatus::BadMagic) ? "pgim_magic" : "httpfs";
            result.error = std::move(error);
            return result;
        }
        const uint64_t image_bytes = reader->size();
        result.total_bytes_loaded += image_bytes;
        result.modules_loaded += 1;
        emit_boot_milestone(cfg, "PGIM_LOAD",
                            loaded_path + " loaded (" + std::to_string(image_bytes) + " bytes)");
        reader_ptrs.push_back(reader.get());
        opened_readers.push_back(OpenedModuleReader{mod.module, std::move(reader)});
    }

    guest::ImageSource streaming_source =
        [&opened_readers](const Pg6ProgramModule& module) -> std::unique_ptr<os::pgim::ImageReader> {
        for (OpenedModuleReader& entry : opened_readers) {
            if (entry.reader && entry.module_name == module.module) {
                return std::move(entry.reader);
            }
        }
        return nullptr;
    };

    guest::ProgramLoadOptions load_opts;
    load_opts.module_directory = "G:\\";
    guest::ProgramBoot program_boot;
    const guest::ProgramError err =
        guest::prepare_program_boot(program, streaming_source, load_opts, program_boot);
    if (!err.ok()) {
        result.ok = false;
        result.stage = "program_prepare";
        result.error = err.detail.empty() ? guest::program_error_name(err.code) : err.detail;
        return result;
    }

    // Close all PGIM HTTPFS handles immediately after load_image() finishes streaming into
    // VirtualMemoryArena so io_worker releases its whole-file buffers before guest entry.
    auto prev_after_load = std::move(program_boot.config.after_load);
    program_boot.config.after_load =
        [prev = std::move(prev_after_load),
         reader_ptrs = std::move(reader_ptrs)](os::VirtualMemoryArena& arena,
                                               std::string& message) -> bool {
            for (os::HttpfsPgimReader* reader : reader_ptrs) {
                if (reader != nullptr) {
                    reader->close();
                }
            }
            return prev ? prev(arena, message) : true;
        };

    program_boot.config.log_progress = true;
    program_boot.config.console_mode = guest::kConsoleModeSeriesX;
    program_boot.config.sandbox_id = "RETAIL";
    program_boot.config.working_directory = "G:\\";
    program_boot.config.command_line = with_title_args("game_scarlett_master.exe", cfg.title_args);
    program_boot.config.off_thread_fault = &wasm_off_thread_fault;

    ScopedActiveBootConfig active_boot_cfg(&cfg);
    ScopedWin32HttpfsBridge httpfs_bridge(cfg);
    ScopedDStorageWorkerThreads dstorage_threads_guard(cfg.dstorage_worker_threads);
    ScopedDeviceOptions device_options_guard;

    // O36 / #796: attach linear-memory InputState so GameInput reads browser inputSab updates.
    if (playgta6::InputState* current_input = os::scarlett::get_game_input_state();
        current_input == nullptr || current_input == &g_wasm_input_state.state) {
        attach_default_input_state();
    }

    std::shared_ptr<gpu::ShaderPackIndex> shader_pack;
    std::string loaded_pack_path;
    const char* env_shader_pack = std::getenv("PLAYGTA6_SHADER_PACK");
    const std::vector<ShaderPackCandidate> pack_candidates = resolve_shader_pack_candidates(
        cfg, env_shader_pack != nullptr ? std::string_view(env_shader_pack) : std::string_view{});
    std::string primary_pack_label;
    for (const ShaderPackCandidate& candidate : pack_candidates) {
        if (!candidate.is_fallback && primary_pack_label.empty()) {
            primary_pack_label = candidate.path;
        }
        if (candidate.is_fallback && !primary_pack_label.empty()) {
            emit_boot_milestone(cfg, "SHADER_PACK",
                                "primary " + primary_pack_label +
                                    " unavailable; falling back to " + candidate.path);
        }
        if (try_load_shader_pack(cfg, candidate.path, candidate.is_fallback, shader_pack)) {
            loaded_pack_path = candidate.path;
            break;
        }
    }
    if (!shader_pack && !pack_candidates.empty()) {
        emit_boot_milestone(cfg, "SHADER_PACK", "none loaded (draws will use unresolved PSOs)");
    }

    // Stage reflection sidecar (G62/G63): `<pack>.reflect.json` next to the pack that loaded.
    // Read and parsed on its own thread (~1-3 s for the full pack) while the guest starts; the
    // device waits for it at the first pipeline that needs it.
    std::shared_future<std::shared_ptr<const gpu::StageReflectionIndex>> stage_reflection;
    if (shader_pack && !loaded_pack_path.empty()) {
        auto load = [cfg, loaded_pack_path]() -> std::shared_ptr<const gpu::StageReflectionIndex> {
            std::shared_ptr<gpu::StageReflectionIndex> reflection;
            (void)try_load_stage_reflection(cfg, loaded_pack_path, reflection);
            return reflection;
        };
        stage_reflection = std::async(std::launch::async, std::move(load)).share();
    }

    const std::string dump_dir = resolve_pipeline_dump_dir(cfg);
    if (!dump_dir.empty()) {
        emit_boot_milestone(cfg, "PIPELINE_DUMP", dump_dir);
    }

    gpu::d3d12_guest::DeviceOptions device_options;
    gpu::pipeline_prewarm().set_pack_index(shader_pack);
    device_options.shader_pack = std::move(shader_pack);
    device_options.pending_stage_reflection = std::move(stage_reflection);
    device_options.dump_dir = dump_dir;
    device_options.bridge.features = cfg.wgpu_features;
    device_options_guard.install(std::move(device_options));

    // O36: optional run options (wall-time bound, report to the log) from boot/boot-options.json.
    std::vector<uint8_t> boot_options_bytes;
    guest::load_boot_options(
        program_boot.config,
        [&cfg, &boot_options_bytes](const std::string& path, std::vector<uint8_t>& out) {
            std::string error;
            if (!load_file_via_httpfs(cfg, path, out, error)) {
                return false;
            }
            boot_options_bytes = out;
            return true;
        });
    if (cfg.present_pacing_override >= 0) {
        program_boot.config.present_pacing = cfg.present_pacing_override != 0;
    }
    (void)try_load_bcpack_tables(
        cfg, std::string_view(reinterpret_cast<const char*>(boot_options_bytes.data()),
                              boot_options_bytes.size()));
    os::win32::reset_relaunch_request();
#ifdef __EMSCRIPTEN__
    ensure_browser_save_dir();
    presize_browser_memory();
#endif
    ScopedGpuTextureClear gpu_texture_clear_guard;
    ScopedGpuTextureCopy gpu_texture_copy_guard;
    ScopedGpuBufferCopy gpu_buffer_copy_guard;
    const guest::BootResult boot = guest::run_boot(program_boot.config);
    if (const auto active_bcpack = os::bcpack::active_tables()) {
        result.bcpack_tables_loaded = true;
        result.bcpack_formats = os::bcpack::supported_formats(*active_bcpack);
    }
    if (auto dev = gpu::d3d12_xs_exports::current_device()) {
        if (!dump_dir.empty()) {
            dev->flush_pipeline_dump();
        }
        const gpu::d3d12_guest::DeviceStats s = dev->stats();
        emit_boot_milestone(cfg, "GPU_STATS",
                            "psos=" + std::to_string(s.pipeline_states) +
                                " submissions=" + std::to_string(s.submissions) +
                                " presents=" + std::to_string(s.presents) +
                                " skipped_draws=" + std::to_string(s.skipped_draws) +
                                " shadow_bytes=" + std::to_string(s.shadow_bytes) +
                                " shadow_resident_bytes=" + std::to_string(s.shadow_resident_bytes));
    }
    result.ok = boot.status == guest::BootStatus::Exited;
    result.exit_code = boot.stats.exit_code;
    finish_relaunch(result);
    result.stage = result.ok ? "ENTRY_CALL" : guest::boot_status_name(boot.status);
    if (!result.ok) {
        result.error = boot.summary;
    }
    return result;
}

WasmBootResult run_wasm_guest_boot(const WasmBootConfig& cfg) {
    os::calibrate_heap_growth_profiler();
#if defined(PG6_BOOT_LINKED_GUEST) && defined(PG6_BOOT_PROGRAM)
    return run_wasm_program_boot(cfg, pg6_program);
#else
#ifdef PG6_BOOT_LINKED_GUEST
    constexpr bool kLinked = true;
#else
    constexpr bool kLinked = false;
#endif

    std::vector<std::string> pgim_paths;
    std::vector<uint8_t> manifest;
    std::string error;
    const bool have_manifest =
        !cfg.manifest_path.empty() && load_file_via_httpfs(cfg, cfg.manifest_path, manifest, error);
    if (have_manifest) {
        pgim_paths = extract_pgim_paths_from_manifest(
            std::string_view(reinterpret_cast<const char*>(manifest.data()), manifest.size()));
    }

    if (pgim_paths.empty()) {
        if (cfg.fallback_pgim_path.empty()) {
            auto r = fail_result("manifest",
                                 have_manifest ? "program-manifest.json has no .pgim paths"
                                               : "missing program-manifest.json and no fallback .pgim");
            r.linked_guest_available = kLinked;
            return r;
        }
        pgim_paths.push_back(cfg.fallback_pgim_path);
        emit_boot_milestone(cfg, "PGIM_LOAD",
                            have_manifest ? "no .pgim paths in manifest; using fallback"
                                          : "no manifest; using fallback " + cfg.fallback_pgim_path);
    }

    WasmBootResult result;
    result.linked_guest_available = kLinked;
    result.stage = "PGIM_LOAD";

    const os::HttpfsReaderOps httpfs_ops = make_httpfs_ops(cfg);
    const os::HttpfsLoadOptions httpfs_opts = make_httpfs_load_options(cfg);
    std::unique_ptr<os::HttpfsPgimReader> primary_reader;
    for (const std::string& path : pgim_paths) {
        std::unique_ptr<os::HttpfsPgimReader> reader(new (std::nothrow) os::HttpfsPgimReader());
        if (!reader) {
            result.ok = false;
            result.stage = "httpfs";
            result.error = "out of memory allocating PGIM reader for " + path;
            return result;
        }
        const os::PgimOpenStatus status = reader->open(httpfs_ops, path, httpfs_opts, error);
        if (status != os::PgimOpenStatus::Ok) {
            result.ok = false;
            result.error = error;
            result.stage = (status == os::PgimOpenStatus::BadMagic) ? "pgim_magic" : "httpfs";
            return result;
        }
        const uint64_t image_bytes = reader->size();
        result.total_bytes_loaded += image_bytes;
        result.modules_loaded += 1;
        emit_boot_milestone(cfg, "PGIM_LOAD",
                            path + " loaded (" + std::to_string(image_bytes) + " bytes)");
#ifdef PG6_BOOT_LINKED_GUEST
        if (!primary_reader) {
            primary_reader = std::move(reader);
        } else {
            reader->close();
        }
#else
        reader->close();
#endif
    }

#ifdef PG6_BOOT_LINKED_GUEST
    if (!primary_reader) {
        result.ok = false;
        result.error = "no PGIM modules loaded";
        result.stage = "pgim_magic";
        return result;
    }
    guest::BootConfig boot_cfg;
    guest::BootModule exe;
    exe.image = primary_reader.get();
    exe.name = "game.exe";
    exe.path = pgim_paths.front();
    const auto* table = PG6_CAT(__playgta6_lifted_functions_, PG6_BOOT_MODULE);
    const auto count = static_cast<size_t>(PG6_CAT(__playgta6_lifted_function_count_, PG6_BOOT_MODULE));
    exe.lifted_tables.emplace_back(table, count);
    exe.imports = std::span<const guest::BootImport>(
        reinterpret_cast<const guest::BootImport*>(pg6_import_thunks), pg6_import_thunk_count);
    boot_cfg.modules.push_back(std::move(exe));
    boot_cfg.after_load = [reader_ptr = primary_reader.get()](os::VirtualMemoryArena&, std::string&) {
        if (reader_ptr != nullptr) {
            reader_ptr->close();
        }
        return true;
    };
    boot_cfg.log_progress = true;
    if (playgta6::InputState* current_input = os::scarlett::get_game_input_state();
        current_input == nullptr || current_input == &g_wasm_input_state.state) {
        attach_default_input_state();
    }
    boot_cfg.command_line = with_title_args("game.exe", cfg.title_args);
    std::vector<uint8_t> boot_options_bytes;
    {
        std::string opt_err;
        (void)load_file_via_httpfs(cfg, "boot/boot-options.json", boot_options_bytes, opt_err);
    }
    (void)try_load_bcpack_tables(
        cfg, std::string_view(reinterpret_cast<const char*>(boot_options_bytes.data()),
                              boot_options_bytes.size()));
    if (!boot_options_bytes.empty()) {
        (void)guest::apply_boot_options_json(
            std::string_view(reinterpret_cast<const char*>(boot_options_bytes.data()),
                             boot_options_bytes.size()),
            boot_cfg);
    }
    if (cfg.present_pacing_override >= 0) {
        boot_cfg.present_pacing = cfg.present_pacing_override != 0;
    }
    os::win32::reset_relaunch_request();
#ifdef __EMSCRIPTEN__
    ensure_browser_save_dir();
    presize_browser_memory();
#endif
    ScopedGpuTextureClear gpu_texture_clear_guard;
    ScopedGpuTextureCopy gpu_texture_copy_guard;
    ScopedGpuBufferCopy gpu_buffer_copy_guard;
    const guest::BootResult boot = guest::run_boot(boot_cfg);
    if (const auto active_bcpack = os::bcpack::active_tables()) {
        result.bcpack_tables_loaded = true;
        result.bcpack_formats = os::bcpack::supported_formats(*active_bcpack);
    }
    result.ok = boot.status == guest::BootStatus::Exited;
    result.exit_code = boot.stats.exit_code;
    finish_relaunch(result);
    result.stage = result.ok ? "ENTRY_CALL" : guest::boot_status_name(boot.status);
    if (!result.ok) {
        result.error = boot.summary;
    }
    return result;
#else
    emit_boot_milestone(cfg, "PGIM_LOAD",
                        "smoke shell: no linked guest shards (PG6_BOOT_LINKED_GUEST unset)");
    result.ok = true;
    result.exit_code = 0;
    result.stage = "PGIM_LOAD";
    return result;
#endif
#endif
}

playgta6::InputState* input_state_ptr() noexcept {
    return &g_wasm_input_state.state;
}

void attach_default_input_state() {
    os::scarlett::set_game_input_state(&g_wasm_input_state.state, os::SeqlockMode::MonotonicSeq);
    // Browser InputBridge (web/input/input_bridge.js) already applies radial stick deadzone,
    // response curve, and linear trigger deadzone normalization before writing into inputSab.
    // Use passthrough [0, 1] bounds here so GameInputReader::poll() still enforces unit-disk /
    // [0, 1] clamping and non-finite sanitization without double-deadzone distortion.
    os::scarlett::set_game_input_deadzone(os::DeadzoneConfig{0.0f, 1.0f, 0.0f, 1.0f});
    // O36: press edges shorter than a slow title frame are latched by mmdevice's <= 10 ms
    // service loop and IGameInput::GetCurrentReading without spawning a dedicated `pg6-gameinput`
    // em-pthread worker (#2419, #663).
}

}  // namespace playgta6::boot

// Pipeline prewarm queue (backlog 27). The host stores the warm list outside git, loads it with
// playgta6_prewarm_load_list, pulls tasks, builds shader modules / pipelines, and reports back.
extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_prewarm_load_list(const uint8_t* data, uint64_t size) {
    if (data == nullptr && size != 0) {
        return -1;
    }
    uint32_t queued = 0;
    std::string error;
    if (!playgta6::gpu::pipeline_prewarm().load_warm_list(data, static_cast<size_t>(size), &error, &queued)) {
        return -1;
    }
    return static_cast<int32_t>(queued);
}

// Writes up to `max` 24-byte PrewarmTask records to `out`; returns how many.
extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_prewarm_take(playgta6::gpu::PrewarmTask* out, uint32_t max) {
    if (out == nullptr || max == 0) {
        return 0;
    }
    return static_cast<int32_t>(playgta6::gpu::pipeline_prewarm().take(out, max));
}

extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_prewarm_complete(uint32_t id, int32_t ok, uint64_t build_ns) {
    return playgta6::gpu::pipeline_prewarm().complete(id, ok != 0, build_ns) ? 1 : 0;
}

// Writes the 48-byte PrewarmProgress to `out`.
extern "C" PG6_WASM_BOOT_EXPORT void playgta6_prewarm_progress(playgta6::gpu::PrewarmProgress* out) {
    if (out == nullptr) {
        return;
    }
    *out = playgta6::gpu::pipeline_prewarm().progress();
}

// Returns the byte size of the warm list (pipelines this run created); copies it to `out` when cap fits.
extern "C" PG6_WASM_BOOT_EXPORT uint64_t playgta6_prewarm_save_list(uint8_t* out, uint64_t cap) {
    const std::vector<uint8_t> bytes = playgta6::gpu::pipeline_prewarm().save_warm_list();
    if (out != nullptr && cap >= bytes.size()) {
        std::memcpy(out, bytes.data(), bytes.size());
    }
    return bytes.size();
}

extern "C" PG6_WASM_BOOT_EXPORT uintptr_t playgta6_get_input_state_ptr(void) {
    return reinterpret_cast<uintptr_t>(playgta6::boot::input_state_ptr());
}

// Browser relaunch contract (XLaunchNewGame): after run_wasm_guest_boot returns, the loader reads
// playgta6_relaunch_requested(); when 1 it tears the worker down and boots again with the same
// options plus the arguments at playgta6_relaunch_args_ptr() (NUL-terminated UTF-8, valid until the
// next boot), passed as WasmBootConfig::title_args.
extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_relaunch_requested(void) {
    return playgta6::boot::g_relaunch_pending ? 1 : 0;
}

extern "C" PG6_WASM_BOOT_EXPORT const char* playgta6_relaunch_args_ptr(void) {
    return playgta6::boot::g_relaunch_args.c_str();
}

// Browser storage contract (saves). The runtime writes saves below the save dir of the in-memory
// filesystem; the host (web/) mirrors them to IndexedDB/OPFS. After any completed save write
// playgta6_storage_generation() increases. The host polls it (or on visibilitychange/pagehide) and,
// when it changed, calls playgta6_storage_take_changed() which returns the container directories
// changed since the last take as newline-separated paths (clears the list; pointer valid until the next
// call), then persists those trees; removed paths show up as paths that no longer exist.
extern "C" PG6_WASM_BOOT_EXPORT uint64_t playgta6_storage_generation(void) {
    return playgta6::os::gdk::gamesave::storage_generation();
}

extern "C" PG6_WASM_BOOT_EXPORT const char* playgta6_storage_take_changed(void) {
    static std::string joined;
    joined.clear();
    for (const std::string& p : playgta6::os::gdk::gamesave::take_changed_paths()) {
        joined += p;
        joined += '\n';
    }
    return joined.c_str();
}

namespace {
constexpr char kDiagHexDigits[] = "0123456789abcdef";
constexpr size_t kMaxRuntimeDiagnosticsJsonBytes = 256u * 1024u;
constexpr size_t kMaxDiagDebugStateBytes = 4096u;
constexpr size_t kMaxDiagBcpackFormatsBytes = 512u;

void append_diag_u64(std::string& out, uint64_t value) {
    char buf[24];
    char* end = buf + sizeof(buf);
    char* cur = end;
    do {
        *--cur = static_cast<char>('0' + (value % 10u));
        value /= 10u;
    } while (value != 0u);
    out.append(cur, static_cast<size_t>(end - cur));
}

void append_diag_hex64(std::string& out, uint64_t value) {
    char buf[18];
    char* end = buf + sizeof(buf);
    char* cur = end;
    do {
        *--cur = kDiagHexDigits[value & 0xfu];
        value >>= 4u;
    } while (value != 0u);
    out.append("0x", 2);
    out.append(cur, static_cast<size_t>(end - cur));
}

void append_diag_escaped_str(std::string& out, std::string_view s, size_t max_raw_bytes) {
    const bool truncated = max_raw_bytes > 0 && s.size() > max_raw_bytes;
    if (truncated) {
        size_t cut = max_raw_bytes;
        // Avoid splitting a multi-byte UTF-8 continuation sequence when truncating.
        while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
            --cut;
        }
        s = s.substr(0, cut);
    }
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out.append("\\\"", 2); break;
            case '\\': out.append("\\\\", 2); break;
            case '\b': out.append("\\b", 2); break;
            case '\f': out.append("\\f", 2); break;
            case '\n': out.append("\\n", 2); break;
            case '\r': out.append("\\r", 2); break;
            case '\t': out.append("\\t", 2); break;
            default:
                if (c < 0x20u || c == 0x7fu) {
                    const char esc[6] = {'\\', 'u', '0', '0',
                                         kDiagHexDigits[(c >> 4u) & 0xfu],
                                         kDiagHexDigits[c & 0xfu]};
                    out.append(esc, sizeof(esc));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    if (truncated) {
        out.append("...", 3);
    }
    out.push_back('"');
}

std::string_view sanitize_json_container(std::string_view raw,
                                         char open_ch,
                                         char close_ch,
                                         std::string_view fallback) noexcept {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' ||
                            raw.front() == '\n')) {
        raw.remove_prefix(1);
    }
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' ||
                            raw.back() == '\n')) {
        raw.remove_suffix(1);
    }
    if (raw.size() >= 2 && raw.front() == open_ch && raw.back() == close_ch) {
        return raw;
    }
    return fallback;
}

double sanitize_diag_ms(double value) noexcept {
    return (std::isfinite(value) && value >= 0.0) ? value : 0.0;
}

void append_diag_double3(std::string& out, double value) {
    char buf[48];
    const int n = std::snprintf(buf, sizeof(buf), "%.3f", sanitize_diag_ms(value));
    if (n > 0) {
        out.append(buf, std::min<size_t>(static_cast<size_t>(n), sizeof(buf) - 1u));
    } else {
        out.append("0.000", 5);
    }
}

void assemble_runtime_diagnostics_json(std::string& out,
                                       const playgta6::os::scarlett::guest_api::DStorageStats& ds,
                                       bool bcpack_loaded,
                                       std::string_view bcpack_formats,
                                       std::string_view ds_debug,
                                       std::string_view blocked_waits,
                                       std::string_view blocked_sync,
                                       std::string_view live_threads,
                                       std::string_view drain_json,
                                       bool gw_enabled,
                                       const playgta6::os::guest_window::PinDiagnostics& gw_pins,
                                       const playgta6::gpu::BrowserGpuDiagSnapshot& gpu_snap,
                                       size_t gpu_max_table_entries) {
    out.clear();
    const size_t pin_count =
        std::min<size_t>(gw_pins.suspended_pin_count, std::size(gw_pins.suspended_pins));
    const size_t est_size = 2048u + std::min(bcpack_formats.size(), kMaxDiagBcpackFormatsBytes) +
                            std::min(ds_debug.size(), kMaxDiagDebugStateBytes) +
                            blocked_waits.size() + blocked_sync.size() + live_threads.size() +
                            drain_json.size() + pin_count * 64u;
    out.reserve(std::min<size_t>(est_size, kMaxRuntimeDiagnosticsJsonBytes));

    out.append("{\"dstorage\":{\"requests_completed\":");
    append_diag_u64(out, ds.requests_completed);
    out.append(",\"requests_failed\":");
    append_diag_u64(out, ds.requests_failed);
    out.append(",\"requests_cancelled\":");
    append_diag_u64(out, ds.requests_cancelled);
    out.append(",\"bytes_delivered\":");
    append_diag_u64(out, ds.bytes_delivered);
    out.append(",\"file_reads\":");
    append_diag_u64(out, ds.file_reads);
    out.append(",\"coalesced_requests\":");
    append_diag_u64(out, ds.coalesced_requests);
    out.append(",\"decompressed_requests\":");
    append_diag_u64(out, ds.decompressed_requests);
    out.append(",\"submits\":");
    append_diag_u64(out, ds.submits);
    out.append(",\"live_queues\":");
    append_diag_u64(out, ds.live_queues);
    out.append(",\"physical_page_requests\":");
    append_diag_u64(out, ds.physical_page_requests);
    out.append(",\"bcpack_requests\":");
    append_diag_u64(out, ds.bcpack_requests);
    out.append(",\"bcpack_decoded\":");
    append_diag_u64(out, ds.bcpack_decoded);
    out.append(bcpack_loaded ? ",\"bcpack_tables_loaded\":true,\"bcpack_formats\":"
                             : ",\"bcpack_tables_loaded\":false,\"bcpack_formats\":");
    append_diag_escaped_str(out, bcpack_formats, kMaxDiagBcpackFormatsBytes);
    out.append(",\"debug_state\":");
    append_diag_escaped_str(out, ds_debug, kMaxDiagDebugStateBytes);
    out.append("},\"blocked_waits\":");
    out.append(blocked_waits);
    out.append(",\"blocked_sync\":");
    out.append(blocked_sync);
    out.append(",\"live_threads\":");
    out.append(live_threads);
    out.append(",\"streaming_drain\":");
    out.append(drain_json);
    out.append(",\"guest_window\":{\"enabled\":");
    out.append(gw_enabled ? "true" : "false");
    out.append(",\"active_write_pins\":");
    append_diag_u64(out, gw_pins.active_write_pins);
    out.append(",\"suspended_write_pins\":");
    append_diag_u64(out, gw_pins.suspended_write_pins);
    out.append(",\"pin_waiters\":");
    append_diag_u64(out, gw_pins.pin_waiters);
    out.append(",\"pin_wait_count\":");
    append_diag_u64(out, gw_pins.pin_wait_count);
    out.append(",\"max_pin_wait_ms\":");
    append_diag_double3(out, gw_pins.max_pin_wait_ms);
    out.append(",\"current_max_pin_wait_ms\":");
    append_diag_double3(out, gw_pins.current_max_pin_wait_ms);
    out.append(",\"suspended_pins\":[");
    for (size_t i = 0; i < pin_count; ++i) {
        const auto& entry = gw_pins.suspended_pins[i];
        if (i != 0) {
            out.push_back(',');
        }
        out.append("{\"tid\":");
        append_diag_u64(out, entry.tid);
        out.append(",\"first_va\":\"");
        append_diag_hex64(out, entry.first_va);
        out.append("\",\"last_va\":\"");
        append_diag_hex64(out, entry.last_va);
        out.append("\"}");
    }
    out.append("]},");
    playgta6::gpu::append_browser_gpu_diagnostics_json(out, gpu_snap, gpu_max_table_entries);
    out.push_back('}');
}
}  // namespace

namespace {
// #2419: the linear-memory map (os/linear_memory_report.h): 256 MiB bands, 12 reservations per list.
std::string linear_memory_diagnostics_json() {
    playgta6::os::LinearMemoryInput in;
    in.runtime_limit = playgta6::kGuestAddressSpaceBase;
#ifdef __EMSCRIPTEN__
    in.heap_size = static_cast<uint64_t>(emscripten_get_heap_size());
    in.runtime_break = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sbrk(0)));
    const struct mallinfo mi = mallinfo();
    in.malloc_used = static_cast<uint64_t>(mi.uordblks);
    in.malloc_free = static_cast<uint64_t>(mi.fordblks);
#endif
    uint64_t vmem_meta = 0;
    if (const playgta6::os::VirtualMemoryArena* arena = playgta6::os::win32::get_vmem_arena(); arena != nullptr) {
        in.arena_reserved = arena->reserved_bytes();
        in.arena_committed = arena->committed_bytes();
        in.arena_peak_committed = arena->peak_committed_bytes();
        in.arena_decommitted_total = arena->decommitted_bytes_total();
        in.arena_space_base = arena->space_base();
        in.layout = arena->committed_layout(uint64_t{256} << 20, 12);
        vmem_meta = uint64_t{arena->reservation_count()} * 128u + (in.arena_committed >> 11);
    }
    const playgta6::os::GuestHeapStats hs = playgta6::os::default_guest_heap().stats();
    in.guest_heap_committed = hs.committed_bytes;
    in.guest_heap_live = hs.live_bytes;
    in.guest_heap_large_live = hs.large_live_bytes;
    for (size_t i = 0; i < 3 && i < playgta6::os::kHeapFamilyCount; ++i) {
        in.guest_heap_family_live[i] = hs.family[i].live_bytes;
    }
    const playgta6::os::scarlett::XMemMemorySummary xm = playgta6::os::scarlett::xmem_memory_summary();
    in.xmem_heap_bytes = xm.heap_allocated_bytes;
    in.xmem_virtual_committed = xm.virtual_committed_bytes;
    in.xmem_virtual_reserved = xm.virtual_reserved_bytes;
    in.xmem_pages_nominal = xm.physical_pages_bytes;
    in.xmem_pages_resident = xm.resident_page_bytes;
    in.xmem_pages_store = xm.store_bytes;
    const playgta6::os::scarlett::XMemCompactSlabSummary slabs = playgta6::os::scarlett::xmem_compact_slab_summary();
    in.compact_slab_bytes = slabs.bytes;
    in.compact_slab_count = slabs.count;
    in.compact_slab_max_end = slabs.max_end;
    in.compact_slabs_released = slabs.released;
    in.retired = slabs.retired;
    in.retired_forced = slabs.retired_forced;
    in.over_limit_grows = slabs.over_limit_grows;
    if (const auto device = playgta6::gpu::d3d12_xs_exports::current_device()) {
        const playgta6::gpu::d3d12_guest::DeviceStats ds = device->stats();
        in.shadow_resident = ds.shadow_resident_bytes;
        in.shadow_covered = ds.shadow_bytes;
    }
    in.heap_growth = playgta6::os::runtime_heap_growth_json();
    std::string json = playgta6::os::linear_memory_json(in);
    using playgta6::os::HostOwner;
    uint64_t owners[static_cast<size_t>(HostOwner::kCount)] = {};
    playgta6::os::host_memory_owner_snapshot(owners);
    auto fill = [&](HostOwner o, uint64_t v) { auto& s = owners[static_cast<size_t>(o)]; if (s == 0) s = v; };
    if (const auto* c = playgta6::os::win32::get_httpfs_client(); c && c->block_cache() && c->block_cache()->enabled())
        fill(HostOwner::kHttpfsBlockCache, uint64_t{c->block_cache()->live_blocks()} * c->block_cache()->block_bytes());
    fill(HostOwner::kVmemMetadata, vmem_meta);
    fill(HostOwner::kXmemMetadata, xm.pages * 96u);
    const std::string host_owners = playgta6::os::format_host_memory_nonzero_owners_json(owners);
    if (host_owners.size() > 2 && json.size() > 1 && json.back() == '}') {
        json.pop_back();
        json.append(",\"host_owners\":");
        json.append(host_owners);
        json.push_back('}');
    }
    return json;
}
}  // namespace

// Live post-legal / stall runtime diagnostics snapshot for browser diagnostic exports (additive
// export, zero ABI break): returns a NUL-terminated sanitized JSON string (valid until next call,
// bounded to kMaxRuntimeDiagnosticsJsonBytes) containing DirectStorage counters/debug state,
// Win32 blocked waits (>= 1000 ms), active non-WaitFor* sync waits (CS/SRW/CV/InitOnce), live
// guest-thread snapshots, guest streaming_drain counters + threads_in_drain when readable from
// the guest VirtualMemoryArena, guest_window pin stats, and Native-parity GPU telemetry
// (`texture_budget`, `binding_fallbacks` including `unresolved_reasons`, `gpu_drop_table`,
// `bridge_stats` including `ro_pack`, `st_spill`, and `rect_list_expanded`).
//
// Non-blocking (#2419): the sections are read on a collector thread (os/nonblocking_snapshot.h). When a
// section's lock is held past the wait budget, the export returns the previous snapshot plus
// `diagnostics_status` ({"fresh":false,...}) instead of stalling the coordinator worker that polls it.
namespace {
std::atomic<int64_t> g_runtime_diag_budget_ms{250};
std::mutex g_runtime_diag_hook_mutex;
std::function<void()> g_runtime_diag_collect_hook;

std::string collect_runtime_diagnostics_json() {
    {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lock(g_runtime_diag_hook_mutex);
            hook = g_runtime_diag_collect_hook;
        }
        if (hook) {
            hook();
        }
    }
    std::string json;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND) || defined(__EXCEPTIONS)
    try {
#endif
        const playgta6::os::scarlett::guest_api::DStorageStats ds =
            playgta6::os::scarlett::guest_api::dstorage_stats();
        const std::string ds_debug = playgta6::os::scarlett::guest_api::dstorage_debug_state();
        const std::string blocked_raw = playgta6::os::win32::blocked_waits_json(1000);
        const std::string blocked_sync_raw = playgta6::os::win32::blocked_sync_json(0);

        std::vector<uint32_t> drain_threads;
        const std::string live_threads_raw =
            playgta6::guest::live_threads_diagnostics_json(&drain_threads);

        playgta6::guest::StreamingDrainState drain{};
        if (playgta6::os::VirtualMemoryArena* arena = playgta6::os::win32::get_vmem_arena();
            arena != nullptr) {
            playgta6::os::VirtualMemoryArena::DiagnosticReads diagnostic_reads;
            drain = playgta6::guest::read_streaming_drain(
                [arena](uint64_t va, void* dst, size_t len) {
                    if (len == 0) {
                        return true;
                    }
                    if (dst == nullptr || va == 0 || va + len < va) {
                        return false;
                    }
                    if (playgta6::os::guest_window::translated(va)) {
                        if (!playgta6::os::guest_window::in_window(va + len - 1)) {
                            return false;
                        }
                        return playgta6::os::guest_window::copy_from_guest(dst, va, len);
                    }
                    return arena->read(va, dst, len);
                },
                playgta6::guest::kDrainSingletonVa);
        }
        const std::string drain_raw = playgta6::guest::streaming_drain_json(drain, drain_threads);
        const bool gw_enabled = playgta6::os::guest_window::enabled();
        const playgta6::os::guest_window::PinDiagnostics gw_pins =
            playgta6::os::guest_window::pin_diagnostics();

        const auto active_bcpack = playgta6::os::bcpack::active_tables();
        const bool bcpack_loaded = static_cast<bool>(active_bcpack);
        const std::string bcpack_formats =
            active_bcpack ? playgta6::os::bcpack::supported_formats(*active_bcpack) : std::string();

        const std::string_view blocked =
            sanitize_json_container(blocked_raw, '[', ']', "[]");
        const std::string_view blocked_sync =
            sanitize_json_container(blocked_sync_raw, '[', ']', "[]");
        const std::string_view live_threads =
            sanitize_json_container(live_threads_raw, '[', ']', "[]");
        const std::string_view drain_json =
            sanitize_json_container(drain_raw, '{', '}', "{}");

        const playgta6::gpu::BrowserGpuDiagSnapshot gpu_snap =
            playgta6::gpu::capture_browser_gpu_diagnostics_snapshot(
                playgta6::gpu::kDefaultBrowserDiagMaxTableEntries);

        assemble_runtime_diagnostics_json(
            json, ds, bcpack_loaded, bcpack_formats, ds_debug, blocked, blocked_sync, live_threads,
            drain_json, gw_enabled, gw_pins, gpu_snap,
            playgta6::gpu::kDefaultBrowserDiagMaxTableEntries);

        if (json.size() > kMaxRuntimeDiagnosticsJsonBytes) {
            assemble_runtime_diagnostics_json(
                json, ds, bcpack_loaded, bcpack_formats, ds_debug, blocked, blocked_sync,
                live_threads, drain_json, gw_enabled, gw_pins, gpu_snap, /*gpu_max_table_entries=*/8u);
        }
        if (json.size() > kMaxRuntimeDiagnosticsJsonBytes) {
            constexpr size_t kMaxRawSectionBytes = 32u * 1024u;
            const std::string_view bounded_blocked =
                blocked.size() <= kMaxRawSectionBytes ? blocked : std::string_view("[]");
            const std::string_view bounded_sync =
                blocked_sync.size() <= kMaxRawSectionBytes ? blocked_sync : std::string_view("[]");
            const std::string_view bounded_threads =
                live_threads.size() <= kMaxRawSectionBytes ? live_threads : std::string_view("[]");
            assemble_runtime_diagnostics_json(
                json, ds, bcpack_loaded, bcpack_formats, ds_debug, bounded_blocked, bounded_sync,
                bounded_threads, drain_json, gw_enabled, gw_pins, gpu_snap,
                /*gpu_max_table_entries=*/4u);
        }
        // GPU read-back gate (#2419): issued / completed / timed-out releases and ring positions.
        if (const auto dev = playgta6::gpu::d3d12_xs_exports::current_device()) {
            if (!json.empty() && json.back() == '}') {
                json.pop_back();
                json.append(",\"gpu_readback\":");
                json.append(playgta6::gpu::d3d12_guest::readback_stats_json(dev->readbacks().stats()));
                json.push_back('}');
            }
        }
        // Watched sections (BootConfig::section_open_va, #2419): only when configured; at most 64 rows.
        if (const std::string sections_raw = playgta6::guest::watched_sections_json();
            !sections_raw.empty() && !json.empty() && json.back() == '}') {
            json.pop_back();
            json.append(",\"watched_sections\":");
            json.append(sanitize_json_container(sections_raw, '{', '}', "{}"));
            json.push_back('}');
        }
        // Per-second I/O and wait timeline (os/io_timeline.h): taken here too, so a quiet second still gets its row.
        playgta6::os::io_timeline::maybe_sample();
        if (const std::string timeline = playgta6::os::io_timeline::json();
            timeline != "null" && !json.empty() && json.back() == '}' &&
            json.size() + timeline.size() + 20u <= kMaxRuntimeDiagnosticsJsonBytes) {
            json.pop_back();
            json.append(",\"io_timeline\":");
            json.append(timeline);
            json.push_back('}');
        }
        // What the wasm linear memory is made of (#2419): about 2 KiB.
        if (const std::string linear = linear_memory_diagnostics_json();
            !json.empty() && json.back() == '}' &&
            json.size() + linear.size() + 20u <= kMaxRuntimeDiagnosticsJsonBytes) {
            json.pop_back();
            json.append(",\"linear_memory\":");
            json.append(linear);
            json.push_back('}');
        }
        // Per-site wait profile windows (BootConfig::wait_profile_ms, #2419): only when configured.
        if (const std::string waits_raw = playgta6::os::win32::wait_profile_windows_json();
            !waits_raw.empty() && !json.empty() && json.back() == '}') {
            json.pop_back();
            json.append(",\"wait_profile\":");
            json.append(sanitize_json_container(waits_raw, '{', '}', "{}"));
            json.push_back('}');
        }
        return json;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND) || defined(__EXCEPTIONS)
    } catch (...) {
        return "{}";
    }
#endif
}
}  // namespace

namespace playgta6::boot {
void set_runtime_diagnostics_wait_budget_ms(int64_t ms) {
    g_runtime_diag_budget_ms.store(ms < 0 ? 0 : ms, std::memory_order_relaxed);
}
void set_runtime_diagnostics_collect_hook(std::function<void()> hook) {
    std::lock_guard<std::mutex> lock(g_runtime_diag_hook_mutex);
    g_runtime_diag_collect_hook = std::move(hook);
}
}  // namespace playgta6::boot

extern "C" PG6_WASM_BOOT_EXPORT const char* playgta6_runtime_diagnostics_json(void) {
    // Leaked on purpose: a collection stuck at exit must not see its snapshot object destroyed.
    static playgta6::os::NonBlockingSnapshot* const snapshot =
        new playgta6::os::NonBlockingSnapshot(&collect_runtime_diagnostics_json, kMaxRuntimeDiagnosticsJsonBytes);
    static std::mutex mutex;
    static std::string json;
    std::lock_guard<std::mutex> lock(mutex);
    json = snapshot->get(std::chrono::milliseconds(g_runtime_diag_budget_ms.load(std::memory_order_relaxed)));
    if (json.capacity() > kMaxRuntimeDiagnosticsJsonBytes * 2u) {
        std::string(json).swap(json);
    }
    return json.c_str();
}

extern "C" PG6_WASM_BOOT_EXPORT int32_t pg6_wasm_load_bcpack_tables(const uint8_t* data,
                                                                    uint32_t size) {
    if (data == nullptr || size == 0) {
        playgta6::os::bcpack::set_active_tables(nullptr);
        playgta6::boot::g_bcpack_loaded_via_export.store(false, std::memory_order_release);
        return 0;
    }
    if (static_cast<size_t>(size) > playgta6::boot::kMaxWasmBcpackTablesBytes) {
        playgta6::boot::log_wasm_boot(
            "[wasm_boot] warning: BCPack tables not loaded: buffer exceeds " +
            std::to_string(playgta6::boot::kMaxWasmBcpackTablesBytes) + " byte limit");
        return 0;
    }
    std::string error;
    if (!playgta6::os::bcpack::load_tables_from_memory(data, static_cast<size_t>(size), &error)) {
        playgta6::boot::log_wasm_boot(
            "[wasm_boot] warning: BCPack tables not loaded: " + error);
        return 0;
    }
    playgta6::boot::g_bcpack_loaded_via_export.store(true, std::memory_order_release);
    const auto active = playgta6::os::bcpack::active_tables();
    playgta6::boot::log_wasm_boot(
        "[wasm_boot] " + playgta6::os::bcpack::tables_status_line(active.get(), ""));
    return 1;
}
