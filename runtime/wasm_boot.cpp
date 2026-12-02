#include "wasm_boot.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include "gpu/shader_pack_index.h"
#include "gpu/small_texture_pool.h"
#include "gpu/stage_reflection.h"
#include "guest/boot.h"
#include "guest/program_loader.h"
#include "guest/streaming_drain_probe.h"
#include "os/bcpack.h"
#include "os/blocked_sync_diag.h"
#include "os/guest_window.h"
#include "os/httpfs_mailbox.h"
#include "os/httpfs_pgim_reader.h"
#include "os/image_loader.h"
#include "os/os_shim.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"
#include "os/xgamesave_local.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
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

bool starts_with_boot_prefix(std::string_view path) {
    constexpr std::string_view kBoot = "boot/";
    if (path.size() <= kBoot.size()) {
        return false;
    }
    for (size_t i = 0; i < kBoot.size(); ++i) {
        const char c = path[i];
        const char cl = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        if (cl != kBoot[i]) {
            return false;
        }
    }
    return true;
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
    while (i < json.size()) {
        const char c = json[i];
        if (c == '"') {
            std::string str;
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
    int32_t open_rel(std::string_view raw) {
        std::string rel(raw);
        std::replace(rel.begin(), rel.end(), '\\', '/');
        for (;;) {
            if (rel.size() >= 2 && rel[0] == '.' && rel[1] == '/') {
                rel.erase(0, 2);
            } else if (!rel.empty() && rel.front() == '/') {
                rel.erase(0, 1);
            } else {
                break;
            }
        }
        if (rel.empty()) {
            return -2;
        }
        const std::string lower = to_lower_ascii(rel);
        const bool has_root_prefix = lower.rfind("game/", 0) == 0 || lower.rfind("boot/", 0) == 0;
        int32_t handle = -1;
        if (!has_root_prefix) {
            handle = open_path(*cfg_, "game/" + rel);
        }
        if (handle < 0) {
            handle = open_path(*cfg_, rel);
        }
        return handle;
    }

    int64_t stat_rel(std::string_view raw) {
        std::string rel(raw);
        std::replace(rel.begin(), rel.end(), '\\', '/');
        for (;;) {
            if (rel.size() >= 2 && rel[0] == '.' && rel[1] == '/') {
                rel.erase(0, 2);
            } else if (!rel.empty() && rel.front() == '/') {
                rel.erase(0, 1);
            } else {
                break;
            }
        }
        if (rel.empty()) {
            return -2;
        }
        const std::string lower = to_lower_ascii(rel);
        const bool has_root_prefix = lower.rfind("game/", 0) == 0 || lower.rfind("boot/", 0) == 0;
        int64_t res = -2;
        if (!has_root_prefix) {
            res = stat_path(*cfg_, "game/" + rel);
            if (res >= 0 || res == -38) {
                return res;
            }
        }
        const int64_t fallback = stat_path(*cfg_, rel);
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

struct ScopedDeviceOptions {
    bool installed = false;

    void install(gpu::d3d12_guest::DeviceOptions options) {
        gpu::d3d12_xs_exports::set_device_options(std::move(options));
        installed = true;
    }

    ~ScopedDeviceOptions() {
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
    const std::string json_str(bytes.begin(), bytes.end());
    auto reflection = std::make_shared<gpu::StageReflectionIndex>();
    std::string parse_error;
    if (!gpu::parse_stage_reflection_json(json_str, reflection.get(), &parse_error)) {
        emit_boot_milestone(cfg, "SHADER_PACK", sidecar_path + " invalid: " + parse_error);
        return false;
    }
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

    std::vector<uint8_t> bytes;
    std::vector<uint8_t> scratch(chunk);
    uint64_t offset = 0;
    for (;;) {
        const size_t remaining = max_bytes - bytes.size();
        const size_t step = std::min(scratch.size(), remaining + 1);
        const int64_t n = read_path(cfg, handle, offset, scratch.data(), step);
        if (n < 0 || static_cast<uint64_t>(n) > step) {
            write_log(cfg, "[wasm_boot] warning: BCPack tables not loaded: " + path +
                               ": httpfs_read failed");
            write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
            return false;
        }
        if (n == 0) {
            break;
        }
        const size_t got = static_cast<size_t>(n);
        if (got > remaining) {
            write_log(cfg, "[wasm_boot] warning: BCPack tables not loaded: " + path +
                               ": exceeds " + std::to_string(max_bytes) + " byte limit");
            write_log(cfg, "[wasm_boot] " + os::bcpack::tables_status_line(nullptr, ""));
            return false;
        }
        bytes.insert(bytes.end(), scratch.data(), scratch.data() + got);
        offset += got;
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

    for (const std::string& path : manifest_pgim_paths) {
        const std::string norm = normalize_match_path(path);
        if (norm == canonical_boot || norm == canonical_plain ||
            (norm.size() >= canonical_suffix.size() &&
             norm.compare(norm.size() - canonical_suffix.size(), canonical_suffix.size(),
                          canonical_suffix) == 0)) {
            return path;
        }
    }

    const std::string prefix_plain = target + "/";
    const std::string prefix_boot = "boot/" + prefix_plain;
    for (const std::string& path : manifest_pgim_paths) {
        const std::string norm = normalize_match_path(path);
        if (norm.rfind(prefix_boot, 0) == 0 || norm.rfind(prefix_plain, 0) == 0) {
            return path;
        }
    }

    const std::string segment = "/" + target + "/";
    for (const std::string& path : manifest_pgim_paths) {
        const std::string norm = normalize_match_path(path);
        if (norm.find(segment) != std::string::npos) {
            return path;
        }
    }

    return "boot/" + std::string(module_name) + "/image/guest.pgim";
}

std::vector<std::string> extract_pgim_paths_from_manifest(std::string_view json) {
    std::vector<std::string> paths;
    size_t i = 0;
    while (i < json.size()) {
        if (json[i] != '"') {
            ++i;
            continue;
        }
        std::string value;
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
            paths.push_back(std::move(value));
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
    std::shared_ptr<gpu::StageReflectionIndex> stage_reflection;
    if (shader_pack && !loaded_pack_path.empty()) {
        (void)try_load_stage_reflection(cfg, loaded_pack_path, stage_reflection);
    }

    const std::string dump_dir = resolve_pipeline_dump_dir(cfg);
    if (!dump_dir.empty()) {
        emit_boot_milestone(cfg, "PIPELINE_DUMP", dump_dir);
    }

    gpu::d3d12_guest::DeviceOptions device_options;
    gpu::pipeline_prewarm().set_pack_index(shader_pack);
    device_options.shader_pack = std::move(shader_pack);
    device_options.stage_reflection = std::move(stage_reflection);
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
    (void)try_load_bcpack_tables(
        cfg, std::string_view(reinterpret_cast<const char*>(boot_options_bytes.data()),
                              boot_options_bytes.size()));
    os::win32::reset_relaunch_request();
#ifdef __EMSCRIPTEN__
    ensure_browser_save_dir();
#endif
    ScopedGpuTextureClear gpu_texture_clear_guard;
    ScopedGpuTextureCopy gpu_texture_copy_guard;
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
    os::win32::reset_relaunch_request();
#ifdef __EMSCRIPTEN__
    ensure_browser_save_dir();
#endif
    ScopedGpuTextureClear gpu_texture_clear_guard;
    ScopedGpuTextureCopy gpu_texture_copy_guard;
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
    uint32_t queued = 0;
    std::string error;
    if (!playgta6::gpu::pipeline_prewarm().load_warm_list(data, static_cast<size_t>(size), &error, &queued)) {
        return -1;
    }
    return static_cast<int32_t>(queued);
}

// Writes up to `max` 24-byte PrewarmTask records to `out`; returns how many.
extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_prewarm_take(playgta6::gpu::PrewarmTask* out, uint32_t max) {
    return static_cast<int32_t>(playgta6::gpu::pipeline_prewarm().take(out, max));
}

extern "C" PG6_WASM_BOOT_EXPORT int32_t playgta6_prewarm_complete(uint32_t id, int32_t ok, uint64_t build_ns) {
    return playgta6::gpu::pipeline_prewarm().complete(id, ok != 0, build_ns) ? 1 : 0;
}

// Writes the 48-byte PrewarmProgress to `out`.
extern "C" PG6_WASM_BOOT_EXPORT void playgta6_prewarm_progress(playgta6::gpu::PrewarmProgress* out) {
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
std::string escape_json_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}
}  // namespace

// Live post-legal / stall runtime diagnostics snapshot for browser diagnostic exports (additive
// export, zero ABI break): returns a NUL-terminated sanitized JSON string (valid until next call)
// containing DirectStorage counters/debug state, Win32 blocked waits (>= 1000 ms), active
// non-WaitFor* sync waits (CS/SRW/CV/InitOnce), live guest-thread snapshots, guest
// streaming_drain counters + threads_in_drain when readable from the guest VirtualMemoryArena,
// guest_window pin stats, and Native-parity GPU telemetry (`texture_budget`, `binding_fallbacks`,
// `gpu_drop_table`, `bridge_stats`).
extern "C" PG6_WASM_BOOT_EXPORT const char* playgta6_runtime_diagnostics_json(void) {
    static std::mutex mutex;
    static std::string json;
    std::lock_guard<std::mutex> lock(mutex);

    const playgta6::os::scarlett::guest_api::DStorageStats ds =
        playgta6::os::scarlett::guest_api::dstorage_stats();
    const std::string ds_debug = playgta6::os::scarlett::guest_api::dstorage_debug_state();
    const std::string blocked = playgta6::os::win32::blocked_waits_json(1000);
    const std::string blocked_sync = playgta6::os::win32::blocked_sync_json(0);

    std::vector<uint32_t> drain_threads;
    const std::string live_threads =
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
    const std::string drain_json = playgta6::guest::streaming_drain_json(drain, drain_threads);
    const bool gw_enabled = playgta6::os::guest_window::enabled();
    const playgta6::os::guest_window::PinDiagnostics gw_pins =
        playgta6::os::guest_window::pin_diagnostics();
    std::string gw_json;
    gw_json.reserve(256 + static_cast<size_t>(gw_pins.suspended_pin_count) * 64);
    {
        char gw_buf[256];
        std::snprintf(gw_buf,
                      sizeof(gw_buf),
                      "{\"enabled\":%s,\"active_write_pins\":%u,\"suspended_write_pins\":%u,"
                      "\"pin_waiters\":%u,\"pin_wait_count\":%llu,\"max_pin_wait_ms\":%.3f,"
                      "\"current_max_pin_wait_ms\":%.3f,\"suspended_pins\":[",
                      gw_enabled ? "true" : "false",
                      gw_pins.active_write_pins,
                      gw_pins.suspended_write_pins,
                      gw_pins.pin_waiters,
                      static_cast<unsigned long long>(gw_pins.pin_wait_count),
                      gw_pins.max_pin_wait_ms,
                      gw_pins.current_max_pin_wait_ms);
        gw_json += gw_buf;
        for (uint32_t i = 0; i < gw_pins.suspended_pin_count; ++i) {
            const auto& entry = gw_pins.suspended_pins[i];
            char entry_buf[96];
            std::snprintf(entry_buf,
                          sizeof(entry_buf),
                          "%s{\"tid\":%u,\"first_va\":\"0x%llx\",\"last_va\":\"0x%llx\"}",
                          i == 0 ? "" : ",",
                          entry.tid,
                          static_cast<unsigned long long>(entry.first_va),
                          static_cast<unsigned long long>(entry.last_va));
            gw_json += entry_buf;
        }
        gw_json += "]}";
    }

    const auto active_bcpack = playgta6::os::bcpack::active_tables();
    const bool bcpack_loaded = static_cast<bool>(active_bcpack);
    const std::string bcpack_formats =
        active_bcpack ? playgta6::os::bcpack::supported_formats(*active_bcpack) : std::string();

    json.clear();
    json.reserve(2048 + bcpack_formats.size() + ds_debug.size() + blocked.size() +
                 blocked_sync.size() + live_threads.size() + drain_json.size() + gw_json.size());
    json += "{\"dstorage\":{";
    json += "\"requests_completed\":" + std::to_string(ds.requests_completed);
    json += ",\"requests_failed\":" + std::to_string(ds.requests_failed);
    json += ",\"requests_cancelled\":" + std::to_string(ds.requests_cancelled);
    json += ",\"bytes_delivered\":" + std::to_string(ds.bytes_delivered);
    json += ",\"file_reads\":" + std::to_string(ds.file_reads);
    json += ",\"coalesced_requests\":" + std::to_string(ds.coalesced_requests);
    json += ",\"decompressed_requests\":" + std::to_string(ds.decompressed_requests);
    json += ",\"submits\":" + std::to_string(ds.submits);
    json += ",\"live_queues\":" + std::to_string(ds.live_queues);
    json += ",\"physical_page_requests\":" + std::to_string(ds.physical_page_requests);
    json += ",\"bcpack_requests\":" + std::to_string(ds.bcpack_requests);
    json += ",\"bcpack_decoded\":" + std::to_string(ds.bcpack_decoded);
    json += ",\"bcpack_tables_loaded\":" + std::string(bcpack_loaded ? "true" : "false");
    json += ",\"bcpack_formats\":" + escape_json_str(bcpack_formats);
    json += ",\"debug_state\":" + escape_json_str(ds_debug);
    json += "},\"blocked_waits\":";
    json += blocked;
    json += ",\"blocked_sync\":";
    json += blocked_sync;
    json += ",\"live_threads\":";
    json += live_threads;
    json += ",\"streaming_drain\":";
    json += drain_json;
    json += ",\"guest_window\":";
    json += gw_json;
    json.push_back(',');
    playgta6::gpu::append_browser_gpu_diagnostics_json(json);
    json.push_back('}');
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
