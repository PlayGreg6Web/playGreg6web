#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "bcpack_synthetic.h"
#include "gpu/browser_diag_json.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/shader_pack_index.h"
#include "gpu/small_texture_pool.h"
#include "guest/boot.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "guest/program_loader.h"
#include "guest/streaming_drain_probe.h"
#include "os/bcpack.h"
#include "os/guest_window.h"
#include "os/httpfs_mailbox.h"
#include "os/image_loader.h"
#include "os/os_shim.h"
#include "os/runtime_thread_counter.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/win32_rtl.h"
#include "os/win32_sync.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"
#include "wasm_boot.h"
#include "test_scratch.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_wasm_boot.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using playgta6::boot::WasmBootConfig;
using playgta6::boot::WasmBootResult;

struct FakeFile {
    std::vector<uint8_t> bytes;
};

struct FakeFs {
    std::map<std::string, FakeFile> files;
    std::map<int32_t, std::string> handles;
    int32_t next_handle = 1;
    int opens = 0;
    int reads = 0;
    int closes = 0;
    int fail_read_on = -1;  // 1-based read count to fail
    int64_t force_read_rc = 0;
    bool force_read = false;
};

FakeFs* g_fs = nullptr;
std::vector<std::string> g_logs;

int32_t fake_open(std::string_view rel_path) {
    ++g_fs->opens;
    const std::string key(rel_path);
    if (g_fs->files.find(key) == g_fs->files.end()) {
        return -2;
    }
    const int32_t h = g_fs->next_handle++;
    g_fs->handles[h] = key;
    return h;
}

int64_t fake_read(int32_t handle, uint64_t offset, void* dst, size_t len) {
    ++g_fs->reads;
    if (g_fs->fail_read_on > 0 && g_fs->reads == g_fs->fail_read_on) {
        return -9;
    }
    if (g_fs->force_read) {
        return g_fs->force_read_rc;
    }
    auto it = g_fs->handles.find(handle);
    if (it == g_fs->handles.end()) {
        return -9;
    }
    const FakeFile& file = g_fs->files[it->second];
    if (offset > file.bytes.size()) {
        return -9;
    }
    const size_t avail = file.bytes.size() - static_cast<size_t>(offset);
    const size_t n = avail < len ? avail : len;
    if (n > 0 && dst != nullptr) {
        std::memcpy(dst, file.bytes.data() + static_cast<size_t>(offset), n);
    }
    return static_cast<int64_t>(n);
}

void fake_close(int32_t handle) {
    ++g_fs->closes;
    g_fs->handles.erase(handle);
}

std::mutex g_logs_mutex;

// The boot logs from its stage reflection loader thread too.
void fake_log(std::string_view message) {
    const std::lock_guard<std::mutex> lock(g_logs_mutex);
    g_logs.emplace_back(message);
}

void put_file(FakeFs& fs, const std::string& path, std::string_view text) {
    FakeFile f;
    f.bytes.assign(text.begin(), text.end());
    fs.files[path] = std::move(f);
}

void put_bytes(FakeFs& fs, const std::string& path, std::vector<uint8_t> bytes) {
    FakeFile f;
    f.bytes = std::move(bytes);
    fs.files[path] = std::move(f);
}

std::vector<uint8_t> pgim_stub(size_t extra = 12) {
    std::vector<uint8_t> bytes(4 + extra, 0);
    bytes[0] = 'P';
    bytes[1] = 'G';
    bytes[2] = 'I';
    bytes[3] = 'M';
    for (size_t i = 0; i < extra; ++i) {
        bytes[4 + i] = static_cast<uint8_t>(i + 1);
    }
    return bytes;
}

WasmBootConfig make_cfg(FakeFs& fs) {
    g_fs = &fs;
    g_logs.clear();
    WasmBootConfig cfg;
    cfg.open_fn = fake_open;
    cfg.read_fn = fake_read;
    cfg.close_fn = fake_close;
    cfg.log_fn = fake_log;
    cfg.read_chunk_bytes = 4;
    return cfg;
}

void test_chunked_httpfs_reads() {
    FakeFs fs;
    const std::vector<uint8_t> payload = pgim_stub(12);  // 16 bytes, 4-byte chunks
    put_bytes(fs, "boot/guest.pgim", payload);
    WasmBootConfig cfg = make_cfg(fs);

    std::vector<uint8_t> out;
    std::string err;
    CHECK(playgta6::boot::load_file_via_httpfs(cfg, "boot/guest.pgim", out, err));
    CHECK(err.empty());
    CHECK(out == payload);
    CHECK(fs.opens == 1);
    CHECK(fs.closes == 1);
    CHECK(fs.handles.empty());
    CHECK(fs.reads >= 4);  // 16 bytes / 4 + possible short/eof
}

void test_close_on_read_error() {
    FakeFs fs;
    put_bytes(fs, "boot/guest.pgim", pgim_stub(32));
    WasmBootConfig cfg = make_cfg(fs);
    fs.fail_read_on = 2;

    std::vector<uint8_t> out;
    std::string err;
    CHECK(!playgta6::boot::load_file_via_httpfs(cfg, "boot/guest.pgim", out, err));
    CHECK(err.find("httpfs_read") != std::string::npos);
    CHECK(fs.opens == 1);
    CHECK(fs.closes == 1);
    CHECK(fs.handles.empty());
}

void test_max_size_guard() {
    FakeFs fs;
    put_bytes(fs, "boot/guest.pgim", pgim_stub(64));
    WasmBootConfig cfg = make_cfg(fs);
    cfg.max_file_bytes = 8;

    std::vector<uint8_t> out;
    std::string err;
    CHECK(!playgta6::boot::load_file_via_httpfs(cfg, "boot/guest.pgim", out, err));
    CHECK(err.find("max_file_bytes") != std::string::npos);
    CHECK(fs.closes == 1);
    CHECK(fs.handles.empty());
    CHECK(out.size() <= 8);
}

void test_negative_read_guard() {
    FakeFs fs;
    put_bytes(fs, "boot/guest.pgim", pgim_stub());
    WasmBootConfig cfg = make_cfg(fs);
    fs.force_read = true;
    fs.force_read_rc = -3;

    std::vector<uint8_t> out;
    std::string err;
    CHECK(!playgta6::boot::load_file_via_httpfs(cfg, "boot/guest.pgim", out, err));
    CHECK(fs.closes == 1);
}

void test_manifest_pgim_extraction() {
    const char* json = R"({
      "schema": "playgta6-recomp-program",
      "schema_version": 1,
      "modules": [
        {"module": "vcruntime140", "file": "vcruntime140.dll"},
        {"module": "game"}
      ],
      "files": [
        {"path": "vcruntime140\\image\\guest.pgim", "size": 10},
        {"path": "game/image/guest.pgim", "size": 20},
        {"path": "game/image/guest.pgim.json", "size": 4},
        {"path": "game/image/guest.pgim", "size": 20}
      ]
    })";
    const std::vector<std::string> paths = playgta6::boot::extract_pgim_paths_from_manifest(json);
    CHECK(paths.size() == 2);
    CHECK(paths[0] == "vcruntime140/image/guest.pgim");
    CHECK(paths[1] == "game/image/guest.pgim");
}

void test_escaped_pgim_path() {
    const char* json = R"({"files":[{"path":"mod\\image\\guest.pgim"}]})";
    const std::vector<std::string> paths = playgta6::boot::extract_pgim_paths_from_manifest(json);
    CHECK(paths.size() == 1);
    CHECK(paths[0] == "mod/image/guest.pgim");
}

void test_milestone_log_format() {
    FakeFs fs;
    WasmBootConfig cfg = make_cfg(fs);
    playgta6::boot::emit_boot_milestone(cfg, "PGIM_LOAD");
    playgta6::boot::emit_boot_milestone(cfg, "PGIM_LOAD", "loaded boot/guest.pgim (16 bytes)");
    playgta6::boot::emit_boot_milestone(cfg, "TLS_INIT", "smoke");
    playgta6::boot::emit_boot_milestone(cfg, "ENTRY_CALL", "");
    CHECK(g_logs.size() == 4);
    CHECK(g_logs[0] == "[boot] PGIM_LOAD");
    CHECK(g_logs[1] == "[boot] PGIM_LOAD: loaded boot/guest.pgim (16 bytes)");
    CHECK(g_logs[2] == "[boot] TLS_INIT: smoke");
    CHECK(g_logs[3] == "[boot] ENTRY_CALL");
}

void test_fallback_pgim_load() {
    FakeFs fs;
    put_bytes(fs, "boot/guest.pgim", pgim_stub(8));
    WasmBootConfig cfg = make_cfg(fs);
    cfg.manifest_path = "boot/program-manifest.json";
    cfg.fallback_pgim_path = "boot/guest.pgim";

    const WasmBootResult r = playgta6::boot::run_wasm_guest_boot(cfg);
    CHECK(r.ok);
    CHECK(!r.linked_guest_available);
    CHECK(r.modules_loaded == 1);
    CHECK(r.total_bytes_loaded == 12);
    CHECK(r.stage == "PGIM_LOAD");
    CHECK(r.exit_code == 0);
    bool saw_pgim = false;
    for (const std::string& line : g_logs) {
        if (line.find("[boot] PGIM_LOAD") == 0) {
            saw_pgim = true;
        }
    }
    CHECK(saw_pgim);
}

void test_manifest_driven_load() {
    FakeFs fs;
    put_file(fs, "boot/program-manifest.json",
             R"({"files":[{"path":"mod/image/guest.pgim"}]})");
    put_bytes(fs, "mod/image/guest.pgim", pgim_stub(4));
    WasmBootConfig cfg = make_cfg(fs);

    const WasmBootResult r = playgta6::boot::run_wasm_guest_boot(cfg);
    CHECK(r.ok);
    CHECK(r.modules_loaded == 1);
    CHECK(r.total_bytes_loaded == 8);
    CHECK(fs.files.count("boot/guest.pgim") == 0);
}

void test_invalid_pgim_magic() {
    FakeFs fs;
    std::vector<uint8_t> junk = {'N', 'O', 'P', 'E', 1, 2, 3, 4};
    put_bytes(fs, "boot/guest.pgim", junk);
    WasmBootConfig cfg = make_cfg(fs);

    const WasmBootResult r = playgta6::boot::run_wasm_guest_boot(cfg);
    CHECK(!r.ok);
    CHECK(r.stage == "pgim_magic");
    CHECK(r.error.find("invalid PGIM magic") != std::string::npos);
    CHECK(r.modules_loaded == 0);
}

void test_missing_everything() {
    FakeFs fs;
    WasmBootConfig cfg = make_cfg(fs);
    const WasmBootResult r = playgta6::boot::run_wasm_guest_boot(cfg);
    CHECK(!r.ok);
    CHECK(r.stage == "httpfs");
}

void test_has_pgim_magic() {
    const std::vector<uint8_t> ok = pgim_stub();
    CHECK(playgta6::boot::has_pgim_magic(ok));
    const uint8_t short_buf[] = {'P', 'G', 'I'};
    CHECK(!playgta6::boot::has_pgim_magic(short_buf));
    const uint8_t bad[] = {'P', 'G', 'I', 'X'};
    CHECK(!playgta6::boot::has_pgim_magic(bad));
}

void test_resolve_module_pgim_path() {
    const std::vector<std::string> manifest_paths = {
        "boot/vcruntime140_1/image/guest.pgim",
        "vcruntime140/image/guest.pgim",
        "boot/msvcp140/image/guest.pgim",
        "BOOT/Main/image/guest.pgim",
    };

    CHECK(playgta6::boot::resolve_module_pgim_path("main", manifest_paths) ==
          "BOOT/Main/image/guest.pgim");
    CHECK(playgta6::boot::resolve_module_pgim_path("MSVCP140", manifest_paths) ==
          "boot/msvcp140/image/guest.pgim");
    CHECK(playgta6::boot::resolve_module_pgim_path("vcruntime140", manifest_paths) ==
          "vcruntime140/image/guest.pgim");
    CHECK(playgta6::boot::resolve_module_pgim_path("vcruntime140_1", manifest_paths) ==
          "boot/vcruntime140_1/image/guest.pgim");

    // Prefix collision guard: "vcruntime140" must not match "vcruntime140_1".
    const std::vector<std::string> only_vcr1 = {"boot/vcruntime140_1/image/guest.pgim"};
    CHECK(playgta6::boot::resolve_module_pgim_path("vcruntime140", only_vcr1) ==
          "boot/vcruntime140/image/guest.pgim");

    // Fallback when manifest has no paths or no match.
    const std::vector<std::string> empty_paths;
    CHECK(playgta6::boot::resolve_module_pgim_path("msvcp140", empty_paths) ==
          "boot/msvcp140/image/guest.pgim");
    CHECK(playgta6::boot::resolve_module_pgim_path("ucrtbase", manifest_paths) ==
          "boot/ucrtbase/image/guest.pgim");
    CHECK(playgta6::boot::resolve_module_pgim_path("", manifest_paths).empty());
}

constexpr uint32_t kTestImageSize = 0x4000;
constexpr uint32_t kTestTextRva = 0x2000;
constexpr uint64_t kTestDllBase = 0x1'4000'0000ULL;
constexpr uint64_t kTestExeBase = 0x1'4001'0000ULL;

void put_bytes_at(std::vector<uint8_t>& buf, size_t at, const void* src, size_t n) {
    if (buf.size() < at + n) {
        buf.resize(at + n, 0);
    }
    std::memcpy(buf.data() + at, src, n);
}

void put_u16(std::vector<uint8_t>& buf, size_t at, uint16_t v) { put_bytes_at(buf, at, &v, 2); }
void put_u32(std::vector<uint8_t>& buf, size_t at, uint32_t v) { put_bytes_at(buf, at, &v, 4); }
void put_u64(std::vector<uint8_t>& buf, size_t at, uint64_t v) { put_bytes_at(buf, at, &v, 8); }

void append_le(std::vector<uint8_t>& out, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

std::vector<uint8_t> make_valid_pgim(uint64_t base, uint32_t entry_rva) {
    namespace pgim = playgta6::os::pgim;

    std::vector<uint8_t> pe_hdr(0x1000, 0);
    constexpr size_t kOpt = 0x80 + 24;
    put_u16(pe_hdr, 0, 0x5A4D);
    put_u32(pe_hdr, 0x3C, 0x80);
    put_u32(pe_hdr, 0x80, 0x00004550);
    put_u16(pe_hdr, 0x84, 0x8664);
    put_u16(pe_hdr, kOpt, 0x020B);
    put_u64(pe_hdr, kOpt + 24, base);
    put_u32(pe_hdr, kOpt + 56, kTestImageSize);
    put_u32(pe_hdr, kOpt + 108, 16);

    struct Sec {
        const char* name;
        uint32_t rva;
        uint32_t prot;
        uint32_t flags;
        std::vector<uint8_t> bytes;
    };
    std::vector<Sec> secs = {
        {"<headers>", 0, pgim::kProtRead, pgim::kSectionFlagHeaders, std::move(pe_hdr)},
        {".text", kTestTextRva, pgim::kProtRead | pgim::kProtExecute, 0, {}},
    };

    const uint64_t tables_end = 64 + 64 * secs.size();
    std::vector<uint64_t> offsets;
    uint64_t cursor = tables_end;
    for (const Sec& s : secs) {
        if (s.bytes.empty()) {
            offsets.push_back(0);
            continue;
        }
        const uint64_t off = (cursor + 4095) / 4096 * 4096;
        offsets.push_back(off);
        cursor = off + s.bytes.size();
    }

    std::vector<uint8_t> out = {'P', 'G', 'I', 'M'};
    append_le(out, 1, 4);
    append_le(out, 64, 4);
    append_le(out, 64, 4);
    append_le(out, pgim::kFlagHeadersMapped, 4);
    append_le(out, 4096, 4);
    append_le(out, base, 8);
    append_le(out, kTestImageSize, 4);
    append_le(out, 0x1000, 4);
    append_le(out, entry_rva, 4);
    append_le(out, secs.size(), 4);
    append_le(out, 0, 4);
    append_le(out, 0, 4);
    append_le(out, cursor, 8);

    for (size_t i = 0; i < secs.size(); ++i) {
        std::string name = secs[i].name;
        name.resize(16, '\0');
        out.insert(out.end(), name.begin(), name.end());
        append_le(out, secs[i].rva, 4);
        append_le(out, 0x1000, 4);
        append_le(out, secs[i].prot, 4);
        append_le(out, secs[i].flags, 4);
        append_le(out, offsets[i], 8);
        append_le(out, secs[i].bytes.size(), 8);
        append_le(out, pgim::fnv1a_64(secs[i].bytes.data(), secs[i].bytes.size()), 8);
        append_le(out, 0, 4);
        append_le(out, 0, 4);
    }
    for (size_t i = 0; i < secs.size(); ++i) {
        if (!secs[i].bytes.empty()) {
            out.resize(static_cast<size_t>(offsets[i]), 0);
            out.insert(out.end(), secs[i].bytes.begin(), secs[i].bytes.end());
        }
    }
    return out;
}

bool g_test_dllmain_ran = false;
bool g_test_entry_ran = false;
std::function<void()> g_test_entry_hook;
playgta6::GuestState* g_test_entry_state = nullptr;

void fake_dll_main(playgta6::GuestState* s) {
    g_test_dllmain_ran = true;
    s->gpr[playgta6::GuestReg::Rax] = 1;  // TRUE
    s->gpr[playgta6::GuestReg::Rsp] += 8;
}

void fake_exe_entry(playgta6::GuestState* s) {
    g_test_entry_ran = true;
    g_test_entry_state = s;
    if (g_test_entry_hook) {
        g_test_entry_hook();
    }
    g_test_entry_state = nullptr;
    s->gpr[playgta6::GuestReg::Rax] = 42;
    s->gpr[playgta6::GuestReg::Rsp] += 8;
}

const Pg6LiftedFunctionEntry kTestDllTable[] = {{kTestDllBase + kTestTextRva, &fake_dll_main}};
const uint64_t kTestDllTableCount = 1;
const Pg6LiftedFunctionEntry kTestExeTable[] = {{kTestExeBase + kTestTextRva, &fake_exe_entry}};
const uint64_t kTestExeTableCount = 1;

void test_program_boot_invalid_descriptor() {
    FakeFs fs;
    WasmBootConfig cfg = make_cfg(fs);

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, 0, kPg6ProgramModuleDll, 0, nullptr,
         nullptr, nullptr, nullptr},
        {"game.exe", "main", kTestExeBase, kTestImageSize, kTestExeBase + kTestTextRva,
         kPg6ProgramModuleMain, 0, nullptr, nullptr, nullptr, nullptr},
    };

    // Wrong version.
    const Pg6Program bad_ver{99u, 2, mods, nullptr, nullptr};
    WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, bad_ver);
    CHECK(!r.ok);
    CHECK(r.linked_guest_available);
    CHECK(r.stage == "program_prepare");
    CHECK(!r.error.empty());
    CHECK(r.modules_loaded == 0);
    CHECK(fs.opens == 0);

    // No modules.
    const Pg6Program empty_prog{kPg6ProgramVersion, 0, nullptr, nullptr, nullptr};
    r = playgta6::boot::run_wasm_program_boot(cfg, empty_prog);
    CHECK(!r.ok);
    CHECK(r.stage == "program_prepare");
    CHECK(r.error.find("no modules") != std::string::npos);

    // Main module not last.
    const Pg6ProgramModule wrong_order[] = {mods[1], mods[0]};
    const Pg6Program bad_order{kPg6ProgramVersion, 2, wrong_order, nullptr, nullptr};
    r = playgta6::boot::run_wasm_program_boot(cfg, bad_order);
    CHECK(!r.ok);
    CHECK(r.stage == "program_prepare");

    // Empty build module name.
    Pg6ProgramModule empty_name[] = {mods[0], mods[1]};
    empty_name[0].module = "";
    const Pg6Program bad_name{kPg6ProgramVersion, 2, empty_name, nullptr, nullptr};
    r = playgta6::boot::run_wasm_program_boot(cfg, bad_name);
    CHECK(!r.ok);
    CHECK(r.stage == "program_prepare");
}

void test_program_boot_missing_module_pgim() {
    FakeFs fs;
    put_file(fs, "boot/program-manifest.json",
             R"({"files":[{"path":"helper/image/guest.pgim"},{"path":"main/image/guest.pgim"}]})");
    put_bytes(fs, "helper/image/guest.pgim", pgim_stub(8));
    WasmBootConfig cfg = make_cfg(fs);

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, 0, kPg6ProgramModuleDll, 0, nullptr,
         nullptr, nullptr, nullptr},
        {"game.exe", "main", kTestExeBase, kTestImageSize, kTestExeBase + kTestTextRva,
         kPg6ProgramModuleMain, 0, nullptr, nullptr, nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 2, mods, nullptr, nullptr};

    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    CHECK(!r.ok);
    CHECK(r.linked_guest_available);
    CHECK(r.stage == "httpfs");
    CHECK(r.modules_loaded == 1);
    CHECK(r.total_bytes_loaded == 12);
    CHECK(r.error.find("httpfs_open failed") != std::string::npos);
}

void test_program_boot_bad_magic() {
    FakeFs fs;
    put_bytes(fs, "boot/helper/image/guest.pgim", pgim_stub(8));
    put_bytes(fs, "boot/main/image/guest.pgim", std::vector<uint8_t>{'B', 'A', 'D', '!', 1, 2});
    WasmBootConfig cfg = make_cfg(fs);

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, 0, kPg6ProgramModuleDll, 0, nullptr,
         nullptr, nullptr, nullptr},
        {"game.exe", "main", kTestExeBase, kTestImageSize, kTestExeBase + kTestTextRva,
         kPg6ProgramModuleMain, 0, nullptr, nullptr, nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 2, mods, nullptr, nullptr};

    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    CHECK(!r.ok);
    CHECK(r.stage == "pgim_magic");
    CHECK(r.modules_loaded == 1);
    CHECK(r.error.find("invalid PGIM magic") != std::string::npos);
}

void test_program_boot_corrupt_pgim_error_propagation() {
    FakeFs fs;
    // One module without leading "boot/", one with leading "boot/", and no manifest:
    // exercises fallback path resolution and prefix-stripping retry seamlessly.
    put_bytes(fs, "helper/image/guest.pgim", pgim_stub(12));
    put_bytes(fs, "boot/main/image/guest.pgim", pgim_stub(16));
    WasmBootConfig cfg = make_cfg(fs);

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, 0, kPg6ProgramModuleDll, 0, nullptr,
         nullptr, nullptr, nullptr},
        {"game.exe", "main", kTestExeBase, kTestImageSize, kTestExeBase + kTestTextRva,
         kPg6ProgramModuleMain, 0, nullptr, nullptr, nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 2, mods, nullptr, nullptr};

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(!r.ok);
    CHECK(r.linked_guest_available);
    CHECK(r.modules_loaded == 2);
    CHECK(r.total_bytes_loaded == 16 + 20);
    CHECK(r.stage == "load_failed");
    CHECK(!r.error.empty());
}

void test_program_boot_full_synthetic_execution() {
    FakeFs fs;
    const std::vector<uint8_t> dll_pgim = make_valid_pgim(kTestDllBase, kTestTextRva);
    const std::vector<uint8_t> exe_pgim = make_valid_pgim(kTestExeBase, kTestTextRva);
    put_file(fs, "boot/program-manifest.json",
             R"({"files":[{"path":"helper/image/guest.pgim"},{"path":"main/image/guest.pgim"}]})");
    // helper is stored under "boot/..." while manifest omits "boot/"; main matches manifest as-is.
    put_bytes(fs, "boot/helper/image/guest.pgim", dll_pgim);
    put_bytes(fs, "main/image/guest.pgim", exe_pgim);

    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, kTestDllBase + kTestTextRva,
         kPg6ProgramModuleDll, 0, kTestDllTable, &kTestDllTableCount, nullptr, nullptr},
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 2, mods, nullptr, nullptr};

    g_test_dllmain_ran = false;
    g_test_entry_ran = false;
    const bool previous_gpu_clear = playgta6::gpu::gpu_texture_clear();
    const bool previous_gpu_copy = playgta6::gpu::gpu_texture_copy();
    const bool previous_gpu_copy_transcode = playgta6::gpu::gpu_texture_copy_transcode();
    playgta6::gpu::set_gpu_texture_clear(false);
    playgta6::gpu::set_gpu_texture_copy(false);
    playgta6::gpu::set_gpu_texture_copy_transcode(false);
    bool gpu_clear_enabled_in_guest = false;
    bool gpu_copy_enabled_in_guest = false;
    bool gpu_copy_transcode_enabled_in_guest = false;
    g_test_entry_hook = [&]() {
        gpu_clear_enabled_in_guest = playgta6::gpu::gpu_texture_clear();
        gpu_copy_enabled_in_guest = playgta6::gpu::gpu_texture_copy();
        gpu_copy_transcode_enabled_in_guest = playgta6::gpu::gpu_texture_copy_transcode();
    };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    CHECK(gpu_clear_enabled_in_guest);
    CHECK(gpu_copy_enabled_in_guest);
    CHECK(gpu_copy_transcode_enabled_in_guest);
    CHECK(!playgta6::gpu::gpu_texture_clear());
    CHECK(!playgta6::gpu::gpu_texture_copy());
    CHECK(!playgta6::gpu::gpu_texture_copy_transcode());
    playgta6::gpu::set_gpu_texture_clear(previous_gpu_clear);
    playgta6::gpu::set_gpu_texture_copy(previous_gpu_copy);
    playgta6::gpu::set_gpu_texture_copy_transcode(previous_gpu_copy_transcode);
    const bool dll_registered = playgta6::os::win32::GetModuleHandleA("helper.dll") == kTestDllBase;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(r.linked_guest_available);
    CHECK(r.stage == "ENTRY_CALL");
    CHECK(r.exit_code == 42);
    CHECK(r.error.empty());
    CHECK(r.modules_loaded == 2);
    CHECK(r.total_bytes_loaded == dll_pgim.size() + exe_pgim.size());
    CHECK(g_test_dllmain_ran);
    CHECK(g_test_entry_ran);
    CHECK(dll_registered);

    int pgim_milestones = 0;
    for (const std::string& line : g_logs) {
        if (line.find("[boot] PGIM_LOAD: ") == 0) {
            ++pgim_milestones;
        }
    }
    CHECK(pgim_milestones == 2);
}

std::vector<uint8_t> make_synthetic_wgpk(const std::vector<std::pair<uint64_t, uint8_t>>& entries) {
    std::vector<uint8_t> out(16 + entries.size() * 20, 0);
    std::memcpy(out.data(), "WGPK", 4);
    const uint32_t version = 1;
    const uint32_t count = static_cast<uint32_t>(entries.size());
    const uint32_t flags = 0;
    std::memcpy(out.data() + 4, &version, 4);
    std::memcpy(out.data() + 8, &count, 4);
    std::memcpy(out.data() + 12, &flags, 4);
    for (size_t i = 0; i < entries.size(); ++i) {
        const std::string code = "// stage " + std::to_string(entries[i].second) + "\n";
        const uint32_t offset = static_cast<uint32_t>(out.size());
        const uint32_t length = static_cast<uint32_t>(code.size());
        uint8_t* entry = out.data() + 16 + i * 20;
        std::memcpy(entry, &entries[i].first, 8);
        entry[8] = entries[i].second;
        std::memcpy(entry + 12, &offset, 4);
        std::memcpy(entry + 16, &length, 4);
        out.insert(out.end(), code.begin(), code.end());
    }
    return out;
}

void setup_synthetic_program_fs(FakeFs& fs) {
    put_file(fs, "boot/program-manifest.json",
             R"({"files":[{"path":"main/image/guest.pgim"}]})");
    put_bytes(fs, "main/image/guest.pgim", make_valid_pgim(kTestExeBase, kTestTextRva));
}

void test_program_boot_scoped_httpfs_bridge() {
    FakeFs fs;
    setup_synthetic_program_fs(fs);
    // "game/<rel>" takes precedence over "<rel>" for unprefixed paths.
    put_file(fs, "game/data/config.bin", "GAME_CONFIG_DATA");
    put_file(fs, "data/config.bin", "ROOT_CONFIG_DATA");
    // Unprefixed path missing under "game/" falls back to "<rel>".
    put_file(fs, "loose/fallback.txt", "FALLBACK_PAYLOAD");
    // Already-prefixed "game/" and "boot/" paths must not be double-prefixed.
    put_file(fs, "game/exact.dat", "EXACT_GAME");
    put_file(fs, "boot/meta.txt", "BOOT_META");

    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    CHECK(playgta6::os::win32::get_httpfs_client() == nullptr);

    bool hook_ran = false;
    bool client_installed = false;
    std::string read_game_pref;
    std::string read_fallback;
    std::string read_exact_game;
    std::string read_boot_meta;
    std::string read_win32;
    bool missing_failed = false;
    bool empty_failed = false;
    bool close_ok = false;

    g_test_entry_hook = [&]() {
        hook_ran = true;
        playgta6::os::HttpfsMailboxClient* client = playgta6::os::win32::get_httpfs_client();
        client_installed = (client != nullptr);
        if (client == nullptr) {
            return;
        }

        auto read_all_via_client = [&](std::string_view path, bool& closed_out) -> std::string {
            const int32_t h = client->open(path);
            if (h < 0) {
                return {};
            }
            char buf[64]{};
            const int64_t n1 = client->read(h, 0, buf, 5);
            const int64_t n2 = client->read(h, 5, buf + 5, sizeof(buf) - 5);
            closed_out = client->close(h);
            if (n1 < 0 || n2 < 0) {
                return {};
            }
            return std::string(buf, static_cast<size_t>(n1 + n2));
        };

        bool c1 = false;
        bool c2 = false;
        bool c3 = false;
        bool c4 = false;
        read_game_pref = read_all_via_client("\\./data\\config.bin", c1);
        read_fallback = read_all_via_client("/loose/fallback.txt", c2);
        read_exact_game = read_all_via_client("/game/exact.dat", c3);
        read_boot_meta = read_all_via_client("./boot/meta.txt", c4);
        close_ok = c1 && c2 && c3 && c4;
        missing_failed = (client->open("does/not/exist.bin") < 0);
        empty_failed = (client->open("///./") < 0);

        // End-to-end Win32 CreateFileA / ReadFile / CloseHandle via the scoped bridge.
        const playgta6::os::win32::Handle fh = playgta6::os::win32::CreateFileA(
            "G:\\data\\config.bin",
            playgta6::os::win32::GENERIC_READ,
            playgta6::os::win32::FILE_SHARE_READ,
            nullptr,
            playgta6::os::win32::OPEN_EXISTING,
            playgta6::os::win32::FILE_ATTRIBUTE_NORMAL);
        if (fh != playgta6::os::win32::INVALID_HANDLE_VALUE) {
            char wbuf[64]{};
            uint32_t got = 0;
            if (playgta6::os::win32::ReadFile(fh, wbuf, sizeof(wbuf), &got, nullptr)) {
                read_win32.assign(wbuf, got);
            }
            playgta6::os::win32::CloseHandle(fh);
        }
    };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(r.exit_code == 42);
    CHECK(hook_ran);
    CHECK(client_installed);
    CHECK(read_game_pref == "GAME_CONFIG_DATA");
    CHECK(read_fallback == "FALLBACK_PAYLOAD");
    CHECK(read_exact_game == "EXACT_GAME");
    CHECK(read_boot_meta == "BOOT_META");
    CHECK(read_win32 == "GAME_CONFIG_DATA");
    CHECK(missing_failed);
    CHECK(empty_failed);
    CHECK(close_ok);
    CHECK(fs.handles.empty());
    // Scoped bridge must restore nullptr on exit.
    CHECK(playgta6::os::win32::get_httpfs_client() == nullptr);
}

void test_program_boot_preserves_existing_httpfs_client() {
    FakeFs fs;
    setup_synthetic_program_fs(fs);
    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto mb = std::make_unique<playgta6::os::HttpfsMailbox>();
    playgta6::os::HttpfsMailboxClient::init_mailbox(*mb);
    playgta6::os::HttpfsMailboxClient existing(mb.get());
    playgta6::os::win32::set_httpfs_client(&existing);

    playgta6::os::HttpfsMailboxClient* seen_inside = nullptr;
    g_test_entry_hook = [&]() {
        seen_inside = playgta6::os::win32::get_httpfs_client();
    };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(seen_inside == &existing);
    CHECK(playgta6::os::win32::get_httpfs_client() == &existing);
    playgta6::os::win32::set_httpfs_client(nullptr);
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_value;

    explicit ScopedEnvVar(const char* var_name) : name(var_name) {
        if (const char* cur = std::getenv(var_name); cur != nullptr) {
            had_prev = true;
            prev_value = cur;
        }
    }

    void set(const std::string& val) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), val.c_str());
#else
        setenv(name.c_str(), val.c_str(), 1);
#endif
    }

    void unset() const {
#ifdef _WIN32
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            set(prev_value);
        } else {
            unset();
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

void test_program_boot_shader_pack_loading() {
    ScopedEnvVar shader_pack_env("PLAYGTA6_SHADER_PACK");
    shader_pack_env.unset();
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace dx = playgta6::gpu::d3d12_xs_exports;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto run_and_probe = [&](FakeFs& fs,
                             const WasmBootConfig& cfg,
                             uint64_t vs_id,
                             uint64_t ps_id,
                             bool& resolved_out,
                             uint64_t& vs_key_out,
                             uint64_t& ps_key_out,
                             bool& unknown_resolved_out) -> WasmBootResult {
        (void)fs;
        resolved_out = false;
        vs_key_out = 0;
        ps_key_out = 0;
        unknown_resolved_out = true;

        g_test_entry_hook = [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            CHECK(dev_ptr != 0);
            auto dev = dx::current_device();
            CHECK(static_cast<bool>(dev));
            if (!dev) {
                return;
            }
            dg::GraphicsPsoSource src;
            src.desc.vs = vs_id;
            src.desc.ps = ps_id;
            resolved_out = dev->resolve_with_pack(src, &vs_key_out, &ps_key_out);

            dg::GraphicsPsoSource unknown_src;
            unknown_src.desc.vs = 0xDEADBEEF12345678ULL;
            unknown_src.desc.ps = 0xCAFEBABE87654321ULL;
            uint64_t u_vs = 0;
            uint64_t u_ps = 0;
            unknown_resolved_out = dev->resolve_with_pack(unknown_src, &u_vs, &u_ps);
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    // 1. Preferred shader pack (`shaders/splash.wgsl.pack`) resolves parsed keys.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool unknown_resolved = true;
        const WasmBootResult r = run_and_probe(
            fs, cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, unknown_resolved);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(resolved);
        CHECK(vs_key == 0x1111ULL);
        CHECK(ps_key == 0x2222ULL);
        CHECK(!unknown_resolved);
        bool saw_pack_log = false;
        bool saw_gpu_stats = false;
        for (const std::string& line : g_logs) {
            if (line == "[boot] SHADER_PACK: shaders/splash.wgsl.pack loaded (2 key(s), primary)") {
                saw_pack_log = true;
            }
            if (line.find("[boot] GPU_STATS: ") == 0) {
                saw_gpu_stats = true;
            }
        }
        CHECK(saw_pack_log);
        CHECK(saw_gpu_stats);
    }

    // 2. Missing preferred pack falls back to `shaders/fallback.wgsl.pack`.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk({{0x3333ULL, 1}, {0x4444ULL, 2}}));
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool unknown_resolved = true;
        const WasmBootResult r = run_and_probe(
            fs, cfg, 0x3333ULL, 0x4444ULL, resolved, vs_key, ps_key, unknown_resolved);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(resolved);
        CHECK(vs_key == 0x3333ULL);
        CHECK(ps_key == 0x4444ULL);
        CHECK(!unknown_resolved);
        bool saw_fallback_notice = false;
        bool saw_pack_log = false;
        for (const std::string& line : g_logs) {
            if (line ==
                "[boot] SHADER_PACK: primary shaders/splash.wgsl.pack unavailable; falling back to "
                "shaders/fallback.wgsl.pack") {
                saw_fallback_notice = true;
            }
            if (line ==
                "[boot] SHADER_PACK: shaders/fallback.wgsl.pack loaded (2 key(s), fallback)") {
                saw_pack_log = true;
            }
        }
        CHECK(saw_fallback_notice);
        CHECK(saw_pack_log);
    }

    // 3. Missing shader packs degrade cleanly without failing boot (and previous pack is not leaked).
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = true;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool unknown_resolved = true;
        const WasmBootResult r = run_and_probe(
            fs, cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, unknown_resolved);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(!resolved);
        CHECK(!unknown_resolved);
        bool saw_none_log = false;
        for (const std::string& line : g_logs) {
            if (line == "[boot] SHADER_PACK: none loaded (draws will use unresolved PSOs)") {
                saw_none_log = true;
            }
        }
        CHECK(saw_none_log);
    }

    // 4. Malformed shader pack degrades cleanly without failing boot.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack", {'N', 'O', 'P', 'E', 0, 1, 2, 3});
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = true;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool unknown_resolved = true;
        const WasmBootResult r = run_and_probe(
            fs, cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, unknown_resolved);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(!resolved);
    }
}

constexpr const char* kValidReflectionJson =
    R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {
  "0x0000000000001111": {"stage": "vertex",
    "vertex_inputs": [{"location": 0, "vb_slot": 0, "byte_offset": 0, "components": 4,
                       "component_type": "f32"}],
    "bindings": [{"group": 0, "binding": 0, "kind": "uniform",
                  "source": {"user_sgpr": 8, "table_byte_offset": 0}}]},
  "0x0000000000002222": {"stage": "fragment",
    "bindings": [{"group": 0, "binding": 1, "kind": "sampler", "source": {"static_sampler": 0}}]}
}})";

bool saw_log(const std::string& expected) {
    for (const std::string& line : g_logs) {
        if (line == expected) {
            return true;
        }
    }
    return false;
}

bool saw_log_prefix(const std::string& prefix) {
    for (const std::string& line : g_logs) {
        if (line.rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

void test_try_load_stage_reflection() {
    using playgta6::boot::try_load_stage_reflection;
    using playgta6::gpu::ReflectedStage;
    using playgta6::gpu::StageReflectionIndex;

    // 1. Valid sidecar parses into a StageReflectionIndex with the expected stages.
    {
        FakeFs fs;
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", kValidReflectionJson);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 64;
        std::shared_ptr<StageReflectionIndex> reflection;
        CHECK(try_load_stage_reflection(cfg, "shaders/splash.wgsl.pack", reflection));
        CHECK(static_cast<bool>(reflection));
        if (reflection) {
            CHECK(reflection->size() == 2);
            auto vs = reflection->find(0x1111ULL);
            CHECK(vs != reflection->end());
            if (vs != reflection->end()) {
                CHECK(vs->second.stage == ReflectedStage::Vertex);
                CHECK(vs->second.vertex_inputs.size() == 1);
                CHECK(vs->second.bindings.size() == 1);
            }
            auto ps = reflection->find(0x2222ULL);
            CHECK(ps != reflection->end());
            if (ps != reflection->end()) {
                CHECK(ps->second.stage == ReflectedStage::Fragment);
            }
        }
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json loaded (2 stage(s))"));
        CHECK(fs.handles.empty());
    }

    // 2. Missing sidecar: false, no output, no log line.
    {
        FakeFs fs;
        WasmBootConfig cfg = make_cfg(fs);
        std::shared_ptr<StageReflectionIndex> reflection;
        CHECK(!try_load_stage_reflection(cfg, "shaders/splash.wgsl.pack", reflection));
        CHECK(!reflection);
        CHECK(g_logs.empty());
        CHECK(fs.opens == 2);  // `.reflect.bin` (ROADMAP B3), then `.reflect.json`
    }

    // 3. Empty pack path: false without touching HTTPFS.
    {
        FakeFs fs;
        WasmBootConfig cfg = make_cfg(fs);
        std::shared_ptr<StageReflectionIndex> reflection;
        CHECK(!try_load_stage_reflection(cfg, "", reflection));
        CHECK(!reflection);
        CHECK(fs.opens == 0);
    }

    // 4. Malformed sidecar: false, output untouched, concise SHADER_PACK warning.
    {
        FakeFs fs;
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", "{\"schema\": ");
        WasmBootConfig cfg = make_cfg(fs);
        std::shared_ptr<StageReflectionIndex> reflection;
        CHECK(!try_load_stage_reflection(cfg, "shaders/splash.wgsl.pack", reflection));
        CHECK(!reflection);
        CHECK(saw_log_prefix(
            "[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json invalid: "));
        CHECK(fs.handles.empty());
    }
}

void test_program_boot_stage_reflection_sidecar() {
    ScopedEnvVar shader_pack_env("PLAYGTA6_SHADER_PACK");
    shader_pack_env.unset();
    namespace dx = playgta6::gpu::d3d12_xs_exports;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto run = [&](const WasmBootConfig& cfg) -> WasmBootResult {
        g_test_entry_hook = nullptr;
        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    // 1. Primary pack + valid sidecar: sidecar loaded next to the primary pack.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", kValidReflectionJson);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run(cfg);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json loaded (2 stage(s))"));
    }

    // 2. Fallback pack: the sidecar is looked up next to the pack that actually loaded.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        put_file(fs, "shaders/fallback.wgsl.pack.reflect.json", kValidReflectionJson);
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", kValidReflectionJson);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run(cfg);
        CHECK(r.ok);
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/fallback.wgsl.pack.reflect.json loaded (2 stage(s))"));
        CHECK(!saw_log_prefix("[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json"));
    }

    // 3. Pack without sidecar: boot succeeds, no sidecar milestone.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack", make_synthetic_wgpk({{0x1111ULL, 1}}));
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run(cfg);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(!saw_log_prefix("[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json"));
    }

    // 4. Malformed sidecar: warning milestone, boot still succeeds.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack", make_synthetic_wgpk({{0x1111ULL, 1}}));
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", "not json");
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run(cfg);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(saw_log_prefix(
            "[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json invalid: "));
    }

    // 5. No pack loaded: no sidecar lookup even when a sidecar exists.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", kValidReflectionJson);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run(cfg);
        CHECK(r.ok);
        CHECK(!saw_log_prefix("[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json"));
    }
}

void test_program_boot_merged_shader_pack_and_env_override() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace dx = playgta6::gpu::d3d12_xs_exports;
    using playgta6::boot::ShaderPackCandidate;
    using playgta6::boot::resolve_shader_pack_candidates;
    using playgta6::boot::sanitize_shader_pack_env_path;

    // 1. PLAYGTA6_SHADER_PACK sanitization unit checks.
    CHECK(sanitize_shader_pack_env_path("").empty());
    CHECK(sanitize_shader_pack_env_path("   \t\r\n ").empty());
    CHECK(sanitize_shader_pack_env_path("merged.wgsl.pack") == "shaders/merged.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("custom.wgsl.pack") == "shaders/custom.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("shaders/custom.wgsl.pack") == "shaders/custom.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("/shaders/merged.wgsl.pack") == "shaders/merged.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("  ./shaders\\sub\\pack.wgsl.pack  ") ==
          "shaders/sub/pack.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("alt/pack.wgsl.pack") == "alt/pack.wgsl.pack");
    CHECK(sanitize_shader_pack_env_path("C:\\work\\merged.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("\\\\server\\share\\merged.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("/tmp/merged.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("shaders/../secret.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("../merged.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("shaders/").empty());
    CHECK(sanitize_shader_pack_env_path("shaders//merged.wgsl.pack").empty());
    CHECK(sanitize_shader_pack_env_path("shaders/bad\npack.wgsl.pack").empty());

    // 2. Candidate resolution & deduplication unit checks.
    {
        const WasmBootConfig cfg;
        const std::vector<ShaderPackCandidate> cands = resolve_shader_pack_candidates(cfg, "");
        CHECK(cands.size() == 3);
        if (cands.size() == 3) {
            CHECK(cands[0].path == "shaders/splash.wgsl.pack" && !cands[0].is_fallback);
            CHECK(cands[1].path == "shaders/merged.wgsl.pack" && !cands[1].is_fallback);
            CHECK(cands[2].path == "shaders/fallback.wgsl.pack" && cands[2].is_fallback);
        }
    }
    {
        const WasmBootConfig cfg;
        const std::vector<ShaderPackCandidate> cands =
            resolve_shader_pack_candidates(cfg, "/shaders/custom.wgsl.pack");
        CHECK(cands.size() == 2);
        if (cands.size() == 2) {
            CHECK(cands[0].path == "shaders/custom.wgsl.pack" && !cands[0].is_fallback);
            CHECK(cands[1].path == "shaders/fallback.wgsl.pack" && cands[1].is_fallback);
        }
    }
    {
        const WasmBootConfig cfg;
        const std::vector<ShaderPackCandidate> cands =
            resolve_shader_pack_candidates(cfg, "shaders/fallback.wgsl.pack");
        CHECK(cands.size() == 1);
        if (cands.size() == 1) {
            CHECK(cands[0].path == "shaders/fallback.wgsl.pack" && !cands[0].is_fallback);
        }
    }
    {
        // Invalid host path in env is ignored; defaults remain intact.
        const WasmBootConfig cfg;
        const std::vector<ShaderPackCandidate> cands =
            resolve_shader_pack_candidates(cfg, "C:\\host\\merged.wgsl.pack");
        CHECK(cands.size() == 3);
    }
    {
        // Explicit non-default cfg.shader_pack_path beats env and skips merged.wgsl.pack.
        WasmBootConfig cfg;
        cfg.shader_pack_path = "shaders/explicit.wgsl.pack";
        const std::vector<ShaderPackCandidate> cands =
            resolve_shader_pack_candidates(cfg, "shaders/env.wgsl.pack");
        CHECK(cands.size() == 2);
        if (cands.size() == 2) {
            CHECK(cands[0].path == "shaders/explicit.wgsl.pack" && !cands[0].is_fallback);
            CHECK(cands[1].path == "shaders/fallback.wgsl.pack" && cands[1].is_fallback);
        }
    }
    {
        WasmBootConfig cfg;
        cfg.fallback_shader_pack_path = "shaders/merged.wgsl.pack";
        const std::vector<ShaderPackCandidate> cands = resolve_shader_pack_candidates(cfg, "");
        CHECK(cands.size() == 2);
        if (cands.size() == 2) {
            CHECK(cands[0].path == "shaders/splash.wgsl.pack" && !cands[0].is_fallback);
            CHECK(cands[1].path == "shaders/merged.wgsl.pack" && cands[1].is_fallback);
        }
    }
    {
        WasmBootConfig cfg;
        cfg.shader_pack_path.clear();
        cfg.fallback_shader_pack_path.clear();
        CHECK(resolve_shader_pack_candidates(cfg, "shaders/env.wgsl.pack").empty());
    }

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto run_and_probe = [&](const WasmBootConfig& cfg,
                             uint64_t vs_id,
                             uint64_t ps_id,
                             bool& resolved_out,
                             uint64_t& vs_key_out,
                             uint64_t& ps_key_out,
                             bool& reflected_out) -> WasmBootResult {
        resolved_out = false;
        vs_key_out = 0;
        ps_key_out = 0;
        reflected_out = false;

        g_test_entry_hook = [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            CHECK(static_cast<bool>(dev));
            if (!dev) {
                return;
            }
            dg::GraphicsPsoSource src;
            src.desc.vs = vs_id;
            src.desc.ps = ps_id;
            src.root_signature = playgta6::guest::com::create_object<dg::RootSignature>(
                playgta6::guest::com::implements(dg::kID3D12RootSignature),
                dev,
                std::make_unique<playgta6::gpu::d3d::RootSignature>());
            resolved_out = dev->resolve_with_pack(src, &vs_key_out, &ps_key_out);
            reflected_out = src.reflected;
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    ScopedEnvVar env_guard("PLAYGTA6_SHADER_PACK");
    constexpr const char* kJoinableReflectionJson =
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {
  "0x0000000000001111": {"stage": "vertex", "vertex_inputs": [], "bindings": []},
  "0x0000000000002222": {"stage": "fragment", "bindings": []}
}})";

    // 3. shaders/splash.wgsl.pack still wins when splash, merged, and fallback all exist.
    {
        env_guard.unset();
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        put_file(fs, "shaders/splash.wgsl.pack.reflect.json", kJoinableReflectionJson);
        put_bytes(fs, "shaders/merged.wgsl.pack",
                  make_synthetic_wgpk({{0x3333ULL, 1}, {0x4444ULL, 2}}));
        put_file(fs, "shaders/merged.wgsl.pack.reflect.json", kJoinableReflectionJson);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk({{0x5555ULL, 1}, {0x6666ULL, 2}}));

        bool merged_opened = false;
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
            if (rel_path == "shaders/merged.wgsl.pack") {
                merged_opened = true;
            }
            return fake_open(rel_path);
        };

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool reflected = false;
        const WasmBootResult r =
            run_and_probe(cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, reflected);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(reflected);
        CHECK(vs_key == 0x1111ULL);
        CHECK(ps_key == 0x2222ULL);
        CHECK(!merged_opened);
        CHECK(saw_log("[boot] SHADER_PACK: shaders/splash.wgsl.pack loaded (2 key(s), primary)"));
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/splash.wgsl.pack.reflect.json loaded (2 stage(s))"));
        CHECK(!saw_log_prefix("[boot] SHADER_PACK: shaders/merged.wgsl.pack"));
    }

    // 4. shaders/merged.wgsl.pack (+ .reflect.json) loads when splash is absent, BEFORE fallback.
    {
        env_guard.unset();
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/merged.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        put_file(fs, "shaders/merged.wgsl.pack.reflect.json", kJoinableReflectionJson);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk({{0x5555ULL, 1}, {0x6666ULL, 2}}));
        put_file(fs, "shaders/fallback.wgsl.pack.reflect.json", kJoinableReflectionJson);

        bool fallback_opened = false;
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
            if (rel_path == "shaders/fallback.wgsl.pack") {
                fallback_opened = true;
            }
            return fake_open(rel_path);
        };

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool reflected = false;
        const WasmBootResult r =
            run_and_probe(cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, reflected);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(reflected);
        CHECK(vs_key == 0x1111ULL);
        CHECK(ps_key == 0x2222ULL);
        CHECK(!fallback_opened);
        CHECK(saw_log("[boot] SHADER_PACK: shaders/merged.wgsl.pack loaded (2 key(s), primary)"));
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/merged.wgsl.pack.reflect.json loaded (2 stage(s))"));
        CHECK(!saw_log_prefix("[boot] SHADER_PACK: shaders/fallback.wgsl.pack"));
    }

    // 5. shaders/fallback.wgsl.pack still loads when neither splash nor merged exists.
    {
        env_guard.unset();
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk({{0x5555ULL, 1}, {0x6666ULL, 2}}));
        put_file(fs, "shaders/fallback.wgsl.pack.reflect.json", kValidReflectionJson);

        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool reflected = false;
        const WasmBootResult r =
            run_and_probe(cfg, 0x5555ULL, 0x6666ULL, resolved, vs_key, ps_key, reflected);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(!reflected);
        CHECK(vs_key == 0x5555ULL);
        CHECK(ps_key == 0x6666ULL);
        CHECK(saw_log(
            "[boot] SHADER_PACK: primary shaders/splash.wgsl.pack unavailable; falling back to "
            "shaders/fallback.wgsl.pack"));
        CHECK(saw_log("[boot] SHADER_PACK: shaders/fallback.wgsl.pack loaded (2 key(s), fallback)"));
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/fallback.wgsl.pack.reflect.json loaded (2 stage(s))"));
    }

    // 6. PLAYGTA6_SHADER_PACK env var overrides default primary pack + loads matching sidecar.
    {
        env_guard.set("/shaders/custom.wgsl.pack");
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack",
                  make_synthetic_wgpk({{0x9999ULL, 1}, {0xAAAAULL, 2}}));
        put_bytes(fs, "shaders/custom.wgsl.pack",
                  make_synthetic_wgpk({{0x1111ULL, 1}, {0x2222ULL, 2}}));
        put_file(fs, "shaders/custom.wgsl.pack.reflect.json", kJoinableReflectionJson);

        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool reflected = false;
        const WasmBootResult r =
            run_and_probe(cfg, 0x1111ULL, 0x2222ULL, resolved, vs_key, ps_key, reflected);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(reflected);
        CHECK(vs_key == 0x1111ULL);
        CHECK(ps_key == 0x2222ULL);
        CHECK(saw_log("[boot] SHADER_PACK: shaders/custom.wgsl.pack loaded (2 key(s), primary)"));
        CHECK(saw_log(
            "[boot] SHADER_PACK: shaders/custom.wgsl.pack.reflect.json loaded (2 stage(s))"));
    }

    // 7. Explicit non-default cfg.shader_pack_path takes precedence over PLAYGTA6_SHADER_PACK.
    {
        env_guard.set("shaders/custom.wgsl.pack");
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/custom.wgsl.pack",
                  make_synthetic_wgpk({{0x9999ULL, 1}, {0xAAAAULL, 2}}));
        put_bytes(fs, "shaders/explicit.wgsl.pack",
                  make_synthetic_wgpk({{0x7777ULL, 1}, {0x8888ULL, 2}}));

        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        cfg.shader_pack_path = "shaders/explicit.wgsl.pack";

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        bool reflected = false;
        const WasmBootResult r =
            run_and_probe(cfg, 0x7777ULL, 0x8888ULL, resolved, vs_key, ps_key, reflected);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(!reflected);
        CHECK(vs_key == 0x7777ULL);
        CHECK(ps_key == 0x8888ULL);
        CHECK(saw_log("[boot] SHADER_PACK: shaders/explicit.wgsl.pack loaded (2 key(s), primary)"));
    }
}

void test_program_boot_pipeline_dump_triggers() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace dx = playgta6::gpu::d3d12_xs_exports;

    // Verify trailing-field aggregate initialization compatibility (without dump_pipelines_dir).
    {
        WasmBootConfig legacy_init{"boot/program-manifest.json",
                                   "boot/guest.pgim",
                                   "shaders/splash.wgsl.pack",
                                   "shaders/fallback.wgsl.pack",
                                   4096,
                                   1024 * 1024,
                                   {},
                                   {},
                                   {},
                                   {}};
        CHECK(legacy_init.dump_pipelines_dir.empty());
    }

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto run_boot_with_hook = [&](const WasmBootConfig& cfg,
                                  std::function<void()> hook) -> WasmBootResult {
        g_test_entry_hook = std::move(hook);
        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    ScopedEnvVar env_guard("PG6_DUMP_PIPELINES");

    // 1. Default WasmBootConfig does NOT enable pipeline dumping when flag & env are absent.
    {
        env_guard.unset();
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool device_created = false;
        bool dump_active = true;
        const WasmBootResult r = run_boot_with_hook(cfg, [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            device_created = static_cast<bool>(dev);
            if (dev) {
                dump_active = (dev->pipeline_dump() != nullptr);
            }
        });
        CHECK(r.ok);
        CHECK(device_created);
        CHECK(!dump_active);
        CHECK(fs.handles.empty());
        bool saw_dump_log = false;
        for (const std::string& line : g_logs) {
            if (line.find("[boot] PIPELINE_DUMP") == 0) {
                saw_dump_log = true;
            }
        }
        CHECK(!saw_dump_log);
    }

    // 2. Explicit cfg.dump_pipelines_dir enables dumping and emits PIPELINE_DUMP milestone.
    {
        env_guard.unset();
        const std::filesystem::path temp_dir =
            std::filesystem::path(pg6_test::scratch_path("pg6_test_wasm_boot_explicit_dump"));
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);

        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        cfg.dump_pipelines_dir = temp_dir.string();

        bool dump_active = false;
        std::string observed_dir;
        const WasmBootResult r = run_boot_with_hook(cfg, [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            if (dev && dev->pipeline_dump() != nullptr) {
                dump_active = true;
                observed_dir = dev->pipeline_dump()->dir();
            }
        });
        CHECK(r.ok);
        CHECK(dump_active);
        CHECK(observed_dir == cfg.dump_pipelines_dir);
        CHECK(std::filesystem::exists(temp_dir / "manifest.json", ec));

        bool saw_dump_log = false;
        const std::string expected_line = "[boot] PIPELINE_DUMP: " + cfg.dump_pipelines_dir;
        for (const std::string& line : g_logs) {
            if (line == expected_line) {
                saw_dump_log = true;
            }
        }
        CHECK(saw_dump_log);

        std::filesystem::remove_all(temp_dir, ec);
    }

    // 3. PG6_DUMP_PIPELINES environment variable activates dumping when config dir is empty.
    {
        const std::filesystem::path temp_dir =
            std::filesystem::path(pg6_test::scratch_path("pg6_test_wasm_boot_env_dump"));
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
        env_guard.set(temp_dir.string());

        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool dump_active = false;
        std::string observed_dir;
        const WasmBootResult r = run_boot_with_hook(cfg, [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            if (dev && dev->pipeline_dump() != nullptr) {
                dump_active = true;
                observed_dir = dev->pipeline_dump()->dir();
            }
        });
        CHECK(r.ok);
        CHECK(dump_active);
        CHECK(observed_dir == temp_dir.string());

        bool saw_dump_log = false;
        const std::string expected_line = "[boot] PIPELINE_DUMP: " + temp_dir.string();
        for (const std::string& line : g_logs) {
            if (line == expected_line) {
                saw_dump_log = true;
            }
        }
        CHECK(saw_dump_log);

        env_guard.unset();
        std::filesystem::remove_all(temp_dir, ec);
    }

    // 4. HTTPFS `shaders/dump_pipelines.flag` triggers `PIPELINE_DUMP: /pg6_dump` and
    //    immediately closes the probed handle.
    {
        env_guard.unset();
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_file(fs, "shaders/dump_pipelines.flag", "1");
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool handles_empty_at_entry = false;
        int closes_at_entry = 0;
        const WasmBootResult r = run_boot_with_hook(cfg, [&]() {
            handles_empty_at_entry = fs.handles.empty();
            closes_at_entry = fs.closes;
        });
        CHECK(r.ok);
        CHECK(handles_empty_at_entry);
        CHECK(closes_at_entry >= 3);  // manifest + main pgim + dump_pipelines.flag
        CHECK(fs.handles.empty());

        bool saw_dump_log = false;
        for (const std::string& line : g_logs) {
            if (line == "[boot] PIPELINE_DUMP: /pg6_dump") {
                saw_dump_log = true;
            }
        }
        CHECK(saw_dump_log);
    }
}

void test_wgpu_features_and_dstorage_defaults() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace dx = playgta6::gpu::d3d12_xs_exports;
    namespace pso = playgta6::gpu::pso;

    // 1. Default WasmBootConfig enables negotiated WebGPU features, 4 DirectStorage workers,
    //    1 MiB boot-time HTTPFS read chunks, and 4 MiB ScopedWin32HttpfsBridge direct chunks (#2419, #663).
    const WasmBootConfig cfg;
    CHECK(cfg.dstorage_worker_threads == 4);
    CHECK(cfg.dstorage_worker_threads == playgta6::boot::kDefaultDStorageWorkerThreads);
    CHECK(cfg.read_chunk_bytes == playgta6::boot::kDefaultHttpfsReadChunkBytes);
    CHECK(cfg.read_chunk_bytes == 1024u * 1024u);
    CHECK(playgta6::boot::kDefaultWin32HttpfsBridgeChunkBytes == 4u * 1024u * 1024u);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(0) == playgta6::boot::kMinDStorageWorkerThreads);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(1) == 1u);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(4) == 4u);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(playgta6::boot::kMaxDStorageWorkerThreads) ==
          playgta6::boot::kMaxDStorageWorkerThreads);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(999) == playgta6::boot::kMaxDStorageWorkerThreads);
    CHECK(cfg.wgpu_features == playgta6::boot::kDefaultWasmWgpuFeatures);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::TextureCompressionBc) != 0);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::Depth32FloatStencil8) != 0);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::Rg11b10UfloatRenderable) != 0);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::TextureFormatsTier1) != 0);
    // Browser-negotiated optional features (R22 P0 #2) enabled by default with per-device worker fallbacks.
    CHECK((cfg.wgpu_features & pso::WgpuFeature::DepthClipControl) != 0);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::Float32Blendable) != 0);
    CHECK((cfg.wgpu_features & pso::WgpuFeature::DualSourceBlending) != 0);

    // 2. Trailing-field aggregate initialization keeps the new defaults intact.
    {
        WasmBootConfig legacy_init{"boot/program-manifest.json",
                                   "boot/guest.pgim",
                                   "shaders/splash.wgsl.pack",
                                   "shaders/fallback.wgsl.pack",
                                   4096,
                                   1024 * 1024,
                                   {},
                                   {},
                                   {},
                                   {}};
        CHECK(legacy_init.wgpu_features == playgta6::boot::kDefaultWasmWgpuFeatures);
        CHECK(legacy_init.dstorage_worker_threads == 4);
    }

    // 3. pso::map_texture_format accepts BC1/BC3/BC7, D32_FLOAT_S8X24_UINT, R11G11B10_FLOAT,
    //    and texture-formats-tier1 formats cleanly with cfg.wgpu_features.
    const auto bc1 = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(71), pso::FormatUsage::Sampled, cfg.wgpu_features);
    CHECK(bc1.supported());
    CHECK(bc1.format == pso::WgpuTextureFormat::Bc1RgbaUnorm);
    CHECK((bc1.diagnostics & (pso::FormatDiag::FeatureFallback | pso::FormatDiag::NeedsCpuConversion)) == 0);

    const auto bc3 = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(77), pso::FormatUsage::Sampled, cfg.wgpu_features);
    CHECK(bc3.supported());
    CHECK(bc3.format == pso::WgpuTextureFormat::Bc3RgbaUnorm);
    CHECK((bc3.diagnostics & (pso::FormatDiag::FeatureFallback | pso::FormatDiag::NeedsCpuConversion)) == 0);

    const auto bc7 = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(98), pso::FormatUsage::Sampled, cfg.wgpu_features);
    CHECK(bc7.supported());
    CHECK(bc7.format == pso::WgpuTextureFormat::Bc7RgbaUnorm);
    CHECK((bc7.diagnostics & (pso::FormatDiag::FeatureFallback | pso::FormatDiag::NeedsCpuConversion)) == 0);

    const auto d32s8 = pso::map_texture_format(
        static_cast<pso::DxgiFormat>(20), pso::FormatUsage::DepthStencil, cfg.wgpu_features);
    CHECK(d32s8.supported());
    CHECK(d32s8.format == pso::WgpuTextureFormat::Depth32FloatStencil8);
    CHECK((d32s8.diagnostics & pso::FormatDiag::FeatureFallback) == 0);

    const auto rg11b10 = pso::map_texture_format(
        pso::DxgiFormat::R11G11B10_FLOAT, pso::FormatUsage::RenderTarget, cfg.wgpu_features);
    CHECK(rg11b10.supported());
    CHECK(rg11b10.format == pso::WgpuTextureFormat::Rg11b10Ufloat);
    CHECK((rg11b10.diagnostics & pso::FormatDiag::FeatureFallback) == 0);

    const auto r16_unorm = pso::map_texture_format(
        pso::DxgiFormat::R16_UNORM, pso::FormatUsage::RenderTarget, cfg.wgpu_features);
    CHECK(r16_unorm.supported());
    CHECK(r16_unorm.format == pso::WgpuTextureFormat::R16Unorm);
    CHECK((r16_unorm.diagnostics & pso::FormatDiag::FeatureFallback) == 0);

    // 4. run_wasm_program_boot always installs DeviceOptions with bridge.features even when
    //    no shader pack and no pipeline dump directory are configured.
    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto probe_device_features = [&](const WasmBootConfig& boot_cfg,
                                     uint32_t& observed_features_out) -> WasmBootResult {
        observed_features_out = 0xFFFFFFFFu;
        g_test_entry_hook = [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            CHECK(static_cast<bool>(dev));
            if (dev) {
                observed_features_out = dev->state_bridge().options().features;
            }
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(boot_cfg, prog);
        g_test_entry_hook = nullptr;
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    ScopedEnvVar env_guard("PG6_DUMP_PIPELINES");
    env_guard.unset();

    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig boot_cfg = make_cfg(fs);
        boot_cfg.read_chunk_bytes = 4096;
        uint32_t observed = 0;
        const WasmBootResult r = probe_device_features(boot_cfg, observed);
        CHECK(r.ok);
        CHECK(observed == playgta6::boot::kDefaultWasmWgpuFeatures);
    }

    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig boot_cfg = make_cfg(fs);
        boot_cfg.read_chunk_bytes = 4096;
        boot_cfg.wgpu_features = pso::WgpuFeature::TextureCompressionBc;
        boot_cfg.dstorage_worker_threads = 2;
        uint32_t observed = 0;
        const WasmBootResult r = probe_device_features(boot_cfg, observed);
        CHECK(r.ok);
        CHECK(observed == pso::WgpuFeature::TextureCompressionBc);
    }

    // 5. Out-of-range dstorage_worker_threads (0 and 999) clamp safely during boot without
    //    stranding parallel DirectStorage work or exceeding kMaxDStorageWorkerThreads.
    for (const uint32_t requested_workers : {0u, playgta6::boot::kDefaultDStorageWorkerThreads, 999u}) {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig boot_cfg = make_cfg(fs);
        boot_cfg.read_chunk_bytes = 4096;
        boot_cfg.dstorage_worker_threads = requested_workers;

        static std::atomic<int> g_clamped_items{0};
        g_clamped_items.store(0, std::memory_order_relaxed);
        uint32_t active_after_parallel = 0;

        g_test_entry_hook = [&]() {
            playgta6::os::scarlett::guest_api::dstorage_parallel_for_tests(16u, [](size_t) {
                g_clamped_items.fetch_add(1, std::memory_order_relaxed);
            });
            active_after_parallel = playgta6::os::scarlett::guest_api::dstorage_active_worker_count();
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        playgta6::os::scarlett::guest_api::reset_xbox_scarlett_guest();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(boot_cfg, prog);
        g_test_entry_hook = nullptr;
        playgta6::os::scarlett::guest_api::reset_xbox_scarlett_guest();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);

        CHECK(r.ok);
        CHECK(g_clamped_items.load(std::memory_order_acquire) == 16);
        CHECK(active_after_parallel <= playgta6::boot::kMaxDStorageWorkerThreads);
    }
}

void test_wasm_input_state_and_game_input_wiring() {
    namespace scarlett = playgta6::os::scarlett;
    namespace input_btn = playgta6::os::input_button;

    // 1. Verify exported linear-memory InputState pointer, alignment, and ABI size (40 bytes).
    static_assert(sizeof(playgta6::InputState) == 40, "InputState must remain 40 bytes");
    playgta6::InputState* cpp_ptr = playgta6::boot::input_state_ptr();
    const uintptr_t c_addr = playgta6_get_input_state_ptr();
    CHECK(cpp_ptr != nullptr);
    CHECK(c_addr != 0);
    CHECK(c_addr == reinterpret_cast<uintptr_t>(cpp_ptr));
    CHECK((c_addr % 64u) == 0u);

    // Reset state cleanly before exercising GameInput.
    std::memset(cpp_ptr, 0, sizeof(playgta6::InputState));
    scarlett::set_game_input_state(nullptr);
    CHECK(scarlett::get_game_input_state() == nullptr);

    // 2. Direct attach_default_input_state() wires GameInput to the static InputState block.
    playgta6::boot::attach_default_input_state();
    CHECK(scarlett::get_game_input_state() == cpp_ptr);

    playgta6::InputState write_vals{};
    write_vals.buttons = input_btn::kGamepadA | input_btn::kRightBumper;
    write_vals.left_stick_x = 0.75f;
    write_vals.left_stick_y = -0.50f;
    write_vals.right_trigger = 0.85f;
    playgta6::os::GameInputReader::write_seqlock(*cpp_ptr, write_vals);

    Pg6IGameInput* gi = nullptr;
    CHECK(pg6_xbox_GameInputCreate(&gi) == 0);
    CHECK(gi != nullptr);
    if (gi != nullptr) {
        Pg6IGameInputReading* reading = nullptr;
        CHECK(gi->GetCurrentReading(scarlett::kGameInputKindGamepad, nullptr, &reading) == 0);
        CHECK(reading != nullptr);
        if (reading != nullptr) {
            Pg6GameInputGamepadState gp{};
            CHECK(reading->GetGamepadState(&gp));
            CHECK((gp.buttons & scarlett::gamepad_button::kA) != 0u);
            CHECK((gp.buttons & scarlett::gamepad_button::kRightShoulder) != 0u);
            CHECK(gp.left_thumbstick_x > 0.5f);
            CHECK(gp.left_thumbstick_y < -0.25f);
            CHECK(gp.right_trigger > 0.7f);
            CHECK(reading->GetSequenceNumber(scarlett::kGameInputKindGamepad) >= 2u);
            reading->Release();
        }
        // The bridge's extended bits 16..21 (stick clicks, D-pad) reach the gamepad buttons.
        write_vals.buttons = input_btn::kDPadDown | input_btn::kDPadLeft | input_btn::kRightStickPress;
        playgta6::os::GameInputReader::write_seqlock(*cpp_ptr, write_vals);
        reading = nullptr;
        CHECK(gi->GetCurrentReading(scarlett::kGameInputKindGamepad, nullptr, &reading) == 0);
        if (reading != nullptr) {
            Pg6GameInputGamepadState gp{};
            CHECK(reading->GetGamepadState(&gp));
            namespace gb = scarlett::gamepad_button;
            CHECK(gp.buttons == (gb::kDPadDown | gb::kDPadLeft | gb::kRightThumbstick));
            reading->Release();
        }
        write_vals.buttons = input_btn::kDPadUp | input_btn::kDPadRight | input_btn::kLeftStickPress;
        playgta6::os::GameInputReader::write_seqlock(*cpp_ptr, write_vals);
        reading = nullptr;
        CHECK(gi->GetCurrentReading(scarlett::kGameInputKindGamepad, nullptr, &reading) == 0);
        if (reading != nullptr) {
            Pg6GameInputGamepadState gp{};
            CHECK(reading->GetGamepadState(&gp));
            namespace gb = scarlett::gamepad_button;
            CHECK(gp.buttons == (gb::kDPadUp | gb::kDPadRight | gb::kLeftThumbstick));
            reading->Release();
        }
        gi->Release();
    }

    // 3. run_wasm_program_boot automatically attaches input_state_ptr() before invoking the guest
    //    entry point, so live/scripted browser input reaches GameInput during guest execution.
    std::memset(cpp_ptr, 0, sizeof(playgta6::InputState));
    scarlett::set_game_input_state(nullptr);

    FakeFs fs;
    setup_synthetic_program_fs(fs);
    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    bool saw_attached = false;
    bool saw_button_a = false;
    uint64_t observed_seq = 0;

    g_test_entry_hook = [&]() {
        saw_attached = (scarlett::get_game_input_state() == cpp_ptr);
        auto* exported = reinterpret_cast<playgta6::InputState*>(playgta6_get_input_state_ptr());
        playgta6::InputState press_a{};
        press_a.buttons = input_btn::kGamepadA;
        playgta6::os::GameInputReader::write_seqlock(*exported, press_a);

        Pg6IGameInput* guest_gi = nullptr;
        if (pg6_xbox_GameInputCreate(&guest_gi) == 0 && guest_gi != nullptr) {
            Pg6IGameInputReading* reading = nullptr;
            if (guest_gi->GetCurrentReading(scarlett::kGameInputKindGamepad, nullptr, &reading) == 0 &&
                reading != nullptr) {
                Pg6GameInputGamepadState gp{};
                if (reading->GetGamepadState(&gp)) {
                    saw_button_a = (gp.buttons & scarlett::gamepad_button::kA) != 0u;
                }
                observed_seq = reading->GetSequenceNumber(scarlett::kGameInputKindGamepad);
                reading->Release();
            }
            guest_gi->Release();
        }
    };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(r.exit_code == 42);
    CHECK(saw_attached);
    CHECK(saw_button_a);
    CHECK(observed_seq >= 2u);

    // Clean up global state.
    scarlett::set_game_input_state(nullptr);
    std::memset(cpp_ptr, 0, sizeof(playgta6::InputState));
}

struct SyntheticTocEntry {
    uint64_t hash;
    uint8_t stage;
    uint32_t offset;
    uint32_t length;
};

std::vector<uint8_t> make_synthetic_wgpk_toc(const std::vector<SyntheticTocEntry>& entries,
                                             uint32_t version = 1,
                                             uint32_t declared_count = UINT32_MAX) {
    const uint32_t count =
        declared_count == UINT32_MAX ? static_cast<uint32_t>(entries.size()) : declared_count;
    std::vector<uint8_t> out(
        playgta6::gpu::kShaderPackHeaderBytes + entries.size() * playgta6::gpu::kShaderPackEntryBytes,
        0);
    std::memcpy(out.data(), "WGPK", 4);
    const uint32_t flags = 0;
    std::memcpy(out.data() + 4, &version, 4);
    std::memcpy(out.data() + 8, &count, 4);
    std::memcpy(out.data() + 12, &flags, 4);
    for (size_t i = 0; i < entries.size(); ++i) {
        uint8_t* entry = out.data() + playgta6::gpu::kShaderPackHeaderBytes +
                         i * playgta6::gpu::kShaderPackEntryBytes;
        std::memcpy(entry, &entries[i].hash, 8);
        entry[8] = entries[i].stage;
        std::memcpy(entry + 12, &entries[i].offset, 4);
        std::memcpy(entry + 16, &entries[i].length, 4);
    }
    return out;
}

struct SyntheticTocEntryV2 {
    uint64_t hash;
    uint8_t stage;
    uint64_t offset;
    uint32_t length;
};

// WGPK v2 TOC: 16-byte header (version 2) + 24-byte entries {hash, stage, rsvd[3], u32 length, u64 offset}.
std::vector<uint8_t> make_synthetic_wgpk_toc_v2(const std::vector<SyntheticTocEntryV2>& entries) {
    namespace gpu = playgta6::gpu;
    std::vector<uint8_t> out(gpu::kShaderPackHeaderBytes + entries.size() * gpu::kShaderPackEntryBytesV2, 0);
    const uint32_t version = 2;
    const uint32_t count = static_cast<uint32_t>(entries.size());
    std::memcpy(out.data(), "WGPK", 4);
    std::memcpy(out.data() + 4, &version, 4);
    std::memcpy(out.data() + 8, &count, 4);
    for (size_t i = 0; i < entries.size(); ++i) {
        uint8_t* e = out.data() + gpu::kShaderPackHeaderBytes + i * gpu::kShaderPackEntryBytesV2;
        std::memcpy(e, &entries[i].hash, 8);
        e[8] = entries[i].stage;
        std::memcpy(e + 12, &entries[i].length, 4);
        std::memcpy(e + 16, &entries[i].offset, 8);
    }
    return out;
}

void test_shader_pack_index_v2_large_offsets() {
    namespace gpu = playgta6::gpu;
    constexpr uint64_t k5GiB = 5ULL << 30;
    const std::vector<uint8_t> toc = make_synthetic_wgpk_toc_v2({
        {0xA1ULL, 1, k5GiB, 4096u},
        {0xA2ULL, 2, 0x1'0000'0000ULL, 100u},   // exactly 4 GiB
        {0xA3ULL, 3, 112u, 8u},                 // first byte after the 112-byte TOC
        {0xA4ULL, 1, 0u, 0u},                   // empty entry
    });
    uint32_t count = 0, version = 0;
    std::string err;
    CHECK(gpu::parse_shader_pack_header(toc.data(), toc.size(), &count, &err, &version));
    CHECK(count == 4 && version == 2);
    CHECK(gpu::shader_pack_entry_bytes(1) == 20 && gpu::shader_pack_entry_bytes(2) == 24 &&
          gpu::shader_pack_entry_bytes(3) == 0);

    gpu::ShaderPackIndex idx;
    CHECK(gpu::parse_shader_pack_index_toc(toc.data(), toc.size(), 0, &idx, &err));
    CHECK(idx.size() == 4);
    CHECK(idx.at(0xA1ULL) == gpu::PackStage::Vertex);
    CHECK(idx.at(0xA2ULL) == gpu::PackStage::Fragment);
    CHECK(idx.at(0xA3ULL) == gpu::PackStage::Compute);

    // total_file_size bound is 64-bit: exact fit passes, one byte short fails.
    CHECK(gpu::parse_shader_pack_index_toc(toc.data(), toc.size(), k5GiB + 4096u, &idx, &err));
    CHECK(!gpu::parse_shader_pack_index_toc(toc.data(), toc.size(), k5GiB + 4095u, &idx, &err));
    CHECK(err.find("exceeds the file") != std::string::npos);

    // u64 offset + length overflow is rejected.
    const std::vector<uint8_t> ovf = make_synthetic_wgpk_toc_v2({{0x1ULL, 1, UINT64_MAX - 4, 16u}});
    CHECK(!gpu::parse_shader_pack_index_toc(ovf.data(), ovf.size(), 0, &idx, &err));
    CHECK(err.find("overflow") != std::string::npos);

    // Payload overlapping the (v2-sized) TOC: 1 entry => toc_bytes == 40.
    const std::vector<uint8_t> ovl = make_synthetic_wgpk_toc_v2({{0x1ULL, 1, 36u, 8u}});
    CHECK(!gpu::parse_shader_pack_index_toc(ovl.data(), ovl.size(), 0, &idx, &err));
    CHECK(err.find("overlaps") != std::string::npos);

    // Truncated v2 table: declares 2 entries but only 1 record present.
    std::vector<uint8_t> trunc = make_synthetic_wgpk_toc_v2({{0x1ULL, 1, 100u, 8u}});
    const uint32_t two = 2;
    std::memcpy(trunc.data() + 8, &two, 4);
    CHECK(!gpu::parse_shader_pack_index_toc(trunc.data(), trunc.size(), 0, &idx, &err));
    CHECK(err.find("entry table exceeds") != std::string::npos);
}

void test_shader_pack_index_toc_unit() {
    namespace gpu = playgta6::gpu;

    // 1. Header parser: valid (0 entries and 18,504 entries) and malformed headers.
    {
        const std::vector<uint8_t> empty_toc = make_synthetic_wgpk_toc({});
        uint32_t count = 99;
        std::string err;
        CHECK(gpu::parse_shader_pack_header(empty_toc.data(), empty_toc.size(), &count, &err));
        CHECK(count == 0);

        const std::vector<uint8_t> full_hdr = make_synthetic_wgpk_toc({}, 1, 18504u);
        CHECK(gpu::parse_shader_pack_header(full_hdr.data(), full_hdr.size(), &count, &err));
        CHECK(count == 18504u);

        CHECK(!gpu::parse_shader_pack_header(nullptr, 16, &count, &err));
        CHECK(err.find("not a WGPK") != std::string::npos);

        CHECK(!gpu::parse_shader_pack_header(empty_toc.data(), 15, &count, &err));
        CHECK(err.find("not a WGPK") != std::string::npos);

        std::vector<uint8_t> bad_magic = empty_toc;
        bad_magic[0] = 'X';
        CHECK(!gpu::parse_shader_pack_header(bad_magic.data(), bad_magic.size(), &count, &err));
        CHECK(err.find("not a WGPK") != std::string::npos);

        const std::vector<uint8_t> bad_ver = make_synthetic_wgpk_toc({}, 3, 0);
        CHECK(!gpu::parse_shader_pack_header(bad_ver.data(), bad_ver.size(), &count, &err));
        CHECK(err.find("unsupported WGPK version 3") != std::string::npos);
    }

    // 2. TOC-only parsing with payload offsets > 1.83 GiB (0x75200000 > 1,965,031,424 bytes),
    //    all 3 stages, a zero-length entry at offset 0, and duplicate-key first-wins semantics.
    {
        constexpr uint32_t kOffset183GiB = 0x75200000u;  // ~1.83 GiB
        constexpr uint32_t kOffset185GiB = 0x76800000u;  // ~1.85 GiB
        const std::vector<uint8_t> toc = make_synthetic_wgpk_toc({
            {0x1001ULL, 1, kOffset183GiB, 65536u},
            {0x2002ULL, 2, kOffset185GiB, 131072u},
            {0x3003ULL, 3, 0x77000000u, 4096u},
            {0x4004ULL, 1, 0u, 0u},            // length == 0 permitted even with offset < toc_bytes
            {0x1001ULL, 2, 0x77010000u, 128u}, // duplicate hash: keeps first (Vertex)
        });

        gpu::ShaderPackIndex idx;
        std::string err;
        CHECK(gpu::parse_shader_pack_index_toc(toc.data(), toc.size(), 0, &idx, &err));
        CHECK(idx.size() == 4);
        CHECK(idx.at(0x1001ULL) == gpu::PackStage::Vertex);
        CHECK(idx.at(0x2002ULL) == gpu::PackStage::Fragment);
        CHECK(idx.at(0x3003ULL) == gpu::PackStage::Compute);
        CHECK(idx.at(0x4004ULL) == gpu::PackStage::Vertex);

        // Explicit total_file_size >= max(offset + length) succeeds; one byte short fails.
        constexpr uint64_t kExactFileSize = 0x77010000ULL + 128ULL;
        CHECK(gpu::parse_shader_pack_index_toc(toc.data(), toc.size(), kExactFileSize, &idx, &err));
        CHECK(idx.size() == 4);
        CHECK(!gpu::parse_shader_pack_index_toc(
            toc.data(), toc.size(), kExactFileSize - 1, &idx, &err));
        CHECK(err.find("exceeds the file") != std::string::npos);
        CHECK(idx.empty());

        // Legacy parse_shader_pack_index enforces total_file_size == buffer size and rejects
        // TOC-only buffers whose payloads lie past the buffer end.
        CHECK(!gpu::parse_shader_pack_index(toc.data(), toc.size(), &idx, &err));
        CHECK(err.find("exceeds the file") != std::string::npos);
    }

    // 3. Rejection cases: truncated TOC, invalid stages, 32-bit offset+length overflow,
    //    and non-zero payload overlapping the header/TOC.
    {
        gpu::ShaderPackIndex idx;
        std::string err;

        // Truncated entry table (declares 3 entries, only 2 present).
        const std::vector<uint8_t> trunc = make_synthetic_wgpk_toc(
            {{0x1ULL, 1, 100u, 16u}, {0x2ULL, 2, 116u, 16u}}, 1, 3u);
        CHECK(!gpu::parse_shader_pack_index_toc(trunc.data(), trunc.size(), 0, &idx, &err));
        CHECK(err.find("entry table exceeds") != std::string::npos);

        // Invalid stages: 0 and 4.
        for (uint8_t bad_stage : {uint8_t{0}, uint8_t{4}, uint8_t{255}}) {
            const std::vector<uint8_t> bad = make_synthetic_wgpk_toc(
                {{0x1ULL, 1, 100u, 16u}, {0x2ULL, bad_stage, 116u, 16u}});
            CHECK(!gpu::parse_shader_pack_index_toc(bad.data(), bad.size(), 0, &idx, &err));
            CHECK(err.find("stage " + std::to_string(bad_stage)) != std::string::npos);
            CHECK(idx.empty());
        }

        // 32-bit offset + length overflow (0xFFFFFF00 + 0x200 > UINT32_MAX).
        const std::vector<uint8_t> overflow = make_synthetic_wgpk_toc(
            {{0x1ULL, 1, 0xFFFF'FF00u, 0x200u}});
        CHECK(!gpu::parse_shader_pack_index_toc(overflow.data(), overflow.size(), 0, &idx, &err));
        CHECK(err.find("overflow") != std::string::npos);
        CHECK(idx.empty());

        // Non-zero payload overlapping header/TOC (1 entry => toc_bytes == 36, offset == 35).
        const std::vector<uint8_t> overlap = make_synthetic_wgpk_toc(
            {{0x1ULL, 1, 35u, 16u}});
        CHECK(!gpu::parse_shader_pack_index_toc(overlap.data(), overlap.size(), 0, &idx, &err));
        CHECK(err.find("overlaps") != std::string::npos);
        CHECK(idx.empty());
    }
}

void test_program_boot_shader_pack_toc_only_loading() {
    ScopedEnvVar shader_pack_env("PLAYGTA6_SHADER_PACK");
    shader_pack_env.unset();
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace dx = playgta6::gpu::d3d12_xs_exports;

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto run_and_probe = [&](const WasmBootConfig& cfg,
                             uint64_t vs_id,
                             uint64_t ps_id,
                             bool& resolved_out,
                             uint64_t& vs_key_out,
                             uint64_t& ps_key_out) -> WasmBootResult {
        resolved_out = false;
        vs_key_out = 0;
        ps_key_out = 0;

        g_test_entry_hook = [&]() {
            uint64_t dev_ptr = 0;
            const int32_t hr = pg6_d3d12_d3d12_xbox_create_device(
                nullptr, nullptr, &dg::IID_ID3D12Device, &dev_ptr);
            CHECK(hr == dg::kSOk);
            auto dev = dx::current_device();
            CHECK(static_cast<bool>(dev));
            if (!dev) {
                return;
            }
            dg::GraphicsPsoSource src;
            src.desc.vs = vs_id;
            src.desc.ps = ps_id;
            resolved_out = dev->resolve_with_pack(src, &vs_key_out, &ps_key_out);
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        dx::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        dx::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    // 1. TOC-only HTTPFS load on a pack with payload offsets > 1.83 GiB and trailing payload bytes
    //    in the file: verifies ONLY the 16-byte header + entry_count*20 TOC bytes are ever read,
    //    even with tiny unaligned chunks (read_chunk_bytes = 7) and a tight max_file_bytes cap.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        std::vector<SyntheticTocEntry> entries;
        entries.push_back({0xA001ULL, 1, 0x75200000u, 32768u});  // > 1.83 GiB
        entries.push_back({0xB002ULL, 2, 0x75208000u, 65536u});  // > 1.83 GiB
        entries.push_back({0xC003ULL, 3, 0x75300000u, 16384u});  // > 1.83 GiB
        std::vector<uint8_t> toc = make_synthetic_wgpk_toc(entries);
        const size_t expected_toc_bytes = toc.size();
        // Append 128 KiB of synthetic WGSL payload bytes after the TOC; wasm_boot must NEVER read
        // a single byte past `expected_toc_bytes`.
        std::vector<uint8_t> pack_with_payload = toc;
        pack_with_payload.resize(expected_toc_bytes + 128 * 1024, 0x55);
        put_bytes(fs, "shaders/splash.wgsl.pack", std::move(pack_with_payload));

        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 7;          // exercise multi-chunk header + TOC assembly
        cfg.max_file_bytes = 64 * 1024;    // smaller than the 128 KiB file, plenty for PGIM & TOC

        uint64_t pack_max_end_offset = 0;
        uint64_t pack_total_bytes_read = 0;
        int32_t pack_handle = -1;
        bool pack_closed_before_entry = false;
        cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
            const int32_t h = fake_open(rel_path);
            if (rel_path == "shaders/splash.wgsl.pack" && h >= 0) {
                pack_handle = h;
            }
            return h;
        };
        cfg.read_fn = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            const int64_t n = fake_read(handle, offset, dst, len);
            if (handle == pack_handle && n > 0) {
                pack_total_bytes_read += static_cast<uint64_t>(n);
                const uint64_t end = offset + static_cast<uint64_t>(n);
                if (end > pack_max_end_offset) {
                    pack_max_end_offset = end;
                }
            }
            return n;
        };
        cfg.close_fn = [&](int32_t handle) {
            if (handle == pack_handle) {
                pack_closed_before_entry = true;
            }
            fake_close(handle);
        };

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        const WasmBootResult r =
            run_and_probe(cfg, 0xA001ULL, 0xB002ULL, resolved, vs_key, ps_key);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(resolved);
        CHECK(vs_key == 0xA001ULL);
        CHECK(ps_key == 0xB002ULL);
        CHECK(pack_handle >= 0);
        CHECK(pack_closed_before_entry);
        CHECK(pack_max_end_offset == expected_toc_bytes);
        CHECK(pack_total_bytes_read == expected_toc_bytes);
        CHECK(fs.handles.empty());
        CHECK(saw_log("[boot] SHADER_PACK: shaders/splash.wgsl.pack loaded (3 key(s), primary)"));
    }

    // 2. Corrupt/truncated primary packs fall back cleanly to `shaders/fallback.wgsl.pack`:
    //    (a) truncated header, (b) unsupported version, (c) truncated TOC,
    //    (d) oversized TOC entry_count guard, (e) invalid entry stage.
    struct BadPrimaryCase {
        const char* name;
        std::vector<uint8_t> bytes;
        const char* expected_log_substr;
    };
    const std::vector<BadPrimaryCase> bad_cases = {
        {"truncated_header", {'W', 'G', 'P', 'K', 1, 0, 0, 0}, "not a WGPK shader pack"},
        {"bad_version", make_synthetic_wgpk_toc({}, 9, 0), "unsupported WGPK version 9"},
        {"truncated_toc",
         make_synthetic_wgpk_toc({{0x11ULL, 1, 100u, 16u}}, 1, 4u),
         "WGPK entry table exceeds the file"},
        {"oversized_toc",
         make_synthetic_wgpk_toc({}, 1, 0x10000000u),
         "exceeds"},
        {"invalid_stage",
         make_synthetic_wgpk_toc({{0x11ULL, 9, 100u, 16u}}),
         "has stage 9"},
    };

    for (const BadPrimaryCase& tc : bad_cases) {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack", tc.bytes);
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk_toc({{0x5555ULL, 1, 0x75200000u, 4096u},
                                           {0x6666ULL, 2, 0x75201000u, 4096u}}));
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        const WasmBootResult r =
            run_and_probe(cfg, 0x5555ULL, 0x6666ULL, resolved, vs_key, ps_key);
        CHECK(r.ok);
        CHECK(r.exit_code == 42);
        CHECK(resolved);
        CHECK(vs_key == 0x5555ULL);
        CHECK(ps_key == 0x6666ULL);
        CHECK(fs.handles.empty());

        bool saw_invalid = false;
        for (const std::string& line : g_logs) {
            if (line.find("[boot] SHADER_PACK: shaders/splash.wgsl.pack invalid: ") == 0 &&
                line.find(tc.expected_log_substr) != std::string::npos) {
                saw_invalid = true;
            }
        }
        CHECK(saw_invalid);
        CHECK(saw_log("[boot] SHADER_PACK: shaders/fallback.wgsl.pack loaded (2 key(s), fallback)"));
    }

    // 3. HTTPFS read error on primary shader pack closes its handle and falls back cleanly.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "shaders/splash.wgsl.pack",
                  make_synthetic_wgpk_toc({{0x1111ULL, 1, 100u, 16u}}));
        put_bytes(fs, "shaders/fallback.wgsl.pack",
                  make_synthetic_wgpk_toc({{0x7777ULL, 1, 0x75200000u, 2048u},
                                           {0x8888ULL, 2, 0x75200800u, 2048u}}));
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        int32_t primary_handle = -1;
        cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
            const int32_t h = fake_open(rel_path);
            if (rel_path == "shaders/splash.wgsl.pack") {
                primary_handle = h;
            }
            return h;
        };
        cfg.read_fn = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            if (handle == primary_handle && offset > 0) {
                return -5;  // simulate I/O error while reading TOC body
            }
            return fake_read(handle, offset, dst, len);
        };

        bool resolved = false;
        uint64_t vs_key = 0;
        uint64_t ps_key = 0;
        const WasmBootResult r =
            run_and_probe(cfg, 0x7777ULL, 0x8888ULL, resolved, vs_key, ps_key);
        CHECK(r.ok);
        CHECK(resolved);
        CHECK(vs_key == 0x7777ULL);
        CHECK(ps_key == 0x8888ULL);
        CHECK(fs.handles.empty());
        CHECK(saw_log("[boot] SHADER_PACK: shaders/fallback.wgsl.pack loaded (2 key(s), fallback)"));
    }
}

void test_program_boot_scoped_httpfs_bridge_concurrent_and_4m_chunks() {
    FakeFs fs;
    setup_synthetic_program_fs(fs);

    // 4 MiB exact read -> 1 direct round-trip; 5 MiB read -> 2 direct round-trips (4 MiB + 1 MiB).
    constexpr size_t kFourMiB = 4u * 1024u * 1024u;
    constexpr size_t kFiveMiB = 5u * 1024u * 1024u;
    std::vector<uint8_t> payload_a(kFourMiB);
    std::vector<uint8_t> payload_b(kFiveMiB);
    for (size_t i = 0; i < payload_a.size(); ++i) {
        payload_a[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }
    for (size_t i = 0; i < payload_b.size(); ++i) {
        payload_b[i] = static_cast<uint8_t>((i * 53u + 29u) & 0xFFu);
    }
    put_bytes(fs, "game/stream_a.rpf", payload_a);
    put_bytes(fs, "game/stream_b.rpf", payload_b);

    std::mutex fs_mu;
    std::atomic<int> in_flight_reads{0};
    std::atomic<int> peak_in_flight_reads{0};
    std::atomic<int> bridge_read_calls{0};
    std::atomic<size_t> max_chunk_seen{0};
    std::atomic<bool> hold_for_overlap{false};

    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;
    cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
        std::lock_guard<std::mutex> lock(fs_mu);
        return fake_open(rel_path);
    };
    cfg.read_fn = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (hold_for_overlap.load(std::memory_order_acquire)) {
            bridge_read_calls.fetch_add(1, std::memory_order_relaxed);
            const int active = in_flight_reads.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev_peak = peak_in_flight_reads.load(std::memory_order_relaxed);
            while (active > prev_peak &&
                   !peak_in_flight_reads.compare_exchange_weak(
                       prev_peak, active, std::memory_order_relaxed)) {
            }
            size_t prev_max = max_chunk_seen.load(std::memory_order_relaxed);
            while (len > prev_max &&
                   !max_chunk_seen.compare_exchange_weak(
                       prev_max, len, std::memory_order_relaxed)) {
            }
            // Rendezvous briefly (bounded) so concurrent readers deterministically overlap.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (peak_in_flight_reads.load(std::memory_order_acquire) < 2 &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
        }
        int64_t rc = -9;
        {
            std::lock_guard<std::mutex> lock(fs_mu);
            rc = fake_read(handle, offset, dst, len);
        }
        if (hold_for_overlap.load(std::memory_order_acquire)) {
            in_flight_reads.fetch_sub(1, std::memory_order_acq_rel);
        }
        return rc;
    };
    cfg.close_fn = [&](int32_t handle) {
        std::lock_guard<std::mutex> lock(fs_mu);
        fake_close(handle);
    };

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    size_t reported_cap = 0;
    std::vector<uint8_t> out_a(payload_a.size(), 0);
    std::vector<uint8_t> out_b(payload_b.size(), 0);
    int64_t got_a = -1;
    int64_t got_b = -1;
    bool closed_a = false;
    bool closed_b = false;

    g_test_entry_hook = [&]() {
        playgta6::os::HttpfsMailboxClient* client = playgta6::os::win32::get_httpfs_client();
        if (client == nullptr) {
            return;
        }
        reported_cap = client->payload_capacity();
        hold_for_overlap.store(true, std::memory_order_release);

        auto worker = [&](const char* rel, std::vector<uint8_t>& out, int64_t& got, bool& closed) {
            const int32_t h = client->open(rel);
            if (h < 0) {
                return;
            }
            got = client->read(h, 0, out.data(), out.size());
            closed = client->close(h);
        };

        std::thread t1(worker, "stream_a.rpf", std::ref(out_a), std::ref(got_a), std::ref(closed_a));
        std::thread t2(worker, "stream_b.rpf", std::ref(out_b), std::ref(got_b), std::ref(closed_b));
        t1.join();
        t2.join();
        hold_for_overlap.store(false, std::memory_order_release);
    };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(reported_cap == playgta6::boot::kDefaultWin32HttpfsBridgeChunkBytes);
    CHECK(max_chunk_seen.load() == playgta6::boot::kDefaultWin32HttpfsBridgeChunkBytes);
    // 4 MiB (1 call) + 5 MiB (2 calls: 4 MiB + 1 MiB) = 3 total direct calls (was 36 at 256 KiB).
    CHECK(bridge_read_calls.load() == 3);
    CHECK(peak_in_flight_reads.load() >= 2);
    CHECK(got_a == static_cast<int64_t>(payload_a.size()));
    CHECK(got_b == static_cast<int64_t>(payload_b.size()));
    CHECK(out_a == payload_a);
    CHECK(out_b == payload_b);
    CHECK(closed_a);
    CHECK(closed_b);
    CHECK(fs.handles.empty());
}

void test_scoped_httpfs_bridge_small_mailbox_cap_and_fast_boot_reads() {
    // 1. Multi-chunk read through ScopedWin32HttpfsBridge into a smaller custom C++ HttpfsMailbox
    //    (4 KiB payload_capacity) must never overflow the mailbox lane payload and must issue
    //    the minimal exact number of mailbox round-trips.
    {
        constexpr uint32_t kSmallLaneCap = 4096u;
        constexpr size_t kReadBytes = 128u * 1024u;
        constexpr uint8_t kCanary = 0xA5u;

        FakeFs fs;
        setup_synthetic_program_fs(fs);
        std::vector<uint8_t> large_asset(kReadBytes);
        for (size_t i = 0; i < large_asset.size(); ++i) {
            large_asset[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        }
        put_bytes(fs, "game/large_asset.rpf", large_asset);

        auto mb = std::make_unique<playgta6::os::HttpfsMailbox>();
        playgta6::os::HttpfsMailboxClient::init_mailbox(*mb, kSmallLaneCap);
        std::memset(mb->payload + kSmallLaneCap, kCanary, playgta6::os::kHttpfsPayloadBytes - kSmallLaneCap);

        int mailbox_reads = 0;
        size_t max_mailbox_req = 0;
        bool overflowed_lane = false;

        g_fs = &fs;
        playgta6::os::HttpfsMailboxClient custom_client(mb.get(), [&](playgta6::os::HttpfsMailbox& box) {
            const auto op = static_cast<playgta6::os::HttpfsOp>(box.op);
            if (op == playgta6::os::HttpfsOp::Open) {
                const std::string_view rel(reinterpret_cast<const char*>(box.payload),
                                           static_cast<size_t>(box.length));
                const int32_t h = fake_open(rel);
                playgta6::os::HttpfsMailboxClient::complete_response(
                    box, h, h >= 0 ? playgta6::os::HttpfsStatus::ResponseReady : playgta6::os::HttpfsStatus::Error);
            } else if (op == playgta6::os::HttpfsOp::Read) {
                ++mailbox_reads;
                const size_t req = static_cast<size_t>(box.length);
                if (req > max_mailbox_req) {
                    max_mailbox_req = req;
                }
                if (req > kSmallLaneCap) {
                    overflowed_lane = true;
                    playgta6::os::HttpfsMailboxClient::complete_response(
                        box, -22, playgta6::os::HttpfsStatus::Error);
                    return;
                }
                const int64_t n = fake_read(box.handle, box.offset, box.payload, req);
                playgta6::os::HttpfsMailboxClient::complete_response(
                    box, n, n >= 0 ? playgta6::os::HttpfsStatus::ResponseReady : playgta6::os::HttpfsStatus::Error);
            } else if (op == playgta6::os::HttpfsOp::Close) {
                fake_close(box.handle);
                playgta6::os::HttpfsMailboxClient::complete_response(box, 0);
            } else if (op == playgta6::os::HttpfsOp::Stat) {
                playgta6::os::HttpfsMailboxClient::complete_response(
                    box, -38, playgta6::os::HttpfsStatus::Error);
            }
        });

        struct ScopedAttachedClient {
            explicit ScopedAttachedClient(playgta6::os::HttpfsMailboxClient* c) {
                playgta6::os::httpfs_attach_client(c);
            }
            ~ScopedAttachedClient() { playgta6::os::httpfs_attach_client(nullptr); }
        } attach_guard(&custom_client);

        // Leave open_fn/read_fn/close_fn empty so ScopedWin32HttpfsBridge routes through os::httpfs_*.
        WasmBootConfig cfg;
        cfg.log_fn = fake_log;
        cfg.shader_pack_path.clear();
        cfg.fallback_shader_pack_path.clear();
        cfg.bcpack_tables_path.clear();

        const Pg6ProgramModule mods[] = {
            {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
             kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
             nullptr, nullptr},
        };
        const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

        std::vector<uint8_t> out(kReadBytes, 0);
        int64_t got = -1;
        bool closed = false;
        int reads_before_asset = 0;

        g_test_entry_hook = [&]() {
            playgta6::os::HttpfsMailboxClient* bridge = playgta6::os::win32::get_httpfs_client();
            if (bridge == nullptr) {
                return;
            }
            const int32_t h = bridge->open("large_asset.rpf");
            if (h < 0) {
                return;
            }
            reads_before_asset = mailbox_reads;
            got = bridge->read(h, 0, out.data(), out.size());
            closed = bridge->close(h);
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);

        CHECK(r.ok);
        CHECK(!overflowed_lane);
        CHECK(max_mailbox_req == kSmallLaneCap);
        CHECK((mailbox_reads - reads_before_asset) == static_cast<int>(kReadBytes / kSmallLaneCap));
        CHECK(got == static_cast<int64_t>(kReadBytes));
        CHECK(out == large_asset);
        CHECK(closed);
        CHECK(fs.handles.empty());
        bool canary_intact = true;
        for (size_t i = kSmallLaneCap; i < playgta6::os::kHttpfsPayloadBytes; ++i) {
            if (mb->payload[i] != kCanary) {
                canary_intact = false;
                break;
            }
        }
        CHECK(canary_intact);
    }

    // 2. Default WasmBootConfig (1 MiB read_chunk_bytes) streams a >2 MiB stage-reflection
    //    sidecar in 3 read calls (+ optional 1-byte tail probe) instead of 35+ at 64 KiB.
    {
        FakeFs fs;
        // Build a synthetic ~2.2 MiB valid stage reflection JSON sidecar matching schema v1.
        std::string big_reflect =
            R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {)";
        constexpr int kStages = 18000;
        big_reflect.reserve(2500000);
        for (int i = 0; i < kStages; ++i) {
            if (i > 0) {
                big_reflect += ',';
            }
            char entry[192];
            std::snprintf(
                entry,
                sizeof(entry),
                "\"0x%016llx\":{\"stage\":\"fragment\",\"bindings\":[{\"group\":0,\"binding\":1,"
                "\"kind\":\"sampler\",\"source\":{\"static_sampler\":0}}]}",
                static_cast<unsigned long long>(0x100000ULL + static_cast<uint64_t>(i)));
            big_reflect += entry;
        }
        big_reflect += "}}";
        CHECK(big_reflect.size() > 2u * 1024u * 1024u);
        CHECK(big_reflect.size() < 3u * 1024u * 1024u);
        put_file(fs, "shaders/big.wgsl.pack.reflect.json", big_reflect);

        // Use default read_chunk_bytes (1 MiB) from default-constructed WasmBootConfig.
        WasmBootConfig cfg;
        g_fs = &fs;
        g_logs.clear();
        cfg.open_fn = fake_open;
        cfg.read_fn = fake_read;
        cfg.close_fn = fake_close;
        cfg.log_fn = fake_log;
        cfg.stat_fn = [&fs](std::string_view rel_path) -> int64_t {
            auto it = fs.files.find(std::string(rel_path));
            return it == fs.files.end() ? -2 : static_cast<int64_t>(it->second.bytes.size());
        };

        std::shared_ptr<playgta6::gpu::StageReflectionIndex> reflection;
        CHECK(playgta6::boot::try_load_stage_reflection(cfg, "shaders/big.wgsl.pack", reflection));
        CHECK(reflection != nullptr);
        if (reflection) {
            CHECK(reflection->size() == static_cast<size_t>(kStages));
        }
        // 2.x MiB with 1 MiB default chunks => 3 reads (+ optional 1-byte tail probe if > threshold).
        CHECK(fs.reads <= 4);
        CHECK(fs.handles.empty());
    }

    // 3. Default WasmBootConfig (1 MiB read_chunk_bytes) reads a ~750 KiB WGPK shader-pack TOC
    //    in 2 read calls total (16-byte header + single TOC read, vs 13 calls at 64 KiB).
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        // 38,400 v1 TOC entries * 20 bytes = 768,000 bytes (750 KiB), plus 16-byte WGPK header.
        constexpr uint32_t kTocEntries = 38400u;
        constexpr uint32_t kTocBytes = 16u + kTocEntries * 20u;
        std::vector<uint8_t> wgpk(kTocBytes + 16u, 0);
        std::memcpy(wgpk.data(), "WGPK", 4);
        const uint32_t ver = 1u;
        const uint32_t flags = 0u;
        std::memcpy(wgpk.data() + 4, &ver, 4);
        std::memcpy(wgpk.data() + 8, &kTocEntries, 4);
        std::memcpy(wgpk.data() + 12, &flags, 4);
        for (uint32_t i = 0; i < kTocEntries; ++i) {
            uint8_t* entry = wgpk.data() + 16u + static_cast<size_t>(i) * 20u;
            const uint64_t hash = 0x500000ULL + i;
            const uint8_t stage = static_cast<uint8_t>(i & 1u);
            const uint32_t off = kTocBytes;
            const uint32_t len = 16u;
            std::memcpy(entry, &hash, 8);
            entry[8] = stage;
            std::memcpy(entry + 12, &off, 4);
            std::memcpy(entry + 16, &len, 4);
        }
        put_bytes(fs, "shaders/splash.wgsl.pack", std::move(wgpk));

        int pack_reads = 0;
        int32_t pack_handle = -1;
        WasmBootConfig cfg;
        g_fs = &fs;
        g_logs.clear();
        cfg.open_fn = [&](std::string_view rel_path) -> int32_t {
            const int32_t h = fake_open(rel_path);
            if (rel_path == "shaders/splash.wgsl.pack") {
                pack_handle = h;
            }
            return h;
        };
        cfg.read_fn = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            if (handle == pack_handle && pack_handle >= 0) {
                ++pack_reads;
            }
            return fake_read(handle, offset, dst, len);
        };
        cfg.close_fn = fake_close;
        cfg.log_fn = fake_log;
        cfg.fallback_shader_pack_path.clear();
        cfg.bcpack_tables_path.clear();

        const Pg6ProgramModule mods[] = {
            {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
             kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
             nullptr, nullptr},
        };
        const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        playgta6::gpu::d3d12_xs_exports::reset_for_tests();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        playgta6::gpu::d3d12_xs_exports::reset_for_tests();
        playgta6::guest::com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);

        CHECK(r.ok);
        CHECK(pack_reads == 2);  // 16-byte header + single 750 KiB TOC read
        CHECK(fs.handles.empty());
    }
}

// Minimal strict JSON syntax validator (no third-party JSON parser dependency).
struct JsonValidator {
    std::string_view s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() &&
               (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
    }

    bool parse_string() {
        if (pos >= s.size() || s[pos] != '"') {
            return false;
        }
        ++pos;
        while (pos < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[pos++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return false;
            }
            if (c == '\\') {
                if (pos >= s.size()) {
                    return false;
                }
                const char esc = s[pos++];
                if (esc == 'u') {
                    if (pos + 4 > s.size()) {
                        return false;
                    }
                    for (int i = 0; i < 4; ++i) {
                        const char h = s[pos++];
                        const bool is_hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                                            (h >= 'A' && h <= 'F');
                        if (!is_hex) {
                            return false;
                        }
                    }
                } else if (esc != '"' && esc != '\\' && esc != '/' && esc != 'b' &&
                           esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
                    return false;
                }
            }
        }
        return false;
    }

    bool parse_number() {
        if (pos < s.size() && s[pos] == '-') {
            ++pos;
        }
        if (pos >= s.size()) {
            return false;
        }
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
                return false;
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
                ++pos;
            }
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
                return false;
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
        }
        return true;
    }

    bool parse_value() {
        skip_ws();
        if (pos >= s.size()) {
            return false;
        }
        const char c = s[pos];
        if (c == '"') {
            return parse_string();
        }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                return true;
            }
            for (;;) {
                skip_ws();
                if (!parse_string()) {
                    return false;
                }
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') {
                    return false;
                }
                ++pos;
                if (!parse_value()) {
                    return false;
                }
                skip_ws();
                if (pos >= s.size()) {
                    return false;
                }
                if (s[pos] == '}') {
                    ++pos;
                    return true;
                }
                if (s[pos] != ',') {
                    return false;
                }
                ++pos;
            }
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                return true;
            }
            for (;;) {
                if (!parse_value()) {
                    return false;
                }
                skip_ws();
                if (pos >= s.size()) {
                    return false;
                }
                if (s[pos] == ']') {
                    ++pos;
                    return true;
                }
                if (s[pos] != ',') {
                    return false;
                }
                ++pos;
            }
        }
        if (s.compare(pos, 4, "true") == 0) {
            pos += 4;
            return true;
        }
        if (s.compare(pos, 5, "false") == 0) {
            pos += 5;
            return true;
        }
        if (s.compare(pos, 4, "null") == 0) {
            pos += 4;
            return true;
        }
        return parse_number();
    }

    static bool is_valid(std::string_view json) {
        JsonValidator v{json, 0};
        if (!v.parse_value()) {
            return false;
        }
        v.skip_ws();
        return v.pos == v.s.size();
    }
};

std::string format_hex_u64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    return buf;
}

bool wait_for_diag_substring(const std::string& needle,
                             std::string& matched_json,
                             int timeout_ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const char* raw = playgta6_runtime_diagnostics_json();
        if (raw != nullptr) {
            std::string snap(raw);
            if (snap.find(needle) != std::string::npos) {
                matched_json = std::move(snap);
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

void test_runtime_diagnostics_live_threads_and_blocked_sync() {
    namespace win32 = playgta6::os::win32;

    // 1. Idle snapshot (no active boot, no contended sync): valid JSON with empty arrays.
    {
        playgta6::guest::reset_boot();
        const char* raw = playgta6_runtime_diagnostics_json();
        CHECK(raw != nullptr);
        const std::string idle(raw != nullptr ? raw : "");
        CHECK(JsonValidator::is_valid(idle));
        CHECK(idle.find("\"live_threads\":[]") != std::string::npos);
        CHECK(idle.find("\"blocked_sync\":[]") != std::string::npos);
        CHECK(idle.find("\"blocked_waits\":") != std::string::npos);
        CHECK(idle.find("\"streaming_drain\":") != std::string::npos);
    }

    // 2. Multi-threaded contended EnterCriticalSection appears in blocked_sync and clears on leave.
    {
        win32::CriticalSection cs{};
        win32::InitializeCriticalSection(&cs);
        win32::EnterCriticalSection(&cs);

        std::atomic<uint32_t> worker_tid{0};
        std::atomic<bool> worker_entered{false};
        std::thread worker([&]() {
            worker_tid.store(win32::GetCurrentThreadId(), std::memory_order_release);
            win32::EnterCriticalSection(&cs);
            worker_entered.store(true, std::memory_order_release);
            win32::LeaveCriticalSection(&cs);
        });

        const std::string key_hex =
            format_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cs)));
        std::string snap;
        const bool saw_cs = wait_for_diag_substring("\"kind\":\"cs\",\"key\":\"" + key_hex + "\"", snap);
        CHECK(saw_cs);
        CHECK(JsonValidator::is_valid(snap));
        const uint32_t tid = worker_tid.load(std::memory_order_acquire);
        CHECK(tid != 0);
        CHECK(snap.find("\"tid\":" + std::to_string(tid) + ",\"kind\":\"cs\",\"key\":\"" +
                        key_hex + "\",\"blocked_ms\":") != std::string::npos);

        win32::LeaveCriticalSection(&cs);
        worker.join();
        CHECK(worker_entered.load(std::memory_order_acquire));

        const std::string after(playgta6_runtime_diagnostics_json());
        CHECK(JsonValidator::is_valid(after));
        CHECK(after.find("\"blocked_sync\":[]") != std::string::npos);
        win32::DeleteCriticalSection(&cs);
    }

    // 3. Contended SRWLock (shared & exclusive), ConditionVariable (cv_cs & cv_srw), and InitOnce.
    {
        // 3a. SRW shared blocked by exclusive holder.
        win32::SrwLock srw{};
        win32::InitializeSRWLock(&srw);
        win32::AcquireSRWLockExclusive(&srw);
        std::thread srw_reader([&]() {
            win32::AcquireSRWLockShared(&srw);
            win32::ReleaseSRWLockShared(&srw);
        });
        const std::string srw_key =
            format_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&srw)));
        std::string snap;
        CHECK(wait_for_diag_substring("\"kind\":\"srw_shared\",\"key\":\"" + srw_key + "\"", snap));
        CHECK(JsonValidator::is_valid(snap));
        win32::ReleaseSRWLockExclusive(&srw);
        srw_reader.join();

        // 3b. SRW exclusive blocked by shared holder.
        win32::AcquireSRWLockShared(&srw);
        std::thread srw_writer([&]() {
            win32::AcquireSRWLockExclusive(&srw);
            win32::ReleaseSRWLockExclusive(&srw);
        });
        CHECK(wait_for_diag_substring("\"kind\":\"srw_excl\",\"key\":\"" + srw_key + "\"", snap));
        CHECK(JsonValidator::is_valid(snap));
        win32::ReleaseSRWLockShared(&srw);
        srw_writer.join();

        // 3c. SleepConditionVariableCS.
        win32::CriticalSection cv_cs{};
        win32::InitializeCriticalSection(&cv_cs);
        win32::ConditionVariable cv{};
        win32::InitializeConditionVariable(&cv);
        std::atomic<bool> cv_ready{false};
        std::thread cv_waiter([&]() {
            win32::EnterCriticalSection(&cv_cs);
            while (!cv_ready.load(std::memory_order_acquire)) {
                win32::SleepConditionVariableCS(&cv, &cv_cs, win32::INFINITE_TIMEOUT);
            }
            win32::LeaveCriticalSection(&cv_cs);
        });
        const std::string cv_key =
            format_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cv)));
        CHECK(wait_for_diag_substring("\"kind\":\"cv_cs\",\"key\":\"" + cv_key + "\"", snap));
        CHECK(JsonValidator::is_valid(snap));
        win32::EnterCriticalSection(&cv_cs);
        cv_ready.store(true, std::memory_order_release);
        win32::WakeAllConditionVariable(&cv);
        win32::LeaveCriticalSection(&cv_cs);
        cv_waiter.join();
        win32::DeleteCriticalSection(&cv_cs);

        // 3d. SleepConditionVariableSRW.
        win32::ConditionVariable cv2{};
        win32::InitializeConditionVariable(&cv2);
        std::atomic<bool> cv2_ready{false};
        std::thread cv2_waiter([&]() {
            win32::AcquireSRWLockExclusive(&srw);
            while (!cv2_ready.load(std::memory_order_acquire)) {
                win32::SleepConditionVariableSRW(&cv2, &srw, win32::INFINITE_TIMEOUT, 0);
            }
            win32::ReleaseSRWLockExclusive(&srw);
        });
        const std::string cv2_key =
            format_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cv2)));
        CHECK(wait_for_diag_substring("\"kind\":\"cv_srw\",\"key\":\"" + cv2_key + "\"", snap));
        CHECK(JsonValidator::is_valid(snap));
        win32::AcquireSRWLockExclusive(&srw);
        cv2_ready.store(true, std::memory_order_release);
        win32::WakeAllConditionVariable(&cv2);
        win32::ReleaseSRWLockExclusive(&srw);
        cv2_waiter.join();

        // 3e. Contended InitOnceExecuteOnce.
        struct InitOnceTestCtx {
            std::atomic<bool> in_callback{false};
            std::atomic<bool> release{false};
        } init_ctx;
        win32::InitOnce once{};
        auto init_fn = [](Pg6InitOnce*, void* param, void**) -> int32_t {
            auto* c = static_cast<InitOnceTestCtx*>(param);
            c->in_callback.store(true, std::memory_order_release);
            while (!c->release.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return 1;
        };
        std::thread init_first([&]() { win32::InitOnceExecuteOnce(&once, init_fn, &init_ctx, nullptr); });
        while (!init_ctx.in_callback.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::thread init_second([&]() { win32::InitOnceExecuteOnce(&once, init_fn, &init_ctx, nullptr); });
        const std::string once_key =
            format_hex_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&once)));
        CHECK(wait_for_diag_substring("\"kind\":\"init_once\",\"key\":\"" + once_key + "\"", snap));
        CHECK(JsonValidator::is_valid(snap));
        init_ctx.release.store(true, std::memory_order_release);
        init_first.join();
        init_second.join();

        const std::string cleared(playgta6_runtime_diagnostics_json());
        CHECK(JsonValidator::is_valid(cleared));
        CHECK(cleared.find("\"blocked_sync\":[]") != std::string::npos);
    }

    // 4. Live guest boot: live_threads populated with rip/rsp/last_import/stack_scan,
    //    threads_in_drain populated when rip is inside the drain function, and unmapped
    //    windowed [16 GiB, 40 GiB) rsp never faults.
    {
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        const Pg6ProgramModule mods[] = {
            {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
             kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable,
             &kTestExeTableCount, nullptr, nullptr},
        };
        const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

        std::string snap_normal;
        std::string snap_drain;
        std::string snap_windowed_rsp;
        uint32_t main_tid = 0;

        g_test_entry_hook = [&]() {
            main_tid = win32::GetCurrentThreadId();
            snap_normal = playgta6_runtime_diagnostics_json();

            if (g_test_entry_state != nullptr) {
                const uint64_t saved_rip = g_test_entry_state->rip;
                const uint64_t saved_rsp = g_test_entry_state->gpr[playgta6::GuestReg::Rsp];

                // Simulate RIP inside the streaming-drain loop (rebased to kTestExeBase).
                g_test_entry_state->rip =
                    kTestExeBase +
                    (playgta6::guest::kDrainFunctionVa - playgta6::guest::kDrainLinkBase) + 0x10;
                snap_drain = playgta6_runtime_diagnostics_json();

                // Simulate RSP pointing at an unmapped slot in the [16 GiB, 40 GiB) window.
                const bool prev_win = playgta6::os::guest_window::enabled();
                playgta6::os::guest_window::set_enabled(true);
                g_test_entry_state->gpr[playgta6::GuestReg::Rsp] =
                    playgta6::os::guest_window::kWindowBase + 0x2000;
                snap_windowed_rsp = playgta6_runtime_diagnostics_json();
                playgta6::os::guest_window::set_enabled(prev_win);

                g_test_entry_state->rip = saved_rip;
                g_test_entry_state->gpr[playgta6::GuestReg::Rsp] = saved_rsp;
            }
        };

        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);

        CHECK(r.ok);
        CHECK(main_tid != 0);
        CHECK(JsonValidator::is_valid(snap_normal));
        CHECK(snap_normal.find("\"live_threads\":[{\"thread_id\":" + std::to_string(main_tid)) !=
              std::string::npos);
        CHECK(snap_normal.find("\"rip\":\"0x") != std::string::npos);
        CHECK(snap_normal.find("\"rsp\":\"0x") != std::string::npos);
        CHECK(snap_normal.find("\"last_import\":") != std::string::npos);
        CHECK(snap_normal.find("\"stack_scan\":[") != std::string::npos);

        CHECK(JsonValidator::is_valid(snap_drain));
        CHECK(snap_drain.find("\"threads_in_drain\": [" + std::to_string(main_tid) + "]") !=
              std::string::npos);

        CHECK(JsonValidator::is_valid(snap_windowed_rsp));
        CHECK(snap_windowed_rsp.find("\"rsp\":\"0x400002000\"") != std::string::npos);
    }
}

extern "C" const char* playgta6_runtime_diagnostics_json(void);

void test_runtime_diagnostics_json_windowed_streaming_drain_and_pins() {
    namespace gw = playgta6::os::guest_window;
    namespace guest = playgta6::guest;

    gw::reset_for_testing();
    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);

    // Commit the singleton address in flat arena memory and point it at a guest_window VA (matching
    // live Browser Wasm64 where the streaming owner lives in [16 GiB, 40 GiB)).
    const uint64_t singleton_page = guest::kDrainSingletonVa & ~uint64_t{0xFFFF};
    CHECK(arena.reserve(singleton_page, 0x10000, playgta6::os::PageProtect::ReadWrite) != 0);
    CHECK(arena.commit(singleton_page, 0x10000, playgta6::os::PageProtect::ReadWrite));

    const uint64_t owner_va = 0x8'016c'0b00ull;
    CHECK(gw::in_window(owner_va));
    CHECK(arena.write(guest::kDrainSingletonVa, &owner_va, sizeof(owner_va)));

    // Before mapping the window slots, streaming_drain should fail gracefully with owner reported.
    gw::set_enabled(true);
    {
        const std::string unmapped_json = playgta6_runtime_diagnostics_json();
        CHECK(unmapped_json.find("\"streaming_drain\":{\"available\": false, \"owner\": \"0x8016c0b00\"") !=
              std::string::npos);
        CHECK(unmapped_json.find("\"guest_window\":{\"enabled\":true,\"active_write_pins\":0,"
                                 "\"suspended_write_pins\":0,\"pin_waiters\":0,\"pin_wait_count\":0") !=
              std::string::npos);
    }

    // Map 2 backing 64 KiB pages into guest_window covering [owner_va + 0x13a80, +0x2c48).
    const uint64_t block_va = owner_va + guest::kDrainBlockOffset;
    const uint64_t first_slot_va = block_va & ~(gw::kSlotBytes - 1);
    const uint64_t last_slot_va = (block_va + guest::kDrainBlockBytes - 1) & ~(gw::kSlotBytes - 1);
    const size_t num_slots = static_cast<size_t>((last_slot_va - first_slot_va) / gw::kSlotBytes + 1);
    CHECK(num_slots >= 1 && num_slots <= 2);

    std::vector<uint8_t> backing(num_slots * gw::kSlotBytes + gw::kSlotBytes, 0);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
    uint8_t* aligned = reinterpret_cast<uint8_t*>((raw + gw::kSlotBytes - 1) & ~(gw::kSlotBytes - 1));
    for (size_t i = 0; i < num_slots; ++i) {
        CHECK(gw::map_slot(first_slot_va + i * gw::kSlotBytes, aligned + i * gw::kSlotBytes));
    }

    auto write_le64 = [](uint64_t va, uint64_t value) {
        CHECK(gw::copy_to_guest(va, &value, sizeof(value)));
    };
    // Category 4: counters = [2, 0, 1, 0, 0]; all = [2, 0, 1, 0, 0] -> all_sum = 3.
    const uint64_t cat4_base = block_va + guest::kDrainEntriesOffset + 4 * guest::kDrainEntryStride;
    write_le64(cat4_base + 0 * guest::kDrainCounterStride, 2);
    write_le64(cat4_base + 2 * guest::kDrainCounterStride, 1);
    write_le64(block_va + guest::kDrainAllOffset + 0 * guest::kDrainCounterStride, 2);
    write_le64(block_va + guest::kDrainAllOffset + 2 * guest::kDrainCounterStride, 1);

    // Exercise active write pin, suspended write pin, and live pin waiter diagnostics.
    {
        gw::WritePin pin(first_slot_va, gw::kSlotBytes);
        const std::string active_json = playgta6_runtime_diagnostics_json();
        CHECK(active_json.find("\"streaming_drain\":{\"available\": true, \"owner\": \"0x8016c0b00\", "
                               "\"all_sum\": 3, \"all\": [2, 0, 1, 0, 0], \"pending_categories\": "
                               "[{\"index\": 4, \"counters\": [2, 0, 1, 0, 0]}]") != std::string::npos);
        CHECK(active_json.find("\"guest_window\":{\"enabled\":true,\"active_write_pins\":1,"
                               "\"suspended_write_pins\":0,\"pin_waiters\":0") != std::string::npos);

        // Start a background thread waiting on this pin to verify live pin_waiters + pin_wait_count.
        std::atomic<bool> waiter_started{false};
        std::thread waiter([&] {
            waiter_started.store(true, std::memory_order_release);
            gw::wait_other_thread_write_pins(first_slot_va, first_slot_va + gw::kSlotBytes - 1);
        });
        while (!waiter_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool saw_waiter = false;
        while (std::chrono::steady_clock::now() < deadline) {
            const std::string waiting_json = playgta6_runtime_diagnostics_json();
            if (waiting_json.find("\"pin_waiters\":1,\"pin_wait_count\":1") != std::string::npos) {
                saw_waiter = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(saw_waiter);

        // Suspending the pin wakes the waiter immediately and moves the pin into suspended_write_pins.
        {
            const gw::ScopedSuspendWritePins suspend;
            waiter.join();
            const gw::PinDiagnostics sdiag = gw::pin_diagnostics();
            CHECK(sdiag.suspended_pin_count == 1);
            CHECK(sdiag.suspended_pins[0].tid == playgta6::os::win32::GetCurrentThreadId());
            CHECK(sdiag.suspended_pins[0].first_va == first_slot_va);
            CHECK(sdiag.suspended_pins[0].last_va == first_slot_va + gw::kSlotBytes - 1);
            const std::string suspended_json = playgta6_runtime_diagnostics_json();
            CHECK(suspended_json.find("\"active_write_pins\":0,\"suspended_write_pins\":1,"
                                      "\"pin_waiters\":0,\"pin_wait_count\":1") != std::string::npos);
            char expected_suspended[128];
            std::snprintf(expected_suspended,
                          sizeof(expected_suspended),
                          "\"suspended_pins\":[{\"tid\":%u,\"first_va\":\"0x%llx\",\"last_va\":\"0x%llx\"}]",
                          playgta6::os::win32::GetCurrentThreadId(),
                          static_cast<unsigned long long>(first_slot_va),
                          static_cast<unsigned long long>(first_slot_va + gw::kSlotBytes - 1));
            CHECK(suspended_json.find(expected_suspended) != std::string::npos);
        }
        pin.release();
    }

    gw::reset_for_testing();
    playgta6::os::win32::set_vmem_arena(nullptr);
}

void test_load_file_via_httpfs_stat_exact_capacity() {
    FakeFs fs;
    std::vector<uint8_t> payload(300 * 1024 + 777);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
    }
    put_bytes(fs, "boot/stat_exact.bin", payload);

    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 65536;
    cfg.stat_fn = [&fs](std::string_view rel_path) -> int64_t {
        auto it = fs.files.find(std::string(rel_path));
        return it == fs.files.end() ? -2 : static_cast<int64_t>(it->second.bytes.size());
    };

    std::vector<uint8_t> out;
    std::string err;
    CHECK(playgta6::boot::load_file_via_httpfs(cfg, "boot/stat_exact.bin", out, err));
    CHECK(err.empty());
    CHECK(out == payload);
    CHECK(out.capacity() == payload.size());
    CHECK(fs.handles.empty());
}

void test_program_boot_streaming_pgim_with_stat() {
    FakeFs fs;
    const std::vector<uint8_t> dll_pgim = make_valid_pgim(kTestDllBase, kTestTextRva);
    const std::vector<uint8_t> exe_pgim = make_valid_pgim(kTestExeBase, kTestTextRva);
    put_file(fs, "boot/program-manifest.json",
             R"({"files":[{"path":"helper/image/guest.pgim"},{"path":"main/image/guest.pgim"}]})");
    put_bytes(fs, "helper/image/guest.pgim", dll_pgim);
    put_bytes(fs, "main/image/guest.pgim", exe_pgim);

    int stat_calls = 0;
    WasmBootConfig cfg = make_cfg(fs);
    cfg.read_chunk_bytes = 4096;
    cfg.stat_fn = [&fs, &stat_calls](std::string_view rel_path) -> int64_t {
        ++stat_calls;
        auto it = fs.files.find(std::string(rel_path));
        return it == fs.files.end() ? -2 : static_cast<int64_t>(it->second.bytes.size());
    };

    const Pg6ProgramModule mods[] = {
        {"helper.dll", "helper", kTestDllBase, kTestImageSize, kTestDllBase + kTestTextRva,
         kPg6ProgramModuleDll, 0, kTestDllTable, &kTestDllTableCount, nullptr, nullptr},
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 2, mods, nullptr, nullptr};

    bool handles_closed_at_entry = false;
    g_test_entry_hook = [&]() { handles_closed_at_entry = fs.handles.empty(); };

    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
    g_test_entry_hook = nullptr;
    playgta6::guest::reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);

    CHECK(r.ok);
    CHECK(r.exit_code == 42);
    CHECK(r.modules_loaded == 2);
    CHECK(r.total_bytes_loaded == dll_pgim.size() + exe_pgim.size());
    CHECK(stat_calls >= 2);
    CHECK(handles_closed_at_entry);
    CHECK(fs.handles.empty());
}

void test_wasm_boot_bcpack_tables() {
    namespace bp = playgta6::os::bcpack;
    namespace com = playgta6::guest::com;
    namespace ga = playgta6::os::scarlett::guest_api;
    namespace sy = bcpack_synthetic;

    // Build synthetic test-only tables and a small BC4 synthetic stream (ZERO real tables).
    const sy::Builder builder = sy::Builder::full();
    const std::vector<uint8_t> table_bytes = builder.file();
    const std::shared_ptr<const bp::Tables> expected_tables = builder.tables();
    CHECK(expected_tables != nullptr);
    constexpr uint32_t kBlocks = 16;
    std::vector<std::vector<uint8_t>> records;
    for (uint32_t i = 0; i < kBlocks; ++i) {
        std::vector<uint8_t> r(12, 0);
        r[1] = static_cast<uint8_t>(i % 3);
        r[2] = static_cast<uint8_t>(i * 7);
        r[3] = static_cast<uint8_t>(i * 13 + 5);
        for (uint32_t k = 4; k < 12; ++k) {
            r[k] = static_cast<uint8_t>((i + k) % 64);
        }
        records.push_back(r);
    }
    const std::vector<uint8_t> packed_bc4 = sy::stream(*expected_tables, sy::default_layouts()[2], records);
    CHECK(!packed_bc4.empty());
    std::vector<uint8_t> want_bc4(kBlocks * 8);
    CHECK(bp::decode(*expected_tables, 4, packed_bc4.data(), packed_bc4.size(), want_bc4.data(), want_bc4.size()) ==
          bp::DecodeStatus::Ok);

    const Pg6ProgramModule mods[] = {
        {"game_scarlett_master.exe", "main", kTestExeBase, kTestImageSize,
         kTestExeBase + kTestTextRva, kPg6ProgramModuleMain, 0, kTestExeTable, &kTestExeTableCount,
         nullptr, nullptr},
    };
    const Pg6Program prog{kPg6ProgramVersion, 1, mods, nullptr, nullptr};

    auto issue_bc4_dstorage_request = [&](int32_t& hr_out, std::vector<uint8_t>& decoded_out) {
        hr_out = -1;
        decoded_out.clear();
        playgta6::os::scarlett::register_dstorage_virtual_file("G:\\data\\wasm_bc4.ttpf", packed_bc4);

        auto vcall = [](uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args) -> uint64_t {
            uint64_t vtable = 0;
            CHECK(com::read_guest(obj, &vtable, sizeof(vtable)));
            uint64_t fn = 0;
            CHECK(com::read_guest(vtable + static_cast<uint64_t>(slot) * 8, &fn, sizeof(fn)));
            playgta6::GuestState st{};
            st.gpr[playgta6::GuestReg::Rcx] = obj;
            const size_t kRegs[] = {playgta6::GuestReg::Rdx, playgta6::GuestReg::R8, playgta6::GuestReg::R9};
            uint64_t stack_buf[12] = {};
            const uint64_t rsp = com::guest_alloc(sizeof(stack_buf));
            st.gpr[playgta6::GuestReg::Rsp] = rsp;
            size_t idx = 0;
            for (uint64_t a : args) {
                if (idx < 3) {
                    st.gpr[kRegs[idx]] = a;
                } else {
                    stack_buf[5 + (idx - 3)] = a;
                }
                ++idx;
            }
            CHECK(com::write_guest(rsp, stack_buf, sizeof(stack_buf)));
            __playgta6_indirect_call(&st, fn);
            return st.gpr[playgta6::GuestReg::Rax];
        };

        uint64_t factory = 0;
        const uint64_t factory_out = com::guest_alloc(8);
        const uint64_t iid_factory = com::guest_alloc(sizeof(ga::kIidDStorageFactory));
        const uint64_t iid_file = com::guest_alloc(sizeof(ga::kIidDStorageFile));
        const uint64_t iid_queue = com::guest_alloc(sizeof(ga::kIidDStorageQueue));
        const uint64_t iid_status = com::guest_alloc(sizeof(ga::kIidDStorageStatusArray));
        CHECK(com::write_guest(iid_factory, &ga::kIidDStorageFactory, sizeof(ga::kIidDStorageFactory)));
        CHECK(com::write_guest(iid_file, &ga::kIidDStorageFile, sizeof(ga::kIidDStorageFile)));
        CHECK(com::write_guest(iid_queue, &ga::kIidDStorageQueue, sizeof(ga::kIidDStorageQueue)));
        CHECK(com::write_guest(iid_status, &ga::kIidDStorageStatusArray, sizeof(ga::kIidDStorageStatusArray)));
        {
            playgta6::GuestState st{};
            st.gpr[playgta6::GuestReg::Rcx] = iid_factory;
            st.gpr[playgta6::GuestReg::Rdx] = factory_out;
            pg6_gthunk_dstorage_get_factory(&st);
            CHECK(static_cast<int32_t>(st.gpr[playgta6::GuestReg::Rax]) == 0);
        }
        CHECK(com::read_guest(factory_out, &factory, 8));
        CHECK(factory != 0);

        const std::u16string path_w = u"G:\\data\\wasm_bc4.ttpf";
        const uint64_t path_va = com::guest_alloc((path_w.size() + 1) * 2);
        CHECK(com::write_guest(path_va, path_w.data(), (path_w.size() + 1) * 2));
        const uint64_t file_out = com::guest_alloc(8);
        CHECK(static_cast<int32_t>(vcall(factory, 4, {path_va, iid_file, file_out})) == 0);
        uint64_t file = 0;
        CHECK(com::read_guest(file_out, &file, 8));

        ga::DStorageQueueDesc qdesc{};
        qdesc.source_type = 0;
        qdesc.capacity = 32;
        qdesc.device = 1;
        const uint64_t qdesc_va = com::guest_alloc(sizeof(qdesc));
        CHECK(com::write_guest(qdesc_va, &qdesc, sizeof(qdesc)));
        const uint64_t queue_out = com::guest_alloc(8);
        CHECK(static_cast<int32_t>(vcall(factory, 10, {qdesc_va, iid_queue, queue_out})) == 0);
        uint64_t queue = 0;
        CHECK(com::read_guest(queue_out, &queue, 8));

        const uint64_t status_out = com::guest_alloc(8);
        CHECK(static_cast<int32_t>(vcall(factory, 5, {4, 0, iid_status, status_out})) == 0);
        uint64_t status = 0;
        CHECK(com::read_guest(status_out, &status, 8));

        const uint64_t dest = com::guest_alloc(want_bc4.size());
        ga::DStorageRequest req{};
        req.options = 4ull << 1;  // BC4
        req.source = file;
        req.source_offset = 0;
        req.source_size = static_cast<uint32_t>(packed_bc4.size());
        req.destination = dest;
        req.destination_size = static_cast<uint32_t>(want_bc4.size());
        const uint64_t req_va = com::guest_alloc(sizeof(req));
        CHECK(com::write_guest(req_va, &req, sizeof(req)));

        vcall(queue, 3, {req_va});           // EnqueueRequest
        vcall(queue, 4, {status, 0});        // EnqueueStatus
        vcall(queue, 6, {});                 // Submit
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (vcall(status, 3, {0}) == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(vcall(status, 3, {0}) != 0);
        hr_out = static_cast<int32_t>(vcall(status, 4, {0}));
        decoded_out.resize(want_bc4.size());
        CHECK(com::read_guest(dest, decoded_out.data(), decoded_out.size()));

        vcall(status, 2, {});
        vcall(queue, 2, {});
        vcall(file, 2, {});
        vcall(factory, 2, {});
    };

    auto run_boot_case = [&](const WasmBootConfig& cfg, std::function<void()> hook) -> WasmBootResult {
        g_test_entry_hook = std::move(hook);
        playgta6::os::VirtualMemoryArena arena;
        playgta6::os::win32::set_vmem_arena(&arena);
        ga::reset_xbox_scarlett_guest();
        const WasmBootResult r = playgta6::boot::run_wasm_program_boot(cfg, prog);
        g_test_entry_hook = nullptr;
        ga::reset_xbox_scarlett_guest();
        com::reset_com_bridge();
        playgta6::guest::reset_boot();
        playgta6::os::win32::set_vmem_arena(nullptr);
        return r;
    };

    // 1. Valid synthetic .pg6bcpak over HTTPFS at default /data/bcpack.pg6bcpak:
    //    loads tables, updates diagnostics JSON, and decodes DirectStorage BC4 requests.
    {
        bp::set_active_tables(nullptr);
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_bytes(fs, "/data/bcpack.pg6bcpak", table_bytes);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        std::string diag_json;
        int32_t ds_hr = -1;
        std::vector<uint8_t> ds_out;
        const WasmBootResult r = run_boot_case(cfg, [&]() {
            issue_bc4_dstorage_request(ds_hr, ds_out);
            diag_json = playgta6_runtime_diagnostics_json();
        });
        CHECK(r.ok);
        CHECK(r.bcpack_tables_loaded);
        CHECK(r.bcpack_formats == "BC1, BC3, BC4, BC5, BC6H, BC7");
        CHECK(ds_hr == 0);
        CHECK(ds_out == want_bc4);
        CHECK(fs.handles.empty());
        CHECK(saw_log("[wasm_boot] BCPack tables: loaded from /data/bcpack.pg6bcpak (formats: BC1, BC3, BC4, BC5, BC6H, BC7)"));
        CHECK(JsonValidator::is_valid(diag_json));
        CHECK(diag_json.find("\"bcpack_tables_loaded\":true") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_formats\":\"BC1, BC3, BC4, BC5, BC6H, BC7\"") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_requests\":1") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_decoded\":1") != std::string::npos);
    }

    // 2. Missing /data/bcpack.pg6bcpak: graceful fallback, boot continues, DirectStorage returns E_NOTIMPL.
    {
        bp::set_active_tables(nullptr);
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        std::string diag_json;
        int32_t ds_hr = 0;
        std::vector<uint8_t> ds_out;
        const WasmBootResult r = run_boot_case(cfg, [&]() {
            issue_bc4_dstorage_request(ds_hr, ds_out);
            diag_json = playgta6_runtime_diagnostics_json();
        });
        CHECK(r.ok);
        CHECK(!r.bcpack_tables_loaded);
        CHECK(r.bcpack_formats.empty());
        CHECK(ds_hr == com::E_NOTIMPL_HR);
        CHECK(fs.handles.empty());
        CHECK(saw_log_prefix("[wasm_boot] BCPack tables: none loaded,"));
        CHECK(!saw_log_prefix("[wasm_boot] warning: BCPack tables not loaded:"));
        CHECK(JsonValidator::is_valid(diag_json));
        CHECK(diag_json.find("\"bcpack_tables_loaded\":false") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_formats\":\"\"") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_requests\":1") != std::string::npos);
        CHECK(diag_json.find("\"bcpack_decoded\":0") != std::string::npos);
    }

    // 3. Corrupt/truncated .pg6bcpak: logs warning, tables remain unloaded, boot continues.
    {
        bp::set_active_tables(nullptr);
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        std::vector<uint8_t> corrupt = {'P', 'G', '6', 'B', 'C', 'P', 'A', 'K', 1, 0, 0, 0, 5, 0, 0, 0};
        put_bytes(fs, "/data/bcpack.pg6bcpak", corrupt);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        const WasmBootResult r = run_boot_case(cfg, nullptr);
        CHECK(r.ok);
        CHECK(!r.bcpack_tables_loaded);
        CHECK(bp::active_tables() == nullptr);
        CHECK(fs.handles.empty());
        CHECK(saw_log_prefix("[wasm_boot] warning: BCPack tables not loaded: /data/bcpack.pg6bcpak:"));
        CHECK(saw_log_prefix("[wasm_boot] BCPack tables: none loaded,"));
    }

    // 4. boot-options.json `bcpack_tables` override (custom path, empty string, and false).
    {
        bp::set_active_tables(nullptr);
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_file(fs, "boot/boot-options.json", R"({"bcpack_tables":"/boot/custom.pg6bcpak"})");
        put_bytes(fs, "/boot/custom.pg6bcpak", table_bytes);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        const WasmBootResult r = run_boot_case(cfg, nullptr);
        CHECK(r.ok);
        CHECK(r.bcpack_tables_loaded);
        CHECK(saw_log("[wasm_boot] BCPack tables: loaded from /boot/custom.pg6bcpak (formats: BC1, BC3, BC4, BC5, BC6H, BC7)"));
    }
    {
        bp::set_active_tables(nullptr);
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        put_file(fs, "boot/boot-options.json", R"({"bcpack_tables":false})");
        put_bytes(fs, "/data/bcpack.pg6bcpak", table_bytes);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;

        const WasmBootResult r = run_boot_case(cfg, nullptr);
        CHECK(r.ok);
        CHECK(!r.bcpack_tables_loaded);
        CHECK(bp::active_tables() == nullptr);
        CHECK(saw_log_prefix("[wasm_boot] BCPack tables: none loaded,"));
    }
    {
        std::string resolved;
        WasmBootConfig cfg;
        CHECK(playgta6::boot::resolve_bcpack_tables_path(cfg, "", resolved));
        CHECK(resolved == "/data/bcpack.pg6bcpak");
        CHECK(!playgta6::boot::resolve_bcpack_tables_path(cfg, R"({"bcpack_tables":""})", resolved));
        CHECK(!playgta6::boot::resolve_bcpack_tables_path(cfg, R"({"bcpack_tables":false})", resolved));
        CHECK(playgta6::boot::resolve_bcpack_tables_path(cfg, R"({"bcpack_tables":"/data/alt.pg6bcpak"})", resolved));
        CHECK(resolved == "/data/alt.pg6bcpak");
    }

    // 5. Direct C export pg6_wasm_load_bcpack_tables(data, size):
    //    rejects corrupt/oversized, activates valid synthetic buffer, survives boot when HTTPFS file
    //    is absent, and unloads cleanly on (nullptr, 0).
    {
        bp::set_active_tables(nullptr);
        const uint8_t junk[] = {'B', 'A', 'D', '!'};
        CHECK(pg6_wasm_load_bcpack_tables(junk, sizeof(junk)) == 0);
        CHECK(bp::active_tables() == nullptr);

        CHECK(pg6_wasm_load_bcpack_tables(
                  table_bytes.data(),
                  static_cast<uint32_t>(playgta6::boot::kMaxWasmBcpackTablesBytes + 1)) == 0);
        CHECK(bp::active_tables() == nullptr);

        CHECK(pg6_wasm_load_bcpack_tables(
                  table_bytes.data(), static_cast<uint32_t>(table_bytes.size())) == 1);
        CHECK(bp::active_tables() != nullptr);
        const std::string diag_loaded(playgta6_runtime_diagnostics_json());
        CHECK(JsonValidator::is_valid(diag_loaded));
        CHECK(diag_loaded.find("\"bcpack_tables_loaded\":true") != std::string::npos);

        // Preloaded export tables stay active during boot even when /data/bcpack.pg6bcpak is absent.
        FakeFs fs;
        setup_synthetic_program_fs(fs);
        WasmBootConfig cfg = make_cfg(fs);
        cfg.read_chunk_bytes = 4096;
        const WasmBootResult r = run_boot_case(cfg, nullptr);
        CHECK(r.ok);
        CHECK(r.bcpack_tables_loaded);
        CHECK(r.bcpack_formats == "BC1, BC3, BC4, BC5, BC6H, BC7");

        CHECK(pg6_wasm_load_bcpack_tables(nullptr, 0) == 0);
        CHECK(bp::active_tables() == nullptr);
        const std::string diag_unloaded(playgta6_runtime_diagnostics_json());
        CHECK(JsonValidator::is_valid(diag_unloaded));
        CHECK(diag_unloaded.find("\"bcpack_tables_loaded\":false") != std::string::npos);
    }

    bp::set_active_tables(nullptr);
}

void test_runtime_diagnostics_json_gpu_sections() {
    namespace gpu = playgta6::gpu;
    namespace d3d12_guest = playgta6::gpu::d3d12_guest;

    d3d12_guest::binding_fallback_table().reset();
    d3d12_guest::drop_table().reset();

    // 1. Inactive GPU device / zeroed tables: emits valid RFC 8259 JSON with all 4 GPU sections
    //    alongside existing runtime diagnostics.
    {
        const char* raw = playgta6_runtime_diagnostics_json();
        CHECK(raw != nullptr);
        const std::string diag(raw != nullptr ? raw : "");
        CHECK(JsonValidator::is_valid(diag));
        CHECK(diag.find("\"dstorage\":{") != std::string::npos);
        CHECK(diag.find("\"guest_window\":{") != std::string::npos);
        CHECK(diag.find("\"texture_budget\":{") != std::string::npos);
        CHECK(diag.find("\"budget_mb\":") != std::string::npos);
        CHECK(diag.find("\"bind_group_slots\":{") != std::string::npos);
        CHECK(diag.find("\"binding_fallbacks\":{") != std::string::npos);
        CHECK(diag.find("\"unresolved_reasons\":{}") != std::string::npos);
        CHECK(diag.find("\"gpu_drop_table\":{") != std::string::npos);
        CHECK(diag.find("\"bridge_stats\":{\"device_active\":false,") != std::string::npos);
        CHECK(diag.find("\"ro_pack\":{\"buffers_created\":0,") != std::string::npos);
        CHECK(diag.find("\"st_spill\":{\"buffers_created\":0,") != std::string::npos);
        CHECK(diag.find("\"rect_list_expanded\":{\"pipeline_states\":0,") != std::string::npos);
    }

    // 2. Populated binding_fallbacks & gpu_drop_table: serialized entries + unresolved_reasons
    //    appear verbatim inside playgta6_runtime_diagnostics_json() and remain strict RFC 8259 JSON.
    {
        d3d12_guest::binding_fallback_table().record_unresolved(
            0xdeadbeefcafebabeull, gpu::UnresolvedReasonKind::ShaderCallClobber, false, 7);
        d3d12_guest::binding_fallback_table().record(
            0xdeadbeefcafebabeull, d3d12_guest::BindingFallbackTable::Reason::EmptySlot, true, 3);
        d3d12_guest::drop_table().record(
            0x123456789abcdef0ull, d3d12_guest::DropTable::Reason::RectList, false, 11);

        const char* raw = playgta6_runtime_diagnostics_json();
        CHECK(raw != nullptr);
        const std::string diag(raw != nullptr ? raw : "");
        CHECK(JsonValidator::is_valid(diag));
        CHECK(diag.find("\"hash\":\"0xdeadbeefcafebabe\",\"draws\":7,\"dispatches\":3") !=
              std::string::npos);
        CHECK(diag.find("\"shader_call_clobber\":7") != std::string::npos);
        CHECK(diag.find("\"hash\":\"0x123456789abcdef0\",\"draws\":11,\"dispatches\":0,"
                        "\"reasons\":{\"rect_list\":11}") != std::string::npos);

        d3d12_guest::binding_fallback_table().reset();
        d3d12_guest::drop_table().reset();
    }
}

// #2419: a section lock held by another thread (here: a collect hook that waits on a held mutex) must
// not block the export; it returns the previous snapshot with a stale `diagnostics_status` marker.
void test_runtime_diagnostics_json_nonblocking_under_held_lock() {
    using Clock = std::chrono::steady_clock;
    const std::string before(playgta6_runtime_diagnostics_json());
    CHECK(JsonValidator::is_valid(before));
    CHECK(before.find("\"diagnostics_status\"") == std::string::npos);

    std::mutex section_lock;
    std::unique_lock<std::mutex> held(section_lock);
    playgta6::boot::set_runtime_diagnostics_wait_budget_ms(5);
    playgta6::boot::set_runtime_diagnostics_collect_hook([&section_lock] {
        std::lock_guard<std::mutex> lock(section_lock);
    });
    auto t0 = Clock::now();
    const std::string stale(playgta6_runtime_diagnostics_json());
    CHECK(Clock::now() - t0 < std::chrono::milliseconds(500));
    CHECK(JsonValidator::is_valid(stale));
    CHECK(stale.find("\"diagnostics_status\":{\"fresh\":false") != std::string::npos);
    CHECK(stale.find("\"live_threads\":") != std::string::npos);  // the cached sections are kept
    t0 = Clock::now();
    const std::string again(playgta6_runtime_diagnostics_json());  // still stuck: no wait at all
    CHECK(Clock::now() - t0 < std::chrono::milliseconds(100));
    CHECK(again.find("\"fresh\":false") != std::string::npos);

    held.unlock();
    playgta6::boot::set_runtime_diagnostics_collect_hook(nullptr);
    playgta6::boot::set_runtime_diagnostics_wait_budget_ms(5000);
    // The stuck collection is still finishing after the unlock, and get() does not wait while it runs, so
    // poll against a deadline rather than a retry count (a tight loop ran out before a slow CI collector).
    std::string fresh;
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    for (;;) {
        fresh = playgta6_runtime_diagnostics_json();
        if (fresh.find("\"diagnostics_status\"") == std::string::npos || Clock::now() > deadline) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(fresh.find("\"diagnostics_status\"") == std::string::npos);
    CHECK(JsonValidator::is_valid(fresh));
    playgta6::boot::set_runtime_diagnostics_wait_budget_ms(250);
}

void test_dstorage_scope_d_subranges_coalescing_burst_and_adler32() {
    namespace com = playgta6::guest::com;
    namespace ga = playgta6::os::scarlett::guest_api;
    namespace os = playgta6::os;
    namespace win32 = playgta6::os::win32;

    // 1. Wasm64 DStorage worker cap allows 6 workers (base 4 + burst up to 6).
    CHECK(playgta6::boot::kDefaultDStorageWorkerThreads == 4u);
    CHECK(playgta6::boot::kMaxDStorageWorkerThreads >= 6u);
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(6u) == 6u);

    // 2. Zlib / Adler-32 bit-exactness across boundary lengths (0..64, NMAX=5552 boundaries,
    //    multi-chunk, all-0xFF, all-0x00, PRNG, unaligned offsets, and corruption detection).
    {
        auto build_zlib_stored = [](const uint8_t* raw, size_t len) -> std::vector<uint8_t> {
            std::vector<uint8_t> z;
            z.push_back(0x78);
            z.push_back(0x01);
            size_t pos = 0;
            do {
                const size_t chunk = std::min<size_t>(len - pos, 65535u);
                const bool final_block = (pos + chunk == len);
                z.push_back(final_block ? 0x01u : 0x00u);
                const uint16_t n = static_cast<uint16_t>(chunk);
                const uint16_t nlen = static_cast<uint16_t>(~n);
                z.push_back(static_cast<uint8_t>(n & 0xFFu));
                z.push_back(static_cast<uint8_t>((n >> 8) & 0xFFu));
                z.push_back(static_cast<uint8_t>(nlen & 0xFFu));
                z.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
                z.insert(z.end(), raw + pos, raw + pos + chunk);
                pos += chunk;
            } while (pos < len);
            uint32_t a = 1u;
            uint32_t b = 0u;
            for (size_t i = 0; i < len; ++i) {
                a = (a + raw[i]) % 65521u;
                b = (b + a) % 65521u;
            }
            const uint32_t adler = (b << 16) | a;
            z.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
            z.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
            z.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
            z.push_back(static_cast<uint8_t>(adler & 0xFFu));
            return z;
        };

        const size_t kTestLens[] = {
            0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 255u,
            5551u, 5552u, 5553u, 5567u, 5568u, 11103u, 11104u, 11121u
        };
        std::vector<uint8_t> out_buf(11200u);
        for (size_t len : kTestLens) {
            for (int pattern = 0; pattern < 3; ++pattern) {
                std::vector<uint8_t> raw(len);
                for (size_t i = 0; i < len; ++i) {
                    if (pattern == 0) {
                        raw[i] = 0xFFu;
                    } else if (pattern == 1) {
                        raw[i] = 0x00u;
                    } else {
                        raw[i] = static_cast<uint8_t>((i * 131u + 17u + (i >> 7)) & 0xFFu);
                    }
                }
                std::vector<uint8_t> z = build_zlib_stored(raw.data(), raw.size());
                // Exercise varying unaligned destination offsets (0..15) so SIMD loads test alignment.
                const size_t align_off = (len + static_cast<size_t>(pattern) * 5u) & 15u;
                size_t produced = 0;
                const ga::InflateStatus st = ga::inflate_stream(
                    z.data(), z.size(), out_buf.data() + align_off, len, &produced);
                CHECK(st == ga::InflateStatus::Ok);
                CHECK(produced == len);
                if (len > 0u) {
                    CHECK(std::memcmp(out_buf.data() + align_off, raw.data(), len) == 0);
                }
                // Corrupt 1 bit of the Adler-32 trailer -> ChecksumMismatch.
                z.back() ^= 0x01u;
                CHECK(ga::inflate_stream(z.data(), z.size(), out_buf.data() + align_off, len, &produced) ==
                      ga::InflateStatus::ChecksumMismatch);
            }
        }
    }

    // 3. Scope D DirectStorage tests with a 4 MiB HTTPFS direct backend (matching ScopedWin32HttpfsBridge):
    //    - 1 MiB sub-range chunk alignment & 2 MiB min threshold
    //    - Skip Level-2 sub-range splitting when spans.size() >= max_parallel_workers()
    //    - 256 KiB adaptive HTTPFS coalescing gap & explicit set_dstorage_coalescing() override
    //    - Burst worker scaling 4 -> 6 with runtime-ceiling backoff & 250 ms fast retire
    os::VirtualMemoryArena arena;
    win32::set_vmem_arena(&arena);
    com::reset_com_bridge();
    ga::reset_xbox_scarlett_guest();
    os::scarlett::reset_dstorage_for_testing();
    win32::set_httpfs_client(nullptr);

    // 10 MiB archive: enough for 4 x 2 MiB separated spans (> 256 KiB apart) + coalescing gap tests.
    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kArchiveBytes = 10u * kMiB;
    std::vector<uint8_t> archive(kArchiveBytes);
    for (size_t i = 0; i < kArchiveBytes; ++i) {
        archive[i] = static_cast<uint8_t>((i * 29u + (i >> 10) * 7u + 3u) & 0xFFu);
    }

    std::mutex mu;
    std::condition_variable cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;
    int read_calls = 0;
    int barrier_target = 1;
    std::vector<size_t> read_lens;

    auto reset_probe = [&](int target) {
        std::lock_guard<std::mutex> lock(mu);
        in_flight = 0;
        max_in_flight = 0;
        arrived = 0;
        read_calls = 0;
        barrier_target = target;
        read_lens.clear();
    };

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = playgta6::boot::kDefaultWin32HttpfsBridgeChunkBytes;  // 4 MiB
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/scope_d.ttpf" ? 55 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 55) {
            return -1;
        }
        {
            std::unique_lock<std::mutex> lock(mu);
            ++in_flight;
            ++arrived;
            ++read_calls;
            read_lens.push_back(len);
            if (in_flight > max_in_flight) {
                max_in_flight = in_flight;
            }
            cv.notify_all();
            if (barrier_target > 1) {
                cv.wait_for(lock, std::chrono::milliseconds(500),
                            [&] { return arrived >= barrier_target; });
            }
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 55; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    auto vcall = [](uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args) -> uint64_t {
        uint64_t vtable = 0;
        CHECK(com::read_guest(obj, &vtable, sizeof(vtable)));
        uint64_t fn = 0;
        CHECK(com::read_guest(vtable + static_cast<uint64_t>(slot) * 8u, &fn, sizeof(fn)));
        playgta6::GuestState st{};
        st.gpr[playgta6::GuestReg::Rcx] = obj;
        const size_t kRegs[] = {playgta6::GuestReg::Rdx, playgta6::GuestReg::R8, playgta6::GuestReg::R9};
        uint64_t stack_buf[12] = {};
        const uint64_t rsp = com::guest_alloc(sizeof(stack_buf));
        st.gpr[playgta6::GuestReg::Rsp] = rsp;
        size_t idx = 0;
        for (uint64_t a : args) {
            if (idx < 3) {
                st.gpr[kRegs[idx]] = a;
            } else {
                stack_buf[5 + (idx - 3)] = a;
            }
            ++idx;
        }
        CHECK(com::write_guest(rsp, stack_buf, sizeof(stack_buf)));
        __playgta6_indirect_call(&st, fn);
        com::guest_free(rsp);
        return st.gpr[playgta6::GuestReg::Rax];
    };

    auto wait_status = [&](uint64_t status_obj, uint32_t slot) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((vcall(status_obj, 3, {slot}) & 0xFFu) == 0u &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return (vcall(status_obj, 3, {slot}) & 0xFFu) != 0u;
    };

    const uint64_t factory_out = com::guest_alloc(8);
    const uint64_t iid_factory = com::guest_alloc(sizeof(ga::kIidDStorageFactory));
    const uint64_t iid_file = com::guest_alloc(sizeof(ga::kIidDStorageFile));
    const uint64_t iid_queue = com::guest_alloc(sizeof(ga::kIidDStorageQueue));
    const uint64_t iid_status = com::guest_alloc(sizeof(ga::kIidDStorageStatusArray));
    CHECK(com::write_guest(iid_factory, &ga::kIidDStorageFactory, sizeof(ga::kIidDStorageFactory)));
    CHECK(com::write_guest(iid_file, &ga::kIidDStorageFile, sizeof(ga::kIidDStorageFile)));
    CHECK(com::write_guest(iid_queue, &ga::kIidDStorageQueue, sizeof(ga::kIidDStorageQueue)));
    CHECK(com::write_guest(iid_status, &ga::kIidDStorageStatusArray, sizeof(ga::kIidDStorageStatusArray)));

    {
        playgta6::GuestState st{};
        st.gpr[playgta6::GuestReg::Rcx] = iid_factory;
        st.gpr[playgta6::GuestReg::Rdx] = factory_out;
        pg6_gthunk_dstorage_get_factory(&st);
        CHECK(static_cast<int32_t>(st.gpr[playgta6::GuestReg::Rax]) == 0);
    }
    uint64_t factory = 0;
    CHECK(com::read_guest(factory_out, &factory, 8) && factory != 0);

    const std::u16string path_w = u"G:\\data\\scope_d.ttpf";
    const uint64_t path_va = com::guest_alloc((path_w.size() + 1u) * 2u);
    CHECK(com::write_guest(path_va, path_w.data(), (path_w.size() + 1u) * 2u));
    const uint64_t file_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 4, {path_va, iid_file, file_out})) == 0);
    uint64_t file = 0;
    CHECK(com::read_guest(file_out, &file, 8) && file != 0);

    ga::DStorageQueueDesc qdesc{};
    qdesc.source_type = 0;
    qdesc.capacity = 64;
    qdesc.device = 1;
    const uint64_t qdesc_va = com::guest_alloc(sizeof(qdesc));
    CHECK(com::write_guest(qdesc_va, &qdesc, sizeof(qdesc)));
    const uint64_t queue_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 10, {qdesc_va, iid_queue, queue_out})) == 0);
    uint64_t queue = 0;
    CHECK(com::read_guest(queue_out, &queue, 8) && queue != 0);

    const uint64_t status_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 5, {8, 0, iid_status, status_out})) == 0);
    uint64_t status = 0;
    CHECK(com::read_guest(status_out, &status, 8) && status != 0);

    auto enqueue_plain = [&](uint64_t offset, uint32_t size, uint64_t dst) {
        ga::DStorageRequest req{};
        req.source = file;
        req.source_offset = offset;
        req.source_size = size;
        req.destination = dst;
        req.destination_size = size;
        const uint64_t req_va = com::guest_alloc(sizeof(req));
        CHECK(com::write_guest(req_va, &req, sizeof(req)));
        vcall(queue, 3, {req_va});
        com::guest_free(req_va);
    };

    ga::set_dstorage_worker_threads(4u);

    // 3a. Lone 1.5 MiB read (< 2 MiB threshold): 1 single read call (no 256 KiB chopping!).
    {
        constexpr uint32_t kLen = 1536u * 1024u;
        const uint64_t dst = com::guest_alloc(kLen);
        reset_probe(1);
        enqueue_plain(0u, kLen, dst);
        vcall(queue, 4, {status, 0});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 0));
        CHECK(static_cast<int32_t>(vcall(status, 4, {0})) == 0);
        CHECK(read_calls == 1);
        CHECK(read_lens.size() == 1u && read_lens[0] == kLen);
        std::vector<uint8_t> got(kLen);
        CHECK(com::read_guest(dst, got.data(), kLen));
        CHECK(std::memcmp(got.data(), archive.data(), kLen) == 0);
        com::guest_free(dst);
    }

    // 3b. Lone 4 MiB read (>= 2 MiB, spans.size() == 1 < 4 workers): fans out into 4 x 1 MiB parallel reads!
    {
        constexpr uint32_t kLen = 4u * kMiB;
        const uint64_t dst = com::guest_alloc(kLen);
        reset_probe(4);
        enqueue_plain(kMiB, kLen, dst);
        vcall(queue, 4, {status, 1});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 1));
        CHECK(static_cast<int32_t>(vcall(status, 4, {1})) == 0);
        CHECK(read_calls == 4);
        CHECK(max_in_flight >= 3);
        bool all_1mb = read_lens.size() == 4u;
        for (size_t l : read_lens) {
            if (l != kMiB) all_1mb = false;
        }
        CHECK(all_1mb);
        std::vector<uint8_t> got(kLen);
        CHECK(com::read_guest(dst, got.data(), kLen));
        CHECK(std::memcmp(got.data(), archive.data() + kMiB, kLen) == 0);
        com::guest_free(dst);
    }

    // 3c. 4 separate 2 MiB spans on 4 workers (spans.size() == 4 >= max_parallel_workers()):
    //     Level-2 sub-range splitting is SKIPPED -> exactly 4 x 2 MiB reads (not 8 x 1 MiB)!
    {
        constexpr uint32_t kSpanLen = 2u * kMiB;
        constexpr uint64_t kSpanStride = 2u * kMiB + 512u * 1024u;  // 512 KiB gap > 256 KiB max_gap
        uint64_t dsts[4] = {};
        for (int i = 0; i < 4; ++i) {
            dsts[i] = com::guest_alloc(kSpanLen);
        }
        reset_probe(4);
        for (int i = 0; i < 4; ++i) {
            enqueue_plain(static_cast<uint64_t>(i) * kSpanStride, kSpanLen, dsts[i]);
        }
        vcall(queue, 4, {status, 2});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 2));
        CHECK(static_cast<int32_t>(vcall(status, 4, {2})) == 0);
        CHECK(read_calls == 4);
        CHECK(max_in_flight == 4);
        bool all_2mb = read_lens.size() == 4u;
        for (size_t l : read_lens) {
            if (l != kSpanLen) all_2mb = false;
        }
        CHECK(all_2mb);
        std::vector<uint8_t> got(kSpanLen);
        for (int i = 0; i < 4; ++i) {
            CHECK(com::read_guest(dsts[i], got.data(), kSpanLen));
            CHECK(std::memcmp(got.data(), archive.data() + static_cast<size_t>(i) * kSpanStride, kSpanLen) == 0);
            com::guest_free(dsts[i]);
        }
    }

    // 3d. Adaptive 256 KiB HTTPFS coalescing gap + explicit set_dstorage_coalescing() override.
    {
        constexpr uint32_t kReqLen = 4096u;
        const uint64_t dst0 = com::guest_alloc(kReqLen);
        const uint64_t dst1 = com::guest_alloc(kReqLen);
        // 200 KiB gap (< 256 KiB) coalesces into 1 read under 4 MiB HTTPFS transport.
        reset_probe(1);
        enqueue_plain(0u, kReqLen, dst0);
        enqueue_plain(kReqLen + 200u * 1024u, kReqLen, dst1);
        vcall(queue, 4, {status, 3});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 3));
        CHECK(static_cast<int32_t>(vcall(status, 4, {3})) == 0);
        CHECK(read_calls == 1);

        // 300 KiB gap (> 256 KiB) stays 2 separate reads.
        reset_probe(1);
        enqueue_plain(0u, kReqLen, dst0);
        enqueue_plain(kReqLen + 300u * 1024u, kReqLen, dst1);
        vcall(queue, 4, {status, 4});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 4));
        CHECK(static_cast<int32_t>(vcall(status, 4, {4})) == 0);
        CHECK(read_calls == 2);

        // Explicit set_dstorage_coalescing(64 KiB, 4 MiB) overrides adaptive HTTPFS gap cleanly.
        ga::set_dstorage_coalescing(64u * 1024u, 4u * kMiB);
        reset_probe(1);
        enqueue_plain(0u, kReqLen, dst0);
        enqueue_plain(kReqLen + 200u * 1024u, kReqLen, dst1);
        vcall(queue, 4, {status, 5});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 5));
        CHECK(static_cast<int32_t>(vcall(status, 4, {5})) == 0);
        CHECK(read_calls == 2);

        com::guest_free(dst0);
        com::guest_free(dst1);
    }

    // 3e. Burst worker scaling 4 -> 6 with runtime ceiling 8, 250 ms burst fast-retire back to <= 4,
    //     base workers stay warm past 300 ms (10 s idle retire timeout), and ceiling backoff.
    {
        ga::set_dstorage_worker_threads(4u);
        ga::set_dstorage_burst_worker_threads(6u, /*runtime_thread_ceiling=*/8u);
        constexpr uint32_t kReqLen = 4096u;
        constexpr uint64_t kStride = 512u * 1024u;
        uint64_t dsts[6] = {};
        for (int i = 0; i < 6; ++i) {
            dsts[i] = com::guest_alloc(kReqLen);
        }
        reset_probe(6);
        for (int i = 0; i < 6; ++i) {
            enqueue_plain(static_cast<uint64_t>(i) * kStride, kReqLen, dsts[i]);
        }
        vcall(queue, 4, {status, 6});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 6));
        CHECK(static_cast<int32_t>(vcall(status, 4, {6})) == 0);
        CHECK(max_in_flight == 6);
        CHECK(ga::dstorage_active_worker_count() == 6u);

        // Excess burst workers (5..6) fast-retire in ~250 ms while base 4 stay alive (10 s timeout).
        bool retired_to_base = false;
        for (int i = 0; i < 120; ++i) {
            if (ga::dstorage_active_worker_count() <= 4u) {
                retired_to_base = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(retired_to_base);
        CHECK(ga::dstorage_active_worker_count() >= 1u);

        // Saturating runtime ceiling (4 guards + 4 base == 8) prevents burst beyond base 4.
        {
            os::ScopedRuntimeWasmThread g0, g1, g2, g3;
            reset_probe(4);
            for (int i = 0; i < 6; ++i) {
                enqueue_plain(static_cast<uint64_t>(i) * kStride, kReqLen, dsts[i]);
            }
            vcall(queue, 4, {status, 7});
            vcall(queue, 6, {});
            CHECK(wait_status(status, 7));
            CHECK(ga::dstorage_active_worker_count() <= 4u);
            CHECK(max_in_flight <= 4);
        }
        for (int i = 0; i < 6; ++i) {
            com::guest_free(dsts[i]);
        }
    }

    vcall(queue, 8, {});
    vcall(status, 2, {});
    vcall(queue, 2, {});
    vcall(file, 3, {});
    vcall(file, 2, {});
    vcall(factory, 2, {});
    com::guest_free(status_out);
    com::guest_free(queue_out);
    com::guest_free(qdesc_va);
    com::guest_free(file_out);
    com::guest_free(path_va);
    com::guest_free(iid_status);
    com::guest_free(iid_queue);
    com::guest_free(iid_file);
    com::guest_free(iid_factory);
    com::guest_free(factory_out);
    win32::set_httpfs_client(nullptr);
    ga::reset_xbox_scarlett_guest();
    os::scarlett::reset_dstorage_for_testing();
    com::reset_com_bridge();
    win32::set_vmem_arena(nullptr);
}

}  // namespace

int main() {
    test_chunked_httpfs_reads();
    test_close_on_read_error();
    test_max_size_guard();
    test_negative_read_guard();
    test_manifest_pgim_extraction();
    test_escaped_pgim_path();
    test_milestone_log_format();
    test_fallback_pgim_load();
    test_manifest_driven_load();
    test_invalid_pgim_magic();
    test_missing_everything();
    test_has_pgim_magic();
    test_resolve_module_pgim_path();
    test_program_boot_invalid_descriptor();
    test_program_boot_missing_module_pgim();
    test_program_boot_bad_magic();
    test_program_boot_corrupt_pgim_error_propagation();
    test_program_boot_full_synthetic_execution();
    test_program_boot_scoped_httpfs_bridge();
    test_program_boot_scoped_httpfs_bridge_concurrent_and_4m_chunks();
    test_scoped_httpfs_bridge_small_mailbox_cap_and_fast_boot_reads();
    test_program_boot_preserves_existing_httpfs_client();
    test_program_boot_shader_pack_loading();
    test_shader_pack_index_toc_unit();
    test_shader_pack_index_v2_large_offsets();
    test_program_boot_shader_pack_toc_only_loading();
    test_try_load_stage_reflection();
    test_program_boot_stage_reflection_sidecar();
    test_program_boot_merged_shader_pack_and_env_override();
    test_program_boot_pipeline_dump_triggers();
    test_wgpu_features_and_dstorage_defaults();
    test_wasm_input_state_and_game_input_wiring();
    test_runtime_diagnostics_live_threads_and_blocked_sync();
    test_runtime_diagnostics_json_windowed_streaming_drain_and_pins();
    test_load_file_via_httpfs_stat_exact_capacity();
    test_program_boot_streaming_pgim_with_stat();
    test_wasm_boot_bcpack_tables();
    test_runtime_diagnostics_json_gpu_sections();
    test_runtime_diagnostics_json_nonblocking_under_held_lock();
    test_dstorage_scope_d_subranges_coalescing_burst_and_adler32();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_wasm_boot: ok\n");
    return 0;
}
