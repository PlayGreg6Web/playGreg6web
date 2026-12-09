// Dedicated unit tests for Phase A1 mesh/amplification PSO dumping (#2419):
// - StreamPipeline::amplification_shader preservation in parse_pipeline_stream
// - EmbeddedStage::As extraction in xbox_embedded_native (dedicated slot + standalone CS fallback)
// - MS+PS and AS+MS+PS pipeline dumping into pg6_dump/manifest.json with and without shader pack
//   & reflection sidecar, including rtv_formats, dsv_format, embedded native stages, and draw counts.

#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_dump.h"
#include "gpu/d3d12_xs_xbox.h"
#include "gpu/descriptor_heap.h"
#include "gpu/mesh_pso_dump.h"
#include "gpu/shader_pack_index.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "gpu/xbox_embedded_native.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_mesh_pso_dump.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace bridge = playgta6::gpu::bridge;
namespace com = playgta6::guest::com;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace gpu = playgta6::gpu;
namespace xb = playgta6::gpu::d3d12_guest::xbox;

using Bytes = std::vector<uint8_t>;

constexpr uint64_t kAbsent = 0xDEADBEEFDEADBEEFull;
constexpr size_t kPatchBytes = 4 + 10 * 10 * 4;

void put32(Bytes& b, size_t at, uint32_t v) {
    if (b.size() < at + 4) {
        b.resize(at + 4);
    }
    std::memcpy(b.data() + at, &v, 4);
}

void put64(Bytes& b, size_t at, uint64_t v) {
    if (b.size() < at + 8) {
        b.resize(at + 8);
    }
    std::memcpy(b.data() + at, &v, 8);
}

void append_bytes(Bytes& b, const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
}

std::string id_hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "0x%016" PRIx64, v);
    return b;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// zlib stream of one stored DEFLATE block.
Bytes zlib_stored(const Bytes& data) {
    Bytes z = {0x78, 0x01, 0x01};
    const uint16_t len = static_cast<uint16_t>(data.size());
    const uint16_t nlen = static_cast<uint16_t>(~len);
    append_bytes(z, &len, 2);
    append_bytes(z, &nlen, 2);
    append_bytes(z, data.data(), data.size());
    uint32_t a = 1, b = 0;
    for (uint8_t c : data) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    const uint32_t adler = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) {
        z.push_back(static_cast<uint8_t>(adler >> s));
    }
    return z;
}

// Builds a minimal FSSM v0x101 blob with a single stage at `slot_offset`.
// When `is_ps` is true, appends the PS export patch table (no active patches) so PS extraction passes.
Bytes make_single_stage_fssm(size_t slot_offset, uint32_t word0, uint32_t word1, bool is_ps = false) {
    Bytes pl(0x68, 0);
    put64(pl, 0, 6);
    for (size_t at = 0x08; at < 0x68; at += 8) {
        put64(pl, at, kAbsent);
    }
    const size_t rec = pl.size();
    if (is_ps) {
        const size_t e = rec + 0x54;
        pl.resize(e + 0x14c + 8 * kPatchBytes, 0);
        put32(pl, e + 0x148, 0);
        for (size_t mrt = 0; mrt < 8; ++mrt) {
            put32(pl, e + 0x14c + mrt * kPatchBytes, 0xFFFFFFFFu);
        }
    } else {
        pl.resize(rec + 0x54 + 0x24, 0);
    }
    const size_t code_at = pl.size();
    put32(pl, code_at, word0);
    put32(pl, code_at + 4, word1);
    put64(pl, slot_offset, rec);
    put64(pl, rec, code_at);
    put64(pl, rec + 8, 8);

    Bytes f;
    append_bytes(f, "FSSM", 4);
    put32(f, 4, 0x101);
    put64(f, 8, pl.size());
    append_bytes(f, pl.data(), pl.size());
    return f;
}

// Builds a DXBC container with HASH + DXIL (program kind `dxil_kind` and embedded XDAT/XBCH FSSM).
Bytes make_dxbc_container(uint32_t dxil_kind, uint8_t hash_fill, const Bytes& fssm) {
    const Bytes z = zlib_stored(fssm);
    Bytes xbch;
    append_bytes(xbch, "XBCH", 4);
    put32(xbch, 4, 3);
    put64(xbch, 8, z.size());
    put64(xbch, 16, fssm.size());
    append_bytes(xbch, z.data(), z.size());

    Bytes d(0x18, 0);
    put32(d, 0, (dxil_kind << 16) | 0x65u);
    std::memcpy(d.data() + 8, "DXIL", 4);
    append_bytes(d, "XDAT", 4);
    put32(d, 0x1c, 1);
    put32(d, 0x20, 0x24);
    const size_t data_off = 0x18 + 12 + 12;
    put32(d, 0x24, 0x0d);
    put32(d, 0x28, static_cast<uint32_t>(data_off));
    put32(d, 0x2c, static_cast<uint32_t>(xbch.size()));
    append_bytes(d, xbch.data(), xbch.size());

    Bytes c(32 + 8, 0);
    std::memcpy(c.data(), "DXBC", 4);
    put32(c, 28, 2);
    put32(c, 32, 40);             // HASH part
    put32(c, 36, 40 + 8 + 20);    // DXIL part
    append_bytes(c, "HASH", 4);
    put32(c, c.size(), 20);
    put32(c, c.size(), 0);
    c.resize(c.size() + 16, hash_fill);
    append_bytes(c, "DXIL", 4);
    put32(c, c.size(), static_cast<uint32_t>(d.size()));
    append_bytes(c, d.data(), d.size());
    put32(c, 24, static_cast<uint32_t>(c.size()));
    return c;
}

struct StreamBuilder {
    Bytes bytes;
    void pad(size_t align) {
        while ((bytes.size() % align) != 0) {
            bytes.push_back(0);
        }
    }
    template <typename T>
    void add(uint32_t type, size_t align, const T& val) {
        pad(8);
        const size_t off = bytes.size();
        put32(bytes, off, type);
        pad(align);
        const size_t data_off = bytes.size();
        bytes.resize(data_off + sizeof(T), 0);
        std::memcpy(bytes.data() + data_off, &val, sizeof(T));
    }
    void finish() { pad(8); }
};

struct RtFormatsSubobject {
    uint32_t formats[8] = {};
    uint32_t count = 0;
};

struct GuestArenaScope {
    playgta6::os::VirtualMemoryArena arena;
    uint64_t base = 0;
    uint64_t next = 0;
    bool ok = false;

    GuestArenaScope() {
        com::reset_com_bridge();
        com::set_guest_memory(&arena);
        base = arena.virtual_alloc(0, 4u << 20, playgta6::os::kMemReserve | playgta6::os::kMemCommit,
                                   playgta6::os::PageProtect::ReadWrite);
        if (base == 0) {
            return;
        }
        next = base + 0x1000;
        ok = true;
    }

    ~GuestArenaScope() {
        com::reset_com_bridge();
        com::set_guest_memory(nullptr);
    }

    uint64_t alloc(const void* data, size_t size, size_t align = 16) {
        next = (next + align - 1) & ~(uint64_t{align} - 1);
        const uint64_t va = next;
        next += size;
        CHECK(com::write_guest(va, data, size));
        return va;
    }

    template <typename T>
    uint64_t put(const T& v) {
        return alloc(&v, sizeof(T), 16);
    }
};

// 1. parse_pipeline_stream preserves StreamPipeline::amplification_shader (and keeps empty AS false).
void test_stream_preserves_amplification_shader() {
    const dg::GuestShaderBytecode as_bc{0x12340000ull, 256};
    const dg::GuestShaderBytecode ms_bc{0x12350000ull, 512};
    const dg::GuestShaderBytecode ps_bc{0x12360000ull, 384};
    RtFormatsSubobject rts{};
    rts.count = 2;
    rts.formats[0] = 30;  // DXGI_FORMAT_R8G8B8A8_UINT
    rts.formats[1] = 10;  // DXGI_FORMAT_R16G16B16A16_FLOAT

    StreamBuilder sb;
    sb.add(23, 8, as_bc);
    sb.add(24, 8, ms_bc);
    sb.add(2, 8, ps_bc);
    sb.add(15, 4, rts);
    sb.add<uint32_t>(16, 4, 40u);  // DXGI_FORMAT_D32_FLOAT
    sb.finish();

    xb::StreamPipeline p{};
    std::string err;
    CHECK(xb::parse_pipeline_stream(sb.bytes.data(), sb.bytes.size(), &p, &err));
    CHECK(p.kind == xb::StreamPipelineKind::Mesh);
    CHECK(p.amplification);
    CHECK(p.amplification_shader.pShaderBytecode == as_bc.pShaderBytecode);
    CHECK(p.amplification_shader.BytecodeLength == as_bc.BytecodeLength);
    CHECK(p.mesh.pShaderBytecode == ms_bc.pShaderBytecode);
    CHECK(p.mesh.BytecodeLength == ms_bc.BytecodeLength);
    CHECK(p.graphics.PS.pShaderBytecode == ps_bc.pShaderBytecode);
    CHECK(p.graphics.NumRenderTargets == 2);
    CHECK(p.graphics.RTVFormats[0] == 30 && p.graphics.RTVFormats[1] == 10);
    CHECK(p.graphics.DSVFormat == 40);

    // Empty AS subobject keeps amplification == false and amplification_shader == {0, 0}.
    StreamBuilder sb_no_as;
    sb_no_as.add(23, 8, dg::GuestShaderBytecode{0, 0});
    sb_no_as.add(24, 8, ms_bc);
    sb_no_as.finish();
    xb::StreamPipeline p2{};
    CHECK(xb::parse_pipeline_stream(sb_no_as.bytes.data(), sb_no_as.bytes.size(), &p2, &err));
    CHECK(p2.kind == xb::StreamPipelineKind::Mesh);
    CHECK(!p2.amplification);
    CHECK(p2.amplification_shader.pShaderBytecode == 0 && p2.amplification_shader.BytecodeLength == 0);
}

// 2. EmbeddedStage::As extracts both dedicated AS FSSM slot and standalone CS-slot AS containers.
void test_embedded_native_amplification_stage() {
    // 2a. Dedicated FSSM slot 0x50.
    {
        const Bytes fssm = make_single_stage_fssm(0x50, 0xAAAA1111u, 0xBF810000u);
        const Bytes dxbc = make_dxbc_container(14, 0x5Au, fssm);
        xb::EmbeddedNative native{};
        std::string err;
        CHECK(xb::extract_embedded_native(dxbc.data(), dxbc.size(), &native, &err));
        const xb::EmbeddedProgram* as_prog = xb::find_embedded(native, xb::EmbeddedStage::As);
        CHECK(as_prog != nullptr && as_prog->code.size() == 8);
        if (as_prog != nullptr && as_prog->code.size() == 8) {
            uint32_t w0 = 0;
            std::memcpy(&w0, as_prog->code.data(), 4);
            CHECK(w0 == 0xAAAA1111u);
        }
    }
    // 2b. Standalone AS container storing its compute-hardware program in CS slot 0x60.
    {
        const Bytes fssm = make_single_stage_fssm(0x60, 0xBBBB2222u, 0xBF810000u);
        const Bytes dxbc = make_dxbc_container(14, 0x6Bu, fssm);
        xb::EmbeddedNative native{};
        std::string err;
        CHECK(xb::extract_embedded_native(dxbc.data(), dxbc.size(), &native, &err));
        const xb::EmbeddedProgram* as_prog = xb::find_embedded(native, xb::EmbeddedStage::As);
        CHECK(as_prog != nullptr && as_prog->code.size() == 8);
        if (as_prog != nullptr && as_prog->code.size() == 8) {
            uint32_t w0 = 0;
            std::memcpy(&w0, as_prog->code.data(), 4);
            CHECK(w0 == 0xBBBB2222u);
        }
    }
}

// 3. MS+PS and AS+MS+PS dumping WITHOUT shader pack / reflection sidecar.
void test_mesh_and_as_dump_without_pack() {
    GuestArenaScope ga;
    CHECK(ga.ok);
    if (!ga.ok) {
        return;
    }

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "pg6_test_mesh_pso_dump_no_pack";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const Bytes ms_fssm = make_single_stage_fssm(0x48, 0x10101010u, 0xBF810000u);
    const Bytes ps_fssm = make_single_stage_fssm(0x30, 0x20202020u, 0xBF810000u, /*is_ps=*/true);
    const Bytes as_fssm = make_single_stage_fssm(0x50, 0x30303030u, 0xBF810000u);
    const Bytes ms_dxbc = make_dxbc_container(13, 0x11u, ms_fssm);
    const Bytes ps_dxbc = make_dxbc_container(0, 0x22u, ps_fssm);
    const Bytes as_dxbc = make_dxbc_container(14, 0x33u, as_fssm);

    const uint64_t ms_va = ga.alloc(ms_dxbc.data(), ms_dxbc.size());
    const uint64_t ps_va = ga.alloc(ps_dxbc.data(), ps_dxbc.size());
    const uint64_t as_va = ga.alloc(as_dxbc.data(), as_dxbc.size());
    const uint64_t ms_id = dg::shader_identity(ms_dxbc.data(), ms_dxbc.size());
    const uint64_t ps_id = dg::shader_identity(ps_dxbc.data(), ps_dxbc.size());
    const uint64_t as_id = dg::shader_identity(as_dxbc.data(), as_dxbc.size());

    const uint32_t ms_code_words[2] = {0x10101010u, 0xBF810000u};
    const uint32_t ps_code_words[2] = {0x20202020u, 0xBF810000u};
    const uint32_t as_code_words[2] = {0x30303030u, 0xBF810000u};
    const uint64_t ms_code_id = dg::shader_identity(ms_code_words, sizeof(ms_code_words));
    const uint64_t ps_code_id = dg::shader_identity(ps_code_words, sizeof(ps_code_words));
    const uint64_t as_code_id = dg::shader_identity(as_code_words, sizeof(as_code_words));

    {
        dg::DeviceOptions opts;
        opts.dump_dir = dir.string();
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        device->initialize_guest_payload();

        auto rs_obj = std::make_unique<d3d::RootSignature>();
        CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
        auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                        dg::device_ref(device.get()), std::move(rs_obj));
        CHECK(rs);

        const uint64_t out_slot = ga.put<uint64_t>(0);

        // 3a. Non-AS MS+PS stream without pack/reflection -> placeholder, but dumped with rtv_formats & dsv_format!
        {
            RtFormatsSubobject rts{};
            rts.count = 2;
            rts.formats[0] = 30;  // R8G8B8A8_UINT
            rts.formats[1] = 10;  // R16G16B16A16_FLOAT
            StreamBuilder sb;
            sb.add<uint64_t>(0, 8, rs->identity());
            sb.add(24, 8, dg::GuestShaderBytecode{ms_va, ms_dxbc.size()});
            sb.add(2, 8, dg::GuestShaderBytecode{ps_va, ps_dxbc.size()});
            sb.add(15, 4, rts);
            sb.add<uint32_t>(16, 4, 40u);  // D32_FLOAT
            sb.finish();
            const uint64_t sd_va = ga.put(xb::GuestPipelineStateStreamDesc{
                sb.bytes.size(), ga.alloc(sb.bytes.data(), sb.bytes.size())});

            CHECK(device->CreatePipelineStateFromStream(sd_va, dg::IID_ID3D12PipelineState, com::OutPtr{out_slot}) ==
                  dg::kSOk);
            uint64_t pso_ptr = 0;
            CHECK(com::read_guest(out_slot, pso_ptr) && pso_ptr != 0);
            com::detail::Resolved resolved{};
            CHECK(com::detail::lookup_interface(pso_ptr, &resolved));
            if (resolved.object) {
                auto* st = static_cast<dg::PipelineState*>(resolved.object.get());
                CHECK(!st->resolved() && !st->amplification());
                CHECK(st->dump_index() != dg::PipelineState::kNoDumpIndex);
                resolved.object->release();
            }
        }

        // 3b. AS+MS+PS stream without pack/reflection -> amplification placeholder, AND dumped with AS/MS/PS!
        {
            const uint64_t amp0 = dg::work_total(dg::Work::AmplificationPipelineStates);
            RtFormatsSubobject rts{};
            rts.count = 1;
            rts.formats[0] = 42;  // R32_UINT
            StreamBuilder sb;
            sb.add<uint64_t>(0, 8, rs->identity());
            sb.add(23, 8, dg::GuestShaderBytecode{as_va, as_dxbc.size()});
            sb.add(24, 8, dg::GuestShaderBytecode{ms_va, ms_dxbc.size()});
            sb.add(2, 8, dg::GuestShaderBytecode{ps_va, ps_dxbc.size()});
            sb.add(15, 4, rts);
            sb.add<uint32_t>(16, 4, 45u);  // D24_UNORM_S8_UINT
            sb.finish();
            const uint64_t sd_va = ga.put(xb::GuestPipelineStateStreamDesc{
                sb.bytes.size(), ga.alloc(sb.bytes.data(), sb.bytes.size())});

            CHECK(device->CreatePipelineStateFromStream(sd_va, dg::IID_ID3D12PipelineState, com::OutPtr{out_slot}) ==
                  dg::kSOk);
            uint64_t pso_ptr = 0;
            CHECK(com::read_guest(out_slot, pso_ptr) && pso_ptr != 0);
            com::detail::Resolved resolved{};
            CHECK(com::detail::lookup_interface(pso_ptr, &resolved));
            if (resolved.object) {
                auto* st = static_cast<dg::PipelineState*>(resolved.object.get());
                CHECK(!st->resolved() && st->amplification());
                CHECK(st->unsupported_reason() == "amplification shaders");
                CHECK(st->dump_index() != dg::PipelineState::kNoDumpIndex);
                CHECK(dg::work_total(dg::Work::AmplificationPipelineStates) == amp0 + 1);
                resolved.object->release();
            }
        }

        device->flush_pipeline_dump();
    }

    const std::string manifest = read_text_file(dir / "manifest.json");
    CHECK(!manifest.empty());
    // Native stage entries: mesh, pixel, and amplification ("as").
    CHECK(manifest.find("\"code_identity\": \"" + id_hex(ms_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"mesh\"") != std::string::npos);
    CHECK(manifest.find("\"code_identity\": \"" + id_hex(ps_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"pixel\"") != std::string::npos);
    CHECK(manifest.find("\"code_identity\": \"" + id_hex(as_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"as\"") != std::string::npos);
    // Dumped files exist on disk.
    CHECK(std::filesystem::exists(dir / "dxil" / (id_hex(ms_id) + ".dxbc")));
    CHECK(std::filesystem::exists(dir / "dxil" / (id_hex(ps_id) + ".dxbc")));
    CHECK(std::filesystem::exists(dir / "dxil" / (id_hex(as_id) + ".dxbc")));
    CHECK(std::filesystem::exists(dir / "native" / (id_hex(as_code_id) + ".bin")));
    // Pipeline 0 (MS+PS): has "ms", "ps", "rtv_formats": [30, 10], "dsv_format": 40, no "as".
    CHECK(manifest.find("\"index\": 0, \"created\": 1, \"draws\": 0, \"ms\": {\"dxil_identity\": \"" +
                        id_hex(ms_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"rtv_formats\": [30, 10], \"dsv_format\": 40") != std::string::npos);
    // Pipeline 1 (AS+MS+PS): has "ms", "as", "ps", "rtv_formats": [42], "dsv_format": 45.
    CHECK(manifest.find("\"as\": {\"dxil_identity\": \"" + id_hex(as_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"native_code_identity\": \"" + id_hex(as_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"native_code_identity\": \"" + id_hex(ps_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"rtv_formats\": [42], \"dsv_format\": 45") != std::string::npos);

    std::filesystem::remove_all(dir, ec);
}

// 4. MS+PS and AS+MS+PS dumping WITH shader pack + reflection sidecar (resolved mesh PSO + draw tracking).
void test_mesh_and_as_dump_with_pack_and_reflection() {
    GuestArenaScope ga;
    CHECK(ga.ok);
    if (!ga.ok) {
        return;
    }

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "pg6_test_mesh_pso_dump_with_pack";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const Bytes ms_fssm = make_single_stage_fssm(0x48, 0x40404040u, 0xBF810000u);
    const Bytes ps_fssm = make_single_stage_fssm(0x30, 0x50505050u, 0xBF810000u, /*is_ps=*/true);
    const Bytes as_fssm = make_single_stage_fssm(0x60, 0x60606060u, 0xBF810000u);  // CS-slot AS
    const Bytes ms_dxbc = make_dxbc_container(13, 0x44u, ms_fssm);
    const Bytes ps_dxbc = make_dxbc_container(0, 0x55u, ps_fssm);
    const Bytes as_dxbc = make_dxbc_container(14, 0x66u, as_fssm);

    const uint64_t ms_va = ga.alloc(ms_dxbc.data(), ms_dxbc.size());
    const uint64_t ps_va = ga.alloc(ps_dxbc.data(), ps_dxbc.size());
    const uint64_t as_va = ga.alloc(as_dxbc.data(), as_dxbc.size());
    const uint64_t ms_id = dg::shader_identity(ms_dxbc.data(), ms_dxbc.size());
    const uint64_t ps_id = dg::shader_identity(ps_dxbc.data(), ps_dxbc.size());
    const uint64_t as_id = dg::shader_identity(as_dxbc.data(), as_dxbc.size());

    const uint32_t ms_code_words[2] = {0x40404040u, 0xBF810000u};
    const uint32_t ps_code_words[2] = {0x50505050u, 0xBF810000u};
    const uint32_t as_code_words[2] = {0x60606060u, 0xBF810000u};
    const uint64_t ms_code_id = dg::shader_identity(ms_code_words, sizeof(ms_code_words));
    const uint64_t ps_code_id = dg::shader_identity(ps_code_words, sizeof(ps_code_words));
    const uint64_t as_code_id = dg::shader_identity(as_code_words, sizeof(as_code_words));
    const uint64_t ms_key = bridge::mesh_compute_pack_key(ms_code_id);

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(ms_key, gpu::PackStage::Compute);
    pack->emplace(ps_code_id, gpu::PackStage::Fragment);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection mr{};
    mr.has_mesh_output = true;
    mr.mesh_output = bridge::MeshOutputLayout{64, 64, 8};
    refl->emplace(ms_key, mr);
    refl->emplace(ps_code_id, gpu::StageReflection{});

    {
        dg::DeviceOptions opts;
        opts.dump_dir = dir.string();
        opts.shader_pack = pack;
        opts.stage_reflection = refl;
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        device->initialize_guest_payload();

        auto rs_obj = std::make_unique<d3d::RootSignature>();
        CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
        auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                        dg::device_ref(device.get()), std::move(rs_obj));
        CHECK(rs);

        const uint64_t out_slot = ga.put<uint64_t>(0);
        dg::GuestGraphicsPipelineStateDesc g{};
        g.pRootSignature = rs->identity();
        g.NumRenderTargets = 2;
        g.RTVFormats[0] = 28;  // R8G8B8A8_UNORM
        g.RTVFormats[1] = 43;  // R32_SINT
        g.DSVFormat = 40;      // D32_FLOAT
        g.SampleMask = 0xFFFFFFFFu;
        g.SampleCount = 1;
        g.PS = {ps_va, ps_dxbc.size()};
        const dg::GuestShaderBytecode ms_bc{ms_va, ms_dxbc.size()};
        const dg::GuestShaderBytecode as_bc{as_va, as_dxbc.size()};

        // 4a. Resolved MS+PS pipeline: dump_index_ is set and duplicate creation deduplicates.
        CHECK(device->create_mesh_pso(g, ms_bc, /*amplification=*/false, dg::IID_ID3D12PipelineState,
                                      com::OutPtr{out_slot}) == dg::kSOk);
        uint64_t pso1_ptr = 0;
        CHECK(com::read_guest(out_slot, pso1_ptr) && pso1_ptr != 0);
        com::detail::Resolved res1{};
        CHECK(com::detail::lookup_interface(pso1_ptr, &res1));
        auto* st1 = static_cast<dg::PipelineState*>(res1.object.get());
        CHECK(st1->resolved() && st1->mesh() != nullptr);
        CHECK(st1->dump_index() == 0u);

        // Duplicate creation returns same dump_index and increments created counter to 2.
        CHECK(device->create_mesh_pso(g, ms_bc, /*amplification=*/false, dg::IID_ID3D12PipelineState,
                                      com::OutPtr{out_slot}) == dg::kSOk);
        uint64_t pso2_ptr = 0;
        CHECK(com::read_guest(out_slot, pso2_ptr) && pso2_ptr != 0);
        com::detail::Resolved res2{};
        CHECK(com::detail::lookup_interface(pso2_ptr, &res2));
        auto* st2 = static_cast<dg::PipelineState*>(res2.object.get());
        CHECK(st2->resolved() && st2->dump_index() == st1->dump_index());

        // Track draw count via CommandList::note_draw_for_dump() (using SetPipelineState + DrawInstanced).
        auto alloc = com::create_object<dg::CommandAllocator>(com::implements(dg::kID3D12CommandAllocator),
                                                              dg::device_ref(device.get()), 0u);
        auto list = com::create_object<dg::CommandList>(com::implements(dg::kID3D12GraphicsCommandList),
                                                        dg::device_ref(device.get()), 0u);
        CHECK(alloc && list);
        CHECK(list->Reset(dg::InterfaceArg<dg::ICommandAllocatorHost>::resolve(alloc->identity()),
                          dg::InterfaceArg<dg::IPipelineStateHost>::resolve(pso1_ptr)) == dg::kSOk);
        list->DrawInstanced(3, 1, 0, 0);
        CHECK(list->Close() == dg::kSOk);

        res1.object->release();
        res2.object->release();

        // 4b. AS+MS+PS with pack+reflection still dumps AS (CS-slot -> "as"), MS, PS before placeholder return.
        g.NumRenderTargets = 1;
        g.RTVFormats[0] = 12;  // R16G16B16A16_UINT
        g.DSVFormat = 20;      // D32_FLOAT_S8X24_UINT
        CHECK(device->create_mesh_pso(g, ms_bc, /*amplification=*/true, dg::IID_ID3D12PipelineState,
                                      com::OutPtr{out_slot}, as_bc) == dg::kSOk);
        uint64_t as_pso_ptr = 0;
        CHECK(com::read_guest(out_slot, as_pso_ptr) && as_pso_ptr != 0);
        com::detail::Resolved res_as{};
        CHECK(com::detail::lookup_interface(as_pso_ptr, &res_as));
        auto* st_as = static_cast<dg::PipelineState*>(res_as.object.get());
        CHECK(!st_as->resolved() && st_as->amplification());
        CHECK(st_as->dump_index() == 1u);
        res_as.object->release();

        device->flush_pipeline_dump();
    }

    const std::string manifest = read_text_file(dir / "manifest.json");
    CHECK(!manifest.empty());
    CHECK(manifest.find("\"index\": 0, \"created\": 2, \"draws\": 1, \"ms\": {\"dxil_identity\": \"" +
                        id_hex(ms_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"native_code_identity\": \"" + id_hex(ms_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"ps\": {\"dxil_identity\": \"" + id_hex(ps_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"rtv_formats\": [28, 43], \"dsv_format\": 40") != std::string::npos);
    CHECK(manifest.find("\"index\": 1, \"created\": 1, \"draws\": 0, \"ms\": {\"dxil_identity\": \"" +
                        id_hex(ms_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"as\": {\"dxil_identity\": \"" + id_hex(as_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"code_identity\": \"" + id_hex(as_code_id) + "\"") != std::string::npos);
    CHECK(manifest.find("\"stage\": \"as\"") != std::string::npos);
    CHECK(manifest.find("\"rtv_formats\": [12], \"dsv_format\": 20") != std::string::npos);

    std::filesystem::remove_all(dir, ec);
}

// 5. Two mesh PSOs from one DXIL mesh shader: the first resolves the container-embedded native stage, the
// second (created after the joined native stage carrying the container's digest is indexed) the joined one.
// Each keeps its own translation: its own mesh_output layout and its own compute pipeline. Under the shared
// DXIL identity both got the first PSO's compute pipeline, so the second one's draw read records of
// another layout (#3380).
void test_mesh_psos_sharing_a_dxil_mesh_shader_keep_their_translations() {
    GuestArenaScope ga;
    CHECK(ga.ok);
    if (!ga.ok) {
        return;
    }
    const Bytes ms_fssm = make_single_stage_fssm(0x48, 0x41414141u, 0xBF810000u);
    const Bytes ms_dxbc = make_dxbc_container(13, 0x47u, ms_fssm);
    const uint32_t embedded_words[2] = {0x41414141u, 0xBF810000u};
    const uint32_t joined_words[2] = {0x42424242u, 0xBF810000u};
    const uint64_t embedded_key = bridge::mesh_compute_pack_key(dg::shader_identity(embedded_words, sizeof(embedded_words)));
    const uint64_t joined_key = bridge::mesh_compute_pack_key(dg::shader_identity(joined_words, sizeof(joined_words)));
    Bytes joined_meta(152, 0);
    std::memset(joined_meta.data() + joined_meta.size() - 28, 0x47, 16);  // the container's HASH digest

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(embedded_key, gpu::PackStage::Compute);
    pack->emplace(joined_key, gpu::PackStage::Compute);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection embedded_refl{};
    embedded_refl.has_mesh_output = true;
    embedded_refl.mesh_output = bridge::MeshOutputLayout{64, 64, 8};
    gpu::StageReflection joined_refl = embedded_refl;
    joined_refl.mesh_output = bridge::MeshOutputLayout{128, 128, 12};
    refl->emplace(embedded_key, embedded_refl);
    refl->emplace(joined_key, joined_refl);

    dg::DeviceOptions opts;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    opts.sink = [](const uint8_t*, size_t) {};
    auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
    CHECK(device);
    device->initialize_guest_payload();
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                    dg::device_ref(device.get()), std::move(rs_obj));
    CHECK(rs);

    dg::GuestGraphicsPipelineStateDesc g{};
    g.pRootSignature = rs->identity();
    g.DSVFormat = 40;  // D32_FLOAT (depth-only mesh pass: no pixel shader)
    g.SampleMask = 0xFFFFFFFFu;
    g.SampleCount = 1;
    const dg::GuestShaderBytecode ms_bc{ga.alloc(ms_dxbc.data(), ms_dxbc.size()), ms_dxbc.size()};
    const uint64_t out_slot = ga.put<uint64_t>(0);
    const auto create = [&]() -> dg::PipelineState* {
        CHECK(device->create_mesh_pso(g, ms_bc, /*amplification=*/false, dg::IID_ID3D12PipelineState,
                                      com::OutPtr{out_slot}) == dg::kSOk);
        uint64_t ptr = 0;
        com::detail::Resolved res{};
        CHECK(com::read_guest(out_slot, ptr) && ptr != 0 && com::detail::lookup_interface(ptr, &res));
        return static_cast<dg::PipelineState*>(res.object.get());
    };
    const auto materialize = [&](dg::PipelineState* pso) {
        auto alloc = com::create_object<dg::CommandAllocator>(com::implements(dg::kID3D12CommandAllocator),
                                                              dg::device_ref(device.get()), 0u);
        auto list = com::create_object<dg::CommandList>(com::implements(dg::kID3D12GraphicsCommandList),
                                                        dg::device_ref(device.get()), 0u);
        CHECK(alloc && list);
        CHECK(list->Reset(dg::InterfaceArg<dg::ICommandAllocatorHost>::resolve(alloc->identity()),
                          dg::InterfaceArg<dg::IPipelineStateHost>::resolve(pso->identity())) == dg::kSOk);
        list->SetGraphicsRootSignature(dg::InterfaceArg<dg::IRootSignatureHost>::resolve(rs->identity()));
        list->DispatchMesh(1, 1, 1);
        CHECK(list->Close() == dg::kSOk);
    };

    dg::PipelineState* first = create();
    CHECK(first->resolved() && first->mesh() != nullptr && first->mesh()->output().max_vertices == 64);

    xb::NativeStage joined{};
    joined.code = {ga.alloc(joined_words, sizeof(joined_words)), sizeof(joined_words)};
    joined.metadata = {ga.alloc(joined_meta.data(), joined_meta.size()), joined_meta.size()};
    dg::Device::NativeStageRecord record{};
    CHECK(device->read_native_stage(joined, /*index=*/true, &record));

    dg::PipelineState* second = create();
    CHECK(second->resolved() && second->mesh() != nullptr && second->mesh()->output().max_vertices == 128);

    materialize(first);
    materialize(second);
    const bridge::ComputePipelineState* first_stage = first->mesh()->stage();
    const bridge::ComputePipelineState* second_stage = second->mesh()->stage();
    CHECK(first_stage != nullptr && second_stage != nullptr);
    if (first_stage != nullptr && second_stage != nullptr) {
        CHECK(first_stage->pipeline_id() != 0 && second_stage->pipeline_id() != 0);
        CHECK(first_stage->pipeline_id() != second_stage->pipeline_id());
    }
}

}  // namespace

int main() {
    test_stream_preserves_amplification_shader();
    test_embedded_native_amplification_stage();
    test_mesh_and_as_dump_without_pack();
    test_mesh_and_as_dump_with_pack_and_reflection();
    test_mesh_psos_sharing_a_dxil_mesh_shader_keep_their_translations();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_mesh_pso_dump: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_mesh_pso_dump: all checks passed\n");
    return 0;
}
