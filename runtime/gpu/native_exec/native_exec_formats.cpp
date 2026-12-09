// Compile gate / budget globals, DXGI/WebGPU enum & format tables, and utility helpers.
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

// The host allocation tag (os/host_alloc_tags.h) of the allocations a packet's handling makes.
playgta6::os::HostAllocTag exec_alloc_tag(uint16_t op) {
    using playgta6::os::HostAllocTag;
    switch (static_cast<GpuOpcode>(op)) {
        case GpuOpcode::CreateShaderModule:
            return HostAllocTag::ExecShader;
        case GpuOpcode::CreateRenderPipeline:
        case GpuOpcode::CreateComputePipeline:
        case GpuOpcode::CreateRenderPipeline2:
        case GpuOpcode::CreateComputePipeline2:
            return HostAllocTag::ExecPipeline;
        case GpuOpcode::CreateBuffer:
        case GpuOpcode::WriteBuffer:
        case GpuOpcode::DestroyResource:
        case GpuOpcode::CreateTexture:
        case GpuOpcode::CreateTexture2:
        case GpuOpcode::WriteTexture:
        case GpuOpcode::CreateSampler:
        case GpuOpcode::CreateSampler2:
            return HostAllocTag::ExecResource;
        default:
            return HostAllocTag::ExecDispatch;
    }
}

// Shader-worker jobs plus async pipeline compiles handed out and not finished (compile_idle()). Signed: a
// late callback of a torn-down executor may land after the count was reset.
std::atomic<int64_t> g_compile_pending{0};

// Synchronous pipeline creations in progress (CreateRenderPipeline / CreateComputePipeline on the executor
// thread). With g_compile_pending they are the "compiles in flight" the host memory attribution measures
// the private-commit footprint of (os/host_memory.h).
// Compiles running now against the cap (compile_cap_model.h): shader jobs a worker has started, async pipelines
// Dawn is compiling (until their callback ran), replay builders and the synchronous creations. This is the number
// the parity guard reads (host_memory.compile.max_in_flight); a queued shader job costs no compile memory and is
// not in it (g_compile_pending, which compile_idle() reads, has them). Process-wide like g_compile_pending: a late
// callback of a torn-down executor must find it alive.
// The gate also tells the allocator's purge-delay governor (PG6_MI_PURGE=burst, os/host_alloc_purge.h) when
// compiles run: their Tint / DXC / Dawn temporaries are freed on threads that then go quiet.
PurgeAwareGate g_gate;
std::atomic<bool> g_shader_jobs_stop{false};  // a shader job waiting for a compile slot gives up when set
std::atomic<uint64_t> g_slot_timeouts{0};     // shader jobs that started past the cap (no slot freed in time)
std::atomic<uint32_t> g_huge_compiles_inflight{0};   // concurrent >=128 KiB WGSL async pipeline compiles (max 2)
std::atomic<uint32_t> g_giant_compiles_inflight{0};  // concurrent >=512 KiB WGSL async pipeline compiles (max 1)
// Slots are freed when the executor thread delivers a pipeline's callback (ProcessEvents).
CompileBudget g_budget;
std::atomic<uint64_t> g_budget_fixed_bytes{0};        // PG6_COMPILE_BUDGET_MB: 0 = the headroom rule
std::atomic<uint64_t> g_budget_min_bytes{~uint64_t{0}};  // the smallest budget a compile met
std::atomic<uint64_t> g_budget_waits{0};              // module compiles that had to wait for budget
std::atomic<uint64_t> g_budget_wait_ns{0};
std::atomic<uint64_t> g_budget_timeouts{0};           // ... and gave up waiting (started past the budget)
// A module compile waits this long for budget before it runs anyway: a leak must not stall shaders for good.
uint64_t compile_budget_now() {
    uint64_t priv = 0;
    playgta6::os::process_memory_bytes(&priv, nullptr, nullptr);
    const uint64_t fixed = g_budget_fixed_bytes.load(std::memory_order_relaxed);
    CompileBudgetPolicy p;
    p.fixed = fixed != 0;
    p.fixed_bytes = fixed;
    const uint64_t b = compile_budget_bytes(p, priv);
    uint64_t m = g_budget_min_bytes.load(std::memory_order_relaxed);
    while (b < m && !g_budget_min_bytes.compare_exchange_weak(m, b, std::memory_order_relaxed)) {
    }
    return b;
}
// Reserves `bytes` of the budget for a shader worker's module compile; false when the executor is going away.
bool acquire_compile_budget(uint64_t bytes) {
    auto now = [] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    };
    const uint64_t t0 = now();
    bool waited = false;
    while (!g_budget.try_reserve(bytes, compile_budget_now())) {
        if (g_shader_jobs_stop.load(std::memory_order_relaxed)) return false;
        if (!waited) {
            waited = true;
            g_budget_waits.fetch_add(1, std::memory_order_relaxed);
        }
        if (now() - t0 > kShaderBudgetWaitNs) {
            g_budget.reserve_forced(bytes);
            g_budget_timeouts.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (waited) g_budget_wait_ns.fetch_add(now() - t0, std::memory_order_relaxed);
    return true;
}
uint64_t compiles_in_flight() {
    const int64_t n = g_gate.inflight();
    return n > 0 ? static_cast<uint64_t>(n) : 0;
}
bool& shader_worker_tls() {
    thread_local bool v = false;
    return v;
}
uint64_t host_private_mb() {
    uint64_t priv = 0, ws = 0;
    return playgta6::os::process_memory_bytes(&priv, &ws, nullptr) ? priv >> 20 : 0;
}

std::string to_string(wgpu::StringView sv) {
    const std::string_view v = sv;
    return std::string(v);
}

const char* backend_name(wgpu::BackendType b) {
    switch (b) {
        case wgpu::BackendType::D3D12: return "d3d12";
        case wgpu::BackendType::D3D11: return "d3d11";
        case wgpu::BackendType::Vulkan: return "vulkan";
        case wgpu::BackendType::Metal: return "metal";
        case wgpu::BackendType::OpenGL: return "opengl";
        case wgpu::BackendType::OpenGLES: return "opengles";
        case wgpu::BackendType::Null: return "null";
        default: return "other";
    }
}

// Canvas formats (WgpuSwapchain isValidCanvasFormat): the stream may switch the swapchain to them
// directly (#709). Other formats need the worker's intermediate texture + blit (not yet).
// Codes: docs/gpu_commands.md "WebGPU enum codes".
bool canvas_format_for_code(uint8_t code, wgpu::TextureFormat* out) {
    switch (code) {
        case 22: *out = wgpu::TextureFormat::RGBA8Unorm; return true;
        case 27: *out = wgpu::TextureFormat::BGRA8Unorm; return true;
        case 40: *out = wgpu::TextureFormat::RGBA16Float; return true;
        default: return false;
    }
}

const char* format_name(wgpu::TextureFormat f) {
    switch (f) {
        case wgpu::TextureFormat::RGBA8Unorm: return "rgba8unorm";
        case wgpu::TextureFormat::BGRA8Unorm: return "bgra8unorm";
        case wgpu::TextureFormat::RGBA16Float: return "rgba16float";
        default: return "other";
    }
}

wgpu::TextureFormat wgpu_format(uint8_t code) {
    using F = wgpu::TextureFormat;
    static const F kT[kFormatCodeCount] = {
        F::Undefined, F::R8Unorm, F::R8Snorm, F::R8Uint, F::R8Sint, F::R16Unorm, F::R16Snorm, F::R16Uint,
        F::R16Sint, F::R16Float, F::RG8Unorm, F::RG8Snorm, F::RG8Uint, F::RG8Sint, F::R32Uint, F::R32Sint,
        F::R32Float, F::RG16Unorm, F::RG16Snorm, F::RG16Uint, F::RG16Sint, F::RG16Float, F::RGBA8Unorm,
        F::RGBA8UnormSrgb, F::RGBA8Snorm, F::RGBA8Uint, F::RGBA8Sint, F::BGRA8Unorm, F::BGRA8UnormSrgb,
        F::RGB9E5Ufloat, F::RGB10A2Uint, F::RGB10A2Unorm, F::RG11B10Ufloat, F::RG32Uint, F::RG32Sint,
        F::RG32Float, F::RGBA16Unorm, F::RGBA16Snorm, F::RGBA16Uint, F::RGBA16Sint, F::RGBA16Float,
        F::RGBA32Uint, F::RGBA32Sint, F::RGBA32Float, F::Stencil8, F::Depth16Unorm, F::Depth24Plus,
        F::Depth24PlusStencil8, F::Depth32Float, F::Depth32FloatStencil8, F::BC1RGBAUnorm,
        F::BC1RGBAUnormSrgb, F::BC2RGBAUnorm, F::BC2RGBAUnormSrgb, F::BC3RGBAUnorm, F::BC3RGBAUnormSrgb,
        F::BC4RUnorm, F::BC4RSnorm, F::BC5RGUnorm, F::BC5RGSnorm, F::BC6HRGBUfloat, F::BC6HRGBFloat,
        F::BC7RGBAUnorm, F::BC7RGBAUnormSrgb};
    return kT[code < kFormatCodeCount ? code : 0];
}

wgpu::VertexFormat wgpu_vertex_format(uint8_t code, uint32_t* bytes) {
    using V = wgpu::VertexFormat;
    struct E {
        V f;
        uint32_t b;
    };
    static const E kT[42] = {
        {V::Uint8, 0},      {V::Uint8, 1},      {V::Uint8x2, 2},    {V::Uint8x4, 4},    {V::Sint8, 1},
        {V::Sint8x2, 2},    {V::Sint8x4, 4},    {V::Unorm8, 1},     {V::Unorm8x2, 2},   {V::Unorm8x4, 4},
        {V::Snorm8, 1},     {V::Snorm8x2, 2},   {V::Snorm8x4, 4},   {V::Uint16, 2},     {V::Uint16x2, 4},
        {V::Uint16x4, 8},   {V::Sint16, 2},     {V::Sint16x2, 4},   {V::Sint16x4, 8},   {V::Unorm16, 2},
        {V::Unorm16x2, 4},  {V::Unorm16x4, 8},  {V::Snorm16, 2},    {V::Snorm16x2, 4},  {V::Snorm16x4, 8},
        {V::Float16, 2},    {V::Float16x2, 4},  {V::Float16x4, 8},  {V::Float32, 4},    {V::Float32x2, 8},
        {V::Float32x3, 12}, {V::Float32x4, 16}, {V::Uint32, 4},     {V::Uint32x2, 8},   {V::Uint32x3, 12},
        {V::Uint32x4, 16},  {V::Sint32, 4},     {V::Sint32x2, 8},   {V::Sint32x3, 12},  {V::Sint32x4, 16},
        {V::Unorm10_10_10_2, 4}, {V::Unorm8x4BGRA, 4}};
    if (code == 0 || code >= 42) {
        *bytes = 0;
        return V::Uint8;
    }
    *bytes = kT[code].b;
    return kT[code].f;
}

wgpu::BlendFactor wgpu_blend_factor(uint8_t c) {
    using B = wgpu::BlendFactor;
    static const B kT[17] = {B::Zero, B::One, B::Src, B::OneMinusSrc, B::SrcAlpha, B::OneMinusSrcAlpha, B::Dst,
                             B::OneMinusDst, B::DstAlpha, B::OneMinusDstAlpha, B::SrcAlphaSaturated, B::Constant,
                             B::OneMinusConstant, B::Src1, B::OneMinusSrc1, B::Src1Alpha, B::OneMinusSrc1Alpha};
    return c < 17 ? kT[c] : B::One;  // decodeBlendComponent: `|| 'one'`
}
wgpu::BlendOperation wgpu_blend_op(uint8_t c) {
    using O = wgpu::BlendOperation;
    static const O kT[5] = {O::Add, O::Subtract, O::ReverseSubtract, O::Min, O::Max};
    return c < 5 ? kT[c] : O::Add;
}
// COMPARE_FUNCTION_NAMES; 0 / out of range -> Undefined.
wgpu::CompareFunction wgpu_compare(uint8_t c) {
    using C = wgpu::CompareFunction;
    static const C kT[9] = {C::Undefined, C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual,
                            C::GreaterEqual, C::Always};
    return c < 9 ? kT[c] : C::Undefined;
}
wgpu::StencilOperation wgpu_stencil_op(uint8_t c) {
    using S = wgpu::StencilOperation;
    static const S kT[8] = {S::Keep, S::Zero, S::Replace, S::Invert, S::IncrementClamp, S::DecrementClamp,
                            S::IncrementWrap, S::DecrementWrap};
    return c < 8 ? kT[c] : S::Keep;
}
wgpu::PrimitiveTopology wgpu_topology(uint8_t c) {
    using T = wgpu::PrimitiveTopology;
    static const T kT[5] = {T::TriangleList, T::TriangleStrip, T::LineList, T::LineStrip, T::PointList};
    return c < 5 ? kT[c] : T::TriangleList;
}
wgpu::TextureViewDimension wgpu_view_dim(uint8_t c) {
    using D = wgpu::TextureViewDimension;
    static const D kT[7] = {D::Undefined, D::e1D, D::e2D, D::e2DArray, D::Cube, D::CubeArray, D::e3D};
    return c < 7 ? kT[c] : D::Undefined;
}
wgpu::AddressMode wgpu_address(uint32_t c) {
    using A = wgpu::AddressMode;
    return c == 1 ? A::Repeat : c == 2 ? A::MirrorRepeat : A::ClampToEdge;
}

// resolveStorageTextureFormat (built-in tables; texture_formats.js is not loaded in the replay page).
StorageResolution resolve_storage_format(uint8_t f, const DeviceFeatures& d) {
    StorageResolution r;
    if (!format_valid(f) || format_is_depth_or_stencil(f) || format_is_bc(f)) return r;
    switch (f) {
        case 22: case 24: case 25: case 26: case 38: case 39: case 40: case 14: case 15: case 16: case 33:
        case 34: case 35: case 41: case 42: case 43:
            r.storage_format = f;
            r.supported = true;
            return r;
        case 27:
            if (d.bgra8_storage) { r.storage_format = 27; r.supported = true; }
            return r;
        case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 13: case 17: case 18: case 19: case 20: case 21: case 30: case 31: case 32: case 36: case 37:
            if (d.tier1) { r.storage_format = f; r.supported = true; }
            return r;
        case 23:
            r.storage_format = 22; r.supported = true; r.linear_sibling = true;
            return r;
        case 28:
            if (d.bgra8_storage) { r.storage_format = 27; r.supported = true; r.linear_sibling = true; }
            return r;
        default: return r;
    }
}

bool render_attachment_supported(uint8_t f, const DeviceFeatures& d) {
    if (!format_valid(f) || format_is_bc(f)) return false;
    if (f == 29 || f == 2 || f == 11 || f == 24) return false;  // NON_RENDERABLE_CORE_FORMATS
    if (f == 32) return d.rg11b10_renderable;
    if (f == 5 || f == 6 || f == 17 || f == 18 || f == 36 || f == 37) return d.tier1;
    return true;
}

// isBlendableTextureFormat
bool blendable(uint8_t f, const DeviceFeatures& d) {
    if (!format_valid(f)) return false;
    if (format_is_integer(f) || format_is_depth_or_stencil(f) || format_is_bc(f)) return false;
    switch (f) {
        case 1: case 9: case 10: case 21: case 22: case 23: case 27: case 28: case 31: case 40: return true;
        default: break;
    }
    if (format_is_float32(f)) return d.float32_blendable;
    if (f == 32) return d.rg11b10_renderable;
    if (f == 5 || f == 6 || f == 17 || f == 18 || f == 36 || f == 37) return d.tier1;
    return false;
}

std::string NativeExecutor::Impl::json_escape(const std::string& s) {
    std::string o;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
        else if (static_cast<unsigned char>(ch) < 0x20) o += ' ';
        else o += ch;
    }
    return o;
}

uint64_t NativeExecutor::Impl::now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint32_t NativeExecutor::Impl::texel_bits(wgpu::TextureFormat f) {
    using F = wgpu::TextureFormat;
    switch (f) {
        case F::R8Unorm: case F::R8Snorm: case F::R8Uint: case F::R8Sint: case F::Stencil8:
            return 8;
        case F::R16Uint: case F::R16Sint: case F::R16Float: case F::R16Unorm: case F::R16Snorm: case F::RG8Unorm:
        case F::RG8Snorm: case F::RG8Uint: case F::RG8Sint: case F::Depth16Unorm:
            return 16;
        case F::RG32Float: case F::RG32Uint: case F::RG32Sint: case F::RGBA16Uint: case F::RGBA16Sint:
        case F::RGBA16Float: case F::RGBA16Unorm: case F::RGBA16Snorm: case F::Depth32FloatStencil8:
            return 64;
        case F::RGBA32Float: case F::RGBA32Uint: case F::RGBA32Sint:
            return 128;
        case F::BC1RGBAUnorm: case F::BC1RGBAUnormSrgb: case F::BC4RUnorm: case F::BC4RSnorm:
            return 4;
        case F::BC2RGBAUnorm: case F::BC2RGBAUnormSrgb: case F::BC3RGBAUnorm: case F::BC3RGBAUnormSrgb:
        case F::BC5RGUnorm: case F::BC5RGSnorm: case F::BC6HRGBUfloat: case F::BC6HRGBFloat: case F::BC7RGBAUnorm:
        case F::BC7RGBAUnormSrgb:
            return 8;
        default:
            return 32;
    }
}

uint64_t NativeExecutor::Impl::tex_bytes(const wgpu::Texture& t) {
    if (!t) return 0;
    return texture_storage_bytes(t.GetWidth(), t.GetHeight(), t.GetDepthOrArrayLayers(), t.GetMipLevelCount(),
                                 t.GetSampleCount(), texel_bits(t.GetFormat()),
                                 t.GetDimension() == wgpu::TextureDimension::e3D);
}

std::optional<uint8_t> NativeExecutor::Impl::format_code_by_name(const std::string& name) {
    for (uint8_t c = 1; c < kFormatCodeCount; ++c)
        if (name == format_info(c).name) return c;
    return std::nullopt;
}

const char* NativeExecutor::Impl::stage_name_of(uint32_t stage) {
    return stage == 0 ? "vertex" : stage == 1 ? "fragment" : stage == 2 ? "compute" : "";
}

int NativeExecutor::Impl::stage_slot(std::string_view stage) { return stage == "vertex" ? 0 : stage == "fragment" ? 1 : 2; }

std::string NativeExecutor::Impl::hash_hex(uint64_t h) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%016llx", static_cast<unsigned long long>(h));
    return b;
}

// Same format up to sRGB-ness (copyTextureToTexture's copy-compatibility).
bool NativeExecutor::Impl::copy_compatible_formats(uint8_t a, uint8_t b) {
    if (a == b) return true;
    std::string x = format_info(a).name, y = format_info(b).name;
    for (std::string* f : {&x, &y}) {
        const size_t k = f->find("-srgb");
        if (k != std::string::npos) f->erase(k, 5);
    }
    return x == y;
}

bool compile_idle() noexcept { return g_compile_pending.load(std::memory_order_relaxed) <= 0; }

}  // namespace playgta6::gpu::native_exec
