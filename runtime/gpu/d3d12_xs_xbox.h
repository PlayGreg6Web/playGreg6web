#pragma once

// Xbox-specific D3D12 device, queue and command-list slots on the startup and frame path (G27),
// on top of the G24 guest objects (d3d12_guest_objects.h / d3d12_guest_resources.h).
//
// Everything below was established by static analysis of game_scarlett_master.exe (local only;
// only slot indices, argument shapes, struct offsets, counts and public method names are
// recorded). "Confidence" is about the method's identity; the implemented contract only relies on
// the argument shapes and on how the caller uses the result, which were read at every call site.
//
// Inlined command-list accesses (the most important finding)
// -----------------------------------------------------------
// The title does not only talk to command lists through the vtable. Every hot method (draws,
// topology, stencil ref, root constants/tables, ...) has an inlined fast path guarded by
// `mov rcx,[list+18h]; cmp rcx,[list+28h]` (draws) or `cmp rcx,[list+30h]` (state/root): when
// there is room it writes PM4-like packets straight into the list's command buffer at
// [list+0x18] and never calls the vtable. The slow path is the vtable call. The fast-path-only
// fields are bytes list+0x140..0x143, dword tables at list+0x144 / list+0x344 (indexed by root
// slot) and byte list+0x548. With the cursor and limits at list+0x18/0x28/0x30 equal to zero the
// fast path is never taken, so a zero-filled guest payload of CommandList::kComPayloadSize bytes
// turns every call into a vtable call. The title's command-allocator slot 9 registers a callback
// that would hand out command-buffer memory; it is recorded and never called, so the cursor stays
// zero.
// One write is unconditional: before calling SetPipelineState (slot 25) with only `this`, the
// title copies 32 bytes from the PSO object (vmovaps [pso+0x10], [pso+0x20]) into the list at
// list+0x544 / list+0x554. Pipeline states therefore carry a 32-byte payload (kPipelineStateTag,
// own interface pointer) and SetPipelineState reads the staged copy (falling back to rdx for
// callers that pass the PSO). Only 278 PM4-style immediates exist in 220 functions in total;
// besides the command-list fast paths no other code builds command buffers. Resources, descriptor
// heaps and PSOs showed no other inlined field reads; the device byte at device+0x18 (= 1, G24)
// keeps 11 inlined descriptor writers on their API path.
//
// Device slots (Xbox order; public slots 0..43 are in d3d12_guest_objects.h)
// --------------------------------------------------------------------------
//  slot  sites  shape / result use                                   contract (confidence)
//   49    1    (0x11F, 1) behind a system-version check; ignored    S_OK no-op (low: feature toggle)
//   50    1    (callback, 0, callback) on the device-removed path  S_OK no-op (low)
//   55    1    (base PSO, n, overrides[n] of 0x14C bytes, riid, out) CreatePipelineStateWithOverrides
//              override = {u32 kind; desc}: kind 0 DEPTH_STENCIL_DESC, 1 RASTERIZER_DESC, 2 BLEND_DESC
//              (byte layouts match the public structs), kind 5 unknown (ignored, counted). The
//              result is read unconditionally: a pipeline state is always handed out. (high shape)
//              The bases are slot-57 pipelines (see "Console-native pipelines" below).
//   57    1    (desc, IID_ID3D12PipelineState, out): a console-native graphics pipeline
//              (GuestNativePipelineDesc below)  stages indexed, then E_NOTIMPL (default) or a
//                                                                 native PSO, unresolved (high shape)
//   61    1    (a, b); ignored                                     S_OK no-op (low)
//   62    1    (desc, 0, 0, riid, out); desc is D3D12_COMPUTE_PIPELINE_STATE_DESC (NodeMask 1, no
//              cached PSO, flags 0) with a DXIL compute shader (program kind 5) in every call;
//              failure frees the bytecode and returns false
//                                                                 CreateComputePipelineState (high)
//   67    1    (&desc, riid, out) from a PSO cache: a console-native compute pipeline (root
//              signature + {address, size} ranges like slot 57); failure falls back to slot 62
//                                                                 refused: E_NOTIMPL, *out = 0 (high)
//   70    2+   (RESOURCE_DESC, SRV desc + u64 GPU address at +0x28, CPU handle)
//   71    2    (RESOURCE_DESC, UAV desc + u64 GPU address at +0x28, CPU handle)
//              Views at a GPU address without a resource object (high shape). Buffer views are
//              resolved through the state bridge's VA map. Texture views (the RESOURCE_DESC gives
//              the texture: dimension, size, mips, format, an Xbox layout value 0x100..0x105) are
//              how the title makes textures from memory it filled itself (streamed into the GPU
//              window); the registry gets a null view and the slot gets image words with the
//              address (descriptor_words.h); no GPU texture exists for them yet.
//   74    1    (address from XMemVirtualAlloc+XMemMapPhysicalPages, pages, &handle); traps on
//              failure                                            page-pool registration: handle (low)
//   78    1    (output=0, interval us, period, flags=0); checked  SetFrameIntervalX-like (medium)
//   79    3    (type, offset us, 0, flags=0); traps on failure    ScheduleFrameEventX-like (medium)
//   80    3    (type, timeout ms, 0, flags, &token): (2, INFINITE, 0, 0, &in/out token),
//              (0, 0, 0, 2, &frame token) [traps on failure], (0, INFINITE, 0, 0, &tmp) [traps]
//                                                                 WaitFrameEventX-like (medium)
//   81    1    (previous token, 0x11100, &count (in: 6), entries of 0x38 bytes); entries read only
//              when S_OK and count != 0                           frame statistics: count = 0 (low)
//   86    1    ({SizeInBytes 0x2B0, pStream}, riid, out)          CreatePipelineState(stream) (high):
//              the stream uses the public subobject types and alignment (root signature, VS, PS,
//              DS, HS|AS, GS|MS, BLEND, SAMPLE_MASK, RASTERIZER, DEPTH_STENCIL1, SAMPLE_DESC,
//              INPUT_LAYOUT, PRIMITIVE_TOPOLOGY, RENDER_TARGET_FORMATS, DEPTH_STENCIL_FORMAT).
//  101    1    (state-object desc of type RAYTRACING_PIPELINE, riid ID3D12StateObject, out); the
//              caller handles failure                             CreateStateObject: E_NOTIMPL (high)
//  108    2    struct return, hidden result in rcx, this in rdx, (mask 1, count 1, descs, &info1);
//              the 16-byte result is used                          GetResourceAllocationInfo1 (high)
//  119    1    (buffer, 0x80, 0) in a device-removed callback      S_OK no-op (low)
//  132    1    (3) on the device-removed path                      S_OK no-op (low)
//  127, 133: G24 (resources). No device slot allocates slot 133's address: the title passes its
//  own memory. One helper takes the address of a memory block (or a resource's
//  GetGPUVirtualAddress) and, when it lies in a CPU window [C, C+S), translates it to the GPU
//  window [G, G+S). Both windows are XMemVirtualAlloc reservations of equal size made right after
//  D3D12ConfigureVirtualMemoryX; pages of a physical page pool (registered through slot 74) are
//  mapped into the CPU window through xmem and into the GPU window through queue slot 31. Other
//  addresses are passed unchanged (UMA: GPU address = CPU address). Device::register_gpu_alias
//  makes buffers at GPU-window addresses read their bytes from the CPU window; the device
//  subscribes to the window pairs the XMem layer recognises (os/xmem_windows.h, O27).
//
// Queue slots
// -----------
//  23 (0) / 24 () in a suspend/resume handler: SuspendX / ResumeX-like, S_OK (medium).
//  31 (range count, ranges, page-pool address, pool pages, 0) on a second queue: page-mapping
//     update of the GPU window (medium shape). Range = 0x18 bytes {u64 GPU-window address, u32
//     entry count, u64 entries}, entry = 12 bytes {u32 kind (1 map, 2 unmap), u32 pool page, u32
//     page count}; the same window pages are mapped into the CPU window through xmem. Applied
//     to the XMem GPU page table (os/xmem_windows.h, O27).
//  32 PresentX(plane count, planes, params) (high shape). Plane = GuestPresentPlaneX (0x48 bytes):
//     token (the slot-80 frame token), resource count, &resource pointer, source rects, ... Plane
//     0's first resource is the back buffer; also called with (0, 0, 0) during suspend.
//  35 ExecuteCommandLists(count, lists, frame token, flags = 3) (high shape). The token is the
//     slot-80 output of the current frame, 0 outside a frame.
//
// Frame model
// -----------
// The title's submission thread waits for the frame-origin event (slot 80, type 0, flags 2,
// timeout 0) when it starts a frame, executes the frame's lists with that token (queue 35),
// waits for the previous frame's token (slot 80 type 2) before presenting, presents the planes
// (queue 32) and clears its token. Here a frame event is a tick of a steady clock at the slot-78
// interval (default 16667 us, clamped to [1 ms, 100 ms]); tokens are tick numbers. A wait with a
// timeout blocks (condition variable, no spinning) until the next tick, which bounds the frame
// rate; a zero timeout returns the current tick at once (the title traps if it fails). Shutdown
// (Device::shutdown_frame_events) releases every waiter and makes later waits return at once.
// Present emits Present (and BeginFrame before the next submission, G24); before it, every plane's
// texture is drawn into the canvas by one fullscreen pass (Device::present), every frame, so titles
// that alternate back buffers show each one. Planes are composed bottom-up in Xbox GDK PresentX
// Z-order from plane 0 (base/primary plane, drawn opaque first) to planes[1..] (overlay planes,
// blended premultiplied alpha over plane 0), full screen: e.g. a 1080p scene / calibration base
// as plane 0 under a 4K Scaleform UI overlay as plane 1. Source rects are applied when non-full-
// surface in the color-managed compositor.
//
// Command-list slots (Xbox order, from the two context-owned lists and the pools)
// -------------------------------------------------------------------------------
//  0..27 public order (12/13/14 draws/dispatch, 20..24 IA/RS/OM state, 25 SetPipelineState
//  (staged), 26 ResourceBarrier, 27 ExecuteBundle). 28 BeginQuery (heap, type, index), 29 EndQuery,
//  30 ResolveQueryData (7 args), 31 SetPredication (inferred). 32..55 = public 28..51 (+4): 32
//  SetDescriptorHeaps (2 heaps), 33/34 root signatures, 35/36 tables, 37/38 constant, 39/40
//  constants, 41/42 CBV, 43/44 SRV, 45/46 UAV, 47 IASetIndexBuffer, 48 IASetVertexBuffers,
//  49 SOSetTargets, 50 OMSetRenderTargets, 51 ClearDepthStencilView, 52 ClearRenderTargetView,
//  53/54 ClearUnorderedAccessView, 55 DiscardResource. 56..58 debug markers (inferred), 61
//  ExecuteIndirect (signature, max count, args, offset, count buffer, count offset). 70 OMSetDepthBounds (two floats),
//  85 CopyTextureRegionX (pDst, DstX, DstY, DstZ, pSrc, pSrcBox, flags),
//  126 RSSetShadingRate (rate, combiners), 127 RSSetShadingRateImage (resource or 0).
//  Xbox-only, meaning not established, recorded without effect: 59, 60, 62 (4 args), 72 (5 args,
//  query related), 75 (1 arg), 86, 128 (&{1, value}), 129 (value, 1, 1), 131 (register-like
//  (offset, value, 0, mask): 0xC280/0x20000 per frame, 0xC3C0/0xC380 at creation), 132
//  ((value, 0, 0, mask)), 142 (value or -1), 101 ((2, 1) before and (2, 0) after a batch of three or
//  more render-target / depth-stencil clears; a bracket hint, every clear is recorded on its own).
//
// Console-native pipelines (slots 57 and 67)
// ------------------------------------------
// Established from the call sites and from the descriptors the running title passes (local
// observation; counts from one native boot of about 90 presents):
//  * Slot 57 is called from one pipeline-compile job: for every pipeline node registered under a
//    shader-program key it stores the root signature at the node's descriptor (+0x00), passes the
//    descriptor with IID_ID3D12PipelineState and keeps the result in a map by node key; a failure
//    leaves the node without a pipeline (no fallback). 25,450 calls, 45 root signatures.
//  * The descriptor (GuestNativePipelineDesc) is the root signature followed by eight
//    {address, size} ranges; everything after them was zero. Range 0 is a header record
//    (380..520 bytes, 5,666 distinct), range 1 per-pipeline metadata (80..340 bytes). The other
//    ranges come in pairs {code, metadata}: 2/3 the pixel stage, and exactly one of 4/5 or 6/7 the
//    stage that processes vertices (two hardware layouts; the header's u32 at +0x04 tells them
//    apart and agrees with the pair used in every call). The pixel pair is absent in 1,360 calls
//    (depth-only pipelines); a pipeline without the vertex pair was never seen.
//  * The code ranges are GPU machine code, not DXIL/DXBC: every one is 256-byte aligned (the GPU's
//    shader-address granularity) and contains the GPU's end-of-program instruction; there is no
//    container header. Distinct code: 8,838 vertex-stage blobs (320..44,096 bytes) and 9,991
//    pixel blobs (256..51,328 bytes), about 140 MB in all. The DXIL of the same programs exists
//    in the title's shader archive (the root signatures are built from it), but slot 57 never
//    receives it: the shader track's DXIL path does not apply to these pipelines.
//  * The header record and the metadata are a hardware register image (per-render-target blend
//    controls, write masks, export formats, ...), not the public state structs. It is not decoded
//    here, so no D3D12 description (blend/depth/raster/input layout/formats) is derived from it.
//  * Every slot-57 pipeline is graphics: the per-frame draw binds one (vertex 320 B + pixel 384 B
//    of code), slot 55 derives depth-stencil/blend variants from them, and no dispatch ever binds
//    one.
// The layer therefore creates a graphics pipeline state per call that carries a stable identity
// per stage (FNV-1a 64 over the stage's code bytes followed by its metadata bytes) and stays
// unresolved: binding it diagnoses, its draws are skipped (counted, described once). Slot 55 on
// such a base hands the base out (its overrides cannot be applied to an undecoded state; counted).
// Slot 67 has the same shape for compute (28-byte header, {code, metadata} ranges) and is refused,
// which makes the title fall back to slot 62 with the DXIL compute shader: 2,689 calls each, the
// two alternating; 2,436 distinct DXIL compute containers (568 bytes .. over 64 KiB). Slot 62
// creates ordinary compute pipeline states from them (the shader track's DXIL path applies).

// Native pipelines and their DXIL (G37)
// -------------------------------------
// How the title picks a graphics pipeline (static analysis, confirmed at run time):
//  * Every pipeline request goes through one function (0x142479760). It hashes the program and
//    state and asks the native-pipeline manager (global at 0x1475DDB90, created unconditionally at
//    startup) for a pipeline compiled earlier through slot 57, deriving state variants through slot
//    55. Only when that lookup finds nothing does it build a pipeline-state stream from the
//    program's DXIL stages and the public state structs and call slot 86.
//  * The compile job inserts a pipeline into the manager's map only when slot 57 succeeds. So when
//    slot 57 fails, every request falls back to slot 86. A real console does not fail these calls;
//    DeviceOptions::refuse_native_pipelines (on by default) fails them on purpose, the same answer
//    as for the native compute slot 67. One boot then created every requested graphics pipeline
//    from DXIL (50,472 slot-86 calls, 738 distinct containers: 229 vertex, 509 pixel) and slot 55
//    was never called. The per-frame pass carries its DXIL pair and its public state (input
//    layout, render-target and depth formats, rectangle-list topology).
//  * The containers are shader model 6.6 / DXIL 1.6 with clear signature, PSV0, SFI0, HASH and
//    PRIV parts. The DXIL part's program header is valid, but its bitcode offset points at a
//    trailer of under 16 bytes. The program body is a payload that starts with one fixed tag in
//    every container, has 6-8 bits/byte of entropy and is not LLVM bitcode or a common compression
//    format. The slot-62 compute containers are built the same way. The shader track cannot read
//    these as DXIL; this layer does not try to decode the payload.
//  * Join key: a stage's metadata range (slot 57) carries the 16-byte digest of the DXIL container's
//    HASH part for the same shader, at 0x14 + 0x40 * k (pixel stages: range 3; vertex stages of
//    layout A: range 5; no layout-B vertex stage has been seen joined yet). In one boot, 228 of 229
//    distinct DXIL vertex shaders and 470 of 509 pixel shaders joined (97% of the 100,928 stage
//    uses) against 18,829 indexed native stages. While refusing, slot 57 indexes its stages under
//    those positions, and graphics pipeline states record the native stage (identity, code-only
//    identity, sizes) that each of their DXIL stages joins to.

// Raytracing
// ----------
// CheckFeatureSupport(OPTIONS5) reports RaytracingTier NOT_SUPPORTED and CreateStateObject (101)
// fails with E_NOTIMPL; the one caller takes its failure path. Effects that need ray tracing
// (ray-traced reflections, shadows, global illumination) stay off; acceleration-structure builds
// and DispatchRays are never reached.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpu/d3d12_guest_structs.h"

namespace playgta6::gpu::d3d12_guest {
class Device;
}  // namespace playgta6::gpu::d3d12_guest

namespace playgta6::gpu::d3d12_guest::xbox {

// ---------------------------------------------------------------------------------------------
// Guest layouts
// ---------------------------------------------------------------------------------------------

// Pipeline-state payload tag ("PG6PSO01" little endian) and the command-list staging offsets.
inline constexpr uint64_t kPipelineStateTag = 0x31304F5350364750ull;
inline constexpr uint64_t kListStagedPipelineOffset = 0x544;  // from list base (16 + 16 bytes)
inline constexpr uint64_t kListFastPathCursorOffset = 0x18;   // must stay 0 (see above)

struct GuestPresentPlaneX {  // queue slot 32 plane (0x48 bytes)
    uint64_t Token;
    uint32_t ResourceCount;
    uint32_t pad0;
    uint64_t ppResources;   // guest ID3D12Resource* const*
    uint64_t pSrcRects;     // RECT per resource
    uint64_t pDestPlacement;
    uint32_t ColorSpace;
    uint32_t reserved[7];
};
static_assert(sizeof(GuestPresentPlaneX) == 0x48 && offsetof(GuestPresentPlaneX, ppResources) == 0x10 &&
              offsetof(GuestPresentPlaneX, ColorSpace) == 0x28);

// Standard DXGI_COLOR_SPACE_TYPE values passed in GuestPresentPlaneX::ColorSpace.
enum class PresentColorSpace : uint32_t {
    RgbFullG22NoneP709 = 0,     // Standard SDR sRGB / Rec.709 full range [0..255]
    RgbFullG10NoneP709 = 1,     // Linear Rec.709 / scRGB full range (typically FP16)
    RgbStudioG22NoneP709 = 2,   // SDR Rec.709 studio range [16..235]
    RgbStudioG22NoneP2020 = 3,  // Rec.2020 G22 studio range
    RgbFullG2084NoneP2020 = 12, // HDR10 ST.2084 PQ + Rec.2020 full range
    RgbStudioG2084NoneP2020 = 14, // HDR10 ST.2084 PQ + Rec.2020 studio range
    RgbFullG22NoneP2020 = 17,   // Rec.2020 G22 full range
};

// Transfer-function / gamut conversion applied when blitting a PresentX plane onto a direct
// non-sRGB SDR WebGPU canvas (bgra8unorm / rgba8unorm).
enum class PresentTransferMode : uint8_t {
    PassthroughSrgb = 0,       // Raw sRGB bytes -> direct non-sRGB SDR canvas
    LinearSdrToSrgb = 1,       // Linear Rec.709 [0, 1] -> IEC 61966-2-1 sRGB OETF
    LinearHdrToSrgb = 2,       // scRGB FP16 / R11G11B10F -> soft-knee roll-off + sRGB OETF
    Hdr10PqToSrgb = 3,         // ST.2084 PQ -> Rec.2020->Rec.709 -> soft-knee + sRGB OETF
    Hdr10StudioPqToSrgb = 4,   // Studio expand + ST.2084 PQ -> Rec.2020->Rec.709 -> sRGB OETF
    StudioSdrToSrgb = 5,       // Studio [16..235] expand -> full-range sRGB
    Rec2020G22ToSrgb = 6,      // G22 EOTF -> Rec.2020->Rec.709 -> sRGB OETF
    Rec2020StudioG22ToSrgb = 7,// Studio expand -> G22 EOTF -> Rec.2020->Rec.709 -> sRGB OETF
    Count = 8,
};

struct PresentRect {
    int32_t left = 0;
    int32_t top = 0;
    int32_t right = 0;
    int32_t bottom = 0;
};
static_assert(sizeof(PresentRect) == 16);

struct PresentPlaneColorPlan {
    uint8_t canvas_format = 0;       // Direct non-sRGB WebGPU canvas format (Bgra8Unorm / Rgba8Unorm, or 0)
    uint8_t sample_view_format = 0;  // Linear sibling for *_UNORM_SRGB (0 = texture's native format)
    PresentTransferMode transfer = PresentTransferMode::PassthroughSrgb;
    bool opaque_alpha = false;       // Force alpha = 1.0 (e.g. B8G8R8X8_* with undefined X channel)
    bool needs_color_compositor = false;
};

// Classifies a PresentX plane's DXGI format and ColorSpace into a direct non-sRGB SDR canvas
// composition plan (avoiding WebGPU/Dawn -srgb blit-fallback gamma crush and handling HDR10/scRGB).
PresentPlaneColorPlan classify_present_plane_color(uint32_t dxgi_format, uint32_t raw_color_space,
                                                   bool has_sub_rect = false, bool is_overlay_plane = false);

// Per-device cache of color-managed PresentX blit objects (owned by FramePacer so its lifetime
// matches Device without changing Device's header layout).
struct PresentColorBlitCache {
    struct CachedBindGroup {
        uint32_t group_id = 0;
        uint32_t texture_id = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t dxgi_format = 0;
    };
    mutable std::mutex mutex;
    uint32_t vs = 0;
    uint32_t vs_rect = 0;
    uint32_t group_layout = 0;
    uint32_t pipeline_layout = 0;
    uint32_t rect_group_layout = 0;
    uint32_t rect_pipeline_layout = 0;
    uint32_t sampler = 0;
    uint32_t rect_uniform_buf = 0;
    std::array<uint32_t, static_cast<size_t>(PresentTransferMode::Count) * 2> fs{};
    std::unordered_map<uint32_t, uint32_t> pipelines;       // key -> pipeline id
    std::unordered_map<uint64_t, CachedBindGroup> groups;   // (texture_id << 8 | view_fmt) -> bind group
    bool logged_color_profile = false;
};

struct GuestPipelineStateStreamDesc {  // D3D12_PIPELINE_STATE_STREAM_DESC
    uint64_t SizeInBytes;
    uint64_t pPipelineStateSubobjectStream;
};
static_assert(sizeof(GuestPipelineStateStreamDesc) == 16);

struct GuestResourceAllocationInfo1 {  // D3D12_RESOURCE_ALLOCATION_INFO1
    uint64_t Offset;
    uint64_t Alignment;
    uint64_t SizeInBytes;
};
static_assert(sizeof(GuestResourceAllocationInfo1) == 24);

// Device slot 55 override entry: u32 kind, then the description (BLEND_DESC is the largest).
inline constexpr uint32_t kPsoOverrideStride = 0x14C;
enum class PsoOverrideKind : uint32_t { DepthStencil = 0, Rasterizer = 1, Blend = 2 };

// Device slot 57 descriptor (see "Console-native pipelines"): the root signature, then eight
// {address, size} ranges; an absent range is {0, 0}.
inline constexpr size_t kNativeRangeCount = 8;
struct GuestNativeRange {
    uint64_t address;
    uint64_t size;
};
struct GuestNativePipelineDesc {
    uint64_t pRootSignature;
    GuestNativeRange ranges[kNativeRangeCount];
};
static_assert(sizeof(GuestNativePipelineDesc) == 0x88 && offsetof(GuestNativePipelineDesc, ranges) == 8);

enum class NativeRange : size_t {
    Header = 0,
    PipelineMetadata = 1,
    PixelCode = 2,
    PixelMetadata = 3,
    VertexCode = 4,       // vertex stage, layout A
    VertexMetadata = 5,
    VertexCodeAlt = 6,    // vertex stage, layout B
    VertexMetadataAlt = 7,
};
inline constexpr uint64_t kNativeCodeAlignment = 256;
inline constexpr uint64_t kMaxNativeRangeBytes = 4u << 20;

struct NativeStage {
    GuestNativeRange code{};
    GuestNativeRange metadata{};
    bool present() const { return code.size != 0; }
};

struct NativePipeline {
    uint64_t root_signature = 0;
    GuestNativeRange header{};
    GuestNativeRange metadata{};
    NativeStage vertex;
    NativeStage pixel;          // absent for depth-only pipelines
    bool vertex_alt = false;    // vertex stage in ranges 6/7 (layout B) instead of 4/5
};

// Candidate positions of the DXIL HASH digest (16 bytes) inside a stage's metadata range:
// kNativeDigestFirst + k * kNativeDigestStride (see "Native pipelines and their DXIL").
inline constexpr size_t kNativeDigestFirst = 0x14;
inline constexpr size_t kNativeDigestStride = 0x40;

// Checks the range layout (header and metadata present; exactly one vertex pair; pixel pair whole
// or absent; code 256-byte aligned; sizes bounded). The contents are not interpreted.
bool parse_native_pipeline(const GuestNativePipelineDesc& desc, NativePipeline* out, std::string* error);

// Device slot 67 descriptor (console-native compute pipeline): root signature followed by up to
// four {address, size} ranges:
//   - 4-range form (matching slot 57): header, pipeline metadata, compute code, compute metadata
//   - 3-range compact form: header, compute code, compute metadata (ranges[3] == {0, 0})
inline constexpr size_t kNativeComputeRangeCount = 4;
struct GuestNativeComputePipelineDesc {
    uint64_t pRootSignature;
    GuestNativeRange ranges[kNativeComputeRangeCount];
};
static_assert(sizeof(GuestNativeComputePipelineDesc) == 0x48 &&
              offsetof(GuestNativeComputePipelineDesc, ranges) == 8);

struct NativeComputePipeline {
    uint64_t root_signature = 0;
    GuestNativeRange header{};
    GuestNativeRange metadata{};  // per-pipeline metadata (empty in 3-range form)
    NativeStage compute;          // {code, metadata}
};

// Checks a slot-67 native compute descriptor (header present; compute code present and 256-byte
// aligned; sizes bounded). The contents are not interpreted.
bool parse_native_compute_pipeline(const GuestNativeComputePipelineDesc& desc, NativeComputePipeline* out,
                                   std::string* error);

// Rectangle lists. The title's pipeline-stream builder maps its topology enum through a table: the
// rectangle entry becomes primitive topology type 19 (0x13) in the PRIMITIVE_TOPOLOGY subobject,
// and command lists then set topology 17 (0x11), the GPU's DI_PT_RECTLIST primitive type (public
// gfx10 register definitions): three vertices per rectangle, the fourth corner implied. The
// per-frame full-screen pass draws one this way (DrawInstanced(3, 1), 59 in one boot; no indexed
// or multi-instance rectangle lists were seen). In the title's rectangles v1 is the right-angle
// corner, so the implied corner is v3 = v0 + v2 - v1. Pipeline states accept the type (as
// triangles, flagged). Non-indexed draws are expanded on the guest side without packet changes:
// at ExecuteCommandLists each rectangle's vertices, read from CPU-visible vertex buffers, become
// two triangles (v0 v1 v2, v2 v3 v0) in a runtime-owned buffer (v3 computed per per-vertex
// attribute in the input layout's format; integer formats wrap, normalized ones clamp). This is
// exact when the vertex shader is affine in its inputs (the hardware derives the corner from the
// shaded vertices). Indexed rectangle lists, GPU-only vertex buffers and formats without a
// corner rule are skipped and described.
inline constexpr uint32_t kTopologyTypeRect = 19;
inline constexpr uint32_t kTopologyRectList = 17;

// Device slots 70/71: the public view description followed by the buffer's GPU address.
inline constexpr uint64_t kViewAtAddressOffset = 0x28;

// Parsed resource geometry recorded for every Xbox Slot-70 (SRV at address) and Slot-71 (UAV at
// address) texture view, keyed by its GPU virtual address in a thread-safe lookup table.
struct AddressTextureViewInfo {
    uint64_t gpu_va = 0;
    uint32_t dxgi_format = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t d3d12_layout = 0;
    bool is_uav = false;
};

void record_address_texture_view(const AddressTextureViewInfo& info);
bool lookup_address_texture_view(uint64_t gpu_va, AddressTextureViewInfo* out);
size_t address_texture_view_count();
void clear_address_texture_views();

// ---------------------------------------------------------------------------------------------
// Pipeline-state streams (public D3D12_PIPELINE_STATE_SUBOBJECT_TYPE values and layout)
// ---------------------------------------------------------------------------------------------

enum class StreamPipelineKind { Graphics, Compute, Mesh };

struct StreamPipeline {
    StreamPipelineKind kind = StreamPipelineKind::Graphics;
    GuestGraphicsPipelineStateDesc graphics{};
    GuestComputePipelineStateDesc compute{};
    GuestShaderBytecode mesh{};                  // MS subobject (kind Mesh)
    GuestShaderBytecode amplification_shader{};  // AS subobject (kind Mesh, optional)
    bool amplification = false;                  // an AS subobject is present
    uint32_t subobjects = 0;
    uint32_t ignored_subobjects = 0;  // known types without an equivalent (view instancing, ...)
};

// Parses a subobject stream: each subobject starts pointer-aligned with a u32 type; its data
// follows at its natural alignment. Defaults follow D3D12 (sample mask ~0, one sample, DEPTH_
// STENCIL defaults with depth enabled). False + message on a malformed or unknown subobject.
bool parse_pipeline_stream(const uint8_t* bytes, size_t size, StreamPipeline* out, std::string* error);

// ---------------------------------------------------------------------------------------------
// Frame pacing
// ---------------------------------------------------------------------------------------------

// Process-wide totals of ID3D12Device::WaitFrameEventX (all devices): blocking waits, the time
// they spent blocked, and polls (timeout 0). Lets a per-frame timeline separate waiting for the
// frame event from the title's own work.
struct FrameWaitTotals {
    uint64_t waits = 0;
    uint64_t wait_us = 0;
    uint64_t polls = 0;
    uint64_t timeouts = 0;
};
FrameWaitTotals frame_wait_totals();
// Process-wide, on by default (boot option present_frame_waits): off, WaitFrameEventX(PRESENT, token)
// no longer waits for that token's present and takes the pacer tick instead.
void set_present_token_waits(bool on);

class FramePacer {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr uint32_t kDefaultIntervalUs = 16667;
    static constexpr uint32_t kMinIntervalUs = 1000;
    static constexpr uint32_t kMaxIntervalUs = 100000;

    FramePacer();
    // Frame-event interval (slot 78). `period` is recorded; its meaning is not established.
    void set_interval(uint32_t interval_us, uint32_t period);
    uint32_t interval_us() const;
    uint32_t period() const;
    // Current tick (>= 1).
    uint64_t current_frame() const;
    enum class WaitResult { Ok, Timeout, Shutdown };
    // Blocks until the tick after `after` has started, at most `timeout_ms` (0xFFFFFFFF: no
    // limit, which is still bounded by one interval). *frame = the tick reached (current one on
    // timeout or shutdown).
    WaitResult wait_after(uint64_t after, uint32_t timeout_ms, uint64_t* frame);
    // Frame event of `kind`: remembers the last tick each kind ended on. Ends on the next tick after
    // both now and that tick, so two waits of a kind never end on one tick; a kind more than one tick
    // behind ends at once on its overdue tick. Same timeout/result rules as wait_after.
    WaitResult wait_event(uint32_t kind, uint32_t timeout_ms, uint64_t* frame);
    uint64_t last_event_tick(uint32_t kind) const;
    void reset_event_ticks();
    void shutdown();
    bool is_shut_down() const;

    // Token lifecycle & self-wait protection (prevents WaitFrameEventX type 2 2.0 FPS / 500 ms stalls):
    // - Only tokens minted by ORIGIN waits (type 0) are eligible to block wait_present_token.
    // - Tracks the thread that calls PresentX so same-thread PRESENT waits never self-stall 500 ms.
    // - Applies adaptive backoff on consecutive unpresented cross-thread waits.
    void record_origin_token(uint64_t token);
    bool is_recent_origin_token(uint64_t token) const;
    void note_present_thread(std::thread::id id);
    bool is_present_thread(std::thread::id id) const;
    uint32_t present_wait_cap_ms(uint32_t max_cap_ms) const;
    void note_present_wait_result(bool satisfied);
    PresentColorBlitCache& present_color_cache() { return present_color_cache_; }

private:
    static constexpr uint32_t kKinds = 8;
    static constexpr size_t kRecentOriginTokens = 64;
    WaitResult wait_locked(std::unique_lock<std::mutex>& lock, uint64_t after, uint32_t timeout_ms, uint64_t* frame);
    uint64_t last_tick_[kKinds] = {};
    uint64_t frame_locked(Clock::time_point now) const;
    Clock::time_point start_of_locked(uint64_t frame) const;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    Clock::time_point origin_;
    uint64_t base_frame_ = 1;
    uint32_t interval_us_ = kDefaultIntervalUs;
    uint32_t period_ = 1;
    bool shutdown_ = false;
    std::array<uint64_t, kRecentOriginTokens> origin_tokens_{};
    size_t origin_token_cursor_ = 0;
    bool has_present_thread_ = false;
    std::thread::id present_thread_{};
    uint32_t consecutive_unpresented_waits_ = 0;
    PresentColorBlitCache present_color_cache_;
};

// ---------------------------------------------------------------------------------------------
// Xbox Scarlett 3D helpers (G84): fast clears & compression metadata, predication / conditional
// rendering, async compute fence sync, and per-command-list depth-bounds / VRS state tracking.
// ---------------------------------------------------------------------------------------------

// Fast-clear & DCC / CMASK / HTILE metadata tracking.
enum class FastClearKind : uint8_t {
    Color = 0,
    DepthStencil = 1,
    UnorderedAccessFloat = 2,
    UnorderedAccessUint = 3,
};

enum class CompressionMetaKind : uint8_t {
    None = 0,
    Cmask = 1,
    Dcc = 2,
    Htile = 3,
};

struct FastClearValue {
    FastClearKind kind = FastClearKind::Color;
    uint32_t dxgi_format = 0;
    float rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t uint_rgba[4] = {0, 0, 0, 0};
    float depth = 1.0f;
    uint8_t stencil = 0;
    uint32_t clear_flags = 0;  // D3D12_CLEAR_FLAG_DEPTH (1) | D3D12_CLEAR_FLAG_STENCIL (2)
    bool valid = false;
};

struct SurfaceCompressionMeta {
    uint64_t surface_key = 0;  // resource GPU VA or resource id
    uint64_t meta_va = 0;      // CMASK / DCC / HTILE metadata GPU VA (0 if implicit)
    uint64_t meta_bytes = 0;
    CompressionMetaKind meta_kind = CompressionMetaKind::None;
    FastClearValue clear_value{};
    bool fast_clear_active = false;
    uint64_t clear_generation = 0;
    uint64_t decompress_count = 0;
};

class FastClearRegistry {
public:
    struct Stats {
        uint64_t color_clears = 0;
        uint64_t depth_stencil_clears = 0;
        uint64_t uav_clears = 0;
        uint64_t decompresses = 0;
        uint64_t active_fast_clears = 0;
        uint64_t dcc_surfaces = 0;
        uint64_t cmask_surfaces = 0;
        uint64_t htile_surfaces = 0;
    };

    void register_surface_meta(uint64_t surface_key, CompressionMetaKind kind, uint64_t meta_va, uint64_t meta_bytes);
    void record_color_clear(uint64_t surface_key, uint32_t dxgi_format, const float rgba[4]);
    void record_depth_stencil_clear(uint64_t surface_key, uint32_t dxgi_format, uint32_t flags, float depth,
                                    uint8_t stencil);
    void record_uav_clear_float(uint64_t surface_key, const float rgba[4]);
    void record_uav_clear_uint(uint64_t surface_key, const uint32_t rgba[4]);
    // Simulates a DCC/CMASK/HTILE decompress (fast-clear eliminate). Returns true if a fast clear
    // was active on the surface.
    bool mark_decompressed(uint64_t surface_key);
    bool lookup(uint64_t surface_key, SurfaceCompressionMeta* out) const;
    bool erase(uint64_t surface_key);
    void clear();
    size_t size() const;
    Stats stats() const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, SurfaceCompressionMeta> surfaces_;
    uint64_t color_clears_ = 0;
    uint64_t depth_stencil_clears_ = 0;
    uint64_t uav_clears_ = 0;
    uint64_t decompresses_ = 0;
};

// Process-wide fast-clear / compression metadata registry (cleared in tests via clear()).
FastClearRegistry& fast_clear_registry();
bool parse_guest_clear_color(uint64_t color_va, float out_rgba[4]);
bool parse_guest_uav_clear_uint(uint64_t values_va, uint32_t out_rgba[4]);

// Predication / conditional rendering (D3D12_PREDICATION_OP).
enum class PredicationOp : uint32_t {
    EqualZero = 0,     // skip draws/dispatches when the 64-bit predicate value == 0
    NotEqualZero = 1,  // skip draws/dispatches when the 64-bit predicate value != 0
};

struct PredicationState {
    bool active = false;
    uint64_t buffer_va = 0;
    uint64_t aligned_offset = 0;
    PredicationOp op = PredicationOp::EqualZero;
    bool last_evaluated = false;
    bool last_skip_work = false;
    uint64_t last_value = 0;
};

class PredicationTracker {
public:
    static constexpr size_t kMaxScopeDepth = 16;

    struct Stats {
        uint64_t set_calls = 0;
        uint64_t clear_calls = 0;
        uint64_t invalid_calls = 0;
        uint64_t evaluations = 0;
        uint64_t work_skipped = 0;
        uint64_t work_passed = 0;
        uint64_t unreadable_reads = 0;
    };

    // Sets or clears (buffer_va == 0) predication. Returns false on unaligned offset or bad op.
    bool set(uint64_t buffer_va, uint64_t aligned_offset, uint32_t raw_op, std::string* error = nullptr);
    void reset();
    bool push_scope();
    bool pop_scope();
    size_t scope_depth() const { return scopes_.size(); }

    // Evaluates the active predicate using a caller-provided 64-bit reader. Fails safe (does not
    // skip) if the predicate address cannot be read.
    bool should_skip_work(const std::function<bool(uint64_t va, uint64_t* value)>& reader);
    // Evaluates the active predicate directly from guest memory (translating GPU alias windows via
    // `device` when non-null).
    bool should_skip_work_guest(const Device* device = nullptr);

    const PredicationState& state() const { return state_; }
    Stats stats() const { return stats_; }

private:
    PredicationState state_{};
    std::vector<PredicationState> scopes_;
    Stats stats_{};
};

// Async compute / Direct / Copy cross-queue fence synchronization helper.
enum class QueueKind : uint8_t {
    Direct = 0,
    Compute = 2,
    Copy = 3,
};

class AsyncComputeSync {
public:
    struct Stats {
        uint64_t signals_direct = 0;
        uint64_t signals_compute = 0;
        uint64_t signals_copy = 0;
        uint64_t waits_immediate = 0;
        uint64_t waits_deferred = 0;
        uint64_t waits_satisfied = 0;
        uint64_t cross_queue_syncs = 0;
        uint64_t wait_timeouts = 0;
        uint64_t self_waits_detected = 0;
    };

    // Records a GPU queue Signal(fence_id, value); returns how many pending waits became satisfied.
    size_t record_signal(uint64_t queue_id, QueueKind kind, uint64_t fence_id, uint64_t value);
    // Records a GPU queue Wait(fence_id, value); returns true if already satisfied, false if queued.
    bool record_wait(uint64_t queue_id, QueueKind kind, uint64_t fence_id, uint64_t value);
    // Non-spinning condition-variable wait until fence_id reaches value, shutdown, or timeout.
    bool wait_until_satisfied(uint64_t fence_id, uint64_t value, std::chrono::milliseconds timeout);
    // Returns true if `queue_id` would deadlock waiting on an unreached fence whose last signaller
    // is itself (or has no other signaller and is already waiting on itself).
    bool is_potential_self_wait(uint64_t queue_id, uint64_t fence_id, uint64_t value) const;
    uint64_t fence_value(uint64_t fence_id) const;
    size_t pending_wait_count(uint64_t fence_id = 0) const;
    void shutdown();
    void reset();
    Stats stats() const;

private:
    struct FenceState {
        uint64_t value = 0;
        uint64_t last_signaller_queue = 0;
        QueueKind last_signaller_kind = QueueKind::Direct;
        bool ever_signalled = false;
    };
    struct PendingWait {
        uint64_t order_seq = 0;
        uint64_t queue_id = 0;
        QueueKind queue_kind = QueueKind::Direct;
        uint64_t fence_id = 0;
        uint64_t value = 0;
    };

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool shutdown_ = false;
    uint64_t next_seq_ = 1;
    std::unordered_map<uint64_t, FenceState> fences_;
    std::deque<PendingWait> pending_waits_;
    Stats stats_{};
};

// Command-list Xbox 3D state (OMSetDepthBounds / RSSetShadingRate / RSSetShadingRateImage).
struct DepthBoundsState {
    float min_depth = 0.0f;
    float max_depth = 1.0f;
    bool set = false;
};

struct ShadingRateState {
    uint32_t base_rate = 0;          // D3D12_SHADING_RATE_1X1
    uint32_t combiners[2] = {0, 0};  // D3D12_SHADING_RATE_COMBINER_PASSTHROUGH
    uint64_t image_va = 0;           // ID3D12Resource* guest pointer (0 = cleared)
    bool rate_set = false;
    bool image_set = false;
};

bool is_valid_shading_rate(uint32_t rate);
bool is_valid_shading_rate_combiner(uint32_t combiner);
bool lookup_command_list_depth_bounds(uint64_t list_identity, DepthBoundsState* out);
bool lookup_command_list_shading_rate(uint64_t list_identity, ShadingRateState* out);
void clear_command_list_xbox_state();

// ---------------------------------------------------------------------------------------------
// Counters (Device::counter)
// ---------------------------------------------------------------------------------------------

enum class Counter : size_t {
    FrameWaits,
    FrameWaitTimeouts,
    PresentWaitsSatisfied,      // PRESENT waits (WaitFrameEventX type 2) that waited for the present
    PresentWaitsUnpresented,    // ... whose token was not presented within the cap (pacer fallback)
    FencePublishesByPresent,    // queue-signal values published once the next frame was presented
    FencePublishLagFrames,      // ... the presents they waited past the first (sum)
    FencePublishesByCap,        // ... published by the cap (no present in time)
    FencePublishesByWait,       // ... published early because a blocking wait needed them
    FrameIntervalChanges,
    FrameEventsScheduled,
    PresentsWithPlanes,
    PresentsWithoutPlanes,
    PresentPlanesDrawn,          // PresentX planes drawn into the canvas
    PresentPlanesNotDrawn,       // ... not drawn (no texture, not a filterable colour format, or
                                 // already the canvas through Device::set_back_buffer)
    ExecutesWithToken,
    IndirectSkipped,             // ExecuteIndirect not emitted (invalid arguments, unsupported signature)
    IndirectExecuted,            // ... emitted (draw / indexed draw / dispatch through the clamp pass)
    IndirectMeshSkipped,         // ... mesh dispatch signatures without an emulated mesh pipeline bound, skipped
    IndirectType105Skipped,      // ... Xbox type 105 signatures: skipped
    IndirectConstantExecuted,    // ... emitted with root-constant arguments (values written by a GPU pass)
    IndirectVertexIndexArgsSkipped,  // ... signatures changing vertex / index buffer views per command: skipped
                                     // (WebGPU cannot bind a buffer from a GPU address read on the GPU)
    IndirectRootViewArgsSkipped,     // ... signatures setting root CBV / SRV / UAV addresses per command: skipped
    RectListPipelineStates,      // topology type kTopologyTypeRect accepted
    RectListDrawsSkipped,        // draws with topology kTopologyRectList that were not expanded
    RectListDrawsExpanded,       // ... expanded into triangle lists
    DepthBoundsIgnored,
    ShadingRateIgnored,
    StreamPipelineStates,
    OverridePipelineStates,
    NativePipelineStates,        // slot 57
    NativePipelineStatesRejected,
    NativeOverridesIgnored,      // slot 55 override entries on a native base
    NativePipelineStatesRefused, // slot 57 with DeviceOptions::refuse_native_pipelines
    DxilStagesJoined,            // DXIL stage joined to an indexed native stage
    DxilStagesNotJoined,
    DxilStagesEmbeddedNative,    // DXIL stage running the native code its own container carries (G66)
    PlaceholderPipelineStates,
    MeshPipelineStates,          // G66: mesh pipelines emulated (mesh stage as compute + draw)
    UnknownOverrideKinds,
    ComputePipelineStatesX,      // slot 62 (DXIL)
    BlobPipelineStatesRefused,   // slot 67 (console-native compute)
    StateObjectsRefused,
    ViewsAtAddress,
    TextureViewsAtAddress,  // slot 70 / 71 texture views: no resource object, words only
    PagePools,
    PageMappingsApplied,
    PlacedDescriptorHeaps,  // descriptor heaps placed at a title address (CreateDescriptorHeap)
    Suspends,
    Resumes,
    FeatureToggles,
    XboxNoOps,
    // G84 Xbox 3D hardening counters:
    MultiPlanePresents,      // PresentX calls with plane_count > 1
    IndirectZeroCount,       // ExecuteIndirect calls with max_count == 0 (clean no-op)
    // WaitFrameEventX 2.0 FPS stall elimination & PresentX color-space fidelity counters:
    PresentWaitsSelfThread,       // PRESENT waits bypassed on the PresentX thread (avoided 500 ms self-stall)
    PresentWaitsNonOriginToken,   // PRESENT waits bypassed for non-ORIGIN / stale tokens
    PresentColorManagedPresents,  // PresentX calls composed via the color-space-accurate SDR/HDR pass
    Count
};

}  // namespace playgta6::gpu::d3d12_guest::xbox
