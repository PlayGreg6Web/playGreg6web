#include <algorithm>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "os/guest_heap.h"
#include "os/win32_loader.h"
#include "os/xasync_provider.h"
#include "gpu/ffx_upscale_bridge.h"
#include "os/xbox_middleware.h"
#include "os/xgameruntime.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_xbox_middleware.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;
using namespace playgta6::os::middleware;
using gdk::E_INVALIDARG_HR;
using gdk::E_POINTER_HR;
using gdk::S_OK_HR;

struct AsyncProbe {
    std::atomic<int> calls{0};
    std::atomic<Pg6HResult> status{0};
};

void async_probe_callback(Pg6XAsyncBlock* block) {
    auto* probe = static_cast<AsyncProbe*>(block->context);
    probe->status.store(pg6_gdk_xasync_get_status(block, 0));
    probe->calls.fetch_add(1);
}

Pg6XTaskQueueHandle make_manual_queue() {
    Pg6XTaskQueueHandle queue = nullptr;
    CHECK(gdk::XTaskQueueCreate(gdk::XTaskQueueDispatchMode::Manual,
                                gdk::XTaskQueueDispatchMode::Manual,
                                &queue) == S_OK_HR);
    return queue;
}

// ---------------------------------------------------------------------------
// 1. Registration & GetProcAddress across all 9 DLLs (98 symbols)
// ---------------------------------------------------------------------------

void test_registration_and_lookup() {
    const uint32_t count = pg6_xbox_middleware_register_all();
    CHECK(count == 98u);
    // Idempotent second call.
    CHECK(pg6_xbox_middleware_register_all() == 98u);

    struct DllSymbols {
        const char* dll;
        std::vector<const char*> symbols;
    };

    const std::vector<DllSymbols> expected = {
        {"libHttpClient.GDK.dll",
         {
             "HCCleanupAsync",
             "HCHttpCallCloseHandle",
             "HCHttpCallCreate",
             "HCHttpCallDuplicateHandle",
             "HCHttpCallGetRequestUrl",
             "HCHttpCallPerformAsync",
             "HCHttpCallRequestGetHeaderAtIndex",
             "HCHttpCallRequestGetNumHeaders",
             "HCHttpCallRequestGetRequestBodyBytes",
             "HCHttpCallRequestGetRetryAllowed",
             "HCHttpCallRequestGetRetryCacheId",
             "HCHttpCallRequestGetRetryDelay",
             "HCHttpCallRequestGetTimeout",
             "HCHttpCallRequestGetTimeoutWindow",
             "HCHttpCallRequestGetUrl",
             "HCHttpCallRequestSetHeader",
             "HCHttpCallRequestSetRequestBodyBytes",
             "HCHttpCallRequestSetRequestBodyString",
             "HCHttpCallRequestSetRetryAllowed",
             "HCHttpCallRequestSetRetryCacheId",
             "HCHttpCallRequestSetRetryDelay",
             "HCHttpCallRequestSetTimeout",
             "HCHttpCallRequestSetTimeoutWindow",
             "HCHttpCallRequestSetUrl",
             "HCHttpCallResponseGetHeader",
             "HCHttpCallResponseGetHeaderAtIndex",
             "HCHttpCallResponseGetNetworkErrorCode",
             "HCHttpCallResponseGetNumHeaders",
             "HCHttpCallResponseGetPlatformNetworkErrorMessage",
             "HCHttpCallResponseGetResponseBodyBytes",
             "HCHttpCallResponseGetResponseBodyBytesSize",
             "HCHttpCallResponseGetResponseString",
             "HCHttpCallResponseGetStatusCode",
             "HCHttpCallSetTracing",
             "HCInitialize",
             "HCSettingsGetTraceLevel",
             "HCTraceImplMessage",
             "HCTraceSetEtwEnabled",
         }},
        {"Bink2Scarlett.dll",
         {
             "BinkClose",
             "BinkDoFrame",
             "BinkDoFrameAsyncMulti",
             "BinkDoFrameAsyncWait",
             "BinkFreeGlobals",
             "BinkGetFrameBuffersInfo",
             "BinkGetKeyFrame",
             "BinkGetPlatformInfo",
             "BinkGoto",
             "BinkNextFrame",
             "BinkOpenWithOptions",
             "BinkPause",
             "BinkRegisterFrameBuffers",
             "BinkRequestStopAsyncThreadsMulti",
             "BinkSetMemory",
             "BinkSetOSFileCallbacks",
             "BinkSetSoundSystem",
             "BinkSetVolume",
             "BinkSetWillLoop",
             "BinkShouldSkip",
             "BinkStartAsyncThread",
             "BinkWait",
             "BinkWaitStopAsyncThreadsMulti",
         }},
        {"AcpHal.dll",
         {
             "AcpHalAllocateShapeContexts",
             "AcpHalCreate",
             "AcpHalReleaseShapeContexts",
             "ApuAlloc",
             "ApuCreateHeap",
             "ApuFree",
             "ApuIsVirtualAddressValid",
             "ApuMapApuAddress",
             "ApuMapVirtualAddress",
         }},
        {"xapu.dll",
         {
             "XApuConnect",
             "XApuDequeueResult",
             "XApuDisconnect",
             "XApuEnqueueCommand",
             "XApuGetResultCount",
         }},
        {"chad.dll",
         {
             "XDspActivate",
             "XDspConnectWithMaximumStreamLimit",
             "XDspDeactivate",
             "XDspDisconnect",
             "XDspSubmitCommand",
         }},
        {"amd_fidelityfx_loader_xbox.dll",
         {
             "ffxCreateContext",
             "ffxDestroyContext",
             "ffxDispatch",
             "ffxQuery",
         }},
        {"XboxBvhBuilder.dll",
         {
             "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
             "??1XboxBvhBuilder@@QEAA@XZ",
             "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
             "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
             "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
             "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
             "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
         }},
        {"MFPlat.DLL",
         {
             "MFCreateAttributes",
             "MFCreateMediaType",
             "MFCreateSourceResolver",
             "MFGetSystemTime",
             "MFShutdown",
             "MFStartup",
         }},
        {"MFReadWrite.dll",
         {
             "MFCreateSourceReaderFromMediaSource",
         }},
    };

    uint32_t total_checked = 0;
    for (const auto& entry : expected) {
        const win32::Handle hmod = win32::GetModuleHandleA(entry.dll);
        CHECK(hmod != 0);
        for (const char* sym : entry.symbols) {
            const win32::ProcAddress via_gpa = win32::GetProcAddressByName(hmod, sym);
            const win32::ProcAddress via_resolve = win32::resolve_import(entry.dll, sym);
            CHECK(via_gpa != 0);
            CHECK(via_gpa == via_resolve);
            ++total_checked;
        }
    }
    CHECK(total_checked == 98u);
}

// ---------------------------------------------------------------------------
// 2. libHttpClient.GDK.dll lifecycle
// ---------------------------------------------------------------------------

void test_libhttpclient() {
    CHECK(pg6_mw_hc_initialize(nullptr) == S_OK_HR);

    uint32_t trace_level = 99u;
    CHECK(pg6_mw_hc_settings_get_trace_level(&trace_level) == S_OK_HR);
    CHECK(trace_level == 0u);
    pg6_mw_hc_trace_set_etw_enabled(false);
    pg6_mw_hc_trace_impl_message("HTTP", 1u, "msg %d", 42);

    Pg6HCCallHandle call = nullptr;
    CHECK(pg6_mw_hc_http_call_create(&call) == S_OK_HR);
    CHECK(call != nullptr);

    // Duplicate handle reference counting.
    Pg6HCCallHandle dup = pg6_mw_hc_http_call_duplicate_handle(call);
    CHECK(dup == call);

    // URL + method.
    CHECK(pg6_mw_hc_http_call_request_set_url(call, "POST", "https://example.invalid/api/v1") ==
          S_OK_HR);
    const char* method = nullptr;
    const char* url = nullptr;
    CHECK(pg6_mw_hc_http_call_request_get_url(call, &method, &url) == S_OK_HR);
    CHECK(std::strcmp(method, "POST") == 0);
    CHECK(std::strcmp(url, "https://example.invalid/api/v1") == 0);

    const char* url_only = nullptr;
    CHECK(pg6_mw_hc_http_call_get_request_url(call, &url_only) == S_OK_HR);
    CHECK(std::strcmp(url_only, "https://example.invalid/api/v1") == 0);

    // Headers (including case-insensitive overwrite).
    CHECK(pg6_mw_hc_http_call_request_set_header(call, "Content-Type", "application/json", true) ==
          S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_header(call, "X-Test", "one", false) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_header(call, "x-test", "two", true) == S_OK_HR);

    uint32_t num_headers = 0;
    CHECK(pg6_mw_hc_http_call_request_get_num_headers(call, &num_headers) == S_OK_HR);
    CHECK(num_headers == 2u);

    const char* hdr_name = nullptr;
    const char* hdr_val = nullptr;
    CHECK(pg6_mw_hc_http_call_request_get_header_at_index(call, 1u, &hdr_name, &hdr_val) ==
          S_OK_HR);
    CHECK(std::strcmp(hdr_val, "two") == 0);
    CHECK(pg6_mw_hc_http_call_request_get_header_at_index(call, 2u, &hdr_name, &hdr_val) ==
          E_INVALIDARG_HR);

    // Request body string and bytes.
    CHECK(pg6_mw_hc_http_call_request_set_request_body_string(call, "{\"ok\":true}") == S_OK_HR);
    const uint8_t* body_ptr = nullptr;
    uint32_t body_len = 0;
    CHECK(pg6_mw_hc_http_call_request_get_request_body_bytes(call, &body_ptr, &body_len) ==
          S_OK_HR);
    CHECK(body_len == 11u);
    CHECK(body_ptr != nullptr && std::memcmp(body_ptr, "{\"ok\":true}", 11) == 0);

    // Retry and timeout configuration.
    CHECK(pg6_mw_hc_http_call_request_set_retry_allowed(call, false) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_retry_cache_id(call, 7u) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_retry_delay(call, 5u) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_timeout(call, 15u) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_request_set_timeout_window(call, 60u) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_set_tracing(call, false) == S_OK_HR);

    bool retry_allowed = true;
    uint32_t cache_id = 0, retry_delay = 0, timeout = 0, timeout_window = 0;
    CHECK(pg6_mw_hc_http_call_request_get_retry_allowed(call, &retry_allowed) == S_OK_HR);
    CHECK(!retry_allowed);
    CHECK(pg6_mw_hc_http_call_request_get_retry_cache_id(call, &cache_id) == S_OK_HR);
    CHECK(cache_id == 7u);
    CHECK(pg6_mw_hc_http_call_request_get_retry_delay(call, &retry_delay) == S_OK_HR);
    CHECK(retry_delay == 5u);
    CHECK(pg6_mw_hc_http_call_request_get_timeout(call, &timeout) == S_OK_HR);
    CHECK(timeout == 15u);
    CHECK(pg6_mw_hc_http_call_request_get_timeout_window(call, &timeout_window) == S_OK_HR);
    CHECK(timeout_window == 60u);

    // Offline PerformAsync completes cleanly through XTaskQueue without hanging.
    Pg6XTaskQueueHandle queue = make_manual_queue();
    AsyncProbe probe;
    Pg6XAsyncBlock async{};
    async.queue = queue;
    async.context = &probe;
    async.callback = &async_probe_callback;

    CHECK(pg6_mw_hc_http_call_perform_async(call, &async) == S_OK_HR);
    CHECK(pg6_gdk_xtask_queue_dispatch(queue, 1, 0) == 1);
    CHECK(probe.calls.load() == 1);
    CHECK(probe.status.load() == S_OK_HR);

    // Inspect offline response fields.
    uint32_t status_code = 200u;
    CHECK(pg6_mw_hc_http_call_response_get_status_code(call, &status_code) == S_OK_HR);
    CHECK(status_code == 0u);

    Pg6HResult net_err = S_OK_HR;
    uint32_t plat_err = 0u;
    CHECK(pg6_mw_hc_http_call_response_get_network_error_code(call, &net_err, &plat_err) ==
          S_OK_HR);
    CHECK(net_err == kMwOfflineHResult);
    CHECK(plat_err == kMwPlatformNetworkUnreachable);

    const char* err_msg = nullptr;
    CHECK(pg6_mw_hc_http_call_response_get_platform_network_error_message(call, &err_msg) ==
          S_OK_HR);
    CHECK(err_msg != nullptr && std::strlen(err_msg) > 0);

    const char* resp_str = nullptr;
    CHECK(pg6_mw_hc_http_call_response_get_response_string(call, &resp_str) == S_OK_HR);
    CHECK(resp_str != nullptr && resp_str[0] == '\0');

    size_t resp_size = 99u;
    CHECK(pg6_mw_hc_http_call_response_get_response_body_bytes_size(call, &resp_size) == S_OK_HR);
    CHECK(resp_size == 0u);

    uint8_t scratch[16]{};
    size_t resp_used = 99u;
    CHECK(pg6_mw_hc_http_call_response_get_response_body_bytes(
              call, sizeof(scratch), scratch, &resp_used) == S_OK_HR);
    CHECK(resp_used == 0u);

    uint32_t resp_hdrs = 99u;
    CHECK(pg6_mw_hc_http_call_response_get_num_headers(call, &resp_hdrs) == S_OK_HR);
    CHECK(resp_hdrs == 0u);

    const char* missing_hdr = reinterpret_cast<const char*>(1);
    CHECK(pg6_mw_hc_http_call_response_get_header(call, "Date", &missing_hdr) == S_OK_HR);
    CHECK(missing_hdr == nullptr);

    // Close both references; handle remains valid after first close and invalid after second.
    CHECK(pg6_mw_hc_http_call_close_handle(dup) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_response_get_status_code(call, &status_code) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_close_handle(call) == S_OK_HR);
    CHECK(pg6_mw_hc_http_call_close_handle(call) == E_INVALIDARG_HR);

    // CleanupAsync completes cleanly.
    AsyncProbe cleanup_probe;
    Pg6XAsyncBlock cleanup_async{};
    cleanup_async.queue = queue;
    cleanup_async.context = &cleanup_probe;
    cleanup_async.callback = &async_probe_callback;
    CHECK(pg6_mw_hc_cleanup_async(&cleanup_async) == S_OK_HR);
    CHECK(pg6_gdk_xtask_queue_dispatch(queue, 1, 0) == 1);
    CHECK(cleanup_probe.calls.load() == 1);
    CHECK(cleanup_probe.status.load() == S_OK_HR);

    pg6_gdk_xtask_queue_close_handle(queue);
}

// ---------------------------------------------------------------------------
// 3. Bink2Scarlett.dll lifecycle
// ---------------------------------------------------------------------------

void test_bink2() {
    pg6_mw_bink_set_memory(nullptr, nullptr);
    pg6_mw_bink_set_os_file_callbacks(nullptr);
    CHECK(pg6_mw_bink_set_sound_system(nullptr, 0) == 1);

    uint32_t threads[2] = {0u, 1u};
    CHECK(pg6_mw_bink_start_async_thread(0, nullptr) == 1);
    CHECK(pg6_mw_bink_start_async_thread(1, nullptr) == 1);

    // No decoder. A movie by name is refused (no handle); so is a memory image without a valid
    // Bink 2 header. The per-movie calls tolerate the null handle a title may still pass.
    Pg6BinkOptions opts{};
    opts.total_size = 123456u;
    uint64_t shim_opens_before = 0, shim_refused_before = 0;
    pg6_bink_shim_stats(&shim_opens_before, &shim_refused_before);
    CHECK(pg6_mw_bink_open_with_options("movies/intro.bk2", &opts, 0x10u) == nullptr);
    {
        // The boot report reads these: a file-name open reaches the shim and is counted as refused.
        uint64_t opens = 0, refused = 0;
        pg6_bink_shim_stats(&opens, &refused);
        CHECK(opens == shim_opens_before + 1);
        CHECK(refused == shim_refused_before + 1);
    }
    {
        // A4(c): the stream create is logged with path, flags and result.
        bool found = false;
        for (size_t i = 0;; ++i) {
            char path[300];
            uint32_t f = 0;
            int opened = 1;
            if (pg6_bink_open_log(i, path, sizeof(path), &f, &opened) == 0) {
                break;
            }
            if (std::strcmp(path, "movies/intro.bk2") == 0 && f == 0x10u && opened == 0) {
                found = true;
            }
        }
        CHECK(found);
        // A4(a): a null export lookup is counted and its name kept once.
        const uint64_t before = pg6_bink_lookup_null_count();
        pg6_bink_note_lookup_null("BinkNoSuchExport");
        pg6_bink_note_lookup_null("BinkNoSuchExport");
        CHECK(pg6_bink_lookup_null_count() == before + 2);
        int hits = 0;
        char nm[160];
        for (size_t i = 0; pg6_bink_lookup_null_name(i, nm, sizeof(nm)) != 0; ++i) {
            hits += std::strcmp(nm, "BinkNoSuchExport") == 0 ? 1 : 0;
        }
        CHECK(hits == 1);
    }
    static const uint8_t junk[64] = {'K', 'B', '1', 'j'};
    CHECK(pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(junk), nullptr, 0x04000000u) == nullptr);
    Pg6BinkFrameBuffers fb{};
    fb.total_frames = 7;
    pg6_mw_bink_get_frame_buffers_info(nullptr, &fb);
    CHECK(fb.total_frames == 0);
    CHECK(pg6_mw_bink_wait(nullptr) == 0);
    CHECK(pg6_mw_bink_do_frame(nullptr) == 0);
    pg6_mw_bink_next_frame(nullptr);
    pg6_mw_bink_close(nullptr);

    // A movie in memory (BINKFROMMEMORY) opens with its own header: 320x180, 3 frames at 10 fps.
    // It is not decoded; BinkWait paces it at the real frame rate.
    uint32_t header[16] = {};
    std::memcpy(header, "KB2j", 4);
    header[1] = 1000 - 8;  // file size - 8
    header[2] = 3;         // frames
    header[5] = 320;       // width
    header[6] = 180;       // height
    header[7] = 10;        // frame rate
    header[8] = 1;         // frame rate divisor
    Pg6HBink bink = pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(header), nullptr, 0x04000000u);
    CHECK(bink != nullptr);
    if (bink != nullptr) {
        CHECK(bink->width == 320u && bink->height == 180u && bink->frames == 3u);
        CHECK(bink->frame_rate == 10u && bink->frame_rate_div == 1u && bink->size == 1000u);
        CHECK(bink->frame_num == 1u);
        CHECK(pg6_mw_bink_wait(bink) == 0);  // frame 1 is due at once
        CHECK(pg6_mw_bink_do_frame(bink) == 0);
        pg6_mw_bink_set_will_loop(bink, 0);
        pg6_mw_bink_next_frame(bink);
        CHECK(bink->frame_num == 2u);
        std::this_thread::sleep_for(std::chrono::milliseconds(130));
        CHECK(pg6_mw_bink_wait(bink) == 0);  // frame 2 (due at 100 ms) is now ready
        // Pause blocks BinkWait and suppresses BinkNextFrame.
        CHECK(pg6_mw_bink_pause(bink, 1) == 1);
        CHECK(pg6_mw_bink_wait(bink) == 1);
        pg6_mw_bink_next_frame(bink);
        CHECK(bink->frame_num == 2u);  // no advance while paused
        CHECK(pg6_mw_bink_pause(bink, 0) == 0);
        pg6_mw_bink_next_frame(bink);
        CHECK(bink->frame_num == 3u);
        // Not looping: the movie ends at its last frame.
        pg6_mw_bink_next_frame(bink);
        CHECK(bink->frame_num == 3u && bink->finished == 1);
        pg6_mw_bink_close(bink);
    }

    // B4 bink_skip: the same movie opens at its last frame, BinkWait never holds it, and it ends
    // after one BinkNextFrame even when it loops.
    pg6_bink_set_skip(1);
    Pg6HBink skipped = pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(header), nullptr, 0x04000000u);
    pg6_bink_set_skip(0);
    CHECK(skipped != nullptr);
    if (skipped != nullptr) {
        CHECK(skipped->frames == 3u && skipped->frame_num == 3u);
        pg6_bink_set_skip(1);
        CHECK(pg6_mw_bink_wait(skipped) == 0);
        pg6_mw_bink_next_frame(skipped);  // will_loop is still 1
        CHECK(skipped->frame_num == 3u && skipped->finished == 1);
        pg6_bink_set_skip(0);
        pg6_mw_bink_close(skipped);
    }

    // Use a slow frame period (1/5 fps = 5 s/frame) to verify "not yet due" pacing and pause/goto
    // transitions without racing host sleep overshoot on loaded CI runners.
    uint32_t slow_header[16] = {};
    std::memcpy(slow_header, "KB2j", 4);
    slow_header[1] = 1000 - 8;
    slow_header[2] = 3;    // frames
    slow_header[5] = 320;  // width
    slow_header[6] = 180;  // height
    slow_header[7] = 1;    // frame rate
    slow_header[8] = 5;    // frame rate divisor -> 5 s per frame
    Pg6HBink slow = pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(slow_header), nullptr, 0x04000000u);
    CHECK(slow != nullptr);
    if (slow != nullptr) {
        CHECK(slow->frame_rate == 1u && slow->frame_rate_div == 5u && slow->frame_num == 1u);
        CHECK(pg6_mw_bink_wait(slow) == 0);  // frame 1 is due at once
        pg6_mw_bink_next_frame(slow);
        CHECK(slow->frame_num == 2u);
        CHECK(pg6_mw_bink_wait(slow) == 1);  // frame 2 is due 5 s after open
        pg6_mw_bink_goto(slow, 2u, 0);
        CHECK(slow->frame_num == 2u);
        CHECK(pg6_mw_bink_wait(slow) == 0);  // goto makes frame 2 due immediately
        CHECK(pg6_mw_bink_pause(slow, 1) == 1);
        CHECK(pg6_mw_bink_wait(slow) == 1);
        pg6_mw_bink_next_frame(slow);
        CHECK(slow->frame_num == 2u);  // no advance while paused
        CHECK(pg6_mw_bink_pause(slow, 0) == 0);
        CHECK(pg6_mw_bink_wait(slow) == 0);
        pg6_mw_bink_next_frame(slow);
        CHECK(slow->frame_num == 3u);
        CHECK(pg6_mw_bink_wait(slow) == 1);  // frame 3 is due 5 s later
        pg6_mw_bink_close(slow);
    }

    uint64_t platform_info = 0xDEADBEEFULL;
    CHECK(pg6_mw_bink_get_platform_info(0, &platform_info) == 1);
    CHECK(platform_info == 0u);

    CHECK(pg6_mw_bink_request_stop_async_threads_multi(threads, 2) == 1);
    CHECK(pg6_mw_bink_wait_stop_async_threads_multi(threads, 2) == 1);

    pg6_mw_bink_free_globals();
}

// ---------------------------------------------------------------------------
// 4. AcpHal / Apu / XApu / XDsp
// ---------------------------------------------------------------------------

void test_audio_apu_xapu_xdsp() {
    // AcpHal COM stub & shape contexts.
    void* acp_hal_raw = nullptr;
    CHECK(pg6_mw_acp_hal_create(&acp_hal_raw) == S_OK_HR);
    CHECK(acp_hal_raw != nullptr);
    auto* acp_com = static_cast<Pg6MwComObject*>(acp_hal_raw);
    CHECK(acp_com->vtbl->add_ref(acp_hal_raw) == 2u);
    CHECK(acp_com->vtbl->release(acp_hal_raw) == 1u);
    CHECK(acp_com->vtbl->release(acp_hal_raw) == 0u);

    // Shape contexts: six counts, then the call fills one pointer per kind with a zeroed array
    // (only kind 4, 64 bytes per context, is established). A kind of unknown size fails and
    // hands out nothing.
    struct ShapeContexts {
        uint32_t counts[6];
        uint64_t arrays[6];
    };
    ShapeContexts shape{};
    shape.counts[4] = 350;
    shape.arrays[0] = 0x1234;
    CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&shape) == S_OK_HR);
    CHECK(shape.arrays[0] == 0 && shape.arrays[1] == 0 && shape.arrays[5] == 0);
    CHECK(shape.arrays[4] != 0 && shape.arrays[4] % 256 == 0);
    const auto* contexts = static_cast<const uint8_t*>(playgta6::os::default_guest_heap().to_host(shape.arrays[4]));
    CHECK(contexts != nullptr);
    CHECK(std::all_of(contexts, contexts + 350 * 64, [](uint8_t v) { return v == 0; }));
    // R40: the XMA census reads the kind-4 contexts: fresh ones are untouched.
    Pg6XmaContextCensus xma = pg6_mw_xma_context_census();
    CHECK(xma.contexts == 350 && xma.touched == 0 && xma.input_valid == 0 && xma.output_pending == 0);
    {
        auto* writable = static_cast<uint8_t*>(playgta6::os::default_guest_heap().to_host(shape.arrays[4]));
        // Context 3: input buffer 0 valid (dword 0 bit 20), write offset == read offset (nothing decoded).
        const uint32_t queued = (1u << 20) | 12u;
        std::memcpy(writable + 3 * 64, &queued, 4);
        // Context 7: output write offset 2 (dword 0 bits 27-31), read offset 0 (dword 9 bits 0-4).
        const uint32_t decoded = 2u << 27;
        std::memcpy(writable + 7 * 64, &decoded, 4);
        // Context 9: set up (a buffer address) but neither valid nor pending.
        const uint32_t address = 0x1000;
        std::memcpy(writable + 9 * 64 + 0x1C, &address, 4);
    }
    xma = pg6_mw_xma_context_census();
    CHECK(xma.contexts == 350 && xma.touched == 3 && xma.input_valid == 1 && xma.output_pending == 1);
    CHECK(pg6_mw_acp_hal_release_shape_contexts() == S_OK_HR);
    xma = pg6_mw_xma_context_census();
    CHECK(xma.contexts == 0 && xma.touched == 0);
    ShapeContexts unknown{};
    unknown.counts[0] = 2;
    unknown.counts[4] = 1;
    CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&unknown) == playgta6::os::gdk::E_NOTIMPL_HR);
    CHECK(unknown.arrays[0] == 0 && unknown.arrays[4] == 0);
    CHECK(pg6_mw_acp_hal_allocate_shape_contexts(nullptr) == playgta6::os::gdk::E_INVALIDARG_HR);

    // ApuCreateHeap -> ApuAlloc -> validity/mapping -> ApuFree round-trip.
    CHECK(pg6_mw_apu_create_heap(4u * 1024u * 1024u, 2u * 1024u * 1024u) == S_OK_HR);

    void* virt_va = nullptr;
    Pg6ApuAddress phys = 0u;
    CHECK(pg6_mw_apu_alloc(&virt_va, &phys, 4096u, 256u, 0u) == S_OK_HR);
    CHECK(virt_va != nullptr);
    CHECK(phys != 0u);
    CHECK((reinterpret_cast<uintptr_t>(virt_va) % 256u) == 0u);
    CHECK((phys % 256u) == 0u);
    // The out-parameter holds a guest address (a guest heap block, O24); the other entry points
    // take host pointers, as the import bridge passes them.
    playgta6::os::GuestHeap& guest_heap = playgta6::os::default_guest_heap();
    CHECK(guest_heap.owns(reinterpret_cast<uintptr_t>(virt_va)));
    void* virt = guest_heap.to_host(reinterpret_cast<uintptr_t>(virt_va));

    // Memory is readable/writable and valid within range.
    std::memset(virt, 0x5A, 4096u);
    CHECK(pg6_mw_apu_is_virtual_address_valid(virt, 4096u) == 1);
    CHECK(pg6_mw_apu_is_virtual_address_valid(static_cast<uint8_t*>(virt) + 128u, 64u) == 1);
    CHECK(pg6_mw_apu_is_virtual_address_valid(virt, 8192u) == 0);

    // Bidirectional VA <-> APU address mapping with interior offsets.
    CHECK(pg6_mw_apu_map_virtual_address(virt) == phys);
    CHECK(pg6_mw_apu_map_virtual_address(static_cast<uint8_t*>(virt) + 64u) == phys + 64u);
    CHECK(pg6_mw_apu_map_apu_address(phys) == virt);
    CHECK(pg6_mw_apu_map_apu_address(phys + 64u) == static_cast<uint8_t*>(virt) + 64u);

    CHECK(pg6_mw_apu_free(virt) == S_OK_HR);
    CHECK(pg6_mw_apu_is_virtual_address_valid(virt, 16u) == 0);
    CHECK(pg6_mw_apu_map_apu_address(phys) == nullptr);
    CHECK(pg6_mw_apu_free(virt) == E_INVALIDARG_HR);
    CHECK(!guest_heap.owns(reinterpret_cast<uintptr_t>(virt_va)));  // released to the guest heap

    // Single-lock APU range mapping must reject cross-block spans and 32-bit wraparound.
    void* va1 = nullptr;
    void* va2 = nullptr;
    Pg6ApuAddress pa1 = 0u, pa2 = 0u;
    CHECK(pg6_mw_apu_alloc(&va1, &pa1, 4096u, 256u, 0u) == S_OK_HR);
    CHECK(pg6_mw_apu_alloc(&va2, &pa2, 4096u, 256u, 0u) == S_OK_HR);
    CHECK(pg6_mw_apu_map_apu_range(pa1, 4096u) != nullptr);
    CHECK(pg6_mw_apu_map_apu_range(pa1, 4097u) == nullptr);  // past end of block 1
    CHECK(pg6_mw_apu_map_apu_range(0xFFFFF800u, 0x1000u) == nullptr);  // 32-bit wrap
    CHECK(pg6_mw_apu_map_apu_range(pa1, 0u) == nullptr);
    CHECK(pg6_mw_apu_free(guest_heap.to_host(reinterpret_cast<uintptr_t>(va1))) == S_OK_HR);
    CHECK(pg6_mw_apu_free(guest_heap.to_host(reinterpret_cast<uintptr_t>(va2))) == S_OK_HR);

    // Shape-context release callback must run before the arrays are freed.
    {
        static int s_release_cb_hits = 0;
        s_release_cb_hits = 0;
        pg6_mw_set_xma_contexts_released_callback([]() { ++s_release_cb_hits; });
        struct ShapeReq {
            uint32_t counts[6]{};
            uint64_t arrays[6]{};
        } req{};
        req.counts[4] = 4;
        CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&req) == S_OK_HR);
        CHECK(req.arrays[4] != 0);
        CHECK(pg6_mw_acp_hal_release_shape_contexts() == S_OK_HR);
        CHECK(s_release_cb_hits == 1);
        pg6_mw_set_xma_contexts_released_callback(nullptr);
    }

    // XApu connect / enqueue / result count / dequeue / disconnect.
    Pg6XApuHandle xapu = nullptr;
    CHECK(pg6_mw_xapu_connect(nullptr, &xapu) == S_OK_HR);
    CHECK(xapu != nullptr);

    uint32_t count = 99u;
    CHECK(pg6_mw_xapu_get_result_count(xapu, &count) == S_OK_HR);
    CHECK(count == 0u);

    const uint32_t cmd_payload = 0x12345678u;
    CHECK(pg6_mw_xapu_enqueue_command(xapu, &cmd_payload, sizeof(cmd_payload)) == S_OK_HR);
    CHECK(pg6_mw_xapu_get_result_count(xapu, &count) == S_OK_HR);
    CHECK(count == 1u);

    uint32_t out_payload = 0u;
    uint32_t bytes_written = 0u;
    CHECK(pg6_mw_xapu_dequeue_result(xapu, &out_payload, sizeof(out_payload), &bytes_written) ==
          S_OK_HR);
    CHECK(bytes_written == sizeof(cmd_payload));
    CHECK(out_payload == cmd_payload);
    CHECK(pg6_mw_xapu_get_result_count(xapu, &count) == S_OK_HR);
    CHECK(count == 0u);
    CHECK(pg6_mw_xapu_dequeue_result(xapu, &out_payload, sizeof(out_payload), &bytes_written) ==
          kMwSFalseHResult);
    CHECK(pg6_mw_xapu_disconnect(xapu) == S_OK_HR);
    CHECK(pg6_mw_xapu_disconnect(xapu) == E_INVALIDARG_HR);

    // XDsp (chad.dll) connect / activate / submit / deactivate / disconnect.
    Pg6XDspHandle xdsp = nullptr;
    CHECK(pg6_mw_xdsp_connect_with_maximum_stream_limit(64u, &xdsp) == S_OK_HR);
    CHECK(xdsp != nullptr);
    CHECK(pg6_mw_xdsp_activate(xdsp) == S_OK_HR);
    CHECK(pg6_mw_xdsp_submit_command(xdsp, &cmd_payload, sizeof(cmd_payload)) == S_OK_HR);
    CHECK(pg6_mw_xdsp_deactivate(xdsp) == S_OK_HR);
    CHECK(pg6_mw_xdsp_disconnect(xdsp) == S_OK_HR);
    CHECK(pg6_mw_xdsp_activate(xdsp) == E_INVALIDARG_HR);
}

// ---------------------------------------------------------------------------
// 5. AMD FidelityFX + XboxBvhBuilder + MFPlat/MFReadWrite
// ---------------------------------------------------------------------------

void test_ffx_bvh_mf() {
    // amd_fidelityfx_loader_xbox.dll
    Pg6FfxContext ffx = nullptr;
    Pg6FfxApiHeader desc{};
    desc.type = 0x00010001ULL;
    CHECK(pg6_mw_ffx_create_context(&ffx, &desc, nullptr) == kFfxReturnOk);
    CHECK(ffx != nullptr);
    // Unknown query types fail and write nothing.
    CHECK(pg6_mw_ffx_query(&ffx, &desc) == kFfxReturnError);
    CHECK(pg6_mw_ffx_query(nullptr, &desc) == kFfxReturnError);
    // GetJitterPhaseCount: int(8 * (display / render)^2).
    {
        int32_t phases = -7;
        Pg6FfxQueryJitterPhaseCount query{};
        query.header.type = kFfxQueryUpscaleGetJitterPhaseCount;
        query.out_phase_count = &phases;
        const uint32_t widths[][3] = {{3840, 3840, 8}, {1920, 3840, 32}, {2560, 3840, 18}, {1280, 3840, 72}};
        for (const auto& w : widths) {
            query.render_width = w[0];
            query.display_width = w[1];
            CHECK(pg6_mw_ffx_query(&ffx, &query.header) == kFfxReturnOk);
            CHECK(phases == static_cast<int32_t>(w[2]));
        }
        query.render_width = 0;
        phases = -7;
        CHECK(pg6_mw_ffx_query(&ffx, &query.header) == kFfxReturnErrorParameter);
        CHECK(phases == -7);
        query.render_width = 1920;
        query.out_phase_count = nullptr;
        CHECK(pg6_mw_ffx_query(&ffx, &query.header) == kFfxReturnErrorParameter);
    }
    // Additional pure-function FidelityFX Upscale queries.
    {
        float ratio = -1.0f;
        playgta6::gpu::ffx_upscale::FfxQueryDescUpscaleGetUpscaleRatioFromQualityMode rq{};
        rq.header.type = playgta6::gpu::ffx_upscale::kQueryDescTypeGetUpscaleRatioFromQualityMode;
        rq.quality_mode = 1u;  // QUALITY = 1.5x
        rq.out_upscale_ratio = &ratio;
        CHECK(pg6_mw_ffx_query(&ffx, reinterpret_cast<Pg6FfxApiHeader*>(&rq.header)) == kFfxReturnOk);
        CHECK(ratio > 1.49f && ratio < 1.51f);

        uint32_t rw = 0, rh = 0;
        playgta6::gpu::ffx_upscale::FfxQueryDescUpscaleGetRenderResolutionFromQualityMode rrq{};
        rrq.header.type = playgta6::gpu::ffx_upscale::kQueryDescTypeGetRenderResolutionFromQualityMode;
        rrq.display_width = 1920;
        rrq.display_height = 1080;
        rrq.quality_mode = 1u;
        rrq.out_render_width = &rw;
        rrq.out_render_height = &rh;
        CHECK(pg6_mw_ffx_query(&ffx, reinterpret_cast<Pg6FfxApiHeader*>(&rrq.header)) == kFfxReturnOk);
        CHECK(rw == 1280u && rh == 720u);

        float jx = 99.0f, jy = 99.0f;
        playgta6::gpu::ffx_upscale::FfxQueryDescUpscaleGetJitterOffset jq{};
        jq.header.type = playgta6::gpu::ffx_upscale::kQueryDescTypeGetJitterOffset;
        jq.index = 0;
        jq.phase_count = 18;
        jq.out_x = &jx;
        jq.out_y = &jy;
        CHECK(pg6_mw_ffx_query(&ffx, reinterpret_cast<Pg6FfxApiHeader*>(&jq.header)) == kFfxReturnOk);
        CHECK(jx >= -0.5f && jx <= 0.5f && jy >= -0.5f && jy <= 0.5f);
    }
    CHECK(pg6_mw_ffx_dispatch(&ffx, &desc) == kFfxReturnOk);
    CHECK(pg6_mw_ffx_destroy_context(&ffx, nullptr) == kFfxReturnOk);
    CHECK(ffx == nullptr);
    CHECK(pg6_mw_ffx_dispatch(&ffx, &desc) == kFfxReturnErrorParameter);

    // XboxBvhBuilder.dll
    uint8_t builder_storage[64]{};
    CHECK(pg6_mw_bvh_builder_ctor(builder_storage, nullptr, true) == builder_storage);
    pg6_mw_bvh_builder_set_64bit_morton_codes(builder_storage, true);

    Pg6D3D12RaytracingPrebuildInfo prebuild{111u, 222u, 333u};
    pg6_mw_bvh_builder_get_prebuild_info(builder_storage, nullptr, nullptr, &prebuild);
    CHECK(prebuild.result_data_max_size_in_bytes == 256u);
    CHECK(prebuild.scratch_data_size_in_bytes == 256u);
    CHECK(prebuild.update_scratch_data_size_in_bytes == 256u);

    pg6_mw_bvh_builder_build_batched_2x(builder_storage, nullptr, 0u, nullptr);
    pg6_mw_bvh_builder_copy(builder_storage, nullptr, 0u, 0u, 0u);
    CHECK(pg6_mw_bvh_builder_rehydrate_batched_2x(builder_storage, nullptr, 0u, nullptr, nullptr) ==
          S_OK_HR);
    pg6_mw_bvh_builder_dtor(builder_storage);

    // MFPlat.DLL & MFReadWrite.dll
    CHECK(pg6_mw_mf_startup(0x00020070u, 0u) == S_OK_HR);
    const int64_t t0 = pg6_mw_mf_get_system_time();
    const int64_t t1 = pg6_mw_mf_get_system_time();
    CHECK(t0 > 0);
    CHECK(t1 >= t0);

    // The four object-creating imports fail cleanly (HARD_STOPS 7.4): null out pointer, E_NOTIMPL.
    const auto kENotImpl = gdk::E_NOTIMPL_HR;
    void* sentinel = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1234u));
    void* out = sentinel;
    CHECK(pg6_mw_mf_create_attributes(&out, 4u) == kENotImpl);
    CHECK(out == nullptr);
    CHECK(pg6_mw_mf_create_attributes(nullptr, 0u) == E_POINTER_HR);
    out = sentinel;
    CHECK(pg6_mw_mf_create_media_type(&out) == kENotImpl);
    CHECK(out == nullptr);
    CHECK(pg6_mw_mf_create_media_type(nullptr) == E_POINTER_HR);
    out = sentinel;
    CHECK(pg6_mw_mf_create_source_resolver(&out) == kENotImpl);
    CHECK(out == nullptr);
    CHECK(pg6_mw_mf_create_source_resolver(nullptr) == E_POINTER_HR);
    out = sentinel;
    CHECK(pg6_mw_mf_create_source_reader_from_media_source(nullptr, nullptr, &out) == kENotImpl);
    CHECK(out == nullptr);
    out = sentinel;
    CHECK(pg6_mw_mf_create_source_reader_from_media_source(sentinel, sentinel, &out) == kENotImpl);
    CHECK(out == nullptr);
    CHECK(pg6_mw_mf_create_source_reader_from_media_source(nullptr, nullptr, nullptr) == E_POINTER_HR);
    CHECK(pg6_mw_mf_shutdown() == S_OK_HR);
}

// ---------------------------------------------------------------------------
// 6. O50: APU heap reuse, O(log N) lookup stress, overflow & XMA census wrap
// ---------------------------------------------------------------------------

void test_apu_heap_reuse_and_lookup_stress() {
    CHECK(pg6_mw_apu_create_heap(32u * 1024u * 1024u, 16u * 1024u * 1024u) == S_OK_HR);
    playgta6::os::GuestHeap& guest_heap = playgta6::os::default_guest_heap();

    // Overflow & invalid argument guards.
    void* bad_va = nullptr;
    Pg6ApuAddress bad_phys = 0u;
    CHECK(pg6_mw_apu_alloc(nullptr, &bad_phys, 64u, 16u, 0u) == E_INVALIDARG_HR);
    CHECK(pg6_mw_apu_alloc(&bad_va, &bad_phys, 0u, 16u, 0u) == E_INVALIDARG_HR);
    CHECK(pg6_mw_apu_alloc(&bad_va, &bad_phys, 0xF5000000u, 16u, 0u) == gdk::E_OUTOFMEMORY_HR);
    CHECK(bad_va == nullptr && bad_phys == 0u);

    // Alignment edge cases: 0, 1, 7, 16, 17, 256, 4096, 65536, 131072 (capped at 64 KiB).
    const uint32_t test_aligns[] = {0u, 1u, 7u, 16u, 17u, 256u, 4096u, 65536u, 131072u};
    const uint32_t expected_aligns[] = {16u, 16u, 16u, 16u, 32u, 256u, 4096u, 65536u, 65536u};
    for (size_t i = 0; i < sizeof(test_aligns) / sizeof(test_aligns[0]); ++i) {
        void* va = nullptr;
        Pg6ApuAddress phys = 0u;
        CHECK(pg6_mw_apu_alloc(&va, &phys, 512u, test_aligns[i], 0u) == S_OK_HR);
        CHECK(va != nullptr && phys != 0u);
        CHECK((phys % expected_aligns[i]) == 0u);
        void* host = guest_heap.to_host(reinterpret_cast<uintptr_t>(va));
        CHECK(host != nullptr);
        CHECK(pg6_mw_apu_is_virtual_address_valid(host, 512u) == 1);
        // Huge span overflow guard: must not wrap around and report valid.
        CHECK(pg6_mw_apu_is_virtual_address_valid(host, 0xFFFFFFFFu) == 0);
        CHECK(pg6_mw_apu_free(host) == S_OK_HR);
    }

    // Sustained alloc/free churn: 400 rounds of 16 KiB allocations must reuse freed APU space
    // rather than monotonically exhausting the 32-bit APU address space.
    Pg6ApuAddress min_seen = 0xFFFFFFFFu;
    Pg6ApuAddress max_seen = 0u;
    for (uint32_t round = 0; round < 400u; ++round) {
        void* va = nullptr;
        Pg6ApuAddress phys = 0u;
        CHECK(pg6_mw_apu_alloc(&va, &phys, 16384u, 4096u, 0u) == S_OK_HR);
        min_seen = std::min(min_seen, phys);
        max_seen = std::max(max_seen, phys);
        void* host = guest_heap.to_host(reinterpret_cast<uintptr_t>(va));
        CHECK(pg6_mw_apu_map_apu_address(phys) == host);
        CHECK(pg6_mw_apu_map_virtual_address(host) == phys);
        CHECK(pg6_mw_apu_free(host) == S_OK_HR);
    }
    // Without reuse, 400 * 16 KiB = 6.4 MiB span; with reuse it collapses to a single slot!
    CHECK(max_seen - min_seen <= 65536u);

    // Coalescing test: allocate 3 contiguous blocks A, B, C; free A and C, then free B; then
    // allocate one combined block A+B+C and verify it reuses A's address!
    struct Slot {
        void* va = nullptr;
        void* host = nullptr;
        Pg6ApuAddress phys = 0u;
        uint32_t size = 0u;
    };
    Slot s[3]{};
    for (int i = 0; i < 3; ++i) {
        s[i].size = 4096u;
        CHECK(pg6_mw_apu_alloc(&s[i].va, &s[i].phys, s[i].size, 4096u, 0u) == S_OK_HR);
        s[i].host = guest_heap.to_host(reinterpret_cast<uintptr_t>(s[i].va));
    }
    const Pg6ApuAddress base_a = s[0].phys;
    // Keep a fourth sentinel block after C so tail retraction doesn't hide coalescing.
    Slot sentinel{};
    CHECK(pg6_mw_apu_alloc(&sentinel.va, &sentinel.phys, 4096u, 4096u, 0u) == S_OK_HR);
    sentinel.host = guest_heap.to_host(reinterpret_cast<uintptr_t>(sentinel.va));

    CHECK(pg6_mw_apu_free(s[0].host) == S_OK_HR);
    CHECK(pg6_mw_apu_free(s[2].host) == S_OK_HR);
    CHECK(pg6_mw_apu_free(s[1].host) == S_OK_HR);  // coalesces A + B + C into 12 KiB hole

    Slot merged{};
    CHECK(pg6_mw_apu_alloc(&merged.va, &merged.phys, 12288u, 4096u, 0u) == S_OK_HR);
    merged.host = guest_heap.to_host(reinterpret_cast<uintptr_t>(merged.va));
    CHECK(merged.phys == base_a);
    CHECK(pg6_mw_apu_free(merged.host) == S_OK_HR);
    CHECK(pg6_mw_apu_free(sentinel.host) == S_OK_HR);

    // O(log N) interior pointer/APU mapping accuracy across 160 unsorted allocations.
    std::vector<Slot> live;
    uint32_t prng = 0x9E3779B9u;
    auto next_rand = [&]() {
        prng ^= prng << 13u;
        prng ^= prng >> 17u;
        prng ^= prng << 5u;
        return prng;
    };
    for (uint32_t i = 0; i < 160u; ++i) {
        const uint32_t sz = 256u + (next_rand() % 4096u);
        const uint32_t al = 16u << (next_rand() % 6u);  // 16..512
        Slot sl{};
        sl.size = sz;
        CHECK(pg6_mw_apu_alloc(&sl.va, &sl.phys, sz, al, 0u) == S_OK_HR);
        sl.host = guest_heap.to_host(reinterpret_cast<uintptr_t>(sl.va));
        CHECK((sl.phys % al) == 0u);
        live.push_back(sl);
    }
    // Free every third block in scrambled order, then allocate replacements to mix address orders.
    for (size_t i = 0; i < live.size(); i += 3u) {
        CHECK(pg6_mw_apu_free(live[i].host) == S_OK_HR);
        live[i].host = nullptr;
    }
    live.erase(std::remove_if(live.begin(), live.end(), [](const Slot& x) { return x.host == nullptr; }),
               live.end());
    for (uint32_t i = 0; i < 40u; ++i) {
        Slot sl{};
        sl.size = 512u + (next_rand() % 1024u);
        CHECK(pg6_mw_apu_alloc(&sl.va, &sl.phys, sl.size, 64u, 0u) == S_OK_HR);
        sl.host = guest_heap.to_host(reinterpret_cast<uintptr_t>(sl.va));
        live.push_back(sl);
    }
    // Verify every live block's start, interior midpoint, and final byte map accurately.
    for (const auto& sl : live) {
        const uint32_t mid = sl.size / 2u;
        const uint32_t last = sl.size - 1u;
        auto* bytes = static_cast<uint8_t*>(sl.host);
        CHECK(pg6_mw_apu_map_apu_address(sl.phys) == bytes);
        CHECK(pg6_mw_apu_map_apu_address(sl.phys + mid) == bytes + mid);
        CHECK(pg6_mw_apu_map_apu_address(sl.phys + last) == bytes + last);
        CHECK(pg6_mw_apu_map_virtual_address(bytes) == sl.phys);
        CHECK(pg6_mw_apu_map_virtual_address(bytes + mid) == sl.phys + mid);
        CHECK(pg6_mw_apu_map_virtual_address(bytes + last) == sl.phys + last);
        CHECK(pg6_mw_apu_is_virtual_address_valid(bytes, sl.size) == 1);
        CHECK(pg6_mw_apu_is_virtual_address_valid(bytes + mid, sl.size - mid) == 1);
        CHECK(pg6_mw_apu_is_virtual_address_valid(bytes + mid, sl.size - mid + 1u) == 0);
    }
    for (const auto& sl : live) {
        CHECK(pg6_mw_apu_free(sl.host) == S_OK_HR);
    }
}

void test_xma_census_wrap_and_xapu_loopback_cap() {
    // Shape context count overflow guard.
    struct ShapeContexts {
        uint32_t counts[6];
        uint64_t arrays[6];
    };
    ShapeContexts huge{};
    huge.counts[4] = 0x10000000u;  // 0x10000000 * 64 = 16 GiB -> rejected cleanly
    CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&huge) == gdk::E_OUTOFMEMORY_HR);
    CHECK(huge.arrays[4] == 0u);

    // XMA context census modulo ring_blocks check.
    ShapeContexts shape{};
    shape.counts[4] = 4u;
    CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&shape) == S_OK_HR);
    auto* base = static_cast<uint8_t*>(playgta6::os::default_guest_heap().to_host(shape.arrays[4]));
    CHECK(base != nullptr);
    // Context 0: ring = 4, write = 6 (6 % 4 == 2), read = 2 (2 % 4 == 2) -> NOT pending.
    {
        const uint32_t d0 = (4u << 22) | (6u << 27);
        const uint32_t d9 = 2u;
        std::memcpy(base + 0 * 64, &d0, 4);
        std::memcpy(base + 0 * 64 + 0x24, &d9, 4);
    }
    // Context 1: ring = 4, write = 5 (5 % 4 == 1), read = 0 (0 % 4 == 0) -> pending.
    {
        const uint32_t d0 = (4u << 22) | (5u << 27);
        const uint32_t d9 = 0u;
        std::memcpy(base + 1 * 64, &d0, 4);
        std::memcpy(base + 1 * 64 + 0x24, &d9, 4);
    }
    // Context 2: ring = 0 (encodes 32), write = 31, read = 31 -> NOT pending.
    {
        const uint32_t d0 = (31u << 27);
        const uint32_t d9 = 31u;
        std::memcpy(base + 2 * 64, &d0, 4);
        std::memcpy(base + 2 * 64 + 0x24, &d9, 4);
    }
    const Pg6XmaContextCensus census = pg6_mw_xma_context_census();
    CHECK(census.contexts == 4u && census.touched == 3u && census.output_pending == 1u);
    CHECK(pg6_mw_acp_hal_release_shape_contexts() == S_OK_HR);

    // XApu loopback session bounded queue cap (4096 max, drops oldest).
    Pg6XApuHandle xapu = nullptr;
    CHECK(pg6_mw_xapu_connect(nullptr, &xapu) == S_OK_HR);
    for (uint32_t i = 0; i < 4200u; ++i) {
        CHECK(pg6_mw_xapu_enqueue_command(xapu, &i, sizeof(i)) == S_OK_HR);
    }
    uint32_t pending = 0u;
    CHECK(pg6_mw_xapu_get_result_count(xapu, &pending) == S_OK_HR);
    CHECK(pending == 4096u);
    uint32_t first_val = 0u;
    uint32_t written = 0u;
    CHECK(pg6_mw_xapu_dequeue_result(xapu, &first_val, sizeof(first_val), &written) == S_OK_HR);
    CHECK(written == sizeof(first_val) && first_val == (4200u - 4096u));
    CHECK(pg6_mw_xapu_disconnect(xapu) == S_OK_HR);
}

void test_bink_apu_xapu_concurrency_and_wrap() {
    // 1. Bink2 multi-movie steady-state flat live table, swap-and-pop close, pacing, and goto/loop.
    auto make_kb2_header = [](uint32_t w, uint32_t h, uint32_t frames, uint32_t fps) {
        std::vector<uint8_t> img(64u, 0u);
        img[0] = 'K';
        img[1] = 'B';
        img[2] = '2';
        img[3] = 'j';
        const uint32_t words[9] = {0u, 56u, frames, 1024u, 0u, w, h, fps, 1u};
        std::memcpy(img.data() + 4u, words + 1u, 8u * sizeof(uint32_t));
        return img;
    };
    const std::vector<uint8_t> hdr_a = make_kb2_header(3840u, 2160u, 10u, 60u);
    const std::vector<uint8_t> hdr_b = make_kb2_header(1920u, 1080u, 8u, 30u);
    constexpr uint32_t kBinkFromMemory = 0x04000000u;
    Pg6HBink a = pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(hdr_a.data()), nullptr, kBinkFromMemory);
    Pg6HBink b = pg6_mw_bink_open_with_options(reinterpret_cast<const char*>(hdr_b.data()), nullptr, kBinkFromMemory);
    CHECK(a != nullptr && b != nullptr);
    CHECK(a->width == 3840u && a->height == 2160u);
    CHECK(b->width == 1920u && b->height == 1080u);
    // Close first handle so swap-and-pop moves `b` to slot 0, then exercise `b` thoroughly.
    pg6_mw_bink_close(a);
    CHECK(pg6_mw_bink_do_frame(a) == 0);  // stale handle safely ignored
    for (uint32_t f = 1u; f <= 16u; ++f) {
        CHECK(pg6_mw_bink_do_frame(b) == 0);
        CHECK(b->frame_buffers.frame_num == ((b->frame_num - 1u) % 2u));
        pg6_mw_bink_next_frame(b);
    }
    CHECK(b->frame_num == 1u);  // 1 + 16 mod 8 wraps cleanly back to frame 1
    CHECK(pg6_mw_bink_pause(b, 1) == 1);
    CHECK(pg6_mw_bink_wait(b) == 1);
    CHECK(pg6_mw_bink_pause(b, 0) == 0);
    pg6_mw_bink_goto(b, 5u, 0);
    CHECK(b->frame_num == 5u);
    pg6_mw_bink_close(b);

    // 2. APU shared_mutex concurrent readers + writer stress test.
    auto& guest_heap = playgta6::os::default_guest_heap();
    struct Pinned {
        void* va = nullptr;
        void* host = nullptr;
        Pg6ApuAddress phys = 0u;
        uint32_t size = 0u;
    };
    Pinned pinned[4]{};
    for (int i = 0; i < 4; ++i) {
        pinned[i].size = 4096u;
        CHECK(pg6_mw_apu_alloc(&pinned[i].va, &pinned[i].phys, pinned[i].size, 256u, 0u) == S_OK_HR);
        pinned[i].host = guest_heap.to_host(reinterpret_cast<uintptr_t>(pinned[i].va));
        CHECK(pinned[i].host != nullptr);
    }
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reader_errors{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            while (!stop.load(std::memory_order_acquire)) {
                const auto& p = pinned[t];
                void* mapped = pg6_mw_apu_map_apu_range(p.phys + 128u, 512u);
                if (mapped != static_cast<uint8_t*>(p.host) + 128u) {
                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                }
                if (pg6_mw_apu_map_virtual_address(static_cast<uint8_t*>(p.host) + 64u) != p.phys + 64u) {
                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                }
                if (pg6_mw_apu_is_virtual_address_valid(p.host, p.size) != 1) {
                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (uint32_t iter = 0; iter < 200u; ++iter) {
        void* va = nullptr;
        Pg6ApuAddress phys = 0u;
        CHECK(pg6_mw_apu_alloc(&va, &phys, 1024u, 64u, 0u) == S_OK_HR);
        void* host = guest_heap.to_host(reinterpret_cast<uintptr_t>(va));
        CHECK(pg6_mw_apu_map_apu_range(phys, 1024u) == host);
        CHECK(pg6_mw_apu_free(host) == S_OK_HR);
    }
    stop.store(true, std::memory_order_release);
    for (auto& th : readers) {
        th.join();
    }
    CHECK(reader_errors.load() == 0u);
    for (int i = 0; i < 4; ++i) {
        CHECK(pg6_mw_apu_free(pinned[i].host) == S_OK_HR);
    }

    // 3. XApu loopback ring wrap-around with mixed inline (<= 128 B) and large (> 128 B) payloads.
    Pg6XApuHandle xapu = nullptr;
    CHECK(pg6_mw_xapu_connect(nullptr, &xapu) == S_OK_HR);
    std::vector<uint8_t> out_buf(512u, 0u);
    for (uint32_t iter = 0; iter < 600u; ++iter) {
        const uint32_t sz = (iter % 3u == 0u) ? 256u : ((iter % 3u == 1u) ? 64u : 128u);
        std::vector<uint8_t> payload(sz);
        for (uint32_t k = 0; k < sz; ++k) {
            payload[k] = static_cast<uint8_t>((iter * 13u + k * 7u) & 0xFFu);
        }
        CHECK(pg6_mw_xapu_enqueue_command(xapu, payload.data(), sz) == S_OK_HR);
        if (iter >= 10u) {
            const uint32_t expected_iter = iter - 10u;
            const uint32_t expected_sz = (expected_iter % 3u == 0u) ? 256u : ((expected_iter % 3u == 1u) ? 64u : 128u);
            uint32_t got = 0u;
            CHECK(pg6_mw_xapu_dequeue_result(xapu, out_buf.data(), static_cast<uint32_t>(out_buf.size()), &got) == S_OK_HR);
            CHECK(got == expected_sz);
            for (uint32_t k = 0; k < expected_sz; ++k) {
                CHECK(out_buf[k] == static_cast<uint8_t>((expected_iter * 13u + k * 7u) & 0xFFu));
            }
        }
    }
    uint32_t remaining = 0u;
    CHECK(pg6_mw_xapu_get_result_count(xapu, &remaining) == S_OK_HR);
    CHECK(remaining == 10u);
    CHECK(pg6_mw_xapu_disconnect(xapu) == S_OK_HR);

    // 4. Lock-free pg6_mw_xma_contexts seqlock consistency under concurrent shape context alloc/release.
    {
        struct ShapeContexts {
            uint32_t counts[6];
            uint64_t arrays[6];
        };
        std::atomic<bool> xma_stop{false};
        std::atomic<int> xma_ready{0};
        std::atomic<uint64_t> torn_reads{0};
        std::atomic<uint64_t> total_reads{0};
        std::vector<std::thread> xma_readers;
        for (int t = 0; t < 4; ++t) {
            xma_readers.emplace_back([&]() {
                xma_ready.fetch_add(1, std::memory_order_release);
                uint64_t local_reads = 0;
                while (!xma_stop.load(std::memory_order_acquire)) {
                    uint32_t n = 0xDEADBEEFu;
                    const uint64_t va = pg6_mw_xma_contexts(&n);
                    if (va == 0u) {
                        if (n != 0u) {
                            torn_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (n != 8u && n != 16u) {
                        torn_reads.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++local_reads;
                }
                total_reads.fetch_add(local_reads, std::memory_order_relaxed);
            });
        }
        while (xma_ready.load(std::memory_order_acquire) < 4) {
            std::this_thread::yield();
        }
        for (uint32_t iter = 0; iter < 150u; ++iter) {
            ShapeContexts shape{};
            shape.counts[4] = (iter & 1u) == 0u ? 8u : 16u;
            CHECK(pg6_mw_acp_hal_allocate_shape_contexts(&shape) == S_OK_HR);
            uint32_t n = 0;
            const uint64_t va = pg6_mw_xma_contexts(&n);
            CHECK(va == shape.arrays[4] && n == shape.counts[4]);
            CHECK(pg6_mw_acp_hal_release_shape_contexts() == S_OK_HR);
        }
        xma_stop.store(true, std::memory_order_release);
        for (auto& th : xma_readers) {
            th.join();
        }
        CHECK(torn_reads.load() == 0u);
        CHECK(total_reads.load() > 0u);
        uint32_t final_n = 99u;
        CHECK(pg6_mw_xma_contexts(&final_n) == 0u && final_n == 0u);
    }
}

}  // namespace

int main() {
    test_registration_and_lookup();
    test_libhttpclient();
    test_bink2();
    test_audio_apu_xapu_xdsp();
    test_ffx_bvh_mf();
    test_apu_heap_reuse_and_lookup_stress();
    test_xma_census_wrap_and_xapu_loopback_cap();
    test_bink_apu_xapu_concurrency_and_wrap();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_xbox_middleware FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("test_xbox_middleware PASSED (all 98 symbols verified).\n");
    return 0;
}
