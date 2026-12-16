cmake_minimum_required(VERSION 3.24)
project(playgta6_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Guest faults are C++ exceptions thrown through lifted code and the extern "C" guest helpers
# (__playgta6_indirect_call). MSVC's default /EHsc assumes extern "C" functions never throw, so
# once such a call is not inlined the unwind actions around it (BoundaryScope) are dropped and a
# fault leaves stale per-thread state. /EHs: extern "C" functions may throw.
if(MSVC)
    string(REPLACE "/EHsc" "/EHs" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

# AddressSanitizer build of the whole native tree (runtime unit tests, the executor and its WARP suites).
# MSVC: /fsanitize=address with the dynamic ASan runtime (run from a VS developer shell so
# clang_rt.asan_dynamic-x86_64.dll is on PATH; the "C++ AddressSanitizer" VS component must be
# installed). Use RelWithDebInfo (no /RTC1, /INCREMENTAL, or /ZI). mimalloc is switched off: it
# replaces operator new / delete, which ASan must own to see heap overflows and use-after-free.
# The container annotations are off because the prebuilt Dawn static libs are not instrumented
# (MSVC would reject the mix with LNK2038). docs/RUNTIME_ASAN.md has the rerun recipe and suppressions.
option(PLAYGTA6_ASAN "Build with AddressSanitizer (MSVC /fsanitize=address, GCC/Clang -fsanitize=address); disables mimalloc" OFF)
if(PLAYGTA6_ASAN)
    if(EMSCRIPTEN)
        message(FATAL_ERROR "PLAYGTA6_ASAN: native builds only")
    endif()
    set(PLAYGTA6_MIMALLOC OFF CACHE BOOL "" FORCE)
    if(MSVC)
        add_compile_options(/fsanitize=address /Zi)
        add_compile_definitions(_DISABLE_VECTOR_ANNOTATION _DISABLE_STRING_ANNOTATION _DISABLE_OPTIONAL_ANNOTATION)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address)
    endif()
endif()

add_library(playgta6_core STATIC
    os/os_shim.cpp
    os/vmem.cpp
    os/process_memory.cpp
    os/host_memory.cpp
    os/vmem_backing.cpp
    os/threading.cpp
    os/thread_name.cpp
    os/thread_state_table.cpp
    os/game_input.cpp
    os/httpfs_block_cache.cpp
    os/httpfs_mailbox.cpp
    os/httpfs_pgim_reader.cpp
    os/win32_kernel.cpp
    os/win32_sync.cpp
    os/win32_compat_file.cpp
    os/win32_compat_sys.cpp
    os/host_sleep.cpp
    os/io_timeline.cpp
    os/win32_compat_text.cpp
    os/win32_compat_misc.cpp
    os/win32_rtl.cpp
    os/win32_rtl_text.cpp
    os/win32_rtl_file.cpp
    os/xgameruntime.cpp
    os/xasync_provider.cpp
    os/xbox_offline.cpp
    os/xbox_scarlett.cpp
    os/dstorage_pipeline.cpp
    os/xbox_middleware.cpp
    os/win32_loader.cpp
    os/guest_heap.cpp
    os/ucrt_bridge.cpp
    os/crt_guest.cpp
    os/ucrt_ext.cpp
    os/crt_format.cpp
    os/crt_scan.cpp
    os/shim_exports.cpp
    os/image_loader.cpp
    os/winsock_ordinals.cpp
    os/host_marshallers.cpp
    gpu/cmd_encoder.cpp
    gpu/pso_cache.cpp
    gpu/descriptor_heap.cpp
    gpu/state_bridge.cpp
    gpu/state_bridge_format_helpers.cpp
    gpu/state_bridge_dyn_heap.cpp
    gpu/state_bridge_home_writeback.cpp
    gpu/state_bridge_mesh_indirect.cpp
    gpu/state_bridge_eager.cpp
    gpu/eager_pso.cpp
    gpu/device_generation.cpp
    gpu/device_loss_reupload.cpp
    gpu/state_bridge_prune.cpp
    gpu/depth_twin_helpers.cpp
    gpu/msaa_resolve_helpers.cpp
    gpu/ffx_upscale_bridge.cpp
    gpu/uav_clear_bridge.cpp
    gpu/atomic_image_redirect.cpp
    gpu/storage_home_reloc.cpp
    gpu/state_bridge_ro_reuse.cpp
    gpu/storage_home_writeback.cpp
    gpu/dyn_heap_bridge.cpp
    gpu/d3d12_guest_objects.cpp
    gpu/d3d12_xs_exports.cpp
    gpu/d3d12_guest_resources.cpp
    gpu/d3d12_storage_homes.cpp
    gpu/flush_page_index.cpp
    gpu/promoted_copy_convert.cpp
    gpu/d3d12_guest_command_list.cpp
    gpu/d3d12_xs_xbox.cpp
    gpu/xbox_embedded_native.cpp
    gpu/present_pacing.cpp
    gpu/texture_budget.cpp
    gpu/bind_group_budget.cpp
    gpu/bind_group_create_log.cpp
    gpu/bind_group_trace.cpp
    gpu/reloc_home_stats.cpp
    gpu/ring_byte_stats.cpp
    gpu/ring_packet_stats.cpp
    gpu/ring_oversize.cpp
    gpu/storage_block_diff.cpp
    gpu/streamed_texture_residency.cpp
    gpu/texture_band_upload.cpp
    gpu/texture_dirty_slots.cpp
    gpu/texture_sync_scratch.cpp
    gpu/upload_diff_helpers.cpp
    gpu/small_texture_pool.cpp
    gpu/storage_texture_census.cpp
    gpu/d3d12_xs_dump.cpp
    gpu/mesh_pso_dump.cpp
    gpu/shader_pack_index.cpp
    gpu/pipeline_prewarm.cpp
    gpu/pipeline_prewarm_host.cpp
    gpu/prewarm_pipeline_desc.cpp
    gpu/stage_reflection.cpp
    gpu/stage_reflection_unresolved.cpp
    gpu/gpu_va_watch.cpp
    gpu/drop_table.cpp
    gpu/indirect_clamp_batch_kernel.cpp
    gpu/indirect_dispatch_split.cpp
    gpu/indirect_skip_table.cpp
    gpu/indirect_view_args.cpp
    gpu/indirect_writer_trace.cpp
    gpu/binding_fallbacks.cpp
    gpu/browser_diag_json.cpp
    gpu/rt_arena.cpp
    gpu/rt_bvh.cpp
    gpu/rt_bvh_builder_bridge.cpp
    gpu/rt_residency.cpp
    gpu/rt_tlas_descriptor.cpp
    gpu/dyn_heap_arena.cpp
    gpu/dyn_index_chain.cpp
    gpu/dyn_index_join.cpp
    gpu/ro_pack_bridge.cpp
    gpu/ro_pack_cap.cpp
    gpu/ro_pack_direct.cpp
    gpu/ro_pack_reuse.cpp
    gpu/st_spill_bridge.cpp
    gpu/uav_draw_target.cpp
    gpu/gpu_time.cpp
    gpu/d3d12_queue_wait.cpp
    gpu/d3d12_readback.cpp
    gpu/gfx10_descriptors.cpp
    gpu/gfx10_detile.cpp
    gpu/compute_texture_readback.cpp
    gpu/readback_scratch_guard.cpp
    gpu/descriptor_words.cpp
    gpu/frame_capture.cpp
    os/xmem_windows.cpp
    os/xmem_event_ring.cpp
    os/guest_window.cpp
    os/reader_epochs.cpp
    os/xmem_slab_reclaim.cpp
    guest/guest_runtime.cpp
    guest/guest_exceptions.cpp
    guest/com_bridge.cpp
    guest/guest_callbacks.cpp
    guest/export_thunks.cpp
    guest/guest_crt_exit.cpp
    guest/guest_rtl.cpp
    guest/cpu_helpers.cpp
    guest/guest_memory.cpp
    guest/memory_model.cpp
    guest/boot.cpp
    guest/fault_context.cpp
    guest/boot_ro_pack.cpp
    guest/export_counters.cpp
    guest/bink_rate.cpp
    guest/bink_skip.cpp
    guest/audio_probes.cpp
    guest/guest_watch.cpp
    guest/guest_probe.cpp
    guest/section_tracker.cpp
    guest/hw_watch.cpp
    guest/input_script.cpp
    guest/host_input.cpp
    guest/keymap.cpp
    guest/input_record.cpp
    wasm_boot.cpp
    os/xgameruntime_provider.cpp
    os/xgamesave_local.cpp
    os/xbox_scarlett_guest.cpp
    os/bcpack.cpp
    guest/program_loader.cpp
    guest/shard_dispatch.cpp
    os/xbox_scarlett_guest_input.cpp
    os/acp_hal_guest.cpp
    os/xma_decoder.cpp
    os/mmdevice_guest.cpp
    os/audio_downmix.cpp
    os/xapu_opus.cpp
)
if(EMSCRIPTEN)
    # Only reached through -Wl,--wrap=emscripten_futex_wait (browser runtime link, tools/build_guest_wasm.py).
    target_sources(playgta6_core PRIVATE os/thread_state_futex_wrap.cpp)
    # Enable Wasm SIMD128 intrinsics (<wasm_simd128.h>) in shadow-compare / sub-range diff helpers.
    set_source_files_properties(gpu/upload_diff_helpers.cpp PROPERTIES COMPILE_OPTIONS "-msimd128")
endif()
target_include_directories(playgta6_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

option(PLAYGTA6_PERFORMANCE_BENCHMARKS "Build synthetic production-path performance benchmarks" OFF)
if(PLAYGTA6_PERFORMANCE_BENCHMARKS)
    add_executable(bench_fragmented_buffer_flush ../tests/bench_fragmented_buffer_flush.cpp)
    target_link_libraries(bench_fragmented_buffer_flush PRIVATE playgta6_core)
    add_executable(bench_buffer_shadows ../tests/bench_buffer_shadows.cpp)
    target_link_libraries(bench_buffer_shadows PRIVATE playgta6_core)
endif()

# Precompiled standard headers (MSVC only, standard library only: no project or Windows headers,
# so no TU's macro setup is affected). The ~70 core TUs spend most of their compile time parsing
# the same STL headers; a fresh build directory (every agent worktree, every harness build) pays it.
if(MSVC)
    target_precompile_headers(playgta6_core PRIVATE
        <algorithm> <array> <atomic> <chrono> <cstddef> <cstdint> <cstdio> <cstdlib> <cstring>
        <functional> <map> <memory> <mutex> <string> <string_view> <thread> <unordered_map>
        <utility> <vector>)
endif()

# XApu decode commands carry Opus packets (os/xapu_opus.h). libopus (BSD-3-Clause, Xiph.Org
# Foundation) is fetched at configure time from the release tarball, pinned by hash; with the
# option off the XApu model posts silence instead.
option(PLAYGTA6_OPUS "Decode XApu Opus packets with libopus (fetched at configure time)" ON)
if(PLAYGTA6_OPUS)
    include(FetchContent)
    set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
    set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
    set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
    set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
    if(EMSCRIPTEN)
        set(OPUS_DISABLE_INTRINSICS ON CACHE BOOL "" FORCE)
        set(OPUS_STACK_PROTECTOR OFF CACHE BOOL "" FORCE)
        set(OPUS_FORTIFY_SOURCE OFF CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(opus
        URL https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz
            https://github.com/xiph/opus/releases/download/v1.5.2/opus-1.5.2.tar.gz
        URL_HASH SHA256=65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(opus)
    if(EMSCRIPTEN)
        target_compile_options(opus PRIVATE -pthread -sMEMORY64=1)
    endif()
    target_link_libraries(playgta6_core PRIVATE opus)
    target_compile_definitions(playgta6_core PUBLIC PLAYGTA6_HAVE_OPUS=1)
endif()

# Native Windows harness: the host's C++ allocations (the runtime's and the statically linked Dawn's
# containers) go through mimalloc instead of the process heap. The live executor thread spent ~15% of a
# heavy frame in NT-heap malloc/free. Only operator new / delete are replaced (os/host_new_delete.cpp,
# linked through playgta6_host_alloc); malloc and the guest's memory are untouched.
# 2.5.5, not 2.1.7: 2.1.7 handed out a huge block whose arena commit had failed (host at its commit
# limit) with only the segment's info area committed, so the first write faulted
# (tests/test_host_alloc.cpp, huge_block_under_commit_cap).
option(PLAYGTA6_MIMALLOC "Route the native harness's operator new / delete through mimalloc (Windows)" ON)
if(PLAYGTA6_MIMALLOC AND WIN32 AND NOT EMSCRIPTEN)
    include(FetchContent)
    set(MI_OVERRIDE OFF CACHE BOOL "" FORCE)
    set(MI_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(MI_BUILD_OBJECT OFF CACHE BOOL "" FORCE)
    set(MI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(MI_BUILD_STATIC ON CACHE BOOL "" FORCE)
    FetchContent_Declare(mimalloc
        URL https://github.com/microsoft/mimalloc/archive/refs/tags/v2.5.5.tar.gz
        URL_HASH SHA256=cf085da70eec8f57ff8e82b48c537de07351302152c5bd313fa71e6e7fbf4d52
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(mimalloc)
    # An object library: the replacement operators must be linked in, not left in an archive the CRT's
    # own operator new already satisfies.
    add_library(playgta6_host_alloc OBJECT os/host_new_delete.cpp os/host_alloc_stats.cpp)
    target_include_directories(playgta6_host_alloc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # 2.5.5's mimalloc-new-delete.h guards the aligned operator new / delete overloads with
    # `__cplusplus > 201402L`, which MSVC only reports under /Zc:__cplusplus (2.1.7 also accepted
    # __cpp_aligned_new). Without it an over-aligned new went to the CRT, not mimalloc.
    if(MSVC)
        target_compile_options(playgta6_host_alloc PRIVATE /Zc:__cplusplus)
    endif()
    target_link_libraries(playgta6_host_alloc PUBLIC mimalloc-static)
endif()

# Build metadata for the browser build's boot report (`build` block, wasm_boot.cpp). Configure-time
# git state: the commit and whether the tree had uncommitted changes.
find_package(Git QUIET)
set(_pg6_commit "unknown")
set(_pg6_dirty 0)
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE _pg6_rev
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _pg6_rev_rc)
    if(_pg6_rev_rc EQUAL 0 AND _pg6_rev)
        set(_pg6_commit "${_pg6_rev}")
        execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE _pg6_status
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_pg6_status)
            set(_pg6_dirty 1)
        endif()
    endif()
endif()
set_source_files_properties(wasm_boot.cpp PROPERTIES COMPILE_DEFINITIONS
    "PG6_BUILD_COMMIT=\"${_pg6_commit}\";PG6_BUILD_DIRTY=${_pg6_dirty};PG6_BUILD_PROFILE=\"$<CONFIG>\"")

# Local-only wasm64 test build (tools/run_wasm_tests.py): keeps the CTest executables below enabled
# under Emscripten instead of building the browser `runtime` target. Off by default.
option(PLAYGTA6_WASM_TESTS "Build the CTest executables as wasm64 + pthreads Node tests (Emscripten only)" OFF)

if(EMSCRIPTEN AND NOT PLAYGTA6_WASM_TESTS)
    add_executable(runtime main.cpp)
    target_link_libraries(runtime PRIVATE playgta6_core)
    set_target_properties(runtime PROPERTIES
        OUTPUT_NAME "runtime"
        SUFFIX ".js"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../web/dist"
    )
    target_compile_options(runtime PRIVATE -pthread -sMEMORY64=1 -msimd128 -mbulk-memory)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_link_options(runtime PRIVATE -sASSERTIONS=0 -sSAFE_HEAP=0)
    endif()
    target_link_options(runtime PRIVATE
        -pthread
        -sMEMORY64=1
        -sPTHREAD_POOL_SIZE=4
        -sMODULARIZE=1
        -sEXPORT_NAME=createRuntimeModule
        -sALLOW_MEMORY_GROWTH=1
        # Guest address space (os/vmem.h): linear memory [4 GiB, 16 GiB) is the identity-mapped
        # guest pool, grown on commit; sbrk is fenced below 4 GiB so malloc never enters it.
        -sMAXIMUM_MEMORY=16GB
        -Wl,--wrap=sbrk
        # Stall poller (os/thread_state_table.h): which address each thread blocks on.
        -Wl,--wrap=emscripten_futex_wait
        -sENVIRONMENT=worker
        -sERROR_ON_UNDEFINED_SYMBOLS=0
        -lexports.js
        # Pull the lifted-code helpers (guest/guest_runtime.cpp, EMSCRIPTEN_KEEPALIVE) out of the
        # static library even before recompiled code references them.
        -Wl,--undefined=__playgta6_indirect_call
        -Wl,--undefined=__playgta6_trap
        -Wl,--undefined=__playgta6_unimplemented
        -Wl,--undefined=__playgta6_divide_error
        -Wl,--undefined=__playgta6_cpuid
        -Wl,--undefined=__playgta6_rdtsc
        -Wl,--undefined=__playgta6_rdtscp
        -Wl,--undefined=__playgta6_xgetbv
    )
else()
    if(NOT EMSCRIPTEN)
        find_package(Threads REQUIRED)
        target_link_libraries(playgta6_core PUBLIC Threads::Threads)
    endif()

    enable_testing()
    add_executable(runtime_tests ../tests/test_runtime_abi.cpp)
    target_link_libraries(runtime_tests PRIVATE playgta6_core)
    add_test(NAME runtime_abi_tests COMMAND runtime_tests)

    add_executable(test_cmd_encoder_hysteresis_trim ../tests/test_cmd_encoder_hysteresis_trim.cpp)
    target_link_libraries(test_cmd_encoder_hysteresis_trim PRIVATE playgta6_core)
    add_test(NAME playgta6_cmd_encoder_hysteresis_trim_tests COMMAND test_cmd_encoder_hysteresis_trim)

    add_executable(os_shim_tests ../tests/test_os_shims.cpp)
    target_link_libraries(os_shim_tests PRIVATE playgta6_core)
    add_test(NAME os_shim_tests COMMAND os_shim_tests)

    add_executable(test_httpfs_mailbox ../tests/test_httpfs_mailbox.cpp)
    target_link_libraries(test_httpfs_mailbox PRIVATE playgta6_core)
    add_test(NAME playgta6_httpfs_mailbox_tests COMMAND test_httpfs_mailbox)

    add_executable(test_httpfs_block_cache ../tests/test_httpfs_block_cache.cpp)
    target_link_libraries(test_httpfs_block_cache PRIVATE playgta6_core)
    add_test(NAME playgta6_httpfs_block_cache_tests COMMAND test_httpfs_block_cache)

    add_executable(test_xgameruntime ../tests/test_xgameruntime.cpp)
    target_link_libraries(test_xgameruntime PRIVATE playgta6_core)
    add_test(NAME playgta6_xgameruntime_tests COMMAND test_xgameruntime)

    add_executable(test_xbox_offline ../tests/test_xbox_offline.cpp)
    target_link_libraries(test_xbox_offline PRIVATE playgta6_core)
    add_test(NAME playgta6_xbox_offline_tests COMMAND test_xbox_offline)

    add_executable(test_win32_loader ../tests/test_win32_loader.cpp)
    target_link_libraries(test_win32_loader PRIVATE playgta6_core)
    add_test(NAME playgta6_win32_loader_tests COMMAND test_win32_loader)

    add_executable(test_shim_exports ../tests/test_shim_exports.cpp)
    target_link_libraries(test_shim_exports PRIVATE playgta6_core)
    add_test(NAME playgta6_shim_exports_tests COMMAND test_shim_exports)

    add_executable(test_shim_audit ../tests/test_shim_audit.cpp)
    target_link_libraries(test_shim_audit PRIVATE playgta6_core)
    add_test(NAME playgta6_shim_audit_tests COMMAND test_shim_audit)

    add_executable(test_crt_format ../tests/test_crt_format.cpp)
    target_link_libraries(test_crt_format PRIVATE playgta6_core)
    add_test(NAME playgta6_crt_format_tests COMMAND test_crt_format)

    add_executable(test_crt_scan ../tests/test_crt_scan.cpp)
    target_link_libraries(test_crt_scan PRIVATE playgta6_core)
    add_test(NAME playgta6_crt_scan_tests COMMAND test_crt_scan)

    add_executable(test_indirect_targets ../tests/test_indirect_targets.cpp)
    target_link_libraries(test_indirect_targets PRIVATE playgta6_core)
    add_test(NAME playgta6_indirect_targets_tests COMMAND test_indirect_targets)

    add_executable(test_xmem_hooks ../tests/test_xmem_hooks.cpp)
    target_link_libraries(test_xmem_hooks PRIVATE playgta6_core)
    add_test(NAME playgta6_xmem_hooks_tests COMMAND test_xmem_hooks)

    add_executable(test_image_loader ../tests/test_image_loader.cpp)
    target_link_libraries(test_image_loader PRIVATE playgta6_core)
    add_test(NAME playgta6_image_loader_tests COMMAND test_image_loader)

    add_executable(test_pso_cache ../tests/test_pso_cache.cpp)
    target_link_libraries(test_pso_cache PRIVATE playgta6_core)
    add_test(NAME playgta6_pso_cache_tests COMMAND test_pso_cache)

    add_executable(test_descriptor_heap ../tests/test_descriptor_heap.cpp)
    target_link_libraries(test_descriptor_heap PRIVATE playgta6_core)
    add_test(NAME descriptor_heap_tests COMMAND test_descriptor_heap)

    add_executable(test_tex_bank_heap ../tests/test_tex_bank_heap.cpp)
    target_link_libraries(test_tex_bank_heap PRIVATE playgta6_core)
    add_test(NAME tex_bank_heap_tests COMMAND test_tex_bank_heap)
    add_executable(test_prewarm_pipeline_desc ../tests/test_prewarm_pipeline_desc.cpp)
    target_link_libraries(test_prewarm_pipeline_desc PRIVATE playgta6_core)
    add_test(NAME prewarm_pipeline_desc_tests COMMAND test_prewarm_pipeline_desc)

    add_executable(test_gfx10_descriptors ../tests/test_gfx10_descriptors.cpp)
    target_link_libraries(test_gfx10_descriptors PRIVATE playgta6_core)
    add_test(NAME gfx10_descriptors_tests COMMAND test_gfx10_descriptors)

    add_executable(test_descriptor_words ../tests/test_descriptor_words.cpp)
    target_link_libraries(test_descriptor_words PRIVATE playgta6_core)
    add_test(NAME descriptor_words_tests COMMAND test_descriptor_words)

    add_executable(test_sbuf_stride_table ../tests/test_sbuf_stride_table.cpp)
    target_link_libraries(test_sbuf_stride_table PRIVATE playgta6_core)
    add_test(NAME sbuf_stride_table_tests COMMAND test_sbuf_stride_table)

    add_executable(test_d3d12_guest_command_list_copy ../tests/test_d3d12_guest_command_list_copy.cpp)
    target_link_libraries(test_d3d12_guest_command_list_copy PRIVATE playgta6_core)
    add_test(NAME d3d12_guest_command_list_copy_tests COMMAND test_d3d12_guest_command_list_copy)

    add_executable(test_promoted_format_copies ../tests/test_promoted_format_copies.cpp)
    target_link_libraries(test_promoted_format_copies PRIVATE playgta6_core)
    add_test(NAME test_promoted_format_copies COMMAND test_promoted_format_copies)

    add_executable(test_gfx10_detile ../tests/test_gfx10_detile.cpp)
    target_link_libraries(test_gfx10_detile PRIVATE playgta6_core)
    add_test(NAME test_gfx10_detile COMMAND test_gfx10_detile)

    add_executable(test_compute_texture_readback ../tests/test_compute_texture_readback.cpp)
    target_link_libraries(test_compute_texture_readback PRIVATE playgta6_core)
    add_test(NAME test_compute_texture_readback COMMAND test_compute_texture_readback)

    add_executable(test_compute_readback_dedup ../tests/test_compute_readback_dedup.cpp)
    target_link_libraries(test_compute_readback_dedup PRIVATE playgta6_core)
    add_test(NAME playgta6_compute_readback_dedup_tests COMMAND test_compute_readback_dedup)

    add_executable(test_wire_nonblocking_compute_readbacks ../tests/test_wire_nonblocking_compute_readbacks.cpp)
    target_link_libraries(test_wire_nonblocking_compute_readbacks PRIVATE playgta6_core)
    add_test(NAME playgta6_wire_nonblocking_compute_readbacks_tests COMMAND test_wire_nonblocking_compute_readbacks)

    add_executable(test_queue_wait_gate ../tests/test_queue_wait_gate.cpp)
    target_link_libraries(test_queue_wait_gate PRIVATE playgta6_core)
    add_test(NAME test_queue_wait_gate COMMAND test_queue_wait_gate)

    add_executable(test_readback_scratch_guard ../tests/test_readback_scratch_guard.cpp)
    target_link_libraries(test_readback_scratch_guard PRIVATE playgta6_core)
    add_test(NAME test_readback_scratch_guard COMMAND test_readback_scratch_guard)

    add_executable(test_mesh_remap_and_depth24 ../tests/test_mesh_remap_and_depth24.cpp)
    target_link_libraries(test_mesh_remap_and_depth24 PRIVATE playgta6_core)
    add_test(NAME test_mesh_remap_and_depth24 COMMAND test_mesh_remap_and_depth24)

    add_executable(test_mesh_remap_and_slot129 ../tests/test_mesh_remap_and_slot129.cpp)
    target_link_libraries(test_mesh_remap_and_slot129 PRIVATE playgta6_core)
    add_test(NAME playgta6_mesh_remap_and_slot129_tests COMMAND test_mesh_remap_and_slot129)

    add_executable(test_mesh_group3_and_home_copies ../tests/test_mesh_group3_and_home_copies.cpp)
    target_link_libraries(test_mesh_group3_and_home_copies PRIVATE playgta6_core)
    add_test(NAME playgta6_mesh_group3_and_home_copies_tests COMMAND test_mesh_group3_and_home_copies)

    add_executable(test_console_layout_sizes ../tests/test_console_layout_sizes.cpp)
    target_link_libraries(test_console_layout_sizes PRIVATE playgta6_core)
    add_test(NAME test_console_layout_sizes COMMAND test_console_layout_sizes)

    add_executable(test_xbox_embedded_native ../tests/test_xbox_embedded_native.cpp)
    target_link_libraries(test_xbox_embedded_native PRIVATE playgta6_core)
    add_test(NAME test_xbox_embedded_native COMMAND test_xbox_embedded_native)

    add_executable(test_stage_reflection ../tests/test_stage_reflection.cpp)
    target_link_libraries(test_stage_reflection PRIVATE playgta6_core)
    add_test(NAME test_stage_reflection COMMAND test_stage_reflection)

    add_executable(test_binding_join_rc_typed_samplers ../tests/test_binding_join_rc_typed_samplers.cpp)
    target_link_libraries(test_binding_join_rc_typed_samplers PRIVATE playgta6_core)
    add_test(NAME test_binding_join_rc_typed_samplers COMMAND test_binding_join_rc_typed_samplers)

    add_executable(test_drop_table ../tests/test_drop_table.cpp)
    target_link_libraries(test_drop_table PRIVATE playgta6_core)
    add_test(NAME test_drop_table COMMAND test_drop_table)
    add_executable(test_pipeline_draw_table ../tests/test_pipeline_draw_table.cpp)
    target_link_libraries(test_pipeline_draw_table PRIVATE playgta6_core)
    add_test(NAME test_pipeline_draw_table COMMAND test_pipeline_draw_table)
    add_executable(test_binding_fallbacks ../tests/test_binding_fallbacks.cpp)
    target_link_libraries(test_binding_fallbacks PRIVATE playgta6_core)
    add_test(NAME test_binding_fallbacks COMMAND test_binding_fallbacks)
    add_executable(test_browser_diag_json ../tests/test_browser_diag_json.cpp)
    target_link_libraries(test_browser_diag_json PRIVATE playgta6_core)
    add_test(NAME test_browser_diag_json COMMAND test_browser_diag_json)
    add_executable(test_rt_arena ../tests/test_rt_arena.cpp)
    target_link_libraries(test_rt_arena PRIVATE playgta6_core)
    add_test(NAME test_rt_arena COMMAND test_rt_arena)
    add_executable(test_rt_bvh ../tests/test_rt_bvh.cpp)
    target_link_libraries(test_rt_bvh PRIVATE playgta6_core)
    target_include_directories(test_rt_bvh PRIVATE ../tests)
    add_test(NAME test_rt_bvh COMMAND test_rt_bvh)
    add_executable(test_rt_bvh_middleware ../tests/test_rt_bvh_middleware.cpp)
    target_link_libraries(test_rt_bvh_middleware PRIVATE playgta6_core)
    add_test(NAME test_rt_bvh_middleware COMMAND test_rt_bvh_middleware)
    add_executable(test_rt_residency ../tests/test_rt_residency.cpp)
    target_link_libraries(test_rt_residency PRIVATE playgta6_core)
    add_test(NAME test_rt_residency COMMAND test_rt_residency)
    add_executable(test_rt_lighting_and_runtime_fixes ../tests/test_rt_lighting_and_runtime_fixes.cpp)
    target_link_libraries(test_rt_lighting_and_runtime_fixes PRIVATE playgta6_core)
    add_test(NAME test_rt_lighting_and_runtime_fixes COMMAND test_rt_lighting_and_runtime_fixes)
    add_executable(test_rt_tlas_descriptors ../tests/test_rt_tlas_descriptors.cpp)
    target_link_libraries(test_rt_tlas_descriptors PRIVATE playgta6_core)
    add_test(NAME test_rt_tlas_descriptors COMMAND test_rt_tlas_descriptors)
    add_executable(test_dyn_heap_arena ../tests/test_dyn_heap_arena.cpp)
    target_link_libraries(test_dyn_heap_arena PRIVATE playgta6_core)
    add_test(NAME test_dyn_heap_arena COMMAND test_dyn_heap_arena)
    add_executable(test_dyn_index_chain ../tests/test_dyn_index_chain.cpp)
    target_link_libraries(test_dyn_index_chain PRIVATE playgta6_core)
    add_test(NAME test_dyn_index_chain COMMAND test_dyn_index_chain)
    add_executable(test_dyn_index_join ../tests/test_dyn_index_join.cpp)
    target_link_libraries(test_dyn_index_join PRIVATE playgta6_core)
    add_test(NAME test_dyn_index_join COMMAND test_dyn_index_join)
    add_executable(test_storage_home_writeback ../tests/test_storage_home_writeback.cpp)
    target_link_libraries(test_storage_home_writeback PRIVATE playgta6_core)
    add_test(NAME test_storage_home_writeback COMMAND test_storage_home_writeback)
    add_executable(test_dyn_heap_bridge ../tests/test_dyn_heap_bridge.cpp)
    target_link_libraries(test_dyn_heap_bridge PRIVATE playgta6_core)
    add_test(NAME test_dyn_heap_bridge COMMAND test_dyn_heap_bridge)
    add_executable(test_rt_vectors_json ../tests/test_rt_vectors_json.cpp)
    target_link_libraries(test_rt_vectors_json PRIVATE playgta6_core)
    target_include_directories(test_rt_vectors_json PRIVATE ../tests)
    add_test(NAME test_rt_vectors_json COMMAND test_rt_vectors_json ${CMAKE_CURRENT_SOURCE_DIR}/../tests/data/bvh_vectors.json)
    add_executable(test_gpu_time ../tests/test_gpu_time.cpp)
    target_link_libraries(test_gpu_time PRIVATE playgta6_core)
    add_test(NAME test_gpu_time COMMAND test_gpu_time)

    add_executable(test_indirect_writer_trace ../tests/test_indirect_writer_trace.cpp)
    target_link_libraries(test_indirect_writer_trace PRIVATE playgta6_core)
    add_test(NAME test_indirect_writer_trace COMMAND test_indirect_writer_trace)

    add_executable(test_indirect_clamp_zero_dim ../tests/test_indirect_clamp_zero_dim.cpp)
    target_link_libraries(test_indirect_clamp_zero_dim PRIVATE playgta6_core)
    add_test(NAME test_indirect_clamp_zero_dim COMMAND test_indirect_clamp_zero_dim)

    add_executable(test_indirect_clamp_batched_kernel ../tests/test_indirect_clamp_batched_kernel.cpp)
    target_link_libraries(test_indirect_clamp_batched_kernel PRIVATE playgta6_core)
    add_test(NAME playgta6_indirect_clamp_batched_kernel_tests COMMAND test_indirect_clamp_batched_kernel)

    add_executable(test_gpu_va_watch ../tests/test_gpu_va_watch.cpp)
    target_link_libraries(test_gpu_va_watch PRIVATE playgta6_core)
    add_test(NAME test_gpu_va_watch COMMAND test_gpu_va_watch)

    add_executable(test_state_bridge ../tests/test_state_bridge.cpp)
    target_link_libraries(test_state_bridge PRIVATE playgta6_core)
    target_compile_definitions(test_state_bridge PRIVATE
        PG6_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures")
    add_test(NAME state_bridge_tests COMMAND test_state_bridge)

    add_executable(test_state_bridge_memory_bounds ../tests/test_state_bridge_memory_bounds.cpp)
    target_link_libraries(test_state_bridge_memory_bounds PRIVATE playgta6_core)
    add_test(NAME test_state_bridge_memory_bounds COMMAND test_state_bridge_memory_bounds)

    add_executable(test_state_bridge_indirect_redirects tests/test_state_bridge_indirect_redirects.cpp)
    target_link_libraries(test_state_bridge_indirect_redirects PRIVATE playgta6_core)
    add_test(NAME test_state_bridge_indirect_redirects COMMAND test_state_bridge_indirect_redirects)

    add_executable(test_indirect_dispatch_split tests/test_indirect_dispatch_split.cpp)
    target_link_libraries(test_indirect_dispatch_split PRIVATE playgta6_core)
    add_test(NAME test_indirect_dispatch_split COMMAND test_indirect_dispatch_split)

    add_executable(test_atomic_image_redirect tests/test_atomic_image_redirect.cpp)
    target_link_libraries(test_atomic_image_redirect PRIVATE playgta6_core)
    add_test(NAME test_atomic_image_redirect COMMAND test_atomic_image_redirect)

    add_executable(test_draw_without_attachments ../tests/test_draw_without_attachments.cpp)
    target_link_libraries(test_draw_without_attachments PRIVATE playgta6_core)
    add_test(NAME test_draw_without_attachments COMMAND test_draw_without_attachments)

    add_executable(test_texture_va_and_spill_sync ../tests/test_texture_va_and_spill_sync.cpp)
    target_link_libraries(test_texture_va_and_spill_sync PRIVATE playgta6_core)
    add_test(NAME test_texture_va_and_spill_sync COMMAND test_texture_va_and_spill_sync)

    add_executable(test_win32_compat ../tests/test_win32_compat.cpp)
    target_link_libraries(test_win32_compat PRIVATE playgta6_core)
    add_test(NAME playgta6_win32_compat_tests COMMAND test_win32_compat)

    add_executable(test_guest_clock_cap ../tests/test_guest_clock_cap.cpp)
    target_link_libraries(test_guest_clock_cap PRIVATE playgta6_core)
    add_test(NAME test_guest_clock_cap COMMAND test_guest_clock_cap)

    add_executable(test_win32_rtl ../tests/test_win32_rtl.cpp)
    target_link_libraries(test_win32_rtl PRIVATE playgta6_core)
    add_test(NAME playgta6_win32_rtl_tests COMMAND test_win32_rtl)

    add_executable(test_thread_state_table ../tests/test_thread_state_table.cpp)
    target_link_libraries(test_thread_state_table PRIVATE playgta6_core)
    add_test(NAME playgta6_thread_state_table_tests COMMAND test_thread_state_table)

    add_executable(test_fault_context ../tests/test_fault_context.cpp)
    target_link_libraries(test_fault_context PRIVATE playgta6_core)
    add_test(NAME playgta6_fault_context_tests COMMAND test_fault_context)

    add_executable(test_host_sleep_pacing ../tests/test_host_sleep_pacing.cpp)
    target_link_libraries(test_host_sleep_pacing PRIVATE playgta6_core)
    add_test(NAME playgta6_host_sleep_pacing_tests COMMAND test_host_sleep_pacing)

    add_executable(test_win32_sync ../tests/test_win32_sync.cpp)
    target_link_libraries(test_win32_sync PRIVATE playgta6_core)
    add_test(NAME playgta6_win32_sync_tests COMMAND test_win32_sync)

    add_executable(test_os_sync_stress ../tests/test_os_sync_stress.cpp)
    target_link_libraries(test_os_sync_stress PRIVATE playgta6_core)
    add_test(NAME playgta6_os_sync_stress_tests COMMAND test_os_sync_stress)
    # 16-thread spin/contention stress saturates a 4-vCPU CI runner; under ctest --parallel it
    # starved the wall-clock tests beside it (win32_sync sleep/wake latency, Bink frame pacing).
    set_tests_properties(playgta6_os_sync_stress_tests PROPERTIES RUN_SERIAL TRUE)

    add_executable(test_xbox_scarlett ../tests/test_xbox_scarlett.cpp)
    target_link_libraries(test_xbox_scarlett PRIVATE playgta6_core)
    add_test(NAME playgta6_xbox_scarlett_tests COMMAND test_xbox_scarlett)

    add_executable(test_xbox_middleware ../tests/test_xbox_middleware.cpp)
    target_link_libraries(test_xbox_middleware PRIVATE playgta6_core)
    add_test(NAME test_xbox_middleware COMMAND test_xbox_middleware)

    add_executable(test_lazy_host_access ../tests/test_lazy_host_access.cpp)
    target_link_libraries(test_lazy_host_access PRIVATE playgta6_core)
    add_test(NAME playgta6_lazy_host_access_tests COMMAND test_lazy_host_access)

    add_executable(test_xmem_lazy_commit ../tests/test_xmem_lazy_commit.cpp)
    target_link_libraries(test_xmem_lazy_commit PRIVATE playgta6_core)
    add_test(NAME playgta6_xmem_lazy_commit_tests COMMAND test_xmem_lazy_commit)

    add_executable(test_ucrt_bridge ../tests/test_ucrt_bridge.cpp)
    target_link_libraries(test_ucrt_bridge PRIVATE playgta6_core)
    add_test(NAME playgta6_ucrt_bridge_tests COMMAND test_ucrt_bridge)

    add_executable(test_guest_heap ../tests/test_guest_heap.cpp)
    target_link_libraries(test_guest_heap PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_heap_tests COMMAND test_guest_heap)

    add_executable(test_vmem_contiguous ../tests/test_vmem_contiguous.cpp)
    target_link_libraries(test_vmem_contiguous PRIVATE playgta6_core)
    add_test(NAME playgta6_vmem_contiguous_tests COMMAND test_vmem_contiguous)

    add_executable(test_futex_wait ../tests/test_futex_wait.cpp)
    target_link_libraries(test_futex_wait PRIVATE playgta6_core)
    add_test(NAME playgta6_futex_wait_tests COMMAND test_futex_wait)

    add_executable(test_guest_address_space ../tests/test_guest_address_space.cpp)
    target_link_libraries(test_guest_address_space PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_address_space_tests COMMAND test_guest_address_space)

    add_executable(test_guest_runtime ../tests/test_guest_runtime.cpp)
    target_link_libraries(test_guest_runtime PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_runtime_tests COMMAND test_guest_runtime)

    add_executable(test_guest_exceptions ../tests/test_guest_exceptions.cpp)
    target_link_libraries(test_guest_exceptions PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_exceptions_tests COMMAND test_guest_exceptions)

    add_executable(test_com_bridge ../tests/test_com_bridge.cpp)
    target_link_libraries(test_com_bridge PRIVATE playgta6_core)
    add_test(NAME playgta6_com_bridge_tests COMMAND test_com_bridge)

    add_executable(test_cpu_helpers ../tests/test_cpu_helpers.cpp)
    target_link_libraries(test_cpu_helpers PRIVATE playgta6_core)
    add_test(NAME playgta6_cpu_helpers_tests COMMAND test_cpu_helpers)

    # Native first-boot harness without lifted code (tools/build_native_boot.py links the full one).
    add_executable(playgta6_boot guest/boot_main.cpp os/audio_out_wasapi.cpp)
    target_link_libraries(playgta6_boot PRIVATE playgta6_core)
    if(TARGET playgta6_host_alloc)
        target_link_libraries(playgta6_boot PRIVATE playgta6_host_alloc)
        add_executable(test_host_alloc ../tests/test_host_alloc.cpp)
        target_link_libraries(test_host_alloc PRIVATE playgta6_host_alloc)
        target_include_directories(test_host_alloc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME playgta6_host_alloc_tests COMMAND test_host_alloc)
        add_test(NAME playgta6_host_alloc_purge_burst_tests COMMAND test_host_alloc)
        set_tests_properties(playgta6_host_alloc_purge_burst_tests PROPERTIES ENVIRONMENT "PG6_MI_PURGE=burst")
    endif()
    if(WIN32)
        target_link_libraries(playgta6_boot PRIVATE ole32)
    endif()

    add_executable(test_memory_budget ../tests/test_memory_budget.cpp)
    target_link_libraries(test_memory_budget PRIVATE playgta6_core)
    add_test(NAME playgta6_memory_budget_tests COMMAND test_memory_budget)
    add_executable(test_host_alloc_tags ../tests/test_host_alloc_tags.cpp)
    target_link_libraries(test_host_alloc_tags PRIVATE playgta6_core)
    add_test(NAME playgta6_host_alloc_tags_tests COMMAND test_host_alloc_tags)
    add_executable(test_host_memory_attribution ../tests/test_host_memory_attribution.cpp)
    target_link_libraries(test_host_memory_attribution PRIVATE playgta6_core)
    add_test(NAME playgta6_host_memory_attribution_tests COMMAND test_host_memory_attribution)
    add_executable(test_heap_growth_profiler ../tests/test_heap_growth_profiler.cpp)
    target_link_libraries(test_heap_growth_profiler PRIVATE playgta6_core)
    add_test(NAME playgta6_heap_growth_profiler_tests COMMAND test_heap_growth_profiler)
    add_executable(test_process_commit_map ../tests/test_process_commit_map.cpp)
    target_link_libraries(test_process_commit_map PRIVATE playgta6_core)
    add_test(NAME playgta6_process_commit_map_tests COMMAND test_process_commit_map)
    add_executable(test_browser_parity_limit ../tests/test_browser_parity_limit.cpp)
    target_link_libraries(test_browser_parity_limit PRIVATE playgta6_core)
    add_test(NAME playgta6_browser_parity_limit_tests COMMAND test_browser_parity_limit)
    add_executable(test_budget_series ../tests/test_budget_series.cpp)
    target_link_libraries(test_budget_series PRIVATE playgta6_core)
    add_test(NAME playgta6_budget_series_tests COMMAND test_budget_series)
    add_executable(test_io_timeline ../tests/test_io_timeline.cpp)
    target_link_libraries(test_io_timeline PRIVATE playgta6_core)
    add_test(NAME playgta6_io_timeline_tests COMMAND test_io_timeline)

    add_executable(test_nonblocking_snapshot ../tests/test_nonblocking_snapshot.cpp)
    target_link_libraries(test_nonblocking_snapshot PRIVATE playgta6_core)
    add_test(NAME playgta6_nonblocking_snapshot_tests COMMAND test_nonblocking_snapshot)
    add_executable(test_browser_profile ../tests/test_browser_profile.cpp)
    target_link_libraries(test_browser_profile PRIVATE playgta6_core)
    add_test(NAME playgta6_browser_profile_tests COMMAND test_browser_profile)
    add_executable(test_texture_budget ../tests/test_texture_budget.cpp)
    target_link_libraries(test_texture_budget PRIVATE playgta6_core)
    add_test(NAME playgta6_texture_budget_tests COMMAND test_texture_budget)
    add_executable(test_bind_group_budget ../tests/test_bind_group_budget.cpp)
    target_link_libraries(test_bind_group_budget PRIVATE playgta6_core)
    add_test(NAME playgta6_bind_group_budget_tests COMMAND test_bind_group_budget)
    add_executable(test_bind_group_trace ../tests/test_bind_group_trace.cpp)
    target_link_libraries(test_bind_group_trace PRIVATE playgta6_core)
    add_test(NAME playgta6_bind_group_trace_tests COMMAND test_bind_group_trace)
    add_executable(test_bind_group_create_log ../tests/test_bind_group_create_log.cpp)
    target_link_libraries(test_bind_group_create_log PRIVATE playgta6_core)
    add_test(NAME playgta6_bind_group_create_log_tests COMMAND test_bind_group_create_log)
    add_executable(test_ring_oversize ../tests/test_ring_oversize.cpp)
    target_link_libraries(test_ring_oversize PRIVATE playgta6_core)
    add_test(NAME playgta6_ring_oversize_tests COMMAND test_ring_oversize)
    add_executable(test_depth_twin ../tests/test_depth_twin.cpp)
    target_link_libraries(test_depth_twin PRIVATE playgta6_core)
    add_test(NAME playgta6_depth_twin_tests COMMAND test_depth_twin)

    add_executable(test_d16s8_depth_twin_and_st_spill ../tests/test_d16s8_depth_twin_and_st_spill.cpp)
    target_link_libraries(test_d16s8_depth_twin_and_st_spill PRIVATE playgta6_core)
    add_test(NAME test_d16s8_depth_twin_and_st_spill COMMAND test_d16s8_depth_twin_and_st_spill)

    add_executable(test_depth_twin_and_msaa_resolve ../tests/test_depth_twin_and_msaa_resolve.cpp)
    target_link_libraries(test_depth_twin_and_msaa_resolve PRIVATE playgta6_core)
    add_test(NAME test_depth_twin_and_msaa_resolve COMMAND test_depth_twin_and_msaa_resolve)

    add_executable(test_ffx_upscale_bridge ../tests/test_ffx_upscale_bridge.cpp)
    target_link_libraries(test_ffx_upscale_bridge PRIVATE playgta6_core)
    add_test(NAME test_ffx_upscale_bridge COMMAND test_ffx_upscale_bridge)

    add_executable(test_int_storage_redirect ../tests/test_int_storage_redirect.cpp)
    target_link_libraries(test_int_storage_redirect PRIVATE playgta6_core)
    add_test(NAME test_int_storage_redirect COMMAND test_int_storage_redirect)
    add_executable(test_srv_view_swizzle ../tests/test_srv_view_swizzle.cpp)
    target_link_libraries(test_srv_view_swizzle PRIVATE playgta6_core)
    add_test(NAME test_srv_view_swizzle COMMAND test_srv_view_swizzle)

    add_executable(test_bridge_object_lifetime ../tests/test_bridge_object_lifetime.cpp)
    target_link_libraries(test_bridge_object_lifetime PRIVATE playgta6_core)
    add_test(NAME test_bridge_object_lifetime COMMAND test_bridge_object_lifetime)

    add_executable(test_small_texture_pool ../tests/test_small_texture_pool.cpp)
    target_link_libraries(test_small_texture_pool PRIVATE playgta6_core)
    add_test(NAME playgta6_small_texture_pool_tests COMMAND test_small_texture_pool)

    add_executable(test_storage_texture_census ../tests/test_storage_texture_census.cpp)
    target_link_libraries(test_storage_texture_census PRIVATE playgta6_core)
    add_test(NAME playgta6_storage_texture_census_tests COMMAND test_storage_texture_census)
    add_executable(test_device_generation ../tests/test_device_generation.cpp)
    target_link_libraries(test_device_generation PRIVATE playgta6_core)
    add_test(NAME playgta6_device_generation_tests COMMAND test_device_generation)
    add_executable(test_device_loss_reupload ../tests/test_device_loss_reupload.cpp)
    target_link_libraries(test_device_loss_reupload PRIVATE playgta6_core)
    add_test(NAME playgta6_device_loss_reupload_tests COMMAND test_device_loss_reupload)
    add_executable(test_eager_pso ../tests/test_eager_pso.cpp)
    target_link_libraries(test_eager_pso PRIVATE playgta6_core)
    add_test(NAME playgta6_eager_pso_tests COMMAND test_eager_pso)
    add_executable(test_pipeline_prewarm ../tests/test_pipeline_prewarm.cpp)
    target_link_libraries(test_pipeline_prewarm PRIVATE playgta6_core)
    add_test(NAME playgta6_pipeline_prewarm_tests COMMAND test_pipeline_prewarm)
    add_executable(test_present_pacing ../tests/test_present_pacing.cpp)
    target_link_libraries(test_present_pacing PRIVATE playgta6_core)
    add_test(NAME playgta6_present_pacing_tests COMMAND test_present_pacing)
    add_executable(test_frame_pacer_no_quantize_cliff ../tests/test_frame_pacer_no_quantize_cliff.cpp)
    target_link_libraries(test_frame_pacer_no_quantize_cliff PRIVATE playgta6_core)
    add_test(NAME playgta6_frame_pacer_no_quantize_cliff_tests COMMAND test_frame_pacer_no_quantize_cliff)
    add_executable(test_storage_block_diff ../tests/test_storage_block_diff.cpp)
    target_link_libraries(test_storage_block_diff PRIVATE playgta6_core)
    add_test(NAME playgta6_storage_block_diff_tests COMMAND test_storage_block_diff)
    add_executable(test_upload_diff_and_streamed_residency ../tests/test_upload_diff_and_streamed_residency.cpp)
    target_link_libraries(test_upload_diff_and_streamed_residency PRIVATE playgta6_core)
    add_test(NAME playgta6_upload_diff_and_streamed_residency_tests COMMAND test_upload_diff_and_streamed_residency)
    add_executable(test_reloc_thrash_and_single_encode ../tests/test_reloc_thrash_and_single_encode.cpp)
    target_link_libraries(test_reloc_thrash_and_single_encode PRIVATE playgta6_core)
    add_test(NAME playgta6_reloc_thrash_and_single_encode_tests COMMAND test_reloc_thrash_and_single_encode)
    add_executable(test_reloc_home_stats ../tests/test_reloc_home_stats.cpp)
    target_link_libraries(test_reloc_home_stats PRIVATE playgta6_core)
    add_test(NAME playgta6_reloc_home_stats_tests COMMAND test_reloc_home_stats)
    add_executable(test_texture_sync_opt ../tests/test_texture_sync_opt.cpp)
    target_link_libraries(test_texture_sync_opt PRIVATE playgta6_core)
    add_test(NAME playgta6_texture_sync_opt_tests COMMAND test_texture_sync_opt)
    add_executable(test_texture_slot_hash_sync ../tests/test_texture_slot_hash_sync.cpp)
    target_link_libraries(test_texture_slot_hash_sync PRIVATE playgta6_core)
    add_test(NAME playgta6_texture_slot_hash_sync_tests COMMAND test_texture_slot_hash_sync)
    add_executable(test_ring_byte_stats ../tests/test_ring_byte_stats.cpp)
    target_link_libraries(test_ring_byte_stats PRIVATE playgta6_core)
    add_test(NAME playgta6_ring_byte_stats_tests COMMAND test_ring_byte_stats)
    add_executable(test_ring_packet_stats ../tests/test_ring_packet_stats.cpp)
    target_link_libraries(test_ring_packet_stats PRIVATE playgta6_core)
    add_test(NAME playgta6_ring_packet_stats_tests COMMAND test_ring_packet_stats)
    add_executable(test_empty_pass_elision ../tests/test_empty_pass_elision.cpp)
    target_link_libraries(test_empty_pass_elision PRIVATE playgta6_core)
    add_test(NAME playgta6_empty_pass_elision_tests COMMAND test_empty_pass_elision)
    add_executable(test_dynamic_cbv_offsets ../tests/test_dynamic_cbv_offsets.cpp)
    target_link_libraries(test_dynamic_cbv_offsets PRIVATE playgta6_core)
    add_test(NAME playgta6_dynamic_cbv_offsets_tests COMMAND test_dynamic_cbv_offsets)
    add_executable(test_dynamic_storage_offsets ../tests/test_dynamic_storage_offsets.cpp)
    target_link_libraries(test_dynamic_storage_offsets PRIVATE playgta6_core)
    add_test(NAME playgta6_dynamic_storage_offsets_tests COMMAND test_dynamic_storage_offsets)
    add_executable(test_bind_group_hot_meta ../tests/test_bind_group_hot_meta.cpp)
    target_link_libraries(test_bind_group_hot_meta PRIVATE playgta6_core)
    add_test(NAME playgta6_bind_group_hot_meta_tests COMMAND test_bind_group_hot_meta)
    add_executable(test_copy_params_cache ../tests/test_copy_params_cache.cpp)
    target_link_libraries(test_copy_params_cache PRIVATE playgta6_core)
    add_test(NAME playgta6_copy_params_cache_tests COMMAND test_copy_params_cache)
    add_executable(test_ring_write_coalescer ../tests/test_ring_write_coalescer.cpp)
    target_link_libraries(test_ring_write_coalescer PRIVATE playgta6_core)
    add_test(NAME playgta6_ring_write_coalescer_tests COMMAND test_ring_write_coalescer)
    add_executable(test_ro_pack_copy_rebind ../tests/test_ro_pack_copy_rebind.cpp)
    target_link_libraries(test_ro_pack_copy_rebind PRIVATE playgta6_core)
    add_test(NAME playgta6_ro_pack_copy_rebind_tests COMMAND test_ro_pack_copy_rebind)
    add_executable(test_ro_pack_cap ../tests/test_ro_pack_cap.cpp)
    target_link_libraries(test_ro_pack_cap PRIVATE playgta6_core)
    add_test(NAME playgta6_ro_pack_cap_tests COMMAND test_ro_pack_cap)
    add_executable(test_ro_pack_direct ../tests/test_ro_pack_direct.cpp)
    target_link_libraries(test_ro_pack_direct PRIVATE playgta6_core)
    add_test(NAME playgta6_ro_pack_direct_tests COMMAND test_ro_pack_direct)
    add_executable(test_boot_ro_pack ../tests/test_boot_ro_pack.cpp)
    target_link_libraries(test_boot_ro_pack PRIVATE playgta6_core)
    add_test(NAME playgta6_boot_ro_pack_tests COMMAND test_boot_ro_pack)
    add_executable(test_ro_pack_reuse ../tests/test_ro_pack_reuse.cpp)
    target_link_libraries(test_ro_pack_reuse PRIVATE playgta6_core)
    add_test(NAME playgta6_ro_pack_reuse_tests COMMAND test_ro_pack_reuse)
    add_executable(test_ring_span_guard ../tests/test_ring_span_guard.cpp)
    target_include_directories(test_ring_span_guard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME playgta6_ring_span_guard_tests COMMAND test_ring_span_guard)
    add_executable(test_profile_windows ../tests/test_profile_windows.cpp)
    target_include_directories(test_profile_windows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME playgta6_profile_windows_tests COMMAND test_profile_windows)
    add_executable(test_flush_page_index ../tests/test_flush_page_index.cpp)
    target_link_libraries(test_flush_page_index PRIVATE playgta6_core)
    add_test(NAME playgta6_flush_page_index_tests COMMAND test_flush_page_index)
    add_executable(test_storage_reuse_lru ../tests/test_storage_reuse_lru.cpp)
    target_include_directories(test_storage_reuse_lru PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME playgta6_storage_reuse_lru_tests COMMAND test_storage_reuse_lru)
    add_executable(test_frame_breakdown ../tests/test_frame_breakdown.cpp)
    target_link_libraries(test_frame_breakdown PRIVATE playgta6_core)
    add_test(NAME playgta6_frame_breakdown_tests COMMAND test_frame_breakdown)
    add_executable(test_window_layout ../tests/test_window_layout.cpp)
    target_include_directories(test_window_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME playgta6_window_layout_tests COMMAND test_window_layout)
    add_executable(test_log_rate_limiter ../tests/test_log_rate_limiter.cpp)
    target_link_libraries(test_log_rate_limiter PRIVATE playgta6_core)
    add_test(NAME playgta6_log_rate_limiter_tests COMMAND test_log_rate_limiter)
    add_executable(test_input_script ../tests/test_input_script.cpp)
    target_link_libraries(test_input_script PRIVATE playgta6_core)
    add_test(NAME playgta6_input_script_tests COMMAND test_input_script)
    add_executable(test_host_input ../tests/test_host_input.cpp)
    target_link_libraries(test_host_input PRIVATE playgta6_core)
    add_test(NAME playgta6_host_input_tests COMMAND test_host_input)
    add_executable(test_keymap ../tests/test_keymap.cpp)
    target_link_libraries(test_keymap PRIVATE playgta6_core)
    add_test(NAME playgta6_keymap_tests COMMAND test_keymap)

    add_executable(test_guest_watch ../tests/test_guest_watch.cpp)
    target_link_libraries(test_guest_watch PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_watch_tests COMMAND test_guest_watch)
    add_executable(test_hw_watch ../tests/test_hw_watch.cpp)
    target_link_libraries(test_hw_watch PRIVATE playgta6_core)
    add_test(NAME playgta6_hw_watch_tests COMMAND test_hw_watch)
    add_executable(test_guest_probe ../tests/test_guest_probe.cpp)
    target_link_libraries(test_guest_probe PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_probe_tests COMMAND test_guest_probe)
    add_executable(test_section_tracker ../tests/test_section_tracker.cpp)
    target_link_libraries(test_section_tracker PRIVATE playgta6_core)
    add_test(NAME playgta6_section_tracker_tests COMMAND test_section_tracker)

    add_executable(test_audio_probes ../tests/test_audio_probes.cpp)
    target_link_libraries(test_audio_probes PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_probes_tests COMMAND test_audio_probes)

    add_executable(test_export_counters ../tests/test_export_counters.cpp)
    target_link_libraries(test_export_counters PRIVATE playgta6_core)
    add_test(NAME playgta6_export_counters_tests COMMAND test_export_counters)

    add_executable(test_guest_boot ../tests/test_guest_boot.cpp)
    target_link_libraries(test_guest_boot PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_boot_tests COMMAND test_guest_boot)

    if(WIN32)
        # The process opts out of Windows 11 efficiency-core-only scheduling when its window is hidden (#2523).
        add_executable(test_host_sleep_qos ../tests/test_host_sleep_qos.cpp os/host_sleep.cpp)
        target_include_directories(test_host_sleep_qos PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME playgta6_host_sleep_qos_tests COMMAND test_host_sleep_qos)

        add_executable(test_minidump_fault ../tests/test_minidump_fault.cpp os/host_sleep.cpp)
        target_include_directories(test_minidump_fault PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME playgta6_minidump_fault_tests COMMAND test_minidump_fault)
        set_tests_properties(playgta6_minidump_fault_tests PROPERTIES
            ENVIRONMENT "PG6_MINIDUMP_STACK_PY=${CMAKE_CURRENT_SOURCE_DIR}/../tools/minidump_stack.py;PG6_MINIDUMP_NO_CDB=1")
        # Guest memory in the dump: present with the provider, absent without it (--no-dump-guest-memory).
        add_test(NAME playgta6_minidump_guest_memory_tests COMMAND test_minidump_fault --region)
        add_test(NAME playgta6_minidump_no_guest_memory_tests COMMAND test_minidump_fault --region-optout)
        add_test(NAME playgta6_minidump_guest_fault_tests COMMAND test_minidump_fault --guest)
        set_tests_properties(playgta6_minidump_guest_fault_tests PROPERTIES
            ENVIRONMENT "PG6_MINIDUMP_STACK_PY=${CMAKE_CURRENT_SOURCE_DIR}/../tools/minidump_stack.py;PG6_MINIDUMP_NO_CDB=1")
        # A thread holding the process heap lock must not freeze the dump (#663).
        add_test(NAME playgta6_minidump_locked_heap_tests COMMAND test_minidump_fault --locked)
        # Watchdog path: every thread's stack printed and an all-thread dump.
        add_test(NAME playgta6_minidump_hang_tests COMMAND test_minidump_fault --hang)
        set_tests_properties(playgta6_minidump_hang_tests PROPERTIES
            ENVIRONMENT "PG6_MINIDUMP_STACK_PY=${CMAKE_CURRENT_SOURCE_DIR}/../tools/minidump_stack.py;PG6_MINIDUMP_NO_CDB=1")

        # End to end: host fault, watchdog hang and stuck report path (backstop) each leave a
        # parseable non-empty minidump within a time bound.
        add_executable(test_minidump_e2e ../tests/test_minidump_e2e.cpp os/host_sleep.cpp)
        target_include_directories(test_minidump_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME playgta6_minidump_e2e_tests COMMAND test_minidump_e2e)
        set_tests_properties(playgta6_minidump_e2e_tests PROPERTIES
            ENVIRONMENT "PG6_MINIDUMP_STACK_PY=${CMAKE_CURRENT_SOURCE_DIR}/../tools/minidump_stack.py;PG6_MINIDUMP_NO_CDB=1")

        # The real playgta6_boot watchdog path (stall seam --test-stall, synthetic image): stacks, dump, report.
        add_executable(test_boot_watchdog_e2e ../tests/test_boot_watchdog_e2e.cpp)
        target_include_directories(test_boot_watchdog_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME playgta6_boot_watchdog_e2e_tests COMMAND test_boot_watchdog_e2e $<TARGET_FILE:playgta6_boot>
                 ${CMAKE_CURRENT_SOURCE_DIR}/../tools/minidump_stack.py)
        # The tests check minidump_stack.py's own output format; a cdb on the machine (CI runners have one)
        # would replace it with cdb's, so pin the built-in parser.
        set_tests_properties(playgta6_boot_watchdog_e2e_tests PROPERTIES ENVIRONMENT PG6_MINIDUMP_NO_CDB=1)
    endif()

    add_executable(test_host_marshallers ../tests/test_host_marshallers.cpp)
    target_link_libraries(test_host_marshallers PRIVATE playgta6_core)
    add_test(NAME playgta6_host_marshallers_tests COMMAND test_host_marshallers)

    add_executable(test_winsock_ordinals ../tests/test_winsock_ordinals.cpp)
    target_link_libraries(test_winsock_ordinals PRIVATE playgta6_core)
    add_test(NAME playgta6_winsock_ordinals_tests COMMAND test_winsock_ordinals)

    add_executable(test_xgameruntime_provider ../tests/test_xgameruntime_provider.cpp)
    target_link_libraries(test_xgameruntime_provider PRIVATE playgta6_core)
    add_test(NAME playgta6_xgameruntime_provider_tests COMMAND test_xgameruntime_provider)

    add_executable(test_xgamesave_local ../tests/test_xgamesave_local.cpp)
    target_link_libraries(test_xgamesave_local PRIVATE playgta6_core)
    add_test(NAME playgta6_xgamesave_local_tests COMMAND test_xgamesave_local)

    add_executable(test_guest_crt_exit ../tests/test_guest_crt_exit.cpp)
    target_link_libraries(test_guest_crt_exit PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_crt_exit_tests COMMAND test_guest_crt_exit)

    add_executable(test_guest_callback_unwind ../tests/test_guest_callback_unwind.cpp)
    target_link_libraries(test_guest_callback_unwind PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_callback_unwind_tests COMMAND test_guest_callback_unwind)

    add_executable(test_audio_downmix ../tests/test_audio_downmix.cpp)
    target_link_libraries(test_audio_downmix PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_downmix_tests COMMAND test_audio_downmix)

    add_executable(test_audio_downmix_and_pacing ../tests/test_audio_downmix_and_pacing.cpp)
    target_link_libraries(test_audio_downmix_and_pacing PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_downmix_and_pacing_tests COMMAND test_audio_downmix_and_pacing)

    add_executable(test_xma_decoder ../tests/test_xma_decoder.cpp)
    target_link_libraries(test_xma_decoder PRIVATE playgta6_core)
    add_test(NAME playgta6_xma_decoder_tests COMMAND test_xma_decoder)

    add_executable(test_xma_bitreader ../tests/test_xma_bitreader.cpp os/xapu_opus.cpp)
    target_include_directories(test_xma_bitreader PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME playgta6_xma_bitreader_tests COMMAND test_xma_bitreader)

    add_executable(test_audio_wav_dump ../tests/test_audio_wav_dump.cpp)
    target_link_libraries(test_audio_wav_dump PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_wav_dump_tests COMMAND test_audio_wav_dump)

    add_executable(test_audio_out ../tests/test_audio_out.cpp)
    target_link_libraries(test_audio_out PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_out_tests COMMAND test_audio_out)

    add_executable(test_audio_report ../tests/test_audio_report.cpp)
    target_link_libraries(test_audio_report PRIVATE playgta6_core)
    add_test(NAME playgta6_audio_report_tests COMMAND test_audio_report)

    add_executable(test_root_descriptor_reloc ../tests/test_root_descriptor_reloc.cpp)
    target_link_libraries(test_root_descriptor_reloc PRIVATE playgta6_core)
    add_test(NAME playgta6_root_descriptor_reloc_tests COMMAND test_root_descriptor_reloc)

    add_executable(test_storage_sparse_sync ../tests/test_storage_sparse_sync.cpp)
    target_link_libraries(test_storage_sparse_sync PRIVATE playgta6_core)
    add_test(NAME playgta6_storage_sparse_sync_tests COMMAND test_storage_sparse_sync)

    add_executable(test_gpu_copy_ropack_ring ../tests/test_gpu_copy_ropack_ring.cpp)
    target_link_libraries(test_gpu_copy_ropack_ring PRIVATE playgta6_core)
    add_test(NAME playgta6_gpu_copy_ropack_ring_tests COMMAND test_gpu_copy_ropack_ring)

    add_executable(test_uav_clear_and_indirect_mesh ../tests/test_uav_clear_and_indirect_mesh.cpp)
    target_link_libraries(test_uav_clear_and_indirect_mesh PRIVATE playgta6_core)
    add_test(NAME playgta6_uav_clear_and_indirect_mesh_tests COMMAND test_uav_clear_and_indirect_mesh)

    add_executable(test_xbox105_and_indirect_view_args ../tests/test_xbox105_and_indirect_view_args.cpp)
    target_link_libraries(test_xbox105_and_indirect_view_args PRIVATE playgta6_core)
    add_test(NAME playgta6_xbox105_and_indirect_view_args_tests COMMAND test_xbox105_and_indirect_view_args)

    add_executable(test_indirect_mesh_telemetry ../tests/test_indirect_mesh_telemetry.cpp)
    target_link_libraries(test_indirect_mesh_telemetry PRIVATE playgta6_core)
    add_test(NAME playgta6_indirect_mesh_telemetry_tests COMMAND test_indirect_mesh_telemetry)

    add_executable(test_uav_home_reloc_and_clamp_batch ../tests/test_uav_home_reloc_and_clamp_batch.cpp)
    target_link_libraries(test_uav_home_reloc_and_clamp_batch PRIVATE playgta6_core)
    add_test(NAME playgta6_uav_home_reloc_and_clamp_batch_tests COMMAND test_uav_home_reloc_and_clamp_batch)

    add_executable(test_home_writeback_freshness ../tests/test_home_writeback_freshness.cpp)
    target_link_libraries(test_home_writeback_freshness PRIVATE playgta6_core)
    add_test(NAME playgta6_home_writeback_freshness_tests COMMAND test_home_writeback_freshness)

    add_executable(test_barrier_pass_filter ../tests/test_barrier_pass_filter.cpp)
    target_link_libraries(test_barrier_pass_filter PRIVATE playgta6_core)
    add_test(NAME playgta6_barrier_pass_filter_tests COMMAND test_barrier_pass_filter)

    add_executable(test_gpu_packet_reduction ../tests/test_gpu_packet_reduction.cpp)
    target_link_libraries(test_gpu_packet_reduction PRIVATE playgta6_core)
    add_test(NAME playgta6_gpu_packet_reduction_tests COMMAND test_gpu_packet_reduction)

    add_executable(test_mesh_pso_dump ../tests/test_mesh_pso_dump.cpp)
    target_link_libraries(test_mesh_pso_dump PRIVATE playgta6_core)
    add_test(NAME playgta6_mesh_pso_dump_tests COMMAND test_mesh_pso_dump)

    add_executable(test_bcpack ../tests/test_bcpack.cpp)
    target_link_libraries(test_bcpack PRIVATE playgta6_core)
    add_test(NAME playgta6_bcpack_tests COMMAND test_bcpack)

    add_executable(test_xbox_scarlett_guest ../tests/test_xbox_scarlett_guest.cpp)
    target_link_libraries(test_xbox_scarlett_guest PRIVATE playgta6_core)
    if(PLAYGTA6_OPUS)
        target_link_libraries(test_xbox_scarlett_guest PRIVATE opus)  # encodes the test packets
    endif()
    add_test(NAME playgta6_xbox_scarlett_guest_tests COMMAND test_xbox_scarlett_guest)

    add_executable(test_frame_capture ../tests/test_frame_capture.cpp)
    target_link_libraries(test_frame_capture PRIVATE playgta6_core)
    add_test(NAME playgta6_frame_capture_tests COMMAND test_frame_capture)

    add_executable(test_program_loader ../tests/test_program_loader.cpp)
    target_link_libraries(test_program_loader PRIVATE playgta6_core)
    add_test(NAME playgta6_program_loader_tests COMMAND test_program_loader)

    # R18: links the checked-in output of `playgta6-recomp export-thunks --only ...`
    # (tests/fixtures/export_thunks, kept in sync with the generator by a Rust test).
    add_executable(test_export_thunks
        ../tests/test_export_thunks.cpp
        ../tests/fixtures/export_thunks/pg6_export_thunks.cpp)
    target_include_directories(test_export_thunks PRIVATE ../tests/fixtures/export_thunks)
    target_link_libraries(test_export_thunks PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_export_thunks_tests COMMAND test_export_thunks)

    add_executable(test_xasync_provider ../tests/test_xasync_provider.cpp)
    target_link_libraries(test_xasync_provider PRIVATE playgta6_core)
    add_test(NAME playgta6_xasync_provider_tests COMMAND test_xasync_provider)

    add_executable(test_xmem_windows ../tests/test_xmem_windows.cpp)
    target_link_libraries(test_xmem_windows PRIVATE playgta6_core)
    add_test(NAME playgta6_xmem_windows_tests COMMAND test_xmem_windows)

    add_executable(test_guest_window ../tests/test_guest_window.cpp)
    target_link_libraries(test_guest_window PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_window_tests COMMAND test_guest_window)

    add_executable(test_compact_slab_reclaim tests/test_compact_slab_reclaim.cpp)
    target_link_libraries(test_compact_slab_reclaim PRIVATE playgta6_core)
    add_test(NAME playgta6_compact_slab_reclaim_tests COMMAND test_compact_slab_reclaim)

    add_executable(test_reader_epochs tests/test_reader_epochs.cpp)
    target_link_libraries(test_reader_epochs PRIVATE playgta6_core)
    add_test(NAME playgta6_reader_epochs_tests COMMAND test_reader_epochs)

    add_executable(test_xmem_slab_reclaim ../tests/test_xmem_slab_reclaim.cpp)
    target_link_libraries(test_xmem_slab_reclaim PRIVATE playgta6_core)
    add_test(NAME playgta6_xmem_slab_reclaim_tests COMMAND test_xmem_slab_reclaim)

    add_executable(test_offline_scope_io ../tests/test_offline_scope_io.cpp)
    target_link_libraries(test_offline_scope_io PRIVATE playgta6_core)
    add_test(NAME playgta6_offline_scope_io_tests COMMAND test_offline_scope_io)

    add_executable(test_xbox_scarlett_slab_evacuate ../tests/test_xbox_scarlett_slab_evacuate.cpp)
    target_link_libraries(test_xbox_scarlett_slab_evacuate PRIVATE playgta6_core)
    add_test(NAME playgta6_xbox_scarlett_slab_evacuate_tests COMMAND test_xbox_scarlett_slab_evacuate)

    add_executable(test_vmem_window_stress ../tests/test_vmem_window_stress.cpp)
    target_link_libraries(test_vmem_window_stress PRIVATE playgta6_core)
    add_test(NAME playgta6_vmem_window_stress_tests COMMAND test_vmem_window_stress)

    # O29: the checked-in output of `playgta6-recomp export-thunks --memory-model window --only ...`
    # (tests/fixtures/export_thunks_window, kept in sync with the generator by a Rust test).
    add_executable(test_window_marshal
        ../tests/test_window_marshal.cpp
        ../tests/fixtures/export_thunks_window/pg6_export_thunks.cpp)
    target_include_directories(test_window_marshal PRIVATE ../tests/fixtures/export_thunks_window)
    target_link_libraries(test_window_marshal PRIVATE playgta6_core)
    add_test(NAME playgta6_window_marshal_tests COMMAND test_window_marshal)

    add_executable(test_guest_window_e2e ../tests/test_guest_window_e2e.cpp)
    target_link_libraries(test_guest_window_e2e PRIVATE playgta6_core)
    add_test(NAME playgta6_guest_window_e2e_tests COMMAND test_guest_window_e2e)

    add_executable(test_fragmented_buffer_flush ../tests/bench_fragmented_buffer_flush.cpp)
    target_link_libraries(test_fragmented_buffer_flush PRIVATE playgta6_core)
    add_test(NAME fragmented_buffer_sparse COMMAND test_fragmented_buffer_flush 2 2 fragmented)
    add_test(NAME fragmented_buffer_unaligned_tail COMMAND test_fragmented_buffer_flush 2 2 fragmented-unaligned)
    add_test(NAME fragmented_buffer_dense COMMAND test_fragmented_buffer_flush 2 1 fragmented-dense)

    add_executable(test_d3d12_xs_exports ../tests/test_d3d12_xs_exports.cpp)
    target_link_libraries(test_d3d12_xs_exports PRIVATE playgta6_core)
    add_test(NAME playgta6_d3d12_xs_exports_tests COMMAND test_d3d12_xs_exports)

    add_executable(test_presentx_hdr_tonemap ../tests/test_presentx_hdr_tonemap.cpp)
    target_link_libraries(test_presentx_hdr_tonemap PRIVATE playgta6_core)
    add_test(NAME playgta6_presentx_hdr_tonemap_tests COMMAND test_presentx_hdr_tonemap)

    add_executable(test_lockfree_device_stats ../tests/test_lockfree_device_stats.cpp)
    target_link_libraries(test_lockfree_device_stats PRIVATE playgta6_core)
    add_test(NAME playgta6_lockfree_device_stats_tests COMMAND test_lockfree_device_stats)

    add_executable(test_wasm_boot ../tests/test_wasm_boot.cpp)
    target_link_libraries(test_wasm_boot PRIVATE playgta6_core)
    add_test(NAME test_wasm_boot COMMAND test_wasm_boot)

    add_executable(test_dstorage_inflater_fast tests/test_dstorage_inflater_fast.cpp)
    target_link_libraries(test_dstorage_inflater_fast PRIVATE playgta6_core)
    add_test(NAME test_dstorage_inflater_fast COMMAND test_dstorage_inflater_fast)

    add_executable(test_dstorage_pipeline ../tests/test_dstorage_pipeline.cpp)
    target_link_libraries(test_dstorage_pipeline PRIVATE playgta6_core)
    add_test(NAME playgta6_dstorage_pipeline_tests COMMAND test_dstorage_pipeline)

    add_executable(test_httpfs_pgim_reader ../tests/test_httpfs_pgim_reader.cpp)
    target_link_libraries(test_httpfs_pgim_reader PRIVATE playgta6_core)
    add_test(NAME playgta6_httpfs_pgim_reader_tests COMMAND test_httpfs_pgim_reader)

    add_executable(test_shard_dispatch ../tests/test_shard_dispatch.cpp)
    target_link_libraries(test_shard_dispatch PRIVATE playgta6_core)
    add_test(NAME test_shard_dispatch COMMAND test_shard_dispatch)

    # Indirect-call dispatch micro-benchmark (O33); CTest runs the smoke variant
    # (no arguments; `bench_indirect_call --full` for numbers).
    add_executable(bench_indirect_call ../tests/bench_indirect_call.cpp)
    target_link_libraries(bench_indirect_call PRIVATE playgta6_core)
    add_test(NAME bench_indirect_call_smoke COMMAND bench_indirect_call)

    # XMem physical-page commit path micro-benchmark (R40); CTest runs the smoke variant
    # (`bench_xmem_map --full [--threads N]` for numbers).
    add_executable(bench_xmem_map ../tests/bench_xmem_map.cpp)
    target_link_libraries(bench_xmem_map PRIVATE playgta6_core)
    add_test(NAME bench_xmem_map_smoke COMMAND bench_xmem_map)

    # XMem write-tracking contention stress test (O33); CTest runs the smoke variant
    # (`bench_xmem_contention --full [--threads N]` for numbers).
    add_executable(bench_xmem_contention ../tests/bench_xmem_contention.cpp)
    target_link_libraries(bench_xmem_contention PRIVATE playgta6_core)
    add_test(NAME bench_xmem_contention_smoke COMMAND bench_xmem_contention)

    # Native executor stream model (gpu/native_exec/stream_model.h, replay_frames.h): no WebGPU,
    # so it runs on every host build.
    add_executable(test_live_pump ../tests/test_live_pump.cpp)
    target_link_libraries(test_live_pump PRIVATE playgta6_core)
    add_test(NAME test_live_pump COMMAND test_live_pump)
    add_executable(test_native_exec_model ../tests/test_native_exec_model.cpp)
    target_link_libraries(test_native_exec_model PRIVATE playgta6_core)
    add_test(NAME test_native_exec_model COMMAND test_native_exec_model)
    add_executable(test_native_exec_quarantine ../tests/test_native_exec_quarantine.cpp)
    target_link_libraries(test_native_exec_quarantine PRIVATE playgta6_core)
    add_test(NAME test_native_exec_quarantine COMMAND test_native_exec_quarantine)
    add_executable(test_overlay_model ../tests/test_overlay_model.cpp)
    target_link_libraries(test_overlay_model PRIVATE playgta6_core)
    add_test(NAME test_overlay_model COMMAND test_overlay_model)
    add_executable(test_screenshot_model ../tests/test_screenshot_model.cpp)
    target_link_libraries(test_screenshot_model PRIVATE playgta6_core)
    target_include_directories(test_screenshot_model PRIVATE ../tests)
    add_test(NAME test_screenshot_model COMMAND test_screenshot_model)
    add_executable(test_native_exec_reflection ../tests/test_native_exec_reflection.cpp)
    target_link_libraries(test_native_exec_reflection PRIVATE playgta6_core)
    add_test(NAME test_native_exec_reflection COMMAND test_native_exec_reflection)
    add_executable(test_native_exec_interstage ../tests/test_native_exec_interstage.cpp)
    target_link_libraries(test_native_exec_interstage PRIVATE playgta6_core)
    add_test(NAME test_native_exec_interstage COMMAND test_native_exec_interstage)
    add_executable(test_blob_cache ../tests/test_blob_cache.cpp)
    target_link_libraries(test_blob_cache PRIVATE playgta6_core)
    add_test(NAME test_blob_cache COMMAND test_blob_cache)
    add_executable(test_data_root ../tests/test_data_root.cpp)
    target_link_libraries(test_data_root PRIVATE playgta6_core)
    add_test(NAME test_data_root COMMAND test_data_root)
    add_executable(test_alias_scratch_model ../tests/test_alias_scratch_model.cpp)
    target_link_libraries(test_alias_scratch_model PRIVATE playgta6_core)
    add_test(NAME test_alias_scratch_model COMMAND test_alias_scratch_model)
    add_executable(test_wgpu_features_and_blit_srgb ../tests/test_wgpu_features_and_blit_srgb.cpp)
    target_link_libraries(test_wgpu_features_and_blit_srgb PRIVATE playgta6_core)
    add_test(NAME playgta6_wgpu_features_and_blit_srgb_tests COMMAND test_wgpu_features_and_blit_srgb)

    # Native WebGPU executor (docs/NATIVE_EXECUTOR_DESIGN.md): consumes the packet stream with Dawn,
    # the WebGPU implementation inside Chrome (BSD-3-Clause). Off by default; when on, the official
    # prebuilt Dawn release for the host is fetched at configure time (pinned by SHA-256, nothing
    # is vendored). The prebuilt libraries are Release builds: use a Release or RelWithDebInfo
    # configuration. PLAYGTA6_DAWN_PATCHED=ON instead builds Dawn's source at the pinned commit with
    # third_party/dawn/*.patch applied, once, into a per-user cache (third_party/dawn/patched_dawn.cmake;
    # needs Windows SDK 10.0.26100 and a long first configure).
    option(PLAYGTA6_NATIVE_EXECUTOR "Build the Dawn-backed native GPU executor (prebuilt Dawn fetched at configure time)" OFF)
    option(PLAYGTA6_DAWN_PATCHED "Build Dawn from the pinned source with third_party/dawn/*.patch instead of fetching the prebuilt release" OFF)
    if(PLAYGTA6_NATIVE_EXECUTOR AND NOT EMSCRIPTEN)
        set(_pg6_dawn_release "https://github.com/google/dawn/releases/download/v20261109.214834")
        set(_pg6_dawn_commit "7435fd87c506828e9b119c0052bfa19a8ba589c5")
        include(FetchContent)
        if(PLAYGTA6_DAWN_PATCHED)
            include(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/dawn/patched_dawn.cmake)
            set(_pg6_dawn_dir "${PG6_PATCHED_DAWN_DIR}")
        else()
            if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
                set(_pg6_dawn_url "${_pg6_dawn_release}/Dawn-${_pg6_dawn_commit}-windows-latest-Release.tar.gz")
                set(_pg6_dawn_sha256 "7570acce74fef379c477a634e8ff86f882ec9bb8f51218a9a1e0930393cb6196")
            elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
                set(_pg6_dawn_url "${_pg6_dawn_release}/Dawn-${_pg6_dawn_commit}-ubuntu-latest-Release.tar.gz")
                set(_pg6_dawn_sha256 "2125482707ba81132ecd356b78418f72d02b55007abc51d4335a91b8b4cae266")
            else()
                message(FATAL_ERROR "PLAYGTA6_NATIVE_EXECUTOR: no pinned prebuilt Dawn for this host")
            endif()
            FetchContent_Declare(dawn_prebuilt
                URL "${_pg6_dawn_url}"
                URL_HASH SHA256=${_pg6_dawn_sha256}
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
            FetchContent_MakeAvailable(dawn_prebuilt)
            set(_pg6_dawn_dir "${dawn_prebuilt_SOURCE_DIR}")
        endif()
        find_package(Threads REQUIRED)
        find_package(Dawn CONFIG REQUIRED PATHS "${_pg6_dawn_dir}" NO_DEFAULT_PATH)

        add_library(playgta6_native_exec STATIC
            gpu/native_exec/native_executor.cpp
            gpu/native_exec/native_exec_formats.cpp
            gpu/native_exec/native_exec_device.cpp
            gpu/native_exec/native_exec_stall_inflight.cpp
            gpu/native_exec/native_exec_memory_journal.cpp
            gpu/native_exec/native_exec_shaders.cpp
            gpu/native_exec/native_exec_layouts.cpp
            gpu/native_exec/native_exec_pipelines.cpp
            gpu/native_exec/native_exec_pipeline_replay.cpp
            gpu/native_exec/native_exec_bind_groups.cpp
            gpu/native_exec/native_exec_resources.cpp
            gpu/native_exec/native_exec_encoder.cpp
            gpu/native_exec/native_exec_dispatch.cpp
            gpu/native_exec/native_exec_pass_encode.cpp
            gpu/native_exec/native_exec_bind_flush.cpp
            gpu/native_exec/native_exec_dump_probe.cpp
            gpu/native_exec/native_exec_present_readback.cpp
            gpu/native_exec/native_exec_stats_json.cpp
            gpu/native_exec/native_window.cpp
            gpu/native_exec/native_gpu_detiler.cpp
        )
        target_include_directories(playgta6_native_exec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(playgta6_native_exec PRIVATE PG6_DAWN_COMMIT="${_pg6_dawn_commit}")
        target_link_libraries(playgta6_native_exec PUBLIC dawn::webgpu_dawn PRIVATE playgta6_core)  # PRIVATE: gpu/gpu_time.cpp (the GPU-time table the boot report prints)

        # `playgta6_boot --window`: the live packet stream goes to the executor (gpu/native_exec/live_pump.h).
        if(TARGET playgta6_boot)
            target_link_libraries(playgta6_boot PRIVATE playgta6_native_exec)
            target_compile_definitions(playgta6_boot PRIVATE PLAYGTA6_NATIVE_EXECUTOR=1)
        endif()
        if(TARGET test_wgpu_features_and_blit_srgb)
            target_link_libraries(test_wgpu_features_and_blit_srgb PRIVATE playgta6_native_exec)
            target_compile_definitions(test_wgpu_features_and_blit_srgb PRIVATE PLAYGTA6_NATIVE_EXECUTOR=1)
        endif()

        add_executable(pg6_native_exec gpu/native_exec/pg6_native_exec_main.cpp)
        target_link_libraries(pg6_native_exec PRIVATE playgta6_native_exec)

        # Writes a tiny synthetic .pg6trace (swapchain clears only, no game data) for tests/native_exec_warp_smoke.py.
        add_executable(gen_native_exec_trace ../tests/gen_native_exec_trace.cpp)
        target_link_libraries(gen_native_exec_trace PRIVATE playgta6_core)

        # Runs on the host's GPU; exits 77 (skipped) when there is no WebGPU adapter.
        add_executable(test_native_executor ../tests/test_native_executor.cpp)
        target_link_libraries(test_native_executor PRIVATE playgta6_native_exec playgta6_core)
        target_include_directories(test_native_executor PRIVATE ../tests)
        add_test(NAME test_native_executor COMMAND test_native_executor)
        set_tests_properties(test_native_executor PROPERTIES SKIP_RETURN_CODE 77)

        # GPU stall watch end to end on Dawn's software (WARP) adapter, never the real GPU: a long compute dispatch
        # stalls the fence, the watcher stops (or recovers) the run. 30+ s, so it skips (77) unless PG6_RUN_GPU_STALL_E2E=1
        # (`PG6_RUN_GPU_STALL_E2E=1 ctest -R test_native_exec_gpu_stall`); CI leaves it off.
        add_executable(test_native_exec_gpu_stall ../tests/test_native_exec_gpu_stall.cpp)
        target_link_libraries(test_native_exec_gpu_stall PRIVATE playgta6_native_exec playgta6_core)
        target_include_directories(test_native_exec_gpu_stall PRIVATE ../tests)
        add_test(NAME test_native_exec_gpu_stall COMMAND test_native_exec_gpu_stall)
        set_tests_properties(test_native_exec_gpu_stall PROPERTIES SKIP_RETURN_CODE 77)

        # Synthetic workloads on Dawn's software (WARP) adapter, never the real GPU, checked byte for byte against a CPU model:
        # compute-pass splitting, per-pass submits and submit budgets, and live / replayed / joined pipelines must not change
        # a byte. A few seconds; exits 77 (skipped) without an adapter.
        add_executable(test_native_exec_warp_correctness ../tests/test_native_exec_warp_correctness.cpp)
        target_link_libraries(test_native_exec_warp_correctness PRIVATE playgta6_native_exec playgta6_core)
        add_test(NAME test_native_exec_warp_correctness COMMAND test_native_exec_warp_correctness)
        set_tests_properties(test_native_exec_warp_correctness PROPERTIES SKIP_RETURN_CODE 77)

        # Dawn D3D12's pooled 4 MiB resource heaps vs ReduceMemoryUsage on WARP: freed only with third_party/dawn/0004
        # (the executor's slack trim, #2419). Exits 77 (skipped) without a D3D12 adapter.
        if(WIN32)
            add_executable(test_dawn_pooled_heap_trim ../tests/test_dawn_pooled_heap_trim.cpp)
            target_link_libraries(test_dawn_pooled_heap_trim PRIVATE dawn::webgpu_dawn)
            if(PLAYGTA6_DAWN_PATCHED)
                target_compile_definitions(test_dawn_pooled_heap_trim PRIVATE PG6_DAWN_PATCHED=1)
            endif()
            add_test(NAME test_dawn_pooled_heap_trim COMMAND test_dawn_pooled_heap_trim)
            set_tests_properties(test_dawn_pooled_heap_trim PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        # Host-side thread budget under --browser-profile on WARP, no game: the executor, compile / replay workers, DirectStorage and
        # XTaskQueue pools, timers and the input sampler driven to their maxima; the guard's own thread count must stay within
        # the budget in the test (#2419, #663). Seconds; exits 77 (skipped) without an adapter.
        add_executable(test_native_exec_thread_budget ../tests/test_native_exec_thread_budget.cpp)
        target_link_libraries(test_native_exec_thread_budget PRIVATE playgta6_native_exec playgta6_core)
        add_test(NAME test_native_exec_thread_budget COMMAND test_native_exec_thread_budget)
        set_tests_properties(test_native_exec_thread_budget PROPERTIES SKIP_RETURN_CODE 77)

        # Dawn D3D12 mid-size resources in heaps of their own on WARP: only with third_party/dawn/0005 and
        # PG6_DAWN_D3D12_OWN_HEAP_MIN_KIB, which the test sets (#2419). Exits 77 (skipped) without a D3D12 adapter.
        if(WIN32)
            add_executable(test_dawn_own_heap_midsize ../tests/test_dawn_own_heap_midsize.cpp)
            target_link_libraries(test_dawn_own_heap_midsize PRIVATE dawn::webgpu_dawn)
            if(PLAYGTA6_DAWN_PATCHED)
                target_compile_definitions(test_dawn_own_heap_midsize PRIVATE PG6_DAWN_PATCHED=1)
            endif()
            add_test(NAME test_dawn_own_heap_midsize COMMAND test_dawn_own_heap_midsize)
            set_tests_properties(test_dawn_own_heap_midsize PROPERTIES SKIP_RETURN_CODE 77)
        endif()

        # CreateBindGroup2 cost per packet through the executor (`bench_native_bind_groups [--groups N]`).
        add_executable(bench_native_bind_groups ../tests/bench_native_bind_groups.cpp)
        target_link_libraries(bench_native_bind_groups PRIVATE playgta6_native_exec playgta6_core)

        # Dawn's per-pass CPU cost in the title's compute/render pass alternation, raw Dawn with toggles (#663).
        # Built on request only (`--target bench_dawn_pass_cost`).
        add_executable(bench_dawn_pass_cost EXCLUDE_FROM_ALL ../tests/bench_dawn_pass_cost.cpp)
        target_link_libraries(bench_dawn_pass_cost PRIVATE dawn::webgpu_dawn)
        if(WIN32)
            target_link_libraries(bench_dawn_pass_cost PRIVATE dxgi)  # --retain reads QueryVideoMemoryInfo
        endif()

        # Tint's peak private commit per title shader module, raw Dawn (#2708). Built on request only
        # (`--target bench_tint_module_memory`).
        add_executable(bench_tint_module_memory EXCLUDE_FROM_ALL ../tests/bench_tint_module_memory.cpp)
        target_include_directories(bench_tint_module_memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(bench_tint_module_memory PRIVATE dawn::webgpu_dawn)
        if(WIN32)
            target_link_libraries(bench_tint_module_memory PRIVATE psapi)
        endif()

        # Host heap cost per shader module / pipeline through raw Dawn on a shader pack's compute WGSL (#2419).
        # Built on request only (`--target bench_dawn_pipeline_mem`); mimalloc is the allocator, as in the boot.
        add_executable(bench_dawn_pipeline_mem EXCLUDE_FROM_ALL ../tests/bench_dawn_pipeline_mem.cpp)
        target_include_directories(bench_dawn_pipeline_mem PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(bench_dawn_pipeline_mem PRIVATE dawn::webgpu_dawn playgta6_core)
        if(TARGET playgta6_host_alloc)
            target_link_libraries(bench_dawn_pipeline_mem PRIVATE playgta6_host_alloc)
        endif()

        # Standalone cross-GPU Dawn WGSL compute GFX10 detiler (unit checks + GPU pixel readback).
        add_executable(test_native_gpu_detiler ../tests/test_native_gpu_detiler.cpp)
        target_link_libraries(test_native_gpu_detiler PRIVATE playgta6_native_exec playgta6_core)
        target_include_directories(test_native_gpu_detiler PRIVATE ../tests)
        add_test(NAME test_native_gpu_detiler COMMAND test_native_gpu_detiler)
        set_tests_properties(test_native_gpu_detiler PROPERTIES SKIP_RETURN_CODE 77)

        # The WGSL prelude (gpu/rt_bvh.h) compiled by Dawn/Tint and run on the GPU against the CPU twin.
        add_executable(test_rt_bvh_gpu ../tests/test_rt_bvh_gpu.cpp)
        target_link_libraries(test_rt_bvh_gpu PRIVATE playgta6_native_exec playgta6_core)
        target_include_directories(test_rt_bvh_gpu PRIVATE ../tests)
        add_test(NAME test_rt_bvh_gpu COMMAND test_rt_bvh_gpu)
        set_tests_properties(test_rt_bvh_gpu PROPERTIES SKIP_RETURN_CODE 77)

        # Dawn's D3D12 backend compiles shaders with DXC (as Chrome does) and loads dxcompiler.dll /
        # dxil.dll from the executable's directory: fetch the official DXC release (NCSA/MIT, dxil.dll
        # under Microsoft's redistributable licence) and copy both next to every executable.
        if(WIN32)
            FetchContent_Declare(dxc_prebuilt
                URL "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/dxc_2026_09_29.zip"
                URL_HASH SHA256=ad31b1fc8443175d204f77a611fdb3ef2ec42759bdc2f1167368de24a4a7e7f1
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
            FetchContent_MakeAvailable(dxc_prebuilt)
            foreach(_t pg6_native_exec test_native_executor test_native_exec_gpu_stall test_native_exec_warp_correctness test_dawn_pooled_heap_trim test_dawn_own_heap_midsize test_native_exec_thread_budget bench_native_bind_groups bench_dawn_pass_cost bench_tint_module_memory test_native_gpu_detiler test_rt_bvh_gpu test_wgpu_features_and_blit_srgb playgta6_boot)
                add_custom_command(TARGET ${_t} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${dxc_prebuilt_SOURCE_DIR}/bin/x64/dxcompiler.dll"
                        "${dxc_prebuilt_SOURCE_DIR}/bin/x64/dxil.dll"
                        "$<TARGET_FILE_DIR:${_t}>")
            endforeach()
        endif()
    endif()
endif()

if(EMSCRIPTEN AND PLAYGTA6_WASM_TESTS)
    # Same memory model as the browser runtime (MEMORY64, pthreads, 16 GiB max, sbrk fenced below
    # the guest pool); -fexceptions because test fault handlers throw. The host_* imports that
    # os_shim.cpp declares are resolved by a Node-side JS library instead of the page's glue.
    set(PLAYGTA6_WASM_TEST_JS_LIBRARY "${CMAKE_CURRENT_SOURCE_DIR}/../tools/wasm_test_support/host_imports.js"
        CACHE FILEPATH "JS library providing the env.host_* imports for Node-run wasm64 tests")
    target_compile_options(playgta6_core PUBLIC -pthread -sMEMORY64=1 -fexceptions)
    # The browser's process arena is the whole 12 GiB guest pool, which leaves no room for the extra
    # arenas several tests create next to it (offset-arena, rebase and multi-arena checks): tests
    # get a 4 GiB process arena instead (vmem.h: sizes are build parameters), 8 GiB stay free.
    target_compile_definitions(playgta6_core PUBLIC
        PLAYGTA6_PROCESS_GUEST_SPACE_SIZE=4294967296ULL
        PLAYGTA6_WASM_TESTS=1)
    get_directory_property(_pg6_wasm_targets BUILDSYSTEM_TARGETS)
    foreach(_t IN LISTS _pg6_wasm_targets)
        get_target_property(_type ${_t} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            set_target_properties(${_t} PROPERTIES SUFFIX ".js")
            target_link_options(${_t} PRIVATE
                -pthread -sMEMORY64=1 -fexceptions
                -sPTHREAD_POOL_SIZE=24
                -sPROXY_TO_PTHREAD=1
                -sEXIT_RUNTIME=1
                -sSTACK_SIZE=1MB
                -sALLOW_MEMORY_GROWTH=1
                -sMAXIMUM_MEMORY=16GB
                -Wl,--wrap=sbrk
                -sENVIRONMENT=node
                -sERROR_ON_UNDEFINED_SYMBOLS=1
                -sNODERAWFS=1  # tests read tests/fixtures from the host, like the native build
                --js-library=${PLAYGTA6_WASM_TEST_JS_LIBRARY}
            )
            set_property(TARGET ${_t} APPEND PROPERTY LINK_DEPENDS "${PLAYGTA6_WASM_TEST_JS_LIBRARY}")
        endif()
    endforeach()
endif()
