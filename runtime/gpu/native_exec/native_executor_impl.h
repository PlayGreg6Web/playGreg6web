#pragma once
// Private definition of NativeExecutor::Impl shared by native_exec_*.cpp translation units.
#include "gpu/native_exec/mesh_output_model.h"
#include "gpu/native_exec/native_executor_types.h"

namespace playgta6::gpu::native_exec {

struct NativeExecutor::Impl {
    struct Encoder;          // defined in native_executor_encoder.h
    struct HelperCopyScope;  // defined in native_executor_encoder.h
    RemapState remap;
    BgScratch bg_scratch;
    AliasKernels ak;
    ExecutorOptions options;
    bool exiting = false;  // skip_host_teardown(): the destructor leaves the host-side state to the process exit
    BlobCache blob_cache;  // before the device: Dawn may call the hooks until the device is gone
    wgpu::Instance instance;
    std::unique_ptr<dawn::native::Instance> native_instance;  // --adapter warp: enumerates the CPU adapter
    wgpu::Adapter adapter_handle;
    std::optional<AdapterIdentity> run_adapter;  // the first device's adapter: the only one a recovery accepts
    wgpu::Device device;
    wgpu::Queue queue;
    AdapterDescription adapter;
    ExecutorStats stats;
    DeviceFeatures features;
    uint32_t max_workgroups_per_dim = 65535;
    uint64_t storage_offset_align = 256;  // minStorageBufferOffsetAlignment
    StageLimits stage_limits;  // the device's per-stage binding limits (fit_pipeline_layout)
    layout_limits::OverLimitTable layout_over_limit;  // pipelines over a limit, by shader hash (note_layout_fit)
    uint64_t fit_dummy_owner = 0;
    uint64_t frame_count = 0;
    uint64_t scene_frames_seen = 0;        // 1-based frames after first frame with >= kSceneEntryDrawThreshold draws
    uint64_t scene_frame_draws_start = 0;  // stats.draws at start of current frame
    bool scene_entered = false;
    std::atomic<bool> lost{false};  // set by Dawn's device-lost callback (any thread)
    bool blob_cache_opened = false;

    // ---- GPU stall watch (gpu_stall_model.h) ----
    // A fence of our own is signaled on Dawn's D3D12 queue after every tracked submit; a watcher thread
    // reports a stall once the GPU has completed nothing for the threshold, writes the stall record (the
    // oldest unfinished submit, its pipelines, the guest's null-bind counters) and runs the action: Stop
    // (the pump thread is probably blocked inside Dawn waiting for a command allocator, so the host is told
    // through options.on_gpu_stall and the device is removed so the waits return), Recover (remove the device;
    // the device-loss recovery runs) or Report (log and count only).
    std::atomic<uint64_t> gpu_stall_events{0};
    std::atomic<uint64_t> gpu_stall_removals{0};
    std::atomic<uint64_t> gpu_stall_stops{0};
    std::atomic<bool> gpu_stall_stop{false};  // a Stop stall fired: the run ends (ensure_device / poll make it fatal)
    std::atomic<uint64_t> gpu_stall_max_ns{0};
    uint64_t gpu_stall_threshold = 0;         // set by stall_attach (options, PG6_GPU_STALL_MS, default)
    GpuStallAction gpu_stall_action = GpuStallAction::Stop;
    mutable std::mutex stall_record_mu;
    std::string gpu_stall_last;               // the last stall's record (JSON object), under stall_record_mu
    std::mutex inflight_mu;                   // inflight: the watcher thread reads it while the executor thread may be blocked
#ifdef _WIN32
    std::mutex stall_mu;
    std::condition_variable stall_cv;
    std::thread stall_thread;
    bool stall_stop = false;
    bool stall_configured = false;
    GpuStallMonitor stall_mon{0, GpuStallAction::Stop};
    Microsoft::WRL::ComPtr<ID3D12Device> stall_device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> stall_queue;
    Microsoft::WRL::ComPtr<ID3D12Fence> stall_fence;
    uint64_t stall_signaled = 0;
#endif
    void stall_attach();
    void stall_detach();
    void stall_shutdown();
    void stall_wake();
    void stall_signal();
#ifdef _WIN32
    void stall_loop();
    void stall_fire(const GpuStallMonitor::Step& st, uint64_t completed, uint64_t signaled, ID3D12Device5* d5);
#endif
    std::string stall_build_record(GpuStallAction action, uint64_t stalled_ns, uint64_t completed, uint64_t signaled);
    bool fail_stall();
    // Swapchain: an offscreen texture headless, a configured surface with a window.
    std::unique_ptr<NativeWindow> window;
    wgpu::Surface surface;
    wgpu::TextureFormat swap_format = wgpu::TextureFormat::BGRA8Unorm;  // Chrome's preferred canvas format on Windows
    uint32_t swap_width = 0, swap_height = 0;  // the canvas (surface / offscreen texture) size
    bool surface_configured = false;
    SurfaceState surface_state;  // reconfigure state machine (window_script.h)
    WindowScriptRunner script;
    uint64_t script_start_ns = 0;
    bool probe_pending = false;
    // Screenshots (F12 / --screenshot-at): the stream image of a present is copied into a read-back buffer
    // inside that frame's submit, mapped asynchronously (delivered by ProcessEvents, never waited for), then
    // converted / PNG-encoded / written on a short-lived worker thread. The pump thread only ever sets the
    // window title.
    std::filesystem::path shot_dir;
    size_t shot_next = 0;  // index into options.screenshot_at
    std::mutex shot_mu;
    std::vector<std::thread> shot_threads;
    std::atomic<uint64_t> shot_saved{0}, shot_failed{0};
    std::atomic<bool> shot_done{false};
    std::string shot_last_path;  // under shot_mu
    std::string last_title;
    uint64_t shot_title_until_ns = 0;
    wgpu::Texture offscreen;
    // The stream's own render target (WgpuSwapchain `_streamFormat` + intermediate texture): used when the
    // stream format is not a canvas format, or the stream size differs from the canvas size. Presenting
    // then blits it into the canvas (blit_model.h). Otherwise the stream renders into the canvas directly.
    wgpu::TextureFormat stream_format = wgpu::TextureFormat::BGRA8Unorm;
    uint32_t stream_w = 0, stream_h = 0;
    wgpu::Texture intermediate;
    wgpu::TextureView intermediate_view;
    wgpu::TextureFormat intermediate_format = wgpu::TextureFormat::Undefined;
    uint32_t intermediate_w = 0, intermediate_h = 0;
    BlitPipelineCache blit_cache;
    bool surface_srgb_view_supported = false;
    // Per-frame state (wgpu_worker.js _resetFrameState).
    ClearValue clear_color = kDefaultClearColor;
    std::vector<PassCmd> pass_cmds;
    // flush_readbacks_now's head (the commands up to the last read-back). Both vectors keep their capacity
    // across frames: Dawn handles do not move noexcept, so every regrowth copies the commands (AddRef / Release).
    std::vector<PassCmd> flush_head;
    std::unordered_map<uint32_t, BufferEntry> buffers;
    std::unordered_map<uint32_t, TextureEntry> textures;
    // Bind group creation looks every entry's resource up by id: a direct-mapped cache of the map nodes
    // (stable addresses until erased) skips the hash chain. Every erase / clear of the map drops the id.
    IdCache<BufferEntry> buffer_ids;
    IdCache<TextureEntry> texture_ids;
    // ClearTexture (clear_model.h): textures whose zeroing is encoded at the start of the next
    // encoder that is submitted (or flushed before a write that needs it).
    std::unordered_map<uint32_t, PendingClear> pending_clears;
    wgpu::Buffer zero_buffer;  // CopySrc, never written: Dawn zero-initializes it
    std::unordered_map<uint32_t, wgpu::Sampler> samplers;
    std::unordered_map<uint32_t, ShaderRef> shaders;
    std::unordered_map<uint32_t, BglEntry> bgls;
    std::unordered_map<uint32_t, PlEntry> pipeline_layouts;
    std::unordered_map<uint64_t, wgpu::BindGroupLayout> layouts_by_content;
    std::unordered_map<uint32_t, RenderPipelineEntry> render_pipelines;
    std::unordered_map<uint32_t, ComputePipelineEntry> compute_pipelines;
    std::unordered_map<uint32_t, wgpu::BindGroup> bind_groups;
    // Dummy resources by shape (dummy_resource): a = size / sampler kind / texture shape, owner + binding for
    // the per-(owner, binding) writable ones. Built per bind group entry, so no string keys.
    std::unordered_map<DummyKey, wgpu::Buffer, DummyKeyHash> dummy_buffers;
    std::unordered_map<DummyKey, wgpu::Sampler, DummyKeyHash> dummy_samplers;
    std::unordered_map<DummyKey, wgpu::TextureView, DummyKeyHash> dummy_views;
    // Buffer aliasing (view_alias_model.h, alias_scratch_model.h): bind group handle -> its buffer bindings;
    // bounded 1/4-step scratch pool with post-submit idle & soft-budget eviction.
    std::unordered_map<const void*, std::shared_ptr<BgInfo>> bg_infos;
    std::unordered_map<const void*, TexViewMeta> view_meta;  // every created texture view -> its subresource range
    AliasScratchPool<wgpu::Buffer> alias_scratch_pool;
    std::unordered_map<std::string, std::vector<AliasTexEntry>> alias_tex_pool;  // twin textures by shape
    std::unordered_map<std::string, size_t> alias_tex_used;
    // Destroyed objects the handle-keyed caches above may still reference (memory_model.h): purged from
    // view_meta / bg_infos once no recorded pass command can need them (purge_retired).
    RetiredSet<wgpu::Texture> retired_tex;
    RetiredSet<wgpu::Buffer> retired_buf;
    RetiredSet<wgpu::BindGroup> retired_bg;
    // GPU / process memory and live object counts over the run (sample_memory).
    MemoryTimeline mem_timeline;
    uint64_t mem_t0_ns = now_ns();
    std::vector<wgpu::Texture> dummy_textures;
    std::set<uint32_t> depth_twin_sources;  // texture ids that own a depth twin
    std::set<uint32_t> norm_twin_sources;   // texture ids that own a norm16 float twin
    std::unordered_map<uint32_t, wgpu::RenderPipeline> norm_copy_pipelines;  // source format * 2 + (f32 target)
    std::set<uint32_t> float_depth_twin_sources;  // texture ids that own a float -> depth twin
    wgpu::RenderPipeline float_depth_copy_pipeline;
    std::set<uint32_t> rgb9e5_twin_sources;       // texture ids that own an R32Uint -> rgba16float (RGB9E5) twin
    wgpu::RenderPipeline rgb9e5_copy_pipelines[2];  // [0]=2D, [1]=3D
    std::unordered_map<uint32_t, wgpu::RenderPipeline> depth_copy_pipelines;  // DepthRead * 256 + source format
    wgpu::BindGroupLayout empty_layout;
    wgpu::ShaderModule empty_fragment;
    static constexpr size_t kMaxInterstageModuleCache = 1024;
    std::unordered_map<std::string, InterstageFsCacheEntry> interstage_fs_cache;
    std::unordered_map<std::string, wgpu::ShaderModule> interstage_vs_cache;
    wgpu::ShaderModule error_vertex_module;
    wgpu::ShaderModule error_compute_module;
    wgpu::RenderPipeline error_render_pipe;    // error_render_placeholder
    wgpu::ComputePipeline error_compute_pipe;  // error_compute_placeholder
    // Bind groups (by id) Dawn rejected at creation: never encoded; the draws / dispatches they were set
    // for are skipped (Encoder::invalid_binds).
    std::unordered_set<uint32_t> invalid_bind_group_ids;
    // Bind groups (by id) with an entry bound as its dummy because no view of the texture has the layout
    // entry's dimension: the draws / dispatches using them are counted per pipeline (view_dim_dummy_pipelines).
    std::unordered_set<uint32_t> view_dim_dummy_bg_ids;
    // Bind groups (by id) with entries bound as their dummy for an integer view on a float entry (or the
    // reverse), and the stage slots the draws / dispatches using them recorded (sample_type_hints_model.h).
    std::unordered_map<uint32_t, std::shared_ptr<const std::vector<SampleTypeDummy>>> sample_type_dummy_bgs;
    SampleTypeHints sample_type_hints;
    std::shared_ptr<WgslPack> pack;  // shared with the shader workers
    // Shader workers (live mode, shader_workers.h) and the pipelines waiting for their shaders: the
    // packet (with the pipeline layout as it was at packet time and the shader entries) is replayed
    // once the shaders are ready, by pump_deferred() between packets or by a draw that needs it.
    ShaderWorkers shader_workers;
    bool use_shader_workers = false;
    std::unordered_map<uint32_t, DeferredPipe> deferred_render, deferred_compute;
    uint64_t deferred_seen_completed = 0;
    // Compile concurrency cap (compile_cap_model.h, g_gate): what pump_deferred saw of the finished compiles.
    uint64_t deferred_seen_ended = 0;
    uint64_t gate_events_ns = 0;
    // Bounded live pack-backed ShaderModule LRU (shader_module_lru.h) + bounded shader worker backlog.
    static constexpr uint64_t kMaxShaderWorkerBacklog = 16;
    ShaderModuleLru shader_module_lru;
    std::vector<ShaderRef> pending_worker_shaders;
    std::unordered_set<uint32_t> shader_lru_pinned_scratch;
    std::atomic<uint64_t> shader_jobs_inflight{0};
    bool deferred_has_pending_shaders = false;
    uint64_t shader_evictions_since_collect = 0;
    uint64_t shader_evicted_wgsl_since_collect = 0;
    static constexpr uint64_t kShaderCollectWgslBytes = uint64_t{1} << 20;
    // Byte budget of the live pack-backed modules, as their WGSL size (Tint keeps ~65x that per module, so the
    // default 8 MiB is ~0.5 GiB of host heap; 32 multi-MB shaders were GiBs, #2419). PG6_SHADER_LRU_WGSL_MIB=0:
    // the count cap only.
    uint64_t shader_lru_max_wgsl_bytes = [] {
        uint64_t mib = 8;
        if (const char* v = std::getenv("PG6_SHADER_LRU_WGSL_MIB")) mib = std::strtoull(v, nullptr, 10);
        return mib << 20;
    }();
    uint64_t shader_modules_evicted_count = 0;
    // Uncaptured device errors raised on a shader worker thread: drained into the stats by the queue thread.
    std::mutex worker_error_mu;
    std::vector<std::string> worker_errors;  // the first few messages
    uint64_t worker_error_count = 0;
    uint64_t worker_errors_logged = 0;
    // Reflection loader (web/workers/reflection_loader.js ReflectionRegistry) and the layouts a v1
    // pipeline was built with (`_pipelineBindGroupLayouts` / `_pipelineReflectionGroups` and the compute twins).
    reflect::ReflectionRegistry reflection;
    std::unordered_map<uint32_t, ReflectedLayout> reflected_render, reflected_compute;
    std::unordered_map<std::string, wgpu::BindGroupLayout> manifest_bgls;  // by layout id hex

    // ---- milestone 2 state ----
    GuestMemory guest_mem;
    bool negotiated_limits_applied = false;  // the device was created with the raised limits
    std::vector<Impl_ReadbackEntry> recorded_readbacks;  // recorded into the encoder being built
    bool readback_flush_wanted = false;
    uint64_t pending_maps = 0;  // read-back / timer map callbacks not delivered yet
    bool early_flushed = false;  // a read-back flush already submitted work of this frame
    std::unordered_map<uint32_t, uint64_t> compute_hash;  // GPU-time key of a compute pipeline
    // A compute pipeline built from an inline WGSL module (compute_hash 0): the module's text hash, so the
    // in-flight record tells the runtime's helper shaders apart.
    std::unordered_map<uint32_t, uint64_t> compute_inline_hash;
    void note_compute_hash(uint32_t id, const ShaderEntry& cs);
    std::unordered_set<uint32_t> compute_bind_groups;     // v1 bind groups made for a compute pipeline
    wgpu::Sampler default_filtering_sampler;  // getOrCreateDefaultSampler('filtering')
    // layout:'auto' bind group remap (_getOrCreateRemappedBindGroup)
    std::unordered_map<uint32_t, std::shared_ptr<BgDesc>> bg_descs;
    std::unordered_map<uint32_t, std::shared_ptr<const BgUsage>> bg_usage;  // groups with storage-capable resources
    // Snapshot copies (flush_binds): scratch buffers / textures reused by every split (the queue runs the
    // copies and the passes reading them in order), indexed by their use within one split.
    std::vector<wgpu::Buffer> snap_buffers;
    std::vector<wgpu::Buffer> snap_free;  // snapshot buffers of finished encoders, reused (queue order keeps it safe)
    // Zero-padded twins of remapped buffer ranges shorter than the WGSL's minimum (min_size_twins), by
    // slot within one remapped group; refilled in encoder order where each group is bound.
    std::vector<wgpu::Buffer> min_twins_render, min_twins_compute;
    uint64_t remap_min_size_logged = 0, remap_invalid_logged = 0;
    // Dummies for unreferenced buffer bindings (flush_binds): one per slot of a draw / dispatch, writable and
    // read-only ones apart (a buffer used both ways in one render pass is a usage-scope conflict of its own).
    std::vector<wgpu::Buffer> unref_dummy_w, unref_dummy_r;
    bool binding_access_on = std::getenv("PG6_NO_BINDING_ACCESS") == nullptr;
    // PG6_ALIAS_SHARE=1 / =0 overrides ExecutorOptions::alias_share_copies (same-binary A/B)
    int alias_share_env = [] {
        const char* v = std::getenv("PG6_ALIAS_SHARE");
        return v && *v ? (*v == '0' ? 0 : 1) : -1;
    }();
    std::unordered_map<std::string, std::vector<wgpu::Texture>> snap_textures;
    size_t snap_texture_count = 0;
    std::unordered_map<uint32_t, AutoLayoutMeta> compute_meta;
    std::unordered_set<uint32_t> comparison_samplers;
    std::unordered_map<std::string, RemapCacheEntry> remap_cache;
    uint64_t pipeline_gen_counter = 0;
    wgpu::Sampler fallback_samplers[3];  // getOrCreateDefaultSampler: filtering, non-filtering, comparison
    d3d12_guest::GpuTimeTable* time_table = nullptr;
    std::unique_ptr<d3d12_guest::GpuTimeRing> time_ring;
    std::vector<TimerSlot> timer_slots;
    // Guest query heaps (kGpuOpcodeCreateQuerySet) and the occlusion pool with its fold pipeline.
    std::unordered_map<uint32_t, std::shared_ptr<GuestQuerySet>> query_sets;
    wgpu::QuerySet occ_pool;
    wgpu::Buffer occ_pool_resolve;  // kOcclusionPoolSlots x u64 (QueryResolve | Storage)
    wgpu::ComputePipeline occ_fold_pipeline;
    std::vector<GuestOcclusionQuery> occ_carry;  // occlusion queries still active when their encoder was submitted
    void snapshot_blob_stats();

    // ---- strict validation (--gpu-validation) ----
    std::mutex validation_mutex;
    std::map<std::string, ValidationEntry> validation_errors;
    uint64_t validation_total = 0;
    uint64_t validation_scoped_packets = 0;
    uint64_t validation_packet_index = 0;
    uint64_t validation_cur_packet = 0;
    uint16_t validation_cur_opcode = 0;
    void record_validation(const char* kind, const std::string& text, uint64_t packet, uint16_t opcode);

    // ---- diagnostic error scopes (--gpu-error-scopes, error_scope_model.h) ----
    ErrorScopeLog error_scope_log;
    DeviceErrorKinds device_error_kinds;  // every uncaptured error by kind (always on)
    // The device's buffer binding-size limits (fit_buffer_binding); the WebGPU defaults until the device says.
    uint64_t max_uniform_binding = 65536, max_storage_binding = 134217728;
    uint16_t cur_opcode = 0;              // the packet in flight, for device_error_kinds
    std::atomic<uint64_t> error_scoped_total{0};  // scoped errors recorded (drives the auto mode's cut-off)
    // Device errors nothing attributed (uncaptured on this thread, or caught by a packet scope) and the present
    // of the latest one: they arm the auto scopes for a window (error_scope_active).
    uint64_t unattributed_errors = 0, last_unattributed_present = 0;
    std::string render_pipeline_ctx(uint32_t id) const;
    std::string compute_pipeline_ctx(uint32_t id) const;
    std::string frame_scope_context() const;
    std::string packet_scope_context(const Packet& p) const;

    // ---- setup ----
    static AdapterIdentity identity_of(const wgpu::Adapter& a);
    bool create_instance(CreateStatus* status, std::string* error);
    bool create_surface(std::string* error);
    bool init(CreateStatus* status, std::string* error);
    bool acquire_device(CreateStatus* status, std::string* error);
    void setup_timers(bool adapter_has_feature);
    void create_offscreen();
    wgpu::PresentMode pick_present_mode();
    std::string present_mode_name;
    uint64_t cap_anchor_ns = 0;
    void apply_frame_cap();
    bool present_mode_known = false;
    wgpu::PresentMode present_mode = wgpu::PresentMode::Fifo;
    void configure_surface(uint32_t w, uint32_t h);
    bool blit_active() const;

    // ---- stats overlay (overlay_model.h): drawn after every copy of the guest's frame, never read back ----
    bool overlay_on = false;
    bool overlay_dirty = false;
    bool have_last_frame = false;  // the intermediate texture holds the last presented stream image
    OverlayHistory ov_hist;
    uint64_t ov_last_present_ns = 0, ov_last_draws = 0, ov_redraw_ns = 0, ov_gpu_sample_ns = 0, ov_snapshot_ns = 0;
    uint64_t ov_gpu_frames = 0, ov_gpu_total_ns = 0;
    double ov_gpu_ms = -1;
    int64_t ov_underruns = -1;
    std::string ov_fault;
    std::string ov_banner;  // the stop message, drawn even with the stats overlay off
    wgpu::Texture ov_tex;
    wgpu::TextureView ov_view;
    uint32_t ov_tex_w = 0, ov_tex_h = 0;
    wgpu::Sampler ov_sampler;
    wgpu::RenderPipeline ov_pipeline;
    wgpu::TextureFormat ov_pipeline_format = wgpu::TextureFormat::Undefined;
    wgpu::BindGroup ov_bg;
    OverlayStatus overlay_status();
    void encode_overlay(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view);
    void overlay_idle_redraw();
    void ensure_intermediate();
    void encode_blit(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view,
                     bool target_view_is_srgb = false);

    // ---- --show-target: present any render target / texture instead of the swapchain image ----
    // Read-only: the frame is encoded and the digest copy taken exactly as without it; afterwards one more
    // pass draws the chosen texture over the canvas (letterboxed, black bars). The guest's frame is unchanged.
    std::optional<ShowTargetSpec> show_spec;        // --show-target / set_show_target
    std::vector<PassTarget> frame_passes;           // the render passes encoded for the presented frame
    uint32_t frame_pass_count = 0;
    std::vector<TargetRef> show_candidates;         // the hotkey cycle list (render targets of the last frame)
    bool show_manual = false;                       // a hotkey took over from the selector
    std::optional<TargetRef> show_manual_target;    // nullopt = off (swapchain)
    int64_t show_manual_layer = -1, show_manual_mip = -1;
    std::optional<TargetRef> show_last;             // what the last present showed
    ShowTexture show_last_tex;
    ShowSubresource show_last_sub;
    std::string show_label;                         // title overlay text of the last present ("" = nothing shown)
    wgpu::RenderPipeline show_pipe[2];
    wgpu::BindGroupLayout show_bgl[2];
    wgpu::Buffer show_ub;
    wgpu::TextureFormat show_pipe_format = wgpu::TextureFormat::Undefined;
    bool ensure_show_pipeline(bool ms);
    void build_show_pipeline(bool ms, wgpu::TextureFormat fmt, wgpu::RenderPipeline* pipe, wgpu::BindGroupLayout* bgl,
                             bool volume = false);
    std::string window_title() const;
    void set_show_label(const std::string& label);
    bool encode_show_target(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view);
    void show_hotkeys(uint32_t bits);

    // ---- --dump-targets-at: every render / storage target of a frame as PNG + value stats (target_dump_model.h) ----
    // Read-only like --show-target: after the frame (and the digest / screenshot copies) each target is drawn raw
    // into an rgba16float copy that is read back; the guest's resources and passes are untouched.
    DumpCounters dump_counters_now() const;
    std::vector<DumpPass> dump_passes;   // the render passes of the frame being dumped
    std::vector<DumpStorage> dump_storage;  // storage textures written by the frame's dispatches
    // Targets reused later in the frame end up holding the last writer's values, so the end-of-frame copies alone
    // cannot show what an earlier stage produced: each run of passes drawing to the same attachments is also
    // copied when it ends (the next pass draws elsewhere), with the storage textures written since the last run end.
    std::vector<DumpRunEnd> dump_run_ends;
    std::vector<DumpStorage> dump_run_storage;  // storage written since the last run end
    DumpCounters frame_start_counters;      // the counters when the frame being built began
    wgpu::RenderPipeline dump_pipe[3];  // 2d, multisampled, 3d
    wgpu::BindGroupLayout dump_bgl[3];
    std::atomic<uint64_t> dump_saved{0}, dump_failed{0};
    bool dump_wanted_now() const;
    void dump_note_pass(const BeginPassCmd& b);
    void dump_note_run_end(wgpu::CommandEncoder& enc);
    void dump_note_dispatch(const Encoder& e);
    // What each executed draw / dispatch of a dumped frame bound: pipeline hash and the textures of its groups
    // (stream ids, "w" = written as storage). Keyed by the number of render passes begun before it.
    std::vector<DumpWork> dump_work;
    std::vector<std::pair<TargetRef, uint32_t>> dump_sampled;  // textures the frame's work bound (first use: passes begun)
    std::unordered_map<const void*, uint32_t> dump_tex_ids;  // texture handle -> stream id (rebuilt on a miss)
    uint32_t dump_tex_id(const void* h);
    template <class Enc>
    void dump_note_work(const Enc& e, bool dispatch, const std::string& args = {}) {
        if (!dump_wanted_now() || dump_work.size() >= 4000) return;
        uint64_t hash = 0;
        if (dispatch) {
            auto h = e.active_compute ? compute_hash.find(*e.active_compute) : compute_hash.end();
            if (h != compute_hash.end()) hash = h->second;
        } else if (e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end()) hash = it->second.perf_hash;
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s 0x%016llx", dispatch ? "dispatch" : "draw", static_cast<unsigned long long>(hash));
        std::string s = buf;
        if (!args.empty()) s += " " + args;  // the draw's kind and counts
        for (uint32_t g = 0; g < Enc::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g))) continue;
            const auto& u = e.want[g].usage;
            s += " g" + std::to_string(g) + "[";
            auto bit = bg_infos.find(e.want[g].group.Get());
            const std::vector<wgpu::BindGroupEntry>* ents =
                bit != bg_infos.end() && bit->second ? &bit->second->entries : u ? &u->entries : nullptr;
            if (!ents) {
                s += "?]";
                continue;
            }
            bool first = true;
            for (const wgpu::BindGroupEntry& be : *ents) {
                std::string item;
                if (be.textureView) {
                    auto mit = view_meta.find(be.textureView.Get());
                    const void* th = mit != view_meta.end() ? mit->second.tex.Get() : nullptr;
                    const uint32_t id = th ? dump_tex_id(th) : 0;
                    item = "b" + std::to_string(be.binding) + "=tex" + (id ? std::to_string(id) : std::string("?"));
                    if (id && mit != view_meta.end()) {
                        const TargetRef r{id, false, mit->second.base_mip, mit->second.base_layer};
                        bool seen = false;
                        for (const auto& [sr, sa] : dump_sampled) seen = seen || (sr.id == r.id && sr.mip == r.mip && sr.layer == r.layer);
                        if (!seen && dump_sampled.size() < 64) dump_sampled.emplace_back(r, static_cast<uint32_t>(dump_passes.size()));
                    }
                    if (u)
                        for (const ResUse& ru : u->m.uses)
                            if (ru.texture && ru.res == th && ru.kind == UseKind::StorageTexWrite) {
                                item += "w";
                                break;
                            }
                } else if (be.buffer) {
                    item = "b" + std::to_string(be.binding) + "=buf";
                } else {
                    continue;
                }
                s += (first ? "" : " ") + item;
                first = false;
            }
            s += "]";
        }
        if (!dispatch && e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end() && it->second.rebuild) {
                const GpuRenderPipelineKey& k = it->second.rebuild->h.key;
                const uint8_t dfmt = e.pass_fmt.known && e.pass_fmt.depth_known ? e.pass_fmt.depth : k.depth_stencil.format;
                s += draw_state_text(k, dfmt, e.viewport ? e.viewport->data() : nullptr,
                                     e.stencil_ref ? &*e.stencil_ref : nullptr);
            } else {
                s += " | state unknown";
            }
        }
        const uint32_t after = static_cast<uint32_t>(dump_passes.size());
        if (!dump_work.empty() && dump_work.back().after == after && dump_work.back().text == s) {
            ++dump_work.back().repeat;
            return;
        }
        dump_work.push_back(DumpWork{after, std::move(s), 1});
    }
    std::shared_ptr<DumpFrame> encode_target_dump(wgpu::CommandEncoder& enc);
    void encode_dump_job(wgpu::CommandEncoder& enc, const TargetRef& ref, const char* kind, DumpJob* j);
    void encode_raw_dump_job(wgpu::CommandEncoder& enc, const TextureEntry& t, uint8_t fmt, const ShowSubresource& sub,
                             uint32_t mw, uint32_t mh, DumpJob* j);
    void dump_collect(const std::shared_ptr<DumpFrame>& df);
    void dump_finish(const std::shared_ptr<DumpFrame>& df);
    void set_swapchain_format(uint8_t code);

    // ---- device loss recovery (docs/NATIVE_EXECUTOR_DESIGN.md "Device loss") ----
    //
    // Everything the executor owns on the GPU is built from packets, so the packets that build it are the
    // recoverable state: creations and buffer / texture writes are journaled (a destroyed id's entries are
    // pruned, a rewrite of the same range replaces the old write), and after a loss the journal is
    // re-dispatched onto a fresh adapter / device / surface. Pipelines come back through the blob cache,
    // shader modules from the pack. What the GPU itself produced (render targets, compute / storage
    // output) is re-created empty and counted; the next frame writes it again. A state the journal
    // cannot rebuild (disabled, over budget, device without the old features, no device) ends the run
    // with a fault record instead.
    // A buffer's CPU-written contents: 64 KiB pages, each from its page start to the last byte written in
    // it (the gap before a first write is zero, as in a fresh buffer). Replayed after the creations.
    static constexpr uint32_t kJournalPageBytes = 64u << 10;
    // Per resource: how its content is written (the eviction heuristic) and its texture writes.
    std::vector<JournalEntry> journal;
    std::unordered_map<uint32_t, std::vector<size_t>> journal_by_id;
    std::unordered_map<uint32_t, JournalBuffer> journal_buffers;
    std::unordered_map<uint32_t, JournalRes> journal_res;
    size_t journal_dead = 0;
    bool journal_overflowed = false;  // creations alone outgrew the budget: a recovery is impossible
    uint64_t journal_budget = 0;
    uint64_t journal_cap = 0;  // options.recovery_journal_cap_mb in bytes (0 = none): the limit content is held to
    // Off-thread journal (options.recovery_journal_offthread, journal_queue_model.h): a batch's journal
    // operations are collected while it runs and posted at its end; the stall watcher thread applies them.
    // What they read of the executor's own state is captured when the packet is seen.
    static constexpr size_t kJournalMaxQueued = 32;  // queued batches before the executor waits (their bytes are kept)
    JournalQueue<JournalItem> journal_q;
    JournalItem journal_local;                              // the running batch's operations
    std::shared_ptr<const std::vector<uint8_t>> cur_batch;  // execute_retained's batch while it runs
    bool journal_host = false;        // the stall watcher thread runs (it drains journal_q)
    bool journal_async_used = false;  // something was posted: journal reads need the fence from now on
    std::atomic<uint64_t> journal_drain_ns{0};
    std::atomic<uint64_t> journal_bytes_pub{0};  // stats.journal_bytes as of the last applied batch
    bool fatal = false;
    bool drop_next_present = false;
    bool replaying = false;
    int debug_failed_acquires = 0;  // debug_fail_device_creations: the next N acquire_device calls fail
    // PG6_DEBUG_GPU_HANG_AT_FRAME: the frame after whose submit debug_hang_gpu runs (0 = never).
    uint64_t debug_hang_frame = [] {
        const char* v = std::getenv("PG6_DEBUG_GPU_HANG_AT_FRAME");
        return v && *v ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) : uint64_t{0};
    }();
    void debug_hang_gpu();
    static bool journaled_opcode(uint16_t op);
    void journal_init_budget();
    bool journal_fits(uint64_t need) const;
    void journal_note_peak();
    static bool tex_box_contains(const GpuWriteTexturePayload& o, const GpuWriteTexturePayload& i);
    void journal_kill(size_t idx);
    void journal_drop_content(uint32_t id, JournalRes& r);
    bool journal_make_room(uint64_t need, uint32_t keep_id);
    void journal_record(const Packet& p);
    void journal_prune_packet(const Packet& p);
    bool journal_async(const Packet& p) const;
    void journal_publish();
    void journal_fence();
    void journal_drain();
    void journal_stats_sync();
    uint64_t journal_bytes_now() const;
    void journal_apply(const Packet& p, const JournalCtx& c);
    void journal_prune(uint32_t id);
    void journal_compact();
    PipeCounters pipe_counters() const;
    RecoveryPipeAccount recovery_pipes;
    void settle_recompiles(const PipeCounters& before);
    // How the lost device used its pipelines: key = id | compute << 32. Taken before the objects are released.
    std::unordered_map<uint64_t, PipeUseRec> recovery_pipe_use;
    static uint64_t pipe_use_key(uint32_t id, bool compute);
    void capture_pipe_use();
    void restore_pipe_use();
    // The pipelines of the last replay that were hot at the loss, in queue order.
    std::vector<std::pair<uint32_t, bool>> replay_hot;
    PipeReplayPlan replay_plan;
    bool journal_replay();
    bool wait_pipe_for(const AsyncSlot& slot, uint64_t timeout_ns);
    void wait_slot(const AsyncSlot& slot, uint64_t timeout_ns);
    uint64_t wait_hot_pipelines(uint64_t budget_ns);
    void release_device_objects();
    // The last release_device_objects: objects dropped, surface unconfigured, Device::Destroy, the last
    // device / queue / adapter references dropped, events delivered.
    std::array<uint64_t, 5> release_ns{};
    static std::string json_escape(const std::string& s);
    bool fail_fatal(const std::string& why);
    static bool features_equal(const DeviceFeatures& a, const DeviceFeatures& b);
    bool ensure_device();
    bool reset_instance(std::string* error);
    bool recover();
    void note_pass_estimate(uint64_t hash, d3d12_guest::GpuPassKind kind);

    // ---- in-flight submits (device loss diagnostics) ----
    //
    // Every frame / read-back submit is summarized (work counts since the previous one) and watched with
    // OnSubmittedWorkDone; completions arrive in order. A device loss reports the submits still running.
    // The compute shaders of the submit being built (inflight_model.h).
    SubPipeTally sub_pipes;
    SubPipeKey sub_pipe_key(const std::optional<uint32_t>& active) const;
    void note_sub_dispatch(const std::optional<uint32_t>& active, uint64_t groups, bool indirect);
    // ---- breadcrumbs (options.breadcrumbs, inflight_model.h BreadcrumbLog) ----
    //
    // Every pass is submitted on its own (Encoder::cut), so the oldest incomplete submit of a loss IS the first
    // unfinished pass; this log keeps each submit's pass table (kind, timing key, dispatches in order) to name
    // it. (A GPU-written finished-pass marker cannot be read after a loss: Dawn's map of a lost device fails with
    // "[Device] is lost.", measured in tests/test_native_executor.cpp.)
    BreadcrumbLog bc_log;
    uint64_t bc_draws0 = 0;
    void breadcrumb_pass_end(bool compute, uint64_t key);
    void breadcrumb_at_loss();
    // ---- DRED culprit (PG6_DRED=1, native_exec_device.cpp) ----
    //
    // The ExecuteIndirect ops of the last kDredSubmits submits, in order (Dawn's D3D12 backend records each
    // indirect dispatch or draw as one ExecuteIndirect, and each queue.Submit as one command list). DRED names
    // the first op of the hung list the GPU did not finish; when it is the Nth ExecuteIndirect of a list with
    // M of them, counting back from the newest submitted indirect op names its pipeline and argument buffer.
    struct DredIndirect {
        SubPipeKey key;  // compute: pack hash / inline hash; draw: {0, 0}
        uint32_t pipeline = 0, buffer = 0;
        uint64_t offset = 0;
        bool compute = false;
    };
    struct DredSubmit {
        uint64_t seq = 0, dispatches = 0, draws = 0;
        std::vector<DredIndirect> ops;
    };
    static constexpr size_t kDredSubmits = 256;
    bool dred_on = false;
    wgpu::Buffer zero_args_buffer;  // PG6_INDIRECT_ZERO_ARGS (diagnosis): {0, 0, 0} for every indirect dispatch
    WGPUDevice zero_args_device = nullptr;
    // ---- spill isolation (#3380) ----
    //
    // NVIDIA's D3D12 driver can refuse a compute dispatch whose shader needs more per-thread local memory
    // (register spill) than its command list was set up with ("SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE"; D3D12
    // reports it as a hung device). The translated title shaders that spill are the very large ones, so a
    // dispatch of a compute pipeline whose WGSL is at least spill_heavy_bytes is encoded in a compute pass
    // and a submit (one D3D12 command list) of its own (Submit), or only in a compute pass of its own (Pass).
    // Default: Submit on D3D12 with an NVIDIA adapter, Off elsewhere; PG6_SPILL_ISOLATE=0|pass|submit and
    // PG6_SPILL_ISOLATE_KB override it.
    enum class SpillIsolate : uint8_t { Off, Pass, Submit };
    SpillIsolate spill_isolate = SpillIsolate::Off;
    uint64_t spill_heavy_bytes = 300u * 1024u;
    void spill_isolate_choose(const AdapterIdentity& a);
    void spill_isolate_split(Encoder& e);
    std::vector<DredIndirect> dred_open;
    std::vector<DredSubmit> dred_submits;  // oldest first
    void dred_note_indirect(bool compute, uint32_t pipeline, uint32_t buffer, uint64_t offset);
    void dred_seal(uint64_t seq, uint64_t dispatches, uint64_t draws);
    struct DredList {  // an unfinished D3D12 command list: its ExecuteIndirect ops, how many finished
        uint32_t indirect = 0, indirect_done = 0;
        bool stopped_on_indirect = false;
    };
    void dred_name_culprit(const std::vector<DredList>& open);
    // ---- hang locate (PG6_HANG_LOCATE=1, diagnosis only, #3380) ----
    //
    // Every dispatch, draw and pass end of the last kLocateSubmits submits, with its counts, tagged with the
    // stall fence value signaled right after its submit. The stall watch (run with a threshold under the
    // ~2 s TDR) prints the ops of the first submit its fence has not passed: with one pass per submit
    // (--breadcrumbs) and short compute passes (--compute-pass-max-dispatches), that is the op that never ends.
    enum class LocateKind : uint8_t { Dispatch, DispatchIndirect, Helper, Draw, DrawIndexed, DrawIndirect, DrawIndexedIndirect, PassEnd };
    struct LocateOp {
        LocateKind kind = LocateKind::Dispatch;
        uint32_t pipeline = 0;    // executor pipeline id (compute or render); Helper: 0
        uint64_t key = 0;         // compute: pack hash, or the inline module's hash; render: the pass timing key
        uint32_t a = 0, b = 0, c = 0;  // groups x/y/z; draw: count, instances, first; indirect: args buffer id; PassEnd: 1 compute
        uint64_t offset = 0;      // indirect: args offset; helper: words
    };
    struct LocateSubmit {
        uint64_t seq = 0, frame = 0, fence = 0, t_ns = 0;
        std::vector<LocateOp> ops;
        uint32_t dropped = 0;
    };
    static constexpr size_t kLocateSubmits = 512, kLocateOps = 4096;
    bool locate_on = false;
    std::mutex locate_mu;  // locate_submits: the stall thread prints it
    LocateSubmit locate_open;
    std::deque<LocateSubmit> locate_submits;  // oldest first
    void locate_note(LocateKind kind, uint32_t pipeline, uint64_t key, uint32_t a, uint32_t b, uint32_t c, uint64_t offset = 0);
    void locate_note_compute(LocateKind kind, const std::optional<uint32_t>& active, uint32_t a, uint32_t b, uint32_t c,
                             uint64_t offset = 0);
    void locate_seal(uint64_t seq, uint64_t frame, uint64_t fence);
    void locate_print(uint64_t completed);
    InflightRecord<InflightSubmit> inflight;  // inflight_model.h: oldest incomplete submits kept, newer ones summarised
    uint64_t submit_seq = 0, submits_done = 0, submit_epoch = 0;
    uint64_t sub_draws0 = 0, sub_dispatches0 = 0, sub_snap0 = 0;
    uint64_t sub_indirect = 0, sub_direct = 0, sub_max_draw_work = 0, sub_max_groups = 0;
    SubPipeKey sub_max_groups_key;
    uint64_t sub_est_worst_ns = 0;  // the open submit's summed recent-worst-case pass estimates (submit_worst_budget_ns)
    uint64_t sub_passes = 0, sub_est_ns = 0, sub_est_max_ns = 0, sub_top_hash = 0, sub_top_ns = 0, sub_top_max_ns = 0;
    bool sub_top_compute = false;
    SubmitGpuTimes submit_gpu_times;  // per-submit GPU-busy time (inflight_model.h)
    // Inline compute modules (runtime helpers) by text hash: their one-line signature for the loss record.
    std::unordered_map<uint64_t, std::string> inline_sigs;
    static constexpr size_t kMaxInlineSigs = 4096;
    // A direct draw's vertex (index) x instance count above kMaxDrawWork: the instances are cut so the draw
    // stays within it (a garbage count would keep the GPU busy for seconds: a TDR).
    static constexpr uint64_t kMaxDrawWork = uint64_t{1} << 26;
    uint32_t clamp_draw_instances(uint32_t per_instance, uint32_t instances);
    void track_submit(size_t command_buffers);
    void submit_done();
    static std::string submit_json(const InflightSubmit& f, uint64_t t, bool is_oldest);
    void note_lost_inflight();

    // ---- --reorder-measure (reorder_window_model.h, #663): how many passes a reordering window would save.
    // Measurement only: the recorded commands are read, never changed. Fed one packet at a time from
    // execute(), so the commands are seen before either encode path (present / early read-back flush) runs.
    static constexpr uint32_t kNoBinding = UINT32_MAX;
    std::shared_ptr<const ShaderBindingAccess> reorder_sa;  // the active pipeline's binding access (null: unknown / remapped)
    std::vector<ReorderWindow> reorder_models;
    std::vector<ReorderBind> reorder_binds;  // by group index, as set since the pass began
    std::array<std::optional<RwAccess>, kGpuMaxVertexBuffers> reorder_vbs;
    std::optional<RwAccess> reorder_ib;
    ReorderMode reorder_mode = ReorderMode::None;
    size_t reorder_scanned = 0;  // pass_cmds already fed
    uint64_t reorder_seen_presents = 0, reorder_seen_flushes = 0;
    std::unordered_set<const void*> reorder_dummy_views;
    size_t reorder_dummy_count = SIZE_MAX;
    std::vector<RwAccess> reorder_scratch;
    int reorder_swapchain = 0;  // the swapchain's identity in access sets
    // Why a set binding / draw / dispatch was unknown (stats "reorder_unknown"), per occurrence.
    static constexpr const char* kReorderUnknownNames[kRuCount] = {
        "invalid_group", "no_descriptor", "view_untraced", "twin_texture_missing", "entry_view_untraced", "v1_group",
        "indirect_buffer_missing"};
    std::array<uint64_t, kRuCount> reorder_unknown{};
    // How the access sets were resolved (stats "reorder_resolved"), per occurrence: a group read from its
    // descriptor alone (no Dawn object / no created-group record), and the bindings the pipeline's shader access
    // took out (never named) or turned into reads (declared read_write, never stored through).
    static constexpr const char* kReorderResolvedNames[kRrCount] = {
        "group_no_dawn_object", "group_no_record", "binding_unreferenced", "binding_read_only", "binding_kept"};
    std::array<uint64_t, kRrCount> reorder_resolved{};
    template <typename F>
    void reorder_each(F f) {
        for (ReorderWindow& m : reorder_models) f(m);
    }
    void reorder_clear_binds();
    void reorder_sync();
    void reorder_feed();
    static RwAccess reorder_buffer(const wgpu::Buffer& b, uint64_t offset, bool write, uint64_t size = 0);
    std::optional<RwAccess> reorder_buffer_id(uint32_t id, uint64_t offset);
    static RwAccess reorder_texture(const void* tex, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                                    uint8_t aspects, bool write, bool attachment);
    static uint8_t reorder_aspects(wgpu::TextureAspect a);
    ReorderBind reorder_resolve(const SetBindGroup2Cmd& c);
    bool reorder_gather(std::optional<std::pair<uint32_t, uint64_t>> indirect, bool draw);
    void reorder_begin_pass(const BeginPassCmd& b);
    void reorder_cmd(const PassCmd& c);

    // ---- packets ----
    void reset_frame_state();
    void packet_error(uint16_t op, const std::string& message);
    void note_bind_group_validity(uint32_t id, bool valid);
    bool replayed_error();
    template <class F>
    bool created_valid(F&& create) {
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
        create();
        struct ScopeResult {
            bool done = false;
            bool error = false;
            std::string message;
        } sr;
        const wgpu::Future fut = device.PopErrorScope(
            wgpu::CallbackMode::AllowSpontaneous,
            [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, ScopeResult* out) {
                out->error = type != wgpu::ErrorType::NoError && type != wgpu::ErrorType::Unknown;
                if (out->error) out->message = to_string(msg);
                out->done = true;
            },
            &sr);
        if (!sr.done) {
            ++stats.scope_pop_waits;
            instance.WaitAny(fut, kWaitForever);
        }
        if (!sr.error) return true;
        if (replayed_error()) return false;
        ++stats.device_errors;
        stats.last_device_error = sr.message;
        device_error_kinds.record(cur_opcode, sr.message);
        if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(sr.message);
        if (options.gpu_validation) record_validation("scope-object", sr.message, validation_cur_packet, validation_cur_opcode);
        return false;
    }
    static uint64_t now_ns();

    // ---- memory timeline (memory_model.h) ----
    static uint32_t texel_bits(wgpu::TextureFormat f);
    static uint64_t tex_bytes(const wgpu::Texture& t);
    MemorySample memory_sample(const char* tag) const;
    void note_host_owners() const;
    // About once a second: Dawn's allocator heaps and the live buffer bytes for the boot report's budget time
    // series (guest/budget_series.h), read from the monitor thread. Reporting only.
    uint64_t probe_next_ms = 0;
    void publish_gpu_heap_probe();
    void sample_memory(const char* tag = "");
    // Hands back Dawn's pooled-but-unused allocator heaps when they are a large part of the video memory the
    // device holds (SlackTrimmer, memory_model.h). Runs after a periodic sample, on the executor thread.
    SlackTrimmer slack_trimmer;
    TrimCredit trim_credit;  // the heaps a trim frees leave the allocator counter later (a device tick), see TrimCredit
    void credit_dawn_trim(uint64_t allocated, uint64_t used);
    uint64_t last_slack_check_ms = 0;
    bool drain_dawn_queue_for_trim(uint64_t timeout_ns);
    void trim_dawn_slack_values(uint64_t now_ms, uint64_t allocated, uint64_t used,
                                bool force_check = false, bool urgent_eviction = false);
    void trim_dawn_slack(const MemorySample& s);
    void maybe_trim_dawn_slack(bool force_check = false, bool urgent_eviction = false);
    static constexpr uint64_t kPendingUploadFlushBytes = 64ull << 20;
    static constexpr uint64_t kPressureDrainAllocatedBytes = 2200ull << 20;
    static constexpr uint64_t kForcePressureDrainBytes = 1800ull << 20;
    static constexpr uint64_t kPressureDrainMinSlackBytes = 32ull << 20;
    uint64_t pending_queue_write_bytes = 0;
    uint64_t created_tex_bytes_since_trim_check = 0;
    uint64_t retired_bytes_purged = 0;
    void flush_pending_queue_uploads(bool trim_after = false);
    static void memory_sample_json(std::string& j, const MemorySample& s);
    std::string memory_timeline_json() const;
    static constexpr uint64_t kSlowPacketNs = 1000ull * 1000000ull;
    std::string slow_note;  // what the current packet materialized (ensure_shader), for the slow log
    void note_slow_packet(uint16_t opcode, uint64_t ns);
    bool dispatch(const Packet& p);
    bool dispatch_op(const Packet& p);
    std::string packet_error_text;
    bool packet_error_set = false;
    bool fail(const std::string& message);
    std::string pending_error(const char* fallback);

    // ---- buffers (M0) ----
    void create_buffer(const GpuCreateBufferPayload& c);
    void write_buffer(const Packet& p);
    void destroy_resource(uint32_t id);
    void retire_texture(const TextureEntry& t);
    void purge_retired();
    void maybe_purge_retired(bool after_present);

    // ---- shaders (wgpu_worker.js _handleCreateShaderModule / _resolveShaderPayload) ----
    bool load_pack(const std::string& path, std::string* error);
    void note_reflection_load_error(const std::string& path, const std::string& err);
    bool load_reflection_text(const std::string& text, std::string* error);
    bool load_reflection_file(const std::string& path, std::string* error);
    const reflect::StageRecord* resolve_shader_reflection(const ShaderEntry& e, const char* stage_name);
    static std::optional<uint8_t> format_code_by_name(const std::string& name);
    // `pipelineCache.createBindGroupLayoutFromReflection(desc)` / `device.createBindGroupLayout`.
    // false: an entry Dawn cannot take (counted; the worker's createBindGroupLayout would throw).
    bool make_bgl_from_entries(const std::vector<reflect::LayoutEntryDesc>& entries, wgpu::BindGroupLayout* out,
                               const std::string& label = {}) {
        using K = reflect::LayoutEntryDesc::Kind;
        std::vector<wgpu::BindGroupLayoutEntry> wes(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            const reflect::LayoutEntryDesc& le = entries[i];
            wgpu::BindGroupLayoutEntry& w = wes[i];
            w.binding = le.binding;
            w.visibility = static_cast<wgpu::ShaderStage>(le.visibility);
            switch (le.kind) {
                case K::Buffer:
                    w.buffer.type = le.buffer_type == 0   ? wgpu::BufferBindingType::Uniform
                                    : le.buffer_type == 1 ? wgpu::BufferBindingType::Storage
                                                          : wgpu::BufferBindingType::ReadOnlyStorage;
                    w.buffer.hasDynamicOffset = le.has_dynamic_offset;
                    w.buffer.minBindingSize = le.min_binding_size;
                    break;
                case K::Sampler:
                    w.sampler.type = le.sampler_type == 0   ? wgpu::SamplerBindingType::Filtering
                                     : le.sampler_type == 1 ? wgpu::SamplerBindingType::NonFiltering
                                                            : wgpu::SamplerBindingType::Comparison;
                    break;
                case K::Texture: {
                    static const wgpu::TextureSampleType kS[5] = {
                        wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                        wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
                    w.texture.sampleType = kS[le.sample_type < 5 ? le.sample_type : 0];
                    // 'float' + multisampled is invalid in WebGPU (a Texture2DMS<float4> SRV): non-filterable
                    if (le.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
                        w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
                    w.texture.viewDimension = wgpu_view_dim(le.view_dim);
                    w.texture.multisampled = le.multisampled;
                    break;
                }
                case K::StorageTexture: {
                    const auto fc = format_code_by_name(le.storage_format);
                    if (!fc) {
                        ++stats.reflection_layout_unsupported;
                        return false;
                    }
                    w.storageTexture.access = le.access == 0   ? wgpu::StorageTextureAccess::WriteOnly
                                              : le.access == 1 ? wgpu::StorageTextureAccess::ReadOnly
                                                               : wgpu::StorageTextureAccess::ReadWrite;
                    w.storageTexture.format = wgpu_format(*fc);
                    w.storageTexture.viewDimension = wgpu_view_dim(le.view_dim);
                    break;
                }
                case K::ExternalTexture:  // the pinned Dawn has no ExternalTextureBindingLayout
                    ++stats.reflection_layout_unsupported;
                    return false;
            }
        }
        wgpu::BindGroupLayoutDescriptor d{};
        if (!label.empty()) d.label = {label.data(), label.size()};
        d.entryCount = wes.size();
        d.entries = wes.data();
        *out = make_bgl(d);
        return true;
    }
    bool build_reflected_layout(const std::vector<const reflect::StageRecord*>& refls, ReflectedLayout* out, bool* error);
    static std::string path_label(const char* path, int group);
    wgpu::BindGroupLayout wgsl_bgl(const std::vector<FitBinding>& fb, const std::string& label);
    wgpu::BindGroup fit_dummy_group(const wgpu::BindGroupLayout& bgl, const std::vector<FitBinding>& fb);
    void note_layout_fit(bool compute, const ShaderEntry& first, const ShaderEntry* fragment, const PlEntry* pl,
                         const std::vector<FitStage>& stages);
    wgpu::PipelineLayout fit_pipeline_layout(const PlEntry& pl, const std::vector<FitStage>& stages, AutoLayoutMeta& meta,
                                             const std::vector<WgslBinding>& group0, FitDummies* dummies);
    wgpu::PipelineLayout reflected_remap_layout(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls,
                                                size_t stage_count);
    static void fill_remap_min_sizes(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls);
    static void fill_by_binding_min_sizes(AutoLayoutMeta& meta);
    void create_shader_module(const Packet& p);
    static const char* stage_name_of(uint32_t stage);
    static std::string dawn_wgsl(std::string_view text);
    static std::optional<std::string> pack_text(const std::shared_ptr<WgslPack>& pk, const ShaderEntry& e);
    static void materialize_on_worker(const wgpu::Device& device, const std::shared_ptr<WgslPack>& pk, ShaderEntry& e);
    bool shader_on_worker(const ShaderRef& e);
    // Waits on `shader_workers` while pumping Dawn `ProcessEvents()` in short slices so finished
    // async pipeline callbacks release their `g_gate` compile slots instead of starving workers.
    template <class Pred>
    bool wait_shader_workers_pumping(Pred ready, uint64_t timeout_ns) {
        if (ready()) return true;
        constexpr uint64_t kSliceNs = 2ull * 1000000ull;  // 2 ms
        const uint64_t t0 = timeout_ns == kPipeWaitUnlimited ? 0 : now_ns();
        for (;;) {
            if (instance) instance.ProcessEvents();
            if (ready()) return true;
            uint64_t slice = kSliceNs;
            if (timeout_ns != kPipeWaitUnlimited) {
                const uint64_t elapsed = now_ns() - t0;
                if (elapsed >= timeout_ns) return ready();
                slice = std::min(slice, timeout_ns - elapsed);
            }
            if (shader_workers.wait(ready, slice)) return true;
            if (!shader_workers.running()) return ready();
        }
    }
    void shader_here_now(const ShaderRef& e);
    static bool shader_ready(const ShaderRef& e);
    // Folds a worker's results into the stats (once, on this thread).
    static constexpr uint64_t kSlowShaderLogNs = 1000ull * 1000000ull;
    uint64_t slow_shader_logs = 0;
    void account_worker_shader(const ShaderEntry& e);
    size_t drain_completed_worker_shaders();
    void drain_worker_errors();
    bool is_evictable_pack_shader(const ShaderEntry& e) const;
    void note_shader_module_live(const ShaderEntry& e);
    void evict_cold_shader_modules();
    bool shader_ready_for_deferred(const ShaderRef& e) const;
    void kick_deferred_shaders();
    void ensure_shader(const ShaderEntry& e);
    // The shader's WGSL text. A pack-backed shader's text is dropped once its module and scans exist
    // (materialize_on_worker); a later rescan re-reads it from the pack into one reusable scratch string.
    std::string code_scratch;
    const std::string& code_of(const ShaderEntry& e);
    static int stage_slot(std::string_view stage);
    const std::string& entry_point_of(const ShaderEntry& e, std::string_view stage);
    const std::vector<WgslBinding>& group0_of(const ShaderEntry& e);
    const std::vector<std::vector<WgslBinding>>& groups_of(const ShaderEntry& e, bool counted = true);
    const ShaderBindingAccess& access_of(const ShaderEntry& e);
    std::shared_ptr<const ShaderBindingAccess> pipeline_access(const ShaderEntry& a, const ShaderEntry* b);
    bool declares_group0_of(const ShaderEntry& e);
    std::optional<uint32_t> fragment_outputs_of(const ShaderEntry& e, const std::string& ep);
    void note_scan(uint64_t ns);
    wgpu::ShaderModule make_module(const std::string& code, bool replay_text = true);
    const interstage::StageIoSummary& interstage_io_of(const ShaderEntry& e, bool is_vertex, const std::string& ep);
    ResolvedFragmentStage resolve_interstage_fragment_module(const ShaderEntry& vs, const ShaderEntry& fs,
                                                             const std::string& fep,
                                                             const reflect::StageRecord* vs_refl = nullptr,
                                                             const reflect::StageRecord* fs_refl = nullptr);
    wgpu::ShaderModule resolve_interstage_vertex_module(const ShaderEntry& vs, const std::string& vep,
                                                        const interstage::StageIoSummary* ps_io);

    // ---- textures (texture_packets.js TexturePackets._create / handleWriteTexture) ----
    void create_texture_v1(const Packet& p);
    void create_texture_v2(const Packet& p);
    void create_texture(uint16_t op, uint32_t id, uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                        uint32_t samples, uint32_t usage, uint8_t dimension, uint8_t format,
                        const std::vector<uint8_t>& requested_views);
    void write_texture(const Packet& p);

    // ---- ClearTexture (opcode 63, clear_model.h) ----
    static constexpr uint64_t kZeroBufferBytes = 4ull << 20;
    static constexpr uint8_t kDirtyWrite = 1;  // a WriteTexture landed
    static constexpr uint8_t kDirtyCopy = 2;   // a CopyTexture (or its transcode) wrote it
    void clear_texture(uint32_t id);
    void encode_pending_clears(wgpu::CommandEncoder& enc);
    void flush_pending_clears();

    // ---- depth twins ----
    //
    // A depth texture bound where the layout entry's sample type cannot take a depth view is served by
    // a twin: a same-extent color texture refreshed from the depth plane by a fullscreen pass (depth
    // textures cannot be copied to color formats). Kinds (layout_model.h DepthRead):
    //   F32 r32float, F16 r16float (device without float32-filterable: the only filterable float
    //   format), U32 r32uint / S32 r32sint (the raw stored value, see depth_twin_wgsl).
    static wgpu::TextureFormat twin_format(DepthRead k);
    wgpu::Texture depth_twin(uint32_t id, TextureEntry& t, DepthRead k);
    void fit_range_to_texture(const TextureEntry& t, uint8_t view_dim, uint32_t& base_mip, uint32_t& mip_count,
                              uint32_t& base_layer, uint32_t& layer_count, const char* what);
    wgpu::TextureViewDescriptor twin_view_desc(const TextureEntry& t, wgpu::TextureFormat format,
                                               const GpuTextureViewDesc& d, const char* what);
    wgpu::TextureView depth_twin_view(TextureEntry& t, DepthRead k, const GpuTextureViewDesc& d);
    wgpu::TextureView twin_view(TextureEntry& t, uint32_t slot, const wgpu::Texture& twin,
                                const wgpu::TextureViewDescriptor& vd);
    wgpu::RenderPipeline depth_copy_pipeline_for(DepthRead k, uint8_t src_format);
    uint64_t encoder_serial = 0;  // Encoders made so far (Encoder::serial)
    bool twin_read_ahead(const Encoder& e, uint32_t id, TextureEntry& t);
    void refresh_depth_twins(wgpu::CommandEncoder& enc, const Encoder* e = nullptr, Encoder* timer = nullptr);

    // ---- norm16 twins ----
    //
    // r16/rg16/rgba16 unorm/snorm textures are unfilterable-float to Dawn (no device feature changes that:
    // texture-formats-tier1 only makes them usable), but the title pairs them with filtering samplers
    // (float entries). The twin is a same-extent r32float/rg32float/rgba32float copy (exact; the r16float
    // family without float32-filterable: half precision) refreshed by a fullscreen textureLoad pass
    // before each pass that follows a write; the float entry then reads real data.
    wgpu::TextureFormat norm_twin_format(uint32_t comps) const;
    wgpu::Texture norm16_twin(uint32_t id, TextureEntry& t);
    wgpu::RenderPipeline norm_copy_pipeline_for(uint8_t src_format, uint32_t comps, bool vol);
    void refresh_norm_twins(wgpu::CommandEncoder& enc, Encoder* timer = nullptr);
    wgpu::Texture float_depth_twin(uint32_t id, TextureEntry& t);
    void refresh_float_depth_twins(wgpu::CommandEncoder& enc, Encoder* timer = nullptr);
    wgpu::Texture rgb9e5_twin(uint32_t id, TextureEntry& t);
    wgpu::RenderPipeline rgb9e5_copy_pipeline_for(bool vol);
    void refresh_rgb9e5_twins(wgpu::CommandEncoder& enc, Encoder* timer = nullptr);
    void note_float_depth_storage_writes(const Encoder& e);
    void record_view_meta(const wgpu::TextureView& v, const wgpu::Texture& t, const wgpu::TextureViewDescriptor* vd);
    wgpu::TextureView texture_view(TextureEntry& t, const GpuTextureViewDesc* d);

    // ---- samplers ----
    void create_sampler_v1(const Packet& p);
    void create_sampler_v2(const Packet& p);

    // ---- layouts (RenderStatePackets._createBindGroupLayout / _createPipelineLayout) ----
    wgpu::BindGroupLayout empty_bgl();
    bool manifest_bgl(const std::string& hex, const std::vector<reflect::LayoutEntryDesc>& entries, wgpu::BindGroupLayout* out);
    static void to_wgpu_layout_entry(const LayoutEntry& le, wgpu::BindGroupLayoutEntry* out);
    bool create_bind_group_layout(const Packet& p);
    bool create_pipeline_layout(const Packet& p);

    // ---- pipelines ----
    bool create_render_pipeline2(const Packet& p);
    bool compile_gated();
    void defer_pipeline(std::unordered_map<uint32_t, DeferredPipe>& m, uint32_t id, const Packet& p, const PlEntry* pl,
                        ShaderRef a, ShaderRef b, bool gated = false);
    bool build_render_pipeline2(const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderEntry& vs,
                                const ShaderEntry* fs, const PassFormats* ov = nullptr, RenderPipelineEntry* out = nullptr);
    std::string fragment_ep_storage;
    void keep_rebuild(uint32_t id, const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderRef& vs,
                      const ShaderRef& fs);

    // ---- async pipeline creation (live mode) ----
    void create_render_async(const wgpu::RenderPipelineDescriptor& rd, RenderPipelineEntry* e, uint64_t total_bytes = 0,
                             bool fast_sync = false);
    void create_compute_async(const wgpu::ComputePipelineDescriptor& cd, ComputePipelineEntry* e, uint64_t total_bytes = 0,
                              bool fast_sync = false);

    // ---- pipeline descriptor replay (pipeline_replay_model.h, pipeline_replay_dawn.h) ----
    //
    // Recording: every shader module / bind group layout / pipeline layout a title pipeline can use is
    // registered with what recreates it (pack shader + shift, or the WGSL text; the layout entries), and
    // each async pipeline the title creates successfully is captured as a ReplayPipeline. Replay: the
    // loaded file's pipelines are created on background threads at boot (before the title asks), and kept
    // alive, so the title's identical descriptors are served from Dawn's in-memory pipeline cache.
    bool replay_recording = false;
    std::shared_ptr<ReplayRecorder> replay_rec;
    std::string replay_path;
    std::string replay_status = "off";
    uint64_t replay_pack_id = 0;
    uint64_t replay_loaded = 0;
    uint64_t replay_unrecordable = 0;
    uint64_t replay_saves = 0;
    uint64_t replay_last_save_ns = 0;
    mutable std::mutex replay_reg_mu;  // the registries below
    std::unordered_map<WGPUShaderModule, std::shared_ptr<const ReplayModule>> replay_modules;
    std::unordered_map<WGPUBindGroupLayout, std::vector<ReplayBglEntry>> replay_bgls;
    std::unordered_map<WGPUPipelineLayout, ReplayLayout> replay_pls;
    size_t replay_text_bytes = 0;
    std::shared_ptr<ReplayRun> replay_run;
    std::vector<std::thread> replay_workers;
    // Who compiles which descriptor (pipeline_join_model.h): a title creation whose descriptor a replay build is
    // still compiling waits for that build instead of starting a second compile; the replay skips what the
    // title already asked for. Claims are only made while a replay builder is running.
    JoinTable<JoinedPipe> join_table;
    static std::string replay_key(const ReplayPipeline& p);
    bool join_replay(const std::shared_ptr<ReplayCapture>& cap, const std::shared_ptr<PendingPipe>& pending);
    // A joined pipeline is recorded when its outcome is taken (PendingPipe::ready); one the title never uses
    // would wait for that forever, so poll() takes the finished ones.
    std::vector<std::shared_ptr<PendingPipe>> joined_unsettled;
    void settle_joined();
    std::thread replay_save_thread;
    void replay_note_module(const wgpu::ShaderModule& m, ReplayModule src);
    void replay_forget_id(uint32_t id);
    void replay_clear_registries();
    void replay_note_pack_module(const ShaderEntry& e);
    wgpu::BindGroupLayout make_bgl(const wgpu::BindGroupLayoutDescriptor& d);
    wgpu::PipelineLayout make_pl(const wgpu::PipelineLayoutDescriptor& d);
    std::shared_ptr<ReplayCapture> replay_capture(const wgpu::RenderPipelineDescriptor* rd,
                                                  const wgpu::ComputePipelineDescriptor* cd);
    static void replay_commit(ReplayRecorder& rec, const ReplayCapture& cap);
    void replay_begin();
    void replay_worker(ReplayRun& run);
    wgpu::ShaderModule replay_module(ReplayRun& run, const ReplayModule& m);
    wgpu::PipelineLayout replay_layout(ReplayRun& run, const ReplayLayout& layout);
    int replay_build(ReplayRun& run, const ReplayPipeline& p, const std::vector<ReplayModule>& mods);
    void replay_wait();
    void replay_save(bool background);
    void replay_maybe_save();
    void replay_end();
    std::string replay_json() const;
    PipeWaitBudget pipe_budget;

    // ---- pipelines deferred on their shaders (shader workers, live mode) ----
    bool settle(const AsyncSlot& slot, uint64_t timeout_ns);
    bool settle_budgeted(const AsyncSlot& slot);
    void build_deferred(bool compute, uint32_t id, bool forced = false);
    void pump_deferred();
    bool await_pipe(const AsyncSlot& slot);
    void await_pipe_forever(const AsyncSlot& slot);
    bool pipe_still_pending(const AsyncSlot& slot);
    uint64_t quarantined_stage(uint64_t fs_hash, uint64_t vs_hash) const;
    void note_quarantined(uint64_t hash, bool dispatch);
    uint64_t compute_hash_of(uint32_t id) const;
    void note_pipeline_pending(uint64_t hash, bool dispatch);
    static std::string hash_hex(uint64_t h);
    void note_pipeline_failed(uint64_t hash, bool dispatch);
    void pipe_failed(const PendingPipe& st, const char* what, const AsyncSlot& slot);
    wgpu::RenderPipeline error_render_placeholder();
    wgpu::RenderPipeline make_error_render_pipeline();
    wgpu::ComputePipeline error_compute_placeholder();
    wgpu::ComputePipeline make_error_compute_pipeline();
    const wgpu::RenderPipeline& resolve(const RenderPipelineEntry& e);
    void note_pipe_use(const AsyncSlot& e);
    const wgpu::RenderPipeline* resolve_budgeted(const RenderPipelineEntry& e);
    const wgpu::ComputePipeline* resolve_budgeted(const ComputePipelineEntry& e);
    const wgpu::ComputePipeline& resolve(const ComputePipelineEntry& e);
    bool create_compute_pipeline2(const Packet& p);
    bool build_compute_pipeline2(const GpuCreateComputePipeline2Payload& h, const PlEntry* pl, const ShaderEntry& cs);

    // ---- v1 pipelines and bind groups (wgpu_worker.js _handleCreateRenderPipeline / ...ComputePipeline /
    // _handleCreateBindGroup) ----
    //
    // The worker consults its reflection registry for an explicit layout, the entry points and the
    // vertex attributes. The registry (reflection_model.h) is filled by `load_reflection` / a
    // `<pack>.reflect.json` next to the pack; a shader it has no record of takes the path of an empty
    // registry (`_resolveShaderReflection` returns null): layout 'auto', `vs_main` / `fs_main` /
    // `cs_main`, one float vertex attribute (counted as `reflection_unavailable`). The G34 fallback
    // shader profiles belong to the worker's shader router, which has no native counterpart.
    void create_render_pipeline1(const Packet& p);
    void create_compute_pipeline1(const Packet& p);
    void create_bind_group1(const Packet& p);

    // ---- bind groups (RenderStatePackets._createBindGroup / _dummyResource / _setBindGroup) ----
    Dummy dummy_resource(const LayoutEntry& le, uint64_t owner = 0);
    // Records the buffer bindings of a created group (pick(i, info) fills the writable / dynamic facts and says
    // whether entry i is a real buffer binding).
    // tex_writable[i] != 0: entry i is a writable storage texture (empty: none known).
    // `entries` by value: a caller that has no further use for its entries moves them in (no handle copies).
    template <class Pick>
    void register_bg_info(const wgpu::BindGroup& g, const wgpu::BindGroupLayout& layout,
                          std::vector<wgpu::BindGroupEntry> entries, Pick pick,
                          const std::vector<uint8_t>& tex_writable = {},
                          std::vector<std::pair<uint32_t, uint32_t>> dummies = {}) {
        if (!g) return;
        auto info = std::make_shared<BgInfo>();
        info->group = g;
        info->layout = layout;
        info->entries = std::move(entries);
        const std::vector<wgpu::BindGroupEntry>& wes = info->entries;
        size_t buffer_entries = 0, view_entries = 0;
        for (const wgpu::BindGroupEntry& e : wes) {
            buffer_entries += e.buffer ? 1 : 0;
            view_entries += e.textureView ? 1 : 0;
        }
        info->bufs.reserve(buffer_entries);
        info->texs.reserve(view_entries);
        for (size_t i = 0; i < wes.size(); ++i) {
            if (wes[i].textureView) {
                auto mit = view_meta.find(wes[i].textureView.Get());
                if (mit != view_meta.end() && mit->second.view.Get() == wes[i].textureView.Get()) {
                    BgTexInfo ti;
                    ti.entry = i;
                    ti.meta = mit->second;
                    ti.writable = i < tex_writable.size() && tex_writable[i] != 0;
                    info->texs.push_back(std::move(ti));
                }
            }
            if (!wes[i].buffer) continue;
            BgBufInfo bi;
            bi.binding = wes[i].binding;
            bi.buffer = wes[i].buffer;
            bi.offset = wes[i].offset;
            bi.entry = i;
            const uint64_t total = wes[i].buffer.GetSize();
            bi.size = wes[i].size == wgpu::kWholeSize ? (total > bi.offset ? total - bi.offset : 0) : wes[i].size;
            if (!pick(i, bi)) continue;
            info->bufs.push_back(std::move(bi));
        }
        info->dummies = std::move(dummies);
        if (info->bufs.empty() && info->texs.empty() && info->dummies.empty()) return;
        if (bg_infos.size() >= 131072) bg_infos.clear();  // matches bind_group_budget; purge_retired cleans destroyed groups
        bg_infos[g.Get()] = std::move(info);
    }
    wgpu::Buffer static_min_twin(const wgpu::Buffer& src, uint64_t offset, uint64_t data, uint64_t size);
    std::string describe_bind_group(uint32_t id) const;
    // A bind group entry being resolved (create_bind_group2).
    bool create_bind_group2(const Packet& p);

    // ---- bind group budget ----
    //
    // Titles leak bind groups: the stream creates groups it never destroys (one per texture copy, per-list
    // caches of every command list), and a std-pack boot reached ~530k live Dawn bind groups at ~150 s, where
    // Dawn's D3D12 backend failed CreateDescriptorHeap with E_OUTOFMEMORY (with VRAM and commit to spare) and
    // the device was lost. Above the budget, the groups not bound for a few frames lose their Dawn object;
    // the id stays valid and the group is created again from its journaled CreateBindGroup2 packet when the
    // stream binds it (the resources are looked up by id again, like the first time).
    std::unordered_map<uint32_t, BgTrack> bg_track;  // v2 groups (live or evicted)
    std::unordered_set<uint32_t> bg_evicted;          // ids whose Dawn group was dropped for the budget
    size_t bind_group_budget = [] {
        const char* v = std::getenv("PG6_BIND_GROUP_BUDGET");
        return v && *v ? static_cast<size_t>(std::strtoull(v, nullptr, 10)) : size_t{131072};
    }();
    const JournalEntry* journaled_bind_group(uint32_t id) const;
    void enforce_bind_group_budget();
    std::string bind_groups_by_layout_json() const;
    bool recreate_bind_group(uint32_t id);
    bool set_bind_group2(const Packet& p);

    // ---- BeginRenderPass (render_state_packets.js _beginRenderPass) ----
    AttachmentSize texture_attachment_size(const TextureEntry& t, const GpuTextureViewDesc& v);
    bool begin_render_pass(const Packet& p);

    // ---- Present (wgpu_worker.js _flushPresent) ----
    // The canvas texture of the current frame: kept across an early read-back flush, released by Present.
    std::optional<FrameTarget> frame_target;
    bool acquire_target();
    bool acquire(FrameTarget* t);
    bool acquire_canvas(FrameTarget* t);
    wgpu::RenderPassColorAttachment swapchain_attachment(FrameTarget& t, LoadOp load, StoreOp store,
                                                         const ClearValue& clear);
    void begin_explicit_pass(Encoder& e, const BeginPassCmd& b);
    static std::array<uint32_t, 4> clamp_to_area(std::array<uint32_t, 4> r, AttachmentSize a);
    // The proxy color texture of a slot (plan_attachment_proxies), reused across passes: the title texture's
    // format, the pass size, the attachment view's format.
    std::unordered_map<uint64_t, std::pair<wgpu::Texture, wgpu::TextureView>> att_proxies;
    uint32_t attachment_size_notes = 0;
    wgpu::Texture attachment_proxy(uint8_t format, uint8_t view_format, uint32_t slot, AttachmentSize size,
                                   wgpu::TextureView* view);
    static PassFormats pass_formats_of(const BeginPassCmd& b, uint32_t dropped, bool ds_kept);
    static bool attachment_state_differs(const GpuRenderPipelineKey& k, const PassFormats& pf);
    // The variant of `base` for the pass's attachment state (built on first use). `v` is null when the
    // pipeline already matches (or cannot be judged); `block` is set when it differs from the pass but no
    // variant can be had (auto layout, a failed build): the draws are dropped, because encoding them would
    // invalidate the whole command buffer ("attachment state not compatible").
    void note_variant_problem(const char* why, uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf);
    VariantPick pipeline_variant(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf);
    void run_cmd(Encoder& e, const PassCmd& cmd);
    void run_cmd_body(Encoder& e, const PassCmd& cmd);

    // ---- guest query heaps (kGpuOpcodeCreateQuerySet / Query / ResolveQuery) ----
    // Adds each entry's pool slots (u64 sample counts; `slots[first ..]`) to its result (flags: 1 start from
    // zero, 2 binary).
    bool ensure_occlusion_pool();
    void create_query_set(const GpuCreateQuerySetPayload& c);

    // ---- --dump-probe (native_executor.h): occlusion counts of a dumped frame's draws as run / covering ----
    std::filesystem::path dump_dir_now() const;
    bool probe_on() const;
    static constexpr size_t kMaxProbesPerEncoder = 1024;
    std::unordered_map<uint64_t, std::shared_ptr<RenderPipelineEntry>> probe_pipes;  // by pipeline id and pass formats
    std::vector<ProbeRead> probe_reads;  // resolved this encoder, mapped by probe_collect after the submit
    const wgpu::RenderPipeline* probe_pipeline(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf,
                                               std::string* why);
    int probe_begin(Encoder& e);
    template <class Draw>
    void probe_end(Encoder& e, int idx, const Draw& draw);
    void probe_resolve(Encoder& e);
    static void probe_write(const ProbeRead& r, const uint64_t* results);
    void probe_collect();

    // ---- --dump-inputs (native_executor.h): the buffers a dumped frame's draws of the given pipelines read ----
    static constexpr uint32_t kMaxInputDumpsPerHash = 3;
    static constexpr uint32_t kMaxIndirectArgDumps = 4096;  // --dump-inputs indirect, per dumped frame
    uint32_t indirect_args_taken = 0;
    // Bound ranges are read whole up to 64 MiB: a per-instance storage buffer is often zero at its start only.
    static constexpr uint64_t kInputDumpVertexCap = 256 * 1024, kInputDumpBindCap = 64ull << 20;
    std::unordered_map<uint64_t, uint32_t> inputs_taken;  // per matched hash, in the dumped frame inputs_frame
    uint64_t inputs_frame = ~uint64_t{0};
    uint32_t inputs_seq = 0;
    std::vector<InputRead> input_reads;  // copied this encoder, mapped by inputs_collect after the submit
    void inputs_note(Encoder& e, const char* kind, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex,
                     uint32_t first_instance, const wgpu::Buffer* indirect, uint64_t indirect_offset);
    void inputs_copy(Encoder& e);
    static void inputs_write(const InputRead& r, const uint8_t* data);
    void inputs_collect();
    void occ_before_draw(Encoder& e);
    void run_query(Encoder& e, const QueryCmd& c);
    void write_timestamp(Encoder& e, const GuestQuerySet& qs, uint32_t index);
    void occ_fold(Encoder& e, bool active);
    void resolve_query(Encoder& e, const ResolveQueryCmd& c);

    // ---- layout:'auto' bind group remap (_getOrCreateRemappedBindGroup / _preparePassCommandsForFlush) ----
    wgpu::Sampler fallback_sampler(bool comparison);
    wgpu::Sampler fallback_sampler_kind(int kind);
    wgpu::Buffer min_size_twin(bool compute, uint32_t slot, uint64_t size);
    RemapResult get_remapped(Encoder& e, bool compute, uint32_t pipeline_id, const AutoLayoutMeta& meta, uint32_t bg_id,
                             const std::shared_ptr<BgDesc>& desc, const std::vector<uint32_t>& dyn);
    void bind_fit_dummies(Encoder& e, const FitDummies& fd);
    void cset(Encoder& e, uint32_t g, const wgpu::BindGroup& bg, const uint32_t* offs, size_t n);
    wgpu::Buffer alias_scratch_buffer(uint64_t size);
    void trim_alias_scratch(bool include_tex_pool = true);
    void maybe_trim_alias_scratch_midframe();
    static bool alias_fmt_depth(wgpu::TextureFormat f);
    static bool alias_fmt_compressed(wgpu::TextureFormat f);
    wgpu::Texture alias_texture_twin(const wgpu::Texture& src);
    // The compute kernels that copy / merge buffer ranges inside the pass (no pass split).
    std::unordered_map<std::string, wgpu::BindGroup> alias_kernel_groups;
    void ensure_alias_kernels();
    wgpu::ComputePipeline alias_tex_merge_pipeline(wgpu::TextureFormat fmt, uint8_t kind);
    void alias_run_kernel(Encoder& e, const wgpu::ComputePipeline& pl, const std::vector<KBuf>& bufs, uint64_t words);
    // resolve_buffer_aliases scratch: the bound buffer / texture bindings of the dispatch and where they come from.
    std::vector<AliasBinding> alias_bs;
    std::vector<AliasRef> alias_refs;
    std::vector<AliasTexBinding> alias_ts;
    std::vector<std::pair<const BgInfo*, size_t>> alias_trefs;
    std::vector<AliasMerge> alias_merges;         // after the dispatch: fold the changed words of each twin writer back
    std::vector<AliasTexMerge> alias_tex_merges;  // after the dispatch: fold changed texels of each twin texture writer back
    std::vector<AliasSnap> alias_snaps;    // pre-dispatch read-only snapshots reusable as twin-writer `base`
    std::vector<AliasCopyKey> alias_prev_copies, alias_cur_copies;  // storage_alias_repeat_prev
    void restore_compute_pipeline(Encoder& e);
    void alias_restore_state(Encoder& e, const std::vector<AliasSwap>& swaps);
    void alias_post_dispatch(Encoder& e);
    void resolve_buffer_aliases(Encoder& e);

    // ---- usage scopes (usage_scope_model.h) ----
    bool snapshot_use(Encoder& e, const BgUsage& u, uint32_t ui, std::vector<uint32_t>& dyn,
                      wgpu::BindGroupEntry& entry, std::unordered_map<std::string, uint32_t>& tex_slots, uint32_t& buf_slot,
                      bool vol);
    void note_bound_writes(Encoder& e);
    const ShaderBindingAccess* active_access(const Encoder& e);
    wgpu::Buffer unref_dummy(bool writable, uint32_t slot, uint64_t need);
    bool flush_binds(Encoder& e);
    void count_scope_skip(ScopeViolation v, bool dispatch);
    bool compute_scope_blocked(Encoder& e);
    uint64_t snapshot_cost(const Encoder& e, const std::vector<BoundUses>& bound, const SnapshotUse& sn) const;
    bool flush_binds_impl(Encoder& e);
    void bind_compute_fit_dummies(Encoder& e);
    void apply_remapped(Encoder& e, const RemapResult& r);
    void remap_reset_compute();
    void remap_reset_render();
    void remap_pass_boundary(bool begin);
    void remap_set_render_pipeline(uint32_t id);
    void remap_set_compute_pipeline(uint32_t id);
    bool remap_set_group0(Encoder& e, const SetBindGroup2Cmd& c);
    void remap_before_draw(Encoder& e);
    void remap_before_dispatch(Encoder& e);
    void note_pipeline_outcome(const Encoder& e, PipelineDrawTable::Outcome outcome, bool dispatch);
    bool dispatch_pipeline_skipped(Encoder& e);
    // Feeds the mesh output gate (mesh_output_model.h) with a dispatch that ran or was dropped.
    void note_mesh_output_dispatch(const Encoder& e, bool ran);
    MeshOutputGate mesh_output_gate;
    std::unordered_map<uint64_t, uint64_t> watch_calls;       // compute hash -> dispatches seen
    std::unordered_map<std::string, uint64_t> watch_digests;  // "<hash> <binding label>" -> last read-back digest
    uint32_t watch_buffer_id(const wgpu::Buffer& b) const;
    void watch_dispatch_call(Encoder& e, const wgpu::Buffer* indirect, uint64_t indirect_offset, const uint32_t* want,
                             const uint32_t* got);
    bool prepare_dispatch(Encoder& e);

    // ---- GPU pass timestamps (gpu_timer.js, #1608) ----
    uint64_t compute_timing_key(uint32_t id) const;
    uint64_t lookahead_hash(const Encoder& e, size_t from, bool compute,
                            const std::optional<uint32_t>& carried = std::nullopt) const;
    void compute_pass_split_before(Encoder& e);
    void spill_isolate_before(Encoder& e);
    void spill_isolate_after(Encoder& e);
    bool spill_next_heavy(const Encoder& e) const;
    void time_split_before(Encoder& e, bool compute);
    bool timer_pass(Encoder& e, d3d12_guest::GpuPassKind kind, uint64_t hash, wgpu::PassTimestampWrites* out);
    bool helper_timing_on() const;
    bool helper_pass(Encoder* e, d3d12_guest::GpuHelper h, d3d12_guest::GpuPassKind kind, wgpu::PassTimestampWrites* tw);
    void timer_resolve(Encoder& e);
    void timer_collect(const Encoder& e);

    // ---- read-backs (wgpu_worker.js _recordReadbackCopy / _startRecordedReadbacks) ----
    static bool copy_compatible_formats(uint8_t a, uint8_t b);
    template <class Bad>
    void record_texture_transcode_copy(wgpu::CommandEncoder& enc, const GpuCopyTexturePayload& c, TextureEntry& dt,
                                       const TextureEntry& st, Bad&& bad);
    void record_texture_copy(wgpu::CommandEncoder& enc, const CopyTextureCmd& cmd);
    void record_readback_copy(wgpu::CommandEncoder& enc, const ReadbackRequest& req);
    void finish_readback(const Impl_ReadbackEntry& e, const uint8_t* mapped, size_t len);
    void start_recorded_readbacks(bool submitted);
    void fail_dropped_readbacks();
    void flush_readbacks_now();
    bool invalid_binds_block(Encoder& e, bool dispatch);
    bool draw_ready(Encoder& e);
    bool draw_allowed(Encoder& e);
    void note_sample_type_hints(const Encoder& e, const AsyncSlot& pipe, bool g0_remap, bool compute);
    void note_remap_sample_type_hint(bool compute, uint32_t pipeline_id, uint32_t binding, uint8_t format);
    void note_dispatch_dummies(const Encoder& e);
    void note_view_dim_dummy(uint64_t vs, uint64_t fs);
    void present();

    // ---- screenshots ----
    static ShotFormat shot_format_of(wgpu::TextureFormat f);
    bool shot_wanted();
    void shot_collect(wgpu::Buffer buf, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt);
    void shot_spawn(std::vector<uint8_t> data, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt);
    void shot_join();
    void shot_title_tick();
    void run_probe(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, const PresentRect& r, bool blitted);
    void run_window_script();
    void write_frame_digest(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, wgpu::TextureFormat f);
    std::ofstream digest_out;

    // ---- read-back helpers ----
    bool map_read(wgpu::Buffer& staging, uint64_t size, std::string* error);
    // Runs `record` inside a validation error scope; false (and *error) if WebGPU rejected it.
    template <class F>
    bool validated(F&& record, std::string* error) {
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
        record();
        struct ScopeResult {
            bool error = false;
            std::string message;
        } sr;
        instance.WaitAny(device.PopErrorScope(
                             wgpu::CallbackMode::WaitAnyOnly,
                             [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, ScopeResult* out) {
                                 out->error = type != wgpu::ErrorType::NoError;
                                 out->message = to_string(msg);
                             },
                             &sr),
                         kWaitForever);
        if (sr.error && error) *error = "validation error: " + sr.message;
        return !sr.error;
    }
};

}  // namespace playgta6::gpu::native_exec
