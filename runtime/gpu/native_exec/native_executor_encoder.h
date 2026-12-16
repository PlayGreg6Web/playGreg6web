#pragma once
// Private definition of NativeExecutor::Impl::Encoder and HelperCopyScope.
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

struct NativeExecutor::Impl::Encoder {
    Impl& s;
    FrameTarget& target;
    wgpu::CommandEncoder enc;
    wgpu::RenderPassEncoder rpass;
    wgpu::ComputePassEncoder cpass;
    bool render_pass_opened = false;
    bool explicit_pass = false;       // the active render pass came from BeginRenderPass
    std::optional<AttachmentSize> explicit_size;
    // Color attachments of another size than the pass's depth attachment render through proxies
    // (plan_attachment_proxies): each proxy's shared region goes back to the title's texture when the pass
    // ends (and in again when a copy ended it in between). render_area: the scissor limit (the intersection).
    struct AttachmentProxy {
        wgpu::Texture proxy, real;
        uint32_t mip = 0, layer = 0, w = 0, h = 0;
        bool store = true;
        bool is_depth = false;
        uint8_t fmt = 0;
    };
    std::vector<AttachmentProxy> proxies;
    bool proxy_reload = false;
    std::optional<AttachmentSize> render_area;
    void proxy_copy(const AttachmentProxy& p, bool out);
    void proxies_out();
    bool group0_bound = false;
    uint8_t bound_groups = 0;  // groups the active pass bound (bit = group): fitted dummies skip them
    // Groups whose last SetBindGroup named an invalid bind group (bit = group): not encoded, and every
    // draw / dispatch is skipped until the slot is set to a valid group or the pass ends.
    uint32_t invalid_binds = 0;
    uint32_t view_dim_binds = 0;  // groups set to a group with a view-dimension dummy (bit = group)
    // Groups set to a group with sample-type dummies (bit = group < 8) and those entries.
    uint32_t sample_type_binds = 0;
    std::array<std::shared_ptr<const std::vector<SampleTypeDummy>>, 8> sample_type_groups;
    // The stream's own bind groups 1..3 of the active pass, to restore after a padded pipeline's
    // draw bound its padding over them (`overridden`).
    struct StreamGroup {
        wgpu::BindGroup group;
        std::vector<uint32_t> offsets;
        std::shared_ptr<const BgUsage> usage;
    };
    // Lazy bind groups (usage_scope_model.h): SetBindGroup is recorded here and encoded at the next draw /
    // dispatch (flush_binds), after the usage-scope check that may split the pass or bind snapshots.
    static constexpr uint32_t kBindSlots = 8;
    std::array<StreamGroup, kBindSlots> want;
    uint8_t want_mask = 0;
    uint8_t dirty_binds = 0;   // groups to (re)encode at the next flush
    uint8_t subst_applied = 0;  // groups whose encoded group is a snapshot substitute
    uint8_t drop_applied = 0;   // ... of them: with dummies for bindings the pipeline does not reference
    bool snap_volatile = false;  // a snapshot bound now must be retaken before the next draw / dispatch
    // Buffer snapshots kept for reuse (this encoder only): a snapshot of a range stays valid until a draw /
    // dispatch binds a writable range overlapping it.
    struct WriteRange {
        uint64_t off, end, seq;
    };
    struct SnapEntry {
        const void* buf;
        uint64_t off, size, seq;
        wgpu::Buffer snap;
    };
    std::unordered_map<const void*, std::vector<WriteRange>> buf_writes;
    uint64_t write_seq = 0;
    std::vector<SnapEntry> snap_cache;
    uint64_t snap_cache_bytes = 0;
    const uint64_t serial;  // tells encoders apart for refresh_depth_twins' look-ahead cache
    Encoder(Impl& impl, FrameTarget& t, wgpu::CommandEncoder ce)
        : s(impl), target(t), enc(std::move(ce)), serial(++impl.encoder_serial) {}
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    ~Encoder() { release_snaps(); }
    void release_snaps();
    // The cached snapshot of [off, off + size) of buf, when nothing wrote it since.
    wgpu::Buffer snap_lookup(const void* buf, uint64_t off, uint64_t size) const;
    void note_write(const void* buf, uint64_t off, uint64_t size);
    UsageScope scope;            // render: the uses encoded in the current pass segment
    // The uses of each encoded group (by use index) that a substitute binds in place of the original
    // (snapshot, unreferenced dummy), and the entries the compute aliasing pass rebuilt (with alias_replaced):
    // what is left is what Dawn sees at the draw / dispatch (scope_violation).
    std::array<std::vector<uint32_t>, kBindSlots> repl;
    std::vector<std::pair<uint32_t, size_t>> alias_swapped;  // (group, entry)
    // Transient BgInfo entries for pg-subst groups created inside this encoder (freed on encoder end,
    // never polluting the persistent `bg_infos` cache or triggering a clear of live stream bind groups).
    std::unordered_map<const void*, std::shared_ptr<BgInfo>> subst_bg_infos;
    uint64_t snap_budget_used = 0;  // small snapshot bytes copied in this encoder (usage_snapshot_budget)
    // What a continuation of a split pass replays: the attachments with load ops, and the pass state.
    std::array<wgpu::RenderPassColorAttachment, kGpuMaxColorAttachments> cont_colors{};
    uint32_t cont_color_count = 0;
    wgpu::RenderPassDepthStencilAttachment cont_ds{};
    bool cont_has_ds = false;
    bool cont_discards = false;  // an attachment of the pass stores Discard (a split loses its contents)
    wgpu::RenderPipeline cur_rpipe;
    wgpu::ComputePipeline cur_cpipe;
    struct VertexBinding {
        wgpu::Buffer buffer;
        uint64_t offset = 0;
    };
    std::array<VertexBinding, 16> vbs{};
    wgpu::Buffer ib;
    wgpu::IndexFormat ib_format = wgpu::IndexFormat::Uint16;
    uint64_t ib_offset = 0;
    std::optional<std::array<float, 6>> viewport;
    std::optional<std::array<uint32_t, 4>> scissor;
    std::optional<wgpu::Color> blend;
    std::optional<uint32_t> stencil_ref;

    // Per-pass Dawn state diff tracker (zero heap allocations, #2268): compares exact Dawn C
    // handles and parameters to elide redundant Set* calls within the active pass only.
    static constexpr uint32_t kTrackedBindGroups = 4;
    static constexpr uint32_t kTrackedDynamicOffsets = 16;
    static constexpr uint32_t kTrackedVertexBuffers = 8;

    struct BoundGroup {
        WGPUBindGroup handle = nullptr;
        uint32_t offset_count = 0;
        uint32_t offsets[kTrackedDynamicOffsets]{};
        bool valid = false;
    };
    struct BoundVb {
        WGPUBuffer handle = nullptr;
        uint64_t offset = 0;
        uint64_t size = 0;
        bool valid = false;
    };
    struct BoundIb {
        WGPUBuffer handle = nullptr;
        wgpu::IndexFormat format = wgpu::IndexFormat::Undefined;
        uint64_t offset = 0;
        uint64_t size = 0;
        bool valid = false;
    };
    struct BoundViewport {
        float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f, min_d = 0.0f, max_d = 0.0f;
        bool valid = false;
    };
    struct BoundScissor {
        uint32_t x = 0, y = 0, w = 0, h = 0;
        bool valid = false;
    };
    struct BoundStencilRef {
        uint32_t ref = 0;
        bool valid = false;
    };
    struct BoundBlendConst {
        double r = 0.0, g = 0.0, b = 0.0, a = 0.0;
        bool valid = false;
    };

    WGPURenderPipeline bound_render_pipe = nullptr;
    BoundGroup bound_render_groups[kTrackedBindGroups]{};
    BoundVb bound_vbs[kTrackedVertexBuffers]{};
    BoundIb bound_ib{};
    BoundViewport bound_viewport{};
    BoundScissor bound_scissor{};
    BoundStencilRef bound_stencil_ref{};
    BoundBlendConst bound_blend_const{};

    WGPUComputePipeline bound_compute_pipe = nullptr;
    BoundGroup bound_compute_groups[kTrackedBindGroups]{};

    void reset_render_pass_state();
    void reset_compute_pass_state();

    static bool float_bits_eq(float a, float b);
    static bool double_bits_eq(double a, double b);
    static bool bind_group_matches(const BoundGroup& cur, WGPUBindGroup h, size_t offset_count,
                                   const uint32_t* offsets);
    static void record_bind_group(BoundGroup& cur, WGPUBindGroup h, size_t offset_count, const uint32_t* offsets);

    void set_render_pipeline(const wgpu::RenderPipeline& pipe);
    void set_render_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                               const uint32_t* offsets);
    void set_vertex_buffer(uint32_t slot, const wgpu::Buffer& buffer, uint64_t offset, uint64_t size);
    void set_index_buffer(const wgpu::Buffer& buffer, wgpu::IndexFormat format, uint64_t offset, uint64_t size);
    void set_viewport(float x, float y, float w, float h, float min_d, float max_d);
    void set_scissor_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    void set_stencil_reference(uint32_t ref);
    void set_blend_constant(const wgpu::Color& color);
    void set_compute_pipeline(const wgpu::ComputePipeline& pipe);
    void set_compute_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                                const uint32_t* offsets);

    void bind(uint32_t g, const wgpu::BindGroup& group, const std::vector<uint32_t>& offsets,
              std::shared_ptr<const BgUsage> usage);
    // flush_binds_impl / compute_scope_blocked scratch, reused across draws and dispatches.
    std::vector<BoundUses> flush_bound;
    std::vector<std::vector<uint8_t>> flush_snapped;
    std::array<std::vector<uint32_t>, kBindSlots> flush_drops, flush_subst_dyn;
    std::array<BgUses, kBindSlots> flush_masked;
    // The continuation of a render pass: every attachment loads what the earlier segment stored.
    void set_continuation(const wgpu::RenderPassColorAttachment* colors, uint32_t count,
                          const wgpu::RenderPassDepthStencilAttachment* ds);
    // A split: the active pass ends here (its commands become their own command buffer with split_passes).
    void end_segment();
    // ... and continues in a new pass of the same kind with the same state (no timestamps).
    void resume_render(bool timed = false, uint64_t key = 0);
    void resume_compute(bool timed = false, uint64_t key = 0);
    std::array<StreamGroup, kFitMaxGroups> stream_groups;
    uint8_t overridden = 0;
    // The compute pass's bound groups as the stream set them (bit of alias_replaced: a rebuilt group with a
    // buffer copy is what the pass has actually bound).
    std::array<StreamGroup, 8> cbound;
    uint8_t alias_replaced = 0;
    std::optional<uint32_t> active_pipeline;
    PassFormats pass_fmt;              // the active explicit pass's attachment state (known = false: not tracked)
    bool variant_blocked = false;      // the attachment-state variant of the active pipeline is still compiling
    std::optional<uint32_t> active_compute;
    // _preparePassCommandsForFlush compute filter state
    bool had_explicit_compute = false, compute_valid = false;
    bool compute_failed = false;  // the compute pipeline's async compile failed
    bool compute_pending = false;  // compute pipeline still compiling past the wait budget
    uint64_t compute_pending_hash = 0;
    uint64_t compute_quarantined_hash = 0;  // the bound compute shader's hash when it is quarantined
    // GPU pass timestamps: the commands being encoded (for the pass's pipeline look-ahead) and
    // the ring slot of this submit (-2: not opened yet, -1: no free slot).
    const std::vector<PassCmd>* cmds = nullptr;
    size_t idx = 0;
    int timer_slot = -2;
    size_t timer_passes = 0;
    // gpu_time_per_dispatch: the open pass's timing (timestamp pair, its key, dispatches / draws encoded into it).
    bool pass_timed = false;
    uint64_t pass_key = 0;
    uint32_t pass_ops = 0;
    // compute_pass_max_dispatches: dispatches the title put into the open compute pass across its splits, and
    // whether the pass is being ended by such a split right now (cut() counts the submits made there).
    uint32_t cpass_dispatches = 0;
    uint64_t cpass_key = 0;  // its timing key: every part of it is timed under this key (estimate = parts x average part)
    bool splitting_compute = false;
    // spill_isolate: the open compute pass was begun by a spill split and holds no dispatch yet (any other pass
    // end clears it); the last dispatch was spill-heavy and so is the next one (no split between them).
    bool spill_fresh = false;
    bool spill_heavy_run = false;
    void note_pass_timing(bool timed, uint64_t key);
    // gpu_time_split: the open per-pipeline segment of the active pass (its end query, key and kind).
    bool seg_open = false;
    uint32_t seg_end = 0;
    uint64_t seg_hash = 0;
    // split_passes: the command buffers of the passes already ended, submitted in order by submit().
    std::vector<wgpu::CommandBuffer> done;

    // Guest occlusion queries: the active one (one at a time) and the ended ones whose pool slots
    // (occ_before_draw) are folded into their results (occ_fold) before this encoder is submitted.
    std::vector<GuestOcclusionQuery> occ = s.occ_carry;  // the active ones go on from the last encoder
    bool occ_seg_open = false;  // the active render pass has the active queries' slot begun
    std::vector<GuestOcclusionQuery> occ_done;
    uint32_t occ_used = 0;  // pool slots taken in this encoder
    // --dump-probe: the probed draws of this encoder (two pool slots each; resolved by probe_resolve).
    using Probe = EncoderProbe;
    std::vector<Probe> probes;
    // --dump-inputs: the dumped draws of this encoder whose ranges are copied out when their pass ends
    // (Impl::inputs_copy).
    using InputCap = EncoderInputCap;
    std::vector<InputCap> input_caps;
    void occ_seg_close();

    // split_passes: a pass just ended; its commands become a command buffer of their own, so a
    // validation error in it cannot invalidate the passes before or after it.
    // submit_budget_ns: the passes encoded so far are estimated to keep the GPU busy for the budget: they
    // are submitted now (at this pass boundary) so the rest of the frame goes into a later submit.
    void cut();
    // Outside a pass: everything encoded so far is submitted now; encoding goes on in a new encoder.
    void submit_now();
    // Finishes the last command buffer and submits every one in encode order (one Submit each: Dawn
    // rejects a whole Submit when any buffer in it is invalid).
    void submit();

    // gpu_time_split: the pass-level write keeps only the begin query; the end is written inside the
    // pass (seg_close) so later segments can follow.
    void seg_begin(wgpu::PassTimestampWrites& tw, bool timed, uint64_t hash);
    wgpu::QuerySet timer_queries() const;
    void seg_close();
    // A SetPipeline / SetComputePipeline in the active pass: a different timing key closes the segment
    // and starts the next one.
    void seg_switch(uint64_t hash, d3d12_guest::GpuPassKind kind);

    void end_active();
    // A copy / readback the executor records itself ends the open pass, but the title's state (bind groups,
    // vertex / index buffers, pipeline, dynamic state) is still current: it is kept, and the next pass of the
    // same kind re-sets it lazily (resume_render / the dirty binds). keep_kind: 0 none, 1 render, 2 compute.
    uint8_t keep_kind = 0;
    void end_for_copy();
    void ensure_render();
    void ensure_compute();
    std::optional<AttachmentSize> swapchain_size() const;
    // _getActivePassTargetSize
    std::optional<AttachmentSize> target_size() const;
};

struct NativeExecutor::Impl::HelperCopyScope {
    Encoder* e = nullptr;
    wgpu::QuerySet qs;
    uint32_t end_q = 0;
    static void stamp(Encoder& enc, const wgpu::QuerySet& q, uint32_t index) {
        wgpu::PassTimestampWrites t{};
        t.querySet = q;
        t.beginningOfPassWriteIndex = index;
        t.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
        wgpu::ComputePassDescriptor cd{};
        cd.timestampWrites = &t;
        enc.enc.BeginComputePass(&cd).End();
    }
    HelperCopyScope(Impl& s, Encoder& enc, d3d12_guest::GpuHelper h) {
        if (!s.helper_timing_on() || enc.rpass || enc.cpass || enc.timer_slot == -1) return;
        wgpu::PassTimestampWrites tw{};
        if (!s.timer_pass(enc, d3d12_guest::GpuPassKind::Copy, d3d12_guest::gpu_helper_key(h), &tw)) return;
        stamp(enc, tw.querySet, tw.beginningOfPassWriteIndex);
        e = &enc;
        qs = tw.querySet;
        end_q = tw.endOfPassWriteIndex;
    }
    ~HelperCopyScope() {
        if (e && !e->rpass && !e->cpass) stamp(*e, qs, end_q);
    }
    HelperCopyScope(const HelperCopyScope&) = delete;
    HelperCopyScope& operator=(const HelperCopyScope&) = delete;
};

// After the title's draw: ends its query, draws it again with the probe variant under the second one and puts
// the title's pipeline back (the bound groups, buffers and dynamic state stay).
template <class Draw>
void NativeExecutor::Impl::probe_end(Encoder& e, int idx, const Draw& draw) {
    e.rpass.EndOcclusionQuery();
    const Encoder::Probe& q = e.probes[static_cast<size_t>(idx)];
    e.set_render_pipeline(q.pipe);
    e.rpass.BeginOcclusionQuery(q.covered_slot);
    draw();
    e.rpass.EndOcclusionQuery();
    e.set_render_pipeline(e.cur_rpipe);
}

}  // namespace playgta6::gpu::native_exec
