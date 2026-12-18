// NativeExecutor::Impl translation unit: native_exec_memory_journal.cpp
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

bool NativeExecutor::Impl::journaled_opcode(uint16_t op) {
    switch (op) {
        case 3: case 4: case 5: case 8: case 12: case 13: case 14: case 15: case 19:
        case 22: case 23: case 24: case 25: case 32: case 34: case 35: case 61:  // 61: CreateQuerySet
            return true;
        default:
            return false;
    }
}

void NativeExecutor::Impl::journal_init_budget() {
    journal_budget = options.recovery_journal_bytes;
    if (journal_budget == ExecutorOptions::kDefaultRecoveryJournalBytes) {
        if (const char* v = std::getenv("PG6_RECOVERY_JOURNAL_MB"); v && *v && v[0] != '-') {
            char* end = nullptr;
            const unsigned long long mb = std::strtoull(v, &end, 10);
            if (end != v && *end == '\0') {
                journal_budget = static_cast<uint64_t>(mb) << 20;
            }
        }
    }
    if (options.recovery_journal_auto && journal_budget == ExecutorOptions::kDefaultRecoveryJournalBytes) {
        const uint64_t avail = playgta6::os::available_physical_bytes();
        // Browser-parity host RAM cap: never auto-inflate above kDefaultRecoveryJournalBytes (128 MiB);
        // scale down smoothly on low-RAM machines while keeping explicit overrides untouched.
        journal_budget = std::clamp<uint64_t>(avail / 16, uint64_t{64} << 20, journal_budget);
    }
    stats.journal_budget = journal_budget;
    journal_cap = options.recovery_journal_cap_mb << 20;
    stats.journal_cap_bytes = journal_cap;
}

// Whether `need` more bytes fit: the cap (when set, never above the budget) for content, and for the
// creations that make content give way. The budget alone decides whether a creation can be kept at all.
bool NativeExecutor::Impl::journal_fits(uint64_t need) const {
    const uint64_t limit = journal_cap ? std::min(journal_cap, journal_budget) : journal_budget;
    return stats.journal_bytes + need <= limit;
}

void NativeExecutor::Impl::journal_note_peak() { stats.journal_bytes_peak = std::max(stats.journal_bytes_peak, stats.journal_bytes); }

bool NativeExecutor::Impl::tex_box_contains(const GpuWriteTexturePayload& o, const GpuWriteTexturePayload& i) {
    return o.mip_level == i.mip_level && o.origin_x <= i.origin_x && o.origin_y <= i.origin_y &&
           o.origin_z <= i.origin_z && uint64_t{o.origin_x} + o.width >= uint64_t{i.origin_x} + i.width &&
           uint64_t{o.origin_y} + o.height >= uint64_t{i.origin_y} + i.height &&
           uint64_t{o.origin_z} + o.depth_or_layers >= uint64_t{i.origin_z} + i.depth_or_layers;
}

void NativeExecutor::Impl::journal_kill(size_t idx) {
    JournalEntry& e = journal[idx];
    if (!e.live) return;
    stats.journal_bytes -= e.payload.size();
    if (!e.content) stats.journal_create_bytes -= e.payload.size();
    std::vector<uint8_t>().swap(e.payload);
    e.live = false;
    ++journal_dead;
}

// Drops the journaled content of `id` (its buffer pages / texture writes); the resource is re-created
// empty by a recovery. Later writes to it are not journaled until it is destroyed.
void NativeExecutor::Impl::journal_drop_content(uint32_t id, JournalRes& r) {
    if (r.dropped) return;
    r.dropped = true;
    ++stats.journal_evicted_resources;
    stats.journal_evicted_bytes += r.content_bytes;
    stats.journal_dropped_bytes += r.content_bytes;
    for (size_t idx : r.tex_writes) journal_kill(idx);
    r.tex_writes.clear();
    if (auto it = journal_buffers.find(id); it != journal_buffers.end()) {
        stats.journal_bytes -= it->second.bytes;
        journal_buffers.erase(it);
    }
    r.content_bytes = 0;
}

// Room for `need` more content bytes: first drop resources rewritten in many frames (the title
// uploads them again after a recovery anyway), largest first; if still over budget, drop the oldest
// (then largest) remaining resource content while preserving all creations (shaders, pipelines, BGs).
bool NativeExecutor::Impl::journal_make_room(uint64_t need, uint32_t keep_id) {
    if (journal_fits(need)) return true;
    std::vector<std::pair<uint64_t, uint32_t>> volatile_res;
    for (auto& [id, r] : journal_res)
        if (id != keep_id && !r.dropped && r.frames >= 4 && r.content_bytes) volatile_res.push_back({r.content_bytes, id});
    std::sort(volatile_res.begin(), volatile_res.end(), std::greater<>());
    for (const auto& v : volatile_res) {
        if (journal_fits(need)) break;
        journal_drop_content(v.second, journal_res[v.second]);
    }
    if (journal_fits(need)) return true;
    struct ColdRes {
        uint64_t last_frame;
        uint64_t content_bytes;
        uint32_t id;
    };
    std::vector<ColdRes> cold_res;
    for (auto& [id, r] : journal_res)
        if (id != keep_id && !r.dropped && r.content_bytes) cold_res.push_back({r.last_frame, r.content_bytes, id});
    std::sort(cold_res.begin(), cold_res.end(), [](const ColdRes& a, const ColdRes& b) {
        if (a.last_frame != b.last_frame) return a.last_frame < b.last_frame;
        return a.content_bytes > b.content_bytes;
    });
    for (const ColdRes& c : cold_res) {
        if (journal_fits(need)) break;
        journal_drop_content(c.id, journal_res[c.id]);
    }
    return journal_fits(need);
}

// On the executor thread, before the packet runs: what the journal needs of the executor's state, then
// the journal write itself, inline or (off-thread journal) queued for the running batch.
void NativeExecutor::Impl::journal_record(const Packet& p) {
    if (!journaled_opcode(p.opcode) || journal_budget == 0 || p.payload_bytes < 4 || !p.payload) return;
    uint32_t id;
    std::memcpy(&id, p.payload, 4);
    JournalCtx c;
    c.frame = stats.present_packets;
    if (p.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer)) {
        auto bit = buffers.find(id);
        if (bit == buffers.end()) return;  // a write the executor ignores too
        c.size = bit->second.size;
    } else if (p.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture)) {
        if (!textures.count(id)) return;
    }
    if (journal_async(p)) {
        journal_local.ops.push_back({p, c, false});
        return;
    }
    journal_fence();
    journal_apply(p, c);
    if (journal_async_used) journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
}

void NativeExecutor::Impl::journal_prune_packet(const Packet& p) {
    if (journal_async(p)) {
        journal_local.ops.push_back({p, JournalCtx{}, true});
        return;
    }
    journal_fence();
    journal_prune(read_payload<uint32_t>(p));
    if (journal_async_used) journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
}

// Whether this packet's journal work goes to the watcher thread: the option is on, the watcher runs and
// the payload lies in the retained batch (a packet the executor made itself is journaled inline).
bool NativeExecutor::Impl::journal_async(const Packet& p) const {
    if (!options.recovery_journal_offthread || !journal_host || !cur_batch) return false;
    const uint8_t* b = cur_batch->data();
    return p.payload >= b && p.payload + p.payload_bytes <= b + cur_batch->size();
}

// End of a batch: its operations go to the watcher thread (woken), the batch bytes with them.
void NativeExecutor::Impl::journal_publish() {
    if (journal_local.ops.empty()) return;
    journal_local.keep = cur_batch;
    ++stats.journal_offthread_batches;
    stats.journal_offthread_ops += journal_local.ops.size();
    journal_async_used = true;
    const size_t queued = journal_q.post(std::move(journal_local));
    journal_local = JournalItem{};
    stall_wake();
    if (queued > kJournalMaxQueued) journal_fence();
}

// The fence: every journal operation seen so far is applied when it returns. Before anything on the
// executor thread reads the journal (a recovery, a bind group rebuilt from its packet, the stats).
void NativeExecutor::Impl::journal_fence() {
    if (!journal_async_used) return;
    journal_publish();
    if (!journal_host) {  // the watcher has stopped (teardown): apply what is left here
        journal_drain();
        return;
    }
    if (const uint64_t ns = journal_q.wait_idle()) {
        ++stats.journal_offthread_fences;
        stats.journal_offthread_fence_ns += ns;
    }
}

// On the watcher thread (or the executor thread after it stopped): applies everything queued, in order.
void NativeExecutor::Impl::journal_drain() {
    std::vector<JournalItem> items;
    if (!journal_q.take(items)) return;
    const uint64_t t0 = now_ns();
    if (options.debug_journal_drain_delay_ms)
        std::this_thread::sleep_for(std::chrono::milliseconds(options.debug_journal_drain_delay_ms));
    for (const JournalItem& it : items)
        for (const JournalOp& op : it.ops) {
            if (op.prune)
                journal_prune(read_payload<uint32_t>(op.p));
            else
                journal_apply(op.p, op.c);
        }
    journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
    items.clear();  // the batches are freed here, off the executor thread
    journal_drain_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    journal_q.finish();
}

// stats() / stats_json(): the journal counters with every queued copy applied.
void NativeExecutor::Impl::journal_stats_sync() {
    if (!journal_async_used) return;
    if (journal_host) {
        if (const uint64_t ns = journal_q.wait_idle()) {
            ++stats.journal_offthread_fences;
            stats.journal_offthread_fence_ns += ns;
        }
    }
    stats.journal_offthread_drain_ns = journal_drain_ns.load(std::memory_order_relaxed);
}

uint64_t NativeExecutor::Impl::journal_bytes_now() const {
    return journal_async_used ? journal_bytes_pub.load(std::memory_order_relaxed) : stats.journal_bytes;
}

void NativeExecutor::Impl::journal_apply(const Packet& p, const JournalCtx& c) {
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecJournal);
    uint32_t id;
    std::memcpy(&id, p.payload, 4);
    const bool buf_write = p.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer);
    const bool tex_write = p.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture);
    if (buf_write || tex_write) {
        JournalRes& r = journal_res[id];
        ++r.writes;
        if (r.last_frame != c.frame) {
            r.last_frame = c.frame;
            ++r.frames;
        }
        if (r.dropped) return;
        if (buf_write) {
            if (p.payload_bytes < sizeof(GpuWriteBufferPayload)) return;
            GpuWriteBufferPayload w{};
            std::memcpy(&w, p.payload, sizeof(w));
            const uint64_t len = std::min<uint64_t>(w.data_len, p.payload_bytes - sizeof(w));
            if (len == 0 || uint64_t{w.dst_offset} + len > c.size) return;
            const uint8_t* src = p.payload + sizeof(w);
            JournalBuffer& jb = journal_buffers[id];
            // Growth first (budget), then the copy.
            uint64_t grow = 0;
            for (uint64_t off = w.dst_offset, end = w.dst_offset + len; off < end;) {
                const uint32_t pi = static_cast<uint32_t>(off / kJournalPageBytes);
                const uint64_t pstart = uint64_t{pi} * kJournalPageBytes;
                const uint64_t pend = std::min<uint64_t>(end, pstart + kJournalPageBytes);
                auto pit = jb.pages.find(pi);
                const uint64_t have = pit == jb.pages.end() ? 0 : pit->second.size();
                if (pend - pstart > have) grow += pend - pstart - have;
                off = pend;
            }
            if (grow && !journal_make_room(grow, id)) {
                ++stats.journal_overflows;
                stats.journal_dropped_bytes += grow;
                journal_drop_content(id, r);
                return;
            }
            for (uint64_t off = w.dst_offset, end = w.dst_offset + len; off < end;) {
                const uint32_t pi = static_cast<uint32_t>(off / kJournalPageBytes);
                const uint64_t pstart = uint64_t{pi} * kJournalPageBytes;
                const uint64_t pend = std::min<uint64_t>(end, pstart + kJournalPageBytes);
                std::vector<uint8_t>& pg = jb.pages[pi];
                if (pg.size() < pend - pstart) pg.resize(static_cast<size_t>(pend - pstart), 0);
                std::memcpy(pg.data() + (off - pstart), src + (off - w.dst_offset), static_cast<size_t>(pend - off));
                off = pend;
            }
            jb.bytes += grow;
            jb.flags = p.flags;
            r.content_bytes += grow;
            stats.journal_bytes += grow;
            journal_note_peak();
            return;
        }
        if (p.payload_bytes < sizeof(GpuWriteTexturePayload)) return;
        GpuWriteTexturePayload box{};
        std::memcpy(&box, p.payload, sizeof(box));
        uint64_t freed = 0;
        for (size_t idx : r.tex_writes) {
            const JournalEntry& old = journal[idx];
            if (!old.live) continue;
            GpuWriteTexturePayload ob{};
            std::memcpy(&ob, old.payload.data(), sizeof(ob));
            if (tex_box_contains(box, ob)) freed += old.payload.size();
        }
        if (!journal_fits(p.payload_bytes > freed ? p.payload_bytes - freed : 0) &&
            !journal_make_room(p.payload_bytes > freed ? p.payload_bytes - freed : 0, id)) {
            ++stats.journal_overflows;
            stats.journal_dropped_bytes += p.payload_bytes;
            journal_drop_content(id, r);
            return;
        }
        std::vector<size_t> kept;
        for (size_t idx : r.tex_writes) {
            JournalEntry& old = journal[idx];
            if (!old.live) continue;
            GpuWriteTexturePayload ob{};
            std::memcpy(&ob, old.payload.data(), sizeof(ob));
            if (tex_box_contains(box, ob)) {
                r.content_bytes -= old.payload.size();
                journal_kill(idx);
            } else {
                kept.push_back(idx);
            }
        }
        r.tex_writes = std::move(kept);
        JournalEntry e;
        e.opcode = p.opcode;
        e.flags = p.flags;
        e.id = id;
        e.content = true;
        e.payload.assign(p.payload, p.payload + p.payload_bytes);
        stats.journal_bytes += p.payload_bytes;
        r.content_bytes += p.payload_bytes;
        r.tex_writes.push_back(journal.size());
        journal_by_id[id].push_back(journal.size());
        journal.push_back(std::move(e));
        journal_note_peak();
        if (journal_dead > 4096 && journal_dead * 2 > journal.size()) journal_compact();
        return;
    }
    // A creation: always kept while it fits (content makes room for it).
    if (!journal_make_room(p.payload_bytes, 0)) {
        // Content of the other resources first; creations that alone outgrow the budget end recovery.
        std::vector<uint32_t> ids;
        for (auto& [rid, r] : journal_res)
            if (!r.dropped && r.content_bytes) ids.push_back(rid);
        for (uint32_t rid : ids) {
            if (journal_fits(p.payload_bytes)) break;
            journal_drop_content(rid, journal_res[rid]);
        }
        if (stats.journal_bytes + p.payload_bytes > journal_budget) {
            ++stats.journal_overflows;
            journal_overflowed = true;
            return;
        }
    }
    JournalEntry e;
    e.opcode = p.opcode;
    e.flags = p.flags;
    e.id = id;
    e.payload.assign(p.payload, p.payload + p.payload_bytes);
    stats.journal_bytes += p.payload_bytes;
    stats.journal_create_bytes += p.payload_bytes;
    journal_by_id[id].push_back(journal.size());
    journal.push_back(std::move(e));
    journal_note_peak();
}

void NativeExecutor::Impl::journal_prune(uint32_t id) {
    if (auto it = journal_by_id.find(id); it != journal_by_id.end()) {
        for (size_t idx : it->second) journal_kill(idx);
        journal_by_id.erase(it);
    }
    if (auto it = journal_buffers.find(id); it != journal_buffers.end()) {
        stats.journal_bytes -= it->second.bytes;
        journal_buffers.erase(it);
    }
    journal_res.erase(id);
    if (journal_dead > 4096 && journal_dead * 2 > journal.size()) journal_compact();
}

void NativeExecutor::Impl::journal_compact() {
    std::vector<JournalEntry> kept;
    kept.reserve(journal.size() - journal_dead);
    journal_by_id.clear();
    for (auto& kv : journal_res) kv.second.tex_writes.clear();
    for (JournalEntry& e : journal) {
        if (!e.live) continue;
        journal_by_id[e.id].push_back(kept.size());
        if (e.content) journal_res[e.id].tex_writes.push_back(kept.size());
        kept.push_back(std::move(e));
    }
    journal = std::move(kept);
    journal_dead = 0;
}

// The pipeline-creation counters of the stats (recovery_replay_model.h) and their recompile account.
PipeCounters NativeExecutor::Impl::pipe_counters() const {
    PipeCounters c;
    c.render = stats.render_pipelines;
    c.compute = stats.compute_pipelines;
    c.v1_render = stats.v1_render_pipelines;
    c.v1_compute = stats.v1_compute_pipelines;
    c.async = stats.async_pipelines;
    c.deferred = stats.pipelines_deferred;
    c.deferred_built = stats.pipelines_deferred_built;
    c.auto_layout = stats.auto_layout_pipelines;
    c.auto_layout_remap = stats.auto_layout_remap_pipelines;
    return c;
}

// What a recovery's pipeline creations added to the counters since `before` is a recompile: moved out
// of the title-made counters into stats.recovery_*.
void NativeExecutor::Impl::settle_recompiles(const PipeCounters& before) {
    const PipeCounters keep = recovery_pipes.settle(before, pipe_counters());
    stats.render_pipelines = keep.render;
    stats.compute_pipelines = keep.compute;
    stats.v1_render_pipelines = keep.v1_render;
    stats.v1_compute_pipelines = keep.v1_compute;
    stats.async_pipelines = keep.async;
    stats.pipelines_deferred = keep.deferred;
    stats.pipelines_deferred_built = keep.deferred_built;
    stats.auto_layout_pipelines = keep.auto_layout;
    stats.auto_layout_remap_pipelines = keep.auto_layout_remap;
    const PipeCounters& r = recovery_pipes.recompiled;
    stats.recovery_render_pipelines = r.render;
    stats.recovery_compute_pipelines = r.compute;
    stats.recovery_v1_pipelines = r.v1_render + r.v1_compute;
    stats.recovery_async_pipelines = r.async;
    stats.recovery_pipelines_deferred = r.deferred;
}

uint64_t NativeExecutor::Impl::pipe_use_key(uint32_t id, bool compute) { return uint64_t{id} | (compute ? uint64_t{1} << 32 : 0); }

void NativeExecutor::Impl::capture_pipe_use() {
    recovery_pipe_use.clear();
    for (const auto& [id, e] : render_pipelines)
        if (e.use_last) recovery_pipe_use[pipe_use_key(id, false)] = {e.use_last, e.use_count};
    for (const auto& [id, e] : compute_pipelines)
        if (e.use_last) recovery_pipe_use[pipe_use_key(id, true)] = {e.use_last, e.use_count};
}

// The rebuilt pipelines keep their history, so a second loss orders them by it as well.
void NativeExecutor::Impl::restore_pipe_use() {
    for (auto& [id, e] : render_pipelines)
        if (auto it = recovery_pipe_use.find(pipe_use_key(id, false)); it != recovery_pipe_use.end()) {
            e.use_last = it->second.last_use;
            e.use_count = it->second.uses;
        }
    for (auto& [id, e] : compute_pipelines)
        if (auto it = recovery_pipe_use.find(pipe_use_key(id, true)); it != recovery_pipe_use.end()) {
            e.use_last = it->second.last_use;
            e.use_count = it->second.uses;
        }
}

// Re-dispatches the journal onto the new device in three phases (recovery_replay_model.h): the resources
// (creations and texture writes) in order, every buffer's pages, the pipelines by recent use (hot ones
// first: the compile queue is first-come, first-served), then the v1 bind groups (they take their layout
// from their pipeline). Everything a pipeline is built from precedes it, as in the stream. False: the
// device was lost again.
bool NativeExecutor::Impl::journal_replay() {
    auto dispatch_entry = [&](const JournalEntry& e) {
        Packet p;
        p.opcode = e.opcode;
        p.flags = e.flags;
        p.payload_bytes = static_cast<uint32_t>(e.payload.size());
        p.payload = e.payload.data();
        dispatch_op(p);
        ++stats.recovery_replayed_packets;
        return !lost;
    };
    std::vector<const JournalEntry*> pipelines, bind_groups;
    std::vector<ReplayPipe> meta;
    replay_plan = PipeReplayPlan{};
    replay_hot.clear();
    for (const JournalEntry& e : journal) {
        if (!e.live) continue;
        // Bind groups come back when the stream binds them (recreate_bind_group, like a group evicted for
        // the bind group budget): a std-pack boot holds ~35k, each a Dawn creation in a validation scope,
        // and the title's watchdog allows ~30 s without a frame.
        if (e.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2)) {
            if (bg_evicted.insert(e.id).second) ++stats.recovery_bind_groups_deferred;
            continue;
        }
        switch (replay_phase(e.opcode)) {
            case ReplayPhase::Pipelines: {
                ReplayPipe rp;
                rp.id = e.id;
                rp.compute = is_compute_pipeline_opcode(e.opcode);
                if (auto it = recovery_pipe_use.find(pipe_use_key(rp.id, rp.compute)); it != recovery_pipe_use.end())
                    rp.use = it->second;
                pipelines.push_back(&e);
                meta.push_back(rp);
                break;
            }
            case ReplayPhase::BindGroups:
                bind_groups.push_back(&e);
                break;
            case ReplayPhase::Resources:
                if (!dispatch_entry(e)) return false;
                break;
        }
    }
    std::vector<uint8_t> pkt;
    for (const auto& [id, jb] : journal_buffers) {
        for (const auto& [pi, pg] : jb.pages) {
            if (pg.empty()) continue;
            GpuWriteBufferPayload w{};
            w.id = id;
            w.dst_offset = pi * kJournalPageBytes;
            w.data_len = static_cast<uint32_t>(pg.size());
            pkt.resize(sizeof(w) + pg.size());
            std::memcpy(pkt.data(), &w, sizeof(w));
            std::memcpy(pkt.data() + sizeof(w), pg.data(), pg.size());
            Packet p;
            p.opcode = static_cast<uint16_t>(GpuOpcode::WriteBuffer);
            p.flags = jb.flags;
            p.payload_bytes = static_cast<uint32_t>(pkt.size());
            p.payload = pkt.data();
            dispatch_op(p);
            ++stats.recovery_replayed_packets;
            if (lost) return false;
        }
    }
    replay_plan = plan_pipeline_replay(meta, stats.present_packets, options.recovery_hot_frames);
    for (size_t i : replay_plan.order) {
        if (pipe_tier(meta[i].use, stats.present_packets, options.recovery_hot_frames) == PipeTier::Hot)
            replay_hot.push_back({meta[i].id, meta[i].compute});
        if (!dispatch_entry(*pipelines[i])) return false;
    }
    for (const JournalEntry* e : bind_groups)
        if (!dispatch_entry(*e)) return false;
    return true;
}

// True once the pipeline is built and compiled; false when `timeout_ns` ran out first.
bool NativeExecutor::Impl::wait_pipe_for(const AsyncSlot& slot, uint64_t timeout_ns) {
    if (slot.deferred && !settle(slot, timeout_ns)) return false;
    if (!slot.pending || slot.pending->ready()) return true;
    instance.ProcessEvents();
    if (slot.pending->ready()) return true;
    if (timeout_ns == 0) return false;
    wait_slot(slot, timeout_ns);
    return slot.pending->ready();
}

// Blocks up to `timeout_ns` on the compile of a pending pipeline: its own future, or the replay compile it joined.
void NativeExecutor::Impl::wait_slot(const AsyncSlot& slot, uint64_t timeout_ns) {
    if (slot.pending->join) slot.pending->join->wait(timeout_ns);
    else instance.WaitAny(slot.future, timeout_ns);
}

// The hot pipelines of the replay, in queue order: waits until they all compiled or `budget_ns` is spent.
// Returns how many were still compiling. The frames after a recovery then draw with them instead of
// dropping their draws as pipeline_pending while the (much larger) rest of the queue drains.
uint64_t NativeExecutor::Impl::wait_hot_pipelines(uint64_t budget_ns) {
    std::vector<const AsyncSlot*> slots;
    slots.reserve(replay_hot.size());
    for (const auto& [id, compute] : replay_hot) {
        const AsyncSlot* slot = nullptr;
        if (compute) {
            if (auto it = compute_pipelines.find(id); it != compute_pipelines.end()) slot = &it->second;
        } else if (auto it = render_pipelines.find(id); it != render_pipelines.end()) {
            slot = &it->second;
        }
        if (slot) slots.push_back(slot);
    }
    // All of them are handed to Dawn before the first is waited for (recovery_replay_model.h): its pool
    // compiles them in parallel instead of one after the other.
    return wait_hot_pipelines_parallel(
        slots.size(), budget_ns,
        [&](size_t i, uint64_t left) { return lost || !slots[i]->deferred || settle(*slots[i], left); },
        [&](size_t i, uint64_t left) { return lost || wait_pipe_for(*slots[i], left); }, [] { return now_ns(); });
}

MemorySample NativeExecutor::Impl::memory_sample(const char* tag) const {
    MemorySample s;
    s.tag = tag;
    s.t_ms = (now_ns() - mem_t0_ns) / 1000000ull;
    s.presents = stats.present_packets;
    playgta6::os::GpuMemoryUsage g;
    if (playgta6::os::gpu_memory_usage(&g)) {
        s.gpu_local_usage = g.local_usage;
        s.gpu_local_budget = g.local_budget;
        s.gpu_nonlocal_usage = g.nonlocal_usage;
        s.gpu_nonlocal_budget = g.nonlocal_budget;
    }
    playgta6::os::process_memory_bytes(&s.process_private, &s.process_working_set, nullptr);
    playgta6::os::system_commit_bytes(&s.system_commit, &s.system_commit_limit);
    std::unordered_set<const void*> live;
    live.reserve(textures.size() * 2);
    s.buffers = buffers.size();
    for (const auto& kv : buffers) {
        s.buffer_bytes += kv.second.size;
        note_top_buffer(s.top_buffers, kv.first, kv.second.usage, kv.second.size);
    }
    for (const auto& kv : textures) {
        const TextureEntry& t = kv.second;
        live.insert(t.texture.Get());
        s.texture_bytes += tex_bytes(t.texture);
        s.texture_views += t.views.size() + (t.default_view ? 1 : 0);
        auto twin = [&](const wgpu::Texture& x) {
            if (!x) return;
            live.insert(x.Get());
            ++s.twin_textures;
            s.twin_bytes += tex_bytes(x);
        };
        for (const TwinSlot& ts : t.twins) twin(ts.tex);
        twin(t.norm_twin.tex);
        twin(t.float_depth_twin.tex);
        twin(t.rgb9e5_twin.tex);
        twin(t.bitcast_twin.tex);
        for (const auto& eb : t.extra_bitcast_twins) twin(eb.slot.tex);
    }
    s.textures = textures.size();
    for (const auto& kv : alias_tex_pool)
        for (const AliasTexEntry& entry : kv.second) {
            if (!entry.tex) continue;
            live.insert(entry.tex.Get());
            ++s.alias_textures;
            s.alias_texture_bytes += entry.bytes;
        }
    const AliasScratchStats& as = alias_scratch_pool.stats();
    s.alias_buffers = as.live_count;
    s.alias_buffer_bytes = as.live_bytes;
    for (const auto& kv : snap_textures)
        for (const wgpu::Texture& x : kv.second) {
            live.insert(x.Get());
            ++s.snap_textures;
            s.snap_texture_bytes += tex_bytes(x);
        }
    auto snap_buf = [&](const wgpu::Buffer& b) {
        if (!b) return;
        ++s.snap_buffers;
        s.snap_buffer_bytes += b.GetSize();
    };
    for (const wgpu::Buffer& b : snap_buffers) snap_buf(b);
    for (const wgpu::Buffer& b : snap_free) snap_buf(b);
    for (const wgpu::Texture& x : dummy_textures) live.insert(x.Get());
    s.dummy_objects = dummy_buffers.size() + dummy_samplers.size() + dummy_views.size() + dummy_textures.size() +
                      unref_dummy_w.size() + unref_dummy_r.size();
    s.bind_groups = bind_groups.size();
    s.bind_groups_evicted = bg_evicted.size();
    s.bind_group_layouts = bgls.size() + layouts_by_content.size() + manifest_bgls.size();
    s.pipeline_layouts = pipeline_layouts.size();
    s.render_pipelines = render_pipelines.size();
    s.compute_pipelines = compute_pipelines.size();
    s.shader_modules = shaders.size();
    s.samplers = samplers.size();
    s.query_sets = query_sets.size();
    s.bg_infos = bg_infos.size();
    s.bg_descs = bg_descs.size();
    s.view_meta = view_meta.size();
    s.remap_cache = remap_cache.size();
    // Textures a cache still references that no table owns any more (the swapchain / intermediate /
    // overlay textures are never in view_meta).
    std::unordered_set<const void*> dead;
    auto note = [&](const wgpu::Texture& x) {
        if (!x || live.count(x.Get()) || x.Get() == intermediate.Get() || x.Get() == offscreen.Get()) return;
        if (dead.insert(x.Get()).second) s.dead_texture_bytes_pinned += tex_bytes(x);
    };
    for (const auto& kv : view_meta) note(kv.second.tex);
    for (const auto& kv : bg_infos)
        for (const BgTexInfo& t : kv.second->texs) note(t.meta.tex);
    s.dead_textures_pinned = dead.size();
    s.retired_pending = retired_tex.size() + retired_buf.size() + retired_bg.size();
    s.journal_bytes = journal_bytes_now();
    s.pending_maps = pending_maps;
    // Dawn's own view of what the device holds (#663: the part of the process commit that lives and dies
    // with the device and no table of ours names).
    if (device && !lost) {
        const dawn::native::MemoryUsageInfo mu = dawn::native::ComputeEstimatedMemoryUsageInfo(device.Get());
        s.dawn_est_total = mu.totalUsage;
        s.dawn_est_buffers = mu.buffersUsage;
        s.dawn_est_textures = mu.texturesUsage;
        s.dawn_est_depth = mu.depthStencilTexturesUsage;
        s.dawn_est_msaa = mu.msaaTexturesUsage;
        const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
        s.dawn_alloc_used = am.totalUsedMemory;
        s.dawn_alloc_allocated = am.totalAllocatedMemory;
        s.dawn_alloc_lazy_used = am.totalLazyUsedMemory;
        s.dawn_alloc_lazy_allocated = am.totalLazyAllocatedMemory;
        // The dump walks every Dawn object: only when this sample can become the peak (or is tagged).
        if (*tag || s.gpu_local_usage > mem_timeline.peak().gpu_local_usage) {
            struct Collector final : dawn::native::MemoryDump {
                DawnDumpFold fold;
                void AddScalar(const char* name, const char* key, const char* units, uint64_t value) override {
                    fold.add(name, key, units, value);
                }
                void AddString(const char*, const char*, const std::string&) override {}
            };
            Collector c;
            dawn::native::DumpMemoryStatistics(device.Get(), &c);
            s.dawn_dump = c.fold.json();
        }
    }
    return s;
}

// Byte counters of the executor's host-heap holders for the boot report's host_memory owners (os/host_memory.h).
// WGSL text: only modules no shader worker owns right now (queued and not ready: the worker's fields).
void NativeExecutor::Impl::note_host_owners() const {
    using playgta6::os::HostOwner;
    uint64_t wgsl = 0;
    for (const auto& kv : shaders) {
        const ShaderEntry& e = *kv.second;
        if (!e.queued || e.ready.load(std::memory_order_acquire)) wgsl += e.code.capacity();
    }
    playgta6::os::host_memory_set_owner_bytes(HostOwner::kShaderWgsl, wgsl);
    uint64_t deferred = 0;
    for (const auto* m : {&deferred_render, &deferred_compute}) {
        for (const auto& kv : *m) deferred += kv.second.payload.capacity();
    }
    playgta6::os::host_memory_set_owner_bytes(HostOwner::kDeferredPipelines, deferred);
    uint64_t replay = replay_rec ? replay_rec->text_bytes() : 0;
    {
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        replay += replay_text_bytes;
    }
    playgta6::os::host_memory_set_owner_bytes(HostOwner::kReplayText, replay);
}

void NativeExecutor::Impl::publish_gpu_heap_probe() {
    const uint64_t t_ms = (now_ns() - mem_t0_ns) / 1000000ull;
    if (t_ms < probe_next_ms || !device || lost) return;
    probe_next_ms = t_ms + 1000;
    const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
    uint64_t buffer_bytes = 0;
    for (const auto& kv : buffers) buffer_bytes += kv.second.size;
    playgta6::gpu::GpuHeapProbe& probe = playgta6::gpu::gpu_heap_probe();
    probe.dawn_allocated.store(am.totalAllocatedMemory, std::memory_order_relaxed);
    probe.dawn_used.store(am.totalUsedMemory, std::memory_order_relaxed);
    probe.buffer_bytes.store(buffer_bytes, std::memory_order_relaxed);
}

void NativeExecutor::Impl::sample_memory(const char* tag) {
    playgta6::os::host_memory_compile_observe(compiles_in_flight());  // every frame: bursts are short
    if (trim_credit.open() && device && !lost) {  // a trim's heaps leave the counter within a few ticks
        const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
        credit_dawn_trim(am.totalAllocatedMemory, am.totalUsedMemory);
    }
    publish_gpu_heap_probe();
    if (!*tag && !mem_timeline.due((now_ns() - mem_t0_ns) / 1000000ull)) return;
    playgta6::os::host_memory_set_journal_bytes(journal_bytes_now());
    note_host_owners();
    playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kShaderModules, shaders.size());
    playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kRenderPipelines, render_pipelines.size());
    playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kComputePipelines, compute_pipelines.size());
    if (device && !lost) {
        playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kDawnAllocated,
                                              dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory);
    }
    playgta6::os::host_memory_sample_periodic();  // peak private commit for the boot report's host_memory
    const MemorySample sample = memory_sample(tag);
    mem_timeline.push(sample);
    trim_dawn_slack(sample);
}

// Credits the allocator counter's fall since the last read to the trim that queued the release.
void NativeExecutor::Impl::credit_dawn_trim(uint64_t allocated, uint64_t used) {
    trim_credit.on_sample((now_ns() - mem_t0_ns) / 1000000ull, allocated, used);
    stats.dawn_trim_freed_mb = trim_credit.freed_bytes() >> 20;
}

// Advances Dawn's D3D12 command serial and ticks the device until submitted work completes
// (or `timeout_ns` elapses). Unlike WaitAny(OnSubmittedWorkDone), DeviceTick() drives
// ResourceAllocatorManager::Tick() so destroyed buffers/textures return to their buddy pools
// and pooled ID3D12Heaps queued by ReduceMemoryUsage() (Dawn patch 0004) are actually released.
// Returns true if the device became idle within `timeout_ns`.
bool NativeExecutor::Impl::drain_dawn_queue_for_trim(uint64_t timeout_ns) {
    if (!device || !queue || lost) return false;
    queue.Submit(0, nullptr);
    pending_queue_write_bytes = 0;
    const uint64_t t0 = now_ns();
    bool idle = false;
    while (true) {
        if (!device || lost || dawn::native::IsDeviceLost(device.Get())) break;
        const bool busy = dawn::native::DeviceTick(device.Get());
        if (!busy) {
            idle = true;
            break;
        }
        const uint64_t elapsed_ns = now_ns() - t0;
        if (elapsed_ns >= timeout_ns) break;
        if (elapsed_ns < 1000000ull) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    instance.ProcessEvents();
    return idle && device && !lost;
}

void NativeExecutor::Impl::trim_dawn_slack_values(uint64_t now_ms, uint64_t allocated, uint64_t used,
                                bool force_check, bool urgent_eviction) {
    created_tex_bytes_since_trim_check = 0;
    if (!device || lost || !options.dawn_trim) return;
    credit_dawn_trim(allocated, used);
    const bool high_pressure_due = should_urgent_trim_dawn_slack(
        now_ms, slack_trimmer.has_run(), slack_trimmer.last_run_ms(), allocated, used);
    if (!urgent_eviction && !high_pressure_due && !slack_trimmer.due(now_ms, allocated, used)) return;
    retired_bytes_purged = 0;

    // Pass 1: move any already-empty pooled 4 MiB D3D12 heaps from PooledResourceMemoryAllocator
    // into HeapAllocator::DeallocateResourceHeap (Dawn patch 0004). On D3D12 ReduceMemoryUsageImpl()
    // always returns false and defers actual ID3D12Heap release until the pending serial completes
    // and DeviceTick() runs, so totalAllocatedMemory does not drop until we submit + tick.
    bool more = dawn::native::ReduceMemoryUsage(device.Get());
    if (!device || lost) return;
    dawn::native::AllocatorMemoryInfo am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
    const uint64_t drain_threshold =
        (force_check || urgent_eviction) ? kForcePressureDrainBytes : kPressureDrainAllocatedBytes;
    bool under_vram_pressure = allocated >= drain_threshold;
    if (!under_vram_pressure) {
        playgta6::os::GpuMemoryUsage g{};
        if (playgta6::os::gpu_memory_usage(&g) && g.local_usage >= drain_threshold) {
            under_vram_pressure = true;
        }
    }
    const uint64_t freed_pass1 =
        am_after.totalAllocatedMemory < allocated ? (allocated - am_after.totalAllocatedMemory) : 0;
    const uint64_t slack_before = allocated > used ? (allocated - used) : 0;
    const uint64_t remaining_slack =
        am_after.totalAllocatedMemory > am_after.totalUsedMemory
            ? (am_after.totalAllocatedMemory - am_after.totalUsedMemory)
            : 0;
    bool drain_idle = true;
    uint64_t credit_alloc_start = allocated;
    uint64_t credit_used_start = used;
    const bool want_drain = should_drain_dawn_trim_queue(
        static_cast<bool>(queue), under_vram_pressure, more, urgent_eviction,
        slack_before, remaining_slack, freed_pass1,
        kPressureDrainMinSlackBytes, kAliasScratchTrimDawnMinFreedBytes);
    if (want_drain) {
        constexpr uint64_t kPressureDrainTimeoutNs = 50ull * 1000000ull;
        const uint64_t drain_t0 = now_ns();
        const uint64_t used_before_drain = am_after.totalUsedMemory;
        const uint64_t slack_before_drain = remaining_slack;

        // Step 1: submit & tick to (a) release pooled heaps queued by Pass 1's ReduceMemoryUsage()
        // and (b) retire any recently-destroyed resources into Dawn's buddy heap pools.
        drain_idle = drain_dawn_queue_for_trim(kPressureDrainTimeoutNs);
        if (!device || lost) return;
        const dawn::native::AllocatorMemoryInfo am_mid = dawn::native::GetAllocatorMemoryInfo(device.Get());
        const uint64_t slack_mid =
            am_mid.totalAllocatedMemory > am_mid.totalUsedMemory
                ? (am_mid.totalAllocatedMemory - am_mid.totalUsedMemory)
                : 0;

        // Step 2: empty any buddy pools that Step 1 just populated from newly-retired resources.
        more = dawn::native::ReduceMemoryUsage(device.Get());
        if (!device || lost) return;
        am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
        const uint64_t slack_after_reduce2 =
            am_after.totalAllocatedMemory > am_after.totalUsedMemory
                ? (am_after.totalAllocatedMemory - am_after.totalUsedMemory)
                : 0;

        // Step 3: if Step 1 retired destroyed resources (or Dawn reported more), submit & tick
        // again so Step 2's newly-queued heaps release now instead of waiting for a later frame.
        const bool retired_new_resources =
            am_mid.totalUsedMemory < used_before_drain || slack_mid > slack_before_drain;
        if (should_drain_dawn_trim_post_reduce(
                more, retired_new_resources, slack_after_reduce2, kPressureDrainMinSlackBytes)) {
            // Credit Pass 1's immediate drop separately so Step 2+3's release of newly-retired
            // buddy heaps is measured cleanly from `am_mid` without double-counting.
            trim_credit.on_trim(now_ms, credit_alloc_start, credit_used_start,
                                am_mid.totalAllocatedMemory, am_mid.totalUsedMemory);
            credit_alloc_start = am_mid.totalAllocatedMemory;
            credit_used_start = am_mid.totalUsedMemory;

            const uint64_t elapsed_ns = now_ns() - drain_t0;
            const uint64_t post_budget_ns =
                elapsed_ns < kPressureDrainTimeoutNs
                    ? (kPressureDrainTimeoutNs - elapsed_ns)
                    : (5ull * 1000000ull);
            drain_idle = drain_dawn_queue_for_trim(post_budget_ns);
            if (!device || lost) return;
            am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
        }
    } else if (queue && remaining_slack >= kPressureDrainMinSlackBytes) {
        // Below VRAM pressure: submit Pass 1's pending serial and give DeviceTick() a tiny budget
        // (2 ms) so idle/WARP devices reclaim pooled heaps promptly without stalling active frames.
        constexpr uint64_t kNormalTrimTickBudgetNs = 2ull * 1000000ull;
        drain_idle = drain_dawn_queue_for_trim(kNormalTrimTickBudgetNs);
        if (!device || lost) return;
        am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
    }
    trim_credit.on_trim(now_ms, credit_alloc_start, credit_used_start,
                        am_after.totalAllocatedMemory, am_after.totalUsedMemory);
    stats.dawn_trim_freed_mb = trim_credit.freed_bytes() >> 20;
    slack_trimmer.note_run(now_ms, more || (want_drain && !drain_idle));
    ++stats.dawn_trims;
}

void NativeExecutor::Impl::trim_dawn_slack(const MemorySample& s) {
    const uint64_t now_ms = (now_ns() - mem_t0_ns) / 1000000ull;
    last_slack_check_ms = now_ms;
    trim_dawn_slack_values(now_ms, s.dawn_alloc_allocated, s.dawn_alloc_used);
}

void NativeExecutor::Impl::maybe_trim_dawn_slack(bool force_check, bool urgent_eviction) {
    if (!device || lost || !options.dawn_trim) return;
    const uint64_t now_ms = (now_ns() - mem_t0_ns) / 1000000ull;
    if (!force_check && !urgent_eviction &&
        now_ms < last_slack_check_ms + HighPressureSlackPolicy{}.min_interval_ms) return;
    last_slack_check_ms = now_ms;
    const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
    trim_dawn_slack_values(now_ms, am.totalAllocatedMemory, am.totalUsedMemory, force_check, urgent_eviction);
}

void NativeExecutor::Impl::flush_pending_queue_uploads(bool trim_after) {
    if (!device || !queue || lost) return;
    if (pending_queue_write_bytes == 0 && !trim_after) return;
    if (pending_queue_write_bytes > 0) {
        queue.Submit(0, nullptr);
        pending_queue_write_bytes = 0;
    }
    instance.ProcessEvents();
    if (trim_after) maybe_trim_dawn_slack(true);
}

}  // namespace playgta6::gpu::native_exec
