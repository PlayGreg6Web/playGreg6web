// NativeExecutor::Impl translation unit: native_exec_device.cpp
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

void NativeExecutor::Impl::record_validation(const char* kind, const std::string& text, uint64_t packet, uint16_t opcode) {
    std::string key = text.size() > 700 ? text.substr(0, 700) : text;
    std::lock_guard<std::mutex> lock(validation_mutex);
    ++validation_total;
    ValidationEntry& e = validation_errors[key];
    if (e.count++ == 0) {
        e.first_packet = packet;
        e.first_opcode = opcode;
        e.kind = kind;
    }
    ++e.by_opcode[opcode];
}

std::string NativeExecutor::Impl::render_pipeline_ctx(uint32_t id) const {
    auto it = render_pipelines.find(id);
    if (it == render_pipelines.end()) return "rp" + std::to_string(id) + "(unknown)";
    return "rp" + std::to_string(id) + "(vs=" + hash_hex(it->second.vs_hash) + " fs=" + hash_hex(it->second.fs_hash) + ")";
}

std::string NativeExecutor::Impl::compute_pipeline_ctx(uint32_t id) const {
    auto it = compute_hash.find(id);
    return "cp" + std::to_string(id) + "(cs=" + (it == compute_hash.end() ? std::string("?") : hash_hex(it->second)) + ")";
}

// The pipelines and bind groups the frame's recorded passes use (encoded and submitted by the Present).
std::string NativeExecutor::Impl::frame_scope_context() const {
    std::vector<std::string> items;
    std::set<std::string> seen;
    auto add = [&](std::string v) {
        if (items.size() < 24 && seen.insert(v).second) items.push_back(std::move(v));
    };
    for (const PassCmd& c : pass_cmds) {
        if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) add(render_pipeline_ctx(sp->id));
        else if (const auto* cp = std::get_if<SetComputePipelineCmd>(&c)) add(compute_pipeline_ctx(cp->id));
        else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&c)) add("bg" + std::to_string(b1->id));
        else if (const auto* b2 = std::get_if<SetBindGroup2Cmd>(&c)) add("bg" + std::to_string(b2->bind_group_id));
    }
    std::string out;
    for (const std::string& i : items) out += (out.empty() ? "" : " ") + i;
    return out;
}

// The resource ids a packet names, read after the packet ran (pipelines then hold their shader hashes).
std::string NativeExecutor::Impl::packet_scope_context(const Packet& p) const {
    const uint32_t n = p.payload_bytes;
    switch (static_cast<GpuOpcode>(p.opcode)) {
        case GpuOpcode::CreateRenderPipeline2:
            if (n >= sizeof(GpuCreateRenderPipeline2Payload)) {
                const auto h = read_payload<GpuCreateRenderPipeline2Payload>(p);
                return render_pipeline_ctx(h.id) + " vs_module=" + std::to_string(h.vs_module_id) +
                       " fs_module=" + std::to_string(h.fs_module_id) + " layout=" + std::to_string(h.pipeline_layout_id);
            }
            break;
        case GpuOpcode::CreateComputePipeline2:
            if (n >= sizeof(GpuCreateComputePipeline2Payload)) {
                const auto h = read_payload<GpuCreateComputePipeline2Payload>(p);
                return compute_pipeline_ctx(h.id) + " cs_module=" + std::to_string(h.cs_module_id);
            }
            break;
        case GpuOpcode::CreateRenderPipeline:
            if (n >= sizeof(GpuCreateRenderPipelinePayload)) {
                const auto h = read_payload<GpuCreateRenderPipelinePayload>(p);
                return "rp" + std::to_string(h.id) + " vs_module=" + std::to_string(h.vs_shader_id) +
                       " fs_module=" + std::to_string(h.fs_shader_id);
            }
            break;
        case GpuOpcode::CreateComputePipeline:
            if (n >= sizeof(GpuCreateComputePipelinePayload)) {
                const auto h = read_payload<GpuCreateComputePipelinePayload>(p);
                return "cp" + std::to_string(h.id) + " cs_module=" + std::to_string(h.cs_shader_id);
            }
            break;
        case GpuOpcode::CreateBindGroup2:
            if (n >= sizeof(GpuCreateBindGroup2Payload)) {
                const auto h = read_payload<GpuCreateBindGroup2Payload>(p);
                std::string c = "bg" + std::to_string(h.id) + " layout=" + std::to_string(h.layout_id) + " resources=";
                const uint64_t cnt = std::min<uint64_t>(h.entry_count, (n - 16) / sizeof(GpuBindGroupEntry2));
                for (uint64_t i = 0; i < cnt && i < 16; ++i) {
                    GpuBindGroupEntry2 e;
                    std::memcpy(&e, p.payload + 16 + i * sizeof(GpuBindGroupEntry2), sizeof e);
                    c += (i ? "," : "") + std::to_string(e.resource_type) + ":" + std::to_string(e.resource_id);
                }
                return c;
            }
            break;
        case GpuOpcode::CreateBindGroup:
            if (n >= sizeof(GpuCreateBindGroupPayload)) {
                const auto h = read_payload<GpuCreateBindGroupPayload>(p);
                return "bg" + std::to_string(h.id) + " pipeline=" + std::to_string(h.pipeline_id);
            }
            break;
        case GpuOpcode::CreateShaderModule:
            if (n >= 4) return "shader_module=" + std::to_string(read_payload<uint32_t>(p));
            break;
        case GpuOpcode::SetPipeline:
            if (n >= 4) return render_pipeline_ctx(read_payload<uint32_t>(p));
            break;
        case GpuOpcode::SetComputePipeline:
            if (n >= 4) return compute_pipeline_ctx(read_payload<uint32_t>(p));
            break;
        default:
            break;
    }
    return "";
}

// The adapter's identity (adapter_model.h): backend, vendor / device ids, CPU or not and, on D3D, the LUID.
AdapterIdentity NativeExecutor::Impl::identity_of(const wgpu::Adapter& a) {
    wgpu::AdapterInfo info;
    a.GetInfo(&info);
    AdapterIdentity id{backend_name(info.backendType), info.vendorID, info.deviceID,
                       info.adapterType == wgpu::AdapterType::CPU, to_string(info.description)};
    wgpu::AdapterPropertiesD3D d3d{};
    wgpu::AdapterInfo with_d3d;
    with_d3d.nextInChain = &d3d;
    if (a.GetInfo(&with_d3d) == wgpu::Status::Success)
        id.luid = (static_cast<uint64_t>(d3d.adapterLUIDHighPart) << 32) | d3d.adapterLUIDLowPart;
    return id;
}

// DRED (PG6_DRED=1, diagnosis only): D3D12 auto-breadcrumbs and page-fault tracking. A hung or faulted
// device reports its fence as complete, so the in-flight record names work queued after the hang; DRED
// still knows, per command list, the last operation the GPU finished. Enabled process-wide before the
// first D3D12 device, read back at a device loss.
#ifdef _WIN32
static bool dred_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("PG6_DRED");
        if (!v || !*v || *v == '0') return false;
        HMODULE d3d12 = LoadLibraryA("d3d12.dll");
        using GetDebugInterface = HRESULT(WINAPI*)(REFIID, void**);
        auto get = d3d12 ? reinterpret_cast<GetDebugInterface>(GetProcAddress(d3d12, "D3D12GetDebugInterface")) : nullptr;
        Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings> settings;
        if (!get || FAILED(get(IID_PPV_ARGS(&settings)))) {
            std::fprintf(stderr, "[native_exec] dred: settings unavailable\n");
            return false;
        }
        settings->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        settings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        std::fprintf(stderr, "[native_exec] dred: auto-breadcrumbs and page faults on\n");
        return true;
    }();
    return on;
}

static std::string dred_op_name(D3D12_AUTO_BREADCRUMB_OP op) {
    switch (op) {
        case D3D12_AUTO_BREADCRUMB_OP_SETMARKER: return "marker";
        case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT: return "begin_event";
        case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT: return "end_event";
        case D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED: return "draw";
        case D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED: return "draw_indexed";
        case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT: return "execute_indirect";
        case D3D12_AUTO_BREADCRUMB_OP_DISPATCH: return "dispatch";
        case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION: return "copy_buffer";
        case D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION: return "copy_texture";
        case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE: return "copy_resource";
        case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE: return "resolve";
        case D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW: return "clear_rtv";
        case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW: return "clear_uav";
        case D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW: return "clear_dsv";
        case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER: return "barrier";
        case D3D12_AUTO_BREADCRUMB_OP_PRESENT: return "present";
        case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA: return "resolve_query";
        case D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION: return "begin_submission";
        case D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION: return "end_submission";
        default: return "op" + std::to_string(static_cast<int>(op));
    }
}

// One line per command list the GPU had not finished (the ops around the last finished one, and the op
// counts before / after it), then the page fault, if there was one. A list stopped on an ExecuteIndirect
// The unfinished lists' ExecuteIndirect counts go to `culprit`.
using DredCulprit = std::function<void(const std::vector<NativeExecutor::Impl::DredList>&)>;
static void dred_report(const wgpu::Device& device, const DredCulprit& culprit) {
    Microsoft::WRL::ComPtr<ID3D12Device> d3d = dawn::native::d3d12::GetD3D12Device(device.Get());
    Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> dred;
    if (!d3d || FAILED(d3d.As(&dred))) {
        std::fprintf(stderr, "[native_exec] dred: no data\n");
        return;
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT bc{};
    if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&bc))) {
        int lists = 0, open = 0;
        std::vector<NativeExecutor::Impl::DredList> open_lists;
        for (const D3D12_AUTO_BREADCRUMB_NODE* n = bc.pHeadAutoBreadcrumbNode; n; n = n->pNext, ++lists) {
            const uint32_t count = n->BreadcrumbCount;
            const uint32_t last = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0;
            if (last >= count || !n->pCommandHistory) continue;  // finished
            ++open;
            std::string line = "[native_exec] dred: list " + std::to_string(lists) + " ops " + std::to_string(count) +
                               " finished " + std::to_string(last) + ":";
            std::map<std::string, uint32_t> done, todo;
            for (uint32_t i = 0; i < count; ++i) ++(i < last ? done : todo)[dred_op_name(n->pCommandHistory[i])];
            for (uint32_t i = last > 8 ? last - 8 : 0; i < std::min(count, last + 8); ++i)
                line += (i == last ? " >>" : " ") + dred_op_name(n->pCommandHistory[i]);
            line += " | done:";
            for (const auto& [k, v] : done) line += " " + k + "=" + std::to_string(v);
            line += " | not done:";
            for (const auto& [k, v] : todo) line += " " + k + "=" + std::to_string(v);
            std::fprintf(stderr, "%s\n", line.c_str());
            NativeExecutor::Impl::DredList l;
            for (uint32_t i = 0; i < count; ++i) {
                const D3D12_AUTO_BREADCRUMB_OP op = n->pCommandHistory[i];
                if (op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT) ++l.indirect, l.indirect_done += i < last;
            }
            l.stopped_on_indirect = n->pCommandHistory[last] == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
            open_lists.push_back(l);
        }
        std::fprintf(stderr, "[native_exec] dred: %d command list(s), %d not finished\n", lists, open);
        culprit(open_lists);
    }
    D3D12_DRED_PAGE_FAULT_OUTPUT pf{};
    if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&pf))) {
        int existing = 0, freed = 0;
        for (const D3D12_DRED_ALLOCATION_NODE* a = pf.pHeadExistingAllocationNode; a; a = a->pNext) ++existing;
        for (const D3D12_DRED_ALLOCATION_NODE* a = pf.pHeadRecentFreedAllocationNode; a; a = a->pNext) ++freed;
        std::fprintf(stderr, "[native_exec] dred: page fault va 0x%llx, allocations there %d, recently freed there %d\n",
                     static_cast<unsigned long long>(pf.PageFaultVA), existing, freed);
    }
}
#endif

void NativeExecutor::Impl::dred_note_indirect(bool compute, uint32_t pipeline, uint32_t buffer, uint64_t offset) {
    DredIndirect d;
    if (compute) d.key = sub_pipe_key(pipeline);
    d.pipeline = pipeline;
    d.buffer = buffer;
    d.offset = offset;
    d.compute = compute;
    dred_open.push_back(d);
}

void NativeExecutor::Impl::dred_seal(uint64_t seq, uint64_t dispatches, uint64_t draws) {
    if (dred_submits.size() >= kDredSubmits) dred_submits.erase(dred_submits.begin());
    dred_submits.push_back({seq, dispatches, draws, std::move(dred_open)});
    dred_open.clear();
}

// The unfinished lists run in submission order and the last one holds the newest submitted indirect ops
// (Dawn's D3D12 backend can record several queue.Submit into one list): counting back from the newest
// sealed indirect op over the lists after the stopped one and its unfinished ops names the op it stopped on.
void NativeExecutor::Impl::dred_name_culprit(const std::vector<DredList>& open) {
    std::vector<std::pair<uint64_t, const DredIndirect*>> ops;  // (submit seq, op), oldest first
    for (const DredSubmit& s : dred_submits)
        for (const DredIndirect& d : s.ops) ops.emplace_back(s.seq, &d);
    for (size_t i = 0; i < open.size(); ++i) {
        if (!open[i].stopped_on_indirect) continue;
        uint64_t back = open[i].indirect - open[i].indirect_done;  // the stopped op and the ones after it
        for (size_t j = i + 1; j < open.size(); ++j) back += open[j].indirect;
        if (back > ops.size()) {
            std::fprintf(stderr, "[native_exec] dred: list %zu: the stopped op is %llu indirect ops back, %zu kept\n", i,
                         static_cast<unsigned long long>(back), ops.size());
            continue;
        }
        const size_t at = ops.size() - back;
        const uint64_t seq = ops[at].first;
        const DredIndirect& d = *ops[at].second;
        uint64_t size = 0;
        if (auto b = buffers.find(d.buffer); b != buffers.end() && b->second.buffer) size = b->second.buffer.GetSize();
        uint32_t same = 0, nth = 0;  // kept indirect ops with the same pipeline; this one's index among them
        for (size_t k = 0; k < ops.size(); ++k)
            if (ops[k].second->compute == d.compute && ops[k].second->pipeline == d.pipeline) nth += k < at, ++same;
        std::fprintf(stderr,
                     "[native_exec] dred: culprit: list %zu stopped on indirect op %u of %u = submit %llu, a %s, pipeline "
                     "%u hash %s inline %s, args buffer %u (%llu bytes) offset %llu; use %u of %u kept of this pipeline\n",
                     i, open[i].indirect_done, open[i].indirect, static_cast<unsigned long long>(seq),
                     d.compute ? "dispatch" : "draw", d.pipeline, inflight_hash_hex(d.key.hash).c_str(),
                     inflight_hash_hex(d.key.inline_hash).c_str(), d.buffer, static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(d.offset), nth, same);
        for (size_t k = at > 3 ? at - 3 : 0; k < std::min(ops.size(), at + 4); ++k)
            std::fprintf(stderr, "[native_exec] dred:   %s indirect op %zu: submit %llu %s pipeline %u hash %s\n",
                         k == at ? ">>" : "  ", k, static_cast<unsigned long long>(ops[k].first),
                         ops[k].second->compute ? "dispatch" : "draw", ops[k].second->pipeline,
                         inflight_hash_hex(ops[k].second->key.hash).c_str());
    }
}

// The WebGPU instance (Dawn's physical devices). A device-loss recovery that finds the adapter removed
// makes a new one: Dawn's D3D12 physical device keeps the removed ID3D12Device, and D3D12 hands that same
// (removed) device to every later D3D12CreateDevice on the adapter until all its references are gone.
bool NativeExecutor::Impl::create_instance(CreateStatus* status, std::string* error) {
#ifdef _WIN32
    dred_on = dred_enabled();  // before the first D3D12 device
#endif
    static const wgpu::InstanceFeatureName kFeatures[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = kFeatures;
    // Strict mode: Dawn backend validation (the D3D12 debug layer where installed); its messages
    // arrive through the logging callback and are counted with the packet being executed.
    dawn::native::DawnInstanceDescriptor dawn_idesc;
    if (options.gpu_validation) {
        dawn_idesc.backendValidationLevel = dawn::native::BackendValidationLevel::Full;
        dawn_idesc.SetLoggingCallback(
            [](wgpu::LoggingType type, wgpu::StringView msg, Impl* self) {
                if (type != wgpu::LoggingType::Error && type != wgpu::LoggingType::Warning) return;
                self->record_validation("log", std::string(type == wgpu::LoggingType::Error ? "[error] " : "[warning] ") + to_string(msg),
                                        self->validation_cur_packet, self->validation_cur_opcode);
            },
            this);
        idesc.nextInChain = &dawn_idesc;
    }
    // --adapter warp and every recovery enumerate the instance's whole adapter list themselves.
    if (options.force_fallback_adapter || run_adapter) {
        native_instance = std::make_unique<dawn::native::Instance>(&idesc);
        wgpuInstanceAddRef(native_instance->Get());
        instance = wgpu::Instance::Acquire(native_instance->Get());
    } else {
        instance = wgpu::CreateInstance(&idesc);
    }
    if (!instance) {
        *status = CreateStatus::Failed;
        *error = "wgpuCreateInstance failed";
        return false;
    }
    return true;
}

// The window's surface on the current instance (no window: nothing to make).
bool NativeExecutor::Impl::create_surface(std::string* error) {
    if (!window) return true;
#ifdef _WIN32
    wgpu::SurfaceSourceWindowsHWND src{};
    src.hinstance = window->native_instance();
    src.hwnd = window->native_handle();
    wgpu::SurfaceDescriptor sdesc{};
    sdesc.nextInChain = &src;
    surface = instance.CreateSurface(&sdesc);
#endif
    if (!surface) {
        *error = "CreateSurface failed";
        return false;
    }
    return true;
}

bool NativeExecutor::Impl::init(CreateStatus* status, std::string* error) {
    if (!create_instance(status, error)) return false;
    swap_width = options.width ? options.width : 1;
    swap_height = options.height ? options.height : 1;
    stream_w = swap_width;
    stream_h = swap_height;
    if (!options.window && options.present_width && options.present_height) {
        swap_width = options.present_width;  // headless canvas of its own size: the stream is blitted into it
        swap_height = options.present_height;
    }
    if (!options.window_script.empty()) {
        std::vector<TimedWindowAction> actions;
        if (!parse_window_script(options.window_script, &actions, error)) {
            *status = CreateStatus::Failed;
            return false;
        }
        script.set(std::move(actions));
    }
    shot_dir = options.screenshot_dir.empty() ? default_screenshot_dir() : std::filesystem::path(options.screenshot_dir);
    if (options.window) {
        window = NativeWindow::create(options.title, swap_width, swap_height, error);
        if (!window) {
            *status = CreateStatus::Failed;
            return false;
        }
        if (!create_surface(error)) {
            *status = CreateStatus::Failed;
            return false;
        }
    }

    return acquire_device(status, error);
}

// Adapter + device (+ offscreen canvas, timers): the first creation and every device-loss recovery.
bool NativeExecutor::Impl::acquire_device(CreateStatus* status, std::string* error) {
    if (debug_failed_acquires > 0) {  // tests: a device the driver will not create (e.g. out of memory)
        --debug_failed_acquires;
        if (status) *status = CreateStatus::Failed;
        if (error) *error = "simulated device creation failure";
        return false;
    }
    features = DeviceFeatures{};
    timer_slots.clear();
    time_ring.reset();
    wgpu::RequestAdapterOptions aopts{};
    aopts.compatibleSurface = surface;
    // Experimental features (timestamps inside passes) are only exposed by an adapter made with unsafe APIs.
    static const char* const kAdapterUnsafe[] = {"allow_unsafe_apis"};
    wgpu::DawnTogglesDescriptor adapter_toggles{};
    if (options.gpu_time_split) {
        adapter_toggles.enabledToggleCount = 1;
        adapter_toggles.enabledToggles = kAdapterUnsafe;
        aopts.nextInChain = &adapter_toggles;
    }
    struct AdapterResult {
        wgpu::Adapter adapter;
        std::string message;
    } ar;
    if (native_instance && options.force_fallback_adapter) {
        // --adapter warp: Dawn's forceFallbackAdapter finds no D3D12 WARP (it is listed as a CPU adapter by plain
        // enumeration), so pick the CPU adapter from the enumeration of this very instance.
        for (dawn::native::Adapter& cand : native_instance->EnumerateAdapters(&aopts)) {
            wgpu::AdapterInfo ci;
            wgpu::Adapter(cand.Get()).GetInfo(&ci);
            if (ci.adapterType != wgpu::AdapterType::CPU) continue;
            wgpuAdapterAddRef(cand.Get());
            ar.adapter = wgpu::Adapter::Acquire(cand.Get());
            break;
        }
        if (!ar.adapter) ar.message = "no software (CPU) adapter";
    } else if (native_instance && run_adapter) {
        // A recovery (adapter_model.h): the run's GPU out of the list this instance offers, not the one
        // RequestAdapter ranks first (WARP, while the GPU's D3D12 device cannot be created yet).
        std::vector<dawn::native::Adapter> cands = native_instance->EnumerateAdapters(&aopts);
        std::vector<AdapterIdentity> offered;
        for (dawn::native::Adapter& cand : cands) offered.push_back(identity_of(wgpu::Adapter(cand.Get())));
        const int at = pick_recovery_adapter(*run_adapter, offered);
        ar.message = "offered: " + describe_offered_adapters(offered);
        if (at >= 0) {
            wgpuAdapterAddRef(cands[static_cast<size_t>(at)].Get());
            ar.adapter = wgpu::Adapter::Acquire(cands[static_cast<size_t>(at)].Get());
        } else {
            ++stats.recovery_adapter_mismatches;
            *status = CreateStatus::NoAdapter;
            *error = "the instance did not offer the run's adapter (" + run_adapter->description + "); " + ar.message;
            return false;
        }
    } else instance.WaitAny(
        instance.RequestAdapter(
            &aopts, wgpu::CallbackMode::WaitAnyOnly,
            [](wgpu::RequestAdapterStatus s, wgpu::Adapter a, wgpu::StringView msg, AdapterResult* out) {
                if (s == wgpu::RequestAdapterStatus::Success) out->adapter = std::move(a);
                else out->message = to_string(msg);
            },
            &ar),
        kWaitForever);
    if (!ar.adapter) {
        *status = CreateStatus::NoAdapter;
        *error = "no WebGPU adapter" + (ar.message.empty() ? std::string() : ": " + ar.message);
        return false;
    }
    adapter_handle = ar.adapter;
    wgpu::AdapterInfo info;
    adapter_handle.GetInfo(&info);
    adapter.backend = backend_name(info.backendType);
    adapter.vendor = to_string(info.vendor);
    adapter.architecture = to_string(info.architecture);
    adapter.device = to_string(info.device);
    adapter.description = to_string(info.description);
    const AdapterIdentity identity = identity_of(adapter_handle);
    if (!run_adapter) {
        run_adapter = identity;
    } else if (!same_adapter(*run_adapter, identity)) {
        // adapter_model.h: the run's adapter is not open yet (the lost device still lives, or the driver
        // is still resetting it); a device on another one (WARP) would run the title in software.
        ++stats.recovery_adapter_mismatches;
        adapter_handle = nullptr;
        *status = CreateStatus::NoAdapter;
        *error = "the instance offered another adapter (" + identity.description + (identity.cpu ? ", CPU" : "") +
                 ") than the run's (" + run_adapter->description + ")";
        return false;
    }

    // The features tools/replay/replay.html requests (those the adapter has), default limits:
    // the replay page is the reference the executor is compared against.
    struct Want {
        wgpu::FeatureName name;
        bool DeviceFeatures::*flag;
    };
    const Want wants[] = {
        {wgpu::FeatureName::TextureCompressionBC, &DeviceFeatures::bc},
        {wgpu::FeatureName::Depth32FloatStencil8, &DeviceFeatures::depth32_stencil8},
        {wgpu::FeatureName::Float32Filterable, &DeviceFeatures::float32_filterable},
        {wgpu::FeatureName::Float32Blendable, &DeviceFeatures::float32_blendable},
        {wgpu::FeatureName::DepthClipControl, &DeviceFeatures::depth_clip_control},
        {wgpu::FeatureName::DualSourceBlending, &DeviceFeatures::dual_source_blending},
        {wgpu::FeatureName::BGRA8UnormStorage, &DeviceFeatures::bgra8_storage},
        {wgpu::FeatureName::RG11B10UfloatRenderable, &DeviceFeatures::rg11b10_renderable},
        {wgpu::FeatureName::TextureFormatsTier1, &DeviceFeatures::tier1},
        {wgpu::FeatureName::Subgroups, &DeviceFeatures::subgroups},
    };
    std::vector<wgpu::FeatureName> required;
    for (const Want& w : wants) {
        if (w.name == wgpu::FeatureName::Float32Filterable && options.disable_float32_filterable) continue;
        if (adapter_handle.HasFeature(w.name)) {
            required.push_back(w.name);
            features.*(w.flag) = true;
        }
    }
    // Live mode: pack shader modules are compiled on shader workers (shader_workers.h), which needs
    // a device whose API calls may come from several threads.
    bool want_worker_sync = false;
    if (options.async_pipelines && !options.gpu_validation &&
        adapter_handle.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) {
        required.push_back(wgpu::FeatureName::ImplicitDeviceSynchronization);
        want_worker_sync = true;
    }
    // GPU pass timestamps (gpu_timer.js requests 'timestamp-query' when the adapter has it).
    // Chrome quantizes timestamp queries to 100 us; native Dawn gets exact values (the toggle
    // is turned off), which is what per-pass GPU time needs.
    wgpu::DawnTogglesDescriptor toggles{};
    static const char* const kDisabledToggles[] = {"timestamp_quantization"};
    // Persistent blob cache: Dawn asks for / hands over its compiled shader and pipeline blobs
    // through these hooks; the store lives under <root>/<title>/<Dawn build>-<adapter>.
    // (The C++ wrapper has no callback converters for these raw-pointer hooks: the C struct is
    // filled directly; wgpu::ChainedStruct has the layout of WGPUChainedStruct.)
    WGPUDawnCacheDeviceDescriptor cache_desc = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
    bool have_cache = false;
    std::string iso_key;
    if (!options.blob_cache_root.empty()) {
#ifdef PG6_DAWN_COMMIT
        const std::string dawn_build = std::string(PG6_DAWN_COMMIT).substr(0, 12);
#else
        const std::string dawn_build = "dawn";
#endif
        const std::string adapter_key = adapter.vendor + "-" + adapter.device + "-" + adapter.backend + "-" +
                                        std::to_string(BlobCache::fnv1a(adapter.description.data(), adapter.description.size()) & 0xffffffffu) +
                                        "-" + std::to_string(info.vendorID) + "-" + std::to_string(info.deviceID);
        const std::string dir = BlobCache::versioned_dir(options.blob_cache_root, options.blob_cache_title, dawn_build, adapter_key);
        if (blob_cache_opened || blob_cache.open(dir, options.blob_cache_max_bytes)) {
            if (!blob_cache_opened) BlobCache::prune_stale_siblings((std::filesystem::path(dir).parent_path()).string(), dir, 30);
            blob_cache_opened = true;
            have_cache = true;
            iso_key = "pg6-" + BlobCache::sanitize(options.blob_cache_title);
            cache_desc.isolationKey = {iso_key.data(), iso_key.size()};  // iso outlives RequestDevice (below)
            cache_desc.dawnLoadCacheDataCallbackInfo.callback = [](size_t key_size, const uint8_t* key, size_t value_size,
                                                                   uint8_t* value, void* c, void*) -> size_t {
                return static_cast<BlobCache*>(c)->load(key, key_size, value, value_size);
            };
            cache_desc.dawnLoadCacheDataCallbackInfo.userdata1 = &blob_cache;
            cache_desc.dawnStoreCacheDataCallbackInfo.callback = [](size_t key_size, const uint8_t* key, size_t value_size,
                                                                    const uint8_t* value, void* c, void*) {
                static_cast<BlobCache*>(c)->store(key, key_size, value, value_size);
            };
            cache_desc.dawnStoreCacheDataCallbackInfo.userdata1 = &blob_cache;
        }
    }
    static const char* const kValidationToggles[] = {"enable_immediate_error_handling", "use_user_defined_labels_in_backend"};
    std::vector<const char*> enabled_toggles;
    if (options.gpu_validation) enabled_toggles.assign(std::begin(kValidationToggles), std::end(kValidationToggles));
    const bool want_timing = (options.gpu_timing || options.guest_queries) &&
                             adapter_handle.HasFeature(wgpu::FeatureName::TimestampQuery);
    if (want_timing) {
        required.push_back(wgpu::FeatureName::TimestampQuery);
        features.timestamp_query = true;
        // gpu_time_split: timestamps inside a pass (an experimental Dawn feature behind allow_unsafe_apis).
        if (options.gpu_time_split &&
            adapter_handle.HasFeature(wgpu::FeatureName::ChromiumExperimentalTimestampQueryInsidePasses)) {
            required.push_back(wgpu::FeatureName::ChromiumExperimentalTimestampQueryInsidePasses);
            features.timestamp_inside_passes = true;
            enabled_toggles.push_back("allow_unsafe_apis");
        }
        toggles.disabledToggleCount = 1;
        toggles.disabledToggles = kDisabledToggles;
    }
    // PG6_DAWN_TOGGLES=a,-b (diagnosis only, #3380): enable toggle a, disable b. The strings outlive RequestDevice.
    static std::vector<std::string> env_toggles;
    std::vector<const char*> disabled_toggles(toggles.disabledToggles, toggles.disabledToggles + toggles.disabledToggleCount);
    // D3D12 (#3380): Dawn zero-fills a resource on its first GPU use, inside the sync scope of the dispatch or
    // draw that uses it (copies from its zero buffer, a barrier, then the command). On NVIDIA an ExecuteIndirect
    // right after such clears hung the GPU (DEVICE_HUNG) within 48-125 s in every in-game boot; with the lazy
    // clear off, a 311 s boot ran clean. The title never relied on zeroed resources (console memory is not
    // cleared either). PG6_LAZY_CLEAR=1 keeps Dawn's lazy clear.
    if (info.backendType == wgpu::BackendType::D3D12) {
        const char* lc = std::getenv("PG6_LAZY_CLEAR");
        if (!(lc && lc[0] == '1')) disabled_toggles.push_back("lazy_clear_resource_on_first_use");
    }
    if (const char* v = std::getenv("PG6_DAWN_TOGGLES")) {
        env_toggles.clear();
        for (std::string_view s(v); !s.empty();) {
            const size_t comma = std::min(s.find(','), s.size());
            if (comma) env_toggles.emplace_back(s.substr(0, comma));
            s.remove_prefix(std::min(comma + 1, s.size()));
        }
        for (const std::string& t : env_toggles) {
            if (t[0] == '-') disabled_toggles.push_back(t.c_str() + 1);
            else enabled_toggles.push_back(t.c_str());
            std::fprintf(stderr, "[native_exec] dawn toggle %s\n", t.c_str());
        }
    }
    if (!disabled_toggles.empty()) {
        toggles.disabledToggleCount = disabled_toggles.size();
        toggles.disabledToggles = disabled_toggles.data();
    }
    if (!enabled_toggles.empty()) {
        toggles.enabledToggleCount = enabled_toggles.size();
        toggles.enabledToggles = enabled_toggles.data();
    }
    // Limits (requestNegotiatedDevice): each optional limit above the WebGPU default, capped.
    wgpu::Limits adapter_limits{};
    wgpu::Limits required_limits{};
    bool have_limits = false;
    if (adapter_handle.GetLimits(&adapter_limits) == wgpu::Status::Success) {
        const uint64_t supported[kOptionalLimitCount] = {
            adapter_limits.maxSampledTexturesPerShaderStage, adapter_limits.maxSamplersPerShaderStage,
            adapter_limits.maxStorageBuffersPerShaderStage,  adapter_limits.maxUniformBuffersPerShaderStage,
            adapter_limits.maxStorageTexturesPerShaderStage, adapter_limits.maxBindingsPerBindGroup,
            adapter_limits.maxBufferSize,                    adapter_limits.maxStorageBufferBindingSize,
            adapter_limits.maxComputeWorkgroupStorageSize,   adapter_limits.maxTextureDimension1D,
            adapter_limits.maxTextureDimension2D,            adapter_limits.maxTextureDimension3D,
            adapter_limits.maxTextureArrayLayers,            adapter_limits.maxColorAttachments,
            adapter_limits.maxColorAttachmentBytesPerSample, adapter_limits.maxBindGroups,
            adapter_limits.maxInterStageShaderVariables,     adapter_limits.maxVertexBuffers,
            adapter_limits.maxVertexAttributes,              adapter_limits.maxDynamicUniformBuffersPerPipelineLayout,
            adapter_limits.maxComputeInvocationsPerWorkgroup, adapter_limits.maxComputeWorkgroupSizeX,
            adapter_limits.maxComputeWorkgroupSizeY};
        uint64_t want[kOptionalLimitCount];
        for (size_t i = 0; i < kOptionalLimitCount; ++i) {
            const auto v = negotiated_limit(kOptionalLimitSpecs[i], supported[i]);
            want[i] = v ? *v : 0;
            have_limits = have_limits || v.has_value();
        }
        required_limits.maxSampledTexturesPerShaderStage = want[0] ? static_cast<uint32_t>(want[0]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxSamplersPerShaderStage = want[1] ? static_cast<uint32_t>(want[1]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxStorageBuffersPerShaderStage = want[2] ? static_cast<uint32_t>(want[2]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxUniformBuffersPerShaderStage = want[3] ? static_cast<uint32_t>(want[3]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxStorageTexturesPerShaderStage = want[4] ? static_cast<uint32_t>(want[4]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxBindingsPerBindGroup = want[5] ? static_cast<uint32_t>(want[5]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxBufferSize = want[6] ? want[6] : WGPU_LIMIT_U64_UNDEFINED;
        required_limits.maxStorageBufferBindingSize = want[7] ? want[7] : WGPU_LIMIT_U64_UNDEFINED;
        required_limits.maxComputeWorkgroupStorageSize = want[8] ? static_cast<uint32_t>(want[8]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxTextureDimension1D = want[9] ? static_cast<uint32_t>(want[9]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxTextureDimension2D = want[10] ? static_cast<uint32_t>(want[10]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxTextureDimension3D = want[11] ? static_cast<uint32_t>(want[11]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxTextureArrayLayers = want[12] ? static_cast<uint32_t>(want[12]) : WGPU_LIMIT_U32_UNDEFINED;
        // Per-pass limits (wide MRT sets = 40 B/sample over the 32 B default, interpolants, vertex streams).
        required_limits.maxColorAttachments = want[13] ? static_cast<uint32_t>(want[13]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxColorAttachmentBytesPerSample = want[14] ? static_cast<uint32_t>(want[14]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxBindGroups = want[15] ? static_cast<uint32_t>(want[15]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxInterStageShaderVariables = want[16] ? static_cast<uint32_t>(want[16]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxVertexBuffers = want[17] ? static_cast<uint32_t>(want[17]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxVertexAttributes = want[18] ? static_cast<uint32_t>(want[18]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxDynamicUniformBuffersPerPipelineLayout = want[19] ? static_cast<uint32_t>(want[19]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxComputeInvocationsPerWorkgroup = want[20] ? static_cast<uint32_t>(want[20]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxComputeWorkgroupSizeX = want[21] ? static_cast<uint32_t>(want[21]) : WGPU_LIMIT_U32_UNDEFINED;
        required_limits.maxComputeWorkgroupSizeY = want[22] ? static_cast<uint32_t>(want[22]) : WGPU_LIMIT_U32_UNDEFINED;
    }
    // Features + limits, then features only, then a bare device (the worker's order; the
    // timestamp feature rides along with the features and is dropped with them).
    struct DeviceResult {
        wgpu::Device device;
        std::string message;
    } dr;
    enum Attempt { kFeaturesAndLimits, kFeaturesOnly, kBare };
    for (const Attempt attempt : {kFeaturesAndLimits, kFeaturesOnly, kBare}) {
        if (attempt == kFeaturesAndLimits && !have_limits) continue;
        wgpu::DeviceDescriptor ddesc{};
        const bool with_features = attempt != kBare;
        if ((with_features && want_timing) || options.gpu_validation || !env_toggles.empty() ||
            !disabled_toggles.empty()) ddesc.nextInChain = &toggles;
        if (have_cache) {
            cache_desc.chain.next = const_cast<WGPUChainedStruct*>(reinterpret_cast<const WGPUChainedStruct*>(ddesc.nextInChain));
            ddesc.nextInChain = reinterpret_cast<const wgpu::ChainedStruct*>(&cache_desc.chain);
        }
        if (with_features) {
            ddesc.requiredFeatureCount = required.size();
            ddesc.requiredFeatures = required.data();
        }
        if (attempt == kFeaturesAndLimits) ddesc.requiredLimits = &required_limits;
        ddesc.SetUncapturedErrorCallback(
            [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView msg, Impl* self) {
                if (shader_worker_tls()) {  // drained by the executor thread (drain_worker_errors)
                    std::lock_guard<std::mutex> lock(self->worker_error_mu);
                    ++self->worker_error_count;
                    if (self->worker_errors.size() < 64) self->worker_errors.push_back(to_string(msg));
                    return;
                }
                if (self->replayed_error()) return;
                ++self->stats.device_errors;
                ++self->unattributed_errors;
                self->last_unattributed_present = self->stats.present_packets;
                self->stats.last_device_error = to_string(msg);
                self->device_error_kinds.record(self->cur_opcode, self->stats.last_device_error);
                if (self->stats.device_error_log.size() < 20) self->stats.device_error_log.push_back(to_string(msg));
                if (self->options.gpu_validation)
                    self->record_validation("uncaptured", to_string(msg), self->validation_cur_packet, self->validation_cur_opcode);
            },
            this);
        ddesc.SetDeviceLostCallback(
            wgpu::CallbackMode::AllowSpontaneous,
            [](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView msg, Impl* self) {
                if (reason == wgpu::DeviceLostReason::Destroyed) return;  // our own teardown
                if (reason == wgpu::DeviceLostReason::FailedCreation) {
                    // A RequestDevice that failed (RequestDevice reports it too): no device was lost, and the
                    // reason of the loss being recovered from (e.g. DXGI_ERROR_DEVICE_HUNG) stays reported.
                    self->stats.last_device_error = to_string(msg);
                    return;
                }
                ++self->stats.device_lost;
                ++self->stats.device_lost_events;
                self->stats.last_device_error = to_string(msg);
                self->stats.device_lost_message = to_string(msg);
                self->stats.device_lost_reason = reason == wgpu::DeviceLostReason::Unknown           ? "unknown"
                                                 : reason == wgpu::DeviceLostReason::FailedCreation  ? "failed_creation"
                                                 : reason == wgpu::DeviceLostReason::CallbackCancelled ? "callback_cancelled"
                                                                                                      : "other";
                self->lost = true;
            },
            this);
        dr = DeviceResult{};
        instance.WaitAny(
            adapter_handle.RequestDevice(
                &ddesc, wgpu::CallbackMode::WaitAnyOnly,
                [](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView msg, DeviceResult* out) {
                    if (s == wgpu::RequestDeviceStatus::Success) out->device = std::move(d);
                    else out->message = to_string(msg);
                },
                &dr),
            kWaitForever);
        if (dr.device) {
            negotiated_limits_applied = attempt == kFeaturesAndLimits;
            stats.limits_raised = negotiated_limits_applied;
            if (attempt == kBare) {  // the features were dropped with the request
                features = DeviceFeatures{};
                required.clear();
                want_worker_sync = false;
            }
            break;
        }
    }
    if (!dr.device) {
        *status = CreateStatus::Failed;
        *error = "RequestDevice failed: " + dr.message;
        return false;
    }
    device = dr.device;
    stats.blob_cache_on_device = have_cache;
    queue = device.GetQueue();
    if (want_worker_sync && !shader_workers.running()) {
        const unsigned n = shader_worker_count(std::thread::hardware_concurrency(), std::getenv("PG6_SHADER_WORKERS"));
        if (n) shader_workers.start(n);
    }
    // A rebuilt device without the feature keeps the (idle) threads but compiles on this thread again.
    use_shader_workers = want_worker_sync && shader_workers.running();
    stats.shader_workers = use_shader_workers ? shader_workers.size() : 0;
    wgpu::Limits limits{};
    if (device.GetLimits(&limits) == wgpu::Status::Success) {
        if (limits.maxComputeWorkgroupsPerDimension >= 1) max_workgroups_per_dim = limits.maxComputeWorkgroupsPerDimension;
        max_uniform_binding = limits.maxUniformBufferBindingSize;
        max_storage_binding = limits.maxStorageBufferBindingSize;
        if (limits.minStorageBufferOffsetAlignment >= 4) storage_offset_align = limits.minStorageBufferOffsetAlignment;
        stage_limits.uniform_buffers = limits.maxUniformBuffersPerShaderStage;
        stage_limits.storage_buffers = limits.maxStorageBuffersPerShaderStage;
        stage_limits.sampled_textures = limits.maxSampledTexturesPerShaderStage;
        stage_limits.samplers = limits.maxSamplersPerShaderStage;
        stage_limits.storage_textures = limits.maxStorageTexturesPerShaderStage;
        stats.limit_uniform_buffers_per_stage = stage_limits.uniform_buffers;
        stats.limit_storage_buffers_per_stage = stage_limits.storage_buffers;
        stats.limit_sampled_textures_per_stage = stage_limits.sampled_textures;
        stats.limit_samplers_per_stage = stage_limits.samplers;
        stats.limit_storage_textures_per_stage = stage_limits.storage_textures;
        // The adapter's own per-stage maxima (requested above where they exceed the defaults): a
        // layout over these cannot be raised into range, only fitted to the WGSL.
        std::fprintf(stderr,
                     "[native_exec] per-stage limits (adapter / device): uniform buffers %u / %u, storage buffers "
                     "%u / %u, sampled textures %u / %u, samplers %u / %u, storage textures %u / %u\n",
                     adapter_limits.maxUniformBuffersPerShaderStage, limits.maxUniformBuffersPerShaderStage,
                     adapter_limits.maxStorageBuffersPerShaderStage, limits.maxStorageBuffersPerShaderStage,
                     adapter_limits.maxSampledTexturesPerShaderStage, limits.maxSampledTexturesPerShaderStage,
                     adapter_limits.maxSamplersPerShaderStage, limits.maxSamplersPerShaderStage,
                     adapter_limits.maxStorageTexturesPerShaderStage, limits.maxStorageTexturesPerShaderStage);
        std::fprintf(stderr,
                     "[native_exec] texture limits (adapter / device): 1D %u / %u, 2D %u / %u, 3D %u / %u, array layers %u / %u\n",
                     adapter_limits.maxTextureDimension1D, limits.maxTextureDimension1D,
                     adapter_limits.maxTextureDimension2D, limits.maxTextureDimension2D,
                     adapter_limits.maxTextureDimension3D, limits.maxTextureDimension3D,
                     adapter_limits.maxTextureArrayLayers, limits.maxTextureArrayLayers);
        std::fprintf(stderr,
                     "[native_exec] per-pass limits (adapter / device): color attachments %u / %u, color bytes per sample "
                     "%u / %u, bind groups %u / %u, inter-stage variables %u / %u, vertex buffers %u / %u, vertex attributes %u / %u\n",
                     adapter_limits.maxColorAttachments, limits.maxColorAttachments,
                     adapter_limits.maxColorAttachmentBytesPerSample, limits.maxColorAttachmentBytesPerSample,
                     adapter_limits.maxBindGroups, limits.maxBindGroups,
                     adapter_limits.maxInterStageShaderVariables, limits.maxInterStageShaderVariables,
                     adapter_limits.maxVertexBuffers, limits.maxVertexBuffers,
                     adapter_limits.maxVertexAttributes, limits.maxVertexAttributes);
    }
    if (!surface) create_offscreen();
    if (options.gpu_timing) setup_timers(adapter_handle.HasFeature(wgpu::FeatureName::TimestampQuery));
    stall_attach();
    *status = CreateStatus::Ok;
    return true;
}

void NativeExecutor::Impl::setup_timers(bool adapter_has_feature) {
    time_table = options.gpu_time ? options.gpu_time : &d3d12_guest::gpu_time_table();
    stats.timer_supported = features.timestamp_query;
    stats.timer_split_supported = features.timestamp_inside_passes;
    if (options.gpu_time_per_dispatch) {
        time_table->set_per_dispatch(true);
        std::fprintf(stderr, "[native] gpu_time_per_dispatch: passes are split around every dispatch / draw batch to time "
                             "single shaders; this is slow, for diagnosis only\n");
    }
    if (options.gpu_time_split && !features.timestamp_inside_passes)
        std::fprintf(stderr, "[native] gpu_time_split: the adapter lacks timestamp-query-inside-passes; passes are timed whole\n");
    if (!adapter_has_feature) {
        time_table->set_support(d3d12_guest::GpuTimeTable::Support::Unavailable, "adapter lacks timestamp-query");
        return;
    }
    // PG6_GPU_TIME_FULL=1 (diagnosis only, #3380): time every pass of a heavy frame. The default ring (4 submits in
    // flight, 256 passes each) leaves most of an in-game frame (15+ submits of up to 512 passes) untimed.
    const char* full_env = std::getenv("PG6_GPU_TIME_FULL");
    const bool full = full_env && *full_env == '1';
    const size_t timer_max_passes =
        options.gpu_time_per_dispatch || full ? kTimerMaxPassesPerDispatch : kTimerMaxPasses;
    const size_t timer_slots_n = full ? 64 : kTimerSlots;
    if (full) std::fprintf(stderr, "[native] gpu timing: full (%zu submits x %zu passes)\n", timer_slots_n, timer_max_passes);
    time_ring = std::make_unique<d3d12_guest::GpuTimeRing>(timer_slots_n, timer_max_passes);
    for (size_t i = 0; i < timer_slots_n; ++i) {
        TimerSlot slot;
        wgpu::QuerySetDescriptor qd{};
        qd.type = wgpu::QueryType::Timestamp;
        qd.count = static_cast<uint32_t>(timer_max_passes * 2);
        slot.queries = device.CreateQuerySet(&qd);
        wgpu::BufferDescriptor rb{};
        rb.size = timer_max_passes * 2 * 8;
        rb.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
        slot.resolve = device.CreateBuffer(&rb);
        wgpu::BufferDescriptor sb{};
        sb.size = rb.size;
        sb.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        slot.staging = device.CreateBuffer(&sb);
        timer_slots.push_back(std::move(slot));
    }
}

void NativeExecutor::Impl::create_offscreen() {
    wgpu::TextureDescriptor td{};
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc |
               wgpu::TextureUsage::TextureBinding;
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {swap_width, swap_height, 1};
    td.format = swap_format;
    wgpu::TextureFormat view_fmt = wgpu::TextureFormat::Undefined;
    const uint8_t sibling_code = compatible_view_format_code(wgpu_format_code(swap_format));
    if (sibling_code != 0) {
        view_fmt = wgpu_format(sibling_code);
        td.viewFormatCount = 1;
        td.viewFormats = &view_fmt;
    }
    offscreen = device.CreateTexture(&td);
}

// Fifo makes GetCurrentTexture block for the vertical blank (and far longer behind a busy compositor):
// the guest's frame pacing is its own, so auto prefers Mailbox (no tearing), then Immediate; Fifo is the
// always-supported fallback. --present-mode forces one (validated against the surface, falls back with a
// log line). Rendering is unchanged, only when a frame reaches the screen.
wgpu::PresentMode NativeExecutor::Impl::pick_present_mode() {
    if (!present_mode_known) {
        present_mode_known = true;
        uint8_t mask = 0;
        wgpu::SurfaceCapabilities caps{};
        if (surface.GetCapabilities(adapter_handle, &caps) == wgpu::Status::Success) {
            for (size_t i = 0; i < caps.presentModeCount; ++i) {
                if (caps.presentModes[i] == wgpu::PresentMode::Fifo) mask |= kModeFifo;
                if (caps.presentModes[i] == wgpu::PresentMode::Mailbox) mask |= kModeMailbox;
                if (caps.presentModes[i] == wgpu::PresentMode::Immediate) mask |= kModeImmediate;
            }
        }
        const PresentSelection sel = select_present_mode(options.present_mode, mask);
        if (!sel.note.empty()) std::fprintf(stderr, "[native_exec] %s\n", sel.note.c_str());
        present_mode_name = present_choice_name(sel.actual);
        present_mode = sel.actual == PresentChoice::Mailbox ? wgpu::PresentMode::Mailbox
                     : sel.actual == PresentChoice::Immediate ? wgpu::PresentMode::Immediate
                                                              : wgpu::PresentMode::Fifo;
        std::fprintf(stderr, "[native_exec] present mode: %s (requested %s)\n", present_mode_name.c_str(),
                     present_choice_name(options.present_mode));
    }
    return present_mode;
}

// --max-fps: sleep (then yield-spin the last 0.5 ms) until the next present is due.
void NativeExecutor::Impl::apply_frame_cap() {
    if (options.max_fps == 0) return;
    const uint64_t now = now_ns();
    const uint64_t wait = frame_cap_wait_ns(options.max_fps, cap_anchor_ns, now);
    if (wait > 600000ull) std::this_thread::sleep_for(std::chrono::nanoseconds(wait - 500000ull));
    while (now_ns() < now + wait) std::this_thread::yield();
    cap_anchor_ns = frame_cap_next_anchor(options.max_fps, cap_anchor_ns, now_ns());
}

void NativeExecutor::Impl::configure_surface(uint32_t w, uint32_t h) {
    wgpu::SurfaceConfiguration cfg{};
    cfg.device = device;
    cfg.format = swap_format;
    cfg.usage = wgpu::TextureUsage::RenderAttachment;
    cfg.usage |= wgpu::TextureUsage::CopySrc;  // F12 / --screenshot-at read the stream image back (also the digest / probe)
    cfg.width = w;
    cfg.height = h;
    cfg.alphaMode = wgpu::CompositeAlphaMode::Opaque;  // the worker's DEFAULT_ALPHA_MODE
    cfg.presentMode = pick_present_mode();
    wgpu::TextureFormat view_fmt = wgpu::TextureFormat::Undefined;
    const uint8_t sibling_code = compatible_view_format_code(wgpu_format_code(swap_format));
    if (sibling_code != 0) {
        const wgpu::TextureFormat sibling = wgpu_format(sibling_code);
        wgpu::SurfaceCapabilities caps{};
        if (surface.GetCapabilities(adapter_handle, &caps) == wgpu::Status::Success) {
            for (size_t i = 0; i < caps.formatCount; ++i) {
                if (caps.formats[i] == sibling) {
                    view_fmt = sibling;
                    break;
                }
            }
        }
    }
    surface_srgb_view_supported = (view_fmt != wgpu::TextureFormat::Undefined);
    if (surface_srgb_view_supported) {
        cfg.viewFormatCount = 1;
        cfg.viewFormats = &view_fmt;
    }
    surface.Configure(&cfg);
    swap_width = w;
    swap_height = h;
    if (!options.fixed_stream_size) {
        stream_w = w;
        stream_h = h;
    }
    surface_configured = true;
    surface_state.on_configured(w, h);
    ++stats.surface_configures;
}

// WgpuSwapchain.configureForStreamFormat for canvas formats (#709).
void NativeExecutor::Impl::set_swapchain_format(uint8_t code) {
    wgpu::TextureFormat f;
    if (!canvas_format_for_code(code, &f)) {
        // Not a canvas format: the canvas keeps its format and the stream renders into an intermediate
        // texture of this one, blitted on present (configureForStreamFormat's blit fallback).
        if (!is_blit_stream_format_code(code)) {
            ++stats.swapchain_format_unsupported;
            return;
        }
        stream_format = wgpu_format(code);
        return;
    }
    stream_format = f;
    if (f == swap_format) return;
    swap_format = f;
    surface_srgb_view_supported = false;
    if (surface) {
        surface_configured = false;
        surface_state.invalidate();
    } else {
        create_offscreen();
    }
}

// Drops every object of the lost device (the executor's own state; the journal stays).
void NativeExecutor::Impl::release_device_objects() {
    const uint64_t t0 = now_ns();
    // Queued shader-worker jobs each hold the lost device (adapter_model.h): dropped, running ones waited
    // for. Their entries go with `shaders` below; the new device materializes what it needs again.
    if (shader_workers.running()) {
        const uint64_t dropped = shader_workers.cancel_pending();
        g_compile_pending.fetch_sub(static_cast<int64_t>(dropped), std::memory_order_relaxed);
        stats.recovery_shader_jobs_dropped += dropped;
    }
    shader_jobs_inflight.store(0, std::memory_order_relaxed);
    shader_module_lru.clear();
    pending_worker_shaders.clear();
    shader_lru_pinned_scratch.clear();
    deferred_has_pending_shaders = false;
    shader_evictions_since_collect = 0;
    pass_cmds.clear();
    recorded_readbacks.clear();
    readback_flush_wanted = false;
    frame_target.reset();
    early_flushed = false;
    remap = RemapState{};
    buffers.clear();
    textures.clear();
    buffer_ids.clear();
    texture_ids.clear();
    samplers.clear();
    shaders.clear();
    bgls.clear();
    pipeline_layouts.clear();
    layouts_by_content.clear();
    render_pipelines.clear();
    compute_pipelines.clear();
    deferred_render.clear();
    deferred_compute.clear();
    g_gate.reset();  // the lost device's compiles never call back
    g_huge_compiles_inflight.store(0, std::memory_order_relaxed);
    g_giant_compiles_inflight.store(0, std::memory_order_relaxed);
    bind_groups.clear();
    dummy_buffers.clear();
    dummy_samplers.clear();
    dummy_views.clear();
    dummy_textures.clear();
    depth_twin_sources.clear();
    depth_copy_pipelines.clear();
    norm_twin_sources.clear();
    norm_copy_pipelines.clear();
    float_depth_twin_sources.clear();
    float_depth_copy_pipeline = nullptr;
    rgb9e5_twin_sources.clear();
    rgb9e5_copy_pipelines[0] = nullptr;
    rgb9e5_copy_pipelines[1] = nullptr;
    empty_layout = nullptr;
    empty_fragment = nullptr;
    interstage_fs_cache.clear();
    interstage_vs_cache.clear();
    error_vertex_module = nullptr;
    error_compute_module = nullptr;
    error_render_pipe = nullptr;
    error_compute_pipe = nullptr;
    invalid_bind_group_ids.clear();
    view_dim_dummy_bg_ids.clear();
    sample_type_dummy_bgs.clear();
    reflected_render.clear();
    reflected_compute.clear();
    manifest_bgls.clear();
    compute_hash.clear();
    compute_bind_groups.clear();
    bg_descs.clear();
    bg_usage.clear();
    snap_buffers.clear();
    snap_textures.clear();
    snap_texture_count = 0;
    compute_meta.clear();
    comparison_samplers.clear();
    remap_cache.clear();
    default_filtering_sampler = nullptr;
    for (auto& s : fallback_samplers) s = nullptr;
    offscreen = nullptr;
    intermediate = nullptr;
    intermediate_view = nullptr;
    intermediate_format = wgpu::TextureFormat::Undefined;
    intermediate_w = intermediate_h = 0;
    blit_cache.reset();
    surface_srgb_view_supported = false;
    have_last_frame = false;
    ov_tex = nullptr;
    ov_view = nullptr;
    ov_tex_w = ov_tex_h = 0;
    ov_sampler = nullptr;
    ov_pipeline = nullptr;
    ov_pipeline_format = wgpu::TextureFormat::Undefined;
    ov_bg = nullptr;
    timer_slots.clear();
    time_ring.reset();
    query_sets.clear();
    occ_carry.clear();
    occ_pool = nullptr;
    occ_pool_resolve = nullptr;
    occ_fold_pipeline = nullptr;
    // The handle-keyed caches, pools and helper objects: every one holds a reference that keeps the old
    // device's objects (and through them the old device) alive, and the D3D12 device is one per adapter,
    // so whatever survived counted against the new device (#2199's confirm run: every new device failed
    // in CreateDescriptorHeap with E_OUTOFMEMORY).
    zero_buffer = nullptr;
    bg_infos.clear();
    view_meta.clear();
    alias_scratch_pool.clear([](wgpu::Buffer& b) {
        if (b) b.Destroy();
    });
    alias_merges.clear();
    alias_tex_merges.clear();
    alias_snaps.clear();
    for (auto& kv : alias_tex_pool) {
        for (AliasTexEntry& entry : kv.second) {
            if (entry.tex) entry.tex.Destroy();
        }
    }
    alias_tex_pool.clear();
    alias_tex_used.clear();
    alias_kernel_groups.clear();
    ak = AliasKernels{};
    snap_free.clear();
    unref_dummy_w.clear();
    unref_dummy_r.clear();
    min_twins_render.clear();
    min_twins_compute.clear();
    att_proxies.clear();
    for (auto& p : show_pipe) p = nullptr;
    for (auto& b : show_bgl) b = nullptr;
    show_ub = nullptr;
    show_pipe_format = wgpu::TextureFormat::Undefined;
    retired_tex.clear();
    retired_buf.clear();
    retired_bg.clear();
    last_slack_check_ms = 0;
    pending_queue_write_bytes = 0;
    created_tex_bytes_since_trim_check = 0;
    retired_bytes_purged = 0;
    slack_trimmer = SlackTrimmer{};
    trim_credit = TrimCredit{};
    {
        std::lock_guard<std::mutex> lock(inflight_mu);
        inflight.clear();
    }
    bc_log.clear();
    sub_pipes.clear();
    ++submit_epoch;  // completions of the old device's submits are ignored
    submits_done = submit_seq = 0;
    submit_gpu_times.reset_timeline();
    const uint64_t t1 = now_ns();
    if (surface && surface_configured) surface.Unconfigure();
    surface_configured = false;
    const uint64_t t2 = now_ns();
    stall_detach();
    if (device) device.Destroy();
    const uint64_t t3a = now_ns();
    device = nullptr;
    queue = nullptr;
    adapter_handle = nullptr;
    const uint64_t t3 = now_ns();
    // Deliver what the destroyed device still has queued (map / work-done callbacks drop their references)
    // so it is released before a new one is requested.
    if (instance) instance.ProcessEvents();
    const uint64_t t4 = now_ns();
    release_ns = {t1 - t0, t2 - t1, t3a - t2, t3 - t3a, t4 - t3};
}

// The run cannot continue: a clear fault record (stats_json), poll() returns false.
bool NativeExecutor::Impl::fail_fatal(const std::string& why) {
    journal_fence();
    fatal = true;
    lost = true;
    ++stats.recovery_failures;
    stats.faulted = true;
    note_lost_inflight();
    stats.fault_record = "{\"kind\": \"gpu_device_lost\", \"reason\": \"" + json_escape(why) + "\", \"device_error\": \"" +
                         json_escape(stats.last_device_error) + "\", \"lost_reason\": \"" +
                         json_escape(stats.device_lost_reason) + "\", \"lost_message\": \"" +
                         json_escape(stats.device_lost_message) + "\", \"removed_reason\": \"" +
                         json_escape(stats.device_removed_reason) + "\", \"recovery_attempts\": " +
                         std::to_string(stats.recovery_attempts) + ", \"inflight\": " +
                         (stats.device_lost_inflight.empty() ? std::string("[]") : stats.device_lost_inflight) +
                         ", \"journal_bytes\": " + std::to_string(stats.journal_bytes) +
                         ", \"journal_budget\": " + std::to_string(journal_budget) + ", \"device_lost_events\": " +
                         std::to_string(stats.device_lost_events) + ", \"recoveries\": " + std::to_string(stats.recoveries) +
                         ", \"frames_submitted\": " + std::to_string(stats.frames_submitted) +
                         ", \"packets\": " + std::to_string(stats.packets) + ", \"adapter\": \"" +
                         json_escape(adapter.description) + "\", \"backend\": \"" + json_escape(adapter.backend) + "\"}";
    std::fprintf(stderr, "[native_exec] fatal: GPU device lost and not recoverable: %s (lost: %s: %s; in flight: %s)\n",
                 why.c_str(), stats.device_lost_reason.c_str(), stats.device_lost_message.c_str(),
                 stats.device_lost_inflight.c_str());
    return false;
}

bool NativeExecutor::Impl::features_equal(const DeviceFeatures& a, const DeviceFeatures& b) {
    return a.bc == b.bc && a.depth32_stencil8 == b.depth32_stencil8 && a.float32_filterable == b.float32_filterable &&
           a.float32_blendable == b.float32_blendable && a.depth_clip_control == b.depth_clip_control &&
           a.dual_source_blending == b.dual_source_blending &&
           a.bgra8_storage == b.bgra8_storage && a.rg11b10_renderable == b.rg11b10_renderable && a.tier1 == b.tier1 &&
           a.timestamp_query == b.timestamp_query;
}

// True: the device is usable (nothing was lost, or the recovery worked); false: fatal, the run is over.
bool NativeExecutor::Impl::ensure_device() {
    if (fatal) return false;
    if (gpu_stall_stop.load(std::memory_order_acquire)) return fail_stall();  // a GPU stall ended the run: no recovery
    if (!lost) return true;
    return recover();
}

// Drops the surface and the instance (after release_device_objects) and makes both again.
bool NativeExecutor::Impl::reset_instance(std::string* error) {
    surface = nullptr;
    surface_configured = false;
    if (instance) instance.ProcessEvents();
    instance = nullptr;
    native_instance.reset();
    CreateStatus st = CreateStatus::Failed;
    if (!create_instance(&st, error)) return false;
    if (!create_surface(error)) return false;
    ++stats.recovery_instance_resets;
    return true;
}

bool NativeExecutor::Impl::recover() {
    journal_fence();  // the replay below reads the journal: the copies still queued go in first
    const uint64_t t0 = now_ns();
    // The replay's builders and registries belong to the lost device; a title creation joined to one of its
    // compiles gets the failure now (its entry is rebuilt by the journal replay).
    replay_end();
    replay_recording = false;
    replay_clear_registries();  // the lost device's handles
    note_lost_inflight();
    if (journal_budget == 0) return fail_fatal("the resource journal is disabled (recovery_journal_bytes = 0)");
    if (journal_overflowed)
        return fail_fatal("the resource creations outgrew the journal budget (" + std::to_string(journal_budget) +
                          " bytes): resources cannot be rebuilt");
#ifdef _WIN32
    if (dred_enabled() && device && adapter.backend == "d3d12")
        dred_report(device, [this](const std::vector<DredList>& open) { dred_name_culprit(open); });
#endif
    std::fprintf(stderr, "[native_exec] GPU device lost (%s: %s): recovering; in flight: %s\n",
                 stats.device_lost_reason.c_str(), stats.device_lost_message.c_str(),
                 stats.device_lost_inflight.c_str());
    // The frame being built is gone; its read-backs complete as failed so no fence stays held.
    const bool partial_frame = !pass_cmds.empty() || early_flushed;
    fail_dropped_readbacks();
    start_recorded_readbacks(false);
    const DeviceFeatures before = features;
    const ClearValue keep_clear = clear_color;
    const uint64_t replayed_before = stats.recovery_replayed_packets;
    std::string last_error = "no attempt";
    bool ok = false;
    capture_pipe_use();  // before the objects are released
    std::string pipes_json = "null";
    {
        const MemorySample m = memory_sample("device_lost");
        mem_timeline.push(m);
        std::fprintf(stderr,
                     "[native_exec] memory at the loss: gpu local %llu / %llu MB, non-local %llu / %llu MB, private %llu MB, "
                     "system commit %llu / %llu MB; textures %llu (%llu MB), buffers %llu (%llu MB), bind groups %llu, "
                     "dead textures pinned %llu (%llu MB)\n",
                     static_cast<unsigned long long>(m.gpu_local_usage >> 20), static_cast<unsigned long long>(m.gpu_local_budget >> 20),
                     static_cast<unsigned long long>(m.gpu_nonlocal_usage >> 20), static_cast<unsigned long long>(m.gpu_nonlocal_budget >> 20),
                     static_cast<unsigned long long>(m.process_private >> 20), static_cast<unsigned long long>(m.system_commit >> 20),
                     static_cast<unsigned long long>(m.system_commit_limit >> 20), static_cast<unsigned long long>(m.textures),
                     static_cast<unsigned long long>(m.texture_bytes >> 20), static_cast<unsigned long long>(m.buffers),
                     static_cast<unsigned long long>(m.buffer_bytes >> 20), static_cast<unsigned long long>(m.bind_groups),
                     static_cast<unsigned long long>(m.dead_textures_pinned), static_cast<unsigned long long>(m.dead_texture_bytes_pinned >> 20));
    }
    stats.device_removed_reason = device_removed_reason_of(stats.device_lost_message);
    // A hung / removed adapter: the old instance's physical device holds the removed ID3D12Device, so
    // every attempt after the first makes a new instance (and surface) once everything is released.
    // Backoff 0, 250, 500, 1000, 2000, 4000, 6000 ms (adapter_model.h): the driver resets the adapter after a
    // TDR (seconds); the events are pumped while waiting so a late callback lets go of its old-device objects.
    static constexpr int kAttempts = kRecoveryAttempts;
    // A removed adapter (DXGI_ERROR_DEVICE_HUNG / _REMOVED / _RESET): the first attempt makes the new
    // instance as well; a creation on the old one only returns DXGI_ERROR_DEVICE_REMOVED again.
    const bool adapter_removed = !stats.device_removed_reason.empty();
    auto ms_of = [](uint64_t ns) { return static_cast<unsigned long long>(ns / 1000000ull); };
    auto ms_since = [&](uint64_t t) { return ms_of(now_ns() - t); };
    // The recovery's timeline (stats.recovery_timeline, in the boot report): where its time goes.
    std::string timeline = "{\"prepare_ms\": " + std::to_string(ms_since(t0)) + ", \"attempts\": [";
    for (int attempt = 0; attempt < kAttempts && !ok; ++attempt) {
        const uint64_t ta = now_ns();
        release_device_objects();
        if (attempt == 0) sample_memory("released");  // what the old device left behind
        const unsigned long long release_ms = ms_since(ta);
        const uint64_t tb = now_ns();
        // Async pipeline compiles still running on the lost device hold it until their callback is delivered:
        // given up to 2 s before the first instance reset, and again while the backoff waits.
        const int64_t pending_before = g_compile_pending.load(std::memory_order_relaxed);
        const uint64_t wait_ms = attempt ? recovery_backoff_ms(attempt) : (pending_before > 0 ? 2000u : 0u);
        for (uint64_t waited = 0; waited < wait_ms;) {
            if (instance) instance.ProcessEvents();
            if (!attempt && g_compile_pending.load(std::memory_order_relaxed) <= 0) break;
            const uint64_t step = std::min<uint64_t>(10, wait_ms - waited);
            std::this_thread::sleep_for(std::chrono::milliseconds(step));
            waited += step;
        }
        const unsigned long long backoff_ms = ms_since(tb);
        const uint64_t ti = now_ns();
        std::string err;
        bool acquired = false;
        unsigned long long instance_ms = 0, device_ms = 0, replay_ms = 0;
        uint64_t replayed = 0;
        if ((attempt || adapter_removed) && !reset_instance(&err)) {
            if (err.empty()) err = "instance reset failed";
            last_error = err;
        }
        instance_ms = ms_since(ti);
        if (err.empty()) {
            ++stats.recovery_attempts;
            lost = false;
            CreateStatus st = CreateStatus::Failed;
            const uint64_t td = now_ns();
            acquired = acquire_device(&st, &err);
            device_ms = ms_since(td);
            if (!acquired) last_error = err;
        }
        std::fprintf(stderr,
                     "[native_exec] recovery attempt %d: release %llu ms (objects %llu, unconfigure %llu, destroy %llu, "
                     "drop %llu, events %llu), backoff %llu ms (compiles pending %lld -> %lld), instance %llu ms, device %llu ms: %s%s\n",
                     attempt + 1, release_ms, ms_of(release_ns[0]), ms_of(release_ns[1]), ms_of(release_ns[2]),
                     ms_of(release_ns[3]), ms_of(release_ns[4]), backoff_ms, static_cast<long long>(pending_before),
                     static_cast<long long>(g_compile_pending.load(std::memory_order_relaxed)), instance_ms, device_ms,
                     acquired ? "ok on " : last_error.c_str(), acquired ? adapter.description.c_str() : "");
        if (acquired && !features_equal(before, features)) return fail_fatal("the new device lacks features the old one had");
        if (acquired) {
            const uint64_t errors_before = stats.packet_errors;
            const uint64_t replayed0 = stats.recovery_replayed_packets;
            const uint64_t tr = now_ns();
            const PipeCounters counters_before = pipe_counters();
            const BlobCacheStats blob_before = blob_cache.stats();
            if (!options.blob_cache_root.empty() && !stats.blob_cache_on_device)
                std::fprintf(stderr, "[native_exec] the new device has no blob cache: its pipelines compile from scratch\n");
            replaying = true;
            journal_replay();
            replaying = false;
            replay_ms = ms_since(tr);
            settle_recompiles(counters_before);
            uint64_t hot_unfinished = 0;
            const uint64_t tw = now_ns();
            if (!lost && options.recovery_hot_wait_ms)
                hot_unfinished = wait_hot_pipelines(options.recovery_hot_wait_ms * 1000000ull);
            const unsigned long long hot_wait_ms = ms_since(tw);
            stats.recovery_hot_wait_ns += now_ns() - tw;
            stats.recovery_hot_unfinished += hot_unfinished;
            stats.recovery_pipelines_hot += replay_plan.hot;
            stats.recovery_pipelines_warm += replay_plan.warm;
            stats.recovery_pipelines_unused += replay_plan.unused;
            const BlobCacheStats blob_after = blob_cache.stats();
            const uint64_t blob_hits = blob_after.hits - blob_before.hits, blob_misses = blob_after.misses - blob_before.misses;
            stats.recovery_blob_hits += blob_hits;
            stats.recovery_blob_misses += blob_misses;
            pipes_json = "{\"hot\": " + std::to_string(replay_plan.hot) + ", \"warm\": " + std::to_string(replay_plan.warm) +
                         ", \"unused\": " + std::to_string(replay_plan.unused) + ", \"hot_wait_ms\": " +
                         std::to_string(hot_wait_ms) + ", \"hot_unfinished\": " + std::to_string(hot_unfinished) +
                         ", \"blob_cache_on_device\": " + (stats.blob_cache_on_device ? "true" : "false") +
                         ", \"blob_hits\": " + std::to_string(blob_hits) + ", \"blob_misses\": " + std::to_string(blob_misses) +
                         "}";
            replayed = stats.recovery_replayed_packets - replayed0;
            stats.recovery_replay_errors += stats.packet_errors - errors_before;
            if (lost) last_error = "the device was lost again while the resources were rebuilt";
            else ok = true;
        }
        if (attempt) timeline += ", ";
        timeline += "{\"release_ms\": " + std::to_string(release_ms) + ", \"objects_ms\": " + std::to_string(ms_of(release_ns[0])) +
                    ", \"unconfigure_ms\": " + std::to_string(ms_of(release_ns[1])) +
                    ", \"destroy_ms\": " + std::to_string(ms_of(release_ns[2])) +
                    ", \"drop_ms\": " + std::to_string(ms_of(release_ns[3])) +
                    ", \"events_ms\": " + std::to_string(ms_of(release_ns[4])) + ", \"backoff_ms\": " + std::to_string(backoff_ms) +
                    ", \"instance_ms\": " + std::to_string(instance_ms) + ", \"device_ms\": " + std::to_string(device_ms) +
                    ", \"replay_ms\": " + std::to_string(replay_ms) + ", \"replayed_packets\": " + std::to_string(replayed) +
                    ", \"ok\": " + (ok ? "true" : "false") +
                    (ok ? std::string() : ", \"error\": \"" + json_escape(last_error) + "\"") + "}";
    }
    timeline += "], \"pipelines\": " + pipes_json + ", \"bind_groups_deferred\": " + std::to_string(stats.recovery_bind_groups_deferred) +
                ", \"total_ms\": " + std::to_string(ms_since(t0)) + "}";
    stats.recovery_timeline = timeline;
    std::fprintf(stderr, "[native_exec] recovery timeline: %s\n", timeline.c_str());
    if (!ok) {
        sample_memory("recovery_failed");
        return fail_fatal("could not create a new device: " + last_error);
    }
    sample_memory("recovered");
    restore_pipe_use();
    clear_color = keep_clear;
    for (const auto& b : buffers)
        if (b.second.usage & 0x0080u) ++stats.recovery_gpu_resources_reset;  // Storage
    for (const auto& t : textures)
        if (t.second.usage & 0x0018u) ++stats.recovery_gpu_resources_reset;  // StorageBinding | RenderAttachment
    uint64_t contents_lost = 0;
    for (const auto& [id, r] : journal_res)
        if (r.dropped && (buffers.count(id) || textures.count(id))) ++contents_lost;
    stats.recovery_contents_lost += contents_lost;
    if (partial_frame) drop_next_present = true;
    ++stats.recoveries;
    if (journal_cap) ++stats.recoveries_with_cap;
    stats.recovery_ns_total += now_ns() - t0;
    std::fprintf(stderr, "[native_exec] device recovered in %llu ms (%llu packet(s) replayed, %llu resource(s) without their content)\n",
                 static_cast<unsigned long long>((now_ns() - t0) / 1000000ull),
                 static_cast<unsigned long long>(stats.recovery_replayed_packets - replayed_before),
                 static_cast<unsigned long long>(contents_lost));
    return true;
}

void NativeExecutor::Impl::reset_frame_state() {
    frame_passes.clear();
    frame_pass_count = 0;
    dump_passes.clear();
    dump_storage.clear();
    dump_run_ends.clear();
    dump_run_storage.clear();
    dump_work.clear();
    dump_sampled.clear();
    if (!options.dump_targets_at.empty()) frame_start_counters = dump_counters_now();
    clear_color = kDefaultClearColor;
    pass_cmds.clear();
    remap = RemapState{};
}

// The worker's `_packetError` (a rejected v2 / texture packet), counted per opcode.
void NativeExecutor::Impl::packet_error(uint16_t op, const std::string& message) {
    ++stats.packet_errors;
    if (op < kOpcodeSlots) ++stats.packet_errors_by_opcode[op];
    stats.last_packet_error = message;
    std::string kind = std::to_string(op) + ": " + normalize_device_error(message);
    if (stats.packet_error_kinds.size() < 48 || stats.packet_error_kinds.count(kind)) ++stats.packet_error_kinds[kind];
    else ++stats.packet_error_kinds["(other)"];
}

// Runs `create` (a Dawn object creation) inside a validation error scope: false when Dawn rejected it.
// The error is still counted as the uncaptured callback would (device_errors, its kind), so a tracked
// invalid object is never hidden from the report; the caller marks the object invalid.
// Dawn's error scopes are synchronous: the pop's callback runs inside PopErrorScope (AllowSpontaneous), so
// no WaitAny round trip per created object; WaitAny only when it did not.
// A creation replayed onto a recovered device (journal_replay) raises the error it raised the first time
// (a title layout over a per-stage limit, ...): counted apart, not as a new device error.
bool NativeExecutor::Impl::replayed_error() {
    if (!replaying) return false;
    ++stats.recovery_replay_device_errors;
    device_error_kinds.record_replayed();
    return true;
}

bool NativeExecutor::Impl::fail(const std::string& message) {
    packet_error_text = message;
    packet_error_set = true;
    return false;
}

std::string NativeExecutor::Impl::pending_error(const char* fallback) {
    std::string s = packet_error_set ? packet_error_text : std::string(fallback);
    packet_error_set = false;
    return s;
}

}  // namespace playgta6::gpu::native_exec
