// Native executor: G66 emulated mesh pipelines (state_bridge.h) run as a compute dispatch that writes the
// runtime's mesh output buffer from record 0, then a draw that reads it. The dispatch binds that buffer at
// @group(3) @binding(0) as storage, the draw as read-only storage; nothing else binds group 3 binding 0.
// A dropped mesh dispatch (its pipeline still compiling, failed or quarantined) leaves the previous mesh
// pipeline's records in the buffer, written in another record layout; the draw would turn them into
// stretched triangles. MeshOutputGate drops such a draw until a mesh dispatch runs again (stream order).
// Pure; no GPU involved.
#pragma once

#include <cstdint>
#include <vector>

namespace playgta6::gpu::native_exec {

// Whether a pipeline layout's group 3 has the mesh output entry: binding 0, a buffer (kind 0) of
// `buffer_subtype` (GpuBufferBindingType: Storage for the mesh stage, ReadOnlyStorage for its draw).
template <class Entry>
bool binds_mesh_output(const std::vector<std::vector<Entry>>& groups, uint8_t buffer_subtype) {
    if (groups.size() <= 3) return false;
    for (const Entry& e : groups[3])
        if (e.binding == 0 && e.kind == 0 && e.subtype == buffer_subtype) return true;
    return false;
}

class MeshOutputGate {
public:
    // A dispatch was encoded (`ran`) or dropped; only mesh stage dispatches change the gate.
    void dispatch(bool writes_mesh_output, bool ran) {
        if (writes_mesh_output) stale_ = !ran;
    }
    // A draw reading the mesh output while the last mesh dispatch was dropped.
    bool draw_blocked(bool reads_mesh_output) const { return reads_mesh_output && stale_; }

private:
    bool stale_ = false;
};

}  // namespace playgta6::gpu::native_exec
