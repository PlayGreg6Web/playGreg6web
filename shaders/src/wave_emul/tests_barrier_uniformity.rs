//! Unit tests for WGSL/Tint-sound compute barrier uniformity analysis in [`super::BarrierWalker`].

use super::{
    BarrierWalker, barriers_are_workgroup_uniform, drop_unproven_barriers,
    uniformize_fresh_workgroup_loads, unproven_barrier_count,
};

fn parse_and_validate(wgsl: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|err| panic!("failed to parse WGSL:\n{wgsl}\nerror: {err}"));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|err| panic!("failed to validate WGSL:\n{wgsl}\nerror: {err}"));
    module
}

fn assert_valid_after_drop(module: &naga::Module) {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(module)
    .expect("module must still validate after drop_unproven_barriers");
}

#[test]
fn readonly_storage_uniform_index_and_array_length_preserve_barriers() {
    for (label, wgsl) in [
        (
            "explicit read-only storage with constant index",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(workgroup_id) wg: vec3<u32>) {
                if (cb_buf[0u] != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "implicit read-only var<storage> with workgroup_id index and arrayLength bounds check",
            "
            @group(0) @binding(0) var<storage> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(workgroup_id) wg: vec3<u32>) {
                let len = arrayLength(&cb_buf);
                let idx = wg.x;
                let safe_idx = min(idx, max(len, 1u) - 1u);
                let val = select(0u, cb_buf[safe_idx], idx < len);
                if (val > 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "read-only storage struct member early return",
            "
            struct Params { flags: u32, count: u32 };
            @group(0) @binding(0) var<storage, read> params: Params;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (params.flags == 0u) { return; }
                storageBarrier();
                workgroupBarrier();
            }",
        ),
        (
            "arrayLength on read_write storage is uniform",
            "
            @group(0) @binding(0) var<storage, read_write> rw_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (arrayLength(&rw_buf) > 16u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "textureDimensions query is uniform",
            "
            @group(0) @binding(0) var tex: texture_2d<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (textureDimensions(tex).x > 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "workgroupUniformLoad result is uniform",
            "
            var<workgroup> shared_flag: u32;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (lane == 0u) { shared_flag = 1u; }
                let flag = workgroupUniformLoad(&shared_flag);
                if (flag != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            0,
            "{label}"
        );
        assert_valid_after_drop(&module);
    }
}

#[test]
fn read_write_storage_and_nonuniform_indexed_readonly_storage_strip_barriers() {
    for (label, wgsl) in [
        (
            "read_write storage with constant index is non-uniform",
            "
            @group(0) @binding(0) var<storage, read_write> rw_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(workgroup_id) wg: vec3<u32>) {
                if (rw_buf[0u] != 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "read-only storage indexed by local_invocation_id.x is non-uniform",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                if (cb_buf[lid.x] != 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "read-only storage indexed by global_invocation_id.x is non-uniform",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                if (cb_buf[gid.x] != 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "atomicLoad from workgroup memory is non-uniform",
            "
            var<workgroup> lds: array<atomic<u32>, 16>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                let flag = atomicLoad(&lds[0]);
                if (flag != 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "module-scope var<private> is non-uniform even after uniform assignment",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            var<private> p: u32 = 0u;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                p = cb_buf[0u];
                if (p != 0u) {
                    storageBarrier();
                }
            }",
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert!(!barriers_are_workgroup_uniform(&module), "{label}");
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            1,
            "{label}"
        );
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        assert_valid_after_drop(&module);
    }
}

#[test]
fn function_scope_uniform_locals_flow_sensitivity_and_soundness() {
    // Positive: uniform SGPR local assigned from read-only storage + workgroup_id in uniform CF.
    let uniform_local = "
        @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
            var s0: u32 = cb_buf[wg.x];
            var s1: u32 = 0u;
            if (s0 > 4u) {
                s1 = s0 + 1u;
            } else {
                s1 = 2u;
            }
            if (s1 > 1u) {
                storageBarrier();
                workgroupBarrier();
            }
            // Whole-variable overwrite in uniform CF restores uniformity after divergent write.
            if (lid.x < 4u) {
                s1 = 99u;
            }
            s1 = cb_buf[0u];
            if (s1 != 0u) {
                storageBarrier();
                workgroupBarrier();
            }
        }";
    let mut module = parse_and_validate(uniform_local);
    assert!(barriers_are_workgroup_uniform(&module));
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        0
    );
    assert_valid_after_drop(&module);

    // Negative soundness cases for function-scope locals.
    for (label, wgsl) in [
        (
            "local assigned inside non-uniform if",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var s: u32 = 0u;
                if (lid.x < 4u) {
                    s = 1u;
                }
                if (s != 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "non-uniform if assigning identical constant in both arms still poisons local",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var s: u32 = 0u;
                if (lid.x < 4u) { s = 1u; } else { s = 1u; }
                if (s == 1u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "uniform if assigning non-uniform value in one arm poisons local at merge",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var s: u32 = 0u;
                if (cb_buf[0u] > 0u) { s = lid.x; } else { s = 2u; }
                if (s > 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "partial overwrite of composite local does not restore uniformity",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var v: vec4<u32> = vec4<u32>(lid.x);
                v.x = 0u;
                if (v.x == 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "partial write in non-uniform if poisons entire composite local",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var v: vec4<u32> = vec4<u32>(0u);
                if (lid.x < 4u) { v.x = 1u; }
                if (v.y == 0u) {
                    storageBarrier();
                }
            }",
        ),
        (
            "let captures non-uniform load before subsequent uniform overwrite",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var s: u32 = lid.x;
                let captured = s;
                s = 0u;
                if (captured == 0u) {
                    storageBarrier();
                }
            }",
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert!(!barriers_are_workgroup_uniform(&module), "{label}");
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            1,
            "{label}"
        );
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        assert_valid_after_drop(&module);
    }
}

#[test]
fn structured_cfg_dispatcher_loop_and_continuing_loops_are_sound() {
    // Positive: RDNA2 structured CFG dispatcher loop with read-only storage trip bound and
    // divergent per-lane LDS stores inside uniform switch cases.
    let cfg_loop = "
        @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
        @group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
        var<workgroup> lds: array<u32, 64>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
            let count = select(0u, cb_buf[min(3u, max(arrayLength(&cb_buf), 1u) - 1u)], 3u < arrayLength(&cb_buf));
            var trip: u32 = 0u;
            var pc: u32 = 20u;
            var iter: u32 = 0u;
            if (count != 0u) {
                loop {
                    if (trip >= 65536u) { break; }
                    trip = trip + 1u;
                    if (pc == 4294967295u) { break; }
                    switch pc {
                        case 20u: {
                            if (lid.x < 32u) { lds[lid.x] = iter + lid.x; }
                            storageBarrier();
                            workgroupBarrier();
                            iter = iter + 1u;
                            if (iter >= count) { pc = 4294967295u; } else { pc = 20u; }
                        }
                        default: {
                            pc = 4294967295u;
                        }
                    }
                }
            }
            out_buf[lid.x] = lds[lid.x ^ 1u];
            storageBarrier();
            workgroupBarrier();
        }";
    let mut module = parse_and_validate(cfg_loop);
    assert!(barriers_are_workgroup_uniform(&module));
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        0
    );
    assert_valid_after_drop(&module);

    // Positive: loop with `continuing` and uniform `break if` against read-only storage.
    let continuing_loop = "
        @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_index) lane: u32) {
            var i: u32 = 0u;
            loop {
                storageBarrier();
                workgroupBarrier();
                continuing {
                    i = i + 1u;
                    break if i >= cb_buf[0u];
                }
            }
            storageBarrier();
        }";
    let mut module = parse_and_validate(continuing_loop);
    assert!(barriers_are_workgroup_uniform(&module));
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        0
    );
    assert_valid_after_drop(&module);

    // Negative: local starts uniform before loop, becomes non-uniform later in loop body ->
    // second iteration makes `if (x == 0u)` non-uniform so the barrier MUST be dropped.
    let iter2_poison = "
        @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_index) lane: u32) {
            var i: u32 = 0u;
            var x: u32 = 0u;
            loop {
                if (x == 0u) { storageBarrier(); }
                x = lane;
                i = i + 1u;
                if (i >= cb_buf[0u]) { break; }
            }
        }";
    let mut module = parse_and_validate(iter2_poison);
    assert!(!barriers_are_workgroup_uniform(&module));
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        1
    );
    assert!(barriers_are_workgroup_uniform(&module));
    assert_valid_after_drop(&module);
}

#[test]
fn return_free_non_uniform_loop_reconverges_and_switch_break_is_local() {
    // Per WGSL §15.1 / Tint uniformity analysis, a return-free per-lane loop reconverges after
    // exiting, so pre-loop and post-loop barriers are preserved (while `acc`, mutated inside the
    // loop, loses uniformity).
    let wgsl = "
        @group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
        var<workgroup> lds: array<u32, 64>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_index) lane: u32) {
            storageBarrier();
            var acc: u32 = 0u;
            if (lane < 32u) {
                var i: u32 = 0u;
                loop {
                    if (i >= 65536u) { break; }
                    acc = acc + i;
                    i = i + 1u;
                    if (i < lane) { continue; }
                    break;
                }
            }
            lds[lane] = acc;
            storageBarrier();
            workgroupBarrier();
            out_buf[lane] = lds[lane ^ 1u];
        }";
    let mut module = parse_and_validate(wgsl);
    assert_eq!(
        BarrierWalker::run(&module, &module.entry_points[0].function, true),
        vec![true, true, true]
    );
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        0
    );
    assert!(barriers_are_workgroup_uniform(&module));
    assert_valid_after_drop(&module);

    // Non-uniform `break` inside a `switch` poisons the rest of that case, but reconverges at
    // the `switch` merge.
    let switch_wgsl = "
        @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_index) lane: u32) {
            switch cb_buf[0u] {
                case 0u: {
                    if (lane < 4u) { break; }
                    storageBarrier();
                }
                default: {}
            }
            storageBarrier();
        }";
    let mut module = parse_and_validate(switch_wgsl);
    assert_eq!(
        BarrierWalker::run(&module, &module.entry_points[0].function, true),
        vec![false, true]
    );
    assert_eq!(
        drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
        1
    );
    assert!(barriers_are_workgroup_uniform(&module));
    assert_valid_after_drop(&module);
}

#[test]
fn return_free_loop_reconvergence_positive_cases() {
    for (label, wgsl) in [
        (
            "non-uniform loop with continuing break_if reconverges after loop",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    i = i + 1u;
                    continuing {
                        break if i >= lane;
                    }
                }
                storageBarrier();
                workgroupBarrier();
            }",
        ),
        (
            "nested return-free non-uniform loops reconverge after outer loop",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    var j: u32 = 0u;
                    loop {
                        if (j >= lane) { break; }
                        j = j + 1u;
                    }
                    i = i + 1u;
                }
                storageBarrier();
                workgroupBarrier();
            }",
        ),
        (
            "outer uniform loop containing return-free inner non-uniform loop keeps inner and post barriers",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var j: u32 = 0u;
                loop {
                    if (j >= cb_buf[0u]) { break; }
                    var i: u32 = 0u;
                    loop {
                        if (i >= lane) { break; }
                        i = i + 1u;
                    }
                    storageBarrier();
                    workgroupBarrier();
                    j = j + 1u;
                }
                storageBarrier();
            }",
        ),
        (
            "unmutated uniform local survives return-free non-uniform loop",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
                var x: u32 = cb_buf[wg.x];
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    i = i + 1u;
                }
                if (x != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "whole-variable uniform overwrite after return-free non-uniform loop restores local uniformity",
            "
            @group(0) @binding(0) var<storage, read> cb_buf: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var x: u32 = 0u;
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    x = x + 1u;
                    i = i + 1u;
                }
                x = cb_buf[0u];
                if (x != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
        ),
        (
            "return-free non-uniform loop inside uniform switch case reconverges in case and after switch",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
                switch wg.x {
                    case 0u: {
                        var i: u32 = 0u;
                        loop {
                            if (i >= lane) { break; }
                            i = i + 1u;
                        }
                        storageBarrier();
                    }
                    default: {}
                }
                storageBarrier();
            }",
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            0,
            "{label}"
        );
        assert_valid_after_drop(&module);
    }
}

#[test]
fn non_uniform_loop_soundness_strips_in_loop_returning_and_mutated_local_barriers() {
    for (label, wgsl, expected_proven, expected_dropped) in [
        (
            "barrier inside non-uniform loop body is stripped while post-loop barrier is kept",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    storageBarrier();
                    if (i >= lane) { break; }
                    i = i + 1u;
                }
                storageBarrier();
            }",
            vec![false, true],
            1,
        ),
        (
            "barrier inside continuing of non-uniform loop is stripped while post-loop barrier is kept",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    continuing {
                        storageBarrier();
                        i = i + 1u;
                    }
                }
                storageBarrier();
            }",
            vec![false, true],
            1,
        ),
        (
            "non-uniform return inside loop strips post-loop barrier",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                loop {
                    if (lane < 4u) { return; }
                    break;
                }
                storageBarrier();
            }",
            vec![false],
            1,
        ),
        (
            "uniform-looking return inside non-uniform loop strips post-loop barrier",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
                var i: u32 = 0u;
                loop {
                    if (wg.x == 0u) { return; }
                    if (i >= lane) { break; }
                    i = i + 1u;
                }
                storageBarrier();
            }",
            vec![false],
            1,
        ),
        (
            "loop with return inside non-uniform if strips post-loop barrier",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
                if (lane < 4u) {
                    loop {
                        if (wg.x == 0u) { return; }
                        break;
                    }
                }
                storageBarrier();
            }",
            vec![false],
            1,
        ),
        (
            "return inside nested inner loop strips barrier after outer loop",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    var j: u32 = 0u;
                    loop {
                        if (j == 3u) { return; }
                        if (j >= lane) { break; }
                        j = j + 1u;
                    }
                    i = i + 1u;
                }
                storageBarrier();
            }",
            vec![false],
            1,
        ),
        (
            "constant write inside non-uniform loop poisons local for post-loop branch",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var x: u32 = 0u;
                var i: u32 = 0u;
                loop {
                    if (i >= lane) { break; }
                    x = 1u;
                    i = i + 1u;
                }
                if (x == 1u) {
                    storageBarrier();
                }
            }",
            vec![false],
            1,
        ),
        (
            "switch-continue mutation inside non-uniform loop poisons local after loop",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var x: u32 = 0u;
                var i: u32 = lane;
                loop {
                    switch i {
                        case 0u: {
                            x = 1u;
                            i = 1u;
                            continue;
                        }
                        default: {
                            break;
                        }
                    }
                    break;
                }
                if (x == 1u) {
                    storageBarrier();
                }
            }",
            vec![false],
            1,
        ),
        (
            "inner non-uniform loop mutating outer loop counter strips outer in-loop barrier but keeps post-outer barrier",
            "
            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var j: u32 = 0u;
                loop {
                    if (j >= 4u) { break; }
                    var i: u32 = 0u;
                    loop {
                        if (i >= lane) { break; }
                        j = j + 1u;
                        i = i + 1u;
                    }
                    storageBarrier();
                }
                storageBarrier();
            }",
            vec![false, true],
            1,
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            expected_proven,
            "{label}"
        );
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            expected_dropped,
            "{label}"
        );
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        assert_valid_after_drop(&module);
    }
}

#[test]
fn lds_broadcast_after_barrier_becomes_workgroup_uniform_load() {
    for (label, wgsl, expected_rewrites) in [
        (
            "constant index broadcast guards a barrier",
            "
            var<workgroup> lds: array<atomic<u32>, 64>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                if (lid.x == 0u) { atomicStore(&lds[0], 1u); }
                storageBarrier();
                workgroupBarrier();
                let v = atomicLoad(&lds[0]);
                if ((v & 1u) != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
            1,
        ),
        (
            "index from a local reset to zero after a lane-guarded store",
            "
            var<workgroup> lds: array<atomic<u32>, 4096>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                var v1: u32;
                if (lid.x == 0u) { v1 = 0u; atomicStore(&lds[0], 0u); }
                storageBarrier();
                workgroupBarrier();
                let _o = atomicOr(&lds[0], select(0u, 1u, lid.x < 7u));
                storageBarrier();
                workgroupBarrier();
                v1 = 0u;
                let a = v1;
                let w = atomicLoad(&lds[(a >> 2u) & 4095u]);
                v1 = w;
                if ((w & 1u) != 0u) {
                    storageBarrier();
                    workgroupBarrier();
                }
            }",
            1,
        ),
        (
            "broadcast nested under a broadcast branch is found on the next round",
            "
            var<workgroup> lds: array<atomic<u32>, 64>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                storageBarrier();
                workgroupBarrier();
                let v = atomicLoad(&lds[0]);
                if (v != 0u) {
                    if (lid.x == 0u) { atomicStore(&lds[1], 3u); }
                    storageBarrier();
                    workgroupBarrier();
                    let w = atomicLoad(&lds[1]);
                    if (w == 3u) {
                        storageBarrier();
                        workgroupBarrier();
                    }
                }
            }",
            2,
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert!(
            unproven_barrier_count(&module, naga::Barrier::STORAGE) > 0,
            "{label}"
        );
        assert_eq!(
            uniformize_fresh_workgroup_loads(&mut module),
            expected_rewrites,
            "{label}"
        );
        assert_valid_after_drop(&module);
        assert!(barriers_are_workgroup_uniform(&module), "{label}");
        let out = naga::back::wgsl::write_string(
            &module,
            &naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap(),
            naga::back::wgsl::WriterFlags::empty(),
        )
        .unwrap();
        assert_eq!(
            out.matches("workgroupUniformLoad(").count(),
            expected_rewrites,
            "{label}"
        );
    }
}

#[test]
fn lds_loads_that_may_differ_per_invocation_stay_plain() {
    for (label, wgsl) in [
        (
            "lane-dependent index",
            "
            var<workgroup> lds: array<atomic<u32>, 128>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                storageBarrier();
                workgroupBarrier();
                let v = atomicLoad(&lds[lid.x]);
                if (v != 0u) { storageBarrier(); workgroupBarrier(); }
            }",
        ),
        (
            "workgroup write between the barrier and the load",
            "
            var<workgroup> lds: array<atomic<u32>, 128>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                storageBarrier();
                workgroupBarrier();
                atomicStore(&lds[lid.x], lid.x);
                let v = atomicLoad(&lds[0]);
                if (v != 0u) { storageBarrier(); workgroupBarrier(); }
            }",
        ),
        (
            "no barrier before the load",
            "
            var<workgroup> lds: array<atomic<u32>, 128>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                let v = atomicLoad(&lds[0]);
                if (v != 0u) { storageBarrier(); workgroupBarrier(); }
            }",
        ),
        (
            "load in lane-divergent control flow",
            "
            var<workgroup> lds: array<atomic<u32>, 128>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
                if (lid.x < 64u) {
                    storageBarrier();
                    workgroupBarrier();
                    let v = atomicLoad(&lds[0]);
                    if (v != 0u) { storageBarrier(); workgroupBarrier(); }
                }
            }",
        ),
    ] {
        let mut module = parse_and_validate(wgsl);
        assert_eq!(uniformize_fresh_workgroup_loads(&mut module), 0, "{label}");
        assert!(!barriers_are_workgroup_uniform(&module), "{label}");
    }
}

#[test]
fn one_shot_loops_pure_helpers_and_sampled_texels_match_tint() {
    for (label, wgsl, expected_proven) in [
        (
            "barrier before a non-uniform break in a loop without back-edge is kept",
            "
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_index) lane: u32) {
                loop {
                    storageBarrier();
                    if (lane < 7u) { break; }
                    storageBarrier();
                    break;
                }
                storageBarrier();
            }",
            vec![true, false, true],
        ),
        (
            "a continue makes the loop iterate, so the barrier stays unproven",
            "
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_index) lane: u32) {
                var i: u32 = 0u;
                loop {
                    storageBarrier();
                    if (i < lane) { i = i + 1u; continue; }
                    break;
                }
            }",
            vec![false],
        ),
        (
            "pure helper call on uniform arguments is uniform",
            "
            fn to_int(f: f32) -> i32 { return select(i32(f), 0i, f != f); }
            @group(0) @binding(0) var<uniform> u: vec4<f32>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (to_int(u.x) > 2i) { storageBarrier(); }
                if (to_int(f32(lane)) > 2i) { storageBarrier(); }
            }",
            vec![true, false],
        ),
        (
            "sampled texel at a uniform coordinate is uniform",
            "
            @group(0) @binding(0) var t: texture_2d<f32>;
            @group(0) @binding(1) var<uniform> u: vec4<i32>;
            @compute @workgroup_size(128)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if (textureLoad(t, u.xy, 0).x > 0.5) { storageBarrier(); }
                if (textureLoad(t, vec2<i32>(i32(lane), 0), 0).x > 0.5) { storageBarrier(); }
            }",
            vec![true, false],
        ),
    ] {
        let module = parse_and_validate(wgsl);
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            expected_proven,
            "{label}"
        );
    }
}
