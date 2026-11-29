use super::*;
use naga::TypeInner;

// ----- 64-bit mask helpers ----------------------------------------------------------------

#[test]
fn u64_helpers_validate_in_every_combination_and_only_requested_ones_are_emitted() {
    for mask in 0u32..(1 << U64Helper::ALL.len()) {
        let selected: Vec<U64Helper> = U64Helper::ALL
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, h)| *h)
            .collect();
        let source = u64_helpers_wgsl("pg6w_", &selected);
        assert_eq!(source.matches("fn ").count(), selected.len());
        for helper in U64Helper::ALL {
            let declared = source.contains(&format!("fn {}(", helper.function_name("pg6w_")));
            assert_eq!(declared, selected.contains(&helper), "mask {mask:#x}");
        }
        validate_wgsl_baseline(&source);
    }
    use U64Helper::{And, Shl};
    assert_eq!(
        u64_helpers_wgsl("p_", &[Shl, And, Shl]),
        u64_helpers_wgsl("p_", &[And, Shl])
    );
}

fn u64_samples() -> Vec<u64> {
    let mut values = vec![
        0,
        1,
        2,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x1_ffff_ffff,
        0x8000_0000_0000_0000,
        0x7fff_ffff_ffff_ffff,
        u64::MAX,
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..24 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        values.push(state);
    }
    values
}

#[test]
fn u64_helpers_execute_like_native_u64_on_edge_cases() {
    let module = validate_wgsl_baseline(&u64_helpers_wgsl("t_", &U64Helper::ALL));
    let call = |helper: U64Helper, args: Vec<Val>| {
        call_function(&module, &helper.function_name("t_"), args)
    };
    let pair = Val::u64_pair;
    let values = u64_samples();
    let amounts: Vec<u32> = (0..=70)
        .chain([95, 96, 127, 128, 1000, u32::MAX - 1, u32::MAX])
        .collect();

    for &a in &values {
        assert_eq!(call(U64Helper::Not, vec![pair(a)]).to_u64(), !a);
        assert_eq!(
            call(U64Helper::CountOneBits, vec![pair(a)]).u(),
            a.count_ones()
        );
        let trailing = if a == 0 { u32::MAX } else { a.trailing_zeros() };
        assert_eq!(
            call(U64Helper::FirstTrailingBit, vec![pair(a)]).u(),
            trailing
        );
        let leading = if a == 0 {
            u32::MAX
        } else {
            63 - a.leading_zeros()
        };
        assert_eq!(call(U64Helper::FirstLeadingBit, vec![pair(a)]).u(), leading);
        for &n in &amounts {
            let shl = if n >= 64 { 0 } else { a << n };
            let shr = if n >= 64 { 0 } else { a >> n };
            assert_eq!(
                call(U64Helper::Shl, vec![pair(a), Val::U(n)]).to_u64(),
                shl,
                "{a:#x} << {n}"
            );
            assert_eq!(
                call(U64Helper::Shr, vec![pair(a), Val::U(n)]).to_u64(),
                shr,
                "{a:#x} >> {n}"
            );
            assert_eq!(
                call(U64Helper::TestBit, vec![pair(a), Val::U(n)]).b(),
                n < 64 && (a >> n) & 1 == 1,
                "bit {n} of {a:#x}"
            );
        }
        for &b in &values {
            let ab = || vec![pair(a), pair(b)];
            assert_eq!(call(U64Helper::And, ab()).to_u64(), a & b);
            assert_eq!(call(U64Helper::Or, ab()).to_u64(), a | b);
            assert_eq!(call(U64Helper::Xor, ab()).to_u64(), a ^ b);
            assert_eq!(call(U64Helper::Equal, ab()).b(), a == b);
            assert_eq!(
                call(U64Helper::LessThan, ab()).b(),
                a < b,
                "{a:#x} < {b:#x}"
            );
            assert_eq!(
                call(U64Helper::Add, ab()).to_u64(),
                a.wrapping_add(b),
                "{a:#x} + {b:#x}"
            );
        }
    }
    for &n in &amounts {
        let expected = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        assert_eq!(
            call(U64Helper::LaneMask, vec![Val::U(n)]).to_u64(),
            expected,
            "lane mask {n}"
        );
    }
}

#[test]
fn u64_helpers_inject_without_collisions_using_a_unique_prefix() {
    let existing = "fn pg6w_u64_and(a: u32) -> u32 {\n    return a;\n}\n\n@compute @workgroup_size(1)\nfn main() {\n    _ = pg6w_u64_and(1u);\n}\n";
    let prefix = unique_wgsl_prefix(existing, DEFAULT_HELPER_PREFIX);
    assert_eq!(prefix, "pg6w1_");
    let combined = format!("{existing}\n{}", u64_helpers_wgsl(&prefix, &U64Helper::ALL));
    validate_wgsl_baseline(&combined);
    let clash = format!(
        "{existing}\n{}",
        u64_helpers_wgsl(DEFAULT_HELPER_PREFIX, &[U64Helper::And])
    );
    assert!(naga::front::wgsl::parse_str(&clash).is_err());
    assert_eq!(unique_wgsl_prefix("fn main() {}", "pg6w_"), "pg6w_");
}

// ----- mesh-compute helpers ---------------------------------------------------------------

fn sample_signature(topology: MeshTopology, primitives: bool) -> MeshOutputSignature {
    use MeshAttributeFormat as F;
    MeshOutputSignature {
        max_vertices: 4,
        max_primitives: 2,
        topology,
        vertex_attributes: vec![
            MeshAttribute::new("position", F::Vec4F32),
            MeshAttribute::new("normal", F::Vec3F32),
            MeshAttribute::new("uv", F::Vec2F32),
            MeshAttribute::new("id", F::U32),
        ],
        primitive_attributes: if primitives {
            vec![
                MeshAttribute::new("material", F::U32),
                MeshAttribute::new("flags", F::Vec2U32),
            ]
        } else {
            Vec::new()
        },
        threads_per_meshlet: [4, 1, 1],
    }
}

fn struct_layout(module: &Module, name: &str) -> (Vec<u32>, u32) {
    let (_, ty) = module
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no struct {name}"));
    match &ty.inner {
        TypeInner::Struct { members, span } => (members.iter().map(|m| m.offset).collect(), *span),
        other => panic!("{name} is {other:?}"),
    }
}

#[test]
fn mesh_output_layout_matches_naga_wgsl_layout_rules() {
    let signature = sample_signature(MeshTopology::Triangles, true);
    let layout = mesh_output_layout(&signature).expect("valid signature");
    let offsets = |l: &MeshStructLayout| l.fields.iter().map(|f| f.offset).collect::<Vec<_>>();
    assert_eq!(offsets(&layout.vertex), vec![0, 16, 32, 40]);
    assert_eq!((layout.vertex.size, layout.vertex.align), (48, 16));
    let primitive = layout.primitive.as_ref().expect("primitive layout");
    assert_eq!(offsets(primitive), vec![0, 8]);
    assert_eq!(primitive.size, 16);

    let source =
        mesh_output_wgsl(&signature, &MeshBindings::default(), "pg6m_").expect("valid signature");
    let module = validate_wgsl_baseline(&source);
    assert_eq!(
        struct_layout(&module, "pg6m_Vertex"),
        (offsets(&layout.vertex), layout.vertex.size)
    );
    assert_eq!(
        struct_layout(&module, "pg6m_Primitive"),
        (offsets(primitive), primitive.size)
    );
    assert_eq!(
        struct_layout(&module, "pg6m_DrawIndexedIndirectArgs"),
        (vec![0, 4, 8, 12, 16], DRAW_INDEXED_INDIRECT_ARGS_BYTES)
    );
    // Field names/order shared with web/workers/indirect_draw.js.
    assert!(source.contains(
        "index_count: atomic<u32>,\n    instance_count: u32,\n    first_index: u32,\n    base_vertex: i32,\n    first_instance: u32,"
    ));

    assert_eq!(
        layout.vertex.vertex_formats(),
        vec![
            ("float32x4", 0, 0),
            ("float32x3", 16, 1),
            ("float32x2", 32, 2),
            ("uint32", 40, 3)
        ]
    );
    assert_eq!(layout.vertex_buffer_bytes(3), 3 * 4 * 48);
    assert_eq!(layout.index_buffer_bytes(3), 3 * 2 * 3 * 4);
    assert_eq!(layout.primitive_buffer_bytes(3), 3 * 2 * 16);
    assert_eq!(layout.vertex_slot(2, 1), 9);
    assert_eq!(layout.topology.webgpu_topology(), "triangle-list");
}

#[test]
fn mesh_output_wgsl_validates_for_every_topology_and_option() {
    for topology in [
        MeshTopology::Points,
        MeshTopology::Lines,
        MeshTopology::Triangles,
    ] {
        for primitives in [false, true] {
            for amplification in [None, Some((4, 5))] {
                let signature = sample_signature(topology, primitives);
                let bindings = MeshBindings {
                    group: 2,
                    amplification,
                    ..MeshBindings::default()
                };
                let source =
                    mesh_output_wgsl(&signature, &bindings, "m_").expect("valid signature");
                validate_wgsl_baseline(&source);
                let writer = match topology {
                    MeshTopology::Points => "fn m_write_point(",
                    MeshTopology::Lines => "fn m_write_line(",
                    MeshTopology::Triangles => "fn m_write_triangle(",
                };
                assert!(source.contains(writer));
                assert_eq!(source.contains("fn m_write_primitive("), primitives);
                assert_eq!(
                    source.contains("fn m_emit_mesh_tasks("),
                    amplification.is_some()
                );
                assert!(source.contains("@group(2) @binding(0)"));
            }
        }
    }
}

#[test]
fn mesh_signature_and_binding_errors_are_reported() {
    let valid = sample_signature(MeshTopology::Triangles, true);
    let with = |f: &dyn Fn(&mut MeshOutputSignature)| {
        let mut s = valid.clone();
        f(&mut s);
        mesh_output_layout(&s)
    };
    assert!(matches!(
        with(&|s| s.max_vertices = 0),
        Err(MeshLoweringError::OutOfRange {
            what: "max_vertices",
            ..
        })
    ));
    assert!(matches!(
        with(&|s| s.max_primitives = 257),
        Err(MeshLoweringError::OutOfRange {
            what: "max_primitives",
            ..
        })
    ));
    assert!(matches!(
        with(&|s| s.threads_per_meshlet = [16, 16, 1]),
        Err(MeshLoweringError::OutOfRange {
            what: "threads_per_meshlet",
            ..
        })
    ));
    assert_eq!(
        with(&|s| s.vertex_attributes.clear()),
        Err(MeshLoweringError::NoVertexAttributes)
    );
    assert_eq!(
        with(&|s| s.vertex_attributes[1].name = "1st".to_string()),
        Err(MeshLoweringError::InvalidAttributeName("1st".to_string()))
    );
    assert_eq!(
        with(&|s| s.primitive_attributes[1].name = "material".to_string()),
        Err(MeshLoweringError::DuplicateAttribute(
            "material".to_string()
        ))
    );
    let clash = MeshBindings {
        draw_args: 0,
        ..MeshBindings::default()
    };
    assert_eq!(
        mesh_output_wgsl(&valid, &clash, "m_"),
        Err(MeshLoweringError::DuplicateBinding(0))
    );
    assert_eq!(
        mesh_output_wgsl(&valid, &MeshBindings::default(), "9x_"),
        Err(MeshLoweringError::InvalidPrefix("9x_".to_string()))
    );
}

#[test]
fn mesh_dispatch_grid_respects_webgpu_dimension_limits() {
    let max = u64::from(WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    assert_eq!(mesh_dispatch_grid(0), Ok([0, 1, 1]));
    assert_eq!(mesh_dispatch_grid(7), Ok([7, 1, 1]));
    assert_eq!(mesh_dispatch_grid(max), Ok([65535, 1, 1]));
    assert_eq!(mesh_dispatch_grid(max + 1), Ok([65535, 2, 1]));
    assert_eq!(mesh_dispatch_grid(max * max + 1), Ok([65535, 65535, 2]));
    for meshlets in [1, 1000, max + 1, 4_194_303, max * max + 1] {
        let [x, y, z] = mesh_dispatch_grid(meshlets).expect("within limits");
        let groups = u64::from(x) * u64::from(y) * u64::from(z);
        assert!(groups >= meshlets && groups - meshlets < u64::from(x) * u64::from(y));
    }
    assert!(mesh_dispatch_grid(max * max * max + 1).is_err());
}

#[test]
fn mesh_compute_helpers_compact_cull_and_emit_draw_arguments_when_executed() {
    let signature = sample_signature(MeshTopology::Triangles, true);
    let mut source =
        mesh_output_wgsl(&signature, &MeshBindings::default(), "pg6m_").expect("valid signature");
    source.push_str(
        r#"
@compute @workgroup_size(4)
fn mesh_main(
@builtin(workgroup_id) wg: vec3<u32>,
@builtin(num_workgroups) nwg: vec3<u32>,
@builtin(local_invocation_index) li: u32,
) {
let meshlet = pg6m_meshlet_index(wg, nwg, 3u);
if (meshlet == 0xffffffffu) {
    return;
}
let primitive_count = select(2u, 0u, meshlet == 1u);
let base = pg6m_allocate_primitives(li, primitive_count);
pg6m_write_vertex(meshlet, li, pg6m_Vertex(vec4<f32>(f32(meshlet), f32(li), 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.5, 0.5), meshlet * 4u + li));
if (li < 2u) {
    pg6m_write_triangle(meshlet, base, li, primitive_count, vec3<u32>(0u, li + 1u, li + 2u), meshlet == 2u && li == 1u);
    pg6m_write_primitive(base, li, primitive_count, pg6m_Primitive(meshlet * 10u + li, vec2<u32>(li, meshlet)));
}
}
"#,
    );
    let module = validate_wgsl_baseline(&source);
    let memory = Memory::new(&module);
    let reset: Vec<Val> = DRAW_INDEXED_INDIRECT_RESET
        .iter()
        .enumerate()
        .map(|(i, &w)| if i == 3 { Val::I(w as i32) } else { Val::U(w) })
        .collect();
    memory.set(&module, "pg6m_draw_args", Val::C(reset));
    // 4 groups for 3 meshlets: the padding group must not allocate or write anything.
    run_compute(&module, &memory, "mesh_main", [4, 1, 1]);

    let draw = memory.get(&module, "pg6m_draw_args");
    let draw: Vec<u32> = draw.comps().iter().map(Val::u).collect();
    assert_eq!(draw, vec![12, 1, 0, 0, 0]);
    let indices = words_of(&memory, &module, "pg6m_indices");
    assert_eq!(&indices[..12], [0, 1, 2, 0, 2, 3, 8, 9, 10, 8, 8, 8]);
    assert!(indices[12..].iter().all(|&i| i == 0));
    let primitives = memory.get(&module, "pg6m_primitives");
    let materials: Vec<u32> = primitives.comps()[..4]
        .iter()
        .map(|p| p.comps()[0].u())
        .collect();
    assert_eq!(materials, vec![0, 1, 20, 21]);
    let vertices = memory.get(&module, "pg6m_vertices");
    for (slot, vertex) in vertices.comps()[..12].iter().enumerate() {
        assert_eq!(vertex.comps()[3].u(), slot as u32, "vertex slot {slot}");
    }
}

#[test]
fn amplification_queue_records_parents_and_clamps_the_mesh_dispatch() {
    let signature = sample_signature(MeshTopology::Triangles, false);
    let bindings = MeshBindings {
        amplification: Some((4, 5)),
        ..MeshBindings::default()
    };
    let mut source = mesh_output_wgsl(&signature, &bindings, "pg6m_").expect("valid");
    source.push_str(
        r#"
@compute @workgroup_size(1)
fn task_main(@builtin(workgroup_id) wg: vec3<u32>) {
_ = pg6m_emit_mesh_tasks(wg.x, wg.x + 1u);
}

@compute @workgroup_size(1)
fn finalize() {
pg6m_finalize_mesh_dispatch();
}
"#,
    );
    let module = validate_wgsl_baseline(&source);
    assert_eq!(
        struct_layout(&module, "pg6m_DispatchIndirectArgs"),
        (vec![0, 4, 8], DISPATCH_INDIRECT_ARGS_BYTES)
    );
    assert!(source.contains("x: u32,\n    y: u32,\n    z: u32,"));
    let memory = Memory::new(&module);
    run_compute(&module, &memory, "task_main", [3, 1, 1]);
    run_compute(&module, &memory, "finalize", [1, 1, 1]);
    let dispatch: Vec<u32> = memory
        .get(&module, "pg6m_mesh_dispatch")
        .comps()
        .iter()
        .map(Val::u)
        .collect();
    assert_eq!(dispatch, vec![6, 1, 1]);
    let queue = memory.get(&module, "pg6m_mesh_tasks");
    let parents: Vec<u32> = queue.comps()[1].comps()[..6].iter().map(Val::u).collect();
    assert_eq!(parents, vec![0, 1, 1, 2, 2, 2]);
}

// ----- S50 wave/subgroup WGSL hardening & optimization tests ------------------------------

/// Builtin function names that emitted WGSL helpers must never shadow with function,
/// parameter, or local variable declarations.
const WGSL_SHADOW_FORBIDDEN_BUILTINS: &[&str] = &[
    "min",
    "max",
    "clamp",
    "select",
    "dot",
    "abs",
    "all",
    "any",
    "countOneBits",
    "firstTrailingBit",
    "firstLeadingBit",
    "workgroupBarrier",
    "storageBarrier",
    "bitcast",
    "arrayLength",
];

fn assert_no_module_scope_let_or_shadowed_builtins(source: &str, label: &str) {
    let mut depth: i32 = 0;
    for (line_no, raw_line) in source.lines().enumerate() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if depth == 0 && (line.starts_with("let ") || line.starts_with("let\t")) {
            panic!(
                "{label}: invalid module-scope `let` on line {}: {raw_line}",
                line_no + 1
            );
        }
        for ch in line.chars() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
        }
    }
    assert_eq!(depth, 0, "{label}: unbalanced braces in emitted WGSL");

    // Parse and inspect every declared function name, argument name, and local variable name
    // in the Naga IR so lexical edge cases cannot slip through string matching.
    let module = parse_wgsl(source);
    for (_, function) in module.functions.iter() {
        if let Some(name) = &function.name {
            assert!(
                !WGSL_SHADOW_FORBIDDEN_BUILTINS.contains(&name.as_str()),
                "{label}: function '{name}' shadows WGSL builtin"
            );
        }
        for arg in &function.arguments {
            if let Some(name) = &arg.name {
                assert!(
                    !WGSL_SHADOW_FORBIDDEN_BUILTINS.contains(&name.as_str()),
                    "{label}: parameter '{name}' shadows WGSL builtin"
                );
            }
        }
        for (_, local) in function.local_variables.iter() {
            if let Some(name) = &local.name {
                assert!(
                    !WGSL_SHADOW_FORBIDDEN_BUILTINS.contains(&name.as_str()),
                    "{label}: local '{name}' shadows WGSL builtin"
                );
            }
        }
    }
}

#[test]
fn emitted_wgsl_wave_helpers_validate_in_compute_and_fragment_wrappers() {
    let helpers = format!(
        "{}\n{}",
        u64_helpers_wgsl("pg6w_", &U64Helper::ALL),
        rdna_wave_helpers_wgsl("pg6w_", &RdnaWaveHelper::ALL),
    );
    let call_body = r#"
let a = vec2<u32>(seed, seed ^ 0xa5a5a5a5u);
let b = vec2<u32>(seed + 7u, ~seed);
let m0 = pg6w_u64_and(a, b);
let m1 = pg6w_u64_or(m0, pg6w_u64_xor(a, pg6w_u64_not(b)));
let m2 = pg6w_u64_shl(m1, seed);
let m3 = pg6w_u64_shr(m2, seed + 19u);
let m4 = pg6w_u64_add(m3, pg6w_u64_lane_mask(seed));
let c0 = pg6w_u64_count_one_bits(m4)
    + pg6w_u64_first_trailing_bit(m4)
    + pg6w_u64_first_leading_bit(m4);
let b0 = pg6w_u64_equal(m3, m4) || pg6w_u64_less_than(m3, m4) || pg6w_u64_test_bit(m4, seed);

let w32_mask = pg6w_wave32_lane_mask(seed) | pg6w_wave32_lane_bit(seed);
let w64_mask = pg6w_wave64_lane_mask(seed) ^ pg6w_wave64_lane_bit(seed);
let bal32 = pg6w_ballot32_bit(b0, seed);
let bal64 = pg6w_ballot64_bit(b0, seed);
let mb_lo = pg6w_mbcnt_lo(w32_mask | bal32, c0, seed);
let mb_hi = pg6w_mbcnt_hi(w64_mask.y | bal64.y, mb_lo, seed);
let mb64 = pg6w_mbcnt64(w64_mask | bal64, seed);
let swz = pg6w_swizzle_lane(seed, 0x801bu) ^ pg6w_swizzle_lane(seed, 0x041fu);
let prm = pg6w_permute_lane(seed * 4u, 63u) ^ pg6w_permute_lane(seed * 4u, 31u);
let acc = mb_hi ^ mb64 ^ swz ^ prm ^ m4.x ^ m4.y;
"#;

    let compute_wrapper = format!(
        "{helpers}\n@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;\n\n@compute @workgroup_size(64)\nfn cs_main(@builtin(local_invocation_index) seed: u32) {{\n{call_body}    out[seed] = acc;\n}}\n"
    );
    validate_wgsl_baseline(&compute_wrapper);
    assert_no_module_scope_let_or_shadowed_builtins(&compute_wrapper, "compute wrapper");

    let fragment_wrapper = format!(
        "{helpers}\n@fragment\nfn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{\n    let seed = u32(pos.x) ^ (u32(pos.y) << 4u);\n{call_body}    return vec4<f32>(f32(acc & 255u) / 255.0, 0.0, 0.0, 1.0);\n}}\n"
    );
    validate_wgsl_baseline(&fragment_wrapper);
    assert_no_module_scope_let_or_shadowed_builtins(&fragment_wrapper, "fragment wrapper");
}

#[test]
fn emitted_wgsl_has_no_module_scope_let_or_shadowed_builtins() {
    let u64_src = u64_helpers_wgsl("pg6w_", &U64Helper::ALL);
    validate_wgsl_baseline(&u64_src);
    assert_no_module_scope_let_or_shadowed_builtins(&u64_src, "u64_helpers_wgsl");

    let rdna_src = rdna_wave_helpers_wgsl("pg6w_", &RdnaWaveHelper::ALL);
    validate_wgsl_baseline(&rdna_src);
    assert_no_module_scope_let_or_shadowed_builtins(&rdna_src, "rdna_wave_helpers_wgsl");

    let mesh_src = mesh_output_wgsl(
        &sample_signature(MeshTopology::Triangles, true),
        &MeshBindings {
            amplification: Some((4, 5)),
            ..MeshBindings::default()
        },
        "pg6m_",
    )
    .expect("valid mesh signature");
    validate_wgsl_baseline(&mesh_src);
    assert_no_module_scope_let_or_shadowed_builtins(&mesh_src, "mesh_output_wgsl");

    for (label, opts) in [
        ("wave64 emulation", emulation()),
        (
            "wave32 emulation",
            WaveLoweringOptions {
                wave_size: WaveSize::Wave32,
                ..emulation()
            },
        ),
        ("single lane wave1", single_lane(true)),
    ] {
        let (module, report) = lower(&emulation_probe(64), &opts);
        assert!(report.applied, "{label}: {:?}", report.blockers);
        let (wgsl_src, _) = emit_and_reparse(&module, &report);
        assert_no_module_scope_let_or_shadowed_builtins(&wgsl_src, label);
    }
}

fn wave_lanes_sized(index: u32, total: u32, wave_size: WaveSize) -> std::ops::Range<u32> {
    let width = wave_size.lane_count();
    let base = index & wave_size.wave_base_mask();
    base..(base + width).min(total)
}

fn probe_reference_sized(i: u32, total: u32, uniform_value: u32, wave_size: WaveSize) -> Vec<u32> {
    let width = wave_size.lane_count();
    let lanes = wave_lanes_sized(i, total, wave_size);
    let lane = i - lanes.start;
    let xs: Vec<u32> = lanes.clone().map(probe_value).collect();
    let own = xs[lane as usize];
    let read = |source: u32| -> Option<u32> {
        (source < width && lanes.start + source < lanes.end).then(|| xs[source as usize])
    };
    let sum = |values: &[u32]| values.iter().fold(0u32, |a, v| a.wrapping_add(*v));
    let ballot: u64 = xs
        .iter()
        .enumerate()
        .filter(|(_, v)| *v & 3 == 0)
        .fold(0, |mask, (l, _)| mask | (1u64 << l));
    let mut float_sum = xs[0] as f32 * 0.5;
    for v in &xs[1..] {
        float_sum += *v as f32 * 0.5;
    }
    let inclusive = sum(&xs[..=lane as usize]);
    vec![
        sum(&xs),
        sum(&xs[..lane as usize]),
        inclusive,
        xs.iter().fold(1u32, |a, v| a.wrapping_mul(v | 1)),
        *xs.iter().min().expect("non-empty wave"),
        *xs.iter().max().expect("non-empty wave"),
        xs.iter().fold(u32::MAX, |a, v| a & (v | 0xf0)),
        xs.iter().fold(0, |a, v| a | v),
        xs.iter().fold(0, |a, v| a ^ v),
        ballot as u32,
        (ballot >> 32) as u32,
        u32::from(xs.iter().all(|v| *v < 3000)),
        u32::from(xs.contains(&7)),
        xs[0],
        read(37).unwrap_or(own),
        read((lane * 5 + 3) & 63).unwrap_or(own),
        read(lane ^ 5).unwrap_or(own),
        lane.checked_sub(3).and_then(read).unwrap_or(own),
        read(lane + 2).unwrap_or(own),
        lane,
        width,
        float_sum.to_bits(),
        xs.iter()
            .map(|v| *v as i32 - 2000)
            .min()
            .expect("non-empty") as u32,
        inclusive ^ ((lane + 1) << 16),
        uniform_value,
        xs.iter().fold(0, |a, v| a | v),
    ]
}

#[test]
fn wave32_workgroup_emulation_executes_every_wave_op_and_validates_wgsl() {
    let wave32_opts = WaveLoweringOptions {
        wave_size: WaveSize::Wave32,
        ..emulation()
    };
    for total in [64u32, 50] {
        let (module, report) = lower(&emulation_probe(total), &wave32_opts);
        assert!(report.applied, "{:?}", report.blockers);
        assert!(!report.requires_subgroups_feature);
        let (source, module) = emit_and_reparse(&module, &report);
        assert!(!source.contains("subgroup"), "{source}");

        let memory = Memory::new(&module);
        memory.set(&module, "params", Val::C(vec![Val::U(0xbeef), Val::U(1)]));
        run_compute(&module, &memory, "main", [1, 1, 1]);
        let out = words_of(&memory, &module, "out");
        for i in 0..total {
            let start = (i * PROBE_SLOTS) as usize;
            let got = &out[start..start + PROBE_SLOTS as usize];
            let expected = probe_reference_sized(i, total, 0xbeef, WaveSize::Wave32);
            assert_eq!(got[10], 0, "Wave32 ballot high word must always be 0");
            for (slot, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(
                    g, e,
                    "wave32 workgroup {total}, invocation {i}, slot {slot}"
                );
            }
        }
    }
}

#[test]
fn gather_helpers_clamp_out_of_range_lane_indices_safely() {
    let shader = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 576>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
let x = li + 100u;
let o = li * 9u;
// Out-of-range constant and dynamic lane operands (including u32::MAX) must fall back safely to `x`.
out[o + 0u] = subgroupBroadcast(x, 64u);
out[o + 1u] = subgroupShuffle(x, 1000u);
out[o + 2u] = subgroupShuffle(x, 0xffffffffu);
out[o + 3u] = subgroupShuffle(x, li + 64u);
out[o + 4u] = subgroupShuffleXor(x, 128u);
out[o + 5u] = subgroupShuffleUp(x, 64u);
out[o + 6u] = subgroupShuffleDown(x, 64u);
out[o + 7u] = subgroupBroadcast(x, 32u);
out[o + 8u] = subgroupBroadcastFirst(x);
}
"#;
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let opts = WaveLoweringOptions {
            wave_size,
            ..emulation()
        };
        let (module, report) = lower(shader, &opts);
        assert!(report.applied, "{wave_size:?}: {:?}", report.blockers);
        let (source, module) = emit_and_reparse(&module, &report);
        assert_no_module_scope_let_or_shadowed_builtins(&source, "gather bounds");

        let memory = Memory::new(&module);
        run_compute(&module, &memory, "main", [1, 1, 1]);
        let out = words_of(&memory, &module, "out");
        for li in 0..64u32 {
            let x = li + 100;
            let o = (li * 9) as usize;
            let wave_base = li & wave_size.wave_base_mask();
            // Slots 0..=6 are out-of-range for both Wave32 and Wave64 -> caller's own value.
            for slot in 0..=6 {
                assert_eq!(out[o + slot], x, "{wave_size:?} lane {li} slot {slot}");
            }
            // Slot 7: broadcast lane 32 -> out-of-range in Wave32 (own value), valid in Wave64.
            let expected_b32 = match wave_size {
                WaveSize::Wave32 => x,
                WaveSize::Wave64 => wave_base + 32 + 100,
            };
            assert_eq!(out[o + 7], expected_b32, "{wave_size:?} lane {li} slot 7");
            // Slot 8: readfirstlane -> lane 0 of current wave.
            assert_eq!(
                out[o + 8],
                wave_base + 100,
                "{wave_size:?} lane {li} slot 8"
            );
        }
    }
}

#[test]
fn canonicalized_ballot_count_scan_masks_shift_counts_to_0_31() {
    let words = build_ballot_count_spv(100, false);
    let canonical = canonicalize_wave_spirv(&words).expect("valid SPIR-V");
    let mut module = parse_spv(&canonical.words).expect("canonical SPIR-V parses");
    let report = lower_wave_ops(&mut module, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    let (wgsl_src, _) = emit_and_reparse(&module, &report);
    assert_no_module_scope_let_or_shadowed_builtins(&wgsl_src, "canonicalized ballot scan");
    // Verify the canonicalized scan sequence masks the shift operand with 31u before `<<`
    // rather than shifting directly by an unbounded lane difference (`>= 32`).
    assert!(
        wgsl_src.contains("& 31u)"),
        "expected masked shift amount `& 31u` in emitted WGSL:\n{wgsl_src}"
    );
    // No unmasked shift by a raw difference variable should remain in the lowered shader.
    for line in wgsl_src.lines() {
        if let Some((_, rhs)) = line.split_once("<<") {
            let rhs = rhs.trim();
            let is_const_under_32 = rhs
                .trim_end_matches(&[';', ')'][..])
                .strip_suffix('u')
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|n| n < 32);
            let is_masked = rhs.contains("& 31u") || line.contains("& 31u");
            assert!(
                is_const_under_32 || is_masked,
                "shift in emitted WGSL is not proven < 32: {line}\nfull WGSL:\n{wgsl_src}"
            );
        }
    }
}

#[test]
fn rdna_wave_helpers_execute_mbcnt_swizzle_permute_and_masks_exactly() {
    let source = rdna_wave_helpers_wgsl("r_", &RdnaWaveHelper::ALL);
    let module = validate_wgsl_baseline(&source);
    assert_eq!(source.matches("fn ").count(), RdnaWaveHelper::ALL.len());
    let call = |helper: RdnaWaveHelper, args: Vec<Val>| {
        call_function(&module, &helper.function_name("r_"), args)
    };

    let lanes = [0u32, 1, 2, 15, 31, 32, 33, 48, 63, 64, 65, 127, u32::MAX];
    let masks = [
        0u64,
        1,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x8000_0000_0000_0000,
        0x0123_4567_89ab_cdef,
        u64::MAX,
    ];

    for &lane in &lanes {
        let expected_w32_mask = if lane >= 32 {
            u32::MAX
        } else {
            (1u32 << lane) - 1
        };
        assert_eq!(
            call(RdnaWaveHelper::Wave32LaneMask, vec![Val::U(lane)]).u(),
            expected_w32_mask,
            "wave32_lane_mask({lane})"
        );

        let expected_w32_bit = if lane < 32 { 1u32 << lane } else { 0 };
        assert_eq!(
            call(RdnaWaveHelper::Wave32LaneBit, vec![Val::U(lane)]).u(),
            expected_w32_bit,
            "wave32_lane_bit({lane})"
        );

        let expected_w64_mask = if lane >= 64 {
            u64::MAX
        } else {
            (1u64 << lane) - 1
        };
        assert_eq!(
            call(RdnaWaveHelper::Wave64LaneMask, vec![Val::U(lane)]).to_u64(),
            expected_w64_mask,
            "wave64_lane_mask({lane})"
        );

        let expected_w64_bit = if lane < 64 { 1u64 << lane } else { 0 };
        assert_eq!(
            call(RdnaWaveHelper::Wave64LaneBit, vec![Val::U(lane)]).to_u64(),
            expected_w64_bit,
            "wave64_lane_bit({lane})"
        );

        for pred in [false, true] {
            assert_eq!(
                call(
                    RdnaWaveHelper::Ballot32Bit,
                    vec![Val::B(pred), Val::U(lane)]
                )
                .u(),
                if pred { expected_w32_bit } else { 0 },
                "ballot32_bit({pred}, {lane})"
            );
            assert_eq!(
                call(
                    RdnaWaveHelper::Ballot64Bit,
                    vec![Val::B(pred), Val::U(lane)]
                )
                .to_u64(),
                if pred { expected_w64_bit } else { 0 },
                "ballot64_bit({pred}, {lane})"
            );
        }

        for &mask in &masks {
            let lo = mask as u32;
            let hi = (mask >> 32) as u32;
            let acc = 7u32;
            let expected_lo = (lo & expected_w32_mask).count_ones() + acc;
            let hi_mask = (expected_w64_mask >> 32) as u32;
            let expected_hi = (hi & hi_mask).count_ones() + expected_lo;
            let got_lo = call(
                RdnaWaveHelper::MbcntLo,
                vec![Val::U(lo), Val::U(acc), Val::U(lane)],
            )
            .u();
            let got_hi = call(
                RdnaWaveHelper::MbcntHi,
                vec![Val::U(hi), Val::U(got_lo), Val::U(lane)],
            )
            .u();
            assert_eq!(got_lo, expected_lo, "mbcnt_lo({lo:#x}, {acc}, {lane})");
            assert_eq!(got_hi, expected_hi, "mbcnt_hi({hi:#x}, {got_lo}, {lane})");

            let expected_mb64 = (mask & expected_w64_mask).count_ones();
            assert_eq!(
                call(
                    RdnaWaveHelper::Mbcnt64,
                    vec![Val::u64_pair(mask), Val::U(lane)]
                )
                .u(),
                expected_mb64,
                "mbcnt64({mask:#x}, {lane})"
            );
        }

        // Swizzle: QDMode (bit 15 set, reverse quad 0b00_01_10_11 = 0x1b) and Bitmode (XOR 1).
        let clamped = lane & 63;
        let qd_rev = call(
            RdnaWaveHelper::SwizzleLane,
            vec![Val::U(lane), Val::U(0x801b)],
        )
        .u();
        assert_eq!(
            qd_rev,
            (clamped & !3) | (3 - (clamped & 3)),
            "qd swizzle {lane}"
        );
        // Bitmode: and_mask = 31 (0x1f), or_mask = 0, xor_mask = 1 -> offset = (1 << 10) | 31 = 0x041f.
        let bit_xor1 = call(
            RdnaWaveHelper::SwizzleLane,
            vec![Val::U(lane), Val::U(0x041f)],
        )
        .u();
        assert_eq!(bit_xor1, clamped ^ 1, "bitmode xor1 swizzle {lane}");

        // Permute: byte address `lane * 4` masked to Wave32 (31), Wave64 (63), or overwide (0xff).
        let addr = lane.wrapping_mul(4);
        assert_eq!(
            call(RdnaWaveHelper::PermuteLane, vec![Val::U(addr), Val::U(31)]).u(),
            (addr >> 2) & 31
        );
        assert_eq!(
            call(RdnaWaveHelper::PermuteLane, vec![Val::U(addr), Val::U(63)]).u(),
            (addr >> 2) & 63
        );
        assert_eq!(
            call(
                RdnaWaveHelper::PermuteLane,
                vec![Val::U(addr), Val::U(0xff)]
            )
            .u(),
            (addr >> 2) & 63
        );
    }
}

#[test]
fn unique_wgsl_prefix_sanitizes_invalid_and_reserved_prefixes() {
    for bad in ["", "_", "__", "__bad_", "9x_", "let", "vec4"] {
        let prefix = unique_wgsl_prefix("fn main() {}", bad);
        assert_eq!(prefix, DEFAULT_HELPER_PREFIX, "bad prefix '{bad}'");
        let combined = format!(
            "{}\n{}",
            u64_helpers_wgsl(&prefix, &U64Helper::ALL),
            rdna_wave_helpers_wgsl(&prefix, &RdnaWaveHelper::ALL),
        );
        validate_wgsl_baseline(&combined);
    }
}

#[test]
fn s69_rdna_bitmask_helpers_execute_exact_rdna2_semantics() {
    let src = rdna_bitmask_helpers_wgsl("b_", &RdnaBitmaskHelper::ALL);
    let module = validate_wgsl_baseline(&src);
    assert_no_module_scope_let_or_shadowed_builtins(&src, "rdna_bitmask_helpers_wgsl");

    let call = |h: RdnaBitmaskHelper, args: Vec<Val>| {
        call_function(&module, &h.function_name("b_"), args).u()
    };

    for &v in &[
        0u32,
        1,
        0x10,
        0x0000_CCCC,
        0x4000_0000,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFE,
        u32::MAX,
    ] {
        assert_eq!(
            call(RdnaBitmaskHelper::Bcnt1B32, vec![Val::U(v)]),
            v.count_ones()
        );
        let exp_ff0 = if v == u32::MAX {
            u32::MAX
        } else {
            (!v).trailing_zeros()
        };
        assert_eq!(
            call(RdnaBitmaskHelper::Ff0B32, vec![Val::U(v)]),
            exp_ff0,
            "ff0({v:#x})"
        );
        let exp_ff1 = if v == 0 { u32::MAX } else { v.trailing_zeros() };
        assert_eq!(
            call(RdnaBitmaskHelper::Ff1B32, vec![Val::U(v)]),
            exp_ff1,
            "ff1({v:#x})"
        );
        let exp_flb = if v == 0 { u32::MAX } else { v.leading_zeros() };
        assert_eq!(
            call(RdnaBitmaskHelper::FlbitB32, vec![Val::U(v)]),
            exp_flb,
            "flbit_b32({v:#x})"
        );
        let norm = if (v & 0x8000_0000) != 0 { !v } else { v };
        let exp_flbi = if norm == 0 {
            u32::MAX
        } else {
            norm.leading_zeros()
        };
        assert_eq!(
            call(RdnaBitmaskHelper::FlbitI32, vec![Val::U(v)]),
            exp_flbi,
            "flbit_i32({v:#x})"
        );
    }

    for &v in &[
        0u64,
        1,
        0x8000_0000,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x4000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFE,
        u64::MAX,
    ] {
        let p = Val::u64_pair(v);
        assert_eq!(
            call(RdnaBitmaskHelper::Bcnt1B64, vec![p.clone()]),
            v.count_ones()
        );
        let exp_ff0 = if v == u64::MAX {
            u32::MAX
        } else {
            (!v).trailing_zeros()
        };
        assert_eq!(
            call(RdnaBitmaskHelper::Ff0B64, vec![p.clone()]),
            exp_ff0,
            "ff0_b64({v:#x})"
        );
        let exp_ff1 = if v == 0 { u32::MAX } else { v.trailing_zeros() };
        assert_eq!(
            call(RdnaBitmaskHelper::Ff1B64, vec![p.clone()]),
            exp_ff1,
            "ff1_b64({v:#x})"
        );
        let exp_flb = if v == 0 { u32::MAX } else { v.leading_zeros() };
        assert_eq!(
            call(RdnaBitmaskHelper::FlbitB64, vec![p.clone()]),
            exp_flb,
            "flbit_b64({v:#x})"
        );
        let norm = if (v & (1u64 << 63)) != 0 { !v } else { v };
        let exp_flbi = if norm == 0 {
            u32::MAX
        } else {
            norm.leading_zeros()
        };
        assert_eq!(
            call(RdnaBitmaskHelper::FlbitI64, vec![p]),
            exp_flbi,
            "flbit_i64({v:#x})"
        );
    }
}

#[test]
fn s69_compute_wave_emul_and_gs_alloc_execute_bit_exact() {
    // Execute Wave32 (64 threads = 2 waves) and Wave64 (64 threads = 1 wave)
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let cfg = RdnaComputeWaveEmulConfig::new(wave_size, 64).with_prefix("e_");
        let lib = rdna_compute_wave_emul_wgsl(&cfg);
        let shader = format!(
            "{lib}
@group(0) @binding(0) var<storage, read_write> out: array<u32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {{
let pred = (li % 3u) == 0u;
let b64 = e_wave_ballot64(li, pred);
let mb = e_v_mbcnt_u64(b64, li);
let val = li * 10u + 7u;
let rf = e_v_readfirstlane_b32(li, val);
let rl = e_v_readlane_b32(li, val, 5u);
let swz_qd = e_ds_swizzle_b32(li, val, 0x801bu); // quad reverse
let bperm = e_ds_bpermute_b32(li, ((li ^ 2u) << 2u), val);
// Forward permute with intentional collision: lanes 0 and 1 both target lane 0 (lane 1 wins),
// lane 1 is unaddressed (gets 0), other lanes swap with lane ^ 1.
let lane = e_wave_lane(li);
let dst_lane = select(lane ^ 1u, 0u, lane < 2u);
let perm = e_ds_permute_b32(li, dst_lane << 2u, val);
let base = li * 8u;
out[base + 0u] = b64.x;
out[base + 1u] = b64.y;
out[base + 2u] = mb;
out[base + 3u] = rf;
out[base + 4u] = rl;
out[base + 5u] = swz_qd;
out[base + 6u] = bperm;
out[base + 7u] = perm;
}}
"
        );
        let module = validate_wgsl_baseline(&shader);
        assert_no_module_scope_let_or_shadowed_builtins(&shader, "s69 compute wave emul");
        let mem = Memory::new(&module);
        run_compute(&module, &mem, "main", [1, 1, 1]);
        let out = words_of(&mem, &module, "out");
        let w = wave_size.lane_count();
        for li in 0..64u32 {
            let wbase = li & !(w - 1);
            let lane = li - wbase;
            let mut exp_ballot = 0u64;
            for l in 0..w {
                if (wbase + l) % 3 == 0 {
                    exp_ballot |= 1u64 << l;
                }
            }
            let exp_mb = (exp_ballot & ((1u64 << lane) - 1)).count_ones();
            let base = (li * 8) as usize;
            assert_eq!(
                out[base], exp_ballot as u32,
                "{wave_size:?} li={li} ballot.x"
            );
            assert_eq!(
                out[base + 1],
                (exp_ballot >> 32) as u32,
                "{wave_size:?} li={li} ballot.y"
            );
            assert_eq!(out[base + 2], exp_mb, "{wave_size:?} li={li} mbcnt");
            assert_eq!(
                out[base + 3],
                wbase * 10 + 7,
                "{wave_size:?} li={li} readfirstlane"
            );
            assert_eq!(
                out[base + 4],
                (wbase + 5) * 10 + 7,
                "{wave_size:?} li={li} readlane(5)"
            );
            let qd_src = wbase + ((lane & !3) | (3 - (lane & 3)));
            assert_eq!(
                out[base + 5],
                qd_src * 10 + 7,
                "{wave_size:?} li={li} swizzle quad"
            );
            let bp_src = wbase + ((lane ^ 2) & (w - 1));
            assert_eq!(
                out[base + 6],
                bp_src * 10 + 7,
                "{wave_size:?} li={li} bpermute"
            );
            let exp_perm = if lane == 0 {
                (wbase + 1) * 10 + 7 // lane 1 > lane 0 wins collision
            } else if lane == 1 {
                0 // unaddressed lane gets 0
            } else {
                (wbase + (lane ^ 1)) * 10 + 7
            };
            assert_eq!(out[base + 7], exp_perm, "{wave_size:?} li={li} permute");
        }
    }

    // Execute GS_ALLOC_REQ helper across 2 mesh workgroups (packing m0 with clamp + atomicAdd)
    let gs = rdna_gs_alloc_req_wgsl("m_", 0, 0, 64, 100, 3);
    let gs_shader = format!(
        "{gs}
@group(0) @binding(1) var<storage, read_write> results: array<u32, 6>;

@compute @workgroup_size(8)
fn main(
@builtin(local_invocation_index) li: u32,
@builtin(workgroup_id) wg: vec3<u32>,
) {{
// wg 0 requests 40 verts, 30 prims; wg 1 requests 200 verts (clamped to 64), 150 prims (clamped to 100)
let m0 = select(200u | (150u << 12u), 40u | (30u << 12u), wg.x == 0u);
let r = m_gs_alloc_req(li, m0);
if (li == 0u) {{
    results[wg.x * 3u + 0u] = r.vertex_count;
    results[wg.x * 3u + 1u] = r.primitive_count;
    results[wg.x * 3u + 2u] = r.primitive_base;
}}
}}
"
    );
    let gs_mod = validate_wgsl_baseline(&gs_shader);
    let gs_mem = Memory::new(&gs_mod);
    run_compute(&gs_mod, &gs_mem, "main", [2, 1, 1]);
    let res = words_of(&gs_mem, &gs_mod, "results");
    assert_eq!(res, vec![40, 30, 0, 64, 100, 30]);
}

#[test]
fn s86_selective_wave_helpers_reductions_and_edge_cases_execute_bit_exact() {
    // 1. Compact ReadFirstLane (wave_bcast only) + WaveBallot32 (wave_ballot_lo only) in Wave64
    //    and Wave32: verify lanes 32..63 do not corrupt wave_ballot32 in Wave64.
    for (wave_size, threads) in [
        (WaveSize::Wave64, 64u32),
        (WaveSize::Wave32, 64u32),
        (WaveSize::Wave64, 50u32),
        (WaveSize::Wave64, 1u32),
    ] {
        let cfg = RdnaComputeWaveEmulConfig::new(wave_size, threads).with_prefix("s_");
        let bcast_lib = rdna_compute_wave_emul_wgsl_selective(
            &cfg,
            &[
                RdnaComputeWaveHelper::ReadFirstLane,
                RdnaComputeWaveHelper::WaveBallot32,
            ],
        );
        let bcast_shader = format!(
            "{bcast_lib}
@group(0) @binding(0) var<storage, read_write> out: array<u32, {}>;

@compute @workgroup_size({threads})
fn main(@builtin(local_invocation_index) li: u32) {{
    let rf = s_v_readfirstlane_b32(li, li * 13u + 3u);
    let b32 = s_wave_ballot32(li, (li & 1u) == 0u);
    out[li * 2u + 0u] = rf;
    out[li * 2u + 1u] = b32;
}}
",
            threads * 2
        );
        let module = validate_wgsl_baseline(&bcast_shader);
        let mem = Memory::new(&module);
        run_compute(&module, &mem, "main", [1, 1, 1]);
        let out = words_of(&mem, &module, "out");
        let w = wave_size.lane_count();
        for li in 0..threads {
            let wbase = li & !(w - 1);
            let wend = (wbase + w).min(threads);
            let mut exp_b32 = 0u32;
            for l in 0..(wend - wbase).min(32) {
                if ((wbase + l) & 1) == 0 {
                    exp_b32 |= 1u32 << l;
                }
            }
            assert_eq!(out[(li * 2) as usize], wbase * 13 + 3, "{wave_size:?} t={threads} li={li} rfl");
            assert_eq!(out[(li * 2 + 1) as usize], exp_b32, "{wave_size:?} t={threads} li={li} ballot32");
        }

        // 2. Reductions + exclusive add across full, partial, and 1-thread workgroups.
        let red_lib = rdna_compute_wave_emul_wgsl_selective(
            &cfg,
            &[
                RdnaComputeWaveHelper::WaveReduceAdd,
                RdnaComputeWaveHelper::WaveReduceMin,
                RdnaComputeWaveHelper::WaveReduceMax,
                RdnaComputeWaveHelper::WaveReduceAnd,
                RdnaComputeWaveHelper::WaveReduceOr,
                RdnaComputeWaveHelper::WaveReduceXor,
                RdnaComputeWaveHelper::WaveExclusiveAdd,
            ],
        );
        let red_shader = format!(
            "{red_lib}
@group(0) @binding(0) var<storage, read_write> out: array<u32, {}>;

@compute @workgroup_size({threads})
fn main(@builtin(local_invocation_index) li: u32) {{
    let v = (li * 17u + 5u) ^ 0x2au;
    let o = li * 7u;
    out[o + 0u] = s_wave_reduce_add_u32(li, v);
    out[o + 1u] = s_wave_reduce_min_u32(li, v);
    out[o + 2u] = s_wave_reduce_max_u32(li, v);
    out[o + 3u] = s_wave_reduce_and_u32(li, v | 0xf0u);
    out[o + 4u] = s_wave_reduce_or_u32(li, v);
    out[o + 5u] = s_wave_reduce_xor_u32(li, v);
    out[o + 6u] = s_wave_exclusive_add_u32(li, v);
}}
",
            threads * 7
        );
        let rmod = validate_wgsl_baseline(&red_shader);
        let rmem = Memory::new(&rmod);
        run_compute(&rmod, &rmem, "main", [1, 1, 1]);
        let rout = words_of(&rmem, &rmod, "out");
        for li in 0..threads {
            let wbase = li & !(w - 1);
            let wend = (wbase + w).min(threads);
            let vals: Vec<u32> = (wbase..wend).map(|i| (i * 17 + 5) ^ 0x2a).collect();
            let lane = (li - wbase) as usize;
            let o = (li * 7) as usize;
            assert_eq!(rout[o], vals.iter().copied().fold(0u32, u32::wrapping_add));
            assert_eq!(rout[o + 1], *vals.iter().min().unwrap());
            assert_eq!(rout[o + 2], *vals.iter().max().unwrap());
            assert_eq!(rout[o + 3], vals.iter().fold(u32::MAX, |a, &v| a & (v | 0xf0)));
            assert_eq!(rout[o + 4], vals.iter().fold(0u32, |a, &v| a | v));
            assert_eq!(rout[o + 5], vals.iter().fold(0u32, |a, &v| a ^ v));
            assert_eq!(
                rout[o + 6],
                vals[..lane].iter().copied().fold(0u32, u32::wrapping_add)
            );
        }
    }

    // 3. Bit-exact NaN payload, -0.0, and INT_MIN preservation through unified bitcast IR scratch.
    let edge_ir = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 32>;

@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) li: u32) {
    let f_val = bitcast<f32>(select(select(0x80000000u, 0x7fc01234u, li == 0u), 0x3f800000u, li > 1u));
    let i_val = select(i32(li) + 10, -2147483648, li == 3u);
    let o = li * 4u;
    out[o + 0u] = bitcast<u32>(subgroupBroadcastFirst(f_val));
    out[o + 1u] = bitcast<u32>(subgroupBroadcast(f_val, 1u));
    out[o + 2u] = bitcast<u32>(subgroupShuffle(i_val, 3u));
    out[o + 3u] = bitcast<u32>(subgroupMin(i_val));
}
"#;
    let (lowered, report) = lower(edge_ir, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    let (_, reparsed) = emit_and_reparse(&lowered, &report);
    let emem = Memory::new(&reparsed);
    run_compute(&reparsed, &emem, "main", [1, 1, 1]);
    let eout = words_of(&emem, &reparsed, "out");
    for li in 0..8usize {
        assert_eq!(eout[li * 4], 0x7fc0_1234, "NaN payload preserved bit-exact");
        assert_eq!(eout[li * 4 + 1], 0x8000_0000, "-0.0 sign bit preserved bit-exact");
        assert_eq!(eout[li * 4 + 2], 0x8000_0000, "INT_MIN preserved bit-exact");
        assert_eq!(eout[li * 4 + 3], 0x8000_0000, "min with INT_MIN preserved bit-exact");
    }

    // 4. Mesh-compute OOB & zero-primitive safety (Points, Lines, Triangles + GS_ALLOC_REQ 0 prims).
    let sig_lines = sample_signature(MeshTopology::Lines, false);
    let mut line_src = mesh_output_wgsl(&sig_lines, &MeshBindings::default(), "ml_").expect("lines");
    line_src.push_str(
        r#"
@compute @workgroup_size(4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // wg 0 emits 0 prims; wg 1 requests 999 prims (clamped to MAX_PRIMITIVES = 2);
    // also exercises OOB local_vertex and overflow meshlet = 0xfffffffeu.
    let req = select(999u, 0u, wg.x == 0u);
    let base = ml_allocate_primitives(li, req);
    ml_write_vertex(0xfffffffeu, li, ml_Vertex(vec4<f32>(9.0), vec3<f32>(0.0), vec2<f32>(0.0), 999u));
    ml_write_vertex(wg.x, li + 4u, ml_Vertex(vec4<f32>(9.0), vec3<f32>(0.0), vec2<f32>(0.0), 999u));
    ml_write_vertex(wg.x, li, ml_Vertex(vec4<f32>(f32(wg.x), f32(li), 0.0, 1.0), vec3<f32>(0.0), vec2<f32>(0.0), wg.x * 4u + li));
    ml_write_line(wg.x, base, li, req, vec2<u32>(li, li + 1u));
}
"#,
    );
    let lmod = validate_wgsl_baseline(&line_src);
    let lmem = Memory::new(&lmod);
    let reset: Vec<Val> = DRAW_INDEXED_INDIRECT_RESET
        .iter()
        .enumerate()
        .map(|(i, &w)| if i == 3 { Val::I(w as i32) } else { Val::U(w) })
        .collect();
    lmem.set(&lmod, "ml_draw_args", Val::C(reset));
    run_compute(&lmod, &lmem, "main", [2, 1, 1]);
    let ldraw: Vec<u32> = lmem.get(&lmod, "ml_draw_args").comps().iter().map(Val::u).collect();
    assert_eq!(ldraw, vec![4, 1, 0, 0, 0], "0 prims + clamped 2 lines = 4 indices");
    let lidx = words_of(&lmem, &lmod, "ml_indices");
    assert_eq!(&lidx[..4], [4, 5, 5, 6]);
    assert!(lidx[4..].iter().all(|&x| x == 0));

    // GS_ALLOC_REQ with 0 primitives leaves index_count untouched at 0.
    let gs0 = rdna_gs_alloc_req_wgsl("z_", 0, 0, 64, 100, 3);
    let gs0_src = format!(
        "{gs0}
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) li: u32) {{
    _ = z_gs_alloc_req(li, 16u); // 16 verts, 0 prims
}}
"
    );
    let gs0_mod = validate_wgsl_baseline(&gs0_src);
    let gs0_mem = Memory::new(&gs0_mod);
    run_compute(&gs0_mod, &gs0_mem, "main", [2, 1, 1]);
    let zdraw: Vec<u32> = gs0_mem.get(&gs0_mod, "z_gs_draw_args").comps().iter().map(Val::u).collect();
    assert_eq!(zdraw[0], 0, "0-primitive gs_alloc_req must leave index_count == 0");
}
