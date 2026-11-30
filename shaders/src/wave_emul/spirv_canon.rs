//! SPIR-V wave canonicalization (OpGroupNonUniformElect, OpGroupNonUniformBallotBitCount).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::compat::SpirvStreamError;

use super::types::{WaveGroupOp, WaveIntrinsic};

use super::spirv_scan::{
    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, DECORATION_BUILTIN, GROUP_OP_EXCLUSIVE_SCAN,
    GROUP_OP_INCLUSIVE_SCAN, GROUP_OP_REDUCE, OP_BIT_COUNT, OP_BITWISE_AND, OP_COMPOSITE_EXTRACT,
    OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_DECORATION_GROUP,
    OP_ENTRY_POINT, OP_FUNCTION, OP_FUNCTION_END, OP_GROUP_DECORATE, OP_GROUP_MEMBER_DECORATE,
    OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, OP_GROUP_NON_UNIFORM_ELECT, OP_IADD, OP_IEQUAL, OP_ISUB,
    OP_LOAD, OP_MEMBER_DECORATE, OP_MEMBER_DECORATE_STRING, OP_SELECT, OP_SHIFT_LEFT_LOGICAL,
    OP_SUBGROUP_BALLOT_KHR, OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_POINTER, OP_UGREATER_THAN_EQUAL,
    OP_VARIABLE, SPIRV_HEADER_WORDS, STORAGE_CLASS_INPUT, SpirvCallGraph, inst_opcode, make_inst,
    spirv_instructions,
};
// ---------------------------------------------------------------------------
// Canonicalization (SPIR-V level)
// ---------------------------------------------------------------------------

/// Output of [`canonicalize_wave_spirv`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CanonicalizedWaveSpirv {
    pub words: Vec<u32>,
    /// Rewritten instruction counts per intrinsic.
    pub rewritten: BTreeMap<WaveIntrinsic, usize>,
    /// Instructions left untouched, with the reason (they stay naga parse blockers).
    pub skipped: Vec<String>,
}

struct IdAllocator {
    next: u32,
}

impl IdAllocator {
    fn fresh(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
}

/// Lazily created declarations needed by the canonicalized instruction sequences.
struct CanonicalDecls {
    ids: IdAllocator,
    uint_ty: Option<u32>,
    bool_ty: Option<u32>,
    input_uint_ptr: Option<u32>,
    uint_consts: HashMap<u32, u32>,
    lane_var: Option<u32>,
    new_decls: Vec<Vec<u32>>,
    new_annotations: Vec<Vec<u32>>,
}

impl CanonicalDecls {
    fn uint(&mut self) -> u32 {
        if let Some(id) = self.uint_ty {
            return id;
        }
        let id = self.ids.fresh();
        self.new_decls.push(make_inst(OP_TYPE_INT, &[id, 32, 0]));
        self.uint_ty = Some(id);
        id
    }

    fn boolean(&mut self) -> u32 {
        if let Some(id) = self.bool_ty {
            return id;
        }
        let id = self.ids.fresh();
        self.new_decls.push(make_inst(OP_TYPE_BOOL, &[id]));
        self.bool_ty = Some(id);
        id
    }

    fn uint_const(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.uint_consts.get(&value) {
            return id;
        }
        let ty = self.uint();
        let id = self.ids.fresh();
        self.new_decls
            .push(make_inst(OP_CONSTANT, &[ty, id, value]));
        self.uint_consts.insert(value, id);
        id
    }

    fn lane_index_var(&mut self) -> u32 {
        if let Some(id) = self.lane_var {
            return id;
        }
        let uint = self.uint();
        let ptr = match self.input_uint_ptr {
            Some(ptr) => ptr,
            None => {
                let ptr = self.ids.fresh();
                self.new_decls.push(make_inst(
                    OP_TYPE_POINTER,
                    &[ptr, STORAGE_CLASS_INPUT, uint],
                ));
                self.input_uint_ptr = Some(ptr);
                ptr
            }
        };
        let var = self.ids.fresh();
        self.new_decls
            .push(make_inst(OP_VARIABLE, &[ptr, var, STORAGE_CLASS_INPUT]));
        self.new_annotations.push(make_inst(
            OP_DECORATE,
            &[
                var,
                DECORATION_BUILTIN,
                BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
            ],
        ));
        self.lane_var = Some(var);
        var
    }
}

const fn is_annotation(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING
    )
}

/// `OpType*`, `OpConstant*`, `OpSpecConstant*`, `OpVariable`, `OpUndef` (declaration section).
const fn is_global_declaration(opcode: u16) -> bool {
    matches!(opcode, 1 | 19..=39 | 41..=52 | OP_VARIABLE | 322 | 5341)
}

/// Rewrite the naga-unsupported wave intrinsics that have exact equivalents into
/// naga-parseable SPIR-V:
///
/// - `OpGroupNonUniformElect` -> `lane == OpGroupNonUniformBroadcastFirst(lane)` with `lane`
///   loaded from a `SubgroupLocalInvocationId` input (added, decorated, and listed on every
///   entry point that reaches the rewrite if not already present).
/// - `OpGroupNonUniformBallotBitCount` (Reduce / InclusiveScan / ExclusiveScan) -> sum of
///   `OpBitCount` over the four mask words, ANDed with the lane mask
///   `(1 << min(max(k - 32c, 0), 32)) - 1` per word `c` for scans (`k` = lane index, `+1` for
///   inclusive). Only applied when the operand is an `OpGroupNonUniformBallot` result: SPIR-V
///   counts only bits below the subgroup size, which every lowering's ballot guarantees to be the
///   only bits set.
///
/// Returns the input words unchanged when nothing needs rewriting.
pub fn canonicalize_wave_spirv(words: &[u32]) -> Result<CanonicalizedWaveSpirv, SpirvStreamError> {
    let instructions = spirv_instructions(words)?;
    let mut result = CanonicalizedWaveSpirv {
        words: Vec::new(),
        rewritten: BTreeMap::new(),
        skipped: Vec::new(),
    };

    let needs_rewrite = instructions.iter().any(|inst| {
        matches!(
            inst_opcode(inst),
            OP_GROUP_NON_UNIFORM_ELECT | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        )
    });
    if !needs_rewrite {
        result.words = words.to_vec();
        return Ok(result);
    }

    let graph = SpirvCallGraph::build(&instructions);
    let mut decls = CanonicalDecls {
        ids: IdAllocator { next: words[3] },
        uint_ty: None,
        bool_ty: None,
        input_uint_ptr: None,
        uint_consts: HashMap::new(),
        lane_var: None,
        new_decls: Vec::new(),
        new_annotations: Vec::new(),
    };
    let mut ballot_ids = HashSet::new();
    let mut first_function = instructions.len();
    let mut last_annotation = None;
    let mut first_declaration = None;

    for (index, inst) in instructions.iter().enumerate() {
        let opcode = inst_opcode(inst);
        if first_function == instructions.len() {
            if opcode == OP_FUNCTION {
                first_function = index;
            } else if is_annotation(opcode) {
                last_annotation = Some(index);
            } else if is_global_declaration(opcode) && first_declaration.is_none() {
                first_declaration = Some(index);
            }
        }
        match opcode {
            OP_TYPE_INT if inst.len() >= 4 && inst[2] == 32 && inst[3] == 0 => {
                decls.uint_ty.get_or_insert(inst[1]);
            }
            OP_TYPE_BOOL if inst.len() >= 2 => {
                decls.bool_ty.get_or_insert(inst[1]);
            }
            OP_TYPE_POINTER
                if inst.len() >= 4
                    && inst[2] == STORAGE_CLASS_INPUT
                    && Some(inst[3]) == decls.uint_ty =>
            {
                decls.input_uint_ptr.get_or_insert(inst[1]);
            }
            OP_CONSTANT if inst.len() >= 4 && Some(inst[1]) == decls.uint_ty => {
                decls.uint_consts.entry(inst[3]).or_insert(inst[2]);
            }
            OP_DECORATE
                if inst.len() >= 4
                    && inst[2] == DECORATION_BUILTIN
                    && inst[3] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID =>
            {
                decls.lane_var.get_or_insert(inst[1]);
            }
            OP_GROUP_NON_UNIFORM_BALLOT | OP_SUBGROUP_BALLOT_KHR if inst.len() >= 3 => {
                ballot_ids.insert(inst[2]);
            }
            _ => {}
        }
    }

    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut lane_functions: BTreeSet<u32> = BTreeSet::new();
    let mut current_function = None;
    for (index, inst) in instructions.iter().enumerate() {
        match inst_opcode(inst) {
            OP_FUNCTION if inst.len() >= 3 => current_function = Some(inst[2]),
            OP_FUNCTION_END => current_function = None,
            OP_GROUP_NON_UNIFORM_ELECT if inst.len() >= 4 => {
                // [header, bool_ty, result, scope]
                let (bool_ty, result_id, scope) = (inst[1], inst[2], inst[3]);
                let uint = decls.uint();
                let lane_var = decls.lane_index_var();
                let lane = decls.ids.fresh();
                let first = decls.ids.fresh();
                replacements.insert(
                    index,
                    vec![
                        make_inst(OP_LOAD, &[uint, lane, lane_var]),
                        make_inst(
                            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                            &[uint, first, scope, lane],
                        ),
                        make_inst(OP_IEQUAL, &[bool_ty, result_id, lane, first]),
                    ],
                );
                lane_functions.extend(current_function);
                *result
                    .rewritten
                    .entry(WaveIntrinsic::IsFirstLane)
                    .or_default() += 1;
            }
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT if inst.len() >= 6 => {
                // [header, uint_ty, result, scope, group_op, ballot]
                let (result_ty, result_id, group, value) = (inst[1], inst[2], inst[4], inst[5]);
                let intrinsic = WaveIntrinsic::BallotBitCount(WaveGroupOp::from_spirv(group));
                if !ballot_ids.contains(&value) {
                    result.skipped.push(format!(
                        "{intrinsic} %{result_id}: operand %{value} is not an OpGroupNonUniformBallot result, so bits above the subgroup size cannot be ruled out"
                    ));
                    continue;
                }
                if !matches!(
                    group,
                    GROUP_OP_REDUCE | GROUP_OP_INCLUSIVE_SCAN | GROUP_OP_EXCLUSIVE_SCAN
                ) {
                    result.skipped.push(format!(
                        "{intrinsic} %{result_id}: group operation not canonicalized"
                    ));
                    continue;
                }
                if decls.uint() != result_ty {
                    result.skipped.push(format!(
                        "{intrinsic} %{result_id}: result type %{result_ty} is not the module's 32-bit unsigned integer type"
                    ));
                    continue;
                }
                let sequence = if group == GROUP_OP_REDUCE {
                    ballot_count_reduce(&mut decls, result_ty, result_id, value)
                } else {
                    lane_functions.extend(current_function);
                    ballot_count_scan(
                        &mut decls,
                        result_ty,
                        result_id,
                        value,
                        group == GROUP_OP_INCLUSIVE_SCAN,
                    )
                };
                replacements.insert(index, sequence);
                *result.rewritten.entry(intrinsic).or_default() += 1;
            }
            _ => {}
        }
    }

    // Entry points that reach a lane-index use must list the input variable in their interface.
    let mut interface_additions: HashMap<usize, u32> = HashMap::new();
    if let Some(lane_var) = decls.lane_var
        && !lane_functions.is_empty()
    {
        for ep in &graph.entry_points {
            let reaches = graph
                .reachable_from(ep.function)
                .iter()
                .any(|f| lane_functions.contains(f));
            if reaches && !ep.interface.contains(&lane_var) {
                interface_additions.insert(ep.inst_index, lane_var);
            }
        }
    }

    let annotation_index = last_annotation
        .map(|i| i + 1)
        .or(first_declaration)
        .unwrap_or(first_function);

    let mut out = Vec::with_capacity(words.len() + 64);
    out.extend_from_slice(&words[..SPIRV_HEADER_WORDS]);
    for (index, inst) in instructions.iter().enumerate() {
        if index == annotation_index {
            for annotation in &decls.new_annotations {
                out.extend_from_slice(annotation);
            }
        }
        if index == first_function {
            for decl in &decls.new_decls {
                out.extend_from_slice(decl);
            }
        }
        if let Some(&var) = interface_additions.get(&index) {
            let mut operands = inst[1..].to_vec();
            operands.push(var);
            out.extend_from_slice(&make_inst(OP_ENTRY_POINT, &operands));
        } else if let Some(sequence) = replacements.get(&index) {
            for replacement in sequence {
                out.extend_from_slice(replacement);
            }
        } else {
            out.extend_from_slice(inst);
        }
    }
    out[3] = decls.ids.next;
    result.words = out;
    Ok(result)
}

fn ballot_count_reduce(
    decls: &mut CanonicalDecls,
    uint: u32,
    result_id: u32,
    ballot: u32,
) -> Vec<Vec<u32>> {
    let mut sequence = Vec::new();
    let mut counts = Vec::with_capacity(4);
    for component in 0..4 {
        let word = decls.ids.fresh();
        let count = decls.ids.fresh();
        sequence.push(make_inst(
            OP_COMPOSITE_EXTRACT,
            &[uint, word, ballot, component],
        ));
        sequence.push(make_inst(OP_BIT_COUNT, &[uint, count, word]));
        counts.push(count);
    }
    sum_counts(decls, uint, result_id, &counts, &mut sequence);
    sequence
}

fn ballot_count_scan(
    decls: &mut CanonicalDecls,
    uint: u32,
    result_id: u32,
    ballot: u32,
    inclusive: bool,
) -> Vec<Vec<u32>> {
    let bool_ty = decls.boolean();
    let lane_var = decls.lane_index_var();
    let zero = decls.uint_const(0);
    let one = decls.uint_const(1);
    let thirty_one = decls.uint_const(31);
    let thirty_two = decls.uint_const(32);
    let all_ones = decls.uint_const(u32::MAX);

    let mut sequence = Vec::new();
    let lane = decls.ids.fresh();
    sequence.push(make_inst(OP_LOAD, &[uint, lane, lane_var]));
    // k = number of low lanes counted: lane (exclusive) or lane + 1 (inclusive).
    let k = if inclusive {
        let k = decls.ids.fresh();
        sequence.push(make_inst(OP_IADD, &[uint, k, lane, one]));
        k
    } else {
        lane
    };

    let mut counts = Vec::with_capacity(4);
    for component in 0..4u32 {
        let bits = if component == 0 {
            // For word 0 (`low_lane == 0`), `k >= 0` is always true and `k - 0 == k`.
            k
        } else {
            let low_lane = decls.uint_const(component * 32);
            let ge = decls.ids.fresh();
            let diff = decls.ids.fresh();
            let bits = decls.ids.fresh();
            sequence.push(make_inst(
                OP_UGREATER_THAN_EQUAL,
                &[bool_ty, ge, k, low_lane],
            ));
            sequence.push(make_inst(OP_ISUB, &[uint, diff, k, low_lane]));
            sequence.push(make_inst(OP_SELECT, &[uint, bits, ge, diff, zero]));
            bits
        };
        let full = decls.ids.fresh();
        let shift_bits = decls.ids.fresh();
        let shifted = decls.ids.fresh();
        let partial = decls.ids.fresh();
        let mask = decls.ids.fresh();
        let word = decls.ids.fresh();
        let masked = decls.ids.fresh();
        let count = decls.ids.fresh();
        // bits = clamp(k - 32c, 0, ..); mask = bits >= 32 ? ~0 : (1 << (bits & 31)) - 1
        // Masking shift_bits to 0..=31 avoids SPIR-V/WGSL out-of-range shift UB when bits >= 32.
        sequence.push(make_inst(
            OP_UGREATER_THAN_EQUAL,
            &[bool_ty, full, bits, thirty_two],
        ));
        sequence.push(make_inst(
            OP_BITWISE_AND,
            &[uint, shift_bits, bits, thirty_one],
        ));
        sequence.push(make_inst(
            OP_SHIFT_LEFT_LOGICAL,
            &[uint, shifted, one, shift_bits],
        ));
        sequence.push(make_inst(OP_ISUB, &[uint, partial, shifted, one]));
        sequence.push(make_inst(OP_SELECT, &[uint, mask, full, all_ones, partial]));
        sequence.push(make_inst(
            OP_COMPOSITE_EXTRACT,
            &[uint, word, ballot, component],
        ));
        sequence.push(make_inst(OP_BITWISE_AND, &[uint, masked, word, mask]));
        sequence.push(make_inst(OP_BIT_COUNT, &[uint, count, masked]));
        counts.push(count);
    }
    sum_counts(decls, uint, result_id, &counts, &mut sequence);
    sequence
}

fn sum_counts(
    decls: &mut CanonicalDecls,
    uint: u32,
    result_id: u32,
    counts: &[u32],
    sequence: &mut Vec<Vec<u32>>,
) {
    let mut acc = counts[0];
    for (index, &count) in counts.iter().enumerate().skip(1) {
        let id = if index + 1 == counts.len() {
            result_id
        } else {
            decls.ids.fresh()
        };
        sequence.push(make_inst(OP_IADD, &[uint, id, acc, count]));
        acc = id;
    }
}
