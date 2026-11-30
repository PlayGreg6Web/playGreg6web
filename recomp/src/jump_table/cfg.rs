//! CFG dominator-aware jump-table resolution and all-paths clobber verification.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::OnceLock;

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, OpAccess, Register,
};

use crate::cfg::{BasicBlock, Edge, Function, JumpTable, Terminator};
use crate::code_image::CodeImage;

use super::resolve::resolve_in;
use super::types::{Step, is_win64_nonvolatile};

/// Maximum number of dominating blocks synthesized into a CFG-aware jump-table trace.
const MAX_CFG_DOM_BLOCKS: usize = 64;

/// Maximum number of intra-function blocks explored when building a local dominator subgraph for
/// [`resolve_in_subgraph`].
const MAX_CFG_DOM_SUBGRAPH: usize = 512;

/// Resolve the indirect jump at the end of `jmp_block` directly from discovery's global block map
/// by extracting the bounded intra-function CFG reachable from `owner` and running
/// [`resolve_in_cfg`]. Cuts the dominator chain at any block in `resume_targets` or `return_sites`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_in_subgraph(
    image: &CodeImage<'_>,
    blocks: &BTreeMap<u64, BasicBlock>,
    entries: &BTreeSet<u64>,
    resume_targets: &BTreeSet<u64>,
    return_sites: &BTreeSet<u64>,
    owner: u64,
    jmp_block: u64,
    leaf: Option<(u64, u64)>,
) -> Option<JumpTable> {
    if !blocks.contains_key(&owner) || !blocks.contains_key(&jmp_block) {
        return None;
    }
    let mut sub_blocks: BTreeMap<u64, BasicBlock> = BTreeMap::new();
    let mut queue = VecDeque::new();
    queue.push_back(owner);
    while let Some(va) = queue.pop_front() {
        if sub_blocks.contains_key(&va) {
            continue;
        }
        if sub_blocks.len() >= MAX_CFG_DOM_SUBGRAPH {
            return None;
        }
        let Some(block) = blocks.get(&va) else {
            continue;
        };
        let mut cloned = block.clone();
        for edge in &mut cloned.successors {
            if let Some(target) = edge.intra_target() {
                if target != owner && entries.contains(&target) {
                    *edge = Edge::TailCall(target);
                } else if !sub_blocks.contains_key(&target) {
                    queue.push_back(target);
                }
            }
        }
        sub_blocks.insert(va, cloned);
    }
    if !sub_blocks.contains_key(&jmp_block) {
        return None;
    }
    let sub_resumes: BTreeSet<u64> = if resume_targets.is_empty() && return_sites.is_empty() {
        BTreeSet::new()
    } else {
        sub_blocks
            .keys()
            .copied()
            .filter(|va| resume_targets.contains(va) || return_sites.contains(va))
            .collect()
    };
    let func = Function {
        entry: owner,
        blocks: sub_blocks,
        callees: BTreeSet::new(),
        resume_targets: sub_resumes,
    };
    resolve_in_cfg(image, &func, jmp_block, leaf)
}

/// Resolve the indirect jump at the end of `jmp_block` using CFG dominance and all-paths clobber
/// verification, allowing multi-predecessor / diamond CFGs where the switch range check dominates
/// `jmp_block` and holds along every path into it without any intervening arm clobbering the
/// guarded index or table base.
pub(crate) fn resolve_in_cfg(
    image: &CodeImage<'_>,
    func: &Function,
    jmp_block: u64,
    leaf: Option<(u64, u64)>,
) -> Option<JumpTable> {
    let jmp_bb = func.blocks.get(&jmp_block)?;
    if jmp_bb.terminator != Terminator::IndirectJump {
        return None;
    }
    let last_jmp = jmp_bb.instructions.last()?;
    if last_jmp.is_invalid() || last_jmp.flow_control() != FlowControl::IndirectBranch {
        return None;
    }
    if !func.blocks.contains_key(&func.entry) {
        return None;
    }

    let crate::cfg::DominatorInfo { rpo, idoms, preds } = func.compute_dominators_with_rpo();
    let dom_chain = if jmp_block == func.entry {
        vec![func.entry]
    } else {
        if !idoms.contains_key(&jmp_block) {
            return None;
        }
        let mut chain = Vec::new();
        let mut cur = jmp_block;
        let mut steps = 0usize;
        loop {
            chain.push(cur);
            if cur == func.entry {
                break;
            }
            let &parent = idoms.get(&cur)?;
            if parent == cur || steps >= idoms.len() {
                return None;
            }
            cur = parent;
            steps += 1;
        }
        chain.reverse();
        chain
    };
    if dom_chain.is_empty() {
        return None;
    }
    let reachable: HashSet<u64> = rpo.into_iter().collect();

    // Limit the dominating chain length and cut at any resume target (EH / longjmp can enter a
    // resume target directly, bypassing dominating guards above it).
    let mut start_idx = dom_chain.len().saturating_sub(MAX_CFG_DOM_BLOCKS);
    let mut between_per_gap: Vec<HashSet<u64>> = Vec::with_capacity(dom_chain.len());
    for i in 0..dom_chain.len().saturating_sub(1) {
        let dom = dom_chain[i];
        let next = dom_chain[i + 1];
        let between = blocks_between(dom, next, &preds, &reachable);
        if i >= start_idx
            && (func.resume_targets.contains(&next)
                || between.iter().any(|b| func.resume_targets.contains(b)))
        {
            start_idx = i + 1;
        }
        between_per_gap.push(between);
    }

    let mut info = InstructionInfoFactory::new();
    let mut owned: Vec<(Instruction, Option<bool>)> = Vec::new();
    for i in start_idx..dom_chain.len() {
        let va = dom_chain[i];
        let block = func.blocks.get(&va)?;
        let is_last_dom = i + 1 == dom_chain.len();
        let taken = if is_last_dom {
            None
        } else {
            branch_direction(block, dom_chain[i + 1], &between_per_gap[i], func)
        };
        let last_instr = block.instructions.len().saturating_sub(1);
        for (idx, &instr) in block.instructions.iter().enumerate() {
            owned.push((instr, if idx == last_instr { taken } else { None }));
        }
        if !is_last_dom && !between_per_gap[i].is_empty() {
            collect_clobber_barriers(func, &between_per_gap[i], &mut info, &mut owned);
        }
    }

    let trace: Vec<Step<'_>> = owned
        .iter()
        .map(|(instr, taken)| Step {
            instr,
            taken: *taken,
        })
        .collect();
    resolve_in(image, &trace, leaf)
}

/// All reachable blocks that can execute strictly between the last execution of `dom` and an
/// execution of `target` (where `dom` dominates `target`). Includes `target` itself iff `target`
/// can loop back to itself without passing through `dom`.
fn blocks_between(
    dom: u64,
    target: u64,
    preds: &BTreeMap<u64, Vec<u64>>,
    reachable: &HashSet<u64>,
) -> HashSet<u64> {
    let mut between = HashSet::new();
    let mut queue = VecDeque::new();
    if let Some(target_preds) = preds.get(&target) {
        for &p in target_preds {
            if p != dom && reachable.contains(&p) && between.insert(p) {
                queue.push_back(p);
            }
        }
    }
    while let Some(u) = queue.pop_front() {
        if let Some(u_preds) = preds.get(&u) {
            for &p in u_preds {
                if p != dom && reachable.contains(&p) && between.insert(p) {
                    queue.push_back(p);
                }
            }
        }
    }
    between
}

/// Whether every intra-function path from `dom_block` to `target` takes the same direction out of
/// `dom_block`'s conditional branch (`Some(true)` = taken, `Some(false)` = fallthrough, `None` =
/// both directions can reach `target` or `dom_block` is not a conditional branch).
fn branch_direction(
    dom_block: &BasicBlock,
    target: u64,
    between: &HashSet<u64>,
    func: &Function,
) -> Option<bool> {
    if dom_block.terminator != Terminator::Branch {
        return None;
    }
    let mut taken_reaches = false;
    let mut fall_reaches = false;
    for &edge in &dom_block.successors {
        match edge {
            Edge::Taken(t) => {
                if t == target || between.contains(&t) || !func.blocks.contains_key(&t) {
                    taken_reaches = true;
                }
            }
            Edge::Fallthrough(f) => {
                if f == target || between.contains(&f) || !func.blocks.contains_key(&f) {
                    fall_reaches = true;
                }
            }
            Edge::TailCall(_) => {}
            _ => return None,
        }
    }
    match (taken_reaches, fall_reaches) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// All 16 64-bit general-purpose registers in deterministic order (`reg.number() == 0..16`).
const ALL_GPR64: [Register; 16] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::RSP,
    Register::RBP,
    Register::RSI,
    Register::RDI,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
    Register::R12,
    Register::R13,
    Register::R14,
    Register::R15,
];

/// Bitmask of Win64 volatile GPR64 registers (clobbered across calls).
const WIN64_VOLATILE_MASK: u16 =
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);

struct BarrierInstrs {
    not_gpr: [Option<Instruction>; 16],
    mem: Option<Instruction>,
    flags: Option<Instruction>,
}

fn barrier_instrs() -> &'static BarrierInstrs {
    static CACHE: OnceLock<BarrierInstrs> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut not_gpr = [None; 16];
        for (i, reg) in ALL_GPR64.into_iter().enumerate() {
            debug_assert_eq!(reg.number(), i);
            debug_assert_eq!(
                !is_win64_nonvolatile(reg),
                (WIN64_VOLATILE_MASK & (1 << i)) != 0
            );
            let num = i as u8;
            let rex = 0x48 | ((num >> 3) & 1);
            let modrm = 0xd0 | (num & 7);
            let bytes = [rex, 0xf7, modrm];
            let instr = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE).decode();
            if !instr.is_invalid() {
                not_gpr[i] = Some(instr);
            }
        }
        // `mov byte ptr [rsp], 0`: writes memory without modifying any GPR or rflags.
        const MEM_BARRIER: [u8; 4] = [0xc6, 0x04, 0x24, 0x00];
        let mem_instr = Decoder::with_ip(64, &MEM_BARRIER, 0, DecoderOptions::NONE).decode();
        // `stc`: modifies rflags without modifying any GPR or memory.
        const FLAGS_BARRIER: [u8; 1] = [0xf9];
        let flags_instr = Decoder::with_ip(64, &FLAGS_BARRIER, 0, DecoderOptions::NONE).decode();
        BarrierInstrs {
            not_gpr,
            mem: (!mem_instr.is_invalid()).then_some(mem_instr),
            flags: (!flags_instr.is_invalid()).then_some(flags_instr),
        }
    })
}

/// Synthesize opaque clobber-barrier instructions for every GPR, memory write, and flag
/// modification performed by any block in `between`, so the backward slicer rejects any value,
/// table base, or guard that ANY intervening path could clobber.
fn collect_clobber_barriers(
    func: &Function,
    between: &HashSet<u64>,
    info: &mut InstructionInfoFactory,
    out: &mut Vec<(Instruction, Option<bool>)>,
) {
    let mut clobbered_mask: u16 = 0;
    let mut clobbers_memory = false;
    let mut clobbers_flags = false;

    for &va in between {
        let Some(block) = func.blocks.get(&va) else {
            clobbered_mask = u16::MAX;
            clobbers_memory = true;
            clobbers_flags = true;
            break;
        };
        if block.terminator == Terminator::Invalid {
            clobbered_mask = u16::MAX;
            clobbers_memory = true;
            clobbers_flags = true;
            break;
        }
        for instr in &block.instructions {
            if matches!(
                instr.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                clobbered_mask |= WIN64_VOLATILE_MASK;
                clobbers_memory = true;
                clobbers_flags = true;
                continue;
            }
            let ii = info.info(instr);
            for used in ii.used_registers() {
                if matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) {
                    let full = used.register().full_register();
                    if full.is_gpr64() {
                        clobbered_mask |= 1u16 << full.number();
                    }
                }
            }
            if !clobbers_memory
                && ii.used_memory().iter().any(|m| {
                    matches!(
                        m.access(),
                        OpAccess::Write
                            | OpAccess::CondWrite
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    )
                })
            {
                clobbers_memory = true;
            }
            if instr.rflags_modified() != 0 {
                clobbers_flags = true;
            }
        }
    }

    let cache = barrier_instrs();
    let mut mask = clobbered_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if let Some(instr) = cache.not_gpr[idx] {
            out.push((instr, None));
        }
    }
    if clobbers_memory && let Some(instr) = cache.mem {
        out.push((instr, None));
    }
    if clobbers_flags && let Some(instr) = cache.flags {
        out.push((instr, None));
    }
}
