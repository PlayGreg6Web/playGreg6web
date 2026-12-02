//! Per-function translation of decoded x86-64 instructions into LLVM IR text.
//!
//! See the parent module for the state, memory, call and flag model. Every instruction is lifted
//! into the function body inside a checkpoint: if any part of it turns out to be unsupported, the
//! partial output is rolled back and replaced by an `__playgta6_unimplemented` trap.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{FlowControl, Instruction, OpKind, Register, RflagsBits};

use super::{
    HELPER_DIVIDE_ERROR, HELPER_TRAP, HELPER_UNIMPLEMENTED, LiftError, LiftOptions, MemoryModel,
    Support, UnsupportedInstruction,
};
use crate::cfg::{self, Terminator};

#[path = "../simd/mod.rs"]
pub(super) mod simd;

// Integer instruction families beyond the core set (child modules so they can use the private
// lifter primitives; the files live next to this directory).
#[path = "../atomics.rs"]
mod atomics;
#[path = "../bit_ops.rs"]
mod bit_ops;
#[path = "../flag_liveness.rs"]
pub(super) mod flag_liveness;
#[path = "../integer.rs"]
mod integer;
#[path = "../memory_access.rs"]
mod memory_access;
#[path = "../string_ops.rs"]
mod string_ops;
#[path = "../unwind.rs"]
mod unwind;

mod alu;
mod bursts;
mod control_flow;
mod dataflow;
mod dispatch;
mod driver;
mod flags;
mod ir_postpass;
mod mul_div;
mod ssa;
mod state_regs;

use self::ssa::SsaInfo;
use flag_liveness::{FlagMask, FlagSummaries, StateMask};

pub(super) use self::dataflow::{GprFact, gpr_rw_masks};
pub(super) use self::driver::lift;
pub(super) use self::flags::FlagSource;
pub(super) use self::mul_div::{SDIV128_IR, UDIV128_IR, UMUL128_IR};
pub(super) use atomics::CMPXCHG16B_IR;
pub(super) use bit_ops::{PDEP_IR, PEXT_IR};
pub(super) use integer::{CRC32C_IR, crc32c_wide_ir};

const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const RSP: usize = 4;
const RBP: usize = 5;

/// Maximum x86 instruction count for a tiny internal true-leaf function to receive the LLVM
/// `alwaysinline` function attribute (R65b).
const TINY_LEAF_MAX_INSNS: usize = 10;

/// Arithmetic flags in guest-state order (`STATE_FLAGS_OFFSET + index`).
#[derive(Debug, Clone, Copy)]
enum Flag {
    Cf = 0,
    Pf = 1,
    Af = 2,
    Zf = 3,
    Sf = 4,
    Of = 5,
}

const FLAGS: [Flag; 6] = [Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of];

impl Flag {
    fn slot(self) -> &'static str {
        match self {
            Flag::Cf => "%cf",
            Flag::Pf => "%pf",
            Flag::Af => "%af",
            Flag::Zf => "%zf",
            Flag::Sf => "%sf",
            Flag::Of => "%of",
        }
    }

    fn rflags_bit(self) -> u32 {
        match self {
            Flag::Cf => RflagsBits::CF,
            Flag::Pf => RflagsBits::PF,
            Flag::Af => RflagsBits::AF,
            Flag::Zf => RflagsBits::ZF,
            Flag::Sf => RflagsBits::SF,
            Flag::Of => RflagsBits::OF,
        }
    }
}

/// Kind of cold noreturn runtime trap routed through a function's shared `cold_trap` sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColdTrapKind {
    Trap,
    Unimplemented,
    DivideError,
}

impl ColdTrapKind {
    fn helper(self) -> &'static str {
        match self {
            Self::Trap => HELPER_TRAP,
            Self::Unimplemented => HELPER_UNIMPLEMENTED,
            Self::DivideError => HELPER_DIVIDE_ERROR,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Trap => 0,
            Self::Unimplemented => 1,
            Self::DivideError => 2,
        }
    }
}

/// Why a single instruction could not be lifted.
enum InsnError {
    /// Replace the instruction with an `__playgta6_unimplemented` trap.
    Unsupported(String),
    /// The whole function is malformed.
    Cfg(LiftError),
}

impl From<LiftError> for InsnError {
    fn from(err: LiftError) -> Self {
        InsnError::Cfg(err)
    }
}

type R<T> = Result<T, InsnError>;

fn unsupported<T>(reason: impl Into<String>) -> R<T> {
    Err(InsnError::Unsupported(reason.into()))
}

/// A general purpose register reference: `(gpr index, width in bits)` or a legacy high-byte reg.
enum RegRef {
    Low(usize, u32),
    High8(usize),
}

#[derive(Clone, Copy)]
enum Alu {
    Add,
    Adc,
    Sub,
    Sbb,
    Cmp,
    And,
    Or,
    Xor,
    Test,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

fn ty(bits: u32) -> String {
    format!("i{bits}")
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// An integer literal of width `bits`, printed as a signed decimal so it is valid for any width.
fn imm(value: u64, bits: u32) -> String {
    if bits >= 64 {
        return (value as i64).to_string();
    }
    let v = value & mask(bits);
    let signed = if v >> (bits - 1) & 1 == 1 {
        (v | !mask(bits)) as i64
    } else {
        v as i64
    };
    signed.to_string()
}

fn parse_int_ty(ty_s: &str) -> Option<u32> {
    ty_s.strip_prefix('i')?
        .parse::<u32>()
        .ok()
        .filter(|&b| (1..=64).contains(&b))
}

fn parse_const(s: &str, bits: u32) -> Option<u64> {
    if bits == 1 {
        return match s {
            "true" | "1" | "-1" => Some(1),
            "false" | "0" => Some(0),
            _ => None,
        };
    }
    let raw = if let Ok(v) = s.parse::<i64>() {
        v as u64
    } else if let Ok(v) = s.parse::<u64>() {
        v
    } else {
        return None;
    };
    Some(raw & mask(bits))
}

fn format_const(value: u64, bits: u32) -> String {
    if bits == 1 {
        if value & 1 != 0 { "true" } else { "false" }.to_string()
    } else {
        imm(value, bits)
    }
}

fn contiguous_low_mask_bits(m: u64, bits: u32) -> Option<u32> {
    if m != 0 && (m & m.wrapping_add(1)) == 0 {
        let k = m.trailing_ones();
        (k < bits).then_some(k)
    } else {
        None
    }
}

fn block_label(va: u64) -> String {
    format!("bb_{va:X}")
}

fn exit_label(va: u64) -> String {
    format!("ext_{va:X}")
}

fn reg_ref(reg: Register) -> R<RegRef> {
    if !reg.is_gpr() {
        return unsupported(format!(
            "register {reg:?} is not a general purpose register"
        ));
    }
    let full = reg.full_register();
    if !full.is_gpr64() {
        return unsupported(format!("register {reg:?} has no 64-bit parent"));
    }
    let idx = full.number();
    Ok(match reg {
        Register::AH | Register::CH | Register::DH | Register::BH => RegRef::High8(idx),
        _ => RegRef::Low(idx, (reg.size() * 8) as u32),
    })
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// Terminators whose last instruction is the control transfer itself (lowered from the edges).
fn ends_in_transfer(terminator: Terminator) -> bool {
    matches!(
        terminator,
        Terminator::Branch
            | Terminator::Jump
            | Terminator::IndirectJump
            | Terminator::Return
            | Terminator::Trap
    )
}

/// Instructions that may only appear as the last instruction of a block.
fn is_control_transfer(ins: &Instruction) -> bool {
    matches!(
        ins.flow_control(),
        FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Return
    )
}

fn sign_extend_u64(val: u64, from_bits: u32) -> u64 {
    if from_bits >= 64 {
        return val;
    }
    let shift = 64 - from_bits;
    (((val << shift) as i64) >> shift) as u64
}

struct FunctionLifter<'a> {
    func: &'a cfg::Function,
    /// GPRs the function touches; only these get an alloca and are synced with the state.
    regs: [bool; 16],
    /// Arithmetic flags the function reads or writes; untouched flags stay in `%state`.
    flags: [bool; 6],
    /// Registers (GPR/XMM/YMMH) this function's own instructions may write; read-only registers
    /// skip redundant write-backs in `sync_out_parts`.
    written_state: StateMask,
    /// Arithmetic flags this function's own instructions may write; read-only flags skip
    /// redundant write-backs in `sync_out_parts`.
    written_flags: FlagMask,
    /// Vector registers the function touches (an `alloca <2 x i64>` per XMM register and per
    /// YMM upper half, synced like the GPRs) and the SIMD lifter's per-instruction state.
    simd: simd::Regs,
    /// Sites of direct calls into unmapped or non-executable memory (lifted as traps).
    faulting_calls: BTreeSet<u64>,
    body: String,
    /// Label of the LLVM basic block currently being emitted (used for phi predecessors).
    pub(super) current_block: String,
    tmp: u32,
    label: u32,
    /// Targets of edges that leave the function (become tail calls).
    exits: Vec<u64>,
    callees: Vec<u64>,
    support: BTreeSet<Support>,
    unsupported: Vec<UnsupportedInstruction>,
    /// Effective address (with segment base) of the current instruction's memory operand.
    ea: Option<String>,
    /// Guest -> host address translation (`memory_access.rs`).
    memory: MemoryModel,
    /// Code generation choices besides the memory model.
    options: LiftOptions,
    /// Inline-cache site words allocated so far ([`crate::lift::ic_site_symbol`]).
    ic_sites: u32,
    /// SSA values known to be stack-pointer-relative guest addresses -> proven displacement
    /// bound from `rsp` / `entry_rsp` (table models with `stack_flat` only).
    stack_values: BTreeMap<String, memory_access::StackDisp>,
    /// R58/R71: cached dynamic window translations (up to 4 entries) for same-address RMW /
    /// repeated accesses within the same basic block (cleared at block boundaries and
    /// calls/atomics/fences).
    window_load_cache: Vec<memory_access::CachedWindowAddr>,
    /// Cached `(addr, inside, rel)` from pre-branch `window_test` calls within the same basic
    /// block, avoiding duplicate `sub` + `icmp ult` range checks on RMW / repeated accesses.
    window_test_cache: Vec<(String, String, String)>,
    /// Intra-block cache of dominating `@__playgta6_window_table` / `@__playgta6_page_table`
    /// slot deltas (cleared on block boundaries, calls, atomics, fences, and helpers).
    slot_delta_cache: Vec<memory_access::CachedSlotDelta>,
    /// Intra-block cache of `WindowCheck::Select` slot translations and dirty-mark coverage.
    window_select_cache: Vec<memory_access::CachedSelectDelta>,
    /// Intra-block cache of dynamic `PageTable` translations (survives internal straddle joins).
    page_addr_cache: Vec<memory_access::CachedPageAddr>,
    /// R58: active fast-path translation override for a coalesced same-base window burst.
    burst_override: Option<memory_access::BurstOverride>,
    /// Recent plain guest loads/stores in the current LLVM block, for forwarding to later loads of
    /// the same address (and narrow little-endian integer prefixes) across provably disjoint stores.
    mem_cache: Vec<memory_access::LastAccess>,
    /// SSA value holding `@__playgta6_guest_base`, loaded once in `entry:` when needed.
    pub(super) guest_base: Option<String>,
    /// Incoming edges `(kind, va, pred_block)` into this function's shared `cold_trap` sink.
    cold_traps: Vec<(ColdTrapKind, u64, String)>,
    /// True when the function has >1 `ret` blocks and shares a single `ret_epilog` sync-out.
    share_ret: bool,
    /// True once at least one `ret` branched to `ret_epilog`.
    has_shared_ret: bool,
    /// Calls followed by a resume-protocol check (see `unwind`).
    unwind_sites: u32,
    /// Pointers into `%state` the function uses (name -> `getelementptr` text). Each is defined
    /// once at the top of `entry:` (which dominates every block) instead of per use.
    state_ptrs: BTreeMap<String, String>,
    /// Flags each known direct callee may observe on entry and the state it may touch
    /// (`flag_liveness`); without it every call and tail jump stores every tracked flag and
    /// register and every call reloads them.
    flag_summaries: Option<&'a FlagSummaries>,
    /// Flags live at the exit of each basic block (`flag_liveness::block_live_out`), before the
    /// block's own instructions or `Branch` terminator are accounted for.
    block_live_out: BTreeMap<u64, FlagMask>,
    /// Per-instruction dead flags mask (0 outside modelled instructions):
    /// these flags are neither computed nor stored.
    dead_flags: FlagMask,
    /// Pending `FlagSource` captured right before a carry-consuming instruction (`sbb`/`adc`/
    /// `adcx`/`cmc`) invalidates `known.flag_source`, enabling direct carry-flag fusion.
    carry_source: Option<FlagSource>,
    /// Load forwarding: the value each GPR, flag, and vector alloca holds, as far as it is known
    /// in the current LLVM basic block (the last value stored or loaded there). The allocas are
    /// private to the function and never escape, so a later load in the same block reads exactly
    /// that value; every store is still emitted. Cleared at each new block (see [`Self::start_block`]).
    known: Known,
    /// R71: per-GPR cross-block proven entry facts (`StackOffset`/`StackFrame`/`Const`) for the
    /// current block, cleared individually on writes/reloads so `load_gpr` and `lift_window_burst`
    /// preserve stack-pointer provenance across loops and diamond joins.
    pub(super) block_entry_facts: [GprFact; 16],
    /// [`Self::known`] at each branch emitted so far into a block of this function, as
    /// `(target, known)`: a block whose only predecessor is such an edge starts with it.
    edge_known: Vec<(u64, Known)>,
    /// Local value numbering: pure definitions already emitted in the current dominating region,
    /// by right-hand side. Cleared whenever a block starts or lifting rolls back.
    cse: BTreeMap<String, String>,
    /// Local affine value numbering: `(canonical_base, offset) -> %tN` for 64-bit `add`/`sub`
    /// by constant in the current dominating region. Cleared alongside [`Self::cse`].
    affine_cse: BTreeMap<(String, i64), String>,
    /// Immutable SSA metadata indexed by `%tN` number (`ssa_info.len() == tmp as usize`).
    ssa_info: Vec<SsaInfo>,
}

/// See [`FunctionLifter::known`].
#[derive(Clone, Default)]
struct Known {
    gprs: [Option<String>; 16],
    flags: [Option<String>; 6],
    xmms: [Option<String>; 16],
    ymmhs: [Option<String>; 16],
    fs_base: Option<String>,
    gs_base: Option<String>,
    flag_source: Option<FlagSource>,
    /// Tracks `(rdx64_ssa, rax64_ssa, bits)` immediately after `cdq` (32) or `cqo` (64) so a
    /// subsequent `idiv` lowers to native `sdiv`/`srem i32`/`i64` instead of widening/`sdiv128`.
    sign_ext_rdx: Option<(String, String, u32)>,
    /// Bitmask of unread upper YMM halves (`!self.simd.ymmh[i]`) whose `%state.ymmh{i}` slot is
    /// already known to hold `zeroinitializer` along the current dominating path (including across
    /// single-predecessor EBB edges via `edge_known`).
    ymmh_zeroed: u16,
}

struct Checkpoint {
    body: usize,
    current_block: String,
    exits: usize,
    callees: usize,
    cold_traps: usize,
    has_shared_ret: bool,
    support: BTreeSet<Support>,
    known: Known,
    block_entry_facts: [GprFact; 16],
    edge_known: usize,
    window_load_cache: Vec<memory_access::CachedWindowAddr>,
    window_test_cache: Vec<(String, String, String)>,
    slot_delta_cache: Vec<memory_access::CachedSlotDelta>,
    window_select_cache: Vec<memory_access::CachedSelectDelta>,
    page_addr_cache: Vec<memory_access::CachedPageAddr>,
}
