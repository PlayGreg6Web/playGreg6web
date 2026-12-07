//! Per-instruction flag and guest-state effect models used by [`super::FlagSummaries`],
//! intra-block/EBB flag fusion, and entry/exit liveness.

use iced_x86::{Code, Instruction, InstructionInfo, Mnemonic, OpAccess, OpKind, Register};

use super::super::{FLAGS, is_immediate, simd};
use super::{
    ALL_FLAGS, ALL_XMM_STATE, ALL_YMMH_STATE, FlagMask, OTHER_STATE, ProducerKind, StateMask,
    xmm_state_bit, ymmh_state_bit,
};

/// Supported 64-bit string instruction families (matching `recomp/src/lift/string_ops.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StringOpKind {
    Movs,
    Stos,
    Lods,
    Cmps,
    Scas,
}

/// Classifies a supported non-trapping 64-bit string instruction as `(kind, bits, has_rep)`.
/// Rejects 32-bit address-size (`ESI`/`EDI`), `ins`/`outs`, locked forms, and reserved repeat
/// prefixes (`repne` on `movs`/`stos`/`lods`), matching `string_ops::string_instruction`.
pub(super) fn classify_supported_string_op(ins: &Instruction) -> Option<(StringOpKind, u32, bool)> {
    use Code as C;
    use StringOpKind as S;
    if ins.has_lock_prefix() || !ins.is_string_instruction() {
        return None;
    }
    let (op, bits) = match ins.code() {
        C::Movsb_m8_m8 => (S::Movs, 8),
        C::Movsw_m16_m16 => (S::Movs, 16),
        C::Movsd_m32_m32 => (S::Movs, 32),
        C::Movsq_m64_m64 => (S::Movs, 64),
        C::Stosb_m8_AL => (S::Stos, 8),
        C::Stosw_m16_AX => (S::Stos, 16),
        C::Stosd_m32_EAX => (S::Stos, 32),
        C::Stosq_m64_RAX => (S::Stos, 64),
        C::Lodsb_AL_m8 => (S::Lods, 8),
        C::Lodsw_AX_m16 => (S::Lods, 16),
        C::Lodsd_EAX_m32 => (S::Lods, 32),
        C::Lodsq_RAX_m64 => (S::Lods, 64),
        C::Cmpsb_m8_m8 => (S::Cmps, 8),
        C::Cmpsw_m16_m16 => (S::Cmps, 16),
        C::Cmpsd_m32_m32 => (S::Cmps, 32),
        C::Cmpsq_m64_m64 => (S::Cmps, 64),
        C::Scasb_AL_m8 => (S::Scas, 8),
        C::Scasw_AX_m16 => (S::Scas, 16),
        C::Scasd_EAX_m32 => (S::Scas, 32),
        C::Scasq_RAX_m64 => (S::Scas, 64),
        _ => return None,
    };
    for i in 0..ins.op_count() {
        if !matches!(
            ins.op_kind(i),
            OpKind::Register | OpKind::MemorySegRSI | OpKind::MemoryESRDI
        ) {
            return None;
        }
    }
    let compares = matches!(op, S::Cmps | S::Scas);
    let has_rep = match (ins.has_repe_prefix(), ins.has_repne_prefix()) {
        (false, false) => false,
        (true, false) => true,
        (false, true) if compares => true,
        _ => return None,
    };
    Some((op, bits, has_rep))
}

pub(super) fn is_setcc(m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Seto
            | M::Setno
            | M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg
    )
}

pub(super) fn is_cmovcc(m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Cmovo
            | M::Cmovno
            | M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg
    )
}

pub(super) fn same_reg_operands(ins: &Instruction) -> bool {
    ins.op_count() >= 2
        && ins.op_kind(0) == OpKind::Register
        && ins.op_kind(1) == OpKind::Register
        && ins.op_register(0) == ins.op_register(1)
}

pub(super) fn producer_kind(ins: &Instruction) -> Option<ProducerKind> {
    use Mnemonic as M;
    flag_effect(ins)?;
    if ins.is_string_instruction() {
        return None;
    }
    match ins.mnemonic() {
        M::Cmp | M::Sub => {
            if same_reg_operands(ins) {
                Some(ProducerKind::AllCcs)
            } else {
                Some(ProducerKind::Compare {
                    has_of: is_immediate(ins.op_kind(1)),
                })
            }
        }
        M::Neg => Some(ProducerKind::Compare { has_of: true }),
        M::Xor => {
            if same_reg_operands(ins) {
                Some(ProducerKind::AllCcs)
            } else {
                Some(ProducerKind::NonParityAll)
            }
        }
        M::Sbb => {
            if same_reg_operands(ins) {
                Some(ProducerKind::AllCcs)
            } else {
                Some(ProducerKind::ResultZeroSign)
            }
        }
        M::Test | M::And | M::Or | M::Andn | M::Blsi | M::Blsr | M::Blsmsk | M::Bzhi => {
            Some(ProducerKind::NonParityAll)
        }
        M::Add => {
            if is_immediate(ins.op_kind(1)) {
                Some(ProducerKind::NonParityAll)
            } else {
                Some(ProducerKind::AddOrShiftImm)
            }
        }
        M::Adc => Some(ProducerKind::ResultZeroSign),
        M::Rol | M::Ror | M::Rcl | M::Rcr => {
            let bits = operand_bits(ins)?;
            let count_mask = if bits == 64 { 63 } else { 31 };
            if is_immediate(ins.op_kind(1))
                && ins
                    .try_immediate(1)
                    .ok()
                    .is_some_and(|v| (v & count_mask) != 0)
            {
                Some(ProducerKind::CarryOnly)
            } else {
                None
            }
        }
        M::Shl | M::Sal | M::Shr | M::Sar => {
            let bits = operand_bits(ins)?;
            let count_mask = if bits == 64 { 63 } else { 31 };
            if is_immediate(ins.op_kind(1))
                && let Ok(v) = ins.try_immediate(1)
            {
                let c = v & count_mask;
                if c == 0 {
                    None
                } else if ins.mnemonic() == M::Sar {
                    Some(ProducerKind::SarImm {
                        has_cf: c < u64::from(bits),
                    })
                } else if c < u64::from(bits) {
                    Some(ProducerKind::AddOrShiftImm)
                } else {
                    Some(ProducerKind::ResultZeroSign)
                }
            } else {
                None
            }
        }
        M::Shld | M::Shrd => {
            let bits = operand_bits(ins)?;
            let count_mask = if bits == 64 { 63 } else { 31 };
            if is_immediate(ins.op_kind(2))
                && let Ok(v) = ins.try_immediate(2)
            {
                let c = v & count_mask;
                if c == 0 {
                    None
                } else if bits >= 32 && c < u64::from(bits) {
                    Some(ProducerKind::AddOrShiftImm)
                } else {
                    Some(ProducerKind::ResultZeroSign)
                }
            } else {
                None
            }
        }
        M::Dec | M::Inc => Some(ProducerKind::IncDec),
        M::Xadd => Some(ProducerKind::AddOrShiftImm),
        M::Cmpxchg => Some(ProducerKind::Compare { has_of: false }),
        M::Cmpxchg8b => Some(ProducerKind::ZeroOnly),
        M::Bsf | M::Bsr | M::Bextr => Some(ProducerKind::ZeroOnly),
        M::Popcnt => Some(ProducerKind::AllCcs),
        M::Tzcnt => Some(ProducerKind::BitCount { is_lzcnt: false }),
        M::Lzcnt => Some(ProducerKind::BitCount { is_lzcnt: true }),
        M::Bt | M::Bts | M::Btr | M::Btc | M::Clc | M::Stc | M::Cmc => {
            Some(ProducerKind::CarryOnly)
        }
        M::Comiss
        | M::Vcomiss
        | M::Ucomiss
        | M::Vucomiss
        | M::Comisd
        | M::Vcomisd
        | M::Ucomisd
        | M::Vucomisd
        | M::Ptest
        | M::Vptest
        | M::Vtestps
        | M::Vtestpd => Some(ProducerKind::AllCcs),
        _ => None,
    }
}

/// `(read, written)` flags of the modelled non-trapping, non-calling instructions; `None` for
/// everything else (anything that may branch to `cold_trap`, call another function, or touch
/// unmodelled state).
pub(in super::super) fn flag_effect(ins: &Instruction) -> Option<(FlagMask, FlagMask)> {
    use Mnemonic as M;
    if ins.code() == Code::INVALID {
        return None;
    }
    if ins.has_lock_prefix() {
        return locked_flag_effect(ins);
    }
    if ins.is_string_instruction() {
        return string_flag_effect(ins);
    }
    if matches!(
        ins.mnemonic(),
        M::Nop
            | M::Endbr64
            | M::Prefetchnta
            | M::Prefetcht0
            | M::Prefetcht1
            | M::Prefetcht2
            | M::Prefetchw
            | M::Prefetchwt1
            | M::Prefetch
            | M::Prefetchit0
            | M::Prefetchit1
            | M::Clflush
            | M::Clflushopt
            | M::Clwb
            | M::Cldemote
            | M::Reservednop
            | M::Rdsspd
            | M::Rdsspq
            | M::Monitorx
            | M::Mwaitx
            | M::Mfence
            | M::Lfence
            | M::Sfence
            | M::Pause
            | M::Cld
            | M::Std
    ) {
        return Some((0, 0));
    }
    if let Some(effect) = simd_flag_effect(ins) {
        return Some(effect);
    }
    if !plain_operands(ins) {
        return None;
    }
    // CF OF ZF SF PF: what a shift by a non-zero count writes (AF is left unchanged).
    let shift_flags = mask_of(&[0, 5, 3, 4, 1]);
    // CF OF: what a rotate by a non-zero count (or mul/imul) writes.
    let rotate_flags = mask_of(&[0, 5]);
    let cf = mask_of(&[0]);
    let zf = mask_of(&[3]);
    let of = mask_of(&[5]);
    let zf_sf_cf_of = mask_of(&[0, 3, 4, 5]);
    let zf_cf_of = mask_of(&[0, 3, 5]);
    match ins.mnemonic() {
        M::Mov
        | M::Movzx
        | M::Movsx
        | M::Movsxd
        | M::Lea
        | M::Push
        | M::Pop
        | M::Not
        | M::Cbw
        | M::Cwde
        | M::Cdqe
        | M::Cwd
        | M::Cdq
        | M::Cqo
        | M::Bswap => Some((0, 0)),
        M::Xchg
            if (ins.op_kind(0) == OpKind::Register && ins.op_kind(1) == OpKind::Register)
                || (ins.op_kind(0) == OpKind::Memory && ins.op_kind(1) == OpKind::Register)
                || (ins.op_kind(0) == OpKind::Register && ins.op_kind(1) == OpKind::Memory) =>
        {
            Some((0, 0))
        }
        M::Movbe if operand_bits(ins).is_some_and(|b| b >= 16) => Some((0, 0)),
        M::Shlx | M::Shrx | M::Sarx | M::Mulx | M::Pdep | M::Pext
            if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) =>
        {
            Some((0, 0))
        }
        M::Crc32 if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) => Some((0, 0)),
        M::Leave if ins.code() == Code::Leaveq => Some((0, 0)),
        M::Enter if ins.code() == Code::Enterq_imm16_imm8 && (ins.immediate8_2nd() & 31) == 0 => {
            Some((0, 0))
        }
        M::Rorx
            if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64))
                && is_immediate(ins.op_kind(2)) =>
        {
            Some((0, 0))
        }
        m if is_cmovcc(m) && same_reg_operands(ins) => Some((0, 0)),
        m if is_setcc(m) || is_cmovcc(m) => Some((read_mask(ins), 0)),
        M::Clc | M::Stc => Some((0, cf)),
        M::Cmc => Some((cf, cf)),
        M::Lahf => Some((mask_of(&[0, 1, 2, 3, 4]), 0)),
        M::Sahf => Some((0, mask_of(&[0, 1, 2, 3, 4]))),
        M::Adcx if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) => Some((cf, cf)),
        M::Adox if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) => Some((of, of)),
        M::Xadd | M::Cmpxchg => Some((0, written_mask(ins))),
        M::Cmpxchg8b if ins.code() == Code::Cmpxchg8b_m64 => Some((0, zf)),
        M::Bsf | M::Bsr
            if ins.op_kind(0) == OpKind::Register
                && operand_bits(ins).is_some_and(|b| b >= 16) =>
        {
            Some((0, zf))
        }
        M::Tzcnt | M::Lzcnt if operand_bits(ins).is_some_and(|b| b >= 16) => Some((0, cf | zf)),
        M::Popcnt if operand_bits(ins).is_some_and(|b| b >= 16) => Some((0, ALL_FLAGS)),
        M::Bt | M::Bts | M::Btr | M::Btc if operand_bits(ins).is_some_and(|b| b >= 16) => {
            Some((0, cf))
        }
        M::Andn | M::Blsi | M::Blsr | M::Blsmsk | M::Bzhi
            if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) =>
        {
            Some((0, zf_sf_cf_of))
        }
        M::Bextr if operand_bits(ins).is_some_and(|b| matches!(b, 32 | 64)) => {
            Some((0, zf_cf_of))
        }
        M::Add
        | M::Adc
        | M::Sub
        | M::Sbb
        | M::Cmp
        | M::And
        | M::Or
        | M::Xor
        | M::Test
        | M::Inc
        | M::Dec
        | M::Neg => Some((read_mask(ins), written_mask(ins))),
        M::Mul | M::Imul => Some((0, rotate_flags)),
        M::Rcl | M::Rcr => match ins.op_kind(1) {
            OpKind::Register if ins.op_register(1) == Register::CL => Some((cf, 0)),
            OpKind::Register => None,
            _ => {
                let count_mask = if operand_bits(ins) == Some(64) {
                    63
                } else {
                    31
                };
                let count = ins.try_immediate(1).ok()? & count_mask;
                Some(if count == 0 {
                    (0, 0)
                } else {
                    (cf, rotate_flags)
                })
            }
        },
        M::Shl | M::Sal | M::Shr | M::Sar | M::Rol | M::Ror => {
            let flags = if matches!(ins.mnemonic(), M::Rol | M::Ror) {
                rotate_flags
            } else {
                shift_flags
            };
            match ins.op_kind(1) {
                // Variable count in CL: a zero count preserves flags and `shift()` only reads
                // `get_flag(f)` when `flag_live(f)` is true, so `live_in(f) == live_out(f)`
                // (`gen = 0, kill = 0`). `may_write_flags()` separately tracks that CL shifts
                // may overwrite `flags` for interprocedural `touched_flags`/`written_flags`.
                OpKind::Register if ins.op_register(1) == Register::CL => Some((0, 0)),
                OpKind::Register => None,
                _ => {
                    let count_mask = if operand_bits(ins) == Some(64) {
                        63
                    } else {
                        31
                    };
                    let count = ins.try_immediate(1).ok()? & count_mask;
                    Some((0, if count == 0 { 0 } else { flags }))
                }
            }
        }
        M::Shld | M::Shrd
            if ins.op_kind(1) == OpKind::Register
                && operand_bits(ins).is_some_and(|b| b >= 16) =>
        {
            match ins.op_kind(2) {
                // See `Shl..Ror` above: `double_shift()` only reads `get_flag(f)` when live.
                OpKind::Register if ins.op_register(2) == Register::CL => Some((0, 0)),
                OpKind::Register => None,
                _ => {
                    let count_mask = if operand_bits(ins) == Some(64) {
                        63
                    } else {
                        31
                    };
                    let count = ins.try_immediate(2).ok()? & count_mask;
                    Some((0, if count == 0 { 0 } else { shift_flags }))
                }
            }
        }
        _ => None,
    }
}

/// `(read, written)` flags for supported non-trapping `lock`-prefixed instructions (strictly
/// excluding `Cmpxchg16b`, which can raise `#GP` on misaligned addresses).
fn locked_flag_effect(ins: &Instruction) -> Option<(FlagMask, FlagMask)> {
    use Mnemonic as M;
    if ins.op_count() == 0 || ins.op_kind(0) != OpKind::Memory || !plain_operands(ins) {
        return None;
    }
    let cf = mask_of(&[0]);
    let zf = mask_of(&[3]);
    match ins.mnemonic() {
        M::Add
        | M::Adc
        | M::Sub
        | M::Sbb
        | M::And
        | M::Or
        | M::Xor
        | M::Inc
        | M::Dec
        | M::Neg => Some((read_mask(ins), written_mask(ins))),
        M::Not => Some((0, 0)),
        M::Xchg if ins.op_kind(1) == OpKind::Register => Some((0, 0)),
        M::Xadd | M::Cmpxchg if ins.op_kind(1) == OpKind::Register => Some((0, written_mask(ins))),
        M::Cmpxchg8b if ins.code() == Code::Cmpxchg8b_m64 => Some((0, zf)),
        // `lock cmpxchg16b` is strictly excluded due to its `#GP` alignment trap.
        M::Cmpxchg16b => None,
        M::Bts | M::Btr | M::Btc if operand_bits(ins).is_some_and(|b| b >= 16) => Some((0, cf)),
        _ => None,
    }
}

/// `(read, written)` flags for supported non-trapping 64-bit string instructions.
fn string_flag_effect(ins: &Instruction) -> Option<(FlagMask, FlagMask)> {
    let (op, _, has_rep) = classify_supported_string_op(ins)?;
    match op {
        StringOpKind::Movs | StringOpKind::Stos | StringOpKind::Lods => Some((0, 0)),
        // `rep cmps`/`rep scas` with `rcx == 0` preserve all flags (`kill = 0`), while non-rep
        // forms unconditionally execute one comparison and kill all 6 arithmetic flags.
        StringOpKind::Cmps | StringOpKind::Scas => {
            Some((0, if has_rep { 0 } else { ALL_FLAGS }))
        }
    }
}

/// `(read, written)` arithmetic flags for supported non-trapping SIMD/AVX instructions.
fn simd_flag_effect(ins: &Instruction) -> Option<(FlagMask, FlagMask)> {
    if !simd::is_supported_non_trapping_simd(ins) {
        return None;
    }
    use Mnemonic as M;
    match ins.mnemonic() {
        M::Comiss
        | M::Vcomiss
        | M::Ucomiss
        | M::Vucomiss
        | M::Comisd
        | M::Vcomisd
        | M::Ucomisd
        | M::Vucomisd
        | M::Ptest
        | M::Vptest
        | M::Vtestps
        | M::Vtestpd
        | M::Pcmpistri
        | M::Vpcmpistri
        | M::Pcmpistrm
        | M::Vpcmpistrm
        | M::Pcmpestri
        | M::Pcmpestri64
        | M::Vpcmpestri
        | M::Vpcmpestri64
        | M::Pcmpestrm
        | M::Pcmpestrm64
        | M::Vpcmpestrm
        | M::Vpcmpestrm64 => Some((0, ALL_FLAGS)),
        _ => Some((0, 0)),
    }
}

/// Arithmetic flags a modelled non-trapping instruction (`flag_effect(ins) == Some((gen_, kill))`)
/// may write at run time. Matches `kill` except for variable-count `CL` shifts/rotates and
/// `rep cmps`/`rep scas`, which do not unconditionally kill flags (for liveness `kill == 0`) yet
/// DO overwrite them when the count is non-zero.
pub(super) fn may_write_flags(ins: &Instruction, kill: FlagMask) -> FlagMask {
    use Mnemonic as M;
    if let Some((StringOpKind::Cmps | StringOpKind::Scas, _, _)) = classify_supported_string_op(ins)
    {
        return ALL_FLAGS;
    }
    match ins.mnemonic() {
        M::Rol | M::Ror | M::Rcl | M::Rcr
            if ins.op_kind(1) == OpKind::Register && ins.op_register(1) == Register::CL =>
        {
            mask_of(&[0, 5])
        }
        M::Shl | M::Sal | M::Shr | M::Sar
            if ins.op_kind(1) == OpKind::Register && ins.op_register(1) == Register::CL =>
        {
            mask_of(&[0, 5, 3, 4, 1])
        }
        M::Shld | M::Shrd
            if ins.op_kind(2) == OpKind::Register && ins.op_register(2) == Register::CL =>
        {
            mask_of(&[0, 5, 3, 4, 1])
        }
        _ => kill,
    }
}

/// Exact `(written_state, written_flags)` for body instructions intentionally kept out of
/// `flag_effect` (so `FlagSummaries::written` remains `ALL_STATE`) whose local alloca writes in
/// `own_written_state_and_flags` are still known exactly (currently `div`/`idiv`).
pub(super) fn own_written_unmodelled_body(ins: &Instruction) -> Option<(StateMask, FlagMask)> {
    if ins.code() == Code::INVALID || ins.has_lock_prefix() || !plain_operands(ins) {
        return None;
    }
    match ins.mnemonic() {
        Mnemonic::Div | Mnemonic::Idiv => {
            let bits = operand_bits(ins)?;
            let rax = 1u64 << Register::RAX.number();
            let rdx = 1u64 << Register::RDX.number();
            let written = if bits >= 16 { rax | rdx } else { rax };
            Some((written, 0))
        }
        _ => None,
    }
}

/// Guest registers (GPRs, `xmm0..15`, `ymmh0..15`) and other state a modelled non-trapping
/// instruction `(touches, writes)` (explicitly, implicitly, in an address, or via VEX-128
/// upper-half zeroing). Any non-segment register outside GPR/XMM/YMM/ZMM0..15 sets [`OTHER_STATE`].
pub(super) fn used_and_written_state(
    ins: &Instruction,
    info: &InstructionInfo,
) -> (StateMask, StateMask) {
    if let Some((op, _, has_rep)) = classify_supported_string_op(ins) {
        let rax = 1u64 << Register::RAX.number();
        let rcx = 1u64 << Register::RCX.number();
        let rsi = 1u64 << Register::RSI.number();
        let rdi = 1u64 << Register::RDI.number();
        let rep = if has_rep { rcx } else { 0 };
        // Every string op reads DF from `%state` (`OTHER_STATE`).
        return match op {
            StringOpKind::Movs | StringOpKind::Cmps => {
                (rsi | rdi | rep | OTHER_STATE, rsi | rdi | rep)
            }
            StringOpKind::Stos | StringOpKind::Scas => {
                (rax | rdi | rep | OTHER_STATE, rdi | rep)
            }
            StringOpKind::Lods => (rax | rsi | rep | OTHER_STATE, rax | rsi | rep),
        };
    }
    match ins.mnemonic() {
        Mnemonic::Vzeroall => {
            let m = ALL_XMM_STATE | ALL_YMMH_STATE;
            return (m, m);
        }
        Mnemonic::Vzeroupper => return (ALL_YMMH_STATE, ALL_YMMH_STATE),
        _ => {}
    }
    let mut touched: StateMask = 0;
    let mut written: StateMask = 0;
    for used in info.used_registers() {
        let reg = used.register();
        let is_write = matches!(
            used.access(),
            OpAccess::Write
                | OpAccess::CondWrite
                | OpAccess::ReadWrite
                | OpAccess::ReadCondWrite
        );
        let bits = if reg.is_gpr() && reg.full_register().is_gpr64() {
            1u64 << reg.full_register().number()
        } else if (reg.is_xmm() || reg.is_ymm() || reg.is_zmm()) && reg.number() < 16 {
            let idx = reg.number();
            let mut b = xmm_state_bit(idx);
            if !reg.is_xmm() {
                b |= ymmh_state_bit(idx);
            }
            b
        } else if !reg.is_segment_register() {
            OTHER_STATE
        } else {
            0
        };
        touched |= bits;
        if is_write {
            written |= bits;
        }
    }
    match ins.mnemonic() {
        Mnemonic::Pcmpistrm | Mnemonic::Pcmpestrm | Mnemonic::Pcmpestrm64 => {
            // The byte/word mask result goes to XMM0.
            touched |= xmm_state_bit(0);
            written |= xmm_state_bit(0);
        }
        Mnemonic::Vpcmpistrm | Mnemonic::Vpcmpestrm | Mnemonic::Vpcmpestrm64 => {
            // The byte/word mask result goes to XMM0 and VEX-128 zeroes YMMH0.
            let b = xmm_state_bit(0) | ymmh_state_bit(0);
            touched |= b;
            written |= b;
        }
        Mnemonic::Blendvps | Mnemonic::Blendvpd | Mnemonic::Pblendvb => {
            // Legacy SSE4.1 variable blends implicitly read XMM0 as the mask.
            touched |= xmm_state_bit(0);
        }
        Mnemonic::Stmxcsr | Mnemonic::Vstmxcsr => {
            touched |= OTHER_STATE;
        }
        Mnemonic::Cld | Mnemonic::Std => {
            touched |= OTHER_STATE;
            written |= OTHER_STATE;
        }
        _ => {}
    }
    // VEX encodings with an XMM destination register zero bits 128..255 (`ymmhN`).
    if simd::is_vex_encoded(ins)
        && ins.op_count() > 0
        && ins.op_kind(0) == OpKind::Register
        && ins.op_register(0).is_xmm()
        && ins.op_register(0).number() < 16
        && !simd::reads_only_first_operand(ins.mnemonic())
    {
        let idx = ins.op_register(0).number();
        let b = xmm_state_bit(idx) | ymmh_state_bit(idx);
        touched |= b;
        written |= b;
    }
    // AVX2 gathers read the VSIB index register and write (zero) the entire 256-bit mask
    // register (`op2`), including VEX-128 upper-half zeroing on both `dst` and `mask`.
    if simd::is_gather(ins.mnemonic()) {
        let vindex = ins.memory_index();
        if (vindex.is_xmm() || vindex.is_ymm()) && vindex.number() < 16 {
            let idx = vindex.number();
            touched |= xmm_state_bit(idx);
            if vindex.is_ymm() {
                touched |= ymmh_state_bit(idx);
            }
        }
        if ins.op_count() == 3 && ins.op_kind(2) == OpKind::Register {
            let mreg = ins.op_register(2);
            if (mreg.is_xmm() || mreg.is_ymm()) && mreg.number() < 16 {
                let idx = mreg.number();
                let b = xmm_state_bit(idx) | ymmh_state_bit(idx);
                touched |= b;
                written |= b;
            }
        }
    }
    (touched, written)
}

pub(super) fn mask_of(flags: &[usize]) -> FlagMask {
    flags.iter().fold(0, |m, &f| m | 1 << f)
}

pub(super) fn read_mask(ins: &Instruction) -> FlagMask {
    rflags_mask(ins.rflags_read())
}

pub(super) fn written_mask(ins: &Instruction) -> FlagMask {
    rflags_mask(ins.rflags_written() | ins.rflags_cleared() | ins.rflags_set())
}

fn rflags_mask(bits: u32) -> FlagMask {
    FLAGS
        .iter()
        .filter(|f| bits & f.rflags_bit() != 0)
        .fold(0, |m, &f| m | 1 << f as usize)
}

fn operand_bits(ins: &Instruction) -> Option<u32> {
    match ins.op_kind(0) {
        OpKind::Register => Some(ins.op_register(0).size() as u32 * 8),
        OpKind::Memory => Some(ins.memory_size().size() as u32 * 8),
        _ => None,
    }
}

/// Operands the lifter accepts for the modelled instructions (general purpose registers,
/// immediates, 1/2/4/8-byte memory addressed by general purpose registers, `lea` addresses), so a
/// modelled instruction never becomes an unsupported-instruction trap.
pub(super) fn plain_operands(ins: &Instruction) -> bool {
    (0..ins.op_count()).all(|i| match ins.op_kind(i) {
        OpKind::Register => {
            let reg = ins.op_register(i);
            reg.is_gpr() && reg.full_register().is_gpr64()
        }
        OpKind::Memory => {
            let base = ins.memory_base();
            let index = ins.memory_index();
            let base_ok = matches!(base, Register::None | Register::RIP)
                || base.is_gpr64()
                || base.is_gpr32();
            let index_ok = index == Register::None || index.is_gpr64() || index.is_gpr32();
            let size_ok = ins.mnemonic() == Mnemonic::Lea
                || matches!(ins.memory_size().size(), 1 | 2 | 4 | 8);
            base_ok && index_ok && size_ok
        }
        OpKind::Immediate8
        | OpKind::Immediate8_2nd
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => true,
        _ => false,
    })
}
