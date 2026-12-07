//! x86-64 -> LLVM IR lifter for `wasm64-unknown-unknown` (memory64).
//!
//! Turns the functions found by [`discover`](crate::discover::discover) into textual LLVM IR (`.ll`).
//! No LLVM library bindings are used; [`compile`] shells out to `llc`/`clang` to produce a wasm64
//! object.
//!
//! # Guest CPU state
//! Every lifted function is `define void @sub_<VA>(ptr noalias %state)`, where `%state` points to a
//! [`GUEST_STATE_TYPE`] in linear memory (byte offsets, little endian):
//!
//! | Offset | Size | Field |
//! | :--- | :--- | :--- |
//! | [`STATE_GPR_OFFSET`] (0) | 16 x 8 | `rax rcx rdx rbx rsp rbp rsi rdi r8..r15` (x86 encoding order) |
//! | [`STATE_RIP_OFFSET`] (128) | 8 | `rip` (reserved for the runtime; lifted code does not maintain it) |
//! | [`STATE_FLAGS_OFFSET`] (136) | 8 x 1 | `CF PF AF ZF SF OF DF pad`, one byte each, always 0 or 1 |
//! | [`STATE_FS_BASE_OFFSET`] (144) | 8 | `fs` segment base |
//! | [`STATE_GS_BASE_OFFSET`] (152) | 8 | `gs` segment base (TEB on Win64) |
//! | [`STATE_XMM_OFFSET`] (160) | 16 x 16 | `xmm0..xmm15` (bits 0..127 of `ymm0..15`) |
//! | [`STATE_YMM_HI_OFFSET`] (416) | 16 x 16 | bits 128..255 of `ymm0..15` |
//! | [`STATE_MXCSR_OFFSET`] (672) | 4 | MXCSR (the runtime initialises it to [`MXCSR_DEFAULT`]) |
//! | 676 | 4 | reserved (zero) |
//! | [`STATE_DISPATCH_RING_OFFSET`] (680) | 8 | runtime dispatch ring pointer (see "Indirect-call inline cache") |
//! | [`STATE_RESUME_RIP_OFFSET`] (688) | 8 | `rip` a pending context restore continues at |
//! | [`STATE_UNWIND_PENDING_OFFSET`] (696) | 1 | 1 while a context restore propagates (exception unwind, `longjmp`) |
//! | 697 | 7 | reserved (zero) |
//!
//! The layout is append-only (existing offsets never move) and mirrored by
//! `runtime/abi/playgta6_abi.h` / `docs/wasm_abi.md`.
//!
//! Inside a function, every GPR the function touches and every flag lives in an `alloca` that is
//! loaded from the state at entry and after each call, and stored back before each call and every
//! exit. LLVM's `mem2reg`/`SROA` turn these into SSA values; flag slots that are never read are
//! dead-store-eliminated. `%state` is `noalias`: guest code never addresses the state block itself.
//! XMM registers are modelled the same way (one `alloca <2 x i64>` per register the function
//! uses); see `lift/simd/mod.rs` for SSE/AVX semantics, the supported
//! instruction set and the documented deviations (NaN payloads, FTZ/DAZ, MXCSR, `rcp`/`rsqrt`).
//!
//! # Target features
//! Every lifted function carries [`LIFTED_FUNCTION_ATTRIBUTES`] (`+simd128`): SSE code is lifted
//! to plain LLVM vector IR and lowers to WebAssembly SIMD (`v128`) instructions.
//!
//! Sub-registers follow x86-64 rules: 32-bit writes zero-extend to 64 bits, 8/16-bit writes
//! preserve the untouched bits, and `AH/CH/DH/BH` address bits 8..16.
//!
//! # Flags
//! `CF PF AF ZF SF OF` are individual `i1` slots computed exactly for every supported instruction.
//! Flags the architecture leaves *undefined* for an instruction keep their previous value. `DF`
//! has no slot: it is read from and written to the state byte directly (`cld`/`std`/`popfq`
//! write it; string instructions and `pushfq` read it). `pushfq` reports bit 1 and IF set and
//! TF/AC/ID/system flags clear; `popfq` loads the six arithmetic flags and DF and ignores the
//! rest (no single-stepping or alignment checks).
//!
//! # Supported instructions
//! Moves and extensions, `lea`, the ALU (`add adc sub sbb cmp and or xor test inc dec neg not`),
//! shifts and rotates (`shl shr sar rol ror rcl rcr shld shrd`, BMI2 `shlx shrx sarx rorx`),
//! multiply/divide (`mul imul div idiv mulx`), `setcc`/`cmovcc`, `cbw`..`cqo`, `push`/`pop`,
//! `pushfq`/`popfq`, `lahf`/`sahf`, `clc stc cmc cld std`, `enter` (nesting level 0) / `leave`,
//! `xchg`, `xadd`, `cmpxchg`, `cmpxchg8b`, `cmpxchg16b`, every `lock` form (see Atomics), bit
//! instructions (`bt bts btr btc bsf bsr tzcnt lzcnt popcnt bswap`, BMI1 `andn blsi blsr blsmsk
//! bextr`, BMI2 `bzhi pdep pext`), string instructions (`movs stos lods cmps scas` with
//! `rep`/`repe`/`repne`, both DF directions; see `string_ops`), `movbe`, `xlat`, `adcx`/`adox`,
//! `crc32` (CRC-32C), AMD `clzero`, the runtime-provided `cpuid rdtsc rdtscp xgetbv`, fences
//! (`mfence lfence sfence` -> `fence seq_cst`; `pause`, every loop head and the entry of every
//! function with a tail jump -> the compiler
//! barrier [`LOOP_BARRIER`], which keeps the loads of a spin-wait inside its loop), and no-op
//! hints (`nop` forms, `endbr64`, `prefetch*`, `clflush*`, `clwb`, `cldemote`, `monitorx`, `mwaitx`). Control flow:
//! `jmp`, `jcc`, `loop`/`loope`/`loopne`, `jrcxz`/`jecxz`, `call`, `ret`.
//!
//! Choices for architecturally undefined results: `bsf`/`bsr` with a zero source leave the whole
//! destination register unchanged; `bswap r16` writes 0; for `cmpxchg` with a register
//! destination the destination is not written on failure and the accumulator not on success
//! (both as measured on hardware); `shld`/`shrd r16` with a count of 17..31 shift the 32-bit
//! concatenation; OF after multi-bit shifts/rotates uses the count-1 formula.
//!
//! # Atomics
//! Every `lock`-prefixed instruction and `xchg` with memory lowers to an LLVM `atomicrmw` or
//! `cmpxchg` (a `cmpxchg` loop for `lock neg`) with `seq_cst` ordering and natural alignment, and
//! the flags are computed from the old value; fences become `fence seq_cst`. wasm atomics trap on
//! misaligned addresses, so a misaligned locked access traps instead of being split. `lock
//! cmpxchg16b` has no 16-byte wasm atomic and runs under a spinlock from a table shared by all
//! linked modules ([`CMPXCHG16B_LOCKS`]): it is atomic against every other `cmpxchg16b`, its
//! halves are accessed with 8-byte atomics, but it is not atomic against plain or 8-byte locked
//! stores to the same 16 bytes made concurrently. A module with atomics appends
//! [`ATOMICS_TARGET_FEATURES`] to the `#0` target features of every definition and must be
//! linked with `--shared-memory` ([`LiftedModule::requires_shared_memory`]); modules without
//! atomics keep exactly [`LIFTED_FUNCTION_ATTRIBUTES`] (a module using the bulk `rep movs`/`rep
//! stos` paths appends [`BULK_MEMORY_TARGET_FEATURES`] so `memmove`/`memset` lower to
//! `memory.copy`/`memory.fill` instead of libcalls).
//! Plain `mov` loads and stores stay non-atomic wasm accesses: code that relies on x86-TSO
//! ordering of *plain* accesses (e.g. releasing a lock with a plain store) is not guaranteed to
//! be ordered on weakly ordered hosts.
//!
//! # Guest memory
//! Guest virtual addresses are 64-bit. Every guest load/store/atomic/bulk access turns its guest
//! address into a host pointer in exactly one place, `FunctionLifter::guest_ptr`, with the shared
//! translation of `docs/wasm_abi.md` "Guest Address Space":
//!
//! ```text
//! host = guest VA + base        (64-bit wrapping add, then inttoptr)
//! ```
//!
//! where `base` is chosen per module by [`GuestBase`]:
//! - [`GuestBase::Symbol`] (default, correct for every runtime configuration): `base` is loaded
//!   from the runtime-defined `i64` global [`GUEST_BASE_SYMBOL`] (`@__playgta6_guest_base`). The
//!   load is tagged `!invariant.load` (the runtime sets the base before guest code runs and never
//!   changes it while guest code runs), so `-O2` keeps one load per function and hoists it out of
//!   loops; each access costs one `i64.add`.
//! - [`GuestBase::Constant`]: `base` is a lift-time constant. `Constant(0)` is the identity
//!   mapping (guest VA == wasm64 linear-memory address), which is what the browser runtime uses:
//!   no translation code at all. A constant-base module must only run with a runtime whose
//!   `__playgta6_guest_base` equals the constant.
//!
//! Rejected alternatives: a symbol whose *address* is the base (folds into the wasm load offset,
//! but the offset is unsigned, so it cannot express the non-zero bases native hosts need, and
//! wasm-ld cannot place a symbol at an arbitrary address); a mutable global read without
//! `!invariant.load` (every guest store could alias it, forcing a reload per access).
//!
//! The `GuestState` pointer is a host pointer and is never translated. Accesses are `align 1`
//! (x86 allows unaligned access). All addressing modes are supported (`base + index*scale +
//! disp`, RIP-relative, 32-bit address size, `fs:`/`gs:`).
//!
//! # Calls, returns and the guest stack
//! `rsp` lives in the guest state and points into guest memory, so the guest stack is laid out
//! exactly like on hardware (return addresses, Win64 shadow space, stack arguments, saved
//! registers):
//! - direct `call T`: push the return address (`next_ip`) onto the guest stack, then
//!   `call void @sub_T(ptr %state)`. Registers are synced around the call.
//! - `ret [imm16]`: pop the return address (its value is not checked) plus `imm16` bytes, then
//!   LLVM `ret void`. The host call stack and the guest stack therefore stay in lockstep.
//! - after every call that can run guest code, the resume protocol (`unwind.rs`) tests
//!   [`STATE_UNWIND_PENDING_OFFSET`]: while a context restore (exception unwind, `longjmp`) is
//!   pending, activations return without writing their registers back until the one owning the
//!   restored `rsp` resumes at the block for [`STATE_RESUME_RIP_OFFSET`]
//!   ([`cfg::Function::resume_targets`]).
//! - [`Edge::TailCall`](crate::cfg::Edge::TailCall) (a `jmp`, `jcc` side or fallthrough into another
//!   function): tail call `@sub_T` followed by `ret void` (the callee's `ret` pops our caller's
//!   return address, exactly like on hardware).
//! - indirect `call`/`jmp` (register or memory, e.g. `call [rip+iat]`): same as above, but the
//!   target is dispatched at run time through [`HELPER_INDIRECT_CALL`].
//!   With [`LiftOptions::indirect_call_cache`] the call goes through a per-site inline cache
//!   first (see "Indirect-call inline cache" below).
//! - a switch `jmp` whose table discovery resolved (successors are
//!   [`Edge::JumpTable`](crate::cfg::Edge::JumpTable)) becomes an LLVM `switch` on the computed
//!   guest target over the case blocks; the default arm (a value outside the proven targets) is the
//!   dispatcher path above, so an incomplete table proof stays correct.
//!
//! # Indirect-call inline cache
//! With [`LiftOptions::indirect_call_cache`], every indirect `call`/`jmp` that would call
//! [`HELPER_INDIRECT_CALL`] owns an 8-byte site word (`@__pg6_ic.<symbol>.<n>`, internal, zero)
//! and calls the module's internal [`IC_DISPATCH`] with the state, the target, the site word and
//! the guest return address at `[rsp]` (the pushed `next_ip` for a `call`, a stack load for a
//! `jmp`). [`IC_DISPATCH`] stores `rip`, then reads the runtime's [`IC_TABLE_SYMBOL`]
//! (`Pg6IcTable*`, null while every call must reach the runtime) and the site word
//! `(epoch << 32) | id` in one atomic load. It hits when the word's epoch is the table's and entry
//! `id` holds the target: while the table says so it records the dispatch in the ring at
//! [`STATE_DISPATCH_RING_OFFSET`] (target, return address, `rcx`, `rdx`; the ring's `untold` count
//! reaching 256 calls [`HELPER_IC_TICK`]), then calls the entry's lifted function or shard
//! dispatcher directly. Anything else calls [`HELPER_INDIRECT_CALL_IC`], which dispatches like
//! [`HELPER_INDIRECT_CALL`] and repoints the site word. Entries are written before any site word
//! names them and never change while guest code runs, and the site word is one aligned 8-byte
//! atomic, so a racing update can make a site miss but never pair a target with another
//! function (see `runtime/abi/playgta6_abi.h`, `docs/wasm_abi.md`).
//!
//! # Control flow
//! Intra-function control flow comes from each block's [`Terminator`](crate::cfg::Terminator) and
//! typed successor edges: `Fallthrough`/`Jump` branch to their single successor, `Branch`
//! evaluates the `jcc` condition and picks `[taken, not taken]`, `Return`/`IndirectJump` are
//! lowered from the instruction. `Trap` (`int3`, `ud2`, `__fastfail`, `hlt`), `Invalid`
//! (undecodable or unmapped code, including empty blocks), code after a `NoReturnCall` and direct
//! calls into memory that discovery found unmapped or non-executable end in [`HELPER_TRAP`].
//!
//! # Runtime helpers
//! The runtime must provide (all take the state pointer first):
//! - `void __playgta6_indirect_call(ptr state, i64 target)`: run the guest code at `target` as if
//!   it had been called; the return address has already been pushed by the caller. Returns when
//!   that code executes its `ret`.
//! - `void __playgta6_unimplemented(ptr state, i64 va)` (noreturn): an instruction at `va` could
//!   not be lifted.
//! - `void __playgta6_divide_error(ptr state, i64 va)` (noreturn): `#DE` raised by `div`/`idiv`
//!   at `va` (division by zero or quotient overflow).
//! - `void __playgta6_trap(ptr state, i64 va)` (noreturn): guest execution reached a trap: the
//!   trap instruction at `va`, undecodable/unmapped code at `va`, a direct call into non-code
//!   memory at `va`, the instruction after a call that was assumed never to return, or a
//!   `cmpxchg16b` at `va` whose operand is not 16-byte aligned (#GP). Called with the resume
//!   flag still set and `va` = the resume `rip`, it reports a context restore to a block that is
//!   not a resume target of the owning function.
//!
//! Instructions whose results the runtime chooses call a helper that is declared only by modules
//! using it. The lifted code stores all its registers and flags to the state before the call and
//! reloads them after it; the helper reads and writes the state's GPRs and must leave every other
//! part of the state (flags included) unchanged. 32-bit results are stored zero-extended.
//! - `void __playgta6_cpuid(ptr state)` ([`HELPER_CPUID`]): leaf `EAX`, sub-leaf `ECX`; writes
//!   `EAX EBX ECX EDX`. The reported features must not claim more than the lifter supports.
//! - `void __playgta6_rdtsc(ptr state)` ([`HELPER_RDTSC`]): writes the 64-bit time-stamp counter
//!   to `EDX:EAX` (monotonic per thread).
//! - `void __playgta6_rdtscp(ptr state)` ([`HELPER_RDTSCP`]): as `rdtsc`, plus `ECX` =
//!   `IA32_TSC_AUX` (processor id).
//! - `void __playgta6_xgetbv(ptr state)` ([`HELPER_XGETBV`]): writes `XCR[ECX]` to `EDX:EAX`; for
//!   an `ECX` without an XCR it raises #GP (does not return).
//!
//! # Unsupported instructions
//! Unsupported instructions (or unsupported operand forms) are never mis-lifted: the lifter emits
//! a call to [`HELPER_UNIMPLEMENTED`] followed by `unreachable` and records the instruction in
//! [`LiftedFunction::unsupported`]. Malformed control-flow graphs are reported as [`LiftError`].
//! The lifter never panics on arbitrary decoded input.

pub mod compile;
mod function;
pub mod memory;
pub mod target;

pub use function::flag_liveness::FlagSummaries;
pub use memory::MemoryModel;

use std::collections::{BTreeSet, HashSet};
use std::fmt::{self, Write as _};

use crate::cfg;

/// LLVM target triple of the emitted module.
pub const WASM64_TRIPLE: &str = "wasm64-unknown-unknown";

/// LLVM data layout of the emitted module (llc/clang replace it with their own wasm64 layout).
pub const WASM64_DATALAYOUT: &str =
    "e-m:e-p:64:64-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20";

/// Attributes of every lifted function (`#0`): lifted SSE code is plain LLVM vector IR, and
/// WebAssembly SIMD (`simd128`) lets it lower to `v128` instructions instead of being
/// scalarised. Consumers must run the module on an engine with wasm SIMD (every engine with
/// memory64 has it).
pub const LIFTED_FUNCTION_ATTRIBUTES: &str = "\"target-features\"=\"+simd128\"";

/// Compiler-only barrier at the head of every guest loop (a block entered by a backward edge),
/// at `pause`, and at the entry of every function with a direct tail jump (a spin made of tail
/// jumps between functions becomes a loop headed by that entry once LLVM inlines the callee and
/// eliminates the tail recursion). Guest loads are plain LLVM loads, so a wait such as `while (*flag != 8);` or
/// `while (*p < 0x100) pause;` has a loop-invariant load that LLVM hoists, turning the wait into
/// `jmp .`; the guest relied on x86 reloading memory each iteration. A single-thread fence is a
/// memory clobber to the optimizer but emits no instruction (x86 and wasm alike), and the guest
/// compiler already left only the loads it could not hoist inside its loops.
pub const LOOP_BARRIER: &str = "fence syncscope(\"singlethread\") acquire";

/// TBAA access tag on every load/store of a `%state.*` field (see [`TBAA_METADATA`]).
pub const TBAA_STATE_TAG: &str = "!9002";
/// TBAA access tag on every load/store through a guest pointer (an `inttoptr` result).
pub const TBAA_GUEST_TAG: &str = "!9004";
/// Module-level TBAA nodes behind [`TBAA_STATE_TAG`] and [`TBAA_GUEST_TAG`]: two sibling scalar
/// types under one root, so LLVM knows a guest memory access never touches the guest CPU state.
/// `%state` is `noalias`, but it is passed to every call, so without these tags each guest store
/// clobbers every `%state` field: a register loaded at entry and stored back unchanged before a
/// call (`store (load %state.gprN), %state.gprN`) could not be dropped. The state is a host
/// object (`Pg6GuestThread`), never inside the guest-addressable arena. Accesses without a tag
/// (allocas, the window table, helpers) still alias everything. Numbered from 9000 so no other
/// numbered metadata can collide.
pub const TBAA_METADATA: &str = "!9000 = !{!\"playgta6 tbaa\"}
!9001 = !{!\"playgta6 guest state\", !9000, i64 0}
!9002 = !{!9001, !9001, i64 0}
!9003 = !{!\"playgta6 guest memory\", !9000, i64 0}
!9004 = !{!9003, !9003, i64 0}
";

/// [`LIFTED_FUNCTION_ATTRIBUTES`] with extra target features appended.
fn module_attributes(extra: &str) -> String {
    let base = LIFTED_FUNCTION_ATTRIBUTES.trim_end_matches('"');
    format!("{base},{extra}\"")
}

/// Name of the guest CPU state type in the emitted IR.
pub const GUEST_STATE_TYPE: &str = "%playgta6.GuestState";

/// Byte offset of the 16 general purpose registers in the guest state.
pub const STATE_GPR_OFFSET: u64 = 0;
/// Byte offset of `rip` in the guest state.
pub const STATE_RIP_OFFSET: u64 = 128;
/// Byte offset of the flag bytes (`CF PF AF ZF SF OF DF pad`) in the guest state.
pub const STATE_FLAGS_OFFSET: u64 = 136;
/// Byte offset of the `fs` segment base in the guest state.
pub const STATE_FS_BASE_OFFSET: u64 = 144;
/// Byte offset of the `gs` segment base in the guest state.
pub const STATE_GS_BASE_OFFSET: u64 = 152;
/// Byte offset of `xmm0..xmm15` in the guest state.
pub const STATE_XMM_OFFSET: u64 = 160;
/// Distance between two XMM registers in the guest state.
pub const STATE_XMM_STRIDE: u64 = 16;
/// Byte offset of the upper halves (bits 128..255) of `ymm0..ymm15` in the guest state.
pub const STATE_YMM_HI_OFFSET: u64 = 416;
/// Distance between two YMM upper halves in the guest state.
pub const STATE_YMM_HI_STRIDE: u64 = 16;
/// Byte offset of the 32-bit MXCSR in the guest state.
pub const STATE_MXCSR_OFFSET: u64 = 672;
/// Byte offset of the runtime's dispatch ring pointer (`Pg6DispatchRing*`, may be null) that the
/// indirect-call inline cache records hits into.
pub const STATE_DISPATCH_RING_OFFSET: u64 = 680;
/// Byte offset of the `rip` a pending context restore continues at.
pub const STATE_RESUME_RIP_OFFSET: u64 = 688;
/// Byte offset of the byte that is 1 while a context restore propagates down the host stack.
pub const STATE_UNWIND_PENDING_OFFSET: u64 = 696;
/// Total size of the guest state in bytes.
pub const STATE_SIZE: u64 = 704;
/// MXCSR value of a new guest thread (round to nearest, all exceptions masked, FTZ/DAZ off).
pub const MXCSR_DEFAULT: u32 = 0x1F80;

/// Offset of the fifth Win64 argument from `rsp` when lifted code enters a callee: the 8-byte
/// return address pushed by the lifted `call` plus the caller's 32-byte shadow space.
pub const CALLEE_STACK_ARG_OFFSET: u64 = 8 + 32;

/// Runtime helper for indirect calls and jumps: `void (ptr state, i64 target)`.
pub const HELPER_INDIRECT_CALL: &str = "__playgta6_indirect_call";
/// Miss path of the indirect-call inline cache: `void (ptr state, i64 target, ptr site)`.
pub const HELPER_INDIRECT_CALL_IC: &str = "__playgta6_indirect_call_ic";
/// Batch hand-over of the dispatches inline-cache hits recorded: `void (ptr state, i64 target)`.
pub const HELPER_IC_TICK: &str = "__playgta6_ic_tick";
/// Runtime-defined `Pg6IcTable*` global of the indirect-call inline cache (null: always miss).
pub const IC_TABLE_SYMBOL: &str = "__playgta6_ic_table";
/// Internal per-module function behind every inline-cached indirect call site:
/// `void (ptr state, i64 target, ptr site, i64 return_address)`.
pub const IC_DISPATCH: &str = "__pg6_ic_dispatch";
/// Runtime trap for instructions the lifter does not support: `void (ptr state, i64 va)`.
pub const HELPER_UNIMPLEMENTED: &str = "__playgta6_unimplemented";
/// Runtime trap for the x86 divide error (`#DE`): `void (ptr state, i64 va)`.
pub const HELPER_DIVIDE_ERROR: &str = "__playgta6_divide_error";
/// Runtime trap for guest traps, invalid code and non-returning calls: `void (ptr state, i64 va)`.
pub const HELPER_TRAP: &str = "__playgta6_trap";
/// Entry counter of a function in a build's `--probe-functions` list (called with the state and the
/// function's entry VA; the runtime tallies it). Emitted only for listed functions.
pub const HELPER_PROBE_HIT: &str = "__playgta6_probe_hit";
/// Exit hook of a function in a build's `--probe-functions` list (called with the state and the
/// function's entry VA on every return path, after a tail call has returned; the runtime pairs it
/// with the entry and reads `rax`/`xmm0`). Emitted only for listed functions.
pub const HELPER_PROBE_EXIT: &str = "__playgta6_probe_exit";
/// Runtime `cpuid`: `void (ptr state)` (see the module docs for the contract).
pub const HELPER_CPUID: &str = "__playgta6_cpuid";
/// Runtime `rdtsc`: `void (ptr state)` (see the module docs for the contract).
pub const HELPER_RDTSC: &str = "__playgta6_rdtsc";
/// Runtime `rdtscp`: `void (ptr state)` (see the module docs for the contract).
pub const HELPER_RDTSCP: &str = "__playgta6_rdtscp";
/// Runtime `xgetbv`: `void (ptr state)` (see the module docs for the contract).
pub const HELPER_XGETBV: &str = "__playgta6_xgetbv";

/// Target features of a module that contains atomic instructions (`lock`, `xchg [mem]`,
/// fences): real wasm atomics on a shared memory. Such a module must be linked with
/// `--shared-memory` (wasm-ld rejects it otherwise). These features are appended to
/// [`LIFTED_FUNCTION_ATTRIBUTES`] only for such modules; other modules compile unchanged.
pub const ATOMICS_TARGET_FEATURES: &str = "+atomics,+bulk-memory";
/// Target features of a module that uses `llvm.memmove`/`llvm.memset` (fast `rep movs`/`rep stos`)
/// but no atomics: `memory.copy`/`memory.fill` instead of `memmove`/`memset` libcalls.
pub const BULK_MEMORY_TARGET_FEATURES: &str = "+bulk-memory";
/// Shared lock table of the `cmpxchg16b` fallback (one definition across all linked modules).
pub const CMPXCHG16B_LOCKS: &str = "__playgta6_cmpxchg16b_locks";
/// Runtime-defined `i64` global holding the guest -> host translation base
/// (`host = __playgta6_guest_base + guest VA`, see `docs/wasm_abi.md` "Guest Address Space").
pub const GUEST_BASE_SYMBOL: &str = "__playgta6_guest_base";

/// Code generation choices besides the memory model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LiftOptions {
    /// Indirect calls and jumps go through a per-site inline cache before
    /// [`HELPER_INDIRECT_CALL`] (see "Indirect-call inline cache" in the module docs). The module
    /// then needs the runtime's [`HELPER_INDIRECT_CALL_IC`], [`HELPER_IC_TICK`] and
    /// [`IC_TABLE_SYMBOL`].
    pub indirect_call_cache: bool,
}

/// Symbol of the site word of indirect call site `site` in the function `symbol`.
pub fn ic_site_symbol(symbol: &str, site: u32) -> String {
    format!("__pg6_ic.{symbol}.{site}")
}

/// The module's [`IC_DISPATCH`] definition (byte offsets of `Pg6IcTable`, `Pg6IcEntry` and
/// `Pg6DispatchRing` in `runtime/abi/playgta6_abi.h`).
const IC_DISPATCH_IR: &str = "define internal void @__pg6_ic_dispatch(ptr noundef %state, i64 noundef %target, ptr noundef %site, i64 noundef %ret) noinline {
entry:
  %rip = getelementptr inbounds i8, ptr %state, i64 128
  store i64 %target, ptr %rip, align 8
  %table = load atomic ptr, ptr @__playgta6_ic_table acquire, align 8
  %active = icmp ne ptr %table, null
  br i1 %active, label %ic_probe, label %ic_miss, !prof !{!\"branch_weights\", i32 2000, i32 1}
ic_probe:
  %word = load atomic i64, ptr %site acquire, align 8
  %header = load atomic i64, ptr %table monotonic, align 8
  %word_epoch = lshr i64 %word, 32
  %epoch64 = and i64 %header, 4294967295
  %same = icmp eq i64 %word_epoch, %epoch64
  br i1 %same, label %ic_check, label %ic_miss, !prof !{!\"branch_weights\", i32 2000, i32 1}
ic_check:
  %id = and i64 %word, 4294967295
  %id_offset = mul i64 %id, 24
  %entry_offset = add i64 %id_offset, 16
  %ic_entry = getelementptr inbounds i8, ptr %table, i64 %entry_offset
  %va = load i64, ptr %ic_entry, align 8
  %match = icmp eq i64 %va, %target
  br i1 %match, label %ic_hit, label %ic_miss, !prof !{!\"branch_weights\", i32 2000, i32 1}
ic_hit:
  %record64 = lshr i64 %header, 32
  %recording = icmp ne i64 %record64, 0
  br i1 %recording, label %ic_ring, label %ic_call, !prof !{!\"branch_weights\", i32 1, i32 2000}
ic_ring:
  %ring_slot = getelementptr inbounds i8, ptr %state, i64 680
  %ring = load ptr, ptr %ring_slot, align 8
  %no_ring = icmp eq ptr %ring, null
  br i1 %no_ring, label %ic_miss, label %ic_record, !prof !{!\"branch_weights\", i32 1, i32 2000}
ic_record:
  %count = load i64, ptr %ring, align 8
  %count1 = add i64 %count, 1
  store i64 %count1, ptr %ring, align 8
  %index = and i64 %count, 63
  %index_offset = shl i64 %index, 5
  %ring_offset = add i64 %index_offset, 16
  %slot = getelementptr inbounds i8, ptr %ring, i64 %ring_offset
  store i64 %target, ptr %slot, align 8
  %slot_ret = getelementptr inbounds i8, ptr %slot, i64 8
  store i64 %ret, ptr %slot_ret, align 8
  %rcx_ptr = getelementptr inbounds i8, ptr %state, i64 8
  %rcx = load i64, ptr %rcx_ptr, align 8
  %slot_rcx = getelementptr inbounds i8, ptr %slot, i64 16
  store i64 %rcx, ptr %slot_rcx, align 8
  %rdx_ptr = getelementptr inbounds i8, ptr %state, i64 16
  %rdx = load i64, ptr %rdx_ptr, align 8
  %slot_rdx = getelementptr inbounds i8, ptr %slot, i64 24
  store i64 %rdx, ptr %slot_rdx, align 8
  %untold_ptr = getelementptr inbounds i8, ptr %ring, i64 8
  %untold = load i32, ptr %untold_ptr, align 8
  %untold1 = add i32 %untold, 1
  store i32 %untold1, ptr %untold_ptr, align 8
  %tick = icmp uge i32 %untold1, 256
  br i1 %tick, label %ic_tick_batch, label %ic_call, !prof !{!\"branch_weights\", i32 1, i32 255}
ic_tick_batch:
  call void @__playgta6_ic_tick(ptr %state, i64 %target)
  br label %ic_call
ic_call:
  %fn_ptr = getelementptr inbounds i8, ptr %ic_entry, i64 8
  %fn = load ptr, ptr %fn_ptr, align 8
  %kind_ptr = getelementptr inbounds i8, ptr %ic_entry, i64 20
  %kind = load i32, ptr %kind_ptr, align 4
  %is_shard = icmp eq i32 %kind, 2
  br i1 %is_shard, label %ic_call_shard, label %ic_call_lifted, !prof !{!\"branch_weights\", i32 2000, i32 1}
ic_call_shard:
  %local_ptr = getelementptr inbounds i8, ptr %ic_entry, i64 16
  %local = load i32, ptr %local_ptr, align 8
  tail call void %fn(i32 %local, ptr %state)
  ret void
ic_call_lifted:
  tail call void %fn(ptr %state)
  ret void
ic_miss:
  tail call void @__playgta6_indirect_call_ic(ptr %state, i64 %target, ptr %site)
  ret void
}
";

/// How lifted code translates guest addresses (see "Guest memory" in the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GuestBase {
    /// `host = VA + @__playgta6_guest_base` (runtime-defined, loaded once per function).
    #[default]
    Symbol,
    /// `host = VA + constant`; `Constant(0)` is the identity mapping (no translation code).
    Constant(u64),
}

/// Symbol name of the lifted function for the guest address `va` (e.g. `sub_140001000`).
pub fn function_symbol(va: u64) -> String {
    format!("sub_{va:X}")
}

/// An instruction that was replaced by a call to [`HELPER_UNIMPLEMENTED`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedInstruction {
    /// Guest virtual address of the instruction.
    pub address: u64,
    /// Lower-case mnemonic (e.g. `cpuid`), for grouping.
    pub mnemonic: String,
    /// Instruction text (Intel syntax).
    pub instruction: String,
    /// Why it could not be lifted.
    pub reason: String,
}

/// A malformed input function that cannot be lifted at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftError {
    /// The function's entry address has no basic block.
    MissingEntryBlock { entry: u64 },
    /// A basic block has no instructions but is not marked `Terminator::Invalid`.
    EmptyBlock { block: u64 },
    /// A block's key, `start` and first instruction address disagree.
    BlockStartMismatch { block: u64, first_instruction: u64 },
    /// A `jmp`/`jcc`/`ret` appears before the last instruction of a block.
    InstructionAfterTerminator { block: u64, address: u64 },
    /// An intra-function successor edge targets an address with no block in the function.
    UnknownSuccessor { block: u64, target: u64 },
    /// Two functions with the same entry address were passed to [`lift_module`].
    DuplicateFunction { entry: u64 },
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEntryBlock { entry } => {
                write!(f, "function {entry:#x} has no basic block at its entry")
            }
            Self::EmptyBlock { block } => write!(
                f,
                "basic block {block:#x} has no instructions and is not marked invalid"
            ),
            Self::BlockStartMismatch {
                block,
                first_instruction,
            } => write!(
                f,
                "basic block {block:#x} starts with an instruction at {first_instruction:#x}"
            ),
            Self::InstructionAfterTerminator { block, address } => write!(
                f,
                "basic block {block:#x} continues after a control transfer (instruction at {address:#x})"
            ),
            Self::UnknownSuccessor { block, target } => write!(
                f,
                "basic block {block:#x} has a successor {target:#x} that is not a block of the function"
            ),
            Self::DuplicateFunction { entry } => {
                write!(f, "function {entry:#x} was passed more than once")
            }
        }
    }
}

impl std::error::Error for LiftError {}

/// One lifted function: its IR definition plus what the module emitter needs to know about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiftedFunction {
    /// Guest entry address.
    pub entry: u64,
    /// LLVM symbol (see [`function_symbol`]).
    pub symbol: String,
    /// The `define void @sub_...` text.
    pub ir: String,
    /// Guest addresses this function calls or tail-calls directly.
    pub callees: BTreeSet<u64>,
    /// Indirect call sites with an inline-cache site word ([`ic_site_symbol`] `0..ic_sites`).
    pub ic_sites: u32,
    /// Instructions replaced by [`HELPER_UNIMPLEMENTED`] traps, in address order.
    pub unsupported: Vec<UnsupportedInstruction>,
    support: BTreeSet<Support>,
    /// R65b: true when the function is a tiny (`<= 10` x86 instructions) true leaf with no calls,
    /// tail calls, unwind handlers, traps, or unsupported instructions, so shard-local `internal`
    /// emission tags it `alwaysinline`.
    pub(super) tiny_leaf: bool,
}

impl LiftedFunction {
    /// Calls [`HELPER_PROBE_HIT`] first thing in the function (before any guest state is read), so
    /// every execution of it is counted whether it was called directly or through dispatch.
    pub fn insert_entry_probe(&mut self) {
        let call = format!(
            "entry:\n  call void @{HELPER_PROBE_HIT}(ptr %state, i64 {})\n",
            self.entry
        );
        if self.support.insert(Support::Probe) {
            self.ir = self.ir.replacen("entry:\n", &call, 1);
            self.tiny_leaf = false;
        }
    }

    /// Calls [`HELPER_PROBE_EXIT`] before every `ret void` that is a normal return (a `ret`, the
    /// shared `ret_epilog`, a tail call out), so the runtime sees the return value in `rax`/`xmm0`.
    /// A tail call out (`tail call @callee; ret void`) becomes a plain call followed by the hook:
    /// the hook has to run after the callee returned. The `unwind` returns of a pending context
    /// restore get no hook (no value is returned; the runtime drops the unpaired entry). Idempotent.
    pub fn insert_exit_probe(&mut self) {
        if !self.support.insert(Support::ProbeExit) {
            return;
        }
        let hook = format!("  call void @{HELPER_PROBE_EXIT}(ptr %state, i64 {})\n", self.entry);
        let mut out = String::with_capacity(self.ir.len() + 256);
        let mut label = "entry";
        let mut prev_tail: Option<usize> = None;
        for line in self.ir.split_inclusive('\n') {
            let t = line.trim_end();
            if !line.starts_with(' ') && t.ends_with(':') {
                label = &t[..t.len() - 1];
                prev_tail = None;
            }
            if t == "  ret void" && !matches!(label, "unwind" | "unwind_leave") {
                if let Some(at) = prev_tail.take() {
                    out.replace_range(at..at + "tail ".len(), "");
                }
                out.push_str(&hook);
            }
            prev_tail = if t.starts_with("  tail call void @sub_")
                || t.starts_with(&format!("  tail call void @{HELPER_INDIRECT_CALL}("))
                || t.starts_with(&format!("  tail call void @{IC_DISPATCH}("))
            {
                Some(out.len() + 2)
            } else {
                None
            };
            out.push_str(line);
        }
        self.ir = out;
        self.tiny_leaf = false;
    }

    /// Whether the function contains atomic instructions (its module needs a shared memory).
    pub fn uses_atomics(&self) -> bool {
        self.support.contains(&Support::Atomics)
    }
}

/// Module-level declarations or internal helper definitions a lifted function relies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Support {
    Ctpop8,
    Fshl(u32),
    Fshr(u32),
    Umul128,
    Udiv128,
    Sdiv128,
    /// An intrinsic used by lifted SSE/AVX code.
    Simd(function::simd::Decl),
    /// `llvm.{cttz,ctlz,ctpop,bswap}.iN` (never `Ctpop` at 8 bits: that is [`Support::Ctpop8`]).
    BitIntrinsic(BitIntrinsic, u32),
    /// `llvm.memmove` (needs `+bulk-memory`, otherwise wasm lowers it to a `memmove` libcall).
    Memmove,
    /// `llvm.memset` (needs `+bulk-memory`, otherwise wasm lowers it to a `memset` libcall).
    Memset,
    /// Atomic instructions or fences: the module is compiled with [`ATOMICS_TARGET_FEATURES`].
    Atomics,
    /// The internal `cmpxchg16b` helper and the shared lock table it uses.
    Cmpxchg16b,
    Pdep,
    Pext,
    Crc32c,
    Crc32cWide,
    Helper(RuntimeHelper),
    /// The `@__playgta6_guest_base` declaration ([`GuestBase::Symbol`]).
    GuestBase,
    /// The [`HELPER_PROBE_HIT`] declaration.
    Probe,
    /// The [`HELPER_PROBE_EXIT`] declaration.
    ProbeExit,
    /// The indirect-call inline cache: [`IC_DISPATCH`] and the runtime symbols it uses.
    IndirectCallCache,
    /// R19 memory models ([`memory`]): a delta table or a guest-memory runtime helper.
    Memory(memory::Decl),
}

/// LLVM bit-manipulation intrinsics used by the lifter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BitIntrinsic {
    Cttz,
    Ctlz,
    Ctpop,
    Bswap,
}

/// Optional runtime helpers, declared only by modules that use them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RuntimeHelper {
    Cpuid,
    Rdtsc,
    Rdtscp,
    Xgetbv,
}

impl RuntimeHelper {
    fn symbol(self) -> &'static str {
        match self {
            Self::Cpuid => HELPER_CPUID,
            Self::Rdtsc => HELPER_RDTSC,
            Self::Rdtscp => HELPER_RDTSCP,
            Self::Xgetbv => HELPER_XGETBV,
        }
    }
}

/// A complete lifted module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiftedModule {
    /// The `.ll` text.
    pub ir: String,
    /// Per-function results, sorted by entry address.
    pub functions: Vec<LiftedFunction>,
}

impl LiftedModule {
    /// Whether the module is compiled with [`ATOMICS_TARGET_FEATURES`] and must therefore be
    /// linked against a shared memory (`wasm-ld --shared-memory`).
    pub fn requires_shared_memory(&self) -> bool {
        self.functions.iter().any(LiftedFunction::uses_atomics)
    }
}

/// Lifts a single function. The result is a fragment; use [`emit_module`] to get a full module.
///
/// Reads `Function::entry` and `Function::blocks`; per block `start`, `end`, `instructions`,
/// `terminator`, `successors` and, for direct calls into unmapped or non-executable memory,
/// `calls` plus `diagnostics`. Blocks shared by several functions are lifted into each of them.
pub fn lift_function(func: &cfg::Function) -> Result<LiftedFunction, LiftError> {
    lift_function_with(func, GuestBase::default())
}

/// [`lift_function`] with an explicit guest address translation ([`GuestBase`] or any
/// [`MemoryModel`]).
pub fn lift_function_with(
    func: &cfg::Function,
    model: impl Into<MemoryModel>,
) -> Result<LiftedFunction, LiftError> {
    function::lift(func, model.into(), None, LiftOptions::default())
}

/// [`lift_function_with`] knowing which flags each function of the program may observe on
/// entry ([`FlagSummaries::compute`] over every function the program links). Direct calls and
/// tail jumps then store only the flags their callee can observe; the others are provably
/// overwritten first, so their computation folds away in the caller.
pub fn lift_function_in(
    func: &cfg::Function,
    model: impl Into<MemoryModel>,
    flag_summaries: &FlagSummaries,
) -> Result<LiftedFunction, LiftError> {
    function::lift(
        func,
        model.into(),
        Some(flag_summaries),
        LiftOptions::default(),
    )
}

/// [`lift_function_in`] with explicit [`LiftOptions`].
pub fn lift_function_with_options(
    func: &cfg::Function,
    model: impl Into<MemoryModel>,
    flag_summaries: &FlagSummaries,
    options: LiftOptions,
) -> Result<LiftedFunction, LiftError> {
    function::lift(func, model.into(), Some(flag_summaries), options)
}

/// Lifts a set of functions into one deterministic module (see [`emit_module`]). Calls between
/// them use each other's [`FlagSummaries`].
pub fn lift_module<'a>(
    functions: impl IntoIterator<Item = &'a cfg::Function>,
) -> Result<LiftedModule, LiftError> {
    lift_module_with(functions, GuestBase::default())
}

/// [`lift_module`] with an explicit guest address translation ([`GuestBase`] or any
/// [`MemoryModel`]).
pub fn lift_module_with<'a>(
    functions: impl IntoIterator<Item = &'a cfg::Function>,
    model: impl Into<MemoryModel>,
) -> Result<LiftedModule, LiftError> {
    let model = model.into();
    let functions: Vec<&cfg::Function> = functions.into_iter().collect();
    let flag_summaries = FlagSummaries::compute(functions.iter().copied());
    let mut lifted = Vec::new();
    for func in functions {
        lifted.push(lift_function_in(func, model, &flag_summaries)?);
    }
    lifted.sort_by_key(|f| f.entry);
    let ir = emit_module(&lifted)?;
    Ok(LiftedModule {
        ir,
        functions: lifted,
    })
}

/// Configuration for shard-level indirect-call dispatch emission.
///
/// When passed to [`emit_module_with_dispatch`], functions whose entry VA is not in
/// `external_entries` are emitted with `internal` linkage (keeping them out of the object's
/// exported symbol table), and one exported `Pg6ShardDispatchFn` dispatcher function switching on
/// `local_idx` (matching ascending entry VA order) is emitted at the end of the module.
#[derive(Debug, Clone, Copy)]
pub struct ShardDispatch<'a> {
    /// Exported symbol name of this shard's dispatcher (`Pg6ShardDispatchFn`).
    pub dispatcher_symbol: &'a str,
    /// Function entry VAs that must retain external linkage (e.g. cross-shard direct callees).
    pub external_entries: &'a HashSet<u64>,
}

// Only lines containing an opening brace can match an untagged definition.
// Skip the rest of each such line after inspecting it, even if it has many braces.
fn has_untagged_definition(text: &str) -> bool {
    let mut remaining = text;
    while let Some(brace) = remaining.find('{') {
        let line_start = remaining[..brace].rfind('\n').map_or(0, |i| i + 1);
        let end = remaining[brace..].find('\n').map(|i| brace + i);
        let mut line = &remaining[line_start..end.unwrap_or(remaining.len())];
        // str::lines removes a CR only when it precedes a newline.
        if end.is_some() {
            line = line.strip_suffix('\r').unwrap_or(line);
        }
        if line.starts_with("define ") && line.ends_with(" {") && !line.ends_with(" #0 {") {
            return true;
        }
        match end {
            Some(i) => remaining = &remaining[i + 1..],
            None => break,
        }
    }
    false
}

/// Emits a complete `.ll` module: target info, guest state type, runtime helper declarations,
/// declarations for called functions that are not part of the module, required intrinsics and
/// internal helpers, then all function definitions sorted by entry address.
///
/// The output depends only on the set of functions (not their order): same input, same bytes.
pub fn emit_module(functions: &[LiftedFunction]) -> Result<String, LiftError> {
    emit_module_with_dispatch(functions, None)
}

/// [`emit_module`], optionally emitting shard-local `internal` linkage and an exported
/// [`ShardDispatch`] dispatcher function (`Pg6ShardDispatchFn`) at the end of the module.
///
/// Passing `None` produces output byte-identical to [`emit_module`].
pub fn emit_module_with_dispatch(
    functions: &[LiftedFunction],
    dispatch: Option<ShardDispatch<'_>>,
) -> Result<String, LiftError> {
    let mut sorted: Vec<&LiftedFunction> = functions.iter().collect();
    sorted.sort_by_key(|f| f.entry);
    let mut defined = BTreeSet::new();
    for func in &sorted {
        if !defined.insert(func.entry) {
            return Err(LiftError::DuplicateFunction { entry: func.entry });
        }
    }

    let mut external = BTreeSet::new();
    let mut support = BTreeSet::new();
    for func in &sorted {
        external.extend(func.callees.difference(&defined).copied());
        support.extend(func.support.iter().copied());
    }
    if support.contains(&Support::Sdiv128) {
        support.insert(Support::Udiv128);
    }
    if support.contains(&Support::Udiv128) {
        support.insert(Support::BitIntrinsic(BitIntrinsic::Ctlz, 64));
        support.insert(Support::Fshl(64));
    }
    if support.contains(&Support::Crc32cWide) {
        support.insert(Support::Crc32c);
    }

    let mut out = String::new();
    out.push_str("; playgta6 recomp: x86-64 guest code lifted to LLVM IR (generated file)\n");
    let _ = writeln!(out, "target datalayout = \"{WASM64_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"{WASM64_TRIPLE}\"");
    out.push('\n');
    let _ = writeln!(
        out,
        "; gpr[16], rip, flags[CF PF AF ZF SF OF DF pad], fs_base, gs_base, xmm[16], ymm_hi[16], mxcsr, reserved, resume_rip, unwind_pending, reserved"
    );
    let _ = writeln!(
        out,
        "{GUEST_STATE_TYPE} = type {{ [16 x i64], i64, [8 x i8], i64, i64, [16 x [2 x i64]], [16 x [2 x i64]], i32, [3 x i32], i64, i8, [7 x i8] }}"
    );
    out.push('\n');
    let _ = writeln!(
        out,
        "declare void @{HELPER_INDIRECT_CALL}(ptr noundef, i64 noundef)"
    );
    let _ = writeln!(
        out,
        "declare void @{HELPER_UNIMPLEMENTED}(ptr noundef, i64 noundef) noreturn cold"
    );
    let _ = writeln!(
        out,
        "declare void @{HELPER_DIVIDE_ERROR}(ptr noundef, i64 noundef) noreturn cold"
    );
    let _ = writeln!(
        out,
        "declare void @{HELPER_TRAP}(ptr noundef, i64 noundef) noreturn cold"
    );
    for va in &external {
        let _ = writeln!(out, "declare void @{}(ptr noundef)", function_symbol(*va));
    }
    for func in &sorted {
        for site in 0..func.ic_sites {
            let _ = writeln!(
                out,
                "@{} = internal global i64 0, align 8",
                ic_site_symbol(&func.symbol, site)
            );
        }
    }
    for item in &support {
        match item {
            Support::Ctpop8 => out.push_str("declare i8 @llvm.ctpop.i8(i8)\n"),
            Support::Fshl(bits) => {
                let _ = writeln!(
                    out,
                    "declare i{bits} @llvm.fshl.i{bits}(i{bits}, i{bits}, i{bits})"
                );
            }
            Support::Fshr(bits) => {
                let _ = writeln!(
                    out,
                    "declare i{bits} @llvm.fshr.i{bits}(i{bits}, i{bits}, i{bits})"
                );
            }
            Support::Simd(decl) => out.push_str(&decl.declaration()),
            Support::BitIntrinsic(kind, bits) => {
                let (name, flag) = match kind {
                    BitIntrinsic::Cttz => ("cttz", ", i1"),
                    BitIntrinsic::Ctlz => ("ctlz", ", i1"),
                    BitIntrinsic::Ctpop => ("ctpop", ""),
                    BitIntrinsic::Bswap => ("bswap", ""),
                };
                let _ = writeln!(out, "declare i{bits} @llvm.{name}.i{bits}(i{bits}{flag})");
            }
            Support::Memmove => {
                out.push_str("declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)\n");
            }
            Support::Memset => out.push_str("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n"),
            Support::Helper(helper) => {
                let _ = writeln!(out, "declare void @{}(ptr noundef)", helper.symbol());
            }
            Support::Probe => {
                let _ = writeln!(
                    out,
                    "declare void @{HELPER_PROBE_HIT}(ptr noundef, i64 noundef)"
                );
            }
            Support::ProbeExit => {
                let _ = writeln!(
                    out,
                    "declare void @{HELPER_PROBE_EXIT}(ptr noundef, i64 noundef)"
                );
            }
            Support::GuestBase => {
                let _ = writeln!(out, "@{GUEST_BASE_SYMBOL} = external global i64, align 8");
            }
            Support::IndirectCallCache => {
                let _ = writeln!(out, "@{IC_TABLE_SYMBOL} = external global ptr, align 8");
                let _ = writeln!(
                    out,
                    "declare void @{HELPER_INDIRECT_CALL_IC}(ptr noundef, i64 noundef, ptr noundef)"
                );
                let _ = writeln!(
                    out,
                    "declare void @{HELPER_IC_TICK}(ptr noundef, i64 noundef)"
                );
            }
            Support::Memory(decl) => out.push_str(&decl.declaration()),
            Support::Umul128
            | Support::Udiv128
            | Support::Sdiv128
            | Support::Atomics
            | Support::Cmpxchg16b
            | Support::Pdep
            | Support::Pext
            | Support::Crc32c
            | Support::Crc32cWide => {}
        }
    }
    for item in &support {
        match item {
            Support::Umul128 => {
                out.push('\n');
                out.push_str(function::UMUL128_IR);
            }
            Support::Udiv128 => {
                out.push('\n');
                out.push_str(function::UDIV128_IR);
            }
            Support::Sdiv128 => {
                out.push('\n');
                out.push_str(function::SDIV128_IR);
            }
            Support::Cmpxchg16b => {
                out.push('\n');
                out.push_str(function::CMPXCHG16B_IR);
            }
            Support::Pdep => {
                out.push('\n');
                out.push_str(function::PDEP_IR);
            }
            Support::Pext => {
                out.push('\n');
                out.push_str(function::PEXT_IR);
            }
            Support::Crc32c => {
                out.push('\n');
                out.push_str(function::CRC32C_IR);
            }
            Support::Crc32cWide => {
                out.push('\n');
                out.push_str(&function::crc32c_wide_ir());
            }
            Support::IndirectCallCache => {
                out.push('\n');
                out.push_str(IC_DISPATCH_IR);
            }
            _ => {}
        }
    }
    // The variable header/helpers are already emitted. Reserve known definitions
    // plus final attributes/metadata and a bound for dispatcher text and linkage.
    let function_bytes = sorted.iter().fold(0usize, |n, f| {
        n.saturating_add(f.ir.len()).saturating_add(1)
    });
    let dispatch_bytes = dispatch.map_or(0, |d| {
        sorted.iter().enumerate().fold(d.dispatcher_symbol.len(), |n, (i, f)| {
            // 72 fixed dispatcher bytes + at most 22 linkage bytes, and three indices.
            let digits = i.checked_ilog10().unwrap_or(0) as usize + 1;
            n.saturating_add(f.symbol.len()).saturating_add(94 + 3 * digits)
        })
    });
    if function_bytes.saturating_add(dispatch_bytes) > out.capacity() {
        out.reserve(function_bytes.saturating_add(dispatch_bytes).saturating_add(1024));
    }
    for func in &sorted {
        out.push('\n');
        match dispatch {
            Some(d) if !d.external_entries.contains(&func.entry) => {
                if let Some(rest) = func.ir.strip_prefix("define ") {
                    out.push_str("define internal ");
                    if func.tiny_leaf
                        && let Some((header, body)) = rest.split_once(" #0 {\n")
                    {
                        out.push_str(header);
                        out.push_str(" alwaysinline #0 {\n");
                        out.push_str(body);
                    } else {
                        out.push_str(rest);
                    }
                } else {
                    out.push_str(&func.ir);
                }
            }
            _ => out.push_str(&func.ir),
        }
    }
    if let Some(d) = dispatch {
        const SHARD_DISPATCH_RADIX: usize = 64;
        if sorted.len() > SHARD_DISPATCH_RADIX {
            // Two-level radix-64 dispatcher: cuts max Wasm `br_table` block nesting ~32x
            // (2,048 -> 64) with zero ABI change to `Pg6ShardDispatchTable`.
            let num_buckets = sorted.len().div_ceil(SHARD_DISPATCH_RADIX);
            for (g, chunk) in sorted.chunks(SHARD_DISPATCH_RADIX).enumerate() {
                out.push('\n');
                let _ = writeln!(
                    out,
                    "define internal void @{}_b{g}(i32 noundef %slot, ptr noundef %state) unnamed_addr noinline #0 {{",
                    d.dispatcher_symbol
                );
                out.push_str("entry:\n");
                out.push_str("  switch i32 %slot, label %invalid [\n");
                for i in 0..chunk.len() {
                    let _ = writeln!(out, "    i32 {i}, label %f{i}");
                }
                out.push_str("  ]\n");
                for (i, func) in chunk.iter().enumerate() {
                    let _ = writeln!(out, "f{i}:");
                    let _ = writeln!(
                        out,
                        "  tail call void @{}(ptr noundef %state)",
                        func.symbol
                    );
                    out.push_str("  ret void\n");
                }
                out.push_str("invalid:\n");
                let _ = writeln!(
                    out,
                    "  tail call void @{HELPER_TRAP}(ptr noundef %state, i64 noundef 0)"
                );
                out.push_str("  unreachable\n");
                out.push_str("}\n");
            }
            out.push('\n');
            let _ = writeln!(
                out,
                "define void @{}(i32 noundef %local_idx, ptr noundef %state) #0 {{",
                d.dispatcher_symbol
            );
            out.push_str("entry:\n");
            out.push_str("  %group = lshr i32 %local_idx, 6\n");
            out.push_str("  %slot = and i32 %local_idx, 63\n");
            out.push_str("  switch i32 %group, label %invalid [\n");
            for g in 0..num_buckets {
                let _ = writeln!(out, "    i32 {g}, label %b{g}");
            }
            out.push_str("  ]\n");
            for g in 0..num_buckets {
                let _ = writeln!(out, "b{g}:");
                let _ = writeln!(
                    out,
                    "  tail call void @{}_b{g}(i32 noundef %slot, ptr noundef %state)",
                    d.dispatcher_symbol
                );
                out.push_str("  ret void\n");
            }
            out.push_str("invalid:\n");
            let _ = writeln!(
                out,
                "  tail call void @{HELPER_TRAP}(ptr noundef %state, i64 noundef 0)"
            );
            out.push_str("  unreachable\n");
            out.push_str("}\n");
        } else {
            out.push('\n');
            let _ = writeln!(
                out,
                "define void @{}(i32 noundef %local_idx, ptr noundef %state) #0 {{",
                d.dispatcher_symbol
            );
            out.push_str("entry:\n");
            if sorted.is_empty() {
                let _ = writeln!(
                    out,
                    "  tail call void @{HELPER_TRAP}(ptr noundef %state, i64 noundef 0)"
                );
                out.push_str("  unreachable\n");
            } else {
                out.push_str("  switch i32 %local_idx, label %invalid [\n");
                for i in 0..sorted.len() {
                    let _ = writeln!(out, "    i32 {i}, label %f{i}");
                }
                out.push_str("  ]\n");
                for (i, func) in sorted.iter().enumerate() {
                    let _ = writeln!(out, "f{i}:");
                    let _ = writeln!(
                        out,
                        "  tail call void @{}(ptr noundef %state)",
                        func.symbol
                    );
                    out.push_str("  ret void\n");
                }
                out.push_str("invalid:\n");
                let _ = writeln!(
                    out,
                    "  tail call void @{HELPER_TRAP}(ptr noundef %state, i64 noundef 0)"
                );
                out.push_str("  unreachable\n");
            }
            out.push_str("}\n");
        }
    }
    // Target features are a function attribute in LLVM IR. Every definition gets `#0`: the
    // lifted functions already name it, internal helpers are tagged here (the wasm backend unifies
    // the features per module anyway). Atomics and bulk memory are added only when used.
    let extra = if support.contains(&Support::Atomics) {
        Some(ATOMICS_TARGET_FEATURES)
    } else if support.contains(&Support::Memmove) || support.contains(&Support::Memset) {
        Some(BULK_MEMORY_TARGET_FEATURES)
    } else {
        None
    };
    let attributes = match extra {
        None => LIFTED_FUNCTION_ATTRIBUTES.to_string(),
        Some(extra) => module_attributes(extra),
    };
    if has_untagged_definition(&out) {
        let mut tagged = String::with_capacity(out.len() + 64);
        for line in out.lines() {
            if line.starts_with("define ") && line.ends_with(" {") && !line.ends_with(" #0 {") {
                tagged.push_str(&line[..line.len() - 2]);
                tagged.push_str(" #0 {");
            } else {
                tagged.push_str(line);
            }
            tagged.push('\n');
        }
        out = tagged;
    }
    out.push('\n');
    let _ = writeln!(out, "attributes #0 = {{ {attributes} }}");
    if out.contains(", !tbaa !") {
        out.push('\n');
        out.push_str(TBAA_METADATA);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod attribute_preflight_tests {
    use super::has_untagged_definition;

    fn reference(text: &str) -> bool {
        text.lines().any(|line| {
            line.starts_with("define ") && line.ends_with(" {") && !line.ends_with(" #0 {")
        })
    }

    #[test]
    fn preflight_matches_line_semantics() {
        let lines = [
            "",
            "define void @f() {",
            "define void @f() #0 {",
            " define void @f() {",
            "define x { #0 {",
            "{ { {",
            "é{",
            "define x {\r",
            "define x {\r\n",
        ];
        let endings = ["", "\n", "\r\n", "\r"];
        for a in lines {
            for b in lines {
                for sep in endings {
                    for end in endings {
                        let input = format!("{a}{sep}{b}{end}");
                        assert_eq!(
                            has_untagged_definition(&input),
                            reference(&input),
                            "{input:?}"
                        );
                    }
                }
            }
        }
        let pathological = format!("{}\ndefine x #0 {{\n", "{".repeat(100_000));
        assert_eq!(
            has_untagged_definition(&pathological),
            reference(&pathological)
        );
    }
}
