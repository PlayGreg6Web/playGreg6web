//! MSVC x64 switch jump-table recovery.
//!
//! [`crate::discover`] hands over the instruction trace that ends in an unresolved indirect `jmp`:
//! the jump's block preceded by its chain of sole predecessors, with the direction taken through
//! every conditional branch between them. A backward slice over that trace matches the dispatch
//! shapes MSVC (and Clang-cl) emit for x64 `switch` statements:
//!
//! 1. **Image-base-relative / anchor-relative 32-bit offset tables** (`mov` unsigned or `movsxd`
//!    signed, `add` or `lea`, with base loaded in the same block or a predecessor, across register
//!    copies, `lea rTab, [rBase + table_rva]`, or Win64 non-volatile registers across calls):
//!    ```text
//!        cmp    ecx, N                              ; guard, usually in a predecessor block
//!        ja     default                             ; (or jae/jb/jbe/jg/jge/jl/jle, or `and` mask)
//!        movsxd rax, ecx                            ; optional zero/sign extension
//!        lea    rdx, [rip+__ImageBase]              ; or any section/anchor address
//!      [ movzx  eax, byte/word [rdx+rax*s+idx_rva] ]; optional two-level byte/word index table
//!        mov    ecx, dword ptr [rdx+rax*4+table_rva]; or `movsxd rcx, dword ptr [...]`
//!        add    rcx, rdx                            ; or `lea rcx, [rdx+rcx]`
//!        jmp    rcx
//!    ```
//! 2. **Table-relative 32-bit signed offset tables:**
//!    ```text
//!        lea    rdx, [rip+table_va]
//!        movsxd rax, dword ptr [rdx+rcx*4]
//!        add    rax, rdx
//!        jmp    rax
//!    ```
//! 3. **Absolute 64-bit pointer tables:**
//!    ```text
//!        lea    rdx, [rip+table_va]
//!        mov    rax, qword ptr [rdx+rcx*8] ; jmp rax
//!        ; or: jmp qword ptr [rdx+rcx*8]
//!    ```
//!
//! Register order, the choice of registers and interleaved unrelated instructions do not matter;
//! what is matched is the data flow. The number of entries read comes only from a proven bound:
//! a compare/test guard on the path with no clobber in between, a bitmask (`and`) or logical right
//! shift (`shr`), a zero-extension of a byte/word, or, for the second level, the largest entry of
//! a bounded byte/word index table. Every target must be decodable code owned by the same `.pdata`
//! function as the jump (or, for code no `.pdata` range covers, by none). Anything else leaves the
//! jump unresolved; nothing is guessed.

mod bounds;
mod cfg;
mod classify;
mod guards;
mod infer;
mod resolve;
mod slicer;
mod types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extended;
#[cfg(test)]
mod tests_merges;

/// Largest number of jump-table (or index-table) entries read for one dispatch.
pub const MAX_JUMP_TABLE_ENTRIES: u64 = 1 << 16;

/// Bound on nested slice steps (register copies, extensions, address chains) followed for one value.
const MAX_SLICE_DEPTH: u32 = 16;

/// Bound on total recursive slice visits per resolution/classification (guards against exponential
/// fan-out across `add`/`lea` DAGs).
const MAX_SLICE_STEPS: usize = 4096;

/// Bound on alias hops followed when matching a branch guard against an aliased register.
const MAX_ALIAS_DEPTH: u32 = 4;

/// Maximum number of distinct `!=` guard exclusions tracked per index bound.
const MAX_EXCLUDED_VALUES: usize = 8;

/// Bound on distinct shifted-guard groups tracked during a single `range_bound` scan.
const MAX_SHIFTED_GROUPS: usize = 8;

#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use self::cfg::resolve_in_cfg;
pub(crate) use self::cfg::resolve_in_subgraph;
pub(crate) use self::classify::classify;
pub(crate) use self::infer::is_fn_table;
#[allow(unused_imports)]
pub(crate) use self::infer::is_function_start;
#[cfg(test)]
pub(crate) use self::resolve::resolve;
pub(crate) use self::resolve::resolve_in;
pub(crate) use self::types::Step;
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use self::types::sorted_unique_targets;

#[cfg(test)]
use self::infer::{MAX_INFERRED_ENTRIES, infer_extent};
#[cfg(test)]
use self::slicer::Slicer;
#[cfg(test)]
use self::types::{
    EntryEncoding, checked_disp_add, checked_rip_target, mask, max_signed, min_signed, read,
    sign_extend,
};