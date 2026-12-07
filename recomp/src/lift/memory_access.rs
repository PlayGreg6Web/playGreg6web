//! Guest memory accesses under every [`MemoryModel`] (the translation seam; models and rules:
//! `lift/memory.rs`). With [`MemoryModel::Base`] every function here emits exactly the IR the
//! lifter emitted before the table models existed.

#[path = "memory_burst.rs"]
mod memory_burst;

pub(super) use memory_burst::{
    BURST_MAX_SPAN, BurstBase, BurstKey, BurstOverride, MAX_BURST_BASES, WindowBurst,
};

use super::{FunctionLifter, R, imm, parse_const};
use crate::lift::memory::{
    Decl, HELPER_GUEST_MEMMOVE, HELPER_GUEST_MEMSET, HELPER_GUEST_READ, MemoryModel,
    PAGE_TABLE_SYMBOL, SLOT_BYTES, SLOT_SHIFT, WINDOW_DIRTY_SYMBOL, WINDOW_TABLE_SYMBOL, Window,
    WindowCheck, helper_value_type, slow_store_helper, window_helper,
};
use crate::lift::{GuestBase, Support};

/// Maximum cumulative displacement from `rsp` allowed when propagating stack-pointer provenance
/// through non-`rsp` base registers (e.g. frame pointers `mov rbp, rsp; mov [rbp - 0x20], rax`).
pub(super) const STACK_FRAME_MAX_DISP: i64 = 0x10_0000;

/// Half of [`STACK_FRAME_MAX_DISP`]: bound for merged stack-frame offsets across non-identical
/// incoming paths so subsequent `[reg + disp]` accesses with `|disp| <= STACK_FRAME_HALF` stay
/// provably within [`STACK_FRAME_MAX_DISP`] of `entry_rsp`.
pub(super) const STACK_FRAME_HALF: i64 = STACK_FRAME_MAX_DISP / 2;

/// Proven stack-pointer displacement tracked for an SSA address value in [`FunctionLifter::stack_values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StackDisp {
    /// Exact displacement `d` from `rsp` (or `entry_rsp`).
    Exact(i64),
    /// Unknown displacement bounded by `|d| <= max_abs` (`0 <= max_abs <= STACK_FRAME_MAX_DISP`).
    Bounded(i64),
}

/// Maximum number of dynamic window translations cached simultaneously within one basic block.
const MAX_WINDOW_LOAD_CACHE: usize = 4;

/// Maximum number of dominating table slot-delta loads cached within one basic block.
const MAX_SLOT_DELTA_CACHE: usize = 8;

/// If `addr` is a lift-time constant integer literal (e.g. a RIP-relative global address from
/// `FunctionLifter::address`), returns its 64-bit guest VA.
pub(super) fn const_addr(addr: &str) -> Option<u64> {
    addr.parse::<i64>().ok().map(|v| v as u64)
}

/// Cached table slot delta (`@__playgta6_window_table[index]` or `@__playgta6_page_table[index]`)
/// loaded on the unconditional dominating path of the current basic block. Cleared at block
/// boundaries and any call/atomic/fence/helper.
#[derive(Clone)]
pub(super) struct CachedSlotDelta {
    pub(super) table: &'static str,
    pub(super) index: String,
    pub(super) delta: String,
}

/// Cached branch-free `WindowCheck::Select` translation for an address or provably aligned base
/// within the current basic block. Cleared at block boundaries and any call/atomic/fence/helper.
#[derive(Clone)]
pub(super) struct CachedSelectDelta {
    pub(super) addr: String,
    pub(super) align: u64,
    pub(super) inside: String,
    pub(super) rel: String,
    pub(super) raw: String,
    pub(super) delta: String,
    pub(super) dirty_marked_bytes: u64,
}

/// Cached dynamic `PageTable` translation within the current basic block. Cleared at block
/// boundaries and any call/atomic/fence/helper.
#[derive(Clone)]
pub(super) struct CachedPageAddr {
    pub(super) addr: String,
    pub(super) align: u64,
    pub(super) delta: String,
    pub(super) ptr: String,
    pub(super) verified_bytes: u64,
    /// Exact span (`<= SLOT_BYTES`, never `u64::MAX`) verified to stay within one contiguous slot
    /// translation when `fast_cond` holds (or unconditionally when `fast_cond` is `None`).
    pub(super) single_slot_bytes: u64,
    pub(super) fast_cond: Option<String>,
}

/// Cached translation of a dynamic address from a prior `guest_load`/`guest_store` in the same
/// basic block (`WindowCheck::Branch`): lets an immediate read-modify-write store
/// (e.g. `add [rcx], rax`), repeated access, or provably same-slot sub-range access reuse `delta`,
/// `inside`, `rel`, `ptr`, and prior dirty marks without a second window range check or table
/// lookup. Cleared on block boundaries and any call/atomic/fence/helper.
#[derive(Clone)]
pub(super) struct CachedWindowAddr {
    pub(super) addr: String,
    pub(super) align: u64,
    pub(super) inside: String,
    pub(super) rel: String,
    pub(super) delta: String,
    pub(super) ptr: String,
    pub(super) verified_bytes: u64,
    /// Exact span (`<= SLOT_BYTES`, never `u64::MAX`) verified to stay within one contiguous slot
    /// translation when `fast_cond` holds (or unconditionally when `fast_cond` is `None`).
    pub(super) single_slot_bytes: u64,
    pub(super) fast_cond: Option<String>,
    pub(super) dirty_marked_bytes: u64,
}

/// The last plain guest access (`guest_load`/`guest_store`): `value` is what guest memory holds at
/// `addr` (`bytes` wide, as `ty`) right after the IR emitted up to byte `at` of the body. A later
/// load of the same address takes `value` instead of reading memory again, provided nothing
/// emitted since then is a label or [`keeps_memory`] rejects it: the load is then in the same LLVM
/// block (so `value` dominates it) with no store, call, atomic or fence in between. On x86-TSO a
/// thread reads its own store back (store-to-load forwarding) and two reads with nothing between
/// them may see the same value, so this only picks one of the executions the guest allows; the
/// memory-model barriers (`LOOP_BARRIER`, `fence seq_cst`, #719/#722) end the forwarding.
pub(super) struct LastAccess {
    addr: String,
    ty: String,
    value: String,
    bytes: u64,
    at: usize,
}

/// Whether an emitted IR line leaves guest memory as it was and stays in the current LLVM block:
/// guest loads, arithmetic, intrinsics without memory effects and stores to the register/flag
/// allocas (`%rax`, `%cf`, ...) or the guest state (`%state.*`, never guest memory) qualify;
/// labels, terminators, calls, fences, atomics and every other store do not.
fn keeps_memory(line: &str) -> bool {
    const PURE_INTRINSICS: &[&str] = &[
        "@llvm.ctpop.",
        "@llvm.ctlz.",
        "@llvm.cttz.",
        "@llvm.bswap.",
        "@llvm.fshl.",
        "@llvm.fshr.",
        "@llvm.abs.",
        "@llvm.smax.",
        "@llvm.smin.",
        "@llvm.umax.",
        "@llvm.umin.",
        ".with.overflow.",
        "@llvm.sqrt.",
        "@llvm.rint.",
        "@llvm.floor.",
        "@llvm.ceil.",
        "@llvm.trunc.",
        "@llvm.sadd.sat.",
        "@llvm.uadd.sat.",
        "@llvm.ssub.sat.",
        "@llvm.usub.sat.",
        "@llvm.fptosi.sat.",
        "@llvm.wasm.swizzle",
        "@llvm.wasm.narrow.",
        "@llvm.wasm.dot",
        "@llvm.wasm.avgr.",
        "@llvm.wasm.bitmask.",
        "@llvm.wasm.extadd.pairwise.",
        "@llvm.wasm.bitselect.",
        "@llvm.wasm.q15mulr.",
        "@llvm.wasm.anytrue.",
        "@__playgta6_umul128(",
        "@__playgta6_pdep(",
        "@__playgta6_pext(",
        "@__playgta6_crc32c_u8(",
        "@__playgta6_crc32c_u16(",
        "@__playgta6_crc32c_u32(",
        "@__playgta6_clmul(",
        "@__playgta6_fma_f64(",
        "@__playgta6_aes_sub_bytes(",
        "@__playgta6_aes_inv_sub_bytes(",
        "@__playgta6_pcmpstr(",
    ];
    let Some(code) = line.strip_prefix("  ") else {
        return false;
    };
    let rhs = code.split_once(" = ").map_or(code, |(_, rhs)| rhs);
    let op = rhs.split(' ').next().unwrap_or_default();
    match op {
        "load" => !rhs.starts_with("load atomic") && !rhs.starts_with("load volatile"),
        "store" => {
            !rhs.starts_with("store atomic")
                && !rhs.starts_with("store volatile")
                && rhs.rsplit_once(", ptr %").is_some_and(|(_, ptr)| {
                    !ptr.starts_with('t') && !ptr.contains(',') && !ptr.contains(' ')
                })
        }
        "call" | "tail" => PURE_INTRINSICS.iter().any(|f| rhs.contains(f)),
        "fence" | "atomicrmw" | "cmpxchg" | "br" | "switch" | "ret" | "unreachable"
        | "indirectbr" | "invoke" | "resume" | "callbr" => false,
        _ => true,
    }
}

/// `!prof` of a branch whose first successor is rarely taken.
pub(super) const UNLIKELY: &str = "!prof !{!\"branch_weights\", i32 1, i32 2000}";
/// `!prof` of a branch whose first successor is almost always taken.
pub(super) const LIKELY: &str = "!prof !{!\"branch_weights\", i32 2000, i32 1}";

/// One guest access: what to do with the translated address.
enum Access<'v> {
    Load { ty: &'v str },
    Store { ty: &'v str, value: &'v str },
}

/// O37: how a write through [`FunctionLifter::guest_ptr_write`] marks its window slot.
pub(super) enum WriteMark {
    /// No window (or a stack-pointer-relative access, which never reaches it).
    None,
    /// Branch-free window check: always store the mark (the spare entry outside the window).
    Always(String),
    /// Branching window check: mark slot `index` when `inside` holds.
    Inside { inside: String, index: String },
}

/// Values of the branch-free window translation ([`WindowCheck::Select`]) of one address.
struct SelectDelta {
    /// `rel < size`: the address is inside the window.
    inside: String,
    /// `addr - W`.
    rel: String,
    /// `rel >> SLOT_SHIFT`, the slot of an in-window address.
    raw: String,
    /// What to add to the address for its host address.
    delta: String,
}

impl FunctionLifter<'_> {
    /// Returns the `i64` flat base value for `base`, hoisting the invariant load of
    /// `@__playgta6_guest_base` once into `entry:` per function.
    fn flat_base_val(&mut self, base: GuestBase) -> String {
        match base {
            GuestBase::Constant(c) => imm(c, 64),
            GuestBase::Symbol => {
                self.support.insert(Support::GuestBase);
                if let Some(name) = &self.guest_base {
                    return name.clone();
                }
                let name = self.fresh_name();
                self.guest_base = Some(name.clone());
                name
            }
        }
    }

    /// `host = addr + base` as an `i64` (today's translation).
    fn flat_host(&mut self, addr: &str, base: GuestBase) -> String {
        match base {
            GuestBase::Constant(0) => addr.to_string(),
            GuestBase::Constant(base) => {
                self.val_raw(&format!("add i64 {addr}, {}", imm(base, 64)))
            }
            GuestBase::Symbol => {
                let base_val = self.flat_base_val(GuestBase::Symbol);
                if addr == "0" {
                    base_val
                } else {
                    self.val(&format!("add i64 {addr}, {base_val}"))
                }
            }
        }
    }

    /// Returns `(root_ssa, disp, align)` when `addr` is provably `root_ssa + disp` with
    /// `root_ssa` aligned to power-of-two `align` (`2 <= align <= SLOT_BYTES`) and
    /// `0 <= disp` with `disp + bytes <= align`. Under these conditions, `[addr, addr + bytes)`
    /// cannot wrap or straddle a 64 KiB slot boundary and lies in the exact same 64 KiB slot
    /// (and on the same side of any 64 KiB-aligned window `[W, W + S)`) as `root_ssa`.
    fn aligned_slot_base(&self, addr: &str, bytes: u64) -> Option<(String, u64, u64)> {
        if bytes == 0 || bytes > SLOT_BYTES || !addr.starts_with('%') {
            return None;
        }
        let (root, off) = self.affine_root(addr);
        if off < 0 || !root.starts_with('%') {
            return None;
        }
        let disp = off as u64;
        let nz = self.nonzero_bits(&root, 64);
        let tz = nz.trailing_zeros().min(SLOT_SHIFT);
        if tz == 0 {
            return None;
        }
        let align = 1u64 << tz;
        let end = disp.checked_add(bytes)?;
        (end <= align).then_some((root, disp, align))
    }

    /// True when the window's base and size are 64 KiB-aligned so any power-of-2 aligned span
    /// `<= SLOT_BYTES` stays strictly on one side of `[w.base, w.base + w.size)`.
    fn window_is_slot_aligned(w: Window) -> bool {
        (w.base & (SLOT_BYTES - 1)) == 0 && (w.size & (SLOT_BYTES - 1)) == 0
    }

    /// Delta of the table slot `index` (an ordinary load: entries change at run time). Reuses any
    /// dominating load of the exact same `(table, index)` already cached in this basic block.
    fn table_delta(&mut self, table: &str, index: &str) -> String {
        if let Some(cached) = self
            .slot_delta_cache
            .iter()
            .find(|c| c.table == table && c.index == index)
        {
            return cached.delta.clone();
        }
        let entry = self.val(&format!("getelementptr i64, ptr @{table}, i64 {index}"));
        self.val(&format!("load i64, ptr {entry}, align 8"))
    }

    /// Like [`Self::table_delta`], and records the loaded delta in `slot_delta_cache`.
    /// MUST ONLY be called on the unconditional dominating path of the current basic block so the
    /// cached SSA value dominates every subsequent use in the block.
    fn cached_table_delta(&mut self, table: &'static str, index: &str) -> String {
        if let Some(cached) = self
            .slot_delta_cache
            .iter()
            .find(|c| c.table == table && c.index == index)
        {
            return cached.delta.clone();
        }
        let entry = self.val(&format!("getelementptr i64, ptr @{table}, i64 {index}"));
        let delta = self.val(&format!("load i64, ptr {entry}, align 8"));
        if self.slot_delta_cache.len() >= MAX_SLOT_DELTA_CACHE {
            self.slot_delta_cache.remove(0);
        }
        self.slot_delta_cache.push(CachedSlotDelta {
            table,
            index: index.to_string(),
            delta: delta.clone(),
        });
        delta
    }

    /// Window table entry of the in-window offset `rel` ([`Self::window_offset`]).
    fn window_entry(&mut self, rel: &str) -> String {
        let offset = self.window_offset(rel);
        self.window_entry_at(&offset)
    }

    /// Byte offset of the table entry of window offset `rel`: `(rel >>a (SLOT_SHIFT - 3)) & -8`,
    /// equal to `(rel >> SLOT_SHIFT) * 8` for every `rel < 2^63` (every in-window offset; the
    /// value is only used behind the window test or discarded by a `select` on it).
    /// The scaled index `getelementptr i64, ..., rel >> 16` lowers on wasm to
    /// `(rel >> 13) & 0x7fff_ffff_ffff_fff8`, a 9-byte `i64.const` per window check. The
    /// arithmetic shift leaves the high bits unknown, so the `-8` stays a 1-byte constant, or
    /// shrinks to the range the window test proves (`0x3f_fff8`, 4 bytes) behind a branch.
    fn window_offset(&mut self, rel: &str) -> String {
        let shifted = self.val(&format!("ashr i64 {rel}, {}", SLOT_SHIFT - 3));
        self.val(&format!("and i64 {shifted}, -8"))
    }

    /// Window table entry at byte offset `offset` (a multiple of 8).
    fn window_entry_at(&mut self, offset: &str) -> String {
        let entry = self.val(&format!(
            "getelementptr i8, ptr @{WINDOW_TABLE_SYMBOL}, i64 {offset}"
        ));
        self.val(&format!("load i64, ptr {entry}, align 8"))
    }

    /// Page-table slot index of `addr`, clamped to the trap entry `pages`.
    fn page_index(&mut self, addr: &str, pages: u64) -> String {
        self.support.insert(Support::Memory(Decl::PageTable));
        let raw = self.val(&format!("lshr i64 {addr}, {SLOT_SHIFT}"));
        let inside = self.val(&format!("icmp ult i64 {raw}, {pages}"));
        self.val(&format!("select i1 {inside}, i64 {raw}, i64 {pages}"))
    }

    /// O37/R57: marks window slot `index` written (`__playgta6_window_dirty[index] = 1`, an atomic
    /// release store of one byte), skipping the atomic store when the slot is already marked.
    /// On wasm64, `store atomic i8 release` lowers to `i32.atomic.store8` (`LOCK XCHG` in V8
    /// TurboFan), while `load atomic i8 monotonic` lowers to a 1-cycle `movzx`, cutting serializing
    /// fences to at most once per 64 KiB slot per flush. Emitted after the store it reports;
    /// terminates the current block by branching to `done` and returns the two predecessor labels
    /// that branch to `done`.
    fn window_mark_then_br(&mut self, index: &str, done: &str) -> [String; 2] {
        self.support.insert(Support::Memory(Decl::WindowDirty));
        // Atomic load/store: the module needs the atomics target feature (shared memory).
        self.support.insert(Support::Atomics);
        let m = self.val(&format!(
            "getelementptr i8, ptr @{WINDOW_DIRTY_SYMBOL}, i64 {index}"
        ));
        let cur = self.val(&format!("load atomic i8, ptr {m} monotonic, align 1"));
        let clean = self.val(&format!("icmp eq i8 {cur}, 0"));
        let pred = self.current_block.clone();
        let set = self.new_label("gms");
        self.emit(&format!(
            "br i1 {clean}, label %{set}, label %{done}, {UNLIKELY}"
        ));
        self.start_internal_block(&set);
        self.emit(&format!("store atomic i8 1, ptr {m} release, align 1"));
        self.emit(&format!("br label %{done}"));
        [pred, set]
    }

    /// O37/R57: marks window slot `index` written and continues in a fresh join block.
    fn window_mark(&mut self, index: &str) {
        let done = self.new_label("gmd");
        self.window_mark_then_br(index, &done);
        self.start_internal_block(&done);
    }

    /// O37: [`Self::guest_ptr`] for an access that writes (atomics, `lock`ed bit operations).
    /// After the write the caller passes the returned mark to [`Self::finish_write`], which marks
    /// the window slot written: in its own rarely taken block for the branching window check, as an
    /// unconditional store (the spare entry outside the window) for the branch-free one, nothing
    /// for models without a window.
    pub(super) fn guest_ptr_write(&mut self, addr: &str) -> (String, WriteMark) {
        match self.memory {
            MemoryModel::Windowed(w)
                if !(self.stack_flat().is_some() && self.stack_values.contains_key(addr)) =>
            {
                if let Some(va) = const_addr(addr) {
                    let rel = va.wrapping_sub(w.base);
                    if rel >= w.size {
                        return (self.guest_ptr(addr), WriteMark::None);
                    }
                    let slot = imm(rel >> SLOT_SHIFT, 64);
                    return (self.guest_ptr(addr), WriteMark::Always(slot));
                }
                let spare = w.size >> SLOT_SHIFT;
                if w.check == WindowCheck::Select {
                    // The translation's own window test and slot index feed the mark.
                    let (
                        SelectDelta {
                            inside, raw, delta, ..
                        },
                        _,
                        _,
                    ) = self.window_select_delta_cached(addr, 1, w);
                    let host = self.val(&format!("add i64 {addr}, {delta}"));
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    let index = self.val(&format!("select i1 {inside}, i64 {raw}, i64 {spare}"));
                    return (ptr, WriteMark::Always(index));
                }
                let (inside, rel) = self.window_test(addr, w);
                let raw = self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
                let ptr = self.guest_ptr(addr);
                (ptr, WriteMark::Inside { inside, index: raw })
            }
            _ => (self.guest_ptr(addr), WriteMark::None),
        }
    }

    /// O37: emits the mark [`Self::guest_ptr_write`] returned, after the write.
    pub(super) fn finish_write(&mut self, mark: WriteMark) {
        match mark {
            WriteMark::None => {}
            WriteMark::Always(index) => self.window_mark(&index),
            WriteMark::Inside { inside, index } => {
                let mark_block = self.new_label("gm");
                let cont = self.new_label("gmc");
                self.emit(&format!(
                    "br i1 {inside}, label %{mark_block}, label %{cont}, {UNLIKELY}"
                ));
                self.start_internal_block(&mark_block);
                self.window_mark_then_br(&index, &cont);
                self.start_internal_block(&cont);
            }
        }
    }

    /// Computes a host pointer for `addr` given a cached `(base_ptr, delta)` and offset `disp`.
    fn host_ptr_with_delta(&mut self, addr: &str, delta: &str, base_ptr: &str, disp: u64) -> String {
        if disp == 0 {
            base_ptr.to_string()
        } else {
            let host = self.val(&format!("add i64 {addr}, {delta}"));
            self.val(&format!("inttoptr i64 {host} to ptr"))
        }
    }

    /// Looks up a cached `WindowCheck::Branch` translation covering `[addr, addr + bytes)`.
    /// Returns `(cache_index, disp_from_cached_base, is_aligned_single_slot)`.
    fn find_cached_window_addr(
        &self,
        addr: &str,
        bytes: u64,
        w: Window,
    ) -> Option<(usize, u64, bool)> {
        if bytes == 0 {
            return None;
        }
        if let Some((i, c)) = self
            .window_load_cache
            .iter()
            .enumerate()
            .find(|(_, c)| self.relative_offset(&c.addr, addr) == Some(0) && bytes <= c.verified_bytes)
        {
            let aligned_single = c.align > 1 && bytes <= c.align;
            return Some((i, 0, aligned_single));
        }
        if Self::window_is_slot_aligned(w) {
            for (i, c) in self.window_load_cache.iter().enumerate() {
                if let Some(disp) = self.relative_offset(&c.addr, addr)
                    && disp < c.single_slot_bytes
                    && disp
                        .checked_add(bytes)
                        .is_some_and(|end| end <= c.single_slot_bytes)
                {
                    let aligned_single =
                        c.align > 1 && disp.checked_add(bytes).is_some_and(|end| end <= c.align);
                    return Some((i, disp, aligned_single));
                }
            }
            if let Some((root, disp, align)) = self.aligned_slot_base(addr, bytes)
                && let Some((i, _)) = self.window_load_cache.iter().enumerate().find(|(_, c)| {
                    c.addr == root
                        && c.fast_cond.is_none()
                        && c.align >= align
                        && disp.checked_add(bytes).is_some_and(|end| end <= c.align)
                })
            {
                return Some((i, disp, true));
            }
        }
        None
    }

    /// Looks up a cached `PageTable` translation covering `[addr, addr + bytes)`.
    /// Returns `(cache_index, disp_from_cached_base)`.
    fn find_cached_page_addr(&self, addr: &str, bytes: u64) -> Option<(usize, u64)> {
        if bytes == 0 {
            return None;
        }
        if let Some((i, _)) = self
            .page_addr_cache
            .iter()
            .enumerate()
            .find(|(_, c)| self.relative_offset(&c.addr, addr) == Some(0) && bytes <= c.verified_bytes)
        {
            return Some((i, 0));
        }
        for (i, c) in self.page_addr_cache.iter().enumerate() {
            if let Some(disp) = self.relative_offset(&c.addr, addr)
                && disp < c.single_slot_bytes
                && disp
                    .checked_add(bytes)
                    .is_some_and(|end| end <= c.single_slot_bytes)
            {
                return Some((i, disp));
            }
        }
        if let Some((root, disp, align)) = self.aligned_slot_base(addr, bytes)
            && let Some((i, _)) = self.page_addr_cache.iter().enumerate().find(|(_, c)| {
                c.addr == root
                    && c.fast_cond.is_none()
                    && c.align >= align
                    && disp.checked_add(bytes).is_some_and(|end| end <= c.align)
            })
        {
            return Some((i, disp));
        }
        None
    }

    /// Inserts `entry` into `window_load_cache` (replacing any prior entry for the same `addr`).
    fn push_window_load_cache(&mut self, entry: CachedWindowAddr) {
        self.window_load_cache.retain(|c| c.addr != entry.addr);
        if self.window_load_cache.len() >= MAX_WINDOW_LOAD_CACHE {
            self.window_load_cache.remove(0);
        }
        self.window_load_cache.push(entry);
    }

    /// Inserts `entry` into `page_addr_cache` (replacing any prior entry for the same `addr`).
    fn push_page_addr_cache(&mut self, entry: CachedPageAddr) {
        self.page_addr_cache.retain(|c| c.addr != entry.addr);
        if self.page_addr_cache.len() >= MAX_WINDOW_LOAD_CACHE {
            self.page_addr_cache.remove(0);
        }
        self.page_addr_cache.push(entry);
    }

    /// The translation seam for accesses that never straddle a 64 KiB slot (naturally aligned:
    /// atomics, single bytes) and for address-only uses.
    pub(super) fn guest_ptr(&mut self, addr: &str) -> String {
        let host = match self.memory {
            MemoryModel::Base(base) => self.flat_host(addr, base),
            _ if self.stack_flat().is_some() && self.stack_values.contains_key(addr) => {
                let base = self.stack_flat().unwrap_or_default();
                self.flat_host(addr, base)
            }
            MemoryModel::PageTable { pages, .. } => {
                if let Some((idx, disp)) = self.find_cached_page_addr(addr, 1)
                    && self.page_addr_cache[idx].fast_cond.is_none()
                {
                    let delta = self.page_addr_cache[idx].delta.clone();
                    let ptr = self.page_addr_cache[idx].ptr.clone();
                    return self.host_ptr_with_delta(addr, &delta, &ptr, disp);
                }
                let index = if let Some(va) = const_addr(addr) {
                    self.support.insert(Support::Memory(Decl::PageTable));
                    imm((va >> SLOT_SHIFT).min(pages), 64)
                } else {
                    self.page_index(addr, pages)
                };
                let delta = self.cached_table_delta(PAGE_TABLE_SYMBOL, &index);
                self.val(&format!("add i64 {addr}, {delta}"))
            }
            MemoryModel::Windowed(w) if const_addr(addr).is_some() => {
                let va = const_addr(addr).unwrap();
                let rel = va.wrapping_sub(w.base);
                if rel >= w.size {
                    self.flat_host(addr, w.flat)
                } else {
                    self.support.insert(Support::Memory(Decl::WindowTable));
                    let slot = imm(rel >> SLOT_SHIFT, 64);
                    let delta = self.cached_table_delta(WINDOW_TABLE_SYMBOL, &slot);
                    self.val(&format!("add i64 {addr}, {delta}"))
                }
            }
            MemoryModel::Windowed(w) if w.check == WindowCheck::Select => {
                let (SelectDelta { delta, .. }, _, _) =
                    self.window_select_delta_cached(addr, 1, w);
                self.val(&format!("add i64 {addr}, {delta}"))
            }
            MemoryModel::Windowed(w) => {
                if let Some((idx, disp, _)) = self.find_cached_window_addr(addr, 1, w)
                    && self.window_load_cache[idx].fast_cond.is_none()
                {
                    let delta = self.window_load_cache[idx].delta.clone();
                    let ptr = self.window_load_cache[idx].ptr.clone();
                    return self.host_ptr_with_delta(addr, &delta, &ptr, disp);
                }
                let (inside, rel) = self.window_test(addr, w);
                let pred = self.current_block.clone();
                let flat_base = self.flat_base_val(w.flat);
                let win = self.new_label("gw");
                let join = self.new_label("gj");
                self.emit(&format!(
                    "br i1 {inside}, label %{win}, label %{join}, {UNLIKELY}"
                ));
                self.start_internal_block(&win);
                let delta_win = self.window_entry(&rel);
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                let delta = self.val(&format!(
                    "phi i64 [ {flat_base}, %{pred} ], [ {delta_win}, %{win} ]"
                ));
                self.val(&format!("add i64 {addr}, {delta}"))
            }
        };
        self.val(&format!("inttoptr i64 {host} to ptr"))
    }

    /// Branch-free window delta ([`WindowCheck::Select`]): the table entry of the slot (entry 0
    /// for addresses outside the window, which keeps the load in bounds) or the flat base.
    /// Its window test and slot index stay available for the write marks ([`Self::select_marks`]).
    fn window_select_delta(&mut self, addr: &str, w: Window) -> SelectDelta {
        let (inside, rel) = self.window_test(addr, w);
        let raw = self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
        let offset = self.window_offset(&rel);
        let offset = self.val(&format!("select i1 {inside}, i64 {offset}, i64 0"));
        let entry = self.window_entry_at(&offset);
        let flat = self.flat_base_val(w.flat);
        let delta = self.val(&format!("select i1 {inside}, i64 {entry}, i64 {flat}"));
        SelectDelta {
            inside,
            rel,
            raw,
            delta,
        }
    }

    /// Intra-block cached [`Self::window_select_delta`]: reuses the loaded window slot delta for
    /// repeated accesses to `addr` or provably same-slot aligned accesses `[root + disp]`.
    /// Returns `(SelectDelta, cache_index, aligned_single_slot)`.
    fn window_select_delta_cached(
        &mut self,
        addr: &str,
        bytes: u64,
        w: Window,
    ) -> (SelectDelta, usize, bool) {
        if let Some((idx, c)) = self
            .window_select_cache
            .iter()
            .enumerate()
            .find(|(_, c)| c.addr == addr)
        {
            let aligned_single = c.align > 1 && bytes <= c.align;
            return (
                SelectDelta {
                    inside: c.inside.clone(),
                    rel: c.rel.clone(),
                    raw: c.raw.clone(),
                    delta: c.delta.clone(),
                },
                idx,
                aligned_single,
            );
        }
        let aligned = Self::window_is_slot_aligned(w)
            .then(|| self.aligned_slot_base(addr, bytes))
            .flatten();
        if let Some((ref root, disp, align)) = aligned
            && let Some((idx, c)) = self.window_select_cache.iter().enumerate().find(|(_, c)| {
                c.addr == *root
                    && c.align >= align
                    && disp.checked_add(bytes).is_some_and(|end| end <= c.align)
            })
        {
            return (
                SelectDelta {
                    inside: c.inside.clone(),
                    rel: c.rel.clone(),
                    raw: c.raw.clone(),
                    delta: c.delta.clone(),
                },
                idx,
                true,
            );
        }
        let (key_addr, align, aligned_single) = match aligned {
            Some((root, _, align)) => (root, align, true),
            None => (addr.to_string(), 1, false),
        };
        let sel = self.window_select_delta(&key_addr, w);
        if self.window_select_cache.len() >= MAX_WINDOW_LOAD_CACHE {
            self.window_select_cache.remove(0);
        }
        let idx = self.window_select_cache.len();
        self.window_select_cache.push(CachedSelectDelta {
            addr: key_addr,
            align,
            inside: sel.inside.clone(),
            rel: sel.rel.clone(),
            raw: sel.raw.clone(),
            delta: sel.delta.clone(),
            dirty_marked_bytes: 0,
        });
        (sel, idx, aligned_single)
    }

    /// Window path of [`WindowCheck::Outline`]: one call of the module's helper for this width.
    fn window_outlined(
        &mut self,
        addr: &str,
        bytes: u64,
        base: u64,
        access: &Access<'_>,
    ) -> Option<String> {
        let vty = helper_value_type(bytes);
        let width = u8::try_from(bytes).unwrap_or(u8::MAX);
        match access {
            Access::Load { ty } => {
                if bytes > 1 {
                    self.support.insert(Support::Memory(Decl::Read));
                }
                self.support
                    .insert(Support::Memory(Decl::WindowLoad { bytes: width, base }));
                let name = window_helper(false, bytes, base);
                let raw = self.val(&format!("call {vty} @{name}(i64 {addr})"));
                Some(if *ty == vty {
                    raw
                } else {
                    self.val(&format!("bitcast {vty} {raw} to {ty}"))
                })
            }
            Access::Store { ty, value } => {
                if bytes > 1 {
                    self.support.insert(Support::Memory(Decl::Write));
                }
                self.support
                    .insert(Support::Memory(Decl::WindowStore { bytes: width, base }));
                self.support.insert(Support::Memory(Decl::WindowDirty));
                self.support.insert(Support::Atomics);
                let name = window_helper(true, bytes, base);
                let raw = if *ty == vty {
                    (*value).to_string()
                } else {
                    self.val(&format!("bitcast {ty} {value} to {vty}"))
                };
                self.emit(&format!("call void @{name}(i64 {addr}, {vty} {raw})"));
                None
            }
        }
    }

    /// `(inside, va - W)` for the window check, cached per address within the current basic block
    /// so same-address RMW / repeated accesses reuse the range check without recomputing `sub` +
    /// `icmp ult` with 64-bit immediates.
    fn window_test(&mut self, addr: &str, w: Window) -> (String, String) {
        self.support.insert(Support::Memory(Decl::WindowTable));
        if let Some((_, inside, rel)) = self.window_test_cache.iter().find(|(a, _, _)| a == addr) {
            return (inside.clone(), rel.clone());
        }
        let rel = self.val(&format!("sub i64 {addr}, {}", imm(w.base, 64)));
        let inside = self.val(&format!("icmp ult i64 {rel}, {}", imm(w.size, 64)));
        if self.window_test_cache.len() >= 8 {
            self.window_test_cache.remove(0);
        }
        self.window_test_cache
            .push((addr.to_string(), inside.clone(), rel.clone()));
        (inside, rel)
    }

    /// True if `[a1, a1 + s1)` and `[a2, a2 + s2)` are provably disjoint in guest physical memory
    /// (including 64-bit wrap-around and, for table models, arbitrary 64 KiB slot aliasing):
    /// either both are constant VAs, or both share the same canonical affine base SSA value with
    /// non-overlapping displacements.
    fn are_addrs_disjoint(&self, a1: &str, s1: u64, a2: &str, s2: u64) -> bool {
        if s1 == 0 || s2 == 0 {
            return false;
        }
        let (off1, off2, both_const) = match (const_addr(a1), const_addr(a2)) {
            (Some(c1), Some(c2)) => (c1, c2, true),
            (None, None) => {
                let (b1, o1) = self.affine_root(a1);
                let (b2, o2) = self.affine_root(a2);
                if b1 != b2 {
                    return false;
                }
                (o1 as u64, o2 as u64, false)
            }
            _ => return false,
        };
        let d = off2.wrapping_sub(off1);
        if !(d >= s1 && d.wrapping_neg() >= s2) {
            return false;
        }
        let flat_linear = match self.memory {
            MemoryModel::Base(_) => true,
            _ if self.stack_flat().is_some()
                && self.stack_values.contains_key(a1)
                && self.stack_values.contains_key(a2) =>
            {
                true
            }
            MemoryModel::Windowed(w) if both_const => {
                let out = |va: u64, len: u64| {
                    let end = va.wrapping_add(len);
                    let win_end = w.base.wrapping_add(w.size);
                    end > va && (va >= win_end || end <= w.base)
                };
                out(off1, s1) && out(off2, s2)
            }
            _ => false,
        };
        if flat_linear {
            return true;
        }
        // Under 64 KiB page/window tables, two distinct VAs at the same page offset could map to
        // the same physical page (e.g. ring-buffer double-mapping). Requiring disjoint offsets
        // modulo 64 KiB guarantees zero physical aliasing across all valid table mappings.
        let d_slot = d & (SLOT_BYTES - 1);
        d_slot >= s1 && (SLOT_BYTES - d_slot) >= s2
    }

    /// Scalar integer width of an LLVM type (`i8`, `i16`, `i32`, `i64`), or `None` for vectors/FP.
    fn scalar_int_bits(ty: &str) -> Option<u32> {
        match ty {
            "i8" => Some(8),
            "i16" => Some(16),
            "i32" => Some(32),
            "i64" => Some(64),
            _ => None,
        }
    }

    /// Drops `mem_cache` entries invalidated by any non-memory-preserving IR line emitted since
    /// their `at` position.
    fn prune_mem_cache(&mut self) {
        let body = &self.body;
        self.mem_cache.retain(|e| {
            body.get(e.at..)
                .is_some_and(|since| since.lines().all(keeps_memory))
        });
    }

    /// True if `ty` is a first-class non-pointer, non-aggregate LLVM value type that can be
    /// `bitcast` to another equal-size type of the same kind (scalars/floats/SIMD vectors).
    fn is_bitcastable_val_ty(ty: &str) -> bool {
        !ty.is_empty() && ty != "ptr" && !ty.starts_with('{') && !ty.starts_with('[')
    }

    /// Relative byte offset `sub_addr - base_addr` when both addresses are constants or share the
    /// same canonical affine base SSA value.
    fn relative_offset(&self, base_addr: &str, sub_addr: &str) -> Option<u64> {
        if base_addr == sub_addr {
            return Some(0);
        }
        match (const_addr(base_addr), const_addr(sub_addr)) {
            (Some(c1), Some(c2)) => Some(c2.wrapping_sub(c1)),
            (None, None) => {
                let (b1, o1) = self.affine_root(base_addr);
                let (b2, o2) = self.affine_root(sub_addr);
                (b1 == b2).then(|| (o2 as u64).wrapping_sub(o1 as u64))
            }
            _ => None,
        }
    }

    /// Loads `ty` (`bytes` wide, `align 1`) from guest address `addr`.
    pub(super) fn guest_load(&mut self, addr: &str, ty: &str, bytes: u64) -> String {
        self.prune_mem_cache();
        // Exact match (newest first), matching equivalent affine addresses even when an
        // intervening internal block cleared `cse` (e.g. `[rsp+8]` before/after a branching load).
        if let Some(entry) = self.mem_cache.iter().rev().find(|e| {
            e.ty == ty && e.bytes == bytes && self.relative_offset(&e.addr, addr) == Some(0)
        }) {
            return entry.value.clone();
        }
        // Same-size bitcast match (e.g. `<2 x i64>` <-> `<4 x float>`, `i32` <-> `float`).
        if Self::is_bitcastable_val_ty(ty)
            && let Some((src_ty, src_val)) = self.mem_cache.iter().rev().find_map(|e| {
                (e.bytes == bytes
                    && Self::is_bitcastable_val_ty(&e.ty)
                    && self.relative_offset(&e.addr, addr) == Some(0))
                .then(|| (e.ty.clone(), e.value.clone()))
            })
        {
            if src_val == "zeroinitializer" && ty.starts_with('<') {
                return "zeroinitializer".to_string();
            }
            return self.val(&format!("bitcast {src_ty} {src_val} to {ty}"));
        }
        // Sub-element little-endian forwarding from any wider cached access covering
        // `[addr, addr + bytes)` at a statically known byte offset `delta`.
        let sub_match = self.mem_cache.iter().rev().find_map(|e| {
            if e.bytes <= bytes {
                return None;
            }
            let delta = self.relative_offset(&e.addr, addr)?;
            if delta >= e.bytes || !delta.checked_add(bytes).is_some_and(|end| end <= e.bytes) {
                return None;
            }
            // 1. Wider scalar integer -> narrower scalar integer or 32-bit float at any byte offset.
            if let Some(sb) = Self::scalar_int_bits(&e.ty) {
                let db = Self::scalar_int_bits(ty).or_else(|| (ty == "float").then_some(32));
                if let Some(db) = db
                    && sb > db
                {
                    return Some((0u8, e.ty.clone(), e.value.clone(), delta, sb, db));
                }
            }
            // 2. 16-byte SIMD vector -> aligned scalar lane (`i8`/`i16`/`i32`/`i64`/`float`/`double`).
            if e.bytes == 16
                && e.ty.starts_with('<')
                && matches!(ty, "i8" | "i16" | "i32" | "i64" | "float" | "double")
                && delta % bytes == 0
            {
                return Some((1u8, e.ty.clone(), e.value.clone(), delta, 0, 0));
            }
            // 3. 32-byte AVX `<4 x i64>` -> 16-byte half at offset 0 or 16.
            if e.bytes == 32
                && e.ty == "<4 x i64>"
                && bytes == 16
                && (delta == 0 || delta == 16)
                && Self::is_bitcastable_val_ty(ty)
            {
                return Some((2u8, e.ty.clone(), e.value.clone(), delta, 0, 0));
            }
            None
        });
        if let Some((kind, src_ty, src_val, delta, _sb, db)) = sub_match {
            match kind {
                0 => {
                    let shifted = if delta == 0 {
                        src_val
                    } else {
                        self.val(&format!("lshr {src_ty} {src_val}, {}", delta * 8))
                    };
                    let narrow = self.val(&format!("trunc {src_ty} {shifted} to i{db}"));
                    if ty == "float" {
                        return self.val(&format!("bitcast i32 {narrow} to float"));
                    }
                    return narrow;
                }
                1 => {
                    if src_val == "zeroinitializer" {
                        return if matches!(ty, "float" | "double") {
                            "0.0".to_string()
                        } else {
                            "0".to_string()
                        };
                    }
                    let lanes = 16 / bytes;
                    let lane_idx = delta / bytes;
                    let vec_ty = format!("<{lanes} x {ty}>");
                    let vec = if src_ty == vec_ty {
                        src_val
                    } else {
                        self.val(&format!("bitcast {src_ty} {src_val} to {vec_ty}"))
                    };
                    return self.val(&format!("extractelement {vec_ty} {vec}, i32 {lane_idx}"));
                }
                _ => {
                    if src_val == "zeroinitializer" && ty.starts_with('<') {
                        return "zeroinitializer".to_string();
                    }
                    let mask = if delta == 0 {
                        "<i32 0, i32 1>"
                    } else {
                        "<i32 2, i32 3>"
                    };
                    let half = self.val(&format!(
                        "shufflevector <4 x i64> {src_val}, <4 x i64> poison, <2 x i32> {mask}"
                    ));
                    if ty == "<2 x i64>" {
                        return half;
                    }
                    return self.val(&format!("bitcast <2 x i64> {half} to {ty}"));
                }
            }
        }
        let value = self
            .guest_access(addr, bytes, Access::Load { ty })
            .unwrap_or_default();
        // `guest_access` for a load is a single-entry, single-exit read-only hammock (zero guest
        // writes, fences, atomics, or guest calls), so every `mem_cache` entry that survived
        // `prune_mem_cache()` before the load still dominates the join block and holds the same
        // guest memory value.
        let after = self.body.len();
        for entry in &mut self.mem_cache {
            entry.at = after;
        }
        self.note_access(addr, ty, &value, bytes);
        value
    }

    /// Stores `value` of `ty` (`bytes` wide, `align 1`) to guest address `addr`.
    pub(super) fn guest_store(&mut self, addr: &str, ty: &str, value: &str, bytes: u64) {
        self.prune_mem_cache();
        // Keep only entries provably disjoint from `[addr, addr + bytes)`.
        let mut surviving: Vec<LastAccess> = Vec::with_capacity(self.mem_cache.len());
        for entry in std::mem::take(&mut self.mem_cache) {
            if self.are_addrs_disjoint(&entry.addr, entry.bytes, addr, bytes) {
                surviving.push(entry);
            }
        }
        self.guest_access(addr, bytes, Access::Store { ty, value });
        // `guest_access` for a store is a single-entry, single-exit hammock that writes only
        // `[addr, addr + bytes)` (plus non-guest window dirty metadata) with zero guest calls,
        // acquire barriers, or fences, so every provably-disjoint surviving entry remains valid
        // and dominating across ALL memory models (`Base`, `Windowed`, `PageTable`).
        let after = self.body.len();
        for entry in &mut surviving {
            entry.at = after;
        }
        self.mem_cache = surviving;
        self.note_access(addr, ty, value, bytes);
    }

    /// Remembers the access just emitted as a candidate for [`Self::guest_load`] forwarding.
    fn note_access(&mut self, addr: &str, ty: &str, value: &str, bytes: u64) {
        const MAX_MEM_CACHE: usize = 8;
        if value.is_empty() {
            return;
        }
        // Replace any existing entry for the exact same `(addr, bytes)` to keep the cache compact.
        let mut i = 0;
        while i < self.mem_cache.len() {
            if self.mem_cache[i].bytes == bytes
                && self.relative_offset(&self.mem_cache[i].addr, addr) == Some(0)
            {
                self.mem_cache.remove(i);
            } else {
                i += 1;
            }
        }
        if self.mem_cache.len() >= MAX_MEM_CACHE {
            self.mem_cache.remove(0);
        }
        self.mem_cache.push(LastAccess {
            addr: addr.to_string(),
            ty: ty.to_string(),
            value: value.to_string(),
            bytes,
            at: self.body.len(),
        });
    }

    /// Emits the access through `ptr`; the loaded value for loads.
    fn access_at(&mut self, ptr: &str, access: &Access<'_>) -> Option<String> {
        match access {
            Access::Load { ty } => Some(self.val(&format!("load {ty}, ptr {ptr}, align 1"))),
            Access::Store { ty, value } => {
                self.emit(&format!("store {ty} {value}, ptr {ptr}, align 1"));
                None
            }
        }
    }

    /// Straddle-safe slow path for loads: returns the per-thread scratch pointer holding `bytes`.
    pub(super) fn slow_read_ptr(&mut self, addr: &str, bytes: u64) -> String {
        self.support.insert(Support::Memory(Decl::Read));
        self.val(&format!(
            "call ptr @{HELPER_GUEST_READ}(i64 {addr}, i64 {bytes})"
        ))
    }

    /// Straddle-safe slow path for stores: one cold direct call to the module's outlined helper.
    pub(super) fn slow_store(&mut self, addr: &str, bytes: u64, ty: &str, value: &str) {
        let width = u8::try_from(bytes).unwrap_or(u8::MAX);
        self.support.insert(Support::Memory(Decl::Write));
        self.support
            .insert(Support::Memory(Decl::SlowStore { bytes: width }));
        let vty = helper_value_type(bytes);
        let raw = if ty == vty {
            value.to_string()
        } else {
            self.val(&format!("bitcast {ty} {value} to {vty}"))
        };
        let helper = slow_store_helper(bytes);
        self.emit(&format!("call void @{helper}(i64 {addr}, {vty} {raw})"));
    }

    fn guest_access(&mut self, addr: &str, bytes: u64, access: Access<'_>) -> Option<String> {
        let is_store = matches!(access, Access::Store { .. });
        if let Some(burst) = &mut self.burst_override {
            let mut matched = None;
            for slot in &mut burst.bases {
                if let Some(&disp) = slot.addrs.get(addr)
                    && disp >= slot.min_d
                    && disp
                        .checked_add(bytes as i64)
                        .is_some_and(|end| end <= slot.max_end)
                    && (!is_store || slot.has_write)
                {
                    if burst.fast && is_store {
                        slot.saw_store = true;
                    }
                    matched = Some((burst.fast, slot.base_host.clone(), disp));
                    break;
                }
            }
            if let Some((fast, base_host, disp)) = matched {
                if fast {
                    let base_host = base_host.expect("fast burst base_host");
                    let host = if disp == 0 {
                        base_host
                    } else {
                        self.val(&format!("add i64 {base_host}, {}", imm(disp as u64, 64)))
                    };
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    return self.access_at(&ptr, &access);
                }
                return match access {
                    Access::Load { .. } => {
                        let ptr = self.slow_read_ptr(addr, bytes);
                        self.access_at(&ptr, &access)
                    }
                    Access::Store { ty, value } => {
                        self.slow_store(addr, bytes, ty, value);
                        None
                    }
                };
            }
        }
        match self.memory {
            MemoryModel::Base(_) => {
                let ptr = self.guest_ptr(addr);
                self.access_at(&ptr, &access)
            }
            _ if self.stack_flat().is_some() && self.stack_values.contains_key(addr) => {
                let base = self.stack_flat().unwrap_or_default();
                let host = self.flat_host(addr, base);
                let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                self.access_at(&ptr, &access)
            }
            MemoryModel::PageTable { pages, .. } => {
                if let Some(va) = const_addr(addr) {
                    let offset = va & (SLOT_BYTES - 1);
                    let straddles = bytes > 1 && offset > SLOT_BYTES - bytes;
                    if straddles && !self.contiguous_runs() {
                        return match access {
                            Access::Load { .. } => {
                                let ptr = self.slow_read_ptr(addr, bytes);
                                self.access_at(&ptr, &access)
                            }
                            Access::Store { ty, value } => {
                                self.slow_store(addr, bytes, ty, value);
                                None
                            }
                        };
                    }
                    self.support.insert(Support::Memory(Decl::PageTable));
                    let index = imm((va >> SLOT_SHIFT).min(pages), 64);
                    let delta = self.cached_table_delta(PAGE_TABLE_SYMBOL, &index);
                    let host = self.val(&format!("add i64 {addr}, {delta}"));
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    return self.access_at(&ptr, &access);
                }
                if let Some((idx, disp)) = self.find_cached_page_addr(addr, bytes) {
                    let cached = self.page_addr_cache[idx].clone();
                    let use_ptr = self.host_ptr_with_delta(addr, &cached.delta, &cached.ptr, disp);
                    if let Some(was_fast) = cached.fast_cond {
                        let fast = self.new_label("gt");
                        let slow = self.new_label("gs");
                        let join = self.new_label("gj");
                        self.emit(&format!(
                            "br i1 {was_fast}, label %{fast}, label %{slow}, {LIKELY}"
                        ));
                        self.start_internal_block(&fast);
                        if let Access::Store { .. } = access {
                            self.access_at(&use_ptr, &access);
                        }
                        self.emit(&format!("br label %{join}"));
                        self.start_internal_block(&slow);
                        let p_slow = match access {
                            Access::Load { .. } => Some(self.slow_read_ptr(addr, bytes)),
                            Access::Store { ty, value } => {
                                self.slow_store(addr, bytes, ty, value);
                                None
                            }
                        };
                        self.emit(&format!("br label %{join}"));
                        self.start_internal_block(&join);
                        return if let Some(p_slow) = p_slow {
                            let ptr = self.val(&format!(
                                "phi ptr [ {use_ptr}, %{fast} ], [ {p_slow}, %{slow} ]"
                            ));
                            self.access_at(&ptr, &access)
                        } else {
                            None
                        };
                    }
                    return self.access_at(&use_ptr, &access);
                }
                if let Some((root, disp, align)) = self.aligned_slot_base(addr, bytes) {
                    let index = self.page_index(&root, pages);
                    let delta = self.cached_table_delta(PAGE_TABLE_SYMBOL, &index);
                    let root_host = self.val(&format!("add i64 {root}, {delta}"));
                    let root_ptr = self.val(&format!("inttoptr i64 {root_host} to ptr"));
                    self.push_page_addr_cache(CachedPageAddr {
                        addr: root,
                        align,
                        delta: delta.clone(),
                        ptr: root_ptr.clone(),
                        verified_bytes: align,
                        single_slot_bytes: align,
                        fast_cond: None,
                    });
                    let use_ptr = self.host_ptr_with_delta(addr, &delta, &root_ptr, disp);
                    return self.access_at(&use_ptr, &access);
                }
                if bytes <= 1 || self.contiguous_runs() {
                    let index = self.page_index(addr, pages);
                    let delta = self.cached_table_delta(PAGE_TABLE_SYMBOL, &index);
                    let host = self.val(&format!("add i64 {addr}, {delta}"));
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    self.push_page_addr_cache(CachedPageAddr {
                        addr: addr.to_string(),
                        align: 1,
                        delta,
                        ptr: ptr.clone(),
                        verified_bytes: if self.contiguous_runs() { u64::MAX } else { 1 },
                        single_slot_bytes: bytes.min(SLOT_BYTES),
                        fast_cond: None,
                    });
                    return self.access_at(&ptr, &access);
                }
                let fast = self.new_label("gt");
                let slow = self.new_label("gs");
                let join = self.new_label("gj");
                let offset = self.val(&format!("and i64 {addr}, {}", SLOT_BYTES - 1));
                let fits = self.val(&format!("icmp ule i64 {offset}, {}", SLOT_BYTES - bytes));
                self.emit(&format!(
                    "br i1 {fits}, label %{fast}, label %{slow}, {LIKELY}"
                ));
                self.start_internal_block(&fast);
                let index = self.page_index(addr, pages);
                let delta = self.table_delta(PAGE_TABLE_SYMBOL, &index);
                let host = self.val(&format!("add i64 {addr}, {delta}"));
                let p_fast = self.val(&format!("inttoptr i64 {host} to ptr"));
                if let Access::Store { .. } = access {
                    self.access_at(&p_fast, &access);
                }
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&slow);
                let p_slow = match access {
                    Access::Load { .. } => Some(self.slow_read_ptr(addr, bytes)),
                    Access::Store { ty, value } => {
                        self.slow_store(addr, bytes, ty, value);
                        None
                    }
                };
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                let was_fast = self.val(&format!("phi i1 [ true, %{fast} ], [ false, %{slow} ]"));
                let cached_delta =
                    self.val(&format!("phi i64 [ {delta}, %{fast} ], [ 0, %{slow} ]"));
                let cached_ptr =
                    self.val(&format!("phi ptr [ {p_fast}, %{fast} ], [ null, %{slow} ]"));
                self.push_page_addr_cache(CachedPageAddr {
                    addr: addr.to_string(),
                    align: 1,
                    delta: cached_delta,
                    ptr: cached_ptr,
                    verified_bytes: bytes,
                    single_slot_bytes: bytes.min(SLOT_BYTES),
                    fast_cond: Some(was_fast),
                });
                if let Some(p_slow) = p_slow {
                    let ptr = self.val(&format!(
                        "phi ptr [ {p_fast}, %{fast} ], [ {p_slow}, %{slow} ]"
                    ));
                    self.access_at(&ptr, &access)
                } else {
                    None
                }
            }
            MemoryModel::Windowed(w) if const_addr(addr).is_some() => {
                let va = const_addr(addr).unwrap();
                self.const_window_access(addr, va, bytes, w, &access)
            }
            MemoryModel::Windowed(w) if w.check == WindowCheck::Select => {
                let (sel, cache_idx, aligned_single) =
                    self.window_select_delta_cached(addr, bytes, w);
                let (inside, delta) = (sel.inside.clone(), sel.delta.clone());
                if bytes <= 1 || self.contiguous_runs() || aligned_single {
                    let host = self.val(&format!("add i64 {addr}, {delta}"));
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    let v = self.access_at(&ptr, &access);
                    if let Access::Store { .. } = access {
                        let mark_bytes = if aligned_single { 1 } else { bytes };
                        let prev = self.window_select_cache[cache_idx].dirty_marked_bytes;
                        let align = self.window_select_cache[cache_idx].align;
                        let already_marked = if aligned_single {
                            prev > 0
                        } else {
                            prev >= mark_bytes
                        };
                        if !already_marked {
                            self.select_marks(&sel, w, mark_bytes);
                            self.window_select_cache[cache_idx].dirty_marked_bytes =
                                if aligned_single {
                                    prev.max(align)
                                } else {
                                    prev.max(mark_bytes)
                                };
                        }
                    }
                    return v;
                }
                // One rarely taken branch: a window access that leaves its slot.
                let offset = self.val(&format!("and i64 {addr}, {}", SLOT_BYTES - 1));
                let over = self.val(&format!("icmp ugt i64 {offset}, {}", SLOT_BYTES - bytes));
                let slow_cond = self.val(&format!("and i1 {inside}, {over}"));
                let fast = self.new_label("gt");
                let slow = self.new_label("gs");
                let join = self.new_label("gj");
                self.emit(&format!(
                    "br i1 {slow_cond}, label %{slow}, label %{fast}, {UNLIKELY}"
                ));
                self.start_internal_block(&fast);
                let host = self.val(&format!("add i64 {addr}, {delta}"));
                let p_fast = self.val(&format!("inttoptr i64 {host} to ptr"));
                if let Access::Store { .. } = access {
                    self.access_at(&p_fast, &access);
                    let prev = self.window_select_cache[cache_idx].dirty_marked_bytes;
                    if prev == 0 {
                        self.select_marks(&sel, w, 1);
                        self.window_select_cache[cache_idx].dirty_marked_bytes = 1;
                    }
                }
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&slow);
                let p_slow = match access {
                    Access::Load { .. } => Some(self.slow_read_ptr(addr, bytes)),
                    Access::Store { ty, value } => {
                        self.slow_store(addr, bytes, ty, value);
                        None
                    }
                };
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                if let Some(p_slow) = p_slow {
                    let ptr = self.val(&format!(
                        "phi ptr [ {p_fast}, %{fast} ], [ {p_slow}, %{slow} ]"
                    ));
                    self.access_at(&ptr, &access)
                } else {
                    None
                }
            }
            MemoryModel::Windowed(w) if w.check == WindowCheck::Outline => {
                let (inside, _) = self.window_test(addr, w);
                let win = self.new_label("gw");
                let flat = self.new_label("gf");
                let join = self.new_label("gj");
                self.emit(&format!(
                    "br i1 {inside}, label %{win}, label %{flat}, {UNLIKELY}"
                ));
                self.start_internal_block(&flat);
                let host = self.flat_host(addr, w.flat);
                let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                let v_flat = self.access_at(&ptr, &access);
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&win);
                let v_win = self.window_outlined(addr, bytes, w.base, &access);
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                match (access, v_flat, v_win) {
                    (Access::Load { ty }, Some(vf), Some(vw)) => {
                        Some(self.val(&format!("phi {ty} [ {vf}, %{flat} ], [ {vw}, %{win} ]")))
                    }
                    _ => None,
                }
            }
            MemoryModel::Windowed(w) => {
                if let Some((idx, disp, aligned_single)) =
                    self.find_cached_window_addr(addr, bytes, w)
                {
                    let cached = self.window_load_cache[idx].clone();
                    let use_ptr = self.host_ptr_with_delta(addr, &cached.delta, &cached.ptr, disp);
                    match access {
                        Access::Load { .. } => {
                            if let Some(was_fast) = cached.fast_cond {
                                let fast = self.new_label("gf");
                                let slow = self.new_label("gs");
                                let join = self.new_label("gj");
                                self.emit(&format!(
                                    "br i1 {was_fast}, label %{fast}, label %{slow}, {LIKELY}"
                                ));
                                self.start_internal_block(&fast);
                                self.emit(&format!("br label %{join}"));
                                self.start_internal_block(&slow);
                                let p_slow = self.slow_read_ptr(addr, bytes);
                                self.emit(&format!("br label %{join}"));
                                self.start_internal_block(&join);
                                let ptr = self.val(&format!(
                                    "phi ptr [ {use_ptr}, %{fast} ], [ {p_slow}, %{slow} ]"
                                ));
                                return self.access_at(&ptr, &access);
                            }
                            return self.access_at(&use_ptr, &access);
                        }
                        Access::Store { ty, value } => {
                            let end_bytes = disp.saturating_add(bytes);
                            let mark_bytes = if aligned_single { 1 } else { end_bytes };
                            let already_marked = if aligned_single {
                                cached.dirty_marked_bytes > 0
                            } else if cached.fast_cond.is_some() {
                                cached.dirty_marked_bytes >= end_bytes
                            } else {
                                cached.dirty_marked_bytes >= mark_bytes
                            };
                            if let Some(was_fast) = cached.fast_cond {
                                let fast = self.new_label("gf");
                                let slow = self.new_label("gs");
                                let join = self.new_label("gj");
                                self.emit(&format!(
                                    "br i1 {was_fast}, label %{fast}, label %{slow}, {LIKELY}"
                                ));
                                self.start_internal_block(&fast);
                                self.access_at(&use_ptr, &access);
                                if already_marked {
                                    self.emit(&format!("br label %{join}"));
                                } else {
                                    let mark_block = self.new_label("gm");
                                    self.emit(&format!(
                                        "br i1 {}, label %{mark_block}, label %{join}, {UNLIKELY}",
                                        cached.inside
                                    ));
                                    self.start_internal_block(&mark_block);
                                    let index =
                                        self.val(&format!("lshr i64 {}, {SLOT_SHIFT}", cached.rel));
                                    self.window_mark_then_br(&index, &join);
                                }
                                self.start_internal_block(&slow);
                                self.slow_store(addr, bytes, ty, value);
                                self.emit(&format!("br label %{join}"));
                                self.start_internal_block(&join);
                                self.window_load_cache[idx].dirty_marked_bytes =
                                    cached.dirty_marked_bytes.max(cached.single_slot_bytes);
                                return None;
                            }
                            self.access_at(&use_ptr, &access);
                            if !already_marked {
                                let mark_block = self.new_label("gm");
                                let join = self.new_label("gj");
                                self.emit(&format!(
                                    "br i1 {}, label %{mark_block}, label %{join}, {UNLIKELY}",
                                    cached.inside
                                ));
                                self.start_internal_block(&mark_block);
                                let index =
                                    self.val(&format!("lshr i64 {}, {SLOT_SHIFT}", cached.rel));
                                self.emit_window_store_marks(&index, &cached.rel, mark_bytes, &join);
                                self.start_internal_block(&join);
                                self.window_load_cache[idx].dirty_marked_bytes = if aligned_single {
                                    cached.dirty_marked_bytes.max(cached.align)
                                } else {
                                    cached.dirty_marked_bytes.max(mark_bytes)
                                };
                            }
                            return None;
                        }
                    }
                }
                if Self::window_is_slot_aligned(w)
                    && let Some((root, disp, align)) = self.aligned_slot_base(addr, bytes)
                {
                    let (inside, rel) = self.window_test(&root, w);
                    let pred = self.current_block.clone();
                    let flat_base = self.flat_base_val(w.flat);
                    let win = self.new_label("gw");
                    let join = self.new_label("gj");
                    self.emit(&format!(
                        "br i1 {inside}, label %{win}, label %{join}, {UNLIKELY}"
                    ));
                    self.start_internal_block(&win);
                    let delta_win = self.window_entry(&rel);
                    self.emit(&format!("br label %{join}"));
                    self.start_internal_block(&join);
                    let delta = self.val(&format!(
                        "phi i64 [ {flat_base}, %{pred} ], [ {delta_win}, %{win} ]"
                    ));
                    let root_host = self.val(&format!("add i64 {root}, {delta}"));
                    let root_ptr = self.val(&format!("inttoptr i64 {root_host} to ptr"));
                    let use_ptr = self.host_ptr_with_delta(addr, &delta, &root_ptr, disp);
                    let v = self.access_at(&use_ptr, &access);
                    if is_store {
                        let mark_block = self.new_label("gm");
                        let done = self.new_label("gj");
                        self.emit(&format!(
                            "br i1 {inside}, label %{mark_block}, label %{done}, {UNLIKELY}"
                        ));
                        self.start_internal_block(&mark_block);
                        let index = self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
                        self.window_mark_then_br(&index, &done);
                        self.start_internal_block(&done);
                    }
                    self.push_window_load_cache(CachedWindowAddr {
                        addr: root,
                        align,
                        inside,
                        rel,
                        delta,
                        ptr: root_ptr,
                        verified_bytes: align,
                        single_slot_bytes: align,
                        fast_cond: None,
                        dirty_marked_bytes: if is_store { align } else { 0 },
                    });
                    return v;
                }
                if is_store {
                    self.window_store(addr, bytes, w, &access);
                    return None;
                }
                let (inside, rel) = self.window_test(addr, w);
                let pred = self.current_block.clone();
                let flat_base = self.flat_base_val(w.flat);
                if bytes <= 1 || self.contiguous_runs() {
                    let win = self.new_label("gw");
                    let join = self.new_label("gj");
                    self.emit(&format!(
                        "br i1 {inside}, label %{win}, label %{join}, {UNLIKELY}"
                    ));
                    self.start_internal_block(&win);
                    let delta_win = self.window_entry(&rel);
                    self.emit(&format!("br label %{join}"));
                    self.start_internal_block(&join);
                    let delta = self.val(&format!(
                        "phi i64 [ {flat_base}, %{pred} ], [ {delta_win}, %{win} ]"
                    ));
                    let host = self.val(&format!("add i64 {addr}, {delta}"));
                    let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
                    self.push_window_load_cache(CachedWindowAddr {
                        addr: addr.to_string(),
                        align: 1,
                        inside,
                        rel,
                        delta,
                        ptr: ptr.clone(),
                        verified_bytes: if self.contiguous_runs() { u64::MAX } else { 1 },
                        single_slot_bytes: bytes.min(SLOT_BYTES),
                        fast_cond: None,
                        dirty_marked_bytes: 0,
                    });
                    return self.access_at(&ptr, &access);
                }
                let win = self.new_label("gw");
                let wtbl = self.new_label("gt");
                let fast = self.new_label("gf");
                let slow = self.new_label("gs");
                let join = self.new_label("gj");
                self.emit(&format!(
                    "br i1 {inside}, label %{win}, label %{fast}, {UNLIKELY}"
                ));
                self.start_internal_block(&win);
                let offset = self.val(&format!("and i64 {addr}, {}", SLOT_BYTES - 1));
                let fits = self.val(&format!("icmp ule i64 {offset}, {}", SLOT_BYTES - bytes));
                self.emit(&format!(
                    "br i1 {fits}, label %{wtbl}, label %{slow}, {LIKELY}"
                ));
                self.start_internal_block(&wtbl);
                let delta_win = self.window_entry(&rel);
                self.emit(&format!("br label %{fast}"));
                self.start_internal_block(&fast);
                let delta = self.val(&format!(
                    "phi i64 [ {flat_base}, %{pred} ], [ {delta_win}, %{wtbl} ]"
                ));
                let host = self.val(&format!("add i64 {addr}, {delta}"));
                let p_fast = self.val(&format!("inttoptr i64 {host} to ptr"));
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&slow);
                let p_slow = self.slow_read_ptr(addr, bytes);
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                let was_fast = self.val(&format!("phi i1 [ true, %{fast} ], [ false, %{slow} ]"));
                let cached_delta =
                    self.val(&format!("phi i64 [ {delta}, %{fast} ], [ 0, %{slow} ]"));
                let cached_ptr =
                    self.val(&format!("phi ptr [ {p_fast}, %{fast} ], [ null, %{slow} ]"));
                self.push_window_load_cache(CachedWindowAddr {
                    addr: addr.to_string(),
                    align: 1,
                    inside,
                    rel,
                    delta: cached_delta,
                    ptr: cached_ptr,
                    verified_bytes: bytes,
                    single_slot_bytes: bytes.min(SLOT_BYTES),
                    fast_cond: Some(was_fast),
                    dirty_marked_bytes: 0,
                });
                let ptr = self.val(&format!(
                    "phi ptr [ {p_fast}, %{fast} ], [ {p_slow}, %{slow} ]"
                ));
                self.access_at(&ptr, &access)
            }
        }
    }

    /// R58: guest access to a lift-time constant VA under [`MemoryModel::Windowed`].
    /// - Outside `[w.base, w.base + w.size)` (all `[rip + disp]` executable globals): direct flat
    ///   translation with zero window check, branch, table load, or dirty mark.
    /// - Inside `[w.base, w.base + w.size)`: direct slot lookup (or direct slow path if straddling
    ///   when `!contiguous_runs`), with static `last_slot != slot_idx` crossing check on stores.
    fn const_window_access(
        &mut self,
        addr: &str,
        va: u64,
        bytes: u64,
        w: Window,
        access: &Access<'_>,
    ) -> Option<String> {
        let rel = va.wrapping_sub(w.base);
        if rel >= w.size {
            let host = self.flat_host(addr, w.flat);
            let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
            return self.access_at(&ptr, access);
        }
        let offset = va & (SLOT_BYTES - 1);
        let straddles = bytes > 1 && offset > SLOT_BYTES - bytes;
        if straddles && !self.contiguous_runs() {
            return match *access {
                Access::Load { .. } => {
                    let ptr = self.slow_read_ptr(addr, bytes);
                    self.access_at(&ptr, access)
                }
                Access::Store { ty, value } => {
                    self.slow_store(addr, bytes, ty, value);
                    None
                }
            };
        }
        self.support.insert(Support::Memory(Decl::WindowTable));
        let slot_idx = rel >> SLOT_SHIFT;
        let slot_imm = imm(slot_idx, 64);
        let delta = self.cached_table_delta(WINDOW_TABLE_SYMBOL, &slot_imm);
        let host = self.val(&format!("add i64 {addr}, {delta}"));
        let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
        let v = self.access_at(&ptr, access);
        if matches!(access, Access::Store { .. }) {
            self.window_mark(&slot_imm);
            if bytes > 1 && self.contiguous_runs() {
                let last_slot = rel.wrapping_add(bytes - 1) >> SLOT_SHIFT;
                if last_slot != slot_idx {
                    self.window_mark(&imm(last_slot, 64));
                }
            }
        }
        v
    }

    /// Emits the dirty mark(s) for a confirmed in-window store and branches to `join`.
    /// Returns the two predecessor labels that branch directly to `join`.
    fn emit_window_store_marks(&mut self, index: &str, rel: &str, bytes: u64, join: &str) -> [String; 2] {
        if bytes > 1 && self.contiguous_runs() {
            self.window_mark(index);
            // The slot of the last byte needs its own mark only when the store crosses into it
            // (rare, ~0.005%). Emit a compact direct atomic release store inside the cold block
            // instead of another load-check-branch diamond, while keeping the primary slot's R57
            // load-before-store guard above.
            let last = self.val(&format!("add i64 {rel}, {}", bytes - 1));
            let last_index = self.val(&format!("lshr i64 {last}, {SLOT_SHIFT}"));
            let crosses = self.val(&format!("icmp ne i64 {last_index}, {index}"));
            let pred = self.current_block.clone();
            let mark_last = self.new_label("gm");
            self.emit(&format!(
                "br i1 {crosses}, label %{mark_last}, label %{join}, {UNLIKELY}"
            ));
            self.start_internal_block(&mark_last);
            self.support.insert(Support::Memory(Decl::WindowDirty));
            self.support.insert(Support::Atomics);
            let m2 = self.val(&format!(
                "getelementptr i8, ptr @{WINDOW_DIRTY_SYMBOL}, i64 {last_index}"
            ));
            self.emit(&format!("store atomic i8 1, ptr {m2} release, align 1"));
            self.emit(&format!("br label %{join}"));
            [pred, mark_last]
        } else {
            self.window_mark_then_br(index, join)
        }
    }

    /// O37: a store under the branching window check. The flat path stores directly; the window
    /// path stores and then marks the slot written (and, when runs are kept contiguous and the store
    /// leaves its slot, the slot of its last byte, behind a rarely taken branch); a store that may leave its slot otherwise
    /// takes the runtime helper, which marks. No hot branch beyond the window check and the
    /// straddle check the loads have too.
    fn window_store(&mut self, addr: &str, bytes: u64, w: Window, access: &Access<'_>) {
        let (inside, rel) = self.window_test(addr, w);
        let flat_base = self.flat_base_val(w.flat);
        let win = self.new_label("gw");
        let flat = self.new_label("gf");
        let join = self.new_label("gj");
        self.emit(&format!(
            "br i1 {inside}, label %{win}, label %{flat}, {UNLIKELY}"
        ));
        self.start_internal_block(&flat);
        let host_flat = self.flat_host(addr, w.flat);
        let p_flat = self.val(&format!("inttoptr i64 {host_flat} to ptr"));
        self.access_at(&p_flat, access);
        self.emit(&format!("br label %{join}"));
        self.start_internal_block(&win);
        let straddle_checked = bytes > 1 && !self.contiguous_runs();
        let slow = if straddle_checked {
            let table = self.new_label("gt");
            let slow = self.new_label("gs");
            let offset = self.val(&format!("and i64 {addr}, {}", SLOT_BYTES - 1));
            let fits = self.val(&format!("icmp ule i64 {offset}, {}", SLOT_BYTES - bytes));
            self.emit(&format!(
                "br i1 {fits}, label %{table}, label %{slow}, {LIKELY}"
            ));
            self.start_internal_block(&table);
            Some(slow)
        } else {
            None
        };
        let index = self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
        let delta = self.window_entry(&rel);
        let host = self.val(&format!("add i64 {addr}, {delta}"));
        let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
        self.access_at(&ptr, access);
        let [wp0, wp1] = self.emit_window_store_marks(&index, &rel, bytes, &join);
        if let (Some(slow), Access::Store { ty, value }) = (&slow, access) {
            self.start_internal_block(slow);
            self.slow_store(addr, bytes, ty, value);
            self.emit(&format!("br label %{join}"));
        }
        self.start_internal_block(&join);
        let (cached_delta, cached_ptr, fast_cond) = if let Some(slow) = slow {
            let cd = self.val(&format!(
                "phi i64 [ {flat_base}, %{flat} ], [ {delta}, %{wp0} ], [ {delta}, %{wp1} ], [ 0, %{slow} ]"
            ));
            let cp = self.val(&format!(
                "phi ptr [ {p_flat}, %{flat} ], [ {ptr}, %{wp0} ], [ {ptr}, %{wp1} ], [ null, %{slow} ]"
            ));
            let wf = self.val(&format!(
                "phi i1 [ true, %{flat} ], [ true, %{wp0} ], [ true, %{wp1} ], [ false, %{slow} ]"
            ));
            (cd, cp, Some(wf))
        } else {
            let cd = self.val(&format!(
                "phi i64 [ {flat_base}, %{flat} ], [ {delta}, %{wp0} ], [ {delta}, %{wp1} ]"
            ));
            let cp = self.val(&format!(
                "phi ptr [ {p_flat}, %{flat} ], [ {ptr}, %{wp0} ], [ {ptr}, %{wp1} ]"
            ));
            (cd, cp, None)
        };
        self.push_window_load_cache(CachedWindowAddr {
            addr: addr.to_string(),
            align: 1,
            inside,
            rel,
            delta: cached_delta,
            ptr: cached_ptr,
            verified_bytes: if self.contiguous_runs() {
                u64::MAX
            } else {
                bytes
            },
            single_slot_bytes: bytes.min(SLOT_BYTES),
            fast_cond,
            dirty_marked_bytes: bytes,
        });
    }

    /// O37: marks of a store under the branch-free window check: the slot (the spare entry
    /// outside the window) and, when runs are kept contiguous and the store is wider than a byte,
    /// the slot of its last byte. Reuses the window test and slot index of the access itself
    /// (`sel` dominates the store), so a mark costs no second `sub`/`lshr` of the address.
    fn select_marks(&mut self, sel: &SelectDelta, w: Window, bytes: u64) {
        let SelectDelta {
            inside, rel, raw, ..
        } = sel;
        let spare = w.size >> SLOT_SHIFT;
        let index = self.val(&format!("select i1 {inside}, i64 {raw}, i64 {spare}"));
        self.window_mark(&index);
        if bytes > 1 && self.contiguous_runs() {
            let last = self.val(&format!("add i64 {rel}, {}", bytes - 1));
            let last_raw = self.val(&format!("lshr i64 {last}, {SLOT_SHIFT}"));
            let last_index = self.val(&format!("select i1 {inside}, i64 {last_raw}, i64 {spare}"));
            self.window_mark(&last_index);
        }
    }

    /// True if the runtime keeps adjacent mapped slots host-contiguous (no straddle check).
    fn contiguous_runs(&self) -> bool {
        match self.memory {
            MemoryModel::Windowed(w) => w.contiguous_runs,
            MemoryModel::PageTable {
                contiguous_runs, ..
            } => contiguous_runs,
            MemoryModel::Base(_) => true,
        }
    }

    /// Flat translation of stack-pointer-relative accesses, if the model has one.
    fn stack_flat(&self) -> Option<GuestBase> {
        match self.memory {
            MemoryModel::Windowed(w) if w.stack_flat => Some(w.flat),
            MemoryModel::PageTable { stack, .. } => stack,
            _ => None,
        }
    }

    /// Notes that SSA `value` is a stack-pointer-relative guest address at `disp` bytes from `rsp`
    /// (or `entry_rsp`) (see `stack_flat`). Non-SSA integer literals are ignored so they can never
    /// alias arbitrary constant addresses.
    pub(super) fn note_stack_value(&mut self, value: &str, disp: i64) {
        if self.stack_flat().is_some() && value.starts_with('%') {
            self.stack_values
                .insert(value.to_string(), StackDisp::Exact(disp));
        }
    }

    /// Notes that SSA `value` is a stack-pointer-relative guest address within `max_abs` bytes of
    /// `entry_rsp` (`0 <= max_abs <= STACK_FRAME_MAX_DISP`).
    pub(super) fn note_stack_bounded(&mut self, value: &str, max_abs: i64) {
        if self.stack_flat().is_some()
            && value.starts_with('%')
            && (0..=STACK_FRAME_MAX_DISP).contains(&max_abs)
        {
            self.stack_values
                .insert(value.to_string(), StackDisp::Bounded(max_abs));
        }
    }

    /// Propagates bounded stack-pointer provenance from `base` to `derived = base + delta`
    /// (e.g. frame-pointer `[rbp - disp]` or high-half AVX `[rsp + disp + 16]`).
    pub(super) fn propagate_stack_offset(&mut self, base: &str, derived: &str, delta: i64) {
        if self.stack_flat().is_none() || !derived.starts_with('%') {
            return;
        }
        let next = match self.stack_values.get(base).copied() {
            Some(StackDisp::Exact(base_disp)) => base_disp
                .checked_add(delta)
                .filter(|total| total.abs() <= STACK_FRAME_MAX_DISP)
                .map(StackDisp::Exact),
            Some(StackDisp::Bounded(max_abs)) => delta
                .checked_abs()
                .and_then(|d| max_abs.checked_add(d))
                .filter(|&total| total <= STACK_FRAME_MAX_DISP)
                .map(StackDisp::Bounded),
            None => None,
        };
        if let Some(next) = next {
            self.stack_values.insert(derived.to_string(), next);
        }
    }

    /// Propagates bounded stack-pointer provenance across power-of-two downward alignment
    /// `derived = base & align_mask` (`align_mask = -(1 << k)`, `1 <= k <= 12`, slack <= 4 KiB).
    pub(super) fn propagate_stack_align(&mut self, base: &str, derived: &str, align_mask: u64) {
        if self.stack_flat().is_none() || !derived.starts_with('%') {
            return;
        }
        let slack = (!align_mask) as i64;
        if !(slack > 0 && slack <= 4095 && ((slack as u64) & (slack as u64 + 1)) == 0) {
            return;
        }
        let bound = match self.stack_values.get(base).copied() {
            Some(StackDisp::Exact(d)) => d.abs().checked_add(slack),
            Some(StackDisp::Bounded(b)) => b.checked_add(slack),
            None => None,
        };
        if let Some(total) = bound
            && total <= STACK_FRAME_MAX_DISP
        {
            self.stack_values
                .insert(derived.to_string(), StackDisp::Bounded(total));
        }
    }

    /// Propagates bounded stack-pointer provenance across a conditional select (`cmovcc`) when
    /// both arms are stack-pointer-relative.
    pub(super) fn propagate_stack_join(&mut self, a: &str, b: &str, derived: &str) {
        if self.stack_flat().is_none() || !derived.starts_with('%') {
            return;
        }
        let bound_of = |v: &str| -> Option<i64> {
            match self.stack_values.get(v).copied()? {
                StackDisp::Exact(d) => d.checked_abs(),
                StackDisp::Bounded(b) => Some(b),
            }
        };
        if let (Some(ba), Some(bb)) = (bound_of(a), bound_of(b)) {
            let max_abs = ba.max(bb);
            if max_abs <= STACK_FRAME_MAX_DISP {
                self.stack_values
                    .insert(derived.to_string(), StackDisp::Bounded(max_abs));
            }
        }
    }

    /// True when `[addr_low, addr_low + total)` is provably a bounded stack-flat range under `w`
    /// (`w.stack_flat`, `addr_low` is tracked in `self.stack_values`, and `total` is a lift-time
    /// constant `<= STACK_FRAME_MAX_DISP`), guaranteeing the bulk range stays inside the flat
    /// stack arena without wrapping into `[w.base, w.base + w.size)`.
    pub(super) fn is_stack_flat_range(&self, addr_low: &str, total: &str, w: Window) -> bool {
        w.stack_flat
            && self.stack_values.contains_key(addr_low)
            && parse_const(total, 64).is_some_and(|n| n <= STACK_FRAME_MAX_DISP as u64)
    }

    /// True if guest accesses may create basic blocks (callers that build phis over an access
    /// must then end the access in a block of their own).
    pub(super) fn accesses_branch(&self) -> bool {
        !matches!(self.memory, MemoryModel::Base(_))
    }

    /// Guest `memmove(dst, src, len)` for the `rep movs` bulk path. `None` keeps the caller's
    /// `llvm.memmove` on translated pointers (the base model).
    pub(super) fn guest_memmove(&mut self, dst: &str, src: &str, len: &str) -> R<bool> {
        self.guest_bulk(&[dst, src], len, |s, flat| match flat {
            Some(ptrs) => {
                s.support.insert(Support::Memmove);
                s.emit(&format!(
                    "call void @llvm.memmove.p0.p0.i64(ptr align 1 {}, ptr align 1 {}, i64 {len}, i1 false)",
                    ptrs[0], ptrs[1]
                ));
            }
            None => {
                s.support.insert(Support::Memory(Decl::Memmove));
                s.emit(&format!(
                    "call void @{HELPER_GUEST_MEMMOVE}(i64 {dst}, i64 {src}, i64 {len})"
                ));
            }
        })
    }

    /// Guest `memset(dst, byte, len)` for the `rep stos` bulk path (see [`Self::guest_memmove`]).
    pub(super) fn guest_memset(&mut self, dst: &str, byte: &str, len: &str) -> R<bool> {
        self.guest_bulk(&[dst], len, |s, flat| match flat {
            Some(ptrs) => {
                s.support.insert(Support::Memset);
                s.emit(&format!(
                    "call void @llvm.memset.p0.i64(ptr align 1 {}, i8 {byte}, i64 {len}, i1 false)",
                    ptrs[0]
                ));
            }
            None => {
                s.support.insert(Support::Memory(Decl::Memset));
                s.emit(&format!(
                    "call void @{HELPER_GUEST_MEMSET}(i64 {dst}, i8 {byte}, i64 {len})"
                ));
            }
        })
    }

    /// Bulk operation over the guest ranges `[a, a + len)`: `emit(Some(host pointers))` when the
    /// ranges can use plain host pointers, `emit(None)` for the segmented runtime helper.
    /// Returns false for the base model (the caller emits the pre-R19 code itself).
    fn guest_bulk(
        &mut self,
        addrs: &[&str],
        len: &str,
        emit: impl Fn(&mut Self, Option<&[String]>),
    ) -> R<bool> {
        self.clear_window_cache();
        match self.memory {
            MemoryModel::Base(_) => Ok(false),
            MemoryModel::PageTable { .. } => {
                emit(self, None);
                Ok(true)
            }
            MemoryModel::Windowed(w) => {
                self.support.insert(Support::Memory(Decl::WindowTable));
                let end = imm(w.base.wrapping_add(w.size), 64);
                let mut touches: Option<String> = None;
                for a in addrs {
                    // [a, a + len) intersects [W, W + S): a < W + S && a + len > W.
                    let below_end = self.val(&format!("icmp ult i64 {a}, {end}"));
                    let last = self.val(&format!("add i64 {a}, {len}"));
                    let after_start =
                        self.val(&format!("icmp ugt i64 {last}, {}", imm(w.base, 64)));
                    let t = self.val(&format!("and i1 {below_end}, {after_start}"));
                    touches = Some(match touches {
                        Some(prev) => self.val(&format!("or i1 {prev}, {t}")),
                        None => t,
                    });
                }
                let touches = touches.unwrap_or_else(|| "false".to_string());
                let slow = self.new_label("gbs");
                let fast = self.new_label("gbf");
                let join = self.new_label("gbj");
                self.emit(&format!(
                    "br i1 {touches}, label %{slow}, label %{fast}, {UNLIKELY}"
                ));
                self.start_internal_block(&fast);
                let mut ptrs = Vec::new();
                for a in addrs {
                    let host = self.flat_host(a, w.flat);
                    ptrs.push(self.val(&format!("inttoptr i64 {host} to ptr")));
                }
                emit(self, Some(&ptrs));
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&slow);
                emit(self, None);
                self.emit(&format!("br label %{join}"));
                self.start_internal_block(&join);
                Ok(true)
            }
        }
    }
}
