//! Post-emission LLVM IR text cleanup passes: dead slot-store elimination, transitive pure DCE,
//! and TBAA metadata tagging for `%state.*` and guest-memory accesses.

use std::collections::{BTreeMap, BTreeSet};

use crate::lift::{TBAA_GUEST_TAG, TBAA_STATE_TAG};

use super::{FLAGS, GPR_NAMES};

/// Removes provably dead stores to private GPR, flag, and vector (`%xmmN`/`%ymmhN`) allocas
/// across the function's entire LLVM CFG, plus any local `alloca` that has zero remaining loads.
///
/// Soundness:
/// - Only operates on the 54 private local allocas (`%rax..%r15`, `%cf..%of`, `%xmm0..15`,
///   `%ymmh0..15`). Never removes or modifies any `%state.*` store or guest-memory access.
/// - Verifies that every mention of a candidate alloca is a non-atomic, non-volatile `load` or
///   `store` to `ptr %<slot>` (or its own `%<slot> = alloca` definition). Any slot referenced
///   anywhere else is conservatively treated as escaped and kept unconditionally live.
/// - Computes exact backward liveness over the LLVM CFG (`br`, `switch`, `ret`, `unreachable`;
///   any unknown terminator or unresolved label conservatively marks all 54 slots live).
pub(super) fn drop_overwritten_slot_stores(ir: &str) -> String {
    const NUM_SLOTS: usize = 16 + 6 + 16 + 16;
    const ALL_SLOTS: u64 = (1u64 << NUM_SLOTS) - 1;
    let slot_of = |name: &str| -> Option<usize> {
        if let Some(i) = GPR_NAMES.iter().position(|&g| g == name) {
            return Some(i);
        }
        if let Some(i) = FLAGS.iter().position(|f| &f.slot()[1..] == name) {
            return Some(16 + i);
        }
        if let Some(rest) = name.strip_prefix("xmm")
            && let Ok(i) = rest.parse::<usize>()
            && i < 16
        {
            return Some(22 + i);
        }
        if let Some(rest) = name.strip_prefix("ymmh")
            && let Ok(i) = rest.parse::<usize>()
            && i < 16
        {
            return Some(38 + i);
        }
        None
    };

    #[derive(Clone, Copy)]
    enum SlotOp {
        Load(usize),
        Store(usize),
    }

    struct BlockInfo<'a> {
        lines: Vec<(usize, SlotOp)>,
        gen_: u64,
        kill: u64,
        succ_labels: Vec<&'a str>,
        succs: Vec<usize>,
        has_terminator: bool,
        conservative_all: bool,
    }

    let lines: Vec<&str> = ir.lines().collect();
    let mut blocks: Vec<BlockInfo<'_>> = Vec::new();
    let mut label_to_bb: BTreeMap<&str, usize> = BTreeMap::new();
    let mut alloca_line: [Option<usize>; NUM_SLOTS] = [None; NUM_SLOTS];
    let mut escaped: u64 = 0;

    for (i, &line) in lines.iter().enumerate() {
        if !line.starts_with(' ') {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with(';') && let Some(lbl) = trimmed.strip_suffix(':') {
                let bb_idx = blocks.len();
                label_to_bb.insert(lbl, bb_idx);
                blocks.push(BlockInfo {
                    lines: Vec::new(),
                    gen_: 0,
                    kill: 0,
                    succ_labels: Vec::new(),
                    succs: Vec::new(),
                    has_terminator: false,
                    conservative_all: false,
                });
            }
            continue;
        }
        let code = line.trim();
        if code.is_empty() || code.starts_with(';') {
            continue;
        }
        let Some(bb) = blocks.last_mut() else {
            continue;
        };

        // `%slot = alloca ...`
        if let Some((lhs, rhs)) = code.split_once(" = ")
            && let Some(name) = lhs.strip_prefix('%')
            && !name.contains(' ')
            && rhs.starts_with("alloca ")
            && let Some(slot) = slot_of(name)
        {
            alloca_line[slot] = Some(i);
            for tok in value_tokens(rhs) {
                if let Some(s) = slot_of(tok) {
                    escaped |= 1u64 << s;
                }
            }
            continue;
        }

        // Plain `store <ty> <val>, ptr %<slot>`
        if let Some(rest) = code.strip_prefix("store ")
            && !rest.starts_with("atomic ")
            && !rest.starts_with("volatile ")
            && let Some((val_part, ptr_part)) = rest.rsplit_once(", ptr %")
            && let Some(slot) = slot_of(ptr_part)
        {
            for tok in value_tokens(val_part) {
                if let Some(s) = slot_of(tok) {
                    escaped |= 1u64 << s;
                }
            }
            bb.lines.push((i, SlotOp::Store(slot)));
            bb.kill |= 1u64 << slot;
            continue;
        }

        // Plain `%dst = load <ty>, ptr %<slot>` (or `, ptr %<slot>, ...`)
        if let Some((lhs, rhs)) = code.split_once(" = ")
            && let Some(load) = rhs.strip_prefix("load ")
            && !load.starts_with("atomic ")
            && !load.starts_with("volatile ")
            && let Some((before_ptr, after_ptr)) = load.split_once(", ptr %")
        {
            let ptr_end = after_ptr
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                .unwrap_or(after_ptr.len());
            let ptr_name = &after_ptr[..ptr_end];
            if let Some(slot) = slot_of(ptr_name) {
                if let Some(s) = lhs.strip_prefix('%').and_then(slot_of) {
                    escaped |= 1u64 << s;
                }
                for tok in value_tokens(before_ptr).chain(value_tokens(&after_ptr[ptr_end..])) {
                    if let Some(s) = slot_of(tok) {
                        escaped |= 1u64 << s;
                    }
                }
                bb.lines.push((i, SlotOp::Load(slot)));
                let bit = 1u64 << slot;
                if bb.kill & bit == 0 {
                    bb.gen_ |= bit;
                }
                continue;
            }
        }

        // Any other line mentioning a local alloca name marks that slot conservatively escaped.
        for tok in value_tokens(code) {
            if let Some(s) = slot_of(tok) {
                escaped |= 1u64 << s;
            }
        }

        // Terminator classification for CFG edges.
        if code.starts_with("ret ") || code == "ret" || code == "unreachable" {
            // Exits function: no local allocas live out.
            bb.has_terminator = true;
        } else if code.starts_with("br ") || code.starts_with("switch ") {
            bb.has_terminator = true;
            let mut rest = code;
            let mut found = false;
            while let Some(at) = rest.find("label %") {
                rest = &rest[at + "label %".len()..];
                let end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                    .unwrap_or(rest.len());
                bb.succ_labels.push(&rest[..end]);
                found = true;
                rest = &rest[end..];
            }
            if !found {
                bb.conservative_all = true;
            }
        } else if code.starts_with("indirectbr ")
            || code.starts_with("invoke ")
            || code.starts_with("resume ")
            || code.starts_with("callbr ")
        {
            bb.has_terminator = true;
            bb.conservative_all = true;
        }
    }

    for bb in &mut blocks {
        if !bb.has_terminator {
            bb.conservative_all = true;
        }
        for &lbl in &bb.succ_labels {
            if let Some(&idx) = label_to_bb.get(lbl) {
                bb.succs.push(idx);
            } else {
                bb.conservative_all = true;
            }
        }
    }

    // Exact backward liveness fixed point over the 54 local allocas.
    let mut live_in = vec![0u64; blocks.len()];
    let mut live_out = vec![0u64; blocks.len()];
    loop {
        let mut changed = false;
        for b in (0..blocks.len()).rev() {
            let mut out = if blocks[b].conservative_all {
                ALL_SLOTS
            } else {
                0u64
            };
            for &succ in &blocks[b].succs {
                out |= live_in[succ];
            }
            out |= escaped;
            let in_ = blocks[b].gen_ | (out & !blocks[b].kill);
            if out != live_out[b] || in_ != live_in[b] {
                live_out[b] = out;
                live_in[b] = in_;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut keep = vec![true; lines.len()];
    let mut ever_loaded: u64 = escaped;
    for (b, bb) in blocks.iter().enumerate() {
        let mut live = live_out[b];
        for &(line_idx, op) in bb.lines.iter().rev() {
            match op {
                SlotOp::Store(slot) => {
                    let bit = 1u64 << slot;
                    if live & bit == 0 {
                        keep[line_idx] = false;
                    } else {
                        live &= !bit;
                    }
                }
                SlotOp::Load(slot) => {
                    let bit = 1u64 << slot;
                    live |= bit;
                    ever_loaded |= bit;
                }
            }
        }
    }

    for (slot, line_opt) in alloca_line.iter().enumerate() {
        if let Some(line_idx) = *line_opt
            && (ever_loaded & (1u64 << slot)) == 0
        {
            keep[line_idx] = false;
        }
    }

    let mut out = String::with_capacity(ir.len());
    for (line, keep) in lines.iter().zip(keep) {
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Every `%name` token a line mentions (labels included; they never name a value definition).
fn value_tokens(code: &str) -> impl Iterator<Item = &str> {
    code.match_indices('%').map(move |(at, _)| {
        let rest = &code[at + 1..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
            .unwrap_or(rest.len());
        &rest[..end]
    })
}

/// Whether the right-hand side of a value definition has no effect besides its result, so the
/// definition can go once nothing uses it. Loads count only when they read guest state or a
/// register/flag/vector alloca, never guest memory (a guest load may fault) and never atomic or
/// volatile ones (the memory-model barriers of #719/#722 order those); calls (except pure bit
/// intrinsics), divisions and every other instruction stay.
fn is_pure_definition(rhs: &str) -> bool {
    const PURE: &[&str] = &[
        "add ",
        "sub ",
        "mul ",
        "and ",
        "or ",
        "xor ",
        "shl ",
        "lshr ",
        "ashr ",
        "icmp ",
        "fcmp ",
        "fadd ",
        "fsub ",
        "fmul ",
        "fdiv ",
        "fneg ",
        "select ",
        "trunc ",
        "zext ",
        "sext ",
        "sitofp ",
        "uitofp ",
        "fptosi ",
        "fptoui ",
        "fpext ",
        "fptrunc ",
        "getelementptr ",
        "inttoptr ",
        "ptrtoint ",
        "bitcast ",
        "phi ",
        "extractvalue ",
        "insertvalue ",
        "extractelement ",
        "insertelement ",
        "shufflevector ",
    ];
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
    ];
    if PURE.iter().any(|op| rhs.starts_with(op)) {
        return true;
    }
    if rhs.starts_with("call ") && PURE_INTRINSICS.iter().any(|f| rhs.contains(f)) {
        return true;
    }
    let Some(load) = rhs.strip_prefix("load ") else {
        return false;
    };
    if load.starts_with("atomic ") || load.starts_with("volatile ") {
        return false;
    }
    let Some((_, ptr)) = load.split_once(", ptr %") else {
        return false;
    };
    let ptr = ptr.split([',', ' ']).next().unwrap_or_default();
    ptr.starts_with("state.")
        || GPR_NAMES.contains(&ptr)
        || FLAGS.iter().any(|f| &f.slot()[1..] == ptr)
        || ptr
            .strip_prefix("xmm")
            .or_else(|| ptr.strip_prefix("ymmh"))
            .is_some_and(|n| n.parse::<usize>().is_ok_and(|i| i < 16))
}

/// Removes pure value definitions ([`is_pure_definition`]) that nothing uses, transitively. The
/// state syncs around calls reload every register and flag the callee may write, and the load
/// forwarding plus [`drop_overwritten_slot_stores`] then leave the reloads of values the caller
/// overwrites before reading (typically the flags after a call) without a single use.
/// Appends [`TBAA_STATE_TAG`] to every load/store of a `%state.*` field and [`TBAA_GUEST_TAG`]
/// to every load/store through a provably guest-memory pointer (`inttoptr`,
/// `@__playgta6_guest_read`/`@__playgta6_guest_scratch`, or a `getelementptr`/`select`/`phi ptr`
/// derived solely from guest pointers and null/poison/undef), see [`super::TBAA_METADATA`].
/// With both classes tagged LLVM drops state stores of values that are still in the state and
/// keeps state values in registers across guest stores (including multi-byte `WindowCheck::Branch`
/// / `PageTable` loads whose pointer merges fast/slow paths through a `phi ptr`). Every other
/// access stays untagged and aliases everything.
pub(super) fn tag_state_and_guest_accesses(ir: &str) -> String {
    let lines: Vec<&str> = ir.lines().collect();
    let mut guest_ptrs: BTreeSet<&str> = BTreeSet::new();
    let mut derived: Vec<(&str, &str)> = Vec::new();
    for &line in &lines {
        let code = line.trim_start();
        let Some((lhs, rhs)) = code.split_once(" = ") else {
            continue;
        };
        if !lhs.starts_with('%') || lhs.contains(' ') {
            continue;
        }
        let name = &lhs[1..];
        if rhs.starts_with("inttoptr ")
            || rhs.starts_with("call ptr @__playgta6_guest_read(")
            || rhs.starts_with("call ptr @__playgta6_guest_scratch(")
        {
            guest_ptrs.insert(name);
        } else if rhs.starts_with("getelementptr ")
            || rhs.starts_with("phi ptr ")
            || rhs.starts_with("select i1 ")
        {
            derived.push((name, rhs));
        }
    }
    let is_guest_or_null = |tok: &str, set: &BTreeSet<&str>| -> (bool, bool) {
        let t = tok.trim();
        if matches!(t, "null" | "poison" | "undef") {
            (true, false)
        } else if let Some(n) = t.strip_prefix('%')
            && set.contains(n)
        {
            (true, true)
        } else {
            (false, false)
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &(name, rhs) in &derived {
            if guest_ptrs.contains(name) {
                continue;
            }
            let qualifies = if rhs.starts_with("getelementptr ") {
                rhs.split_once(", ptr %").is_some_and(|(_, after)| {
                    let base = after.split([',', ' ']).next().unwrap_or_default();
                    guest_ptrs.contains(base)
                })
            } else if let Some(rest) = rhs.strip_prefix("phi ptr ") {
                let mut any_guest = false;
                let mut all_ok = true;
                for chunk in rest.split('[').skip(1) {
                    let Some((val, _)) = chunk.split_once(',') else {
                        all_ok = false;
                        break;
                    };
                    let (ok, is_guest) = is_guest_or_null(val, &guest_ptrs);
                    if !ok {
                        all_ok = false;
                        break;
                    }
                    any_guest |= is_guest;
                }
                all_ok && any_guest
            } else if let Some(after_cond) = rhs
                .strip_prefix("select i1 ")
                .and_then(|s| s.split_once(", ptr "))
                .map(|(_, r)| r)
                && let Some((a, b)) = after_cond.split_once(", ptr ")
            {
                let (ok_a, ga) = is_guest_or_null(a, &guest_ptrs);
                let (ok_b, gb) = is_guest_or_null(b, &guest_ptrs);
                ok_a && ok_b && (ga || gb)
            } else {
                false
            };
            if qualifies {
                guest_ptrs.insert(name);
                changed = true;
            }
        }
    }
    let mut out = String::with_capacity(ir.len() + ir.len() / 16);
    for line in lines {
        out.push_str(line);
        let code = line.trim_start();
        let rhs = match code.split_once(" = ") {
            Some((lhs, rhs)) if lhs.starts_with('%') && !lhs.contains(' ') => rhs,
            _ => code,
        };
        if (rhs.starts_with("load ") || rhs.starts_with("store "))
            && !rhs.contains(" volatile ")
            && !rhs.contains("!tbaa")
            && let Some((_, after)) = rhs.split_once(", ptr %")
        {
            let ptr = &after[..after.find([' ', ',']).unwrap_or(after.len())];
            let tag = if ptr.starts_with("state.") {
                Some(TBAA_STATE_TAG)
            } else if guest_ptrs.contains(ptr) {
                Some(TBAA_GUEST_TAG)
            } else {
                None
            };
            if let Some(tag) = tag {
                out.push_str(", !tbaa ");
                out.push_str(tag);
            }
        }
        out.push('\n');
    }
    out
}

pub(super) fn drop_unused_values(ir: &str) -> String {
    let lines: Vec<&str> = ir.lines().collect();
    let mut defs: BTreeMap<&str, usize> = BTreeMap::new();
    let mut uses: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, line) in lines.iter().enumerate() {
        let code = line.trim();
        let (def, rhs) = match code.split_once(" = ") {
            Some((lhs, rhs)) if lhs.starts_with('%') && !lhs.contains(' ') => {
                (Some(&lhs[1..]), rhs)
            }
            _ => (None, code),
        };
        if let Some(def) = def
            && is_pure_definition(rhs)
        {
            defs.insert(def, i);
        }
        for token in value_tokens(rhs) {
            *uses.entry(token).or_default() += 1;
        }
    }
    let mut keep = vec![true; lines.len()];
    let mut work: Vec<&str> = defs
        .keys()
        .copied()
        .filter(|d| uses.get(d).copied().unwrap_or(0) == 0)
        .collect();
    while let Some(def) = work.pop() {
        let Some(&i) = defs.get(def) else { continue };
        if !keep[i] {
            continue;
        }
        keep[i] = false;
        let rhs = lines[i].trim().split_once(" = ").map_or("", |(_, r)| r);
        for token in value_tokens(rhs) {
            if let Some(n) = uses.get_mut(token) {
                *n -= 1;
                if *n == 0 && defs.contains_key(token) {
                    work.push(token);
                }
            }
        }
    }
    let mut out = String::with_capacity(ir.len());
    for (line, keep) in lines.iter().zip(keep) {
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}
