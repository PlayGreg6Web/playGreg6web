//! Post-emission LLVM IR text cleanup passes: dead slot-store elimination, transitive pure DCE,
//! and TBAA metadata tagging for `%state.*` and guest-memory accesses.

use std::collections::{BTreeMap, BTreeSet};

use crate::lift::{TBAA_GUEST_TAG, TBAA_STATE_TAG};

use super::{FLAGS, GPR_NAMES};

/// Removes stores to a GPR, flag, or vector (`%xmmN`/`%ymmhN`) alloca that a later store to the
/// same alloca overwrites in the same LLVM block with no use of the alloca in between. The allocas
/// never escape (only `load` and `store` name them), so nothing else can read the overwritten
/// value; a terminator or label ends the block and counts as a use of every alloca, as a successor
/// may load it. With the load forwarding of [`FunctionLifter::known`], a register written twice in
/// a block (`push`/`pop` pairs, `rsp` updates, flags of consecutive ALU instructions, vector math
/// chains) keeps only its last store.
pub(super) fn drop_overwritten_slot_stores(ir: &str) -> String {
    const TERMINATORS: [&str; 8] = [
        "br ",
        "switch ",
        "ret ",
        "unreachable",
        "indirectbr ",
        "invoke ",
        "resume ",
        "callbr ",
    ];
    const NUM_SLOTS: usize = 16 + 6 + 16 + 16;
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
    let lines: Vec<&str> = ir.lines().collect();
    let mut keep = vec![true; lines.len()];
    let mut pending: [Option<usize>; NUM_SLOTS] = [None; NUM_SLOTS];
    for (i, line) in lines.iter().enumerate() {
        let code = line.trim();
        if !line.starts_with(' ') || TERMINATORS.iter().any(|t| code.starts_with(t)) {
            pending = [None; NUM_SLOTS];
            continue;
        }
        let stored = code
            .strip_prefix("store ")
            .and_then(|rest| rest.rsplit_once(", ptr %"))
            .and_then(|(_, slot)| slot_of(slot));
        // Every alloca the line names (as a whole `%name` token) is read, except the stored one.
        let mut rest = code;
        while let Some(at) = rest.find('%') {
            rest = &rest[at + 1..];
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                .unwrap_or(rest.len());
            if let Some(slot) = slot_of(&rest[..end])
                && Some(slot) != stored
            {
                pending[slot] = None;
            }
            rest = &rest[end..];
        }
        if let Some(slot) = stored {
            if let Some(earlier) = pending[slot] {
                keep[earlier] = false;
            }
            pending[slot] = Some(i);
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
