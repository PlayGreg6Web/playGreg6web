//! CFG -> [`StructuredNode`] lifting.
//!
//! Regions are structured over blocks in address order. Every enclosing `loop` and one-shot
//! breakable block is tracked on a construct stack, so an edge may leave several constructs at
//! once (#2419): WGSL has no labeled `break`, so a multi-level exit sets the function-wide exit
//! selector (`SetSel`) and breaks the innermost construct, and an `if (sel == k)` cascade after
//! each construct forwards it until the target construct consumes it with a plain `break` /
//! `continue`. Forward jumps to an outer merge point get a breakable block whose exit is that
//! merge. Only regions these cannot express (irreducible cycles) fall back to `Dispatch`.

use std::collections::BTreeSet;

use super::block_order;
use super::cascade_opt::{self, CascadePlan};

use super::{
    BlockId, ControlFlowGraph, DEFAULT_DISPATCH_MAX_ITERATIONS, MAX_STRUCTURE_BUDGET,
    MAX_STRUCTURE_DEPTH, StructuredNode, Terminator, seq,
};

/// Lift a CFG into a structured tree. Always succeeds: unstructurable regions
/// become [`StructuredNode::Dispatch`] fallbacks.
pub fn structure_cfg(cfg: &ControlFlowGraph) -> StructuredNode {
    let Some(mut s) = Structurer::new(cfg) else {
        return StructuredNode::Seq(Vec::new());
    };
    let n = s.order.len();
    match s.region(0, n, None, Lo::Plain, 0) {
        Ok(nodes) => cascade_opt::optimize_structured(seq(nodes)),
        Err(_) => s.dispatch(0, n),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fail {
    /// This shape cannot be structured here (a caller may fall back).
    Shape,
    /// Global work budget exhausted: abort to a whole-program dispatch.
    Budget,
}

/// Edge target in structuring position space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tgt {
    /// The synthetic exit block (program end).
    Exit,
    /// Position in `Structurer::order`.
    Pos(usize),
}

/// What the first position of a region is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lo {
    Plain,
    /// Header of the loop whose body this region is (do not re-detect the loop).
    LoopHeader,
    /// Start of a breakable block spanning exactly this region (do not re-wrap it).
    Breakable,
    /// Both: a breakable block wrapping the start of a loop body.
    BreakableHeader,
}

impl Lo {
    fn is_header(self) -> bool {
        matches!(self, Self::LoopHeader | Self::BreakableHeader)
    }

    fn is_wrapped(self) -> bool {
        matches!(self, Self::Breakable | Self::BreakableHeader)
    }
}

/// An enclosing construct that `break` (and, for loops, `continue`) can target.
#[derive(Debug, Clone, Copy)]
struct Ctx {
    /// Loop header position; `None` for a one-shot breakable block.
    header: Option<usize>,
    /// Position control reaches after the construct.
    exit: Option<usize>,
    id: u32,
}

/// Exit-selector value for leaving construct `id` with `break` (or `continue`). Never 0.
fn sel_code(id: u32, cont: bool) -> u32 {
    id.saturating_mul(2).saturating_add(1 + u32::from(cont))
}

fn sel_target(code: u32) -> (u32, bool) {
    ((code - 1) / 2, (code - 1) % 2 == 1)
}

/// Selector codes set anywhere inside `node`.
fn collect_codes(node: &StructuredNode, out: &mut BTreeSet<u32>) {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n {
            StructuredNode::SetSel(v) if *v != 0 => {
                out.insert(*v);
            }
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => stack.push(body),
            _ => {}
        }
    }
}

/// `true` when a plain `break` in `node` (outside nested constructs) leaves the construct
/// whose body `node` is.
fn breaks_here(node: &StructuredNode) -> bool {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n {
            StructuredNode::Break => return true,
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            _ => {}
        }
    }
    false
}

struct Structurer<'a> {
    cfg: &'a ControlFlowGraph,
    /// Reachable, non-synthetic blocks in address order.
    order: Vec<BlockId>,
    pos_of: Vec<Option<usize>>,
    /// Predecessor positions, per position.
    preds: Vec<Vec<usize>>,
    budget: usize,
    /// Enclosing constructs, outermost first.
    ctxs: Vec<Ctx>,
    /// Stack depth of each construct id when it was opened.
    ctx_depth: Vec<usize>,
}

impl<'a> Structurer<'a> {
    fn new(cfg: &'a ControlFlowGraph) -> Option<Self> {
        let reachable = cfg.reachable();
        let mut order: Vec<BlockId> = cfg
            .blocks
            .iter()
            .enumerate()
            .filter(|&(idx, b)| {
                b.id == idx && reachable.get(idx).copied().unwrap_or(false) && !b.synthetic_exit
            })
            .map(|(idx, _)| idx)
            .collect();
        if order.is_empty() {
            return None;
        }
        let mut pos_of = vec![None; cfg.blocks.len()];
        for (p, &b) in order.iter().enumerate() {
            pos_of[b] = Some(p);
        }
        let succ_pos: Vec<Vec<usize>> = order
            .iter()
            .map(|&b| {
                let mut v: Vec<usize> = cfg.blocks[b]
                    .terminator
                    .successors_inline()
                    .as_slice()
                    .iter()
                    .filter_map(|&s| pos_of.get(s).copied().flatten())
                    .collect();
                v.dedup();
                v
            })
            .collect();
        if let Some(perm) = block_order::structuring_order(&succ_pos) {
            order = perm.into_iter().map(|p| order[p]).collect();
            for (p, &b) in order.iter().enumerate() {
                pos_of[b] = Some(p);
            }
        }
        let mut preds = vec![Vec::new(); order.len()];
        for (p, &b) in order.iter().enumerate() {
            for &succ in cfg.blocks[b].terminator.successors_inline().as_slice() {
                if let Some(Some(sp)) = pos_of.get(succ) {
                    preds[*sp].push(p);
                }
            }
        }
        let budget = order
            .len()
            .saturating_mul(32)
            .saturating_add(256)
            .min(MAX_STRUCTURE_BUDGET);
        Some(Self {
            cfg,
            order,
            pos_of,
            preds,
            budget,
            ctxs: Vec::new(),
            ctx_depth: Vec::new(),
        })
    }

    fn single_entry(&self, lo: usize, hi: usize) -> bool {
        (lo + 1..hi).all(|p| self.preds[p].iter().all(|&q| q >= lo && q < hi))
    }

    fn tgt(&self, block: BlockId) -> Result<Tgt, Fail> {
        if Some(block) == self.cfg.exit_block {
            return Ok(Tgt::Exit);
        }
        match self.pos_of.get(block) {
            Some(Some(p)) => Ok(Tgt::Pos(*p)),
            _ => Err(Fail::Shape),
        }
    }

    fn is_ctx_target(&self, p: usize) -> bool {
        self.ctxs
            .iter()
            .any(|c| c.header == Some(p) || c.exit == Some(p))
    }

    /// Resolve an edge leaving the node that ends at position `q` of region
    /// `[.., hi)` (whose successor is `follow`): `Ok(None)` = falls into the
    /// next node, `Ok(Some(escape))` = needs an explicit statement.
    fn resolve(
        &self,
        x: Tgt,
        q: usize,
        hi: usize,
        follow: Option<usize>,
    ) -> Result<Option<StructuredNode>, Fail> {
        let p = match x {
            Tgt::Exit => return Ok(Some(StructuredNode::Return)),
            Tgt::Pos(p) => p,
        };
        if q < hi && p == q {
            return Ok(None);
        }
        if q >= hi && Some(p) == follow {
            return Ok(None);
        }
        let innermost = self.ctxs.len().wrapping_sub(1);
        for (d, c) in self.ctxs.iter().enumerate().rev() {
            let cont = if c.header == Some(p) {
                true
            } else if c.exit == Some(p) {
                false
            } else {
                continue;
            };
            if d == innermost {
                return Ok(Some(if cont {
                    StructuredNode::Continue
                } else {
                    StructuredNode::Break
                }));
            }
            return Ok(Some(StructuredNode::Seq(vec![
                StructuredNode::SetSel(sel_code(c.id, cont)),
                StructuredNode::Break,
            ])));
        }
        Err(Fail::Shape)
    }

    /// Open a construct, structure `[lo, hi)` as its body, close it.
    fn construct_body(
        &mut self,
        lo: usize,
        hi: usize,
        header: Option<usize>,
        exit: Option<usize>,
        lo_kind: Lo,
        depth: usize,
    ) -> Result<(StructuredNode, u32), Fail> {
        let id = u32::try_from(self.ctx_depth.len()).map_err(|_| Fail::Budget)?;
        self.ctx_depth.push(self.ctxs.len());
        self.ctxs.push(Ctx { header, exit, id });
        let r = self.region(lo, hi, exit, lo_kind, depth + 1);
        self.ctxs.pop();
        let mut body = r?;
        if !body.last().is_some_and(StructuredNode::escapes) {
            body.push(StructuredNode::Break);
        }
        Ok((seq(body), id))
    }

    /// Statements after a construct opened at stack depth `d` that forward the multi-level
    /// exits taken inside `body` to their targets in `O(1)` selector checks per depth.
    fn cascade(&self, body: &StructuredNode, d: usize, out: &mut Vec<StructuredNode>) {
        if d == 0 {
            return;
        }
        let mut codes = BTreeSet::new();
        collect_codes(body, &mut codes);
        let mut plan = CascadePlan {
            break_code: None,
            cont_code: None,
            has_outer: false,
        };
        for code in codes {
            let (id, cont) = sel_target(code);
            let Some(&td) = self.ctx_depth.get(id as usize) else {
                continue;
            };
            if td >= d {
                continue;
            }
            if td + 1 == d {
                if cont {
                    debug_assert!(plan.cont_code.is_none() || plan.cont_code == Some(code));
                    plan.cont_code = Some(code);
                } else {
                    debug_assert!(plan.break_code.is_none() || plan.break_code == Some(code));
                    plan.break_code = Some(code);
                }
            } else {
                plan.has_outer = true;
            }
        }
        if let Some(node) = cascade_opt::collapse_cascade(plan) {
            out.push(node);
        }
    }

    /// Smallest `e` in `(i, hi]` such that every edge out of `[i, e)` stays in `[i, e]`
    /// (`e == hi` standing for `follow`), targets an enclosing construct, or ends the program.
    fn forward_closure(&self, i: usize, hi: usize, follow: Option<usize>) -> Option<usize> {
        // A loop headed at `i` spans up to its latch.
        let mut e = self.preds[i]
            .iter()
            .filter(|&&p| p >= i)
            .max()
            .map_or(i, |&l| l)
            + 1;
        if e > hi {
            return None;
        }
        let mut j = i;
        while j < e {
            let succs = self.cfg.blocks[self.order[j]]
                .terminator
                .successors_inline();
            for &b in succs.as_slice() {
                let Ok(Tgt::Pos(p)) = self.tgt(b) else {
                    continue;
                };
                if (i..=e).contains(&p) {
                    continue;
                }
                if p > e && p < hi {
                    e = p;
                } else if p >= hi && Some(p) == follow {
                    e = hi;
                } else if !self.is_ctx_target(p) {
                    return None;
                }
            }
            j += 1;
        }
        Some(e)
    }

    /// Largest forward edge target `e` in `(i + 1, hi)` such that every edge out of `[i, e)`
    /// lands in `[i, e]`, on an enclosing construct target, or ends the program.
    fn inner_end(&self, i: usize, hi: usize) -> Option<usize> {
        let succ_pos = |j: usize| {
            let succs = self.cfg.blocks[self.order[j]]
                .terminator
                .successors_inline();
            succs
                .as_slice()
                .iter()
                .filter_map(|&b| match self.tgt(b) {
                    Ok(Tgt::Pos(p)) => Some(p),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let mut cands: Vec<usize> = (i..hi)
            .flat_map(succ_pos)
            .filter(|&p| p > i + 1 && p < hi)
            .collect();
        cands.sort_unstable_by(|a, b| b.cmp(a));
        cands.dedup();
        cands.into_iter().find(|&e| {
            (i..e).all(|j| {
                succ_pos(j)
                    .into_iter()
                    .all(|p| (i..=e).contains(&p) || self.is_ctx_target(p))
            })
        })
    }

    /// Wrap `[i, e)` in a breakable block whose exit is the merge point `e`, so jumps from
    /// nested regions to `e` become (multi-level) breaks.
    fn breakable(
        &mut self,
        i: usize,
        lo: usize,
        hi: usize,
        follow: Option<usize>,
        lo_kind: Lo,
        depth: usize,
    ) -> Result<Option<(Vec<StructuredNode>, usize)>, Fail> {
        let Some(mut e) = self.forward_closure(i, hi, follow) else {
            return Ok(None);
        };
        if lo_kind.is_wrapped() && i == lo && e == hi {
            // Already wrapped: peel the next-largest exit target (a loop with several
            // exits becomes a ladder of breakable blocks, one per exit target).
            let Some(e2) = self.inner_end(i, e) else {
                return Ok(None);
            };
            e = e2;
        }
        if e <= i + 1 || !self.single_entry(i, e) {
            return Ok(None);
        }
        let exit = if e < hi { Some(e) } else { follow };
        let inner = if i == lo && lo_kind.is_header() {
            Lo::BreakableHeader
        } else {
            Lo::Breakable
        };
        let d = self.ctxs.len();
        let (body, id) = match self.construct_body(i, e, None, exit, inner, depth) {
            Ok(r) => r,
            Err(Fail::Shape) => return Ok(None),
            Err(Fail::Budget) => return Err(Fail::Budget),
        };
        let mut codes = BTreeSet::new();
        collect_codes(&body, &mut codes);
        let mut nodes = match body.clone() {
            StructuredNode::Seq(nodes) => nodes,
            n => vec![n],
        };
        if matches!(nodes.last(), Some(StructuredNode::Break)) {
            nodes.pop();
        }
        if !nodes.iter().any(breaks_here) && !codes.contains(&sel_code(id, false)) {
            // Nothing leaves early: the block is redundant.
            return Ok(Some((nodes, e)));
        }
        let has_outer_or_self_sel = codes.iter().any(|&code| {
            let (tid, _) = sel_target(code);
            self.ctx_depth.get(tid as usize).is_some_and(|&td| td <= d)
        });
        if !has_outer_or_self_sel
            && let Some(eliminated) = cascade_opt::try_eliminate_trivial_breakable(&body)
        {
            return Ok(Some((eliminated, e)));
        }
        let mut out = vec![StructuredNode::Breakable {
            body: Box::new(body.clone()),
        }];
        self.cascade(&body, d, &mut out);
        Ok(Some((out, e)))
    }

    /// Structure positions `[lo, hi)`, entered at `lo`, leaving to `follow`.
    fn region(
        &mut self,
        lo: usize,
        hi: usize,
        follow: Option<usize>,
        lo_kind: Lo,
        depth: usize,
    ) -> Result<Vec<StructuredNode>, Fail> {
        if self.budget == 0 {
            return Err(Fail::Budget);
        }
        self.budget -= 1;
        if depth > MAX_STRUCTURE_DEPTH || lo >= hi || hi > self.order.len() {
            return Err(Fail::Shape);
        }
        // Single entry: interior positions may only be reached from inside.
        if !self.single_entry(lo, hi) {
            return Err(Fail::Shape);
        }

        let header_at_lo = lo_kind.is_header();
        let mut nodes = Vec::new();
        // (start position, `nodes.len()` before that node) for backtracking.
        let mut starts: Vec<(usize, usize)> = Vec::new();
        let mut i = lo;
        while i < hi {
            starts.push((i, nodes.len()));
            match self.node_at(i, hi, follow, header_at_lo && i == lo, depth) {
                Ok((mut ns, end)) => {
                    if end <= i || end > hi {
                        return Err(Fail::Shape);
                    }
                    nodes.append(&mut ns);
                    i = end;
                }
                Err(Fail::Shape) => {
                    if let Some((mut ns, end)) =
                        self.breakable(i, lo, hi, follow, lo_kind, depth)?
                    {
                        nodes.append(&mut ns);
                        i = end;
                        continue;
                    }
                    // Dispatch the smallest suffix `[j, hi)` (j = a node start)
                    // that is single-entry and whose edges stay inside / leave to
                    // `follow` / end the program. When `header_at_lo && j == lo`,
                    // let the enclosing loop handler emit `Dispatch` directly
                    // without a redundant `loop { dispatch; break; }` wrapper.
                    let Some(&(j, len)) = starts.iter().rev().find(|&&(j, _)| {
                        !(header_at_lo && j == lo)
                            && self.single_entry(j, hi)
                            && self.dispatchable(j, hi, follow)
                    }) else {
                        return Err(Fail::Shape);
                    };
                    nodes.truncate(len);
                    nodes.push(self.dispatch(j, hi));
                    i = hi;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(nodes)
    }

    /// Rotated loop: `i` jumps to the loop's condition block `p`, which branches back to the
    /// body start `i + 1` (`goto cond; body: ...; cond: if (c) goto body`). The cycle
    /// `[i + 1, p]` is entered only at `p`, so it becomes `loop { p; if (exit) break; body }`.
    fn rotated_loop(
        &mut self,
        i: usize,
        p: usize,
        hi: usize,
        follow: Option<usize>,
        depth: usize,
    ) -> Result<Option<(Vec<StructuredNode>, usize)>, Fail> {
        let h = i + 1;
        if !(h < p && p < hi) || self.preds[h].iter().filter(|&&q| q >= h).max() != Some(&p) {
            return Ok(None);
        }
        let entered_only_at_p = (h..=p).all(|pos| {
            self.preds[pos]
                .iter()
                .all(|&q| (h..=p).contains(&q) || (pos == p && q == i))
        });
        let pid = self.order[p];
        let Terminator::CondBranch {
            kind,
            target,
            fallthrough,
        } = self.cfg.blocks[pid].terminator
        else {
            return Ok(None);
        };
        if !entered_only_at_p || !kind.is_conditional() {
            return Ok(None);
        }
        let (tg, fg) = (self.tgt(target)?, self.tgt(fallthrough)?);
        let (exit_edge, cond) = if tg == Tgt::Pos(h) && fg != Tgt::Pos(h) {
            (fg, kind.negate().ok_or(Fail::Shape)?)
        } else if fg == Tgt::Pos(h) && tg != Tgt::Pos(h) {
            (tg, kind)
        } else {
            return Ok(None);
        };
        let end = p + 1;
        let exit = if end < hi { Some(end) } else { follow };
        let id = u32::try_from(self.ctx_depth.len()).map_err(|_| Fail::Budget)?;
        let d = self.ctxs.len();
        self.ctx_depth.push(d);
        self.ctxs.push(Ctx {
            header: Some(p),
            exit,
            id,
        });
        let r = (|| {
            // `resolve` with an empty local region: only construct targets and program end.
            let esc = self.resolve(exit_edge, h, h, None)?.ok_or(Fail::Shape)?;
            let mut body = vec![
                StructuredNode::Block(pid),
                StructuredNode::If {
                    cond_block: pid,
                    cond,
                    then_branch: Box::new(esc),
                    else_branch: None,
                },
            ];
            body.extend(self.region(h, p, Some(p), Lo::LoopHeader, depth + 1)?);
            if !body.last().is_some_and(StructuredNode::escapes) {
                body.push(StructuredNode::Continue);
            }
            Ok(seq(body))
        })();
        self.ctxs.pop();
        let body = match r {
            Ok(b) => b,
            Err(Fail::Shape) => return Ok(None),
            Err(Fail::Budget) => return Err(Fail::Budget),
        };
        let mut out = vec![StructuredNode::Loop {
            body: Box::new(body.clone()),
        }];
        self.cascade(&body, d, &mut out);
        Ok(Some((out, end)))
    }

    /// Structure the node starting at position `i`; returns its statements and
    /// the position right after it.
    fn node_at(
        &mut self,
        i: usize,
        hi: usize,
        follow: Option<usize>,
        is_loop_header: bool,
        depth: usize,
    ) -> Result<(Vec<StructuredNode>, usize), Fail> {
        // Natural loop headed at `i`: back edges from `[i, hi)`.
        if !is_loop_header && let Some(&latch) = self.preds[i].iter().filter(|&&p| p >= i).max() {
            if latch >= hi {
                return Err(Fail::Shape);
            }
            let end = latch + 1;
            let nf = if end < hi { Some(end) } else { follow };
            let d = self.ctxs.len();
            match self.construct_body(i, end, Some(i), nf, Lo::LoopHeader, depth) {
                Ok((body, _)) => {
                    let mut out = vec![StructuredNode::Loop {
                        body: Box::new(body.clone()),
                    }];
                    self.cascade(&body, d, &mut out);
                    return Ok((out, end));
                }
                Err(Fail::Shape) if self.single_entry(i, end) && self.dispatchable(i, end, nf) => {
                    return Ok((vec![self.dispatch(i, end)], end));
                }
                Err(e) => return Err(e),
            }
        }

        let bid = self.order[i];
        let terminator = self.cfg.blocks[bid].terminator;
        let q = i + 1;
        let mut out = vec![StructuredNode::Block(bid)];

        let (kind, target, fallthrough) = match terminator {
            Terminator::End => {
                out.push(StructuredNode::Return);
                return Ok((out, q));
            }
            Terminator::Fallthrough(t) | Terminator::Branch(t) => {
                let tg = self.tgt(t)?;
                if let Tgt::Pos(p) = tg
                    && let Some((mut ns, end)) = self.rotated_loop(i, p, hi, follow, depth)?
                {
                    out.append(&mut ns);
                    return Ok((out, end));
                }
                if let Some(esc) = self.resolve(tg, q, hi, follow)? {
                    out.push(esc);
                }
                return Ok((out, q));
            }
            Terminator::CondBranch {
                kind,
                target,
                fallthrough,
            } => (kind, target, fallthrough),
        };

        let tg = self.tgt(target)?;
        let fg = self.tgt(fallthrough)?;
        if tg == fg || !kind.is_conditional() {
            if let Some(esc) = self.resolve(tg, q, hi, follow)? {
                out.push(esc);
            }
            return Ok((out, q));
        }
        let neg = kind.negate().ok_or(Fail::Shape)?;

        // Both edges resolve locally (escapes / fall into next node).
        let rt = self.resolve(tg, q, hi, follow);
        let rf = self.resolve(fg, q, hi, follow);
        if let (Ok(et), Ok(ef)) = (&rt, &rf) {
            let node = match (et.clone(), ef.clone()) {
                (Some(et), None) => Some(StructuredNode::If {
                    cond_block: bid,
                    cond: kind,
                    then_branch: Box::new(et),
                    else_branch: None,
                }),
                (None, Some(ef)) => Some(StructuredNode::If {
                    cond_block: bid,
                    cond: neg,
                    then_branch: Box::new(ef),
                    else_branch: None,
                }),
                (Some(et), Some(ef)) => Some(StructuredNode::If {
                    cond_block: bid,
                    cond: kind,
                    then_branch: Box::new(et),
                    else_branch: Some(Box::new(ef)),
                }),
                (None, None) => None,
            };
            out.extend(node);
            return Ok((out, q));
        }

        // Forward branch over a structured region: if-skip or if/else diamond. `neg` is the
        // condition that runs the region at `q` (the branch target may be the next block).
        let (tp, neg) = match (tg, fg) {
            (Tgt::Pos(tp), Tgt::Pos(fp)) if fp == q && tp > q => (tp, neg),
            (Tgt::Pos(tp), Tgt::Pos(fp)) if tp == q && fp > q => (fp, kind),
            _ => return Err(Fail::Shape),
        };
        let (end, nf) = if tp < hi {
            (tp, Some(tp))
        } else if Some(tp) == follow {
            (hi, follow)
        } else {
            return Err(Fail::Shape);
        };

        // Detect an `if/else` diamond upfront when the last block of `[q, tp)`
        // unconditionally jumps past `tp` to a merge target that is not an
        // enclosing loop exit. Skipping the doomed `if-skip` probe eliminates
        // O(2^D) exponential backtracking on deeply nested diamonds.
        let diamond_merge = if tp < hi {
            let then_last = self.order[tp - 1];
            match self.cfg.blocks[then_last].terminator {
                Terminator::Branch(merge) => match self.tgt(merge).ok() {
                    Some(Tgt::Pos(mp)) if mp > tp && mp < hi => Some((mp, Some(mp))),
                    Some(Tgt::Pos(mp)) if mp > tp && Some(mp) == follow => Some((hi, follow)),
                    _ => None,
                },
                _ => None,
            }
            .or_else(|| self.region_merge(q, tp, hi, follow))
        } else {
            None
        };
        let skip_impossible =
            diamond_merge.is_some_and(|(_, nf2)| nf2 != self.ctxs.last().and_then(|c| c.exit));

        // if (!taken) { fallthrough region }
        if !skip_impossible {
            let skip = self.region(q, end, nf, Lo::Plain, depth + 1);
            match skip {
                Ok(then_nodes) => {
                    out.push(StructuredNode::If {
                        cond_block: bid,
                        cond: neg,
                        then_branch: Box::new(seq(then_nodes)),
                        else_branch: None,
                    });
                    return Ok((out, end));
                }
                Err(Fail::Budget) => return Err(Fail::Budget),
                Err(Fail::Shape) => {}
            }
        }

        // Diamond: then-region `[q, tp)` ends with `s_branch merge`.
        let Some((else_end, nf2)) = diamond_merge else {
            return Err(Fail::Shape);
        };
        let then_nodes = self.region(q, tp, nf2, Lo::Plain, depth + 1)?;
        let else_nodes = self.region(tp, else_end, nf2, Lo::Plain, depth + 1)?;
        out.push(StructuredNode::If {
            cond_block: bid,
            cond: neg,
            then_branch: Box::new(seq(then_nodes)),
            else_branch: Some(Box::new(seq(else_nodes))),
        });
        Ok((out, else_end))
    }

    /// The single merge point `m > tp` that every edge leaving `[q, tp)` targets (besides
    /// enclosing construct targets and program end), as `(else_end, follow)` for a diamond.
    fn region_merge(
        &self,
        q: usize,
        tp: usize,
        hi: usize,
        follow: Option<usize>,
    ) -> Option<(usize, Option<usize>)> {
        let mut merge = None;
        for j in q..tp {
            let succs = self.cfg.blocks[self.order[j]].terminator.successors_inline();
            for &b in succs.as_slice() {
                let Ok(Tgt::Pos(p)) = self.tgt(b) else {
                    continue;
                };
                if (q..tp).contains(&p) || self.is_ctx_target(p) {
                    continue;
                }
                if p <= tp || merge.is_some_and(|m| m != p) {
                    return None;
                }
                merge = Some(p);
            }
        }
        match merge? {
            m if m < hi => Some((m, Some(m))),
            m if Some(m) == follow => Some((hi, follow)),
            _ => None,
        }
    }

    /// `[i, hi)` can become a dispatcher iff every edge stays inside, leaves
    /// to `follow`, or ends the program.
    fn dispatchable(&self, i: usize, hi: usize, follow: Option<usize>) -> bool {
        (i..hi).all(|p| {
            let succs = self.cfg.blocks[self.order[p]]
                .terminator
                .successors_inline();
            succs.as_slice().iter().all(|&b| match self.tgt(b) {
                Ok(Tgt::Exit) => true,
                Ok(Tgt::Pos(x)) => (i..hi).contains(&x) || Some(x) == follow,
                Err(_) => true,
            })
        })
    }

    fn dispatch(&self, i: usize, hi: usize) -> StructuredNode {
        let blocks = self.order[i..hi].to_vec();
        StructuredNode::Dispatch {
            entry: blocks.first().copied().unwrap_or(0),
            blocks,
            max_iterations: DEFAULT_DISPATCH_MAX_ITERATIONS,
        }
    }
}
