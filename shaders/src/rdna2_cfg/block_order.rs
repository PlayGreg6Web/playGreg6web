//! Block order for the structurer (#2419).
//!
//! The structurer reads a region as "blocks in order": forward edges go to later positions,
//! loop back edges to earlier ones, and each loop spans `[header, last latch]`. Address order
//! breaks that when the compiler lays a block out before one of its forward predecessors, or
//! moves part of a loop body away from the rest. For reducible CFGs this computes a
//! topological order of the forward edges that keeps every loop body contiguous and otherwise
//! stays as close to address order as possible (lowest address first).

use std::collections::BTreeSet;

/// New order of positions `0..succs.len()` (address order, entry at 0, every position
/// reachable), or `None` to keep address order (irreducible CFG or inconsistent input).
pub(super) fn structuring_order(succs: &[Vec<usize>]) -> Option<Vec<usize>> {
    let n = succs.len();
    if n == 0 {
        return None;
    }
    let mut preds = vec![Vec::new(); n];
    for (u, ss) in succs.iter().enumerate() {
        for &v in ss {
            preds.get_mut(v)?.push(u);
        }
    }
    let rpo = reverse_postorder(succs);
    if rpo.len() != n {
        return None;
    }
    let idom = dominators(&rpo, &preds);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b];
    };

    // Loops: header -> sorted body (natural loop, plus blocks the header dominates that sit
    // between it and its last latch in address order, e.g. an early `s_endpgm` inside the loop).
    let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut back_edges = BTreeSet::new();
    for (u, ss) in succs.iter().enumerate() {
        for &v in ss {
            if dominates(v, u) {
                latches[v].push(u);
                back_edges.insert((u, v));
            }
        }
    }
    let mut bodies: Vec<Option<Vec<usize>>> = vec![None; n];
    let mut loops_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for h in 0..n {
        if latches[h].is_empty() {
            continue;
        }
        let mut in_body = vec![false; n];
        in_body[h] = true;
        let mut stack: Vec<usize> = latches[h].clone();
        while let Some(b) = stack.pop() {
            if !in_body[b] {
                in_body[b] = true;
                stack.extend(preds[b].iter().copied());
            }
        }
        let last = latches[h].iter().copied().max().unwrap_or(h);
        for b in h + 1..last {
            if !in_body[b] && dominates(h, b) {
                in_body[b] = true;
            }
        }
        let body: Vec<usize> = (0..n).filter(|&b| in_body[b]).collect();
        for &b in &body {
            loops_of[b].push(h);
        }
        bodies[h] = Some(body);
    }

    // Kahn over forward edges: inside the innermost unfinished loop first, then the block whose
    // immediate dominator was placed last (keeps each arm of a branch together), then the
    // lowest address.
    let mut indeg = vec![0usize; n];
    for (u, ss) in succs.iter().enumerate() {
        for &v in ss {
            if !back_edges.contains(&(u, v)) {
                indeg[v] += 1;
            }
        }
    }
    let mut remaining: Vec<usize> = bodies.iter().map(|b| b.as_ref().map_or(0, Vec::len)).collect();
    let mut ready: BTreeSet<usize> = (0..n).filter(|&b| indeg[b] == 0).collect();
    let mut active: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(n);
    let mut placed_at = vec![0usize; n];
    let best = |cands: &mut dyn Iterator<Item = usize>, placed_at: &[usize]| {
        cands.min_by_key(|&b| (std::cmp::Reverse(placed_at[idom[b]]), b))
    };
    while out.len() < n {
        while active.last().is_some_and(|&h| remaining[h] == 0) {
            active.pop();
        }
        let pick = match active.last() {
            Some(&h) => {
                let body = bodies[h].as_deref()?;
                let mut it = ready.iter().copied().filter(|b| body.binary_search(b).is_ok());
                best(&mut it, &placed_at)?
            }
            None => best(&mut ready.iter().copied(), &placed_at)?,
        };
        ready.remove(&pick);
        placed_at[pick] = out.len();
        out.push(pick);
        for &h in &loops_of[pick] {
            remaining[h] -= 1;
        }
        if bodies[pick].is_some() {
            active.push(pick);
        }
        for &v in &succs[pick] {
            if !back_edges.contains(&(pick, v)) {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.insert(v);
                }
            }
        }
    }
    Some(out)
}

fn reverse_postorder(succs: &[Vec<usize>]) -> Vec<usize> {
    let n = succs.len();
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        if let Some(&v) = succs[b].get(*k) {
            *k += 1;
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators (Cooper, Harvey & Kennedy); `idom[0] == 0`.
fn dominators(rpo: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let n = rpo.len();
    let mut rpo_idx = vec![0usize; n];
    for (k, &b) in rpo.iter().enumerate() {
        rpo_idx[b] = k;
    }
    const UNDEF: usize = usize::MAX;
    let mut idom = vec![UNDEF; n];
    idom[rpo[0]] = rpo[0];
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = idom[a];
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new = UNDEF;
            for &p in &preds[b] {
                if idom[p] == UNDEF {
                    continue;
                }
                new = if new == UNDEF { p } else { intersect(&idom, p, new) };
            }
            if new != UNDEF && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}
