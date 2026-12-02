"""Stall poller lines (web/telemetry/thread_state_poller.js, #2419) from a browser boot's console.

The page logs `[state-poll] {json}` snapshots of the runtime's per-thread state table and
`[state-poll-stack] {json}` for long futex waits. The boot report keeps the last snapshots, the last
stack per thread row, and when the coordinator's heartbeat first went stale.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

POLL_PREFIX = "[state-poll] "
STACK_PREFIX = "[state-poll-stack] "
MAX_SNAPSHOTS = 6
MAX_STACKS = 48
_ROW_FIELDS = ("slot", "guest_tid", "name", "state", "object", "caller", "state_ms", "futex", "futex_ms", "progress_ms")


def _parse(line: str, prefix: str) -> tuple[float | None, dict[str, Any] | None]:
    at = line.find(prefix)
    if at < 0:
        return None, None
    try:
        payload = json.loads(line[at + len(prefix):])
    except ValueError:
        return None, None
    if not isinstance(payload, dict):
        return None, None
    elapsed = None
    if line.startswith("[") and "s]" in line[:12]:
        try:
            elapsed = float(line[1:line.index("s]")])
        except ValueError:
            elapsed = None
    return elapsed, payload


def extract_thread_state_poll(lines: Sequence[str] | None) -> dict[str, Any] | None:
    """Summary of the poller lines, or None when the page logged none."""
    snapshots: list[dict[str, Any]] = []
    stacks: dict[int, dict[str, Any]] = {}
    polls = 0
    first_stall_s: float | None = None
    for line in lines or ():
        if POLL_PREFIX in line:
            elapsed, snap = _parse(line, POLL_PREFIX)
            if snap is None:
                continue
            polls += 1
            snap["elapsed_s"] = elapsed
            if snap.get("stalled") is True and first_stall_s is None:
                first_stall_s = elapsed
            snapshots.append(snap)
            if len(snapshots) > MAX_SNAPSHOTS:
                snapshots.pop(0)
        elif STACK_PREFIX in line:
            elapsed, rec = _parse(line, STACK_PREFIX)
            if rec is None or not isinstance(rec.get("slot"), int):
                continue
            rec["elapsed_s"] = elapsed
            stacks.pop(rec["slot"], None)
            stacks[rec["slot"]] = rec
    if polls == 0 and not stacks:
        return None
    return {
        "polls_logged": polls,
        "first_stall_s": first_stall_s,
        "snapshots": snapshots,
        "stacks": list(stacks.values())[-MAX_STACKS:],
    }


def format_thread_state_poll_digest(summary: Mapping[str, Any] | None) -> list[str]:
    """A few text lines for the boot report digest: the last snapshot's parked threads."""
    if not isinstance(summary, Mapping) or not summary.get("snapshots"):
        return []
    last = summary["snapshots"][-1]
    coord = last.get("coordinator") or {}
    ring = last.get("ring") or {}
    rb = last.get("readback") or {}
    out = [
        "thread_state_poll: "
        f"polls={summary.get('polls_logged')} first_stall_s={summary.get('first_stall_s')} "
        f"last@{last.get('elapsed_s')}s stalled={last.get('stalled')} "
        f"coordinator_heartbeat_ms={coord.get('heartbeatMs')} activity={coord.get('activity')}/{coord.get('activityMs')}ms "
        f"ring_used={ring.get('used')}/{ring.get('cap')} readback_pending={rb.get('pending')} "
        f"threads={last.get('threadCount')} running={last.get('running')}"
    ]
    rows = [r for r in last.get("rows") or () if isinstance(r, list) and len(r) == len(_ROW_FIELDS)]
    rows.sort(key=lambda r: -max(r[6] or 0, r[8] or 0))
    for r in rows[:12]:
        row = dict(zip(_ROW_FIELDS, r))
        out.append(
            f"  slot={row['slot']} tid={row['guest_tid']} {row['name'] or '-'} {row['state']} obj={row['object']} "
            f"caller={row['caller']} for={row['state_ms']}ms futex={row['futex']}/{row['futex_ms']}ms"
        )
    return out
