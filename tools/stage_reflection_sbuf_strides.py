"""Validation and normalization for stage-level `sbuf_strides` metadata (pg6_sbuf_strides)."""
from __future__ import annotations

from typing import Any

SBUF_STRIDES_MAX_SLOTS = 64


def _u32(v: Any) -> bool:
    return type(v) is int and 0 <= v <= 0xFFFFFFFF


def normalize_sbuf_strides(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize stage-level `sbuf_strides` (`{group, binding, entries}`)."""
    if not isinstance(raw, dict):
        return None
    group, binding, entries_raw = raw.get("group"), raw.get("binding"), raw.get("entries")
    if not (_u32(group) and _u32(binding) and isinstance(entries_raw, list)):
        return None
    if not entries_raw or len(entries_raw) > SBUF_STRIDES_MAX_SLOTS:
        return None
    out_entries: list[dict[str, Any]] = []
    seen_slots: set[int] = set()
    for item in entries_raw:
        if not isinstance(item, dict):
            return None
        slot = item.get("slot")
        if not (_u32(slot) and slot < SBUF_STRIDES_MAX_SLOTS and slot not in seen_slots):
            return None
        has_b = "binding" in item and item["binding"] is not None
        has_r = "ro_pack_slot" in item and item["ro_pack_slot"] is not None
        if has_b == has_r:
            return None
        if has_b:
            if not _u32(item["binding"]):
                return None
            out_entries.append({"slot": slot, "binding": item["binding"]})
        else:
            if not _u32(item["ro_pack_slot"]):
                return None
            out_entries.append({"slot": slot, "ro_pack_slot": item["ro_pack_slot"]})
        seen_slots.add(slot)
    return {"group": group, "binding": binding, "entries": out_entries}
