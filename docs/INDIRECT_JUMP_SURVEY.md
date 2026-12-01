# Unresolved indirect `jmp` survey

Static census of indirect `jmp`s (no import slot) that discovery leaves on run-time dispatch,
produced by `playgta6-recomp survey-jumps <exe> [--top N] [--examples N] [--out file]`
(`recomp/src/jump_survey.rs`). It reuses the refined discovery analysis (`Analysis::unresolved_jumps`)
and re-reads each jump's local instruction window (its block plus sole-predecessor blocks) to group
by pattern: lifter reason, role (switch or tail call), jump form, index scaling, guard shape and
table/pointer location. "Reachable" walks direct calls and tail calls from the PE entry point and TLS
callbacks only; indirect calls are not followed, so it is a lower bound. The report holds addresses,
section names and counts only.

## Result for the target executable (refined discovery, 437,009 functions; refreshed on main 192b6eed)

- 8,295 unresolved indirect jumps; 750 sit in the 32,332 functions reachable from boot by direct
  calls and tail calls. Adding the recorded indirect-call targets of a native boot as roots
  (`--seed-targets`, 135k targets) lifts reachability to 253,802 functions and 4,145 jumps.
- By lifter reason (reachable static / with recorded targets): loaded_pointer 5,245 (554 / 2,791),
  memory_operand 1,795 (176 / 1,038), register_live_in 1,231 (15 / 296), table_base_unknown 15 (3 / 13),
  table_unbounded 5 (2 / 4), computed 4 (0 / 3).
  History of the table reasons: 42 / 6 (before #1781), 33 / 5 (after #1781), 15 / 5 now (#1955, #2001).
- By role: tail_call 8,275, ptr_array 11, data_table 5, switch 4. Only the 4 `switch` sites
  (3 boot-reachable with recorded targets) are genuine switch-shaped gaps; they split into 2 + 1 + 1
  sites over three different shapes (`jmp` through a base register that is live-in, scale 8, with or
  without a null check), so no rejected switch shape repeats three times and there is no matcher
  work to pick up from this survey. The `ptr_array` and `data_table` sites index a pointer array
  that exists only at run time (loaded pointer or writable `.data` anchor) and stay on dispatch.
- Pointer-slot tail calls with a statically seeded target: 21; slot-store arms: 5 closed, 12 open.

## Top patterns (total / reachable from boot)

| # | Pattern | Total | Reachable | Example sites |
|---|---------|------:|----------:|---------------|
| 1 | `jmp reg` after load of a pointer from memory, preceded by a null/equality check (base is itself a loaded pointer) | 3,027 | 346 | 0x14000646b 0x14001b525 0x1400266ac |
| 2 | `jmp [reg+disp]`, no index, preceded by a null check | 1,036 | 102 | 0x140018348 0x140051f2c 0x1400712c1 |
| 3 | `jmp reg` after load of a pointer from memory, no guard | 1,459 | 93 | 0x140008cda 0x14002682c 0x140026952 |
| 4 | as #1 but base register is live-in (argument / this) | 528 | 91 | 0x14000b049 0x140027b9e 0x140027bc3 |
| 5 | `jmp [reg+disp]`, no index, no guard | 647 | 58 | 0x140048387 0x14005aa98 0x14006acf9 |
| 6 | `jmp reg`, register live-in (pointer passed in) | 1,172 | 10 | 0x14016d002 0x14016d01c 0x140243482 |
| 7 | as #1 where the pointer slot is in `.data` (writable) | 42 | 7 | 0x14017e042 0x1404b2156 0x1404b215c |
| 15/21/25/28 (now #16, #23 in the refreshed ranking) | byte-scaled (`scale=1`) index into a loaded-pointer table | 8 | 3 | 0x14469f9f9 0x144f6683d 0x140338024 0x1406c90a0 |
| 16/18/26/27 (now #17, #19, #26, #30 in the refreshed ranking) | `jmp [base+idx*8]` with base from `.rdata`/`.data` anchor or loaded pointer (`table_base_unknown`, roles fn_table/data_table/ptr_array) | 33 | 7 | 0x142847e4d 0x14030a57a 0x14013ef7c 0x141672a85 |
| 24 (now #31, #34) | switch-role, `jmp [mem]`/`jmp reg` scale 8, base register live-in (`table_base_unknown`) | 3 | 3 | 0x1411be4ed 0x1411c0ab4 0x14198b644 |

Note: the row ids above are from the earlier survey; the pattern ranking is regenerated on each run, so ids shift. Remaining table shapes (refreshed): `table_base_unknown` fn_table with `.rdata` anchor and no guard, 13 sites, 1 reachable (e.g. 0x14030a57a 0x1405dd3dd 0x14073841a 0x140a95646); `.data` anchor with null check, 2 sites, both reachable (0x142847e4d 0x142847e6d); live-in-base switches (patterns #31, #34), 3 reachable sites.

Equality guards are null/sentinel checks of lazily initialised function pointers, not bounds checks.

Shallowest boot-reachable functions holding such jumps (entry, call depth): 0x144eacc70 (4),
0x1428cb1e0 (5), 0x140093420 (7, 247 callers), 0x140104070 (7), 0x144fc2180 (8, 650 callers),
0x14321dc10 (8), 0x141148da0 (9), 0x1402e5b80 (11, 1,986 callers, 3 sites).

## Pointer-slot tail calls (backlog 43)

The lifter already lowers every unresolved `jmp` as a tail call through the run-time dispatcher
(lifted-function lookup by the runtime target, existing unknown-target path). Discovery additionally
looks for `mov reg, [rip+slot]` ... `jmp reg` where `slot` is a base-relocated `DIR64` pointer in a
data section holding a code address, and seeds that address as a function entry
(`Analysis::pointer_slots`, `recomp/src/pointer_slot.rs`). Slots without a base relocation or with a
non-code value are ignored; the jump stays on run-time dispatch because the slot can be rewritten.
On the target executable 4 jumps have such a slot, and their targets were already entries through
the refined relocated-pointer seeding (function count unchanged at 435,718); the survey prints the
count as `pointer-slot tail calls with a statically seeded target`. The other ~8,200 go through
pointers loaded via another loaded pointer or a register, which no static slot describes.

After discovery, `pointer_slot::resolve_slot_stores` also reads every store to such a slot in the
lifted code: `mov [rip+slot], reg` with `reg` from `lea reg, [rip+code]` (or `xor reg, reg`), a vector
copy from an initialised constant, plus the relocated initial value. Each known target that is an
entry becomes a direct tail-call arm of the jump, with the run-time dispatcher as the fallback.
When nothing else can write the slot (no other store, no address-taking `lea` at or up to 0x40 below
it) the jump leaves the unresolved set. Survey line `slot-store tail calls with direct arms`; on the
target executable (main 00b8b6e0): 5 closed, 12 open; unresolved jumps 8,300 -> 8,295 (pattern #7,
`.data` slots, 42 -> 38). The rest of the `.data` slots are written by copy-assignment from another
object or a call result, or their object's address is passed on, so they stay on dispatch.
