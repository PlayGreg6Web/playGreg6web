## Problem
- **Roadmap item / Issue:** <!-- e.g. S2 from docs/ROADMAP.md, Fixes #... -->
- **What was broken:** <!-- Concrete bug or blocker being solved -->

## Root Cause & Fix
- **Root cause:**
- **What changed:**

## Real Emulator Verification (Required for Ready PRs)
> If you do not have local game files to verify in the real emulator, mark this PR as **Draft** and check "Unverified in emulator" below. Agents must **never** enable auto-merge.

- [ ] Tested in the real emulator (`play_native.ps1` and/or `play_local.ps1`)
- [ ] Rebuilt fresh or delta shader pack (required if `shaders/` changed)
- [ ] Checked visual checkpoints — **no visual regressions** (splash / license text / menu / intro / 3D)
- [ ] Confirmed concrete progress (describe before vs. after below):
  - **Before:**
  - **After:**
- [ ] *(Draft only)* Unverified in emulator — needs local emulator verification before marking Ready

## Automated Checks & Safety
- [ ] `cargo test --workspace`
- [ ] `python -m unittest discover -s tests -v`
- [ ] `node --check` on modified JS files & `node --test tests/*.mjs`
- [ ] `ctest` on `runtime/` (if C++ changed)
- [ ] Confirmed **zero** copyrighted game files, binaries, keys, `.rpf`/`.xvd`/`.ttpf`/`.awc`, extracted assets, dumps, generated shaders, or `.env` are included.
