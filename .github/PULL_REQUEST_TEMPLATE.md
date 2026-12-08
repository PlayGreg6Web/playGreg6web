## Plain-English Summary (For Non-Technical Reviewers)

> Write this section so a product manager with zero graphics/emulator background can understand the change and decide whether to merge in 15 seconds.

### What was broken (what a player/user saw)
- <!-- 1–2 plain sentences, zero jargon -->

### What this PR fixes
- <!-- 1–2 plain sentences explaining what works now -->

### Visual Proof (Before vs. After)
> For any PR that touches rendering, shaders, or emulator execution and is marked **Ready**: attach real before/after emulator screenshots via GitHub UI drag-and-drop (`user-attachments`) — **never commit PNG/JPG files into git**. (If opening via CLI, include checkpoint metrics + saved screenshot filenames and deliver the images to the reviewer.)

| Checkpoint | Before (`main`) | After (this PR) |
| --- | --- | --- |
| **Intro / Menus** | <!-- screenshot or plain description --> | <!-- screenshot or plain description --> |
| **Target Screen / 3D** | <!-- screenshot or plain description --> | <!-- screenshot or plain description --> |

### Safe to Merge?
| Check | Status |
| --- | --- |
| **Tested in real emulator?** | <!-- Yes (duration, frames, GPU errors) / No (must stay Draft!) --> |
| **Visual regressions?** | <!-- None / Details --> |
| **Automated tests & CI?** | <!-- Passing / Details --> |
| **Risk level** | <!-- Low / Medium / High — 1-sentence reason --> |
| **Recommendation** | <!-- Ready to merge / Hold (Draft) --> |

---

<details>
<summary>Technical Details (For Engineers)</summary>

### Problem & Roadmap Item
- **Roadmap item / Issue:** <!-- e.g. S2 from docs/ROADMAP.md, Closes #... -->
- **Root cause:**
- **What changed:**

### Real Emulator Verification Checklist
> If you do not have local game files to verify in the real emulator, mark this PR as **Draft** and check "Unverified in emulator" below. Agents must **never** enable auto-merge.

- [ ] Tested in the real emulator (`play_native.ps1` and/or `play_local.ps1`)
- [ ] Rebuilt fresh or delta shader pack (required if `shaders/` changed)
- [ ] Checked visual checkpoints — **no visual regressions** (splash / license text / menu / intro / 3D)
- [ ] Confirmed concrete before/after progress
- [ ] *(Draft only)* Unverified in emulator — needs local emulator verification before marking Ready

### Automated Checks & Safety
- [ ] `cargo test --workspace`
- [ ] `python -m unittest discover -s tests -v`
- [ ] `node --check` on modified JS files & `node --test tests/*.mjs`
- [ ] `ctest` on `runtime/` (if C++ changed)
- [ ] Confirmed **zero** copyrighted game files, binaries, keys, `.rpf`/`.xvd`/`.ttpf`/`.awc`, extracted assets, dumps, generated shaders, or `.env` are committed.

</details>
