# Contributing to `playgta6web`

Read [AGENTS.md](./AGENTS.md) and [docs/ROADMAP.md](./docs/ROADMAP.md) first.

## 1. Setup
Check your toolchains and point gitignored `.env` at your own local game copy:
```bash
python tools/local_env.py --check
python tools/local_env.py --set-game "D:\path\to\your\game"
```
See [docs/PLAY_LOCALLY.md](./docs/PLAY_LOCALLY.md) for running the Native Dawn executor (`play_native.ps1`) and Browser Wasm64 server (`play_local.ps1`).

## 2. PR Standards
- Pick one concrete item from the active phase in [docs/ROADMAP.md](./docs/ROADMAP.md) on a dedicated branch (`<track>/<slug>`).
- **No auto-merge** — humans review and merge PRs.
- **Prove it in the real emulator:** verify the fix in the emulator (with a fresh/delta shader pack if `shaders/` changed), confirm visual checkpoints did not regress, and document the concrete progress in the PR description. Open as `DRAFT` if you cannot run the emulator locally.
- Run `cargo test --workspace`, `python -m unittest discover -s tests -v`, `node --test tests/*.mjs`, and `ctest` on `runtime/` before opening a PR.
- **Never commit copyrighted game files, binaries, keys, archives, dumps, generated game shaders, or `.env`.**
