# perf/integration

`origin/perf/integration` is `origin/main` plus the pending performance PRs, so a boot study measures them
together instead of everyone re-merging them by hand. It is a branch only: never a PR, never merged to main,
force-pushed on every rebuild (do not base work on it).

- Boot on it: `git fetch origin perf/integration`, then run the boot from a worktree of that ref. The tip
  commit message lists the merged PRs and their head SHAs.
- The set lives in `tools/perf_integration_prs.txt` (ordered, one PR number per line, `#` comments). Drop a PR
  once it is merged or closed; the script skips non-open PRs anyway.
- Rebuild: `python tools/build_perf_integration.py [--workdir DIR] [--push]`. It starts from a fresh `origin/main`
  in a detached worktree (default `<git-dir>/perf-integration-wt`), merges each PR head with `--no-ff` and
  updates the local `perf/integration`. `--push` force-pushes that one branch and nothing else. `--branch perf/integration-next` (any name starting with `perf/integration`) builds and pushes a
  different branch instead, so a run booting from `perf/integration` is not disturbed while the next set is assembled.
- Conflicts: git rerere is on for the run, and its cache stays in your local `.git/rr-cache`. A conflict nobody
  resolved yet stops the script (exit 2) and lists the files; resolve them in the worktree, `git add`,
  `git commit`, re-run. Later rebuilds replay the resolution. A resolution recorded on another machine is not shared.

## Canonical pack + prewarm list

Canonical pack + prewarm list live in `H:\pg6-data\prewarm\`; never delete; rebuild when the translator changes.
Every boot study on that machine boots that pack (`--shader-pack`, its `.prewarm.pg6w` sidecar is staged with it), so
runs stay comparable. `README.txt` there records the translator commit, the pack entry count and the date. Rebuild the
pack with `tools/build_shader_pack.ps1` into a new folder, re-record the list in one boot (`--dump-pipelines
--pipeline-warm-export`), write it with `tools/pack_prewarm_list.py --pack <pack>` (the match check must pass), then swap.

### Collecting the warm list

The game saves its warm list in the Chrome profile's OPFS (`playgta6-pipeline-warm/<key>.pg6w`, #3218, #3349). Chrome stores
OPFS under obfuscated names (`<profile>/Default/File System/<id>/t/00/<8 digits>`), so nobody finds it by hand any more:

- `python tools/collect_warm_list.py --profile <user-data-dir> --out <file.pg6w>` reads (never writes) the profile, keeps
  the files that validate as a browser warm list (PG6W 0x102, gzip or plain; half-written or other OPFS files are skipped)
  and writes them to `--out` (several lists are united, `--select newest|largest` keeps one). Prints counts only; the
  output holds game WGSL, so it is refused inside tracked repo paths.
- `python tools/run_browser_boot.py ... --save-warm-list <file.pg6w>` does that for the run's own profile after Chrome
  exited, before the temp profile is deleted (also with `--user-data-dir` / `--persist-profile`). A run that saved no
  list only warns.
- `tools/build_shader_pack.ps1 -PrewarmList a.pg6w,b.pg6w` and/or `-PrewarmFromProfile <user-data-dir>[,...]` unite every
  list and write `<pack>.prewarm.pg6w` through `tools/pack_prewarm_list.py --pack <final pack> --merge-existing`: pipelines
  are united by key, capped like the worker's prewarm and match-checked against the pack (under 50% matching pipelines
  fails the build). One run seldom reaches every pipeline: pass the lists of several runs.
- For an existing pack: `python tools/pack_prewarm_list.py a.pg6w b.pg6w --pack <pack> --merge-existing` (same check).
