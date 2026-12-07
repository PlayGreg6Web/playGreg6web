#!/usr/bin/env python3
"""Rebuild the `perf/integration` branch: origin/main plus the pending performance PRs.

Boot studies measure several unmerged performance PRs together. This script merges them in a
fixed order (tools/perf_integration_prs.txt) so nobody re-does the same merges and conflict
resolutions by hand. `perf/integration` is a throwaway branch: never a PR, never merged to main.

Usage: build_perf_integration.py [--config FILE] [--workdir DIR] [--branch NAME] [--push] [--no-gh-check]

* Starts from a fresh origin/main in a detached worktree (default: <git-dir>/perf-integration-wt),
  fetches each PR head (refs/pull/N/head) and runs `git merge --no-ff`. The merge commit message
  names the PR, its head branch and head SHA; a final empty commit lists the whole set.
* git rerere is on for the run: a conflict resolved once (resolve it in the worktree, `git add`,
  `git commit`) is replayed on every later rebuild. The rr-cache lives in the repo's .git, local.
* On a conflict nobody has resolved yet the script stops, prints the conflicting files and leaves
  the worktree in the conflicted state. Resolve, commit, then run the script again.
* PRs that are no longer open (merged/closed) are skipped with a note unless --no-gh-check.
* --branch NAME builds a different branch (must start with "perf/integration"), e.g. perf/integration-next,
  so a run that boots from perf/integration is not disturbed while the next set is assembled.
* --push force-pushes refs/heads/<branch> (default perf/integration) to origin and nothing else.
Exit codes: 0 ok, 1 error, 2 unresolved conflict.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

BRANCH = "perf/integration"
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_integration_prs.txt")


def run(cwd, *args, check=True):
    r = subprocess.run(["git", "-c", "rerere.enabled=true", "-c", "rerere.autoupdate=false", *args],
                       cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit("git %s failed:\n%s%s" % (" ".join(args), r.stdout, r.stderr))
    return r


def read_prs(path):
    prs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r"#?(\d+)", line)
            if not m:
                sys.exit("%s: bad line %r (expected a PR number)" % (path, line))
            n = int(m.group(1))
            if n in prs:
                sys.exit("%s: PR #%d listed twice" % (path, n))
            prs.append(n)
    return prs


def pr_info(repo, n):
    r = subprocess.run(["gh", "pr", "view", str(n), "--json", "state,headRefName,headRefOid"],
                       cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("gh pr view %d failed: %s" % (n, r.stderr.strip()))
    return json.loads(r.stdout)


def unresolved_files(wt):
    """Unmerged files that still hold conflict markers (rerere replays leave none)."""
    out = []
    for name in run(wt, "diff", "--name-only", "--diff-filter=U").stdout.split():
        try:
            with open(os.path.join(wt, name), "rb") as f:
                text = f.read()
        except OSError:
            out.append(name)
            continue
        if re.search(rb"^<<<<<<< ", text, re.M):
            out.append(name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--workdir", help="worktree to build in (default: <git-dir>/perf-integration-wt)")
    ap.add_argument("--branch", default=BRANCH, help="branch to build and push (default %(default)s; must start with perf/integration)")
    ap.add_argument("--push", action="store_true", help="force-push the branch to origin")
    ap.add_argument("--no-gh-check", action="store_true", help="do not ask gh whether each PR is still open")
    args = ap.parse_args()
    branch = args.branch
    if not re.fullmatch(r"perf/integration[A-Za-z0-9._/-]*", branch):
        sys.exit("--branch must start with perf/integration (got %r)" % branch)

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gitdir = os.path.abspath(os.path.join(repo, run(repo, "rev-parse", "--git-common-dir").stdout.strip()))
    wt = os.path.abspath(args.workdir or os.path.join(gitdir, "perf-integration-wt"))
    prs = read_prs(args.config)

    run(repo, "fetch", "origin", "main", "--quiet")
    if os.path.exists(wt):
        run(repo, "worktree", "remove", "--force", wt, check=False)
        shutil.rmtree(wt, ignore_errors=True)
    run(repo, "worktree", "prune")
    run(repo, "worktree", "add", "--detach", wt, "origin/main")
    base = run(wt, "rev-parse", "HEAD").stdout.strip()
    print("base origin/main %s" % base[:10])

    merged, skipped = [], []
    for n in prs:
        name, state = None, "OPEN"
        if not args.no_gh_check:
            info = pr_info(repo, n)
            state, name = info["state"], info["headRefName"]
            if state != "OPEN":
                print("#%d is %s, skipped" % (n, state))
                skipped.append((n, state))
                continue
        run(repo, "fetch", "origin", "pull/%d/head" % n, "--quiet")
        sha = run(repo, "rev-parse", "FETCH_HEAD").stdout.strip()
        if run(wt, "merge-base", "--is-ancestor", sha, "HEAD", check=False).returncode == 0:
            print("#%d (%s) already contained, skipped" % (n, sha[:10]))
            skipped.append((n, "already contained"))
            continue
        msg = "%s: merge PR #%d%s at %s" % (branch, n, " (%s)" % name if name else "", sha[:10])
        r = run(wt, "merge", "--no-ff", "-m", msg, sha, check=False)
        if r.returncode != 0:
            bad = unresolved_files(wt)
            if bad or run(wt, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False).returncode != 0:
                print("CONFLICT merging #%d (%s):" % (n, sha[:10]))
                for f in bad or run(wt, "diff", "--name-only", "--diff-filter=U").stdout.split():
                    print("  " + f)
                print("\nResolve in %s, `git add` the files, `git commit` (rerere records it), then re-run." % wt)
                print(r.stdout.strip())
                sys.exit(2)
            print("#%d: rerere replayed a stored resolution" % n)
            run(wt, "add", "-A")
            run(wt, "commit", "-m", msg)
        else:
            print("#%d merged at %s" % (n, sha[:10]))
        merged.append((n, name, sha))

    lines = ["%s: origin/main %s + %d PRs" % (branch, base[:10], len(merged)), ""]
    lines += ["#%d %s %s" % (n, sha[:10], name or "") for n, name, sha in merged]
    if skipped:
        lines += ["", "skipped: " + ", ".join("#%d (%s)" % s for s in skipped)]
    run(wt, "commit", "--allow-empty", "-m", "\n".join(lines))
    head = run(wt, "rev-parse", "HEAD").stdout.strip()
    run(repo, "branch", "-f", branch, head)
    print("\n%s = %s" % (branch, head))
    print("\n".join(lines))
    if args.push:
        run(repo, "push", "--force", "origin", "refs/heads/%s:refs/heads/%s" % (branch, branch))
        print("pushed %s" % branch)


if __name__ == "__main__":
    main()
