#!/usr/bin/env python3
"""Cancel the runs of a merged pull request that main repeats.

    python3 tools/ci/cancel_merged_runs.py --pr 123 [--repo owner/name] [--dry-run]

Why: a pull request that is merged before its checks end leaves them in the queue.
The push to main starts the same workflows on the merged tree, so the older ones only
hold up others. GitHub does not cancel them, because the push has another concurrency
group, and a workflow that did would wait at the end of the same queue.

Only runs of the pull request's own commits are cancelled, only for the event
pull_request, and only if main runs the same workflow on the merge commit. A
workflow that main does not run goes on, as do all runs if the pull request is not merged.
A finished run on main counts, too, unless it was itself cancelled or skipped.

Exit codes: 0 done (also if there was nothing to do), 1 the pull request is not merged,
2 some run could not be cancelled, 4 gh/API error.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

ACTIVE = {"queued", "in_progress", "pending", "waiting", "requested"}


def gh_api(path: str, method: str = "GET") -> dict:
    r = subprocess.run(["gh", "api", "-X", method, path], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"gh api {path}: {(r.stderr or r.stdout).strip()[:300]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def runs_of(repo: str, sha: str) -> list[dict]:
    """All runs for one commit. Pages are counted, as --paginate can stop early."""
    out: list[dict] = []
    page = 1
    while True:
        got = gh_api(f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100&page={page}")["workflow_runs"]
        out += got
        if len(got) < 100:
            return out
        page += 1


def repeated(of_pull: list[dict], of_main: list[dict], branch: str, base: str) -> list[dict]:
    """The active runs of the pull request whose workflow main runs as well."""
    on_main = {
        r["workflow_id"]
        for r in of_main
        if r["event"] == "push"
        and r["head_branch"] == base
        and (r["status"] in ACTIVE or r["conclusion"] not in ("cancelled", "skipped"))
    }
    return [
        r
        for r in of_pull
        if r["event"] == "pull_request"
        and r["head_branch"] == branch
        and r["status"] in ACTIVE
        and r["workflow_id"] in on_main
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--repo", default="CrispStrobe/CrispEmbed")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        p = gh_api(f"repos/{a.repo}/pulls/{a.pr}")
        if not p.get("merged"):
            print(f"{a.repo} {a.pr} is not merged: nothing cancelled")
            return 1
        found = repeated(
            runs_of(a.repo, p["head"]["sha"]),
            runs_of(a.repo, p["merge_commit_sha"]),
            p["head"]["ref"],
            p["base"]["ref"],
        )
    except (RuntimeError, KeyError, ValueError) as e:
        print(e, file=sys.stderr)
        return 4
    failed = 0
    for r in found:
        try:
            if not a.dry_run:
                gh_api(f"repos/{a.repo}/actions/runs/{r['id']}/cancel", "POST")
            print(f"{'would cancel' if a.dry_run else 'cancelled'} {r['id']} {r['name']}")
        except RuntimeError as e:
            # One that ended in the meantime cannot be cancelled.
            failed += 1
            print(e, file=sys.stderr)
    print(f"{len(found) - failed} of {len(found)} runs that {p['base']['ref']} repeats")
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
