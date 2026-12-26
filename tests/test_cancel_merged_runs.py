#!/usr/bin/env python3
"""Only runs that main repeats are cancelled, and only after a merge."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "tools/ci/cancel_merged_runs.py"
SPEC = importlib.util.spec_from_file_location("cancel_merged_runs", SCRIPT)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def run(id, workflow, event="pull_request", branch="topic", status="queued", conclusion=None):
    return dict(id=id, workflow_id=workflow, name=f"w{workflow}", event=event, head_branch=branch,
                status=status, conclusion=conclusion)


class CancelMergedRuns(unittest.TestCase):
    def call(self, pulls, mains, merged=True, args=(), refuse=()):
        self.cancelled = []

        def api(path, method="GET"):
            if method == "POST":
                i = int(path.split("/")[-2])
                if i in refuse:
                    raise RuntimeError("HTTP 409")
                self.cancelled.append(i)
                return {}
            if "/pulls/" in path:
                return dict(merged=merged, merge_commit_sha="m", head=dict(sha="h", ref="topic"),
                            base=dict(ref="main"))
            page = int(path.rsplit("page=", 1)[1])
            all_runs = pulls if "head_sha=h&" in path else mains
            return dict(workflow_runs=all_runs[(page - 1) * 100 : page * 100])

        with patch.object(tool, "gh_api", api), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return tool.main(["--pr", "1", "--repo", "o/r", *args])

    def test_only_what_main_repeats(self):
        pulls = [run(1, 10), run(2, 20), run(3, 30, status="completed", conclusion="success"),
                 run(4, 10, event="workflow_dispatch"), run(5, 10, branch="other"), run(6, 40)]
        mains = [run(11, 10, "push", "main"), run(13, 30, "push", "main"),
                 run(14, 40, "push", "main", "completed", "cancelled")]
        self.assertEqual(self.call(pulls, mains), 0)
        self.assertEqual(self.cancelled, [1])

    def test_a_push_elsewhere_or_a_dispatch_is_no_repetition(self):
        mains = [run(11, 10, "push", "topic"), run(12, 10, "workflow_dispatch", "main")]
        self.assertEqual(self.call([run(1, 10)], mains), 0)
        self.assertEqual(self.cancelled, [])

    def test_not_merged(self):
        self.assertEqual(self.call([run(1, 10)], [run(11, 10, "push", "main")], merged=False), 1)
        self.assertEqual(self.cancelled, [])

    def test_dry_run_and_refusal(self):
        main = [run(11, 10, "push", "main"), run(12, 20, "push", "main")]
        self.assertEqual(self.call([run(1, 10)], main, args=["--dry-run"]), 0)
        self.assertEqual(self.cancelled, [])
        self.assertEqual(self.call([run(1, 10), run(2, 20)], main, refuse=[1]), 2)
        self.assertEqual(self.cancelled, [2])

    def test_all_pages(self):
        pulls = [run(i, 10, status="completed", conclusion="success") for i in range(100, 200)] + [run(1, 10)]
        self.assertEqual(self.call(pulls, [run(11, 10, "push", "main")]), 0)
        self.assertEqual(self.cancelled, [1])


if __name__ == "__main__":
    unittest.main()
