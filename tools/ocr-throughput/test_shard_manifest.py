#!/usr/bin/env python3
"""Offline and synthetic worker receipt controls; no paid/cloud operations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import shard_manifest as s
import test_benchmark as mocks


class ShardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = []
        for i in range(24):
            image = f"img{i}.png"
            (self.root / image).write_bytes(b"owned-test" + bytes([i]))
            rows.append({"id": f"page:{i}", "image": image,
                         "class": "owned", "reference": "ab cd"})
        self.manifest = self.root / "source.jsonl"
        self.manifest.write_bytes(s.jsonl_bytes(rows))
        summary = s.prepare(self.manifest, self.root / "plan", 4)
        self.plan = Path(summary["plan_path"])
        self.plan_sha = summary["plan_sha256"]
        self.spec, self.expected, self.ranks = s.load_plan(self.plan, self.plan_sha)
        self.results = self.root / "results"
        self.results.mkdir()

    def fixture_receipts(self, fail=None, skip_rank=None, missing_timing=None):
        for rank, (spec, rows, _) in self.ranks.items():
            if not rows or rank == skip_rank:
                continue
            folder = self.results / spec["name"]
            folder.mkdir()
            records = [dict(id=r["id"], sha256=r["sha256"], class_=None,
                            reference=r["reference"], text="ab cd",
                            error="synthetic failed" if r["id"] == fail else None,
                            empty=False, truncated=False, allow_empty=False)
                       for r in rows]
            for record in records:
                record.pop("class_", None)
                record["class"] = "owned"
            (folder / "records.jsonl").write_bytes(s.jsonl_bytes(records))
            summary = {k: spec[k] for k in ("requests", "input_bytes", "manifest_sha256",
                                           "selected_ids_sha256")}
            summary.update({k: "constant" for k in s.LOCK_FIELDS}, schema_version=1,
                           succeeded=sum(r["error"] is None for r in records),
                           failed=sum(r["error"] is not None for r in records),
                           good=sum(s.good(r) for r in records))
            s.write_json(folder / "summary.json", summary)
            if rank != missing_timing:
                s.write_json(self.results / f"{spec['name']}.timing.json",
                             {"schema": s.SCHEMA, "scope": "worker_process_wall",
                              "plan_sha256": self.plan_sha, "rank": rank,
                              "manifest_sha256": spec["manifest_sha256"], "returncode": 0,
                              "started_unix_ns": (100 + 2 * rank) * 10**9,
                              "finished_unix_ns": (110 + rank) * 10**9})

    def test_partition_and_exact_makespan(self):
        self.assertEqual(len(self.expected), 24)
        self.assertTrue(all(s.rank_for(rid, 4) == rank for rid, (rank, _) in self.expected.items()))
        self.fixture_receipts()
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "merged")
        self.assertTrue(report["complete"])
        self.assertEqual(report["worker_makespan_s"], 13)  # 113 - 100, never sum durations
        self.assertEqual(report["good"], 24)
        self.assertAlmostEqual(report["observed_good_rows_per_makespan_s"], 24 / 13)

    def test_stable_assignment_under_reordering(self):
        rows = s.jsonl(self.manifest.read_bytes())
        self.manifest.write_bytes(s.jsonl_bytes(list(reversed(rows))))
        other = s.prepare(self.manifest, self.root / "reordered", 4)
        _, expected, _ = s.load_plan(Path(other["plan_path"]), other["plan_sha256"])
        self.assertEqual({i: r for i, (r, _) in self.expected.items()},
                         {i: r for i, (r, _) in expected.items()})

    def test_failed_missing_and_incomplete_timing(self):
        fail_rank = next(rank for rank, (_, rows, _) in self.ranks.items() if rank != 0 and rows)
        fail = self.ranks[fail_rank][1][0]["id"]
        self.fixture_receipts(fail=fail, skip_rank=0, missing_timing=1)
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "merged")
        self.assertFalse(report["complete"])
        self.assertEqual(report["failed_ids"], [fail])
        self.assertEqual(set(report["missing_ids"]), {r["id"] for r in self.ranks[0][1]})
        self.assertIsNone(report["worker_makespan_s"])
        self.assertIsNone(report["observed_good_rows_per_makespan_s"])

    def test_duplicate_invalidates_output(self):
        self.fixture_receipts()
        p = self.results / "rank-0000/records.jsonl"
        rows = s.jsonl(p.read_bytes())
        duplicate = rows[0]
        with p.open("ab") as stream:
            stream.write(s.jsonl_bytes([duplicate]))
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "merged")
        self.assertFalse(report["complete"])
        self.assertIn(duplicate["id"], report["invalid_ids"])
        self.assertIn(duplicate["id"], report["missing_ids"])
        merged = s.jsonl((self.root / "merged/records.jsonl").read_bytes())
        self.assertEqual(len(merged), 23)
        self.assertEqual(len({r["id"] for r in merged}), len(merged))
        self.assertIsNone(report["observed_good_rows_per_makespan_s"])

    def test_wrong_hash_and_plan_tampering(self):
        self.fixture_receipts()
        p = self.results / "rank-0000/records.jsonl"
        rows = s.jsonl(p.read_bytes())
        rows[0]["sha256"] = "f"*64
        p.write_bytes(s.jsonl_bytes(rows))
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "merged")
        self.assertIn(rows[0]["id"], report["invalid_ids"])
        manifest = self.ranks[0][2]
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            s.load_plan(self.plan, self.plan_sha)

    def test_dry_run_no_execution(self):
        a = SimpleNamespace(image="cr.hf.co/org/image@sha256:" + "a"*64,
                            run_id="run-test", model_file="ocr.gguf", model_sha256="b"*64,
                            source_revision="c"*40, input_volume="hf://buckets/org/input",
                            model_volume="hf://buckets/org/models",
                            output_volume="hf://buckets/org/private-output", job_timeout="10m")
        cmds = s.job_commands(self.plan, self.plan_sha, a, ["--concurrency", "2"])
        self.assertEqual(len(cmds), 4)
        self.assertEqual(len({c[c.index("--name")+1] for c in cmds}), 4)
        self.assertTrue(all("/input/plan/shards.json" in c and self.plan_sha in c for c in cmds))
        with self.assertRaisesRegex(ValueError, "cannot limit"):
            s.job_commands(self.plan, self.plan_sha, a, ["--limit", "1"])
        with self.assertRaisesRegex(ValueError, "permitted"):
            s.job_commands(self.plan, self.plan_sha, a, ["--server-command", "override"])

    def test_verified_eos_worker_reconciliation_and_record_tamper(self):
        t = mocks.Tests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        t.server.paddle = True
        args = ["--model", "mock", "--model-revision", "test", "--source-revision", "test",
                "--backend", "crispembed-cpu", "--paddle-batch-slots", "2",
                "--unit", "page", "--endpoint", f"http://127.0.0.1:{t.server.server_port}/v1"]
        for rank, (_, rows, _) in self.ranks.items():
            if rows:
                self.assertEqual(s.run_worker(self.plan, self.plan_sha, self.results, rank, args), 0)
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "all")
        self.assertTrue(report["complete"])
        self.assertEqual(report["completion_evidence_counts"], {"verified_eos": 24})
        p = self.results / "rank-0000/records.jsonl"
        rows = s.jsonl(p.read_bytes())
        rows[0]["token_ids"][-1] = 4
        p.write_bytes(s.jsonl_bytes(rows))
        report = s.reconcile(self.plan, self.plan_sha, self.results, self.root / "tampered")
        self.assertFalse(report["complete"])
        self.assertIn(rows[0]["id"], report["invalid_ids"])
        self.assertIsNone(report["observed_good_rows_per_makespan_s"])

    def test_real_worker_with_local_mock(self):
        t = mocks.Tests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        rank = next(i for i, (_, rows, _) in self.ranks.items() if rows)
        args = ["--model", "mock", "--model-revision", "test", "--source-revision", "test",
                "--unit", "page", "--endpoint", f"http://127.0.0.1:{t.server.server_port}/v1"]
        # Real Python subprocess and local stub server; no inference.
        self.assertEqual(s.run_worker(self.plan, self.plan_sha, self.results, rank, args), 0)
        receipt = json.loads((self.results / f"{s.rank_name(rank)}.timing.json").read_bytes())
        self.assertGreater(receipt["finished_unix_ns"], receipt["started_unix_ns"])
        self.assertEqual(receipt["returncode"], 0)
        with self.assertRaisesRegex(ValueError, "destination exists"):
            s.run_worker(self.plan, self.plan_sha, self.results, rank, args)


if __name__ == "__main__":
    unittest.main()
