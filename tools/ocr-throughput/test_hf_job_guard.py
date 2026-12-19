#!/usr/bin/env python3
"""Exercise submit guards with a fake hf binary, never the actual service."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class HFGuardTests(unittest.TestCase):
    def test_submit_guard(self):
        script = Path(__file__).with_name("hf_job.sh")
        with TemporaryDirectory() as work:
            folder = Path(work)
            marker = folder / "called"
            hf = folder / "hf"
            hf.write_text("#!/bin/sh\n: > " + str(marker) + "\n")
            hf.chmod(0o755)
            env = dict(os.environ, PATH=str(folder) + os.pathsep + os.environ["PATH"])
            base = ["bash", str(script)]
            positional = ["cr.hf.co/ORG/image@sha256:" + "a"*64, "input", "model",
                          "output", "run", "model.gguf", "b"*40]
            flags = ["--model-revision", "test", "--model-file", "/model/model.gguf",
                     "--model-sha256", "c"*64, "--limit", "16"]
            for extra in ([], flags[:-2], flags + ["--limit", "32"],
                          flags + ["--paddle-batch-slots", "17"],
                          flags + ["--server-command", "override"], flags + ["--endpoint", "http://other"]):
                r = subprocess.run([*base, "--submit", *positional, *extra], env=env, capture_output=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse(marker.exists())
            r = subprocess.run([*base, *positional, *flags, "--paddle-batch-slots", "4"], env=env, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(marker.exists())
            r = subprocess.run([*base, "--submit", *positional, *flags], env=env, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(marker.exists())


if __name__ == "__main__":
    unittest.main()
