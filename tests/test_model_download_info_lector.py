"""Reproduce the CrispFolio/Dart child-reaping race without a network or model."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "examples/cli"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux SIGCHLD semantics")
class LectorChildStatus(unittest.TestCase):
    def test_only_a_complete_pinned_download_can_survive_a_lost_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # Exercise the actual downloader. Give the fixture its own small pin.
            shutil.copy(CLI / "model_mgr.cpp", work)
            digest = hashlib.sha256(b"complete").hexdigest()
            (work / "model_hashes.h").write_text("""
namespace crispembed_mgr {
const char * model_pinned_sha256(const char * url) {
    return std::strcmp(url, "https://example.invalid/page") == 0 ? "%s" : nullptr;
}
}
""" % digest)
            (work / "test.cpp").write_text("""
#include <csignal>
#include "model_mgr.cpp"
extern "C" void crispembed_accept_biometric_use() {}
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    if (std::string(argv[2]) == "reaped") std::signal(SIGCHLD, SIG_IGN);
    return crispembed_mgr::download_file(argv[1], "page.gguf") ? 0 : 1;
}
""")
            subprocess.run(["c++", "-std=c++17", "-I", CLI, "-I", ROOT / "src",
                            "test.cpp", "-o", "test"], cwd=work, check=True)
            for program in ("curl", "wget"):
                tool = work / program
                tool.write_text('#!/bin/sh\nprintf "%s" "$PAYLOAD" >page.gguf.tmp\nexit "$CODE"\n')
                tool.chmod(0o755)
            dest = work / "page.gguf"
            part = work / "page.gguf.tmp"
            for url, mode, payload, code, ok in [
                ("page", "normal", "complete", 0, True),
                ("page", "normal", "tampered", 0, False),
                ("page", "normal", "complete", 1, False),
                ("page", "reaped", "complete", 0, True),
                ("page", "reaped", "partial", 1, False),
                ("page", "reaped", "tampered", 0, False),
                ("unpinned", "reaped", "complete", 0, False),
            ]:
                with self.subTest(url=url, mode=mode, payload=payload, code=code):
                    dest.unlink(missing_ok=True)
                    part.unlink(missing_ok=True)
                    # Only the two fixture executables are visible.
                    env = {"PATH": tmp, "PAYLOAD": payload, "CODE": str(code),
                           "CRISPEMBED_ALLOW_UNPINNED_MODEL": "1"}
                    result = subprocess.run(["./test", "https://example.invalid/" + url, mode],
                                            cwd=work, env=env, capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 0 if ok else 1, result.stderr)
                    self.assertEqual(dest.exists(), ok)
                    if ok:
                        self.assertEqual(dest.read_bytes(), b"complete")
                        self.assertFalse(part.exists())
                    elif mode == "normal" and code == 0:
                        self.assertFalse(part.exists())
                    elif payload == "partial":
                        self.assertEqual(part.read_bytes(), b"partial")


if __name__ == "__main__":
    unittest.main()
