"""Integration probe for the full build with the optional Arabic module enabled."""

import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--port", type=int, default=19081)
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, CRISPEMBED_ARABIC_NLP="1")
    text = "سافر أحمد إلى القاهرة."
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, XDG_CACHE_HOME=home, CRISPEMBED_CACHE_DIR=home)
        if args.v2:
            receipt = (
                Path(__file__).resolve().parents[2]
                / "docs/validation/crisparabic/v2/precision.json"
            )
            aliases = [
                key.replace("ar_v2_", "ar-v2-")
                for key in json.loads(receipt.read_text())["published"]
            ]
        else:
            aliases = [
                f"ar-core-{size}-{quant}"
                for size in ("sm", "md", "lg")
                for quant in ("f32", "f16", "q8_0", "q4_k")
            ]
        for alias in aliases:
            cmd = [args.build / "crispembed", "--arabic-nlp", alias, text]
            result = json.loads(sp.check_output(cmd, env=env))
            offline = json.loads(
                sp.check_output([cmd[0], "--offline", *cmd[1:]], env=env)
            )
            assert result == offline
            assert sum(t["dep"] == "root" for t in result["tokens"]) == 1
            if not args.v2:
                assert result["tokens"][0]["pos"] == "VERB"
                assert result["entities"][0]["label"] == "PER"
            print(alias, "fresh + offline passed", flush=True)
        cmd = [
            args.build / "crispembed-server",
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--arabic-nlp",
            alias,
        ]
        server = sp.Popen(cmd, env=env)
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urlopen(base + "/health/ready", timeout=1) as r:
                        if r.status == 200:
                            break
                except URLError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server not ready")

            def post(body):
                req = Request(
                    base + "/arabic/analyze",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=10) as r:
                    return json.load(r)

            assert post({"text": text}) == result
            try:
                post({"text": 42})
            except HTTPError as error:
                assert error.code == 400
            else:
                raise AssertionError("invalid input accepted")
            print("HTTP passed")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except sp.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
