"""Run the fresh comparison on the pinned InternVL2.5 2B files only."""
import os
from pathlib import Path
import sys

MODEL = "OpenGVLab/InternVL2_5-2B"
REVISION = "573169ee54df216786bb9a189e9a32a060a008cf"
WEIGHTS = "2135909ed23cb6c934a57a9f7e194c6ab128042a76f8934cdedfa0194181f50d"
HASHES = {
    "f16": "818c22b2e8a9462d5e79e43ad828fab3e1c62be6c9ea0770a8fcd24c2bbb1a4b",
    "q8_0": "5f7ba2c45c217a391691678649fbcf0f7a02a895c6a99316688f911ffc80e364",
    "q4_k": "099323e799cfd9ba0167adc8478622d06c2c89d054268fd934cdd5dd5d68dbd7",
}


def main():
    # The upstream pass runs in its own process to release torch memory.
    if "--model" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import dump_internvl2_upstream_reference as dump
        dump.MODEL_REPO, dump.MODEL_REVISION, dump.WEIGHTS_SHA256 = MODEL, REVISION, WEIGHTS
        return dump.main()

    import internvl2_fresh_compare as runner
    runner.MODEL, runner.MODEL_REVISION, runner.WEIGHTS_SHA256 = MODEL, REVISION, WEIGHTS
    runner.GGUF_REPO = "cstr/internvl2.5-2b-crispembed-GGUF"
    runner.GGUF_REVISION = "f57a449655f31262a83db61ca62be7f69d118502"
    runner.VARIANTS = {k: {"file": f"internvl2.5-2b-{k}.gguf", "sha256": sha}
                       for k, sha in HASHES.items()}
    runner.F32_FILE = "internvl2.5-2b-f32-converted.gguf"
    runner.VARIANTS["f32"] = {"file": runner.F32_FILE, "sha256": None}
    runner.CANDIDATE_RECIPES = {}
    runner.DUMPER = Path(__file__).resolve()
    os.environ["CRISPEMBED_INTERNVL2_GREEDY"] = "1"
    return runner.main(["--variants", ",".join(HASHES), "--gelu-arms", "tanh", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
