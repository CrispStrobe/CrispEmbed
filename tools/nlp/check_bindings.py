"""Run each local GGUF through Python and compare to the native CLI."""

import json
from pathlib import Path
import subprocess as sp
import sys
from crispembed import CrispNLP
from check_models import SAMPLES, check


def main():
    library, directory, standalone = map(Path, sys.argv[1:4])
    v3 = sys.argv[4:] == ["--v3"]
    models = sorted(directory.glob("*_v3_*.gguf" if v3 else "*_v2_*.gguf"))
    assert len(models) == (6 if v3 else 60)
    for model in models:
        lang = model.name.split("_")[0]
        text = SAMPLES[lang]
        with CrispNLP(model, language=lang, lib_path=library.resolve()) as pipe:
            result, empty = pipe.pipe([text, ""])
            assert empty["tokens"] == []
            check(result, text)
            assert result == json.loads(
                sp.check_output(
                    [standalone, "--language", lang, "--model", model, text]
                )
            )
        print(model.name, "passed")


if __name__ == "__main__":
    main()
