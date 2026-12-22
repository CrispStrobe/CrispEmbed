"""Write the upload folder of the paired trigram run.

  python kernel.py ACCOUNT FOLDER
  kaggle kernels push -p FOLDER -t 5400

The worker is ../native.py as committed, with another kernel name, pairs.py as its runner and without the
Python environment for the original model, which this run does not load. Files must be committed first.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import native  # noqa: E402

SLUG, TITLE = "crispembed-qwen3vl-trigram-cpu-1222", "CrispEmbed Qwen3VL Trigram CPU 1222"
FILES = [f"{native.LANE}/trigram/{name}" for name in ("pairs.py", "protocol.json")] + native.FILES
SWAPS = ((f'SLUG, TITLE = "{native.SLUG}", "{native.TITLE}"', f'SLUG, TITLE = "{SLUG}", "{TITLE}"'),
         ('runner = root / LANE / "native_run.py"', 'runner = root / LANE / "trigram/pairs.py"'))
VENV = ("    # A separate environment on top of the image", '    finish("fetch", fetch, 1500)\n')


def swap(text):
    for old, new in SWAPS:
        if text.count(old) != 1:
            raise SystemExit(f"native.py changed: {old}")
        text = text.replace(old, new)
    if any(text.count(mark) != 1 for mark in VENV):
        raise SystemExit("native.py changed: environment step")
    head, rest = text.split(VENV[0])
    return f"{head}    python = sys.executable\n{VENV[1]}{rest.split(VENV[1])[1]}"


def prepare(account, folder):
    native.FILES, native.SLUG, native.TITLE = FILES, SLUG, TITLE
    native.prepare(account, folder)
    script = Path(folder) / "native.py"
    script.write_text(swap(script.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    prepare(*sys.argv[1:])
