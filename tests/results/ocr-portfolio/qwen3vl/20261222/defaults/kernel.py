"""Write the upload folder of the second native Qwen3-VL 2B run.

  python kernel.py ACCOUNT FOLDER
  kaggle kernels push -p FOLDER -t 5400

The worker is ../native.py as committed, with another kernel name and cases.py as its runner. Build, pins,
time limits and checksums stay the ones of the first run. Files must be committed first.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import native  # noqa: E402

SLUG, TITLE = "crispembed-qwen3vl-defaults-cpu-1222", "CrispEmbed Qwen3VL Defaults CPU 1222"
FILES = [f"{native.LANE}/{name}" for name in ("defaults/cases.py", "native.json")] + native.FILES
SWAPS = ((f'SLUG, TITLE = "{native.SLUG}", "{native.TITLE}"', f'SLUG, TITLE = "{SLUG}", "{TITLE}"'),
         ('runner = root / LANE / "native_run.py"', 'runner = root / LANE / "defaults/cases.py"'))


def prepare(account, folder):
    native.FILES, native.SLUG, native.TITLE = FILES, SLUG, TITLE
    native.prepare(account, folder)
    script = Path(folder) / "native.py"
    text = script.read_text(encoding="utf-8")
    for old, new in SWAPS:
        if text.count(old) != 1:
            raise SystemExit(f"native.py changed: {old}")
        text = text.replace(old, new)
    script.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    prepare(*sys.argv[1:])
