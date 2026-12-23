"""Pack followup_run.py as a private Kaggle CPU kernel. Does not start it.

  python followup_kaggle.py ACCOUNT FOLDER

Uses the worker of kaggle_run.py, which the gate run proved, with another runner and
name. kaggle_run.py itself stays as it was, because the gate receipt pins it.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CHANGES = (
    ('"crispembed-dbnet-undilated-cpu-1222", "CrispEmbed DBNet undilated CPU 1222"',
     '"crispembed-dbnet-followup-cpu-1222", "CrispEmbed DBNet followup CPU 1222"'),
    ('"runner/gate_run.py", "runner/capture.cpp"', '"runner/gate_run.py", "runner/followup_run.py", "runner/capture.cpp"'),
    ('runner = root / LANE / "runner/gate_run.py"', 'runner = root / LANE / "runner/followup_run.py"'),
)


def patch(source):
    for old, new in CHANGES:
        if source.count(old) != 1:
            raise SystemExit(f"kaggle_run.py changed: {old}")
        source = source.replace(old, new)
    return source


def main(account, folder):
    path = HERE / "kaggle_run.py"
    module = dict(__name__="followup", __file__=str(path))
    exec(compile(patch(path.read_text()), str(path), "exec"), module)
    module["prepare"](account, folder)
    script = Path(folder) / "dbnet_undilated.py"
    script.write_text(patch(script.read_text()))


if __name__ == "__main__":
    main(*sys.argv[1:])
