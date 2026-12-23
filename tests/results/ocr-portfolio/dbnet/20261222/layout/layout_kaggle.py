"""Pack layout_run.py as a private Kaggle CPU kernel. Does not start it.

  python layout_kaggle.py ACCOUNT FOLDER

Uses the worker of runner/kaggle_run.py with other files and another name, like
runner/followup_kaggle.py. The original stays as it was, because its receipt pins it.
"""
from pathlib import Path
import sys

RUNNER = Path(__file__).resolve().parents[1] / "runner"
CHANGES = (
    ('"crispembed-dbnet-undilated-cpu-1222", "CrispEmbed DBNet undilated CPU 1222"',
     '"crispembed-dbnet-layout-cpu-1222", "CrispEmbed DBNet layout CPU 1222"'),
    ('"runner/gate_run.py", "runner/capture.cpp", "runner/hook.cmake")',
     '"runner/gate_run.py", "runner/followup_run.py", "order/rule.py", "order/collect.py", "layout/pages.json", '
     '"layout/table_rule.py", "layout/layout_run.py", "layout/capture.cpp", "layout/hook.cmake")'),
    ('runner = root / LANE / "runner/gate_run.py"', 'runner = root / LANE / "layout/layout_run.py"'),
)


def patch(source):
    for old, new in CHANGES:
        if source.count(old) != 1:
            raise SystemExit(f"kaggle_run.py changed: {old}")
        source = source.replace(old, new)
    return source


def main(account, folder):
    path = RUNNER / "kaggle_run.py"
    module = dict(__name__="layout", __file__=str(path))
    exec(compile(patch(path.read_text()), str(path), "exec"), module)
    module["prepare"](account, folder)
    script = Path(folder) / "dbnet_undilated.py"
    script.write_text(patch(script.read_text()))


if __name__ == "__main__":
    main(*sys.argv[1:])
