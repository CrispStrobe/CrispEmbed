#!/usr/bin/env python3
"""Compare model-free native reading-order replay with the exact upstream methods.

Requires only NumPy/SciPy and an authenticated source copy, no torch/weights.
Only the six named methods from the pinned source are executed; do not use
this on arbitrary Python files.
"""
import argparse
import ast
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from pp_doclayout_v4_reference import PROCESSOR_BLOB, git_blob, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--binary", required=True, type=pathlib.Path)
    args = parser.parse_args()
    if git_blob(args.source) != PROCESSOR_BLOB:
        raise ValueError("unrecognized upstream reference source")
    parsed = ast.parse(args.source.read_bytes())
    original = next(n for n in parsed.body if isinstance(n, ast.ClassDef)
                    and n.name == "PPDocLayoutV4ImageProcessor")
    selected = {"_to_sparse_graph", "_find_cycle", "_remove_cycles", "_find_connected_components",
                "_topological_sort", "_decode_reading_order"}
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    if len(methods) != len(selected):
        raise ValueError("missing reference methods")
    cls = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    scope = dict(np=np, defaultdict=defaultdict, coo_matrix=coo_matrix, connected_components=connected_components)
    exec(compile(mod, str(args.source), "exec"), scope)
    ref = scope["Reference"]()

    rng = np.random.default_rng(42)
    for i in range(150):
        n = int(rng.integers(2, 30))
        successor = rng.normal(-1, 1, (n, n)).astype(np.float32)
        np.fill_diagonal(successor, -10000)
        relative = rng.normal(0, 1, (n, n)).astype(np.float32)
        relative = relative - relative.T
        logits = np.full((n, 25), -20, dtype=np.float32)
        logits[:, 22] = np.arange(n, dtype=np.float32) / 100 + 2
        boxes = np.tile(np.array([[.5, .5, .25, .25, .75, .3, .8, .75, .2, .7]], dtype=np.float32), (n, 1))
        expected = ref._decode_reading_order(relative, successor)
        actual, _ = replay(args.binary.resolve(), 200, 400, .5, [logits, boxes, relative, successor], None)
        if len(actual) != n or not all(o["rank"] == expected[o["query"]] for o in actual):
            raise AssertionError(f"reading order differs on seeded case {i}")
    print("150 seeded native-vs-pinned-upstream synthetic reading-order cases passed")


if __name__ == "__main__":
    main()
