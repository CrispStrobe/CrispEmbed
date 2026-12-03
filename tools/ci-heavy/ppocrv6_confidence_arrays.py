#!/usr/bin/env python3
"""Hosted model-free original-decoder parity on bounded synthetic F32 panels."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import types
import urllib.request

from ppocrv6_confidence_compare import DECODER_SHA, MAX_SCORE_ABSOLUTE_ERROR, require_hosted


def main():
    require_hosted()
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument('--array-reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    url = 'https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/postprocess/rec_postprocess.py'
    data = urllib.request.urlopen(url, timeout=60).read(200000)
    if hashlib.sha256(data).hexdigest() != DECODER_SHA:
        raise ValueError('Original decoder differs')
    (args.output / 'original-ctc-source.py').write_bytes(data)
    nodes = [n for n in ast.parse(data.decode()).body if isinstance(n, ast.ClassDef)
             and n.name in ('BaseRecLabelDecode', 'CTCLabelDecode')]
    if len(nodes) != 2:
        raise ValueError('Class inventory differs')
    namespace = {'np': np, 'os': os, 're': re, 'paddle': types.SimpleNamespace(Tensor=type('UnusedPaddleTensor', (), {}))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), url, 'exec'), namespace)
    dictionary = args.output / 'synthetic-dictionary.txt'
    dictionary.write_text('ä\nxy\n')
    decoder = namespace['CTCLabelDecode'](character_dict_path=str(dictionary), use_space_char=True)
    # 0=blank, 1=one Unicode char, 2=two chars in one vocabulary unit, 3=space.
    cases = {
        'blank-only': [[4, 0, 0, 0], [3, 0, 0, 0]],
        'duplicate-and-blank-separated-repeat': [[0, 2, 0, 0], [0, 4, 0, 0], [4, 0, 0, 0], [0, 3, 0, 0]],
        'first-index-ties': [[1, 1, 0, 0], [0, 1, 1, 0]],
        'unicode-multichar-space': [[0, 3, 0, 0], [0, 0, 4, 0], [0, 0, 0, 5]],
        'extreme-finite': [[-1000, 1000, 0, -1000], [1000, 0, -1000, 0], [0, 0, 1000, -1000]],
    }
    # Random test data only, no learned model or corpus execution.
    cases['deterministic-finite-array'] = np.random.default_rng(20261203).normal(size=(37, 4)).tolist()
    records = []
    for name, rows in cases.items():
        values = np.asarray(rows, dtype='<f4')
        file = args.output / (name + '.f32')
        file.write_bytes(values.tobytes())
        exp = np.exp(values - values.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        text, mean = decoder(probabilities[None, :, :])[0]
        ids = probabilities.argmax(axis=1)
        selection = np.ones(ids.size, dtype=bool)
        selection[1:] = ids[1:] != ids[:-1]
        selection &= ids != 0
        expected = probabilities[np.arange(ids.size), ids][selection]
        result = subprocess.run([str(args.array_reader), '--array', str(file), '4', '3'],
                                capture_output=True, text=True, check=True)
        output = result.stdout.splitlines()
        actual_mean = float(output[0].split()[1])
        actual_ids = [int(x.split()[1]) for x in output[1:]]
        actual_probabilities = np.asarray([float(x.split()[2]) for x in output[1:]])
        if actual_ids != ids[selection].tolist() or actual_probabilities.shape != expected.shape:
            raise ValueError('Retained IDs differ: ' + name)
        maximum = float(abs(actual_probabilities - expected).max()) if expected.size else 0.0
        error = abs(actual_mean - float(mean))
        if error > MAX_SCORE_ABSOLUTE_ERROR or maximum > MAX_SCORE_ABSOLUTE_ERROR:
            raise ValueError('Original CTC probability differs: ' + name)
        records.append({'case': name, 'text': text, 'mean': actual_mean, 'original_mean': float(mean),
                        'score_absolute_error': error, 'emission_max_absolute_error': maximum,
                        'retained_ids': actual_ids, 'retained_timesteps': np.flatnonzero(selection).tolist()})
    report = {'schema': 'crispembed.ppocrv6.model-free-ctc.v1', 'status': 'pass',
              'original_decoder_sha256': DECODER_SHA, 'max_absolute_gate': MAX_SCORE_ABSOLUTE_ERROR,
              'model_execution': False, 'records': records}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
