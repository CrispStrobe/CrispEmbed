"""Measure the archived reference and the learned position table. Needs numpy and gguf.

Usage: python -I reference_probe.py qwen3vl-fox.gguf MODEL-f16.gguf MODEL-q8_0.gguf > reference.json
The reference is a member of run artifact 17427219719. Both model files are the pinned ones.
"""
import hashlib
import json
from pathlib import Path
import sys

import gguf
import numpy as np

REFERENCE = "97f2c86f67490256501b5b23925a2fa721926fe28ae6242d23ec6ccc1403131c"
GRID, MARGIN = (12, 50), (785, 2124)


def interpolate(table, h, w):
    """fast_pos_embed_interpolate from Transformers 4.57.6, in raster order."""
    y, x = np.linspace(0, 47, h, dtype=np.float32), np.linspace(0, 47, w, dtype=np.float32)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, 47), np.minimum(x0 + 1, 47)
    dy, dx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    g = table.reshape(48, 48, -1)
    return ((1 - dy) * ((1 - dx) * g[y0][:, x0] + dx * g[y0][:, x1])
            + dy * ((1 - dx) * g[y1][:, x0] + dx * g[y1][:, x1])).reshape(h * w, -1)


def compare(a, b):
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return dict(cos=round(float(cos.min()), 6), max_abs=round(float(abs(a - b).max()), 5),
                relative=round(float(np.linalg.norm(a - b) / np.linalg.norm(a)), 5))


def main(ref, full, quant):
    if hashlib.sha256(Path(ref).read_bytes()).hexdigest() != REFERENCE:
        raise SystemExit("reference differs from its pin")
    taps = {t.name: t.data for t in gguf.GGUFReader(ref).tensors}
    logits = np.asarray(taps["last_logits"]).ravel()
    order = np.argsort(-logits)[:5]
    tables = []
    for path in (full, quant):
        t = next(t for t in gguf.GGUFReader(path).tensors if t.name == "v.pos_embed.weight")
        tables.append(gguf.dequantize(t.data, t.tensor_type).reshape(2304, 1024).astype(np.float32))
    norms = {}
    for i in range(24):
        x = np.asarray(taps[f"vis_layer_{i}"]).reshape(-1, 1024)
        n, peak = np.linalg.norm(x, axis=1), np.unravel_index(abs(x).argmax(), x.shape)
        norms[f"vis_layer_{i}"] = dict(median=round(float(np.median(n)), 2), max=round(float(n.max()), 2),
                                       rows_over_3x_median=int((n > 3 * np.median(n)).sum()),
                                       peak=round(float(x[peak]), 1), peak_dimension=int(peak[1]))
    print(json.dumps(dict(
        reference_sha256=REFERENCE, grid=GRID,
        top_logits=[[int(i), round(float(logits[i]), 4)] for i in order],
        margin=dict(ids=MARGIN, value=round(float(logits[MARGIN[0]] - logits[MARGIN[1]]), 4)),
        position_table=compare(*tables), interpolated_position=compare(*(interpolate(t, *GRID) for t in tables)),
        row_norms=norms), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
