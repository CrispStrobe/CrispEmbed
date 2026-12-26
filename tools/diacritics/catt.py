#!/usr/bin/env python3
"""Mark a panel with CATT, to compare it with others by `score.py PANEL file:OUT`.

  python tools/diacritics/catt.py CATT WEIGHTS PANEL OUT [--threads N]

CATT is a clone of https://github.com/abjadai/catt (Apache-2.0), WEIGHTS one of the
two files of its release v2; "_eo_" in the name is the encoder alone, "_ed_" has a
decoder. Needs torch and tqdm. What CATT leaves out, as punctuation, stays unmarked.
"""

import argparse
import sys
import types
from pathlib import Path

from score import ARABIC, bare


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("catt", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    # Its model classes need these two only to be trained and evaluated.
    lightning, align = types.ModuleType("pytorch_lightning"), types.ModuleType("kaldialign")
    lightning.LightningModule, align.edit_distance = torch.nn.Module, None
    sys.modules.update(pytorch_lightning=lightning, kaldialign=align)
    sys.path.insert(0, str(a.catt))
    if "_eo_" in a.weights.name:
        from eo_pl import TashkeelModel
    else:
        from ed_pl import TashkeelModel
    from tashkeel_tokenizer import TashkeelTokenizer
    from utils import remove_non_arabic

    model = TashkeelModel(TashkeelTokenizer(), max_seq_len=1024, n_layers=6 if "_eo_" in a.weights.name else 3, learnable_pos_emb=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    model.eval()
    lines = [bare(line, ARABIC) for line in a.panel.read_text(encoding="utf-8").splitlines()]
    given = [" ".join(remove_non_arabic(line).split()) for line in lines]
    order = sorted(range(len(given)), key=lambda i: len(given[i]))
    marked = dict(zip(order, model.do_tashkeel_batch([given[i] for i in order], 16, False), strict=True))
    out = []
    for i, line in enumerate(lines):
        letters = []
        for c in marked[i]:
            if ord(c) in ARABIC and letters:
                letters[-1] += c
            elif c != " ":
                letters.append(c)
        text, at = "", 0
        for c in line:
            if at < len(letters) and letters[at][0] == c:
                text, at = text + letters[at], at + 1
            else:
                text += c
        assert at == len(letters), f"line {i + 1} has other letters"
        out.append(text)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
