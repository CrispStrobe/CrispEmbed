#!/usr/bin/env python3
"""Word alignment: CrispEmbed against the original PyTorch model.

Compares, sentence by sentence and in the order of the computation, the token ids,
the word of every token, the hidden states (absolute errors, not just the cosine)
and the final links with their scores.

    python tests/word_align_parity.py --hf MODEL_DIR --gguf MODEL.gguf [--layer 8]
        [--gguf-layer 8] [--pairs FILE.json] [--links-only]

--layer is the HF layer; --gguf-layer is needed only for a GGUF that holds more
layers than that. --pairs is a JSON list of [source words, target words].
--links-only reports the agreement of the links and passes at any (for quantized
files, whose hidden states differ by design).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

PAIRS = [
    ["ἐν ἀρχῇ ἦν ὁ λόγος , καὶ ὁ λόγος ἦν πρὸς τὸν θεόν .", "In the beginning was the Word , and the Word was with God ."],
    ["μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", "Sing , goddess , the anger of Peleus' son Achilleus"],
    ["δαίμων τις ἄρα ἐξαπατᾷ ὑμᾶς ·", "num quis vos daemon decipit ?"],
    ["Er schläft heute nicht , sagte Frau Müller-Lüdenscheidt .", "He doesn't sleep today , said Mrs. Müller-Lüdenscheidt ."],
    ["בראשית ברא אלהים את השמים ואת הארץ", "In the beginning God created the heavens and the earth"],
    ["私 は 学生 です 。", "I am a student ."],
    ["Der Preis : 1.234,56 € ( ca. 10 % ) … 😀", "The price : €1,234.56 ( ca. 10% ) ... 😀"],
    ["ja", "yes"],
]


def reference_links(a, a_words, b, b_words, threshold):
    """awesome-align's extraction='softmax'."""
    import torch

    dot = torch.from_numpy(a).double() @ torch.from_numpy(b).double().T
    p = torch.minimum(dot.softmax(1), dot.softmax(0))
    out = {}
    for i, j in (p > threshold).nonzero().tolist():
        key = (int(a_words[i]), int(b_words[j]))
        out[key] = max(out.get(key, 0.0), float(p[i, j]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--layer", type=int, default=8)
    parser.add_argument("--gguf-layer", type=int, default=0)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--links-only", action="store_true")
    parser.add_argument("--lib", help="path of libcrispembed")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    from crispembed import CrispEmbed

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModel.from_pretrained(args.hf, dtype=torch.float32).eval()
    byte_level = model.config.model_type == "roberta"
    ours = CrispEmbed(args.gguf, n_threads=args.threads, lib_path=args.lib)
    if args.gguf_layer:
        ours.set_token_layer(args.gguf_layer)

    if args.pairs:
        pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    else:
        pairs = [[a.split(), b.split()] for a, b in PAIRS]

    def encode(words):
        ids, owner = [tokenizer.cls_token_id], [-1]
        for w, word in enumerate(words):
            # A blank before the word is part of a RoBERTa token.
            pieces = tokenizer.encode((" " if byte_level else "") + word, add_special_tokens=False)
            ids += pieces
            owner += [w] * len(pieces)
        ids, owner = ids[:511] + [tokenizer.sep_token_id], owner[:511] + [-1]
        hidden = model(torch.tensor([ids]), output_hidden_states=True).hidden_states[args.layer][0]
        return np.array(ids), np.array(owner), hidden.numpy()

    bad_ids = sentences = 0
    worst_abs = worst_rel = 0.0
    worst_cos = 1.0
    worst_score = 0.0
    same = only_ref = only_ours = 0
    for source, target in pairs:
        ref = [encode(source), encode(target)]
        for words, (ids, owner, hidden) in zip((source, target), ref):
            sentences += 1
            got_ids, got_owner, got = ours.encode_words(words)
            if not (np.array_equal(ids, got_ids) and np.array_equal(owner, got_owner)):
                bad_ids += 1
                if bad_ids <= 5:
                    print("  tokens differ:", " ".join(words)[:80])
                    print("    HF  ", tokenizer.convert_ids_to_tokens(ids.tolist())[:40])
                    print("    ours", tokenizer.convert_ids_to_tokens(got_ids.tolist())[:40])
                continue
            error = np.abs(hidden - got)
            worst_abs = max(worst_abs, float(error.max()))
            worst_rel = max(worst_rel, float(np.linalg.norm(hidden - got) / np.linalg.norm(hidden)))
            cos = (hidden * got).sum(1) / np.linalg.norm(hidden, axis=1) / np.linalg.norm(got, axis=1)
            worst_cos = min(worst_cos, float(cos.min()))
        (_, wa, a), (_, wb, b) = ref
        keep_a, keep_b = wa >= 0, wb >= 0
        want = reference_links(a[keep_a], wa[keep_a], b[keep_b], wb[keep_b], 1e-3)
        have = {(i, j): s for i, j, s in ours.align_words(source, target)}
        same += len(want.keys() & have.keys())
        only_ref += len(want.keys() - have.keys())
        only_ours += len(have.keys() - want.keys())
        for key in want.keys() & have.keys():
            worst_score = max(worst_score, abs(want[key] - have[key]))

    print(f"sentences {sentences}, with other tokens than HF: {bad_ids}")
    print(f"hidden states: largest error {worst_abs:.2e}, relative {worst_rel:.2e}, lowest cosine {worst_cos:.7f}")
    print(f"links: {same} the same, {only_ref} only HF, {only_ours} only ours; largest score error {worst_score:.2e}")
    if args.links_only:
        return 0
    ok = bad_ids == 0 and worst_rel < 1e-3 and only_ref == only_ours == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
