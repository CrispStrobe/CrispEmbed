"""Dump raw Dragoman SimAlign references for crispembed-diff-dragoman."""

import argparse
from pathlib import Path

import gguf
import numpy as np
import torch
from simalign import SentenceAligner

PAIRS = [
    ("μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", "Sing O goddess the wrath of Achilles"),
    ("μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος", "Ψάλλε θεά τον τρομερό θυμό του Αχιλλέα"),
    ("ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει", "The child reads the book"),
    ("οἱ φίλοι ἐν τῇ οἰκίᾳ εἰσίν", "Οι φίλοι είναι στο σπίτι"),
]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    aligner = SentenceAligner(model=str(args.model.resolve()), token_type="bpe",
                              matching_methods="a", device="cpu", layer=8)
    loader = aligner.embed_loader
    loader.emb_model.eval()
    out = gguf.GGUFWriter(args.output, "dragoman-reference")
    out.add_string("count", str(len(PAIRS)))
    for i, pair in enumerate(PAIRS):
        for side, sentence in zip(("src", "tgt"), pair):
            key = f"{i}.{side}"
            out.add_string(key, sentence)
            batch = loader.tokenizer([sentence.split()], is_split_into_words=True,
                                     padding=True, truncation=True, return_tensors="pt")
            out.add_tensor(key + ".ids", batch.input_ids[0].numpy().astype("float32"))
            out.add_tensor(key + ".words", np.array(batch.word_ids()[1:-1], dtype="float32"))
            layers = loader.emb_model(**batch, output_hidden_states=True).hidden_states
            for layer in range(9):
                out.add_tensor(f"{key}.layer.{layer}", layers[layer][0, 1:-1].numpy().copy())
        links = aligner.get_word_aligns(*(sentence.split() for sentence in pair))["inter"]
        if not links:
            raise ValueError(f"No reference links for pair {i}")
        out.add_tensor(f"{i}.links", np.array(sorted(links), dtype="float32"))
        print(i, sorted(links))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


if __name__ == "__main__":
    main()
