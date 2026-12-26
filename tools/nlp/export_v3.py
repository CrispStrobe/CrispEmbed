"""Pack a compact or frozen Stanza 1.11 POS model and a compatible native v2 syntax/NER checkpoint."""

import argparse
import hashlib
from pathlib import Path
import torch
import gguf

PACKS = dict(ar="padt", he="iahltknesset", la="ittb", grc="perseus", fa="perdt")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(lang, root, base, output, split=None, compact=None):
    weights = compact or root / lang / "pos" / (PACKS[lang] + "_nocharlm.pt")
    vectors = root / lang / "pretrain" / "conll17.pt"
    d = torch.load(weights, map_location="cpu", weights_only=True)
    pretrained = (
        None if compact else torch.load(vectors, map_location="cpu", weights_only=True)
    )
    state = d["model"]
    prev = gguf.GGUFReader(str(base))
    arch = prev.get_field("general.architecture").contents()
    if not (
        (arch == "crisp_ar_v2" and lang == "ar")
        or (
            arch == "crisp_nlp_v2"
            and prev.get_field(arch + ".language").contents() == lang
        )
    ):
        raise ValueError("Wrong syntax checkpoint language")
    if any(t.tensor_type != gguf.GGMLQuantizationType.F32 for t in prev.tensors):
        raise ValueError("Start from F32")
    writer = gguf.GGUFWriter(str(output), "crisp_nlp_v3")
    writer.add_name("CrispNLP v3 " + lang)
    writer.add_string("crisp_nlp_v3.language", lang)
    writer.add_bool(
        "crisp_nlp_v3.ner",
        arch == "crisp_ar_v2" or bool(prev.get_field(arch + ".ner").contents()),
    )
    if compact:
        if d["lang"] != lang:
            raise ValueError("Wrong POS language")
        writer.add_string("pos.source", "CrispNLP compact")
        writer.add_string("pos.training_sha256", d["source"])
    else:
        writer.add_string(
            "pos.source", "stanfordnlp/stanza-" + lang + " v1.11.0 " + weights.stem
        )
        writer.add_string("vectors.sha256", digest(vectors))
    writer.add_string("base.sha256", digest(base))
    writer.add_string("pos.sha256", digest(weights))
    for t in prev.tensors:
        writer.add_tensor(t.name, t.data.copy())

    def emit(name, t):
        t = t.detach().float().contiguous()
        if t.ndim == 2:
            t = torch.nn.functional.pad(t, (0, (-t.size(1)) % 32))
        writer.add_tensor("pos." + name, t.numpy())

    for key in ("char", "word", "upos"):
        writer.add_array(
            "pos." + key, d["vocab"][key] if compact else d["vocab"][key]["_id2unit"]
        )
    if not compact:
        writer.add_array("pos.pre", pretrained["vocab"]["_id2unit"])
    writer.add_array(
        "pos.lower",
        [chr(i) + chr(i).lower() for i in range(0x110000) if chr(i).lower() != chr(i)],
    )
    if compact:
        for key in ("word", "char", "trans"):
            emit(key + ".weight", state[key + ".weight"])
        emit("attn", state["attn.weight"].flatten())
    else:
        emit("word.weight", state["word_emb.weight"])
        emit(
            "pre.weight", pretrained["emb"].float() @ state["trans_pretrained.weight"].T
        )
        emit("char.weight", state["charmodel.char_emb.weight"])
        emit("attn", state["charmodel.char_attn.weight"].flatten())
        emit("trans.weight", state["trans_char.weight"])

    def cell(name, src, suffix, h, c):
        ih, hh = (state[src + "weight_" + x + "_l0" + suffix] for x in ("ih", "hh"))
        emit(name + ".weight", torch.cat([ih, hh], 1))
        emit(
            name + ".bias",
            state[src + "bias_ih_l0" + suffix] + state[src + "bias_hh_l0" + suffix],
        )
        emit(name + ".h", h.flatten())
        emit(name + ".c", c.flatten())

    if compact:
        cell("chars", "chars.", "", torch.zeros(96), torch.zeros(96))
    else:
        cell(
            "chars",
            "charmodel.charlstm.lstm.",
            "",
            state["charmodel.charlstm_h_init"],
            state["charmodel.charlstm_c_init"],
        )
    for i in range(2):
        for j, suffix in enumerate(("", "_reverse")):
            src = f"layers.{i}." if compact else f"taggerlstm.lstm.{i}.lstm."
            h, c = [
                torch.zeros(128)
                if compact
                else state[f"taggerlstm_{k}_init"][i * 2 + j]
                for k in ("h", "c")
            ]
            cell(f"l{i}_{j}", src, suffix, h, c)
        prefix = "" if compact else "taggerlstm."
        for k in ("gate", "highway"):
            for ext in (".weight", ".bias"):
                emit(f"{k}{i}" + ext, state[f"{prefix}{k}.{i}" + ext])
    for key in ("upos_hid", "upos_clf"):
        for ext in (".weight", ".bias"):
            emit(key + ext, state[key + ext])
    if split:
        from train_split import add_to_gguf

        writer.add_string("split.sha256", digest(split))
        add_to_gguf(writer, split)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=PACKS)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path.home() / "stanza_resources")
    p.add_argument("--split", type=Path)
    p.add_argument("--compact", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    export(**vars(args))
