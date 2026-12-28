"""Read the compact POS network from a shipped v3 GGUF."""

import gguf
import torch

from report_refinement import check
from train_pos import Model


def model_from_gguf(reader):
    vocab = {key: reader.get_field("pos." + key).contents() for key in ("word", "char", "upos")}
    model = Model(vocab)
    state = model.state_dict()
    raw = {t.name.removeprefix("pos."): torch.from_numpy(
        gguf.quants.dequantize(t.data, t.tensor_type).copy())
        for t in reader.tensors if t.name.startswith("pos.")}
    for name in ("word", "char", "trans"):
        state[name + ".weight"] = raw[name + ".weight"]
    state["attn.weight"] = raw["attn"].unsqueeze(0)
    for name in ("upos_hid", "upos_clf"):
        for suffix in ("weight", "bias"):
            state[name + "." + suffix] = raw[name + "." + suffix]
    for layer in range(2):
        for name in ("gate", "highway"):
            for suffix in ("weight", "bias"):
                state[f"{name}.{layer}.{suffix}"] = raw[f"{name}{layer}.{suffix}"]

    def cell(source, dest, reverse=""):
        ih, hh = (dest + f"weight_{side}_l0" + reverse for side in ("ih", "hh"))
        ni, nh = state[ih].size(1), state[hh].size(1)
        w = raw[source + ".weight"]
        state[ih], state[hh] = w[:, :ni], w[:, ni:ni + nh]
        state[dest + "bias_ih_l0" + reverse] = raw[source + ".bias"]
        state[dest + "bias_hh_l0" + reverse].zero_()
        check(not raw[source + ".h"].any() and not raw[source + ".c"].any(), "nonzero initial state")

    cell("chars", "chars.")
    for layer in range(2):
        cell(f"l{layer}_0", f"layers.{layer}.")
        cell(f"l{layer}_1", f"layers.{layer}.", "_reverse")
    model.load_state_dict(state)
    return vocab, model


