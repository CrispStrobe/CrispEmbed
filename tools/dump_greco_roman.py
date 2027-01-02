"""Dump MiniCPM5 Greco-Roman layer inputs and first-token logits for native diff."""

import argparse
import json
from pathlib import Path

import gguf
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast


class FloatWeight(torch.nn.Module):
    """Expand BF16 weights only during the layer that uses them."""

    def forward(self, weight):
        return weight.float()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passage", default="ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει.")
    args = parser.parse_args()
    msg = ("Translate the following Ancient Greek passage into natural scholarly English. "
           "Output only the translation.\n\n" + args.passage)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model)
    prompt = tokenizer.apply_chat_template([dict(role="user", content=msg)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    config = json.loads((args.model / "config.json").read_text())
    theta = config["rope_parameters"]["rope_theta"]
    if theta != 5000000 or config["num_hidden_layers"] != 42:
        raise ValueError("unexpected MiniCPM5 profile")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                attn_implementation="eager", rope_theta=theta)
    model.eval()
    for module in list(model.modules()):
        if getattr(module, "weight", None) is not None:
            torch.nn.utils.parametrize.register_parametrization(module, "weight", FloatWeight(), unsafe=True)
    state = model(tokens, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    writer = gguf.GGUFWriter(args.output, "greco-roman-reference")
    writer.add_string("passage", args.passage)
    writer.add_string("prompt", prompt)
    writer.add_tensor("ids", tokens[0].numpy().astype("float32"))
    for layer in (0, 1, 21, 41):
        writer.add_tensor(f"layer.{layer}", state.hidden_states[layer][0].float().numpy().copy())
    writer.add_tensor("norm", state.hidden_states[-1][0, -1].float().numpy().copy())
    logits = state.logits[0, -1].float()
    writer.add_tensor("logits", logits.numpy().copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"prompt={tokens.shape[1]} first token={logits.argmax().item()}")


if __name__ == "__main__":
    main()
