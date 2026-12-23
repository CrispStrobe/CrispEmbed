"""Synthetic FireRed-OCR snapshot for converter and CLI checks, without real weights.

Token IDs of the byte alphabet, role words and added tokens match the pinned
upstream tokenizer, because the runtime hardcodes them. Everything between is
filler. The optional weights ignore the image and emit a fixed token chain.
"""
import json
from pathlib import Path

import numpy as np

BASE = 151643
ADDED = """<|endoftext|> <|im_start|> <|im_end|> <|object_ref_start|> <|object_ref_end|>
<|box_start|> <|box_end|> <|quad_start|> <|quad_end|> <|vision_start|> <|vision_end|>
<|vision_pad|> <|image_pad|> <|video_pad|> <tool_call> </tool_call> <|fim_prefix|>
<|fim_middle|> <|fim_suffix|> <|fim_pad|> <|repo_name|> <|file_sep|> <tool_response>
</tool_response> <think> </think>""".split()
ROLES = {"system": 8948, "user": 872, "assistant": 77091}
NEWLINE, EOS, ROWS = 198, 151645, 151936
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
         r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def byte_alphabet():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return [chr(b) for b in keep] + [chr(256 + i) for i in range(len(rest))]


def build_tokenizer():
    """Return (vocab, merges) with real IDs for bytes and role words."""
    placed = dict(enumerate(byte_alphabet()))
    merges, extra = [], []
    for word, index in ROLES.items():
        for end in range(1, len(word)):
            pair = [word[:end], word[end]]
            if pair not in merges:
                merges.append(pair)
            if end + 1 < len(word) and word[:end + 1] not in extra:
                extra.append(word[:end + 1])
        placed[index] = word
    placed.update(enumerate(extra, 256))
    return {placed.get(i, f"Ġfiller{i}"): i for i in range(BASE)}, merges


def write_tokenizer(folder, vocab, merges, merges_txt=None, added=None, eos="<|im_end|>"):
    """Write the upstream file set. merges_txt=False omits merges.txt."""
    added = {t: BASE + i for i, t in enumerate(ADDED)} if added is None else added
    entries = [dict(id=i, content=t, single_word=False, lstrip=False, rstrip=False,
                    normalized=False, special=i < 151657) for t, i in added.items()]
    byte_level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    data = dict(version="1.0", truncation=None, padding=None, added_tokens=entries,
                normalizer={"type": "NFC"},
                pre_tokenizer=dict(type="Sequence", pretokenizers=[
                    dict(type="Split", pattern={"Regex": SPLIT}, behavior="Isolated", invert=False),
                    byte_level]),
                post_processor=byte_level, decoder=byte_level,
                model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="",
                           end_of_word_suffix="", fuse_unk=False, byte_fallback=False,
                           ignore_merges=False, vocab=vocab, merges=merges))
    folder = Path(folder)
    write = lambda name, value: (folder / name).write_text(
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), encoding="utf-8")
    write("tokenizer.json", data)
    write("vocab.json", vocab)
    if merges_txt is not False:
        lines = merges if merges_txt is None else merges_txt
        write("merges.txt", "#version: 0.2\n" + "".join(f"{a} {b}\n" for a, b in lines))
    write("tokenizer_config.json", dict(
        tokenizer_class="Qwen2Tokenizer", eos_token=eos, pad_token="<|endoftext|>", bos_token=None,
        unk_token=None, add_prefix_space=False, errors="replace", clean_up_tokenization_spaces=False,
        added_tokens_decoder={str(e["id"]): {k: v for k, v in e.items() if k != "id"} for e in entries}))


def write_model(folder, chain=None, loop=False):
    """Write config and weights. With a chain, greedy decoding emits chain then EOS, or repeats it."""
    from safetensors.numpy import save_file
    d, folder = 64, Path(folder)
    text = dict(model_type="qwen3_vl_text", vocab_size=ROWS, hidden_size=d, intermediate_size=d,
                num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
                max_position_embeddings=4096, rms_norm_eps=1e-6, rope_theta=5000000,
                tie_word_embeddings=chain is None, eos_token_id=EOS, pad_token_id=BASE,
                rope_scaling=dict(mrope_interleaved=True, mrope_section=[4, 2, 2], rope_type="default"))
    vision = dict(model_type="qwen3_vl", depth=1, hidden_size=d, intermediate_size=d, num_heads=4,
                  in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                  out_hidden_size=d, num_position_embeddings=2304, deepstack_visual_indexes=[0],
                  hidden_act="gelu_pytorch_tanh")
    (folder / "config.json").write_text(json.dumps(dict(
        model_type="qwen3_vl", architectures=["Qwen3VLForConditionalGeneration"], text_config=text,
        vision_config=vision, tie_word_embeddings=chain is None, eos_token_id=EOS, pad_token_id=BASE,
        image_token_id=151655, video_token_id=151656, vision_start_token_id=151652,
        vision_end_token_id=151653)))
    (folder / "preprocessor_config.json").write_text(json.dumps(dict(
        size=dict(longest_edge=16777216, shortest_edge=65536), patch_size=16, temporal_patch_size=2,
        merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)))
    zeros, ones = (lambda *s: np.zeros(s, np.float32)), (lambda *s: np.ones(s, np.float32))
    llm = "model.language_model."
    if chain is None:
        save_file({llm + "norm.weight": ones(d)}, folder / "model.safetensors")
        return
    path = [NEWLINE, *chain, EOS]
    assert len(set(path)) == len(path) <= d, "each token must have one successor"
    if loop:
        path[-1] = chain[0]
    embed, head = zeros(ROWS, d), zeros(ROWS, d)
    for i, (now, after) in enumerate(zip(path, path[1:])):
        embed[now, i] = head[after, i] = 1
    w = {llm + "embed_tokens.weight": embed, llm + "lm_head.weight": head, llm + "norm.weight": ones(d)}
    layer = llm + "layers.0."
    for name in ("input_layernorm", "post_attention_layernorm"):
        w[layer + name + ".weight"] = ones(d)
    for name in ("q_norm", "k_norm"):
        w[layer + f"self_attn.{name}.weight"] = ones(16)
    for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        w[layer + name + ".weight"] = zeros(d, d)
    vis = "model.visual."
    w.update({vis + "patch_embed.proj.weight": zeros(d, 3, 2, 16, 16), vis + "patch_embed.proj.bias": zeros(d),
              vis + "pos_embed.weight": zeros(2304, d)})
    for name in ("norm1", "norm2"):
        w.update({vis + f"blocks.0.{name}.weight": ones(d), vis + f"blocks.0.{name}.bias": zeros(d)})
    for name, out in (("attn.qkv", 3 * d), ("attn.proj", d), ("mlp.linear_fc1", d), ("mlp.linear_fc2", d)):
        w.update({vis + f"blocks.0.{name}.weight": zeros(out, d), vis + f"blocks.0.{name}.bias": zeros(out)})
    for name, norm in (("merger", d), ("deepstack_merger_list.0", 4 * d)):
        w.update({vis + name + ".norm.weight": ones(norm), vis + name + ".norm.bias": zeros(norm)})
        for fc, out in (("linear_fc1", 4 * d), ("linear_fc2", d)):
            w.update({vis + f"{name}.{fc}.weight": zeros(out, 4 * d), vis + f"{name}.{fc}.bias": zeros(out)})
    save_file(w, folder / "model.safetensors")
