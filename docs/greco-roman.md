# Greco-Roman MiniCPM5 translation research worker

[The upstream Apache-2.0 checkpoint](https://huggingface.co/bclownin/ancient-translator-minicpm5-2b-greco-roman/tree/48707002313b34dcebd921d6fe9cfb637d98bb88)
failed its authors' blind Latin translation review. Use it for experiments with
expert review. Keep it out of automatic translation and synthetic corpus
generation. This worker uses a standalone CPU llama.cpp GGML graph. Its
shared libraries must stay separate from the main CrispEmbed process.

The worker accepts `grc`, `la` and `en` in distinct pairs. It renders the
card's single-user prompt with thinking off, greedily decodes up to 512
new tokens and requires a stop token. Inputs over 1024 prompt tokens
are refused. Only Greek to English has a numerical probe so far.

## Reproduce

Use an isolated CPU environment with Transformers 4.57.6, torch,
gguf 0.19.0 and the converter dependencies. The source in `llama`
and CPU shared libraries in `lib` must both come from
[llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729).
The tested Ubuntu x64 archive has SHA-256
`13beb4f4e63e957da0488131eaf19358097f2870ecb690e42eac845575c65d9e`.
Run on a remote CPU worker with room for the original 5 GB checkpoint,
5 GB F16 GGUF, smaller variants and conversion overhead.

```bash
hf download bclownin/ancient-translator-minicpm5-2b-greco-roman \
  --revision 48707002313b34dcebd921d6fe9cfb637d98bb88 --local-dir minicpm
python tools/dump_greco_roman.py minicpm mini-ref.gguf
python llama/convert_hf_to_gguf.py minicpm --outfile mini-f16.gguf --outtype f16
sh tools/greco_roman_build.sh llama lib
lib/greco-roman mini-f16.gguf --diff mini-ref.gguf
lib/greco-roman mini-f16.gguf grc en 'ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει.'
build/crispembed-quantize mini-f16.gguf mini-q8.gguf q8_0
lib/greco-roman mini-q8.gguf --diff mini-ref.gguf
lib/greco-roman mini-q8.gguf grc en 'ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει.'
```

The reference expands BF16 weights to FP32 as each layer runs and uses
the checkpoint's RoPE base of 5,000,000. The native worker checks exact
prompt and token IDs, then uses `crispembed_diff::Ref` on all prompt
rows entering layers 0, 1, 21 and 41, the last normalized state and
the first output logits. It requires minimum row and aggregate cosine
of at least 0.999, norm ratio within 1% and the same first greedy token.
A quantized run can report differences and fail this gate. Longer output
and philological accuracy need independent review.

## Colab CPU probe

| Precision | Bytes | Worst row cosine | Logit cosine | Logit norm ratio |
|---|---:|---:|---:|---:|
| F16 | 5039002848 | 0.99999917 | 1.00000000 | 1.0001262 |
| Q8_0 | 2679706848 | 0.99749124 | 0.99968475 | 1.0057555 |
| Q8_0 with F16 attention | 3051295968 | 0.99825686 | 0.99972183 | 1.0038018 |

The mixed run added `--tensor-type 'blk.*.attn_*.weight=f16'` to the Q8_0
command. It improved the worst row cosine at layer 21 from 0.99887049
to 0.99955016. Layer 41 still fell short and the extra 372 MB brought
no first-token improvement. Retain F16 as the numerical baseline.
Both smaller variants returned the same first token (608) as the FP32
probe. The F16 logit maximum and mean absolute errors were 0.00294971
and 0.00062883. The Q8_0 errors were 0.38028097 and 0.05746274.

All three native builds generated “The slave reads the book.” for
`ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει.` The model picked one sense of
`παῖς` without enough context to exclude “child”. The full native
strings agree with one another. Only the first generated token was
checked against Transformers.
