# ByT5 cross-attention cache layout trial

Each decoder layer uses the same cross-attention keys and values for all of its output steps. The release graph packs those operands for each step. This trial packs them in the encoder-to-decoder setup graph and keeps the existing contiguous F32 layouts for both attention matrix products. Both cache allocations contain the same number of elements. At 512 encoder tokens, the existing copies of the permuted buffers materialize 18 MiB of cross-attention tensors per decoder step across six layers. This is a tensor size calculation. Runtime and physical memory traffic need measurement.

Use the [shared qualification procedure](../../../salamanca-ggml-qualification.md) and pin the release and trial commits on the same portable CPU worker. Use identical GGUF files and record their hashes. Build the standalone CLI and diff probe for each arm. The trial tree's tiny fixture checks byte-for-byte native agreement on F32 and Q8_0, with one encoder token, a short multibyte input, and the maximum 512-token input.

```sh
CRISPEMBED_BYT5_TEST_BIN="$candidate_build" BYT5_BASELINE_TEST_BIN="$baseline_build" \
  python tests/test_byt5_converter.py -v
```

For the trained checkpoint, run `tools/byt5_parity.py compare` with both binaries on the same pinned `reference` directory. Compare `encoder.f32`, `step0.f32`, `teacher.f32`, `generated.i32` and CLI stdout byte-for-byte across the two native runs. Inspect the usual upstream cosine and absolute errors separately. Keep the two NFC cases, the two decomposed cases, and the fifth expanded context from the existing reference. Include a near-cap input for layout stress. Record EOS and output cap for each arm.

Measure cross-cache setup, first decoder step and subsequent steps separately with two native CPU threads and fixed input and output lengths. Warm each arm and alternate execution order across three repetitions. Report the individual intervals, median, complete CLI time and sampled peak RSS. Require byte-identical native outputs and a repeatable improvement in complete inference before changing the released graph.
