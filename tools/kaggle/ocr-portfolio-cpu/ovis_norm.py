"""Private CPU probe of the full OvisOCR3 Space paper. Keep tensors off the output volume."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys

REV = "1cc35a57a2ad8cf528536bfecedee12ad1ebb601"
DECODER_PROBES = False
VISION_PROBES = False
BLOCK_PROBES = False
ROOT = Path("/tmp/ovis")
WORK = Path("/tmp/replay")
OUT = Path("/kaggle/working")


def insert(path, key, extra):
    p = Path(path)
    text = p.read_text()
    assert text.count(key) == 1
    p.write_text(text.replace(key, key + "\n" + extra))


def add_decoder_probes():
    # In the private checkout only. Start at block N with the Python output of block N-1.
    insert("src/qwen35_graph_kv_decoder.cpp", "        const auto & l = p.w.layers[li];", """
        const char * start = std::getenv("OVIS_PROBE_START");
        if (start && int(li) < std::atoi(start)) continue;
""")
    insert("src/qwen35_ocr.cpp", "    if (graph_kv) graph_kv->reset();", r"""
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
    {
        crispembed_diff::Ref oracle;
        if (!graph_kv || pipeline || !oracle.load("prefill.gguf") ||
            core_env::on("CRISPEMBED_QWEN35_PRECISE_RMS") || std::getenv("OVIS_PROBE_START"))
            return c.fail("Unexpected decoder probe configuration");
        const auto probe = [&](int start, bool precise, bool python_input) {
            graph_kv->reset();
            const auto key = start ? "prefill.decoder.layer." + std::to_string(start - 1)
                                   : std::string("prefill.decoder.inputs_embeds");
            const auto ref = oracle.get_f32(key);
            if (!ref.first || ref.second != hidden.size()) return false;
            if (setenv("OVIS_PROBE_START", std::to_string(start).c_str(), 1) ||
                setenv("CRISPEMBED_QWEN35_PRECISE_RMS", precise ? "1" : "0", 1)) return false;
            if (!run_decoder(python_input ? ref.first : hidden.data(), pos.axes.data(), int(ids.size()), nullptr)
                || int(current.hidden.size()) != 24 - start) return false;
            const auto check_probe = [&](const std::string & stage, const std::vector<float> & values) {
                std::printf("PROBE %d %d %d ", start, int(precise), int(python_input));
                qwen35_compare(oracle, "prefill.decoder." + stage, values);
            };
            for (int i = start; i < 24; ++i)
                check_probe("layer." + std::to_string(i), current.hidden[i - start]);
            check_probe("norm", current.norm);
            return true;
        };
        for (int start : {23, 22, 20, 16, 12, 8, 4, 0})
            if (!probe(start, false, true)) return c.fail("Decoder suffix probe failed");
        if (!probe(0, true, true) || !probe(0, true, false)) return c.fail("Precise RMS probe failed");
        if (unsetenv("OVIS_PROBE_START") || setenv("CRISPEMBED_QWEN35_PRECISE_RMS", "0", 1))
            return c.fail("Could not restore decoder configuration");
        graph_kv->reset();
    }
#endif
""")


def add_vision_probes():
    # The paper test owns both translation units. No replacement is active in the baseline.
    insert("src/qwen35_vision.h", "namespace qwen35_ocr {", """
#ifdef CRISPEMBED_OVISOCR3_AUDIT_PAPER
inline thread_local const float * audit_vision_input = nullptr;
inline thread_local size_t audit_first_block = 0;
#endif
""")
    insert("src/qwen35_vision.cpp", "    auto hidden = output.embedded;", """
#ifdef CRISPEMBED_OVISOCR3_AUDIT_PAPER
    if (audit_vision_input) std::copy_n(audit_vision_input, hidden.size(), hidden.data());
#endif
""")
    insert("src/qwen35_vision.cpp", "        const auto & layer = w.layers[layer_index];", """
#ifdef CRISPEMBED_OVISOCR3_AUDIT_PAPER
        if (layer_index < audit_first_block) continue;
#endif
""")
    insert("src/qwen35_ocr.cpp", "    if (graph_kv) graph_kv->reset();", r"""
#ifdef CRISPEMBED_OVISOCR3_AUDIT_PAPER
    {
        crispembed_diff::Ref oracle;
        if (!graph_kv || pipeline || !oracle.load("prefill.gguf")) return c.fail("Missing probe reference");
        const auto in = oracle.get_f32("prefill.decoder.inputs_embeds");
        const auto merged = oracle.get_f32("prefill.vision.merger");
        if (!in.first || in.second != hidden.size() || !merged.first || merged.second != visual.merged.size())
            return c.fail("Probe geometry mismatch");
        std::vector<float> visual_only = hidden, text_only = hidden;
        size_t rows = 0, differences[2] = {};
        float largest[2] = {};
        for (size_t t = 0; t < ids.size(); ++t) {
            const bool picture = modalities[t] == 1;
            for (size_t j = 0; j < 1024; ++j) {
                const size_t k = t * 1024 + j;
                if (picture && in.first[k] != merged.first[rows * 1024 + j])
                    return c.fail("Reference merger placement differs");
                (picture ? visual_only : text_only)[k] = in.first[k];
                differences[picture] += in.first[k] != hidden[k];
                largest[picture] = std::max(largest[picture], std::abs(in.first[k] - hidden[k]));
            }
            rows += picture;
        }
        std::printf("ROW_CHECK %zu %zu %zu %.9g %zu %.9g\n", rows, ids.size() - rows,
                    differences[1], largest[1], differences[0], largest[0]);
        const auto check_probe = [&](const std::string & tag, const std::string & stage,
                                     const std::vector<float> & values) {
            std::printf("VISION_PROBE %s ", tag.c_str());
            qwen35_compare(oracle, "prefill." + stage, values);
        };
        const auto probe = [&](const std::string & tag, const std::vector<float> & input) {
            graph_kv->reset();
            if (!run_decoder(input.data(), pos.axes.data(), int(ids.size()), nullptr)
                || current.hidden.size() != 24) return false;
            check_probe(tag, "decoder.inputs_embeds", input);
            for (size_t i = 0; i < current.hidden.size(); ++i)
                check_probe(tag, "decoder.layer." + std::to_string(i), current.hidden[i]);
            check_probe(tag, "decoder.norm", current.norm);
            return true;
        };
        if (!probe("visual", visual_only) || !probe("text", text_only)) return c.fail("Row replay failed");
        for (size_t start : {12, 11, 6, 0}) {
            const std::string tag = "block" + std::to_string(start);
            const auto key = start ? "prefill.vision.layer." + std::to_string(start - 1)
                                   : std::string("prefill.vision.embedded");
            const auto state = oracle.get_f32(key);
            if (!state.first || state.second != visual.embedded.size()) return c.fail("Missing vision state");
            qwen35_ocr::audit_vision_input = state.first;
            qwen35_ocr::audit_first_block = start;
            qwen35_ocr::vision_outputs suffix;
            const bool ok = qwen35_ocr::vision_cpu(c.vision, {}, image.patches.data(), int(image.patches.size() / 1536),
                                                    image.grid, c.threads, suffix);
            qwen35_ocr::audit_vision_input = nullptr;
            qwen35_ocr::audit_first_block = 0;
            if (!ok || suffix.hidden.size() != 12 - start || suffix.merged.size() != visual.merged.size())
                return c.fail("Vision replay failed");
            for (size_t i = start; i < 12; ++i)
                check_probe(tag, "vision.layer." + std::to_string(i), suffix.hidden[i - start]);
            check_probe(tag, "vision.merger", suffix.merged);
            size_t row = 0;
            for (size_t t = 0; t < ids.size(); ++t)
                if (modalities[t] == 1)
                    std::copy_n(suffix.merged.data() + 1024 * row++, 1024, visual_only.data() + t * 1024);
            if (!probe(tag, visual_only)) return c.fail("Vision to decoder replay failed");
        }
        graph_kv->reset();
    }
#endif
""")


def add_block_probes():
    """Instrument the existing vision replay in its disposable Linux checkout."""
    add_vision_probes()

    def replace(path, key, value):
        p = Path(path)
        text = p.read_text()
        assert text.count(key) == 1, key
        p.write_text(text.replace(key, value))

    bake = "tools/ci-heavy/ovis_markdown_compare.py"
    insert(bake, '        tap(language.norm.register_forward_hook(output("decoder.norm")))', """
        last = vision.blocks[11]
        for field, part in (("norm1", last.norm1), ("qkv", last.attn.qkv),
                            ("attention", last.attn), ("norm2", last.norm2),
                            ("up", last.mlp.linear_fc1), ("activation", last.mlp.act_fn),
                            ("down", last.mlp.linear_fc2)):
            tap(part.register_forward_hook(output("vision.probe.11." + field)))
        def before(field):
            return lambda module, args: record("vision.probe.11." + field, args[0])
        tap(last.attn.proj.register_forward_pre_hook(before("pooled")))
        tap(last.norm2.register_forward_pre_hook(before("residual")))
""")
    replace(bake, "if len(arrays) != 40:", "if len(arrays) != 49:")
    header = "src/qwen35_vision.h"
    insert(header, "#include <vector>", "#include <functional>")
    insert(header, "inline thread_local size_t audit_first_block = 0;",
           "inline thread_local std::function<bool(const char *, std::vector<float> &)> audit_tap;")
    vision = "src/qwen35_vision.cpp"
    insert(vision, "        if (layer_index < audit_first_block) continue;", """
        const auto tap = [&](const char * name, std::vector<float> & values) {
            return layer_index != 11 || !audit_tap || audit_tap(name, values);
        };
""")
    for field, next_op in (("norm1", "qkv"), ("norm2", "up")):
        key = f"            !linear(layer.{next_op}, layer.{next_op}_bias, normalized, width, tokens, threads, projected))"
        replace(vision, key, f'            !tap("{field}", normalized) ||\n' + key)
    replace(vision, "        const auto pooled = attention(projected,",
            '        if (!tap("qkv", projected)) return false;\n        auto pooled = attention(projected,')
    key = "        if (!linear(layer.out, layer.out_bias, pooled, width, tokens, threads, mixed)) return false;"
    replace(vision, key, '        if (!tap("pooled", pooled)) return false;\n' + key +
            '\n        if (!tap("attention", mixed)) return false;')
    key = "        if (!layer_norm(hidden, layer.norm2,"
    replace(vision, key, '        if (!tap("residual", hidden)) return false;\n' + key)
    key = "        for (float & x : projected)"
    replace(vision, key, '        if (!tap("up", projected)) return false;\n' + key)
    key = "        if (capture) probe.activation = projected;"
    insert(vision, key, '        if (!tap("activation", projected)) return false;')
    key = "        if (!linear(layer.down, layer.down_bias, projected, c.intermediate, tokens, threads, mixed)) return false;"
    insert(vision, key, '        if (!tap("down", mixed)) return false;')
    # The build also compiles a non-paper copy. Provide a no-op callback there.
    replace(vision, "        const auto & layer = w.layers[layer_index];", """
#ifndef CRISPEMBED_OVISOCR3_AUDIT_PAPER
        const auto tap = [](const char *, std::vector<float> &) { return true; };
#endif
        const auto & layer = w.layers[layer_index];""")
    runtime = "src/qwen35_ocr.cpp"
    replace(runtime, """        if (!probe("visual", visual_only) || !probe("text", text_only)) return c.fail("Row replay failed");
        for (size_t start : {12, 11, 6, 0}) {
            const std::string tag = "block" + std::to_string(start);""", """
        for (const std::string tag : {"block11", "isolated", "norm1", "qkv", "pooled", "attention",
                                      "norm2", "up", "activation", "down"}) {
            const size_t start = 11;
            qwen35_ocr::audit_tap = [&](const char * field, std::vector<float> & values) {
                const std::string name = std::string("vision.probe.11.") + field;
                const auto ref = oracle.get_f32("prefill." + name);
                if (!ref.first || ref.second != values.size()) return false;
                check_probe(tag, name, values);
                if (tag == "isolated" || tag == field)
                    std::copy_n(ref.first, values.size(), values.data());
                return true;
            };""")
    insert(runtime, "            qwen35_ocr::audit_vision_input = nullptr;", "            qwen35_ocr::audit_tap = {};")
    replace("tools/ci-heavy/ovisocr3_4k.py", "timeout=4200 if FULL", "timeout=6600 if FULL")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="180", USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="1", HEAVY_OUT=str(OUT), HEAVY_SCRATCH=str(WORK), HF_HOME="/tmp/hf")
    sp.check_call(["git", "init", "-q", ROOT])
    os.chdir(ROOT)
    sp.check_call(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    sp.check_call(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    with h.build_heartbeat("prepare"):
        sp.check_call(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        h.install_build_toolchain()
        sp.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf==0.19.0", "transformers==5.16.1",
                       "tokenizers==0.23.3", "rapidfuzz", "ninja"])
    if BLOCK_PROBES:
        assert not VISION_PROBES and not DECODER_PROBES
        add_block_probes()
    if VISION_PROBES:
        assert not DECODER_PROBES
        add_vision_probes()
    if DECODER_PROBES:
        add_decoder_probes()
    # These taps copy tensors to temporary storage. Keep the original pass/fail gates intact.
    insert("src/qwen35_ocr.cpp", '    compare("decoder.norm", current.norm);', """
    const auto save = [](const char * name, const std::vector<float> & v) {
        auto * f = std::fopen(name, "wb");
        if (!f) return false;
        const auto n = std::fwrite(v.data(), sizeof(float), v.size(), f);
        return std::fclose(f) == 0 && n == v.size();
    };
    if (!save("native.in", current.hidden.back()) || !save("native.out", current.norm))
        return c.fail("Could not save final norm audit");
""")
    insert("tools/ci-heavy/ovis_markdown_compare.py", '                raise ValueError("Incomplete original prefill")', """
            arrays["decoder.norm"].tofile(scratch / (phase + ".out"))
            if phase == "prefill":
                arrays["decoder.layer.23"].tofile(scratch / "python.in")
                language.norm.weight.detach().float().cpu().numpy().tofile(scratch / "weight")
                (scratch / "norm.json").write_text(json.dumps(dict(
                    name=type(language.norm).__name__, eps=language.norm.eps)))
""")
    with h.build_heartbeat("paper"):
        rc = sp.call([sys.executable, "tools/ci-heavy/ovisocr3_4k.py", "--paper-full"])
        if not (OUT / "page-report.json").exists():
            for log in ("reference", "convert", "configure", "build", "paper"):
                p = OUT / (log + ".log")
                if p.exists():
                    print(log, p.read_text(errors="replace")[-800:], flush=True)
            raise RuntimeError("Paper replay incomplete")
    with h.build_heartbeat("norm"):
        measure(rc)


def measure(rc):
    import numpy as np
    import torch
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5
    torch.set_num_threads(4)
    root = WORK / "paper"
    meta = json.loads((root / "norm.json").read_bytes())
    assert meta["name"] == "Qwen3_5RMSNorm" and meta["eps"] == 1e-6
    module = modeling_qwen3_5.Qwen3_5RMSNorm(1024, eps=meta["eps"]).eval()
    weight = torch.from_numpy(np.fromfile(root / "weight", np.float32))
    module.load_state_dict({"weight": weight}, strict=True)

    def array(name):
        x = np.fromfile(root / name, np.float32).reshape(1, 3783, 1024)
        assert np.isfinite(x).all()
        return x

    def apply(x):
        with torch.no_grad():
            return module(torch.from_numpy(x)).numpy()

    ref = array("prefill.out")
    control = array("backend_off.out")
    native = array("native.out")
    x, y = array("python.in"), array("native.in")
    assert np.array_equal(apply(x), ref)
    normalized = apply(y)
    budget = 0.002 + 2 * np.abs(control.astype(np.float64) - ref)
    report = json.loads((OUT / "page-report.json").read_bytes())["paper"]
    assert report["prompt_equal"] and all(v["max_abs"] == 0 for v in report["inputs"].values())
    result = dict(commit=REV, torch=torch.__version__, transformers=transformers.__version__,
                  original_rc=rc, exact_ids=report["exact_ids"], prefill_pass=report["prefill_pass"],
                  prefill_sha256=report["prefill_sha256"], module=meta, source_replay_exact=True,
                  layer23_max_abs=float(np.abs(x-y).max()))
    for label, a, b in (("total", native, ref), ("propagated", normalized, ref),
                        ("same_input", native, normalized)):
        delta = np.abs(a.astype(np.float64) - b)
        ratio = delta / budget
        idx = np.unravel_index(ratio.argmax(), ratio.shape)
        result[label] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                             over_budget=int((ratio > 1).sum()), max_ratio=float(ratio[idx]),
                             row=int(idx[1]), channel=int(idx[2]), weight=float(weight[idx[2]]),
                             at_worst_ratio=dict(python_hidden=float(x[idx]), native_hidden=float(y[idx]),
                                                 python_norm=float(ref[idx]), native_norm=float(native[idx]),
                                                 python_on_native=float(normalized[idx]), budget=float(budget[idx])))
    (OUT / "norm-report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
