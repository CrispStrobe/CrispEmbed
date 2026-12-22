"""Private CPU probe of the full OvisOCR3 Space paper. Keep tensors off the output volume."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys

REV = "1cc35a57a2ad8cf528536bfecedee12ad1ebb601"
ROOT = Path("/tmp/ovis")
WORK = Path("/tmp/replay")
OUT = Path("/kaggle/working")


def insert(path, key, extra):
    p = Path(path)
    text = p.read_text()
    assert text.count(key) == 1
    p.write_text(text.replace(key, key + "\n" + extra))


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
