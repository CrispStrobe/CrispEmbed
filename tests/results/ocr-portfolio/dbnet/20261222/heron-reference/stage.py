"""Run in a disposable Linux directory with reference.py available."""
from reference import BASE, GGML, MODEL, ROOT, emit, fetch, native_helper
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys


def build():
    def run(*cmd):
        print("running", *cmd, flush=True)
        sp.run(cmd, check=True, timeout=420)

    run("git", "init", "-q")
    run("git", "remote", "add", "origin", "https://github.com/CrispStrobe/CrispEmbed.git")
    run("git", "fetch", "-q", "--depth=1", "--filter=blob:none", "origin", BASE)
    run("git", "checkout", "-q", "FETCH_HEAD", "--", "src", "tests/test_layout_detect.cpp")
    run("git", "init", "-q", "ggml")
    run("git", "-C", "ggml", "fetch", "-q", "--depth=1", "https://github.com/CrispStrobe/ggml.git", GGML)
    run("git", "-C", "ggml", "checkout", "-q", "FETCH_HEAD")
    src = Path("src/layout_detect.cpp").read_text()
    for marker, code in [
        ("// Apply valid_mask to memory", """
        std::vector<float> unmasked;
        if (core_env::on("PROBE_UNMASK")) unmasked = memory;
        """),
        ("// Debug: inject HF reference enc_output", """
        if (!unmasked.empty()) memory.swap(unmasked);
        """),
        ("// 4. Initialize queries from selected tokens", """
        FILE *ids = fopen("ids.bin","wb");
        for (int q=0;q<N_queries;q++) fwrite(&token_scores[q].second,sizeof(int),1,ids);
        fclose(ids);
        FILE *scores = fopen("scores.bin","wb");
        fwrite(enc_scores.data(),4,enc_scores.size(),scores);
        fclose(scores);
        """),
        ("for (auto & v : class_scores) v =", """
        FILE *logits = fopen("logits.bin","wb");
        fwrite(class_scores.data(),4,class_scores.size(),logits);
        fclose(logits);
        FILE *boxes = fopen("boxes.bin","wb");
        fwrite(ref_points.data(),4,ref_points.size(),boxes);
        fclose(boxes);
        """)]:
        assert src.count(marker) == 1
        src = src.replace(marker, code + marker)
    for tag, marker in (("sa", "// --- Deformable cross-attention ---"),
                        ("ca", "cpu_layernorm(queries.data(), D, N_queries, layer.norm2_w, layer.norm2_b);"),
                        ("ref", 'LDBG("  decoder layer %d done')):
        assert src.count(marker) == 1
        name = "ref_points" if tag == "ref" else "queries"
        code = """
        {
            FILE *f = fopen(("TAG_" + std::to_string(li) + ".bin").c_str(), "wb");
            fwrite(DATA.data(),4,DATA.size(),f);
            fclose(f);
        }
        """.replace("DATA", name).replace("TAG", tag)
        src = src.replace(marker, marker + code if tag == "ca" else code + marker)
    Path("probe.cpp").write_text(src)
    Path("stb.cpp").write_text('#define STB_IMAGE_IMPLEMENTATION\n#include "stb_image.h"\n')
    Path("CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.18)
project(probe LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
add_subdirectory(ggml)
add_executable(detect probe.cpp src/core/gguf_loader.cpp tests/test_layout_detect.cpp stb.cpp)
target_include_directories(detect PRIVATE src ggml/src)
target_link_libraries(detect PRIVATE ggml ggml-cpu)
""")
    run("cmake", "-B", "gb", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF")
    run("cmake", "--build", "gb", "--target", "detect", "-j2")


def compare(model, x, weights, name):
    import numpy as np
    import torch

    inner = model.model
    ref = {}

    def array(t):
        return t.detach().float().cpu().numpy()[0].copy()

    def memory(module, args, kwargs):
        ref["raw_memory"] = array(kwargs["encoder_hidden_states"])

    def tap(key):
        def hook(module, args, val):
            ref[key] = array(val[0] if isinstance(val, tuple) else val)
        return hook

    handles = [inner.decoder.register_forward_pre_hook(memory, with_kwargs=True),
               inner.enc_output.register_forward_hook(tap("enc_output")),
               inner.enc_score_head.register_forward_hook(tap("scores"))]
    for i, layer in enumerate(inner.decoder.layers):
        handles.append(layer.register_forward_hook(tap(f"dec_{i}")))
        handles.append(layer.self_attn_layer_norm.register_forward_hook(tap(f"sa_{i}")))
        handles.append(layer.encoder_attn_layer_norm.register_forward_hook(tap(f"ca_{i}")))
    with torch.inference_mode():
        out = model(pixel_values=x.cuda())
    for i, points in enumerate(out.intermediate_reference_points.unbind(1)):
        ref[f"ref_{i}"] = array(points)
    for handle in handles:
        handle.remove()
    ids = torch.from_numpy(ref["scores"]).cuda().amax(-1).topk(300).indices.cpu().numpy()
    ref.update(queries_init=ref["enc_output"][ids], ref_points=array(out.init_reference_points.sigmoid()),
               logits=array(out.logits), boxes=array(out.pred_boxes))
    ref["enc_output"].tofile("ref.bin")
    ref["raw_memory"].tofile("mem.bin")
    for mode in ("native", "unmasked", "projection", "both"):
        env = dict(os.environ, LAYOUT_DEBUG="1")
        if mode == "unmasked":
            env["PROBE_UNMASK"] = "1"
        if mode in ("projection", "both"):
            env["LAYOUT_INJECT_REF"] = "ref.bin"
        if mode == "both":
            env["LAYOUT_INJECT_MEMORY"] = "mem.bin"
        proc = sp.run(["gb/detect", weights, "page.jpg"], env=env, capture_output=True, timeout=120)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1000:])
        current = np.fromfile("ids.bin", "<i4")
        common, left, right = np.intersect1d(ids, current, return_indices=True)
        assert current.size == len(set(current)) == 300 and len(common)
        metrics = {}
        for key, a in ref.items():
            transpose = key in ("scores", "logits") or key.startswith(("sa_", "ca_"))
            direct = transpose or key == "boxes" or (key.startswith("ref_") and key != "ref_points")
            b = np.fromfile(key + ".bin" if direct else f"/tmp/cpp_{key}.bin", "<f4")
            b = b.reshape(a.shape[::-1]).T if transpose else b.reshape(a.shape)
            if len(a) == 300:
                a, b = a[left], b[right]
            a, b = a.astype(float).ravel(), b.astype(float).ravel()
            err = abs(a - b)
            metrics[key] = dict(cos=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                                mae=float(err.mean()), peak=float(err.max()))
        emit(dict(name=name, mode=mode, shared=len(common), metrics=metrics))


def main():
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="90")
    manifest = json.loads(fetch(ROOT + "tests/results/ocr-portfolio/dbnet/20261222/layout/pages.json",
                                "9eeb2d2072b9e6b6df1b3d7ac58a73ed2b55fafef8f68d0502899039f04a5517"))
    native_helper()
    build()
    sp.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True, timeout=200)
    import numpy as np
    import torch
    from transformers import RTDetrV2ForObjectDetection
    from huggingface_hub import hf_hub_download
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = manifest["layout_model"]
    path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"], token=False)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == spec["sha256"]
    model = RTDetrV2ForObjectDetection.from_pretrained("docling-project/docling-layout-heron",
                                                       revision=MODEL, use_safetensors=True).eval().cuda()
    emit(dict(base=BASE, revision=MODEL, ggml=GGML, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
              gguf=spec["sha256"]))
    for page in manifest["pages"]:
        if page["name"] not in ("en-2col-eb1911-v25-5", "en-2col-eb1911-v04-246", "en-table-climatic-26"):
            continue
        print("page", page["name"], flush=True)
        for url in page["urls"]:
            try:
                data = fetch(url, page["sha256"])
                break
            except (OSError, ValueError):
                continue
        else:
            raise RuntimeError(page["name"])
        Path("page.jpg").write_bytes(data)
        x = torch.from_numpy(np.frombuffer(sp.check_output(["./resize"]), dtype="<f4").copy())
        compare(model, x.reshape(1, 3, 640, 640), path, page["name"])


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        main()
