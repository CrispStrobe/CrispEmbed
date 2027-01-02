"""Dump upstream ONNX checkpoints before attempting any historical OCR conversion.

Run from the directory containing greek.onnx, fraktur.onnx, antiqua.onnx
and/or pg.onnx. Requires onnx, onnxruntime, gguf, pillow and numpy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
import onnx


CHECKSUMS = {
    "greek": "205479f65b2650d1e48399aba4e2bbeb2212d88d84d448163d49704aa16c9056",
    "fraktur": "f8d24cf08585c0dff3341e6a8b7f509db741553adbd2eb598af507cd54a47fa9",
    "antiqua": "d767917c072d2fd478fcae3bb6cb6d30161e8ea19d56e29ceeecb7a47e5d9a56",
    "pg": "25755d052d5c9218481d02dcb3c84fe5e93b93605062bcdc6f48d222f04b35e7",
}


def labels(key):
    checksums = {
        "greek": "6972ad8a33c96d2957dbb1f4bca10621c10838907daeee5fbe4ba5e02e5c9e56",
        "fraktur": "4265301515492877261ce49505c4f19be143b988ab601464f84bccfe09f16fe7",
        "antiqua": "eeb0b1463e54c5b4e4af57f34df69611cb5cf0f4f9c0e3016722227833ea6252",
        "pg": "7605f4516aa9e42496ea244acb71642a7fbb94e9a228b74d4f737e0628af76c5",
    }
    data = Path("vocab.json" if key == "pg" else key + "_dict.txt").read_bytes()
    if hashlib.sha256(data).hexdigest() != checksums[key]:
        raise ValueError(f"{key}: unrecognized CTC labels")
    return json.loads(data)["chars"] if key == "pg" else data.decode("utf-8").splitlines() + [" "]


def load_pinned(key):
    # The node indices below are meaningful only in these exact exports.
    data = Path(key + ".onnx").read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[key]:
        raise ValueError(f"{key}: unrecognized ONNX export")
    return onnx.load_from_string(data)


def finish(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def reference(key, font_path):
    import onnxruntime as ort
    from PIL import Image, ImageDraw, ImageFont

    model = load_pinned(key)
    pg = key == "pg"
    height = 80 if pg else 48
    img = Image.new("RGB", (320, height), "white")
    font = ImageFont.truetype(font_path, height * 3 // 5)
    text = "Τίς οὗτος;" if key in ("pg", "greek") else "Mein Vater."
    ImageDraw.Draw(img).text((5, 2), text, "black", font)
    pixels = np.asarray(img.convert("L") if pg else img)
    pixels.tofile(key + ".raw")
    x = pixels[None, None] if pg else pixels[:, :, ::-1].transpose(2, 0, 1)[None]
    x = (x.astype(np.float32) / 255 - 0.5) * 2
    taps = ({
        87: "cnn0", 107: "cnn1", 127: "cnn2", 147: "cnn3", 156: "cnn",
        170: "position", 254: "attention", 268: "ffn",
        **{296 + 120 * i: f"block{i}" for i in range(6)}, 899: "logits",
    } if pg else {
        2: "large_stem1", 5: "large_stem2a", 8: "large_stem2b",
        15: "large_cat", 18: "large_stem3", 21: "large_stem",
        53: "stage1", 93: "stage2", 261: "stage3", 325: "stage4", 498: "head_input", 500: "logits",
    })
    outputs = [model.graph.node[i].output[0] for i in taps]
    del model.graph.output[:]
    for name in outputs:
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    values = session.run(outputs, {session.get_inputs()[0].name: x})
    writer = gguf.GGUFWriter(key + "-ref.gguf", arch="reference")
    prefix = "pgocr." if pg else "ppocrv6."
    writer.add_tensor(prefix + "input", np.ascontiguousarray(x))
    for name, value in zip(taps.values(), values):
        writer.add_tensor(prefix + name, np.ascontiguousarray(value))
    finish(writer)
    tokens = labels(key)
    ids = values[-1][0].argmax(axis=-1)
    decoded = "".join(tokens[i - 1] for j, i in enumerate(ids) if i and (not j or ids[j-1] != i))
    Path(key + ".expected").write_text(decoded + "\n", encoding="utf-8")
    print(key, decoded, [v.shape for v in values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CHECKSUMS)
    parser.add_argument("--font", default="DejaVuSerif.ttf")
    args = parser.parse_args()
    for model_key in args.models:
        reference(model_key, args.font)
