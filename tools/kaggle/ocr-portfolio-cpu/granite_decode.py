"""Separate stb_image decoding from resize on the six pinned pages (Linux CPU)."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
import subprocess as sp
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, features, __version__ as pillow_version


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(lib, path, size):
    w, h, channels = c.c_int(), c.c_int(), c.c_int()
    ptr = lib.stbi_load(bytes(path), c.byref(w), c.byref(h), c.byref(channels), 3)
    if not ptr:
        raise ValueError(f"Cannot decode {path}")
    try:
        if (w.value, h.value) != size:
            raise ValueError(f"Geometry mismatch for {path}")
        return c.string_at(ptr, w.value * h.value * 3)
    finally:
        lib.stbi_image_free(ptr)


def measure(tmp, pages, baseline):
    header = Path("ggml/examples/stb_image.h")
    sp.check_call(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-DSTB_IMAGE_IMPLEMENTATION",
                   "-x", "c++", header, "-o", tmp / "stb.so"])
    lib = c.CDLL(str(tmp / "stb.so"))
    lib.stbi_load.restype = c.c_void_p
    lib.stbi_load.argtypes = [c.c_char_p] + [c.POINTER(c.c_int)] * 3 + [c.c_int]
    lib.stbi_image_free.argtypes = [c.c_void_p]
    lib.stbi_image_free.restype = None
    sp.check_call(["g++", "-std=c++17", "-O2", "-Isrc", "-Iggml/include", "-ffunction-sections",
                   "-fdata-sections", "-Wl,--gc-sections", "tests/test_granite_anyres.cpp",
                   "src/image_preprocess.cpp", "-o", tmp / "tiles"])
    report = dict(pillow=pillow_version, jpeg=features.version_codec("jpg"),
                  turbo=features.version_feature("libjpeg_turbo"), stb_sha256=digest(header.read_bytes()),
                  pages={})
    for name, info in baseline["pages"].items():
        if name == "fox.png":
            continue
        path = pages / name
        if digest(path.read_bytes()) != info["sha256"]:
            raise ValueError(f"Wrong input for {name}")
        image = Image.open(path).convert("RGB")
        reference = image.tobytes()
        native = decode(lib, path, image.size)
        delta = np.abs(np.frombuffer(reference, np.uint8).astype(np.int16) - np.frombuffer(native, np.uint8))
        row = report["pages"][name] = dict(sha256=info["sha256"], rgb_values=len(reference),
            rgb_different=int(np.count_nonzero(delta)), rgb_max_abs=int(delta.max()),
            pil_sha256=digest(reference), stb_sha256=digest(native))
        for mode in ("torch", "pillow"):
            outputs = []
            for rgb in (reference, native):
                (tmp / "input.rgb").write_bytes(struct.pack("<ii", *image.size) + rgb)
                sp.check_call([tmp / "tiles", "--" + mode, tmp / "input.rgb", tmp / "tiles.bin"])
                raw = (tmp / "tiles.bin").read_bytes()
                if len(raw) != 4 * info["elements"]:
                    raise ValueError(f"Wrong tensor size for {name}")
                outputs.append(raw)
            if digest(outputs[0]) != info[mode]["tensor_sha256"]:
                raise ValueError(f"Cannot reproduce {mode} baseline for {name}")
            diff = np.abs(np.frombuffer(outputs[0], "<f4") - np.frombuffer(outputs[1], "<f4"))
            row[mode] = dict(different=int(np.count_nonzero(diff)), max_abs=float(diff.max()),
                             stb_tensor_sha256=digest(outputs[1]))
    if len(report["pages"]) != 6:
        raise ValueError("Incomplete panel")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        result = measure(Path(work), args.pages, json.loads(args.baseline.read_bytes()))
    args.output.write_bytes((json.dumps(result, indent=1) + "\n").encode())
