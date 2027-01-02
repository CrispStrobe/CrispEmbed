"""Verify the compact recognizer's exported C ABI against the replay output."""

import ctypes as c
from pathlib import Path
import sys


def check(lib, root):
    init = lib.greek_compact_ocr_init
    init.argtypes, init.restype = [c.c_char_p, c.c_int], c.c_void_p
    rec = lib.greek_compact_ocr_recognize_raw_with_confidence
    rec.argtypes = [
        c.c_void_p, c.c_char_p, c.c_int, c.c_int, c.c_int,
        c.POINTER(c.c_int), c.POINTER(c.c_float),
    ]
    rec.restype = c.c_void_p
    free = lib.greek_compact_ocr_free
    free.argtypes, free.restype = [c.c_void_p], None
    for model in ["compact", "q8"]:
        ctx = init(bytes(root / f"{model}.gguf"), 1)
        if not ctx:
            raise RuntimeError(f"Cannot load {model}")
        try:
            for j in range(4):
                pixels = (root / f"line{j}.gray").read_bytes()
                expected = (root / f"line{j}.txt").read_bytes().rstrip(b"\n")
                length, confidence = c.c_int(), c.c_float()
                for channels in [1, 3, 4]:
                    raster = bytes(b for x in pixels for b in ([x] * channels if channels < 4 else [x, x, x, 255]))
                    p = rec(ctx, raster, len(pixels) // 48, 48, channels, c.byref(length), c.byref(confidence))
                    if not p or c.string_at(p, length.value) != expected or confidence.value != -1:
                        raise ValueError(f"{model} line {j} channels {channels} failed")
                if rec(ctx, bytes(2049 * 48), 2049, 48, 1, None, None) or rec(ctx, pixels, 5, 48, 2, None, None):
                    raise ValueError("Invalid input accepted")
        finally:
            free(ctx)
        print(model, "OK")


if __name__ == "__main__":
    check(c.CDLL(sys.argv[1]), Path(sys.argv[2]))
