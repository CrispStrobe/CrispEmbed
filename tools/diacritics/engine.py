"""The diacritizer engine (src/diacritizer.h) for the scripts in this folder."""

import ctypes as C


class Letter(C.Structure):
    _fields_ = [
        ("input_offset", C.c_uint32), ("input_length", C.c_uint32),
        ("output_offset", C.c_uint32), ("output_length", C.c_uint32),
        ("probability", C.c_float), ("added", C.c_uint32),
    ]  # fmt: skip


class Result(C.Structure):
    _fields_ = [("text", C.c_void_p), ("text_length", C.c_size_t), ("letters", C.POINTER(Letter)), ("letter_count", C.c_size_t)]


class Diacritizer:
    def __init__(self, library: str, model: str, threads: int = 1) -> None:
        lib = self.lib = C.CDLL(library)
        lib.crispembed_diacritizer_open.restype = C.c_void_p
        lib.crispembed_diacritizer_open.argtypes = [C.c_char_p, C.c_int, C.c_char_p, C.c_size_t]
        lib.crispembed_diacritizer_close.argtypes = [C.c_void_p]
        lib.crispembed_diacritizer_restore.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.POINTER(Result)]
        lib.crispembed_diacritizer_result_free.argtypes = [C.POINTER(Result)]
        lib.crispembed_diacritizer_label_count.restype = C.c_size_t
        lib.crispembed_diacritizer_label_count.argtypes = [C.c_void_p]
        lib.crispembed_diacritizer_scores.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
        error = C.create_string_buffer(256)
        self.model = lib.crispembed_diacritizer_open(model.encode(), threads, error, len(error))
        if not self.model:
            raise RuntimeError(error.value.decode())
        self.labels = lib.crispembed_diacritizer_label_count(self.model)

    def close(self) -> None:
        self.lib.crispembed_diacritizer_close(self.model)
        self.model = None

    def read(self, text: str, flags: int = 0):
        """The marked text, and for each letter that was read its place there in UTF-8 and its probability."""
        data, result = text.encode(), Result()
        status = self.lib.crispembed_diacritizer_restore(self.model, data, len(data), flags, C.byref(result))
        if status:
            raise RuntimeError(f"diacritizer status {status}")
        out = C.string_at(result.text, result.text_length).decode()
        letters = [(x.output_offset, x.probability) for x in result.letters[: result.letter_count]]
        self.lib.crispembed_diacritizer_result_free(C.byref(result))
        return out, letters

    def restore(self, text: str, flags: int = 0) -> str:
        return self.read(text, flags)[0]

    def scores(self, ids):
        """ids: numpy int32 of at most one window. Returns [characters, labels]."""
        import numpy as np

        out = np.zeros((len(ids), self.labels), dtype=np.float32)
        status = self.lib.crispembed_diacritizer_scores(self.model, ids.ctypes.data, len(ids), out.ctypes.data, out.size)
        if status:
            raise RuntimeError(f"diacritizer status {status}")
        return out
