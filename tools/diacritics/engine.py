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


class Word(C.Structure):
    _fields_ = [
        ("input_offset", C.c_uint32), ("input_length", C.c_uint32),
        ("output_offset", C.c_uint32), ("output_length", C.c_uint32),
        ("certainty", C.c_float), ("reading_offset", C.c_uint32), ("reading_count", C.c_uint32),
    ]  # fmt: skip


class Words(C.Structure):
    _fields_ = [("marked", Result), ("words", C.POINTER(Word)), ("word_count", C.c_size_t),
                ("readings", C.c_void_p), ("readings_length", C.c_size_t)]  # fmt: skip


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

    def words(self, text: str, flags: int = 0, doubtful: float = 0.8, others: int = 2):
        """The marked text, and for each word its place in the input in UTF-8, its certainty, itself, and other readings."""
        data, result, f = text.encode(), Words(), self.lib.crispembed_diacritizer_read_words
        f.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.c_float, C.c_uint32, C.POINTER(Words)]
        self.lib.crispembed_diacritizer_words_free.argtypes = [C.POINTER(Words)]
        status = f(self.model, data, len(data), flags, doubtful, others, C.byref(result))
        if status:
            raise RuntimeError(f"diacritizer status {status}")
        out, pool = C.string_at(result.marked.text, result.marked.text_length), C.string_at(result.readings, result.readings_length)
        words = [
            ((w.input_offset, w.input_offset + w.input_length), w.certainty,
             out[w.output_offset : w.output_offset + w.output_length].decode(),
             [r.decode() for r in pool[w.reading_offset :].split(b"\0")[: w.reading_count]])
            for w in result.words[: result.word_count]
        ]  # fmt: skip
        self.lib.crispembed_diacritizer_words_free(C.byref(result))
        return out.decode(), words

    def scores(self, ids):
        """ids: numpy int32 of at most one window. Returns [characters, labels]."""
        import numpy as np

        out = np.zeros((len(ids), self.labels), dtype=np.float32)
        status = self.lib.crispembed_diacritizer_scores(self.model, ids.ctypes.data, len(ids), out.ctypes.data, out.size)
        if status:
            raise RuntimeError(f"diacritizer status {status}")
        return out
