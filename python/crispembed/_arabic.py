"""Optional native document pipeline. Offsets in returned documents are UTF-8 bytes."""

import ctypes as c
import json
from threading import Lock

from ._binding import _load_library


def _setup_arabic_signatures(lib):
    lib.crispembed_arabic_init.argtypes = [c.c_char_p] * 6 + [
        c.c_int,
        c.c_char_p,
        c.c_size_t,
    ]
    lib.crispembed_arabic_init.restype = c.c_void_p
    lib.crispembed_arabic_process.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_char_p,
        c.c_size_t,
    ]
    lib.crispembed_arabic_process.restype = c.c_char_p
    lib.crispembed_arabic_free.argtypes = [c.c_void_p]
    lib.crispembed_arabic_free.restype = None


def _encode(text):
    if "\0" in text:
        raise ValueError("Embedded NUL")
    return text.encode("utf-8")


class CrispNLP:
    """Reuse a native pipeline across calls. All model paths are local."""

    def __init__(
        self,
        model="",
        *,
        language="ar",
        manifest="",
        sha256="",
        diacritizer="",
        encoder="",
        ner="",
        threads=1,
        lib_path=None,
    ):
        self._lock = Lock()
        self._ctx = None
        self._lib = _load_library(lib_path)
        _setup_arabic_signatures(self._lib)
        paths = (model, manifest, sha256, diacritizer, encoder, ner)
        error = c.create_string_buffer(1024)
        if language == "ar":
            init = self._lib.crispembed_arabic_init
        else:
            init = self._lib.crispembed_nlp_init
            init.argtypes = [c.c_char_p] + self._lib.crispembed_arabic_init.argtypes
            init.restype = c.c_void_p
            paths = (language, *paths)
        self._ctx = init(*(_encode(str(p)) for p in paths), threads, error, len(error))
        if not self._ctx:
            raise RuntimeError(error.value.decode(errors="replace"))

    def __call__(self, text):
        error = c.create_string_buffer(1024)
        with self._lock:
            if not self._ctx:
                raise RuntimeError("Closed NLP pipeline")
            result = self._lib.crispembed_arabic_process(
                self._ctx, _encode(text), error, len(error)
            )
        if result is None:
            raise RuntimeError(error.value.decode(errors="replace"))
        return json.loads(result)

    def pipe(self, texts):
        for text in texts:
            yield self(text)

    def close(self):
        with self._lock:
            if self._ctx:
                self._lib.crispembed_arabic_free(self._ctx)
                self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_ctx", None):
            self.close()


CrispArabic = CrispNLP
