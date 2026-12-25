"""Add vowel points and accents to text (native Nakdimon and Ichkil ports)."""
import ctypes
import os
from typing import List, NamedTuple, Optional

from ._binding import CrispEmbed, _load_library


class MarkedLetter(NamedTuple):
    """One letter that the model labelled, with the marks after it."""
    text: str
    #: Bytes in the UTF-8 of the input and of the result: (offset, length).
    input: tuple
    output: tuple
    #: Not calibrated.
    probability: float
    #: Number of marks that were added.
    added: int


class MarkedText(NamedTuple):
    text: str
    letters: List[MarkedLetter]


class MarkedWord(NamedTuple):
    """A word as the model read it."""
    #: With its marks.
    text: str
    #: Bytes in the UTF-8 of the input and of the result: (offset, length).
    input: tuple
    output: tuple
    #: Probability of the choice where the model is least sure.
    certainty: float
    #: Other readings of a doubtful word, the likeliest first.
    readings: List[str]


class MarkedWords(NamedTuple):
    text: str
    words: List[MarkedWord]


class _Letter(ctypes.Structure):
    _fields_ = [("input_offset", ctypes.c_uint32), ("input_length", ctypes.c_uint32),
                ("output_offset", ctypes.c_uint32), ("output_length", ctypes.c_uint32),
                ("probability", ctypes.c_float), ("added", ctypes.c_uint32)]


class _Result(ctypes.Structure):
    _fields_ = [("text", ctypes.c_void_p), ("text_length", ctypes.c_size_t),
                ("letters", ctypes.POINTER(_Letter)), ("letter_count", ctypes.c_size_t)]


def _flags(language, skip_marked_words):
    # Greek as it is printed: grave accents, one accent in a word, NFC.
    return int(skip_marked_words) | (2 if language.startswith("grc") else 0)


class _Word(ctypes.Structure):
    _fields_ = [("input_offset", ctypes.c_uint32), ("input_length", ctypes.c_uint32),
                ("output_offset", ctypes.c_uint32), ("output_length", ctypes.c_uint32),
                ("certainty", ctypes.c_float), ("reading_offset", ctypes.c_uint32), ("reading_count", ctypes.c_uint32)]


class _Words(ctypes.Structure):
    _fields_ = [("marked", _Result), ("words", ctypes.POINTER(_Word)), ("word_count", ctypes.c_size_t),
                ("readings", ctypes.c_void_p), ("readings_length", ctypes.c_size_t)]


def _signature(lib, name, args, result):
    try:
        fn = getattr(lib, "crispembed_diacritizer_" + name)
    except AttributeError as exc:
        raise RuntimeError("Native library does not provide the diacritizer") from exc
    fn.argtypes, fn.restype = args, result
    return fn


class CrispDiacritizer:
    """Adds marks to Hebrew, Arabic or Ancient Greek text; which of them depends on the model.

    The letters never change: without the added marks, the result is the input.
    ``model`` is a GGUF file from ``models/convert-diacritizer-to-gguf.py``.
    An object must not be used by two threads at once. Example::

        with CrispDiacritizer("ichkil-q8_0.gguf") as marks:
            print(marks.restore("ذهب الولد إلى المدرسة").text)
    """

    def __init__(self, model: str, *, n_threads: int = 1, auto_download: Optional[bool] = None,
                 lib_path: Optional[str] = None):
        self._ctx = None
        lib = self._lib = _load_library(lib_path)
        path = CrispEmbed.resolve_model(os.fspath(model), auto_download=auto_download, lib_path=lib_path)
        error = ctypes.create_string_buffer(256)
        self._ctx = _signature(lib, "open", [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t],
                               ctypes.c_void_p)(path.encode("utf-8"), n_threads, error, len(error))
        if not self._ctx:
            raise RuntimeError(error.value.decode("utf-8", "replace") or "cannot open the diacritizer")

    @property
    def language(self) -> str:
        """ISO 639 code, such as ``he``."""
        return _signature(self._lib, "language", [ctypes.c_void_p], ctypes.c_char_p)(self._handle()).decode("utf-8")

    def restore(self, text: str, *, skip_marked_words: bool = False) -> MarkedText:
        """Add marks. Marks that are there stay, and the new ones agree with them;
        with ``skip_marked_words``, words that have some are left as they are."""
        ctx, data, result = self._handle(), text.encode("utf-8"), _Result()
        run = _signature(self._lib, "restore", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
                                                ctypes.POINTER(_Result)], ctypes.c_int)
        status = run(ctx, data, len(data), _flags(self.language, skip_marked_words), ctypes.byref(result))
        try:
            if status:
                raise RuntimeError(f"the diacritizer failed (status {status})")
            out = ctypes.string_at(result.text, result.text_length)
            letters = [MarkedLetter(out[m.output_offset:m.output_offset + m.output_length].decode("utf-8"),
                                    (m.input_offset, m.input_length), (m.output_offset, m.output_length),
                                    m.probability, m.added) for m in result.letters[:result.letter_count]]
            return MarkedText(out.decode("utf-8"), letters)
        finally:
            _signature(self._lib, "result_free", [ctypes.POINTER(_Result)], None)(ctypes.byref(result))

    def read_words(self, text: str, *, skip_marked_words: bool = False, doubtful: float = 0.8,
                   max_readings: int = 2) -> MarkedWords:
        """Like :meth:`restore`, but tells of each word how sure the model is.
        Words below ``doubtful`` get up to ``max_readings`` other readings."""
        ctx, data, result = self._handle(), text.encode("utf-8"), _Words()
        run = _signature(self._lib, "read_words", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
                                                   ctypes.c_float, ctypes.c_uint32, ctypes.POINTER(_Words)], ctypes.c_int)
        status = run(ctx, data, len(data), _flags(self.language, skip_marked_words), doubtful, max_readings,
                     ctypes.byref(result))
        try:
            if status:
                raise RuntimeError(f"the diacritizer failed (status {status})")
            out = ctypes.string_at(result.marked.text, result.marked.text_length)
            others = ctypes.string_at(result.readings, result.readings_length) if result.readings else b""

            def readings(word):
                if not word.reading_count:
                    return []
                parts = others[word.reading_offset:].split(b"\0", word.reading_count)
                return [part.decode("utf-8") for part in parts[:word.reading_count]]

            return MarkedWords(out.decode("utf-8"), [
                MarkedWord(out[w.output_offset:w.output_offset + w.output_length].decode("utf-8"),
                           (w.input_offset, w.input_length), (w.output_offset, w.output_length), w.certainty,
                           readings(w)) for w in result.words[:result.word_count]])
        finally:
            _signature(self._lib, "words_free", [ctypes.POINTER(_Words)], None)(ctypes.byref(result))

    def _handle(self):
        if not self._ctx:
            raise RuntimeError("diacritizer is closed")
        return self._ctx

    def close(self):
        if getattr(self, "_ctx", None):
            _signature(self._lib, "close", [ctypes.c_void_p], None)(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
