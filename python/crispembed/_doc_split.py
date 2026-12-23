"""Split an ordered stack of pages into documents (native PageCleave port)."""
import ctypes
import os
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from ._binding import CrispEmbed, _load_library

SQUARE_SIZE = 224


class SplitDocument(NamedTuple):
    """One document; page numbers start at 1 and both ends are included."""
    first_page: int
    last_page: int
    start_probability: float


class _Document(ctypes.Structure):
    _fields_ = [("first_page", ctypes.c_int), ("last_page", ctypes.c_int),
                ("start_probability", ctypes.c_double)]


def _signature(lib, name, args, result):
    try:
        fn = getattr(lib, name)
    except AttributeError as exc:
        raise RuntimeError("Native library does not provide document splitting") from exc
    fn.argtypes, fn.restype = args, result
    return fn


def _documents(pointer, count) -> List[SplitDocument]:
    return [SplitDocument(d.first_page, d.last_page, d.start_probability) for d in pointer[:count]]


def _cut(value: Optional[float]) -> float:
    if value is None:
        return -1.0
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("cut must be between 0 and 1")
    return value


def _error(lib, ctx=None) -> str:
    raw = _signature(lib, "crispembed_doc_split_error", [ctypes.c_void_p], ctypes.c_char_p)(ctx)
    return raw.decode("utf-8", "replace") if raw else "document splitting failed"


class CrispDocSplit:
    """Find where each document starts in one ordered stack of pages.

    ``model`` is the registry name ``"pagecleave"``, the upstream ``tiny.json``
    or its GGUF conversion. Example::

        splitter = CrispDocSplit()
        documents = splitter.split(page_texts, page_images)
    """

    def __init__(self, model: str = "pagecleave", *, auto_download: Optional[bool] = None,
                 lib_path: Optional[str] = None):
        self._ctx = None
        lib = self._lib = _load_library(lib_path)
        path = CrispEmbed.resolve_model(os.fspath(model), auto_download=auto_download, lib_path=lib_path)
        init = _signature(lib, "crispembed_doc_split_init", [ctypes.c_char_p], ctypes.c_void_p)
        self._ctx = init(path.encode("utf-8"))
        if not self._ctx:
            raise RuntimeError(_error(lib))

    @property
    def default_cut(self) -> float:
        """Probability threshold stored in the model."""
        return _signature(self._lib, "crispembed_doc_split_default_cut", [ctypes.c_void_p],
                          ctypes.c_double)(self._handle())

    def prepare(self, image) -> np.ndarray:
        """Reduce a page to the 224 x 224 grey square the model reads.

        ``image`` is a path, a PIL image or a uint8 array of shape (H, W) or
        (H, W, 1..4). Keeping only the squares makes long stacks cheap.
        """
        square = np.empty((SQUARE_SIZE, SQUARE_SIZE), dtype=np.uint8)
        out = square.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if isinstance(image, (str, os.PathLike)):
            fn = _signature(self._lib, "crispembed_doc_split_prepare_file",
                            [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8)], ctypes.c_int)
            if not fn(os.fsencode(image), out):
                raise ValueError(f"cannot read page image: {image}")
            return square
        if hasattr(image, "convert") and hasattr(image, "size"):
            image = image.convert("L" if image.mode in ("1", "L") else "RGB")
        pixels = np.ascontiguousarray(image)
        if pixels.dtype != np.uint8 or pixels.ndim not in (2, 3):
            raise ValueError("page image must be a uint8 array of shape (H, W) or (H, W, C)")
        channels = 1 if pixels.ndim == 2 else pixels.shape[2]
        fn = _signature(self._lib, "crispembed_doc_split_prepare_page",
                        [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_uint8)], ctypes.c_int)
        if not fn(pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pixels.shape[1], pixels.shape[0],
                  channels, out):
            raise ValueError("invalid page image")
        return square

    def split(self, texts: Sequence[str], images: Optional[Sequence] = None, *,
              cut: Optional[float] = None) -> List[SplitDocument]:
        """Return the documents, in page order.

        ``texts`` holds each page's text with one line per newline. ``images``
        holds one page image (see :meth:`prepare`) or prepared square per page;
        without images the result is much less accurate. A lower ``cut`` finds
        more documents; the default comes from the model.
        """
        ctx, limit = self._handle(), _cut(cut)
        n = len(texts)
        if n == 0:
            return []
        if images is not None and len(images) != n:
            raise ValueError("texts and images must have the same length")
        encoded = [(text or "").replace("\0", " ").encode("utf-8") for text in texts]
        squares = None
        if images is not None:
            stack = np.empty((n, SQUARE_SIZE, SQUARE_SIZE), dtype=np.uint8)
            for i, image in enumerate(images):
                ready = (isinstance(image, np.ndarray) and image.dtype == np.uint8 and
                         image.shape == (SQUARE_SIZE, SQUARE_SIZE))
                stack[i] = image if ready else self.prepare(image)
            squares = stack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        run = _signature(self._lib, "crispembed_doc_split_run",
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint8),
                          ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int)], ctypes.POINTER(_Document))
        count = ctypes.c_int(0)
        found = run(ctx, (ctypes.c_char_p * n)(*encoded), squares, n, limit, ctypes.byref(count))
        if not found:
            raise RuntimeError(_error(self._lib, ctx))
        return _documents(found, count.value)

    @property
    def probabilities(self) -> np.ndarray:
        """Per page, the probability from the last :meth:`split` that it starts a document."""
        count = ctypes.c_int(0)
        raw = _signature(self._lib, "crispembed_doc_split_probabilities",
                         [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
                         ctypes.POINTER(ctypes.c_double))(self._handle(), ctypes.byref(count))
        return np.ctypeslib.as_array(raw, (count.value,)).copy() if raw else np.empty(0)

    def _handle(self):
        if not self._ctx:
            raise RuntimeError("document splitter is closed")
        return self._ctx

    def close(self):
        if getattr(self, "_ctx", None):
            _signature(self._lib, "crispembed_doc_split_free", [ctypes.c_void_p], None)(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
