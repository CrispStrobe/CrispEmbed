"""CrispEmbed Python wrapper via ctypes.

Supports dense, sparse (BGE-M3/SPLADE), ColBERT multi-vector, and
cross-encoder reranking  - all via a single shared library.
"""

import ctypes
import glob
import json
import os
import platform
import numpy as np
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union


def _find_lib():
    """Find the crispembed shared library."""
    names = {
        "Linux": "libcrispembed.so",
        "Darwin": "libcrispembed.dylib",
        "Windows": "crispembed.dll",
    }
    lib_name = names.get(platform.system(), "libcrispembed.so")

    # Search paths
    search = [
        Path(__file__).parent,
        Path(__file__).parent.parent.parent / "build",
        Path(__file__).parent.parent.parent / "build-cuda",
        Path(__file__).parent.parent.parent / "build-vulkan",
        Path(__file__).parent.parent.parent / "build" / "lib",
        Path.cwd() / "build",
        Path.cwd() / "build-cuda",
        Path.cwd() / "build-vulkan",
    ]
    for d in search:
        p = d / lib_name
        if p.exists():
            return str(p)

    # Fall back to system search
    return lib_name


def _load_library(lib_path: Optional[str] = None):
    path = lib_path or _find_lib()
    if platform.system() == "Windows":
        dll_dir = Path(path).resolve().parent
        extra_dirs = [dll_dir, dll_dir / "bin"]
        for cuda_ver in ("v13.0", "v12.6", "v12.4", "v12.1", "v12.0", "v11.8"):
            base = Path(f"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/{cuda_ver}")
            if base.is_dir():
                extra_dirs.append(base / "bin")
                if (base / "bin" / "x64").is_dir():
                    extra_dirs.append(base / "bin" / "x64")
                break
        for driver_store in glob.glob("C:/Windows/System32/DriverStore/FileRepository/nvdm*.inf_amd64_*/"):
            p = Path(driver_store)
            if p.is_dir():
                extra_dirs.append(p)
        os.environ["PATH"] = os.pathsep.join(str(p) for p in extra_dirs) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for entry in extra_dirs:
                try:
                    os.add_dll_directory(str(entry))
                except OSError:
                    pass
    return ctypes.CDLL(path)


def set_gpu_backend(name: Optional[str], lib_path: Optional[str] = None) -> None:
    """Set the process-global GPU backend preference ("metal", "cuda",
    "vulkan", ...), matched case-insensitively against the ggml device and
    registry names. Call BEFORE constructing any model. None or "" = auto.
    An unavailable preference warns on stderr and falls back to auto; use
    the per-engine *_FORCE_CPU environment variables to force CPU."""
    lib = _load_library(lib_path)
    lib.crispembed_set_gpu_backend.argtypes = [ctypes.c_char_p]
    lib.crispembed_set_gpu_backend.restype = None
    lib.crispembed_set_gpu_backend((name or "").encode("utf-8"))


def set_offline(offline: bool = True, lib_path: Optional[str] = None) -> None:
    """Forbid (or re-allow) network access for model resolution, process-wide.

    In offline mode model names resolve only to files already in the cache
    (``crispembed_cache_dir()``) and explicit paths; anything missing fails with
    a message naming the expected location instead of downloading. Setting
    ``CRISPEMBED_OFFLINE=1`` or ``HF_HUB_OFFLINE=1`` has the same effect and
    cannot be overridden by ``set_offline(False)``.
    """
    lib = _load_library(lib_path)
    lib.crispembed_set_offline.argtypes = [ctypes.c_int]
    lib.crispembed_set_offline.restype = None
    lib.crispembed_set_offline(1 if offline else 0)


def is_offline(lib_path: Optional[str] = None) -> bool:
    """Effective offline state (``set_offline`` or the environment variables)."""
    lib = _load_library(lib_path)
    lib.crispembed_is_offline.argtypes = []
    lib.crispembed_is_offline.restype = ctypes.c_int
    return bool(lib.crispembed_is_offline())


def accept_biometric_use(lib_path: Optional[str] = None) -> None:
    """Acknowledge that this process may run face *recognition* models.

    A face template is biometric data — special-category personal data under
    GDPR Art. 9, which generally needs an Art. 9(2) basis (e.g. explicit
    consent) before you process it. Loading a recognition model without this
    acknowledgement (or ``CRISPEMBED_ACCEPT_BIOMETRIC=1``) fails. Detection is
    never gated: a bounding box is not a template. See POLICY.md.

    This is a speed bump and an audit trail, not a security control.
    """
    lib = _load_library(lib_path)
    lib.crispembed_accept_biometric_use.argtypes = []
    lib.crispembed_accept_biometric_use.restype = None
    lib.crispembed_accept_biometric_use()


class _HeocrTableBox(ctypes.Structure):
    _fields_ = [("score", ctypes.c_float),
                ("x0", ctypes.c_float), ("y0", ctypes.c_float),
                ("x1", ctypes.c_float), ("y1", ctypes.c_float)]


class _CrispEmbedHparams(ctypes.Structure):
    _fields_ = [
        ("n_vocab", ctypes.c_int32),
        ("n_max_tokens", ctypes.c_int32),
        ("n_embd", ctypes.c_int32),
        ("n_head", ctypes.c_int32),
        ("n_layer", ctypes.c_int32),
        ("n_intermediate", ctypes.c_int32),
        ("n_output", ctypes.c_int32),
        ("layer_norm_eps", ctypes.c_float),
    ]


class _WordAlignParams(ctypes.Structure):
    _fields_ = [("method", ctypes.c_int), ("layer", ctypes.c_int), ("extraction", ctypes.c_int),
                ("softmax_threshold", ctypes.c_float), ("matching", ctypes.c_int),
                ("average_words", ctypes.c_int), ("distortion", ctypes.c_float), ("window", ctypes.c_int)]


class _WordLink(ctypes.Structure):
    _fields_ = [("src", ctypes.c_int32), ("tgt", ctypes.c_int32), ("score", ctypes.c_float)]


class WordLink(NamedTuple):
    """One word-alignment link: indices into the two word lists, score 0..1."""
    src: int
    tgt: int
    score: float


_WORD_ALIGN_METHODS = {"auto": 0, "awesome": 1, "simalign": 2}
_WORD_ALIGN_EXTRACTIONS = {"softmax": 0, "entmax15": 1}
_WORD_ALIGN_MATCHINGS = {"inter": 0, "itermax": 1, "mwmf": 2, "fwd": 3, "rev": 4}


class CrispEmbed:
    """Text embedding model using ggml inference.

    Supports dense embeddings, sparse retrieval (BGE-M3/SPLADE), ColBERT
    multi-vector, cross-encoder reranking, and bi-encoder reranking.

    Usage:
        model = CrispEmbed("all-MiniLM-L6-v2.gguf")
        vectors = model.encode(["Hello world", "Goodbye world"])
        print(vectors.shape)  # (2, 384)

        # Sparse (BGE-M3)
        model = CrispEmbed("bge-m3.gguf")
        if model.has_sparse:
            sparse = model.encode_sparse("Hello world")  # {token_id: weight}

        # ColBERT multi-vector
        if model.has_colbert:
            multi = model.encode_multivec("Hello world")  # (n_tokens, colbert_dim)

        # Cross-encoder reranking
        reranker = CrispEmbed("bge-reranker-v2-m3.gguf")
        score = reranker.rerank("query", "document")  # raw logit

        # Bi-encoder reranking (any embedding model)
        results = model.rerank_biencoder("query", ["doc1", "doc2"], top_n=5)
    """

    def __init__(
        self,
        model_path: str,
        n_threads: int = 4,
        lib_path: Optional[str] = None,
        auto_download: Optional[bool] = None,
        offline: Optional[bool] = None,
    ):
        self._lib = _load_library(lib_path)
        self._setup_signatures()

        # offline=True switches the whole process to offline mode (the model
        # manager is process-global); None leaves the current state alone.
        if offline is not None:
            set_offline(offline, lib_path=lib_path)
        # Resolve through the same library whose process-wide state was just
        # configured. With an explicit lib_path, falling back to _find_lib()
        # here can load a second copy with offline mode still disabled.
        resolved = self.resolve_model(model_path, auto_download=auto_download, lib_path=lib_path)

        # Init model
        self._ctx = self._lib.crispembed_init(
            resolved.encode("utf-8"), n_threads
        )
        if not self._ctx:
            raise RuntimeError(f"Failed to load model: {resolved}")

    def _setup_signatures(self):
        """Define ctypes function signatures for all C API functions."""
        lib = self._lib

        # --- Lifecycle ---
        lib.crispembed_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.crispembed_init.restype = ctypes.c_void_p

        lib.crispembed_free.argtypes = [ctypes.c_void_p]
        lib.crispembed_free.restype = None

        # --- Configuration ---
        lib.crispembed_set_dim.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.crispembed_set_dim.restype = None

        lib.crispembed_get_hparams.argtypes = [ctypes.c_void_p]
        lib.crispembed_get_hparams.restype = ctypes.POINTER(_CrispEmbedHparams)

        # --- Dense encoding ---
        lib.crispembed_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
        ]
        lib.crispembed_encode.restype = ctypes.POINTER(ctypes.c_float)

        lib.crispembed_encode_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.crispembed_encode_batch.restype = ctypes.POINTER(ctypes.c_float)

        # --- Capability queries ---
        lib.crispembed_has_sparse.argtypes = [ctypes.c_void_p]
        lib.crispembed_has_sparse.restype = ctypes.c_int

        lib.crispembed_has_colbert.argtypes = [ctypes.c_void_p]
        lib.crispembed_has_colbert.restype = ctypes.c_int

        lib.crispembed_is_reranker.argtypes = [ctypes.c_void_p]
        lib.crispembed_is_reranker.restype = ctypes.c_int

        # --- Sparse encoding ---
        lib.crispembed_encode_sparse.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
        lib.crispembed_encode_sparse.restype = ctypes.c_int

        # --- ColBERT multi-vector encoding ---
        lib.crispembed_encode_multivec.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.crispembed_encode_multivec.restype = ctypes.POINTER(ctypes.c_float)

        if hasattr(lib, "crispembed_has_decision"):
            lib.crispembed_has_decision.argtypes = [ctypes.c_void_p]
            lib.crispembed_has_decision.restype = ctypes.c_int
            lib.crispembed_decide_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.crispembed_decide_json.restype = ctypes.c_char_p
            lib.crispembed_decision_scores.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            lib.crispembed_decision_scores.restype = ctypes.c_int
            lib.crispembed_decision_error.argtypes = [ctypes.c_void_p]
            lib.crispembed_decision_error.restype = ctypes.c_char_p

        for name in ("crispembed_encode_tokens", "crispembed_encode_tokens_raw"):
            if hasattr(lib, name):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
                fn.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_last_token_ids"):
            lib.crispembed_last_token_ids.argtypes = [ctypes.c_void_p]
            lib.crispembed_last_token_ids.restype = ctypes.POINTER(ctypes.c_int32)
        if hasattr(lib, "crispembed_word_align"):
            words = ctypes.POINTER(ctypes.c_char_p)
            lib.crispembed_word_align_default_params.argtypes = []
            lib.crispembed_word_align_default_params.restype = _WordAlignParams
            lib.crispembed_word_align.argtypes = [ctypes.c_void_p, words, ctypes.c_int, words, ctypes.c_int,
                ctypes.POINTER(_WordAlignParams), ctypes.POINTER(ctypes.POINTER(_WordLink))]
            lib.crispembed_word_align.restype = ctypes.c_int
            lib.crispembed_encode_words.argtypes = [ctypes.c_void_p, words, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int)]
            lib.crispembed_encode_words.restype = ctypes.POINTER(ctypes.c_float)
            lib.crispembed_word_align_error.argtypes = [ctypes.c_void_p]
            lib.crispembed_word_align_error.restype = ctypes.c_char_p
        if hasattr(lib, "crispembed_has_masked_lm"):
            lib.crispembed_has_masked_lm.argtypes = [ctypes.c_void_p]
            lib.crispembed_has_masked_lm.restype = ctypes.c_int
            lib.crispembed_masked_logits.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))]
            lib.crispembed_masked_logits.restype = ctypes.POINTER(ctypes.c_float)
            lib.crispembed_token_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int)]
            lib.crispembed_token_bytes.restype = ctypes.c_void_p

        # --- Reranker ---
        lib.crispembed_rerank.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        lib.crispembed_rerank.restype = ctypes.c_float

        # --- ColBERT MaxSim scoring ---
        lib.crispembed_colbert_score.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_int,
        ]
        lib.crispembed_colbert_score.restype = ctypes.c_float

        # --- Audio encoding (BidirLM-Omni etc.) ---
        # Symbols may be missing from older builds  - guard each lookup.
        if hasattr(lib, "crispembed_has_audio"):
            lib.crispembed_has_audio.argtypes = [ctypes.c_void_p]
            lib.crispembed_has_audio.restype = ctypes.c_int
        if hasattr(lib, "crispembed_encode_audio"):
            lib.crispembed_encode_audio.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_audio.restype = ctypes.POINTER(ctypes.c_float)

        # --- Image encoding (BidirLM-Omni vision tower) ---
        if hasattr(lib, "crispembed_has_vision"):
            lib.crispembed_has_vision.argtypes = [ctypes.c_void_p]
            lib.crispembed_has_vision.restype = ctypes.c_int
        if hasattr(lib, "crispembed_encode_image"):
            lib.crispembed_encode_image.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_image.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_encode_image_raw"):
            lib.crispembed_encode_image_raw.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_image_raw.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_encode_text_with_image"):
            lib.crispembed_encode_text_with_image.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_text_with_image.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_encode_with_image_ids"):
            lib.crispembed_encode_with_image_ids.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_with_image_ids.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_encode_image_file"):
            lib.crispembed_encode_image_file.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_image_file.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_set_image_deskew"):
            lib.crispembed_set_image_deskew.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
            ]
            lib.crispembed_set_image_deskew.restype = None
        if hasattr(lib, "crispembed_encode_text_with_image_file"):
            lib.crispembed_encode_text_with_image_file.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.crispembed_encode_text_with_image_file.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_preprocess_image"):
            lib.crispembed_preprocess_image.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.c_int32 * 3,
            ]
            lib.crispembed_preprocess_image.restype = ctypes.POINTER(ctypes.c_float)
        if hasattr(lib, "crispembed_preprocess_image_rgb"):
            lib.crispembed_preprocess_image_rgb.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.c_int32 * 3,
            ]
            lib.crispembed_preprocess_image_rgb.restype = ctypes.POINTER(ctypes.c_float)

        # --- Prefix ---
        lib.crispembed_set_prefix.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.crispembed_set_prefix.restype = None

        lib.crispembed_get_prefix.argtypes = [ctypes.c_void_p]
        lib.crispembed_get_prefix.restype = ctypes.c_char_p

        # --- Ctx prefix (GGUF metadata) ---
        if hasattr(lib, "crispembed_ctx_query_prefix"):
            lib.crispembed_ctx_query_prefix.argtypes = [ctypes.c_void_p]
            lib.crispembed_ctx_query_prefix.restype = ctypes.c_char_p
        if hasattr(lib, "crispembed_ctx_passage_prefix"):
            lib.crispembed_ctx_passage_prefix.argtypes = [ctypes.c_void_p]
            lib.crispembed_ctx_passage_prefix.restype = ctypes.c_char_p

        lib.crispembed_cache_dir.argtypes = []
        lib.crispembed_cache_dir.restype = ctypes.c_char_p

        lib.crispembed_resolve_model.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.crispembed_resolve_model.restype = ctypes.c_char_p

        lib.crispembed_n_models.argtypes = []
        lib.crispembed_n_models.restype = ctypes.c_int

        lib.crispembed_model_name.argtypes = [ctypes.c_int]
        lib.crispembed_model_name.restype = ctypes.c_char_p

        lib.crispembed_model_desc.argtypes = [ctypes.c_int]
        lib.crispembed_model_desc.restype = ctypes.c_char_p

        lib.crispembed_model_filename.argtypes = [ctypes.c_int]
        lib.crispembed_model_filename.restype = ctypes.c_char_p

        lib.crispembed_model_size.argtypes = [ctypes.c_int]
        lib.crispembed_model_size.restype = ctypes.c_char_p
        if hasattr(lib, "crispembed_model_license"):
            lib.crispembed_model_license.argtypes = [ctypes.c_int]
            lib.crispembed_model_license.restype = ctypes.c_char_p
        if hasattr(lib, "crispembed_model_card_url"):
            lib.crispembed_model_card_url.argtypes = [ctypes.c_int]
            lib.crispembed_model_card_url.restype = ctypes.c_char_p

    # ------------------------------------------------------------------
    # Dense embedding
    # ------------------------------------------------------------------

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        matryoshka_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Encode text(s) to embedding vectors.

        Args:
            texts: Single string or list of strings.
            normalize: L2-normalize (default True, already done in C).
            matryoshka_dim: Truncate embeddings to this dimension and re-normalize.
                Useful for Matryoshka models (e.g. EmbeddingGemma) that support
                variable output dimensions. None = use model's full dimension.

        Returns:
            np.ndarray of shape (n_texts, dim) or (dim,) for single text.
        """
        # Set matryoshka dimension if requested
        if matryoshka_dim is not None:
            self._lib.crispembed_set_dim(self._ctx, matryoshka_dim)

        single = isinstance(texts, str)
        if single:
            texts = [texts]

        n = len(texts)

        try:
            if n == 1:
                dim = ctypes.c_int(0)
                ptr = self._lib.crispembed_encode(
                    self._ctx, texts[0].encode("utf-8"), ctypes.byref(dim)
                )
                if not ptr:
                    raise RuntimeError(f"Encoding failed for: {texts[0][:50]}")
                out = np.ctypeslib.as_array(ptr, shape=(dim.value,)).copy()
                return out if single else out.reshape(1, -1)

            c_texts = (ctypes.c_char_p * n)(*(t.encode("utf-8") for t in texts))
            dim = ctypes.c_int(0)
            ptr = self._lib.crispembed_encode_batch(
                self._ctx, c_texts, n, ctypes.byref(dim)
            )
            if not ptr:
                raise RuntimeError("Batch encoding failed")
            out = np.ctypeslib.as_array(ptr, shape=(n * dim.value,)).copy()
            return out.reshape(n, dim.value)
        finally:
            # Reset to full dimension after matryoshka encode
            if matryoshka_dim is not None:
                self._lib.crispembed_set_dim(self._ctx, 0)

    # ------------------------------------------------------------------
    # Sparse retrieval (BGE-M3 / SPLADE)
    # ------------------------------------------------------------------

    def encode_tokens(self, text: str, *, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Return (token_ids, features), including BOS/EOS, copied from the model.

        Features have shape (tokens, feature_dim). GemmaDecision returns its
        768-dimensional projected outputs rather than the 512-dimensional backbone.
        normalize=False preserves
        native hidden-state magnitudes for classification or a tied LM head.
        LFM2 masked encoders default on for CPU; GPU requires
        CRISPEMBED_LFM2_ENCODER=1 until GPU parity is validated.
        """
        name = "crispembed_encode_tokens" if normalize else "crispembed_encode_tokens_raw"
        if not hasattr(self._lib, name):
            raise RuntimeError("This library has no per-token encoder API")
        n, dim = ctypes.c_int(), ctypes.c_int()
        ptr = getattr(self._lib, name)(self._ctx, text.encode("utf-8"), ctypes.byref(n), ctypes.byref(dim))
        if not ptr or n.value <= 0 or dim.value <= 0:
            raise RuntimeError("Per-token encoding failed or is unsupported")
        features = np.ctypeslib.as_array(ptr, shape=(n.value * dim.value,)).copy().reshape(n.value, dim.value)
        ids_ptr = self._lib.crispembed_last_token_ids(self._ctx)
        if not ids_ptr:
            raise RuntimeError("Per-token encoding returned no token IDs")
        ids = np.ctypeslib.as_array(ids_ptr, shape=(n.value,)).copy()
        return ids, features

    @staticmethod
    def _word_array(words: Sequence[str]):
        if isinstance(words, str):
            raise TypeError("Pass a list of words, not a string")
        encoded = [w.encode("utf-8") for w in words]
        if any(b"\0" in w for w in encoded):
            raise ValueError("A word contains a NUL character")
        return (ctypes.c_char_p * len(encoded))(*encoded)

    def _require_word_align(self):
        if not hasattr(self._lib, "crispembed_word_align"):
            raise RuntimeError("This library has no word alignment API")

    def align_words(self, src_words: Sequence[str], tgt_words: Sequence[str], *, method: str = "auto",
                    layer: Optional[int] = None, extraction: str = "softmax",
                    softmax_threshold: Optional[float] = None, matching: str = "auto",
                    average_words: bool = False, distortion: float = 0.0, window: int = 0) -> List[WordLink]:
        """Link the words of a sentence to the words of its translation.

        Both sides are lists of words with punctuation separate; the links'
        indices refer to them. method is "awesome" (awesome-align; uses
        extraction and softmax_threshold), "simalign" (uses matching,
        average_words and distortion) or "auto" (what the GGUF was converted
        for, else SimAlign). matching is "auto" (model or itermax), "inter", "itermax", "mwmf", "fwd" or
        "rev". Needs an encoder that knows both languages.

        For paragraphs set window=128: they are divided at sentence ends that
        belong together, looked for in windows of that many subwords, and each
        part is aligned alone. 0 aligns the texts as a whole, like upstream,
        unless they are too long for the encoder.
        """
        self._require_word_align()
        params = self._lib.crispembed_word_align_default_params()
        try:
            params.method = _WORD_ALIGN_METHODS[method]
            params.extraction = _WORD_ALIGN_EXTRACTIONS[extraction]
            if matching != "auto":
                params.matching = _WORD_ALIGN_MATCHINGS[matching]
        except KeyError as exc:
            raise ValueError(f"Unknown word alignment option {exc}") from None
        params.layer = -1 if layer is None else layer
        if softmax_threshold is not None:
            params.softmax_threshold = softmax_threshold
        params.average_words = int(average_words)
        params.distortion = distortion
        params.window = window
        src, tgt = self._word_array(src_words), self._word_array(tgt_words)
        links = ctypes.POINTER(_WordLink)()
        n = self._lib.crispembed_word_align(self._ctx, src, len(src), tgt, len(tgt),
                                            ctypes.byref(params), ctypes.byref(links))
        if n < 0:
            raise RuntimeError(self._lib.crispembed_word_align_error(self._ctx).decode("utf-8", "replace"))
        return [WordLink(links[i].src, links[i].tgt, links[i].score) for i in range(n)]

    def encode_words(self, words: Sequence[str], *, layer: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (word_ids, features) for a pre-split sentence, copied from the model.

        One unnormalized row per subword at the alignment layer, without special
        tokens; word_ids gives the word each row belongs to.
        """
        self._require_word_align()
        array = self._word_array(words)
        ids = ctypes.POINTER(ctypes.c_int32)()
        n, dim = ctypes.c_int(), ctypes.c_int()
        ptr = self._lib.crispembed_encode_words(self._ctx, array, len(array), -1 if layer is None else layer,
                                                ctypes.byref(ids), ctypes.byref(n), ctypes.byref(dim))
        if not ptr:
            raise RuntimeError(self._lib.crispembed_word_align_error(self._ctx).decode("utf-8", "replace"))
        return (np.ctypeslib.as_array(ids, shape=(n.value,)).copy(),
                np.ctypeslib.as_array(ptr, shape=(n.value, dim.value)).copy())

    @property
    def has_masked_lm(self) -> bool:
        return hasattr(self._lib, "crispembed_has_masked_lm") and bool(self._lib.crispembed_has_masked_lm(self._ctx))

    def masked_logits(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mask_positions, raw_logits) for literal <|mask|> tokens.

        Each row contains the full vocabulary distribution before softmax.
        Masks are evaluated jointly. No query/document prefix is applied.
        """
        if not self.has_masked_lm:
            raise RuntimeError("Model has no enabled masked-LM head")
        n, vocab = ctypes.c_int(), ctypes.c_int()
        positions = ctypes.POINTER(ctypes.c_int32)()
        ptr = self._lib.crispembed_masked_logits(self._ctx, text.encode("utf-8"),
            ctypes.byref(n), ctypes.byref(vocab), ctypes.byref(positions))
        if not ptr or n.value <= 0 or vocab.value <= 0 or not positions:
            raise ValueError("Masked prediction requires at least one <|mask|> token")
        logits = np.ctypeslib.as_array(ptr, shape=(n.value * vocab.value,)).copy().reshape(n.value, vocab.value)
        return np.ctypeslib.as_array(positions, shape=(n.value,)).copy(), logits

    def token_bytes(self, token_id: int) -> bytes:
        """Decode one LFM2 vocabulary piece; bytes may be partial UTF-8."""
        if not hasattr(self._lib, "crispembed_token_bytes"):
            raise RuntimeError("This library has no token-byte API")
        size = ctypes.c_int()
        ptr = self._lib.crispembed_token_bytes(self._ctx, token_id, ctypes.byref(size))
        if not ptr:
            raise ValueError("Token ID is out of range or decoding is unsupported")
        return ctypes.string_at(ptr, size.value)

    @property
    def has_decision(self) -> bool:
        """Whether this model has the calibrated typed-decision head."""
        return hasattr(self._lib, "crispembed_has_decision") and bool(self._lib.crispembed_has_decision(self._ctx))

    def decision_scores(self, state, question, options, *, kind: str = "choice"):
        """Score normalized 768-dimensional embeddings; return logits/probabilities."""
        if not self.has_decision:
            raise ValueError("Model has no typed-decision head")
        kinds = {"choice": 0, "score": 1, "noul": 2}
        if kind not in kinds:
            raise ValueError("kind must be choice, score or noul")
        s, q, o = [np.ascontiguousarray(v, dtype=np.float32) for v in (state, question, options)]
        if s.shape != (768,) or q.shape != (768,) or o.ndim != 2 or o.shape[1] != 768 or not 1 <= len(o) <= 4096:
            raise ValueError("Expected state/question [768] and options [1..4096,768]")
        if not all(np.isfinite(v).all() for v in (s, q, o)):
            raise ValueError("Embeddings must be finite")
        logits, probabilities = np.zeros(len(o), np.float32), np.zeros(len(o), np.float32)
        pointer = ctypes.POINTER(ctypes.c_float)
        if not self._lib.crispembed_decision_scores(self._ctx, s.ctypes.data_as(pointer), q.ctypes.data_as(pointer),
            o.ctypes.data_as(pointer), len(o), kinds[kind], logits.ctypes.data_as(pointer), probabilities.ctypes.data_as(pointer)):
            raise ValueError("Decision scoring failed")
        return logits, probabilities

    def decide(self, state, questions, *, workflow: str = "") -> dict:
        """Return typed choice/score/noul answers with calibrated probabilities.

        Rendering, encoding and scoring run in the native library. Model loading
        currently requires CRISPEMBED_GEMMA_DECISION=1 (CPU reference path).
        """
        import json
        if not self.has_decision:
            raise ValueError("Model has no typed-decision head")
        request = json.dumps({"state": state, "questions": questions, "workflow": workflow}, ensure_ascii=False, allow_nan=False)
        result = self._lib.crispembed_decide_json(self._ctx, request.encode("utf-8"))
        if not result:
            error = self._lib.crispembed_decision_error(self._ctx)
            raise ValueError(error.decode("utf-8", errors="replace") if error else "Typed decision failed")
        return json.loads(result.decode("utf-8"))

    def fill_mask(self, text: str, top_k: int = 5) -> List[dict]:
        """Top predictions for each [MASK] or <|mask|>, evaluated jointly.

        Returns mask positions and predictions with token_id, decoded token,
        raw logit, and probability over the full vocabulary.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        positions, logits = self.masked_logits(text.replace("[MASK]", "<|mask|>"))
        if top_k > logits.shape[1]:
            raise ValueError("top_k exceeds the vocabulary size")
        result = []
        for position, row in zip(positions, logits):
            ids = np.argsort(-row, kind="stable")[:top_k]
            probabilities = np.exp(row.astype(np.float64) - float(row.max()))
            probabilities /= probabilities.sum()
            predictions = [{"token_id": int(i), "token": self.token_bytes(int(i)).decode("utf-8", errors="replace"),
                            "logit": float(row[i]), "score": float(probabilities[i])} for i in ids]
            result.append({"position": int(position), "predictions": predictions})
        return result

    def encode_sparse(self, text: str) -> Dict[int, float]:
        """Encode text to sparse term-weight vector.

        Returns:
            Dict mapping vocab token IDs to positive weights.
            Empty dict if the model has no sparse head.
        """
        out_indices = ctypes.POINTER(ctypes.c_int32)()
        out_values = ctypes.POINTER(ctypes.c_float)()
        n = self._lib.crispembed_encode_sparse(
            self._ctx,
            text.encode("utf-8"),
            ctypes.byref(out_indices),
            ctypes.byref(out_values),
        )
        if n <= 0:
            return {}
        return {int(out_indices[i]): float(out_values[i]) for i in range(n)}

    # ------------------------------------------------------------------
    # ColBERT multi-vector
    # ------------------------------------------------------------------

    def encode_multivec(self, text: str) -> np.ndarray:
        """Encode text to per-token L2-normalized embeddings (ColBERT).

        Returns:
            np.ndarray of shape (n_tokens, colbert_dim).
            Empty array (0, 0) if the model has no ColBERT head.
        """
        n_tokens = ctypes.c_int(0)
        colbert_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_multivec(
            self._ctx,
            text.encode("utf-8"),
            ctypes.byref(n_tokens),
            ctypes.byref(colbert_dim),
        )
        if not ptr or n_tokens.value <= 0:
            return np.empty((0, 0), dtype=np.float32)
        flat = np.ctypeslib.as_array(
            ptr, shape=(n_tokens.value * colbert_dim.value,)
        ).copy()
        return flat.reshape(n_tokens.value, colbert_dim.value)

    def colbert_score(self, query_vecs: np.ndarray, doc_vecs: np.ndarray) -> float:
        """Compute ColBERT MaxSim score between query and document token vectors.

        Args:
            query_vecs: np.ndarray shape (n_query, dim) from encode_multivec.
            doc_vecs: np.ndarray shape (n_doc, dim) from encode_multivec.

        Returns:
            MaxSim score: sum_i(max_j(dot(Q[i], D[j]))).
        """
        q = np.ascontiguousarray(query_vecs, dtype=np.float32)
        d = np.ascontiguousarray(doc_vecs, dtype=np.float32)
        nq, dim = q.shape
        nd = d.shape[0]
        return float(self._lib.crispembed_colbert_score(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nq,
            d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nd,
            dim))

    # ------------------------------------------------------------------
    # Audio encoding (BidirLM-Omni etc.)
    # ------------------------------------------------------------------

    def encode_audio(self, pcm: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Encode raw audio into the model's shared embedding space.

        For omnimodal models (BidirLM-Omni) the result is in the same 2048-d
        space as ``encode(text)`` so cosine similarity is meaningful across
        modalities.

        Args:
            pcm: 1-D float32 array of mono PCM samples.
            sr:  Sample rate. Audio is resampled to 16 kHz if needed.

        Returns:
            np.ndarray of shape (output_dim,), L2-normalized.
            Empty array (0,) if the model lacks an audio tower.
        """
        if not hasattr(self._lib, "crispembed_encode_audio"):
            return np.empty((0,), dtype=np.float32)
        a = np.ascontiguousarray(pcm, dtype=np.float32)
        if a.ndim != 1:
            raise ValueError("encode_audio expects 1-D mono PCM")
        if sr != 16000:
            # Light dependency: only required when caller passes non-16k audio.
            try:
                import librosa  # type: ignore
                a = librosa.resample(a, orig_sr=sr, target_sr=16000).astype(np.float32)
            except ImportError as e:
                raise RuntimeError(
                    f"sr={sr} != 16000 and librosa is unavailable ({e}). "
                    "Resample upstream or pip install librosa."
                )
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_audio(
            self._ctx,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(a.size),
            ctypes.byref(out_dim),
        )
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        vec = np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()
        return vec

    @property
    def has_audio(self) -> bool:
        if not hasattr(self._lib, "crispembed_has_audio"):
            return False
        return bool(self._lib.crispembed_has_audio(self._ctx))

    # ------------------------------------------------------------------
    # Image encoding (BidirLM-Omni vision tower)
    # ------------------------------------------------------------------

    def encode_image(self, image, *, processor=None, model_name: Optional[str] = None) -> np.ndarray:
        """Encode an image into the model's shared embedding space.

        Mean-pools the vision tower output across merged tokens and
        L2-normalizes  - yields a single vector cosine-comparable to
        ``encode(text)``.

        Args:
            image: PIL.Image, file path, or numpy array (H,W,3) uint8.
            processor: Optional pre-loaded HF image processor.
            model_name: HF repo id of the image processor (defaults to
              the BidirLM-Omni processor).

        Returns:
            np.ndarray of shape (output_dim,), L2-normalized. Empty if
            the model lacks a vision tower.
        """
        if not hasattr(self._lib, "crispembed_encode_image"):
            return np.empty((0,), dtype=np.float32)
        from .image import preprocess_image  # local import  - heavy deps
        kw = {}
        if processor is not None:
            kw["processor"] = processor
        if model_name is not None:
            kw["model_name"] = model_name
        pixel_values, grid_thw = preprocess_image(image, **kw)

        n_patches = int(pixel_values.shape[0])
        n_images = int(grid_thw.shape[0])
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_image(
            self._ctx,
            pixel_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(n_patches),
            grid_thw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(n_images),
            ctypes.byref(out_dim),
        )
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def encode_image_raw(self, image, *, processor=None, model_name: Optional[str] = None):
        """Run the vision tower without pooling  - returns (image_embeds, deepstack_features).

        ``image_embeds``: np.ndarray (n_merged, dim).
        ``deepstack_features``: list of np.ndarrays each (n_merged, dim).

        Used by tests/test_bidirlm_vision.py for parity comparisons against HF.
        """
        if not hasattr(self._lib, "crispembed_encode_image_raw"):
            return np.empty((0, 0), dtype=np.float32), []
        from .image import preprocess_image
        kw = {}
        if processor is not None:
            kw["processor"] = processor
        if model_name is not None:
            kw["model_name"] = model_name
        pixel_values, grid_thw = preprocess_image(image, **kw)

        n_patches = int(pixel_values.shape[0])
        n_images = int(grid_thw.shape[0])
        n_merged = ctypes.c_int(0)
        out_dim = ctypes.c_int(0)
        n_deepstack = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_image_raw(
            self._ctx,
            pixel_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(n_patches),
            grid_thw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(n_images),
            ctypes.byref(n_merged),
            ctypes.byref(out_dim),
            ctypes.byref(n_deepstack),
        )
        if not ptr or n_merged.value <= 0:
            return np.empty((0, 0), dtype=np.float32), []
        per_slab = n_merged.value * out_dim.value
        total = (1 + n_deepstack.value) * per_slab
        flat = np.ctypeslib.as_array(ptr, shape=(total,)).copy()
        image_embeds = flat[:per_slab].reshape(n_merged.value, out_dim.value)
        deepstack = []
        for k in range(n_deepstack.value):
            beg = (1 + k) * per_slab
            end = beg + per_slab
            deepstack.append(flat[beg:end].reshape(n_merged.value, out_dim.value))
        return image_embeds, deepstack

    def encode_with_image_ids(
        self,
        token_ids,
        pixel_patches: np.ndarray,
        grid_thw: np.ndarray,
    ) -> np.ndarray:
        """Lower-level: image-conditioned embedding from pre-tokenized ids.

        Skips the C++ BPE tokenizer entirely  - useful when you need
        byte-identical parity with an external tokenizer (e.g. HF) and
        want to remove tokenizer-round-trip risk from a parity test.

        Args:
            token_ids: 1-D int32 array (or list) of token ids; must contain
                the right number of image_token_id placeholders.
            pixel_patches: float32 (n_patches, 1536)  - output of
                ``crispembed.image.preprocess_image``.
            grid_thw: int32 (n_images, 3) with rows ``(t, h_patches, w_patches)``.

        Returns:
            np.ndarray of shape (output_dim,), L2-normalized. Empty on
            placeholder/dim mismatch.
        """
        if not hasattr(self._lib, "crispembed_encode_with_image_ids"):
            return np.empty((0,), dtype=np.float32)
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        pv = np.ascontiguousarray(pixel_patches, dtype=np.float32)
        gt = np.ascontiguousarray(grid_thw, dtype=np.int32)
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_with_image_ids(
            self._ctx,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(int(ids.size)),
            pv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(int(pv.shape[0])),
            gt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(int(gt.shape[0])),
            ctypes.byref(out_dim),
        )
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def set_image_deskew(self, enable: bool = True, max_angle: float = 0.0):
        """Toggle optional document deskew for the file/RGB image paths
        (``encode_image_file``, ``encode_text_with_image_file`` and the
        native preprocessor). Off by default — enable for scanned-document
        embeddings only; photographs should stay un-rotated. ``max_angle``
        caps the correction in degrees (0 keeps the current value,
        initially 15°).
        """
        if hasattr(self._lib, "crispembed_set_image_deskew"):
            self._lib.crispembed_set_image_deskew(
                self._ctx, int(enable), float(max_angle))

    def encode_image_file(self, path: str) -> np.ndarray:
        """In-process image embedding (no `transformers` dependency).

        Loads and preprocesses the image with CrispEmbed's C++ pipeline
        (smart_resize + Catmull-Rom bicubic + OpenAI CLIP normalize +
        Qwen2VL patchify), then runs the vision tower. Empirical cosine
        against the HF processor is ≈ 0.97 on real photographs (the
        residual gap is sub-pixel resize divergence). For tight HF parity
        use ``encode_image()`` (which calls the Python preprocessor).
        """
        if not hasattr(self._lib, "crispembed_encode_image_file"):
            return np.empty((0,), dtype=np.float32)
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_image_file(
            self._ctx, path.encode("utf-8"), ctypes.byref(out_dim))
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def encode_text_with_image_file(self, text: str, path: str) -> np.ndarray:
        """In-process image-conditioned text embedding (no `transformers`)."""
        if not hasattr(self._lib, "crispembed_encode_text_with_image_file"):
            return np.empty((0,), dtype=np.float32)
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_text_with_image_file(
            self._ctx, text.encode("utf-8"), path.encode("utf-8"),
            ctypes.byref(out_dim))
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def preprocess_image_file(self, path: str):
        """Run CrispEmbed's C++ image preprocessor and return (pixel_patches, grid_thw).

        Returns:
            pixel_patches: float32 (n_patches, 1536)
            grid_thw:      int32 (1, 3) with row (t, h_patches, w_patches)
        """
        if not hasattr(self._lib, "crispembed_preprocess_image"):
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
        n_p = ctypes.c_int(0); rd = ctypes.c_int(0)
        grid = (ctypes.c_int32 * 3)(0, 0, 0)
        ptr = self._lib.crispembed_preprocess_image(
            self._ctx, path.encode("utf-8"),
            ctypes.byref(n_p), ctypes.byref(rd), grid)
        if not ptr or n_p.value <= 0:
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
        pv = np.ctypeslib.as_array(ptr, shape=(n_p.value, rd.value)).copy()
        gt = np.asarray([[grid[0], grid[1], grid[2]]], dtype=np.int32)
        return pv, gt

    def encode_text_with_image(
        self,
        text: str,
        image,
        *,
        processor=None,
        model_name: Optional[str] = None,
    ) -> np.ndarray:
        """Encode text conditioned on an image (BidirLM-Omni DeepStack).

        The decoder runs over `text` with the vision tower's image_embeds
        spliced into the token embeddings at every image_token_id placeholder
        and DeepStack features added at the first 3 layers. Result is L2-
        normalized in the model's shared embedding space.

        `text` must contain the right number of image-pad placeholder tokens
        (e.g. ``"<|vision_start|><|image_pad|>...<|image_pad|><|vision_end|>...""``)
         - typically you build it via the HF chat template.

        Args:
            text: Prompt with image-pad placeholders.
            image: PIL.Image, file path, or numpy array (H,W,3) uint8.
            processor: Optional pre-loaded HF image processor.
            model_name: HF repo id of the image processor (defaults to
              the BidirLM-Omni processor).

        Returns:
            np.ndarray of shape (output_dim,), L2-normalized. Empty if
            the model lacks a vision tower or placeholders don't match.
        """
        if not hasattr(self._lib, "crispembed_encode_text_with_image"):
            return np.empty((0,), dtype=np.float32)
        from .image import preprocess_image
        kw = {}
        if processor is not None:
            kw["processor"] = processor
        if model_name is not None:
            kw["model_name"] = model_name
        pixel_values, grid_thw = preprocess_image(image, **kw)

        n_patches = int(pixel_values.shape[0])
        n_images = int(grid_thw.shape[0])
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_text_with_image(
            self._ctx, text.encode("utf-8"),
            pixel_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(n_patches),
            grid_thw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(n_images),
            ctypes.byref(out_dim),
        )
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    @property
    def has_vision(self) -> bool:
        if not hasattr(self._lib, "crispembed_has_vision"):
            return False
        return bool(self._lib.crispembed_has_vision(self._ctx))

    # ------------------------------------------------------------------
    # Cross-encoder reranking
    # ------------------------------------------------------------------

    def rerank(self, query: str, document: str) -> float:
        """Score a (query, document) pair with a cross-encoder.

        Args:
            query: Query text.
            document: Document text.

        Returns:
            Raw logit score (higher = more relevant).

        Raises:
            RuntimeError: If the model is not a reranker.
        """
        if not self.is_reranker:
            raise RuntimeError("Model is not a reranker (no classifier head)")
        return float(self._lib.crispembed_rerank(
            self._ctx,
            query.encode("utf-8"),
            document.encode("utf-8"),
        ))

    # ------------------------------------------------------------------
    # Bi-encoder reranking (cosine similarity of embeddings)
    # ------------------------------------------------------------------

    def rerank_biencoder(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
        return_documents: bool = True,
    ) -> List[Dict]:
        """Rank documents by cosine similarity to query embedding.

        Encodes query and all documents, computes dot product of
        L2-normalized embeddings (= cosine similarity), returns
        results sorted by score descending.

        Args:
            query: Query text.
            documents: List of document texts.
            top_n: Return only top N results (None = all).
            return_documents: Include document text in results.

        Returns:
            List of dicts with keys: index, score, document (optional).
        """
        all_texts = [query] + list(documents)
        embeddings = self.encode(all_texts)
        query_vec = embeddings[0]
        doc_vecs = embeddings[1:]

        scores = doc_vecs @ query_vec  # dot product of L2-normalized = cosine sim

        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        if top_n is not None:
            ranked = ranked[:top_n]

        results = []
        for idx, score in ranked:
            entry = {"index": idx, "score": float(score)}
            if return_documents:
                entry["document"] = documents[idx]
            results.append(entry)
        return results

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_dim(self, dim: int) -> None:
        """Set Matryoshka output dimension.

        The embedding is truncated and re-normalized to the specified
        dimension. Set to 0 to restore the model's native dimension.

        Args:
            dim: Target dimension (must be <= model's native dimension).
        """
        self._lib.crispembed_set_dim(self._ctx, dim)

    def set_prefix(self, prefix: Optional[str] = None) -> None:
        """Set a text prefix prepended to all inputs before tokenization.

        Typical values:
            "query: "                   (E5, Jina v5)
            "search_query: "            (Nomic, for queries)
            "search_document: "         (Nomic, for documents)
            "Represent this sentence for searching relevant passages: " (BGE)

        Pass None or "" to clear.
        """
        raw = prefix.encode("utf-8") if prefix else b""
        self._lib.crispembed_set_prefix(self._ctx, raw)

    @property
    def prefix(self) -> str:
        """Current text prefix (empty string if none)."""
        raw = self._lib.crispembed_get_prefix(self._ctx)
        return raw.decode("utf-8") if raw else ""

    @property
    def ctx_query_prefix(self) -> Optional[str]:
        """Query prefix from GGUF metadata (colbert.query_prefix), or None."""
        if not hasattr(self._lib, "crispembed_ctx_query_prefix"):
            return None
        p = self._lib.crispembed_ctx_query_prefix(self._ctx)
        return p.decode("utf-8") if p else None

    @property
    def ctx_passage_prefix(self) -> Optional[str]:
        """Passage/document prefix from GGUF metadata, or None."""
        if not hasattr(self._lib, "crispembed_ctx_passage_prefix"):
            return None
        p = self._lib.crispembed_ctx_passage_prefix(self._ctx)
        return p.decode("utf-8") if p else None

    # ------------------------------------------------------------------
    # LoRA adapter hot-swap
    # ------------------------------------------------------------------

    def set_lora(self, adapter_name: Optional[str] = None) -> bool:
        """Switch LoRA adapter at runtime (decoder models with per-task LoRA).

        Args:
            adapter_name: Adapter name (e.g. ``"retrieval"``, ``"classification"``).
                          Pass ``None`` or ``""`` to deactivate (restore base weights).

        Returns:
            True on success, False on failure (no such adapter, not a decoder,
            model has no LoRA).
        """
        if not hasattr(self._lib, "crispembed_set_lora"):
            return False
        self._lib.crispembed_set_lora.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.crispembed_set_lora.restype = ctypes.c_int
        raw = adapter_name.encode("utf-8") if adapter_name else b""
        return bool(self._lib.crispembed_set_lora(self._ctx, raw))

    @property
    def lora(self) -> str:
        """Currently active LoRA adapter name (empty if none)."""
        if not hasattr(self._lib, "crispembed_get_lora"):
            return ""
        self._lib.crispembed_get_lora.argtypes = [ctypes.c_void_p]
        self._lib.crispembed_get_lora.restype = ctypes.c_char_p
        raw = self._lib.crispembed_get_lora(self._ctx)
        return raw.decode("utf-8") if raw else ""

    def list_lora(self) -> List[str]:
        """List available LoRA adapters in this model.

        Returns:
            List of adapter name strings. Empty if model has no LoRA.
        """
        if not hasattr(self._lib, "crispembed_list_lora"):
            return []
        self._lib.crispembed_list_lora.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)),
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.crispembed_list_lora.restype = ctypes.c_int
        names_ptr = ctypes.POINTER(ctypes.c_char_p)()
        count = ctypes.c_int(0)
        ok = self._lib.crispembed_list_lora(self._ctx, ctypes.byref(names_ptr), ctypes.byref(count))
        if not ok or count.value <= 0:
            return []
        return [names_ptr[i].decode("utf-8") for i in range(count.value)]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        hp = self._lib.crispembed_get_hparams(self._ctx)
        if not hp:
            return 0
        return int(hp.contents.n_output or hp.contents.n_embd)

    @property
    def has_sparse(self) -> bool:
        """True if the model has a sparse projection head (BGE-M3/SPLADE)."""
        return bool(self._lib.crispembed_has_sparse(self._ctx))

    @property
    def has_colbert(self) -> bool:
        """True if the model has a ColBERT projection head."""
        return bool(self._lib.crispembed_has_colbert(self._ctx))

    @property
    def is_reranker(self) -> bool:
        """True if the model is a cross-encoder reranker."""
        return bool(self._lib.crispembed_is_reranker(self._ctx))

    @staticmethod
    def cache_dir(lib_path: Optional[str] = None) -> str:
        lib = _load_library(lib_path)
        lib.crispembed_cache_dir.argtypes = []
        lib.crispembed_cache_dir.restype = ctypes.c_char_p
        raw = lib.crispembed_cache_dir()
        return raw.decode("utf-8") if raw else ""

    @staticmethod
    def resolve_model(
        model_path: str,
        auto_download: Optional[bool] = None,
        lib_path: Optional[str] = None,
    ) -> str:
        lib = _load_library(lib_path)
        lib.crispembed_resolve_model.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.crispembed_resolve_model.restype = ctypes.c_char_p
        if auto_download is None:
            auto_download = (
                ".gguf" not in model_path and "/" not in model_path and "\\" not in model_path
            )
        raw = lib.crispembed_resolve_model(model_path.encode("utf-8"), int(auto_download))
        resolved = raw.decode("utf-8") if raw else ""
        if not resolved:
            raise RuntimeError(f"Could not resolve model: {model_path}")
        return resolved

    @staticmethod
    def resolve_model_accepting(
        model_path: str,
        accepted_spdx: str,
        auto_download: Optional[bool] = None,
        lib_path: Optional[str] = None,
    ) -> str:
        """Resolve like :meth:`resolve_model`, accepting exactly one licence.

        ``accepted_spdx`` is the tag the user consented to for this model
        (see :meth:`model_license_info`). ``"all"``, ``"*"`` and ``""`` are
        refused, as is a model under a different licence. Nothing is stored
        and no environment variable is set.
        """
        if not accepted_spdx or accepted_spdx in ("all", "*"):
            raise ValueError("accepted_spdx must be one exact licence tag")
        lib = _load_library(lib_path)
        fn = lib.crispembed_resolve_model_accepting
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
        fn.restype = ctypes.c_char_p
        if auto_download is None:
            auto_download = (
                ".gguf" not in model_path and "/" not in model_path and "\\" not in model_path
            )
        raw = fn(model_path.encode("utf-8"), int(auto_download), accepted_spdx.encode("utf-8"))
        resolved = raw.decode("utf-8") if raw else ""
        if not resolved:
            raise RuntimeError(f"Could not resolve model: {model_path}")
        return resolved

    @staticmethod
    def model_license_info(model_name: str, lib_path: Optional[str] = None) -> Optional[dict]:
        """Licence facts of the registry entry ``model_name`` resolves to.

        Returns ``None`` for an unknown model, else a dict with ``name``,
        ``spdx``, ``model_card_url``, ``display_name`` and
        ``requires_acceptance``.
        """
        lib = _load_library(lib_path)
        fn = lib.crispembed_model_license_info
        out_t = ctypes.POINTER(ctypes.c_char_p)
        fn.argtypes = [ctypes.c_char_p, out_t, out_t, out_t, out_t]
        fn.restype = ctypes.c_int
        outs = [ctypes.c_char_p() for _ in range(4)]
        rc = fn(model_name.encode("utf-8"), *(ctypes.byref(o) for o in outs))
        if rc < 0:
            return None
        name, spdx, card, display = ((o.value or b"").decode("utf-8") for o in outs)
        return {
            "name": name,
            "spdx": spdx,
            "model_card_url": card,
            "display_name": display,
            "requires_acceptance": rc == 1,
        }

    @staticmethod
    def accept_model_license(spdx: str, lib_path: Optional[str] = None) -> None:
        """Acknowledge one restricted licence for model loads in this process.

        Engines whose weights carry a restricted licence (for example TeleOCR
        under ``qwen-research`` or GOT-OCR2 under ``tongyi-qianwen-research``)
        refuse to load them until it is accepted. ``"all"``, ``"*"`` and ``""``
        are refused. No environment variable is set.
        """
        if not spdx or spdx in ("all", "*"):
            raise ValueError("spdx must be one exact licence tag")
        lib = _load_library(lib_path)
        fn = lib.crispembed_accept_model_license
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_int
        if fn(spdx.encode("utf-8")) != 1:
            raise ValueError(f"licence tag refused: {spdx}")

    @staticmethod
    def model_license_load_accepted(spdx: str, lib_path: Optional[str] = None) -> bool:
        """True when loads of weights under ``spdx`` are currently acknowledged."""
        lib = _load_library(lib_path)
        fn = lib.crispembed_model_license_load_accepted
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_int
        return fn(spdx.encode("utf-8")) == 1

    @staticmethod
    def query_prefix(model_name: str, lib_path: Optional[str] = None) -> str:
        lib = _load_library(lib_path)
        lib.crispembed_query_prefix.argtypes = [ctypes.c_char_p]
        lib.crispembed_query_prefix.restype = ctypes.c_char_p
        raw = lib.crispembed_query_prefix(model_name.encode("utf-8"))
        return raw.decode("utf-8") if raw else ""

    @staticmethod
    def passage_prefix(model_name: str, lib_path: Optional[str] = None) -> str:
        lib = _load_library(lib_path)
        lib.crispembed_passage_prefix.argtypes = [ctypes.c_char_p]
        lib.crispembed_passage_prefix.restype = ctypes.c_char_p
        raw = lib.crispembed_passage_prefix(model_name.encode("utf-8"))
        return raw.decode("utf-8") if raw else ""

    @staticmethod
    def list_models(lib_path: Optional[str] = None) -> List[Dict[str, str]]:
        """List supported models with descriptions.

        Returns a list of dicts with keys: name, desc, filename, size,
        license, model_card_url.
        """
        lib = _load_library(lib_path)
        lib.crispembed_n_models.argtypes = []
        lib.crispembed_n_models.restype = ctypes.c_int
        lib.crispembed_model_name.argtypes = [ctypes.c_int]
        lib.crispembed_model_name.restype = ctypes.c_char_p
        lib.crispembed_model_desc.argtypes = [ctypes.c_int]
        lib.crispembed_model_desc.restype = ctypes.c_char_p
        lib.crispembed_model_filename.argtypes = [ctypes.c_int]
        lib.crispembed_model_filename.restype = ctypes.c_char_p
        lib.crispembed_model_size.argtypes = [ctypes.c_int]
        lib.crispembed_model_size.restype = ctypes.c_char_p
        has_license = hasattr(lib, "crispembed_model_license")
        has_card_url = hasattr(lib, "crispembed_model_card_url")
        if has_license:
            lib.crispembed_model_license.argtypes = [ctypes.c_int]
            lib.crispembed_model_license.restype = ctypes.c_char_p
        if has_card_url:
            lib.crispembed_model_card_url.argtypes = [ctypes.c_int]
            lib.crispembed_model_card_url.restype = ctypes.c_char_p

        models = []
        for i in range(lib.crispembed_n_models()):
            models.append({
                "name": (lib.crispembed_model_name(i) or b"").decode("utf-8"),
                "desc": (lib.crispembed_model_desc(i) or b"").decode("utf-8"),
                "filename": (lib.crispembed_model_filename(i) or b"").decode("utf-8"),
                "size": (lib.crispembed_model_size(i) or b"").decode("utf-8"),
                "license": ((lib.crispembed_model_license(i) if has_license else b"") or b"").decode("utf-8"),
                "model_card_url": ((lib.crispembed_model_card_url(i) if has_card_url else b"") or b"").decode("utf-8"),
            })
        return models

    def __del__(self):
        if hasattr(self, "_ctx") and self._ctx:
            self._lib.crispembed_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Face pipeline ctypes structures
# ---------------------------------------------------------------------------

class _FaceDetection(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("w", ctypes.c_float),
        ("h", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("landmarks", ctypes.c_float * 10),
    ]


class _FaceResult(ctypes.Structure):
    _fields_ = [
        ("det", _FaceDetection),
        ("embedding", ctypes.POINTER(ctypes.c_float)),
        ("embedding_dim", ctypes.c_int),
    ]


def _setup_face_signatures(lib):
    """Register ctypes signatures for all crispembed_face_* functions."""
    lib.crispembed_accept_biometric_use.argtypes = []
    lib.crispembed_accept_biometric_use.restype = None

    lib.crispembed_face_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_face_init.restype = ctypes.c_void_p

    lib.crispembed_face_dim.argtypes = [ctypes.c_void_p]
    lib.crispembed_face_dim.restype = ctypes.c_int

    lib.crispembed_face_type.argtypes = [ctypes.c_void_p]
    lib.crispembed_face_type.restype = ctypes.c_char_p

    lib.crispembed_detect_faces.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_detect_faces.restype = ctypes.POINTER(_FaceDetection)

    lib.crispembed_encode_face.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_encode_face.restype = ctypes.POINTER(ctypes.c_float)

    lib.crispembed_face_pipeline.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_face_pipeline.restype = ctypes.POINTER(_FaceResult)

    lib.crispembed_face_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_face_free.restype = None


def _det_to_dict(det: _FaceDetection) -> dict:
    """Convert a _FaceDetection struct to a plain Python dict."""
    return {
        "x": float(det.x),
        "y": float(det.y),
        "w": float(det.w),
        "h": float(det.h),
        "confidence": float(det.confidence),
        "landmarks": [float(det.landmarks[i]) for i in range(10)],
    }


# ---------------------------------------------------------------------------
# CrispFace  - detection + recognition
# ---------------------------------------------------------------------------

class CrispFace:
    """Face detection and recognition via the crispembed_face_* C API.

    A single instance can be used for either detection (SCRFD-style models)
    or recognition (SFace / ArcFace-style models) depending on what
    ``model_path`` points to.

    Usage::

        # Detection
        det = CrispFace("scrfd_10g.gguf")
        faces = det.detect("photo.jpg", conf=0.5)
        # [{"x": ..., "y": ..., "w": ..., "h": ..., "confidence": ..., "landmarks": [...]}]

        # Recognition
        rec = CrispFace("sface.gguf")
        emb = rec.encode("photo.jpg", landmarks=faces[0]["landmarks"])
        # np.ndarray of shape (rec.dim,)
    """

    def __init__(
        self,
        model_path: str,
        n_threads: int = 4,
        lib_path: Optional[str] = None,
    ):
        self._lib = _load_library(lib_path)
        _setup_face_signatures(self._lib)
        self._ctx = self._lib.crispembed_face_init(
            model_path.encode("utf-8"), n_threads
        )
        if not self._ctx:
            raise RuntimeError(f"Failed to load face model: {model_path}")

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, image_path: str, conf: float = 0.5, det_size: int = 0) -> List[dict]:
        """Detect faces in *image_path*.

        Args:
            image_path: Path to an image file.
            conf:       Minimum confidence threshold (0–1).
            det_size:   Detection input resolution (0 = default 640).

        Returns:
            List of dicts with keys ``x, y, w, h, confidence, landmarks``.
            ``landmarks`` is a flat list of 10 floats
            (five (x, y) keypoint pairs: left-eye, right-eye, nose,
            left-mouth, right-mouth).
        """
        n_faces = ctypes.c_int(0)
        ptr = self._lib.crispembed_detect_faces(
            self._ctx,
            image_path.encode("utf-8"),
            ctypes.c_float(conf),
            ctypes.c_int(det_size),
            ctypes.byref(n_faces),
        )
        if not ptr or n_faces.value <= 0:
            return []
        return [_det_to_dict(ptr[i]) for i in range(n_faces.value)]

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def encode(self, image_path: str, landmarks) -> np.ndarray:
        """Encode a face crop into an embedding vector.

        Args:
            image_path: Path to the image containing the face.
            landmarks:  10 floats (5 keypoints × 2 coords) used to align
                        the crop before embedding.  Pass
                        ``face["landmarks"]`` from :meth:`detect`.

        Returns:
            np.ndarray of shape ``(dim,)``, L2-normalized.
        """
        lm = list(landmarks)
        if len(lm) != 10:
            raise ValueError(f"landmarks must have exactly 10 values, got {len(lm)}")
        c_lm = (ctypes.c_float * 10)(*lm)
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_encode_face(
            self._ctx,
            image_path.encode("utf-8"),
            c_lm,
            ctypes.byref(out_dim),
        )
        if not ptr or out_dim.value <= 0:
            return np.empty((0,), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_registry(
        cls,
        name: str,
        n_threads: int = 4,
        lib_path: Optional[str] = None,
    ) -> "CrispFace":
        """Create a CrispFace from a registry name (auto-downloads if needed).

        Args:
            name:      Registry model name (e.g. ``"yunet"``, ``"scrfd-det-10g"``,
                       ``"auraface-v1"``, ``"sface"``).
            n_threads: CPU threads for inference.
            lib_path:  Optional path to the shared library.

        Returns:
            A :class:`CrispFace` instance backed by the resolved GGUF.
        """
        resolved = CrispEmbed.resolve_model(name, auto_download=True, lib_path=lib_path)
        return cls(resolved, n_threads=n_threads, lib_path=lib_path)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dim(self) -> int:
        """Embedding dimension of this model (0 for pure detectors)."""
        return int(self._lib.crispembed_face_dim(self._ctx))

    @property
    def model_type(self) -> str:
        """Model type string returned by the C library (e.g. ``"scrfd"`` or ``"sface"``)."""
        raw = self._lib.crispembed_face_type(self._ctx)
        return raw.decode("utf-8") if raw else ""

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def __del__(self):
        if hasattr(self, "_ctx") and self._ctx:
            self._lib.crispembed_face_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# CrispFacePipeline  - joint detect + embed in one call
# ---------------------------------------------------------------------------

class CrispFacePipeline:
    """End-to-end face pipeline: detect all faces then embed each one.

    Wraps ``crispembed_face_pipeline`` which runs detection and recognition
    in a single C call, avoiding redundant image decoding.

    Usage::

        pipe = CrispFacePipeline("scrfd_10g.gguf", "sface.gguf")
        results = pipe.run("photo.jpg", conf=0.5)
        # [{"det": {...}, "embedding": np.ndarray}, ...]

        sim = pipe.match(results[0]["embedding"], results[1]["embedding"])
        # float in [-1, 1]
    """

    def __init__(
        self,
        det_model: str,
        rec_model: str,
        n_threads: int = 4,
        lib_path: Optional[str] = None,
    ):
        self._lib = _load_library(lib_path)
        _setup_face_signatures(self._lib)

        self._det_ctx = self._lib.crispembed_face_init(
            det_model.encode("utf-8"), n_threads
        )
        if not self._det_ctx:
            raise RuntimeError(f"Failed to load face detector: {det_model}")

        self._rec_ctx = self._lib.crispembed_face_init(
            rec_model.encode("utf-8"), n_threads
        )
        if not self._rec_ctx:
            self._lib.crispembed_face_free(self._det_ctx)
            self._det_ctx = None
            raise RuntimeError(f"Failed to load face recognizer: {rec_model}")

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_registry(
        cls,
        det_name: str = "yunet",
        rec_name: str = "auraface-v1",
        n_threads: int = 4,
        lib_path: Optional[str] = None,
    ) -> "CrispFacePipeline":
        """Create a CrispFacePipeline from registry names (auto-downloads).

        Args:
            det_name:  Detection model registry name (default ``"yunet"``).
            rec_name:  Recognition model registry name (default ``"auraface-v1"``).
            n_threads: CPU threads for inference.
            lib_path:  Optional path to the shared library.

        Returns:
            A :class:`CrispFacePipeline` instance.
        """
        det_path = CrispEmbed.resolve_model(det_name, auto_download=True, lib_path=lib_path)
        rec_path = CrispEmbed.resolve_model(rec_name, auto_download=True, lib_path=lib_path)
        return cls(det_path, rec_path, n_threads=n_threads, lib_path=lib_path)

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def run(self, image_path: str, conf: float = 0.5, det_size: int = 0) -> List[dict]:
        """Detect and embed all faces in *image_path*.

        Args:
            image_path: Path to an image file.
            conf:       Minimum detection confidence (0–1).
            det_size:   Detection input resolution (0 = default 640).

        Returns:
            List of dicts with keys:

            * ``"det"``  - detection dict (``x, y, w, h, confidence,
              landmarks``).
            * ``"embedding"``  - ``np.ndarray`` of shape ``(rec_dim,)``,
              L2-normalized face embedding.
        """
        n_faces = ctypes.c_int(0)
        ptr = self._lib.crispembed_face_pipeline(
            self._det_ctx,
            self._rec_ctx,
            image_path.encode("utf-8"),
            ctypes.c_float(conf),
            ctypes.c_int(det_size),
            ctypes.byref(n_faces),
        )
        if not ptr or n_faces.value <= 0:
            return []

        results = []
        for i in range(n_faces.value):
            fr = ptr[i]
            det = _det_to_dict(fr.det)
            if fr.embedding and fr.embedding_dim > 0:
                emb = np.ctypeslib.as_array(
                    fr.embedding, shape=(fr.embedding_dim,)
                ).copy()
            else:
                emb = np.empty((0,), dtype=np.float32)
            results.append({"det": det, "embedding": emb})
        return results

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    @staticmethod
    def match(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Cosine similarity between two face embeddings.

        Both embeddings are expected to be L2-normalized (as returned by
        :meth:`run`).  The dot product therefore equals the cosine
        similarity directly.

        Args:
            emb1: First face embedding, shape ``(dim,)``.
            emb2: Second face embedding, shape ``(dim,)``.

        Returns:
            float in ``[-1, 1]``.  Values above ~0.3 typically indicate
            the same person (threshold is model-dependent).
        """
        a = np.asarray(emb1, dtype=np.float32).ravel()
        b = np.asarray(emb2, dtype=np.float32).ravel()
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def __del__(self):
        if hasattr(self, "_det_ctx") and self._det_ctx:
            self._lib.crispembed_face_free(self._det_ctx)
            self._det_ctx = None
        if hasattr(self, "_rec_ctx") and self._rec_ctx:
            self._lib.crispembed_face_free(self._rec_ctx)
            self._rec_ctx = None


# ---------------------------------------------------------------------------
# CrispVit  - standalone ViT image embedding (SigLIP, CLIP)
# ---------------------------------------------------------------------------

def _setup_vit_signatures(lib):
    """Register ctypes signatures for all crispembed_vit_* functions."""
    lib.crispembed_vit_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_vit_init.restype = ctypes.c_void_p

    lib.crispembed_vit_dim.argtypes = [ctypes.c_void_p]
    lib.crispembed_vit_dim.restype = ctypes.c_int

    lib.crispembed_vit_encode_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_vit_encode_file.restype = ctypes.POINTER(ctypes.c_float)

    lib.crispembed_vit_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_vit_free.restype = None


class CrispVit:
    """Standalone ViT image embedding (SigLIP, CLIP).

    Loads a GGUF ViT model and encodes image files to embedding vectors.
    Handles resize and normalization internally using the model's stored
    image_mean / image_std metadata.

    Usage::

        vit = CrispVit("siglip-base.gguf")
        emb = vit.encode_file("photo.jpg")
        # np.ndarray of shape (vit.dim,)
    """

    def __init__(self, model_path: str, n_threads: int = 0, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_vit_signatures(self._lib)
        self._ctx = self._lib.crispembed_vit_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load ViT model: {model_path}")

    @property
    def dim(self) -> int:
        """Embedding dimension of this ViT model."""
        return self._lib.crispembed_vit_dim(self._ctx)

    def encode_file(self, image_path: str) -> np.ndarray:
        """Encode an image file to an embedding vector.

        Loads the image from disk (JPG/PNG/BMP), resizes it to the model's
        expected resolution, normalizes with per-channel mean/std, runs the
        full ViT forward pass, and returns the resulting embedding.

        Args:
            image_path: Path to the image file.

        Returns:
            np.ndarray of shape ``(dim,)``.  Empty array on failure.
        """
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_vit_encode_file(
            self._ctx, image_path.encode("utf-8"), ctypes.byref(out_dim))
        if not ptr or out_dim.value <= 0:
            return np.array([], dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_vit_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# CrispClipText  - CLIP text encoding
# ---------------------------------------------------------------------------

def _setup_clip_text_signatures(lib):
    """Register ctypes signatures for crispembed_clip_text_* functions."""
    lib.crispembed_clip_text_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_clip_text_init.restype = ctypes.c_void_p

    lib.crispembed_clip_text_dim.argtypes = [ctypes.c_void_p]
    lib.crispembed_clip_text_dim.restype = ctypes.c_int

    lib.crispembed_clip_text_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_clip_text_encode.restype = ctypes.POINTER(ctypes.c_float)

    lib.crispembed_clip_text_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_clip_text_free.restype = None


class CrispClipText:
    """CLIP text encoder for cross-modal text-image retrieval.

    Loads a CLIP text GGUF and encodes text strings to embedding vectors
    in the same space as CLIP vision embeddings. BPE tokenizer is embedded
    in the GGUF file.

    Usage::

        enc = CrispClipText("clip-text-base.gguf")
        emb = enc.encode("a photo of a cat")
        # np.ndarray of shape (512,), L2-normalized
    """

    def __init__(self, model_path: str, n_threads: int = 0, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_clip_text_signatures(self._lib)
        self._ctx = self._lib.crispembed_clip_text_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load CLIP text model: {model_path}")

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return self._lib.crispembed_clip_text_dim(self._ctx)

    def encode(self, text: str) -> np.ndarray:
        """Encode text to a CLIP embedding vector.

        Args:
            text: Input text string.

        Returns:
            np.ndarray of shape ``(dim,)``, L2-normalized. Empty on failure.
        """
        out_dim = ctypes.c_int(0)
        ptr = self._lib.crispembed_clip_text_encode(
            self._ctx, text.encode("utf-8"), ctypes.byref(out_dim))
        if not ptr or out_dim.value <= 0:
            return np.array([], dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_dim.value,)).copy()

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_clip_text_free(self._ctx)
            self._ctx = None


def _setup_ocr_model_signatures(lib):
    lib.crispembed_ocr_model_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_ocr_model_init.restype = ctypes.c_void_p

    lib.crispembed_ocr_model_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_ocr_model_free.restype = None

    lib.crispembed_ocr_model_recognize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_ocr_model_recognize.restype = ctypes.c_char_p

    lib.crispembed_ocr_model_recognize_gray.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_ocr_model_recognize_gray.restype = ctypes.c_char_p

    lib.crispembed_ocr_model_confidences.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_ocr_model_confidences.restype = ctypes.POINTER(ctypes.c_float)

    lib.crispembed_ocr_model_mean_confidence.argtypes = [ctypes.c_void_p]
    lib.crispembed_ocr_model_mean_confidence.restype = ctypes.c_float

    lib.crispembed_ocr_model_set_max_tokens.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.crispembed_ocr_model_set_max_tokens.restype = None
    lib.crispembed_ocr_model_get_max_tokens.argtypes = [ctypes.c_void_p]
    lib.crispembed_ocr_model_get_max_tokens.restype = ctypes.c_int

    # Optional: older shared libraries predate the prompt setter.
    if hasattr(lib, "crispembed_ocr_model_set_prompt"):
        lib.crispembed_ocr_model_set_prompt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.crispembed_ocr_model_set_prompt.restype = ctypes.c_int


    if hasattr(lib, "crispembed_ocr_model_set_generation_params"):
        lib.crispembed_ocr_model_set_generation_params.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int]
        lib.crispembed_ocr_model_set_generation_params.restype = ctypes.c_int
        lib.crispembed_ocr_model_get_generation_params.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
        lib.crispembed_ocr_model_get_generation_params.restype = ctypes.c_int


class CrispOcrModel:
    """Math/document OCR  - recognizes LaTeX or text from images.

    Supports pix2tex (printed math), PP-FormulaNet (printed math),
    PP-FormulaNet-L (printed math, best), Texo-Distill (printed math, small),
    HMER (handwritten math), BTTR (handwritten math), PosFormer (handwritten),
    MixTex (Chinese+English LaTeX), PARSeq (scene text),
    Qwen2.5-VL (VLM, German docs), Qwen3-VL-2B (VLM, DeepStack),
    TeleOCR (CRISPEMBED_TELEOCR=1 and CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1, non-commercial;
    explicit local GGUF),
    InternVL2.5/2-1B (VLM, EN+DE),
    GLM-OCR (VLM, 8 langs, OmniDocBench #1).
    Experimental Qwen3.5/LightOnOCR-3-0.8B requires CRISPEMBED_QWEN35_OCR=1.
    Experimental OvisOCR2 format2 requires that gate plus
    CRISPEMBED_OVISOCR2_FRONTEND=1 and CRISPEMBED_OVISOCR2_INFERENCE=1,
    an explicit local GGUF path, and the pinned built-in prompt.
    Auto-detects architecture from GGUF metadata.

    Usage::

        # Math formula OCR
        ocr = CrispOcrModel("ppformulanet-l-q8_0.gguf")
        latex = ocr.recognize("formula.png")
        # "\\frac{a}{b}"

        # Document OCR (VLM)
        ocr = CrispOcrModel("internvl2.5-2b-q4_k.gguf")
        text = ocr.recognize("document.png")
    """

    def __init__(self, model_path: str, n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_ocr_model_signatures(self._lib)
        self._ctx = self._lib.crispembed_ocr_model_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load OCR model: {model_path}")

    def set_max_tokens(self, max_tokens: int) -> None:
        """Cap the number of tokens a VLM OCR engine generates (no-op for
        formula/line recognizers)."""
        self._lib.crispembed_ocr_model_set_max_tokens(self._ctx, int(max_tokens))

    def get_max_tokens(self) -> int:
        """Return the active VLM generation cap (0 for non-generative engines)."""
        return int(self._lib.crispembed_ocr_model_get_max_tokens(self._ctx))

    def set_prompt(self, prompt: Optional[str]) -> bool:
        """Set the instruction sent to a prompt-following VLM engine.

        Supported: Qwen2-VL / Qwen2.5-VL / Qwen3-VL (incl. PaddleOCR-VL,
        olmOCR), TeleOCR, InternVL2, LFM2-VL, Granite-Vision, Qwen3.5 OCR. ``None`` or ``""``
        restores the engine's default prompt.

        Returns:
            True when the prompt was applied, False when the loaded engine runs
            a fixed task prompt (formula/line recognizers, GOT, GLM-OCR, ...).
        """
        if not hasattr(self._lib, "crispembed_ocr_model_set_prompt"):
            raise RuntimeError("this libcrispembed build predates crispembed_ocr_model_set_prompt")
        arg = prompt.encode("utf-8") if prompt else None
        return bool(self._lib.crispembed_ocr_model_set_prompt(self._ctx, arg))

    def set_generation_params(self, *, repetition_penalty: float = 1.05,
                              presence_penalty: float = 0.0, frequency_penalty: float = 0.0,
                              no_repeat_ngram: int = 0) -> bool:
        """Set TeleOCR logit penalties; False for unsupported models/invalid values.

        Repetition applies to prompt and output tokens; presence/frequency
        apply to output tokens only. These settings persist until changed.
        """
        if not hasattr(self._lib, "crispembed_ocr_model_set_generation_params"):
            raise RuntimeError("this native library predates TeleOCR generation controls")
        return bool(self._lib.crispembed_ocr_model_set_generation_params(
            self._ctx, repetition_penalty, presence_penalty, frequency_penalty, no_repeat_ngram))

    def get_generation_params(self):
        """Return TeleOCR generation controls, or None for unsupported engines."""
        if not hasattr(self._lib, "crispembed_ocr_model_get_generation_params"):
            return None
        repetition, presence, frequency, ngram = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_int()
        if not self._lib.crispembed_ocr_model_get_generation_params(
                self._ctx, ctypes.byref(repetition), ctypes.byref(presence),
                ctypes.byref(frequency), ctypes.byref(ngram)):
            return None
        return {"repetition_penalty": repetition.value, "presence_penalty": presence.value,
                "frequency_penalty": frequency.value, "no_repeat_ngram": ngram.value}

    def recognize(self, image) -> str:
        """Recognize LaTeX from an image.

        Args:
            image: File path (str/Path), PIL.Image, or numpy array (H, W, C) uint8.

        Returns:
            Recognized LaTeX string.
        """
        if isinstance(image, (str, Path)):
            from PIL import Image
            image = np.array(Image.open(str(image)).convert("RGB"))
        elif hasattr(image, 'convert'):  # PIL Image
            image = np.array(image.convert("RGB"))
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        h, w = arr.shape[:2]
        ch = arr.shape[2] if arr.ndim == 3 else 1
        out_len = ctypes.c_int(0)
        result = self._lib.crispembed_ocr_model_recognize(
            self._ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(ch),
            ctypes.byref(out_len),
        )
        return result.decode("utf-8") if result else ""

    def recognize_gray(self, pixels: np.ndarray) -> str:
        """Recognize LaTeX from a float32 grayscale image.

        Args:
            pixels: numpy array (H, W) with values in [0, 1].

        Returns:
            Recognized LaTeX string.
        """
        arr = np.ascontiguousarray(pixels, dtype=np.float32)
        h, w = arr.shape[:2]
        out_len = ctypes.c_int(0)
        result = self._lib.crispembed_ocr_model_recognize_gray(
            self._ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(w), ctypes.c_int(h),
            ctypes.byref(out_len),
        )
        return result.decode("utf-8") if result else ""

    def confidences(self) -> np.ndarray:
        """Per-token confidence scores from the most recent recognize call.

        Returns:
            numpy float32 array of per-token confidence scores, shape (n_tokens,).
            Returns an empty array if the engine does not produce token scores.
        """
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_ocr_model_confidences(self._ctx, ctypes.byref(n))
        if not ptr or n.value == 0:
            return np.array([], dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(n.value,)).copy()

    @property
    def mean_confidence(self) -> float:
        """Mean token confidence from the most recent recognize call.

        Returns:
            Float in [0, 1], or 0.0 if no recognition has been performed yet.
        """
        return float(self._lib.crispembed_ocr_model_mean_confidence(self._ctx))

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_ocr_model_free(self._ctx)
            self._ctx = None


class CrispMathOcr(CrispOcrModel):
    """Deprecated alias for :class:`CrispOcrModel`.

    The dispatcher now handles general text/document OCR in addition to math,
    so it was renamed. This subclass is kept for backward compatibility.
    """

    def __init__(self, *args, **kwargs):
        import warnings
        warnings.warn(
            "CrispMathOcr is deprecated; use CrispOcrModel instead.",
            DeprecationWarning, stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class _LayoutRegion(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("label", ctypes.c_int),
        ("label_name", ctypes.c_char_p),
    ]


def _setup_layout_signatures(lib):
    lib.crispembed_layout_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_layout_init.restype = ctypes.c_void_p

    lib.crispembed_layout_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_layout_free.restype = None

    lib.crispembed_layout_detect.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_layout_detect.restype = ctypes.POINTER(_LayoutRegion)


class CrispLayout:
    """Document layout detection via RT-DETRv2.

    Detects 17 region classes: text, title, table, figure, formula, caption,
    section_header, list_item, footnote, page_header, page_footer, code,
    document_index, checkbox_selected, checkbox_unselected, form, key_value_region.

    Usage::

        layout = CrispLayout("rt-detrv2-layout-q8_0.gguf")
        regions = layout.detect("page.png")
        for r in regions:
            print(f"{r['label']} ({r['score']:.2f}): [{r['x1']:.0f},{r['y1']:.0f},{r['x2']:.0f},{r['y2']:.0f}]")
    """

    def __init__(self, model_path: str, n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_layout_signatures(self._lib)
        self._ctx = self._lib.crispembed_layout_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load layout model: {model_path}")

    def detect(self, image_path: str, threshold: float = 0.3) -> list:
        """Detect layout regions in an image file.

        Args:
            image_path: Path to image file (JPG/PNG).
            threshold: Minimum confidence score (default 0.3).

        Returns:
            List of dicts with keys: label, score, x1, y1, x2, y2.
        """
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_layout_detect(
            self._ctx, str(image_path).encode("utf-8"),
            ctypes.c_float(threshold), ctypes.byref(n))
        results = []
        for i in range(n.value):
            r = ptr[i]
            results.append({
                "label": r.label_name.decode("utf-8") if r.label_name else "",
                "score": r.score,
                "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2,
            })
        return results

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_layout_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# General OCR Pipeline (text detection + recognition)
# ---------------------------------------------------------------------------

class _CrispOcrResult(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("w", ctypes.c_float),
        ("h", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("text", ctypes.c_char_p),
        ("text_len", ctypes.c_int),
        ("orientation_corrected", ctypes.c_int),
        ("orientation_angle", ctypes.c_int),
        ("orientation_confidence", ctypes.c_float),
    ]


def _setup_ocr_pipeline_signatures(lib):
    lib.crispembed_ocr_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_ocr_init.restype = ctypes.c_void_p

    lib.crispembed_ocr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_ocr_free.restype = None

    lib.crispembed_ocr.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_ocr.restype = ctypes.POINTER(_CrispOcrResult)

    lib.crispembed_ocr_recognize.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_ocr_recognize.restype = ctypes.c_char_p


class CrispOcrPipeline:
    """General OCR pipeline  - text detection (DBNet) + recognition (TrOCR).

    Detects text regions in a document image, then recognizes each crop.

    Usage::

        ocr = CrispOcrPipeline("dbnet-det", "trocr-printed")
        results = ocr.run("document.png")
        for r in results:
            print(f"[{r['confidence']:.2f}] ({r['x']:.0f},{r['y']:.0f}) \"{r['text']}\"")
    """

    def __init__(self, det_model: str, rec_model: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_ocr_pipeline_signatures(self._lib)
        self._ctx = self._lib.crispembed_ocr_init(
            det_model.encode("utf-8"), rec_model.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load OCR pipeline: {det_model} + {rec_model}")

    def run(self, image_path: str) -> list:
        """Detect and recognize text in an image.

        Args:
            image_path: Path to image file (JPG/PNG).

        Returns:
            List of dicts with keys: text, x, y, w, h, confidence.
        """
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_ocr(
            self._ctx, str(image_path).encode("utf-8"), ctypes.byref(n))
        results = []
        for i in range(n.value):
            r = ptr[i]
            results.append({
                "text": r.text.decode("utf-8") if r.text else "",
                "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                "confidence": r.confidence,
            })
        return results

    def recognize(self, image_path: str) -> str:
        """Recognize text from a single image crop (no detection).

        Args:
            image_path: Path to a cropped text region image.

        Returns:
            Recognized text string.
        """
        out_len = ctypes.c_int(0)
        result = self._lib.crispembed_ocr_recognize(
            self._ctx, str(image_path).encode("utf-8"), ctypes.byref(out_len))
        return result.decode("utf-8") if result else ""

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_ocr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Surya Text Detection (EfficientViT segformer, 91 languages)
# ---------------------------------------------------------------------------

class _TextDetResult(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float),
        ("y0", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("confidence", ctypes.c_float),
    ]


def _setup_text_det_signatures(lib):
    lib.crispembed_text_det_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_text_det_init.restype = ctypes.c_void_p

    lib.crispembed_text_det_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_text_det_free.restype = None

    lib.crispembed_text_det.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_text_det.restype = ctypes.POINTER(_TextDetResult)

    lib.crispembed_text_det_heatmap.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_text_det_heatmap.restype = ctypes.POINTER(ctypes.c_float)


class CrispTextDetect:
    """Surya text line detection (EfficientViT segformer, 91 languages).

    Segmentation-based text line detection. Returns bounding boxes with
    confidence scores.

    Usage::

        det = CrispTextDetect("surya-det-f16.gguf")
        boxes = det.detect("page.png")
        for b in boxes:
            print(f"({b['x0']:.0f},{b['y0']:.0f})-({b['x1']:.0f},{b['y1']:.0f}) conf={b['confidence']:.3f}")
    """

    def __init__(self, model_path: str, n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_text_det_signatures(self._lib)
        self._ctx = self._lib.crispembed_text_det_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load text detection model: {model_path}")

    def detect(self, image, text_threshold: float = 0.6,
               low_threshold: float = 0.35) -> list:
        """Detect text lines in an image.

        Args:
            image: File path (str/Path), PIL.Image, or numpy array (H, W, C) uint8.
            text_threshold: Confidence threshold for text regions (default 0.6).
            low_threshold: Binary threshold for connected components (default 0.35).

        Returns:
            List of dicts with keys: x0, y0, x1, y1, confidence.
        """
        if isinstance(image, (str, Path)):
            from PIL import Image
            image = np.array(Image.open(str(image)).convert("RGB"))
        elif hasattr(image, 'convert'):
            image = np.array(image.convert("RGB"))
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        h, w = arr.shape[:2]
        ch = arr.shape[2] if arr.ndim == 3 else 1
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_text_det(
            self._ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(ch),
            ctypes.c_float(text_threshold), ctypes.c_float(low_threshold),
            ctypes.byref(n))
        results = []
        for i in range(n.value):
            r = ptr[i]
            results.append({
                "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1,
                "confidence": r.confidence,
            })
        return results

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_text_det_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Named Entity Recognition (GLiNER zero-shot NER)
# ---------------------------------------------------------------------------

class _NEREntity(ctypes.Structure):
    _fields_ = [
        ("start_char", ctypes.c_int),
        ("end_char", ctypes.c_int),
        ("text", ctypes.c_char_p),
        ("label", ctypes.c_char_p),
        ("score", ctypes.c_float),
    ]


def _setup_ner_signatures(lib):
    lib.crispembed_ner_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_ner_init.restype = ctypes.c_void_p

    lib.crispembed_ner_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_ner_free.restype = None

    lib.crispembed_ner_extract.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.POINTER(_NEREntity)),
    ]
    lib.crispembed_ner_extract.restype = ctypes.c_int


class CrispNER:
    """Zero-shot Named Entity Recognition via GLiNER.

    Detects arbitrary entity types specified at inference time  - no
    retraining needed. Uses an LFM2.5 bidirectional backbone with a
    GLiNER span-matching head.

    Usage::

        ner = CrispNER("gliner-lfm-f32.gguf")
        entities = ner.extract(
            "Maria Schmidt arbeitet bei Siemens in München",
            labels=["person", "organization", "location"],
        )
        for e in entities:
            print(f"{e['text']} => {e['label']} ({e['score']:.2f})")
    """

    def __init__(self, model_path: str, n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_ner_signatures(self._lib)
        self._ctx = self._lib.crispembed_ner_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load NER model: {model_path}")

    def extract(self, text: str, labels: list, threshold: float = 0.5) -> list:
        """Extract named entities from text.

        Args:
            text: Input text string.
            labels: List of entity type strings (e.g. ["person", "org"]).
            threshold: Minimum confidence (0.0-1.0, default 0.5).

        Returns:
            List of dicts: [{"text", "label", "start", "end", "score"}, ...]
        """
        # Build C array of label strings
        label_bytes = [l.encode("utf-8") for l in labels]
        label_arr = (ctypes.c_char_p * len(labels))(*label_bytes)

        entities_ptr = ctypes.POINTER(_NEREntity)()
        n = self._lib.crispembed_ner_extract(
            self._ctx,
            text.encode("utf-8"),
            label_arr, len(labels),
            ctypes.c_float(threshold),
            ctypes.byref(entities_ptr),
        )

        results = []
        for i in range(n):
            e = entities_ptr[i]
            results.append({
                "text": e.text.decode("utf-8") if e.text else "",
                "label": e.label.decode("utf-8") if e.label else "",
                "start": e.start_char,
                "end": e.end_char,
                "score": float(e.score),
            })
        return results

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_ner_free(self._ctx)
            self._ctx = None


# ── Text LID -- Language Identification ───────────────────────────────

def _setup_lid_signatures(lib):
    lib.text_lid_init_from_file.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.text_lid_init_from_file.restype = ctypes.c_void_p

    lib.text_lid_free.argtypes = [ctypes.c_void_p]
    lib.text_lid_free.restype = None

    lib.text_lid_predict.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)
    ]
    lib.text_lid_predict.restype = ctypes.c_char_p

    lib.text_lid_n_labels.argtypes = [ctypes.c_void_p]
    lib.text_lid_n_labels.restype = ctypes.c_int


class CrispTextLID:
    """Text-based language identification (CLD3 / GlotLID).

    Usage::

        lid = CrispTextLID("cld3-f16.gguf")
        lang, conf = lid.predict("Hallo Welt")
        # lang="de", conf=0.99
    """

    def __init__(self, model_path: str, n_threads: int = 1, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_lid_signatures(self._lib)
        self._ctx = self._lib.text_lid_init_from_file(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load LID model: {model_path}")

    @property
    def n_labels(self) -> int:
        return self._lib.text_lid_n_labels(self._ctx)

    def predict(self, text: str) -> tuple:
        """Predict language. Returns (iso_code, confidence)."""
        conf = ctypes.c_float(0.0)
        lang = self._lib.text_lid_predict(
            self._ctx, text.encode("utf-8"), ctypes.byref(conf))
        return (lang.decode("utf-8") if lang else "", float(conf.value))

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.text_lid_free(self._ctx)
            self._ctx = None


# ── Truecaser -- BiLSTM character-level truecasing ────────────────────

def _setup_truecase_signatures(lib):
    lib.truecaser_lstm_init.argtypes = [ctypes.c_char_p]
    lib.truecaser_lstm_init.restype = ctypes.c_void_p

    lib.truecaser_lstm_free.argtypes = [ctypes.c_void_p]
    lib.truecaser_lstm_free.restype = None

    lib.truecaser_lstm_process.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.truecaser_lstm_process.restype = ctypes.c_char_p


class CrispTruecaser:
    """BiLSTM character-level truecaser.

    Usage::

        tc = CrispTruecaser("truecaser-lstm.gguf")
        text = tc.process("die bundesregierung hat beschlossen")
        # "Die Bundesregierung hat beschlossen"
    """

    def __init__(self, model_path: str, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_truecase_signatures(self._lib)
        self._ctx = self._lib.truecaser_lstm_init(model_path.encode("utf-8"))
        if not self._ctx:
            raise RuntimeError(f"Failed to load truecaser: {model_path}")

    def process(self, text: str) -> str:
        """Apply truecasing. Returns truecased text."""
        result = self._lib.truecaser_lstm_process(
            self._ctx, text.encode("utf-8"))
        if result:
            out = result.decode("utf-8")
            # truecaser_lstm_process returns malloc'd string -- but Python
            # ctypes c_char_p auto-copies, so the C string is leaked.
            # This is a known limitation; use the C API directly for
            # tight memory control.
            return out
        return text

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.truecaser_lstm_free(self._ctx)
            self._ctx = None


# ── LiLT  - Language-independent Layout Transformer ──────────────────

class _LiLTToken(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_int),
        ("label_id", ctypes.c_int),
        ("label", ctypes.c_char_p),
        ("score", ctypes.c_float),
    ]


def _setup_lilt_signatures(lib):
    lib.crispembed_lilt_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_lilt_init.restype = ctypes.c_void_p

    lib.crispembed_lilt_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_lilt_free.restype = None

    lib.crispembed_lilt_classify.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_lilt_classify.restype = ctypes.POINTER(_LiLTToken)

    lib.crispembed_lilt_num_labels.argtypes = [ctypes.c_void_p]
    lib.crispembed_lilt_num_labels.restype = ctypes.c_int

    lib.crispembed_lilt_label_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.crispembed_lilt_label_name.restype = ctypes.c_char_p


class CrispLiLT:
    """LiLT  - Language-independent Layout Transformer for document understanding.

    Dual-stream encoder (RoBERTa text + layout transformer with BiACM)
    for token classification. Supports form understanding (FUNSD) with
    question/answer/header labeling.

    Usage::

        lilt = CrispLiLT("lilt-funsd-f32.gguf")
        tokens = lilt.classify(
            input_ids=[0, 10566, 35, 2],
            bbox=[[0,0,0,0], [10,50,90,80], [90,50,110,80], [0,0,0,0]],
        )
        for t in tokens:
            print(f"token={t['token_id']} label={t['label']} score={t['score']:.2f}")
    """

    def __init__(self, model_path: str, n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_lilt_signatures(self._lib)
        self._ctx = self._lib.crispembed_lilt_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load LiLT model: {model_path}")

    @property
    def num_labels(self) -> int:
        return self._lib.crispembed_lilt_num_labels(self._ctx)

    def label_name(self, label_id: int) -> str:
        r = self._lib.crispembed_lilt_label_name(self._ctx, label_id)
        return r.decode("utf-8") if r else ""

    def classify(self, input_ids: list, bbox: list) -> list:
        """Run token classification.

        Args:
            input_ids: List of int token IDs (including BOS/EOS).
            bbox: List of [x0, y0, x1, y1] per token (in [0, 1000] range).

        Returns:
            List of dicts: [{"token_id", "label_id", "label", "score"}, ...]
        """
        T = len(input_ids)
        ids_arr = (ctypes.c_int32 * T)(*input_ids)
        bbox_flat = []
        for b in bbox:
            bbox_flat.extend(b[:4] if len(b) >= 4 else b + [0] * (4 - len(b)))
        bbox_arr = (ctypes.c_int32 * (T * 4))(*bbox_flat)

        out_n = ctypes.c_int(0)
        result_ptr = self._lib.crispembed_lilt_classify(
            self._ctx, ids_arr, bbox_arr, T, ctypes.byref(out_n))

        results = []
        for i in range(out_n.value):
            t = result_ptr[i]
            results.append({
                "token_id": t.token_id,
                "label_id": t.label_id,
                "label": t.label.decode("utf-8") if t.label else "",
                "score": float(t.score),
            })
        return results

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_lilt_free(self._ctx)
            self._ctx = None


# ── Key Information Extraction (KIE) ─────────────────────────────────

class _KIEField(ctypes.Structure):
    _fields_ = [
        ("label", ctypes.c_char_p),
        ("value", ctypes.c_char_p),
        ("score", ctypes.c_float),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("w", ctypes.c_float),
        ("h", ctypes.c_float),
    ]


class _KIEResult(ctypes.Structure):
    _fields_ = [
        ("fields", ctypes.POINTER(_KIEField)),
        ("n_fields", ctypes.c_int),
        ("ocr_text", ctypes.c_char_p),
        ("ocr_confidence", ctypes.c_float),
        ("n_ocr_regions", ctypes.c_int),
    ]


def _setup_kie_signatures(lib):
    lib.crispembed_kie_init.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int
    ]
    lib.crispembed_kie_init.restype = ctypes.c_void_p

    lib.crispembed_kie_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_kie_free.restype = None

    lib.crispembed_kie_extract.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
        ctypes.c_float,
    ]
    lib.crispembed_kie_extract.restype = _KIEResult


class CrispKIE:
    """Key Information Extraction  - OCR + NER pipeline.

    Chains text detection + recognition with GLiNER zero-shot NER to
    extract structured key-value fields from document images (receipts,
    invoices, forms, business cards).

    Usage::

        kie = CrispKIE(
            ocr_det_model="dbnet-det-f16.gguf",
            ocr_rec_model="trocr-printed-f16.gguf",
            ner_model="gliner-lfm-f32.gguf",
        )
        result = kie.extract("receipt.png", labels=["total", "date", "vendor"])
        for f in result["fields"]:
            print(f"{f['label']} = {f['value']} ({f['score']:.2f})")
    """

    def __init__(self, ocr_det_model: str, ocr_rec_model: str, ner_model: str,
                 n_threads: int = 4, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_kie_signatures(self._lib)
        self._ctx = self._lib.crispembed_kie_init(
            ocr_det_model.encode("utf-8"),
            ocr_rec_model.encode("utf-8"),
            ner_model.encode("utf-8"),
            n_threads)
        if not self._ctx:
            raise RuntimeError("Failed to init KIE pipeline")

    def extract(self, image_path: str, labels: list,
                threshold: float = 0.5) -> dict:
        """Extract structured fields from a document image.

        Args:
            image_path: Path to document image (JPG/PNG/BMP).
            labels: List of field names (e.g. ["total", "date", "vendor"]).
            threshold: Minimum NER confidence (0.0-1.0, default 0.5).

        Returns:
            Dict with keys: "fields" (list of dicts), "ocr_text",
            "ocr_confidence", "n_ocr_regions".
        """
        label_bytes = [l.encode("utf-8") for l in labels]
        label_arr = (ctypes.c_char_p * len(labels))(*label_bytes)

        res = self._lib.crispembed_kie_extract(
            self._ctx,
            image_path.encode("utf-8"),
            label_arr, len(labels),
            ctypes.c_float(threshold),
        )

        fields = []
        for i in range(res.n_fields):
            f = res.fields[i]
            fields.append({
                "label": f.label.decode("utf-8") if f.label else "",
                "value": f.value.decode("utf-8") if f.value else "",
                "score": float(f.score),
                "bbox": [float(f.x), float(f.y), float(f.w), float(f.h)],
            })

        return {
            "fields": fields,
            "ocr_text": res.ocr_text.decode("utf-8") if res.ocr_text else "",
            "ocr_confidence": float(res.ocr_confidence),
            "n_ocr_regions": res.n_ocr_regions,
        }

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_kie_free(self._ctx)
            self._ctx = None


# ── Scan cleanup ─────────────────────────────────────────────────────

class _ScanCleanupParams(ctypes.Structure):
    _fields_ = [
        ("deskew", ctypes.c_int),
        ("crop_borders", ctypes.c_int),
        ("whiten_background", ctypes.c_int),
        ("binarize", ctypes.c_int),
        ("binarize_method", ctypes.c_int),
        ("sauvola_k", ctypes.c_float),
        ("sauvola_window", ctypes.c_int),
        ("morph_kernel", ctypes.c_int),
        ("border_threshold", ctypes.c_float),
        ("deskew_max_angle", ctypes.c_float),
        ("despeckle", ctypes.c_int),
        ("despeckle_thresh", ctypes.c_float),
        ("blackfilter", ctypes.c_int),
        ("blackfilter_thresh", ctypes.c_float),
        ("deskew_consensus", ctypes.c_int),
    ]


def _setup_scan_cleanup_signatures(lib):
    lib.crispembed_scan_cleanup_defaults.argtypes = []
    lib.crispembed_scan_cleanup_defaults.restype = _ScanCleanupParams

    lib.crispembed_scan_cleanup_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_scan_cleanup_init.restype = ctypes.c_void_p

    lib.crispembed_scan_cleanup_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_scan_cleanup_free.restype = None

    lib.crispembed_scan_cleanup_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _ScanCleanupParams,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_scan_cleanup_process.restype = ctypes.c_int

    lib.crispembed_scan_cleanup_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_scan_cleanup_free_image.restype = None

    lib.crispembed_scan_cleanup_detect_page_split.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.crispembed_scan_cleanup_detect_page_split.restype = ctypes.c_int

    lib.crispembed_scan_cleanup_content_bbox.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_scan_cleanup_content_bbox.restype = ctypes.c_int


class CrispScanCleanup:
    """Document scan preprocessing (deskew, crop, whiten, binarize).

    No model needed  - pure classical image processing.

    Usage::

        cleanup = CrispScanCleanup()
        cleaned = cleanup.process("scan.png")  # returns numpy uint8 RGB array
        # Or with PIL:
        cleaned = cleanup.process(pil_image)
    """

    def __init__(self, model_path: str = None, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        mp = os.fspath(model_path) if model_path else None
        if isinstance(mp, str):
            mp = mp.encode("utf-8")
        if mp is not None and b"\0" in mp:
            raise ValueError("model_path must not contain NUL bytes")
        self._lib = _load_library(lib_path)
        _setup_scan_cleanup_signatures(self._lib)
        self._ctx = self._lib.crispembed_scan_cleanup_init(mp, n_threads)
        if not self._ctx:
            raise RuntimeError("Failed to init scan cleanup")

    def process(self, image, deskew=True, crop_borders=True,
                whiten_background=True, binarize=False,
                binarize_method=0, sauvola_k=0.2, sauvola_window=25,
                morph_kernel=51, border_threshold=0.15,
                deskew_max_angle=15.0, despeckle=True, despeckle_thresh=0.25,
                blackfilter=True, blackfilter_thresh=0.20,
                deskew_consensus=True):
        """Process a scan image.

        Args:
            image: file path (str/Path), PIL Image, or numpy grayscale/RGB/RGBA
                   array. Array values are converted to uint8 in logical order.
            deskew: correct skew angle (default True).
            crop_borders: remove dark scanner borders (default True).
            whiten_background: flatten uneven lighting (default True).
            binarize: adaptive thresholding (default False).
            binarize_method: 0 = Otsu, 1 = Sauvola.

        Returns:
            numpy uint8 array (H, W, 3)  - cleaned RGB image.
        """
        pixels, w, h, ch = self._load_px(image)
        px_ptr = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        params = self._lib.crispembed_scan_cleanup_defaults()
        params.deskew = int(deskew)
        params.crop_borders = int(crop_borders)
        params.whiten_background = int(whiten_background)
        params.binarize = int(binarize)
        params.binarize_method = binarize_method
        params.sauvola_k = sauvola_k
        params.sauvola_window = sauvola_window
        params.morph_kernel = morph_kernel
        params.border_threshold = border_threshold
        params.deskew_max_angle = deskew_max_angle
        params.despeckle = int(despeckle)
        params.despeckle_thresh = despeckle_thresh
        params.blackfilter = int(blackfilter)
        params.blackfilter_thresh = blackfilter_thresh
        params.deskew_consensus = int(deskew_consensus)

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)

        try:
            rc = self._lib.crispembed_scan_cleanup_process(
                self._ctx, px_ptr, w, h, ch, params,
                ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("Scan cleanup failed")
            ow, oh = out_w.value, out_h.value
            count = int(ow) * int(oh) * 3
            int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
            if ow <= 0 or oh <= 0 or count > int_max:
                raise RuntimeError("Scan cleanup returned invalid output dimensions")
            buf = np.ctypeslib.as_array(out_ptr, shape=(count,)).copy()
            return buf.reshape(oh, ow, 3)
        finally:
            if out_ptr:
                self._lib.crispembed_scan_cleanup_free_image(out_ptr)

    @staticmethod
    def _load_px(image):
        if isinstance(image, (str, os.PathLike)):
            from PIL import Image
            with Image.open(image) as opened:
                img = np.array(opened.convert("RGB"))
        elif hasattr(image, "convert"):
            img = np.array(image.convert("RGB"))
        else:
            img = np.asarray(image)
        if img.ndim == 2:
            h, w = img.shape
            ch = 1
        elif img.ndim == 3 and img.shape[2] in (1, 3, 4):
            h, w, ch = img.shape
        else:
            raise ValueError("expected a grayscale, RGB or RGBA image")
        int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
        if w <= 0 or h <= 0 or int(w) * int(h) * max(ch, 3) > int_max:
            raise ValueError("image dimensions exceed the native image size range")
        pixels = img.flatten().astype(np.uint8)
        return pixels, w, h, ch

    def detect_page_split(self, image):
        """Detect a two-up (double-page) book spread.

        Returns the gutter column to split at, or None for a single page.
        """
        pixels, w, h, ch = self._load_px(image)
        px = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        sx = self._lib.crispembed_scan_cleanup_detect_page_split(px, w, h, ch)
        return None if sx < 0 else int(sx)

    def content_bbox(self, image):
        """Detect the printed content bounding box (trims blank margins).

        Returns (x0, y0, x1, y1) with x1/y1 exclusive, or None for a blank page.
        """
        pixels, w, h, ch = self._load_px(image)
        px = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        x0, y0, x1, y1 = (ctypes.c_int(0) for _ in range(4))
        rc = self._lib.crispembed_scan_cleanup_content_bbox(
            px, w, h, ch, ctypes.byref(x0), ctypes.byref(y0), ctypes.byref(x1), ctypes.byref(y1))
        return None if rc != 0 else (x0.value, y0.value, x1.value, y1.value)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_scan_cleanup_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Text Super-Resolution (NAFNet / ESRGAN-style upscaler)
# ---------------------------------------------------------------------------

def _setup_text_sr_signatures(lib):
    lib.crispembed_text_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_text_sr_init.restype = ctypes.c_void_p

    lib.crispembed_text_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_text_sr_free.restype = None

    lib.crispembed_text_sr_upscale_factor.argtypes = [ctypes.c_void_p]
    lib.crispembed_text_sr_upscale_factor.restype = ctypes.c_int

    lib.crispembed_text_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_text_sr_process.restype = ctypes.c_int

    lib.crispembed_text_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_text_sr_free_image.restype = None


class CrispTextSr:
    """Text super-resolution  - upscale low-resolution document images.

    Usage::

        sr = CrispTextSr("text-sr.gguf")
        print(sr.upscale_factor)  # e.g. 4
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_text_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_text_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load text SR model: {model_path}")

    @property
    def upscale_factor(self) -> int:
        """Return the upscale factor (e.g. 2, 4) reported by the model."""
        return self._lib.crispembed_text_sr_upscale_factor(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale an image.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, C).
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: tile size for tiled inference (0 = full image).
            tile_overlap: overlap between tiles in pixels.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = np.asarray(pixels, dtype=np.uint8).flatten()
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)

        rc = self._lib.crispembed_text_sr_process(
            self._ctx, px_ptr, width, height,
            tile_size, tile_overlap,
            ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
        )
        if rc != 0 or not out_ptr:
            raise RuntimeError("Text SR processing failed")

        ow, oh = out_w.value, out_h.value
        buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
        self._lib.crispembed_text_sr_free_image(out_ptr)
        return buf.reshape(oh, ow, 3), ow, oh

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_text_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# TBSRN text-line Super-Resolution
# ---------------------------------------------------------------------------

def _setup_tbsrn_sr_signatures(lib):
    lib.crispembed_tbsrn_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_tbsrn_sr_init.restype = ctypes.c_void_p

    lib.crispembed_tbsrn_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_tbsrn_sr_free.restype = None

    lib.crispembed_tbsrn_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_tbsrn_sr_process.restype = ctypes.c_int

    lib.crispembed_tbsrn_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_tbsrn_sr_free_image.restype = None


class CrispTbsrnSr:
    """TBSRN text-line super-resolution (PaddleOCR Telescope, 1.1M params).

    Designed for text-line crops rather than whole images.

    Usage::

        sr = CrispTbsrnSr("tbsrn-telescope.gguf")
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_tbsrn_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_tbsrn_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load TBSRN SR model: {model_path}")

    def process(self, pixels: np.ndarray, width: int, height: int
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale a text-line crop.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, C).
            width: source image width in pixels.
            height: source image height in pixels.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = _restoration_rgb_pixels(pixels, width, height)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)
        try:
            rc = self._lib.crispembed_tbsrn_sr_process(
                self._ctx, px_ptr, width, height,
                ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("TBSRN SR processing failed")
            ow, oh = out_w.value, out_h.value
            if ow <= 0 or oh <= 0:
                raise RuntimeError("TBSRN SR returned invalid output dimensions")
            buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
            return buf.reshape(oh, ow, 3), ow, oh
        finally:
            if out_ptr:
                self._lib.crispembed_tbsrn_sr_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_tbsrn_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# PAN Super-Resolution
# ---------------------------------------------------------------------------

def _setup_pan_sr_signatures(lib):
    lib.crispembed_pan_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_pan_sr_init.restype = ctypes.c_void_p

    lib.crispembed_pan_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_pan_sr_free.restype = None

    lib.crispembed_pan_sr_scale.argtypes = [ctypes.c_void_p]
    lib.crispembed_pan_sr_scale.restype = ctypes.c_int

    lib.crispembed_pan_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_pan_sr_process.restype = ctypes.c_int

    lib.crispembed_pan_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_pan_sr_free_image.restype = None


class CrispPanSr:
    """PAN super-resolution  - upscale low-resolution document images.

    Usage::

        sr = CrispPanSr("pan-sr.gguf")
        print(sr.scale)  # e.g. 4
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_pan_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_pan_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load PAN SR model: {model_path}")

    @property
    def scale(self) -> int:
        """Return the scale factor (e.g. 2, 4) reported by the model."""
        return self._lib.crispembed_pan_sr_scale(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale an image.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, C).
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: tile size for tiled inference (0 = full image).
            tile_overlap: overlap between tiles in pixels.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = np.asarray(pixels, dtype=np.uint8).flatten()
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)

        rc = self._lib.crispembed_pan_sr_process(
            self._ctx, px_ptr, width, height,
            tile_size, tile_overlap,
            ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
        )
        if rc != 0 or not out_ptr:
            raise RuntimeError("PAN SR processing failed")

        ow, oh = out_w.value, out_h.value
        buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
        self._lib.crispembed_pan_sr_free_image(out_ptr)
        return buf.reshape(oh, ow, 3), ow, oh

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_pan_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# SAM 2.1 image segmentation (Meta, Apache-2.0; image mode)
# ---------------------------------------------------------------------------

def _setup_sam2_signatures(lib):
    lib.crispembed_sam2_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_sam2_init.restype = ctypes.c_void_p
    lib.crispembed_sam2_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_sam2_free.restype = None
    for name in ("crispembed_sam2_image_size", "crispembed_sam2_mask_size"):
        getattr(lib, name).argtypes = [ctypes.c_void_p]
        getattr(lib, name).restype = ctypes.c_int
    lib.crispembed_sam2_backend.argtypes = [ctypes.c_void_p]
    lib.crispembed_sam2_backend.restype = ctypes.c_char_p
    lib.crispembed_sam2_set_image.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int]
    lib.crispembed_sam2_set_image.restype = ctypes.c_int
    lib.crispembed_sam2_set_image_f32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.crispembed_sam2_set_image_f32.restype = ctypes.c_int
    lib.crispembed_sam2_predict.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.crispembed_sam2_predict.restype = ctypes.c_int
    lib.crispembed_sam2_process.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_sam2_process.restype = ctypes.c_int
    lib.crispembed_sam2_free_masks.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_sam2_free_masks.restype = None


class CrispSam2:
    """SAM 2.1 image segmentation with point and box prompts (image mode).

    Usage::

        sam = CrispSam2("sam2.1-hiera-tiny-f32.gguf")
        masks, scores = sam.segment(rgb, points=[(888, 884, 1)], box=(453, 288, 1305, 1132))
        # masks: uint8 (n, H, W), 0/255; one mask, or SAM's three alternatives with multimask=True

        sam.set_image(rgb)                         # once per image ...
        logits, scores = sam.predict([(520, 784, 1)])  # ... raw 4 x 256 x 256 logits per prompt set
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_sam2_signatures(self._lib)
        self._ctx = self._lib.crispembed_sam2_init(model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load SAM 2 model: {model_path}")

    @property
    def image_size(self) -> int:
        return self._lib.crispembed_sam2_image_size(self._ctx)

    @property
    def mask_size(self) -> int:
        return self._lib.crispembed_sam2_mask_size(self._ctx)

    @property
    def backend(self) -> str:
        return self._lib.crispembed_sam2_backend(self._ctx).decode("utf-8")

    @staticmethod
    def _rgb(pixels: np.ndarray) -> Tuple[np.ndarray, int, int]:
        array = np.ascontiguousarray(pixels, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("expected an RGB image of shape (H, W, 3)")
        return array, array.shape[1], array.shape[0]

    def segment(self, pixels: np.ndarray, points=(), box=None, multimask: bool = False
                ) -> Tuple[np.ndarray, np.ndarray]:
        """Masks for (x, y, label) points and/or an (x0, y0, x1, y1) box, in image pixels.

        Returns (masks uint8 of shape (n, H, W) with values 0/255, scores float32 of shape (n,)).
        """
        rgb, width, height = self._rgb(pixels)
        pts = np.asarray([(p[0], p[1]) for p in points], dtype=np.float32).reshape(-1)
        labels = np.asarray([int(p[2]) if len(p) > 2 else 1 for p in points], dtype=np.int32)
        box_arr = None if box is None else np.asarray(box, dtype=np.float32)
        if len(labels) == 0 and box_arr is None:
            raise ValueError("give points and/or a box")
        out = ctypes.POINTER(ctypes.c_uint8)()
        scores = (ctypes.c_float * 3)()
        count = ctypes.c_int(0)
        rc = self._lib.crispembed_sam2_process(
            self._ctx, rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), width, height,
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(labels) else None,
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if len(labels) else None, len(labels),
            box_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if box_arr is not None else None,
            1 if multimask else 0, ctypes.byref(out), scores, ctypes.byref(count))
        if rc != 0 or not out:
            raise RuntimeError("SAM 2 segmentation failed")
        n = count.value
        masks = np.ctypeslib.as_array(out, shape=(n * height * width,)).copy().reshape(n, height, width)
        self._lib.crispembed_sam2_free_masks(out)
        return masks, np.array(scores[:n], dtype=np.float32)

    def set_image(self, pixels: np.ndarray) -> None:
        """Encode an RGB image (H, W, 3) once; predict() then runs only the decoder."""
        rgb, width, height = self._rgb(pixels)
        if self._lib.crispembed_sam2_set_image(
                self._ctx, rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), width, height) != 0:
            raise RuntimeError("SAM 2 image encoding failed")
        self._size = (width, height)

    def predict(self, points, in_image_pixels: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Raw decoder output for (x, y, label) points (labels 2/3: box corners, given first).

        Returns (logits float32 (4, mask_size, mask_size), scores float32 (4,)); token 0 is the single
        mask, 1..3 the alternatives.
        """
        if not hasattr(self, "_size"):
            raise RuntimeError("call set_image() first")
        size, m = self.image_size, self.mask_size
        sx, sy = (size / self._size[0], size / self._size[1]) if in_image_pixels else (1.0, 1.0)
        pts = np.asarray([(p[0] * sx, p[1] * sy) for p in points], dtype=np.float32).reshape(-1)
        labels = np.asarray([int(p[2]) for p in points], dtype=np.int32)
        logits = np.zeros(4 * m * m, dtype=np.float32)
        scores = np.zeros(4, dtype=np.float32)
        rc = self._lib.crispembed_sam2_predict(
            self._ctx, pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(labels),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError("SAM 2 prediction failed")
        return logits.reshape(4, m, m), scores

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_sam2_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# HAT Super-Resolution (Hybrid Attention Transformer, CVPR 2023)
# ---------------------------------------------------------------------------

def _setup_hat_sr_signatures(lib):
    lib.crispembed_hat_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_hat_sr_init.restype = ctypes.c_void_p

    lib.crispembed_hat_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_hat_sr_free.restype = None

    lib.crispembed_hat_sr_scale.argtypes = [ctypes.c_void_p]
    lib.crispembed_hat_sr_scale.restype = ctypes.c_int

    lib.crispembed_hat_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_hat_sr_process.restype = ctypes.c_int

    lib.crispembed_hat_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_hat_sr_free_image.restype = None


class CrispHatSr:
    """HAT super-resolution -- upscale low-resolution document images (CVPR 2023 SOTA).

    Usage::

        sr = CrispHatSr("hat-sr-x4-f16.gguf")
        print(sr.scale)  # e.g. 4
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_hat_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_hat_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load HAT SR model: {model_path}")

    @property
    def scale(self) -> int:
        """Return the scale factor (e.g. 2, 4) reported by the model."""
        return self._lib.crispembed_hat_sr_scale(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 64, tile_overlap: int = 8
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale an image.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, C).
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: tile size for tiled inference (0 = full image).
            tile_overlap: overlap between tiles in pixels.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = np.asarray(pixels, dtype=np.uint8).flatten()
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)

        rc = self._lib.crispembed_hat_sr_process(
            self._ctx, px_ptr, width, height,
            tile_size, tile_overlap,
            ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
        )
        if rc != 0 or not out_ptr:
            raise RuntimeError("HAT SR processing failed")

        ow, oh = out_w.value, out_h.value
        buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
        self._lib.crispembed_hat_sr_free_image(out_ptr)
        return buf.reshape(oh, ow, 3), ow, oh

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_hat_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# DAT Super-Resolution (Dual Aggregation Transformer, ICCV 2023)
# ---------------------------------------------------------------------------

def _setup_dat_sr_signatures(lib):
    lib.crispembed_dat_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_dat_sr_init.restype = ctypes.c_void_p
    lib.crispembed_dat_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_dat_sr_free.restype = None
    lib.crispembed_dat_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_dat_sr_process.restype = ctypes.c_int
    lib.crispembed_dat_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_dat_sr_free_image.restype = None


class CrispDatSr:
    """DAT super-resolution -- Dual Aggregation Transformer ICCV 2023 (830K params, 2x).

    Usage::

        sr = CrispDatSr("dat-sr-x2-f16.gguf")
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_dat_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_dat_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load DAT SR model: {model_path}")

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_w: int = 0, tile_h: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale packed RGB values and return (array, native_width, native_height).

        At least width*height*3 values are required; extra values are ignored.
        Inputs are converted to uint8 in logical row-major order. Tile dimensions
        are forwarded unchanged (nonpositive selects native automatic sizing).
        """
        flat = _restoration_rgb_pixels(pixels, width, height, allow_extra=True)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)
        try:
            rc = self._lib.crispembed_dat_sr_process(
                self._ctx, px_ptr, width, height,
                tile_w, tile_h,
                ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("DAT SR processing failed")
            ow, oh = out_w.value, out_h.value
            int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
            if ow <= 0 or oh <= 0 or ow * oh * 3 > int_max:
                raise RuntimeError("DAT SR returned invalid output dimensions")
            buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
            return buf.reshape(oh, ow, 3), ow, oh
        finally:
            if out_ptr:
                self._lib.crispembed_dat_sr_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_dat_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Restormer image restoration (CVPR 2022)
# ---------------------------------------------------------------------------

def _setup_restormer_signatures(lib):
    lib.crispembed_restormer_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_restormer_init.restype = ctypes.c_void_p

    lib.crispembed_restormer_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_restormer_free.restype = None

    lib.crispembed_restormer_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    lib.crispembed_restormer_process.restype = ctypes.c_int

    lib.crispembed_restormer_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_restormer_free_image.restype = None


class CrispRestormer:
    """Restormer image restoration  - denoise, deblur, or derain document images.

    Usage::

        r = CrispRestormer("restormer-denoise.gguf")
        out = r.process(pixels, width, height)  # returns ndarray same size as input
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_restormer_signatures(self._lib)
        self._ctx = self._lib.crispembed_restormer_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load Restormer model: {model_path}")

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> np.ndarray:
        """Restore an image (denoise / deblur / derain).

        Args:
            pixels: RGB array, flattened or shaped (H, W, 3). At least
                    width*height*3 values; extras are ignored. Converted to uint8.
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: tile size for tiled inference (nonpositive = automatic 128).
            tile_overlap: overlap between tiles in pixels (nonpositive = automatic 16).

        Returns:
            Restored image as uint8 numpy array shaped (H, W, 3).
        """
        flat = _restoration_rgb_pixels(pixels, width, height, allow_extra=True)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()

        try:
            rc = self._lib.crispembed_restormer_process(
                self._ctx, px_ptr, width, height,
                tile_size, tile_overlap,
                ctypes.byref(out_ptr),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("Restormer processing failed")

            buf = np.ctypeslib.as_array(out_ptr, shape=(height * width * 3,)).copy()
            return buf.reshape(height, width, 3)
        finally:
            if out_ptr:
                self._lib.crispembed_restormer_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_restormer_free(self._ctx)
            self._ctx = None
# ---------------------------------------------------------------------------
# SAFMN Whole-Image Super-Resolution (SAFM+CCM AttBlocks, Apache-2.0)
# ---------------------------------------------------------------------------

def _setup_safmn_sr_signatures(lib):
    lib.crispembed_safmn_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_safmn_sr_init.restype = ctypes.c_void_p

    lib.crispembed_safmn_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_safmn_sr_free.restype = None

    lib.crispembed_safmn_sr_scale.argtypes = [ctypes.c_void_p]
    lib.crispembed_safmn_sr_scale.restype = ctypes.c_int

    lib.crispembed_safmn_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_safmn_sr_process.restype = ctypes.c_int

    lib.crispembed_safmn_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_safmn_sr_free_image.restype = None


class CrispSafmnSr:
    """SAFMN super-resolution  - lightweight upscaling with SAFM+CCM AttBlocks.

    Usage::

        sr = CrispSafmnSr("safmn-sr-x4.gguf")
        print(sr.scale)  # e.g. 4
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_safmn_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_safmn_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load SAFMN SR model: {model_path}")

    @property
    def scale(self) -> int:
        """Return the scale factor (e.g. 2, 4) reported by the model."""
        return self._lib.crispembed_safmn_sr_scale(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale an image.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, 3).
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: forwarded for ABI compatibility; native SAFMN uses
                CRISPEMBED_SAFMN_TILE to choose tile size.
            tile_overlap: forwarded for ABI compatibility; native SAFMN
                currently uses its fixed overlap.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = _restoration_rgb_pixels(pixels, width, height)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)
        try:
            rc = self._lib.crispembed_safmn_sr_process(
                self._ctx, px_ptr, width, height, tile_size, tile_overlap,
                ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("SAFMN SR processing failed")
            ow, oh = out_w.value, out_h.value
            if ow <= 0 or oh <= 0:
                raise RuntimeError("SAFMN SR returned invalid output dimensions")
            buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
            return buf.reshape(oh, ow, 3), ow, oh
        finally:
            if out_ptr:
                self._lib.crispembed_safmn_sr_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_safmn_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Table Structure Recognition
# ---------------------------------------------------------------------------

def _setup_table_parse_signatures(lib):
    lib.crispembed_table_parse_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_table_parse_init.restype = ctypes.c_void_p

    lib.crispembed_table_parse_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_table_parse_free.restype = None

    lib.crispembed_table_parse_to_html.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
    ]
    lib.crispembed_table_parse_to_html.restype = ctypes.c_void_p

    lib.crispembed_table_parse_free_string.argtypes = [ctypes.c_void_p]
    lib.crispembed_table_parse_free_string.restype = None


class CrispTableParse:
    """Table structure recognition  - extracts HTML from a table image.

    Uses morphological line detection and grid intersection analysis to
    produce an HTML ``<table>`` element. Optional built-in cell OCR via
    a Tesseract LSTM GGUF model.

    Usage::

        tp = CrispTableParse()                        # no OCR
        tp = CrispTableParse("tesseract.gguf")        # with OCR
        html = tp.to_html(gray_pixels, width, height) # returns str
    """

    def __init__(self, ocr_model_path: Optional[str] = None, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        path_bytes = os.fspath(ocr_model_path) if ocr_model_path else None
        if isinstance(path_bytes, str):
            path_bytes = path_bytes.encode("utf-8")
        if path_bytes is not None and b"\0" in path_bytes:
            raise ValueError("ocr_model_path must not contain NUL bytes")
        self._lib = _load_library(lib_path)
        _setup_table_parse_signatures(self._lib)
        self._ctx = self._lib.crispembed_table_parse_init(path_bytes, n_threads)
        if not self._ctx:
            raise RuntimeError(
                f"Failed to init table parser"
                + (f" with OCR model: {ocr_model_path}" if ocr_model_path else "")
            )

    def to_html(self, gray_pixels: np.ndarray, width: int, height: int) -> str:
        """Parse a grayscale table image and return an HTML string.

        Args:
            gray_pixels: uint8 numpy array of grayscale pixel values,
                         flattened or shaped (height, width). Extra values are
                         ignored; noncontiguous inputs follow logical pixel order.
            width: image width in pixels.
            height: image height in pixels.

        Returns:
            HTML string containing a ``<table>`` element.

        Raises:
            RuntimeError: if parsing fails.
        """
        int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
        if (any(not isinstance(value, (int, np.integer)) or value <= 0 or value > int_max
                for value in (width, height)) or int(width) > int_max - 31
                or int(width) * int(height) > int_max):
            raise ValueError("width and height must fit the positive native image range")
        count = int(width) * int(height)
        array = np.asarray(gray_pixels, dtype=np.uint8)
        if array.size < count:
            raise ValueError("gray_pixels must contain at least width * height values")
        flat = array.flatten()
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        raw = self._lib.crispembed_table_parse_to_html(self._ctx, px_ptr, width, height)
        if not raw:
            raise RuntimeError("Table parsing failed")

        try:
            return ctypes.cast(raw, ctypes.c_char_p).value.decode("utf-8")
        finally:
            self._lib.crispembed_table_parse_free_string(raw)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_table_parse_free(self._ctx)
            self._ctx = None
# Real-ESRGAN Whole-Image Super-Resolution (SRVGGNetCompact, BSD-3)
# ---------------------------------------------------------------------------

def _setup_esrgan_sr_signatures(lib):
    lib.crispembed_esrgan_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_esrgan_sr_init.restype = ctypes.c_void_p

    lib.crispembed_esrgan_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_esrgan_sr_free.restype = None

    lib.crispembed_esrgan_sr_scale.argtypes = [ctypes.c_void_p]
    lib.crispembed_esrgan_sr_scale.restype = ctypes.c_int

    lib.crispembed_esrgan_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_esrgan_sr_process.restype = ctypes.c_int

    lib.crispembed_esrgan_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_esrgan_sr_free_image.restype = None


class CrispEsrganSr:
    """Real-ESRGAN super-resolution  - SRVGGNetCompact whole-image upscaling.

    Usage::

        sr = CrispEsrganSr("esrgan-x4.gguf")
        print(sr.scale)  # e.g. 4
        out = sr.process(pixels, width, height)  # returns (ndarray, out_w, out_h)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_esrgan_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_esrgan_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load Real-ESRGAN SR model: {model_path}")

    @property
    def scale(self) -> int:
        """Return the scale factor (e.g. 4) reported by the model."""
        return self._lib.crispembed_esrgan_sr_scale(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale an image.

        Args:
            pixels: uint8 numpy array, flattened or shaped (H, W, C).
            width: source image width in pixels.
            height: source image height in pixels.
            tile_size: tile size for tiled inference (0 = full image).
            tile_overlap: overlap between tiles in pixels.

        Returns:
            Tuple of (output_ndarray uint8 shape (out_h, out_w, 3), out_w, out_h).
        """
        flat = np.asarray(pixels, dtype=np.uint8).flatten()
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)

        rc = self._lib.crispembed_esrgan_sr_process(
            self._ctx, px_ptr, width, height,
            tile_size, tile_overlap,
            ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
        )
        if rc != 0 or not out_ptr:
            raise RuntimeError("Real-ESRGAN SR processing failed")

        ow, oh = out_w.value, out_h.value
        buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
        self._lib.crispembed_esrgan_sr_free_image(out_ptr)
        return buf.reshape(oh, ow, 3), ow, oh

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_esrgan_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# SwinIR-light Whole-Image Super-Resolution (Swin Transformer, Apache-2.0)
# ---------------------------------------------------------------------------

def _setup_swinir_sr_signatures(lib):
    lib.crispembed_swinir_sr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_swinir_sr_init.restype = ctypes.c_void_p

    lib.crispembed_swinir_sr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_swinir_sr_free.restype = None

    lib.crispembed_swinir_sr_scale.argtypes = [ctypes.c_void_p]
    lib.crispembed_swinir_sr_scale.restype = ctypes.c_int

    lib.crispembed_swinir_sr_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.crispembed_swinir_sr_process.restype = ctypes.c_int

    lib.crispembed_swinir_sr_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_swinir_sr_free_image.restype = None


def _restoration_rgb_pixels(pixels, width, height, *, allow_extra=False):
    """Validate the RGB buffer before an unbounded native pointer read."""
    int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
    if any(not isinstance(value, (int, np.integer)) or
           value <= 0 or value > int_max for value in (width, height)):
        raise ValueError("width and height must be positive C int dimensions")
    count = int(width) * int(height) * 3
    if count > int_max:
        raise ValueError("image dimensions exceed the native RGB index range")
    flat = np.asarray(pixels, dtype=np.uint8).flatten()
    if allow_extra:
        if flat.size < count:
            raise ValueError("pixels must contain at least width * height * 3 RGB values")
    elif flat.size != count:
        raise ValueError("pixels must contain exactly width * height * 3 RGB values")
    return flat


class CrispSwinirSr:
    """SwinIR-light super-resolution -- Swin Transformer whole-image upscaling."""

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_swinir_sr_signatures(self._lib)
        self._ctx = self._lib.crispembed_swinir_sr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load SwinIR SR model: {model_path}")

    @property
    def scale(self) -> int:
        """Return the scale factor (e.g. 2, 3, 4) reported by the model."""
        return self._lib.crispembed_swinir_sr_scale(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                tile_size: int = 0, tile_overlap: int = 0
                ) -> Tuple[np.ndarray, int, int]:
        """Upscale RGB pixels, returning (uint8 HWC array, out_width, out_height).

        Input may be flat or shaped (height, width, 3). Zero tile size/overlap
        select the native defaults.
        """
        flat = _restoration_rgb_pixels(pixels, width, height)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int(0)
        out_h = ctypes.c_int(0)
        try:
            rc = self._lib.crispembed_swinir_sr_process(
                self._ctx, px_ptr, width, height, tile_size, tile_overlap,
                ctypes.byref(out_ptr), ctypes.byref(out_w), ctypes.byref(out_h),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("SwinIR SR processing failed")
            ow, oh = out_w.value, out_h.value
            if ow <= 0 or oh <= 0:
                raise RuntimeError("SwinIR SR returned invalid output dimensions")
            buf = np.ctypeslib.as_array(out_ptr, shape=(oh * ow * 3,)).copy()
            return buf.reshape(oh, ow, 3), ow, oh
        finally:
            if out_ptr:
                self._lib.crispembed_swinir_sr_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_swinir_sr_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# SCUNet Image Denoising (Swin-Conv-UNet, Apache-2.0)
# ---------------------------------------------------------------------------

def _setup_scunet_signatures(lib):
    lib.crispembed_scunet_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_scunet_init.restype = ctypes.c_void_p

    lib.crispembed_scunet_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_scunet_free.restype = None

    lib.crispembed_scunet_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    lib.crispembed_scunet_process.restype = ctypes.c_int

    lib.crispembed_scunet_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_scunet_free_image.restype = None


class CrispScunet:
    """SCUNet image denoising -- Swin-Conv-UNet hybrid blocks.

    Usage::

        dn = CrispScunet("scunet-color-f32.gguf")
        out = dn.process(pixels, width, height)  # returns ndarray (H, W, 3)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_scunet_signatures(self._lib)
        self._ctx = self._lib.crispembed_scunet_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load SCUNet model: {model_path}")

    def process(self, pixels: np.ndarray, width: int, height: int
                ) -> np.ndarray:
        """Denoise RGB pixels, returning a uint8 array shaped (height, width, 3).

        Input may be flat or shaped (height, width, 3).
        """
        flat = _restoration_rgb_pixels(pixels, width, height)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        try:
            rc = self._lib.crispembed_scunet_process(
                self._ctx, px_ptr, width, height, ctypes.byref(out_ptr),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("SCUNet denoising failed")
            buf = np.ctypeslib.as_array(out_ptr, shape=(int(height) * int(width) * 3,)).copy()
            return buf.reshape(height, width, 3)
        finally:
            if out_ptr:
                self._lib.crispembed_scunet_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_scunet_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# InstructIR all-in-one image restoration (NAFNet+ICB, 7 tasks, MIT)
# ---------------------------------------------------------------------------

def _setup_instructir_signatures(lib):
    lib.crispembed_instructir_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_instructir_init.restype = ctypes.c_void_p

    lib.crispembed_instructir_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_instructir_free.restype = None

    lib.crispembed_instructir_n_tasks.argtypes = [ctypes.c_void_p]
    lib.crispembed_instructir_n_tasks.restype = ctypes.c_int

    lib.crispembed_instructir_process.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    lib.crispembed_instructir_process.restype = ctypes.c_int

    lib.crispembed_instructir_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_instructir_free_image.restype = None


class CrispInstructIR:
    """InstructIR all-in-one image restoration -- NAFNet+ICB, 7 tasks.

    Tasks: 0=denoise, 1=deblur, 2=dehaze, 3=derain,
           4=super_resolution, 5=low_light, 6=enhance.

    Usage::

        ir = CrispInstructIR("instructir-f16.gguf")
        out = ir.process(pixels, width, height, task=0)  # returns ndarray (H, W, 3)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_instructir_signatures(self._lib)
        self._ctx = self._lib.crispembed_instructir_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load InstructIR model: {model_path}")

    @property
    def n_tasks(self) -> int:
        """Return the number of supported tasks."""
        return self._lib.crispembed_instructir_n_tasks(self._ctx)

    def process(self, pixels: np.ndarray, width: int, height: int,
                task: int = 0) -> np.ndarray:
        """Restore an image with the specified task.

        Args:
            pixels: RGB array, flattened or shaped (H, W, 3). At least
                    width*height*3 values; extras are ignored. Converted to uint8.
            width: source image width in pixels.
            height: source image height in pixels.
            task: restoration task ID (0-6).

        Returns:
            output_ndarray uint8 shape (height, width, 3).
        """
        flat = _restoration_rgb_pixels(pixels, width, height, allow_extra=True)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()

        try:
            rc = self._lib.crispembed_instructir_process(
                self._ctx, task, px_ptr, width, height,
                ctypes.byref(out_ptr),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("InstructIR processing failed")

            buf = np.ctypeslib.as_array(out_ptr, shape=(height * width * 3,)).copy()
            return buf.reshape(height, width, 3)
        finally:
            if out_ptr:
                self._lib.crispembed_instructir_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_instructir_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# AdaIR all-in-one image restoration (Restormer+AFLB+FFT, 5 tasks, MIT)
# ---------------------------------------------------------------------------

def _setup_adair_signatures(lib):
    lib.crispembed_adair_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_adair_init.restype = ctypes.c_void_p

    lib.crispembed_adair_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_adair_free.restype = None

    lib.crispembed_adair_process.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    lib.crispembed_adair_process.restype = ctypes.c_int

    lib.crispembed_adair_free_image.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_adair_free_image.restype = None


class CrispAdaIR:
    """AdaIR all-in-one image restoration -- Restormer+AFLB+FFT.

    5 tasks: denoise, derain, dehaze, deblur, low-light.
    28.8M params, MIT license (ICLR 2025).

    Usage::

        ir = CrispAdaIR("adair-5d-f16.gguf")
        out = ir.process(pixels, width, height)  # returns ndarray (H, W, 3)
    """

    def __init__(self, model_path: str, n_threads: int = 4,
                 lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_adair_signatures(self._lib)
        self._ctx = self._lib.crispembed_adair_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load AdaIR model: {model_path}")

    def process(self, pixels: np.ndarray, width: int, height: int
                ) -> np.ndarray:
        """Restore an image (same resolution output).

        Args:
            pixels: RGB array, flattened or shaped (H, W, 3). At least
                    width*height*3 values; extras are ignored. Converted to uint8.
            width: source image width in pixels.
            height: source image height in pixels.

        Returns:
            output_ndarray uint8 shape (height, width, 3).
        """
        flat = _restoration_rgb_pixels(pixels, width, height, allow_extra=True)
        px_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_ptr = ctypes.POINTER(ctypes.c_uint8)()

        try:
            rc = self._lib.crispembed_adair_process(
                self._ctx, px_ptr, width, height,
                ctypes.byref(out_ptr),
            )
            if rc != 0 or not out_ptr:
                raise RuntimeError("AdaIR restoration failed")

            buf = np.ctypeslib.as_array(out_ptr, shape=(height * width * 3,)).copy()
            return buf.reshape(height, width, 3)
        finally:
            if out_ptr:
                self._lib.crispembed_adair_free_image(out_ptr)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_adair_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# OCR Orchestrator (source-type routing + cleanup + accept-gate)
# ---------------------------------------------------------------------------

class _CrispOcrPipelineParams(ctypes.Structure):
    _fields_ = [
        ("router", ctypes.c_int),
        ("cleanup_enabled", ctypes.c_int),
        ("min_chars", ctypes.c_int),
        ("min_confidence", ctypes.c_float),
        ("det_model", ctypes.c_char_p),
        ("rec_model", ctypes.c_char_p),
        ("nafnet_model", ctypes.c_char_p),
        ("sr_model", ctypes.c_char_p),
        ("vlm_model", ctypes.c_char_p),
        ("vlm_engine", ctypes.c_int),
        ("punct_model", ctypes.c_char_p),
        ("lid_model", ctypes.c_char_p),
        ("truecase_model", ctypes.c_char_p),
        ("tess_model_dir", ctypes.c_char_p),
        ("layout_model", ctypes.c_char_p),
        ("table_model", ctypes.c_char_p),
        ("formula_model", ctypes.c_char_p),
        ("route_tables", ctypes.c_int),
        ("route_formulas", ctypes.c_int),
        ("image_text_fallback", ctypes.c_int),
    ]


# Append-only C stage selector; CRISPEMBED_TELEOCR=1 plus CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1
# (non-commercial Qwen Research License vision tower) enable the native loader.
OCR_ENGINE_TELEOCR = 24
# Unlimited-OCR v1/v2 share 13 (v2 GGUF needs CRISPEMBED_UNLIMITED_OCR2=1);
# MiniCPM-OCR needs CRISPEMBED_MINICPM_OCR=1 and CRISPEMBED_QWEN35_OCR=1.
OCR_ENGINE_UNLIMITED_OCR = 13
OCR_ENGINE_MINICPM_OCR = 23
OCR_ENGINE_MINERU25_PRO = 25
OCR_ENGINE_OXR = 26
OCR_ENGINE_LECTOR = 27
# Waraqa v1 Arabic printed-line CTC recognizer needs CRISPEMBED_WARAQA_OCR=1.
OCR_ENGINE_WARAQA = 28
# HeOCR Hebrew line reader needs CRISPEMBED_HEOCR_OCR=1.
OCR_ENGINE_HEOCR = 29
# PyLaia HOME-Alcar medieval Latin line reader needs CRISPEMBED_PYLAIA_OCR=1.
OCR_ENGINE_PYLAIA = 30
# Muharaf Arabic handwriting line CTC needs CRISPEMBED_MUHARAF_OCR=1.
OCR_ENGINE_MUHARAF = 31

# HeOCR 48 px CRNN Hebrew print line readers need CRISPEMBED_HEOCR_CRNN_OCR=1.
OCR_ENGINE_HEOCR_CRNN = 32
OCR_ENGINE_EYNOLLAH = 33


class _CrispOcrStage(ctypes.Structure):
    """Exact native stage layout; engine20 is Qwen3.5, engine21 is gated OvisOCR2, engine22 gated OvisOCR3, engine24 gated TeleOCR."""
    _fields_ = [
        ("source_type", ctypes.c_int),
        ("engine", ctypes.c_int),
        ("model_a", ctypes.c_char_p),
        ("model_b", ctypes.c_char_p),
        ("model_c", ctypes.c_char_p),
        ("cleanup_enabled", ctypes.c_int),
        ("denoise", ctypes.c_int),
        ("cleanup", _ScanCleanupParams),
        ("det_prob_threshold", ctypes.c_float),
        ("det_box_threshold", ctypes.c_float),
        ("det_target_short", ctypes.c_int),
        ("det_max_side", ctypes.c_int),
        ("det_min_height", ctypes.c_int),
        ("det_width_height_ratio", ctypes.c_float),
        ("det_max_candidates", ctypes.c_int),
        ("det_dilation", ctypes.c_int),
        ("det_score_mode", ctypes.c_int),
        ("vlm_max_tokens", ctypes.c_int),
        ("vlm_prompt", ctypes.c_char_p),
        ("min_chars", ctypes.c_int),
        ("min_confidence", ctypes.c_float),
        ("page_segmentation", ctypes.c_int),
    ]


def _setup_ocr_orchestrator_signatures(lib):
    lib.crispembed_ocr_pipeline_defaults.argtypes = []
    lib.crispembed_ocr_pipeline_defaults.restype = _CrispOcrPipelineParams

    lib.crispembed_ocr_pipeline_init.argtypes = [
        ctypes.POINTER(_CrispOcrPipelineParams), ctypes.c_int]
    lib.crispembed_ocr_pipeline_init.restype = ctypes.c_void_p

    lib.crispembed_ocr_pipeline_run.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.crispembed_ocr_pipeline_run.restype = ctypes.POINTER(_CrispOcrResult)

    error = getattr(lib, "crispembed_ocr_pipeline_last_error", None)
    if error is not None:
        error.argtypes = [ctypes.c_void_p]
        error.restype = ctypes.c_char_p

    lib.crispembed_ocr_pipeline_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_ocr_pipeline_free.restype = None

    # Additive API: older native libraries still support the existing run path.
    review = getattr(lib, "crispembed_ocr_pipeline_review_json", None)
    if review is not None:
        review.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        review.restype = ctypes.POINTER(ctypes.c_char)

    lib.crispembed_ocr_pipeline_region_rec_confidence.argtypes = [
        ctypes.c_void_p, ctypes.c_int]
    lib.crispembed_ocr_pipeline_region_rec_confidence.restype = ctypes.c_float

    lib.crispembed_ocr_pipeline_region_char_conf.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_ocr_pipeline_region_char_conf.restype = ctypes.POINTER(ctypes.c_float)


class CrispOcrOrchestrator:
    """OCR orchestrator with source-type routing, cleanup, and accept-gate.

    Composes detection + recognition engines with automatic source-type
    classification (screenshot vs scan vs photo), per-stage cleanup, and
    cascading with confidence-based accept gates.

    TeleOCR uses ``stages=[{"engine": OCR_ENGINE_TELEOCR,
    "model_a": "teleocr-f16.gguf", "vlm_max_tokens": 1024}]`` and requires
    ``CRISPEMBED_TELEOCR=1`` plus ``CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1``
    (its vision tower is under the non-commercial Qwen Research License). The stage accepts an optional exact task prompt
    through ``vlm_prompt``; an empty value restores the model's text task.

    Usage::

        orch = CrispOcrOrchestrator("surya-det", "qwen3vl-2b")
        result = orch.run("document.png")
        print(result["text"])
        print(f"  {result['n_regions']} regions, confidence={result['mean_confidence']:.2f}")
    """

    def __init__(self, det_model: str = "", rec_model: str = "", *,
                 router: bool = True, cleanup: bool = True,
                 min_chars: int = 8, min_confidence: float = 0.5,
                 nafnet_model: Optional[str] = None,
                 sr_model: Optional[str] = None,
                 vlm_model: Optional[str] = None, vlm_engine: int = 0,  # 0=GOT 1=GLM 2=Qwen2-VL/PaddleOCR-VL 3=InternVL2 4=Qwen3-VL
                 punct_model: Optional[str] = None,
                 n_threads: int = 4, lib_path: Optional[str] = None, stages=None):
        self._lib = _load_library(lib_path)
        self._lib_path = lib_path
        _setup_ocr_orchestrator_signatures(self._lib)
        _setup_ocr_pipeline_signatures(self._lib)  # for _CrispOcrResult
        if stages is not None:
            if not stages:
                raise ValueError("stages must not be empty")
            fn = self._lib.crispembed_ocr_pipeline_init_stages
            fn.argtypes = [ctypes.c_int] + [ctypes.c_char_p] * 6 + [ctypes.POINTER(_CrispOcrStage), ctypes.c_int, ctypes.c_int]
            fn.restype = ctypes.c_void_p
            native = (_CrispOcrStage * len(stages))()
            for dest, spec in zip(native, stages):
                dest.source_type, dest.min_chars = 1, 1
                for name, value in spec.items():
                    if name not in dict(_CrispOcrStage._fields_):
                        raise ValueError(f"unknown OCR stage field: {name}")
                    if name == "cleanup":
                        for key, item in value.items():
                            if key not in dict(_ScanCleanupParams._fields_):
                                raise ValueError(f"unknown cleanup field: {key}")
                            setattr(dest.cleanup, key, item)
                        continue
                    if name in ("model_a", "model_b", "model_c", "vlm_prompt"):
                        value = value.encode("utf-8") if value else None
                    setattr(dest, name, value)
            self._ctx = fn(int(router), nafnet_model.encode() if nafnet_model else None,
                           sr_model.encode() if sr_model else None, punct_model.encode() if punct_model else None,
                           None, None, None, native, len(stages), n_threads)
            if not self._ctx:
                raise RuntimeError("Failed to initialize OCR stages")
            return


        params = self._lib.crispembed_ocr_pipeline_defaults()
        params.router = int(router)
        params.cleanup_enabled = int(cleanup)
        params.min_chars = min_chars
        params.min_confidence = min_confidence
        params.det_model = det_model.encode("utf-8")
        params.rec_model = rec_model.encode("utf-8")
        if nafnet_model:
            params.nafnet_model = nafnet_model.encode("utf-8")
        if sr_model:
            params.sr_model = sr_model.encode("utf-8")
        if vlm_model:
            params.vlm_model = vlm_model.encode("utf-8")
            params.vlm_engine = vlm_engine
        if punct_model:
            params.punct_model = punct_model.encode("utf-8")

        self._ctx = self._lib.crispembed_ocr_pipeline_init(
            ctypes.byref(params), n_threads)
        if not self._ctx:
            raise RuntimeError("Failed to init OCR orchestrator")

    def run(self, image_path: str) -> dict:
        """Run the full orchestrator pipeline on an image.

        Returns:
            Dict with keys: text, n_regions, mean_confidence, regions.
        """
        n = ctypes.c_int(0)
        full_text = ctypes.c_char_p()
        mean_conf = ctypes.c_float(0.0)
        ptr = self._lib.crispembed_ocr_pipeline_run(
            self._ctx, str(image_path).encode("utf-8"),
            ctypes.byref(n), ctypes.byref(full_text), ctypes.byref(mean_conf))
        if full_text.value is None:
            error = getattr(self._lib, "crispembed_ocr_pipeline_last_error", None)
            detail = error(self._ctx) if error is not None else None
            raise RuntimeError(detail.decode("utf-8", "replace") if detail else
                               "OCR pipeline recognition failed")

        regions = []
        for i in range(n.value):
            r = ptr[i]
            regions.append({
                "text": r.text.decode("utf-8") if r.text else "",
                "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                "confidence": r.confidence,
            })
        return {
            "text": full_text.value.decode("utf-8") if full_text.value else "",
            "n_regions": n.value,
            "mean_confidence": mean_conf.value,
            "regions": regions,
        }

    def set_doc_split(self, model: Optional[str] = "pagecleave", *, cut: Optional[float] = None,
                      auto_download: Optional[bool] = None) -> None:
        """Turn on the document-splitting step, or off with ``model=None``.

        Every later successful :meth:`run` also records its page. Run the pages
        of one stack in order, then call :meth:`documents`. ``model`` is a path
        or registry name.
        """
        from ._doc_split import _cut, _error, _signature
        limit = _cut(cut)
        path = (CrispEmbed.resolve_model(os.fspath(model), auto_download=auto_download, lib_path=self._lib_path)
                if model else None)
        fn = _signature(self._lib, "crispembed_ocr_pipeline_set_doc_split",
                        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double], ctypes.c_int)
        if not fn(self._ctx, path.encode("utf-8") if path else None, limit):
            raise RuntimeError(_error(self._lib))

    def documents(self) -> list:
        """Documents in the pages recorded since the last reset (``SplitDocument``)."""
        from ._doc_split import _Document, _documents, _signature
        fn = _signature(self._lib, "crispembed_ocr_pipeline_documents",
                        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.POINTER(_Document))
        count = ctypes.c_int(0)
        found = fn(self._ctx, ctypes.byref(count))
        if not found:
            detail = self._lib.crispembed_ocr_pipeline_last_error(self._ctx)
            if detail:
                raise RuntimeError(detail.decode("utf-8", "replace"))
            return []
        return _documents(found, count.value)

    def reset_pages(self) -> None:
        """Forget the recorded pages before starting another stack."""
        from ._doc_split import _signature
        _signature(self._lib, "crispembed_ocr_pipeline_reset_pages", [ctypes.c_void_p], None)(self._ctx)

    def region_rec_confidence(self, region_idx: int) -> float:
        """Return the mean per-character recognition confidence for a region.

        Args:
            region_idx: Zero-based index into the regions array from the last
                ``run()`` call.

        Returns:
            Float in [0, 1]. Returns 0.0 for out-of-range indices or if the
            recognizer does not produce per-region confidence.
        """
        return float(self._lib.crispembed_ocr_pipeline_region_rec_confidence(
            self._ctx, ctypes.c_int(region_idx)))

    def review_snapshot(self) -> Optional[dict]:
        """Copy the versioned OCR review snapshot after run().

        Returns None before a run, on native serialization failure, or when the
        loaded native library predates this additive accessor. Geometry and
        confidence availability/units are explicit; sequence scores must not be
        treated as character offsets. The returned dictionary owns its data.
        """
        review = getattr(self._lib, "crispembed_ocr_pipeline_review_json", None)
        if review is None or not self._ctx:
            return None
        length = ctypes.c_int(0)
        pointer = review(self._ctx, ctypes.byref(length))
        if not pointer or length.value <= 0:
            return None
        return json.loads(ctypes.string_at(pointer, length.value).decode("utf-8"))

    def region_char_conf(self, region_idx: int) -> np.ndarray:
        """Return legacy sequence confidence scores for a region.

        Args:
            region_idx: Zero-based index into the regions array from the last
                ``run()`` call.

        Returns:
            numpy float32 array of engine-dependent character or token scores.
            Text offsets are not certified; use review_snapshot() for provenance.
            Returns an empty array when unavailable or the index is out of range.
        """
        out_len = ctypes.c_int(0)
        ptr = self._lib.crispembed_ocr_pipeline_region_char_conf(
            self._ctx, ctypes.c_int(region_idx), ctypes.byref(out_len))
        if not ptr or out_len.value == 0:
            return np.array([], dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(out_len.value,)).copy()

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_ocr_pipeline_free(self._ctx)
            self._ctx = None


# ---------------------------------------------------------------------------
# Classical Preprocessing (model-free, CPU-only)
# ---------------------------------------------------------------------------

def _setup_preproc_signatures(lib):
    lib.crispembed_pdf_page_dpi.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_pdf_page_dpi.restype = ctypes.c_int

    lib.crispembed_dewarp.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_dewarp.restype = ctypes.c_int

    lib.crispembed_tps_auto_dewarp.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_tps_auto_dewarp.restype = ctypes.c_int

    # HeOCR page-level helper models (UVDoc flattening + scan-table detector).
    # Bind only when the loaded library exports them (older libraries/tests lack them).
    try:
        # HeOCR page-level helper models (UVDoc flattening + scan-table detector).
        lib.crispembed_uvdoc_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.crispembed_uvdoc_init.restype = ctypes.c_void_p
        lib.crispembed_uvdoc_free.argtypes = [ctypes.c_void_p]
        lib.crispembed_uvdoc_free.restype = None
        lib.crispembed_uvdoc_grid.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.crispembed_uvdoc_grid.restype = ctypes.c_int
        lib.crispembed_uvdoc_flatten.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
        lib.crispembed_uvdoc_flatten.restype = ctypes.c_int
        lib.crispembed_uvdoc_free_image.argtypes = [ctypes.c_void_p]
        lib.crispembed_uvdoc_free_image.restype = None
        lib.crispembed_heocr_table_det_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.crispembed_heocr_table_det_init.restype = ctypes.c_void_p
        lib.crispembed_heocr_table_det_free.argtypes = [ctypes.c_void_p]
        lib.crispembed_heocr_table_det_free.restype = None
        lib.crispembed_heocr_table_det_detect.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(_HeocrTableBox), ctypes.c_int]
        lib.crispembed_heocr_table_det_detect.restype = ctypes.c_int
        lib.crispembed_heocr_table_det_continuation.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float)]
        lib.crispembed_heocr_table_det_continuation.restype = ctypes.c_int
    except AttributeError:
        pass

    lib.crispembed_find_skew.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.crispembed_find_skew.restype = ctypes.c_int

    lib.crispembed_adaptive_binarize.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_adaptive_binarize.restype = None

    lib.crispembed_background_norm.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_background_norm.restype = None

    lib.crispembed_despeckle.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib.crispembed_despeckle.restype = None

    lib.crispembed_ocr_render.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p]
    lib.crispembed_ocr_render.restype = ctypes.c_void_p


def _preprocess_gray_pixels(gray, w, h):
    """Make the native w*h byte image agree with NumPy's logical pixels."""
    int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
    if any(not isinstance(value, (int, np.integer)) or value <= 0 or value > int_max
           for value in (w, h)):
        raise ValueError("width and height must be positive C int dimensions")
    pixels = np.asarray(gray, dtype=np.uint8)
    if pixels.size != int(w) * int(h):
        raise ValueError("grayscale pixels must contain exactly width * height values")
    return np.ascontiguousarray(pixels).reshape(int(h), int(w))


class CrispPreprocess:
    """Classical document preprocessing  - model-free, CPU-only.

    Provides dewarp, deskew, adaptive binarization, background normalization,
    and despeckle on grayscale images. Inputs are converted to contiguous uint8
    pixels; flat arrays and NumPy views are accepted with matching w*h values.

    Usage::

        pp = CrispPreprocess()
        angle, conf = pp.find_skew(gray_image, w, h)
        dewarped = pp.dewarp(gray_image, w, h)
    """

    def __init__(self, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_preproc_signatures(self._lib)

    def pdf_page_dpi(self, path: str, page: int = 0) -> Tuple[float, int]:
        """Get the DPI and image count for a PDF page.

        Args:
            path: path to the PDF file.
            page: zero-based page index (default 0).

        Returns:
            (dpi, n_images) tuple. dpi is the mean DPI across embedded
            raster images on that page; n_images is the image count.
        """
        dpi = ctypes.c_float(0)
        n_images = ctypes.c_int(0)
        ret = self._lib.crispembed_pdf_page_dpi(
            path.encode('utf-8'), page,
            ctypes.byref(dpi), ctypes.byref(n_images))
        if ret != 0:
            return (0.0, 0)
        return (dpi.value, n_images.value)

    def dewarp(self, gray: np.ndarray, w: int, h: int) -> np.ndarray:
        """Dewarp a grayscale page image. Returns dewarped uint8 array."""
        gray = _preprocess_gray_pixels(gray, w, h)
        out = np.zeros(int(w) * int(h), dtype=np.uint8)
        ow, oh = ctypes.c_int(0), ctypes.c_int(0)
        ret = self._lib.crispembed_dewarp(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(ow), ctypes.byref(oh))
        if ret != 0:
            return gray.copy()
        ow, oh = ow.value, oh.value
        if ow <= 0 or oh <= 0 or ow * oh > out.size:
            raise RuntimeError("Dewarp returned invalid output dimensions")
        return out[:ow * oh].reshape(oh, ow)

    def tps_dewarp(self, gray: np.ndarray, w: int, h: int, model_path: str) -> np.ndarray:
        """TPS auto-dewarp using a learned localizer model (GGUF). Returns dewarped uint8 array."""
        gray = _preprocess_gray_pixels(gray, w, h)
        out = np.zeros(int(w) * int(h), dtype=np.uint8)
        ret = self._lib.crispembed_tps_auto_dewarp(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h,
            model_path.encode('utf-8'),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        if ret != 0:
            return gray.copy()
        return out.reshape(h, w)

    @staticmethod
    def _packed_u8(pixels, w: int, h: int, channels: int):
        arr = np.ascontiguousarray(pixels, dtype=np.uint8).reshape(-1)
        if channels < 1 or channels > 4 or arr.size < int(w) * int(h) * int(channels):
            raise ValueError("pixels must hold w*h*channels uint8 values")
        return arr

    def uvdoc_grid(self, pixels, w: int, h: int, channels: int, model_path: str) -> np.ndarray:
        """UVDoc grid for a page image, shape (45, 31, 2) in [-1, 1]."""
        arr = self._packed_u8(pixels, w, h, channels)
        ctx = self._lib.crispembed_uvdoc_init(model_path.encode("utf-8"), 4)
        if not ctx:
            raise RuntimeError("cannot load UVDoc model")
        try:
            rows = ctypes.c_int(0)
            cols = ctypes.c_int(0)
            buf = (ctypes.c_float * (45 * 31 * 2))()
            ret = self._lib.crispembed_uvdoc_grid(
                ctx, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, channels,
                buf, 45 * 31 * 2, ctypes.byref(rows), ctypes.byref(cols))
            if ret != 0:
                raise RuntimeError("uvdoc_grid failed")
            n = rows.value * cols.value * 2
            out = np.ctypeslib.as_array(buf)[:n].copy().reshape(rows.value, cols.value, 2)
            return out
        finally:
            self._lib.crispembed_uvdoc_free(ctx)

    def flatten_page(self, pixels, w: int, h: int, channels: int, model_path: str):
        """UVDoc flatten: returns (flattened_image_or_None, bend_deg).

        flattened_image has shape (h_out, w_out, channels_out); None means the
        sheet was already flat (bend below the upstream 7.5 degree threshold).
        """
        arr = self._packed_u8(pixels, w, h, channels)
        ctx = self._lib.crispembed_uvdoc_init(model_path.encode("utf-8"), 4)
        if not ctx:
            raise RuntimeError("cannot load UVDoc model")
        try:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()
            ow, oh, och = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
            bend = ctypes.c_float(0.0)
            ret = self._lib.crispembed_uvdoc_flatten(
                ctx, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, channels,
                ctypes.byref(out_ptr), ctypes.byref(ow), ctypes.byref(oh),
                ctypes.byref(och), ctypes.byref(bend))
            if ret < 0:
                raise RuntimeError("uvdoc_flatten failed")
            if ret == 0:
                return None, bend.value
            n = ow.value * oh.value * och.value
            raw = ctypes.string_at(out_ptr, n)
            self._lib.crispembed_uvdoc_free_image(ctypes.cast(out_ptr, ctypes.c_void_p))
            img = np.frombuffer(raw, dtype=np.uint8).copy()
            if och.value == 1:
                return img.reshape(oh.value, ow.value), bend.value
            return img.reshape(oh.value, ow.value, och.value), bend.value
        finally:
            self._lib.crispembed_uvdoc_free(ctx)

    def table_detect(self, pixels, w: int, h: int, channels: int, model_path: str) -> List[dict]:
        """HeOCR scan-table detector: list of {score, box:[x0,y0,x1,y1]}."""
        arr = self._packed_u8(pixels, w, h, channels)
        ctx = self._lib.crispembed_heocr_table_det_init(model_path.encode("utf-8"), 4)
        if not ctx:
            raise RuntimeError("cannot load table detector model")
        try:
            boxes = (_HeocrTableBox * 12)()
            n = self._lib.crispembed_heocr_table_det_detect(
                ctx, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, channels, boxes, 12)
            if n < 0:
                raise RuntimeError("table_detect failed")
            return [{"score": float(boxes[i].score),
                     "box": [float(boxes[i].x0), float(boxes[i].y0),
                             float(boxes[i].x1), float(boxes[i].y1)]} for i in range(n)]
        finally:
            self._lib.crispembed_heocr_table_det_free(ctx)

    def table_continuation(self, pair_features: np.ndarray, model_path: str) -> List[float]:
        """HeOCR scan-table detector link head: continuation logits per pair."""
        feats = np.ascontiguousarray(pair_features, dtype=np.float32).reshape(-1, 68)
        ctx = self._lib.crispembed_heocr_table_det_init(model_path.encode("utf-8"), 4)
        if not ctx:
            raise RuntimeError("cannot load table detector model")
        try:
            pairs = feats.shape[0]
            out = (ctypes.c_float * pairs)()
            ret = self._lib.crispembed_heocr_table_det_continuation(
                ctx, feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), pairs, out)
            if ret != 0:
                raise RuntimeError("table_continuation failed")
            return [float(out[i]) for i in range(pairs)]
        finally:
            self._lib.crispembed_heocr_table_det_free(ctx)

    def find_skew(self, gray: np.ndarray, w: int, h: int) -> tuple:
        """Find skew angle in degrees. Returns (angle, confidence)."""
        gray = _preprocess_gray_pixels(gray, w, h)
        angle, conf = ctypes.c_float(0), ctypes.c_float(0)
        self._lib.crispembed_find_skew(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, ctypes.byref(angle), ctypes.byref(conf))
        return angle.value, conf.value

    def adaptive_binarize(self, gray: np.ndarray, w: int, h: int) -> np.ndarray:
        """Adaptive Otsu binarization. Returns uint8 array (0/255)."""
        gray = _preprocess_gray_pixels(gray, w, h)
        out = np.zeros(int(w) * int(h), dtype=np.uint8)
        self._lib.crispembed_adaptive_binarize(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return out.reshape(h, w)

    def background_norm(self, gray: np.ndarray, w: int, h: int) -> np.ndarray:
        """Normalize background (handle gradients/shadows). Returns uint8."""
        gray = _preprocess_gray_pixels(gray, w, h)
        out = np.zeros(int(w) * int(h), dtype=np.uint8)
        self._lib.crispembed_background_norm(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return out.reshape(h, w)

    def despeckle(self, gray: np.ndarray, w: int, h: int,
                  max_w: int = 5, max_h: int = 5) -> np.ndarray:
        """Remove small noise components. Returns uint8 (0/255)."""
        gray = _preprocess_gray_pixels(gray, w, h)
        out = np.zeros(int(w) * int(h), dtype=np.uint8)
        self._lib.crispembed_despeckle(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, max_w, max_h,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return out.reshape(h, w)

    def cc_detect(self, gray: np.ndarray, w: int, h: int) -> list:
        """Detect text lines using connected components (model-free).
        Returns list of dicts with x, y, w, h keys.
        Requires a native library exposing crispembed_cc_detect_free.
        """
        gray = _preprocess_gray_pixels(gray, w, h)
        try:
            free_results = self._lib.crispembed_cc_detect_free
        except AttributeError:
            raise RuntimeError(
                "CC detection requires a native library with crispembed_cc_detect_free; "
                "update the native library") from None
        free_results.argtypes = [ctypes.POINTER(_CrispOcrResult)]
        free_results.restype = None
        self._lib.crispembed_cc_detect.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int)]
        self._lib.crispembed_cc_detect.restype = ctypes.POINTER(_CrispOcrResult)
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_cc_detect(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, ctypes.byref(n))
        try:
            if n.value < 0 or (n.value > 0 and not ptr):
                raise RuntimeError("CC detection returned invalid result count")
            results = []
            for i in range(n.value):
                r = ptr[i]
                results.append({"x": r.x, "y": r.y, "w": r.w, "h": r.h})
            return results
        finally:
            if ptr:
                free_results(ptr)


def _setup_ocr_render_signatures(lib):
    lib.crispembed_ocr_render.argtypes = [
        ctypes.POINTER(_CrispOcrResult), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    lib.crispembed_ocr_render.restype = ctypes.c_void_p


# ---------------------------------------------------------------------------
# CrispPix2Struct — Pix2Struct document understanding (image → text)
# ---------------------------------------------------------------------------

def _setup_pix2struct_signatures(lib):
    """Register ctypes signatures for crispembed_pix2struct_* functions."""
    lib.crispembed_pix2struct_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_pix2struct_init.restype = ctypes.c_void_p

    lib.crispembed_pix2struct_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_pix2struct_free.restype = None

    lib.crispembed_pix2struct_generate.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.crispembed_pix2struct_generate.restype = ctypes.c_char_p

    lib.crispembed_pix2struct_free_text.argtypes = [ctypes.c_char_p]
    lib.crispembed_pix2struct_free_text.restype = None

    lib.crispembed_pix2struct_confidences.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_pix2struct_confidences.restype = ctypes.POINTER(ctypes.c_float)
    lib.crispembed_pix2struct_mean_confidence.argtypes = [ctypes.c_void_p]
    lib.crispembed_pix2struct_mean_confidence.restype = ctypes.c_float

    lib.crispembed_pix2struct_encode_patches.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_pix2struct_encode_patches.restype = ctypes.POINTER(ctypes.c_float)


class CrispPix2Struct:
    """Pix2Struct document understanding — image-to-text.

    Variable-resolution ViT encoder + T5 decoder (282M params).
    Supports 17 fine-tuned variants for document understanding,
    chart-to-text, screen-to-text, etc.

    Usage::

        p2s = CrispPix2Struct("pix2struct-base.gguf")
        text = p2s.generate("document.png")
        print(text)
    """

    def __init__(self, model_path: str, n_threads: int = 0, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_pix2struct_signatures(self._lib)
        self._ctx = self._lib.crispembed_pix2struct_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load Pix2Struct model: {model_path}")

    def generate(self, image_path: str, max_tokens: int = 256) -> str:
        """Generate text from a document/chart/screen image.

        Loads the image from disk, runs the full Pix2Struct encoder-decoder
        pipeline, and returns the generated text.

        Args:
            image_path: Path to the image file (JPG/PNG/BMP).
            max_tokens: Maximum number of tokens to generate.

        Returns:
            The generated text string, or empty string on failure.
        """
        import numpy as np
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        pixels = np.array(img, dtype=np.uint8)
        h, w = pixels.shape[:2]
        data = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        ptr = self._lib.crispembed_pix2struct_generate(
            self._ctx, data, w, h, max_tokens)
        if not ptr:
            return ""
        text = ptr.decode("utf-8")
        self._lib.crispembed_pix2struct_free_text(ptr)
        return text

    def generate_raw(self, image_bytes: bytes, width: int, height: int,
                     max_tokens: int = 256) -> str:
        """Generate text from raw RGB pixel bytes.

        Args:
            image_bytes: RGB bytes-like data in row-major order. At least
                         width*height*3 bytes are required; extra bytes are ignored.
                         Noncontiguous buffer views are copied in logical order.
            width:  Image width in pixels.
            height: Image height in pixels.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            The generated text string, or empty string on failure.
        """
        int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
        if any(not isinstance(value, (int, np.integer)) or value <= 0 or value > int_max
               for value in (width, height)):
            raise ValueError("width and height must be positive C int dimensions")
        count = int(width) * int(height) * 3
        if count > int_max:
            raise ValueError("image dimensions exceed the native RGB index range")
        view = memoryview(image_bytes)
        if view.nbytes < count:
            raise ValueError("image_bytes must contain at least width * height * 3 RGB bytes")
        if not view.c_contiguous:
            view = view.tobytes()
        buf = (ctypes.c_uint8 * count).from_buffer_copy(view)
        ptr = self._lib.crispembed_pix2struct_generate(
            self._ctx, buf, width, height, max_tokens)
        if not ptr:
            return ""
        text = ptr.decode("utf-8")
        self._lib.crispembed_pix2struct_free_text(ptr)
        return text

    def confidences(self):
        """Return per-token softmax confidences from the last generate call."""
        n = ctypes.c_int(0)
        ptr = self._lib.crispembed_pix2struct_confidences(self._ctx, ctypes.byref(n))
        if not ptr or n.value <= 0:
            return []
        return [ptr[i] for i in range(n.value)]

    def mean_confidence(self) -> float:
        """Return mean softmax confidence from the last generate call."""
        return self._lib.crispembed_pix2struct_mean_confidence(self._ctx)

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_pix2struct_free(self._ctx)
            self._ctx = None


def _vision_raw_pixels(image_bytes, width, height, channels, *, rgb_intermediate=False):
    """Copy the required logical bytes after checking native image indexing."""
    int_max = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
    if any(not isinstance(value, (int, np.integer)) or value <= 0 or value > int_max
           for value in (width, height)):
        raise ValueError("width and height must be positive C int dimensions")
    if not isinstance(channels, (int, np.integer)) or channels not in (1, 3, 4):
        raise ValueError("channels must be 1 (grayscale), 3 (RGB), or 4 (RGBA)")
    area = int(width) * int(height)
    index_channels = max(int(channels), 3) if rgb_intermediate else int(channels)
    if area * index_channels > int_max:
        raise ValueError("image dimensions exceed the native pixel index range")
    count = area * int(channels)
    view = memoryview(image_bytes)
    if view.nbytes < count:
        raise ValueError("image_bytes must contain at least width * height * channels bytes")
    if not view.c_contiguous:
        view = view.tobytes()
    return (ctypes.c_uint8 * count).from_buffer_copy(view)


def _setup_granite_vision_signatures(lib):
    """Register ctypes signatures for crispembed_granite_vision_* functions."""
    lib.crispembed_granite_vision_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_granite_vision_init.restype = ctypes.c_void_p

    lib.crispembed_granite_vision_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_granite_vision_free.restype = None

    lib.crispembed_granite_vision_recognize.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_granite_vision_recognize.restype = ctypes.c_char_p


class CrispGraniteVision:
    """Granite Vision OCR — LLaVA-Next architecture (OCRBench 852).

    Usage::

        gv = CrispGraniteVision("granite-vision.gguf")
        text = gv.recognize("document.png")
        print(text)
    """

    def __init__(self, model_path: str, n_threads: int = 0, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_granite_vision_signatures(self._lib)
        self._ctx = self._lib.crispembed_granite_vision_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load Granite Vision model: {model_path}")

    def recognize(self, image_path: str, prompt: Optional[str] = None) -> str:
        """Recognize text from a document/chart image.

        Args:
            image_path: Path to the image file (JPG/PNG/BMP).
            prompt: Optional prompt (None for default OCR prompt).

        Returns:
            The recognized text string, or empty string on failure.
        """
        import numpy as np
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        pixels = np.array(img, dtype=np.uint8)
        h, w = pixels.shape[:2]
        data = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_len = ctypes.c_int(0)
        prompt_bytes = prompt.encode("utf-8") if prompt else None
        ptr = self._lib.crispembed_granite_vision_recognize(
            self._ctx, data, w, h, 3, prompt_bytes, ctypes.byref(out_len))
        if not ptr:
            return ""
        return ptr.decode("utf-8")

    def recognize_raw(self, image_bytes: bytes, width: int, height: int,
                      channels: int = 3, prompt: Optional[str] = None) -> str:
        """Recognize text from raw pixel bytes.

        Args:
            image_bytes: Row-major grayscale/RGB/RGBA bytes-like data. At least
                         width*height*channels bytes are required; extras are ignored.
                         Noncontiguous views are copied in logical order.
            width:  Image width in pixels.
            height: Image height in pixels.
            channels: Number of channels (1=grayscale, 3=RGB, 4=RGBA).
            prompt: Optional prompt (None for default OCR prompt).

        Returns:
            The recognized text string, or empty string on failure.
        """
        buf = _vision_raw_pixels(image_bytes, width, height, channels)
        out_len = ctypes.c_int(0)
        prompt_bytes = prompt.encode("utf-8") if prompt else None
        ptr = self._lib.crispembed_granite_vision_recognize(
            self._ctx, buf, width, height, channels, prompt_bytes,
            ctypes.byref(out_len))
        if not ptr:
            return ""
        return ptr.decode("utf-8")

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_granite_vision_free(self._ctx)
            self._ctx = None


def _setup_lightonocr_signatures(lib):
    """Register ctypes signatures for crispembed_lightonocr_* functions."""
    lib.crispembed_lightonocr_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_lightonocr_init.restype = ctypes.c_void_p

    lib.crispembed_lightonocr_free.argtypes = [ctypes.c_void_p]
    lib.crispembed_lightonocr_free.restype = None

    lib.crispembed_lightonocr_recognize.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int)]
    lib.crispembed_lightonocr_recognize.restype = ctypes.c_char_p


class CrispLightOnOCR:
    """LightOnOCR — Pixtral ViT + Qwen3 decoder.

    Usage::

        locr = CrispLightOnOCR("lightonocr.gguf")
        text = locr.recognize("document.png")
        print(text)
    """

    def __init__(self, model_path: str, n_threads: int = 0, lib_path: Optional[str] = None):
        self._lib = _load_library(lib_path)
        _setup_lightonocr_signatures(self._lib)
        self._ctx = self._lib.crispembed_lightonocr_init(
            model_path.encode("utf-8"), n_threads)
        if not self._ctx:
            raise RuntimeError(f"Failed to load LightOnOCR model: {model_path}")

    def recognize(self, image_path: str) -> str:
        """Recognize text from a document image.

        Args:
            image_path: Path to the image file (JPG/PNG/BMP).

        Returns:
            The recognized text string, or empty string on failure.
        """
        import numpy as np
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        pixels = np.array(img, dtype=np.uint8)
        h, w = pixels.shape[:2]
        data = pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_len = ctypes.c_int(0)
        ptr = self._lib.crispembed_lightonocr_recognize(
            self._ctx, data, w, h, 3, ctypes.byref(out_len))
        if not ptr:
            return ""
        return ptr.decode("utf-8")

    def recognize_raw(self, image_bytes: bytes, width: int, height: int,
                      channels: int = 3) -> str:
        """Recognize text from raw pixel bytes.

        Args:
            image_bytes: Row-major grayscale/RGB/RGBA bytes-like data. At least
                         width*height*channels bytes are required; extras are ignored.
                         Noncontiguous views are copied in logical order.
            width:  Image width in pixels.
            height: Image height in pixels.
            channels: Number of channels (1=grayscale, 3=RGB, 4=RGBA).

        Returns:
            The recognized text string, or empty string on failure.
        """
        buf = _vision_raw_pixels(image_bytes, width, height, channels, rgb_intermediate=True)
        out_len = ctypes.c_int(0)
        ptr = self._lib.crispembed_lightonocr_recognize(
            self._ctx, buf, width, height, channels, ctypes.byref(out_len))
        if not ptr:
            return ""
        return ptr.decode("utf-8")

    def __del__(self):
        if hasattr(self, '_ctx') and self._ctx:
            self._lib.crispembed_lightonocr_free(self._ctx)
            self._ctx = None


def ocr_render(results: list, page_w: int, page_h: int, format: str = "text",
               lib_path: Optional[str] = None) -> str:
    """Render OCR results to text/hOCR/ALTO/PDF format.

    Args:
        results: list of dicts with keys: text, x, y, w, h, confidence.
        page_w: page width in pixels.
        page_h: page height in pixels.
        format: "text", "hocr", "alto", or "pdf".

    Returns:
        Rendered string (or PDF bytes as string for "pdf" format).
    """
    n = len(results)
    if n == 0:
        return ""
    lib = _load_library(lib_path)
    try:
        free_output = lib.crispembed_ocr_render_free
    except AttributeError:
        raise RuntimeError(
            "OCR rendering requires a native library with crispembed_ocr_render_free; "
            "update the native library") from None
    free_output.argtypes = [ctypes.c_void_p]
    free_output.restype = None
    _setup_ocr_render_signatures(lib)

    # Build C-compatible result array
    arr = (_CrispOcrResult * n)()
    text_bufs = []  # keep alive
    for i, r in enumerate(results):
        arr[i].x = r.get("x", 0)
        arr[i].y = r.get("y", 0)
        arr[i].w = r.get("w", 0)
        arr[i].h = r.get("h", 0)
        arr[i].confidence = r.get("confidence", 1.0)
        text_bytes = r.get("text", "").encode("utf-8")
        text_bufs.append(ctypes.c_char_p(text_bytes))
        arr[i].text = text_bufs[-1]
        arr[i].text_len = len(text_bytes)
        arr[i].orientation_corrected = int(r.get("orientation_corrected", 0))

    fmt = format.encode("utf-8")
    ptr = lib.crispembed_ocr_render(arr, n, page_w, page_h, fmt)
    if not ptr:
        return ""
    try:
        return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
    finally:
        free_output(ptr)
