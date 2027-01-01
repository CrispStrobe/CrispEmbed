"""CrispEmbed — lightweight text embedding via ggml."""

from ._binding import (
    set_gpu_backend,
    set_offline,
    is_offline,
    accept_biometric_use,
    CrispEmbed, WordLink, CrispVit, CrispFace, CrispFacePipeline, CrispClipText,
    CrispOcrModel, CrispMathOcr, CrispOcrPipeline, CrispOcrOrchestrator, CrispPreprocess, OCR_ENGINE_TELEOCR, OCR_ENGINE_UNLIMITED_OCR, OCR_ENGINE_MINICPM_OCR, OCR_ENGINE_MINERU25_PRO, OCR_ENGINE_OXR, OCR_ENGINE_LECTOR, OCR_ENGINE_WARAQA, OCR_ENGINE_HEOCR, OCR_ENGINE_PYLAIA, OCR_ENGINE_MUHARAF, OCR_ENGINE_HEOCR_CRNN, OCR_ENGINE_EYNOLLAH,
    CrispLayout, CrispTextDetect, CrispNER, CrispKIE, CrispLiLT,
    CrispTextLID, CrispTruecaser, CrispScanCleanup, CrispTableParse,
    CrispTextSr, CrispTbsrnSr, CrispPanSr, CrispHatSr, CrispDatSr,
    CrispSafmnSr, CrispEsrganSr, CrispSwinirSr,
    CrispRestormer, CrispScunet, CrispAdaIR, CrispInstructIR,
    CrispPix2Struct, CrispGraniteVision, CrispLightOnOCR, CrispSam2,
)
from ._arabic import CrispArabic, CrispNLP
from ._moedern_text import CrispMoEdern
from ._mineru import CrispMinerU
from ._oxr import CrispOXR
from ._oxr_layout import CrispOXRLayout

from ._systemone import CrispSystemOne
from ._marker import CrispMarker
from ._doc_split import CrispDocSplit, SplitDocument
from ._diacritizer import CrispDiacritizer, MarkedLetter, MarkedText, MarkedWord, MarkedWords

__all__ = [
    "CrispArabic",
    "CrispNLP",
    "CrispDiacritizer",
    "MarkedLetter",
    "MarkedText",
    "CrispDocSplit",
    "SplitDocument",
    "CrispMarker",
    "CrispSystemOne",
    "CrispMoEdern",
    "CrispMinerU",
    "CrispOXR",
    "CrispOXRLayout",
    "set_gpu_backend",
    "set_offline",
    "is_offline",
    "accept_biometric_use",
    "CrispEmbed", "WordLink", "CrispVit", "CrispFace", "CrispFacePipeline", "CrispClipText",
    "CrispOcrModel", "CrispMathOcr", "CrispOcrPipeline", "CrispOcrOrchestrator", "CrispPreprocess", "OCR_ENGINE_TELEOCR", "OCR_ENGINE_UNLIMITED_OCR", "OCR_ENGINE_MINICPM_OCR", "OCR_ENGINE_MINERU25_PRO", "OCR_ENGINE_OXR", "OCR_ENGINE_LECTOR", "OCR_ENGINE_WARAQA", "OCR_ENGINE_HEOCR", "OCR_ENGINE_PYLAIA", "OCR_ENGINE_MUHARAF", "OCR_ENGINE_HEOCR_CRNN", "OCR_ENGINE_EYNOLLAH",
    "CrispLayout", "CrispTextDetect", "CrispNER", "CrispKIE", "CrispLiLT",
    "CrispTextLID", "CrispTruecaser", "CrispScanCleanup", "CrispTableParse",
    "CrispTextSr", "CrispTbsrnSr", "CrispPanSr", "CrispHatSr", "CrispDatSr",
    "CrispSafmnSr", "CrispEsrganSr", "CrispSwinirSr",
    "CrispRestormer", "CrispScunet", "CrispAdaIR", "CrispInstructIR",
    "CrispPix2Struct", "CrispGraniteVision", "CrispLightOnOCR", "CrispSam2",
]
# Tracks /VERSION (the C library version). Wheel CI copies the freshly built
# libcrispembed.{so,dylib,dll} + ggml siblings alongside this file.
__version__ = "0.17.23"
