"""Run against a shared library with Arabic enabled. Supply library and GGUF paths."""
import sys
import os

from crispembed import CrispArabic

lib, model = sys.argv[1:]
os.environ["CRISPEMBED_ARABIC_NLP"] = "0"
try:
    CrispArabic(model, lib_path=lib)
except RuntimeError as err:
    assert "CRISPEMBED_ARABIC_NLP" in str(err)
else:
    raise AssertionError("disabled pipeline accepted a model")

os.environ["CRISPEMBED_ARABIC_NLP"] = "1"
with CrispArabic(model, lib_path=lib) as pipeline:
    doc, empty = pipeline.pipe(["سافر أحمد إلى القاهرة.", ""])
    assert empty["tokens"] == []
    assert doc["tokens"][0]["pos"] == "VERB"
    assert doc["entities"][0]["label"] == "PER"
    try:
        pipeline("word\0")
    except ValueError:
        pass
    else:
        raise AssertionError("embedded NUL accepted")
pipeline.close()
try:
    pipeline("test")
except RuntimeError:
    pass
else:
    raise AssertionError("closed pipeline still usable")
print("Python ABI passed")
