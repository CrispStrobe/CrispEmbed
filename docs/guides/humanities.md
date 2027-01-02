# CrispEmbed in digital humanities

[Guide index](README.md) · [CrispFolio case studies](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/CASE_STUDIES.md)

## Compare two proposed readings

The Arabic string ذهب can receive different vowels. In the sentence below a reader will ordinarily take it as the verb “went”. Compare predictions before consulting a pointed edition. From a [build](installation.md) with the relevant models available, run

```sh
./build/crispembed --auto-download --diacritize ichkil "ذهب الولد إلى المدرسة"
./build/crispembed --auto-download --diacritize crisp-tashkeel "ذهب الولد إلى المدرسة"
```

Keep the input fixed. Record the vowel on the last letter of the verb and the first vowel of المدرسة separately. A difference in a case ending and a difference in the lexical reading are distinct errors.

A related check used the **CrispFolio 0.3.0+3 CLI** in a library with no donor texts. These are observations from that application, whose selection rules may differ from a direct runtime call.

| Model in CrispFolio | First reading of ذهب | What to check |
|---|---|---|
| [Ichkil](https://huggingface.co/cstr/ichkil-GGUF) | ذَهَبَ | Compare the verb and the following subject. |
| [Experimental CrispTashkeel](https://huggingface.co/cstr/CrispTashkeel-GGUF) | ذَهَبِ | The intended ذَهَبَ also appeared among the uncalibrated alternatives. |

One sentence illustrates a disagreement. For corpus evidence consult the [vowel experiments](../validation/nlp/vowels/README.md). [Crisp Diacritics](https://github.com/CrispStrobe/crisp-diacritics) supplies a separate OpenType display method.

## From scan to a citable passage

1. Choose a page with permission to process it. Make a short diplomatic transcription with line breaks, including an abbreviation and a marginal note if present.
2. Select a [recognizer](documents.md) appropriate to the script and unit of input. A line recognizer requires segmented lines. Check layout separately from spelling.
3. Preserve the image reference, model file and raw reading. In [CrispFolio](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/LOCAL_OCR.md), compare line coordinates with the image before preparing a reading edition.
4. For a known translation, test [retrieval](retrieval.md) against the full candidate collection. Record the expected passage's rank, then review the [word links](../word-alignment.md) in context. A high score alone cannot identify the translator's source.

CrispFolio's [browser print exercise](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/WEB_OCR.md) uses Tesseract.js. Native CrispEmbed OCR and browser OCR have different model requirements.
