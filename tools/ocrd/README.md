# ocrd-crispembed

An [OCR-D](https://ocr-d.de) processor that finds and reads the text lines of
historical print with [Eynollah's models in CrispEmbed](../../docs/eynollah.md). It needs the `crispembed` program
and the two converted models, but no TensorFlow or GPU.

```bash
pip install ./tools/ocrd
ocrd-crispembed-recognize -I OCR-D-IMG -O OCR-D-OCR \
  -P textline_model /models/textline.gguf -P ocr_model /models/ocr.gguf
```

The output has text regions, reading order, line outlines, baselines and text with
confidence. Existing text regions are replaced. The processor uses the cropped and
deskewed image if earlier steps made one. Cropping is worthwhile when the scan shows
the edge of the facing page, because its text is read too.

`ocrd-crispembed-recognize --help` lists the other parameters.
