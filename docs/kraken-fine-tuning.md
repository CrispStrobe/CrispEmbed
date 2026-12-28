# Train a line model with Kraken, read with CrispEmbed

Kraken trains, CrispEmbed reads: both give the same text
([measured](../tests/results/htr/kraken-fine-tuning/README.md)). In that test, 245 lines of
newspaper print taught the model the rules of the transcription, such as `ſ` for the long s,
but it did not read better otherwise. Training for a new hand is not measured yet.

1. **Correct lines.** In CrispFolio, read the pages, correct the text and, with "Edit
   lines", baselines and outlines. Export PAGE XML and unpack the archive next to the page
   images; each file names its image. eScriptorium and Transkribus export PAGE XML, too.
   Kraken trains on the outlines as they are, so correct those that cut letters off.
2. **Train.** Install [Kraken](https://kraken.re) 7.3 and download
   [`kraken-ppocrv6-small`](https://huggingface.co/small-models-for-glam/kraken-ppocrv6-small)
   (Apache-2.0). Then:

   ```sh
   ketos -d cpu --threads 4 train -f page -i model.safetensors -u NFD --resize union \
     -q fixed -N 6 -r 0.0001 -B 4 -p 0.9 -o tuned pages/*.xml
   ```

   `--resize union` keeps the characters the model knows and adds new ones. `-p 0.9` holds
   back a tenth of the lines to pick the best epoch. With a graphics card, use `-d cuda:0`
   and more epochs. 245 lines took 34 minutes on three processor threads.
3. **Convert.**

   ```sh
   python models/convert-ppocrv6-to-gguf.py --model-dir tuned/best_0.9710.safetensors --output tuned.gguf
   ```

   The number in the file name is the accuracy on the lines held back.
4. **Read.** Use `tuned.gguf` as the line recognizer, for example in CrispFolio:
   `folio transcribe scans/ --recognizer=tuned.gguf --segmenter=blla.gguf`.

Keep some corrected pages out of the training and compare both models on them. A model
trained on one typeface can become worse on others, and small differences in spelling rules
can hide that.
