# Latin BERT with Lewis & Short

This experimental CrispNLP helper predicts one of the first two top-level sections of a known dictionary article. The caller supplies a lemma for each occurrence. A prediction does not resolve other sections, homographs outside this inventory, or the choice of translation.

## Run locally

From tools/nlp, use a Python 3.11 environment with PyTorch, NumPy, safetensors, transformers and tokenizers. Tested with torch 2.11 and transformers 4.39.1. Check the [model card](https://huggingface.co/latincy/latin-bert) and [citation data](https://github.com/dbamman/latin-bert#word-sense-disambiguation) before use. The following explicit downloads need roughly 500 MB plus the Python environment. The helper checks file hashes before loading. Keep the generated index private and rebuild it when the encoder changes.

```sh
dir="$HOME/latin-bert-ls"
mkdir -p "$dir"
for file in config.json tokenizer.json model.safetensors
do
  curl -fL "https://huggingface.co/latincy/latin-bert/resolve/9059203ef18c6f284ef4524e15e325cfab567472/$file" -o "$dir/$file"
done
curl -fL https://raw.githubusercontent.com/dbamman/latin-bert/bce109234e387e4563b0f8f7296593e53350231d/case_studies/wsd/data/latin.sense.data -o "$dir/latin.sense.data"
python3 latin_wsd.py prepare "$dir"
python3 latin_wsd.py evaluate "$dir"
python3 latin_wsd.py serve "$dir"
```

The foreground helper binds only to 127.0.0.1 port 8766. Stop with Ctrl+C. CrispFolio open builds with Lewis & Short installed can use **Study this sentence → Glosses → Send this sentence to local Latin BERT**. Only use this with your own helper running. Anyone with local access can query it. Browser access defaults to https://crispstrobe.github.io and may need local network permission. Set --origin to a single trusted development origin if necessary. Only the sentence and requested word metadata are sent. There is no remote fallback.

Other applications can POST JSON to /v1/latin-senses or pipe the same object to python3 latin_wsd.py predict "$dir". Offsets are half-open UTF-8 bytes.

```json
{"text":"In urbe manet et in urbem venit.","tokens":[{"start":0,"end":2,"text":"In","lemma":"in"},{"start":17,"end":19,"text":"in","lemma":"in"}]}
```

The response identifies the model and dictionary. Each result repeats the target and supplies key, section and gap. The gap is a cosine difference, not a probability. Missing results mean abstention. Never transfer section numbers to another dictionary.

## Evaluation

Mean final-layer subwords represent each target with up to 32 pieces on either side. Predictions compare normalized class centroids for the same key. Require three training examples per class. Five folds use SHA-256 of the entire normalized citation, ignoring case, accents, punctuation, spacing and i/j and u/v variation. Collapse identical key/context pairs and exclude conflicting duplicates. This controls exact overlap across classifier folds. It does not exclude similar quotations or exposure in BERT pretraining.

Of 8,354 binary citations across 201 keys, 8,347 were evaluated. Training majority got 3,203 right, surface majority with training-majority fallback got 4,348, and Latin BERT got 6,407. This balanced dataset makes training-majority unusually weak. At a cosine gap of at least 0.02 the helper returned 6,093 suggestions, of which 5,106 were right compared with 3,411 for surface majority on those same cases. These figures precede reader article filtering. They measure dictionary citations only. Validate separately on annotated target editions before using automatic substitutions.

For a German index and joint server see [Georges 1843](GEORGES.md).
