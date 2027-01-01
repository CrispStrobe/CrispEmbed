# Arabic POS after prepositions and verbal particles

This experiment asks whether an exact grammatical cue can help the native tagger choose among close alternatives. The previous contextual fit saw the neighboring tags. Here the cue is a specific Arabic spelling with a matching native POS immediately before the target within the same input row. [Natural noun–verb context fit](../arabic-natural-pos/README.md) · [Incumbent token-shape comparison](../arabic-shape-pos/README.md)

A listed preposition can favor NOUN over VERB or X. An explicit verbal particle such as لم or سوف can favor VERB over NOUN, ADJ or X. The change needs support from the released top three and can act only on a decision the previous selector preserves from the released tagger. Changing X additionally requires ChainBank headword or inflection evidence and at least one other native vote. Token spans stay fixed.

The fit counts each cue on permitted replay separately for modern and literary text, omitting exact normalized modern development sentences. The initial measure counted all grammatical categories after a cue. None of the 17 supported cues had a minimum reliability of 0.85 across both registers. The follow-up measures reliability among the specific tag alternatives each rule can change and records the unconditional counts for comparison. Each register needs at least eight observed labelled targets among those alternatives.

The selector chooses floors between 0.85 and 0.98, zero to two other native votes, and optional lexical corroboration on the non-X decisions. It requires a positive net gain across four development folds, with no negative fold. The folds are two overlap-screened Hindawi works, the modern replay and contributor-disjoint Tatoeba development labels. The Tatoeba labels are model-assisted. Both treebanks and the Al-Ansari and independently reviewed IAHLT audits enter only after the fit is sealed.

## Results

Conditional support puts 13 of the 17 cues at or above the 0.85 floor in both registers. Before the reliability, vote and lexical gates, the modern replay's proposed noun corrections would fix 11 tags and break 132. Every calibrated setting has zero or negative gain in each fold. Both families abstain.

The sealed result reproduces 22,348 of 23,537 correct supplied PADT tags and 16,448 of 20,747 PUD tags, with exact-span and POS F1 of 94.91% and 62.29%. The overlap-screened and independent passage results match the preceding stage. Three native tests passed on Colab CPU. [Sealed fit](fit.json) · [Paired scores](scores.json)

## Reproduce

Restore the earlier natural and token-shape artifacts and checksums. Run the native Arabic contract, classical and tree targets before the comparison. [Pinned inputs and native build](../arabic-natural-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_grammar_pos.py
seal=$(sha256sum ar.grammar-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_grammar_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
