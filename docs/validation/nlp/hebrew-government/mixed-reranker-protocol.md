# Mixed-source Hebrew POS reranking

The published general Q8 tagger and the upper-encoder continuation supply
native UPOS scores. Retain the general tagger's top choice and rank four
other tags by the smaller score drop from either model's best tag. A
linear ranker learns from the native scores and per-tag biases. The lexical
arm also learns from the unpointed word, its spelling edges, nearby words
and neighboring general-model tags. The two arms use the same shortlist.

Fit with the original first-party government training split, screened
Knesset replay and the permissive PostRab training works. Conditional
cross-entropy uses only words with a reference tag in the shortlist.
Government and Knesset each contribute 40% of the objective and PostRab
contributes 20%. For lexical evidence, exclude the evaluated examples'
fold from the training counts. Split government by document, Knesset by
blocks of 40 original consecutive sentence indices and PostRab by whole
work. Both frozen native models previously saw parts of the training data.

Pick the regularization weight and minimum score gain on the original
government development set. Require no lost correct tags relative to the
general Q8 on Knesset and Sefer HaChinuch development sets. A setting must
improve government development accuracy to replace the native decision.
Prefer stronger regularization and a higher score threshold on ties.
Preserve any native release decisions that differ from its raw score
argmax.

The new audit selects the pinned catalogue's research abstracts in the
science ministry domain. These documents are evaluation-only because their
individual authors and reuse terms have not been verified. Exclude every
document and exact or four-word text match from all four earlier
government projections, the existing external overlap checks and the
actual Knesset and PostRab replay. Require at least 80 sentences and write
the audit digest before inference. [Pinned source selection](sources.json)

Report the new research panel separately from earlier government panels.
Measure transfer on Knesset, Rashi and Maharil, and PostRab miscellaneous.
Default integration requires at least 95% on the research and
107-document government panels and no loss in correct tags on all three
transfer checks. [Earlier Q8 continuation](context-validation.json)
