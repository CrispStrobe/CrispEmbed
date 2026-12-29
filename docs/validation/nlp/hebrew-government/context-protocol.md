# Contextual Hebrew POS continuation

Compare two continuations from the distilled general Hebrew POS weights.
Both use the same fixed splitter and replay the same batches of government,
Knesset and historical Hebrew. One updates the UPOS classifier. The other
also updates the last sentence BiLSTM, its highway and gate projections, and
the UPOS hidden layer. The character encoder, lower sentence layer, vocabulary
and syntax and entity heads stay fixed.

Each of the six epochs uses 60 optimizer updates with batch size 16. The
three loss streams use 50% Knesset, 32% government and 18% historical
Hebrew. The historical stream uses the screened CC BY 4.0 PostRab training
works. The government stream uses the first-party document split from the
original comparison. Only training data enters the optimizer. Surface
targets have weight one. An aligned literal component supplies a target
with weight 0.35 when the component has no surface target.

Both arms start at the same weights and share the same batch order and
optimizer settings for the classifier. Tuning uses government development
accuracy. The checkpoint must retain Knesset and Sefer HaChinuch development
accuracy within one percentage point of their initial values. The earlier
checkpoint wins ties. [Prior government fit](validation.json) ·
[Modern and historical replay](../hebrew-clitics/historical-specialist.json)

The fresh evaluation projects separately identified ministry offices and
publications from the pinned government snapshot. It excludes every document
and exact or four-word text match from the entire original government
projection, the two complete earlier reservation projections and the existing
external overlap checks. Require at least 40 sentences before scoring.
Use the earlier sealed government reranker audit and the original government
test as comparison panels. Evaluate on Knesset, Rashi and Maharil and the
PostRab miscellaneous passages for transfer. [Source manifest](sources.json)

Run the native POS comparison in F32 and Q8. Preserve the F32 mixer and
syntax projections, confirm zero changes outside the POS tensors and
record both score drift and changed tags. A candidate needs at least 95%
on both the new government audit and the 107-document government audit,
and must retain the general model’s correct-tag counts on Knesset and both
historical controls before default integration.
