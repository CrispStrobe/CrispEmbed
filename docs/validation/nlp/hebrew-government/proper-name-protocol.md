# Hebrew proper-name evidence

The earlier Wiki test found 350 proper nouns tagged as common nouns.
Compare two corrections limited to decisions between those two tags.
Both start from the same independent neural reranker and frozen Q8
models. A scorer can consider either noun tag even when the previous
shortlist omits it. The published tagger's native overrides and the
neural ranker's decisions outside the noun pair are preserved.

Both arms use the two native score sets, lexical features from the
existing cross-fold training evidence and nearby frozen tag distributions.
The gazetteer arm additionally checks Hebrew given and family names in
Wikidata, place aliases in GeoNames and the existing STEPBible headwords.
It checks exact spellings, spans of two to five written words and a
single leading Hebrew clitic letter. Names supply model features.
They do not assign a gold tag or force a prediction.

Fit with the same government, Knesset and historical partitions as
the independent neural reranker. The three sources contribute 40%,
40% and 20% of the objective. Within each, weight common noun examples
at 60% and proper noun examples at 40%. Include tokens only when
the reference and prior prediction are inside the two-tag group.
The upstream scorer already saw parts of the training input.

Select epochs and confidence thresholds on the original government
development set. Require strict improvement over the independent
ranker and preserve the higher of its and the published model's
correct-tag counts on Knesset and Sefer HaChinuch development.
Prefer earlier epochs and then higher thresholds on ties.

Use the official IAHLT Wiki r2.18 development file as a separate
evaluation-only audit. Screen exact and four-word overlap with the
original model's training inputs, earlier government projections,
all Knesset splits, PostRab, and the original Wiki test. Exclude every
article represented in the original Wiki test. Require 160 passages
across at least four articles and seal the audit before inference.
Neither Wiki split contributes text or annotations to training,
the gazetteer or model selection. [Wiki source pin](wiki-name-source.json)

Report the new Wiki audit separately from the prior Wiki test,
website audit, research abstracts and transfer controls. Default
integration requires at least 95% on the new Wiki and website audits
and preservation of the released model's counts on all three
transfer checks.
