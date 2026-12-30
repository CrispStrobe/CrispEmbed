# Focused contextual Hebrew POS corrections

The previous website audit found 2,327 errors between nouns,
adjectives and verbs. Compare two small residual classifiers on that
specific decision. Freeze the published and contextual Q8 models and
the two-seed neural reranker. The local arm sees the same candidate
features and frozen neural scores. The context arm also sees the
frozen neural tag distributions two words in each direction. Zero-pad
this context at sentence boundaries.

Train both arms on the same government, Knesset and historical Hebrew
rows, with the original 40%, 40% and 20% source weights. Use positions
where the frozen neural choice is within the three-class group, at
least two eligible candidates are in the group and the gold tag is
among those candidates. At inference, retain the native overrides,
the same shortlist and all decisions outside the three-class group.
Estimated lexical counts exclude each training example's fold.
The frozen upstream scorers already saw parts of the training data.

Tune the epoch and score-gain threshold on the original government
development set. Require strict improvement over the independent
neural ranker and preserve the higher of its and the general
checkpoint's correct-tag counts on Knesset and Sefer HaChinuch
development. Prefer the earlier epoch and then the higher threshold
on ties.

Use the official IAHLT Wiki r2.18 test split as an additional independent
evaluation source. The CC BY-SA 4.0 annotation enters no training,
feature fitting or checkpoint selection. Reuse the written-word
projection from the native evaluator and screen exact passages and
four-word sequences against every earlier government projection, the
released training inputs, all IAHLT Knesset splits and PostRab. Require
160 passages from at least four articles. Seal the audit before native
scoring. [Wiki source pin](wiki-source.json)

Report the previously evaluated website and research references as
comparison panels. Check transfer on IAHLT Knesset, Rashi and Maharil
and PostRab miscellaneous. Default integration requires 95% on the
Wiki and website audits and preservation of the released general
model's correct-tag counts on all three transfer checks.
