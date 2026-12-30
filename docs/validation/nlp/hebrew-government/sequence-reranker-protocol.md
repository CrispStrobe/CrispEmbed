# Sentence-level decoding for Hebrew POS

Freeze the two native Q8 checkpoints and the two-seed nonlinear
reranker. Use its five candidate scores per token as emissions. Learn a
shared transition matrix for consecutive POS tags with sentence-start
and sentence-end scores. Compare Viterbi decoding with the most probable
tag at each position under the same sentence model.

Fit only the transitions on the same government, Knesset and historical
Hebrew supervision as the independent reranker. For a known tag in the
shortlist, restrict that position to the observed tag in the training
likelihood. Marginalize positions with no annotation or with a tag
outside the shortlist. Five-fold spelling and context counts exclude the
current training group, as in the earlier fit. The frozen upstream
scorers already saw parts of the training data.

Tune the epoch and transition scale on the original government
development set. Each decoding method must improve on the independent
neural fit there. Preserve the higher of the neural and general Q8
correct-tag counts in Knesset and Sefer HaChinuch development. Prefer
the earlier epoch and then the smaller scale on ties. Use the independent
neural predictions in a sentence when the published tagger's native
decision differs from its first raw tag at any position.

The new audit selects the generic website source group in the same pinned
Academy snapshot. Its catalogue records are primarily from the Aliyah
and Integration and Environmental Protection ministry domains. Reserve
the group for evaluation since individual origin and reuse permissions
are unverified. Screen exact passages and four-word overlap with all six
earlier government projections, the released model’s exclusions, all
IAHLT Knesset splits and the PostRab source and replay. Require at least
60 passages and seal the audit before native scoring. [Source manifest](sources.json)

Report the new website audit, the prior Knesset website and research
audits, the earlier 18-document government audit and the three transfer
controls. Compare paired changes against the independent neural
decisions. Default integration requires 95% on the new panel and the
research abstracts and preservation of the released general model’s
correct-tag counts on the three transfer controls.
[Independent reranker](neural-reranker-validation.json)
