# Hebrew government POS reranker audit

The experiment keeps the earlier government Q8 tagger fixed. It fits two
linear rerankers over the native model’s top three UPOS scores. The spelling
arm uses the unpointed word and its two- and three-character prefixes and
suffixes. The context arm adds the surrounding word forms and the native POS
predictions at those positions. Both retain the native score margin and learn
a per-tag bias. A token keeps its native decision when the runtime outputs
a tag other than the first raw candidate.

The lexical and context counts exclude the current training document’s
fold. Inference uses counts pooled over the full original government
training split. The existing encoder and POS projection already saw that
split. Both rerankers minimize conditional cross-entropy over training
examples where the reference tag appears in the three candidates. The
original government development set selects the regularization weight by
accuracy. The stronger penalty wins a tie.

The new audit selects agriculture research and strategy, forestry,
agricultural planning, the open statute book, and the transport and
environment ministries’ websites. It excludes every document and every
exact or shared four-word sequence in the original government projection
and the entire earlier reservation. It also checks the previous modern
Hebrew and historical exclusion sources. The audit must retain at least
80 sentences. Its receipt pins the selected sources, the snapshot and the
evaluation bytes before native scoring. The earlier government panels,
Knesset and Rashi and Maharil are transfer controls. [Source manifest](sources.json)

Report native and reranked written-word accuracy, paired sentence-bootstrap
intervals, per-tag counts and raw candidate coverage. A candidate needs at
least 95% written-word accuracy on the new audit and must preserve the
published general model’s correct-tag counts on Knesset and Rashi and
Maharil before it is eligible for native integration. Candidate coverage
measures how often the reference appears in the list of alternatives.
