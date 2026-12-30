# Nonlinear residual for Hebrew POS reranking

Keep the two native Q8 checkpoints, five-tag shortlist, spelling and
context features and mixed training weights from the published
[linear comparison](mixed-reranker-protocol.md). Freeze the selected
linear scores. Fit a shared 48-unit GELU layer with a scalar output on top
of each candidate's features and general-model margin. Initialize the
output layer to zero. The same candidate scores and cross-fold lexical
tables feed the linear reference and the residual.

Train two seeds for ten epochs with 512 examples per batch. Use the same
source weighting and conditional cross-entropy over candidates. Average
both residuals at inference. The candidate must beat the linear choice
by a minimum margin to change it. Select the epoch and margin on the
existing government development split. Require at least the higher of the
published general and linear reranker correct-tag counts on Knesset and
Sefer HaChinuch development. A setting must improve on the linear
government result. Prefer the earlier epoch and then the higher margin
on ties.

Reserve the Knesset website documents in the pinned Academy government
snapshot. This is a separate register from the IAHLT Knesset test. Screen
document IDs, exact passages and four-word overlap with the entire earlier
government projections, the released model's exclusion sources, all
IAHLT Knesset splits and the PostRab source and replay. Seal the evaluation
before producing native scores and require at least 80 retained
sentences. The new website sample enters evaluation only.
[Source manifest](sources.json)

Report the new website audit, the research abstracts, the earlier
18-document government audit, Knesset, Rashi and Maharil, and PostRab
miscellaneous. Compare with the published general Q8 and the linear
reranker. Report candidate coverage, paired accuracy changes and changes
by tag. Default integration requires 95% on the new audit and research
abstracts and preservation of the released general model's correct-tag
counts on all three transfer panels.
