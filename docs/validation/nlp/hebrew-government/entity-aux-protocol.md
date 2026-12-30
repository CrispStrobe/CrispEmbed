# Hebrew POS with auxiliary entity supervision

Freeze the two native Q8 models and the independent neural reranker.
Use the same five candidates and training-only lexical features.
Project each candidate into a shared token representation and apply
two contextual convolution layers with dilations one and two. The
model learns a residual over the independent scores. Keep sentence
padding separate from real tokens.

Compare the same sentence model trained with POS only and with an
auxiliary entity-type loss. Both use the same initialization, batches,
POS targets and 40% government, 40% Knesset and 20% historical source
weights. Project the pinned Knesset training BIOSE annotations onto the
same screened written words as the POS rows. The auxiliary targets are
outside, person, place and organization. The place class includes GPE.
Mask ambiguous, unsupported and unaligned annotations. The entity loss
has weight 0.25. It uses no Wiki or gazetteer annotations.

Select epochs and score-gain thresholds on the original government
development set. Require strict improvement over the independent neural
ranker and preserve the higher of its and the published model's
correct-tag counts on Knesset and Sefer HaChinuch development.
Prefer earlier epochs and then higher thresholds on ties. The native
published overrides retain their original decisions.

The new independent audit takes 16 article IDs from the IAHLT Wiki r2.18
file named as the upstream training split. For this experiment the
entire file is evaluation-only. Exclude articles from the two earlier
Wiki files, then select by a fixed hash of the ID. Screen exact passages
and four-word overlaps against every earlier government projection,
the released input exclusions, Knesset, PostRab and both prior Wiki
files. Require at least 240 passages across twelve articles after
screening. Seal before native scoring. [Audit source](wiki-entity-source.json)

Report the new Wiki audit, earlier Wiki test, website documents and
research abstracts. Use Knesset, Rashi and Maharil, and PostRab
miscellaneous as transfer checks. On Knesset, report auxiliary entity
scores on uniquely projected BIOSE types where a checkpoint qualifies.
Default integration requires 95% on the new Wiki and website audits
and preservation of the released POS counts on all three transfer
controls. [Pinned Knesset source](../../../../tools/nlp/ud_sources.json)
