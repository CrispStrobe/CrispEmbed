# Hebrew government morphology for POS

The Israel National Digital Agency and the Academy of the Hebrew Language publish a morphologically annotated modern Hebrew corpus. Version 7 contains about 350,000 words and includes literal and rewritten multiword analyses with Universal POS, lemmas and morphological features. The document inventory identifies government writing, including Bank of Israel economic communications, agricultural guidance and public-service material. [Catalogue](https://data.gov.il/datasets/cio/corpus) · [Resource pins](sources.json)

The catalogue lists Other (Open). The portal’s dataset license permits redistribution, adaptation and commercial use with attribution and excludes third-party rights. The projection selects four identifiable first-party source groups. The Knesset entries are outside this source selection. [Portal terms](https://data.gov.il/he/terms-of-use)

For a multiword token the converter assigns written-word POS only if one component carries a lexical tag from the selected classes. Multiword tokens without a unique lexical representative are left unlabelled. Literal split supervision requires the component spellings to concatenate to the original token. The result uses the historical Hebrew experiment’s written-word record format and carries no dependency annotations.

The first 3,000 datastore rows yield 29 complete sentences from seven Bank of Israel documents. The pilot has 1,286 written words, 1,226 projected POS targets and 540 literal splits with a representative tag. Those counts measure the projection. Full corpus coverage, overlap with the released model’s training inputs and native accuracy still need measurement. [Pilot receipt](pilot.json)

## Reproduce the pilot

The catalogue’s datastore API serves text and metadata independently. Fetch rows in ascending datastore order. Pass consecutive pages in the same order when extending the snapshot. The converter records input hashes and excludes the final incomplete sentence from a partial snapshot.

```sh
api=https://data.gov.il/api/3/action/datastore_search
curl -fsSG "$api" \
  --data 'resource_id=3b7b5db5-4198-4499-9a6c-568f9b3d154e' \
  --data 'limit=2000' -o metadata.json
curl -fsSG "$api" \
  --data 'resource_id=10a77ebc-5992-4a5d-b65c-e3a6932d9a0f' \
  --data 'limit=3000' --data 'records_format=csv' \
  --data-urlencode 'sort=_id asc' -o annotations.json
python tools/nlp/hebrew_government_source.py metadata.json he.government-pilot.jsonl annotations.json
```
