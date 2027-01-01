"""Score the sealed Arabic joint checkpoint on evaluation-only UD and reviewed IAHLT."""

import argparse
import json
from pathlib import Path

import numpy as np

import arabic_split_choice as native
from arabic_joint_fit import FOLDER
from arabic_name_candidates import modern_pos
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_arabic_registers import evaluate
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, summarize


def score(rows, name, models, columns, *, raw):
    excluded, overlap = native.screen(rows, {'train', 'dev'})
    truth = [[tag if tag in POS else None for tag in row.tags] for row in rows]
    flat = np.asarray([tag for row in truth for tag in row], dtype=object)
    texts = [' '.join(row.forms) for row in rows]
    predictions, result, candidate_sets = {}, {}, {}
    for arm, model in models.items():
        logits, spans, _ = native.infer(model, texts, len(columns) + 4, False)
        candidates = columns[np.argsort(-logits, axis=1, kind='stable')[:, :3]]
        candidate_sets[arm] = np.any(candidates == flat[:, None], axis=1)
        guesses = native.split(candidates[:, 0], spans)
        predictions[arm] = guesses
        result[arm] = dict(all=summarize(rows, guesses, set()), screened=summarize(rows, guesses, excluded),
                           candidate_matches=int(candidate_sets[arm].sum()),
                           proper_name_candidates=int(np.count_nonzero(candidate_sets[arm] & (flat == 'PROPN'))))
        if raw:
            result[arm]['raw'] = evaluate(native.BINARY, 'ar', model, rows)
        print(name, arm, result[arm]['all']['correct'], result[arm]['candidate_matches'], flush=True)
    keep = [i for i in range(len(rows)) if i not in excluded]
    paired = {}
    for earlier, candidate in (('released', 'independent'), ('released', 'joint'), ('independent', 'joint')):
        data = (truth, predictions[earlier], predictions[candidate])
        paired[f'{earlier}_to_{candidate}'] = dict(all=compare(*data),
                                                  screened=compare(*[[seq[i] for i in keep] for seq in data]))
    return dict(models=result, overlap=overlap, paired=paired,
                released_and_joint_top_three_matches=int((candidate_sets['released'] | candidate_sets['joint']).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seal')
    args = parser.parse_args()
    fit = FOLDER / 'fit.json'
    check(digest(fit) == args.seal, 'joint fit changed before evaluation')
    receipt = read(fit)
    models = {'released': native.MODELS['released']}
    check(digest(models['released']) == receipt['inputs']['released'], 'wrong released GGUF')
    for arm, record in receipt['arms'].items():
        model = FOLDER / arm / 'ar-f32-head.gguf'
        check(digest(model) == record['weights'], 'unsealed model')
        models[arm] = model
    columns = native.vocabulary()
    tests = {}
    sources = read(MANIFEST) | read(SOURCES)
    reference = read(V3.parent / 'arabic-local-compose/scores.json')['treebanks']
    for dataset in ('padt', 'ar_pud'):
        rows, _ = inputs({'splits': {'test': sources[dataset]['splits']['test']}}, Path('data'))
        tests[dataset] = score(rows, dataset, models, columns, raw=True)
        check(tests[dataset]['models']['released']['all']['correct'] == {'padt': 22310, 'ar_pud': 16430}[dataset],
              'released supplied scores changed')
    rows, provenance = modern_pos()
    report = dict(seal=args.seal, tests=tests, modern_reviewed=score(rows, 'modern-review', models, columns, raw=False))
    report['modern_reviewed']['provenance'] = provenance
    report['joint_exceeds_current_research'] = all(
        tests[panel]['models']['joint'][scope]['correct'] > reference[panel][scope]['candidate_correct']
        for panel in tests for scope in ('all', 'screened')
    )
    report['joint_reaches_95_supplied'] = all(panel['models']['joint']['all']['pos'] >= .95 for panel in tests.values())
    (FOLDER / 'scores.json').write_text(json.dumps(report, indent=2) + '\n')
    print('both stronger research scores exceeded', report['joint_exceeds_current_research'], flush=True)


if __name__ == '__main__':
    main()
