"""Calibrate the archived local neural Arabic ranker over the current selector."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import arabic_chainbank_pos as chainbank
import arabic_context_prior as context
import arabic_context_rank as rank
import arabic_grammar_pos as grammar
import arabic_natural_pos as natural
import arabic_shape_pos as shape
import arabic_split_choice as splitters


FIT = Path('ar.local-compose-fit.json')
SCORES = Path('ar.local-compose-scores.json')
RANK_SHA = 'a1e9a9af9700a6330321d4034aa460fe871b34bf24cac8a58efb98ab0c459a27'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grammar-seal', required=True)
    parser.add_argument('--evaluate-seal')
    parser.add_argument('--audit-archive', type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error('evaluation requires the sealed fit and pinned audit archive')
    check, digest, read = grammar.check, grammar.digest, grammar.read
    check(digest(rank.SEALED) == RANK_SHA, 'wrong local ranker fit')
    check(digest(grammar.SEALED) == args.grammar_seal, 'wrong grammar incumbent fit')
    archived_score = read(grammar.SCORES)
    check(archived_score['seal'] == args.grammar_seal, 'wrong grammar incumbent scores')
    earlier, grammatical = read(shape.PRIOR), read(grammar.SEALED)
    check(digest(shape.PRIOR) == shape.PRIOR_SHA and digest(grammar.PRIOR) == grammar.PRIOR_SHA,
          'wrong lexical or shape incumbent')
    check(grammatical['inputs']['scorer'] == digest(Path(grammar.__file__)), 'wrong grammar evaluator')
    base, _, pins = context.initialize()
    columns = splitters.vocabulary()
    rank_config = read(rank.SEALED)
    check(rank_config['columns'] == columns.tolist() and digest(rank.DATABASE) == rank_config['morphology']
          and digest(splitters.MODELS['released']) == rank_config['model'],
          'wrong local ranker inputs')
    models, center, scale, _ = rank.restore('local', rank_config['arms']['local'])
    heads = chainbank.load()
    inflected, _ = natural.generated(heads)
    groups, _ = natural.reviewed()
    old_gate = read(natural.INCUMBENT)['gates']['lexicon']
    pins.update(grammar_fit=args.grammar_seal, grammar_scores=digest(grammar.SCORES),
                local_fit=RANK_SHA, local_evaluator=digest(Path(rank.__file__)), scorer=digest(Path(__file__)))

    def proposals(rows, *, raw=False):
        view = natural.capture(base, columns, rows, heads, old_gate, raw=raw)
        tags = view.panel.base.copy()
        for family, gate in earlier['gates'].items():
            if gate is not None:
                panel = (natural.contextual(view, earlier['training']) if family == 'context'
                         else natural.dictionary(view, inflected, 'inflected'))
                edits = natural.mask(panel, family, **gate)
                tags[edits] = panel.target[edits]
        if any(grammatical['gates'].values()):
            view = replace(view, panel=replace(view.panel, base=tags.copy()))
            panel, supported = grammar.candidates(view, grammatical['evidence'], heads, inflected)
            for label, gate in grammatical['gates'].items():
                if gate is not None:
                    tags[grammar.selected(panel, supported, label, **gate)] = label
        panel, _ = rank.encode(rows, columns, raw=raw)
        check(panel.positions == view.panel.native.split.positions and np.array_equal(panel.tags[:, 0], view.panel.first),
              'ranker and incumbent tokenize differently')
        matrix = rank.score_candidates(panel, 'local', models, center, scale)
        index = np.arange(len(matrix))
        best = matrix.argmax(axis=1)
        target = panel.tags[index, best + 1]
        possible = (tags == view.panel.first) & ~np.isin(tags, grammar.dual.PROTECTED) & (target != tags)
        result = replace(view.panel, base=tags, target=target, reliability=matrix[index, best],
                         votes=np.count_nonzero(view.voters == target, axis=0))
        return result, possible

    def selected(panel, eligible, gate):
        return eligible & (panel.reliability > gate['margin']) & (panel.votes >= gate['votes'])

    if not args.evaluate_seal:
        folds, screening = grammar.dual.lit_panels()
        folds['modern-replay'] = grammar.dual.modern_panel()
        folds['tatoeba-reviewed'] = groups['dev']
        trials = [dict(margin=margin, votes=votes) for margin in rank.THRESHOLDS for votes in (0, 1, 2)]
        curves = {}
        for name, rows in folds.items():
            panel, eligible = proposals(rows[:900])
            curves[name] = [grammar.tally(panel, selected(panel, eligible, gate)) for gate in trials]
            print('calibrated', name, flush=True)
        viable = [(gate, rs) for gate, rs in zip(trials, zip(*curves.values(), strict=True), strict=True)
                  if min(result['gain'] for result in rs) >= 0 and sum(result['gain'] for result in rs) > 0]
        best = max(viable, key=lambda pair: (sum(row['gain'] for row in pair[1]),
                                            -sum(row['broken'] for row in pair[1]),
                                            pair[0]['margin'], pair[0]['votes']), default=None)
        FIT.write_text(json.dumps(dict(inputs=pins, screens=screening, trials=trials, curves=curves,
                                       gate=best[0] if best else None), indent=2) + '\n')
        print('sealed', digest(FIT), best, flush=True)
        return

    check(digest(FIT) == args.evaluate_seal and read(FIT)['inputs'] == pins, 'wrong composition fit')
    gate = read(FIT)['gate']

    def apply(rows, *, raw=False):
        panel, eligible = proposals(rows, raw=raw)
        if gate is None:
            return replace(panel, target=panel.base.copy())
        return replace(panel, target=np.where(selected(panel, eligible, gate), panel.target, panel.base))

    report = dict(seal=args.evaluate_seal, treebanks={}, al_ansari={})
    manifest = read(grammar.MANIFEST) | read(grammar.SOURCES)
    for name in grammar.EXPECTED:
        pin = {'splits': {'test': manifest[name]['splits']['test']}}
        rows, _ = grammar.inputs(pin, Path('data'))
        for row in rows:
            row.tags = [tag if tag in grammar.POS else None for tag in row.tags]
        panel = apply(rows)
        excluded, coverage = splitters.screen(rows, {'train', 'dev'})
        full = grammar.previous.surface(panel)
        screened = grammar.previous.surface(panel, excluded)
        raw = grammar.previous.raw_f1(apply(rows, raw=True))
        old = archived_score['treebanks'][name]
        for actual, ref in ((full, old['all']), (screened, old['screened'])):
            check((actual['baseline_correct'], actual['tokens']) == (ref['candidate_correct'], ref['tokens']),
                  'incumbent supplied tokens changed')
        check(raw['earlier'] == old['raw']['candidate'], 'incumbent raw counts changed')
        report['treebanks'][name] = dict(pins=pin, overlap=coverage, all=full, screened=screened, raw=raw)
        print(name, full['baseline_correct'], full['candidate_correct'], raw['candidate']['f1'], flush=True)
    check(digest(args.audit_archive) == grammar.SHA, 'wrong independent passage archive')
    rows, _ = grammar.source_rows(args.audit_archive)
    excluded, counts = splitters.screen(rows, {'train', 'dev'})
    report['al_ansari'].update(source=grammar.SOURCE, sha256=grammar.SHA, overlap=counts)
    for genre in ('classical', 'modern'):
        subset = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith('CB-') == (genre == 'classical'))]
        report['al_ansari'][genre] = grammar.previous.surface(apply(subset, raw=True), normalizer=grammar.conjunction)
    rows, provenance = grammar.modern_pos()
    excluded, overlap = splitters.screen(rows, {'train', 'dev'})
    report['reviewed_iahlt'] = dict(coverage=provenance, overlap=overlap,
                                  screened=grammar.previous.surface(apply(rows), excluded))
    report['both_treebanks_improved'] = all(panel[scope]['delta_points'] > 0 for panel in report['treebanks'].values()
                                            for scope in ('all', 'screened'))
    SCORES.write_text(json.dumps(report, indent=2) + '\n')
    print('simultaneous supplied-token gain', report['both_treebanks_improved'], flush=True)


if __name__ == '__main__':
    main()
