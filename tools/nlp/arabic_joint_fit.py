"""Fit matched Arabic splitter and POS heads on a small, pinned permissive replay."""

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path

import gguf
import torch
from torch.nn import functional as F

import arabic_contrast_pos as export
import arabic_split_choice as native
from hebrew_specialist_ablation import replace_split
from report_refinement import V3, check, digest, read
from train_pos import Model, SPECIAL, batches
from train_split import Classifier, IDENTITY, edit, features
from transfer_pos import keys, normalize

FOLDER = Path('arabic-joint')
PARENT = Path('ar.refined.pt')
SPLITTER = Path('ar.split.pt')
SEED = 260101
STEPS = 100


def sample():
    pools = defaultdict(list)
    with native.TRAINING.open(encoding='utf-8') as stream:
        for line in stream:
            part, work, forms, groups, reps, tags, *_ = json.loads(line)
            if part not in ('train', 'dev') or not 4 <= len(forms) <= 52 or max(map(len, forms)) > 48:
                continue
            register = 'modern' if work == 'iahlt-ar' else 'literary'
            signature = ' '.join(map(normalize, forms)).encode()
            if part == 'train' and register == 'modern' and hashlib.sha256(signature).digest()[0] < 32:
                # This replay source originally supplies training rows only.
                part = 'dev'
            pools[part, register].append((hashlib.sha256(line.encode()).digest(), (forms, groups, reps, tags)))
    chosen = {('dev', register): [row for _, row in sorted(pools['dev', register])[:120]]
              for register in ('modern', 'literary')}
    blocked = {key for rows in chosen.values() for words, *_ in rows for key in keys(words)}
    for register in ('modern', 'literary'):
        selected = []
        for _, row in sorted(pools['train', register]):
            if not any(key in blocked for key in keys(row[0])):
                selected.append(row)
            if len(selected) == 480:
                break
        chosen['train', register] = selected
    check(all(chosen.values()), 'both replay registers need train and development rows')
    return chosen


def expanded(row):
    words, splits, reps, _ = row
    groups = [parts if parts else [word] for word, parts in zip(words, splits, strict=True)]
    indices, result = [], []
    for group, rep in zip(groups, reps, strict=True):
        indices.append(len(result) + (rep or 0))
        result.extend(group)
    return result, indices


@torch.no_grad()
def encode(model, vocab, sequences):
    result = []
    sample_size = 24
    for start in range(0, len(sequences), sample_size):
        group = sequences[start:start+sample_size]
        order = sorted(range(len(group)), key=lambda i: -len(group[i][0]))
        rows = [(group[i][0], [None] * len(group[i][0])) for i in order]
        ((x, _),) = batches(rows, vocab, 'cpu', sample_size)
        captured = []
        with model.upos_clf.register_forward_pre_hook(lambda module, args: captured.append(args[0])):
            model(*x)
        hidden = captured[0]
        chunk = [None] * len(group)
        for sorted_index, original in enumerate(order):
            chunk[original] = hidden[sorted_index, group[original][1]].clone()
        result.extend(chunk)
    return torch.cat(result)


def prepared(tag_model, vocab, rows, rules):
    plain = [(words, list(range(len(words)))) for words, *_ in rows]
    gold_expanded = [expanded(row) for row in rows]
    index = {tag: i for i, tag in enumerate(vocab['upos']) if tag not in SPECIAL}
    rules_index = {tuple(rule): i for i, rule in enumerate(rules)}
    split_features, split_labels, pos_labels = [], [], []
    for words, groups, reps, tags in rows:
        for i, (word, parts, rep, tag) in enumerate(zip(words, groups, reps, tags, strict=True)):
            split_features.append(features(words, i))
            split_labels.append(rules_index.get(edit(word, tuple(parts), rep), -100) if parts else -100)
            pos_labels.append(index.get(tag, -100))
    return (torch.tensor(split_features), torch.tensor(split_labels), torch.tensor(pos_labels),
            encode(tag_model, vocab, plain), encode(tag_model, vocab, gold_expanded))


def losses(split, head, block, coupled):
    ids, split_y, pos_y, plain, gold = block
    choices = split(ids)
    split_loss = F.cross_entropy(choices, split_y, ignore_index=-100, reduction='sum') / (split_y >= 0).sum().clamp_min(1)
    labels = torch.where(pos_y >= 0, pos_y - len(SPECIAL), pos_y)
    written_loss = F.cross_entropy(head(plain)[:, len(SPECIAL):], labels, ignore_index=-100, reduction='none')
    expanded_loss = F.cross_entropy(head(gold)[:, len(SPECIAL):], labels, ignore_index=-100, reduction='none')
    if coupled:
        available = choices.gather(1, split_y.clamp_min(0)[:, None]).squeeze(1)
        probability = torch.sigmoid(available - choices[:, 0])
        probability = torch.where(split_y > 0, probability, 1.)
        mixture = probability * expanded_loss + (1 - probability) * written_loss
    else:
        mixture = (expanded_loss + written_loss) * 0.5
    return split_loss + mixture.sum() / (pos_y >= 0).sum().clamp_min(1)


@torch.inference_mode()
def accuracy(split, head, block):
    split.eval()
    ids, split_y, pos_y, plain, gold = block
    split_hit = int((split(ids).argmax(-1) == split_y).sum())
    pos_hit = int(((head(gold)[:, len(SPECIAL):].argmax(-1) + len(SPECIAL)) == pos_y).sum())
    return dict(split_class=[split_hit, int((split_y >= 0).sum())],
                pos_on_supplied_expansions=[pos_hit, int((pos_y >= 0).sum())])


def fit():
    native.validate()
    refs = read(V3.parent / 'distilled/distillation.json')['ar']
    parent = read(V3.parent / 'followup/followup.json')['ar_refined']['weights']
    check(digest(SPLITTER) == refs['splitter'] and digest(PARENT) == parent, 'wrong parent checkpoints')
    state = torch.load(PARENT, map_location='cpu', weights_only=True)
    split_state = torch.load(SPLITTER, map_location='cpu', weights_only=True)
    vocab, rules = state['vocab'], split_state['rules']
    check(tuple(rules[0]) == IDENTITY, 'wrong identity split')
    source = gguf.GGUFReader(native.MODELS['released'])
    check(source.fields['pos.upos'].contents() == vocab['upos'], 'wrong POS inventory')
    encoder = Model(vocab).eval()
    encoder.load_state_dict(state['model'])
    initial_split = Classifier(len(rules)).eval()
    initial_split.load_state_dict(split_state['model'])
    initial_head = copy.deepcopy(encoder.upos_clf)
    tensors = {tensor.name: tensor for tensor in source.tensors}
    with torch.no_grad():
        for key, param in zip(export.CLASSIFIER, (initial_head.weight, initial_head.bias), strict=True):
            tensor = tensors[key]
            param.copy_(torch.from_numpy(gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy()))
    pools = sample()
    blocks = {key: prepared(encoder, vocab, rows, rules) for key, rows in pools.items()}
    train = tuple(torch.cat([value for key, value in zip(blocks, values, strict=True) if key[0] == 'train'])
                  for values in zip(*blocks.values(), strict=True))
    development = {register: block for (part, register), block in blocks.items() if part == 'dev'}
    receipt = dict(inputs=dict(replay=digest(native.TRAINING), pos_parent=parent, splitter=digest(SPLITTER),
                               released=digest(native.MODELS['released']), scorer=digest(Path(__file__))),
                   steps=STEPS, seed=SEED, arms={}, sample={':'.join(k): len(v) for k, v in pools.items()},
                   baseline={name: accuracy(initial_split, initial_head, block) for name, block in development.items()},
                   sparse_labels={':'.join(k): dict(proper_names=sum(tags.count('PROPN') for *_, tags in rows),
                                                     unknown=sum(tags.count('X') for *_, tags in rows))
                                  for k, rows in pools.items()})
    for name in ('independent', 'joint'):
        torch.manual_seed(SEED)
        split, head = copy.deepcopy(initial_split), copy.deepcopy(initial_head)
        optimizer = torch.optim.AdamW([*split.parameters(), *head.parameters()], lr=0.00015)
        rng = torch.Generator().manual_seed(SEED)
        for _ in range(STEPS):
            index = torch.randint(len(train[0]), (192,), generator=rng)
            optimizer.zero_grad()
            loss = losses(split.train(), head, tuple(t[index] for t in train), name == 'joint')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*split.parameters(), *head.parameters()], 3, error_if_nonfinite=True)
            optimizer.step()
        folder = FOLDER / name
        folder.mkdir(parents=True, exist_ok=False)
        split_model = folder / 'split.pt'
        torch.save(dict(split_state, model=split.state_dict()), split_model)
        # Preserve the existing encoder, NER and syntax tensors verbatim.
        head_model, combined = folder / 'head.gguf', folder / 'ar-f32-head.gguf'
        export.head_file(head_model, (head.weight.detach(), head.bias.detach()))
        replace_split(head_model, split_model, combined)
        receipt['arms'][name] = dict(weights=digest(combined), splitter=digest(split_model),
                                     development={k: accuracy(split, head, v) for k, v in development.items()})
        print(name, receipt['arms'][name]['development'], flush=True)
    path = FOLDER / 'fit.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    print('sealed', digest(path), flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    fit()


if __name__ == '__main__':
    main()
