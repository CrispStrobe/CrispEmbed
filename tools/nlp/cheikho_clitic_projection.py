"""Audit whether Arabic surface POS changes when bound clitics are removed."""

from collections import Counter
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import shlex
import subprocess
from urllib.request import urlretrieve

from arabic_classical_review_score import bare_passage, compare_reviews, read_packet, read_review
from arabic_morph_pos import EXPECTED
from arabic_passage_audit import SHA, SOURCE, source_rows
from arabic_split_choice import TRAINING, screen
from augment_ar import plain
from eval_spans import UD_POS, align
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from tafsir_grammar import load_verses
from tafsir_pos_audit import ALIGNED_SHA
from transfer_pos import SOURCES, inputs, keys


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "docs/validation/nlp/cheikho-pos-review"
FIT = ROOT / "docs/validation/nlp/tafsir-classical-replay/fit.json"
PREFIX_TAG = {"و": "CCONJ", "ف": "CCONJ", "ب": "ADP", "ك": "ADP", "ل": "ADP",
              "ال": "DET", "ٱل": "DET", "س": "PART"}
PRONOUN_SUFFIXES = {"ه", "ها", "هما", "هم", "هن", "ك", "كما", "كم", "كن", "نا", "ي", "ني"}


@dataclass
class Trace:
    tag: str
    components: list[tuple[str, str]]
    representative: int
    literal: bool


def parse_trace(line, text):
    fields = iter(shlex.split(line))
    boundaries = {0}
    offset = 0
    for char in text:
        offset += len(char.encode())
        boundaries.add(offset)
    encoded = text.encode()
    result = {}
    previous_end = 0
    for field in fields:
        start, end, tag, literal, representative, count = field.split(":")
        start, end, representative, count = map(int, (start, end, representative, count))
        check(start in boundaries and end in boundaries and previous_end <= start < end,
              "invalid native byte span")
        check(literal in ("0", "1") and 0 <= representative < count and tag in UD_POS,
              "invalid native representative")
        components = [(next(fields), next(fields)) for _ in range(count)]
        check(all(form and part_tag in UD_POS for form, part_tag in components)
              and components[representative][1] == tag, "invalid native component")
        whole = "".join(form for form, _ in components).encode()
        check((literal == "1") == (count > 1 and whole == encoded[start:end]),
              "component bytes disagree with the literal split flag")
        result[start, end] = Trace(tag, components, representative, literal == "1")
        previous_end = end
    return result


def trace_rows(binary, model, texts, raw):
    check(all(text and not any(ch in text for ch in "\r\n\0") for text in texts), "invalid input lines")
    mode = "--component-trace" if raw else "--supplied-component-trace"
    output = subprocess.run([binary, model, "ar", mode], input="\n".join(texts) + "\n",
                            encoding="utf-8", capture_output=True)
    check(output.returncode == 0, output.stderr)
    return [parse_trace(line, text) for line, text in zip(output.stdout.split("\n")[:-1], texts, strict=True)]


def project(row):
    if not row.literal:
        return row.tag
    parts = [(plain(form), tag) for form, tag in row.components]
    start, end = 0, len(parts)
    while end - start > 1 and parts[end - 1][0] in PRONOUN_SUFFIXES and parts[end - 1][1] == "PRON":
        end -= 1
    while end - start > 1 and PREFIX_TAG.get(parts[start][0]) == parts[start][1]:
        start += 1
    return parts[start][1] if end - start == 1 else row.tag


def evaluate(references, traces, normalize=str, details=None):
    counts = Counter()
    gold, baseline, projected = [], [], []
    for index, (refs, rows) in enumerate(zip(references, traces, strict=True)):
        labels, old, new = [], [], []
        counts["labelled"] += len(refs)
        for span, tag in refs.items():
            row = rows.get(span)
            if row is None:
                continue
            labels.append(tag)
            old.append(normalize(row.tag))
            new.append(normalize(project(row)))
            if old[-1] != tag:
                has_tag = any(normalize(part_tag) == tag for _, part_tag in row.components)
                if row.literal:
                    reason = "literal_contains_reference" if has_tag else "literal_without_reference"
                elif len(row.components) > 1:
                    reason = "edited_contains_reference" if has_tag else "edited_without_reference"
                else:
                    reason = "single_component"
                counts[reason] += 1
            if details is not None and (old[-1] != tag or new[-1] != old[-1]):
                details[index].append(dict(start=span[0], end=span[1], reference=tag, surface=old[-1],
                                           projected=new[-1], components=row.components,
                                           representative=row.representative, literal=row.literal))
        gold.append(labels)
        baseline.append(old)
        projected.append(new)
    return dict(compare(gold, baseline, projected), **counts)


def pilot(binary, model, passages, consensus, prior, raw):
    texts, refs, ids = [], [], list(consensus)
    for uid in ids:
        passage = passages[uid]
        tokens = passage["tokens"]
        if raw:
            text = passage["text"]
            spans = [(t["start"], t["end"]) for t in tokens]
        else:
            forms = [token["form"] for token in tokens]
            text = " ".join(forms)
            spans = align(text, forms)
        texts.append(text)
        refs.append({spans[i]: tag for i, tag in consensus[uid].items()})
    traces = trace_rows(binary, model, texts, raw)
    for uid, spans, rows in zip(ids, refs, traces, strict=True):
        recorded = prior["consensus_span_predictions"][uid]
        key = "raw_exact_span_tag" if raw else "supplied_token_tag"
        check([rows[s].tag if s in rows else None for s in spans] == [r[key] for r in recorded],
              f"{uid}: native surface tags differ from the frozen pilot")
    detail = [[] for _ in ids]
    result = evaluate(refs, traces, details=detail)
    return dict(overall=result, differences={uid: d for uid, d in zip(ids, detail, strict=True) if d})


def treebanks(binary, models, data):
    manifest = read(MANIFEST) | read(SOURCES)
    report = {}
    for name, expected in EXPECTED.items():
        spec = {"splits": {"test": manifest[name]["splits"]["test"]}}
        sentences, _ = inputs(spec, data)
        texts = [" ".join(s.forms) for s in sentences]
        refs = [{span: tag for span, tag in zip(align(text, s.forms), s.tags, strict=True) if tag in POS}
                for text, s in zip(texts, sentences, strict=True)]
        scores = {arm: evaluate(refs, trace_rows(binary, model, texts, False)) for arm, model in models.items()}
        general = scores["published-general"]
        check((general["baseline_correct"], general["tokens"]) == expected, f"{name}: baseline changed")
        report[name] = dict(spec, scores=scores)
    return report


def conjunction(tag):
    return "CONJ" if tag in {"CCONJ", "SCONJ"} else tag


def independent(binary, models, archive, aligned):
    check(digest(archive) == SHA, "wrong independent passage archive")
    check(digest(aligned) == ALIGNED_SHA, "wrong Tafsir alignment")
    expected_training = read(ROOT / "docs/validation/nlp/distilled/distillation.json")["ar"]["input"]
    check(digest(TRAINING) == expected_training, "wrong training corpus for overlap screening")
    rows, _ = source_rows(archive)
    excluded, overlap = screen(rows, {"train", "dev"})
    train, _, _, _ = load_verses(aligned)
    train_keys = {k for _, forms, _ in train for k in keys(forms)}
    quran_overlap = {i for i, row in enumerate(rows) if not train_keys.isdisjoint(keys(row.forms))}
    reserved = excluded | quran_overlap
    report = dict(source=SOURCE, sha256=SHA, overlap=overlap, quran_excluded=len(quran_overlap), screened={})
    for register, expected in (("classical", (33, 3380, 2517)), ("modern", (24, 4006, 3300))):
        scoped = [row for i, row in enumerate(rows)
                  if i not in reserved and (row.work.startswith("CB-") == (register == "classical"))]
        texts = [row.text for row in scoped]
        refs = [dict(zip(row.spans, row.tags, strict=True)) for row in scoped]
        traces = {arm: trace_rows(binary, model, texts, True) for arm, model in models.items()}
        common = [{span: tag for span, tag in row.items() if all(span in trace[i] for trace in traces.values())}
                  for i, row in enumerate(refs)]
        scores = {arm: evaluate(common, trace, conjunction) for arm, trace in traces.items()}
        contextual = scores["published-contextual"]
        check((len(scoped), contextual["tokens"], contextual["baseline_correct"]) == expected,
              f"{register}: screened baseline changed")
        report["screened"][register] = dict(passages=len(scoped), aligned=sum(map(len, refs)), scores=scores)
    return report


def models_from_pins(folder, classical, tafsir):
    check(digest(FIT) == "327ca08c3ae8c3d3e243ae08976a0134e3c114d17a00f43ddbb61fd5216fce31", "wrong fit")
    fit = read(FIT)
    models = {}
    folder.mkdir(exist_ok=True)
    for name, spec in (("general", read(ROOT / "examples/wasm-nlp/models.json")["ar"]),
                       ("contextual", read(ROOT / "examples/wasm-nlp/variants.json")["ar-tafsir-encoder"])):
        path = folder / ("ar.gguf" if name == "general" else "ar-contextual.gguf")
        if not path.exists():
            urlretrieve(spec["url"], path)
        check(digest(path) == spec["sha256"], f"{name}: published model changed")
        models["published-" + name] = path
    for name, path in (("classical", classical), ("tafsir", tafsir)):
        check(digest(path) == fit["arms"][f"301231-{name}"]["export"]["model"], f"{name}: wrong model")
        models["experimental-" + name] = path
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "data", "archive", "aligned", "classical", "tafsir", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    models = models_from_pins(Path("baseline"), args.classical, args.tafsir)
    published = {arm: model for arm, model in models.items() if arm.startswith("published-")}
    passages, packet_sha = read_packet(PILOT / "packet.json")
    reviews = [PILOT / f"pilot-{suffix}.json" for suffix in "ab"]
    review_report, consensus = compare_reviews(passages, [read_review(path, passages, packet_sha) for path in reviews])
    check(review_report["review_kind"] == "pilot" and len(consensus) == 11
          and all(passages[uid]["pilot"] for uid in consensus), "only the blind pilot can be scored")
    recorded = read(PILOT / "pilot-scores.json")
    check(recorded["packet_sha256"] == packet_sha
          and recorded["review_sha256"] == {p.stem: digest(p) for p in reviews}, "pilot inputs changed")
    binary = args.binary.resolve()
    output = dict(schema=1, packet_sha256=packet_sha, review_sha256=recorded["review_sha256"],
                  pilot_scores_sha256=digest(PILOT / "pilot-scores.json"), binary_sha256=digest(binary),
                  rule=dict(prefix_tags=PREFIX_TAG, pronoun_suffixes=sorted(PRONOUN_SUFFIXES)),
                  training_screen_sha256=digest(TRAINING), tafsir_alignment_sha256=digest(args.aligned),
                  models={name: digest(path) for name, path in models.items()}, pilot={})
    for view in ("original", "bare"):
        selected = {uid: bare_passage(passages[uid]) if view == "bare" else passages[uid] for uid in consensus}
        output["pilot"][view] = {
            arm: {mode: pilot(binary, model, selected, consensus, recorded["models"][arm][view], mode == "raw")
                  for mode in ("raw", "supplied")}
            for arm, model in models.items()
        }
        print("pilot", view, flush=True)
    output["treebanks"] = treebanks(binary, published, args.data)
    print("treebanks", flush=True)
    output["independent_passages"] = independent(binary, published, args.archive, args.aligned)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
