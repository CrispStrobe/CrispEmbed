"""Score the score_undilated gate comparison from the raw capture.

  python3 gate_score.py CAPTURE.json REPORT.json SUMMARY.md

Text is compared after case folding and joining all whitespace, because the
recognizer mostly writes capitals. A page without output costs all its characters.
Word counts compare whitespace-separated tokens: `extra` tokens are output that the
gold text does not contain, `in_order` is the longest common subsequence of matched
tokens. Box kinds and word order come from evaluate.py and need labels.json.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import evaluate

OFF, ON = ("unset", "zero", "rollback", "cap1"), ("on", "on_again", "option", "cap1_on")


def norm(text, fold=True):
    text = " ".join(text.split())
    return text.casefold() if fold else text


def distance(a, b):
    """Levenshtein distance, bit-parallel (Myers 1999, Hyyrö 2003)."""
    if not a or not b:
        return len(a) + len(b)
    where, mask, top = {}, (1 << len(a)) - 1, 1 << (len(a) - 1)
    for i, c in enumerate(a):
        where[c] = where.get(c, 0) | 1 << i
    pv, mv, score = mask, 0, len(a)
    for c in b:
        eq = where.get(c, 0)
        d0 = (((eq & pv) + pv) ^ pv) | eq | mv
        ph, mh = mv | ~(d0 | pv) & mask, pv & d0
        score += bool(ph & top) - bool(mh & top)
        ph, mh = (ph << 1 | 1) & mask, (mh << 1) & mask
        pv, mv = (mh | ~(d0 | ph)) & mask, ph & d0
    return score


def common(a, b):
    """Length of the longest common subsequence."""
    row = [0] * (len(b) + 1)
    for x in a:
        last = 0
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], last + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def text_score(gold, got):
    g, o = norm(gold), norm(got)
    gw, ow = g.split(), o.split()
    matched = sum((Counter(gw) & Counter(ow)).values())
    return dict(characters=len(g), edits=distance(g, o), edits_exact_case=distance(norm(gold, False), norm(got, False)),
                words=len(gw), output_words=len(ow), matched=matched, extra=len(ow) - matched, in_order=common(gw, ow))


def corners(b, size):
    """x,y,w,h,score to clipped corners."""
    x, y, w, h, s = b
    return [x, y, min(size[0], x + w), min(size[1], y + h), s]


def assembled(rows):
    """Text in the pipeline's row order, one region per line."""
    boxes = [[r["box"][0], r["box"][1], r["box"][0] + r["box"][2], r["box"][1] + r["box"][3]] for r in rows]
    return "\n".join(rows[i]["text"].strip() for i in evaluate.rows_order(boxes))


def checks(page):
    """Direct gate checks: identical output within each state, and the same boxes as a
    detector called with the option set explicitly."""
    arms, out = page["arms"], {}
    for state, names in (("off", OFF), ("on", ON)):
        have = [n for n in names if n in arms]
        out[f"{state}_arms"] = have
        out[f"{state}_identical"] = all(arms[n]["regions"] == arms[have[0]]["regions"] for n in have)
        # Regions without recognized text are not returned, so compare as an ordered subset.
        matches = []
        for n in have:
            rest = iter([b for b in arms[n]["detector"][state == "on"]["boxes"]])
            matches.append(all(any(r["box"] == b for b in rest) for r in arms[n]["regions"]))
        out[f"{state}_uses_option"] = all(matches)
        out[f"{state}_regions_without_text"] = [len(arms[n]["detector"][state == "on"]["boxes"]) - len(arms[n]["regions"])
                                                for n in have]
    first, last = arms["unset"]["detector"]
    out["option_changes_boxes"] = first["boxes"] != last["boxes"]
    return out


def score(frozen, labels, capture):
    report = dict(schema="det01-gate-report-v1", source=capture["source"], pages={}, totals={}, missing=[])
    for page in frozen["pages"]:
        name, run = page["name"], capture["pages"].get(page["name"], {})
        want = [a.split(":")[0] for a in page["arms"]]
        absent = [a for a in want if a not in run.get("arms", {})]
        report["missing"] += [f"{name} {a}" for a in absent]
        if absent:
            continue
        row = report["pages"][name] = dict(kind=page["kind"], checks=checks(run), arms={}, cli={})
        for arm in ("unset", "on"):
            data = run["arms"][arm]
            row["arms"][arm] = dict(boxes=len(data["detector"][arm == "on"]["boxes"]), regions=len(data["regions"]),
                                    text=text_score(page["text"], assembled(data["regions"])))
            if name in labels["pages"]:
                # Regions as returned, so a box without text is not credited.
                found, _ = evaluate.score(labels["pages"][name], [corners(r["box"], page["size"]) for r in data["regions"]])
                row["arms"][arm]["words"] = {k: found[k] for k in ("words", "strict", "coverage", "box_kinds", "order")}
        row["ms"] = {a: d["ms"] for a, d in run["arms"].items()}
        row["detect_ms"] = {a: [d["ms"] for d in data["detector"]] for a, data in run["arms"].items()}
        row["peak_mb"] = {a: round(d["peak_kb"] / 1024) for a, d in run["arms"].items()}
        for arm, data in run.get("cli", {}).items():
            row["cli"][arm] = dict(rc=data["rc"], seconds=data["seconds"], regions=data["regions"],
                                   text=text_score(page["text"], data["text"]))
    groups = {}
    for name, row in report["pages"].items():
        for group in (row["kind"], "all") + (("without_large_page",) if name != "commons_test_ocr_document" else ()):
            groups.setdefault(group, []).append(row)
    for group, rows in groups.items():
        out = report["totals"][group] = dict(pages=len(rows))
        for key in ("arms", "cli"):
            use = [r for r in rows if {"unset", "on"} <= set(r[key])]
            if use:
                out[key] = {a: dict(pages=len(use), regions=sum(r[key][a]["regions"] for r in use),
                                    **sum((Counter(r[key][a]["text"]) for r in use), Counter())) for a in ("unset", "on")}
                out[key]["pages_better_equal_worse"] = [
                    sum((r[key]["on"]["text"]["edits"] > r[key]["unset"]["text"]["edits"])
                        - (r[key]["on"]["text"]["edits"] < r[key]["unset"]["text"]["edits"]) == s for r in use)
                    for s in (-1, 0, 1)]
        # The arms after the first are warm. "on" runs between off arms.
        out["seconds"] = {a: round(sum(r["ms"][a] for r in rows) / 1000, 1) for a in ("unset", "on", "rollback")}
    return report


def rate(t):
    return f"{t.get('edits', 0)} / {t['characters']} ({t.get('edits', 0) / t['characters']:.3f})"


def summary(report):
    lines = ["Edits are Levenshtein edits after case folding. Off / on is the gate state. Extra words are output tokens "
             "that the gold text does not contain.", "",
             "| Pages | Count | Regions off / on | Edits off | Edits on | Better, equal, worse | Matched words | "
             "Extra words | Words in order | Seconds off / on |", "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    pair = lambda a, k: f"{a['unset'].get(k, 0)} / {a['on'].get(k, 0)}"
    for key, label in (("arms", ""), ("cli", "CLI with cleanup: ")):
        for group, t in report["totals"].items():
            if key in t:
                a = t[key]
                time = f"{t['seconds']['rollback']} / {t['seconds']['on']}" if key == "arms" else ""
                lines.append(f"| {label}{group} | {a['on']['pages']} | {pair(a, 'regions')} | {rate(a['unset'])} "
                             f"| {rate(a['on'])} | {a['pages_better_equal_worse']} | {pair(a, 'matched')} "
                             f"| {pair(a, 'extra')} | {pair(a, 'in_order')} | {time} |")
    lines += ["", "| Page | Gold words | Regions off / on | Edits off | Edits on | Matched | Extra | In order | "
              "Seconds off / on | Peak MB off / on | CLI edits off / on |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["pages"].items():
        off, on = (r["arms"][a] for a in ("unset", "on"))
        both = lambda k: f"{off['text'][k]} / {on['text'][k]}"
        cli = " / ".join(str(r["cli"][a]["text"]["edits"]) for a in ("unset", "on")) if len(r["cli"]) > 1 else "not run"
        lines.append(f"| {name} | {on['text']['words']} | {off['regions']} / {on['regions']} | {rate(off['text'])} "
                     f"| {rate(on['text'])} | {both('matched')} | {both('extra')} | {both('in_order')} "
                     f"| {r['ms']['rollback'] / 1000:.1f} / {r['ms']['on'] / 1000:.1f} "
                     f"| {r['peak_mb']['unset']} / {r['peak_mb']['on']} | {cli} |")
    lines += ["", "| Labelled page | Gate | Found words | Strict | Split, clipped, missed | Fragments | False positives | "
              "Duplicates | Inverted pairs, row order |", "|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for name, r in report["pages"].items():
        for arm, a in r["arms"].items():
            if "words" in a:
                w = a["words"]
                s, k, o = w["coverage"]["states"], w["box_kinds"], w["order"]["assembled"]
                lines.append(f"| {name} | {arm} | {w['coverage']['found']} / {w['words']} | {w['strict']['matches']} "
                             f"| {s['split']}, {s['clipped']}, {s['missed']} | {k['fragment']} | {k['false_positive']} "
                             f"| {k['duplicate']} | {o['inversions']} / {o['pairs']} |")
    flags = ("off_identical", "on_identical", "off_uses_option", "on_uses_option")
    bad = {n: [f for f in flags if not r["checks"][f]] for n, r in report["pages"].items()}
    lines += ["", f"Gate checks failed: {({n: f for n, f in bad.items() if f}) or 'none'}. "
              f"Missing arms: {report['missing'] or 'none'}."]
    return "\n".join(lines) + "\n"


def dump(value):
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m[1]) + "]",
                  json.dumps(value, indent=1, ensure_ascii=False)) + "\n"


def main(capture, report, text):
    here = evaluate.HERE
    out = score(json.loads((here / "gate_pages.json").read_text()), json.loads((here / "labels.json").read_text()),
                json.loads(Path(capture).read_text()))
    Path(report).write_text(dump(out))
    Path(text).write_text(summary(out))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:4])
