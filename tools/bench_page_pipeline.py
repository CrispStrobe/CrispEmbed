#!/usr/bin/env python3
"""Score page-level OCR predictions against the frozen page-pipeline manifest.

The input `--raw` is the JSON receipt written by the Colab runner: one entry
per page with the real CLI stdout of `--ocr-pipeline ... --json` (regions,
mean confidence, full_text in the orchestrator's reading order) and, when
requested, `--output-format hocr` (per-region boxes).  This tool computes:

  - page-level normalized CER micro/macro, raw CER, WER, exact pages
  - the same metrics from the line-panel receipts on the pages whose frozen
    line crops exist (same page titles / same line texts), so page-pipeline
    loss can be read against the pre-cropped line panel
  - detected/emitted region count vs GT line count, empty pages and a lower
    bound on missing lines (GT lines - emitted regions, when positive)
  - the per-page table and predictions

Normalization is the same as the line-panel receipts:
  Arabic: raw = NFC (newlines as spaces), stripped; norm = nfkc_nomarks_nopunct
          from tools/bench_waraqa_panel.py.
  Hebrew: raw = stripped; norm = NFC + Hebrew points/cantillation and Unicode
          punctuation removed from tools/bench_heocr_crnn_panel.py.

CER is Levenshtein over Unicode codepoints; WER over whitespace-split words.
Micro = total edits / total reference units; macro = mean per-page ratio.

Usage:
  python3 tools/bench_page_pipeline.py \\
      --manifest tests/results/page-pipeline/20270102/manifest.json \\
      --raw raw-waraqa.json --label ar-waraqa-v1-f16 \\
      --output tests/results/page-pipeline/20270102/page-cer-ar-waraqa-f16.json
"""

import argparse
import importlib.util
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_WARAQA = None
_HEOCR = None


def norm_ar(text, variant="norm"):
    global _WARAQA
    if _WARAQA is None:
        _WARAQA = _load_module("bench_waraqa_panel", "tools/bench_waraqa_panel.py")
    return _WARAQA.normalize(text, "raw" if variant == "raw" else "nfkc_nomarks_nopunct")


def norm_he(text, variant="norm"):
    global _HEOCR
    if _HEOCR is None:
        _HEOCR = _load_module("bench_heocr_crnn_panel", "tools/bench_heocr_crnn_panel.py")
    if variant == "raw":
        return text.replace("\n", " ").replace("\r", " ").strip()
    return _HEOCR.normalize(text, strip_marks=True)


NORMALIZERS = {"ar": norm_ar, "he": norm_he}


def lev(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score_pairs(pairs, norm_fn, variant):
    """Score a list of (hyp, ref) page pairs at page level."""
    total_edit = total_ref = 0
    total_wer = total_ref_words = 0
    ratios_cer, ratios_wer = [], []
    exact = 0
    per_pair = []
    for hyp, ref in pairs:
        h = norm_fn(hyp, variant)
        r = norm_fn(ref, variant)
        if h == r:
            exact += 1
        ed = lev(list(h), list(r))
        total_edit += ed
        total_ref += len(r)
        cer = ed / len(r) if r else (0.0 if not h else 1.0)
        ratios_cer.append(cer)
        hw, rw = h.split(), r.split()
        wed = lev(hw, rw)
        total_wer += wed
        total_ref_words += len(rw)
        wer = wed / len(rw) if rw else (0.0 if not hw else 1.0)
        ratios_wer.append(wer)
        per_pair.append({"char_edits": ed, "ref_chars": len(r), "cer": cer,
                         "word_edits": wed, "ref_words": len(rw), "wer": wer,
                         "exact": h == r})
    n = len(pairs)
    return {
        "pages": n,
        "exact": exact,
        "exact_rate": exact / n if n else 0.0,
        "char_edits": total_edit,
        "ref_chars": total_ref,
        "cer_micro": total_edit / total_ref if total_ref else 0.0,
        "cer_macro": sum(ratios_cer) / n if n else 0.0,
        "word_edits": total_wer,
        "ref_words": total_ref_words,
        "wer_micro": total_wer / total_ref_words if total_ref_words else 0.0,
        "wer_macro": sum(ratios_wer) / n if n else 0.0,
    }, per_pair


def score_lines(pairs, norm_fn, variant):
    total_edit = total_ref = 0
    total_wer = total_ref_words = 0
    ratios_cer, ratios_wer = [], []
    exact = 0
    per_line = []
    for hyp, ref in pairs:
        h = norm_fn(hyp, variant)
        r = norm_fn(ref, variant)
        if h == r:
            exact += 1
        ed = lev(list(h), list(r))
        total_edit += ed
        total_ref += len(r)
        cer = ed / len(r) if r else (0.0 if not h else 1.0)
        ratios_cer.append(cer)
        hw, rw = h.split(), r.split()
        wed = lev(hw, rw)
        total_wer += wed
        total_ref_words += len(rw)
        wer = wed / len(rw) if rw else (0.0 if not hw else 1.0)
        ratios_wer.append(wer)
        per_line.append({"cer": cer, "wer": wer, "exact": h == r})
    n = len(pairs)
    return {
        "lines": n,
        "exact": exact,
        "char_edits": total_edit,
        "ref_chars": total_ref,
        "cer_micro": total_edit / total_ref if total_ref else 0.0,
        "cer_macro": sum(ratios_cer) / n if n else 0.0,
        "word_edits": total_wer,
        "ref_words": total_ref_words,
        "wer_micro": total_wer / total_ref_words if total_ref_words else 0.0,
        "wer_macro": sum(ratios_wer) / n if n else 0.0,
    }, per_line


def line_panel_rows(manifest, pages):
    """Collect (page_id, ref, hyp) line pairs from the frozen line receipts."""
    by_id = {}
    # Arabic receipts carry page_title and row id directly.
    for p in pages:
        lp = p.get("line_panel") or {}
        receipt = lp.get("receipt")
        if not receipt:
            continue
        path = ROOT / receipt
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        rows = doc.get("per_line") or []
        if not rows:
            continue
        if "page_title" in rows[0]:
            for row in rows:
                if row.get("page_title") == p["page_title"]:
                    by_id.setdefault(p["id"], []).append((row.get("ref", ""), row.get("hyp", "")))
        else:
            # Hebrew CRNN receipt: per_line follows the panel manifest rows.
            panel = json.loads((ROOT / lp["manifest"]).read_text())
            if len(panel["rows"]) != len(rows):
                continue
            for prow, lrow in zip(panel["rows"], rows):
                if prow.get("page_title") == p["page_title"]:
                    by_id.setdefault(p["id"], []).append(
                        (lrow.get("ref", prow.get("text", "")), lrow.get("hop", lrow.get("hyp", ""))))
    return by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--predictions-out", default=None)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    raw = json.loads(Path(args.raw).read_text())
    raw_pages = {r["id"]: r for r in raw["pages"]}
    pages = [p for p in manifest["pages"] if p["id"] in raw_pages]
    lang = pages[0]["lang"] if pages else "ar"
    norm_fn = NORMALIZERS[lang]

    page_pairs = []
    per_page = []
    empty_pages = 0
    missing_lb = extra_regions = pred_empty_lines = 0
    json_wall = hocr_wall = 0.0
    for p in pages:
        r = raw_pages[p["id"]]
        gt_lines = [g["text"] for g in p["gt_lines"]]
        full_text = (r.get("full_text") or "") if r.get("ok") else ""
        pred_lines = full_text.splitlines() if full_text else []
        gt_page = "\n".join(gt_lines)
        pred_page = "\n".join(pred_lines)
        page_pairs.append((pred_page, gt_page))
        ref_count = len(gt_lines)
        n_regions = r.get("n_regions")
        if n_regions is None:
            n_regions = 0
        missing = max(0, ref_count - n_regions)
        extra = max(0, n_regions - ref_count)
        empty_lines = sum(1 for l in pred_lines if not l.strip())
        if not full_text.strip():
            empty_pages += 1
        missing_lb += missing
        extra_regions += extra
        pred_empty_lines += empty_lines
        json_wall += r.get("json_wall_s") or 0.0
        hocr_wall += r.get("hocr_wall_s") or 0.0
        per_page.append({
            "id": p["id"], "book": p["book"], "page_title": p["page_title"],
            "quality": p.get("quality"),
            "gt_lines": ref_count,
            "detected_regions": n_regions,
            "predicted_lines": len(pred_lines),
            "missing_lines_lower_bound": missing,
            "extra_regions": extra,
            "predicted_empty_lines": empty_lines,
            "empty_page": not full_text.strip(),
            "mean_confidence": r.get("mean_confidence"),
            "json_wall_s": r.get("json_wall_s"),
            "hocr_wall_s": r.get("hocr_wall_s"),
            "gt_text": gt_page,
            "predicted_text": pred_page,
            "predicted_lines_list": pred_lines,
            "hocr_box_count": r.get("hocr_box_count"),
            "ok": bool(r.get("ok")),
            "error": r.get("error"),
        })

    raw_metrics, raw_pairs = score_pairs(page_pairs, norm_fn, "raw")
    norm_metrics, norm_pairs = score_pairs(page_pairs, norm_fn, "norm")
    for i, pp in enumerate(per_page):
        pp["raw_cer"] = raw_pairs[i]["cer"]
        pp["norm_cer"] = norm_pairs[i]["cer"]
        pp["norm_wer"] = norm_pairs[i]["wer"]
        pp["norm_exact"] = norm_pairs[i]["exact"]
        pp["raw_exact"] = raw_pairs[i]["exact"]

    # Line-panel comparison on the pages whose line crops/receipt exist.
    lp_by_id = line_panel_rows(manifest, pages)
    lp_pairs = []
    lp_per_page = {}
    for p in pages:
        rows = lp_by_id.get(p["id"])
        if not rows:
            continue
        refs = [ref for ref, _ in rows]
        hyps = [hyp for _, hyp in rows]
        rawline, _ = score_lines(list(zip(hyps, refs)), norm_fn, "raw")
        normline, _ = score_lines(list(zip(hyps, refs)), norm_fn, "norm")
        lp_pairs.extend(zip(hyps, refs))
        lp_per_page[p["id"]] = {"lines": len(rows), "raw": rawline, "norm": normline}
    lp_summary = {"pages_compared": sorted(lp_per_page), "per_page": lp_per_page}
    if lp_pairs:
        rawline, _ = score_lines(list(lp_pairs), norm_fn, "raw")
        normline, _ = score_lines(list(lp_pairs), norm_fn, "norm")
        lp_summary["all_lines"] = {"raw": rawline, "norm": normline}
        lp_summary["note"] = ("line-panel metrics are computed from the frozen line receipts on the "
                              "same pages' line crops (same GT texts and normalizers); pages without "
                              "line crops (extra Hebrew pages) have no line-panel row")
    else:
        lp_summary["all_lines"] = None
        lp_summary["note"] = "no frozen line crops/receipt on these pages"

    first_cmd = raw_pages[pages[0]["id"]].get("json_cmd") if pages else None
    receipt = {
        "label": args.label,
        "engine": raw.get("engine"),
        "gate": raw.get("gate"),
        "manifest": "tests/results/page-pipeline/20270102/manifest.json",
        "dataset": manifest.get("dataset"),
        "licence": manifest.get("licence"),
        "split": manifest.get("split"),
        "binary_sha256": raw.get("binary_sha256"),
        "detector": raw.get("detector"),
        "recognizer": raw.get("recognizer"),
        "commands": {
            "json": first_cmd,
            "json_template": manifest.get("pipeline_commands", {}).get(
                f"arabic_{raw.get('engine')}_json" if lang == "ar"
                else ("hebrew_heocr_crnn_json" if raw.get("engine") == "heocr-crnn"
                      else "hebrew_heocr_v14_json")),
            "hocr_template": manifest.get("pipeline_commands", {}).get(
                f"arabic_{raw.get('engine')}_hocr" if lang == "ar" else "hebrew_heocr_crnn_hocr"),
        },
        "normalization": {
            "raw": manifest["normalization"][lang]["raw"],
            "norm": manifest["normalization"][lang]["norm"],
            "note": manifest["normalization"][lang]["note"],
        },
        "pages": len(pages),
        "gt_lines": sum(len(p["gt_lines"]) for p in pages),
        "raw": raw_metrics,
        "norm": norm_metrics,
        "line_counts": {
            "detected_regions": sum(int(pp["detected_regions"] or 0) for pp in per_page),
            "predicted_lines": sum(int(pp["predicted_lines"] or 0) for pp in per_page),
            "gt_lines": sum(int(pp["gt_lines"] or 0) for pp in per_page),
            "missing_lines_lower_bound": missing_lb,
            "extra_regions": extra_regions,
            "predicted_empty_lines": pred_empty_lines,
            "empty_pages": empty_pages,
            "note": ("detected_regions is the pipeline result count (regions with non-empty text); "
                     "the orchestrator drops empty readings inside the engine stage, so raw DBNet "
                     "box counts are not separately exposed by the CLI JSON/hOCR output"),
        },
        "timing": {
            "json_wall_s_sum": round(json_wall, 3),
            "hocr_wall_s_sum": round(hocr_wall, 3),
            "mean_json_wall_s": round(json_wall / len(pages), 3) if pages else 0.0,
            "mean_hocr_wall_s": round(hocr_wall / len(pages), 3) if pages else 0.0,
            "note": ("each page ran the CLI twice (--json and --output-format hocr), loading the models "
                     "per invocation; single-threaded per process with -t 2 on hosted Colab CPU"),
        },
        "line_panel_comparison": lp_summary,
        "per_page": per_page,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    if args.predictions_out:
        pred = {
            "label": args.label,
            "engine": raw.get("engine"),
            "gate": raw.get("gate"),
            "manifest": "tests/results/page-pipeline/20270102/manifest.json",
            "binary_sha256": raw.get("binary_sha256"),
            "detector": raw.get("detector"),
            "recognizer": raw.get("recognizer"),
            "note": ("predicted_lines are the orchestrator full_text lines in reading order; "
                     "boxes are the per-region bboxes from the CLI --output-format hocr run"),
            "pages": [
                {
                    "id": pp["id"],
                    "page_title": pp["page_title"],
                    "gt_lines": [g["text"] for g in next(p for p in pages if p["id"] == pp["id"])["gt_lines"]],
                    "predicted_lines": pp["predicted_lines_list"],
                    "detected_regions": pp["detected_regions"],
                    "boxes": raw_pages[pp["id"]].get("hocr_boxes"),
                    "json_cmd": raw_pages[pp["id"]].get("json_cmd"),
                    "hocr_cmd": raw_pages[pp["id"]].get("hocr_cmd"),
                    "json_wall_s": raw_pages[pp["id"]].get("json_wall_s"),
                    "hocr_wall_s": raw_pages[pp["id"]].get("hocr_wall_s"),
                    "ok": pp["ok"],
                    "error": pp["error"],
                }
                for pp in per_page
            ],
        }
        pout = Path(args.predictions_out)
        pout.parent.mkdir(parents=True, exist_ok=True)
        pout.write_text(json.dumps(pred, ensure_ascii=False, indent=1) + "\n")
        print(f"wrote {pout}")
    print(f"wrote {out}: pages={len(pages)} norm CER micro/macro "
          f"{norm_metrics['cer_micro']:.4f}/{norm_metrics['cer_macro']:.4f} "
          f"raw {raw_metrics['cer_micro']:.4f} exact {norm_metrics['exact']}/{len(pages)}")


if __name__ == "__main__":
    main()
