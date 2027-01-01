#!/usr/bin/env python3
"""Build the bounded HeOCR CRNN table v1.2 panel from the CBS table-line dataset.

Source: HeOCR/hebrew-table-scan-lines (public HF dataset, TRAIN split only).
The dataset is 72,679 images, so this builder never downloads the parquet
files: it reads metadata from 12 deterministic 100-row windows of the HF
datasets-server rows API spread across both shards, then selects a fixed
stratified sample (capture kind x Hebrew-letters/other) and downloads only
those images from the per-row cached asset URLs.

The selection is deterministic (offsets, quotas and position formulas are
constants).  The dataset has no official held-out split and HeOCR trains its
readers on it, so the resulting panel is a bounded development-distribution
sample, not a held-out quality claim.

Usage:
  python3 tools/build_heocr_crnn_table_panel.py \
      --out-dir tests/results/heocr-crnn/20270101/panels \
      --image-dir tests/data/heocr-crnn-panel/cbs-table
"""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

DATASET = "HeOCR/hebrew-table-scan-lines"
CONFIG = "default"
SPLIT = "train"
TOTAL_ROWS = 72679
SHARD0_ROWS = 65008  # data/train-00000.parquet; train-00001.parquet starts here
WINDOW = 100
WINDOWS = 12
QUOTA_TOTAL = 150
HEBREW_QUOTA_PER_CAPTURE = 12
CAPTURES = [
    "copy-shop scanner",
    "office scanner",
    "home scanner",
    "phone photo, straight",
    "phone photo, at an angle",
    "phone scanning app",
]
CREDIT_CBS = ("Israel Central Bureau of Statistics / הלשכה המרכזית לסטטיסטיקה "
              "(the CBS did not make changes); dataset from HeOCR")
LICENCE = ("CBS use licence (content; https://www.cbs.gov.il/he/Pages/רישיון-שימוש.aspx) "
           "— copying, distribution, adaptation and derivative works permitted with credit; "
           "dataset pictures, labels and manifest CC0-1.0 per HeOCR/hebrew-table-scan-lines row "
           "licence and sibling cbs-pages README")

SESSION = requests.Session()
SESSION.headers["User-Agent"] = ("CrispEmbedHeocrCrnnTablePanel/1.0 "
                                 "(https://github.com/CrispStrobe/CrispEmbed; Hebrew table CER panel; "
                                 "contact: devnull@example.invalid)")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def api_get(url, params=None, timeout=45, tries=4):
    last = None
    for i in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001 - bounded network retry
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(min(8, 2 * (i + 1)))
    raise RuntimeError(f"request failed: {last} for {url} {params or ''}"[:300])


def window_offsets():
    # evenly spaced windows covering both shards, including the v1.1 marked tail
    span = TOTAL_ROWS - WINDOW
    return sorted({round(k * span / (WINDOWS - 1)) for k in range(WINDOWS)})


def has_hebrew(text):
    return any("\u05d0" <= ch <= "\u05ea" for ch in text)


def pick_even(items, count):
    n = len(items)
    if count <= 0 or n == 0:
        return []
    if n <= count:
        return list(items)
    return [items[int((i + 0.5) * n / count)] for i in range(count)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tests/results/heocr-crnn/20270101/panels")
    ap.add_argument("--image-dir", default="tests/data/heocr-crnn-panel/cbs-table")
    ap.add_argument("--manifest-name", default="cbs-table-scan-lines-150.json")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    image_dir = Path(args.image_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    dataset_info = api_get(f"https://huggingface.co/api/datasets/{DATASET}").json()
    dataset_revision = dataset_info.get("sha")
    offsets = window_offsets()

    pool = {}
    window_log = []
    for off in offsets:
        j = api_get("https://datasets-server.huggingface.co/rows",
                    params={"dataset": DATASET, "config": CONFIG, "split": SPLIT,
                            "offset": off, "length": WINDOW}).json()
        rows = j["rows"]
        for entry in rows:
            idx = entry["row_idx"]
            if idx not in pool:
                row = dict(entry["row"])
                row["row_idx"] = idx
                pool[idx] = row
        window_log.append({"offset": off, "returned": len(rows),
                           "first_row_idx": rows[0]["row_idx"] if rows else None,
                           "last_row_idx": rows[-1]["row_idx"] if rows else None})
        time.sleep(0.35)
        print(f"window offset {off}: {len(rows)} rows", flush=True)

    # deterministic candidate order per stratum (capture kind x has_hebrew)
    by_stratum = defaultdict(list)
    for idx in sorted(pool):
        row = pool[idx]
        by_stratum[(row["capture"], has_hebrew(row["text"]))].append(row)

    # quota per capture kind: 12 Hebrew-letter rows + rest non-letter rows
    selected, backups = [], []
    for cap in CAPTURES:
        heb_quota = min(HEBREW_QUOTA_PER_CAPTURE, len(by_stratum[(cap, True)]))
        other_quota = (QUOTA_TOTAL // len(CAPTURES)) - heb_quota
        heb_pick = pick_even(by_stratum[(cap, True)], heb_quota)
        other_pick = pick_even(by_stratum[(cap, False)], other_quota)
        selected.extend(heb_pick)
        selected.extend(other_pick)
        chosen_ids = {r["row_idx"] for r in heb_pick + other_pick}
        backups.extend(r for r in sorted(by_stratum[(cap, True)] + by_stratum[(cap, False)],
                                         key=lambda r: r["row_idx"]) if r["row_idx"] not in chosen_ids)
    # top up to QUOTA_TOTAL from deterministic backups if a stratum was short
    selected = sorted(selected, key=lambda r: r["row_idx"])[:QUOTA_TOTAL]
    chosen = {r["row_idx"] for r in selected}
    for row in sorted(backups, key=lambda r: r["row_idx"]):
        if len(selected) >= QUOTA_TOTAL:
            break
        if row["row_idx"] not in chosen:
            selected.append(row)
            chosen.add(row["row_idx"])
    selected.sort(key=lambda r: r["row_idx"])
    selected = selected[:QUOTA_TOTAL]

    rows_out = []
    dropped = []
    for i, row in enumerate(selected):
        key = row["image_sha256"]
        src = row["image"]["src"]
        ok = False
        data = None
        reason = None
        for attempt in range(3):
            try:
                r = SESSION.get(src, timeout=45)
                if r.status_code == 200 and r.content:
                    data = r.content
                    ok = True
                    break
                reason = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001 - bounded image retry
                reason = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
        if not ok:
            dropped.append({"row_idx": row["row_idx"], "id": row["id"], "reason": reason})
            continue
        got_sha = sha256_bytes(data)
        # The datasets-server cached asset is a re-encoded JPEG of the parquet image,
        # so its bytes differ from the row's declared image_sha256 (the parquet original).
        # Verify the served image decodes and keeps the declared pixel dimensions.
        try:
            import cv2
            import numpy as np
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        except Exception as exc:  # noqa: BLE001
            im = None
            decode_err = f"{type(exc).__name__}: {exc}"
        else:
            decode_err = None
        if im is None:
            dropped.append({"row_idx": row["row_idx"], "id": row["id"],
                            "reason": f"served image undecodable: {decode_err}"})
            continue
        if [int(im.shape[1]), int(im.shape[0])] != [int(row["width"]), int(row["height"])]:
            dropped.append({"row_idx": row["row_idx"], "id": row["id"],
                            "reason": f"served dimensions {im.shape[1]}x{im.shape[0]} != declared "
                                      f"{row['width']}x{row['height']}"})
            continue
        fname = f"cbs-table-row{i:04d}.jpg"
        (image_dir / fname).write_bytes(data)
        rows_out.append({
            "row_idx": row["row_idx"],
            "shard": "data/train-00000.parquet" if row["row_idx"] < SHARD0_ROWS
                     else "data/train-00001.parquet",
            "id": row["id"],
            "file": fname,
            "text": row["text"],
            "capture": row["capture"],
            "printed_from": row["printed_from"],
            "page": row["page"],
            "source_url": row["source_url"],
            "source_file_sha256": row["source_file_sha256"],
            "width": row["width"],
            "height": row["height"],
            "keyword": row["image_sha256"],
            "image_sha256_declared": row["image_sha256"],
            "served_image_sha256": got_sha,
            "label_sha256": row["label_sha256"],
            "licence": row["licence"],
            "credit": row["credit"],
            "has_hebrew_letters": has_hebrew(row["text"]),
            "dataset_url": f"https://huggingface.co/datasets/{DATASET}",
        })
        if (i + 1) % 25 == 0:
            print(f"downloaded {i + 1}/{len(selected)}", flush=True)
        time.sleep(0.05)

    strata = {
        "by_capture": dict(Counter(r["capture"] for r in rows_out)),
        "by_printed_from": dict(Counter(r["printed_from"] for r in rows_out)),
        "by_capture_and_hebrew": {
            f"{cap}|hebrew={str(h)}": sum(1 for r in rows_out if r["capture"] == cap
                                          and r["has_hebrew_letters"] == h)
            for cap in CAPTURES for h in (True, False)
            if any(r["capture"] == cap and r["has_hebrew_letters"] == h for r in rows_out)
        },
        "hebrew_letters_rows": sum(1 for r in rows_out if r["has_hebrew_letters"]),
        "shards": dict(Counter(r["shard"] for r in rows_out)),
    }
    manifest = {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "dataset_revision": dataset_revision,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET}",
        "dataset_manifest_url": f"https://huggingface.co/datasets/{DATASET}/resolve/main/manifest.json",
        "licence": LICENCE,
        "licence_note": ("HF card license: other / license_name: cbs-licence; row licence records "
                         "CBS use licence (content) + CC0-1.0 (pictures and labels)."),
        "credit": CREDIT_CBS,
        "held_out": False,
        "held_out_note": ("TRAIN-only dataset used to train HeOCR readers; this panel is a bounded "
                          "development-distribution sample for table v1.2, not a held-out quality claim."),
        "selection": {
            "method": ("metadata from 12 deterministic 100-row windows of the HF datasets-server rows API "
                       "spread across both parquet shards, then fixed stratified pick: per capture kind "
                       "(6 kinds) 12 Hebrew-letter rows + 13 other rows, evenly spaced positions in the "
                       "row_idx-sorted stratum, then deterministic backup top-up to 150"),
            "windows": window_log,
            "total_rows_in_dataset": TOTAL_ROWS,
            "shard0_rows": SHARD0_ROWS,
            "quota_total": QUOTA_TOTAL,
            "hebrew_quota_per_capture": HEBREW_QUOTA_PER_CAPTURE,
            "seed": "none; pure index/position formula",
            "image_bytes": "datasets-server cached asset JPEG (re-encoded by the server; decodes to the declared width x height); declared parquet image_sha256 is recorded per row as image_sha256_declared and the downloaded bytes hash as served_image_sha256",
            "window_row_indices": sorted(pool),
        },
        "counts": {
            "rows": len(rows_out),
            "dropped": len(dropped),
            "hebrew_letters_rows": strata["hebrew_letters_rows"],
            "strata": strata,
        },
        "dropped_rows": dropped,
        "rows": rows_out,
    }
    path = out_dir / args.manifest_name
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path}: {len(rows_out)} rows, dropped {len(dropped)}", flush=True)
    print(json.dumps(strata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
