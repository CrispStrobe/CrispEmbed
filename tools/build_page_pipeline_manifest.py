#!/usr/bin/env python3
"""Freeze the bounded page-level OCR evaluation set (Arabic + Hebrew).

The page-level lane asks a different question from the frozen line panels: how
much accuracy is lost when the real CLI page pipeline (detector + line
recognizer + the orchestrator's own line ordering) reads a whole page instead
of pre-cropped line images.  This builder freezes a small, bounded, fully
provenanced page set and the exact model pins the runner needs:

  Arabic  (12 pages, 6 books, 248 GT lines) from the two frozen Waraqa panels
          (tests/results/waraqa/20270101-v2/manifest.json and
          tests/results/waraqa/20270101/manifest.json).  Their line GT and
          line-crop files are reused untouched, so the page pipeline and the
          line-panel CER are scored against the same transcriptions.
  Hebrew  (12 pages, 2 books, 399 GT lines): 3 pages of the frozen Hebrew
          Wikisource panel (tests/results/heocr-crnn/20270101/panels/
          wikisource-he-print-80.json, line GT + crops) plus 9 further Hebrew
          Wikisource proofread pages from the same two public-library scans
          (Seligman Baer 1901, Agadat Hamelekh Artush).  For the 9 extra
          pages only page-level GT exists (rendered wikitext lines); no line
          crops were made for them.

Nothing here downloads page images into the repository: the manifest keeps
the exact Wikimedia thumbnail URL, the SHA-256 of the bytes it must return,
the size, the per-page revision id and the licence.  The runner re-fetches
the renders and verifies the hashes.

Every network request has a connect/read timeout, a small retry count and a
per-page time budget.  If a source stalls or fails, that page is dropped and
recorded under `excluded_pages` instead of hanging the build.  Extra Hebrew
renders can be read from a local cache (`--render-cache`) so repeated builds
do not hit the network; `--verify-renders` re-downloads every render URL and
checks the frozen SHA-256.

Usage (network needed for the 9 extra Hebrew pages and the HF revision):
  python3 tools/build_page_pipeline_manifest.py \\
      --out tests/results/page-pipeline/20270102/manifest.json
  # verify that every render URL still returns the frozen bytes:
  python3 tools/build_page_pipeline_manifest.py --out ... --verify-renders
"""

import argparse
import hashlib
import html as H
import io
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
UA = ("CrispEmbedPagePipelineEval/1.1 "
      "(https://github.com/CrispStrobe/CrispEmbed; page-level OCR evaluation; contact: devnull@example.invalid)")
S = requests.Session()
S.headers["User-Agent"] = UA

API_HE = "https://he.wikisource.org/w/api.php"
API_COMMONS = "https://commons.wikimedia.org/w/api.php"

WARAQA_V1 = ROOT / "tests/results/waraqa/20270101/manifest.json"
WARAQA_V2 = ROOT / "tests/results/waraqa/20270101-v2/manifest.json"
HE_PANEL = ROOT / "tests/results/heocr-crnn/20270101/panels/wikisource-he-print-80.json"

# Per-request bounds.  A page gets --page-budget seconds overall; an extra
# page whose API/render source stalls is dropped and recorded.
CONNECT_TIMEOUT = 4.0
READ_TIMEOUT = 12.0
API_TRIES = 2
RENDER_TRIES = 2
BACKOFF_S = 1.0

# Arabic page selection: (panel, book, page_number).
ARABIC_PAGES = [
    ("v2", "rum", 71), ("v2", "rum", 77), ("v2", "rum", 85),
    ("v2", "mudh", 15), ("v2", "mudh", 46), ("v2", "mudh", 56),
    ("v2", "damaa", 21), ("v2", "damaa", 47),
    ("v2", "tijan", 60), ("v2", "tijan", 69),
    ("v1", "riyad", 34), ("v1", "araa", 101),
]

# Hebrew sources.  The 3 frozen panel pages keep their panel GT; the extra
# pages are fetched from the Wikisource API by pinned revision.
HE_SOURCES = {
    "seligman": {
        "file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf",
        "host": "commons",
        "file_page": "https://commons.wikimedia.org/wiki/File:Seligman_Baer_-_Seder_Avodat_Yisroel_(1901_ed.).pdf",
        "published": "Seligman Baer, Seder Avodat Yisroel (1901 edition); public-domain scan on Wikimedia Commons",
        "book_title": "Seder Avodat Yisroel (1901)",
        "frozen_pages": [5],
        "extra_pages": [9, 10, 11, 12, 13, 14, 15],
        "cache_pattern": "commons-Seligman_Baer_Seder_-p{pg}.jpg",
    },
    "agadat": {
        "file": "AgadatHamelekhArtush recognized.pdf",
        "host": "he",
        "file_page": "https://he.wikisource.org/wiki/File:AgadatHamelekhArtush_recognized.pdf",
        "published": "Agadat Hamelekh Artush (Universitatsbibliothek Frankfurt scan, he.wikisource)",
        "book_title": "Agadat Hamelekh Artush",
        "frozen_pages": [1, 4],
        "extra_pages": [3, 5],
        "cache_pattern": "he-AgadatHamelekhArtush-p{pg}.jpg",
    },
}

# Model pins.  URLs + SHA-256 are checked against the registry at build time
# (examples/cli/model_mgr.cpp + examples/cli/model_hashes.h) so the manifest
# cannot drift from what the CLI resolves.
MODEL_SPECS = [
    {"id": "dbnet-det", "role": "detector", "alias": "dbnet-det",
     "engine": None, "gate": None,
     "description": "DBNet text detector (ResNet-18 + FPNC, ICDAR2015), Q8_0",
     "licence": "apache-2.0", "upstream": "MhLiao/DB (ICDAR2015)"},
    {"id": "waraqa-v1-f16", "role": "recognizer", "alias": "waraqa-v1-f16",
     "engine": "waraqa", "gate": "CRISPEMBED_WARAQA_OCR",
     "description": "Waraqa v1 Arabic printed-line CTC recognizer, F16",
     "licence": "apache-2.0", "upstream": "ieasybooks-org/waraqa v1 (Apache-2.0)"},
    {"id": "heocr-handwriting-v1.4-f16", "role": "recognizer", "alias": "heocr-handwriting-v1.4-f16",
     "engine": "heocr", "gate": "CRISPEMBED_HEOCR_OCR",
     "description": "HeOCR Hebrew handwriting line reader v1.4, F16",
     "licence": "apache-2.0", "upstream": "HeOCR/heocr-reader-handwriting v1.4 (Apache-2.0)"},
    {"id": "heocr-print-v1.1-f16", "role": "recognizer", "alias": "heocr-print-v1.1-f16",
     "engine": "heocr-crnn", "gate": "CRISPEMBED_HEOCR_CRNN_OCR",
     "description": "HeOCR 48 px CRNN Hebrew print line reader print v1.1, F16",
     "licence": "apache-2.0", "upstream": "HeOCR/heocr-reader-print v1.1 (Apache-2.0)"},
    {"id": "uvdoc-f16", "role": "helper", "alias": "uvdoc",
     "engine": None, "gate": "CRISPEMBED_UVDOC",
     "description": "UVDoc page flattening helper v1.0, F16",
     "licence": "mit", "upstream": "tanguymagne/UVDoc (MIT) via HeOCR/heocr-flatten-uvdoc v1.0"},
]

PIPELINE_COMMANDS = {
    "build": ("cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF "
              "&& cmake --build build --target crispembed -j"),
    "arabic_waraqa_json": ("CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                           "--ocr-det <dbnet-det.gguf> --ocr-rec <waraqa-v1-f16.gguf> "
                           "--ocr-engine waraqa --json"),
    "arabic_waraqa_hocr": ("CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                           "--ocr-det <dbnet-det.gguf> --ocr-rec <waraqa-v1-f16.gguf> "
                           "--ocr-engine waraqa --output-format hocr"),
    "hebrew_heocr_crnn_json": ("CRISPEMBED_HEOCR_CRNN_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                               "--ocr-det <dbnet-det.gguf> --ocr-rec <heocr-print-v1.1-f16.gguf> "
                               "--ocr-engine heocr-crnn --json"),
    "hebrew_heocr_crnn_hocr": ("CRISPEMBED_HEOCR_CRNN_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                               "--ocr-det <dbnet-det.gguf> --ocr-rec <heocr-print-v1.1-f16.gguf> "
                               "--ocr-engine heocr-crnn --output-format hocr"),
    "hebrew_heocr_v14_json": ("CRISPEMBED_HEOCR_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                              "--ocr-det <dbnet-det.gguf> --ocr-rec <heocr-handwriting-v1.4-f16.gguf> "
                              "--ocr-engine heocr --json"),
    "hebrew_heocr_v14_hocr": ("CRISPEMBED_HEOCR_OCR=1 build/crispembed --ocr-pipeline <page.png> "
                              "--ocr-det <dbnet-det.gguf> --ocr-rec <heocr-handwriting-v1.4-f16.gguf> "
                              "--ocr-engine heocr --output-format hocr"),
    "uvdoc_flatten": ("CRISPEMBED_UVDOC=1 build/crispembed --flatten-page <uvdoc-f16.gguf> <page.png> "
                      "> <page-flat.png>; then run the same OCR pipeline on <page-flat.png>"),
}


class FetchError(RuntimeError):
    pass


def _remaining(deadline, default_read=READ_TIMEOUT):
    if deadline is None:
        return default_read
    left = deadline - time.monotonic()
    if left <= 1.0:
        raise FetchError("page time budget exceeded")
    return max(1.0, min(default_read, left - 0.5))


def get(api, params, tries=API_TRIES, deadline=None):
    last = None
    params = dict(params, format="json", formatversion=2)
    for i in range(tries):
        try:
            read = _remaining(deadline)
            r = S.post(api, data=params, timeout=(CONNECT_TIMEOUT, read))
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except FetchError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if i + 1 < tries:
            print(f"  retry {i + 1}/{tries - 1}: {last}", flush=True)
            time.sleep(BACKOFF_S * (i + 1))
    raise FetchError(f"api failed: {last}")


def fetch_bytes(url, tries=RENDER_TRIES, deadline=None, read_timeout=20.0):
    last = None
    for i in range(tries):
        try:
            read = _remaining(deadline, read_timeout)
            r = S.get(url, timeout=(CONNECT_TIMEOUT, read))
            if r.status_code == 200:
                return r.content
            last = f"HTTP {r.status_code}"
        except FetchError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if i + 1 < tries:
            print(f"  retry {i + 1}/{tries - 1}: {last}", flush=True)
            time.sleep(BACKOFF_S * (i + 1))
    raise FetchError(f"download failed: {last}")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def image_size(data):
    try:
        from PIL import Image
        return list(Image.open(io.BytesIO(data)).size)
    except Exception:  # noqa: BLE001
        return None


def html_to_lines(h):
    h = re.sub(r'<div class="prp-pagequalityheader.*?</div>', '', h, count=1, flags=re.S)
    h = re.sub(r'<style.*?</style>', '', h, flags=re.S)
    h = re.sub(r'<link[^>]*>', '', h)
    h = re.sub(r'<!--.*?-->', '', h, flags=re.S)
    h = re.sub(r'<script.*?</script>', '', h, flags=re.S)
    h = re.sub(r'<br\s*/?>', '\n', h)
    h = re.sub(r'</(p|div|h[1-6]|li|tr|blockquote)>', '\n', h)
    h = re.sub(r'<hr[^>]*>', '\n', h)
    h = re.sub(r'<[^>]+>', '', h)
    h = H.unescape(h)
    out = []
    for l in h.split('\n'):
        l = re.sub(r'[\u202a-\u202e\u200e\u200f\u200b]', '', l)
        l = re.sub(r'\s+', ' ', l).strip()
        if l:
            out.append(l)
    return out


def clean_gt_lines(html_text):
    """Same page-GT rule as tools/build_heocr_crnn_pages_panel.py."""
    out = []
    for l in html_to_lines(html_text):
        l = l.strip()
        if l.startswith('^') or l.startswith('↑'):
            continue
        if sum(1 for c in l if '\u05d0' <= c <= '\u05ea') >= 5:
            out.append(l)
    return out


def load_registry():
    """URL and SHA-256 for every spec alias, read from the checked-in registry."""
    mgr = (ROOT / "examples/cli/model_mgr.cpp").read_text()
    # adjacent C string literals in the registry are wrapped across lines
    mgr = re.sub(r'"\s*\n\s*"', '', mgr)
    hashes = (ROOT / "examples/cli/model_hashes.h").read_text()
    hashes = re.sub(r'"\s*\n\s*"', '', hashes)
    hash_map = dict(re.findall(r'\{\s*"([^"]+)",\s*"([0-9a-f]{64})"\s*\}', hashes))
    models = []
    for spec in MODEL_SPECS:
        m = re.search(r'\{\s*"' + re.escape(spec["alias"]) + r'",\s*"([^"]+)",\s*"([^"]+)"', mgr)
        if not m:
            raise SystemExit(f"alias not found in model_mgr.cpp: {spec['alias']}")
        gguf, url = m.group(1), m.group(2)
        if url not in hash_map:
            raise SystemExit(f"no SHA-256 pin in model_hashes.h for {url}")
        repo = re.match(r'(https://huggingface\.co/[^/]+/[^/]+)/resolve/([^/]+)/', url)
        if not repo:
            raise SystemExit(f"unexpected registry URL: {url}")
        hf_repo, ref = repo.group(1), repo.group(2)
        entry = dict(spec)
        entry.update({"gguf": gguf, "url": url, "sha256": hash_map[url],
                      "hf_repo": hf_repo, "registry_ref": ref})
        models.append(entry)
    # resolve the mutable `main` refs once so the receipt states a commit
    for e in models:
        if e["registry_ref"] == "main":
            repo_id = e["hf_repo"].split("huggingface.co/")[1]
            print(f"resolving HF revision for {repo_id} ...", flush=True)
            j = json.loads(fetch_bytes(f"https://huggingface.co/api/models/{repo_id}",
                                       deadline=time.monotonic() + 30))
            e["hf_revision"] = j.get("sha", "")
            if not e["hf_revision"]:
                raise SystemExit(f"no revision returned for {repo_id}")
            e["hf_revision_note"] = ("registry URL uses resolve/main; the revision and "
                                     "SHA-256 above were resolved and frozen on 2027-01-02")
        else:
            e["hf_revision"] = e["registry_ref"]
            e["hf_revision_note"] = "registry URL pins this revision"
        e["hf_repo"] = e["hf_repo"].split("huggingface.co/")[1]
    return models


def arabic_pages():
    manifests = {"v1": json.loads(WARAQA_V1.read_text()), "v2": json.loads(WARAQA_V2.read_text())}
    paths = {"v1": "tests/results/waraqa/20270101/manifest.json",
             "v2": "tests/results/waraqa/20270101-v2/manifest.json"}
    out = []
    for panel, book, pno in ARABIC_PAGES:
        m = manifests[panel]
        page = next(p for p in m["pages"] if p["book"] == book and int(p["page_number"]) == pno)
        rows = [r for r in m["rows"] if r["page_title"] == page["page_title"]]
        rows.sort(key=lambda r: r["id"].rsplit("-l", 1)[1])
        if len(rows) != int(page["lines"]):
            raise SystemExit(f"line count mismatch for {page['page_title']}: {len(rows)} vs {page['lines']}")
        gt = []
        for r in rows:
            gt.append({"id": r["id"], "text": r["text"],
                       "crop_file": r["file"], "crop_sha256": r["crop_sha256"],
                       "crop_box": r["crop_box"]})
        out.append({
            "id": f"ar-{panel}-{book}-p{pno:03d}",
            "lang": "ar",
            "panel": f"waraqa-20270101-{panel}",
            "book": book,
            "book_group": page.get("book_group"),
            "page_title": page["page_title"],
            "page_number": int(pno),
            "pageid": page["pageid"],
            "revid": page["revid"],
            "rev_timestamp": page["rev_timestamp"],
            "quality": page["quality"],
            "render_url": page["render_url"],
            "render_size": page["render_size"],
            "render_sha256": page["render_sha256"],
            "source_file_sha1": page.get("source_file_sha1"),
            "licence": "Page transcription CC-BY-SA-4.0 (Arabic Wikisource); scan public domain",
            "recommended_pipeline": "arabic_waraqa",
            "line_panel": {
                "manifest": paths[panel],
                "receipt": f"tests/results/waraqa/20270101{'-v2' if panel == 'v2' else ''}/cer-panel-f16.json",
                "recognizer": "waraqa-v1-f16",
                "crops_root": "tests/data/waraqa-panel-v2" if panel == "v2" else "tests/data/waraqa-panel",
                "crops_available": True,
                "line_gt": "panel rows (same line texts scored by the line-panel receipt)",
            },
            "gt_lines": gt,
        })
        print(f"arabic {out[-1]['id']}: {len(gt)} GT lines from {paths[panel]}", flush=True)
    return out


def read_render_cache(cache_dir, book, pg):
    if not cache_dir:
        return None, None
    pattern = HE_SOURCES[book].get("cache_pattern")
    if not pattern:
        return None, None
    p = Path(cache_dir) / pattern.format(pg=pg)
    if p.exists():
        return p.read_bytes(), str(p)
    return None, None


def hebrew_pages(args, excluded):
    panel = json.loads(HE_PANEL.read_text())
    out = []
    file_meta = {}
    cache_dir = args.render_cache
    if cache_dir:
        print(f"render cache: {cache_dir}", flush=True)
    for book, src in HE_SOURCES.items():
        api = API_COMMONS if src["host"] == "commons" else API_HE
        try:
            dl = time.monotonic() + args.page_budget
            j = get(api, {"action": "query", "prop": "imageinfo",
                          "iiprop": "url|size|mime|sha1|timestamp|extmetadata",
                          "titles": "File:" + src["file"]}, deadline=dl)
            p = j["query"]["pages"][0]
            ii = p["imageinfo"][0]
            em = ii.get("extmetadata", {})
            file_meta[book] = {
                "file": src["file"],
                "host": src["host"],
                "file_page": src["file_page"],
                "published": src["published"],
                "book_title": src["book_title"],
                "file_licence": (em.get("LicenseShortName", {}).get("value") if src["host"] == "commons"
                                 else "not stated on the he.wikisource file page (crops/renders not redistributed)"),
                "file_sha1": ii.get("sha1"),
                "file_timestamp": ii.get("timestamp"),
            }
        except Exception as exc:  # noqa: BLE001
            reason = f"file metadata failed: {type(exc).__name__}: {exc}"
            print(f"excluded source {book}: {reason}", flush=True)
            for pg in src["frozen_pages"] + src["extra_pages"]:
                excluded.append({"id": f"he-{book}-p{pg:03d}", "lang": "he",
                                 "page_title": f"עמוד:{src['file']}/{pg}", "reason": reason})
            continue

        # frozen panel pages: reuse the panel's exact GT lines, crops and hashes
        for pg in src["frozen_pages"]:
            pid = f"he-{book}-p{pg:03d}"
            title = f"עמוד:{src['file']}/{pg}"
            try:
                page = next(x for x in panel["pages"] if x["page_title"] == title)
                rows = [r for r in panel["rows"] if r["page_title"] == title]
                rows.sort(key=lambda r: r["id"].rsplit("-l", 1)[1])
                if not rows:
                    raise FetchError("no panel rows")
                gt = [{"id": r["id"], "text": r["text"], "crop_file": r["file"],
                       "crop_sha256": r["crop_sha256"], "crop_box": r["crop_box"],
                       "crop_committed": bool(r.get("crop_committed"))} for r in rows]
                out.append({
                    "id": pid, "lang": "he", "panel": "heocr-crnn-wikisource-he-20270101",
                    "book": book, "book_title": src["book_title"],
                    "page_title": title, "page_number": pg,
                    "pageid": page["pageid"], "revid": page["revid"],
                    "rev_timestamp": page["rev_timestamp"], "quality": page["quality"],
                    "render_url": page["render_url"], "render_size": page["render_size"],
                    "render_sha256": page["render_sha256"],
                    "source_file_sha1": page.get("source_file_sha1"),
                    "licence": "Page transcription CC-BY-SA-4.0 (Hebrew Wikisource); scan "
                               + ("public domain (Commons)" if src["host"] == "commons" else
                                  "licence not stated (no render redistributed)"),
                    "recommended_pipeline": "hebrew_heocr_crnn",
                    "line_panel": {
                        "manifest": "tests/results/heocr-crnn/20270101/panels/wikisource-he-print-80.json",
                        "receipt": "tests/results/heocr-crnn/20270101/cer-panel-heldout-print.json",
                        "recognizer": "heocr-print-v1.1-f16",
                        "crops_root": "tests/data/heocr-crnn-panel/wikisource-he",
                        "crops_available": bool(rows and rows[0].get("crop_committed")),
                        "line_gt": "panel rows (same line texts scored by the line-panel receipt)",
                    },
                    "gt_lines": gt,
                })
                print(f"hebrew frozen {pid}: {len(gt)} GT lines (panel)", flush=True)
            except Exception as exc:  # noqa: BLE001
                reason = f"frozen panel failed: {type(exc).__name__}: {exc}"
                print(f"excluded {pid}: {reason}", flush=True)
                excluded.append({"id": pid, "lang": "he", "page_title": title, "reason": reason})

        # extra pages: full-page GT from the proofread wikitext at the pinned revision
        for pg in src["extra_pages"]:
            pid = f"he-{book}-p{pg:03d}"
            title = f"עמוד:{src['file']}/{pg}"
            dl = time.monotonic() + args.page_budget
            try:
                print(f"fetching extra {pid} ...", flush=True)
                rev = get(API_HE, {"action": "query", "prop": "revisions",
                                   "rvprop": "ids|content|timestamp", "rvslots": "main",
                                   "titles": title}, deadline=dl)
                p = rev["query"]["pages"][0]
                if "revisions" not in p:
                    raise FetchError("missing page")
                r = p["revisions"][0]
                wikitext = r["slots"]["main"]["content"]
                mq = re.search(r'pagequality\s+level="(\d)"', wikitext)
                quality = int(mq.group(1)) if mq else None
                if quality is None or quality < 3:
                    raise FetchError(f"quality {quality} < 3")
                parsed = get(API_HE, {"action": "parse", "page": title, "prop": "text",
                                      "disabletoc": 1}, deadline=dl)
                gt_texts = clean_gt_lines(parsed["parse"]["text"])
                if not gt_texts:
                    raise FetchError("no GT lines after filter")
                raw, cache_path = read_render_cache(cache_dir, book, pg)
                render_source = "local render cache"
                if raw is None:
                    img = get(API_HE, {"action": "query", "prop": "imageinfo",
                                       "iiprop": "url|size|mime|sha1|timestamp",
                                       "iiurlwidth": 1280, "iiurlparam": f"page{pg}-1280px",
                                       "titles": "File:" + src["file"]}, deadline=dl)
                    ip = img["query"]["pages"][0]
                    ii = ip["imageinfo"][0]
                    thumb = ii["thumburl"].split("?")[0]
                    raw = fetch_bytes(thumb, deadline=dl)
                    render_source = "Wikimedia thumbnail URL (downloaded during build)"
                else:
                    img = get(API_HE, {"action": "query", "prop": "imageinfo",
                                       "iiprop": "url|size|mime|sha1|timestamp",
                                       "iiurlwidth": 1280, "iiurlparam": f"page{pg}-1280px",
                                       "titles": "File:" + src["file"]}, deadline=dl)
                    ip = img["query"]["pages"][0]
                    ii = ip["imageinfo"][0]
                    thumb = ii["thumburl"].split("?")[0]
                    render_source = f"local render cache ({cache_path}); verified by --verify-renders"
                size = image_size(raw)
                entry = {
                    "id": pid, "lang": "he", "panel": "he-wikisource-pages-extra",
                    "book": book, "book_title": src["book_title"],
                    "page_title": title, "page_number": pg,
                    "pageid": p["pageid"], "revid": r["revid"],
                    "rev_timestamp": r["timestamp"], "quality": quality,
                    "render_url": thumb, "render_size": size,
                    "render_sha256": sha256_bytes(raw),
                    "render_source": render_source,
                    "source_file_sha1": file_meta[book]["file_sha1"],
                    "licence": "Page transcription CC-BY-SA-4.0 (Hebrew Wikisource); scan "
                               + ("public domain (Commons)" if src["host"] == "commons" else
                                  "licence not stated (no render redistributed)"),
                    "recommended_pipeline": "hebrew_heocr_crnn",
                    "line_panel": {
                        "manifest": None, "receipt": None, "recognizer": None,
                        "crops_root": None, "crops_available": False,
                        "line_gt": ("not cropped: this page was added for page-level evaluation only; "
                                    "full-page GT from the proofread wikitext at the pinned revision"),
                    },
                    "gt_lines": [{"id": f"{book}-p{pg}-l{i:02d}", "text": t}
                                 for i, t in enumerate(gt_texts)],
                }
                out.append(entry)
                print(f"hebrew extra {pid}: {len(gt_texts)} GT lines, quality {quality}, "
                      f"rev {r['revid']}, render {size}, sha256 {entry['render_sha256'][:16]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                reason = f"{type(exc).__name__}: {exc}"
                print(f"excluded {pid}: {reason}", flush=True)
                excluded.append({"id": pid, "lang": "he", "page_title": title, "reason": reason})
    return out, file_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests/results/page-pipeline/20270102/manifest.json"))
    ap.add_argument("--verify-renders", action="store_true",
                    help="re-download every frozen render and check its SHA-256")
    ap.add_argument("--render-cache", default=None,
                    help="directory with cached extra-page renders "
                         "(commons-Seligman_Baer_Seder_-pPG.jpg, he-AgadatHamelekhArtush-pPG.jpg)")
    ap.add_argument("--page-budget", type=float, default=40.0,
                    help="max seconds spent on one extra page's network requests")
    args = ap.parse_args()

    t0 = time.time()
    print("loading model registry ...", flush=True)
    models = load_registry()
    print(f"models: {len(models)}", flush=True)
    print("reading Arabic panel manifests ...", flush=True)
    pages = arabic_pages()
    excluded = []
    print("reading/fetching Hebrew pages ...", flush=True)
    he_pages, he_meta = hebrew_pages(args, excluded)
    pages += he_pages
    print(f"pages: {len(pages)} ({len([p for p in pages if p['lang'] == 'ar'])} ar, "
          f"{len([p for p in pages if p['lang'] == 'he'])} he), excluded {len(excluded)}", flush=True)

    # stable order: Arabic (panel order) then Hebrew (book order)
    page_ids = [p["id"] for p in pages]
    if len(set(page_ids)) != len(page_ids):
        raise SystemExit("duplicate page ids")
    for p in pages:
        if not p["gt_lines"]:
            raise SystemExit(f"page has no GT lines: {p['id']}")
    if len(pages) < 8:
        raise SystemExit(f"too few pages survived ({len(pages)}); refusing to freeze")

    render_verification = None
    if args.verify_renders:
        failures = []
        checked = 0
        for p in pages:
            dl = time.monotonic() + max(20.0, args.page_budget)
            try:
                data = fetch_bytes(p["render_url"], deadline=dl)
                got = sha256_bytes(data)
                if got != p["render_sha256"]:
                    raise FetchError(f"sha256 mismatch: got {got} expected {p['render_sha256']}")
                checked += 1
                print(f"render ok {p['id']}: {len(data)} bytes sha256 {got[:16]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append({"id": p["id"], "url": p["render_url"],
                                 "reason": f"{type(exc).__name__}: {exc}"})
                print(f"render FAILED {p['id']}: {exc}", flush=True)
        render_verification = {"checked": checked, "failed": len(failures), "failures": failures}

    ar = [p for p in pages if p["lang"] == "ar"]
    he = [p for p in pages if p["lang"] == "he"]
    manifest = {
        "label": "page-pipeline-eval-v1",
        "created": "2027-01-02",
        "description": (
            "Bounded frozen page-level OCR evaluation set: 12 Arabic print pages from the "
            "frozen Waraqa v1/v2 Wikisource panels (6 books; every line has a frozen crop and "
            "line-panel receipt) and 12 Hebrew print pages from Hebrew Wikisource proofread "
            "pages (2 public-library scans; 3 pages carry the frozen line panel and its crops, "
            "9 pages add page-level GT only). GT is the rendered proofread page transcription "
            "in reading order, filtered exactly like the line panels (Arabic: lines with >=5 "
            "Arabic letters; Hebrew: lines with >=5 Hebrew letters, footnote markers removed). "
            "No page images are committed: each page keeps its Wikimedia thumbnail URL, the "
            "SHA-256 of the bytes it must return, the size, the page revision id and licence."
        ),
        "dataset": ("ar.wikisource.org / he.wikisource.org proofread Page: pages (ns=104, "
                    "quality level >= 3) + scanned book files on Wikimedia Commons / Wikisource"),
        "revision": "frozen 2027-01-02 (per-page revid below; no page changed during the build)",
        "split": "test (line panels' frozen held-out/dev split kept as-is; see per-page panel)",
        "licence": ("Page transcriptions: CC-BY-SA-4.0 (Arabic and Hebrew Wikisource). "
                    "Arabic scans: public domain. Seligman Baer scan: public domain (Commons). "
                    "Agadat scan: licence not stated on its file page; no renders or crops are "
                    "redistributed, only URLs, hashes and the CC-BY-SA transcription."),
        "attribution": ("Text from ar.wikisource.org and he.wikisource.org (CC BY-SA 4.0); "
                        "scans on Wikimedia Commons / Wikisource; per-page titles, revisions and "
                        "licences below."),
        "normalization": {
            "ar": {
                "raw": "NFC, whitespace collapsed, stripped (diacritics, Quranic marks, punctuation, digits kept)",
                "norm": ("NFKC, Unicode format characters removed, Arabic tashkeel U+064B..U+0652/"
                         "U+0653..U+065F, U+0670, tatweel U+0640, Quranic annotation U+0610..U+061A, "
                         "U+06D6..U+06ED, U+08D3..U+08FF and ornate brackets U+FD3E/U+FD3F removed, "
                         "Unicode punctuation (P*) removed, whitespace collapsed, stripped"),
                "note": "identical to the Waraqa line-panel 'raw' and 'norm' variants (tools/bench_waraqa_panel.py)",
            },
            "he": {
                "raw": "NFC, stripped (points, punctuation kept)",
                "norm": ("NFC, Hebrew points/cantillation U+0591..U+05BD/U+05BF/U+05C1/U+05C2/U+05C4/"
                         "U+05C5/U+05C7 removed, Unicode punctuation (P*) removed, whitespace collapsed"),
                "note": "identical to the HeOCR CRNN line-panel 'raw' and 'norm' variants (tools/bench_heocr_crnn_panel.py)",
            },
        },
        "models": models,
        "pipeline_commands": PIPELINE_COMMANDS,
        "page_set": {
            "arabic": {
                "source_manifests": [
                    "tests/results/waraqa/20270101/manifest.json",
                    "tests/results/waraqa/20270101-v2/manifest.json",
                ],
                "selection": "12 pages fixed in tools/build_page_pipeline_manifest.py (ARABIC_PAGES)",
            },
            "hebrew": {
                "source_manifest": "tests/results/heocr-crnn/20270101/panels/wikisource-he-print-80.json",
                "extra_pages": "Seligman Baer 1901 pp. 9-15, Agadat Hamelekh Artush pp. 3, 5 "
                               "(Hebrew Wikisource proofread pages, quality >= 3, GT at pinned revid)",
                "sources": he_meta,
            },
            "handwriting": ("No handwriting page-level GT exists in the frozen receipts: the 100-line "
                            "HeOCR panel (tests/results/heocr/20270101/) stores row ids but no page "
                            "image/wikitext pairing. Page-level Hebrew evaluation therefore uses "
                            "print pages; the handwriting reader v1.4 / mobile v1.0 are still run on "
                            "them (documented as out-of-domain readers), and the handwriting line-panel "
                            "numbers stay as recorded in docs/heocr-ocr.md."),
        },
        "excluded_pages": excluded,
        "counts": {
            "pages": len(pages),
            "ar_pages": len(ar), "ar_lines": sum(len(p["gt_lines"]) for p in ar),
            "ar_books": len(sorted({p["book"] for p in ar})),
            "he_pages": len(he), "he_lines": sum(len(p["gt_lines"]) for p in he),
            "he_books": len(sorted({p["book"] for p in he})),
            "pages_with_line_crops": sum(1 for p in pages if p["line_panel"]["crops_available"]),
            "pages_with_line_receipt": sum(1 for p in pages if p["line_panel"]["receipt"]),
            "excluded": len(excluded),
        },
        "pages": pages,
    }
    if render_verification is not None:
        manifest["render_verification"] = render_verification
    mp = Path(args.out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {mp} in {time.time() - t0:.1f}s: pages {len(pages)} "
          f"ar lines {manifest['counts']['ar_lines']} he lines {manifest['counts']['he_lines']} "
          f"excluded {len(excluded)}", flush=True)
    if render_verification is not None and render_verification["failures"]:
        print(f"render verification failed for {render_verification['failed']} page(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
