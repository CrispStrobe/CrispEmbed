#!/usr/bin/env python3
"""Build the bounded held-out Hebrew print panel from Hebrew Wikisource pages.

Source: he.wikisource.org proofread `עמוד:` (Page:, ns=104) pages with
pagequality level >= 3 whose page transcription preserves printed line breaks,
plus the scanned book file pages (Wikimedia Commons public-domain scan for the
Seligman Baer 1901 edition; a local he.wikisource scan for the Agadat edition
whose file page has no explicit licence template, so its line crops are kept
out of Git and only hashes/URLs are committed).

Frozen panel: 80 lines over 3 pages / 2 books:
  - Seligman Baer, Seder Avodat Yisroel (1901 ed.).pdf page 5  (20 lines,
    Commons public domain scan; crops committed, CC BY-SA 4.0 page text)
  - AgadatHamelekhArtush recognized.pdf pages 1 and 4 (24 + 36 lines; page
    text CC BY-SA 4.0, scan file page licence not stated -> URLs/hashes only)

Page renders are 1280 px Wikimedia thumbnails (the server may cap smaller);
lines are cropped with a horizontal-projection peak segmenter (Gaussian
background subtraction, row-profile peaks at median line pitch, peak-centered
band windows).  Bands are paired one-to-one with the rendered wikitext
transcriptions only when the band count equals the GT line count (lines with
>=5 Hebrew letters, footnote-marker lines removed) and geometry checks pass
(band-height ratio 0.45-1.8x median, right-margin std <= 0.06 * width).  Each
accepted page was also spot-checked end-to-end: the print v1.1 model's line
readings align with the GT order (no off-by-one shifts), which is how the
Seligman Baer pages 7/8 were caught and rejected.

Usage:
  python3 tools/build_heocr_crnn_pages_panel.py \
      --out-manifest tests/results/heocr-crnn/20270101/panels/wikisource-he-print-80.json \
      --image-dir tests/data/heocr-crnn-panel/wikisource-he
"""

import argparse
import hashlib
import html as H
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy.signal import find_peaks

API_HE = "https://he.wikisource.org/w/api.php"
API_COMMONS = "https://commons.wikimedia.org/w/api.php"
UA = ("CrispEmbedHeocrCrnnPanel/1.0 "
      "(https://github.com/CrispStrobe/CrispEmbed; Hebrew print CER panel; "
      "contact: devnull@example.invalid)")

SOURCES = {
    "seligman": {
        "book": "seligman",
        "file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf",
        "host": "commons",
        "file_page": "https://commons.wikimedia.org/wiki/File:Seligman_Baer_-_Seder_Avodat_Yisroel_(1901_ed.).pdf",
        "published": "Seligman Baer, Seder Avodat Yisroel (1901 edition); public-domain scan on Wikimedia Commons",
        "script": "modern unvocalized square Hebrew prose print, single column",
        "crop_committed": True,
        "pages": [5],
    },
    "agadat": {
        "book": "agadat",
        "file": "AgadatHamelekhArtush recognized.pdf",
        "host": "he",
        "file_page": "https://he.wikisource.org/wiki/File:AgadatHamelekhArtush_recognized.pdf",
        "published": "Agadat Hamelekh Artush (modern square-Hebrew prose edition, Universitätsbibliothek Frankfurt scan)",
        "script": "modern unvocalized square Hebrew prose print, single column",
        "crop_committed": False,
        "pages": [1, 4],
    },
}

REJECTED = [
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 7,
     "reason": "rejected after geometry+alignment check: top running-header band separated by 1.89x median pitch; print-model spot check showed off-by-one line pairing"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 8,
     "reason": "rejected after alignment check: geometry passed (34/34) but the GT transcription merged a wrapped bibliography continuation, so bands 31-33 were shifted by one GT line (print-model spot check); not used"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 2,
     "reason": "count 52 detected bands vs 5 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 3,
     "reason": "count 7 detected bands vs 0 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 4,
     "reason": "count 26 detected bands vs 29 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 6,
     "reason": "right margin std 0.066 * width > 0.06 (count 27/27)"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 9,
     "reason": "count 33 detected bands vs 31 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 10,
     "reason": "count 37 detected bands vs 41 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 11,
     "reason": "count 33 detected bands vs 35 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 12,
     "reason": "count 33 detected bands vs 36 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 13,
     "reason": "count 33 detected bands vs 34 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 14,
     "reason": "count 23 detected bands vs 24 GT lines"},
    {"file": "Seligman Baer - Seder Avodat Yisroel (1901 ed.).pdf", "page": 15,
     "reason": "count 45 detected bands vs 37 GT lines"},
    {"file": "AgadatHamelekhArtush recognized.pdf", "page": 3,
     "reason": "geometry and print-model alignment passed (36 lines) but not selected (panel bounded; editorial bracket in GT line 19); scan file page has no explicit licence template"},
    {"file": "AgadatHamelekhArtush recognized.pdf", "page": 5,
     "reason": "geometry and print-model alignment passed (36 lines) but not selected (panel bounded; scan file page has no explicit licence template)"},
    {"file": "Hanokh-B.pdf", "page": 1,
     "reason": "count 28 detected bands vs 27 GT lines (two peaks on one line at bottom); public-domain scan but rejected"},
    {"file": "Falaquera Sefer ha-Mevaqqesh Warsaw 1924.pdf", "page": 9,
     "reason": "count 10 detected bands vs 19 GT lines (low-res 500px render)"},
    {"file": "Hut ameshulash basheharim.pdf", "page": 2,
     "reason": "count 37 detected bands vs 22 GT lines (multi-column page)"},
    {"file": "SD Luzzatto - Commentary on Bereshit.pdf", "page": 6,
     "reason": "count 21 detected bands vs 9 GT lines (500px render, multi-column)"},
    {"file": "Hebrewbooks org 19784.pdf", "page": 18,
     "reason": "reviewed render was two-column; not used"},
    {"file": "Aaron Hyman. Toldoth Tannaim veAmoraim. II. 1910.pdf", "page": 3,
     "reason": "reviewed render was two-column; not used"},
]

S = requests.Session()
S.headers["User-Agent"] = UA


def get(api, params, tries=5):
    last = None
    for i in range(tries):
        try:
            r = S.post(api, data=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"api failed: {last}")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def html_to_lines(h):
    h = re.sub(r'<div class="prp-page-qualityheader.*?</div>', '', h, count=1, flags=re.S)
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
    out = []
    for l in html_to_lines(html_text):
        l = l.strip()
        if l.startswith('^') or l.startswith('↑'):
            continue
        if sum(1 for c in l if '\u05d0' <= c <= '\u05ea') >= 5:
            out.append(l)
    return out


def ink_mask(gray):
    g = gray.astype(np.float32)
    W = g.shape[1]
    bg = cv2.GaussianBlur(g, (0, 0), max(8, 0.02 * W))
    ink = ((bg - g) > 28).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink


def bands_from_peaks(gray, min_distance=18, prominence=0.008, width_frac=0.7):
    H, W = gray.shape
    ink = ink_mask(gray)
    ink[:int(0.02 * H)] = 0
    ink[int(0.90 * H):] = 0
    rf = ink.mean(axis=1).astype(np.float64)
    rf[:int(0.02 * H)] = 0
    rf[int(0.90 * H):] = 0
    sm = np.convolve(rf, np.ones(5) / 5, 'same')
    peaks, _ = find_peaks(sm, distance=min_distance, prominence=prominence)
    pitch = float(np.median(np.diff(peaks))) if len(peaks) >= 2 else 27.0
    cap = 0.55 * pitch
    bands = []
    for p in peaks:
        y0 = max(int(0.02 * H), int(p - cap))
        y1 = min(int(0.90 * H), int(p + cap))
        sub = ink[y0:y1]
        rows = np.where(sub.sum(axis=1) >= 2)[0]
        if len(rows) == 0:
            continue
        yy0 = y0 + int(rows[0])
        yy1 = y0 + int(rows[-1]) + 1
        colsum = ink[yy0:yy1].sum(axis=0)
        cols = np.where(colsum >= 2)[0]
        if len(cols) == 0:
            continue
        strong = np.where(colsum >= max(2, int(0.01 * (yy1 - yy0))))[0]
        if len(strong) == 0:
            strong = cols
        x0, x1 = int(strong.min()), int(strong.max() + 1)
        bands.append({'y0': int(yy0), 'y1': int(yy1), 'x0': x0, 'x1': x1,
                      'height': int(yy1 - yy0), 'width': int(x1 - x0), 'peak': int(p)})
    if not bands:
        return [], ink
    medw = float(np.median([b['width'] for b in bands]))
    kept = [b for b in bands if b['width'] >= width_frac * medw]
    return kept, ink


def drop_header_band(bands, gt_count, gray_height):
    if len(bands) == gt_count + 1 and len(bands) >= 2:
        pitch = [bands[i + 1]['peak'] - bands[i]['peak'] for i in range(len(bands) - 1)]
        med = float(np.median(pitch))
        if bands[0]['peak'] < 0.18 * gray_height and pitch[0] > 1.35 * med:
            return bands[1:], True
    return bands, False


def source_info(code):
    meta = dict(SOURCES[code])
    if meta['host'] == 'commons':
        j = get(API_COMMONS, {'action': 'query', 'prop': 'imageinfo',
                              'iiprop': 'url|size|mime|sha1|timestamp|extmetadata',
                              'titles': 'File:' + meta['file'], 'format': 'json', 'formatversion': 2})
        p = j['query']['pages'][0]
        if 'imageinfo' not in p:
            raise SystemExit(f"file not found on Commons: {meta['file']}")
        ii = p['imageinfo'][0]
        em = ii.get('extmetadata', {})
        meta.update({
            'file_licence': em.get('LicenseShortName', {}).get('value'),
            'file_usage_terms': em.get('UsageTerms', {}).get('value'),
            'file_sha1': ii.get('sha1'),
            'file_timestamp': ii.get('timestamp'),
            'file_url': ii.get('url'),
            'page_text_licence': 'CC-BY-SA-4.0 (Hebrew Wikisource proofread page transcription; attribution required)',
        })
        if not meta.get('file_licence'):
            raise SystemExit(f"no licence on Commons page for {meta['file']}")
    else:
        j = get(API_HE, {'action': 'query', 'prop': 'imageinfo',
                         'iiprop': 'url|size|mime|sha1|timestamp',
                         'titles': 'File:' + meta['file'], 'format': 'json', 'formatversion': 2})
        p = j['query']['pages'][0]
        ii = p['imageinfo'][0] if 'imageinfo' in p else {}
        fp = get(API_HE, {'action': 'query', 'prop': 'revisions', 'rvprop': 'content',
                          'rvslots': 'main', 'titles': 'File:' + meta['file'],
                          'format': 'json', 'formatversion': 2})
        ftxt = fp['query']['pages'][0].get('revisions', [{}])[0].get('slots', {}).get('main', {}).get('content', '')
        meta.update({
            'file_licence': ('not stated on the he.wikisource file page (page description only); '
                             'line crops not redistributed here — hashes/URLs only'),
            'file_sha1': ii.get('sha1'),
            'file_timestamp': ii.get('timestamp'),
            'file_url': ii.get('url'),
            'file_page_description_len': len(ftxt),
            'page_text_licence': 'CC-BY-SA-4.0 (Hebrew Wikisource proofread page transcription; attribution required)',
            'crop_committed': False,
        })
    meta.pop('host', None)
    meta.pop('pages', None)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-manifest", default="tests/results/heocr-crnn/20270101/panels/wikisource-he-print-80.json")
    ap.add_argument("--image-dir", default="tests/data/heocr-crnn-panel/wikisource-he")
    args = ap.parse_args()
    image_dir = Path(args.image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.out_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sources = {}
    pages_out, rows = [], []
    for code, meta in SOURCES.items():
        sources[code] = source_info(code)
        for pg in meta['pages']:
            title = f'עמוד:{meta["file"]}/{pg}'
            rev = get(API_HE, {'action': 'query', 'prop': 'revisions',
                               'rvprop': 'ids|content|timestamp', 'rvslots': 'main',
                               'titles': title, 'format': 'json', 'formatversion': 2})
            p = rev['query']['pages'][0]
            if 'revisions' not in p:
                raise SystemExit(f"missing page {title}")
            r = p['revisions'][0]
            wikitext = r['slots']['main']['content']
            mq = re.search(r'pagequality\s+level="(\d)"', wikitext)
            quality = int(mq.group(1)) if mq else None
            if quality is None or quality < 3:
                raise SystemExit(f"{title}: quality {quality} < 3")
            parsed = get(API_HE, {'action': 'parse', 'page': title, 'prop': 'text',
                                  'format': 'json', 'formatversion': 2, 'disabletoc': 1})
            gt = clean_gt_lines(parsed['parse']['text'])
            img = get(API_HE, {'action': 'query', 'prop': 'imageinfo',
                               'iiprop': 'url|size|mime|sha1|timestamp',
                               'iiurlwidth': 1280, 'iiurlparam': f'page{pg}-1280px',
                               'titles': 'File:' + meta['file'], 'format': 'json', 'formatversion': 2})
            ip = img['query']['pages'][0]
            if 'imageinfo' not in ip:
                raise SystemExit(f"no imageinfo for {meta['file']}/{pg}")
            thumb = ip['imageinfo'][0]['thumburl']
            rr = S.get(thumb, timeout=120)
            rr.raise_for_status()
            raw = rr.content
            gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise SystemExit(f"render undecodable {title}")
            bands, ink = bands_from_peaks(gray)
            bands, header_dropped = drop_header_band(bands, len(gt), gray.shape[0])
            reasons = []
            if len(bands) != len(gt):
                reasons.append(f"count {len(bands)} bands vs {len(gt)} gt")
            if not reasons:
                hs = [b['height'] for b in bands]
                medh = float(np.median(hs))
                hr = [h / medh for h in hs]
                if min(hr) < 0.45 or max(hr) > 1.8:
                    reasons.append(f"height ratio {min(hr):.2f}-{max(hr):.2f}")
                x1std = float(np.std([b['x1'] for b in bands]))
                if x1std / gray.shape[1] > 0.06:
                    reasons.append(f"right margin std {x1std / gray.shape[1]:.3f} > 0.06")
                peaks = [b['peak'] for b in bands]
                diffs = list(np.diff(peaks))
                if diffs:
                    medp = float(np.median(diffs))
                    if max(diffs) > 1.6 * medp or min(diffs) < 0.55 * medp:
                        reasons.append(f"pitch outlier {min(diffs)}..{max(diffs)} vs median {medp:.1f}")
            if reasons:
                raise SystemExit(f"{title} rejected: {reasons}")
            page_id = f"{code}-p{pg:03d}"
            page_rows = []
            for i, (b, g) in enumerate(zip(bands, gt)):
                y0 = max(0, b['y0'] - 2)
                y1 = min(gray.shape[0], b['y1'] + 2)
                x0 = max(0, b['x0'] - 8)
                x1 = min(gray.shape[1], b['x1'] + 8)
                crop = gray[y0:y1, x0:x1]
                fname = f"{page_id}-l{i:02d}.png"
                ok, enc = cv2.imencode('.png', crop)
                if not ok:
                    raise SystemExit(f"png encode failed {fname}")
                data = enc.tobytes()
                (image_dir / fname).write_bytes(data)
                row = {
                    'id': f"{code}-p{pg}-l{i:02d}",
                    'file': fname,
                    'book': code,
                    'page_title': title,
                    'page_number': pg,
                    'pageid': p['pageid'],
                    'revid': r['revid'],
                    'rev_timestamp': r['timestamp'],
                    'quality': quality,
                    'crop_box': [int(x0), int(y0), int(x1), int(y1)],
                    'crop_size': [int(crop.shape[1]), int(crop.shape[0])],
                    'crop_sha256': sha256_bytes(data),
                    'crop_committed': bool(meta['crop_committed']),
                    'render_sha256': sha256_bytes(raw),
                    'text': g,
                }
                rows.append(row)
                page_rows.append(row)
            pages_out.append({
                'book': code,
                'page_title': title,
                'page_number': pg,
                'pageid': p['pageid'],
                'revid': r['revid'],
                'rev_timestamp': r['timestamp'],
                'quality': quality,
                'render_url': thumb.split('?')[0],
                'render_size': [int(gray.shape[1]), int(gray.shape[0])],
                'render_sha256': sha256_bytes(raw),
                'source_file_sha1': sources[code]['file_sha1'],
                'source_file_timestamp': sources[code]['file_timestamp'],
                'cropper': 'horizontal_projection_peaks',
                'cropper_params': {'diff_thresh': 28, 'prominence': 0.008, 'min_distance_px': 18,
                                   'peak_window_frac': 0.55, 'width_frac_of_median': 0.7,
                                   'header_band_dropped': header_dropped},
                'gt_lines': len(gt),
                'detected_bands': len(bands),
                'lines': len(page_rows),
                'selection_note': 'count/height/right-margin/pitch checks and print-model alignment spot check passed',
            })
            print(f"{title}: {len(page_rows)} lines, quality {quality}, rev {r['revid']}, "
                  f"render {gray.shape[1]}x{gray.shape[0]}", flush=True)
            time.sleep(0.4)

    manifest = {
        'label': 'wikisource-he-print-2books-80',
        'created': '2027-01-01',
        'description': 'Independent held-out Hebrew printed-page line panel from Hebrew Wikisource '
                       'proofread Page: pages (ns=104, pagequality >= 3) of two public/accessible 20th-century '
                       'Hebrew books; GT from the proofread page rendered through the MediaWiki parser; '
                       'line crops from Wikimedia page renders with a horizontal-projection cropper.',
        'dataset': 'he.wikisource.org proofread Page: pages (ns=104, quality >= 3) + scanned book files '
                   '(Commons public domain for Seligman Baer; local he.wikisource scan for Agadat)',
        'revision': 'frozen 2027-01-01 (per-page revision ids below; no page changed during the build)',
        'split': 'test',
        'held_out': True,
        'held_out_note': ('Independent source (Hebrew Wikisource printed book scans) not known to be in the '
                          'HeOCR training datasets; stated as an assumption because the HeOCR dataset cards '
                          'do not enumerate every source.'),
        'licence': 'Page transcriptions: CC-BY-SA-4.0 (Hebrew Wikisource). Seligman Baer scan: public domain '
                   '(Commons). Agadat scan: licence not stated on the file page, so only hashes/URLs are '
                   'committed (crops not redistributed); see sources.',
        'attribution': 'Text from he.wikisource.org (CC BY-SA 4.0); Seligman Baer 1901 scan public domain on '
                       'Wikimedia Commons; Agadat edition from he.wikisource. See sources and pages for '
                       'titles, revisions and licences.',
        'sources': list(sources.values()),
        'cropping': {
            'method': 'background-normalised ink (Gaussian blur sigma=0.02*width, diff>28, 2x2 open), '
                      'row-profile smoothed peaks (prominence 0.008, min distance 18 px), peak-centered '
                      'line windows at 0.55 * median pitch, ink rows/columns trimming, 8 px horizontal and '
                      '2 px vertical padding, grayscale PNG',
            'pairing': 'one-to-one in reading order (top to bottom) only when detected band count equals '
                       'rendered-GT line count (lines with >=5 Hebrew letters, footnote-marker lines '
                       'excluded) and geometry checks pass (band height ratio 0.45-1.8x median, right '
                       'margin x1 std <= 0.06*width, peak pitch within 0.55-1.6x median); one top '
                       'running-header band may be dropped when the page has exactly one extra band with '
                       'an above-pitch gap; accepted pages were spot-checked end-to-end with the print v1.1 '
                       'model readings for line-order alignment',
            'rejected_pages': REJECTED,
        },
        'normalization': {
            'raw': 'NFC source and hypothesis, trailing whitespace stripped',
            'norm': 'NFC, Hebrew points/cantillation U+0591..U+05BD/U+05BF/U+05C1/U+05C2/U+05C4/U+05C5/U+05C7 removed, Unicode punctuation removed, whitespace collapsed',
        },
        'counts': {
            'pages': len(pages_out),
            'books': len(SOURCES),
            'lines': len(rows),
            'lines_by_book': {code: sum(1 for r in rows if r['book'] == code) for code in SOURCES},
        },
        'pages': pages_out,
        'rejected_pages': REJECTED,
        'rows': rows,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')
    print(f"wrote {manifest_path}: {len(rows)} rows", flush=True)


if __name__ == '__main__':
    main()
