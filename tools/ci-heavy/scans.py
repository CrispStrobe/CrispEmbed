"""Measure diplomatic OCR on fixed body-text excerpts from three Mannheim scans."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from historical_ocr import native
from compare_tesseract_fraktur import distance

PROFILE = 'lector-4b-v2'
GT = '4481981456350ae9ae93bc3eb3740ce9024a4178'
PIN = Path(__file__).with_name('scans.json')


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def excerpt(path, xml):
    page = ET.parse(xml).find('{*}Page')
    with Image.open(path) as src:
        if src.size != tuple(int(page.get(k)) for k in ('imageWidth', 'imageHeight')):
            raise ValueError('Mismatched scan')
        # First body region containing at least five lines. Keep five contiguous lines.
        lines = next(lines[:5] for region in page.findall('.//{*}TextRegion')
                     if len(lines := region.findall('{*}TextLine')) >= 5)
        mask = Image.new('L', src.size)
        draw = ImageDraw.Draw(mask)
        for line in lines:
            points = line.find('{*}Coords').get('points')
            draw.polygon([tuple(map(int, pt.split(','))) for pt in points.split()], fill=255)
        from PIL import ImageFilter
        # Bridge narrow gaps in touching line polygons before cropping.
        bounds = mask.getbbox()
        mask.paste(mask.crop(bounds).filter(ImageFilter.MaxFilter(5)), bounds)
        box = mask.getbbox()
        crop = Image.new('L', (box[2]-box[0]+40, box[3]-box[1]+40), 255)
        crop.paste(src.crop(box), (20, 20), mask.crop(box))
    target = '\n'.join(line.findtext('{*}TextEquiv/{*}Unicode') for line in lines)
    return crop, target, [line.get('id') for line in lines]


def score(target, raw):
    a, b = [unicodedata.normalize('NFC', s) for s in (target, raw)]
    edits = distance(a, b)
    return dict(edits=edits, chars=len(a), cer=edits/len(a),
                flat_edits=distance(' '.join(a.split()), ' '.join(b.split())),
                long_s=[s.count('ſ') for s in (a, b)],
                breaks=[s.count('\n') for s in (a, b)])


def fetch(url, path, digest):
    subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                    '--retry', '4', '--max-time', '180', '-o', path, url], check=True)
    if sha(path) != digest:
        raise ValueError(f'Source drift for {path}')


def main():
    from huggingface_hub import hf_hub_download
    work = Path('/mnt/lector')
    work.mkdir(exist_ok=True)
    data = ROOT / 'tests/results/lector' / PROFILE
    pin = json.loads((data / 'verified.json').read_text())
    audit = json.loads((data / 'portable.json').read_text())
    if pin['hub_revision'] != audit['hub_revision'] or sha(Path('bin/crispembed-quantize')) != audit['build']['quantizer']:
        raise ValueError('Different model revision or quantizer')
    cases = []
    for item in json.loads(PIN.read_text()):
        name = item['name']
        jpg, xml = work / (name+'.jpg'), work / (name+'.xml')
        fetch('https://digi.bib.uni-mannheim.de/reichsanzeiger.fcgi?FIF=/reichsanzeiger/film/'+item['scan'],
              jpg, item['image_sha'])
        fetch(f'https://raw.githubusercontent.com/UB-Mannheim/reichsanzeiger-gt/{GT}/data/reichsanzeiger-1820-1939/GT-PAGE/{name}.xml',
              xml, item['xml_sha'])
        crop, target, ids = excerpt(jpg, xml)
        if ids != item['lines']:
            raise ValueError('Unexpected lines')
        cases.append((name, crop, target))

    def download(label):
        row = pin['files'][label]
        path = Path(hf_hub_download(pin['destination'], row['filename'], revision=pin['hub_revision'],
                                    local_dir=work, token=False))
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('GGUF mismatch')
        return path

    lib = ctypes.CDLL('runtime/lib/libcrispembed.so')
    report = dict(commit=os.environ['GITHUB_SHA'], source=GT, revision=pin['hub_revision'], rows=[])
    for label in ('q8_0', 'q4_k', 'attention-q8'):
        recipe = audit['recipes'][label]
        if label == 'attention-q8':
            base = download('f16')
            path = work / 'trial.gguf'
            args = ['bin/crispembed-quantize', base, path, 'q4_k']
            for rule in recipe['rules']:
                args.extend(['--tensor-type', rule])
            subprocess.run(args, check=True)
            base.unlink()
            if sha(path) != recipe['sha256'] or path.stat().st_size != recipe['bytes']:
                raise ValueError('Mixed trial differs from audited bytes')
        else:
            path = download(label)
            if pin['files'][label]['sha256'] != recipe['sha256']:
                raise ValueError('Different published weights')
        outputs = native(lib, PROFILE, path, [c[1] for c in cases], 4)
        for (name, crop, target), (raw, stop) in zip(cases, outputs, strict=True):
            metrics = score(target, raw)
            report['rows'].append(dict(name=name, label=label, sha256=recipe['sha256'],
                                       target=target, raw=raw, stop=stop, **metrics))
            print(name, label, stop, metrics, flush=True)
            Path('readings.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
        path.unlink()
    if len(report['rows']) != 9 or any(r['stop'] != 'eos' or not r['raw'].strip() for r in report['rows']):
        raise RuntimeError('Incomplete native readings')


if __name__ == '__main__':
    main()
