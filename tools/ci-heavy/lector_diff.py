"""Read-only pinned Lector comparisons. Candidate weights never leave the scratch directory."""
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PUB = runpy.run_path(str(HERE / 'lector_publish.py'))
NAME, WORK = sys.argv[1], Path(sys.argv[2]).resolve()
PIN = json.loads((HERE / 'lector_diff_pins.json').read_text())[NAME]
OUT = WORK / 'receipts'
sha = PUB['sha']
write = PUB['write']
CASES = ('latin', 'long-s')
ANCHORS = {"latin":"a3e1d9ab43807c088a0647fc236373d88aff67883c3d1ea23064ea08d9d1ab06","long-s":"b8cd19e3c55e8547e97374312f87dafcc5d53c5d421f721fec8dc44c37de5f6b"}
TRIALS = {
    'tied-attention-q8': ['l.embed_tokens.weight=q8_0', 'l.layers.*.self_attn.*_proj.weight=q8_0'],
    'down-q8': ['l.layers.*.mlp.down_proj.weight=q8_0'],
    'delta-out-q8': ['l.layers.*.linear_attn.out_proj.weight=q8_0'],
    'mlp-q8': ['l.layers.*.mlp.*_proj.weight=q8_0'],
    'attention-down-q8': ['l.layers.*.self_attn.*_proj.weight=q8_0', 'l.layers.*.mlp.down_proj.weight=q8_0'],
}


def capture(case):
    src = WORK / 'source'
    side = PUB['PROFILES'][NAME][2]
    profile = runpy.run_path(str(PUB['EXPORT']))['lector_profile'](src, NAME, PIN['upstream'], PIN['revision'])
    dest = WORK / case
    dump = runpy.run_path(str(TOOLS / 'dump_qwen35_ocr_page_reference.py'))['dump_reference']
    # A different hosted CPU changed even BF16 reference confidence. Establish an
    # untouched step-1 control on this exact worker before expanding the taps.
    control = WORK / (case + '-control')
    plain = dump(src, OUT / (case + '.png'), control, prompt=profile['default_prompt'],
                 lector_side=side, max_new_tokens=64, decode_probe_steps=(1,))
    plain['reference_sha256'] = sha(control / 'official-delta.gguf')
    write(OUT / (case + '-control.json'), plain)
    shutil.copyfile(control / 'taps.json', OUT / (case + '-control-taps.json'))
    shutil.rmtree(control)
    result = dump(src, OUT / (case + '.png'), dest, prompt=profile['default_prompt'],
                  lector_side=side, max_new_tokens=64, decode_probe_steps=(1, 6))
    for component in ('taps', 'top'):
        shutil.copyfile(dest / (component + '.json'), OUT / (case + '-' + component + '.json'))
    result['anchor_sha256'] = sha(dest / 'anchor.gguf')
    result['anchor_exact'] = result['anchor_sha256'] == ANCHORS[case]
    result['same_worker_exact'] = result['anchor_sha256'] == plain['reference_sha256']
    result['original_baseline_sha256'] = ANCHORS[case]
    (dest / 'anchor.gguf').unlink()
    result.update(upstream=PIN['upstream'], revision=PIN['revision'], source_sha256=PIN['source_sha256'],
                  reference_sha256=sha(dest / 'official-delta.gguf'))
    write(OUT / (case + '.json'), result)
    print('BLUEPRINT', case, result['grid'], result['decoded'], result['stop'], result['captured_arrays'])
    if case == 'latin' and result['decoded'] != PUB['TEXT']:
        print('Original transcription differs from typeset target', flush=True)
    if not result['same_worker_exact']:
        raise ValueError('Step 6 instrumentation changed the same-worker original')
    if not result['anchor_exact']:
        print('FAIL cross-worker anchor', case, 'separate within-worker study only', flush=True)
    if not result['reached_eos'] or result['generated_ids'][-1] != 248046:
        raise ValueError('Reference did not reach expected EOS')


def reference():
    from PIL import Image, ImageDraw, ImageFont
    from huggingface_hub import snapshot_download
    if PUB['PROFILES'][NAME][0] != PIN['revision'] or PUB['SOURCES'][NAME] != PIN['source_sha256']:
        raise ValueError('Source pin mismatch')
    PUB['fixture'](OUT / 'latin.png')
    if sha(OUT / 'latin.png') != PIN['fixture_sha256']:
        raise ValueError('Publication fixture changed')
    img = Image.new('RGB', (512, 512), 'white')
    ImageDraw.Draw(img).multiline_text((48, 180), 'Die Weiſheit Gottes.\nIn ſæcula ſæculorum.',
                                       fill='black', spacing=20, font=ImageFont.truetype('DejaVuSerif.ttf', 29))
    img.save(OUT / 'long-s.png')
    src = WORK / 'source'
    snapshot_download(PIN['upstream'], revision=PIN['revision'], local_dir=src, token=False,
                      allow_patterns=['*.json', '*.jinja', 'prompt.txt', 'model.safetensors'])
    if sha(src / 'model.safetensors') != PIN['source_sha256']:
        raise ValueError('Unverified upstream checkpoint')
    for case in CASES:
        subprocess.run([sys.executable, __file__, NAME, WORK, case], check=True,
                       env={**os.environ, 'HF_HUB_OFFLINE': '1'})
    shutil.rmtree(src)


def published(kind):
    from huggingface_hub import hf_hub_download
    item = PIN['files'][kind]
    if PIN['destination'] != PUB['destination'](NAME) or item['filename'] != f'{NAME}-{kind}.gguf':
        raise ValueError('Unexpected destination')
    file = Path(hf_hub_download(PIN['destination'], item['filename'], revision=PIN['hub_revision'],
                                 local_dir=WORK, token=False))
    if file.stat().st_size != item['bytes'] or sha(file) != item['sha256']:
        raise ValueError('Unverified GGUF')
    return file


def ablate(label, base, q4):
    path = WORK / (label + '.gguf')
    rules = PIN['files']['q4_k']['overrides'] + TRIALS[label]
    cmd = ['bin/crispembed-quantize', base, path, 'q4_k']
    for rule in rules:
        cmd.extend(['--tensor-type', rule])
    with (OUT / (label + '-quant.log')).open('w') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    expected = dict(q4)
    for rule in TRIALS[label]:
        pattern, dtype = rule.split('=')
        selected = [k for k, (shape, old) in q4.items() if len(shape) == 2 and
                    old != dtype.upper() and fnmatchcase(k, pattern)]
        if not selected:
            raise ValueError('No eligible matrix for ' + pattern)
        for k in selected:
            expected[k] = (q4[k][0], dtype.upper())
    actual = PUB['inventory'](path)
    if actual != expected:
        raise ValueError('Unexpected tensor changes: ' + str([k for k in actual if expected.get(k) != actual[k]][:5]))
    write(OUT / (label + '-recipe.json'), dict(rules=rules, bytes=path.stat().st_size, sha256=sha(path),
          changes={k: actual[k] for k in q4 if actual[k] != q4[k]}))
    return path


def test(path, label, case):
    logfile = OUT / (label + '-' + case + '.log')
    with logfile.open('w') as log:
        code = subprocess.run(['/usr/bin/time', '-v', 'bin/test-lector-diff', path, OUT / (case + '.png'),
                               WORK / case / 'official-delta.gguf'], stdout=log, stderr=subprocess.STDOUT).returncode
    lines = logfile.read_text().splitlines()
    if code not in (0, 1, 3) or not any(s.startswith('RESULT ') for s in lines):
        print('Incomplete comparison', label, case, code, lines[-6:])
        raise RuntimeError('Missing stage measurements')
    rows = {'teacher': {}, 'head': {}, 'free': {}}
    mode = 'teacher'
    for s in lines:
        if s == 'BEGIN_HEAD_ONLY':
            mode = 'head'
        elif s.startswith('BEGIN_FREE'):
            mode = 'free'
        elif s in ('END_HEAD_ONLY', 'END_FREE'):
            mode = 'teacher'
        elif s.startswith('METRIC '):
            _, key, *fields = s.split()
            if key in rows[mode]:
                raise ValueError('Duplicate metric ' + key)
            rows[mode][key] = dict(v.split('=') for v in fields)
    n = len(json.loads((OUT / (case + '.json')).read_text())['generated_ids'])
    scores = [f'generated.scores.{i}' for i in range(n)]
    def worst(group, names):
        return min((float(rows[group][k]['cos_min']), k) for k in names)
    hidden = [key for key in rows['teacher'] if key not in scores and not key.endswith('logits')]
    threshold = {'f16': .98, 'q8_0': .97}.get(label, .94)
    teacher = worst('teacher', scores)
    free = worst('free', rows['free'])
    minimum = min(teacher[0], free[0])
    result = dict(variant=label, case=case, size=path.stat().st_size, status=code,
                  stage_min=worst('teacher', hidden), teacher_min=teacher, free_min=free,
                  aligned_free_steps=len(rows['free']), expected_steps=n,
                  head_only=rows['head']['prefill.logits'], threshold=threshold,
                  teacher_mismatches=sum(s.startswith('TEACHER ') and s.endswith('same=0') for s in lines),
                  strict_failures=sum(s.startswith('FAIL ') for s in lines),
                  first_failure=next((s for s in lines if s.startswith('FAIL ')), None),
                  final_pass=minimum > threshold and code in (0, 3) and len(rows['free']) == n,
                  free=next(s for s in lines if s.startswith('FREE ids_exact=')))
    print('AUDIT', json.dumps(result), flush=True)
    write(logfile.with_suffix('.json'), dict(summary=result, metrics=rows))
    return result


def main():
    if NAME != 'lector-2b-v1':
        raise ValueError('2B only')
    write(OUT / 'pins.json', PIN)
    write(OUT / 'build.json', dict(commit=os.environ['GITHUB_SHA'], mode='portable', threads=4,
                                  quantizer=sha(Path('bin/crispembed-quantize')), test=sha(Path('bin/test-lector-diff'))))
    reference()
    results, errors = [], []
    base = published('f16')
    inventory = PUB['inventory'](base)
    q4 = None
    for label in ('f16', 'q8_0', 'q4_k', *TRIALS):
        try:
            if label in TRIALS:
                path = ablate(label, base, q4)
            elif label != 'f16':
                path = published(label)
                current = PUB['inventory'](path)
                PUB['check_types'](inventory, current, label)
                if label == 'q4_k':
                    q4 = current
            else:
                path = base
            for case in CASES:
                try:
                    results.append(test(path, label, case))
                except Exception:
                    errors.append(label + '/' + case)
                    traceback.print_exc()
            if path != base:
                path.unlink()
        except Exception:
            errors.append(label)
            traceback.print_exc()
        write(OUT / 'summary.json', dict(results=results, errors=errors))
    for row in results:
        if not row['final_pass']:
            print('OUTPUT DIFFERENCE', row['variant'], row['case'], row['free'], flush=True)
    if any(not json.loads((OUT / (case + '.json')).read_text())['anchor_exact'] for case in CASES):
        raise SystemExit('FAIL cross-worker anchor. Separate same-worker measurements only. See summary.json.')
    if errors or len(results) != (3 + len(TRIALS)) * len(CASES):
        raise SystemExit('Incomplete measurements: ' + str(errors))
    if any(not r['final_pass'] for r in results):
        raise SystemExit('Measured output mismatch. See individual OUTPUT DIFFERENCE rows.')
    if any(r['status'] != 0 for r in results):
        raise SystemExit('Strict diagnostic failures retained. See separate precision assessment in summary.json.')


if __name__ == '__main__':
    if len(sys.argv) == 4:
        capture(sys.argv[3])
    else:
        main()
