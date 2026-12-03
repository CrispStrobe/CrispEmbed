#!/usr/bin/env python3
"""Select only changed qualification domains; fail closed for unknown control edits."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import subprocess

ALL = {'release': True, 'ios': True, 'android': True}
CONTROL = {'.github/workflows/release-mobile-qualification.yml', 'tools/ci-heavy/release_mobile_select.py',
           'tests/test_release_mobile_select.py'}


def select(event_name, event, paths=None):
    if event_name == 'workflow_dispatch':
        scope = event.get('inputs', {}).get('scope', 'all')
        if scope not in ('all', 'release', 'mobile', 'ios', 'android'):
            raise ValueError('Unknown qualification scope')
        return {'release': scope in ('all', 'release'), 'ios': scope in ('all', 'mobile', 'ios'),
                'android': scope in ('all', 'mobile', 'android')}
    if event_name != 'pull_request' or event.get('action') != 'synchronize' or paths is None:
        return dict(ALL)
    result = dict.fromkeys(ALL, False)
    for path in paths:
        if path in ('tools/ci-heavy/release_01721_consumer.py', 'tools/ci-heavy/release_01721_pins.json'):
            result['release'] = True
        elif path in ('tools/ci-heavy/arabic_morph_mobile.py', 'tests/arabic_morph_sdk_consumer.c') or \
                path.startswith(('src/arabic_morph.', 'tools/arabic_morph/')) or \
                path.startswith('src/core/'):
            result['ios'] = result['android'] = True
        elif path == 'tools/ci-heavy/arabic_morph_emulator.sh':
            result['android'] = True
        elif path in CONTROL or path.endswith('.md') or path.startswith(('docs/', 'tests/results/')):
            continue
        else:
            return dict(ALL)
    # Control-only edits validate every job. Control wiring accompanying a
    # known source-domain correction uses that domain plus the selector tests.
    if any(p in CONTROL for p in paths) and not any(result.values()):
        return dict(ALL)
    return result


def main():
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text())
    paths = None
    if os.environ['GITHUB_EVENT_NAME'] == 'pull_request' and event.get('action') == 'synchronize':
        before, after = event.get('before', ''), event['pull_request']['head']['sha']
        if re.fullmatch('[0-9a-f]{40}', before) and re.fullmatch('[0-9a-f]{40}', after):
            try:
                subprocess.run(['git', 'fetch', '--no-tags', '--depth=1', 'origin', before], check=True)
                data = subprocess.check_output(['git', 'diff', '--name-only', '-z', before, after])
                paths = [p for p in data.decode().split('\0') if p]
            except subprocess.CalledProcessError:
                paths = None
    result = select(os.environ['GITHUB_EVENT_NAME'], event, paths)
    with Path(os.environ['GITHUB_OUTPUT']).open('a') as f:
        for name, enabled in result.items(): f.write(f'{name}={str(enabled).lower()}\n')
    print(json.dumps({'selection': result, 'changed_paths': paths}, indent=2))


if __name__ == '__main__': main()
