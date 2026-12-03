"""Offline identity, archive security and closed continuation controls."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'tools/ci-heavy'))
import ppocrv6_confidence_resume as resume


class ResumeControls(unittest.TestCase):
    def metadata(self):
        run = {'id': resume.RUN, 'head_sha': resume.SOURCE, 'event': 'workflow_dispatch', 'run_attempt': 1,
               'status': 'completed', 'conclusion': 'failure', 'path': '.github/workflows/ppocrv6-confidence.yml',
               'workflow_id': 439183441, 'repository': {'full_name': 'CrispStrobe/CrispEmbed'},
               'head_repository': {'full_name': 'CrispStrobe/CrispEmbed'}}
        artifact = {'id': resume.ARTIFACT, 'name': 'ppocrv6-confidence-' + str(resume.RUN),
                    'size_in_bytes': resume.ZIP_BYTES, 'digest': 'sha256:' + resume.ZIP_SHA, 'expired': False,
                    'workflow_run': {'id': resume.RUN, 'head_sha': resume.SOURCE}}
        return run, artifact

    def test_exact_failed_original_identity_is_required(self):
        resume.verify_metadata(*self.metadata())
        for field in ('id', 'head_sha', 'event', 'run_attempt', 'status', 'conclusion', 'path', 'workflow_id', 'repository'):
            run, artifact = self.metadata()
            run[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(ValueError):
                resume.verify_metadata(run, artifact)
        for field in ('id', 'name', 'size_in_bytes', 'digest', 'expired', 'workflow_run'):
            run, artifact = self.metadata()
            artifact[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(ValueError):
                resume.verify_metadata(run, artifact)

    def archive(self, name='native', kind=tarfile.REGTYPE):
        data = b'bounded fake executable'
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(data) if kind == tarfile.REGTYPE else 0
            member.mode = 0o755
            archive.addfile(member, io.BytesIO(data) if member.size else None)
        return buffer.getvalue(), {'files': [{'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}]}

    def test_restoration_validates_every_native_byte(self):
        payload, candidate = self.archive()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(resume, 'TAR_BYTES', len(payload)), mock.patch.object(resume, 'TAR_SHA', hashlib.sha256(payload).hexdigest()):
            resume.restore(payload, candidate, folder)
            self.assertEqual((Path(folder) / 'native').read_bytes(), b'bounded fake executable')
        candidate['files'][0]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(resume, 'TAR_BYTES', len(payload)), mock.patch.object(resume, 'TAR_SHA', hashlib.sha256(payload).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'native hash differs'):
                resume.restore(payload, candidate, folder)

    def test_archive_path_and_link_substitution_rejected(self):
        for name, kind in (('../escape', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE), ('link', tarfile.SYMTYPE)):
            payload, candidate = self.archive(name, kind)
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, mock.patch.object(resume, 'TAR_BYTES', len(payload)), mock.patch.object(resume, 'TAR_SHA', hashlib.sha256(payload).hexdigest()):
                with self.assertRaisesRegex(ValueError, 'Unsafe/unexpected'):
                    resume.restore(payload, candidate, folder)

    def test_resume_workflow_is_separate_and_read_only(self):
        text = (ROOT / '.github/workflows/ppocrv6-confidence-resume.yml').read_text()
        unit, selected = text.split('\n  resume:\n', 1)
        self.assertNotIn('GH_TOKEN:', unit)
        self.assertNotIn('actions: read', unit)
        self.assertIn("if: github.event_name == 'workflow_dispatch'", selected)
        self.assertIn('  pull_request:', unit)
        self.assertIn("'tools/ci-heavy/ppocrv6_confidence_resume.py'", unit)
        self.assertIn('needs: model-free', selected)
        self.assertIn('test "$PPOCR_REVIEWED_SHA" = "$GITHUB_SHA"', selected)
        self.assertIn('      contents: read\n      actions: read\n', selected)
        before, helper = selected.split('      - name: Restore exact natives and execute only three previously unrun controls\n', 1)
        helper, after = helper.split('      - uses: actions/upload-artifact@v4', 1)
        self.assertNotIn('GH_TOKEN:', before + after)
        self.assertEqual(helper.count('GH_TOKEN:'), 1)
        for forbidden in ('secrets.', 'HF_TOKEN', 'KAGGLE', 'contents: write', 'actions: write', 'inputs.args', 'inputs.pip', 'cmake --build'):
            self.assertNotIn(forbidden, text)
        self.assertIn('submodules: false', selected)

    def test_whole_src_tree_and_ggml_gitlink_are_frozen(self):
        import subprocess
        src = subprocess.check_output(['git', 'rev-parse', 'HEAD:src'], cwd=ROOT, text=True).strip()
        ggml = subprocess.check_output(['git', 'rev-parse', 'HEAD:ggml'], cwd=ROOT, text=True).strip()
        self.assertEqual(src, resume.SRC_TREE)
        self.assertEqual(ggml, resume.GGML_GITLINK)

    def test_core_and_routine_source_closure(self):
        for name, digest in resume.FROZEN_FILES.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)


if __name__ == '__main__':
    unittest.main()
