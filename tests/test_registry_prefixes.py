"""A model gets the same prompt prefixes by registry name and by the file it downloads to."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Includes the source to reach the registry, so no library or model is needed.
PROGRAM = r'''
#include "examples/cli/model_mgr.cpp"
extern "C" void crispembed_accept_biometric_use(void) {}
int main() {
    using namespace crispembed_mgr;
    auto text = [](const char * s) { return s ? s : ""; };
    for (const auto & m : k_registry) {
        if (!m.name || !m.filename) continue;
        printf("%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1e", m.name, m.filename, text(query_prefix(m.name)),
               text(query_prefix(m.filename)), text(passage_prefix(m.name)), text(passage_prefix(m.filename)));
    }
}
'''


class RegistryPrefixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = os.environ.get('CXX') or shutil.which('c++')
        if not compiler:
            raise unittest.SkipTest('no C++ compiler')
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        source = Path(cls.folder.name) / 'prefixes.cpp'
        cls.program = source.with_suffix('.out')
        source.write_text(PROGRAM)
        # -iquote: with -I, <version> finds the VERSION file where names ignore case.
        subprocess.run([*compiler.split(), '-std=c++17', '-w', '-iquote', str(ROOT), '-iquote', str(ROOT / 'src'),
                        '-iquote', str(ROOT / 'examples/cli'), str(source), '-o', str(cls.program)], check=True)

    def rows(self, **env):
        base = {k: v for k, v in os.environ.items() if k != 'CRISPEMBED_NOMIC_V2_PREFIX'}
        out = subprocess.run([str(self.program)], env={**base, **env}, stdout=subprocess.PIPE, check=True).stdout
        rows = [row.split('\x1f') for row in out.decode().split('\x1e') if row]
        self.assertGreater(len(rows), 300)
        return rows

    def test_name_and_file_agree(self):
        differ = [(name, file) for name, file, q, file_q, p, file_p in self.rows() if (q, p) != (file_q, file_p)]
        self.assertEqual(differ, [])

    def test_nomic_v2_file_and_its_gate(self):
        def prefixes(**env):
            return {(file_q, file_p) for _, file, _, file_q, _, file_p in self.rows(**env)
                    if file.startswith('nomic-v2-moe')}
        self.assertEqual(prefixes(), {('search_query: ', 'search_document: ')})
        self.assertEqual(prefixes(CRISPEMBED_NOMIC_V2_PREFIX='0'), {('', '')})


if __name__ == '__main__':
    unittest.main()
