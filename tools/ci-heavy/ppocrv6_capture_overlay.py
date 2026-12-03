#!/usr/bin/env python3
"""Build-owned PP-OCRv6 observer, excluded from production and installation."""
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
anchor = 'struct pp_conv {'
helper = r'''
static void ppocrv6_qual_write(const std::string & name, const float * values, size_t count) {
    const char * directory = std::getenv("CRISPEMBED_DIFF_DUMP_DIR");
    if (!directory || !*directory) return;
    std::string file = std::string(directory) + "/" + name + ".f32";
    FILE * fp = std::fopen(file.c_str(), "wb");
    if (!fp || std::fwrite(values, sizeof(float), count, fp) != count) std::abort();
    std::fclose(fp);
}
'''
assert source.count(anchor) == 1
source = source.replace(anchor, helper + '\n' + anchor)
anchor = '            const int classes = w;\n            c->result.clear();'
assert source.count(anchor) == 1
source = source.replace(anchor, '            const int classes = w;\n            ppocrv6_qual_write("ppocrv6.logits", graph_out.data(), graph_out.size());\n            c->result.clear();')
Path(sys.argv[2]).write_text(source)
