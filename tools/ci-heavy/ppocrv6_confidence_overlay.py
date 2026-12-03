#!/usr/bin/env python3
"""Build-owned unique per-caller logit panels; never a production source hook."""
from pathlib import Path
import sys


def overlay(source):
    helper = r'''
static thread_local int ppocrv6_conf_caller = 0;
struct ppocrv6_conf_scope {
    int previous;
    explicit ppocrv6_conf_scope(int caller) : previous(ppocrv6_conf_caller) { ppocrv6_conf_caller = caller; }
    ~ppocrv6_conf_scope() { ppocrv6_conf_caller = previous; }
};
static void ppocrv6_conf_decision(int timestep, int best, bool emitted) {
    const char * directory = std::getenv("CRISPEMBED_DIFF_DUMP_DIR");
    if (!directory || !*directory) return;
    char suffix[80];
    std::snprintf(suffix, sizeof(suffix), "/caller-%06d.decisions.tsv", ppocrv6_conf_caller);
    FILE * fp = std::fopen((std::string(directory) + suffix).c_str(), "ab");
    if (!fp || std::fprintf(fp, "%d\t%d\t%d\n", timestep, best, int(emitted)) <= 0 || std::fclose(fp)) std::abort();
}
static void ppocrv6_conf_panel(const char * branch, const float * logits, int tokens, int classes) {
    const char * directory = std::getenv("CRISPEMBED_DIFF_DUMP_DIR");
    if (!directory || !*directory) return;
    if (tokens <= 0 || classes <= 0 || !logits) std::abort();
    char suffix[80];
    std::snprintf(suffix, sizeof(suffix), "/caller-%06d.logits.f32", ppocrv6_conf_caller);
    std::string file = std::string(directory) + suffix;
    // Exclusive create: a repeated or mislabelled caller must never overwrite.
    FILE * fp = std::fopen(file.c_str(), "wbx");
    const size_t count = size_t(tokens) * size_t(classes);
    if (!fp || std::fwrite(logits, sizeof(float), count, fp) != count || std::fclose(fp)) std::abort();
    std::string index = std::string(directory) + "/panels.tsv";
    fp = std::fopen(index.c_str(), "ab");
    if (!fp || std::fprintf(fp, "%d\t%s\t%d\t%d\n", ppocrv6_conf_caller, branch, tokens, classes) <= 0 || std::fclose(fp)) std::abort();
}
'''
    anchor = 'struct pp_conv {'
    assert source.count(anchor) == 1
    source = source.replace(anchor, helper + '\n' + anchor)
    replacements = [
        ('                const int i = order[group_start + (size_t)member];',
         '                const int i = order[group_start + (size_t)member];\n                ppocrv6_conf_scope caller_scope(i);'),
        ('            const int classes = w;\n            c->result.clear();',
         '            const int classes = w;\n            ppocrv6_conf_panel("single-graph", graph_out.data(), tokens, classes);\n            c->result.clear();'),
    ]
    for before, after in replacements:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    # Insert after each original decode loop, outside optional legacy Ref blocks.
    anchor = '    if (c->diff) {\n        auto r = c->diff->compare("ppocrv6.logits", logits.data(), logits.size(), -1);'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '    ppocrv6_conf_panel("svtr", logits.data(), ow, c->vocab_size);\n' + anchor)
    anchor = '    if (!graph_out.empty() && c->graph.logits_output && core_env::on("CRISPEMBED_PPOCRV6_GRAPH_DEBUG") &&'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '    ppocrv6_conf_panel("scalar", all_logits.data(), pw, c->vocab_size);\n' + anchor)
    start = source.index('    auto graph_text = ')
    end = source.index('    // The fused batch graph', start)
    block = source[start:end]
    assert block.count('        return text;') == 1
    block = block.replace('        return text;', '        ppocrv6_conf_panel("fused-graph", logits, tokens, classes);\n        return text;')
    source = source[:start] + block + source[end:]
    import re
    pattern = r'(?m)^( +)(if \(best > 0 && best != last && best - 1 < \(int\)c->vocab.size\(\)\) (?:c->result|text) \+= c->vocab\[best - 1\];)$'
    source, count = re.subn(pattern, lambda m: m[1] + 'ppocrv6_conf_decision(t, best, best > 0 && best != last && best - 1 < (int)c->vocab.size());\n' + m[1] + m[2], source)
    assert count == 4, 'Incomplete actual decoder decision inventory: ' + str(count)
    return source


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(overlay(Path(sys.argv[1]).read_text()))
