"""Prepare optional CPU graph timings and the existing Q8 matrix packing path."""

from pathlib import Path


root = Path.cwd()
source = root / "repo/src/salamanca_canine.cpp"
original = source.read_text()
name_anchor = '        y = ggml_add(g, y, loaded.weight(name + ".bias", width));'
assert original.count(name_anchor) == 1
named = original.replace(
    name_anchor, "        ggml_set_name(y, name.c_str());\n" + name_anchor
)
(root / "repo/src/profile_canine.cpp").write_text(named)

packed = original.replace(
    '#include "core/gguf_loader.h"', '#include "core/repack_weights.h"'
)
packed = packed.replace(
    "    core_gguf::WeightLoad weights;",
    "    core_gguf::WeightLoad weights;\n    core_repack::weights repacked;",
)
packed = packed.replace(
    "        core_gguf::free_weights(weights);",
    "        repacked.clear();\n        core_gguf::free_weights(weights);",
)
load = """        require(core_gguf::load_weights(path, context->backend, "salamanca-canine", context->weights, true),
                "Unable to load CANINE weights");"""
assert packed.count(load) == 1
packed = packed.replace(
    load,
    """        const auto matrix = [](const char * name) {
            // Hash tables feed GET_ROWS and require ordinary buffers.
            return std::strncmp(name, "embedding.", 10) != 0;
        };
        require(core_repack::load(path, context->backend, "salamanca-canine", matrix,
                                  context->weights, context->repacked),
                "Unable to load CANINE weights");
        std::fprintf(stderr, "CANINE repacked=%zu bytes=%zu layout=%s\\n",
                     context->repacked.tensors, context->repacked.bytes, context->repacked.kinds.c_str());""",
)
(root / "repo/src/test_repacked_canine.cpp").write_text(packed)

cpu = root / "ggml/src/ggml-cpu/ggml-cpu.c"
code = cpu.read_text()
start = code.index("static thread_ret_t ggml_graph_compute_thread(void * data) {")
stop = code.index("static inline bool ggml_graph_compute_thread_ready", start)
section = code[start:stop]
section = section.replace(
    "        // [starling] tiny-op serialization",
    """        const int64_t profile_start = state->ith == 0 ? ggml_time_us() : 0;
        // [starling] tiny-op serialization""",
)
section = section.replace(
    "                node_n = next - 1;",
    """                if (state->ith == 0) {
                    fprintf(stderr, "CANINE_OP\\t%s\\t%s\\t%ld\\n", ggml_op_name(node->op), node->name,
                            (long)(ggml_time_us() - profile_start));
                }
                node_n = next - 1;""",
)
section = section.replace(
    "            ggml_barrier(state->threadpool);\n        }",
    """            ggml_barrier(state->threadpool);
        }
        if (state->ith == 0) {
            fprintf(stderr, "CANINE_OP\\t%s\\t%s\\t%ld\\n", ggml_op_name(node->op), node->name,
                    (long)(ggml_time_us() - profile_start));
        }""",
)
assert section.count("CANINE_OP") == 2
cpu.write_text(code[:start] + section + code[stop:])
