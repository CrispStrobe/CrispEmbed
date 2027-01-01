#include "core/clean_exit.h"
#include "core/token_utf8.h"
#include "pix2struct.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

int fail(const char * message) {
    std::fprintf(stderr, "crispembed-byt5: %s\n", message);
    return 1;
}

bool valid_utf8(const std::string & text) {
    return core_utf8::token_utf8_lossy(text.data(), (int)text.size()) == text;
}

} // namespace

static int run(int argc, char ** argv) {
    if (argc < 2 || argc > 3 || std::strcmp(argv[1], "--help") == 0) {
        std::fprintf(stderr, "Usage: crispembed-byt5 MODEL.gguf [UTF8_FILE|-]\n");
        return argc == 2 && std::strcmp(argv[1], "--help") == 0 ? 0 : 2;
    }
    const bool standard_input = argc < 3 || std::strcmp(argv[2], "-") == 0;
    std::FILE * stream = standard_input ? stdin : std::fopen(argv[2], "rb");
    if (!stream) return fail("cannot open the input file");
#ifdef _WIN32
    if (standard_input) _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::array<char, 512> bytes;
    const size_t count = std::fread(bytes.data(), 1, bytes.size(), stream);
    const bool failed_read = std::ferror(stream);
    if (!standard_input) std::fclose(stream);
    if (failed_read || count >= bytes.size()) return fail("expected a readable input of at most 511 UTF-8 bytes");
    const std::string input(bytes.data(), count);
    if (!valid_utf8(input)) return fail("input contains malformed UTF-8");

    std::unique_ptr<pix2struct_context, decltype(&pix2struct_free)> ctx(byt5_init(argv[1], 2), pix2struct_free);
    if (!ctx) return fail("cannot load a supported ByT5 GGUF");
    if (byt5_prepare_utf8(ctx.get(), input.data(), (int)input.size()) != 0) return fail("encoder graph failed");

    std::array<int32_t, 384> ids;
    const int count_out = byt5_generate_ids(ctx.get(), (int)ids.size() - 1, ids.data());
    if (count_out < 2) return fail("decoder graph failed");
    if (ids[count_out - 1] != 1) return fail("output did not reach EOS within 383 tokens");
    std::string result;
    for (int i = 1; i < count_out - 1; ++i) {
        if (ids[i] < 3 || ids[i] >= 259) return fail("output contains a special token");
        result += static_cast<char>(ids[i] - 3);
    }
    if (!valid_utf8(result)) return fail("output contains malformed UTF-8");
    if (std::fwrite(result.data(), 1, result.size(), stdout) != result.size() || std::fflush(stdout) != 0)
        return fail("cannot write output");
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
