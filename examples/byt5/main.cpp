#include "core/clean_exit.h"
#include "core/json.h"
#include "core/json_value.h"
#include "core/token_utf8.h"
#include "pix2struct.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

constexpr size_t max_input_bytes = 511;
constexpr size_t max_jsonl_bytes = 8192;
using context_ptr = std::unique_ptr<pix2struct_context, decltype(&pix2struct_free)>;

int fail(const char * message, size_t line = 0) {
    if (line) {
        std::fprintf(stderr, "crispembed-byt5: line %zu: %s\n", line, message);
    } else {
        std::fprintf(stderr, "crispembed-byt5: %s\n", message);
    }
    return 1;
}

bool valid_utf8(const std::string & text) {
    return core_utf8::token_utf8_lossy(text.data(), (int)text.size()) == text;
}

const char * expand(pix2struct_context * ctx, const std::string & input, std::string & result) {
    if (byt5_prepare_utf8(ctx, input.data(), (int)input.size()) != 0) return "encoder graph failed";
    std::array<int32_t, 384> ids;
    const int count_out = byt5_generate_ids(ctx, (int)ids.size() - 1, ids.data());
    if (count_out < 2) return "decoder graph failed";
    if (ids[count_out - 1] != 1) return "output did not reach EOS within 383 tokens";
    for (int i = 1; i < count_out - 1; ++i) {
        if (ids[i] < 3 || ids[i] >= 259) return "output contains a special token";
        result += static_cast<char>(ids[i] - 3);
    }
    return valid_utf8(result) ? nullptr : "output contains malformed UTF-8";
}

bool write_output(const std::string & result) {
    return std::fwrite(result.data(), 1, result.size(), stdout) == result.size() && std::fflush(stdout) == 0;
}

int run_single(const char * model, const char * file) {
    std::FILE * stream = file ? std::fopen(file, "rb") : stdin;
    if (!stream) return fail("cannot open the input file");
    std::array<char, max_input_bytes + 1> bytes;
    const size_t count = std::fread(bytes.data(), 1, bytes.size(), stream);
    const bool failed_read = std::ferror(stream);
    if (file) std::fclose(stream);
    if (failed_read || count >= bytes.size()) return fail("expected a readable input of at most 511 UTF-8 bytes");
    const std::string input(bytes.data(), count);
    if (!valid_utf8(input)) return fail("input contains malformed UTF-8");

    context_ptr ctx(byt5_init(model, 2), pix2struct_free);
    if (!ctx) return fail("cannot load a supported ByT5 GGUF");
    std::string result;
    if (const char * error = expand(ctx.get(), input, result)) return fail(error);
    return write_output(result) ? 0 : fail("cannot write output");
}

int run_jsonl(const char * model) {
    using core_json_value::value;
    context_ptr ctx(nullptr, pix2struct_free);
    std::array<char, max_jsonl_bytes + 1> bytes;
    for (size_t line = 1;; ++line) {
        std::cin.getline(bytes.data(), bytes.size());
        const auto count = std::cin.gcount();
        if (std::cin.bad()) return fail("cannot read request", line);
        if (std::cin.fail()) {
            if (std::cin.eof() && count == 0) return 0;
            return fail("JSON request exceeds 8192 bytes", line);
        }

        value request;
        try {
            const auto length = count - (std::cin.eof() ? 0 : 1);
            request = core_json_value::parse(std::string(bytes.data(), (size_t)length));
        } catch (const std::invalid_argument &) {
            return fail("invalid JSON request", line);
        }
        const auto * id = request.get("id");
        const auto * text = request.get("text");
        if (request.kind != value::object_t || request.o.size() != 2 || !id || id->kind != value::string_t ||
            id->s.empty() || !text || text->kind != value::string_t) {
            return fail("expected one nonempty string id and one string text", line);
        }
        if (!valid_utf8(id->s) || !valid_utf8(text->s)) return fail("request contains malformed UTF-8", line);
        if (text->s.size() > max_input_bytes) return fail("text exceeds 511 UTF-8 bytes", line);

        if (!ctx) ctx.reset(byt5_init(model, 2));
        if (!ctx) return fail("cannot load a supported ByT5 GGUF", line);
        std::string result;
        if (const char * error = expand(ctx.get(), text->s, result)) return fail(error, line);
        std::string reply = "{\"id\":\"" + core_json::json_escape_strict(id->s) + "\",\"text\":\"" +
                            core_json::json_escape_strict(result) + "\"}\n";
        if (!write_output(reply)) return fail("cannot write output", line);
    }
}

int run(int argc, char ** argv) {
    if (argc < 2 || argc > 3 || std::strcmp(argv[1], "--help") == 0) {
        std::fprintf(stderr, "Usage: crispembed-byt5 MODEL.gguf [UTF8_FILE|-|--jsonl]\n");
        return argc == 2 && std::strcmp(argv[1], "--help") == 0 ? 0 : 2;
    }
    const bool jsonl = argc == 3 && std::strcmp(argv[2], "--jsonl") == 0;
    const bool standard_input = jsonl || argc < 3 || std::strcmp(argv[2], "-") == 0;
#ifdef _WIN32
    if (standard_input) _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    return jsonl ? run_jsonl(argv[1]) : run_single(argv[1], standard_input ? nullptr : argv[2]);
}

} // namespace

int main(int argc, char ** argv) {
    core_util::clean_exit(run(argc, argv));
}
