// Weight-free output ownership, failure isolation and exact byte handling.
#include "core/qwen2vl_owned_result.h"
#include "core/clean_exit.h"

#include <cstdio>

static int checks = 0;
static int failures = 0;

static void expect(bool pass, const char * name) {
    ++checks;
    if (!pass) {
        ++failures;
        fprintf(stderr, "FAIL %s\n", name);
    }
}

static int crispembed_test_main() {
    using qwen2vl_ocr::copy_owned_result;
    using qwen2vl_ocr::owned_result;
    owned_result output;
    expect(!copy_owned_result(nullptr, output) && !output.ok, "null source fails");
    {
        owned_result source;
        source.text = std::string("a\0b", 3);
        source.raw_text = std::string("a\xff", 2);
        source.confidences = { 0.25f, 0.75f };
        source.prompt_ids = { 1, 2, 3 };
        source.completion_ids = { 4, 5, 6 };
        source.grid[0] = 1;
        source.grid[1] = 2;
        source.grid[2] = 4;
        source.max_tokens = 100;
        source.ok = true;
        source.eos = true;
        expect(copy_owned_result(&source, output), "successful result copies");
        expect(output.text == source.text && output.raw_text == source.raw_text, "byte-exact text including NUL");
        expect(output.prompt_ids == source.prompt_ids && output.completion_ids == source.completion_ids,
               "independent prompt and completion IDs");
        expect(output.confidences == source.confidences && output.mean_confidence() == 0.5f, "confidence values");
        expect(output.grid[0] == 1 && output.grid[1] == 2 && output.grid[2] == 4 && output.max_tokens == 100,
               "grid and effective cap");
        expect(output.ok && output.eos && !output.capped, "completion flags");
        source.clear();
        expect(!source.ok && source.text.empty() && source.completion_ids.empty(), "request reset");
        expect(output.ok && output.text.size() == 3 && output.text[1] == '\0' && output.completion_ids.size() == 3,
               "old result survives next request reset");
    }
    expect(output.ok && output.text.size() == 3 && output.raw_text.size() == 2, "result survives source destruction");
    owned_result failed;
    failed.text = "partial failed output";
    failed.prompt_ids = { 7, 8 };
    expect(!copy_owned_result(&failed, output), "failed partial result rejects");
    expect(!output.ok && output.text.empty() && output.raw_text.empty() && output.prompt_ids.empty() &&
               output.completion_ids.empty() && output.confidences.empty() && !output.eos && !output.capped &&
               output.max_tokens == 0 && output.grid[0] == 0 && output.grid[1] == 0 && output.grid[2] == 0,
           "failed request clears prior output");
    owned_result blank;
    blank.ok = true;
    blank.eos = true;
    expect(copy_owned_result(&blank, output) && output.ok && output.text.empty() && output.eos,
           "successful blank differs from failure");
    expect(!copy_owned_result(nullptr, output) && !output.ok && !output.eos, "null request clears prior success");
    printf("qwen2vl owned result: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
