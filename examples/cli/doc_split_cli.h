#pragma once

#include <cstdio>
#include <string>
#include <vector>

// --doc-split: find where each document starts in one ordered page stack,
// either from given texts/images or as a step of --ocr-pipeline.
namespace doc_split_cli {

struct options {
    std::string model;               // --doc-split MODEL (path or registry name)
    double cut = -1.0;               // --doc-split-cut F; negative = the model's own threshold
    std::vector<std::string> images; // --doc-page IMAGE (repeatable)
    std::vector<std::string> texts;  // --doc-text FILE (repeatable, pages separated by form feeds)
    std::vector<std::string> ocr;    // every --ocr-pipeline page, in order
};

// Consume argv[i] (and its value) when it is one of the options above.
bool parse(int argc, char ** argv, int & i, options & opts);
void print_help(std::FILE * out);
// opts.model must be a resolved local path for both runners.
int run(const options & opts, bool json);
int run_pipeline(void * pipeline, const options & opts, bool json);

} // namespace doc_split_cli
