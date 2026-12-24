#pragma once

#include <cstdio>
#include <string>
#include <vector>

// --diacritize MODEL: add vowel points and accents to a text. The letters and
// the marks that are already there stay as they are.
namespace diacritize_cli {

struct options {
    std::string model;        // --diacritize MODEL (path or registry name)
    bool skip_marked = false; // --skip-marked-words
};

// Consume argv[i] (and its value) when it is one of the options above.
bool parse(int argc, char ** argv, int & i, options & opts);
void print_help(std::FILE * out);
// The text is in texts (one each), or in the file, or comes from standard
// input. opts.model must be a resolved local path.
int run(const options & opts, const std::vector<std::string> & texts, const std::string & file, int n_threads,
        bool json);

} // namespace diacritize_cli
