#pragma once
#include "crispnlp/document.h"
#include <unordered_map>
#include <stdexcept>
#include <fstream>

namespace crispnlp {
std::string key(const std::string & text, const std::string & language);
std::vector<std::string> fields(const std::string & line);
inline std::ifstream open_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return in;
}
class Morphology {
    struct Rule {
        size_t remove;
        std::string append, feats;
    };
    std::unordered_map<std::string, Rule> rules;
    std::string lang;

public:
    explicit Morphology(std::string language) : lang(std::move(language)) {}
    void load(std::istream &);
    Reading predict(const std::string & text, const std::string & pos, const std::string & prev) const;
};
class Inflections {
    std::unordered_map<std::string, std::vector<std::string>> forms;

public:
    void load(const std::string & path, const std::string & language);
    std::vector<std::string> lookup(const std::string & normalized) const;
};
} // namespace crispnlp
