#pragma once
#include "classical.h"
#include "core/json_value.h"

namespace crisparabic::classical {
// One contiguous span. Results refer to the caller's unchanged candidate order.
inline S rank_json(const S & input) {
    using V = core_json_value::value;
    if (input.size() > 16 * 1024 * 1024) throw std::invalid_argument("classical span too large");
    const auto items = core_json_value::parse(input);
    if (items.kind != V::array_t || items.a.size() > 4096) throw std::invalid_argument("expected a token array");
    std::vector<Token> tokens;
    for (auto & row : items.a) {
        const auto *text = row.get("text"), *analyses = row.get("analyses"), *selected = row.get("selected");
        if (!text || text->kind != V::string_t || text->s.empty() || !analyses || analyses->kind != V::array_t ||
            (selected && (selected->kind != V::int_t || selected->i < -1 ||
                          selected->i >= static_cast<long long>(analyses->a.size()))))
            throw std::invalid_argument("invalid classical token");
        Token t;
        t.text = text->s;
        if (auto pos = row.get("upos")) {
            if (pos->kind != V::string_t) throw std::invalid_argument("invalid upos");
            t.pos = pos->s;
        }
        for (auto & raw : analyses->a) {
            if (raw.kind != V::object_t) throw std::invalid_argument("invalid analysis");
            Analysis a;
            for (auto & kv : raw.o)
                if (kv.second.kind == V::string_t) a[kv.first] = kv.second.s;
            t.analyses.push_back(std::move(a));
        }
        t.selected = selected ? int(selected->i) : find(t, [&](const Analysis &) { return true; });
        tokens.push_back(std::move(t));
    }
    std::vector<Choice> out(tokens.size());
    S punctuation;
    std::vector<Token> before;
    if (!tokens.empty()) {
        if (auto suffix = items.a.back().get("after"); suffix && suffix->kind == V::string_t) punctuation = suffix->s;
        if (auto prior = items.a.front().get("beforeComma");
            prior && prior->kind == V::array_t && prior->a.size() <= 5) {
            for (const auto & item : prior->a) {
                Token t;
                if (item.kind == V::string_t) t.text = item.s;
                before.push_back(std::move(t));
            }
        }
    }
    rank(tokens, 0, tokens.size(), out, punctuation, reported(before, 0, before.size()));
    S result = "[";
    for (size_t i = 0; i < out.size(); ++i) {
        if (i) result += ",";
        result += "[" + std::to_string(out[i].index) + ",\"" + out[i].rule + "\"]";
    }
    return result + "]";
}
} // namespace crisparabic::classical
