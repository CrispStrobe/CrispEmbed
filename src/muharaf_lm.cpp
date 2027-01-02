// Reconstructed Muharaf calibrated CTC beam + character 5-gram LM decoder.
// The exact algorithm and the upstream-format ambiguities are documented in
// tools/muharaf_beam_lm_reference.py and docs/muharaf-ocr.md.  This file is the
// C++ mirror of that reference (same double-precision operation order).
#include "muharaf_lm.h"

#include "muharaf_ocr.h"

#include "core/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace muharaf_lm {
namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

double logaddexp(double a, double b) {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

// Length in bytes of the first UTF-8 code point in s.
size_t utf8_first_len(const std::string & s) {
    if (s.empty()) return 0;
    const unsigned char c = (unsigned char)s[0];
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

size_t utf8_count(const std::string & s) {
    size_t n = 0;
    for (size_t i = 0; i < s.size();) {
        i += std::min(utf8_first_len(s.substr(i)), s.size() - i);
        ++n;
    }
    return n;
}

std::string utf8_last(const std::string & s) {
    if (s.empty()) return std::string();
    size_t i = s.size();
    while (i > 0 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) --i;
    if (i > 0) --i;
    return s.substr(i);
}

class parser {
public:
    explicit parser(const std::string & text) : t_(text) {}

    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t' || t_[p_] == '\n' || t_[p_] == '\r')) ++p_;
    }
    bool eof() {
        ws();
        return p_ >= t_.size();
    }
    char peek() {
        ws();
        return p_ < t_.size() ? t_[p_] : '\0';
    }
    void expect(char c) {
        ws();
        if (p_ >= t_.size() || t_[p_] != c) fail(std::string("expected '") + c + "'");
        ++p_;
    }
    bool consume(char c) {
        ws();
        if (p_ < t_.size() && t_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }
    std::string string() {
        ws();
        std::string out;
        size_t end = 0;
        if (!core_json::json_decode_string(t_, p_, out, end)) fail("invalid string");
        p_ = end;
        return out;
    }
    double number() {
        ws();
        const size_t start = p_;
        if (p_ < t_.size() && (t_[p_] == '-' || t_[p_] == '+')) ++p_;
        bool digits = false;
        while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') {
            ++p_;
            digits = true;
        }
        if (p_ < t_.size() && t_[p_] == '.') {
            ++p_;
            while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') ++p_;
        }
        if (p_ < t_.size() && (t_[p_] == 'e' || t_[p_] == 'E')) {
            ++p_;
            if (p_ < t_.size() && (t_[p_] == '-' || t_[p_] == '+')) ++p_;
            while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') ++p_;
        }
        if (!digits) fail("invalid number");
        const std::string token = t_.substr(start, p_ - start);
        return std::strtod(token.c_str(), nullptr);
    }
    int64_t integer() {
        ws();
        const size_t start = p_;
        if (p_ < t_.size() && (t_[p_] == '-' || t_[p_] == '+')) ++p_;
        bool digits = false;
        while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') {
            ++p_;
            digits = true;
        }
        if (!digits) fail("invalid integer");
        const std::string token = t_.substr(start, p_ - start);
        return std::strtoll(token.c_str(), nullptr, 10);
    }
    void skip_value() {
        ws();
        if (p_ >= t_.size()) fail("unexpected end");
        const char c = t_[p_];
        if (c == '"') {
            string();
        } else if (c == '{') {
            expect('{');
            if (consume('}')) return;
            do {
                string();
                expect(':');
                skip_value();
            } while (consume(','));
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (consume(']')) return;
            do {
                skip_value();
            } while (consume(','));
            expect(']');
        } else if (c == 't') {
            literal("true");
        } else if (c == 'f') {
            literal("false");
        } else if (c == 'n') {
            literal("null");
        } else {
            number();
        }
    }

private:
    const std::string & t_;
    size_t p_ = 0;

    [[noreturn]] void fail(const std::string & what) {
        throw std::runtime_error("invalid char_lm.json: " + what + " at byte " + std::to_string(p_));
    }
    void literal(const char * word) {
        const size_t n = std::char_traits<char>::length(word);
        if (t_.compare(p_, n, word) != 0) fail("invalid literal");
        p_ += n;
    }
};

std::unordered_map<std::string, int64_t> parse_count_map(parser & p) {
    std::unordered_map<std::string, int64_t> out;
    p.expect('{');
    if (p.consume('}')) return out;
    do {
        std::string key = p.string();
        p.expect(':');
        auto it = out.find(key);
        if (it == out.end()) {
            out.emplace(std::move(key), p.integer());
        } else {
            it->second = p.integer();
        }
    } while (p.consume(','));
    p.expect('}');
    return out;
}

struct beam_state {
    double p_blank = kNegInf;
    double p_nonblank = kNegInf;
    double lm_logprob = 0.0;
    double score = 0.0;
    std::string context;
    std::string last;
    int length = 0;
    int spaces = 0;

    double acoustic() const { return logaddexp(p_blank, p_nonblank); }
};

struct beam_table {
    std::vector<std::string> keys;
    std::vector<beam_state> states;
    std::unordered_map<std::string, size_t> index;

    void reserve(size_t n) {
        keys.reserve(n);
        states.reserve(n);
        index.reserve(n * 2 + 1);
    }
    beam_state * find(const std::string & key, size_t * found) {
        auto it = index.find(key);
        if (it == index.end()) return nullptr;
        *found = it->second;
        return &states[*found];
    }
    beam_state & insert(std::string key, const beam_state & state, size_t * inserted) {
        index.emplace(key, states.size());
        keys.push_back(std::move(key));
        states.push_back(state);
        *inserted = states.size() - 1;
        return states.back();
    }
};

} // namespace

bool decoder::load(const std::string & path, std::string * error) {
    auto fail = [&](const std::string & msg) {
        if (error) *error = msg;
        return false;
    };
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open LM file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return fail("empty LM file: " + path);
    try {
        parser p(text);
        p.expect('{');
        bool have_order = false, have_smoothing = false, have_vocab = false, have_contexts = false, have_ngrams = false;
        if (!p.consume('}')) {
            do {
                const std::string key = p.string();
                p.expect(':');
                if (key == "order") {
                    order_ = (int)p.integer();
                    have_order = true;
                } else if (key == "smoothing") {
                    smoothing_ = p.number();
                    have_smoothing = true;
                } else if (key == "vocabulary") {
                    vocabulary_.clear();
                    p.expect('[');
                    if (!p.consume(']')) {
                        do {
                            vocabulary_.push_back(p.string());
                        } while (p.consume(','));
                        p.expect(']');
                    }
                    have_vocab = true;
                } else if (key == "context_counts") {
                    context_counts_ = parse_count_map(p);
                    have_contexts = true;
                } else if (key == "ngram_counts") {
                    ngram_counts_ = parse_count_map(p);
                    have_ngrams = true;
                } else {
                    p.skip_value();
                }
            } while (p.consume(','));
            p.expect('}');
        }
        if (!p.eof()) throw std::runtime_error("trailing characters");
        if (!have_order || !have_smoothing || !have_vocab || !have_contexts || !have_ngrams)
            return fail("char_lm.json is missing required keys");
    } catch (const std::exception & e) {
        return fail(e.what());
    }
    if (order_ < 2) return fail("char_lm.json order must be >= 2");
    if (smoothing_ <= 0.0) return fail("char_lm.json smoothing must be > 0");
    if (vocabulary_.empty()) return fail("char_lm.json vocabulary is empty");
    if (context_counts_.find("") == context_counts_.end() || context_counts_[""] <= 0)
        return fail("char_lm.json is missing the empty-context total");
    vocab_present_.clear();
    vocab_present_.reserve(vocabulary_.size() * 2 + 1);
    for (const auto & ch : vocabulary_) vocab_present_[ch] = true;
    start_context_.assign((size_t)(order_ - 1), '\x02');
    // Validate the unigram total (also reports a truncated LM early).
    int64_t unigram_total = 0;
    for (const auto & kv : ngram_counts_) {
        if (kv.first.size() <= 4) {
            // Count UTF-8 code points only for single-character keys.
            if (utf8_count(kv.first) == 1) unigram_total += kv.second;
        }
    }
    if (unigram_total != context_counts_[""]) return fail("char_lm.json unigram total mismatch");
    return true;
}

bool decoder::has_vocabulary_char(const std::string & ch) const {
    return vocab_present_.find(ch) != vocab_present_.end();
}

double decoder::logprob(const std::string & context, const std::string & ch) const {
    std::string ctx = context;
    for (;;) {
        auto total_it = context_counts_.find(ctx);
        if (total_it != context_counts_.end() && total_it->second > 0) {
            std::string key = ctx;
            key += ch;
            auto count_it = ngram_counts_.find(key);
            const double count = count_it == ngram_counts_.end() ? 0.0 : (double)count_it->second;
            const double total = (double)total_it->second;
            const double p = (count + smoothing_) / (total + smoothing_ * (double)vocabulary_.size());
            return std::log(p);
        }
        if (ctx.empty()) return std::log(1.0 / (double)vocabulary_.size());
        ctx.erase(0, utf8_first_len(ctx));
    }
}

std::string decoder::next_context(const std::string & context, const std::string & ch) const {
    std::string ctx = context;
    while ((int)utf8_count(ctx) >= order_ - 1) ctx.erase(0, utf8_first_len(ctx));
    ctx += ch;
    return ctx;
}

result decoder::decode(const float * logits, int time_steps, int num_classes, const std::vector<std::string> & alphabet,
                       const config & cfg) const {
    result out;
    if (time_steps <= 0 || num_classes <= 0 || !logits) return out;
    if ((int)alphabet.size() + 1 != num_classes) return out;
    if (cfg.beam_width < 1 || cfg.top_k < 1) return out;

    beam_table beams;
    beams.reserve(1);
    beam_state initial;
    initial.p_blank = 0.0;
    initial.context = start_context_;
    initial.score = 0.0;
    size_t idx = 0;
    beams.insert("", initial, &idx);

    std::vector<double> logprobs((size_t)num_classes);
    std::vector<int> nonblank;
    nonblank.reserve((size_t)std::max(0, num_classes - 1));

    for (int t = 0; t < time_steps; ++t) {
        const float * row = logits + (size_t)t * (size_t)num_classes;
        double m = (double)row[0];
        for (int c = 1; c < num_classes; ++c) m = std::max(m, (double)row[c]);
        double sum = 0.0;
        for (int c = 0; c < num_classes; ++c) sum += std::exp((double)row[c] - m);
        const double lse = m + std::log(sum);
        for (int c = 0; c < num_classes; ++c) logprobs[(size_t)c] = (double)row[c] - lse;
        logprobs[0] -= cfg.blank_penalty;

        nonblank.clear();
        for (int c = 1; c < num_classes; ++c) nonblank.push_back(c);
        std::sort(nonblank.begin(), nonblank.end(), [&](int a, int b) {
            const double la = logprobs[(size_t)a];
            const double lb = logprobs[(size_t)b];
            if (la != lb) return la > lb;
            return a < b;
        });
        const int take = std::min(cfg.top_k, (int)nonblank.size());

        beam_table nxt;
        nxt.reserve(beams.states.size() * (size_t)(take + 1) + 2);
        auto add = [&](const std::string & text, double p_blank, double p_nonblank, const beam_state & tmpl,
                       const std::string * ch) {
            size_t found = 0;
            beam_state * state = nxt.find(text, &found);
            if (!state) {
                beam_state fresh;
                fresh.p_blank = kNegInf;
                fresh.p_nonblank = kNegInf;
                if (!ch) {
                    fresh.lm_logprob = tmpl.lm_logprob;
                    fresh.context = tmpl.context;
                    fresh.last = tmpl.last;
                    fresh.length = tmpl.length;
                    fresh.spaces = tmpl.spaces;
                } else {
                    fresh.lm_logprob = tmpl.lm_logprob + logprob(tmpl.context, *ch);
                    fresh.context = next_context(tmpl.context, *ch);
                    fresh.last = *ch;
                    fresh.length = tmpl.length + 1;
                    fresh.spaces = tmpl.spaces + (*ch == " " ? 1 : 0);
                }
                nxt.insert(text, fresh, &found);
                state = &nxt.states[found];
            }
            state->p_blank = logaddexp(state->p_blank, p_blank);
            state->p_nonblank = logaddexp(state->p_nonblank, p_nonblank);
        };

        for (size_t si = 0; si < beams.states.size(); ++si) {
            const std::string & text = beams.keys[si];
            const beam_state & state = beams.states[si];
            const double total = state.acoustic();
            add(text, total + logprobs[0], kNegInf, state, nullptr);
            for (int ci = 0; ci < take; ++ci) {
                const int c = nonblank[(size_t)ci];
                const std::string & ch = alphabet[(size_t)(c - 1)];
                const double lp = logprobs[(size_t)c];
                if (ch == state.last) {
                    if (state.p_nonblank != kNegInf) add(text, kNegInf, state.p_nonblank + lp, state, nullptr);
                    if (state.p_blank != kNegInf) {
                        const std::string new_text = text + ch;
                        add(new_text, kNegInf, state.p_blank + lp, state, &ch);
                    }
                } else {
                    const std::string new_text = text + ch;
                    add(new_text, kNegInf, total + lp, state, &ch);
                }
            }
        }

        for (auto & state : nxt.states) {
            state.score = state.acoustic() + cfg.lm_weight * state.lm_logprob + cfg.length_bonus * state.length +
                          cfg.word_boundary_bonus * state.spaces;
        }
        std::vector<size_t> ranked(nxt.states.size());
        for (size_t i = 0; i < ranked.size(); ++i) ranked[i] = i;
        std::stable_sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
            if (nxt.states[a].score != nxt.states[b].score) return nxt.states[a].score > nxt.states[b].score;
            return nxt.keys[a] < nxt.keys[b];
        });
        const size_t keep = std::min((size_t)cfg.beam_width, ranked.size());
        beam_table kept;
        kept.reserve(keep);
        for (size_t r = 0; r < keep; ++r) {
            const size_t src = ranked[r];
            size_t inserted = 0;
            kept.insert(nxt.keys[src], nxt.states[src], &inserted);
        }
        beams = std::move(kept);
    }

    std::vector<size_t> final_rank(beams.states.size());
    for (size_t i = 0; i < final_rank.size(); ++i) final_rank[i] = i;
    std::stable_sort(final_rank.begin(), final_rank.end(), [&](size_t a, size_t b) {
        if (beams.states[a].score != beams.states[b].score) return beams.states[a].score > beams.states[b].score;
        return beams.keys[a] < beams.keys[b];
    });
    if (!final_rank.empty()) {
        const size_t best = final_rank[0];
        out.text = beams.keys[best];
        out.score = beams.states[best].score;
    }
    return out;
}

} // namespace muharaf_lm

struct muharaf_lm_decoder {
    muharaf_lm::decoder decoder;
    muharaf_lm::config config;
    std::string last_text;
};

extern "C" muharaf_lm_config muharaf_lm_default_config(void) {
    const muharaf_lm::config c;
    muharaf_lm_config out;
    out.lm_weight = c.lm_weight;
    out.length_bonus = c.length_bonus;
    out.blank_penalty = c.blank_penalty;
    out.word_boundary_bonus = c.word_boundary_bonus;
    out.beam_width = c.beam_width;
    out.top_k = c.top_k;
    return out;
}

static bool muharaf_lm_config_valid(const muharaf_lm_config * cfg) {
    if (!cfg) return false;
    if (!std::isfinite(cfg->lm_weight) || !std::isfinite(cfg->length_bonus) || !std::isfinite(cfg->blank_penalty) ||
        !std::isfinite(cfg->word_boundary_bonus))
        return false;
    return cfg->beam_width >= 1 && cfg->top_k >= 1;
}

static muharaf_lm::config muharaf_lm_convert_config(const muharaf_lm_config & cfg) {
    muharaf_lm::config out;
    out.lm_weight = cfg.lm_weight;
    out.length_bonus = cfg.length_bonus;
    out.blank_penalty = cfg.blank_penalty;
    out.word_boundary_bonus = cfg.word_boundary_bonus;
    out.beam_width = cfg.beam_width;
    out.top_k = cfg.top_k;
    return out;
}

extern "C" muharaf_lm_decoder * muharaf_lm_decoder_init(const char * char_lm_json_path,
                                                        const muharaf_lm_config * config) {
    if (!char_lm_json_path || !*char_lm_json_path) return nullptr;
    const muharaf_lm_config cfg = config ? *config : muharaf_lm_default_config();
    if (!muharaf_lm_config_valid(&cfg)) return nullptr;
    auto * dec = new muharaf_lm_decoder();
    std::string error;
    if (!dec->decoder.load(char_lm_json_path, &error)) {
        fprintf(stderr, "muharaf: cannot load char LM: %s\n", error.c_str());
        delete dec;
        return nullptr;
    }
    dec->config = muharaf_lm_convert_config(cfg);
    return dec;
}

extern "C" void muharaf_lm_decoder_free(muharaf_lm_decoder * dec) {
    delete dec;
}

extern "C" void muharaf_lm_decoder_set_config(muharaf_lm_decoder * dec, const muharaf_lm_config * config) {
    if (!dec || !muharaf_lm_config_valid(config)) return;
    dec->config = muharaf_lm_convert_config(*config);
}

extern "C" int muharaf_lm_decoder_has_char(const muharaf_lm_decoder * dec, const char * ch) {
    return dec && ch && dec->decoder.has_vocabulary_char(ch) ? 1 : 0;
}

extern "C" double muharaf_lm_decoder_char_logprob(const muharaf_lm_decoder * dec, const char * context,
                                                  const char * ch) {
    if (!dec || !context || !ch) return 0.0;
    return dec->decoder.logprob(context, ch);
}

extern "C" const char * muharaf_lm_decoder_decode(muharaf_lm_decoder * dec, const float * logits, int time_steps,
                                                  int num_classes, const char * const * alphabet, int alphabet_size,
                                                  double * out_score, int * out_len) {
    if (out_score) *out_score = 0.0;
    if (out_len) *out_len = 0;
    if (!dec || !logits || time_steps < 0 || num_classes < 1 || !alphabet || alphabet_size < 0) return nullptr;
    if (alphabet_size + 1 != num_classes) return nullptr;
    std::vector<std::string> symbols;
    symbols.reserve((size_t)alphabet_size);
    for (int i = 0; i < alphabet_size; ++i) {
        if (!alphabet[i]) return nullptr;
        symbols.emplace_back(alphabet[i]);
    }
    const muharaf_lm::result res = dec->decoder.decode(logits, time_steps, num_classes, symbols, dec->config);
    dec->last_text = res.text;
    if (out_score) *out_score = res.score;
    if (out_len) *out_len = (int)res.text.size();
    return dec->last_text.c_str();
}
