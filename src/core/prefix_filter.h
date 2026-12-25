// prefix_filter.h — which strings can start a vocabulary token?
//
// Looking up every length of text at every position in a hash map is slow. This
// filter reads the text byte by byte and tells when no token goes on that way,
// and whether a token may end here. It can say yes wrongly, never no.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_prefix_filter {

class filter {
public:
    // The state after the bytes read so far. Start with a new one at every position.
    struct cursor {
        uint64_t hash = 14695981039346656037ull;
        void read(char c) { hash = (hash ^ (unsigned char)c) * 1099511628211ull; }
    };

    void build(const std::vector<std::string> & tokens) {
        bits_ = 10;
        while (bits_ < 30 && (size_t(1) << bits_) < tokens.size() * 16) bits_++;
        prefixes_.assign((size_t(1) << bits_) / 64, 0);
        tokens_.assign(prefixes_.size(), 0);
        for (const std::string & token : tokens) {
            cursor at;
            for (char c : token) {
                at.read(c);
                set(prefixes_, at);
            }
            set(tokens_, at);
        }
    }

    bool may_go_on(const cursor & at) const { return has(prefixes_, at); }
    bool may_be_token(const cursor & at) const { return has(tokens_, at); }

private:
    size_t slot(const cursor & at) const { return size_t((at.hash * 0x9E3779B97F4A7C15ull) >> (64 - bits_)); }
    void set(std::vector<uint64_t> & bits, const cursor & at) { bits[slot(at) / 64] |= uint64_t(1) << (slot(at) % 64); }
    bool has(const std::vector<uint64_t> & bits, const cursor & at) const {
        return !bits.empty() && (bits[slot(at) / 64] >> (slot(at) % 64) & 1);
    }

    int bits_ = 10;
    std::vector<uint64_t> prefixes_, tokens_;
};

} // namespace core_prefix_filter
