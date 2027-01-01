#pragma once
// Original single-input diagnostic tokenizer. The reviewed 4B JSON enables
// left padding for batches. Both profiles have the same added tokens and BPE.
// Never infer a different profile from the supplied file.
#include "core/bpe.h"
#include "core/json_value.h"
#include "core/nfc.h"
#include "core/sha256.h"
#include "core/token_utf8.h"
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace nuqta_ocr {
class tokenizer {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int32_t> tokens, merges;
    std::unordered_set<int> special;
    std::vector<int> added;

public:
    enum class profile { small, large };

    explicit tokenizer(const std::string & path, profile selected = profile::small) {
        std::ifstream file(path, std::ios::binary);
        const auto expected = selected == profile::small
                                  ? "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
                                  : "6f32ce20dc35f57a7f9ad1eac03525bd7d30f9df8cea6507e958279cc3657706";
        std::string bytes(selected == profile::small ? 19989325 : 19989492, '\0');
        if (!file.read(bytes.data(), bytes.size()) || file.peek() != EOF ||
            core_sha256::bytes(bytes.data(), bytes.size()) != expected)
            throw std::runtime_error("Nuqta tokenizer pin mismatch");
        // The digest fixes the NFC, isolated split, single-digit byte-level
        // tokenizer, no dropout and exact matching of the 33 added pieces.
        const auto root = core_json_value::parse(bytes);
        const auto & model = *root.get("model");
        const auto & base = model.get("vocab")->o;
        const auto & extras = root.get("added_tokens")->a;
        vocab.resize(base.size() + extras.size());
        for (const auto & [piece, id] : base) {
            vocab.at(id.i) = piece;
            tokens.emplace(piece, int(id.i));
        }
        for (const auto & item : extras) {
            int id = int(item.get("id")->i);
            vocab.at(id) = item.get("content")->s;
            if (item.get("special")->b) special.insert(id);
            added.push_back(id);
        }
        int rank = 0;
        for (const auto & entry : model.get("merges")->a)
            merges.emplace(entry.a.at(0).s + " " + entry.a.at(1).s, rank++);
        if (tokens.size() != 248044 || added.size() != 33 || merges.size() != 247587 ||
            vocab.at(248056) != "<|image_pad|>" || vocab.at(248046) != "<|im_end|>" ||
            vocab.at(248044) != "<|endoftext|>")
            throw std::runtime_error("invalid Nuqta vocabulary");
    }

    std::vector<int> encode(const std::string & text) const {
        if (text.size() > 65536) throw std::runtime_error("input too long");
        std::vector<int> ids;
        for (size_t begin = 0; begin < text.size();) {
            size_t end = text.size();
            int marker = -1;
            for (int id : added) {
                auto pos = text.find(vocab[id], begin);
                if (pos < end || (pos == end && marker >= 0 && vocab[id].size() > vocab[marker].size())) {
                    end = pos;
                    marker = id;
                }
            }
            auto normalized = core_nfc::normalize(text.substr(begin, end - begin));
            auto pieces =
                core_bpe::tokenize_pretokenized(tokens, merges, core_bpe::bytelevel_pretokenize(normalized, 1, false));
            ids.insert(ids.end(), pieces.begin(), pieces.end());
            if (marker < 0) break;
            ids.push_back(marker);
            begin = end + vocab[marker].size();
        }
        return ids;
    }

    std::vector<int> prompt(int image_tokens) const {
        if (image_tokens < 1 || image_tokens > 256) throw std::runtime_error("outside 1024-patch probe bound");
        auto ids = encode(
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            "Transcribe the Arabic text in this image exactly as written. Include only the diacritics "
            "(tashkeel) that are visible in the image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        if (std::count(ids.begin(), ids.end(), 248056) != 1) throw std::runtime_error("invalid image marker");
        ids.insert(std::find(ids.begin(), ids.end(), 248056), image_tokens - 1, 248056);
        return ids;
    }

    std::string decode(const std::vector<int> & ids) const {
        std::string bytes;
        for (int id : ids) {
            if (id < 0 || size_t(id) >= vocab.size()) throw std::runtime_error("unassigned token");
            if (!special.count(id)) core_bpe::unicode_to_bytes(vocab[id], bytes);
        }
        // An Arabic scalar can span multiple tokens. Replace malformed UTF-8 only
        // after joining the full byte stream, as the original decoder does.
        return core_utf8::token_utf8_lossy(bytes.data(), int(bytes.size()));
    }
};
} // namespace nuqta_ocr
