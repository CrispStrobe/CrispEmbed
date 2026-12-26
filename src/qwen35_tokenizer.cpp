#include "qwen35_frontend.h"
#include "qwen35_image_bounds.h"
#include "qwen35_xiaomi0.h"
#include "core/bpe.h"
#include "core/nfc.h"
#include "core/env_gate.h"
#include <algorithm>
#include <cstring>
#include <utility>
namespace qwen35_ocr {
namespace {
const char * ovis_template =
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"
    "Extract all readable content from the image in natural human reading order and output the result as a single "
    "Markdown document. For charts or images, represent them using an HTML image tag: "
    "<img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding box "
    "coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const char * ovis3_task_prompt = R"OVIS3(Read all the text in the image. Directly output the content.

Rules:
1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.
2. Follow the natural human reading order.
3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.
4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences.)OVIS3";
// Original prompt and metadata producer are independently reviewed. Format 3
// requires a separate, reviewed HF-forward stop policy; vLLM remains unqualified.
const char * ovis3_rendered_template = R"OVIS3(<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>Read all the text in the image. Directly output the content.

Rules:
1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.
2. Follow the natural human reading order.
3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.
4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences.<|im_end|>
<|im_start|>assistant
<think>

</think>

)OVIS3";
const char * ovis3_metadata_sha256 = "804799bdaa944ef572ed820a3ddb71aa14251073223c30cfe8fa9041bb80d5c2";
const char * ovis3_reference_sha256 = "fbd71d4a40df55db3314ce4221ac036512c7c58711a5afe74f20dd5f7d1fccc3";
const char * medusa02_default_prompt =
    "Transcribe the handwritten text in this line image.\nOutput ONLY the transcription.";
std::string replace_invalid_utf8(const std::string & input) {
    std::string result;
    for (size_t i = 0; i < input.size();) {
        const unsigned char lead = input[i];
        if (lead < 128) {
            result.push_back(input[i++]);
            continue;
        }
        const int count = lead >= 0xc2 && lead <= 0xdf   ? 2
                          : lead >= 0xe0 && lead <= 0xef ? 3
                          : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                         : 0;
        if (!count) {
            result += "\xef\xbf\xbd";
            ++i;
            continue;
        }
        int valid = 1;
        while (valid < count && i + valid < input.size()) {
            const unsigned char c = input[i + valid];
            if (c < 0x80 || c > 0xbf ||
                (valid == 1 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0) ||
                                (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90))))
                break;
            ++valid;
        }
        if (valid == count)
            result.append(input, i, count);
        else
            result += "\xef\xbf\xbd";
        i += valid;
    }
    return result;
}
} // namespace

bool frontend_tokenizer::enabled() const {
    return core_env::on("CRISPEMBED_QWEN35_OCR") && (!ovis_ || core_env::on("CRISPEMBED_OVISOCR2_FRONTEND")) &&
           (!ovis3_ || core_env::on("CRISPEMBED_OVISOCR3_FRONTEND")) &&
           (!xiaomi0_ || core_env::on("CRISPEMBED_XIAOMI_OCR0_FRONTEND")) &&
           (!lector_ || core_env::on("CRISPEMBED_LECTOR_OCR")) && (!medusa02_ || core_env::on("CRISPEMBED_MEDUSA_HTR"));
}
bool frontend_tokenizer::is_stop(int id) const {
    return enabled() && std::find(stops_.begin(), stops_.end(), id) != stops_.end();
}
bool frontend_tokenizer::load(gguf_context * meta) {
    *this = {};
    if (!core_env::on("CRISPEMBED_QWEN35_OCR") || !meta ||
        core_gguf::kv_str(meta, "tokenizer.ggml.pre", "") != "qwen35")
        return false;
    const auto source = core_gguf::kv_str(meta, "general.source.huggingface.repository", "");
    const auto revision = core_gguf::kv_str(meta, "general.source.huggingface.revision", "");
    const bool lighton =
        source == "lightonai/LightOnOCR-3-0.8B" && revision == "36d8636925327c671bd8e479c517a004f7566bd9";
    const bool ovis = source == "ATH-MaaS/OvisOCR2" && revision == "cbdede82e048659b83310476ff807da825f8fe78";
    const bool ovis3 = source == "ATH-MaaS/OvisOCR3" && revision == "5f6ce6932efee9ec10c30746db55bd780214b7fd";
    const bool xiaomi0 = source == xiaomi0_profile::model && revision == xiaomi0_profile::revision;
    const bool medusa02 =
        source == "ENC-PSL/Medusa0.2Line-4B" && revision == "2e891246c709976eb8fd90274932d1f08debcb15";
    const bool page4 = source == "julioalonzom/lector-4b-v2" && revision == "bb88fba590026c62d2c3e1f601b7028f633361bc";
    const bool page2 = source == "julioalonzom/lector-2b-v1" && revision == "b9cae26117e5c0571820f8d9251735d1ad6cd35e";
    const bool lector = page4 || page2;
    if (!lighton && !ovis && !ovis3 && !xiaomi0 && !medusa02 && !lector) return false;
    if (lector && (!core_env::on("CRISPEMBED_LECTOR_OCR") ||
                   core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) != (page4 ? 8u : 9u) ||
                   core_gguf::kv_str(meta, "qwen35_ocr.profile", "") != (page4 ? "lector-4b-v2" : "lector-2b-v1") ||
                   core_gguf::kv_str(meta, "qwen35_ocr.profile.prompt_order", "") != "image-first" ||
                   core_gguf::kv_u32(meta, "qwen35_ocr.image_min_pixels", 0) != 262144 ||
                   core_gguf::kv_u32(meta, "qwen35_ocr.image_max_pixels", 0) != (page4 ? 2560000u : 1638400u) ||
                   core_gguf::kv_u32(meta, "qwen35_ocr.native_patch_limit", 0) != 4096 ||
                   core_gguf::kv_u32(meta, "qwen35_ocr.primary_eos_id", 0) != 248046 ||
                   core_gguf::kv_u32(meta, "tokenizer.ggml.eos_token_id", 0) != 248046 ||
                   core_gguf::kv_i32_array(meta, "qwen35_ocr.stop_token_ids") != std::vector<int>{ 248046 }))
        return false;
    if (xiaomi0 && (!core_env::on("CRISPEMBED_XIAOMI_OCR0_FRONTEND") || !xiaomi0_profile::metadata(meta))) return false;
    if (medusa02 &&
        (!core_env::on("CRISPEMBED_MEDUSA_HTR") || core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) != 7 ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile", "") != "medusa02-4b" ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile.prompt_order", "") != "text-first" ||
         core_gguf::kv_u32(meta, "qwen35_ocr.image_min_pixels", 0) != 65536 ||
         core_gguf::kv_u32(meta, "qwen35_ocr.image_max_pixels", 0) != 401408 ||
         core_gguf::kv_u32(meta, "qwen35_ocr.primary_eos_id", 0) != 248046 ||
         core_gguf::kv_u32(meta, "tokenizer.ggml.eos_token_id", 0) != 248046 ||
         core_gguf::kv_i32_array(meta, "qwen35_ocr.stop_token_ids") != std::vector<int>{ 248044, 248046 }))
        return false;
    if (ovis && (!core_env::on("CRISPEMBED_OVISOCR2_FRONTEND") ||
                 core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) != 2 ||
                 core_gguf::kv_str(meta, "qwen35_ocr.profile", "") != "ovisocr2" ||
                 core_gguf::kv_str(meta, "qwen35_ocr.checkpoint_sha256", "") !=
                     "9270560288656ece5cb3a6989001afcf5af8d223bceed4a423c33a008861d009" ||
                 core_gguf::kv_str(meta, "qwen35_ocr.profile.rendered_prompt", "") != ovis_template ||
                 core_gguf::kv_bool(meta, "qwen35_ocr.native_alias_qualified", true) ||
                 core_gguf::kv_bool(meta, "qwen35_ocr.image_max_qualified", true) ||
                 core_gguf::kv_u32(meta, "qwen35_ocr.image_min_pixels", 0) != 448 * 448 ||
                 core_gguf::kv_u32(meta, "qwen35_ocr.image_max_pixels", 0) != 2880 * 2880 ||
                 core_gguf::kv_u32(meta, "qwen35_ocr.primary_eos_id", 0) != 248046 ||
                 core_gguf::kv_u32(meta, "tokenizer.ggml.eos_token_id", 0) != 248046 ||
                 core_gguf::kv_i32_array(meta, "qwen35_ocr.stop_token_ids") != std::vector<int>{ 248044, 248046 } ||
                 core_gguf::kv_str_array(meta, "qwen35_ocr.missing_source_files") !=
                     std::vector<std::string>{ "processor_config.json", "generation_config.json" }))
        return false;
    if (ovis3 &&
        (!core_env::on("CRISPEMBED_OVISOCR3_FRONTEND") || !*ovis3_rendered_template ||
         std::strlen(ovis3_metadata_sha256) != 64 || std::strlen(ovis3_reference_sha256) != 64 ||
         core_gguf::kv_u32(meta, "qwen35_ocr.format_version", 0) != 3 ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile", "") != "ovisocr3" ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile.task", "") != "plain_ocr" ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile.task_prompt", "") != ovis3_task_prompt ||
         core_gguf::kv_str(meta, "qwen35_ocr.checkpoint_sha256", "") !=
             "aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600" ||
         core_gguf::kv_str(meta, "qwen35_ocr.metadata_qualification", "") != ovis3_metadata_sha256 ||
         core_gguf::kv_str(meta, "qwen35_ocr.original_reference_qualification", "") != ovis3_reference_sha256 ||
         core_gguf::kv_str(meta, "qwen35_ocr.profile.rendered_prompt", "") != ovis3_rendered_template ||
         !core_gguf::kv_bool(meta, "qwen35_ocr.rendered_prompt_qualified", false) ||
         !core_gguf::kv_bool(meta, "qwen35_ocr.hf_stop_policy_qualified", false) ||
         core_gguf::kv_str(meta, "qwen35_ocr.hf_stop_runtime_proof_sha256", "").size() != 64 ||
         core_gguf::kv_str(meta, "qwen35_ocr.stop_qualification_scope", "") !=
             "hf5.16.1-explicit-eos-list-forward; vllm-runtime-unobserved" ||
         core_gguf::kv_bool(meta, "qwen35_ocr.effective_stops_qualified", true) ||
         !core_gguf::kv_bool(meta, "qwen35_ocr.processor_qualified", false) ||
         core_gguf::kv_bool(meta, "qwen35_ocr.native_alias_qualified", true) ||
         core_gguf::kv_bool(meta, "qwen35_ocr.image_max_qualified", true) ||
         core_gguf::kv_u32(meta, "qwen35_ocr.image_min_pixels", 0) != 448 * 448 ||
         core_gguf::kv_u32(meta, "qwen35_ocr.image_max_pixels", 0) != 2880 * 2880 ||
         core_gguf::kv_u32(meta, "qwen35_ocr.primary_eos_id", 0) != 248046 ||
         core_gguf::kv_u32(meta, "tokenizer.ggml.eos_token_id", 0) != 248046 ||
         core_gguf::kv_i32_array(meta, "qwen35_ocr.source_eos_token_ids") != std::vector<int>{ 248044, 248046 } ||
         core_gguf::kv_i32_array(meta, "qwen35_ocr.stop_token_ids") != std::vector<int>{ 248044, 248046 } ||
         core_gguf::kv_str_array(meta, "qwen35_ocr.missing_source_files") !=
             std::vector<std::string>{ "processor_config.json" }))
        return false;
    const bool marks_pattern = ovis || ovis3 || medusa02 || lector;
    const std::string actual_pattern =
        marks_pattern
            ? R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"
            : R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (core_gguf::kv_str(meta, "qwen35_ocr.normalizer", "") != "NFC" ||
        core_gguf::kv_str(meta, "qwen35_ocr.pretokenizer_pattern", "") != actual_pattern)
        return false;
    frontend_tokenizer result;
    result.ovis_ = ovis;
    result.ovis3_ = ovis3;
    result.xiaomi0_ = xiaomi0;
    result.medusa02_ = medusa02;
    if (lector) {
        result.lector_ = page4 ? 4 : 2;
        auto & prompt = result.lector_prompt_;
        prompt = core_gguf::kv_str(meta, "qwen35_ocr.profile.default_prompt", "");
        if (prompt.size() != (page4 ? 615u : 789u) || prompt.find("<|") != std::string::npos ||
            (prompt.find("ſ") != std::string::npos) != page4)
            return false;
    }
    if (ovis || ovis3) result.image_template_ = ovis ? ovis_template : ovis3_rendered_template;
    result.vocab_ = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    result.added_ = core_gguf::kv_i32_array(meta, "qwen35_ocr.added_token_ids");
    result.special_ = core_gguf::kv_i32_array(meta, "qwen35_ocr.special_token_ids");
    const int generation_eos = int(core_gguf::kv_u32(meta, "qwen35_ocr.generation_eos_id", 0));
    if (generation_eos != (marks_pattern && !lector ? 248044 : 248046)) return false;
    result.eos_ = 248046;
    result.stops_ = marks_pattern && !lector ? std::vector<int>{ 248044, 248046 } : std::vector<int>{ 248046 };
    const auto merges = core_gguf::kv_str_array(meta, "tokenizer.ggml.merges");
    if (result.vocab_.size() != 248320 || merges.empty() || result.added_.empty() || result.added_.size() > 256 ||
        result.special_.size() > result.added_.size())
        return false;
    if (marks_pattern && (result.vocab_[248044] != "<|endoftext|>" || result.vocab_[248046] != "<|im_end|>"))
        return false;
    for (size_t i = 0; i < result.vocab_.size(); ++i)
        if (!result.vocab_[i].empty() && !result.tokens_.emplace(result.vocab_[i], int32_t(i)).second) return false;
    for (size_t i = 0; i < merges.size(); ++i)
        if (merges[i].find(' ') == std::string::npos || !result.merges_.emplace(merges[i], int32_t(i)).second)
            return false;
    std::vector<int> seen;
    for (int id : result.added_) {
        if (id < 0 || size_t(id) >= result.vocab_.size() || result.vocab_[id].empty() ||
            std::find(seen.begin(), seen.end(), id) != seen.end())
            return false;
        seen.push_back(id);
    }
    for (int id : result.special_)
        if (std::find(result.added_.begin(), result.added_.end(), id) == result.added_.end()) return false;
    if (result.eos_ != 248046 ||
        std::find(result.special_.begin(), result.special_.end(), result.eos_) == result.special_.end())
        return false;
    for (int stop : result.stops_)
        if (std::find(result.special_.begin(), result.special_.end(), stop) == result.special_.end()) return false;
    for (const auto & pair : std::vector<std::pair<std::string, int>>{
             { "<|image_pad|>", 248056 }, { "<|vision_start|>", 248053 }, { "<|vision_end|>", 248054 } })
        if (result.vocab_[pair.second] != pair.first) return false;
    for (int byte = 0; byte < 256; ++byte) {
        const char raw = char(byte);
        if (!result.tokens_.count(core_bpe::bytes_to_unicode(&raw, 1))) return false;
    }
    *this = std::move(result);
    return true;
}
bool frontend_tokenizer::load_minicpm_ocr(gguf_context * meta) {
    *this = {};
    // Pretokenizer: tokenizer.json pre_tokenizer.Split regex of
    // openbmb/MiniCPM-OCR-1.0@6796197b (plain \p{L}+ pattern, no \p{M}). The
    // "pretokenize_regex" key in tokenizer_config.json is not read by
    // transformers 5.21.0: AutoTokenizer resolves model_type minicpm_ocr to
    // TokenizersBackend (models/auto/tokenization_auto.py:205), which loads
    // tokenizer.json unchanged. encode() therefore runs without \p{M}.
    const char * plain_pattern =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (!meta || core_gguf::kv_str(meta, "general.architecture", "") != "minicpm_ocr" ||
        core_gguf::kv_str(meta, "tokenizer.ggml.pre", "") != "qwen35" ||
        core_gguf::kv_str(meta, "minicpm_ocr.normalizer", "") != "NFC" ||
        core_gguf::kv_str(meta, "minicpm_ocr.pretokenizer_pattern", "") != plain_pattern)
        return false;
    frontend_tokenizer result;
    result.vocab_ = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    result.added_ = core_gguf::kv_i32_array(meta, "minicpm_ocr.added_token_ids");
    result.special_ = core_gguf::kv_i32_array(meta, "minicpm_ocr.special_token_ids");
    result.eos_ = 248046;
    result.stops_ = { 248044, 248046 }; // generation_config.json eos_token_id
    const auto merges = core_gguf::kv_str_array(meta, "tokenizer.ggml.merges");
    if (result.vocab_.size() != 248100 || merges.empty() || result.added_.empty() || result.added_.size() > 256 ||
        result.special_.size() > result.added_.size())
        return false;
    for (size_t i = 0; i < result.vocab_.size(); ++i)
        if (!result.vocab_[i].empty() && !result.tokens_.emplace(result.vocab_[i], int32_t(i)).second) return false;
    for (size_t i = 0; i < merges.size(); ++i)
        if (merges[i].find(' ') == std::string::npos || !result.merges_.emplace(merges[i], int32_t(i)).second)
            return false;
    std::vector<int> seen;
    for (int id : result.added_) {
        if (id < 0 || size_t(id) >= result.vocab_.size() || result.vocab_[id].empty() ||
            std::find(seen.begin(), seen.end(), id) != seen.end())
            return false;
        seen.push_back(id);
    }
    for (int id : result.special_)
        if (std::find(result.added_.begin(), result.added_.end(), id) == result.added_.end()) return false;
    for (int stop : result.stops_)
        if (std::find(result.special_.begin(), result.special_.end(), stop) == result.special_.end()) return false;
    for (const auto & pair : std::vector<std::pair<std::string, int>>{ { "<|endoftext|>", 248044 },
                                                                       { "<|im_end|>", 248046 },
                                                                       { "<|image_pad|>", 248056 },
                                                                       { "<image>", 248078 },
                                                                       { "</image>", 248079 },
                                                                       { "<slice>", 248088 },
                                                                       { "</slice>", 248089 },
                                                                       { "<image_id>", 248090 },
                                                                       { "</image_id>", 248091 } })
        if (result.vocab_[pair.second] != pair.first) return false;
    for (int byte = 0; byte < 256; ++byte) {
        const char raw = char(byte);
        if (!result.tokens_.count(core_bpe::bytes_to_unicode(&raw, 1))) return false;
    }
    *this = std::move(result);
    return true;
}
bool frontend_tokenizer::encode(const std::string & text, std::vector<int> & ids) const {
    ids.clear();
    if (!enabled() || vocab_.empty() || text.size() > 65536) return false;
    for (size_t start = 0; start < text.size();) {
        size_t next = text.size();
        int added = -1;
        for (int id : added_) {
            const size_t found = text.find(vocab_[id], start);
            if (found != std::string::npos &&
                (found < next || (found == next && (added < 0 || vocab_[id].size() > vocab_[added].size())))) {
                next = found;
                added = id;
            }
        }
        const auto ordinary = core_bpe::tokenize_pretokenized(
            tokens_, merges_,
            core_bpe::bytelevel_pretokenize(core_nfc::normalize(replace_invalid_utf8(text.substr(start, next - start))),
                                            1,
                                            ovis_ || ovis3_ || medusa02_ || lector_ ||
                                                (!xiaomi0_ && core_env::on("CRISPEMBED_QWEN35_TOKENIZER_MARKS"))));
        ids.insert(ids.end(), ordinary.begin(), ordinary.end());
        if (added < 0) break;
        ids.push_back(added);
        start = next + vocab_[added].size();
    }
    if (ids.size() > 4096) {
        ids.clear();
        return false;
    }
    return true;
}
bool frontend_tokenizer::decode(const std::vector<int> & ids, std::string & text) const {
    text.clear();
    if (!enabled() || vocab_.empty() || ids.size() > 4096) return false;
    for (int id : ids) {
        if (id < 0 || size_t(id) >= vocab_.size()) {
            text.clear();
            return false;
        }
        if (std::find(special_.begin(), special_.end(), id) == special_.end())
            text += core_bpe::unicode_to_bytes(vocab_[id]);
    }
    text = replace_invalid_utf8(text);
    return true;
}
bool frontend_tokenizer::image_prompt(const std::string & prompt, int image_tokens, std::vector<int> & ids,
                                      std::vector<int> & modalities, std::string & rendered) const {
    ids.clear();
    modalities.clear();
    rendered.clear();
    if (!enabled() || image_tokens < 1 || image_tokens > vision_token_limit / 4 ||
        ((ovis_ || ovis3_ || lector_) && !prompt.empty()))
        return false;
    std::string effective_prompt = lector_ ? lector_prompt_ : prompt;
    if (xiaomi0_ && !xiaomi0_profile::task_prompt(prompt, effective_prompt)) return false;
    if (medusa02_) {
        if (effective_prompt.empty()) effective_prompt = medusa02_default_prompt;
        rendered =
            "<|im_start|>user\n" + effective_prompt +
            "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    } else {
        rendered = (ovis_ || ovis3_)
                       ? image_template_
                       : "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + effective_prompt +
                             "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
#ifdef CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT
    if (ovis3_)
        rendered =
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            R"MD(Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing.)MD"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
#endif
    std::vector<int> initial;
    if (!encode(rendered, initial) || std::count(initial.begin(), initial.end(), 248056) != 1 ||
        initial.size() + image_tokens - 1 > 4096) {
        rendered.clear();
        return false;
    }
    for (int id : initial) {
        if (id == 248056) {
            ids.insert(ids.end(), image_tokens, id);
            modalities.insert(modalities.end(), image_tokens, 1);
        } else {
            ids.push_back(id);
            modalities.push_back(0);
        }
    }
    return true;
}
} // namespace qwen35_ocr
