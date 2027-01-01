#pragma once
// Test-only reader for trusted Nuqta history dumps. The regular reference
// and its coverage contract are independent of this optional file.
#include "core/sha256.h"
#include "crispembed_diff.h"

namespace nuqta_ocr {
constexpr std::array<int, 3> history_layers{ 0, 1, 23 };

inline std::string history_key(size_t step, int layer) {
    return "history." + std::to_string(step) + ".cache." + std::to_string(layer) + ".recurrent_states";
}

inline bool load_history(crispembed_diff::Ref & history, const std::string & path, const std::string & reference,
                         size_t steps) {
    if (steps < 2 || steps > 256 || !history.load(path) ||
        history.meta("general.architecture") != "nuqta_ocr_history" ||
        history.tensor_names().size() != steps * history_layers.size())
        return false;
    const auto hash = core_sha256::file(reference);
    if (hash.empty() || hash != history.meta("nuqta.reference_sha256")) return false;
    for (size_t step = 0; step < steps; ++step) {
        for (int layer : history_layers) {
            const auto key = history_key(step, layer);
            const auto [data, count] = history.get_f32(key);
            if (!data || count != 16 * 128 * 128 || history.shape(key) != std::vector<int64_t>{ 128, 128, 16, 1 } ||
                core_sha256::bytes(data, count * sizeof(float)) != history.meta("nuqta.sha256." + key))
                return false;
        }
    }
    return true;
}
} // namespace nuqta_ocr
