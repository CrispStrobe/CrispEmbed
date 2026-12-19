// Experimental native F32 inference for the pinned PP-DocLayoutV4 checkpoint.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pp_doclayout_v4_postprocess.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace pp_doclayout_v4 {
struct Weights;
using Trace = std::function<void(const std::string &, const float *, int, int)>;
class Model {
public:
    // Throws if CRISPEMBED_PP_DOCLAYOUT_V4 is off or the runtime GGUF is invalid.
    explicit Model(const char * gguf_path);
    // RGB8, tightly packed. Trace views are valid only during the callback.
    page_output forward(const uint8_t * rgb, int width, int height, Trace observer = {}) const;

private:
    std::shared_ptr<const Weights> weights;
};
} // namespace pp_doclayout_v4
