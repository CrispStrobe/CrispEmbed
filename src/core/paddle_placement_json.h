// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "paddle_batch.h"
#include <locale>
#include <sstream>
#include <string>

inline std::string paddle_placement_json(const crispembed_paddle_batch * engine) {
    const auto p = crispembed_paddle_batch_placement_v1(engine);
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << "{\"shared_vision_steps\":" << p.shared_vision_steps
         << ",\"shared_prefill_steps\":" << p.shared_prefill_steps
         << ",\"shared_decode_steps\":" << p.shared_decode_steps
         << ",\"gpu_vision_projection_steps\":" << p.gpu_vision_projection_steps
         << ",\"gpu_vision_attention_steps\":" << p.gpu_vision_attention_steps
         << ",\"gpu_prefill_projection_steps\":" << p.gpu_prefill_projection_steps
         << ",\"gpu_prefill_attention_steps\":" << p.gpu_prefill_attention_steps
         << ",\"gpu_prefill_kv_steps\":" << p.gpu_prefill_kv_steps
         << ",\"gpu_decode_projection_steps\":" << p.gpu_decode_projection_steps
         << ",\"gpu_decode_attention_steps\":" << p.gpu_decode_attention_steps
         << ",\"gpu_decode_kv_steps\":" << p.gpu_decode_kv_steps << '}';
    return json.str();
}
