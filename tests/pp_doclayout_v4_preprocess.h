// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../src/core/sha256.h"
#include "../src/pp_doclayout_v4_internal.h"

#include <cmath>
#include <stdexcept>
#include <vector>

// The expected HWC byte digests were generated with Torch 2.9.0+cpu:
// F.interpolate(rgb.permute(2,0,1)[None].float(), (800,800), mode="bicubic",
//               align_corners=False, antialias=False)[0].permute(1,2,0).round().clamp(0,255).byte()
inline bool test_preprocess() {
    using pp_doclayout_v4::preprocess;
    auto check = [](int width, int height, const char * expected) {
        std::vector<uint8_t> rgb(size_t(width) * height * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t(59 * i + i / 8 + i / 3 * 11);
        const auto out = preprocess(rgb.data(), width, height);
        if (out.n != 640000 || out.c != 3 || out.data.size() != 1920000) return false;
        std::vector<uint8_t> bytes(out.data.size());
        for (size_t i = 0; i < bytes.size(); ++i) {
            const float value = out.data[i];
            if (!(value >= 0.f && value <= 1.f)) return false;
            bytes[i] = uint8_t(std::round(value * 255.f));
            if (value != bytes[i] * (1.f / 255.f)) return false;
        }
        core_sha256::sha256_state sha;
        core_sha256::sha256_update(sha, bytes.data(), bytes.size());
        return core_sha256::sha256_finish(sha) == expected;
    };
    try {
        (void)preprocess(nullptr, 1, 1);
        return false;
    } catch (const std::invalid_argument &) {
    }
    return check(17, 13, "e2dab1277eff9636c8aa8754160ad315426b6636db696da7d1102d6fc8992ff8") &&
           check(873, 305, "0086fd7bd3773bf25eb7c60606ba381cf10e9f2afccc0e079ac7a017795bf2a4");
}
