// The Lanczos resize against the output of Pillow 13.0.0, in both orders of its passes.
#include "core/clean_exit.h"
#include "core/pil_lanczos_u8.h"

#include <cstdio>

static int crispembed_test_main() {
    const struct {
        int w, h, dw, dh;
        std::vector<uint8_t> want;
    } cases[] = {
        { 9, 7, 5, 3, { 93, 107, 144, 133, 89, 136, 169, 153, 130, 135, 109, 143, 106, 112, 124 } },
        { 4, 12, 3, 4, { 97, 123, 123, 115, 159, 158, 135, 149, 144, 152, 114, 152 } }, // vertical first
        { 4, 3, 7, 5, { 0,  0,   20,  119, 164, 101, 42,  17, 30,  57,  75,  93,  122, 136, 81,  118, 146, 54,
                        16, 138, 234, 150, 191, 224, 147, 71, 105, 148, 178, 215, 252, 219, 133, 77,  58 } },
    };
    int failures = 0;
    for (const auto & c : cases)
        for (int cn : { 1, 3 }) {
            std::vector<uint8_t> img;
            for (int y = 0; y < c.h; ++y)
                for (int x = 0; x < c.w; ++x)
                    for (int k = 0; k < cn; ++k) img.push_back((uint8_t)(x * x * 37 + y * 91 + x * y * 13));
            const auto got = core_pil::pil_resize_lanczos_u8(img.data(), c.w, c.h, cn, c.dw, c.dh);
            bool ok = got.size() == c.want.size() * cn;
            for (size_t i = 0; ok && i < got.size(); ++i) ok = got[i] == c.want[i / cn];
            if (!ok) printf("FAIL %dx%d to %dx%d, %d channels\n", c.w, c.h, c.dw, c.dh, cn), ++failures;
        }
    printf(failures ? "FAIL\n" : "PASS\n");
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
