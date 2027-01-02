// Small raw-pixel replay adapter for the built-in PP-OCRv6 recognizer.
#include "ppocrv6_ocr.h"
#include <cstdio>
#include <fstream>

int main(int argc, char ** argv) {
    uint8_t raw[320 * 48 * 3];
    if (argc != 3 || !std::ifstream(argv[2], std::ios::binary).read((char *)raw, sizeof raw)) return 2;
    auto c = ppocrv6_ocr_init(argv[1], 1);
    if (!c) return 2;
    int n = 0;
    auto text = ppocrv6_ocr_recognize_raw(c, raw, 320, 48, 3, &n);
    const bool success = text != nullptr;
    if (success) puts(text);
    ppocrv6_ocr_free(c);
    return success ? 0 : 1;
}
