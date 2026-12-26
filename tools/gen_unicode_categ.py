#!/usr/bin/env python
"""Generate src/core/unicode_categ.h — the Unicode general-category table the
regex pre-tokenizers in src/core/bpe.h branch on.

    python tools/gen_unicode_categ.py > src/core/unicode_categ.h
    tools/format.sh --fix src/core/unicode_categ.h
"""

import sys
import unicodedata


def python_printability_definition(path=None):
    """Separate printable predicate for the blueprint's CPython 3.12 / UCD 15.0.

    Do not change the existing regex categories or their fallback semantics.
    --python-printable-only [UnicodeData.txt] generates core/python_printable.h.
    """
    import hashlib
    from pathlib import Path
    from urllib.request import urlopen

    data = (
        Path(path).read_bytes()
        if path
        else urlopen("https://www.unicode.org/Public/15.0.0/ucd/UnicodeData.txt").read()
    )
    assert (
        hashlib.sha256(data).hexdigest()
        == "806e9aed65037197f1ec85e12be6e8cd870fc5608b4de0fffd990f689f376a73"
    )
    flags = bytearray(0x110000)
    flags[0x20] = 1
    start = None
    for line in data.decode().splitlines():
        fields = line.split(";")
        cp, name, category = int(fields[0], 16), fields[1], fields[2]
        if name.endswith(", First>"):
            start = cp
            continue
        lo = start if name.endswith(", Last>") else cp
        start = None
        if category[0] in "LMNPS":
            flags[lo : cp + 1] = b"\x01" * (cp - lo + 1)
    ranges, lo = [], None
    for cp, printable in enumerate(flags):
        if printable and lo is None:
            lo = cp
        elif not printable and lo is not None:
            ranges.append((lo, cp - 1))
            lo = None
    rows = "\n".join(f"    {{ 0x{lo:04X}, 0x{hi:04X} }}," for lo, hi in ranges)
    return (
        """#pragma once
#include "unicode_categ.h"

// CPython rendering uses a different Unicode version from the shared tokenizer.
namespace core_unicode {
// Python str/repr printability, Unicode 15.0.0 (CPython 3.12 reference).
// Generated from pinned UnicodeData.txt by tools/gen_unicode_categ.py.
// Unicode data license: src/core/third_party/unicode/LICENSE.
// This predicate is separate from existing regex category/fallback behavior.
static const cp_range k_python_printable15[] = {
"""
        + rows
        + """
};
inline bool python_is_printable15(uint32_t cp) {
    size_t lo = 0, hi = sizeof(k_python_printable15) / sizeof(k_python_printable15[0]);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < k_python_printable15[mid].lo) hi = mid;
        else if (cp > k_python_printable15[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}
} // namespace core_unicode
"""
    )


# CAT_LO is the DEFAULT answer, so caseless letters (CJK, Hangul, Arabic, ...)
# and unassigned codepoints cost no table rows.
CAT_LO, CAT_LU, CAT_LL, CAT_M, CAT_N, CAT_P, CAT_WS, CAT_C = 0, 1, 2, 3, 4, 5, 6, 7


def classify(cp):
    if 0xD800 <= cp < 0xE000:
        return CAT_C
    c = unicodedata.category(chr(cp))
    if c in ("Lu", "Lt"):
        return CAT_LU
    if c == "Ll":
        return CAT_LL
    if c in ("Lm", "Lo"):
        return CAT_LO
    if c[0] == "M":
        return CAT_M
    if c[0] == "N":
        return CAT_N
    if c[0] in ("P", "S"):
        return CAT_P
    if chr(cp).isspace() or cp == 0x85:
        return CAT_WS
    return CAT_C


def ranges():
    out, prev, start = [], CAT_LO, 0
    for cp in range(0x110000):
        c = classify(cp)
        if c != prev:
            if prev != CAT_LO:
                out.append((start, cp - 1, prev))
            start, prev = cp, c
    if prev != CAT_LO:
        out.append((start, 0x10FFFF, prev))
    return [r for r in out if r[1] >= 0x80]  # ASCII has a fast path


def punct_ranges():
    """Non-ASCII P* ranges (punctuation proper, NO symbols).

    CAT_P above collapses P* | S* because the BPE regex pre-tokenizers never
    branch on the difference. The BERT pre-tokenizer DOES: HF `is_bert_punc`
    isolates ASCII punctuation plus Unicode P* only, so a currency symbol
    (Sc, e.g. the euro/pound sign) stays attached to its number while a
    guillemet (Pi/Pf) is split off. Emitted as a separate table so CAT_P
    semantics — and every existing caller — stay byte-identical.
    """
    out, prev, start = [], False, 0
    for cp in range(0x110000):
        c = (not (0xD800 <= cp < 0xE000)) and unicodedata.category(chr(cp))[0] == "P"
        if c != prev:
            if prev:
                out.append((start, cp - 1))
            start, prev = cp, c
    if prev:
        out.append((start, 0x10FFFF))
    return [r for r in out if r[1] >= 0x80]  # ASCII has a fast path


NAMES = {
    CAT_LU: "CAT_LU",
    CAT_LL: "CAT_LL",
    CAT_M: "CAT_M",
    CAT_N: "CAT_N",
    CAT_P: "CAT_P",
    CAT_WS: "CAT_WS",
    CAT_C: "CAT_C",
}

HEADER = """// src/core/unicode_categ.h -- GENERATED, do not edit by hand.
//
// Unicode general-category lookup for the regex pre-tokenizers in core/bpe.h.
// Regenerate with `python tools/gen_unicode_categ.py > src/core/unicode_categ.h`
// (Python unicodedata %s), then `tools/format.sh --fix`.
//
// WHY A REAL TABLE. The repo's historical shortcut -- "any byte >= 0x80 is a
// letter" -- is wrong in two independent ways, one of which no other table in
// the tree can fix:
//   * it swallows non-ASCII PUNCTUATION into the adjacent word, so German
//     typographic quotes and dashes mis-split;
//   * it erases LETTER CASE. The o200k_base split (granite-embedding-97m-
//     multilingual-r2) branches on `[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]` versus
//     `[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]` in two of its seven alternatives, and with
//     every non-ASCII letter in BOTH classes an all-caps German word splits
//     after its umlaut ("AERGER" with an umlaut -> "AE" + "RGER").
//
// core/unicode_class.h derives its coarse `core_uc_class` view from this
// table (reconciled 2026-08-04; the second generator was dropped). This is
// the repo's single generated Unicode table — extend HERE.

#pragma once

#include <cstddef>
#include <cstdint>

namespace core_unicode {

// General category, collapsed to what the pre-tokenizer regexes branch on.
// CAT_LO is the DEFAULT for any codepoint not in the table below.
enum categ : uint8_t {
    CAT_LO = 0, // Lm | Lo   -- caseless letters; also the unlisted fallback
    CAT_LU = 1, // Lu | Lt   -- uppercase / titlecase letters
    CAT_LL = 2, // Ll        -- lowercase letters
    CAT_M  = 3, // Mn|Mc|Me  -- combining marks
    CAT_N  = 4, // Nd|Nl|No  -- numbers
    CAT_P  = 5, // P* | S*   -- punctuation or symbol (never needed apart)
    CAT_WS = 6, // White_Space
    CAT_C  = 7, // controls, format characters, surrogates
};

struct range {
    uint32_t lo;
    uint32_t hi;
    uint8_t  cat;
};

// Sorted, disjoint, non-ASCII only. Gaps mean CAT_LO. The table (33 KB) sits in an
// inline function so that the program holds it once: a namespace-level `static`
// array is copied into every source file that uses it.
inline const range * ranges(size_t & n) {
    // clang-format off
    static const range table[] = {
"""

MID = """    };
    // clang-format on
    n = sizeof(table) / sizeof(table[0]);
    return table;
}

// Non-ASCII P* ranges (punctuation proper, NO symbols). CAT_P above collapses
// P* | S* because the BPE regex pre-tokenizers never branch on the difference;
// the BERT pre-tokenizer does (HF `is_bert_punc` = ASCII punctuation | \\p{P},
// so a currency symbol stays attached to its number while a guillemet is
// isolated). A separate table keeps CAT_P — and every existing caller —
// byte-identical.
struct cp_range {
    uint32_t lo;
    uint32_t hi;
};

inline const cp_range * punct_ranges(size_t & n) {
    // clang-format off
    static const cp_range table[] = {
"""

FOOTER = """    };
    // clang-format on
    n = sizeof(table) / sizeof(table[0]);
    return table;
}

// True iff cp is a non-ASCII P* codepoint (symbols S* excluded). ASCII is the
// caller's business — HF's BERT splitter treats ALL ASCII punctuation and
// symbols as punctuation, which is exactly `cp < 0x80 && category(cp) == CAT_P`.
inline bool is_punct_nonascii(uint32_t cp) {
    if (cp < 0x80) return false;
    size_t lo = 0, hi = 0;
    const cp_range * table = punct_ranges(hi);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < table[mid].lo)
            hi = mid;
        else if (cp > table[mid].hi)
            lo = mid + 1;
        else
            return true;
    }
    return false;
}

// Category of one codepoint. ASCII is answered without touching the table.
inline uint8_t category(uint32_t cp) {
    if (cp < 0x80) {
        if (cp >= 'a' && cp <= 'z') return CAT_LL;
        if (cp >= 'A' && cp <= 'Z') return CAT_LU;
        if (cp >= '0' && cp <= '9') return CAT_N;
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return CAT_WS;
        if (cp < 0x20 || cp == 0x7F) return CAT_C;
        return CAT_P;
    }
    size_t lo = 0, hi = 0;
    const range * table = ranges(hi);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < table[mid].lo)
            hi = mid;
        else if (cp > table[mid].hi)
            lo = mid + 1;
        else
            return table[mid].cat;
    }
    return CAT_LO; // unlisted == caseless letter
}

// \\p{L} = Lu | Ll | Lt | Lm | Lo. Marks and numbers are NOT letters.
inline bool is_letter(uint8_t c) {
    return c == CAT_LU || c == CAT_LL || c == CAT_LO;
}
inline bool is_number(uint8_t c) {
    return c == CAT_N;
}
inline bool is_space(uint8_t c) {
    return c == CAT_WS;
}

// Decode one UTF-8 codepoint at s[i]; advances `i`. Malformed input yields the
// raw byte as a codepoint and advances by one so callers always progress.
inline uint32_t utf8_next(const char * s, size_t n, size_t & i) {
    const unsigned char c = (unsigned char) s[i];
    size_t len = 1;
    uint32_t cp = c;
    if (c >= 0xF0 && i + 3 < n) {
        len = 4;
        cp = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) (s[i + 1] & 0x3F) << 12) |
             ((uint32_t) (s[i + 2] & 0x3F) << 6) | (uint32_t) (s[i + 3] & 0x3F);
    } else if (c >= 0xE0 && i + 2 < n) {
        len = 3;
        cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (s[i + 1] & 0x3F) << 6) | (uint32_t) (s[i + 2] & 0x3F);
    } else if (c >= 0xC0 && i + 1 < n) {
        len = 2;
        cp = ((uint32_t) (c & 0x1F) << 6) | (uint32_t) (s[i + 1] & 0x3F);
    }
    i += len;
    return cp;
}

} // namespace core_unicode"""


def rows(cells, per_line, width):
    """Table rows, several cells a line; clang-format leaves the tables alone."""
    lines = (cells[i : i + per_line] for i in range(0, len(cells), per_line))
    return "\n".join(
        "    " + "".join(cell.ljust(width) for cell in line).rstrip() for line in lines
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--python-printable-only":
        sys.stdout.write(
            python_printability_definition(sys.argv[2] if len(sys.argv) > 2 else None)
        )
        return
    rs = ranges()
    ps = punct_ranges()
    sys.stderr.write("ranges: %d, punct ranges: %d\n" % (len(rs), len(ps)))
    body = rows(["{0x%04X, 0x%04X, %s}," % (lo, hi, NAMES[c]) for lo, hi, c in rs], 4, 28)
    pbody = rows(["{0x%04X, 0x%04X}," % (lo, hi) for lo, hi in ps], 5, 20)
    sys.stdout.write(
        HEADER % unicodedata.unidata_version
        + body
        + "\n"
        + MID
        + pbody
        + "\n"
        + FOOTER
        + "\n"
    )


if __name__ == "__main__":
    main()
