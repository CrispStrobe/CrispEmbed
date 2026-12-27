#include "internal.h"
#include "core/json_value.h"
#include <algorithm>
#include <string_view>

namespace crispnlp {
using namespace std;
namespace {
using core_json_value::value;
void check(bool valid) {
    if (!valid) throw invalid_argument("invalid or incompatible CrispFolio inflection pack");
}
const value & field(const value & v, const string & name) {
    auto item = v.get(name);
    check(item != nullptr);
    return *item;
}
size_t integer(const value & v) {
    check(v.kind == value::int_t && v.i >= 0 && v.i <= 0xffffffffLL);
    return size_t(v.i);
}
size_t read_le(string_view bytes, size_t index, size_t width = 4) {
    check(index < bytes.size() / width);
    size_t result = 0;
    for (size_t i = 0; i < width; ++i) result |= size_t(uint8_t(bytes[index * width + i])) << (8 * i);
    return result;
}
struct Table {
    string_view offsets, data;
    size_t size() const {
        check(offsets.size() >= 4 && offsets.size() % 4 == 0);
        return offsets.size() / 4 - 1;
    }
    string get(size_t i) const {
        auto start = read_le(offsets, i), end = read_le(offsets, i + 1);
        check(start <= end && end <= data.size());
        return string(data.substr(start, end - start));
    }
};
} // namespace
void Inflections::load(const string & path, const string & language) {
    auto input = open_file(path);
    string bytes((istreambuf_iterator<char>(input)), {});
    string_view pack(bytes);
    check(pack.substr(0, 8) == "FOLIO1\n\n");
    size_t length = read_le(pack, 2), base = (length + 15) & ~size_t(3);
    check(length <= 1024 * 1024 && base <= pack.size());
    auto header = core_json_value::parse(bytes.substr(12, length));
    auto & info = field(header, "info");
    check(field(info, "id").s == "inflection-" + language && field(info, "language").s == language);
    auto section = [&](const string & name) {
        auto & a = field(field(header, "sections"), name).a;
        check(a.size() == 2);
        size_t off = integer(a[0]), size = integer(a[1]);
        check(off % 4 == 0 && off <= pack.size() - base && size <= pack.size() - base - off);
        return pack.substr(base + off, size);
    };
    Table refs{ section("refs.o"), section("refs.s") }, text{ section("text.o"), section("text.s") };
    auto starts = section("starts"), ids = section("text.c");
    size_t tokens = integer(field(header, "tokens")), width = text.size() <= 65536 ? 2 : 4;
    check(starts.size() == (refs.size() + 1) * 4 && read_le(starts, 0) == 0 && read_le(starts, refs.size()) == tokens &&
          ids.size() / width == tokens && ids.size() % width == 0 && tokens > 0);
    for (size_t p = 0; p < refs.size(); ++p) {
        auto lemma = refs.get(p);
        auto suffix = lemma.rfind('~');
        if (suffix != string::npos && suffix + 1 < lemma.size() &&
            lemma.find_first_not_of("0123456789", suffix + 1) == string::npos)
            lemma.resize(suffix);
        size_t begin = read_le(starts, p), end = read_le(starts, p + 1);
        check(begin <= end && end <= tokens);
        for (size_t t = begin; t < end; ++t) {
            auto & v = forms[key(text.get(read_le(ids, t, width)), language)];
            if (find(v.begin(), v.end(), lemma) == v.end()) v.push_back(lemma);
        }
    }
}
vector<string> Inflections::lookup(const string & normalized) const {
    auto i = forms.find(normalized);
    return i == forms.end() ? vector<string>{} : i->second;
}
} // namespace crispnlp
