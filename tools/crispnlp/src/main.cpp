#include "internal.h"
#include <iostream>
#include <charconv>
using namespace std;
using namespace crispnlp;

int main(int argc, char ** argv) {
    try {
        if (argc < 2 || string(argv[1]) == "--help") {
            cout << "crispnlp analyze LANG [--model GGUF] [--morph FILE] [--inflections FILE.folio]\n"
                    "    [--entities TSV] [--threads N] [--diacritizer GGUF] [--manifest FILE --sha256 HASH]\n"
                    "    [--format json|native|conllu] [--lines] [--] [TEXT]\n"
                    "crispnlp train LANG TRAIN.conllu > MODEL\n"
                    "crispnlp evaluate LANG MODEL DEV.conllu\n"
                    "LANG is la, grc, he, ar or fa. Without TEXT, read UTF-8 stdin.\n";
            return argc < 2;
        }
        if (argc < 3 || !supported_language(argv[2])) throw invalid_argument("expected la, grc, he, ar or fa");
        string cmd = argv[1], lang = argv[2];
        if (cmd == "train" && argc == 4) {
            auto input = open_file(argv[3]);
            train(lang, input, cout);
        } else if (cmd == "evaluate" && argc == 5) {
            auto model = open_file(argv[3]), gold = open_file(argv[4]);
            evaluate(lang, model, gold, cout);
        } else if (cmd == "analyze") {
            Config cfg;
            auto & o = cfg.runtime;
            o.language = lang;
            string format = "json", text;
            bool lines = false, provided = false;
            for (int i = 3; i < argc; ++i) {
                string arg = argv[i];
                auto value = [&]() -> string {
                    if (++i >= argc) throw invalid_argument("missing value for " + arg);
                    return argv[i];
                };
                if (arg == "--model")
                    o.model = value();
                else if (arg == "--morph")
                    cfg.morphology = value();
                else if (arg == "--inflections")
                    cfg.inflections = value();
                else if (arg == "--entities")
                    cfg.entities = value();
                else if (arg == "--diacritizer")
                    o.diacritizer = value();
                else if (arg == "--manifest")
                    o.manifest = value();
                else if (arg == "--sha256")
                    o.sha256 = value();
                else if (arg == "--format")
                    format = value();
                else if (arg == "--lines")
                    lines = true;
                else if (arg == "--threads") {
                    auto n = value();
                    auto r = from_chars(n.data(), n.data() + n.size(), o.threads);
                    if (r.ec != errc{} || r.ptr != n.data() + n.size()) throw invalid_argument("bad thread count");
                } else if (!provided && (arg == "--" || arg.rfind("--", 0) != 0)) {
                    text = arg == "--" ? value() : arg;
                    provided = true;
                } else
                    throw invalid_argument("unexpected argument " + arg);
            }
            if (format != "native" && format != "json" && format != "conllu") throw invalid_argument("unknown format");
            if (provided && lines) throw invalid_argument("--lines reads stdin only");
            Analyzer analyzer(cfg);
            auto emit = [&]() {
                auto doc = analyzer.process(text);
                if (format == "conllu")
                    cout << doc.conllu();
                else
                    cout << (format == "native" ? doc.native.json() : doc.json()) << '\n';
            };
            if (lines) {
                while (getline(cin, text)) emit();
            } else {
                if (!provided) text.assign(istreambuf_iterator<char>(cin), {});
                emit();
            }
            if (cin.bad()) throw runtime_error("stdin read failed");
        } else
            throw invalid_argument("invalid command, see --help");
        cout.flush();
        if (!cout) throw runtime_error("write failed");
    } catch (const exception & e) {
        cerr << "crispnlp: " << e.what() << '\n';
        return 1;
    }
}
