#include "nlp/arabic.h"
#include <iostream>
#include <iterator>
#include <stdexcept>
int main(int argc, char ** argv) {
    try {
        crisparabic::Options o;
        std::string text;
        bool provided = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[i];
            };
            if (arg == "--model")
                o.model = value();
            else if (arg == "--manifest")
                o.manifest = value();
            else if (arg == "--sha256")
                o.sha256 = value();
            else if (arg == "--diacritizer")
                o.diacritizer = value();
            else if (arg == "--encoder")
                o.encoder = value();
            else if (arg == "--ner")
                o.ner = value();
            else if (arg == "--threads")
                o.threads = std::stoi(value());
            else if (arg == "--help") {
                std::cout << "crisp-ar [--model FILE] [--manifest FILE --sha256 HASH] [--diacritizer FILE] [--threads "
                             "N] [--encoder FILE] [--ner FILE] [TEXT]\n";
                return 0;
            } else if (!provided && arg.rfind("--", 0) != 0) {
                text = arg;
                provided = true;
            } else
                throw std::invalid_argument("unexpected argument " + arg);
        }
        if (!provided) text.assign(std::istreambuf_iterator<char>(std::cin), {});
        crisparabic::Arabic model(o);
        std::cout << model.process(text).json() << '\n';
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
