// src/core/backend_modules.cpp — see backend_modules.h.
#include "backend_modules.h"

#include "ggml-backend.h"

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

bool is_module_name(const std::string & name) {
#ifdef _WIN32
    return name.rfind("ggml-", 0) == 0 && name.size() > 9 && name.compare(name.size() - 4, 4, ".dll") == 0;
#else
    return name.rfind("libggml-", 0) == 0 && name.find(".so") != std::string::npos;
#endif
}

// "ggml-cuda.dll" / "libggml-cuda.so" -> "cuda"
std::string backend_of(const std::string & name) {
    std::string stem = name;
    if (stem.rfind("lib", 0) == 0) stem = stem.substr(3);
    stem = stem.substr(5); // "ggml-"
    return stem.substr(0, stem.find('.'));
}

bool already_registered(const std::string & backend) {
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        const char * n = ggml_backend_reg_name(ggml_backend_reg_get(i));
        if (!n) continue;
        std::string a = n, b = backend;
        if (a.size() != b.size()) continue;
        bool same = true;
        for (size_t k = 0; k < a.size(); ++k) {
            if (tolower((unsigned char)a[k]) != tolower((unsigned char)b[k])) {
                same = false;
                break;
            }
        }
        if (same) return true;
    }
    return false;
}

#ifdef _WIN32
void preload_runtime(const fs::path & dir) {
    // Dependency order: cublas needs cublasLt, which needs cudart.
    static const char * const prefixes[] = { "cudart64_", "cublasLt64_", "cublas64_" };
    for (const char * prefix : prefixes) {
        std::error_code ec;
        for (const auto & entry : fs::directory_iterator(dir, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(prefix, 0) != 0 || entry.path().extension() != ".dll") continue;
            if (!LoadLibraryExW(entry.path().wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
                fprintf(stderr, "crispembed: could not pre-load %s (error %lu)\n", name.c_str(), GetLastError());
            }
        }
    }
}
#endif

int load_file(const fs::path & file) {
    const std::string name = file.filename().string();
    if (is_module_name(name) && already_registered(backend_of(name))) return 0;
    std::error_code ec;
    const fs::path absolute_file = fs::absolute(file, ec);
    if (ec) {
        fprintf(stderr, "crispembed: could not resolve backend module path for %s\n", name.c_str());
        return 0;
    }
#ifdef _WIN32
    preload_runtime(absolute_file.parent_path());
#endif
    ggml_backend_reg_t reg = ggml_backend_load(absolute_file.u8string().c_str());
    if (!reg) {
        fprintf(stderr,
                "crispembed: backend module %s was not loaded (driver missing, unsupported GPU, or built for another "
                "ggml)\n",
                name.c_str());
        return 0;
    }
    fprintf(stderr, "crispembed: loaded %s backend (%zu device(s)) from %s\n", ggml_backend_reg_name(reg),
            ggml_backend_reg_dev_count(reg), name.c_str());
    return 1;
}

} // namespace

namespace core_backend_modules {

int load(const char * path) {
    if (!path || !*path) return 0;
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    if (fs::is_regular_file(p, ec)) return load_file(p);
    if (!fs::is_directory(p, ec)) {
        fprintf(stderr, "crispembed: backend path %s does not exist\n", path);
        return 0;
    }
    std::vector<fs::path> modules;
    for (const auto & entry : fs::directory_iterator(p, ec)) {
        if (entry.is_regular_file(ec) && is_module_name(entry.path().filename().string()))
            modules.push_back(entry.path());
    }
    int loaded = 0;
    for (const auto & m : modules) loaded += load_file(m);
    return loaded;
}

} // namespace core_backend_modules
