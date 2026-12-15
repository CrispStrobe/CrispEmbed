// GPU device ranking in core/gpu_backend_pref.h, checked against the devices
// this build actually registers. A CPU-only build has no GPU devices and only
// checks that nothing is selected. On a Vulkan build with an iGPU and a dGPU
// it checks that the discrete card wins, that CRISPEMBED_GPU_DEVICE selects
// each device by index and by name, and that `--gpu-backend cpu` reports no
// discrete GPU. No backend is initialised.
#include "core/clean_exit.h"
#include "core/gpu_backend_pref.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

static int crispembed_test_main() {
    int failures = 0, checks = 0;
    auto check = [&](bool ok, const char * message) {
        ++checks;
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s\n", message);
        }
    };
    set_env("CRISPEMBED_GPU_DEVICE", nullptr);
    crispasr_set_gpu_backend_pref("");

    std::vector<ggml_backend_dev_t> gpus;
    bool any_discrete = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!crispasr_gpu_pref::is_gpu_type(dev)) continue;
        gpus.push_back(dev);
        any_discrete = any_discrete || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        std::printf("device %zu: %s (%s)\n", gpus.size() - 1, ggml_backend_dev_name(dev),
                    ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? "discrete" : "integrated");
    }

    ggml_backend_dev_t best = crispasr_gpu_pref::best_device("");
    check((best != nullptr) == !gpus.empty(), "a device is selected exactly when one is registered");
    if (best && any_discrete)
        check(ggml_backend_dev_type(best) == GGML_BACKEND_DEVICE_TYPE_GPU, "a discrete GPU outranks integrated ones");
    if (best) {
        // The preference narrows the candidates by backend name; the ranking
        // inside one backend must agree with the unrestricted ranking.
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(best));
        check(crispasr_gpu_pref::best_device(reg) == best, "backend preference keeps the best device");
        std::printf("selected: %s\n", ggml_backend_dev_name(best));
    }
    check(crispasr_gpu_pref::best_device("no-such-backend") == nullptr, "unknown preference selects nothing");

    for (size_t i = 0; i < gpus.size(); ++i) {
        const std::string index = std::to_string(i);
        set_env("CRISPEMBED_GPU_DEVICE", index.c_str());
        check(crispasr_gpu_pref::best_device("") == gpus[i], "CRISPEMBED_GPU_DEVICE=<index> selects that device");
        std::string name = ggml_backend_dev_name(gpus[i]);
        for (char & ch : name) ch = (char)tolower((unsigned char)ch);
        set_env("CRISPEMBED_GPU_DEVICE", name.c_str());
        check(crispasr_gpu_pref::best_device("") == gpus[i], "CRISPEMBED_GPU_DEVICE=<name> selects that device");
    }
    set_env("CRISPEMBED_GPU_DEVICE", "999");
    check(crispasr_gpu_pref::best_device("") == best, "an unmatched override falls back to the ranking");
    set_env("CRISPEMBED_GPU_DEVICE", nullptr);

    crispasr_set_gpu_backend_pref("cpu");
    check(!crispasr_discrete_gpu_selected("Vulkan") && !crispasr_discrete_gpu_selected("CUDA"),
          "--gpu-backend cpu reports no discrete GPU");
    crispasr_set_gpu_backend_pref("");
    if (best)
        check(crispasr_discrete_gpu_selected(ggml_backend_dev_name(best)) ==
                  (ggml_backend_dev_type(best) == GGML_BACKEND_DEVICE_TYPE_GPU),
              "discrete check follows the selected device");

    std::printf("%d/%d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}

int main() {
    core_util::clean_exit(crispembed_test_main());
}
