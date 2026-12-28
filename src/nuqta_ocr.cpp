// Isolated Nuqta CPU/CUDA worker. Built separately against llama.cpp b13729,
// never link its ggml into a process which has loaded CrispEmbed's ggml.
#include "nuqta_ocr_profile.h"
#include "llama.h"
#include "mtmd-helper.h"
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
template <auto release, class T> auto own(T * value) {
    if (!value) throw std::runtime_error("native initialization failed");
    return std::unique_ptr<T, decltype(release)>(value, release);
}

int dimension(std::string_view arg) {
    int value = 0;
    auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || value < 1 || value > 32768)
        throw std::runtime_error("invalid image dimensions");
    return value;
}

void inspect(const char * decoder, const char * projector, const nuqta_ocr::profile & spec) {
    auto text = own<gguf_free>(gguf_init_from_file(decoder, { true, nullptr }));
    auto vision = own<gguf_free>(gguf_init_from_file(projector, { true, nullptr }));
    const auto error = nuqta_ocr::check_pair(text.get(), vision.get(), spec);
    if (!error.empty()) throw std::runtime_error(error);
}

std::string read_page(const char * decoder, const char * projector, bool gpu, int width, int height,
                      const unsigned char * rgb) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? -1 : 0;
    auto model = own<llama_model_free>(llama_model_load_from_file(decoder, mp));
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_threads = cp.n_threads_batch = 1;
    auto context = own<llama_free>(llama_init_from_model(model.get(), cp));
    auto vp = mtmd_context_params_default();
    vp.use_gpu = gpu;
    vp.warmup = false;
    vp.n_threads = 1;
    vp.image_min_tokens = 1;
    vp.image_max_tokens = 4096;
    auto vision = own<mtmd_free>(mtmd_init_from_file(projector, model.get(), vp));
    auto bitmap = own<mtmd_bitmap_free>(mtmd_bitmap_init(width, height, rgb));
    auto chunks = own<mtmd_input_chunks_free>(mtmd_input_chunks_init());
    // Frozen /apply-template output with enable_thinking=false. mtmd inserts
    // the vision boundary tokens around the single media marker.
    const std::string chat =
        std::string("<|im_start|>user\n") + mtmd_default_marker() +
        "Transcribe the Arabic text in this image exactly as written. Include only the diacritics "
        "(tashkeel) that are visible in the image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const mtmd_input_text input{ chat.c_str(), chat.size(), true, true };
    const mtmd_bitmap * images[] = { bitmap.get() };
    if (mtmd_tokenize(vision.get(), chunks.get(), &input, images, 1))
        throw std::runtime_error("image tokenization failed");
    const auto tokens = mtmd_helper_get_n_tokens(chunks.get());
    if (!tokens || tokens > 4096) throw std::runtime_error("prompt outside token budget");
    llama_pos pos = 0;
    if (mtmd_helper_eval_chunks(vision.get(), context.get(), chunks.get(), 0, 0, llama_n_batch(context.get()), true,
                                &pos))
        throw std::runtime_error("vision or prefill failed");

    auto sampler = own<llama_sampler_free>(llama_sampler_init_greedy());
    auto batch = own<llama_batch_ext_free>(llama_batch_ext_init(context.get()));
    const auto * vocab = llama_model_get_vocab(model.get());
    std::string out;
    for (int i = 0; i < 4096; ++i) {
        const auto token = llama_sampler_sample(sampler.get(), context.get(), -1);
        if (token < 0) throw std::runtime_error("sampling failed");
        if (token == 248044 || token == 248046 || llama_vocab_is_eog(vocab, token)) {
            if (out.empty()) throw std::runtime_error("empty response");
            std::fprintf(stderr, "nuqta prompt=%zu generated=%d stop=%d\n", tokens, i + 1, token);
            return out;
        }
        // A token may contain only part of a UTF-8 scalar. Publish once, after EOS.
        char piece[4096];
        int n = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (n <= 0 || out.size() + n > 262144) throw std::runtime_error("invalid token or output limit");
        out.append(piece, n);
        llama_batch_ext_clear(batch.get());
        const int row = llama_batch_ext_add_token(batch.get(), 0, token);
        if (row < 0 || !llama_batch_ext_set_pos(batch.get(), row, &pos) ||
            !llama_batch_ext_set_output_logits(batch.get(), row, true) ||
            llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            throw std::runtime_error("token decode failed");
        ++pos;
    }
    throw std::runtime_error("generation truncated");
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 8) throw std::runtime_error("usage: nuqta-ocr 08b|4b decoder projector page.rgb W H cpu|cuda");
        std::string_view variant(argv[1]), device(argv[7]);
        if ((variant != "08b" && variant != "4b") || (device != "cpu" && device != "cuda"))
            throw std::runtime_error("unknown profile");
        const int w = dimension(argv[5]), h = dimension(argv[6]);
        if (w * h > 2400000) throw std::runtime_error("page too large");
        std::vector<unsigned char> data(3 * w * h);
        std::ifstream file(argv[4], std::ios::binary);
        if (!file.read(reinterpret_cast<char *>(data.data()), data.size()) || file.peek() != EOF)
            throw std::runtime_error("RGB byte count mismatch");
        inspect(argv[2], argv[3], variant == "08b" ? nuqta_ocr::small : nuqta_ocr::large);
        const auto root = std::filesystem::canonical(argv[0]).parent_path();
        ggml_backend_load_all_from_path(root.string().c_str());
        llama_backend_init();
        const bool gpu = device == "cuda";
        if (gpu && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) throw std::runtime_error("no GPU backend");
        const auto text = read_page(argv[2], argv[3], gpu, w, h, data.data());
        llama_backend_free();
        return std::fwrite(text.data(), 1, text.size(), stdout) == text.size() && !std::fflush(stdout) ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Nuqta: %s\n", e.what());
        return 1;
    }
}
