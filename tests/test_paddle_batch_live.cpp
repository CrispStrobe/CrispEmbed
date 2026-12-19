// Real PaddleOCR-VL-1.8 scalar vs continuous-batch test. Run from the repository root:
// CRISPEMBED_PADDLE_BATCH=1 build/test-paddle-batch-live model.gguf 4 [--require-gpu]
// Model SHA is verified separately by tools/fetch_paddle_batch_model.py.
#include "core/clean_exit.h"
#include "paddle_batch.h"
#include "qwen2vl_ocr.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;

    explicit Image(const char * path) {
        int channels = 0;
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> p(stbi_load(path, &w, &h, &channels, 3),
                                                                     stbi_image_free);
        require(p && w > 0 && h > 0, "could not load regression fixture");
        rgb.assign(p.get(), p.get() + size_t(w) * h * 3);
    }
};
using Result = qwen2vl_ocr::owned_result;
using Request = std::unique_ptr<crispembed_paddle_request, decltype(&crispembed_paddle_request_free)>;
using Batch = std::unique_ptr<crispembed_paddle_batch, decltype(&crispembed_paddle_batch_free)>;
using Scalar = std::unique_ptr<qwen2vl_ocr_context, decltype(&qwen2vl_ocr_free)>;

Result serial(qwen2vl_ocr_context * engine, const Image & image, const char * prompt, int limit) {
    Result r;
    require(qwen2vl_ocr_set_prompt(engine, prompt), "prompt rejected");
    qwen2vl_ocr_set_max_tokens(engine, limit);
    require(qwen2vl_ocr_recognize_owned(engine, image.rgb.data(), image.w, image.h, 3, r), "scalar inference failed");
    return r;
}

Request submit(const Batch & batch, const Image & image, const char * prompt, int limit) {
    Request r(crispembed_paddle_submit(batch.get(), image.rgb.data(), image.w, image.h, 3, prompt, limit),
              crispembed_paddle_request_free);
    require(bool(r), "submission failed");
    return r;
}

void drain(const Batch & batch) {
    for (int i = 0; i < 128; ++i) {
        const int ret = crispembed_paddle_step(batch.get());
        require(ret >= 0, "driver error");
        if (ret == 0) return;
    }
    throw std::runtime_error("batch did not drain within token budget");
}

void check_cancelled(const Request & r) {
    int n = -1;
    require(crispembed_paddle_poll(r.get()) == CRISPEMBED_PADDLE_CANCELLED && !crispembed_paddle_text(r.get()) &&
                !crispembed_paddle_text_size(r.get()) && !crispembed_paddle_tokens(r.get(), &n) && n == 0 &&
                !crispembed_paddle_confidences(r.get(), &n) && n == 0 &&
                crispembed_paddle_terminal_token(r.get()) == -1,
            "cancelled request leaked output");
}

float compare(const Request & r, const Result & ref) {
    auto h = r.get();
    require(crispembed_paddle_poll(h) == (ref.eos ? CRISPEMBED_PADDLE_EOS : CRISPEMBED_PADDLE_LIMIT),
            "terminal status differs");
    require(crispembed_paddle_terminal_token(h) == (ref.eos ? 2 : -1), "terminal token differs");
    int n = 0;
    auto ids = crispembed_paddle_tokens(h, &n);
    require(ids && n > 0 && size_t(n) == ref.completion_ids.size(), "token count differs");
    for (int i = 0; i < n; ++i) {
        if (ids[i] != ref.completion_ids[i]) {
            std::fprintf(stderr, "first token mismatch at %d: scalar=%d batch=%d\n", i, ref.completion_ids[i], ids[i]);
            throw std::runtime_error("greedy token mismatch");
        }
    }
    require((ids[n - 1] == 2) == ref.eos, "EOS status unsupported by sampled ID");
    auto text = crispembed_paddle_text(h);
    require(text && std::string(text, crispembed_paddle_text_size(h)) == ref.text, "decoded text differs");
    int count = 0;
    auto scores = crispembed_paddle_confidences(h, &count);
    require(scores && count == n && size_t(count) == ref.confidences.size(), "confidence count differs");
    float err = 0;
    for (int i = 0; i < count; ++i) {
        require(std::isfinite(ref.confidences[i]) && scores[i] >= 0 && scores[i] <= 1, "invalid confidence");
        err = std::max(err, std::abs(scores[i] - ref.confidences[i]));
    }
    std::fprintf(stderr, "matched %d IDs, terminal=%d, confidence max_abs=%g\n", n, crispembed_paddle_terminal_token(h),
                 err);
    require(err <= 0.002f, "confidence outside absolute tolerance of 0.002");
    return err;
}

void run(const char * model, int threads, bool require_gpu) {
    Image fox("tests/regression/images/fox.png"), formula("tests/regression/images/formula_quadratic.png");
    Scalar scalar(qwen2vl_ocr_init(model, threads), qwen2vl_ocr_free);
    require(bool(scalar), "scalar model init failed");
    auto text = serial(scalar.get(), fox, "OCR:", 64);
    auto math = serial(scalar.get(), formula, "Formula Recognition:", 64);
    scalar.reset(); // Fit both paths into a single model's memory budget.
    // Ground truth from tests/results/paddleocr-vl/1.8/hosted-parity.json.
    require(text.eos && !text.capped && text.completion_ids.size() == 17 &&
                text.text == "The quick brown fox jumps over the lazy dog. 12345",
            "unexpected scalar text fixture");
    require(math.eos && !math.capped && math.completion_ids.size() == 23 &&
                math.text == R"(\[x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}\])",
            "unexpected scalar formula fixture");

    Batch batch(crispembed_paddle_batch_init(model, threads, 2), crispembed_paddle_batch_free);
    require(bool(batch), "batch model init failed (enable CRISPEMBED_PADDLE_BATCH=1)");
    const auto * name = crispembed_paddle_batch_backend(batch.get());
    require(name && *name, "missing backend identity");
    std::fprintf(stderr, "backend=%s\n", name);
    auto a = submit(batch, fox, "OCR:", 17); // EOS at the cap takes precedence.
    // Mirror the same image geometry and prompt length to exercise packed
    // vision/prefill. A different-resolution formula then takes over this slot.
    Image other = fox;
    other.rgb.front() ^= 1;
    auto cancelled = submit(batch, other, "OCR:", 64);
    require(crispembed_paddle_step(batch.get()) > 0, "first batch step failed");
    const auto before = crispembed_paddle_batch_stats(batch.get());
    require(before.peak_prefill_width == 2, "initial pair never shared prefill");
    require(before.peak_width == 2 && before.shared_steps > 0, "initial pair never shared a graph");
    require(crispembed_paddle_cancel(cancelled.get()) == 1, "active cancellation failed");
    auto b = submit(batch, formula, "Formula Recognition:", 64);
    drain(batch);
    check_cancelled(cancelled);
    const auto after = crispembed_paddle_batch_stats(batch.get());
    require(after.shared_steps > before.shared_steps && after.decoded_tokens > after.decode_steps,
            "replacement request did not share a graph with the survivor");
    require(!require_gpu || after.gpu_projection_steps > 0, "no shared GPU projection step observed");
    require(!crispembed_paddle_cancel(a.get()), "completed request could still be cancelled");
    auto capped = submit(batch, fox, "OCR:", 1);
    drain(batch);
    Result first = text;
    first.eos = false;
    first.capped = true;
    first.text = "The";
    first.completion_ids.resize(1);
    first.confidences.resize(1);
    auto queued = submit(batch, fox, "OCR:", 64);
    batch.reset();
    check_cancelled(queued);
    // Compare after further slot reuse and batch teardown.
    const float err = std::max({ compare(a, text), compare(b, math), compare(capped, first) });
    std::printf("{\"peak_width\":%d,\"peak_prefill_width\":%d,\"decode_steps\":%llu,"
                "\"shared_steps\":%llu,\"decoded_tokens\":%llu,"
                "\"gpu_projection_steps\":%llu,\"confidence_max_abs\":%.9g,\"eos\":2,\"capped\":1,\"cancelled\":2}\n",
                after.peak_width, after.peak_prefill_width, (unsigned long long)after.decode_steps,
                (unsigned long long)after.shared_steps, (unsigned long long)after.decoded_tokens,
                (unsigned long long)after.gpu_projection_steps, err);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 4 || (argc == 4 && std::string(argv[3]) != "--require-gpu")) {
        std::fprintf(stderr, "usage: test-paddle-batch-live MODEL [THREADS [--require-gpu]]\n");
        return 2;
    }
    try {
        const int threads = argc >= 3 ? std::stoi(argv[2]) : 4;
        require(threads > 0, "invalid thread count");
        run(argv[1], threads, argc == 4);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Paddle live gate failed: %s\n", e.what());
        core_util::clean_exit(1);
    }
    core_util::clean_exit(0);
}
