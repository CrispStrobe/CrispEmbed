// Real PaddleOCR-VL-1.8 scalar vs continuous-batch test. Run from the repository root:
// CRISPEMBED_PADDLE_BATCH=1 build/test-paddle-batch-live model.gguf 4 [--require-gpu]
// Compare captures with tools/paddle_batch_validate.py --cpu cpu.json [--gpu gpu.json].
#include "core/clean_exit.h"
#include "core/json.h"
#include "core/sha256.h"
#include "paddle_batch.h"
#include "paddle_placement_json.h"
#include "qwen2vl_ocr.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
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
        require(ref.confidences[i] >= 0 && ref.confidences[i] <= 1 && scores[i] >= 0 && scores[i] <= 1,
                "invalid confidence");
        err = std::max(err, std::abs(scores[i] - ref.confidences[i]));
    }
    std::fprintf(stderr, "matched %d IDs, terminal=%d, confidence max_abs=%g\n", n, crispembed_paddle_terminal_token(h),
                 err);
    require(err <= 0.002f, "confidence outside absolute tolerance of 0.002");
    return err;
}

template <typename T> void values(const T * data, int count) {
    std::cout << '[';
    for (int i = 0; i < count; ++i) std::cout << (i ? "," : "") << data[i];
    std::cout << ']';
}

void output(const std::string & text, const int32_t * ids, const float * scores, int count, int terminal) {
    std::cout << "{\"text\":\"" << core_json::json_escape_strict(text) << "\",\"terminal_token\":" << terminal
              << ",\"token_ids\":";
    values(ids, count);
    std::cout << ",\"confidences\":";
    values(scores, count);
    std::cout << '}';
}

void capture(const char * id, const Image & image, const char * prompt, const Result & ref, const Request & req) {
    std::cout << "\"" << id << "\":{\"rgb_sha256\":\"" << core_sha256::bytes(image.rgb.data(), image.rgb.size())
              << "\",\"width\":" << image.w << ",\"height\":" << image.h << ",\"prompt\":\""
              << core_json::json_escape_strict(prompt) << "\",\"max_tokens\":" << ref.max_tokens << ",\"scalar\":";
    output(ref.text, ref.completion_ids.data(), ref.confidences.data(), int(ref.completion_ids.size()),
           ref.eos ? ref.completion_ids.back() : -1);
    std::cout << ",\"continuous\":";
    int count = 0;
    auto ids = crispembed_paddle_tokens(req.get(), &count);
    output(std::string(crispembed_paddle_text(req.get()), crispembed_paddle_text_size(req.get())), ids,
           crispembed_paddle_confidences(req.get(), nullptr), count, crispembed_paddle_terminal_token(req.get()));
    std::cout << '}';
}

void check_gpu(const crispembed_paddle_placement_v1 & p) {
    require(p.shared_vision_steps && p.gpu_vision_projection_steps == p.shared_vision_steps &&
                p.gpu_vision_attention_steps == p.shared_vision_steps,
            "incomplete packed GPU vision placement");
    require(p.shared_prefill_steps && p.gpu_prefill_projection_steps == p.shared_prefill_steps &&
                p.gpu_prefill_attention_steps == p.shared_prefill_steps &&
                p.gpu_prefill_kv_steps == p.shared_prefill_steps,
            "incomplete packed GPU prefill placement");
    require(p.shared_decode_steps && p.gpu_decode_projection_steps == p.shared_decode_steps &&
                p.gpu_decode_attention_steps == p.shared_decode_steps && p.gpu_decode_kv_steps == p.shared_decode_steps,
            "incomplete shared GPU decoder placement");
}

void run(const char * model, int threads, bool require_gpu) {
    auto sha = core_sha256::file(model);
    require(!sha.empty(), "unreadable model");
    Image fox("tests/regression/images/fox.png"), formula("tests/regression/images/formula_quadratic.png");
    Scalar scalar(qwen2vl_ocr_init(model, threads), qwen2vl_ocr_free);
    require(bool(scalar), "scalar model init failed");
    auto text = serial(scalar.get(), fox, "OCR:", 17);
    auto math = serial(scalar.get(), formula, "Formula Recognition:", 64);
    auto first = serial(scalar.get(), fox, "OCR:", 1);
    scalar.reset(); // Fit both paths into a single model's memory budget.
    // Ground truth from tests/results/paddleocr-vl/1.8/hosted-parity.json.
    require(text.eos && !text.capped && text.completion_ids.size() == 17 &&
                text.text == "The quick brown fox jumps over the lazy dog. 12345",
            "unexpected scalar text fixture");
    require(math.eos && !math.capped && math.completion_ids.size() == 23 &&
                math.text == R"(\[x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}\])",
            "unexpected scalar formula fixture");

    require(!first.eos && first.capped && first.text == "The" && first.completion_ids.size() == 1,
            "unexpected scalar token limit");

    Batch batch(crispembed_paddle_batch_init(model, threads, 2), crispembed_paddle_batch_free);
    require(bool(batch), "batch model init failed (enable CRISPEMBED_PADDLE_BATCH=1)");
    const auto * name = crispembed_paddle_batch_backend(batch.get());
    require(name && *name, "missing backend identity");
    std::fprintf(stderr, "backend=%s\n", name);
    const std::string backend(name);
    const auto * description = crispembed_paddle_batch_device_description(batch.get());
    require(description && *description, "missing device description");
    const std::string device(description);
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
    require(!crispembed_paddle_cancel(a.get()), "completed request could still be cancelled");
    auto capped = submit(batch, fox, "OCR:", 1);
    drain(batch);
    const auto stats = crispembed_paddle_batch_stats(batch.get());
    const auto placement = crispembed_paddle_batch_placement_v1(batch.get());
    const auto placement_json = paddle_placement_json(batch.get());
    auto queued = submit(batch, fox, "OCR:", 64);
    batch.reset();
    check_cancelled(queued);
    // Compare after further slot reuse and batch teardown.
    const float err = std::max({ compare(a, text), compare(b, math), compare(capped, first) });
    std::cout << std::setprecision(9) << "{\"schema\":\"crispembed.paddle_batch.v1\",\"model_sha256\":\"" << sha
              << "\",\"backend\":\"" << core_json::json_escape_strict(backend) << "\",\"device_description\":\""
              << core_json::json_escape_strict(device) << "\",\"threads\":" << threads
              << ",\"peak_width\":" << stats.peak_width << ",\"peak_prefill_width\":" << stats.peak_prefill_width
              << ",\"decode_steps\":" << stats.decode_steps << ",\"shared_steps\":" << stats.shared_steps
              << ",\"decoded_tokens\":" << stats.decoded_tokens
              << ",\"gpu_projection_steps\":" << stats.gpu_projection_steps << ",\"confidence_max_abs\":" << err
              << ",\"eos\":2,\"capped\":1,\"cancelled\":2"
              << ",\"cancelled_rgb_sha256\":\"" << core_sha256::bytes(other.rgb.data(), other.rgb.size())
              << "\",\"placement\":" << placement_json << ",\"cases\":{";
    capture("fox", fox, "OCR:", text, a);
    std::cout << ',';
    capture("formula", formula, "Formula Recognition:", math, b);
    std::cout << ',';
    capture("limit", fox, "OCR:", first, capped);
    std::cout << "}}" << std::endl;
    require(bool(std::cout), "capture output failed");
    require(placement.shared_vision_steps == 1 && placement.shared_prefill_steps == 1 &&
                placement.shared_decode_steps == stats.shared_steps &&
                placement.gpu_decode_projection_steps == stats.gpu_projection_steps,
            "inconsistent shared graph accounting");
    if (require_gpu) check_gpu(placement);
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
