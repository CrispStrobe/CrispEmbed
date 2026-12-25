// SPDX-License-Identifier: MIT
//
// Model-free, network-free contract for LOAD-time licence acceptance
// (src/core/license_gate.h, crispembed_accept_model_license):
//
//   1. the decision rule: API consent and the per-licence acknowledgement
//      variables accept; download acceptance (CRISPEMBED_ACCEPT_LICENSE,
//      exact or blanket) does not
//   2. crispembed_accept_model_license refuses NULL / "" / "all" / "*"
//   3. every restricted engine reachable through crispembed_ocr_model_init
//      (PosFormer, Transcoda, GOT-OCR2, OXR, TeleOCR) refuses a synthetic
//      GGUF without acceptance and names the licence; with acceptance the
//      licence gate passes (the empty file then fails for its own reasons)
//   4. an OCR pipeline TeleOCR stage reports the refusal through
//      crispembed_ocr_pipeline_last_error, and no longer once accepted
//   5. embedders/rerankers (crispembed_init) and GLiNER (crispembed_ner_init)
//      take the licence from the registry file name or general.license, warn
//      by default and refuse under CRISPEMBED_ENFORCE_LICENSE_GATE=1, with the
//      same acceptance rule (download acceptance never counts)
//
// The synthetic GGUFs carry only metadata, so nothing is downloaded or run.
#include "crispembed.h"
#include "core/clean_exit.h"
#include "core/license_gate.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {
int checks = 0;
void check(bool ok, const char * label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        core_util::clean_exit(1);
    }
}
void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}
const char * kLicenceEnvs[] = { "CRISPEMBED_ACCEPT_LICENSE",
                                "CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE",
                                "CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE",
                                "CRISPEMBED_ACCEPT_LFM_LICENSE",
                                "CRISPEMBED_ACCEPT_OXR_LICENSE",
                                "CRISPEMBED_ACCEPT_OPENRAIL_M_LICENSE",
                                "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE" };
void clear_acceptance() {
    for (const char * name : kLicenceEnvs) set_env(name, nullptr);
    crispembed_reset_model_license_acceptance();
}

// Minimal GGUF v3 with string / uint32 metadata and no tensors.
void put_u32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((char)((v >> (8 * i)) & 0xff));
}
void put_u64(std::string & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((char)((v >> (8 * i)) & 0xff));
}
void put_str(std::string & out, const std::string & s) {
    put_u64(out, s.size());
    out += s;
}
struct kv {
    std::string key;
    bool is_string;
    std::string s;
    uint32_t u;
};
std::string write_gguf(const std::filesystem::path & path, const std::vector<kv> & kvs) {
    std::string out = "GGUF";
    put_u32(out, 3);
    put_u64(out, 0);
    put_u64(out, kvs.size());
    for (const auto & e : kvs) {
        put_str(out, e.key);
        put_u32(out, e.is_string ? 8u : 4u); // GGUF_TYPE_STRING / GGUF_TYPE_UINT32
        if (e.is_string)
            put_str(out, e.s);
        else
            put_u32(out, e.u);
    }
    while (out.size() % 32) out.push_back('\0');
    std::ofstream(path, std::ios::binary).write(out.data(), (std::streamsize)out.size());
    return path.string();
}
kv str_kv(const char * key, const char * value) {
    return { key, true, value, 0 };
}
kv u32_kv(const char * key, uint32_t value) {
    return { key, false, "", value };
}

bool refusal_names(const char * spdx) {
    const char * r = crispembed_model_license_last_refusal();
    return r && std::strstr(r, "restricted licence") && std::strstr(r, spdx);
}
} // namespace

static int crispembed_test_main(int, char **) {
    clear_acceptance();
    set_env("CRISPEMBED_OFFLINE", "1");

    // 1. Decision rule.
    check(!core_license::load_accepted("qwen-research"), "1: nothing accepted by default");
    check(!core_license::load_accepted(""), "1: empty tag never accepted");
    check(!core_license::load_accepted(nullptr), "1: NULL tag never accepted");
    set_env("CRISPEMBED_ACCEPT_LICENSE", "qwen-research");
    check(!core_license::load_accepted("qwen-research"), "1: download acceptance (exact tag) is not a load ack");
    set_env("CRISPEMBED_ACCEPT_LICENSE", "all");
    check(!core_license::load_accepted("oxr"), "1: download acceptance (all) is not a load ack");
    set_env("CRISPEMBED_ACCEPT_LICENSE", "*");
    check(!core_license::load_accepted("cc-by-nc-4.0"), "1: download acceptance (*) is not a load ack");
    set_env("CRISPEMBED_ACCEPT_LICENSE", nullptr);
    const std::pair<const char *, const char *> legacy[] = {
        { "qwen-research", "CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE" },
        { "tongyi-qianwen-research", "CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE" },
        { "lfm1.0", "CRISPEMBED_ACCEPT_LFM_LICENSE" },
        { "oxr", "CRISPEMBED_ACCEPT_OXR_LICENSE" },
        { "openrail-m", "CRISPEMBED_ACCEPT_OPENRAIL_M_LICENSE" },
        { "cc-by-nc-4.0", "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE" },
        { "cc-by-nc-sa-3.0", "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE" },
    };
    for (const auto & l : legacy) {
        check(!core_license::load_accepted(l.first), "1: legacy tag refused before its variable");
        set_env(l.second, "0");
        check(!core_license::load_accepted(l.first), "1: legacy variable =0 stays off");
        set_env(l.second, "1");
        check(core_license::load_accepted(l.first), "1: legacy variable accepts its licence");
        check(crispembed_model_license_load_accepted(l.first) == 1, "1: C API reports legacy acceptance");
        set_env(l.second, nullptr);
    }
    set_env("CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE", "1");
    check(!core_license::load_accepted("oxr"), "1: one legacy variable does not accept another licence");
    set_env("CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE", nullptr);

    // 2. API consent.
    check(crispembed_accept_model_license(nullptr) == 0, "2: NULL refused");
    check(crispembed_accept_model_license("") == 0, "2: empty refused");
    check(crispembed_accept_model_license("all") == 0, "2: all refused");
    check(crispembed_accept_model_license("*") == 0, "2: * refused");
    check(crispembed_model_license_load_accepted("oxr") == 0, "2: blanket attempts accepted nothing");
    check(crispembed_accept_model_license("oxr") == 1, "2: exact tag recorded");
    check(crispembed_model_license_load_accepted("oxr") == 1, "2: recorded tag accepted");
    check(crispembed_model_license_load_accepted("qwen-research") == 0, "2: only that tag");
    crispembed_reset_model_license_acceptance();
    check(crispembed_model_license_load_accepted("oxr") == 0, "2: reset withdraws consent");

    // 3. Direct loads through the unified OCR entry point.
    const auto dir = std::filesystem::temp_directory_path() / "crispembed-license-load-gate-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    set_env("CRISPEMBED_TELEOCR", "1");
    set_env("CRISPEMBED_OXR", "1");
    struct engine_case {
        const char * label;
        const char * spdx;
        std::vector<kv> meta;
    };
    const engine_case cases[] = {
        { "posformer", "cc-by-nc-sa-3.0", { str_kv("general.architecture", "posformer") } },
        { "transcoda", "cc-by-nc-4.0", { str_kv("general.architecture", "transcoda_ocr") } },
        { "got-ocr2", "tongyi-qianwen-research", { str_kv("general.architecture", "got_ocr") } },
        { "oxr", "oxr", { str_kv("general.architecture", "oxr") } },
        { "teleocr",
          "qwen-research",
          { str_kv("general.architecture", "teleocr"), u32_kv("teleocr.gguf_version", 1) } },
    };
    for (const auto & c : cases) {
        const std::string path = write_gguf(dir / (std::string(c.label) + ".gguf"), c.meta);
        clear_acceptance();
        void * ctx = crispembed_ocr_model_init(path.c_str(), 1);
        std::fprintf(stderr, "[%s without acceptance] refusal: %s\n", c.label, crispembed_model_license_last_refusal());
        check(ctx == nullptr, "3: restricted engine refuses without acceptance");
        check(refusal_names(c.spdx), "3: refusal names the licence tag");
        if (ctx) crispembed_ocr_model_free(ctx);

        check(crispembed_accept_model_license(c.spdx) == 1, "3: accept the engine's licence");
        ctx = crispembed_ocr_model_init(path.c_str(), 1);
        // The metadata-only file cannot load, but the licence is no longer the reason.
        check(std::strlen(crispembed_model_license_last_refusal()) == 0, "3: accepted licence is not refused");
        if (ctx) crispembed_ocr_model_free(ctx);

        clear_acceptance();
        set_env("CRISPEMBED_ACCEPT_LICENSE", "all");
        ctx = crispembed_ocr_model_init(path.c_str(), 1);
        check(ctx == nullptr && refusal_names(c.spdx), "3: download acceptance does not unlock the load");
        if (ctx) crispembed_ocr_model_free(ctx);
        set_env("CRISPEMBED_ACCEPT_LICENSE", nullptr);

        const char * ack = core_license::legacy_load_env(c.spdx);
        check(ack != nullptr, "3: the licence has an acknowledgement variable");
        if (ack) {
            set_env(ack, "1");
            ctx = crispembed_ocr_model_init(path.c_str(), 1);
            check(std::strlen(crispembed_model_license_last_refusal()) == 0,
                  "3: env-acknowledged licence is not refused");
            if (ctx) crispembed_ocr_model_free(ctx);
            set_env(ack, nullptr);
        }
    }

    // 4. TeleOCR pipeline stage: the stage reports the licence.
    {
        const std::string model = (dir / "teleocr.gguf").string();
        const std::string image = (dir / "page.ppm").string();
        {
            std::string ppm = "P6\n8 8\n255\n";
            ppm.append(8 * 8 * 3, (char)0xff);
            std::ofstream(image, std::ios::binary).write(ppm.data(), (std::streamsize)ppm.size());
        }
        crispembed_ocr_stage stage;
        std::memset(&stage, 0, sizeof(stage));
        stage.engine = CRISPEMBED_OCR_ENGINE_TELEOCR;
        stage.model_a = model.c_str();
        stage.cleanup = crispembed_scan_cleanup_defaults();
        stage.min_chars = 1;

        clear_acceptance();
        void * pipe =
            crispembed_ocr_pipeline_init_stages(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &stage, 1, 1);
        check(pipe != nullptr, "4: pipeline builds (models load lazily)");
        int n = 0;
        const char * text = nullptr;
        float conf = 0;
        crispembed_ocr_pipeline_run(pipe, image.c_str(), &n, &text, &conf);
        const char * error = crispembed_ocr_pipeline_last_error(pipe);
        std::fprintf(stderr, "[teleocr stage without acceptance] last_error: %s\n", error);
        check(text == nullptr, "4: refused stage produces no text");
        check(std::strstr(error, "restricted licence") && std::strstr(error, "qwen-research"),
              "4: pipeline error names the qwen-research licence");

        check(crispembed_accept_model_license("qwen-research") == 1, "4: accept qwen-research");
        crispembed_ocr_pipeline_run(pipe, image.c_str(), &n, &text, &conf);
        error = crispembed_ocr_pipeline_last_error(pipe);
        std::fprintf(stderr, "[teleocr stage with acceptance] last_error: %s\n", error);
        check(!std::strstr(error, "restricted licence"), "4: accepted stage is not refused for its licence");
        crispembed_ocr_pipeline_free(pipe);
    }

    // 5. Embedders, rerankers and GLiNER (crispembed_init, crispembed_ner_init).
    //    The licence comes from the registry file name, else general.license.
    //    Acceptance is the load rule above. Unacknowledged loads warn and
    //    continue; CRISPEMBED_ENFORCE_LICENSE_GATE=1 refuses them.
    {
        const auto other = dir / "elsewhere";
        std::filesystem::create_directories(other);
        auto not_refused = []() { return std::strlen(crispembed_model_license_last_refusal()) == 0; };
        auto embed = [](const std::string & path) {
            crispembed_context * c = crispembed_init(path.c_str(), 1);
            if (c) crispembed_free(c);
        };
        const std::vector<kv> bert = { str_kv("general.architecture", "bert") };
        // jina-v5-nano is cc-by-nc-4.0 in the registry; this copy is outside any cache.
        const std::string jina = write_gguf(other / "jina-v5-nano-q4_k-imatrix.gguf", bert);

        // Warn-only (default): no refusal is recorded, loading goes on.
        clear_acceptance();
        set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", nullptr);
        embed(jina);
        check(not_refused(), "5: default mode warns instead of refusing");

        set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", "1");
        check(crispembed_init(jina.c_str(), 1) == nullptr, "5: enforced: restricted embedder refused");
        std::fprintf(stderr, "[jina-v5-nano enforced] refusal: %s\n", crispembed_model_license_last_refusal());
        check(refusal_names("cc-by-nc-4.0"), "5: refusal names the registry licence");
        check(std::strstr(crispembed_model_license_last_refusal(), "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE") != nullptr,
              "5: refusal names the per-licence variable");
        set_env("CRISPEMBED_ACCEPT_LICENSE", "cc-by-nc-4.0");
        embed(jina);
        check(refusal_names("cc-by-nc-4.0"), "5: download acceptance (exact) does not admit the load");
        set_env("CRISPEMBED_ACCEPT_LICENSE", "all");
        embed(jina);
        check(refusal_names("cc-by-nc-4.0"), "5: download acceptance (all) does not admit the load");
        set_env("CRISPEMBED_ACCEPT_LICENSE", nullptr);
        check(crispembed_accept_model_license("cc-by-nc-4.0") == 1, "5: accept cc-by-nc-4.0");
        embed(jina);
        check(not_refused(), "5: API-accepted embedder is not refused");
        clear_acceptance();
        set_env("CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE", "1");
        embed(jina);
        check(not_refused(), "5: per-licence variable admits the embedder");
        clear_acceptance();

        // Not in the registry: the GGUF's own licence decides.
        const std::string gemma =
            write_gguf(other / "my-gemma-embed.gguf",
                       { str_kv("general.architecture", "gemma-embedding"), str_kv("general.license", "Gemma") });
        embed(gemma);
        check(refusal_names("gemma"), "5: general.license gemma is checked");
        const std::string vague = write_gguf(
            other / "my-model.gguf", { str_kv("general.architecture", "bert"), str_kv("general.license", "other") });
        embed(vague);
        check(not_refused(), "5: general.license other is not checked");
        // The registry is authoritative for its own file names.
        const std::string minilm =
            write_gguf(other / "all-MiniLM-L6-v2-q8_0.gguf",
                       { str_kv("general.architecture", "bert"), str_kv("general.license", "cc-by-nc-4.0") });
        embed(minilm);
        check(not_refused(), "5: permissive registry file is not checked by its metadata");

        // GLiNER (gliner-lfm, lfm1.0) through crispembed_ner_init.
        const std::string gliner =
            write_gguf(other / "gliner-lfm-q8_0.gguf", { str_kv("general.architecture", "gliner") });
        check(crispembed_ner_init(gliner.c_str(), 1) == nullptr, "5: enforced: restricted GLiNER refused");
        check(refusal_names("lfm1.0"), "5: GLiNER refusal names lfm1.0");
        set_env("CRISPEMBED_ACCEPT_LFM_LICENSE", "1");
        void * ner = crispembed_ner_init(gliner.c_str(), 1);
        check(not_refused(), "5: LFM acknowledgement admits GLiNER");
        if (ner) crispembed_ner_free(ner);
        clear_acceptance();
        set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", nullptr);
        ner = crispembed_ner_init(gliner.c_str(), 1);
        check(not_refused(), "5: default mode warns for GLiNER too");
        if (ner) crispembed_ner_free(ner);
    }

    // 6. HMER, BTTR and Surya warn as those of 5 do, whatever the file is called.
    {
        const std::string any = write_gguf(dir / "any.gguf", { str_kv("general.architecture", "none") });
        const struct {
            const char * name;
            void * (*init)(const char *, int);
            const char * tag;
        } engines[] = {
            { "hmer", crispembed_hmer_ocr_init, "cc-by-nc-sa-3.0" },
            { "bttr", crispembed_bttr_ocr_init, "cc-by-nc-sa-3.0" },
            { "surya", crispembed_text_det_init, "openrail-m" },
        };
        for (const auto & e : engines) {
            clear_acceptance();
            set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", nullptr);
            e.init(any.c_str(), 1);
            check(std::strlen(crispembed_model_license_last_refusal()) == 0, "6: default mode warns only");
            set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", "1");
            check(e.init(any.c_str(), 1) == nullptr && refusal_names(e.tag), "6: enforced: refused with its licence");
            check(crispembed_accept_model_license(e.tag) == 1, "6: accept");
            e.init(any.c_str(), 1);
            check(std::strlen(crispembed_model_license_last_refusal()) == 0, "6: accepted licence is not refused");
        }
        clear_acceptance();
        set_env("CRISPEMBED_ENFORCE_LICENSE_GATE", nullptr);
    }

    // The ABI probe agrees with this translation unit's view of the struct.
    {
        size_t offsets[22] = {};
        check(crispembed_ocr_stage_abi(offsets, 22) == sizeof(crispembed_ocr_stage), "abi: sizeof matches");
        check(offsets[4] == offsetof(crispembed_ocr_stage, model_c), "abi: model_c offset");
        check(offsets[21] == offsetof(crispembed_ocr_stage, page_segmentation), "abi: last member offset");
    }

    clear_acceptance();
    set_env("CRISPEMBED_TELEOCR", nullptr);
    set_env("CRISPEMBED_OXR", nullptr);
    std::filesystem::remove_all(dir);
    std::printf("license load gate: %d checks passed\n", checks);
    return 0;
}

int main(int argc, char ** argv) {
    core_util::clean_exit(crispembed_test_main(argc, argv));
}
