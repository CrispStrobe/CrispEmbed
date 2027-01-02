# Model licences, provenance and use

[Project overview](../../README.md) · [Guide index](README.md)

## Model licenses

Converting a checkpoint to GGUF **does not relicense it** — each downloaded model
is governed by its **upstream** license. Check the **License** column in
`--list-models` (or the upstream model card) before commercial use.

| License class | Examples | What you can do |
|---|---|---|
| **Permissive** (Apache-2.0 / MIT / CC-BY-4.0) | most BERT/XLM-R/MPNet, BGE, E5, Granite, MXBai, Nomic, Qwen3, Harrier, GTE-v1.5, SMT, TrOMR, Flova, LiLT | commercial use OK with normal attribution |
| **CC BY-NC 4.0** (non-commercial) | `jina-v5-*`, `jina-reranker-v2`, `jina-ocr-v1`, Transcoda | research/eval only; commercial needs a vendor license |
| **CC BY-NC-SA 3.0** | PosFormer | non-commercial, share alike |
| **LFM Open License v1.0** | `lfm2-embed*`, `lfm2-colbert`, `gliner-lfm` | free under $10M annual revenue |
| **Gemma Terms** | `embeddinggemma-300m` | commercial OK, subject to Google's Prohibited Use Policy |
| **Research-only** | `got-ocr2*`, `teleocr-*`, `nanonets-ocr-s`, `qwen2vl-3b` (see the table below) | non-commercial; engine gates require an explicit acknowledgement |
| **Other restricted** | Surya weights (modified OpenRAIL-M; revenue/funding and use restrictions), Texo (AGPL) | see the model card and [current Marker/Surya audit](../../docs/marker-license.md) |

Restricted entries are flagged with `*` in `--list-models` and require explicit
consent to auto-download (interactive prompt, `--accept-license <spdx>`, or
`CRISPEMBED_ACCEPT_LICENSE`). `--accept-license` acknowledges the caller accepts
upstream terms — it does not grant rights you don't otherwise have. Audit the
whole registry with `python tests/check_registry_licenses.py`.

Apps that ask their own user for consent per model use the per-call C API
instead of the process-wide variable:

| Function | Purpose |
|---|---|
| `crispembed_model_license_info(name, &name, &spdx, &card_url, &display)` | Licence tag, model card URL and description of the entry `name` resolves to; returns `1` when a download needs acceptance, `0` when permissive, `-1` when unknown |
| `crispembed_resolve_model_accepting(name, auto_download, spdx)` | Resolve/download, accepting exactly `spdx` for this call only; `all`, `*` and empty are refused, a model under a different licence is refused, nothing is stored, never prompts |

Rust: `CrispEmbed::model_license_info(name)` / `CrispEmbed::resolve_model_accepting(name, auto_download, spdx)`;
Python: `CrispEmbed.model_license_info(name)` / `CrispEmbed.resolve_model_accepting(...)`;
Dart: `CrispEmbed.modelLicenseInfo(name)` / `CrispEmbed.resolveModelAccepting(...)`.

**Loading is gated too, for restricted OCR engines.** Whatever the file's
origin (registry, cache, local path, pipeline stage, CLI), these engines refuse
to load their weights until the licence is accepted: TeleOCR and Qwen2.5-VL-3B
derivatives (`qwen-research`), GOT-OCR2 (`tongyi-qianwen-research`), LFM2-VL
(`lfm1.0`), OXR-1.0 OCR / D-FINE layout / document route (`oxr`), Jina OCR v1
and Transcoda (`cc-by-nc-4.0`), PosFormer (`cc-by-nc-sa-3.0`). Acceptance is
one rule keyed on the same tag: `crispembed_accept_model_license(spdx)` (the
app's consent for this process; Rust `accept_model_license`, Python
`CrispEmbed.accept_model_license`), or the per-licence acknowledgement
variables (`CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1`, `_TONGYI_QIANWEN_`,
`_LFM_`, `_OXR_`, `_CC_BY_NC_LICENSE=1`). Download acceptance
(`--accept-license`, `CRISPEMBED_ACCEPT_LICENSE`) does not cover loading. A refused OCR pipeline stage reports the
licence through `crispembed_ocr_pipeline_last_error`;
`crispembed_model_license_last_refusal()` returns the last refusal on the
calling thread. Engine feature gates (`CRISPEMBED_TELEOCR=1`, `CRISPEMBED_OXR=1`,
...) still apply separately.

**Restricted embedders, rerankers, GLiNER models, HMER, BTTR and Surya detection
warn at load, for now.**
`crispembed_init` and `crispembed_ner_init` serve permissive and restricted
weights alike, so they take the licence from the registry entry matching the
file name, or else from the file's own `general.license` (for example
`jina-v5-*` and `cc-by-nc-*` rerankers, EmbeddingGemma's `gemma`, the LFM2
embedders and `gliner-lfm` under `lfm1.0`). HMER and BTTR are always
`cc-by-nc-sa-3.0`, and Surya detection `openrail-m`
(`CRISPEMBED_ACCEPT_OPENRAIL_M_LICENSE=1`). The acceptance rule is the one
above; download acceptance does not count. In this release an unacknowledged
load prints one warning per licence and continues. A later release will refuse
it; set `CRISPEMBED_ENFORCE_LICENSE_GATE=1` to refuse it now. Applications
that ask for consent themselves should call `crispembed_accept_model_license`
with the tag once the user agrees. `gemma` has no per-licence variable, so the
API call is its only acknowledgement.

**Check the base model, not just the fine-tune's tag.** A fine-tune cannot
relicense what it was built on, and the declared tag is sometimes the author's
optimism. The live trap in this family: **Qwen2.5-VL-3B-Instruct is
`qwen-research`** (research-only), while Qwen2.5-VL-7B and Qwen2-VL-2B are
Apache-2.0. So a "Qwen2.5-VL fine-tune" tagged Apache-2.0 is worth checking
before commercial use — we verified `german-ocr-3.1` from its tensor shapes
(hidden 1536, 28 layers ⇒ Qwen2-VL-2B, Apache-2.0) rather than trusting its
card, which credits a nonexistent "Qwen3.5". Note also that HF stores that
licence in the `license_name` field, not `license`, so a checker that reads only
`license` sees nothing at all.

The VLM OCR engines' upstream licences, all verified against the base chain:

| Registry model | Upstream | Base | Licence |
|---|---|---|---|
| `german-ocr-3.1` | keyvan-ai/german-ocr-3.1 | Qwen2-VL-2B-Instruct | Apache-2.0 |
| `nanonets-ocr2-1.5b` | nanonets/Nanonets-OCR2-1.5B-exp | Qwen2-VL-2B-Instruct | Apache-2.0 |
| `nanonets-ocr-s` | nanonets/Nanonets-OCR-s | Qwen2.5-VL-**3B** | Qwen Research (non-commercial) |
| `qwen2vl-3b`, `uni-mumer-qwen2.5-vl-3b`, `teleocr-*` | — | Qwen2.5-VL-3B (vision) | Qwen Research (non-commercial); engine gate `CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1` |
| `got-ocr2`, `got-ocr2-f16`, `got-ocr2-q8_0-experimental`, `got-ocr2-q8-q4k-mix-experimental`, `got-ocr2-q4_k-experimental` | stepfun-ai/GOT-OCR2_0 | Qwen1.5-0.5B (decoder) | Tongyi Qianwen Research (non-commercial, no use to improve other LLMs); gate `CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE=1` |
| `oxr-1.0-*` | OXR-1.0 | — | OXR License (attribution for online services, no competing hosted API); `--accept-license oxr` |
| `h2ovl-mississippi-800m` | h2oai/h2ovl-mississippi-800m | Danube3-500m + InternViT-300M | Apache-2.0 (+ MIT) |
| `h2ovl-mississippi-2b` | h2oai/h2ovl-mississippi-2b | Danube2-1.8b + InternViT-300M | Apache-2.0 (+ MIT) |

---

## Intended purpose & acceptable use

CrispEmbed is a **component**, not a finished AI system: it returns vectors and
text, and every decision made from them happens in your code. Its intended
purpose is retrieval, document understanding, and document preprocessing.

**[POLICY.md](../../POLICY.md)** states the intended purpose, the prohibited uses
(no scraping facial-image databases, no emotion inference, no biometric
categorisation, no social scoring), and which obligations transfer to you when
you deploy — biometric processing under GDPR Art. 9, EU AI Act Annex III for 1:N
face identification, Art. 50 transparency for generated or manipulated imagery,
and the limits of OCR accuracy. Read it before building on the face pipeline or
the super-resolution engines.

CrispEmbed ships no emotion-recognition, biometric-categorisation, age, gender,
or ethnicity model, and no scraping tooling — absent by design. That constrains
what ships, not what the code can be aimed at: CLIP and SigLIP score an image
against whatever labels you pass, so the caller supplies the classifier. See
[POLICY.md §3](../../POLICY.md).

**If you operate it, Art. 4 (AI literacy) is yours.** In force since 2 February
2025, it binds deployers as well as providers, and the open-source exemption
does not reach it. In practice it means whoever runs the thing understands that
OCR output is a reconstruction and not a copy, that a cosine similarity is not
a match decision, that face-recognition error rates vary by demographic group,
and that a restored image is a plausible completion rather than recovered
evidence. [POLICY.md §8](../../POLICY.md).

### Serving it safely

`crispembed-server` has **no authentication**, and its endpoints read images by
*server-side path* (`{"image": "/path/on/the/server"}`). Bound to loopback
(the default) that is a local tool; bound to a routable address it lets any
client read any file the process can — worst on `/face`, which turns one into a
biometric template.

```bash
# Confine every {"image": ...} read to one subtree (resolves .. and symlinks).
crispembed-server --det yunet.gguf --rec arcface.gguf \
    --image-root /srv/scans --host 0.0.0.0 --accept-biometric
```

Set `--image-root` whenever the port is not loopback-only, and put an
authenticating proxy in front of it. Starting `--rec` on a non-loopback bind
warns about exactly this.

### H2OVL and MSAC

`h2ovl-mississippi-2b` sets `use_msac` (Multi-Scale Adaptive Cropping): it was
trained on a **two-scale** tile stack — a coarse grid plus a finer grid that
divides neither of its axes, concatenated `fine[:-1] + coarse[:-1] + fine[-1:]`.
CrispEmbed implements this, so the model reads pages correctly. It matters
because the failure mode is silent: given ordinary single-scale tiles the model
loads, prefills, and returns confident nonsense rather than erroring. The 800m
sibling sets `use_msac: false` and needs none of it. Geometry is pinned by
`tests/test_msac_tiling.cpp` against the upstream algorithm.

### Provenance on image outputs (EU AI Act Art. 50(2))

Image outputs are **PNG by default** and always carry a machine-readable `iTXt`
provenance chunk naming the engine that touched the pixels — Netpbm has no
metadata container, which is why the format changed:

```bash
crispembed --esrgan-model m.gguf --esrgan in.png > out.png
python -c "from PIL import Image; print(Image.open('out.png').info['CrispEmbed'])"
# generated=true / software=CrispEmbed / engine=esrgan-sr
# digitalSourceType=.../algorithmicallyEnhanced
```

The IPTC term is `algorithmicallyEnhanced`, not `trainedAlgorithmicMedia`: the
input is a real capture we enhanced, and claiming wholly-synthetic media would
be false. `CRISPEMBED_IMAGE_FORMAT=ppm` restores the old raw Netpbm output.

**Content Credentials (C2PA)** are added when a signing identity is configured:

```bash
cmake -S . -B build -DCRISPEMBED_C2PA_FETCH=ON     # pull the c2pa-rs native lib
./scripts/make-c2pa-cert.sh                        # per-installation chain
export CRISPEMBED_C2PA_CERT=~/.config/crispembed/c2pa/cert.pem
export CRISPEMBED_C2PA_KEY=~/.config/crispembed/c2pa/key.pem
```

Full reference: [docs/provenance.md](../../docs/provenance.md).

**No signing key ships with CrispEmbed, on purpose.** A private key in a public
repo would let anyone mint manifests naming CrispEmbed for images it never
touched. A locally generated chain shows as *unverified signer* — it attests
what was done, not who did it. See [POLICY.md §5](../../POLICY.md).

### Model integrity

Auto-downloaded GGUFs are **SHA-256 pinned** against
[`examples/cli/model_hashes.h`](../../examples/cli/model_hashes.h), generated from
HuggingFace's LFS object IDs by `tools/fetch_model_hashes.py`. A payload whose
digest does not match is deleted rather than installed, non-HTTPS URLs are
refused, and an unpinned URL is refused unless you set
`CRISPEMBED_ALLOW_UNPINNED_MODEL=1`. A GGUF is a graph this process executes,
so "the download succeeded" is not an integrity statement. After adding a model
to the registry, re-run:

```bash
python tools/fetch_model_hashes.py          # refresh pins
python tools/fetch_model_hashes.py --check  # CI: fail if stale
```
