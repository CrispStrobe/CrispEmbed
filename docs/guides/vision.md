# Image and face models

[Project overview](../../README.md) · [Guide index](README.md)

## Vision & face

CLIP and SigLIP text-image cross-modal search (shared vector space), plus a full
face pipeline: YuNet (0.2 MB) / SCRFD (16 MB) detection → ArcFace / SFace /
AuraFace recognition.

```bash
./build/crispembed -m clip-text-base "a photo of a cat"
./build/crispembed -m clip-vit-base-patch16 --image photo.jpg
./build/crispembed -m nomic-embed-vision-v1.5 --image photo.jpg
./build/crispembed -m yunet --detect photo.jpg --json
```

**nomic-embed-vision-v1.5** (Apache-2.0, 92M) embeds images into the space of
`nomic-embed-text-v1.5`: search images with `"search_query: ..."` text
embeddings. Its model card applies a parameter-free LayerNorm (subtract the
mean, divide by the standard deviation) to the *text* vector before L2
normalisation for cross-modal scoring. Image embeddings match transformers at
cosine 1.000000 (F32 and F16, `tools/ci-heavy/nomic_vision.py`).

> **Face recognition is biometric processing.** A face template is
> special-category personal data (GDPR Art. 9), and searching a gallery of them
> (1:N identification) is a high-risk AI system under the EU AI Act. Loading a
> recognition model therefore requires a one-time acknowledgement —
> `--accept-biometric` on the CLI and server, `CRISPEMBED_ACCEPT_BIOMETRIC=1` in
> any process, or `crispembed_accept_biometric_use()` and its Python / Rust /
> Dart equivalents. The check sits in `crispembed_face_init()`, so it holds for
> the bindings too, not just the CLI; detection alone is not gated.
> CrispEmbed provides **no gallery, enrolment, index or 1:N search**
> primitive, and prints cosine similarity without a match/no-match verdict —
> thresholds must be calibrated and documented per deployment.
>
> On the server the acknowledgement is made **once per process**, and there is
> no authentication: every client that can reach the port inherits it, and
> `/face` reads its input by server-side path. It binds `127.0.0.1` by default —
> if you move it off loopback with `--host`, put an authenticating proxy in
> front. Read **[POLICY.md](../../POLICY.md)** before building on this.
> `examples/face_verify.py` shows 1:1 verification.

**BidirLM-Omni** unifies text, audio, and image into one shared 2048-d space
(bidirectional Qwen3 body + Whisper-shape audio encoder + Qwen2VL vision tower
with DeepStack). Q4_K verified locally across all three modalities.
