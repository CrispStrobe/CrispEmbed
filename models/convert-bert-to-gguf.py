#!/usr/bin/env python3
"""Convert a HuggingFace BERT/MiniLM/E5/XLM-R model to GGUF format.

Supports two output modes:
  --ollama   Ollama-compatible tensor names and metadata (default)
  --crisp    CrispEmbed-native tensor names and metadata

    pip install torch transformers gguf
    python convert-bert-to-gguf.py \
        --model sentence-transformers/all-MiniLM-L6-v2 \
        --output all-MiniLM-L6-v2.gguf
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoModelForMaskedLM, AutoTokenizer, AutoConfig


ARCH = "bert"


def _load_st_config(model_id: str) -> dict:
    """Load config_sentence_transformers.json from a local dir or HF hub."""
    local = Path(model_id)
    if local.is_dir():
        p = local / "config_sentence_transformers.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=model_id, filename="config_sentence_transformers.json")
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        pass
    return {}


def _resolve_file(model_id: str, filename: str):
    """Return a local path to `filename`, whether `model_id` is a local dir or an
    HF repo id. Returns None if unavailable. Fixes silent BPE-detection failure on
    local-path conversion (hf_hub_download rejects a local path as repo_id)."""
    local = Path(model_id) / filename
    if local.is_file():
        return str(local)
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=model_id, filename=filename)
    except Exception:
        return None


def _load_legacy_encoder(model_id: str, config):
    """Encoder from a pre-1.6 torch pickle, which torch refuses to open with
    weights_only=True (awesome-align-with-co ships only this). The unpickler
    accepts tensors and nothing else, so the file cannot run code."""
    import pickle
    import types

    class TensorUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2")} \
                    or (module == "torch" and name.endswith("Storage")):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}")

    reader = types.ModuleType("tensor_pickle")
    reader.Unpickler = TensorUnpickler
    reader.load = lambda f, **kw: TensorUnpickler(f, **kw).load()
    path = _resolve_file(model_id, "pytorch_model.bin")
    if path is None:
        raise FileNotFoundError(f"{model_id}: no model.safetensors or pytorch_model.bin")
    sd = torch.load(path, map_location="cpu", pickle_module=reader, weights_only=False)
    prefix = f"{config.model_type.replace('-', '_')}."
    if config.model_type == "xlm-roberta":
        prefix = "roberta."
    sd = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
    model = AutoModel.from_config(config)
    missing = [k for k in model.load_state_dict(sd, strict=False).missing_keys if not k.startswith("pooler.")]
    if missing:
        raise RuntimeError(f"{path} lacks encoder weights: {missing[:5]}")
    return model


def f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float32)


def f16(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float16)


def q8_0(t: torch.Tensor) -> np.ndarray:
    """Quantize to Q8_0 if dimensions allow."""
    data = t.detach().float().cpu().numpy().astype(np.float32)
    if data.ndim < 2 or data.shape[-1] % 32 != 0:
        return data
    try:
        return gguf.quantize(data, gguf.GGMLQuantizationType.Q8_0)
    except Exception:
        return data


def main():
    parser = argparse.ArgumentParser(description="Convert BERT-family model to GGUF")
    parser.add_argument("--model", required=True, help="HF model ID or local path")
    parser.add_argument("--output", required=True, help="Output .gguf path")
    parser.add_argument("--dtype", choices=["f16", "f32", "q8_0"], default="f32",
                        help="Weight dtype for linear layers (default: f32)")
    fmt_group = parser.add_mutually_exclusive_group()
    fmt_group.add_argument("--ollama", action="store_true", default=True,
                           help="Ollama-compatible naming (default)")
    fmt_group.add_argument("--crisp", action="store_true",
                           help="CrispEmbed-native naming")
    parser.add_argument("--allow-shape-mismatch", action="store_true",
                        help="Skip projection shape validation (for experimental heads)")
    parser.add_argument("--word-align", choices=["awesome", "simalign"],
                        help="Write a word aligner: only the encoder layers up to --align-layer, no task "
                             "head, and this method as the default (implies --crisp). See docs/word-alignment.md")
    parser.add_argument("--align-layer", type=int, default=8,
                        help="Hidden state to align on (default: 8, as in both upstream projects)")
    matchings = ["inter", "itermax", "mwmf", "fwd", "rev"]
    parser.add_argument("--align-matching", choices=matchings,
                        help="Default SimAlign link extraction stored in GGUF (Dragoman uses inter)")
    args = parser.parse_args()
    if args.align_matching and args.word_align != "simalign":
        parser.error("--align-matching requires --word-align simalign")

    ollama_mode = not args.crisp and not args.word_align

    if args.dtype == "q8_0":
        wt = q8_0
    elif args.dtype == "f16":
        wt = f16
    else:
        wt = f32

    print(f"Loading model: {args.model}")
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)

    # Patch out transformers' torch.load safety check (CVE-2025-32434).
    # Required for local trusted models that only have .bin (no safetensors).
    _noop = lambda: None
    for _mod_name in ("transformers.modeling_utils",
                      "transformers.utils.import_utils",
                      "transformers.utils"):
        try:
            import importlib
            _m = importlib.import_module(_mod_name)
            if hasattr(_m, "check_torch_load_is_safe"):
                _m.check_torch_load_is_safe = _noop
        except Exception:
            pass

    # Try sequence classification first (rerankers) to get the scoring head,
    # then fall back to AutoModel (embedders + BGE-M3 with sparse/colbert heads).
    # use_safetensors=True avoids torch.load (required when torch < 2.6).
    def _load(cls, want_info=False):
        kwargs = dict(trust_remote_code=True, output_loading_info=want_info)
        try:
            return cls.from_pretrained(args.model, use_safetensors=True, **kwargs)
        except Exception:
            return cls.from_pretrained(args.model, **kwargs)

    # Peek at the actual checkpoint files (safetensors / pytorch_model.bin
    # headers) to decide whether an MLM head is *really* present. HF's
    # from_pretrained() silently random-initialises missing cls.predictions.*
    # tensors, so just calling AutoModelForMaskedLM and checking state_dict
    # produces false SPLADE positives for plain encoders like
    # sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.
    def _checkpoint_has(model_id: str, markers) -> bool:
        """True iff the *checkpoint files* carry a key matching any marker.
        Authoritative: HF from_pretrained() silently random-inits missing heads
        (a SPLADE model loaded as TokenClassification gets an invented
        classifier.weight; a plain encoder loaded as MaskedLM gets invented
        cls.predictions.*), so the loaded state_dict lies. Read the files."""
        try:
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open
        except Exception:
            return False
        candidates = []
        local = Path(model_id)
        if local.is_dir():
            candidates += list(local.glob("*.safetensors"))
            candidates += list(local.glob("pytorch_model.bin"))
        else:
            for fname in ("model.safetensors", "pytorch_model.bin"):
                try:
                    candidates.append(Path(hf_hub_download(model_id, fname)))
                except Exception:
                    pass
        for p in candidates:
            if not p.exists():
                continue
            try:
                if p.suffix == ".safetensors":
                    with safe_open(str(p), framework="pt") as f:
                        keys = list(f.keys())
                else:
                    import torch
                    keys = list(torch.load(str(p), map_location="cpu", weights_only=True).keys())
                if any(any(m in k for m in markers) for k in keys):
                    return True
            except pickle.UnpicklingError:
                # Guessing "no head" here would write a wrong model without a word.
                raise SystemExit(f"{p.name} can only be loaded by running its pickle. If it was saved before "
                                 "PyTorch 1.6, re-save it with models/legacy-bin-to-safetensors.py first.")
            except Exception:
                pass
        return False

    # Decide the head from the CHECKPOINT (not the random-init-prone loaded model).
    # A real fine-tuned classifier head wins (reranker / NER); else a real MLM head
    # means SPLADE; else it's a plain embedder. This ordering is what stops SPLADE
    # (config num_labels=2, no real classifier) being mis-read as a 2-label NER.
    has_real_classifier = not args.word_align and _checkpoint_has(args.model, ("classifier.weight", "classifier.out_proj.weight"))
    has_mlm = not args.word_align and _checkpoint_has(args.model, ("cls.predictions.", "lm_head."))

    if args.word_align:
        try:
            model = AutoModel.from_pretrained(args.model, trust_remote_code=True, weights_only=True)
        except Exception as e:
            print(f"  from_pretrained failed ({type(e).__name__}); reading pytorch_model.bin as tensors only")
            model = _load_legacy_encoder(args.model, config)
        if not 1 <= args.align_layer <= config.num_hidden_layers:
            parser.error(f"--align-layer must be between 1 and {config.num_hidden_layers}")
        print(f"  word aligner: {args.word_align}, keeping layers 1-{args.align_layer} of {config.num_hidden_layers}")
        config.num_hidden_layers = args.align_layer
    elif has_real_classifier:
        try:
            model = _load(AutoModelForSequenceClassification)
            if not (hasattr(model.config, "num_labels") and model.config.num_labels == 1):
                raise ValueError("not a reranker")
        except Exception:
            from transformers import AutoModelForTokenClassification
            model = _load(AutoModelForTokenClassification)
            print(f"  detected: token classification ({model.config.num_labels} labels)")
    elif has_mlm:
        model = _load(AutoModelForMaskedLM)
        print(f"  detected: MLM head (SPLADE)")
    else:
        model = _load(AutoModel)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except ValueError:
        # Newer models (e.g. Ettin/ModernBERT) use tokenizer_class="TokenizersBackend"
        # which older transformers doesn't recognize — fall back to the fast tokenizer.
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model, trust_remote_code=True)
    model.eval()
    sd = model.state_dict()

    # Normalize: strip backbone prefix (roberta./bert./xlm_roberta.) so keys
    # always look like embeddings.*, encoder.layer.*, classifier.*, etc.
    _backbone_prefix = ""
    for _pfx in ("roberta.", "bert.", "xlm_roberta.", "deberta.", "model."):
        if any(k.startswith(_pfx + "embeddings.") for k in sd):
            _backbone_prefix = _pfx
            break
    if _backbone_prefix:
        _sd_norm = {}
        for k, v in sd.items():
            _sd_norm[k[len(_backbone_prefix):] if k.startswith(_backbone_prefix) else k] = v
        sd = _sd_norm
        print(f"  state_dict prefix stripped: '{_backbone_prefix}'")

    # BGE-M3: sparse/colbert heads stored as separate .pt files
    model_dir = Path(args.model) if Path(args.model).is_dir() else None
    for _head in ("sparse_linear", "colbert_linear"):
        if any(k.startswith(f"{_head}.") for k in sd):
            continue
        _pt_path = None
        if model_dir and (model_dir / f"{_head}.pt").exists():
            _pt_path = str(model_dir / f"{_head}.pt")
        else:
            # Try to pull from HF hub (BGE-M3 stores these as siblings of pytorch_model.bin)
            try:
                from huggingface_hub import hf_hub_download
                _pt_path = hf_hub_download(repo_id=args.model, filename=f"{_head}.pt")
            except Exception:
                _pt_path = None
        if _pt_path:
            _weights = torch.load(_pt_path, map_location="cpu", weights_only=True)
            for _k, _v in _weights.items():
                sd[f"{_head}.{_k}"] = _v
            print(f"  loaded {_head}.pt ({list(_weights.keys())})")

    # PyLATE modules.json — loads colbert_linear from a separate module
    _pylate_dir = Path(args.model) if Path(args.model).is_dir() else None
    _modules_json = None
    if _pylate_dir and (_pylate_dir / "modules.json").exists():
        with open(_pylate_dir / "modules.json", encoding="utf-8") as f:
            _modules_json = json.load(f)
    else:
        try:
            from huggingface_hub import hf_hub_download
            _mj = hf_hub_download(repo_id=args.model, filename="modules.json")
            with open(_mj, encoding="utf-8") as f:
                _modules_json = json.load(f)
        except Exception:
            pass
    if _modules_json:
        for _mod in _modules_json:
            if _mod.get("type", "").endswith("ColBERTLinear"):
                _mod_path = _mod.get("path", "")
                _lin_dir = _pylate_dir / _mod_path if _pylate_dir else None
                if _lin_dir and (_lin_dir / "model.safetensors").exists():
                    from safetensors import safe_open
                    with safe_open(str(_lin_dir / "model.safetensors"), framework="pt") as f:
                        for k in f.keys():
                            sd[f"colbert_linear.{k}"] = f.get_tensor(k)
                    print(f"  loaded PyLATE ColBERTLinear from {_mod_path}/model.safetensors")

    # Sentence Transformers CrossEncoder module structure (Ettin, etc.):
    # modules.json lists Dense + LayerNorm + Dense modules that form the
    # classifier head.  Load them into sd as classifier.* tensors so the
    # existing head-detection logic picks them up.
    _st_model_cfg = _load_st_config(args.model)
    _is_cross_encoder = (_st_model_cfg.get("model_type") == "CrossEncoder"
                         or (config.num_labels == 1
                             and not has_real_classifier
                             and _modules_json
                             and any(m.get("type", "").endswith(".Dense") for m in _modules_json)))
    _ce_classifier_act = "tanh"  # default matches RobertaClassificationHead
    if _is_cross_encoder and _modules_json:
        # Walk the modules looking for Dense (→ classifier.dense / classifier.out_proj)
        # and LayerNorm (→ classifier.ln).
        _dense_modules = []
        _ln_module = None
        for _mod in _modules_json:
            _mtype = _mod.get("type", "")
            if _mtype.endswith(".Dense"):
                _dense_modules.append(_mod)
            elif "LayerNorm" in _mtype or "layer_norm" in _mtype:
                _ln_module = _mod

        if len(_dense_modules) >= 2:
            # First Dense = classifier.dense, last Dense = classifier.out_proj
            _first_dense = _dense_modules[0]
            _last_dense = _dense_modules[-1]

            def _load_module_safetensors(mod):
                _mp = mod.get("path", "")
                _sf = _resolve_file(args.model, f"{_mp}/model.safetensors")
                if _sf:
                    from safetensors import safe_open
                    tensors = {}
                    with safe_open(_sf, framework="pt") as f:
                        for k in f.keys():
                            tensors[k] = f.get_tensor(k)
                    return tensors
                return None

            # Load first Dense → classifier.dense
            _d1 = _load_module_safetensors(_first_dense)
            if _d1:
                if "linear.weight" in _d1:
                    sd["classifier.dense.weight"] = _d1["linear.weight"]
                if "linear.bias" in _d1:
                    sd["classifier.dense.bias"] = _d1["linear.bias"]
                # Read activation from the module config
                _d1_cfg_path = _resolve_file(args.model, f"{_first_dense.get('path', '')}/config.json")
                if _d1_cfg_path:
                    with open(_d1_cfg_path, encoding="utf-8") as f:
                        _d1_cfg = json.load(f)
                    _act = _d1_cfg.get("activation_function", "")
                    if "GELU" in _act or "gelu" in _act:
                        _ce_classifier_act = "gelu"
                    elif "Tanh" in _act or "tanh" in _act:
                        _ce_classifier_act = "tanh"
                print(f"  loaded CrossEncoder Dense (classifier.dense) from {_first_dense.get('path', '')}")

            # Load LayerNorm → classifier.ln
            if _ln_module:
                _ln = _load_module_safetensors(_ln_module)
                if _ln:
                    if "norm.weight" in _ln:
                        sd["classifier.ln.weight"] = _ln["norm.weight"]
                    if "norm.bias" in _ln:
                        sd["classifier.ln.bias"] = _ln["norm.bias"]
                    print(f"  loaded CrossEncoder LayerNorm (classifier.ln) from {_ln_module.get('path', '')}")

            # Load last Dense → classifier.out_proj
            _d2 = _load_module_safetensors(_last_dense)
            if _d2:
                if "linear.weight" in _d2:
                    sd["classifier.out_proj.weight"] = _d2["linear.weight"]
                if "linear.bias" in _d2:
                    sd["classifier.out_proj.bias"] = _d2["linear.bias"]
                print(f"  loaded CrossEncoder Dense (classifier.out_proj) from {_last_dense.get('path', '')}")

    # GPT2-based configs (NomicBERT) use n_embd/n_inner/n_layer/n_head;
    # standard BERT configs use hidden_size/intermediate_size/num_hidden_layers/num_attention_heads.
    # Provide uniform access via helper properties.
    _hidden = getattr(config, "hidden_size", None) or getattr(config, "n_embd", 768)
    _inter  = getattr(config, "intermediate_size", None) or getattr(config, "n_inner", None) or _hidden * 4
    _layers = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer", 12)
    _heads  = getattr(config, "num_attention_heads", None) or getattr(config, "n_head", 12)
    _vocab  = getattr(config, "vocab_size", 30522)
    # Patch onto config so downstream code can use canonical names
    if not hasattr(config, "hidden_size"):       config.hidden_size = _hidden
    if not hasattr(config, "intermediate_size"):  config.intermediate_size = _inter
    if not hasattr(config, "num_hidden_layers"):  config.num_hidden_layers = _layers
    if not hasattr(config, "num_attention_heads"): config.num_attention_heads = _heads
    if not hasattr(config, "vocab_size"):          config.vocab_size = _vocab

    if args.word_align:
        # Alignment reads hidden states only. Heads must go: a pooler missing from
        # the checkpoint would otherwise be written with random weights.
        heads = ("pooler.", "classifier.", "cls.", "lm_head.", "sparse_linear.", "colbert_linear.")
        sd = {k: v for k, v in sd.items() if not k.startswith(heads)}

    print(f"Config: hidden={config.hidden_size} layers={config.num_hidden_layers} "
          f"heads={config.num_attention_heads} intermediate={config.intermediate_size} "
          f"vocab={config.vocab_size}")

    # Detect optional retrieval heads (BGE-M3 sparse/colbert, cross-encoder reranker)
    has_sparse_head  = any(k.startswith("sparse_linear.")  for k in sd)
    has_colbert_head = any(k.startswith("colbert_linear.") for k in sd)
    # 2-layer RobertaClassificationHead (bge-reranker-v2-m3) or simple 1-layer head
    has_classifier_2layer = ("classifier.dense.weight" in sd and
                             "classifier.out_proj.weight" in sd)
    has_classifier_1layer = ("classifier.weight" in sd and
                             sd["classifier.weight"].shape[0] == 1)
    has_ner_classifier = ("classifier.weight" in sd and
                          sd["classifier.weight"].shape[0] > 1 and
                          hasattr(config, 'id2label') and len(config.id2label) > 1)
    has_classifier = has_classifier_2layer or has_classifier_1layer
    if has_sparse_head:       print("  detected: sparse_linear head")
    if has_colbert_head:      print("  detected: colbert_linear head")
    if has_ner_classifier:    print(f"  detected: NER token classifier ({sd['classifier.weight'].shape[0]} labels)")
    if has_classifier_2layer: print("  detected: classifier head 2-layer (reranker)")
    elif has_classifier_1layer: print("  detected: classifier head 1-layer (reranker)")

    if has_sparse_head and has_colbert_head:
        model_type_str = "bgem3"
    elif has_sparse_head:
        model_type_str = "sparse"
    elif has_colbert_head:
        model_type_str = "colbert"
    elif has_classifier:
        model_type_str = "reranker"
    elif has_ner_classifier:
        model_type_str = "ner"
    else:
        model_type_str = "dense"

    # Detect architecture: XLM-R vs BERT
    # True XLM-R: model_type is "roberta" or "xlm-roberta" → needs position offset + xlmr arch
    # SentencePiece BERT: model_type is "bert" but uses SP tokenizer → bert arch, no offset
    #   (Ollama's BERT model now supports SP Unigram and BPE tokenizers)
    is_true_xlmr = config.model_type in ("roberta", "xlm-roberta")
    is_sentencepiece_model = hasattr(tokenizer, 'sp_model') or config.vocab_size > 100000
    arch = "xlmr" if (is_true_xlmr and ollama_mode) else ARCH

    # Position embedding offset: RoBERTa/XLM-R/MPNet use padding_idx + 1
    pos_offset = 0
    _has_mixer_qkv = "encoder.layers.0.mixer.Wqkv.weight" in sd  # Jina v2 early detection
    needs_pos_offset = is_true_xlmr or config.model_type == "mpnet" or _has_mixer_qkv
    if needs_pos_offset and hasattr(config, "pad_token_id") and config.pad_token_id is not None:
        pos_offset = config.pad_token_id + 1
        print(f"  position_offset: {pos_offset} (RoBERTa/MPNet-style)")

    # Detect pooling method from sentence-transformers config
    pool_method_crisp = 0  # CrispEmbed: 0=mean, 1=CLS, 2=last
    try:
        pool_path = _resolve_file(args.model, "1_Pooling/config.json")
        if pool_path is None:
            raise FileNotFoundError("1_Pooling/config.json not found")
        with open(pool_path, encoding="utf-8") as f:
            pool_cfg = json.load(f)
        # Handle both old-style (pooling_mode_cls_token: true) and
        # new-style (pooling_mode: "cls") Sentence Transformers configs.
        _pm = pool_cfg.get("pooling_mode", "")
        if pool_cfg.get("pooling_mode_cls_token", False) or _pm == "cls":
            pool_method_crisp = 1
            print(f"  pooling: CLS (from 1_Pooling/config.json)")
        elif pool_cfg.get("pooling_mode_lasttoken", False) or _pm == "lasttoken":
            pool_method_crisp = 2
            print(f"  pooling: last-token (from 1_Pooling/config.json)")
        else:
            print(f"  pooling: mean (from 1_Pooling/config.json)")
    except Exception:
        print(f"  pooling: mean (default, no 1_Pooling/config.json)")

    # BGE-M3 quirk: 1_Pooling/config.json says mean, but FlagEmbedding's BGEM3Model
    # actually uses CLS pooling for the dense head. Detect and override.
    if model_type_str == "bgem3" and pool_method_crisp != 1:
        print(f"  pooling: overriding to CLS (BGE-M3 dense head uses CLS, not mean)")
        pool_method_crisp = 1

    writer = gguf.GGUFWriter(str(args.output), arch=arch)

    if ollama_mode:
        # Ollama-compatible metadata: {arch}.key_name
        # Ollama pooling: 0=None, 1=Mean, 2=CLS, 3=Last
        pool_ollama = {0: 1, 1: 2, 2: 3}[pool_method_crisp]
        writer.add_uint32(f"{arch}.embedding_length", config.hidden_size)
        writer.add_uint32(f"{arch}.block_count", config.num_hidden_layers)
        writer.add_uint32(f"{arch}.attention.head_count", config.num_attention_heads)
        writer.add_uint32(f"{arch}.feed_forward_length", config.intermediate_size)
        writer.add_float32(f"{arch}.attention.layer_norm_epsilon",
                           getattr(config, "layer_norm_eps", 1e-12))
        writer.add_uint32(f"{arch}.context_length", config.max_position_embeddings)
        writer.add_uint32(f"{arch}.pooling_type", pool_ollama)
        writer.add_bool(f"{arch}.normalize_embeddings", True)
        if pos_offset > 0:
            writer.add_uint32(f"{arch}.position_offset", pos_offset)
        print(f"  format: Ollama (arch={arch})")
    else:
        # CrispEmbed-native metadata
        writer.add_uint32("bert.vocab_size", config.vocab_size)
        writer.add_uint32("bert.max_position_embeddings", config.max_position_embeddings)
        writer.add_uint32("bert.hidden_size", config.hidden_size)
        writer.add_uint32("bert.num_attention_heads", config.num_attention_heads)
        writer.add_uint32("bert.num_hidden_layers", config.num_hidden_layers)
        writer.add_uint32("bert.intermediate_size", config.intermediate_size)
        writer.add_float32("bert.layer_norm_eps", getattr(config, "layer_norm_eps", 1e-12))
        writer.add_uint32("bert.output_dim", config.hidden_size)
        writer.add_uint32("bert.position_offset", pos_offset)
        writer.add_uint32("bert.pooling_method", pool_method_crisp)
        writer.add_string("bert.model_type", model_type_str)
        if args.word_align:
            writer.add_string("crispembed.word_align.method", args.word_align)
            writer.add_uint32("crispembed.word_align.layer", args.align_layer)
            if args.align_matching:
                writer.add_uint32("crispembed.word_align.matching", matchings.index(args.align_matching))
        if has_colbert_head:
            colbert_out_dim = sd["colbert_linear.weight"].shape[0]
            writer.add_uint32("bert.colbert_dim", colbert_out_dim)
        print(f"  format: CrispEmbed (model_type={model_type_str})")

    # ColBERT self-describing metadata (from config_sentence_transformers.json)
    _st_cfg = _load_st_config(args.model)
    if has_colbert_head and _st_cfg:
        _prompt_cfg = _st_cfg.get("prompts", {})
        _q_prefix = _prompt_cfg.get("query", "")
        _d_prefix = _prompt_cfg.get("document", "")
        _sim_fn   = _st_cfg.get("similarity_fn_name", "")
        _q_len    = 0
        # PyLATE stores query_length in the ColBERT module config
        if _modules_json:
            for _mod in _modules_json:
                if _mod.get("type", "").endswith("ColBERTLinear"):
                    _q_len = _mod.get("query_length", 0)
        if _q_prefix:
            writer.add_string("colbert.query_prefix", _q_prefix)
            print(f"  colbert.query_prefix: {_q_prefix!r}")
        if _d_prefix:
            writer.add_string("colbert.document_prefix", _d_prefix)
            print(f"  colbert.document_prefix: {_d_prefix!r}")
        if _sim_fn:
            writer.add_string("colbert.similarity_fn_name", _sim_fn)
        if _q_len > 0:
            writer.add_uint32("colbert.query_length", _q_len)
            print(f"  colbert.query_length: {_q_len}")

    # Tokenizer vocab
    vocab = tokenizer.get_vocab()
    id_to_token = {v: k for k, v in vocab.items()}
    tokens = [id_to_token.get(i, f"[UNK_{i}]") for i in range(config.vocab_size)]

    # tokenizer.json, read once — it is the only place the tokenizer FAMILY is
    # declared. Everything below that used to be guessed from the vocab size or
    # the transformers class is read out of it instead.
    tok_json = None
    try:
        _tjp = _resolve_file(args.model, "tokenizer.json")
        if _tjp is not None:
            with open(_tjp, encoding="utf-8") as f:
                tok_json = json.load(f)
    except Exception as e:
        print(f"  tokenizer.json: not available ({e})")
    # No tokenizer.json (awesome-align's checkpoints ship only vocab.txt), or an
    # early one without model.type (bert-base-multilingual-cased): take the family
    # from the fast tokenizer transformers built. The vocab-size heuristic below
    # would label these 119k WordPiece vocabs SentencePiece.
    if not (tok_json or {}).get("model", {}).get("type") and getattr(tokenizer, "backend_tokenizer", None) is not None:
        tok_json = json.loads(tokenizer.backend_tokenizer.to_str())
        print("  tokenizer.json: absent or without model.type, using the loaded fast tokenizer")
    tj_model_type = (tok_json or {}).get("model", {}).get("type")

    # Detect tokenizer type.
    #
    # The `vocab_size > 100000` heuristic predates any tokenizer.json inspection
    # and mislabels every LARGE vocab as SentencePiece — big BPEs
    # (granite-embedding-{97m,311m}-multilingual-r2: 180k and 262k) and big
    # WordPieces (LaBSE: 501k) alike. A declared model.type is authoritative
    # and overrides it. The LaBSE class was confirmed broken on the old path
    # (0/20 HF token-id parity: SPM routing wrapped with bos=0/eos=2 instead
    # of [CLS]/[SEP] and emitted the literal "▁" vocab token for every space).
    if tj_model_type == "BPE":
        is_sentencepiece = False
        print("  tokenizer.json declares model.type=BPE (overrides the vocab-size heuristic)")
    elif tj_model_type == "WordPiece":
        is_sentencepiece = False
        print("  tokenizer.json declares model.type=WordPiece (overrides the vocab-size heuristic)")
    else:
        is_sentencepiece = hasattr(tokenizer, 'sp_model') or config.vocab_size > 100000

    # Ollama's WordPiece tokenizer expects phantom-space tokens:
    # "hello" -> "▁hello", "##ing" -> "ing", "[CLS]" -> "[CLS]"
    if ollama_mode and not is_sentencepiece:
        for i, tok in enumerate(tokens):
            if tok.startswith("[") and tok.endswith("]"):
                pass
            elif tok.startswith("##"):
                tokens[i] = tok[2:]
            else:
                tokens[i] = "\u2581" + tok

    writer.add_array("tokenizer.ggml.tokens", tokens)

    if is_sentencepiece:
        if ollama_mode:
            # Ollama uses string model name: "llama" for SentencePiece
            writer.add_string("tokenizer.ggml.model", "llama")
        else:
            writer.add_uint32("tokenizer.ggml.type", 2)

        writer.add_uint32("tokenizer.ggml.bos_token_id", tokenizer.bos_token_id or 0)
        writer.add_uint32("tokenizer.ggml.eos_token_id", tokenizer.eos_token_id or 2)
        writer.add_uint32("tokenizer.ggml.unknown_token_id", tokenizer.unk_token_id or 3)
        writer.add_uint32("tokenizer.ggml.padding_token_id", tokenizer.pad_token_id or 1)
        if ollama_mode:
            writer.add_bool("tokenizer.ggml.add_bos_token", True)
            writer.add_bool("tokenizer.ggml.add_eos_token", True)

        # Store vocab scores (for SentencePiece unigram model)
        scores_loaded = False
        # Method 1: from sp_model (classic SentencePiece)
        if hasattr(tokenizer, 'sp_model') and tokenizer.sp_model:
            try:
                sp = tokenizer.sp_model
                scores = [sp.GetScore(i) for i in range(config.vocab_size)]
                writer.add_array("tokenizer.ggml.scores", scores)
                scores_loaded = True
                print(f"  tokenizer: SentencePiece ({config.vocab_size} tokens, scores from sp_model)")
            except Exception:
                pass
        # Method 2: from tokenizer.json Unigram vocab (HF fast tokenizer)
        if not scores_loaded:
            try:
                if not tok_json:
                    raise FileNotFoundError("tokenizer.json not found")
                tj_vocab = tok_json.get("model", {}).get("vocab", [])
                if tj_vocab and isinstance(tj_vocab[0], list) and len(tj_vocab[0]) == 2:
                    scores = [0.0] * config.vocab_size
                    for i, (tok_str, score) in enumerate(tj_vocab):
                        if i < config.vocab_size:
                            scores[i] = float(score)
                    writer.add_array("tokenizer.ggml.scores", scores)
                    scores_loaded = True
                    print(f"  tokenizer: SentencePiece ({config.vocab_size} tokens, scores from tokenizer.json)")
            except Exception as e:
                print(f"  warning: could not load scores from tokenizer.json: {e}")

        # Token types for SentencePiece (Ollama needs this)
        if ollama_mode:
            # Token types: 1=normal, 2=unknown, 3=control, 6=byte
            token_types = []
            for i in range(config.vocab_size):
                tok = id_to_token.get(i, "")
                if tok.startswith("<") and tok.endswith(">"):
                    token_types.append(3)  # control
                elif tok.startswith("<0x") and tok.endswith(">"):
                    token_types.append(6)  # byte
                elif i == (tokenizer.unk_token_id or 3):
                    token_types.append(2)  # unknown
                else:
                    token_types.append(1)  # normal
            writer.add_array("tokenizer.ggml.token_type", token_types)

        if not scores_loaded:
            print(f"  tokenizer: SentencePiece ({config.vocab_size} tokens, NO SCORES)")
    else:
        if ollama_mode:
            writer.add_string("tokenizer.ggml.model", "bert")
            writer.add_uint32("tokenizer.ggml.cls_token_id", tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101)
            writer.add_uint32("tokenizer.ggml.separator_token_id", tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102)
            # The runtime of this repository reads sep_token_id up to 0.17.21.
            writer.add_uint32("tokenizer.ggml.sep_token_id", tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102)
            writer.add_uint32("tokenizer.ggml.unknown_token_id", tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 100)
            writer.add_uint32("tokenizer.ggml.padding_token_id", tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            writer.add_bool("tokenizer.ggml.add_bos_token", True)
            writer.add_bool("tokenizer.ggml.add_eos_token", True)
            # Token types for WordPiece
            token_types = []
            for i in range(config.vocab_size):
                tok = id_to_token.get(i, "")
                if tok in ("[CLS]", "[SEP]", "[PAD]", "[MASK]"):
                    token_types.append(3)  # control
                elif tok == "[UNK]":
                    token_types.append(2)  # unknown
                else:
                    token_types.append(1)  # normal
            writer.add_array("tokenizer.ggml.token_type", token_types)
        else:
            # Detect BPE vs WordPiece from tokenizer.json
            is_bpe_tokenizer = tj_model_type == "BPE"
            scores = []
            tj = tok_json or {}
            if is_bpe_tokenizer:
                # Store BPE merges as a tensor (newline-separated blob).
                # This avoids GGUF string array metadata issues.
                merges = tj.get("model", {}).get("merges", [])
                writer.add_uint32("tokenizer.ggml.merges_count", len(merges))
                merge_strs = []
                for m in merges:
                    merge_strs.append(" ".join(m) if isinstance(m, list) else m)
                blob = "\n".join(merge_strs).encode("utf-8")
                writer.add_tensor("tokenizer.merges", np.frombuffer(blob, dtype=np.int8))
                print(f"  BPE merges: {len(merges)} ({len(blob)} bytes as tensor)")
                # A newline-SEPARATED blob cannot represent a merge that
                # CONTAINS a newline, and SentencePiece-BPE vocabs have plenty
                # (granite-311m-r2 / Gemma: 465 of them, e.g. "\n\n" -> "\n\n\n").
                # Those merges were silently dropped, so "a\n\nb" tokenized as
                # two separate newline tokens instead of the vocab's "\n\n".
                # Vocabulary pieces are UTF-8 and can never contain NUL, so a
                # NUL-separated blob is lossless; emit it ALONGSIDE the legacy
                # tensor (only when actually needed, so no other model's file
                # changes) and let the runtime prefer it. An older binary keeps
                # reading the legacy tensor exactly as it does today.
                if any("\n" in s or "\r" in s for s in merge_strs):
                    nul_blob = "\0".join(merge_strs).encode("utf-8")
                    writer.add_tensor("tokenizer.merges_nul", np.frombuffer(nul_blob, dtype=np.int8))
                    n_nl = sum(1 for s in merge_strs if "\n" in s or "\r" in s)
                    print(f"  BPE merges: +NUL-separated copy ({n_nl} merges contain CR/LF)")
            elif tj_model_type is None:
                print("  BPE detection: no tokenizer.json, assuming WordPiece")

            if is_bpe_tokenizer and scores:
                writer.add_array("tokenizer.ggml.scores", scores)
            writer.add_uint32("tokenizer.ggml.type", 1 if is_bpe_tokenizer else 0)

            # --- Self-describing BPE flavour -------------------------------
            # Which pre-tokenizer and which normalizer a BPE vocab uses is NOT
            # inferable from the vocab, and guessing it produced silently wrong
            # ids. Write what tokenizer.json declares; the runtime defaults to
            # the historical behavior when a key is ABSENT, so every already
            # published GGUF keeps behaving exactly as before.
            cls_tok_id = tokenizer.cls_token_id
            sep_tok_id = tokenizer.sep_token_id
            if is_bpe_tokenizer:
                pre = tj.get("pre_tokenizer") or {}
                pre_list = pre.get("pretokenizers", [pre]) if pre.get("type") == "Sequence" else [pre]
                split_pat = ""
                for p in pre_list:
                    if p.get("type") == "Split" and isinstance(p.get("pattern"), dict):
                        split_pat = p["pattern"].get("Regex") or ""
                        if split_pat:
                            break
                # o200k_base / cl100k-family splits are the ones with the
                # case-aware letter alternatives; the `{1,3}` digit group is
                # their unmistakable marker (GPT-2 has ` ?\p{N}+`, Qwen `\p{N}`).
                pre_name = ""
                if "\\p{N}{1,3}" in split_pat and "\\p{Lu}" in split_pat:
                    pre_name = "o200k"
                elif any(p.get("type") == "ByteLevel" and p.get("use_regex", True) for p in pre_list):
                    # HF `ByteLevel(use_regex=true)` IS the GPT-2 split, which
                    # the runtime has always called "modern-bert".
                    pre_name = "modern-bert"
                if pre_name:
                    writer.add_string("tokenizer.ggml.pre", pre_name)
                    print(f"  tokenizer.ggml.pre: {pre_name}")
                if tj.get("model", {}).get("ignore_merges"):
                    writer.add_bool("tokenizer.ggml.ignore_merges", True)
                    print("  tokenizer.ggml.ignore_merges: true")

                # A SentencePiece-style BPE declares the space -> U+2581
                # normalizer (Gemma / granite-311m-r2). Byte-level BPEs do not.
                norm = json.dumps(tj.get("normalizer") or {})
                if "\\u2581" in norm or "▁" in norm:
                    writer.add_uint32("tokenizer.ggml.is_spm_bpe", 1)
                    print("  tokenizer.ggml.is_spm_bpe: 1 (space -> U+2581 normalizer)")

                # The post-processor template is the ONLY statement of which
                # special tokens wrap a sequence. granite-311m-r2 prepends <bos>
                # and appends NOTHING, and its tokenizer exposes no cls/sep at
                # all — so `tokenizer.cls_token_id` alone would have written the
                # BERT defaults (101/102) and produced garbage ids.
                post = tj.get("post_processor") or {}
                single = post.get("single") if post.get("type") == "TemplateProcessing" else None
                if single:
                    def _tpl_special(entry):
                        st = entry.get("SpecialToken")
                        if not st:
                            return None
                        ids = (post.get("special_tokens", {}).get(st["id"], {})).get("ids", [])
                        return ids[0] if ids else None
                    first_id = _tpl_special(single[0])
                    last_id = _tpl_special(single[-1]) if len(single) > 1 else None
                    if first_id is not None:
                        cls_tok_id = first_id
                    writer.add_bool("tokenizer.ggml.add_bos_token", first_id is not None)
                    writer.add_bool("tokenizer.ggml.add_eos_token", last_id is not None)
                    if last_id is not None:
                        sep_tok_id = last_id
                    print(f"  post-processor: bos={first_id} eos={last_id}")

            if not is_bpe_tokenizer:
                # WordPiece pre-tokenization is self-described the same way the
                # BPE flavours above are. The runtime's default WordPiece
                # splitter is per-byte ASCII isspace/ispunct — frozen for every
                # shipped GGUF — which cannot match HF outside ASCII (no CJK
                # per-ideograph split, no Unicode punctuation isolation, NBSP
                # treated as a letter, soft hyphen kept). When tokenizer.json
                # declares the plain cased BertNormalizer + BertPreTokenizer
                # (the LaBSE class: no lowercasing, no accent stripping),
                # `tokenizer.ggml.pre = "bert"` selects the faithful
                # core/bert_pretok.h path; an ABSENT key keeps the historical
                # behavior. Lowercasing/accent-stripping variants stay on the
                # historical path: the runtime has no Unicode lowercase map,
                # and pretending otherwise would be silently wrong.
                _norm = tj.get("normalizer") or {}
                _pre = tj.get("pre_tokenizer") or {}
                if (_pre.get("type") == "BertPreTokenizer"
                        and _norm.get("type") == "BertNormalizer"
                        and _norm.get("clean_text", True)
                        and _norm.get("handle_chinese_chars", True)
                        and not _norm.get("lowercase", True)
                        and not _norm.get("strip_accents")):
                    writer.add_string("tokenizer.ggml.pre", "bert")
                    print("  tokenizer.ggml.pre: bert (cased BertNormalizer + BertPreTokenizer)")

            writer.add_uint32("tokenizer.ggml.cls_token_id", cls_tok_id if cls_tok_id is not None else 101)
            writer.add_uint32("tokenizer.ggml.sep_token_id", sep_tok_id if sep_tok_id is not None else 102)
            writer.add_uint32("tokenizer.ggml.unknown_token_id", tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 100)
            writer.add_uint32("tokenizer.ggml.padding_token_id", tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        tok_type_str = "BPE" if (not ollama_mode and is_bpe_tokenizer) else "WordPiece"
        print(f"  tokenizer: {tok_type_str} ({config.vocab_size} tokens)")

    # Tensor naming: Ollama uses blk.N.attn_q, CrispEmbed uses enc.N.attn.q
    if ollama_mode:
        LP = "blk"  # layer prefix
        TN = {  # tensor name mapping
            "type_embd": "token_types",
            "embd_ln": "token_embd_norm",
            "attn_q": "attn_q", "attn_k": "attn_k", "attn_v": "attn_v",
            "attn_o": "attn_output",
            "ln1": "attn_output_norm", "ln2": "layer_output_norm",
            "ffn_up": "ffn_up", "ffn_down": "ffn_down",
        }
    else:
        LP = "enc"
        TN = {
            "type_embd": "token_type_embd",
            "embd_ln": "embd_ln",
            "attn_q": "attn.q", "attn_k": "attn.k", "attn_v": "attn.v",
            "attn_o": "attn.o",
            "ln1": "ln1", "ln2": "ln2",
            "ffn_up": "ffn.fc1", "ffn_down": "ffn.fc2",
        }

    # Embeddings — auto-detect prefix (deberta.embeddings vs embeddings)
    if "deberta.embeddings.word_embeddings.weight" in sd:
        emb_prefix = "deberta.embeddings"
    else:
        emb_prefix = "embeddings"
    # Token embeddings: word_embeddings (BERT) or tok_embeddings (ModernBERT)
    tok_key = f"{emb_prefix}.word_embeddings.weight"
    if tok_key not in sd:
        tok_key = f"{emb_prefix}.tok_embeddings.weight"  # ModernBERT
    # ggml stores embeddings as [H, V] for ggml_get_rows — transpose from PyTorch [V, H]
    writer.add_tensor("token_embd.weight", f32(sd[tok_key]))
    if f"{emb_prefix}.position_embeddings.weight" in sd:
        writer.add_tensor("position_embd.weight", f32(sd[f"{emb_prefix}.position_embeddings.weight"]))
    else:
        print("  note: no position embeddings (model uses rotary/relative positions)")
    if f"{emb_prefix}.token_type_embeddings.weight" in sd:
        writer.add_tensor(f"{TN['type_embd']}.weight", f32(sd[f"{emb_prefix}.token_type_embeddings.weight"]))
    for ln_suffix in ["LayerNorm", "norm"]:
        k = f"{emb_prefix}.{ln_suffix}"
        if f"{k}.weight" in sd:
            writer.add_tensor(f"{TN['embd_ln']}.weight", f32(sd[f"{k}.weight"]))
            if f"{k}.bias" in sd:
                writer.add_tensor(f"{TN['embd_ln']}.bias", f32(sd[f"{k}.bias"]))
            break
    else:
        if "emb_ln.weight" in sd:
            writer.add_tensor(f"{TN['embd_ln']}.weight", f32(sd["emb_ln.weight"]))
            writer.add_tensor(f"{TN['embd_ln']}.bias", f32(sd["emb_ln.bias"]))
    # DeBERTa relative position embeddings (with or without deberta. prefix)
    for rel_key in ["deberta.encoder.rel_embeddings.weight", "encoder.rel_embeddings.weight"]:
        if rel_key in sd:
            writer.add_tensor("rel_embd.weight", f32(sd[rel_key]))
            print("  relative position embeddings: ok")
            break
    # MPNet relative attention bias [n_buckets, n_heads]
    for rab_key in ["encoder.relative_attention_bias.weight", "relative_attention_bias.weight"]:
        if rab_key in sd:
            writer.add_tensor("rel_attn_bias.weight", f32(sd[rab_key]))
            print(f"  relative attention bias: ok ({list(sd[rab_key].shape)})")
            break
    # DeBERTa encoder-level LayerNorm
    for enc_ln in ["deberta.encoder.LayerNorm", "encoder.LayerNorm"]:
        if f"{enc_ln}.weight" in sd:
            writer.add_tensor("encoder_ln.weight", f32(sd[f"{enc_ln}.weight"]))
            writer.add_tensor("encoder_ln.bias", f32(sd[f"{enc_ln}.bias"]))
            break
    print("  embeddings: ok")

    # Auto-detect source weight key patterns:
    # BERT:      encoder.layer.N.attention.self.query,      attention.output.LayerNorm
    # MPNet:     encoder.layer.N.attention.attn.q,          attention.LayerNorm
    # NomicBERT: encoder.layers.N.attn.Wqkv (fused),       norm1/norm2, SwiGLU FFN
    # GTE v1.5:  encoder.layer.N.attention.qkv_proj,        attn_ln/mlp_ln, up_gate_proj
    # DeBERTa:   deberta.encoder.layer.N.attention.self.query_proj
    is_mpnet = "encoder.layer.0.attention.attn.q.weight" in sd
    is_nomic = "encoder.layers.0.attn.Wqkv.weight" in sd
    is_jina_v2 = "encoder.layers.0.mixer.Wqkv.weight" in sd  # Jina v2: NomicBERT-like but mixer.Wqkv + GELU FFN
    is_modernbert = "layers.0.attn.Wqkv.weight" in sd and "layers.0.mlp.Wi.weight" in sd
    is_gte_new = "encoder.layer.0.attention.qkv_proj.weight" in sd  # GTE v1.5 "new" BERT
    is_deberta = ("encoder.layer.0.attention.self.query_proj.weight" in sd or
                  "deberta.encoder.layer.0.attention.self.query_proj.weight" in sd)

    if is_deberta:
        pos_buckets = getattr(config, "position_buckets", 256)
        writer.add_uint32("bert.position_buckets", pos_buckets)
        print(f"  DeBERTa: position_buckets={pos_buckets}")

    if is_gte_new:
        # GTE v1.5 "new" BERT: pre-LN, RoPE, GeGLU, fused QKV+bias, CLS pooling
        rope_theta = getattr(config, "rope_theta", 10000.0)
        # GTE v1.5 uses NTK-scaled RoPE: effective_theta = theta * factor^(dim/(dim-2))
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling and rope_scaling.get("type") == "ntk":
            factor = rope_scaling.get("factor", 1.0)
            head_dim = config.hidden_size // config.num_attention_heads
            rope_theta = rope_theta * factor ** (head_dim / (head_dim - 2))
            print(f"  GTE v1.5: NTK scaling factor={factor}, effective rope_theta={rope_theta:.0f}")
        writer.add_float32("bert.rope_theta", rope_theta)
        # GteGatedMLP uses ACT2FN[config.hidden_act]; "gelu" is the EXACT erf
        # GELU, not the tanh approximation. Name it so the runtime does not have
        # to guess from the architecture.
        _gte_act = getattr(config, "hidden_act", "gelu")
        writer.add_string("bert.ffn_act", _gte_act)
        print(f"  GTE v1.5: gated FFN activation={_gte_act}")
        # GTE v1.5 is POST-LN despite attn_ln/mlp_ln naming: the LN comes
        # AFTER the residual add (attention → add → LN, FFN → add → LN).
        # Do NOT set pre_ln=1.
        print(f"  GTE v1.5: rope_theta={rope_theta:.0f}, post-LN (attn_ln/mlp_ln are post-residual)")

    if is_jina_v2:
        # Jina v2 (jina-reranker-v2-base-multilingual): NomicBERT-like layout
        # (norm1/norm2, mixer.Wqkv), but POST-LN (prenorm=False in HF code).
        # Standard GELU FFN (fc1/fc2), with biases, learned position embeddings.
        # Do NOT set pre_ln — this is post-LN like standard BERT.
        print(f"  Jina v2: post-LN, GELU FFN (no gate)")

    if is_nomic:
        # NomicBERT: POST-LN, RoPE encoder, fused QKV, SwiGLU FFN, no bias on attn
        # NomicBertBlock has prenorm=False: attn → add → LN → MLP → add → LN
        # (standard post-LN like BERT, despite the flash-attn Block wrapper)
        rope_theta = getattr(config, "rotary_emb_base", 10000.0)
        writer.add_float32("bert.rope_theta", rope_theta)
        # Do NOT set pre_ln — this is post-LN
        print(f"  NomicBERT: rope_theta={rope_theta}, post-LN")

        # MoE support (NomicBERT v2 / nomic-embed-text-v2-moe)
        n_experts = getattr(config, "num_experts", 0)
        if n_experts > 0:
            moe_top_k = getattr(config, "moe_top_k", getattr(config, "num_experts_per_tok", 2))
            writer.add_uint32("bert.num_experts", n_experts)
            writer.add_uint32("bert.num_experts_per_tok", moe_top_k)
            moe_every = getattr(config, "moe_every_n_layers", 0)
            print(f"  NomicBERT MoE: {n_experts} experts, top-{moe_top_k}, every_n={moe_every}")

    if is_modernbert:
        # ModernBERT: pre-LN, RoPE, GeGLU, fused QKV, fused gate+up, no biases
        rope_cfg = getattr(config, "rope_scaling", {}) or {}
        # Also check rope_parameters (newer HF format, e.g. Ettin) — takes precedence
        # over flat local_rope_theta / global_rope_theta, which AutoConfig may
        # synthesize from defaults (e.g. 10000) even when the model uses 160000.
        rope_params = getattr(config, "rope_parameters", {}) or {}
        if rope_params.get("sliding_attention", {}).get("rope_theta") is not None:
            sliding_theta = rope_params["sliding_attention"]["rope_theta"]
        else:
            sliding_theta = getattr(config, "local_rope_theta", None)
            if sliding_theta is None:
                sliding_theta = rope_cfg.get("sliding_attention", {}).get("rope_theta", 10000.0)
        if rope_params.get("full_attention", {}).get("rope_theta") is not None:
            global_theta = rope_params["full_attention"]["rope_theta"]
        else:
            global_theta = getattr(config, "global_rope_theta", None)
            if global_theta is None:
                global_theta = rope_cfg.get("full_attention", {}).get("rope_theta", 160000.0)
        global_every = getattr(config, "global_attn_every_n_layers", 3)
        # Sliding-window size for local layers (HF: local_attention, window radius = /2).
        local_attention = getattr(config, "local_attention", 128)
        writer.add_float32("bert.rope_theta", sliding_theta)
        writer.add_float32("bert.rope_theta_global", global_theta)
        writer.add_uint32("bert.global_attn_every_n", global_every)
        writer.add_uint32("bert.local_attention", local_attention)
        writer.add_uint32("bert.pre_ln", 1)
        # ModernBertMLP uses ACT2FN[config.hidden_activation]. gte-modernbert is
        # "gelu" (exact erf), granite-embedding-97m-multilingual-r2 is "silu"
        # (SwiGLU) — the weights are shape-identical either way, so the config
        # is the only thing that can tell them apart.
        _mb_act = getattr(config, "hidden_activation", "gelu")
        writer.add_string("bert.ffn_act", _mb_act)
        print(f"  ModernBERT: sliding_theta={sliding_theta}, global_theta={global_theta}, "
              f"every={global_every}, local_window={local_attention}, pre_ln=1, ffn_act={_mb_act}")
        # Final norm (applied after all layers in pre-LN models)
        if "final_norm.weight" in sd:
            writer.add_tensor("final_norm.weight", f32(sd["final_norm.weight"]))

    # Encoder layers
    for i in range(config.num_hidden_layers):
        if is_gte_new:
            pfx = f"encoder.layer.{i}"

            # Pre-attention norm
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.weight", f32(sd[f"{pfx}.attn_ln.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.bias", f32(sd[f"{pfx}.attn_ln.bias"]))

            # Pre-FFN norm
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.weight", f32(sd[f"{pfx}.mlp_ln.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.bias", f32(sd[f"{pfx}.mlp_ln.bias"]))

            # Fused QKV with bias → split Q/K/V
            qkv_w = sd[f"{pfx}.attention.qkv_proj.weight"]
            qkv_b = sd[f"{pfx}.attention.qkv_proj.bias"]
            H = qkv_w.shape[1]
            writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.weight", wt(qkv_w[:H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.bias", f32(qkv_b[:H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.weight", wt(qkv_w[H:2*H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.bias", f32(qkv_b[H:2*H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.weight", wt(qkv_w[2*H:]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.bias", f32(qkv_b[2*H:]))

            # Attention output
            writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.weight", wt(sd[f"{pfx}.attention.o_proj.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.bias", f32(sd[f"{pfx}.attention.o_proj.bias"]))

            # GeGLU FFN: store FUSED gate_up for ggml_geglu (single matmul + fused op)
            # HF GatedMLP splits as (up, gate) — first=up, second=gate
            # ggml_geglu does gelu(first) * second — expects first=gate, second=up
            # So we swap the halves: [gate; up] for ggml_geglu
            ug = sd[f"{pfx}.mlp.up_gate_proj.weight"]  # [2*inter, H]
            half = ug.shape[0] // 2
            swapped = torch.cat([ug[half:], ug[:half]], dim=0)  # [gate; up]
            writer.add_tensor(f"{LP}.{i}.ffn_up_gate.weight", f32(swapped))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.mlp.down_proj.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.bias", f32(sd[f"{pfx}.mlp.down_proj.bias"]))

        elif is_modernbert:
            pfx = f"layers.{i}"

            # Pre-attention norm (layer 0 may not have it)
            if f"{pfx}.attn_norm.weight" in sd:
                writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.weight", f32(sd[f"{pfx}.attn_norm.weight"]))

            # Pre-FFN norm
            if f"{pfx}.mlp_norm.weight" in sd:
                writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.weight", f32(sd[f"{pfx}.mlp_norm.weight"]))

            # Split QKV into separate Q/K/V
            qkv = sd[f"{pfx}.attn.Wqkv.weight"]
            H = qkv.shape[1]
            writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.weight", f32(qkv[:H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.weight", f32(qkv[H:2*H]))
            writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.weight", f32(qkv[2*H:]))

            # Attention output
            writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.weight", wt(sd[f"{pfx}.attn.Wo.weight"]))

            # GeGLU FFN: store FUSED Wi [2*intermediate, H] for ggml_geglu
            wi = sd[f"{pfx}.mlp.Wi.weight"]  # [2*inter, H]
            writer.add_tensor(f"{LP}.{i}.ffn_up_gate.weight", f32(wi))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.mlp.Wo.weight"]))

        elif is_jina_v2 or is_nomic:
            pfx = f"encoder.layers.{i}"

            # Layer norms: pre-attention (norm1) and pre-FFN (norm2)
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.weight", f32(sd[f"{pfx}.norm1.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.bias", f32(sd[f"{pfx}.norm1.bias"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.weight", f32(sd[f"{pfx}.norm2.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.bias", f32(sd[f"{pfx}.norm2.bias"]))

            if is_jina_v2:
                # Jina v2: fused QKV under mixer.Wqkv (with bias), GELU FFN
                qkv = sd[f"{pfx}.mixer.Wqkv.weight"]
                H = qkv.shape[1]
                writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.weight", wt(qkv[:H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.weight", wt(qkv[H:2*H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.weight", wt(qkv[2*H:]))
                # Jina v2 has bias on QKV
                qkv_b = sd[f"{pfx}.mixer.Wqkv.bias"]
                writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.bias", f32(qkv_b[:H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.bias", f32(qkv_b[H:2*H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.bias", f32(qkv_b[2*H:]))
                # Attention output (with bias)
                writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.weight", wt(sd[f"{pfx}.mixer.out_proj.weight"]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.bias", f32(sd[f"{pfx}.mixer.out_proj.bias"]))
                # Standard GELU FFN (fc1/fc2 with biases, no gate)
                writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.weight", wt(sd[f"{pfx}.mlp.fc1.weight"]))
                writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.bias", f32(sd[f"{pfx}.mlp.fc1.bias"]))
                writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.mlp.fc2.weight"]))
                writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.bias", f32(sd[f"{pfx}.mlp.fc2.bias"]))
            else:
                # NomicBERT: fused QKV under attn.Wqkv (bias optional, present in v2-moe)
                qkv = sd[f"{pfx}.attn.Wqkv.weight"]
                H = qkv.shape[1]
                writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.weight", wt(qkv[:H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.weight", wt(qkv[H:2*H]))
                writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.weight", wt(qkv[2*H:]))
                # QKV bias (split like weight)
                qkv_bias_key = f"{pfx}.attn.Wqkv.bias"
                if qkv_bias_key in sd:
                    qkv_b = sd[qkv_bias_key]
                    writer.add_tensor(f"{LP}.{i}.{TN['attn_q']}.bias", f32(qkv_b[:H]))
                    writer.add_tensor(f"{LP}.{i}.{TN['attn_k']}.bias", f32(qkv_b[H:2*H]))
                    writer.add_tensor(f"{LP}.{i}.{TN['attn_v']}.bias", f32(qkv_b[2*H:]))
                # Attention output
                writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.weight", wt(sd[f"{pfx}.attn.out_proj.weight"]))
                out_proj_bias_key = f"{pfx}.attn.out_proj.bias"
                if out_proj_bias_key in sd:
                    writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.bias", f32(sd[out_proj_bias_key]))

                # FFN: detect MoE vs dense per layer
                router_key = f"{pfx}.mlp.router.layer.weight"
                if router_key in sd:
                    # MoE layer: router + stacked expert weights
                    n_exp = getattr(config, "num_experts", 8)
                    inter = getattr(config, "n_inner", None) or getattr(config, "intermediate_size", None) or H * 4
                    hidden = H

                    # Router gate: [n_exp, hidden]
                    writer.add_tensor(f"{LP}.{i}.ffn.moe_gate.weight", wt(sd[router_key]))

                    # Expert fc1 (up): [n_exp * inter, hidden] → [n_exp, inter, hidden]
                    w1 = sd[f"{pfx}.mlp.experts.mlp.w1"]
                    w1 = w1.reshape(n_exp, inter, hidden)
                    writer.add_tensor(f"{LP}.{i}.ffn.expert_fc1.weight", wt(w1))

                    # Expert fc2 (down): [n_exp * inter, hidden] → transpose to [n_exp, hidden, inter]
                    # ggml needs [inter, hidden, n_exp] so we store numpy [n_exp, hidden, inter]
                    w2 = sd[f"{pfx}.mlp.experts.mlp.w2"]
                    w2 = w2.reshape(n_exp, inter, hidden).permute(0, 2, 1).contiguous()
                    writer.add_tensor(f"{LP}.{i}.ffn.expert_fc2.weight", wt(w2))

                    # MoE output bias (optional)
                    bias_key = f"{pfx}.mlp.experts.bias"
                    if bias_key in sd:
                        writer.add_tensor(f"{LP}.{i}.ffn.moe_bias", f32(sd[bias_key]))

                    if i == 0 or (hasattr(config, 'moe_every_n_layers') and i == config.moe_every_n_layers - 1):
                        print(f"    layer {i}: MoE ({n_exp} experts, inter={inter})")

                elif f"{pfx}.mlp.fc11.weight" in sd:
                    # SwiGLU dense FFN (NomicBERT v1 / v2 gated layers)
                    # HF NomicBERT: y = fc11(x) * activation(fc12(x))
                    #   fc11 = value/up (no activation), fc12 = gate (silu applied)
                    writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.weight", wt(sd[f"{pfx}.mlp.fc11.weight"]))
                    writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.mlp.fc2.weight"]))
                    writer.add_tensor(f"{LP}.{i}.ffn_gate.weight", wt(sd[f"{pfx}.mlp.fc12.weight"]))

                elif f"{pfx}.mlp.fc1.weight" in sd:
                    # Standard GELU dense FFN (NomicBERT v2 non-MoE layers)
                    writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.weight", wt(sd[f"{pfx}.mlp.fc1.weight"]))
                    if f"{pfx}.mlp.fc1.bias" in sd:
                        writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.bias", f32(sd[f"{pfx}.mlp.fc1.bias"]))
                    writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.mlp.fc2.weight"]))
                    if f"{pfx}.mlp.fc2.bias" in sd:
                        writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.bias", f32(sd[f"{pfx}.mlp.fc2.bias"]))

                else:
                    raise ValueError(f"NomicBERT layer {i}: unknown FFN layout (no fc11, fc1, or router found)")

        else:
            # BERT / DeBERTa / MPNet layer prefix
            # DeBERTa prefix may be stripped by HF loader — check both
            if is_deberta and f"deberta.encoder.layer.0.attention.self.query_proj.weight" in sd:
                pfx = f"deberta.encoder.layer.{i}"
            else:
                pfx = f"encoder.layer.{i}"

            if is_mpnet:
                ln1_key = f"{pfx}.attention.LayerNorm"
            else:
                ln1_key = f"{pfx}.attention.output.LayerNorm"

            # Post-attention LayerNorm
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.weight", f32(sd[f"{ln1_key}.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln1']}.bias", f32(sd[f"{ln1_key}.bias"]))

            # Attention Q/K/V
            if is_mpnet:
                for proj, hf_name in [("attn_q", "attn.q"), ("attn_k", "attn.k"), ("attn_v", "attn.v")]:
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.weight", wt(sd[f"{pfx}.attention.{hf_name}.weight"]))
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.bias", f32(sd[f"{pfx}.attention.{hf_name}.bias"]))
                attn_o_key = f"{pfx}.attention.attn.o"
            elif is_deberta:
                for proj, hf_name in [("attn_q", "query_proj"), ("attn_k", "key_proj"), ("attn_v", "value_proj")]:
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.weight", wt(sd[f"{pfx}.attention.self.{hf_name}.weight"]))
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.bias", f32(sd[f"{pfx}.attention.self.{hf_name}.bias"]))
                attn_o_key = f"{pfx}.attention.output.dense"
            else:
                for proj, hf_name in [("attn_q", "query"), ("attn_k", "key"), ("attn_v", "value")]:
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.weight", wt(sd[f"{pfx}.attention.self.{hf_name}.weight"]))
                    writer.add_tensor(f"{LP}.{i}.{TN[proj]}.bias", f32(sd[f"{pfx}.attention.self.{hf_name}.bias"]))
                attn_o_key = f"{pfx}.attention.output.dense"

            # Attention output
            writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.weight", wt(sd[f"{attn_o_key}.weight"]))
            if f"{attn_o_key}.bias" in sd:
                writer.add_tensor(f"{LP}.{i}.{TN['attn_o']}.bias", f32(sd[f"{attn_o_key}.bias"]))

            # Post-FFN LayerNorm
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.weight", f32(sd[f"{pfx}.output.LayerNorm.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ln2']}.bias", f32(sd[f"{pfx}.output.LayerNorm.bias"]))

            # FFN
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.weight", wt(sd[f"{pfx}.intermediate.dense.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_up']}.bias", f32(sd[f"{pfx}.intermediate.dense.bias"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.weight", wt(sd[f"{pfx}.output.dense.weight"]))
            writer.add_tensor(f"{LP}.{i}.{TN['ffn_down']}.bias", f32(sd[f"{pfx}.output.dense.bias"]))

        print(f"  {LP}.{i}: ok")

    # Pooler (optional).
    # HF uses the checkpoint pooler for scoring in exactly two head shapes:
    #   (a) BertForSequenceClassification: 1-layer classifier over
    #       tanh(BertPooler(CLS)) — folded below into the runtime's 2-layer
    #       head (classifier.dense = pooler.dense, tanh, classifier.out_proj =
    #       classifier), which is HF-exact. The shipped ms-marco GGUFs
    #       predated this and scored raw dot(CLS, w) — see PLAN G7c.
    #   (b) DeBERTa ContextPooler (act = config.pooler_hidden_act, gelu):
    #       emitted as pooler.weight/bias; the runtime applies gelu.
    # A 2-layer RobertaClassificationHead reads CLS directly — HF never runs
    # the backbone pooler there, so emitting it would make the runtime apply
    # a pooler HF does not: suppress. Non-reranker embedding models keep the
    # historical emit (unused by the embed paths, which pool pre-pooler CLS).
    _is_deberta = str(getattr(config, "model_type", "")).startswith("deberta")
    _bert_pooler_folded = (has_classifier_1layer and not _is_deberta
                           and "pooler.dense.weight" in sd
                           and "pooler.dense.bias" in sd)
    if ("pooler.dense.weight" in sd and (has_classifier or not ollama_mode)
            and not _bert_pooler_folded and not has_classifier_2layer):
        writer.add_tensor("pooler.weight", f32(sd["pooler.dense.weight"]))
        writer.add_tensor("pooler.bias", f32(sd["pooler.dense.bias"]))
        # BertPooler hardcodes nn.Tanh; only DeBERTa's ContextPooler reads
        # pooler_hidden_act from config (gelu). The old unconditional
        # getattr(..., "gelu") recorded the wrong act for BERT-family.
        pooler_act = getattr(config, "pooler_hidden_act", "gelu") if _is_deberta else "tanh"
        writer.add_string("bert.pooler_act", pooler_act)
        print(f"  pooler: ok (act={pooler_act})")

    # Optional retrieval heads (sparse/colbert: CrispEmbed-only; classifier: always)
    if not ollama_mode:
        if has_sparse_head:
            _sp_w = sd["sparse_linear.weight"]
            if _sp_w.shape[1] != config.hidden_size and not args.allow_shape_mismatch:
                print(f"  WARNING: sparse_linear shape {list(_sp_w.shape)} does not match "
                      f"hidden_size={config.hidden_size} — skipping (use --allow-shape-mismatch to force)")
            else:
                writer.add_tensor("sparse_linear.weight", f32(_sp_w))
                if "sparse_linear.bias" in sd:
                    writer.add_tensor("sparse_linear.bias", f32(sd["sparse_linear.bias"]))
                print("  sparse_linear: ok")
        if has_colbert_head:
            _cb_w = sd["colbert_linear.weight"]
            if _cb_w.shape[1] != config.hidden_size and not args.allow_shape_mismatch:
                print(f"  WARNING: colbert_linear shape {list(_cb_w.shape)} does not match "
                      f"hidden_size={config.hidden_size} — skipping (use --allow-shape-mismatch to force)")
            else:
                writer.add_tensor("colbert_linear.weight", f32(_cb_w))
                if "colbert_linear.bias" in sd:
                    writer.add_tensor("colbert_linear.bias", f32(sd["colbert_linear.bias"]))
                print("  colbert_linear: ok")
    # Classifier heads always included (reranker needs them in both formats)
    if True:
        if has_classifier_2layer:
            writer.add_tensor("classifier.dense.weight",    f32(sd["classifier.dense.weight"]))
            if "classifier.dense.bias" in sd:
                writer.add_tensor("classifier.dense.bias",      f32(sd["classifier.dense.bias"]))
            writer.add_tensor("classifier.out_proj.weight", f32(sd["classifier.out_proj.weight"]))
            if "classifier.out_proj.bias" in sd:
                writer.add_tensor("classifier.out_proj.bias", f32(sd["classifier.out_proj.bias"]))
            # Optional LayerNorm between dense and out_proj (CrossEncoder heads)
            if "classifier.ln.weight" in sd:
                writer.add_tensor("classifier.ln.weight", f32(sd["classifier.ln.weight"]))
                if "classifier.ln.bias" in sd:
                    writer.add_tensor("classifier.ln.bias", f32(sd["classifier.ln.bias"]))
            # Activation: tanh (Roberta default) or gelu (CrossEncoder/Ettin)
            if _ce_classifier_act != "tanh":
                writer.add_string("bert.classifier_act", _ce_classifier_act)
            _ln_str = "+LN" if "classifier.ln.weight" in sd else ""
            _act_str = _ce_classifier_act
            print(f"  classifier (2-layer{_ln_str}, act={_act_str}): ok")
        elif has_classifier_1layer:
            if _bert_pooler_folded:
                # BertForSequenceClassification scores
                # classifier(tanh(pooler(CLS))): structurally the runtime's
                # 2-layer head (dense -> tanh -> out_proj). Emit it as such.
                writer.add_tensor("classifier.dense.weight", f32(sd["pooler.dense.weight"]))
                writer.add_tensor("classifier.dense.bias", f32(sd["pooler.dense.bias"]))
                writer.add_tensor("classifier.out_proj.weight", f32(sd["classifier.weight"]))
                if "classifier.bias" in sd:
                    writer.add_tensor("classifier.out_proj.bias", f32(sd["classifier.bias"]))
                print("  classifier (1-layer + BertPooler tanh, folded to 2-layer): ok")
            else:
                writer.add_tensor("classifier.weight", f32(sd["classifier.weight"]))
                if "classifier.bias" in sd:
                    writer.add_tensor("classifier.bias", f32(sd["classifier.bias"]))
                print("  classifier (1-layer): ok")

        # NER token classification head
        if has_ner_classifier:
            num_labels = sd["classifier.weight"].shape[0]
            writer.add_tensor("ner.classifier.weight", f32(sd["classifier.weight"]))
            if "classifier.bias" in sd:
                writer.add_tensor("ner.classifier.bias", f32(sd["classifier.bias"]))
            writer.add_uint32("ner.num_labels", num_labels)
            # Write label names from config.id2label
            labels = []
            for i in range(num_labels):
                label = config.id2label.get(i, config.id2label.get(str(i), f"LABEL_{i}"))
                labels.append(str(label))
            writer.add_array("ner.labels", labels)
            print(f"  NER classifier: {num_labels} labels {labels}")

        # SPLADE MLM head (cls.predictions.transform + decoder)
        has_mlm = "cls.predictions.transform.dense.weight" in sd
        if has_mlm:
            writer.add_tensor("mlm_transform.weight", f32(sd["cls.predictions.transform.dense.weight"]))
            writer.add_tensor("mlm_transform.bias", f32(sd["cls.predictions.transform.dense.bias"]))
            writer.add_tensor("mlm_ln.weight", f32(sd["cls.predictions.transform.LayerNorm.weight"]))
            writer.add_tensor("mlm_ln.bias", f32(sd["cls.predictions.transform.LayerNorm.bias"]))
            # Decoder bias (decoder weight is tied to token_embd)
            if "cls.predictions.bias" in sd:
                writer.add_tensor("mlm_bias", f32(sd["cls.predictions.bias"]))
            writer.add_uint32("bert.has_mlm_head", 1)
            print("  MLM/SPLADE head: ok")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    import os
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nWrote {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
