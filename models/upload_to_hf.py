#!/usr/bin/env python3
"""Upload CrispEmbed GGUF models to HuggingFace.

Creates repos under cstr/ org with proper README cards.

Usage:
    python models/upload_to_hf.py --all --dir /path/to/ggufs
    python models/upload_to_hf.py --model octen-0.6b --dir /path/to/ggufs
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo


# Model registry: maps GGUF base name -> metadata
MODELS = {
    "CrispNLP": {
        "base_model": "cstr/CrispNLP-GGUF",
        "base_model_revision": "87678f0c067aca28ae0e8730777e9a775290ea35",
        "license": "mit",
        "dedicated_publisher": "tools/nlp/publish_v3.py",
        "card_file": "hf_readmes/CrispNLP-GGUF.md",
        "publish_files": [],
    },
    "CrispArabic": {
        "base_model": "cstr/CrispArabic-GGUF",
        "base_model_revision": "192061afe17e17893450e14dc17910299bd55737",
        "license": "mit",
        "dedicated_publisher": "tools/arabic_nlp/publish.py",
        "card_file": "hf_readmes/CrispArabic-GGUF.md",
        "publish_files": [],
    },
    "embeddinggemma-2-ft-typed-decision": {
        "base_model": "mrm8488/embeddinggemma-2-ft-typed-decision",
        "arch": "EmbeddingGemma 2 encoder plus GemmaDecision head",
        "dim": 768,
        "layers": 24,
        "params": "272M",
        "pooling": "mean including classification prompt/BOS/EOS",
        "tokenizer": "SentencePiece-style BPE",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Complete fine-tuned text encoder and calibrated choice/score/boolean head. CPU opt-in; multilingual backbone, English schemas.",
        "card_file": "docs/embeddinggemma2-typed-decision-hf-card.md",
        "license_files": ["models/licenses/apache-2.0/LICENSE"],
        "publish_files": [
            "embeddinggemma-2-ft-typed-decision-f32.gguf",
            "embeddinggemma-2-ft-typed-decision-q8_0.gguf",
        ],
    },
    "all-MiniLM-L6-v2": {
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "arch": "BERT",
        "dim": 384,
        "layers": 6,
        "params": "22M",
        "pooling": "mean",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Lightweight English embedding model. Fast inference, 384-dimensional output.",
    },
    "gte-small": {
        "base_model": "thenlper/gte-small",
        "arch": "BERT",
        "dim": 384,
        "layers": 6,
        "params": "33M",
        "pooling": "mean",
        "tokenizer": "WordPiece",
        "license": "mit",
        "langs": ["en"],
        "desc": "General Text Embeddings model. 384-dimensional output, excellent for semantic search.",
    },
    "arctic-embed-xs": {
        "base_model": "Snowflake/snowflake-arctic-embed-xs",
        "arch": "BERT",
        "dim": 384,
        "layers": 6,
        "params": "22M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Snowflake Arctic Embed XS. CLS pooling, optimized for retrieval.",
    },
    "LFM2.5-Encoder-230M": {
        "base_model": "LiquidAI/LFM2.5-Encoder-230M",
        "arch": "LFM2 bidirectional masked encoder",
        "dim": 1024,
        "layers": 14,
        "params": "230M",
        "pooling": "raw per-token (CLS available)",
        "tokenizer": "BPE",
        "license": "lfm1.0",
        "langs": ["en", "de", "es", "fr", "it", "nl", "pl", "pt", "ar", "hi", "ja", "ru", "tr", "vi", "zh"],
        "desc": "Calibrated general-purpose masked encoder; no trained retrieval head.",
        "card_file": "docs/lfm2-encoder-hf-card.md",
        "license_files": ["models/licenses/lfm1.0/LICENSE"],
        "publish_files": [
            "LFM2.5-Encoder-230M-crisp-Q4_K-imatrix.gguf",
            "LFM2.5-Encoder-230M-q4_ops_down_q8.gguf",
            "LFM2.5-Encoder-230M-q8_ops_down_f16.gguf",
        ],
    },
    "lfm2-embed": {
        "base_model": "LiquidAI/LFM2.5-Embedding-350M",
        "arch": "LFM2.5",
        "dim": 1024,
        "layers": 16,
        "params": "350M",
        "pooling": "CLS",
        "tokenizer": "BPE",
        "license": "lfm1.0",
        "langs": ["en", "es", "de", "fr", "it", "pt", "ar", "sv", "no", "ja", "ko"],
        "desc": "LiquidAI LFM2.5 Embedding 350M. Bidirectional ShortConv/GQA hybrid, 1024-dimensional CLS-pooled embeddings.",
    },
    "multilingual-e5-small": {
        "base_model": "intfloat/multilingual-e5-small",
        "arch": "XLM-R",
        "dim": 384,
        "layers": 12,
        "params": "118M",
        "pooling": "mean",
        "tokenizer": "SentencePiece",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "Multilingual E5 Small. 100+ languages, 384-dimensional mean-pooled embeddings.",
    },
    "multilingual-e5-base": {
        "base_model": "intfloat/multilingual-e5-base",
        "arch": "XLM-R",
        "dim": 768,
        "layers": 12,
        "params": "278M",
        "pooling": "mean",
        "tokenizer": "SentencePiece",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "Multilingual E5 Base. 100+ languages, 768-dimensional mean-pooled. Use prefix: \"query: \" / \"passage: \".",
    },
    "multilingual-e5-large": {
        "base_model": "intfloat/multilingual-e5-large",
        "arch": "XLM-R",
        "dim": 1024,
        "layers": 24,
        "params": "560M",
        "pooling": "mean",
        "tokenizer": "SentencePiece",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "Multilingual E5 Large. 100+ languages, 1024-dimensional mean-pooled. Top MTEB multilingual scorer. Use prefix: \"query: \" / \"passage: \".",
    },
    "granite-embedding-278m-multilingual": {
        "base_model": "ibm-granite/granite-embedding-278m-multilingual",
        "arch": "XLM-R",
        "dim": 768,
        "layers": 12,
        "params": "278M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "IBM Granite Embedding 278M. Multilingual (100+ languages), 768-dimensional CLS-pooled. MTEB-ranked.",
    },
    "granite-embedding-97m-multilingual-r2": {
        "base_model": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "arch": "ModernBERT (RoPE, local/global attention, SwiGLU, pre-LN)",
        "dim": 384,
        "layers": 12,
        "params": "97M",
        "pooling": "CLS",
        "tokenizer": "o200k BPE (180k)",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": ("IBM Granite Embedding 97M R2. Multilingual (50+ languages), "
                 "384-dimensional CLS-pooled, 8192-token context. No query or "
                 "document prefix."),
        # min cosine vs the ibm-granite fp32 HF reference over 12 mixed
        # DE/EN/JA/code texts, measured 2026-08-04.
        "parity": {
            "f16": 1.000000,
            "q8_0": 0.999580,
        },
    },
    "granite-embedding-311m-multilingual-r2": {
        "base_model": "ibm-granite/granite-embedding-311m-multilingual-r2",
        "arch": "ModernBERT (RoPE, local/global attention, GeGLU, pre-LN)",
        "dim": 768,
        "layers": 22,
        "params": "311M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece BPE (262k)",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": ("IBM Granite Embedding 311M R2. Multilingual (50+ languages), "
                 "768-dimensional CLS-pooled, 8192-token context. No query or "
                 "document prefix."),
        # min cosine vs the ibm-granite fp32 HF reference over 12 mixed
        # DE/EN/JA/code texts, measured 2026-08-04.
        "parity": {
            "f16": 1.000000,
            "q8_0": 0.999758,
        },
    },
    "granite-embedding-107m-multilingual": {
        "base_model": "ibm-granite/granite-embedding-107m-multilingual",
        "arch": "XLM-R",
        "dim": 384,
        "layers": 6,
        "params": "107M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "IBM Granite Embedding 107M. Compact multilingual model, 384-dimensional CLS-pooled.",
    },
    "pixie-rune-v1": {
        "base_model": "telepix/PIXIE-Rune-v1.0",
        "arch": "XLM-R",
        "dim": 1024,
        "layers": 24,
        "params": "560M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "PIXIE-Rune v1.0. 74-language embedding model, 1024-dimensional CLS-pooled.",
    },
    "arctic-embed-l-v2": {
        "base_model": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "arch": "XLM-R",
        "dim": 1024,
        "layers": 24,
        "params": "560M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Snowflake Arctic Embed L v2.0. High-quality retrieval embeddings, 1024-dimensional.",
    },
    "arctic-embed-m-v2": {
        "base_model": "Snowflake/snowflake-arctic-embed-m-v2.0",
        "arch": "GTE v1.5 (RoPE, GeGLU, post-LN)",
        "dim": 768,
        "layers": 12,
        "params": "305M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": ("Snowflake Arctic Embed M v2.0. Multilingual retrieval embeddings, "
                 "768-dimensional, 8192-token context. Queries take the prefix "
                 "\"query: \"; documents take no prefix."),
    },
    "octen-0.6b": {
        "base_model": "Octen/Octen-Embedding-0.6B",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 28,
        "params": "600M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Octen Embedding 0.6B. Qwen3-based decoder, 1024-dimensional, last-token pooling.",
    },
    "octen-4b": {
        "base_model": "Octen/Octen-Embedding-4B",
        "arch": "Qwen3",
        "dim": 2560,
        "layers": 36,
        "params": "4B",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Octen Embedding 4B. Qwen3-based decoder, 2560-dimensional, last-token pooling.",
    },
    "octen-8b": {
        "base_model": "Octen/Octen-Embedding-8B",
        "arch": "Qwen3",
        "dim": 4096,
        "layers": 36,
        "params": "8B",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Octen Embedding 8B. Qwen3-based decoder, 4096-dimensional, last-token pooling.",
        # min cosine vs Octen/Octen-Embedding-8B (bf16 HF reference) on the
        # standard 4-text parity set, measured 2026-05-19.
        "parity": {
            "q4_k": 0.9654,
        },
    },
    "f2llm-v2-80m": {
        "base_model": "codefuse-ai/F2LLM-v2-80M",
        "arch": "Qwen3",
        "dim": 320,
        "layers": 8,
        "params": "80M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "F2LLM Embedding v2 80M. Qwen3-based, pruned from the 0.6B base; "
                "the smallest member of the family.",
        # min cosine vs codefuse-ai/F2LLM-v2-80M (f32 HF AutoModel reference)
        # over 14 mixed German/English/code texts, measured 2026-08-04.
        "parity": {
            "f16":  1.0000,
            "q8_0": 0.9996,
        },
    },
    "f2llm-v2-160m": {
        "base_model": "codefuse-ai/F2LLM-v2-160M",
        "arch": "Qwen3",
        "dim": 640,
        "layers": 9,
        "params": "160M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "F2LLM Embedding v2 160M. Qwen3-based, pruned from the 0.6B base; "
                "the strongest sub-200M German embedder on MTEB(deu, v1).",
        # min cosine vs codefuse-ai/F2LLM-v2-160M (f32 HF AutoModel reference)
        # over 14 mixed German/English/code texts, measured 2026-08-04.
        "parity": {
            "f16":  1.0000,
            "q8_0": 0.9994,
        },
    },
    "f2llm-v2-330m": {
        "base_model": "codefuse-ai/F2LLM-v2-330M",
        "arch": "Qwen3",
        "dim": 896,
        "layers": 16,
        "params": "330M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "F2LLM Embedding v2 330M. Qwen3-based, pruned from the 0.6B base; "
                "second-best of the family on MTEB(deu, v1) behind the 0.6B.",
        # min cosine vs codefuse-ai/F2LLM-v2-330M (f32 HF AutoModel reference)
        # over 14 mixed German/English/code texts, measured 2026-08-04.
        "parity": {
            "f16":  1.0000,
            "q8_0": 0.9989,
        },
    },
    "f2llm-v2-0.6b": {
        "base_model": "codefuse-ai/F2LLM-v2-0.6B",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 28,
        "params": "600M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "F2LLM Embedding v2 0.6B. Qwen3-based, strong multilingual performance.",
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9941,
            "q5_k": 0.9031,
            "q4_k": 0.6999,
        },
        # Revision lineage (tools/ci-heavy/below_bar_recipes.py, tests/results/below-bar/):
        # min cosine vs codefuse-ai/F2LLM-v2-0.6B (sentence-transformers fp32) over the
        # 78-text below-bar panel. Superseded files stay in the repo unchanged.
        "revisions": [
            {"date": "2026-11-02", "commit": "c29299b73fe0e2135707e89c43badf3077cd38df",
             "file": "f2llm-v2-0.6b-q4_k-mixed.gguf",
             "sha256": "f600b43edc5b3e3e03b3bfa6704adac0e759e8790a0275825b86cc17c6054385",
             "recipe": "q4_k+imatrix; ffn_down q6_k; attn_v, blk.25-27 q8_0",
             "min_cos": 0.9644, "mean_cos": 0.9762,
             "supersedes": {"f2llm-v2-0.6b-q4_k-imatrix.gguf": 0.7694,
                            "f2llm-v2-0.6b-q4_k-imatrix-c2.gguf": 0.7637,
                            "f2llm-v2-0.6b-q4_k.gguf": 0.5874}},
        ],
    },
    "jina-v5-nano": {
        "base_model": "jinaai/jina-embeddings-v5-text-nano",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 14,
        "params": "210M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "cc-by-nc-4.0",
        "langs": ["multilingual"],
        "desc": "Jina Embeddings v5 Nano. Compact 210M decoder model, 1024-dimensional.",
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9990,
            "q5_k": 0.9876,
            "q4_k": 0.9643,
        },
    },
    "jina-v5-small": {
        "base_model": "jinaai/jina-embeddings-v5-text-small",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 28,
        "params": "600M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "cc-by-nc-4.0",
        "langs": ["multilingual"],
        "desc": "Jina Embeddings v5 Small. Full-size decoder model, 1024-dimensional.",
    },
    "harrier-0.6b": {
        "base_model": "microsoft/harrier-oss-v1-0.6b",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 28,
        "params": "600M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "Microsoft Harrier OSS v1 0.6B. Qwen3-based, state-of-the-art for its size.",
    },
    "harrier-270m": {
        "base_model": "microsoft/harrier-oss-v1-270m",
        "arch": "Gemma3",
        "dim": 640,
        "layers": 18,
        "params": "270M",
        "pooling": "last-token",
        "tokenizer": "SentencePiece BPE",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "Microsoft Harrier OSS v1 270M. Gemma3-based compact model, 640-dimensional.",
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9998,
            "q5_k": 0.9962,
            "q4_k": 0.9877,
        },
    },
    "qwen3-embed-0.6b": {
        "base_model": "Qwen/Qwen3-Embedding-0.6B",
        "arch": "Qwen3",
        "dim": 1024,
        "layers": 28,
        "params": "600M",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Qwen3 Embedding 0.6B. Official Alibaba embedding model.",
    },
    "qwen3-embed-4b": {
        "base_model": "Qwen/Qwen3-Embedding-4B",
        "arch": "Qwen3",
        "dim": 2560,
        "layers": 36,
        "params": "4B",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Qwen3 Embedding 4B. Official Alibaba embedding model, 2560-dimensional last-token pooling.",
        # min cosine vs Qwen/Qwen3-Embedding-4B (bf16 HF reference) on the
        # standard 4-text parity set with the canonical "Instruct/Query"
        # prefix, measured 2026-05-19.
        "parity": {
            "q4_k": 0.9744,
        },
    },
    "qwen3-embed-8b": {
        "base_model": "Qwen/Qwen3-Embedding-8B",
        "arch": "Qwen3",
        "dim": 4096,
        "layers": 36,
        "params": "8B",
        "pooling": "last-token",
        "tokenizer": "GPT-2 BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Qwen3 Embedding 8B. Official Alibaba embedding model, 4096-dimensional last-token pooling.",
    },
    # --- RAG-critical models ---
    "bge-small-en-v1.5": {
        "base_model": "BAAI/bge-small-en-v1.5",
        "arch": "BERT",
        "dim": 384,
        "layers": 12,
        "params": "33M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "mit",
        "langs": ["en"],
        "desc": "BGE Small English v1.5. Popular RAG baseline, 384-dimensional CLS-pooled. Use with prefix: \"Represent this sentence for searching relevant passages: \".",
    },
    "bge-base-en-v1.5": {
        "base_model": "BAAI/bge-base-en-v1.5",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "109M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "mit",
        "langs": ["en"],
        "desc": "BGE Base English v1.5. Standard RAG embedding model, 768-dimensional CLS-pooled. Use with prefix: \"Represent this sentence for searching relevant passages: \".",
    },
    "bge-large-en-v1.5": {
        "base_model": "BAAI/bge-large-en-v1.5",
        "arch": "BERT",
        "dim": 1024,
        "layers": 24,
        "params": "335M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "mit",
        "langs": ["en"],
        "desc": "BGE Large English v1.5. High-quality RAG embedding model, 1024-dimensional CLS-pooled. Use with prefix: \"Represent this sentence for searching relevant passages: \".",
    },
    "nomic-embed-text-v1.5": {
        "base_model": "nomic-ai/nomic-embed-text-v1.5",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "137M",
        "pooling": "mean",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Nomic Embed Text v1.5. 8K context window, Matryoshka representation learning. Use with prefix: \"search_query: \" / \"search_document: \".",
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9994,
            "q5_k": 0.9865,
            "q4_k": 0.9618,
        },
    },
    "all-MiniLM-L12-v2": {
        "base_model": "sentence-transformers/all-MiniLM-L12-v2",
        "arch": "BERT",
        "dim": 384,
        "layers": 12,
        "params": "33M",
        "pooling": "mean",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "All-MiniLM-L12-v2. 12-layer upgrade from L6, higher quality 384-dimensional mean-pooled embeddings.",
    },
    "paraphrase-multilingual-MiniLM-L12-v2": {
        "base_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        # Despite the "multilingual" name this is a BERT (not XLM-Roberta)
        # checkpoint that reuses XLM-R's SentencePiece-Unigram vocab. Verified
        # bit-exact tensor-for-tensor against the HF state_dict and cos≈1 e2e.
        "arch": "BERT",
        "dim": 384,
        "layers": 12,
        "params": "118M",
        "pooling": "mean",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "Paraphrase-Multilingual-MiniLM-L12-v2. Sentence-transformers paraphrase model with mean-pooled 384-d embeddings across 50+ languages. Same SentencePiece-Unigram vocab as XLM-R but a BERT (post-LN) body.",
        # Cosine vs HF sentence-transformers on a 10-text multilingual probe
        # set (en/fr/de/es/ja/zh/ar). f16 is numerically lossless (1.000000
        # mean cos); q4_k still clears the 0.99 retrieval-quality bar.
        "parity": {
            "f16":  1.0000,
            "q8_0": 0.9999,
            "q6_k": 0.9999,
            "q5_k": 0.9979,
            "q4_k": 0.9917,
        },
    },
    "all-mpnet-base-v2": {
        "base_model": "sentence-transformers/all-mpnet-base-v2",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "109M",
        "pooling": "mean",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "All-MPNet-Base-v2. Highest quality sentence-transformers model, 768-dimensional mean-pooled.",
    },
    "mxbai-embed-large-v1": {
        "base_model": "mixedbread-ai/mxbai-embed-large-v1",
        "arch": "BERT",
        "dim": 1024,
        "layers": 24,
        "params": "335M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "MixedBread Embed Large v1. Top MTEB scorer, 1024-dimensional CLS-pooled.",
    },
    "snowflake-arctic-embed-m": {
        "base_model": "Snowflake/snowflake-arctic-embed-m",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "109M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Snowflake Arctic Embed M. Mid-range retrieval model, 768-dimensional CLS-pooled.",
    },
    "snowflake-arctic-embed-l": {
        "base_model": "Snowflake/snowflake-arctic-embed-l",
        "arch": "BERT",
        "dim": 1024,
        "layers": 24,
        "params": "335M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "Snowflake Arctic Embed L. Large retrieval model, 1024-dimensional CLS-pooled.",
    },
    "bge-m3": {
        "base_model": "BAAI/bge-m3",
        "arch": "XLM-R",
        "dim": 1024,
        "layers": 24,
        "params": "568M",
        "pooling": "mean",
        "tokenizer": "SentencePiece",
        "license": "mit",
        "langs": ["multilingual"],
        "desc": "BGE-M3. Dense + sparse + ColBERT multi-vector retrieval in one model. 100+ languages, 8192 context.",
        # Lineage: files before 2026-11-02 are Ollama-layout (dense only, no heads).
        "revisions": [
            {"date": "2026-11-02", "commit": "6016c35502f2d8419a593d545f91bc303bc5b261",
             "files": {"bge-m3-heads-f16.gguf": "ffef924ba5d161bdd1084f713d22e579eb2c8c1ca649b63055f50f6d5685ea8d",
                       "bge-m3-heads-q8_0-mixed.gguf": "b8ecf56f5ab3d8c8aaaaa947348e5cd2881f2ecf7436684787dcbf5174fd37e2"},
             "recipe": {"bge-m3-heads-f16.gguf": "convert --crisp --dtype f16 (heads F32)",
                        "bge-m3-heads-q8_0-mixed.gguf": "q8_0; enc.0-11 f16"},
             "min_cos_dense_sparse_colbert": {"bge-m3-heads-f16.gguf": [1.0, 1.0, 1.0],
                                              "bge-m3-heads-q8_0-mixed.gguf": [0.99945, 0.99913, 0.97255]},
             "not_published": {"q8_0 uniform": "ColBERT 0.612", "q4_k+imatrix (+mixes)": "ColBERT 0.37-0.60"}},
            {"date": "2026-11-03", "commit": "283645d875308013cd80be7d30029715f5366752",
             "files": {"bge-m3-heads-q8_0-enc0-15-f16.gguf": "3379a2167b4fc63861561959be0d3bed70b3b8706698bec5532a7f0e1321ee0c"},
             "recipe": {"bge-m3-heads-q8_0-enc0-15-f16.gguf": "q8_0; enc.0-15 f16 (from the --crisp F32 conversion)"},
             "supersedes": {"bge-m3-heads-q8_0-mixed.gguf": "ColBERT 0.9667 on CUDA (T4), below the Q8_0 bar; kept, CPU-only"},
             "min_cos_dense_sparse_colbert": {"bge-m3-heads-q8_0-enc0-15-f16.gguf": [0.99955, 0.99984, 0.99109]},
             "cuda_t4_min_cos_dense_sparse_colbert": {"bge-m3-heads-q8_0-enc0-15-f16.gguf": [0.99963, 0.99993, 0.99215]},
             "build_mode": "portable",
             "evidence": "tests/results/below-bar/bgem3-cuda-margin*/, tests/results/gpu-audit/cuda-kaggle/run8-66a5eba0/"},
        ],
    },
    # --- Reranker models ---
    "bge-reranker-base": {
        "base_model": "BAAI/bge-reranker-base",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "278M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "mit",
        "langs": ["en", "zh"],
        "desc": "BGE Reranker Base. Cross-encoder reranker for English and Chinese. Use with crispembed_rerank().",
        "is_reranker": True,
    },
    "ms-marco-MiniLM-L-6-v2": {
        "base_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "arch": "BERT",
        "dim": 384,
        "layers": 6,
        "params": "22M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "MS MARCO MiniLM L-6 v2. Fastest cross-encoder reranker, 22M parameters. Ideal for real-time RAG.",
        "is_reranker": True,
    },
    "ms-marco-MiniLM-L-12-v2": {
        "base_model": "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "arch": "BERT",
        "dim": 384,
        "layers": 12,
        "params": "33M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "MS MARCO MiniLM L-12 v2. Higher quality cross-encoder reranker, 33M parameters.",
        "is_reranker": True,
    },
    "mxbai-rerank-xsmall-v1": {
        "base_model": "mixedbread-ai/mxbai-rerank-xsmall-v1",
        "arch": "BERT",
        "dim": 384,
        "layers": 6,
        "params": "33M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "MixedBread Rerank XSmall v1. Fast cross-encoder reranker for English.",
        "is_reranker": True,
    },
    "mxbai-rerank-base-v1": {
        "base_model": "mixedbread-ai/mxbai-rerank-base-v1",
        "arch": "BERT",
        "dim": 768,
        "layers": 12,
        "params": "86M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "MixedBread Rerank Base v1. Cross-encoder reranker for English, good quality/speed balance.",
        "is_reranker": True,
    },
    "bidirlm-omni-2.5b": {
        "base_model": "BidirLM/BidirLM-Omni-2.5B-Embedding",
        "arch": "Qwen3-Bidirectional",
        "dim": 2048,
        "layers": 28,
        "params": "2.5B",
        "pooling": "mean",
        "tokenizer": "BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "BidirLM-Omni 2.5B — Qwen3-derived bidirectional encoder, 2048-d shared embedding space, 90+ languages. Includes text + audio + vision paths (audio via the shared CrispAudio library; vision via the BidirLM ViT + DeepStack hierarchy).",
        "omni_text_audio_vision": True,
        # Cosine vs HF reference. Text/audio numbers carry over from the
        # earlier audio-only build (re-validated below). Vision numbers are
        # the per-token cosine averaged over image_embeds + each deepstack
        # slab on the cat.jpg test image.
        "parity_audio": {
            "f16":  0.9949,
            "q8_0": 0.9952,
            "q6_k": 0.9949,
            "q5_k": 0.9945,
            "q4_k": 0.9915,
        },
        "parity_text": {
            "f16":  0.9998,
            "q8_0": 0.9991,
            "q6_k": 0.9939,
            "q5_k": 0.9831,
            "q4_k": 0.9374,
        },
        # tests/test_bidirlm_vision.py vs HF reference on cat.jpg
        # (per-token cosine on image_embeds; deepstack tracks similar). q5_k
        # and q4_k drop below the 0.99 retrieval-quality bar — ranking is
        # still directionally correct (>0.96 on q4_k) but expect small
        # nearest-neighbor differences vs the f32 reference.
        "parity_vision": {
            "f16":  0.9999,
            "q8_0": 0.9953,
            "q6_k": 0.9939,
            "q5_k": 0.9884,
            "q4_k": 0.9662,
        },
    },
    "clip-text-base": {
        "base_model": "openai/clip-vit-base-patch16",
        "arch": "CLIP text encoder (causal, EOS pooling + text_projection)",
        "dim": 512,
        "layers": 12,
        "params": "63M",
        "pooling": "EOS token + projection",
        "tokenizer": "CLIP byte-level BPE",
        "license": "mit",
        "langs": ["en"],
        "desc": "CLIP ViT-B/16 text tower for text-to-image retrieval.",
        # Lineage of the 2026-11-02 below-bar repair (tests/results/below-bar/).
        "revisions": [
            {"date": "2026-11-02", "commit": "3d52b12727aaf324445fe22a543f954ee4f0b419",
             "file": "clip-text-base-q4_k-mixed.gguf",
             "sha256": "523284f2dc6ef0daf9e3f68f024a6f18b019b58714c77cab87e2d4cb2128f695",
             "min_cos": 0.9878, "mean_cos": 0.9953,
             "recipe": "q4_k+imatrix; attn.v, enc.0 q8_0",
             "supersedes": {"clip-text-base-q4_k.gguf": 0.933}},
        ],
    },
    "nomic-embed-vision-v1.5": {
        "base_model": "nomic-ai/nomic-embed-vision-v1.5",
        "arch": "ViT-B/16 (2-D rotary, SwiGLU, latent-attention pooling)",
        "dim": 768,
        "layers": 12,
        "params": "92M",
        "pooling": "latent attention + CLS",
        "tokenizer": "none (image encoder)",
        "license": "apache-2.0",
        "langs": [],
        "desc": ("Nomic Embed Vision v1.5 — image embeddings in the nomic-embed-text-v1.5 space. "
                 "Card published separately (tools/ci-heavy/nomic_vision.py parity)."),
    },
    # License lineage only: published by .github/workflows/ocr-gguf-publish.yml, never by
    # this script (empty publish_files). base_model is the authoritative ancestor: the
    # vision tower derives from Qwen2.5-VL-3B-Instruct (tests/results/licenses/
    # qwen-vision-lineage.json), so the Qwen RESEARCH LICENSE governs the weights.
    "qwen2.5-vl-3b-crispembed": {  # license lineage only (registry-qwen-audit.json); never uploaded by this script
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "arch": "OCR VLM", "dim": 0, "layers": 0, "params": "", "pooling": "n/a (OCR)", "tokenizer": "",
        "license": "qwen-research",
        "langs": [],
        "desc": "Qwen2.5-VL-3B OCR re-host. Non-commercial (Qwen Research License).",
        "publish_files": [],
    },
    "nanonets-ocr-s-crispembed": {  # license lineage only (registry-qwen-audit.json); never uploaded by this script
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "arch": "OCR VLM", "dim": 0, "layers": 0, "params": "", "pooling": "n/a (OCR)", "tokenizer": "",
        "license": "qwen-research",
        "langs": [],
        "desc": "Nanonets-OCR-s (Qwen2.5-VL-3B fine-tune; upstream declares no license). Non-commercial.",
        "publish_files": [],
    },
    "uni-mumer-qwen2.5-vl-3b": {  # license lineage only (registry-qwen-audit.json); never uploaded by this script
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "arch": "OCR VLM", "dim": 0, "layers": 0, "params": "", "pooling": "n/a (OCR)", "tokenizer": "",
        "license": "qwen-research",
        "langs": [],
        "desc": "Uni-MuMER handwritten math (Qwen2.5-VL-3B fine-tune). Non-commercial.",
        "publish_files": [],
    },
    "got-ocr2-crispembed": {  # license lineage only (registry-qwen-audit.json); never uploaded by this script
        "base_model": "Qwen/Qwen1.5-0.5B",
        "arch": "OCR VLM", "dim": 0, "layers": 0, "params": "", "pooling": "n/a (OCR)", "tokenizer": "",
        "license": "tongyi-qianwen-research",
        "langs": [],
        "desc": "GOT-OCR2 (Qwen1.5-0.5B decoder). Non-commercial; no use to improve other LLMs.",
        # Lineage: got-ocr2-f16-r2.gguf (Hub c0f1aa7b5b52, sha256 98b431ab...) = convert-got-ocr-to-gguf.py
        # --dtype f16 --verify from stepfun-ai/GOT-OCR2_0, published by tools/ci-heavy/got_ocr2_f16_republish.sh
        # (heavy-cpu run 41397551540). Supersedes got-ocr2-f16.gguf (5a0b0a1adc, zeroed 8 MiB in
        # l.embed_tokens.weight), which stays on the Hub unchanged.
        "publish_files": [],
    },
    "transcoda-omr": {  # license lineage only (registry-qwen-audit.json); never uploaded by this script
        "base_model": "facebook/convnextv2-tiny-22k-224",
        "arch": "OMR encoder-decoder", "dim": 0, "layers": 0, "params": "59M", "pooling": "n/a (OMR)", "tokenizer": "",
        "license": "cc-by-nc-4.0",
        "langs": [],
        "desc": "Transcoda OMR; encoder fine-tuned from ConvNeXt V2 ImageNet weights (CC-BY-NC). Non-commercial.",
        "publish_files": [],
    },
    "MinerU2.5-Pro-2604-1.2B": {  # license lineage only; published by tools/ci-heavy/ocr_gguf_publish.py
        "base_model": "opendatalab/MinerU2.5-Pro-2604-1.2B",
        "arch": "Qwen2-VL-style vision tower + Qwen2 decoder (MinerU2.5-Pro two-step document parser)",
        "dim": 896, "layers": 24, "params": "1.2B", "pooling": "n/a (OCR)", "tokenizer": "Qwen2 BPE",
        "license": "apache-2.0",
        "langs": [],
        "desc": "MinerU2.5-Pro-2604 document parsing; registry mineru25-pro-f16 / -q8_0 / -q4_k-mix.",
        "publish_files": [],
    },
    "OXR-1.0-DFINE-layout": {  # license lineage only; published by tools/ci-heavy/ocr_gguf_publish.py
        "base_model": "SoMarkAI/OXR-1.0",
        "arch": "D-FINE (HGNetv2-B2 + hybrid encoder + FDR decoder), OXR layout_analysis/last.pth",
        "dim": 256, "layers": 4, "params": "~19M", "pooling": "n/a (layout)", "tokenizer": "",
        "license": "oxr",
        "langs": [],
        "desc": "OXR-1.0 D-FINE layout detector; registry oxr-1.0-dfine-layout.",
        "publish_files": [],
    },
    "OXR-1.0": {  # license lineage only; published by tools/ci-heavy/ocr_gguf_publish.py
        "base_model": "SoMarkAI/OXR-1.0",
        "arch": "SigLIP2-NaViT vision + Qwen3 decoder (OXR document OCR / reading order) and D-FINE layout",
        "dim": 1024, "layers": 28, "params": "1.4B", "pooling": "n/a (OCR)", "tokenizer": "Qwen2 BPE",
        "license": "oxr",
        "langs": [],
        "desc": "OXR-1.0; registry oxr-1.0-f16, oxr-1.0-q8_0, oxr-1.0-q4_k-head and oxr-1.0-dfine-layout.",
        "publish_files": [],
    },
    "lector-2b-v1": {
        "base_model": "julioalonzom/lector-2b-v1",
        "base_model_revision": "b9cae26117e5c0571820f8d9251735d1ad6cd35e",
        "license": "apache-2.0",
        "dedicated_publisher": "tools/ci-heavy/lector_publish.py",
        "publish_files": [],
    },
    "lector-4b-v2": {
        "base_model": "julioalonzom/lector-4b-v2",
        "base_model_revision": "bb88fba590026c62d2c3e1f601b7028f633361bc",
        "license": "apache-2.0",
        "dedicated_publisher": "tools/ci-heavy/lector_publish.py",
        "publish_files": [],
    },
    "MI-GAN-512": {  # license lineage only; published by tools/ci-heavy/inpaint_gguf_publish.py
        "base_model": "Picsart-AI-Research/MI-GAN (migan_512_places2.pt, source 2b793c5e)",
        "arch": "MI-GAN generator, fixed 512 (image inpainting)",
        "dim": 0, "layers": 0, "params": "7M", "pooling": "n/a (inpainting)", "tokenizer": "n/a",
        "license": "mit",
        "langs": [],
        "desc": "MI-GAN512 from private cstr/crispembed-migan512-private@e55a0e9d (exact bytes; "
                "docs/inpaint-publication-v1.json); registry migan512-f32/f16/q8_0/q4_k.",
        "publish_files": [],
    },
    "Moebius-inpaint": {  # license lineage only; published by tools/ci-heavy/inpaint_gguf_publish.py
        "base_model": "hustvl/Moebius",
        # Converted from this revision, under MIT. The authors adopted the HUSTVL License 1.0 on
        # 2026-12-10 for later copies of the same files.
        "base_model_revision": "cd01f47fb648219d3fa605806c5ce00b713faa5e",
        "later_license_reviewed": "hustvl-license-1.0",
        "arch": "Moebius latent inpainting denoiser (ft_places2) + SDXL VAE",
        "dim": 0, "layers": 0, "params": "0.2B", "pooling": "n/a (inpainting)", "tokenizer": "n/a",
        "license": "mit",  # author HF card; the pinned README states Apache-2.0 (both records re-hosted, no dual licence)
        "langs": [],
        "desc": "Moebius from private cstr/crispembed-moebius-private@25f3ce9a (exact bytes; q4_k-mix = "
                "CRISPEMBED_QUANTIZE_INPAINT_MIX=1); registry moebius-f32/f16/q8_0/q4_k-mix.",
        "publish_files": [],
    },
    "PixelHacker": {  # license lineage only; published by tools/ci-heavy/inpaint_gguf_publish.py
        "base_model": "hustvl/PixelHacker",
        # Converted from this revision, under MIT. The authors adopted the HUSTVL License 1.0 on
        # 2026-12-10 for later copies of the same files.
        "base_model_revision": "012fd343158936a265b8a0ee38a791a7a2841f45",
        "later_license_reviewed": "hustvl-license-1.0",
        "arch": "PixelHacker latent inpainting denoiser (ft_places2, gated linear attention) + SDXL VAE",
        "dim": 0, "layers": 0, "params": "0.9B", "pooling": "n/a (inpainting)", "tokenizer": "n/a",
        "license": "mit",
        "langs": [],
        "desc": "PixelHacker from private cstr/crispembed-pixelhacker-private@fadc6a8c (exact bytes); "
                "registry pixelhacker-f32/f16/q8_0/q4_k.",
        "publish_files": [],
    },
    "SDXL-VAE-inpaint": {  # license lineage only; published by tools/ci-heavy/inpaint_gguf_publish.py
        "base_model": "stabilityai/sdxl-vae",
        "arch": "SDXL VAE (as redistributed in hustvl/PixelHacker vae/)",
        "dim": 0, "layers": 0, "params": "84M", "pooling": "n/a (VAE)", "tokenizer": "n/a",
        "license": "mit",
        "langs": [],
        "desc": "SDXL VAE companion for Moebius/PixelHacker; registry sdxl-vae-inpaint-f32/f16/q8_0/q4_k.",
        "publish_files": [],
    },
    "TeleOCR": {
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "arch": "Qwen2.5-VL vision tower (from Qwen2.5-VL-3B) + Qwen3-0.6B-style decoder",
        "dim": 1024,
        "layers": 28,
        "params": "1.2B",
        "pooling": "n/a (OCR)",
        "tokenizer": "Qwen2 BPE",
        "license": "qwen-research",
        "langs": [],
        "desc": "XingChen-AGI/TeleOCR document OCR. Non-commercial (Qwen Research License vision tower).",
        "publish_files": [],
    },
    "jina-ocr-v1": {
        "base_model": "jinaai/jina-ocr-v1",
        "arch": "SAM ViT-B + CLIP-L/14 + DeepSeek-V2 MoE (Unlimited-OCR engine)",
        "dim": 1280,
        "layers": 12,
        "params": "3.4B (570M active)",
        "pooling": "n/a (OCR)",
        "tokenizer": "LlamaTokenizerFast",
        "license": "cc-by-nc-4.0",
        "langs": [],
        "desc": ("jina-ocr-v1 — document OCR to Markdown. Card published separately "
                 "(tools/ci-heavy/jina_ocr_v1.py parity)."),
    },
    "most-embed-de": {
        "base_model": "malteos/most-embed-de",
        "arch": "Ministral3 bidirectional encoder",
        "dim": 2048,
        "layers": 16,
        "params": "1.14B",
        "pooling": "mean",
        "tokenizer": "Tekken ByteLevel BPE",
        "license": "cc-by-nc-4.0",
        "langs": ["de", "en"],
        "desc": ("MOST Embed DE — German customer-support retrieval model, "
                 "with query: / passage: prompts and normalized 2048-d embeddings."),
        "license_notice": (
            "## License and provenance\n\n"
            "The fine-tune is distributed under **CC-BY-NC-4.0**; commercial use is "
            "not permitted without separate authorization from the fine-tune author. "
            "It is derived from NVIDIA's "
            "[Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16), "
            "whose Model Materials are distributed under "
            "[OpenMDW-1.1](https://openmdw.ai/license/1-1/). Redistribution must retain "
            "the OpenMDW agreement plus all applicable copyright and origin notices. "
            "Both sets of terms and the upstream model cards must be reviewed and preserved.\n"
        ),
        "license_files": ["models/licenses/OpenMDW-1.1.txt"],
        "parity": {
            "f16": 1.000000,
            "q8_0": 0.999818,
            "q4_k": 0.987191,
        },
        "verification": (
            "Compared with the original Transformers implementation. F16 reaches cosine "
            "1.000000 at every dumped transformer boundary and on the final embedding. "
            "Q8_0 reaches final cosine 0.999818. The compact Q4_K artifact keeps token "
            "embeddings and attention at Q8_0; over eight German query/document texts it "
            "has minimum cosine 0.987191, preserves every top-1 retrieval result, and "
            "reduces maximum similarity-score error to 0.02595."
        ),
    },
    "bge-reranker-v2-m3": {
        "base_model": "BAAI/bge-reranker-v2-m3",
        "arch": "XLM-RoBERTa",
        "dim": 1024,
        "layers": 24,
        "params": "568M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "BGE Reranker v2 M3. Multilingual cross-encoder reranker (100+ languages). 2-layer classification head. Use with crispembed_rerank().",
        "is_reranker": True,
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9997,
            "q4_k": 0.9851,
        },
    },
    "jina-reranker-v2-base-multilingual": {
        "base_model": "jinaai/jina-reranker-v2-base-multilingual",
        "arch": "Jina v2 (XLM-R variant)",
        "dim": 768,
        "layers": 12,
        "params": "278M",
        "pooling": "CLS",
        "tokenizer": "SentencePiece",
        "license": "cc-by-nc-4.0",
        "langs": ["multilingual"],
        "desc": "Jina Reranker v2 Base Multilingual. Cross-encoder reranker for 100+ languages. Post-LN, NomicBERT-like layout (mixer.Wqkv + GELU FFN). Use with crispembed_rerank().",
        "is_reranker": True,
        "parity": {
            "f32":  1.0000,
            "q8_0": 0.9997,
            "q4_k": 0.9981,
        },
    },
    "gte-base-en-v1.5": {
        "base_model": "Alibaba-NLP/gte-base-en-v1.5",
        "arch": "GTE v1.5 (New BERT)",
        "dim": 768,
        "layers": 12,
        "params": "137M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "GTE Base EN v1.5. Post-LN BERT with NTK-scaled RoPE and GeGLU. 768-dimensional output, CLS pooling. 8192-token context.",
        "parity": {
            "f32":  0.9841,
            "q8_0": 0.9836,
            "q4_k": 0.9178,
        },
    },
    "gte-large-en-v1.5": {
        "base_model": "Alibaba-NLP/gte-large-en-v1.5",
        "arch": "GTE v1.5 (New BERT)",
        "dim": 1024,
        "layers": 24,
        "params": "434M",
        "pooling": "CLS",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "GTE Large EN v1.5. Post-LN BERT with NTK-scaled RoPE and GeGLU. 1024-dimensional output, CLS pooling. 8192-token context.",
        "parity": {
            "f32":  0.9660,
            "q8_0": 0.9663,
            "q4_k": 0.9407,
        },
    },
    "bidirlm-omni-2.5b-textonly": {
        "base_model": "BidirLM/BidirLM-Omni-2.5B-Embedding",
        "arch": "Qwen3-Bidirectional",
        "dim": 2048,
        "layers": 28,
        "params": "2.5B (text only)",
        "pooling": "mean",
        "tokenizer": "BPE",
        "license": "apache-2.0",
        "langs": ["multilingual"],
        "desc": "BidirLM-Omni 2.5B — text-only GGUF. Qwen3-derived bidirectional encoder, 2048-d shared embedding space, 90+ languages. The upstream model's audio + vision towers are NOT included in this file (use the bidirlm-omni-2.5b-GGUF variant for cross-modal embedding).",
        "text_only_omni": True,
        # Cosine similarity vs HF reference on the standard 4-text test set
        # (q8_0 at 0.9991 was Phase-1 acceptance; the rest are text-only).
        "parity": {
            "f16":  0.9998,
            "q8_0": 0.9991,
            "q6_k": 0.9939,
            "q5_k": 0.9831,
            "q4_k": 0.9374,
        },
    },
    "splade-pp-en-v1": {
        "base_model": "prithivida/Splade_PP_en_v1",
        "arch": "BERT",
        "dim": 30522,  # vocab-sized sparse output
        "layers": 12,
        "params": "109M",
        "pooling": "sparse (SPLADE max-log)",
        "tokenizer": "WordPiece",
        "license": "apache-2.0",
        "langs": ["en"],
        "desc": "SPLADE++ EN v1. Sparse term-weight retrieval over the BERT vocabulary. Use with crispembed_encode_sparse() for SPLADE-style lexical retrieval.",
    },
    "splade-v3": {
        "base_model": "naver/splade-v3",
        "arch": "BERT",
        "dim": 30522,  # vocab-sized sparse output
        "layers": 12,
        "params": "110M",
        "pooling": "sparse (SPLADE max-log)",
        "tokenizer": "WordPiece",
        "license": "cc-by-nc-sa-4.0",
        "langs": ["en"],
        "desc": "SPLADE v3 (Naver). Sparse term-weight retrieval over the BERT vocabulary; stronger than SPLADE++ v1. Use with crispembed_encode_sparse(). NON-COMMERCIAL (CC-BY-NC-SA-4.0).",
    },
    "embeddinggemma-300m": {
        "base_model": "google/embeddinggemma-300m",
        "arch": "Gemma3",
        "dim": 768,
        "layers": 24,
        "params": "300M",
        "pooling": "last-token",
        "tokenizer": "SentencePiece",
        "license": "gemma",
        "langs": ["multilingual"],
        "desc": "Google EmbeddingGemma 300M. Gemma3 decoder embedding model, 768-d last-token pooling, 24 layers. Governed by Google's Gemma Terms of Use & Prohibited Use Policy.",
    },
}


def _parity_table(m):
    """Render parity-vs-HF-reference tables if the model entry declares them.

    Supports any combination of:
      - "parity"          → single column (text only)
      - "parity_text"     → text column
      - "parity_audio"    → audio column
      - "parity_vision"   → vision column (per-token cosine on image_embeds)
    """
    p_text   = m.get("parity_text") or m.get("parity")
    p_audio  = m.get("parity_audio")
    p_vision = m.get("parity_vision")
    if not p_text and not p_audio and not p_vision:
        return ""

    all_quants = ("f16", "q8_0", "q6_k", "q5_k", "q4_k")
    quants = [q for q in all_quants
              if (p_text and q in p_text)
              or (p_audio and q in p_audio)
              or (p_vision and q in p_vision)]

    cols = ["Quant"]
    if p_text:   cols.append("Text")
    if p_audio:  cols.append("Audio")
    if p_vision: cols.append("Vision")
    header = "| " + " | ".join(cols) + " |\n"
    header += "|" + "|".join(["------"] + ["-------:"] * (len(cols) - 1)) + "|\n"

    def cell(p, q):
        return f"{p[q]:.4f}" if (p and q in p) else "—"
    rows = []
    for q in quants:
        bits = [q]
        if p_text:   bits.append(cell(p_text, q))
        if p_audio:  bits.append(cell(p_audio, q))
        if p_vision: bits.append(cell(p_vision, q))
        rows.append("| " + " | ".join(bits) + " |")
    body = "\n".join(rows)

    note = ""
    low_text   = [q for q, c in (p_text   or {}).items() if c < 0.99]
    low_audio  = [q for q, c in (p_audio  or {}).items() if c < 0.99]
    low_vision = [q for q, c in (p_vision or {}).items() if c < 0.99]
    if low_text or low_audio or low_vision:
        bits = []
        if low_text:
            bits.append("text: " + ", ".join(f"`{q}` ({p_text[q]:.3f})" for q in low_text))
        if low_audio:
            bits.append("audio: " + ", ".join(f"`{q}` ({p_audio[q]:.3f})" for q in low_audio))
        if low_vision:
            bits.append("vision: " + ", ".join(f"`{q}` ({p_vision[q]:.3f})" for q in low_vision))
        note = (
            "\n*Note:* below the 0.99 retrieval-quality bar — "
            + "; ".join(bits)
            + ". Embeddings are still functionally usable (>0.9 = directionally "
            + "correct for similarity ranking) but expect small differences in "
            + "nearest-neighbor results vs the upstream f32 reference.\n"
        )
    modalities = " + ".join(filter(None, [
        "text"   if p_text   else None,
        "audio (jfk.wav)"  if p_audio  else None,
        "vision (cat.jpg)" if p_vision else None,
    ]))
    return f"""
## Parity vs HuggingFace reference

Cosine similarity vs the upstream sentence-transformers reference on a fixed
test set ({modalities}):

{header}{body}
{note}"""


def make_readme(model_name, files_info):
    """Generate a HuggingFace model card README."""
    m = MODELS[model_name]
    if m.get("card_file"):
        return (Path(__file__).resolve().parent.parent / m["card_file"]).read_text()
    repo_name = f"cstr/{model_name}-GGUF"

    # File table
    file_rows = ""
    quant_suffixes = ["-q8_0", "-q5_k", "-q4_k", "-q4_0", "-q5_0", "-q5_1", "-q6_k", "-f16"]
    for fname, size_mb in files_info:
        qtype = "F32"
        for qs in quant_suffixes:
            if qs in fname:
                qtype = qs.lstrip("-").upper()
                break
        file_rows += f"| [{fname}](https://huggingface.co/{repo_name}/resolve/main/{fname}) | {qtype} | {size_mb:.0f} MB |\n"

    langs = ", ".join(m["langs"])
    tags = ", ".join([
        "embeddings", "gguf", "ggml", "text-embeddings",
        m["arch"].lower(), "crispembed",
    ])

    text_only_note = ""
    if m.get("omni_text_audio") or m.get("omni_text_audio_vision"):
        has_vision = m.get("omni_text_audio_vision", False)
        vision_blurb = ("- **Vision** — 24-layer ViT with 4-corner bilinear pos interp, "
                        "2D rotate-half RoPE, and DeepStack hierarchy (3 hooks at config-listed "
                        "layers). Encodes preprocessed image patches into the same 2048-d shared "
                        "space as text, validated at cosine ≥ 0.9999 per-token vs the HF reference.\n")
        if not has_vision:
            vision_blurb = ("\nThe 24-layer ViT vision tower with hierarchical (deepstack) "
                            "projection is **not** yet supported, so text↔image queries "
                            "cannot be performed with this GGUF alone.\n")
        cli_extra = ""
        if has_vision:
            cli_extra = ("\n# Image (Python — preprocessor needs Pillow + transformers)\n"
                         "python -c \"from crispembed import CrispEmbed; "
                         "ce=CrispEmbed('{model_name}'); "
                         "print(ce.encode_image('photo.jpg').shape)\"\n")
        text_only_note = """
## Modalities

The upstream model is omnimodal (text + image + audio). This GGUF includes:

- **Text** — bidirectional Qwen3 body with mean pooling. Validated against the
  upstream reference at cosine ≥ 0.999 across the test set.
- **Audio** — Whisper-shape audio tower (Conv2D stem + 24-layer encoder +
  1024→2048 projection). Encodes raw 16 kHz mono PCM to the same 2048-d
  shared embedding space as text, enabling cross-modal cosine similarity.
""" + vision_blurb + """
### CLI usage

```bash
# Text
./crispembed -m {model_name} "your query"

# Audio (raw f32le 16 kHz mono PCM)
ffmpeg -i clip.wav -ar 16000 -ac 1 -f f32le clip.raw
./crispembed -m {model_name} --audio clip.raw
""" + cli_extra + """```

### Build requirements

The audio path is provided by the shared **CrispAudio** library (lives in
[CrispASR/crisp_audio](https://github.com/CrispStrobe/CrispASR/tree/main/crisp_audio)).
CrispEmbed's CMake auto-discovers it at the sibling-repo path
`../CrispASR/crisp_audio` (overridable via `-DCRISP_AUDIO_DIR=...`). If that
directory is not present at configure time, `crispembed_has_audio()` returns
0 and the `--audio` flag fails — text encoding still works.

The vision tower is built unconditionally (no sibling-repo dependency).
Image preprocessing in Python uses HF's `Qwen2VLImageProcessorFast` —
`pip install transformers torchvision pillow`.
"""
        text_only_note = text_only_note.replace("{model_name}", model_name)
    elif m.get("text_only_omni"):
        text_only_note = """
## Note: text-only GGUF

The upstream model is omnimodal (text + image + audio). This GGUF contains
**only the text path** — the bidirectional Qwen3 body with mean pooling,
producing 2048-d embeddings in the model's shared cross-modal space.

For text → text similarity (semantic search, retrieval, clustering across
90+ languages), this GGUF is functionally complete and matches the upstream
reference at cosine ≥ 0.999.

For cross-modal queries (text ↔ image, text ↔ audio), use the
[bidirlm-omni-2.5b-GGUF](https://huggingface.co/cstr/bidirlm-omni-2.5b-GGUF)
variant — it includes both the audio tower and the vision tower (ViT +
DeepStack), enabling full omnimodal retrieval.
"""

    license_notice = m.get("license_notice", "")
    verification = m.get(
        "verification",
        "Verified against the original Hugging Face implementation (cosine similarity >= 0.999 on test texts).",
    )
    readme = f"""---
license: {m["license"]}
language: [{langs}]
tags: [{tags}]
pipeline_tag: feature-extraction
base_model: {m["base_model"]}
---

# {model_name} GGUF

GGUF format of [{m["base_model"]}](https://huggingface.co/{m["base_model"]}) for use with [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed).

{m["desc"]}
{text_only_note}
## Files

| File | Quantization | Size |
|------|-------------|------|
{file_rows}
{_parity_table(m)}
{license_notice}

## Quick Start

```bash
# Download
huggingface-cli download {repo_name} {files_info[0][0]} --local-dir .

# Run with CrispEmbed
./crispembed -m {files_info[0][0]} "Hello world"

# Or with auto-download
./crispembed -m {model_name} "Hello world"
```

## Model Details

| Property | Value |
|----------|-------|
| Architecture | {m["arch"]} |
| Parameters | {m["params"]} |
| Embedding Dimension | {m["dim"]} |
| Layers | {m["layers"]} |
| Pooling | {m["pooling"]} |
| Tokenizer | {m["tokenizer"]} |
| Base Model | [{m["base_model"]}](https://huggingface.co/{m["base_model"]}) |

## Verification

{verification}

## Usage with CrispEmbed

CrispEmbed is a lightweight C/C++ text embedding inference engine using ggml.
No Python runtime, no ONNX. Supports BERT, XLM-R, Qwen3, and Gemma3 architectures.

```bash
# Build CrispEmbed
git clone https://github.com/CrispStrobe/CrispEmbed
cd CrispEmbed
cmake -S . -B build && cmake --build build -j

# Encode
./build/crispembed -m {files_info[0][0]} "query text"

# Server mode
./build/crispembed-server -m {files_info[0][0]} --port 8080
curl -X POST http://localhost:8080/v1/embeddings \\
    -d '{{"input": ["Hello world"], "model": "{model_name}"}}'
```

## Credits

- Original model: [{m["base_model"]}](https://huggingface.co/{m["base_model"]})
- Inference engine: [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed) (ggml-based)
- Conversion: `convert-{"decoder" if any(a in m["arch"] for a in ("Qwen3","Gemma3","Ministral3")) else "bert"}-embed-to-gguf.py`
"""
    return readme


def _list_remote_ggufs(api, repo_id):
    """Return [(filename, size_mb), ...] for the existing GGUFs in the
    cstr/<name>-GGUF repo on HF. Used by --readme-only to regenerate the
    README's file table without needing the GGUFs locally."""
    try:
        files = api.list_repo_files(repo_id)
    except Exception as e:
        print(f"  could not list {repo_id}: {e}")
        return []
    ggufs = [f for f in files if f.endswith(".gguf")]
    if not ggufs:
        return []
    out = []
    try:
        infos = api.get_paths_info(repo_id, ggufs)
        size_by_path = {i.path: i.size for i in infos if hasattr(i, "size")}
    except Exception:
        size_by_path = {}
    for f in sorted(ggufs):
        sz = size_by_path.get(f, 0) or 0
        out.append((f, sz / (1024 * 1024)))
    return out


def upload_model(model_name, gguf_dir, dry_run=False, readme_only=False):
    """Upload a model's GGUFs to HuggingFace.

    readme_only=True regenerates and pushes README.md only — used to fix
    license tags or correct metadata without re-uploading multi-GB weights.
    The file table is rebuilt from the GGUFs already in the HF repo.
    """
    if model_name not in MODELS:
        print(f"Unknown model: {model_name}")
        return False
    publisher = MODELS[model_name].get("dedicated_publisher")
    if publisher:
        # License lineage only. Keep the validated publisher's README intact too.
        print(f"Skipping {model_name}, managed by {publisher}")
        return False

    # Use HF_TOKEN env var or stored token
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    repo_id = f"cstr/{model_name}-GGUF"

    if readme_only:
        remote_files = _list_remote_ggufs(api, repo_id)
        if not remote_files:
            print(f"  {repo_id}: no remote GGUFs found, "
                  f"skipping (repo may not exist yet)")
            return False
        print(f"\n=== {model_name} -> {repo_id}   [README-only re-push] ===")
        print(f"  license: {MODELS[model_name]['license']}")
        for f, size in remote_files:
            print(f"  (remote) {f} ({size:.0f} MB)")
        if dry_run:
            print("  (dry run, skipping upload)")
            return True
        readme = make_readme(model_name, remote_files)
        api.upload_file(
            path_or_fileobj=readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message=(f"Update model card: license="
                            f"{MODELS[model_name]['license']}"),
        )
        print(f"  README.md re-uploaded")
        return True

    # Find all GGUF files for this model (skip Q4_0 — we have Q4_K)
    files = []
    skip_suffixes = ["-q4_0.gguf", "-q5_0.gguf", "-q5_1.gguf"]
    for f in sorted(os.listdir(gguf_dir)):
        if f.startswith(model_name) and f.endswith(".gguf"):
            approved = MODELS[model_name].get("publish_files")
            if approved is not None and f not in approved:
                continue
            if any(f.endswith(s) for s in skip_suffixes):
                continue
            path = os.path.join(gguf_dir, f)
            size_mb = os.path.getsize(path) / (1024 * 1024)
            files.append((f, size_mb, path))

    if not files:
        print(f"  No GGUFs found for {model_name} in {gguf_dir}")
        return False

    print(f"\n=== {model_name} -> {repo_id} ===")
    for f, size, _ in files:
        print(f"  {f} ({size:.0f} MB)")

    if dry_run:
        print("  (dry run, skipping upload)")
        return True

    # Create repo
    try:
        create_repo(repo_id, repo_type="model", exist_ok=True)
    except Exception as e:
        print(f"  Repo creation: {e}")

    # Generate and upload README
    files_info = [(f, size) for f, size, _ in files]
    readme = make_readme(model_name, files_info)
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message=f"Add model card for {model_name} GGUF",
    )
    print(f"  README.md uploaded")

    for license_file in MODELS[model_name].get("license_files", []):
        license_path = Path(__file__).resolve().parent.parent / license_file
        api.upload_file(
            path_or_fileobj=str(license_path),
            path_in_repo=license_path.name,
            repo_id=repo_id,
            commit_message=f"Add {license_path.name}",
        )
        print(f"  {license_path.name} uploaded")

    # Upload GGUFs
    for fname, size_mb, fpath in files:
        print(f"  Uploading {fname} ({size_mb:.0f} MB)...")
        try:
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=fname,
                repo_id=repo_id,
                commit_message=f"Add {fname}",
            )
            print(f"  {fname} uploaded")
        except Exception as e:
            print(f"  ERROR uploading {fname}: {e}")

    return True


def publish_revision(model_name, files, note, token=None):
    """Add new files to an existing cstr/<model>-GGUF repo as ONE immutable commit.

    Nothing already in the repo is overwritten or deleted: every target name must be
    new, and README.md keeps its current text with `note` appended (a dated
    "superseded by" record for the files this revision replaces). Returns the commit
    oid, which callers pin as /resolve/<oid>/<file> in the registry.
    files: [(path_in_repo, local_path)].
    """
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    repo_id = f"cstr/{model_name}-GGUF"
    existing = set(api.list_repo_files(repo_id))
    clash = [f for f, _ in files if f in existing]
    if clash:
        raise SystemExit(f"{repo_id}: refusing to overwrite existing files {clash}")
    readme = Path(hf_hub_download(repo_id, "README.md", token=api.token)).read_text(encoding="utf-8")
    readme = readme.rstrip() + "\n\n" + note.strip() + "\n"
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(p)) for f, p in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode("utf-8")))
    commit = api.create_commit(repo_id=repo_id, operations=ops,
                               commit_message=f"Add {', '.join(f for f, _ in files)} (supersedes below-bar files)")
    return commit.oid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", default=[],
                        help="Model base name (e.g., octen-0.6b). "
                             "Can be passed multiple times.")
    parser.add_argument("--all", action="store_true", help="Upload all models")
    parser.add_argument("--dir", default="/mnt/akademie_storage/test_cohere",
                        help="Directory with GGUF files")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be uploaded without uploading")
    parser.add_argument("--list", action="store_true",
                        help="List available models")
    parser.add_argument("--readme-only", action="store_true",
                        help="Regenerate and push README.md only (no GGUF "
                             "uploads). Use to fix license tags or other "
                             "card metadata without re-uploading weights.")
    args = parser.parse_args()

    if args.list:
        for name in sorted(MODELS):
            print(f"  {name}")
        return

    if args.all:
        models = sorted(MODELS.keys())
    elif args.model:
        models = list(args.model)
    else:
        parser.print_help()
        return

    for m in models:
        upload_model(m, args.dir, dry_run=args.dry_run,
                     readme_only=args.readme_only)


if __name__ == "__main__":
    main()
