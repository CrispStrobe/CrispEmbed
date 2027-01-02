#!/usr/bin/env python3
"""Reference decoder for the Muharaf calibrated CTC beam + character 5-gram LM.

This is a *reconstruction* of the upstream decoder configuration documented in
sdkv2/muharaf-arabic-ocr (README.md, models/decode_config/v5_antideletion_summary.json,
models/char_ngram_lm/char_lm.json).  The upstream repository ships the LM counts
and the selected decoder hyperparameters but not the decode driver; the
ambiguities and the exact formulas frozen here are listed in the module
docstring below and in docs/muharaf-ocr.md / HISTORY.md.

Frozen algorithm (kept identical to src/muharaf_lm.cpp):

* Input is a T x C raw logits matrix (class 0 = CTC blank, classes 1..C-1 map to
  the alphabet strings).  Logits are converted to log-probabilities with a
  per-frame log-softmax in double precision.
* ``blank_penalty`` is subtracted from the blank log-probability of every frame
  (anti-deletion calibration).
* Prefix beam search keeps, per emitted text prefix, the CTC blank-ending and
  non-blank-ending log-probabilities.  Transitions follow standard CTC prefix
  merging (blank, repeat-without-blank, repeat-after-blank extension, new
  character).
* At every frame the candidate characters are the blank plus the ``top_k``
  highest-scoring non-blank classes (ties: lower class id).  After merging, the
  states are ranked by
      acoustic = log(exp(p_blank) + exp(p_nonblank))
      score    = acoustic
               + lm_weight * LM_logprob(text)
               + length_bonus * character_count
               + word_boundary_bonus * space_count
  and the best ``beam_width`` states survive.  ``score_mode`` must be ``"sum"``
  (the only mode documented upstream); the selected text is the highest scoring
  final state.
* Character 5-gram LM: counts are the linear integer counts stored in
  char_lm.json.  Contexts at the start of a sequence are padded on the left
  with ``order - 1`` copies of U+0002.  The conditional probability is
  Lidstone/additive smoothing at the longest context that has a non-zero
  context count, backing off by dropping the leftmost context character:
      P(ch | ctx) = (count(ctx + ch) + smoothing)
                    / (context_count(ctx) + smoothing * len(vocabulary))
  If a context is unseen (context_count == 0) its leftmost character is
  dropped; ``context_count("")`` is the total unigram count so the base case is
  always available.  LM probabilities are natural logarithms.  Unknown output
  characters are still scored with the additive numerator/denominator of the
  active context (count 0).
* ``word_boundary_bonus`` is added once per emitted space (0.0 upstream).

Usage:
  python tools/muharaf_beam_lm_reference.py \
      --char-lm models/char_ngram_lm/char_lm.json \
      --config models/decode_config/v5_antideletion_summary.json \
      --logits logits.json [--alphabet alphabet.json] [--nbest 5]

``logits.json`` is either a JSON object with ``logits`` (T x C nested arrays)
and optional ``alphabet`` / ``input_kind`` (``logits`` or ``logprobs``), or a
plain T x C nested array (use ``--logprobs`` for already-normalized inputs).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

START_SYMBOL = "\x02"
NEG_INF = float("-inf")


def logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@dataclass
class LmConfig:
    lm_weight: float = 0.2
    length_bonus: float = 0.1
    blank_penalty: float = 0.6
    score_mode: str = "sum"
    word_boundary_bonus: float = 0.0
    beam_width: int = 25
    top_k: int = 40

    @classmethod
    def from_dict(cls, data: dict) -> "LmConfig":
        cfg = cls()
        for key in ("lm_weight", "length_bonus", "blank_penalty", "word_boundary_bonus"):
            if key in data:
                setattr(cfg, key, float(data[key]))
        if "score_mode" in data:
            cfg.score_mode = str(data["score_mode"])
        if "beam_width" in data:
            cfg.beam_width = int(data["beam_width"])
        if "top_k" in data:
            cfg.top_k = int(data["top_k"])
        if cfg.score_mode != "sum":
            raise ValueError(f"unsupported score_mode {cfg.score_mode!r} (only 'sum' is documented upstream)")
        if cfg.beam_width < 1 or cfg.top_k < 1:
            raise ValueError("beam_width and top_k must be >= 1")
        return cfg


def load_config(path: str | Path, overrides: dict | None = None) -> LmConfig:
    """Load either a plain config object or an upstream v5_*_summary.json."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    merged: dict = {}
    if "selected_config" in data and isinstance(data["selected_config"], dict):
        merged.update(data["selected_config"])
        wide = data.get("wide_validation_best")
        if isinstance(wide, dict):
            if "wide_beam_width" in wide:
                merged["beam_width"] = wide["wide_beam_width"]
            if "wide_beam_top_k" in wide:
                merged["top_k"] = wide["wide_beam_top_k"]
            elif "beam_width" in wide:
                merged["beam_width"] = wide["beam_width"]
            if "beam_top_k" in wide and "top_k" not in merged:
                merged["top_k"] = wide["beam_top_k"]
    else:
        merged.update(data)
    if overrides:
        merged.update({k: v for k, v in overrides.items() if v is not None})
    return LmConfig.from_dict(merged)


class CharNgramLM:
    def __init__(self, data: dict):
        self.order = int(data["order"])
        self.smoothing = float(data["smoothing"])
        self.vocabulary = [str(ch) for ch in data["vocabulary"]]
        self.vocab_set = set(self.vocabulary)
        self.context_counts = {str(k): int(v) for k, v in data["context_counts"].items()}
        self.ngram_counts = {str(k): int(v) for k, v in data["ngram_counts"].items()}
        if self.order < 2:
            raise ValueError("order must be >= 2")
        if self.smoothing <= 0.0:
            raise ValueError("smoothing must be > 0")
        if not self.vocabulary or self.context_counts.get("", 0) <= 0:
            raise ValueError("LM is missing vocabulary or the empty-context total")
        if self.context_counts[""] != sum(v for k, v in self.ngram_counts.items() if len(k) == 1):
            raise ValueError("inconsistent unigram/context totals")
        self.start_context = START_SYMBOL * (self.order - 1)
        self._cache: dict[tuple[str, str], float] = {}

    @classmethod
    def load(cls, path: str | Path) -> "CharNgramLM":
        return cls(json.loads(Path(path).read_text()))

    def logprob(self, context: str, ch: str) -> float:
        key = (context, ch)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        ctx = context
        while True:
            total = self.context_counts.get(ctx, 0)
            if total > 0:
                count = self.ngram_counts.get(ctx + ch, 0)
                p = (count + self.smoothing) / (total + self.smoothing * len(self.vocabulary))
                value = math.log(p)
                break
            if not ctx:
                value = math.log(1.0 / len(self.vocabulary))
                break
            ctx = ctx[1:]
        if len(self._cache) < 200_000:
            self._cache[key] = value
        return value

    def next_context(self, context: str, ch: str) -> str:
        return (context + ch)[-(self.order - 1):]

    def text_logprob(self, text: Sequence[str]) -> float:
        ctx = self.start_context
        total = 0.0
        for ch in text:
            total += self.logprob(ctx, ch)
            ctx = self.next_context(ctx, ch)
        return total


@dataclass
class State:
    text: str
    p_blank: float
    p_nonblank: float
    lm_logprob: float
    context: str
    length: int
    spaces: int
    score: float = NEG_INF

    @property
    def acoustic(self) -> float:
        return logaddexp(self.p_blank, self.p_nonblank)


@dataclass
class DecodeResult:
    text: str
    score: float
    tokens: list[int] = field(default_factory=list)
    nbest: list[dict] = field(default_factory=list)


def log_softmax(row: Sequence[float]) -> list[float]:
    m = max(row)
    lse = m + math.log(sum(math.exp(x - m) for x in row))
    return [x - lse for x in row]


def combined_score(acoustic: float, lm_logprob: float, length: int, spaces: int, cfg: LmConfig) -> float:
    return (
        acoustic
        + cfg.lm_weight * lm_logprob
        + cfg.length_bonus * length
        + cfg.word_boundary_bonus * spaces
    )


def select_candidates(logprobs: Sequence[float], top_k: int) -> list[int]:
    """Blank always, plus the top_k non-blank classes by logprob (lower id on ties)."""
    nonblank = list(range(1, len(logprobs)))
    nonblank.sort(key=lambda c: (-logprobs[c], c))
    return [0] + nonblank[: min(top_k, len(nonblank))]


def decode(
    matrix: Sequence[Sequence[float]],
    alphabet: Sequence[str],
    lm: CharNgramLM,
    cfg: LmConfig,
    input_kind: str = "logits",
    nbest: int = 0,
) -> DecodeResult:
    if input_kind not in ("logits", "logprobs"):
        raise ValueError("input_kind must be 'logits' or 'logprobs'")
    if not matrix:
        return DecodeResult("", 0.0)
    classes = len(matrix[0])
    if classes != len(alphabet) + 1:
        raise ValueError(f"matrix has {classes} classes but alphabet has {len(alphabet)} chars (expected +1 blank)")
    if any(len(row) != classes for row in matrix):
        raise ValueError("ragged logits matrix")
    if len(alphabet) != len(set(alphabet)):
        raise ValueError("alphabet entries must be unique")

    beams: dict[str, State] = {
        "": State("", 0.0, NEG_INF, 0.0, lm.start_context, 0, 0, 0.0),
    }
    for row in matrix:
        logprobs = [float(x) for x in row] if input_kind == "logprobs" else log_softmax(row)
        logprobs[0] -= cfg.blank_penalty
        candidates = select_candidates(logprobs, cfg.top_k)
        nxt: dict[str, State] = {}

        def add(text: str, p_blank: float, p_nonblank: float, template: State, ch: str | None = None):
            state = nxt.get(text)
            if state is None:
                if ch is None:
                    state = State(text, NEG_INF, NEG_INF, template.lm_logprob, template.context, template.length,
                                  template.spaces)
                else:
                    state = State(
                        text,
                        NEG_INF,
                        NEG_INF,
                        template.lm_logprob + lm.logprob(template.context, ch),
                        lm.next_context(template.context, ch),
                        template.length + 1,
                        template.spaces + (1 if ch == " " else 0),
                    )
                nxt[text] = state
            state.p_blank = logaddexp(state.p_blank, p_blank)
            state.p_nonblank = logaddexp(state.p_nonblank, p_nonblank)

        for state in beams.values():
            total = state.acoustic
            # Blank transition: same prefix, now ending in blank.
            add(state.text, total + logprobs[0], NEG_INF, state)
            last_ch = state.text[-1] if state.text else None
            for c in candidates[1:]:
                ch = alphabet[c - 1]
                lp = logprobs[c]
                if ch == last_ch:
                    # Repeat without blank: same prefix, still non-blank.
                    if state.p_nonblank != NEG_INF:
                        add(state.text, NEG_INF, state.p_nonblank + lp, state)
                    # Blank then same character: extends the prefix.
                    if state.p_blank != NEG_INF:
                        new_text = state.text + ch
                        add(new_text, NEG_INF, state.p_blank + lp, state, ch)
                else:
                    new_text = state.text + ch
                    add(new_text, NEG_INF, total + lp, state, ch)

        # Ensure every state's score is refreshed from its merged acoustic mass.
        for state in nxt.values():
            state.score = combined_score(state.acoustic, state.lm_logprob, state.length, state.spaces, cfg)
        ranked = sorted(nxt.values(), key=lambda s: (-s.score, s.text.encode("utf-8")))
        beams = {state.text: state for state in ranked[: cfg.beam_width]}

    final = sorted(beams.values(), key=lambda s: (-s.score, s.text.encode("utf-8")))
    best = final[0]
    nb: list[dict] = []
    for state in final[: max(0, nbest)]:
        nb.append({"text": state.text, "score": state.score, "length": state.length})
    return DecodeResult(best.text, best.score, [], nb)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--char-lm", required=True, help="path to char_lm.json")
    ap.add_argument("--config", help="decode config JSON (plain or v5_antideletion_summary.json)")
    ap.add_argument("--logits", required=True, help="JSON logits file ('-' for stdin)")
    ap.add_argument("--alphabet", help="optional JSON list of alphabet strings (classes 1..C-1)")
    ap.add_argument("--logprobs", action="store_true", help="input matrix already holds log-probabilities")
    ap.add_argument("--nbest", type=int, default=0, help="also emit this many final N-best entries")
    ap.add_argument("--beam-width", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--lm-weight", type=float, default=None)
    ap.add_argument("--length-bonus", type=float, default=None)
    ap.add_argument("--blank-penalty", type=float, default=None)
    ap.add_argument("--word-boundary-bonus", type=float, default=None)
    args = ap.parse_args(argv)

    overrides = {
        "beam_width": args.beam_width,
        "top_k": args.top_k,
        "lm_weight": args.lm_weight,
        "length_bonus": args.length_bonus,
        "blank_penalty": args.blank_penalty,
        "word_boundary_bonus": args.word_boundary_bonus,
    }
    cfg = load_config(args.config, overrides) if args.config else LmConfig.from_dict(
        {k: v for k, v in overrides.items() if v is not None}
    )
    lm = CharNgramLM.load(args.char_lm)

    raw_text = sys.stdin.read() if args.logits == "-" else Path(args.logits).read_text()
    payload = json.loads(raw_text)
    input_kind = "logprobs" if args.logprobs else "logits"
    alphabet = None
    if isinstance(payload, dict):
        matrix = payload["logits"]
        alphabet = payload.get("alphabet")
        input_kind = payload.get("input_kind", input_kind)
    else:
        matrix = payload
    if args.alphabet:
        alphabet = json.loads(Path(args.alphabet).read_text())
    if alphabet is None:
        if not matrix or len(matrix[0]) - 1 != len(lm.vocabulary):
            raise SystemExit("alphabet required when the matrix classes do not equal len(LM vocabulary)+1")
        alphabet = lm.vocabulary
    result = decode(matrix, alphabet, lm, cfg, input_kind=input_kind, nbest=args.nbest)
    out = {
        "text": result.text,
        "score": result.score,
        "config": {
            "lm_weight": cfg.lm_weight,
            "length_bonus": cfg.length_bonus,
            "blank_penalty": cfg.blank_penalty,
            "score_mode": cfg.score_mode,
            "word_boundary_bonus": cfg.word_boundary_bonus,
            "beam_width": cfg.beam_width,
            "top_k": cfg.top_k,
        },
    }
    if args.nbest:
        out["nbest"] = result.nbest
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
