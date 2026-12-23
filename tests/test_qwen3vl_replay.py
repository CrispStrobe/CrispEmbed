"""Checks for the Qwen3-VL 2B matched-logit runner. Uses random toy weights only."""
import ast
import builtins
import contextlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
sys.path.insert(0, str(LANE))
import recipes  # noqa: E402
import replay  # noqa: E402

try:
    import gguf
    import numpy as np
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
except ImportError:
    torch = None


class Recipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = json.loads((LANE / "storage.json").read_text(encoding="utf-8"))
        cls.names = recipes.expand(cls.storage)

    def test_sizes_match_the_native_replay(self):
        native = json.loads((LANE.parent.parent / "qwen3vl-mixed.json").read_text(encoding="utf-8"))
        for name, rules in recipes.NATIVE.items():
            self.assertEqual(recipes.file_bytes(rules, self.storage), native[name]["bytes"], name)

    def test_every_rule_matches_and_bad_rules_fail(self):
        arms = recipes.fox_arms() + [(n, r, "kernel") for n, r in recipes.PAGE_ARMS.items()]
        self.assertLessEqual({*recipes.PAGE_REQUIRED, *recipes.PAGE_TEXT, *recipes.PAGE_EXTRA}, set(recipes.PAGE_ARMS))
        self.assertLessEqual(set(recipes.PAGE_TEXT), set(recipes.PAGE_REQUIRED))
        for name, rules, act in arms:
            recipes.assign(rules, self.names)
            if not isinstance(act, str):
                recipes.assign(act, self.names)
        with self.assertRaises(ValueError):
            recipes.assign([(r"v\.blk\.24\.", "orig")], self.names)

    def test_combined_candidate(self):
        got = recipes.assign(recipes.PAGE_ARMS["mix-pos-0-9-down"], self.names)
        base = recipes.assign(recipes.Q4, self.names)
        changed = {n: s for n, s in got.items() if s != base[n]}
        self.assertEqual(sum(s == "orig" for s in changed.values()), 1 + 10 * 4)
        self.assertEqual({n for n, s in changed.items() if s == "q8_0"}, {f"l.blk.{i}.ffn_down.weight" for i in range(28)})
        self.assertEqual(got["v.pos_embed.weight"], "orig")
        self.assertEqual(got["v.blk.10.attn_qkv.weight"], "q8_0")

    def test_layer_ranges_do_not_overlap(self):
        self.assertEqual(sum(s == "q8_0" for s in recipes.assign(recipes.VISION["v-only-1"], self.names).values()), 4)
        parts = [n for a, b in ((0, 2), (3, 9), (10, 18), (19, 27)) for n in self.names
                 if recipes.pick([(recipes.layers("l", a, b), "q8_0")], n) == "q8_0"]
        self.assertEqual(len(parts), len(set(parts)))
        self.assertEqual(len(parts), 28 * 7)

    def test_names_map_one_to_one(self):
        self.assertEqual(len({replay.hf_name(n) for n in self.names}), 300)


class Proc:
    """Processor with text decoding only on its tokenizer, as the runner must use it."""
    def __init__(self):
        self.image_processor = SimpleNamespace(size=None, max_pixels=None)
        self.tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: f"{ids} {skip_special_tokens}")

    def apply_chat_template(self, chat, **_):
        return chat[0]["content"][1]["text"]

    def __call__(self, images, text, return_tensors):
        row = dict(images=images, text=text, image_grid_thw=[SimpleNamespace(tolist=lambda: [1, 4, 4])])
        return SimpleNamespace(to=lambda device: dict(row, device=device))


class Logits(list):
    """Token choices standing in for logits."""
    def cpu(self):
        return self

    def argmax(self, _):
        return SimpleNamespace(tolist=lambda: list(self))


class Host(unittest.TestCase):
    """The part of the runner that only a GPU host executes. A bad name here once ended a run early."""
    def test_adapter_uses_the_processor(self):
        proc = Proc()
        got = replay.adapter(proc, {"fox.png": "F", "page.png": "P"}, "gpu")
        self.assertEqual(got["decode"]([1, 2]), "[1, 2] True")
        self.assertEqual(got["names"], ["fox.png", "page.png"])
        fox = got["inputs"]("fox.png")
        self.assertEqual((fox["images"], fox["text"], fox["device"]), (["F"], replay.FOX_PROMPT, "gpu"))
        self.assertIsNone(proc.image_processor.max_pixels)
        self.assertEqual(got["inputs"]("page.png")["text"], replay.PAGE_PROMPT)
        self.assertEqual(proc.image_processor.max_pixels, replay.PAGE_PIXELS)

    def test_no_undefined_names(self):
        table = symtable.symtable((LANE / "replay.py").read_text(encoding="utf-8"), "replay.py", "exec")
        known = set(dir(builtins)) | {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}

        def walk(scope):
            for symbol in scope.get_symbols():
                if symbol.is_global() and symbol.is_referenced():
                    yield symbol.get_name()
            for child in scope.get_children():
                yield from walk(child)
        self.assertEqual(set(walk(table)) - known - {"__file__", "__name__"}, set())

    def test_load_supplies_what_measure_needs(self):
        calls = {f.name: f for f in ast.parse((LANE / "replay.py").read_text(encoding="utf-8")).body if isinstance(f, ast.FunctionDef)}
        given = {k.arg for k in calls["load"].body[-1].value.keywords} - {None}
        given |= {k.arg for k in calls["adapter"].body[-1].value.keywords}
        self.assertEqual(given | {"limit"}, set(inspect.signature(replay.measure).parameters))

    def test_bundle_reports_failure(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(replay, "pages", lambda _: {"fox.png": b"x"}):
            target = Path(folder) / "bundle.py"
            replay.bundle(target, folder, "pages")
            text = target.read_text(encoding="utf-8").replace("/content/qnt", f"{Path(folder).as_posix()}/qnt")
            self.assertNotIn("/content", text.split("p = subprocess")[1])
            target.write_text(text.replace("[sys.executable, '-u', 'replay.py', '--run', 'data.json']",
                                           "[sys.executable, '-c', 'raise SystemExit(3)']"))
            done = subprocess.run([sys.executable, str(target)], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.split()), (3, ["WORKER", "EXIT", "3"]))
            self.assertFalse(json.loads((Path(folder) / "qnt/data.json").read_text(encoding="utf-8"))["fox"])


class Pages(unittest.TestCase):
    """The whole page part without a model, and the check that accepts or rejects its log."""
    PAGES = ["a.png", "b.png"]
    TOKENS = [5, 6, 7, 151645]

    def log(self, proc=None, left=lambda: 1e6):
        got = replay.adapter(proc or Proc(), {n: n for n in ["fox.png", *self.PAGES]}, "gpu")
        state, self.calls = {}, []

        def greedy(batch, cap, prefix=()):
            self.calls.append((state.get("arm"), len(prefix), cap))
            return [9, 151645] if prefix else list(self.TOKENS)

        def compare(ref, now):
            flips = [[i, a, b, 1.0] for i, (a, b) in enumerate(zip(ref, now)) if a != b]
            return dict(positions=len(ref), flips=len(flips), first_flips=flips)

        def score(batch, ids):
            return Logits([5, 6, 9, 151645] if state.get("arm") == "q4_k" else ids)

        arms = {id(rules): name for name, rules in recipes.PAGE_ARMS.items()}
        text = io.StringIO()
        replay.EMITTED.clear()
        with contextlib.redirect_stdout(text), mock.patch.object(replay, "compare_logits", compare):
            replay.emit("fox_reference", exact=True)
            replay.emit("fox_restored", identical=True)
            replay.page_rows(got["names"][1:], got["inputs"], got["decode"], greedy, score,
                             lambda rules, act: state.update(arm=arms[id(rules)]), left)
            replay.emit("done", counts=replay.count(replay.EMITTED))
        return "Fetching 10 files\n" + text.getvalue() + "\nWORKER EXIT 0\n[colab] Session terminated.\n"

    def rejects(self, log, reason):
        with self.assertRaisesRegex(ValueError, reason):
            replay.check(log, self.PAGES)

    def test_complete_run(self):
        log = self.log()
        counts = replay.check(log, self.PAGES)
        self.assertEqual(counts["page_reference"], 2)
        self.assertEqual(counts["page"], 2 * len(recipes.PAGE_REQUIRED + recipes.PAGE_EXTRA))
        self.assertEqual(counts["text"], 2 * len(recipes.PAGE_TEXT))
        rows = [json.loads(line[4:]) for line in log.splitlines() if line.startswith("ROW ")]
        text = {(r["arm"], r["page"]): r for r in rows if r["kind"] == "text"}
        changed, same = text["q4_k", "a.png"], text["q8_0", "a.png"]
        self.assertEqual((changed["start"], changed["tokens"], changed["exact"]), (2, [5, 6, 9, 151645], False))
        self.assertEqual((same["start"], same["tokens"], same["exact"]), (None, self.TOKENS, True))
        self.assertEqual(changed["text"], "[5, 6, 9, 151645] True")
        self.assertEqual(self.calls, [(None, 0, 1024)] * 2 + [("q4_k", 2, 1022)] * 2)

    def test_failed_decode_is_rejected(self):
        proc = Proc()
        del proc.tokenizer
        self.rejects(self.log(proc), "error.*AttributeError")

    def test_time_limit_is_rejected(self):
        self.rejects(self.log(left=lambda: 80), "page_reference: missing")
        clock = iter([1e6] * 20)
        self.rejects(self.log(left=lambda: next(clock, 0)), "text: missing")
        # Late in a run only texts that need generation are lost: the changed arm, not the unchanged ones.
        clock = iter([1e6] * 17)
        self.rejects(self.log(left=lambda: next(clock, 30)),
                     r"text: missing \[\('q4_k', 'a.png'\), \('q4_k', 'b.png'\)\]")

    def test_worker_failure_is_rejected_even_if_the_client_succeeds(self):
        log = self.log()
        self.rejects(log + "Traceback (most recent call last):\n", "Traceback")
        self.rejects(log + "exit 1\n", "exit 1")
        self.rejects(log.replace("WORKER EXIT 0", "WORKER EXIT 1"), "worker exit")
        self.rejects(log.replace("WORKER EXIT 0", ""), "worker exit")
        self.rejects("", "no completion row")

    def test_missing_rows_are_rejected(self):
        lines = self.log().splitlines(keepends=True)
        for kind in ("fox_reference", "fox_restored", "page_reference", "page", "text", "done"):
            at = next(i for i, line in enumerate(lines) if f'"kind": "{kind}"' in line)
            self.rejects("".join(lines[:at] + lines[at + 1:]), "completion row")
        # A run that never planned a page agrees with itself, so the expected pages come from outside.
        with self.assertRaisesRegex(ValueError, "page_reference: missing.*c.png"):
            replay.check("".join(lines), [*self.PAGES, "c.png"])

    def test_bundled_worker_exit_line(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(replay, "pages", lambda _: {"fox.png": b"x"}):
            target = Path(folder) / "bundle.py"
            replay.bundle(target, folder, "pages")
            Path(folder, "log").write_text(self.log().replace("WORKER EXIT 0\n", ""))
            text = target.read_text(encoding="utf-8").replace("/content/qnt", f"{Path(folder).as_posix()}/qnt")
            command = "'replay.py', '--run', 'data.json'"
            self.assertEqual(text.count(command), 1)
            target.write_text(text.replace(command, "'-c', 'print(open(\"../log\").read())'"))
            out = subprocess.run([sys.executable, str(target)], capture_output=True, text=True)
        self.assertEqual(replay.check(out.stdout, self.PAGES)["page_reference"], 2)


def pack_q4_k(x):
    """Plain Q4_K packing: one scale per 256 values. Coarser than llama.cpp but valid."""
    b = x.reshape(-1, 256)
    low, high = np.minimum(b.min(1), 0), b.max(1)
    step = (high - low) / 15
    q = np.clip(np.round((b - low[:, None]) / step[:, None]), 0, 15).astype(np.uint8).reshape(-1, 4, 2, 32)
    head = np.stack([step / 63, -low / 63], 1).astype(np.float16).view(np.uint8)
    body = (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(-1, 128)
    return np.concatenate([head, np.full((len(b), 12), 255, np.uint8), body], 1).reshape(len(x), -1)


@unittest.skipIf(torch is None, "needs torch, transformers and gguf")
class Runner(unittest.TestCase):
    def test_unpack_matches_gguf(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(6, 512)).astype(np.float32)
        q8 = gguf.quantize(x, gguf.GGMLQuantizationType.Q8_0)
        q4 = rng.integers(0, 256, (6, 288), dtype=np.uint8)
        q4.reshape(-1, 144)[:, [1, 3]] = 0x2C  # finite scales, random everything else
        for raw, kind, t in ((q8, "q8_0", gguf.GGMLQuantizationType.Q8_0), (q4, "q4_k", gguf.GGMLQuantizationType.Q4_K)):
            want = gguf.dequantize(raw, t).reshape(6, -1)
            np.testing.assert_array_equal(replay.unpack(torch.from_numpy(raw.copy()), kind).numpy(), want)

    def test_input_rounding(self):
        x = torch.randn(5, 512) * 3
        x[0, 40] = 226.0
        x[1] = 0
        want = gguf.dequantize(gguf.quantize(x.numpy(), gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0)
        np.testing.assert_array_equal(replay.round_input(x, "q8_0").numpy(), want)
        wide = replay.round_input(x, "q4_k")
        self.assertTrue(torch.equal(wide[1], x[1]))
        step = x.reshape(5, 2, 256).abs().amax(-1, keepdim=True) / 127
        self.assertTrue(((wide - x).reshape(5, 2, 256).abs() <= step * 0.5001).all())
        self.assertAlmostEqual(float(wide[0, 40]), 226.0, places=3)

    def test_logit_comparison_finds_a_flip(self):
        ref = torch.zeros(300, 10)
        ref[:, 3], ref[:, 4] = 5, 2
        got = ref.clone()
        got[200, 4] = 9
        row = replay.compare_logits(ref, got)
        self.assertEqual((row["flips"], row["first_flips"]), (1, [[200, 3, 4, 3.0]]))
        self.assertEqual(replay.compare_logits(ref, ref)["cos_min"], 1.0)

    def toy(self):
        torch.manual_seed(0)
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=2304, hidden_size=256, intermediate_size=512, num_hidden_layers=28,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=512,
                             rope_scaling=dict(rope_type="default", mrope_section=[12, 10, 10], mrope_interleaved=True),
                             rope_theta=5e6),
            vision_config=dict(depth=24, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256,
                               num_position_embeddings=2304, patch_size=16, deepstack_visual_indexes=[5, 11, 17]),
            image_token_id=2300, video_token_id=2301, vision_start_token_id=2302, vision_end_token_id=2303,
            tie_word_embeddings=True)
        model = Qwen3VLForConditionalGeneration(config).eval()
        original = {k: v.detach().clone() for k, v in model.named_parameters()}
        q8, q4 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_K
        quant = {"q8_0": {}, "q4_k": {}}
        for name in recipes.expand(json.loads((LANE / "storage.json").read_text(encoding="utf-8"))):
            x = original[replay.hf_name(name)].numpy()
            row = SimpleNamespace(tensor_type=q8, data=gguf.quantize(x, q8))
            quant["q8_0"][name] = row
            quant["q4_k"][name] = SimpleNamespace(tensor_type=q4, data=pack_q4_k(x)) if name.startswith("l.blk.") else row
        ids = torch.tensor([[5, 2302, *[2300] * 4, 2303, 7, 8]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(16, 1536),
                     image_grid_thw=torch.tensor([[1, 4, 4]]))
        if "mm_token_type_ids" in inspect.signature(Qwen3VLForConditionalGeneration.forward).parameters:
            batch["mm_token_type_ids"] = (ids == 2300).int()
        with torch.no_grad():
            gold = model.generate(**batch, max_new_tokens=48, do_sample=False)[0, ids.shape[1]:].tolist()
        return dict(model=model, quant=quant, original=original.__getitem__, inputs=lambda _: batch,
                    names=["fox.png", "page.png"], decode=str, gold=gold, logits={}, start=time.monotonic(), limit=1e6,
                    fox_arms=[])

    def measure(self, **state):
        text = io.StringIO()
        replay.EMITTED.clear()
        with contextlib.redirect_stdout(text):
            replay.measure(**state)
        return [json.loads(line[4:]) for line in text.getvalue().splitlines() if line.startswith("ROW ")]

    def test_toy_model_end_to_end(self):
        wanted = {("q4_k", "kernel"), ("q4_k", "none"), ("q4_k-tower", "none"), ("v-round-only", "rules"), ("v-only-10", "kernel")}
        state = self.toy()
        state["fox_arms"] = [a for a in recipes.fox_arms() if (a[0], a[2] if isinstance(a[2], str) else "rules") in wanted]
        with mock.patch.object(replay, "CAP", 6), mock.patch.multiple(
                recipes, PAGE_REQUIRED=("mix-down", "q4_k"), PAGE_TEXT=("q4_k",), PAGE_EXTRA=()):
            rows = self.measure(**state)
        fox = {(r["arm"], r["act"]): r["stages"] for r in rows if r["kind"] == "fox"}
        self.assertEqual(set(fox), wanted)
        self.assertTrue(next(r for r in rows if r["kind"] == "fox_restored")["identical"])
        clean = fox["q4_k-tower", "none"]
        self.assertEqual(clean["vis_merger_output"]["max_abs"], 0)
        self.assertGreater(clean["llm_layer_0"]["max_abs"], 0)
        only = fox["v-only-10", "kernel"]
        self.assertEqual(only["vis_layer_9"]["max_abs"], 0)
        self.assertGreater(only["vis_layer_10"]["max_abs"], 0)
        self.assertEqual(fox["v-round-only", "rules"]["patch_plus_position"]["max_abs"], 0)
        self.assertGreater(fox["q4_k", "kernel"]["patch_plus_position"]["max_abs"], 0)
        self.assertEqual(rows[-1]["kind"], "done")
        self.assertEqual({k: rows[-1]["counts"].get(k) for k in ("page_reference", "page", "text", "error")},
                         {"page_reference": 1, "page": 2, "text": 1, "error": None})
        self.assertEqual(next(r for r in rows if r["kind"] == "page_reference")["rescored_differences"], 0)
    def test_continued_text_equals_a_full_run(self):
        state, compare = self.toy(), replay.compare_logits
        marked = lambda ref, got: dict(compare(ref, got), flips=1, first_flips=[[2, 0, 0, 0.0]])
        with mock.patch.object(replay, "CAP", 6), mock.patch.object(replay, "compare_logits", marked), mock.patch.multiple(
                recipes, PAGE_REQUIRED=("q4_k",), PAGE_TEXT=("q4_k",), PAGE_EXTRA=()):
            text = next(r for r in self.measure(**state) if r["kind"] == "text")
        self.assertEqual(text["start"], 2)
        batch = state["inputs"]("page.png")
        with torch.no_grad():  # the model still holds the q4_k arm
            full = state["model"].generate(**batch, max_new_tokens=6, do_sample=False)[0, batch["input_ids"].shape[1]:].tolist()
        self.assertEqual(text["tokens"], full)

    def test_swapped_tensors_are_rejected(self):
        state = self.toy()
        table = state["quant"]["q8_0"]
        a, b = "v.blk.3.attn_proj.weight", "v.blk.4.attn_proj.weight"
        table[a], table[b] = table[b], table[a]
        with self.assertRaisesRegex(ValueError, "mapping"):
            self.measure(**state)


if __name__ == "__main__":
    unittest.main()
