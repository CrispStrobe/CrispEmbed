"""Model-free positive and negative controls for Paddle CPU/GPU captures."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paddle_batch_validate as gate


def fixture(gpu=False):
    placement = {}
    for phase, kinds in gate.PHASES.items():
        total = 16 if phase == "decode" else 1
        placement[f"shared_{phase}_steps"] = total
        for kind in kinds:
            placement[f"gpu_{phase}_{kind}_steps"] = total if gpu else 0
    cases = {}
    for name, (ids, text) in gate.reference().items():
        rgb, w, h, prompt, limit = gate.INPUTS[name]
        case = dict(rgb_sha256=rgb, width=w, height=h, prompt=prompt, max_tokens=limit)
        for mode in ("scalar", "continuous"):
            score = 0.9 + (0.001 if gpu else 0) + (0.0005 if mode == "continuous" else 0)
            case[mode] = dict(text=text, terminal_token=2 if ids[-1] == 2 else -1, token_ids=list(ids),
                              confidences=[score] * len(ids))
        cases[name] = case
    return dict(schema="crispembed.paddle_batch.v1", model_sha256=gate.SHA256, threads=4,
                backend="CUDA0" if gpu else "CPU", device_description="test device",
                gpu_projection_steps=16 if gpu else 0, placement=placement,
                cancelled_rgb_sha256=gate.CANCELLED, confidence_max_abs=0.0005,
                cases=cases, **gate.COUNTERS)


class BatchGate(unittest.TestCase):
    def test_compare(self):
        cpu = fixture()
        self.assertFalse(gate.compare(cpu)["gpu_verified"])
        report = gate.compare(cpu, fixture(True))
        self.assertTrue(report["gpu_verified"])
        self.assertAlmostEqual(report["cpu"]["scalar_vs_continuous"]["confidence_max_abs"], 0.0005)
        for comparison in report["cpu_vs_gpu"].values():
            self.assertTrue(comparison["exact_ids_and_text"])
            self.assertEqual(comparison["tokens"], 41)
            self.assertAlmostEqual(comparison["confidence_max_abs"], 0.001)

    def test_gpu_requires_every_shared_operation_class(self):
        for key in fixture(True)["placement"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                capture = fixture(True)
                capture["placement"][key] -= 1
                gate.validate(capture, gpu=True)
        for fault in (dict(backend="CPU"), dict(device_description="llvmpipe (LLVM)"),
                      dict(placement={}), dict(gpu_projection_steps=15), dict(shared_steps=True)):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                gate.validate({**fixture(True), **fault}, gpu=True)
        with self.assertRaises(ValueError):
            gate.validate(fixture(True))  # Hardware capture passed as CPU control.

    def test_document_placement(self):
        self.assertIsNone(gate.validate_placement({"backend": "CPU"}))
        with self.assertRaises(ValueError):
            gate.validate_placement({"backend": "CUDA0"}, gpu=True)
        page = fixture(True)
        page["peak_prefill_width"] = 1
        for key in page["placement"]:
            if "decode" not in key:
                page["placement"][key] = 0
        self.assertEqual(gate.validate_placement(page, gpu=True), page["placement"])
        with self.assertRaises(ValueError):
            gate.validate_placement(page, gpu=True, require_packed=True)
        # A packed vision graph may succeed before prefill retries at width one.
        page["placement"].update(shared_vision_steps=1, gpu_vision_projection_steps=1, gpu_vision_attention_steps=1)
        gate.validate_placement(page, gpu=True)
        page["placement"]["gpu_vision_attention_steps"] = 0
        with self.assertRaises(ValueError):
            gate.validate_placement(page, gpu=True)
        page.update(shared_steps=0, gpu_projection_steps=0)
        page["placement"] = dict.fromkeys(page["placement"], 0)
        gate.validate_placement(page)  # One-slot document control.
        with self.assertRaises(ValueError):
            gate.validate_placement(page, gpu=True)

    def test_identity_and_outputs(self):
        for fault in (dict(model_sha256="0"*64), dict(cancelled_rgb_sha256=gate.FOX),
                      dict(cancelled=1), dict(confidence_max_abs=0)):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                gate.validate({**fixture(), **fault})
        for fault in (dict(rgb_sha256="0"*64), dict(prompt="OCR:"), dict(max_tokens=63)):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                cpu = fixture()
                cpu["cases"]["formula"].update(fault)
                gate.validate(cpu)
        for fault in (dict(terminal_token=2), dict(text="the"), dict(token_ids=[2]),
                      dict(confidences=[]), dict(confidences=[float("nan")])):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                cpu = fixture()
                cpu["cases"]["limit"]["continuous"].update(fault)
                gate.validate(cpu)
        cpu = fixture()
        for mode in ("scalar", "continuous"):
            cpu["cases"]["fox"][mode]["token_ids"][3] += 1
        with self.assertRaisesRegex(ValueError, "fox/scalar token 3"):
            gate.validate(cpu)

    def test_drift_across_backends(self):
        gpu = fixture(True)
        for mode in ("scalar", "continuous"):
            gpu["cases"]["formula"][mode]["confidences"][1] -= 0.1
        gate.validate(gpu, gpu=True)  # Scalar and continuous still agree locally.
        with self.assertRaisesRegex(ValueError, "formula token 1 confidence"):
            gate.compare(fixture(), gpu)

    def test_cli_exit_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            cpu, gpu, out = [Path(temp) / name for name in ("cpu.json", "gpu.json", "report.json")]
            cpu.write_text(json.dumps(fixture()), encoding="utf-8")
            for value, code in ((json.dumps(fixture(True)), 0), ('{"placement":{},"placement":{}}', 1)):
                gpu.write_text(value, encoding="utf-8")
                cmd = [sys.executable, gate.__file__, "--cpu", cpu, "--gpu", gpu, "--output", out]
                run = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(report, json.loads(run.stdout))
                self.assertEqual(report["passed"], not code)
                self.assertEqual(report["gpu_verified"], not code)


if __name__ == "__main__":
    unittest.main()
