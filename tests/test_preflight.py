import json
import subprocess
import sys
import unittest

from bench_ab import summarize
from vram_preflight import estimate_vram_gb


class TestVramPreflight(unittest.TestCase):
    def test_qwen3_32b_fp8_draft_fits_48gb(self):
        res = estimate_vram_gb("qwen3-32b", bits=8.0, context_len=8192, concurrency=4, fp8_kv=True, method="draft_model")
        gpu_names = [g["gpu"] for g in res["fitting_gpus"]]
        self.assertIn("L40S (48 GB)", gpu_names)
        self.assertNotIn("RTX 4090 (24 GB)", gpu_names)

    def test_ngram_uses_less_overhead_than_draft_model(self):
        draft = estimate_vram_gb("qwen3-32b", bits=8.0, method="draft_model", draft_params_b=1.7)
        ngram = estimate_vram_gb("qwen3-32b", bits=8.0, method="ngram")
        self.assertLess(ngram["speculative_overhead_gb"], draft["speculative_overhead_gb"])

    def test_fp8_kv_halves_kv_cache(self):
        bf16_kv = estimate_vram_gb("llama-3-3-70b", bits=4.0, fp8_kv=False)
        fp8_kv = estimate_vram_gb("llama-3-3-70b", bits=4.0, fp8_kv=True)
        self.assertAlmostEqual(fp8_kv["kv_cache_gb"], bf16_kv["kv_cache_gb"] / 2.0, delta=0.02)

    def test_tp_splits_per_gpu_vram(self):
        tp1 = estimate_vram_gb("llama-3-3-70b", bits=16.0, tp_size=1)
        tp2 = estimate_vram_gb("llama-3-3-70b", bits=16.0, tp_size=2)
        self.assertAlmostEqual(tp2["per_gpu_vram_gb"], tp1["per_gpu_vram_gb"] / 2.0, delta=0.05)

    def test_invalid_method_raises(self):
        with self.assertRaises(ValueError):
            estimate_vram_gb("qwen3-32b", method="invalid")

    def test_cli_json_output(self):
        out = subprocess.check_output(
            [sys.executable, "vram_preflight.py", "--model", "qwen3-32b", "--json"],
            text=True,
        )
        data = json.loads(out)
        self.assertEqual(data["model"], "Qwen3-32B")
        self.assertGreater(data["per_gpu_vram_gb"], 0)

    def test_bench_summarize(self):
        s = summarize(
            [
                {"elapsed_s": 2.0, "completion_tokens": 100.0, "tok_per_s": 50.0},
                {"elapsed_s": 1.0, "completion_tokens": 100.0, "tok_per_s": 100.0},
                {"elapsed_s": 1.5, "completion_tokens": 100.0, "tok_per_s": 66.67},
            ]
        )
        self.assertEqual(s["runs"], 3)
        self.assertEqual(s["median_s"], 1.5)


if __name__ == "__main__":
    unittest.main()
