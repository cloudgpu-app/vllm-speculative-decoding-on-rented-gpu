#!/usr/bin/env python3
"""VRAM & speculative-decoding headroom preflight CLI for vLLM (stdlib-only).

Checks whether a target LLM + KV cache + speculative draft/EAGLE overhead fits
inside a GPU's VRAM budget without crossing the CPU/PCIe offload cliff.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    kv_bytes_per_token_bf16: int  # 2 * layers * kv_heads * head_dim * 2 bytes
    default_bits: float = 16.0


@dataclass(frozen=True)
class GpuSpec:
    name: str
    vram_gb: float
    slug: str


MODELS: Dict[str, ModelSpec] = {
    "qwen3-32b": ModelSpec("Qwen3-32B", 32.8, 262_144, 16.0),
    "llama-3-3-70b": ModelSpec("Llama-3.3-70B", 70.6, 327_680, 16.0),
    "deepseek-r1-distill-32b": ModelSpec("DeepSeek-R1-Distill-32B", 32.8, 262_144, 16.0),
    "qwen3-8b": ModelSpec("Qwen3-8B", 8.2, 147_456, 16.0),
}

GPUS: List[GpuSpec] = [
    GpuSpec("RTX 4090 (24 GB)", 24.0, "rent-rtx-4090"),
    GpuSpec("RTX 5090 (32 GB)", 32.0, "rent-rtx-5090"),
    GpuSpec("RTX 4090 48GB", 48.0, "rent-rtx-4090-48gb"),
    GpuSpec("L40S (48 GB)", 48.0, "rent-l40s"),
    GpuSpec("A100 80GB", 80.0, "rent-a100-80gb"),
    GpuSpec("H100 (80 GB)", 80.0, "rent-h100"),
    GpuSpec("H200 (141 GB)", 141.0, "rent-h200"),
    GpuSpec("B200 (192 GB)", 192.0, "rent-b200"),
]


def estimate_vram_gb(
    model_key: str,
    bits: float = 8.0,
    context_len: int = 8192,
    concurrency: int = 4,
    fp8_kv: bool = True,
    method: str = "draft_model",
    draft_params_b: float = 1.7,
    draft_bits: float = 8.0,
    tp_size: int = 1,
) -> Dict[str, object]:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {', '.join(MODELS)}")
    if tp_size < 1:
        raise ValueError("tp_size must be >= 1")
    if method not in {"draft_model", "eagle", "ngram"}:
        raise ValueError("method must be one of: draft_model, eagle, ngram")

    spec = MODELS[model_key]
    weights_gb = (spec.params_b * 1e9 * (bits / 8.0)) / (1024**3)
    kv_scale = 0.5 if fp8_kv else 1.0
    kv_gb = (spec.kv_bytes_per_token_bf16 * kv_scale * context_len * concurrency) / (1024**3)
    runtime_overhead_gb = 1.0 + 0.05 * weights_gb

    if method == "draft_model":
        spec_overhead_gb = ((draft_params_b * 1e9 * (draft_bits / 8.0)) / (1024**3)) + 0.35
    elif method == "eagle":
        spec_overhead_gb = 0.04 * weights_gb + 0.30
    else:  # ngram
        spec_overhead_gb = 0.10

    total_gb = weights_gb + kv_gb + runtime_overhead_gb + spec_overhead_gb
    per_gpu_gb = total_gb / tp_size
    safe_per_gpu_gb = per_gpu_gb * 1.10  # 10% headroom guard against offload cliff

    fitting = [
        {"gpu": g.name, "vram_gb": g.vram_gb, "headroom_gb": round(g.vram_gb - per_gpu_gb, 2)}
        for g in GPUS
        if g.vram_gb >= safe_per_gpu_gb
    ]

    return {
        "model": spec.name,
        "method": method,
        "bits": bits,
        "fp8_kv": fp8_kv,
        "context_len": context_len,
        "concurrency": concurrency,
        "tp_size": tp_size,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "runtime_overhead_gb": round(runtime_overhead_gb, 2),
        "speculative_overhead_gb": round(spec_overhead_gb, 2),
        "total_vram_gb": round(total_gb, 2),
        "per_gpu_vram_gb": round(per_gpu_gb, 2),
        "recommended_min_per_gpu_gb": round(safe_per_gpu_gb, 2),
        "fitting_gpus": fitting,
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Preflight VRAM check for vLLM speculative decoding")
    p.add_argument("--model", default="qwen3-32b", choices=sorted(MODELS.keys()))
    p.add_argument("--bits", type=float, default=8.0, help="Target model precision in bits (e.g. 4, 8, 16)")
    p.add_argument("--context", type=int, default=8192, help="Max context length per sequence")
    p.add_argument("--concurrency", type=int, default=4, help="Concurrent sequences")
    p.add_argument("--no-fp8-kv", action="store_true", help="Use BF16 KV cache instead of FP8")
    p.add_argument("--method", default="draft_model", choices=["draft_model", "eagle", "ngram"])
    p.add_argument("--draft-params-b", type=float, default=1.7, help="Draft model parameters in billions")
    p.add_argument("--draft-bits", type=float, default=8.0, help="Draft model precision in bits")
    p.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    args = p.parse_args(argv)

    res = estimate_vram_gb(
        model_key=args.model,
        bits=args.bits,
        context_len=args.context,
        concurrency=args.concurrency,
        fp8_kv=not args.no_fp8_kv,
        method=args.method,
        draft_params_b=args.draft_params_b,
        draft_bits=args.draft_bits,
        tp_size=args.tp,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Model: {res['model']} ({res['bits']}-bit, method={res['method']}, TP={res['tp_size']})")
        print(
            f"Breakdown: weights={res['weights_gb']} GB | KV={res['kv_cache_gb']} GB | "
            f"runtime={res['runtime_overhead_gb']} GB | spec={res['speculative_overhead_gb']} GB"
        )
        print(
            f"Per-GPU estimate: {res['per_gpu_vram_gb']} GB "
            f"(recommended >= {res['recommended_min_per_gpu_gb']} GB with 10% headroom)"
        )
        if res["fitting_gpus"]:
            names = ", ".join(f"{g['gpu']} (+{g['headroom_gb']} GB)" for g in res["fitting_gpus"])
            print(f"Fitting GPUs: {names}")
        else:
            print("Fitting GPUs: None at current TP — increase --tp or lower --bits / --context.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
