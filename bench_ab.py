#!/usr/bin/env python3
"""Stdlib-only OpenAI-compatible A/B latency benchmark for vLLM speculative decoding."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.request
from typing import Dict, List


def run_once(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int) -> Dict[str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    completion_tokens = int(data.get("usage", {}).get("completion_tokens", 0))
    tps = (completion_tokens / elapsed) if elapsed > 0 else 0.0
    return {"elapsed_s": elapsed, "completion_tokens": float(completion_tokens), "tok_per_s": tps}


def summarize(runs: List[Dict[str, float]]) -> Dict[str, float]:
    if not runs:
        return {"runs": 0, "median_s": 0.0, "median_tok_per_s": 0.0}
    return {
        "runs": len(runs),
        "median_s": round(statistics.median(r["elapsed_s"] for r in runs), 3),
        "median_tok_per_s": round(statistics.median(r["tok_per_s"] for r in runs), 2),
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="A/B latency benchmark against an OpenAI-compatible vLLM endpoint")
    p.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", default="Write a concise Python function that merges two sorted lists.")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--dry-run", action="store_true", help="Print request config without calling the endpoint")
    args = p.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"base_url": args.base_url, "model": args.model, "runs": args.runs, "max_tokens": args.max_tokens}))
        return 0

    results = [run_once(args.base_url, args.api_key, args.model, args.prompt, args.max_tokens) for _ in range(args.runs)]
    print(json.dumps(summarize(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
