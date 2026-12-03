# vLLM Speculative Decoding on a Rented GPU

We are the CloudGPU team. This MIT-licensed starter kit helps you size VRAM before enabling speculative decoding (`draft_model`, `eagle`, or `ngram`) in vLLM, avoid the CPU/PCIe offload cliff on single or multi-GPU instances, launch vLLM with FP8 KV cache, and run a zero-dependency A/B latency benchmark.

- **Interactive VRAM calculator (100 open-weight models, no signup):** [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- **Model VRAM pages:** [Qwen3-32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4) · [Llama 3.3 70B](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=github&utm_medium=github&utm_campaign=v4) · [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=github&utm_medium=github&utm_campaign=v4)
- **GPU rental & templates:** [Rent GPU for vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=github&utm_medium=github&utm_campaign=v4) · [vLLM Template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing (per-minute billing, 1-minute minimum, stops when destroyed)](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) · [Live GPU Availability](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)

## Why preflight VRAM before enabling speculative decoding?

Adding a draft model or EAGLE head consumes extra VRAM on top of target weights and KV cache. When total memory crosses the card's VRAM limit and spills into system RAM over PCIe, verification steps stall and speculative decoding becomes slower than standard decoding.

## Quick start

### 1. Run the stdlib VRAM preflight CLI

```bash
python3 vram_preflight.py \
  --model qwen3-32b \
  --bits 8 \
  --context 8192 \
  --concurrency 4 \
  --method draft_model \
  --draft-params-b 1.7
```

Use `--json` for machine-readable output or `--method eagle` / `--method ngram` to compare overhead.

### 2. Launch vLLM with speculative decoding

```bash
MODEL=Qwen/Qwen3-32B-FP8 \
METHOD=ngram \
NUM_SPEC_TOKENS=5 \
TP_SIZE=1 \
./serve_speculative.sh
```

Works on any Linux machine with an NVIDIA GPU (RTX 5090, RTX 4090 48GB, L40S, A100 80GB, H100, H200, B200).

### 3. Run the A/B latency check

```bash
python3 bench_ab.py \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --model Qwen/Qwen3-32B-FP8 \
  --runs 5
```

## Run tests locally

```bash
python3 -m unittest discover -s tests -v
bash -n serve_speculative.sh
```
