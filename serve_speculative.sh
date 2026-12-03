#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-32B-FP8}"
METHOD="${METHOD:-ngram}" # draft_model | eagle | ngram
DRAFT_MODEL="${DRAFT_MODEL:-Qwen/Qwen3-1.7B}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
PORT="${PORT:-8000}"

case "$METHOD" in
  draft_model)
    SPEC_JSON="{\"method\":\"draft_model\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}"
    ;;
  eagle)
    SPEC_JSON="{\"method\":\"eagle\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}"
    ;;
  ngram)
    SPEC_JSON="{\"method\":\"ngram\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS},\"prompt_lookup_max\":4}"
    ;;
  *)
    echo "Unsupported METHOD=${METHOD}. Use draft_model, eagle, or ngram." >&2
    exit 1
    ;;
esac

exec vllm serve "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --speculative-config "${SPEC_JSON}"
