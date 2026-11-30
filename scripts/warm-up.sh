#!/usr/bin/env bash
# Load both models once RagSale answers, so the first question does not wait for them (a cold start
# took 158 s: Qwen into the GPU 82 s, F2LLM from disk 64 s). start-ragsale.sh runs it after each (re)start.
# Same context size as the backend (ollama_runtime.CONTEXT_LENGTH), or Ollama loads Qwen again on the
# first question.
set -u
LOCAL="http://localhost:${RAGSALE_PORT:-8000}"
for _ in $(seq 300); do curl -sf -m 2 "$LOCAL/api/health" >/dev/null && break; sleep 2; done
curl -s -m 600 -X POST "$LOCAL/api/search" -H 'content-type: application/json' \
    -d '{"question": "warm up", "top_k": 1}' >/dev/null
curl -s -m 600 "${OLLAMA_BASE_URL:-http://127.0.0.1:11434}/api/generate" \
    -d "{\"model\": \"${QWEN_MODEL:-ragsale-qwen3-14b}\", \"keep_alive\": \"${OLLAMA_KEEP_ALIVE:-24h}\", \"options\": {\"num_ctx\": 16384}}" >/dev/null
exit 0
