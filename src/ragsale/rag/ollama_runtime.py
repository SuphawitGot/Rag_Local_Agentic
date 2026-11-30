"""Shared runner settings prevent context changes between chat stages."""
import logging
import os

# Keep the existing scope capacity; lowering it could truncate candidate evidence.
CONTEXT_LENGTH = 16384
# qwen3:14b since v1.16.0: as accurate as qwen3:8b on the evaluation after the 14b tuning and
# better on open questions, ~20% slower, 12 GB. QWEN_MODEL=qwen3:8b switches back, no code change.
# Since 2026-11-26 under its own name, a copy of qwen3:14b made with `ollama cp qwen3:14b ragsale-qwen3-14b`
# (no extra disk): a later `ollama pull qwen3:14b` can bring new weights under the old name, and
# nobody would re-test RagSale with them. deploy_check warns if the file still changes.
DEFAULT_QWEN_MODEL = 'ragsale-qwen3-14b'


def qwen_model():
    return os.getenv('QWEN_MODEL', DEFAULT_QWEN_MODEL)


def log_metrics(role, body):
    """Ollama reports durations in nanoseconds; do not log user/source content."""
    metrics = {key + '_s': round(body[key] / 1_000_000_000, 3)
               for key in ('total_duration', 'load_duration', 'prompt_eval_duration', 'eval_duration')
               if isinstance(body.get(key), (int, float))}
    logging.getLogger(__name__).info('Ollama metrics role=%s %s', role, metrics)
