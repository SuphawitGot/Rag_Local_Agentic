"""Lightweight health route; does not download data or load embedding models.

`warnings` are the self-checks of deploy_check (Ollama or Qwen changed, disk full, no recent
backup), at most once a minute, so the website can show them next to the "Connected" lamp."""

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from ..deploy_check import cached_warnings

router = APIRouter()


@router.get('/health')
async def health():
    return {"status": "ok", "warnings": await run_in_threadpool(cached_warnings)}
