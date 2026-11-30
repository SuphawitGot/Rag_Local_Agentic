"""Question -> vector retrieval -> local Qwen -> cited answer."""

import asyncio
import logging
import json
import os
from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from typing import Literal
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool
from .search import SearchRequest, SearchMatch
from ..rag.answering import GenerationError
from ..rag.project_chat import project_chat
from ..rag.agent_controller import agent_chat
from .projects import ProjectSummary
from ..rag.timing import capture

router = APIRouter(tags=['chat'])
logger = logging.getLogger(__name__)


class CitedSource(SearchMatch):
    citation: int
    distance: float | None = None


class StageTiming(BaseModel):
    name: str
    seconds: float
    calls: int


class ChatTiming(BaseModel):
    total_seconds: float
    other_seconds: float
    stages: list[StageTiming]


class ReportFile(BaseModel):
    title: str
    filename: str
    markdown: str


class SuggestedQuestion(BaseModel):
    label: str
    question: str


class ChatResponse(BaseModel):
    type: Literal['answer', 'clarification'] = 'answer'
    answer: str
    sources: list[CitedSource]
    insufficient_evidence: bool
    question: str | None = None
    project_options: list[ProjectSummary] = Field(default_factory=list)
    reason: str | None = None
    timings: ChatTiming | None = None
    agent_coverage: dict | None = None
    report: ReportFile | None = None
    understood_as: str | None = None  # A follow-up rewritten to stand alone.
    suggested_questions: list[SuggestedQuestion] = Field(default_factory=list)  # Asked back after a bare name.
    answer_language: Literal['th', 'en'] | None = None  # Sent back with a project button's question.


class ChatTurn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(default='', max_length=4000)
    projects: list[str] = Field(default_factory=list, max_length=60)  # The projects the answer cited.
    asked_back: bool = False  # This turn asked which project; the next message may only answer that.


class ChatRequest(SearchRequest):
    selected_project_ids: list[str] = Field(default_factory=list, max_length=12)
    search_all: bool = False
    # The previous answer's projects, for a follow-up such as "summarize that project".
    previous_project_ids: list[str] = Field(default_factory=list, max_length=60)
    # The last turns of this chat, oldest first, so "and the lead time?" can be understood.
    history: list[ChatTurn] = Field(default_factory=list, max_length=6)
    # The language of the question the user typed, when a button resends it as understood.
    answer_language: Literal['th', 'en'] | None = None

    @model_validator(mode='after')
    def check_scope(self):
        if self.selected_project_ids and self.search_all:
            raise ValueError('Choose project IDs or search_all, not both.')
        return self


# A "which projects" question over hundreds of projects may take up to 10 minutes (agent_controller.
# discovery_seconds). Browsers wait for an answer at most so long without a byte (Firefox: 5 minutes), so
# an answer not ready after KEEP_ALIVE_AFTER seconds is sent as a stream: the status line at once, a space
# every KEEP_ALIVE_EVERY seconds (JSON allows leading spaces), then the JSON. Its errors come as
# {"detail": ..., "status": code} with HTTP 200, as the status line was already sent.
KEEP_ALIVE_AFTER = 50
KEEP_ALIVE_EVERY = 15


async def _answer(request):
    """(HTTP status, JSON body) for one chat request."""
    with capture() as timer:
        try:
            # The Qwen agent is the default; RAG_CHAT_MODE=legacy restores the previous flow.
            if os.getenv('RAG_CHAT_MODE') == 'legacy':
                result = await run_in_threadpool(project_chat, request.question, request.top_k,
                                                request.selected_project_ids, request.search_all)
            else:
                result = await run_in_threadpool(agent_chat, request.question, request.top_k,
                                                request.selected_project_ids, request.search_all,
                                                request.previous_project_ids,
                                                [t.model_dump() for t in request.history],
                                                request.answer_language)
            return 200, ChatResponse.model_validate({**result, 'timings': timer.result()}).model_dump(mode='json')
        except (ValueError, GenerationError) as exc:
            return (422 if isinstance(exc, ValueError) else 503,
                    {'detail': {'message': str(exc), 'timings': timer.result()}})
        except Exception:
            logger.exception('Chat failed')
            return 503, {'detail': {'message': 'Could not answer this question. Please try again.',
                                    'timings': timer.result()}}
        finally:
            logger.info('Chat timings: %s', json.dumps(timer.result()))


async def _kept_alive(task):
    while not task.done():
        done, _ = await asyncio.wait({task}, timeout=KEEP_ALIVE_EVERY)
        if not done:
            yield b' '
    status, body = task.result()
    yield json.dumps(body if status == 200 else {**body, 'status': status}, ensure_ascii=False).encode()


@router.post('/chat', response_model=ChatResponse)
async def chat(request: ChatRequest):
    task = asyncio.ensure_future(_answer(request))
    try:
        status, body = await asyncio.wait_for(asyncio.shield(task), KEEP_ALIVE_AFTER)
    except asyncio.TimeoutError:
        return StreamingResponse(_kept_alive(task), media_type='application/json')
    return JSONResponse(body, status_code=status)
