from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..feedback import add_comment, list_feedback, save_feedback
from .admin import require_admin

router = APIRouter(tags=['feedback'])


class FeedbackSource(BaseModel):
    filename: str | None = Field(default=None, max_length=300)
    page: int | None = None
    project_name: str | None = Field(default=None, max_length=300)
    citation: int | None = None


class FeedbackIn(BaseModel):
    """👍/👎 on one answer, with what is needed to check it later."""
    rating: Literal['up', 'down']
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(max_length=20000)
    sources: list[FeedbackSource] = Field(default_factory=list, max_length=60)
    intent: str | None = Field(default=None, max_length=40)
    seconds: float | None = Field(default=None, ge=0)
    comment: str = Field(default='', max_length=1000)


class FeedbackComment(BaseModel):
    comment: str = Field(min_length=1, max_length=1000)


@router.post('/feedback', status_code=201)
async def post_feedback(feedback: FeedbackIn):
    feedback_id = await run_in_threadpool(
        save_feedback, feedback.rating, feedback.question, feedback.answer,
        [s.model_dump() for s in feedback.sources], feedback.intent, feedback.seconds, feedback.comment)
    return {'feedback_id': feedback_id}


@router.put('/feedback/{feedback_id}/comment')
async def put_comment(feedback_id: int, body: FeedbackComment):
    try:
        await run_in_threadpool(add_comment, feedback_id, body.comment)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    return {'feedback_id': feedback_id}


@router.get('/feedback', dependencies=[Depends(require_admin)])  # Colleagues' questions: admin only.
async def get_feedback(limit: int = 100, rating: Literal['up', 'down'] | None = None):
    return await run_in_threadpool(list_feedback, max(1, min(limit, 1000)), rating)
