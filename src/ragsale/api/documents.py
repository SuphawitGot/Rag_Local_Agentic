"""Receive PDFs and index their text for retrieval."""

import asyncio
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from ..rag.document_files import stored_documents
from ..rag import ingest_queue, limits
from ..rag.vector_store import get_collection, list_documents
from ..deploy_check import MIN_FREE_GB, free_gb
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])
UPLOAD_DIR = Path(__file__).resolve().parents[3] / "uploads"
MAX_UPLOAD_BYTES = ingest_queue.MAX_PDF_BYTES
DOCUMENT_ID = re.compile(r"[0-9a-f]{32}")
# One upload at a time: the duplicate check and the queueing must not interleave.
UPLOAD_LOCK = asyncio.Lock()


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    size_bytes: int
    # "queued": saved and waiting for the background worker (GET /documents/jobs shows
    # progress); "duplicate": these exact bytes are already indexed or queued.
    status: Literal['queued', 'duplicate']
    text_pages: int = 0
    chunks: int = 0
    ocr_pages: int = 0
    # Other documents already using this file name: both are kept, and a question naming
    # it asks the user which one is meant.
    same_name_document_ids: list[str] = Field(default_factory=list)


class JobStatus(BaseModel):
    document_id: str
    filename: str
    size_bytes: int
    status: Literal['queued', 'processing', 'ready', 'failed']
    queue_position: int | None = None  # 1 = next to be processed.
    error: str | None = None
    same_name_document_ids: list[str] = Field(default_factory=list)
    # When ready: page/chunk counts, light health checks (None if the check could not run)
    # and the cover title (a second name questions can use).
    result: dict | None = None


class DocumentSummary(BaseModel):
    document_id: str
    filename: str


@router.get("", response_model=list[DocumentSummary])
async def get_documents():
    """Return document choices from indexed chunk metadata."""
    try:
        return await run_in_threadpool(list_documents)
    except Exception as error:
        logger.exception("Could not list indexed documents")
        raise HTTPException(
            503, "Could not load indexed documents. Please try again."
        ) from error


def _indexed_filename(document_id):
    metadatas = get_collection().get(where={'document_id': document_id}, limit=1, include=['metadatas'])['metadatas']
    return (metadatas[0] or {}).get('filename') if metadatas else None


@router.get("/{document_id}/file")
async def get_document_file(document_id: str):
    """The original PDF, shown in the browser; a source link adds #page=N to open that page."""
    path = UPLOAD_DIR / f"{document_id}.pdf"
    # Saved PDFs are named by uuid4().hex, so anything else (like ../) is never a path here.
    if not DOCUMENT_ID.fullmatch(document_id) or not path.is_file():
        raise HTTPException(404, "This PDF is no longer available.")
    filename = await run_in_threadpool(_indexed_filename, document_id)
    if not filename:
        raise HTTPException(404, "This PDF is no longer available.")
    return FileResponse(path, media_type="application/pdf", filename=filename, content_disposition_type="inline")


class UploadLimits(BaseModel):
    max_bytes: int
    max_pages: int


@router.get("/limits", response_model=UploadLimits)
async def get_limits():
    """The website shows these and checks file sizes before sending."""
    return UploadLimits(max_bytes=MAX_UPLOAD_BYTES, max_pages=limits.MAX_PDF_PAGES)


@router.get("/jobs", response_model=list[JobStatus])
async def get_jobs(ids: str | None = None):
    """Background indexing jobs, newest first; `ids` (comma-separated) narrows the list."""
    wanted = [i for i in (ids or '').split(',') if i] if ids is not None else None
    try:
        return await run_in_threadpool(ingest_queue.jobs, wanted)
    except Exception as error:
        logger.exception("Could not read indexing jobs")
        raise HTTPException(503, "Could not read upload progress. Please try again.") from error


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_document(file: UploadFile, response: Response):
    try:
        # Use the original name for display only, never as a storage path.
        filename = (file.filename or "").replace("\\", "/").split("/")[-1]
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(415, "Please select a PDF file.")
        too_big = f"PDF must be {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB or smaller."
        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, too_big)
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, too_big)
        if not content:
            raise HTTPException(400, "The uploaded file is empty.")
        # Basic signature check, not full PDF parsing or text extraction.
        if not content.startswith(b"%PDF-"):
            raise HTTPException(415, "The file does not have a PDF header.")
        # Nobody watches this PC's disk: a full disk would break indexing and the backups half way.
        if free_gb() < MIN_FREE_GB:
            raise HTTPException(507, f"The RagSale PC's disk is almost full (under {MIN_FREE_GB} GB free), so "
                                "new uploads are refused. Free some space on that PC, then upload again.")
        async with UPLOAD_LOCK:
            existing = await run_in_threadpool(stored_documents, UPLOAD_DIR)
            try:
                # Duplicates (indexed or queued) are skipped; a different file with the same
                # name is kept. The slow part (OCR, embedding, checks) runs in the background
                # worker, so a closed browser tab or a long batch no longer stops anything.
                accepted = await run_in_threadpool(ingest_queue.submit, content, filename, existing, UPLOAD_DIR)
            except OSError as error:
                raise HTTPException(500, "Could not save the PDF. Please try again.") from error
        if accepted["status"] == "duplicate":
            response.status_code = 200
        return UploadResponse(
            document_id=accepted["document_id"],
            filename=accepted["filename"],
            size_bytes=len(content),
            status=accepted["status"],
            same_name_document_ids=accepted["same_name_document_ids"],
        )
    finally:
        await file.close()
