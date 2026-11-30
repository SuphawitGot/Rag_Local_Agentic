import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..rag.projects import (assign_project, group_documents, list_projects, rename_project, set_kind,
                             ungroup_document)
from .admin import require_admin
from .documents import DocumentSummary

router = APIRouter(tags=['projects'])
logger = logging.getLogger(__name__)


class ProjectDocument(DocumentSummary):
    cover_title: str | None = None  # A second, automatic name read from page 1.
    kind: Literal['project', 'reference'] = 'project'


class ProjectSummary(BaseModel):
    project_id: str
    project_name: str
    documents: list[ProjectDocument]
    kind: Literal['project', 'reference'] = 'project'  # Reference: manuals and datasheets.


class DocumentKind(BaseModel):
    kind: Literal['project', 'reference', 'auto']


class ProjectAssignment(BaseModel):
    project_name: str = Field(min_length=1, max_length=120)


class ProjectGroup(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=500)
    project_name: str = Field(min_length=1, max_length=120)


async def _call(function, *args):
    """Run a project change; a user-fixable problem is 422, anything else 503."""
    try:
        return await run_in_threadpool(function, *args)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        logger.exception('Project change failed')
        raise HTTPException(503, 'Could not save the project change. Please try again.') from error


@router.get('/projects', response_model=list[ProjectSummary])
async def get_projects():
    try:
        return await run_in_threadpool(list_projects)
    except Exception as error:
        logger.exception('Could not load projects')
        raise HTTPException(503, 'Could not load projects. Please try again.') from error


@router.put('/documents/{document_id}/project', dependencies=[Depends(require_admin)])
async def set_project(document_id: str, request: ProjectAssignment):
    try:
        return await run_in_threadpool(assign_project, document_id, request.project_name)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        logger.exception('Could not save project assignment')
        raise HTTPException(503, 'Could not save project assignment. Please try again.') from error


# Admin endpoints (the admin page, /admin; login required): grouping is automatic (revisions, folder
# import); these let the admin correct a group if the automatic rule ever gets one wrong.
@router.post('/projects/group', dependencies=[Depends(require_admin)])
async def group(request: ProjectGroup):
    """Put files in one project (joining an existing project with that name)."""
    return await _call(group_documents, request.document_ids, request.project_name)


@router.put('/projects/{project_id}/name', dependencies=[Depends(require_admin)])
async def rename(project_id: str, request: ProjectAssignment):
    """Rename a project; another project's name merges the two."""
    return await _call(rename_project, project_id, request.project_name)


@router.delete('/documents/{document_id}/project', dependencies=[Depends(require_admin)])
async def ungroup(document_id: str):
    """Take a file out of its project; it becomes its own project again."""
    return await _call(ungroup_document, document_id)


@router.put('/documents/{document_id}/kind', dependencies=[Depends(require_admin)])
async def kind(document_id: str, request: DocumentKind):
    """Mark a file as a reference document (manual, datasheet) or a project; 'auto' returns
    it to the file-name rule. Reference documents are left out of "which projects" lists."""
    await _call(set_kind, document_id, request.kind)
    return {'document_id': document_id, 'kind': request.kind}
