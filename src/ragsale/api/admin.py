"""The admin page's API: login, files (remove to the trash, restore), status. Project changes
(api/projects.py) and reading feedback (api/feedback.py) also require the admin login."""
import logging
import shutil
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .. import admin, deploy_check
from ..rag import trash
from ..rag.projects import guess_kind, kind_overrides, list_projects
from ..rag.vector_store import get_collection
from . import documents

router = APIRouter(prefix='/admin', tags=['admin'])
logger = logging.getLogger(__name__)
COOKIE = 'ragsale_admin'


def require_admin(request: Request):
    if not admin.valid(request.cookies.get(COOKIE)):
        raise HTTPException(401, 'Log in on the admin page first.')


class Login(BaseModel):
    password: str = Field(min_length=1, max_length=200)


@router.get('/session')
async def session(request: Request):
    return {'logged_in': admin.valid(request.cookies.get(COOKIE)), 'password_set': admin.password_set()}


@router.post('/login')
async def login(body: Login, request: Request, response: Response):
    if not admin.password_set():
        raise HTTPException(409, 'No admin password is set yet. On the RagSale PC run: '
                                 'uv run python -m ragsale.admin --set-password')
    client = request.client.host if request.client else ''
    try:
        token = await run_in_threadpool(admin.login, body.password, client)
    except admin.TooManyAttempts as error:
        raise HTTPException(429, str(error)) from error
    if token is None:
        logger.warning('Wrong admin password from %s', client)
        raise HTTPException(401, 'Wrong password.')
    response.set_cookie(COOKIE, token, max_age=admin.SESSION_HOURS * 3600, httponly=True, samesite='strict', path='/api')
    return {'logged_in': True}


@router.post('/logout')
async def logout(request: Request, response: Response):
    admin.logout(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path='/api')
    return {'logged_in': False}


def _files():
    """Every indexed file with its project, kind and number of text pieces."""
    counts = {}
    for metadata in get_collection().get(include=['metadatas'])['metadatas'] or []:
        document_id = (metadata or {}).get('document_id')
        counts[document_id] = counts.get(document_id, 0) + 1
    overrides = kind_overrides()
    return [{'document_id': d['document_id'], 'filename': d['filename'], 'project_id': p['project_id'],
             'project_name': p['project_name'], 'kind': d['kind'],
             'kind_set_by_hand': d['document_id'] in overrides, 'guessed_kind': guess_kind(d['filename']),
             'cover_title': d.get('cover_title'), 'chunks': counts.get(d['document_id'], 0)}
            for p in list_projects() for d in p['documents']]


@router.get('/files', dependencies=[Depends(require_admin)])
async def files():
    return await run_in_threadpool(_files)


@router.delete('/files/{document_id}', dependencies=[Depends(require_admin)])
async def remove(document_id: str, request: Request):
    client = request.client.host if request.client else ''
    async with documents.UPLOAD_LOCK:  # Not while an upload checks for duplicates.
        try:
            removed = await run_in_threadpool(trash.remove, document_id, documents.UPLOAD_DIR, client)
        except KeyError as error:
            raise HTTPException(404, error.args[0]) from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
    logger.warning('Admin at %s removed %s (%s) to the trash', client, removed['filename'], document_id)
    return removed


@router.get('/removed', dependencies=[Depends(require_admin)])
async def removed():
    return await run_in_threadpool(trash.removed_files)


@router.post('/removed/{document_id}/restore', dependencies=[Depends(require_admin)])
async def restore(document_id: str, request: Request):
    async with documents.UPLOAD_LOCK:
        try:
            restored = await run_in_threadpool(trash.restore, document_id, documents.UPLOAD_DIR)
        except KeyError as error:
            raise HTTPException(404, error.args[0]) from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
    logger.warning('Admin at %s restored %s (%s)', request.client.host if request.client else '',
                   restored['filename'], document_id)
    return restored


def _status():
    from ..backup import BACKUP_DIR, PREFIX
    backups = sorted(BACKUP_DIR.glob(f'{PREFIX}*.tar.gz'), key=lambda p: p.stat().st_mtime)
    disk = shutil.disk_usage(deploy_check.ROOT)
    catalog = list_projects()
    return {'warnings': deploy_check.check(),
            'disk_free_gb': round(disk.free / 1024 ** 3, 1), 'disk_total_gb': round(disk.total / 1024 ** 3, 1),
            'backups': len(backups),
            'last_backup': datetime.fromtimestamp(backups[-1].stat().st_mtime).isoformat(timespec='minutes')
            if backups else None,
            'projects': sum(p['kind'] != 'reference' for p in catalog),
            'reference_documents': sum(p['kind'] == 'reference' for p in catalog),
            'files': sum(len(p['documents']) for p in catalog), 'removed_files': len(trash.removed_files())}


@router.get('/status', dependencies=[Depends(require_admin)])
async def status():
    return await run_in_threadpool(_status)
