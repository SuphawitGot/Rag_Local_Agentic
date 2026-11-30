"""Index uploaded PDFs in the background, one at a time, in upload order.

An upload only validates and saves the file, then queues it here; a single worker
thread does the slow part (text extraction, OCR, embedding, health check, cover title).
So closing the browser tab no longer stops a batch, and jobs are kept in SQLite, so a
backend restart resumes queued work instead of losing it.
"""
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from uuid import uuid4

from .document_files import file_sha256, same_filename
from .limits import MAX_PDF_BYTES

logger = logging.getLogger(__name__)

JOB_DB = Path(__file__).resolve().parents[3] / 'data' / 'ingest_jobs.sqlite3'
UPLOAD_DIR = Path(__file__).resolve().parents[3] / 'uploads'
RECENT_JOBS = 500
SCHEMA = '''CREATE TABLE IF NOT EXISTS jobs (
    document_id TEXT PRIMARY KEY, filename TEXT, size_bytes INTEGER, sha256 TEXT,
    same_name TEXT, status TEXT, error TEXT, result TEXT, created REAL, updated REAL, project TEXT)'''
COLUMNS = ('document_id', 'filename', 'size_bytes', 'sha256', 'same_name', 'status', 'error', 'result',
           'created', 'updated', 'project')
_wake = threading.Event()
_worker = None


def _db():
    JOB_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(JOB_DB, timeout=30)
    db.execute(SCHEMA)
    if 'project' not in {row[1] for row in db.execute('PRAGMA table_info(jobs)')}:
        db.execute('ALTER TABLE jobs ADD COLUMN project TEXT')  # Job databases from before v1.6.
    return db


def _row(values):
    job = dict(zip(COLUMNS, values))
    job['same_name_document_ids'] = json.loads(job.pop('same_name') or '[]')
    job['result'] = json.loads(job['result']) if job['result'] else None
    return job


def check_pdf(content):
    """The reason a file cannot be queued, or None. Same rules for the website and folders."""
    if not content:
        return 'The file is empty.'
    if len(content) > MAX_PDF_BYTES:
        return f'PDF must be {MAX_PDF_BYTES // (1024 * 1024)} MiB or smaller.'
    if not content.startswith(b'%PDF-'):
        return 'The file does not have a PDF header.'
    return None


def submit(content, filename, indexed, upload_dir=None, project=None):
    """Save one checked PDF and queue it, unless the same bytes are indexed or queued.

    `indexed` is document_files.stored_documents(). The duplicate check, the saved file
    and the queue entry happen under one SQLite write lock, so the website and a folder
    import running at the same time never queue the same file twice. A different file
    with the same name is kept; `same_name_document_ids` lists the others. With `project`,
    the file joins that project once it is indexed (folder import --group-by-folder).
    """
    sha256 = file_sha256(content)
    db = _db()
    destination = None
    try:
        db.execute('BEGIN IMMEDIATE')
        pending = [_row(r) for r in db.execute(
            f'SELECT {", ".join(COLUMNS)} FROM jobs WHERE status IN ("queued", "processing")')]
        known = list(indexed) + [{'document_id': j['document_id'], 'filename': j['filename'], 'sha256': j['sha256']}
                                 for j in pending]
        same_bytes = next((d for d in known if d['sha256'] == sha256), None)
        if same_bytes:
            db.rollback()
            return {'status': 'duplicate', 'document_id': same_bytes['document_id'],
                    'filename': same_bytes['filename'], 'same_name_document_ids': [],
                    'pending': any(j['document_id'] == same_bytes['document_id'] for j in pending)}
        same_name = [d['document_id'] for d in known if same_filename(d['filename'], filename)]
        document_id = uuid4().hex
        folder = Path(upload_dir or UPLOAD_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f'{document_id}.pdf'
        with destination.open('xb') as output:
            output.write(content)
        now = time.time()
        db.execute('INSERT INTO jobs (document_id, filename, size_bytes, sha256, same_name, status, created, updated, '
                   'project) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                   (document_id, filename, len(content), sha256, json.dumps(same_name), 'queued', now, now, project))
        db.commit()
    except BaseException:
        db.rollback()
        if destination is not None:
            destination.unlink(missing_ok=True)
        raise
    finally:
        db.close()
    _wake.set()
    return {'status': 'queued', 'document_id': document_id, 'filename': filename,
            'same_name_document_ids': same_name}


def set_job_project(document_id, project):
    """A queued file joins `project` once it is indexed."""
    with _db() as db:
        db.execute('UPDATE jobs SET project=? WHERE document_id=?', (project, document_id))


def pending_fingerprints():
    """{sha256: job} for files saved but not indexed yet: a second copy is a duplicate too."""
    with _db() as db:
        rows = db.execute(f'SELECT {", ".join(COLUMNS)} FROM jobs WHERE status IN ("queued", "processing")').fetchall()
    return {job['sha256']: job for job in map(_row, rows)}


def jobs(document_ids=None):
    """Jobs, newest first, each with its place in the queue (1 = next) while queued."""
    with _db() as db:
        # Unfinished jobs always: with more than RECENT_JOBS uploads at once, the oldest waiting files
        # (the next to run) fell out of the list and their queue places were wrong (2026-11-24).
        rows = db.execute(f'SELECT {", ".join(COLUMNS)} FROM jobs WHERE status IN ("queued", "processing") '
                          f'UNION SELECT {", ".join(COLUMNS)} FROM (SELECT * FROM jobs ORDER BY created DESC LIMIT ?) '
                          'ORDER BY created DESC', (RECENT_JOBS,)).fetchall()
    found = [_row(r) for r in rows]
    queued = sorted((j for j in found if j['status'] == 'queued'), key=lambda j: j['created'])
    place = {j['document_id']: i for i, j in enumerate(queued, 1)}
    for job in found:
        job['queue_position'] = place.get(job['document_id'])
    if document_ids is not None:
        wanted = set(document_ids)
        found = [j for j in found if j['document_id'] in wanted]
    return found


def _set(document_id, status, error=None, result=None):
    with _db() as db:
        db.execute('UPDATE jobs SET status=?, error=?, result=?, updated=? WHERE document_id=?',
                   (status, error, json.dumps(result) if result is not None else None, time.time(), document_id))


def pause_file():
    return JOB_DB.parent / 'maintenance.lock'


def paused():
    """A backup or restore holds data/maintenance.lock (with its process ID): the worker
    starts no new file meanwhile; uploads are still accepted and wait in the queue. A lock
    left by a process that no longer runs is ignored."""
    try:
        pid = int(pause_file().read_text().strip() or 0)
    except (OSError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim_next():
    """Mark the oldest queued job "processing" and return it, in one step: the backend's
    worker and a folder import's --run worker never take the same file."""
    if paused():
        return None
    with _db() as db:
        row = db.execute(f'UPDATE jobs SET status="processing", updated=? WHERE document_id = '
                         '(SELECT document_id FROM jobs WHERE status="queued" ORDER BY created LIMIT 1) '
                         f'RETURNING {", ".join(COLUMNS)}', (time.time(),)).fetchone()
    return _row(row) if row else None


def process(job, upload_dir=None):
    """Index one queued file; failures remove its saved PDF and any partial chunks."""
    from .index_health import check_uploaded_document
    from .ocr import OCRUnavailableError
    from .pdf_ingestion import index_pdf
    from .project_groups import auto_group
    from .project_cards import remember_card
    from .projects import group_documents, remember_cover_title
    from .vector_store import get_collection
    document_id = job['document_id']
    path = Path(upload_dir or UPLOAD_DIR) / f'{document_id}.pdf'
    _set(document_id, 'processing')
    try:
        counts = index_pdf(path, document_id, job['filename'], job['sha256'])
    except Exception as error:
        if isinstance(error, (ValueError, OCRUnavailableError)):
            message = str(error)  # Written for users ("PDF OCR timed out…").
        else:
            logger.exception('PDF indexing failed for %s', document_id)
            message = 'PDF indexing failed. Please try again.'
        get_collection().delete(where={'document_id': document_id})
        path.unlink(missing_ok=True)
        _set(document_id, 'failed', error=message)
        return
    result = dict(counts)
    try:
        # The document is already searchable; the check only reports what it finds.
        result['health'] = check_uploaded_document(document_id)
    except Exception:
        logger.exception('Health check failed for %s', document_id)
        result['health'] = None
    try:
        # A second, automatic name from the cover; the file name stays the project name.
        result['cover_title'] = remember_cover_title(document_id, path).get('title')
    except Exception:
        logger.exception('Cover title failed for %s', document_id)
        result['cover_title'] = None
    try:
        # What the project is (product, what is inspected, industry), for category questions;
        # about 4 s of Qwen. Manuals get none. A failure leaves the file searchable without a card.
        result['project_card'] = bool(remember_card(document_id, Path(job['filename']).stem, result['cover_title']))
    except Exception:
        logger.exception('Project card failed for %s', document_id)
        result['project_card'] = None
    try:
        if job.get('project'):
            # Folder import --group-by-folder: the file joins its folder's project.
            result['project_name'] = group_documents([document_id], job['project'])['project_name']
        else:
            # A new revision joins its project automatically ("...-REVISE2" -> "...-REVISE1").
            result['project_name'] = auto_group(document_id)
    except Exception:
        logger.exception('Grouping failed for %s', document_id)
        result['project_name'] = None
    _set(document_id, 'ready', result=result)


def recover(upload_dir=None):
    """After a restart, a job left "processing" was cut off: drop its partial chunks and queue it again."""
    from .vector_store import get_collection
    with _db() as db:
        cut = [r[0] for r in db.execute('SELECT document_id FROM jobs WHERE status="processing"')]
    for document_id in cut:
        get_collection().delete(where={'document_id': document_id})
        status = 'queued' if (Path(upload_dir or UPLOAD_DIR) / f'{document_id}.pdf').is_file() else 'failed'
        _set(document_id, status, error=None if status == 'queued' else 'The saved PDF is missing. Upload it again.')
    return cut


def _process_safely(job, upload_dir=None):
    try:
        process(job, upload_dir)
    except Exception:  # Never let one file stop the queue.
        logger.exception('Ingest worker failed on %s', job['document_id'])
        _set(job['document_id'], 'failed', error='PDF indexing failed. Please try again.')


def run_until_empty(upload_dir=None, on_job=None):
    """Process queued jobs in this process until none are left (folder import --run)."""
    while (job := claim_next()) is not None:
        if on_job:
            on_job(job)
        _process_safely(job, upload_dir)


def _run_forever():
    recover()
    while True:
        job = claim_next()
        if job is None:
            _wake.wait(timeout=30)
            _wake.clear()
            continue
        _process_safely(job)


def start_worker():
    """Start the single background worker (once per backend process)."""
    global _worker
    if _worker is None or not _worker.is_alive():
        _worker = threading.Thread(target=_run_forever, name='ingest-worker', daemon=True)
        _worker.start()
    return _worker
