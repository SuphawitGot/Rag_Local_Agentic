"""Removed files: out of every answer at once, restorable for TRASH_DAYS, then deleted for good.

RagSale runs with nobody maintaining it (2026-11-26), so the admin page must be able to take a wrong or
duplicate upload out, and a mistake must be undoable without a terminal. Removing moves the file's
chunks (text, metadata, vectors) and its PDF to data/trash/<document_id>/; restoring puts them back
exactly, with no new OCR or embedding. Project names, cover titles, kinds and project cards stay in
data/projects.sqlite3 (keyed by document ID), so a restored file comes back under its old project.
data/trash is inside data/, so the daily backup holds it too.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import ingest_queue
from . import projects as project_store
from .exact_search import forget_pages
from .vector_store import get_collection

TRASH_DAYS = 30
MARKER = 'removed.json'  # Written after the copy is complete: a folder without it is no removed file.


def trash_dir():
    return Path(project_store.PROJECT_DB).parent / 'trash'


def _busy(document_id):
    return any(job['document_id'] == document_id and job['status'] in ('queued', 'processing')
               for job in ingest_queue.jobs([document_id]))


def remove(document_id, upload_dir, removed_by=''):
    """Take a file out of RagSale into the trash; returns what was removed."""
    collection = get_collection()
    stored = collection.get(where={'document_id': document_id}, include=['documents', 'metadatas', 'embeddings'])
    if not stored['ids']:
        raise KeyError('This file is not in RagSale (already removed?).')
    if _busy(document_id):
        raise ValueError('This file is still being read. Remove it when its upload is finished.')
    folder = trash_dir() / document_id
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'vectors.npy', np.asarray(stored['embeddings'], dtype=np.float32))
    (folder / 'chunks.json').write_text(json.dumps(
        {'ids': stored['ids'], 'documents': stored['documents'], 'metadatas': stored['metadatas']},
        ensure_ascii=False))
    pdf = Path(upload_dir) / f'{document_id}.pdf'
    if pdf.is_file():
        shutil.move(str(pdf), str(folder / 'file.pdf'))
    removed = {'document_id': document_id, 'filename': (stored['metadatas'][0] or {}).get('filename', ''),
               'removed_at': time.time(), 'removed_by': removed_by, 'chunks': len(stored['ids'])}
    (folder / MARKER).write_text(json.dumps(removed, ensure_ascii=False))
    collection.delete(where={'document_id': document_id})
    forget_pages()
    return removed


def purge(now=None):
    """Delete for good what was removed more than TRASH_DAYS ago; returns the file names."""
    now = time.time() if now is None else now
    gone = []
    for marker in sorted(trash_dir().glob(f'*/{MARKER}')):
        removed = json.loads(marker.read_text())
        if now - removed['removed_at'] > TRASH_DAYS * 86400:
            shutil.rmtree(marker.parent)
            gone.append(removed['filename'])
    return gone


def removed_files(now=None):
    """Files in the trash, newest first, each with the days left before it is deleted for good."""
    now = time.time() if now is None else now
    purge(now)
    found = []
    for marker in trash_dir().glob(f'*/{MARKER}'):
        removed = json.loads(marker.read_text())
        left = TRASH_DAYS - (now - removed['removed_at']) / 86400
        found.append({**removed, 'days_left': max(0, int(left + 0.999))})
    return sorted(found, key=lambda r: -r['removed_at'])


def restore(document_id, upload_dir):
    """Put a removed file back, exactly as it was; returns its entry."""
    from .document_files import file_sha256, stored_documents
    folder = trash_dir() / document_id
    if not (folder / MARKER).is_file():
        raise KeyError('This file is not in the trash (deleted for good after 30 days?).')
    removed = json.loads((folder / MARKER).read_text())
    collection = get_collection()
    if collection.get(where={'document_id': document_id}, limit=1)['ids']:
        raise ValueError(f"{removed['filename']} is already in RagSale.")
    pdf = folder / 'file.pdf'
    if pdf.is_file():
        sha = file_sha256(pdf.read_bytes())
        again = next((d for d in stored_documents(upload_dir) if d['sha256'] == sha), None)
        if again:
            raise ValueError(f"The same file was uploaded again as {again['filename']}: restoring it would "
                             'make it a second copy.')
    chunks = json.loads((folder / 'chunks.json').read_text())
    vectors = np.load(folder / 'vectors.npy')
    for start in range(0, len(chunks['ids']), 100):
        end = start + 100
        collection.upsert(ids=chunks['ids'][start:end], documents=chunks['documents'][start:end],
                          metadatas=chunks['metadatas'][start:end], embeddings=vectors[start:end].tolist())
    if pdf.is_file():
        Path(upload_dir).mkdir(parents=True, exist_ok=True)
        shutil.move(str(pdf), str(Path(upload_dir) / f'{document_id}.pdf'))
    shutil.rmtree(folder)
    forget_pages()
    return removed
