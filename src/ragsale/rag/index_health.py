"""Deterministic health checks for indexed documents (no LLM decides pass or fail).

Used two ways: right after an upload, on that one document (light checks only), and
by `python -m evaluation.index_health` over every document (adds GPU re-embedding and
a retrieval smoke test). Every check reads; none changes the database.

Levels: "fail" = the stored data is broken; "warning" = usable but worth a look
(e.g. mostly OCR junk); "info" = expected for older uploads. A document's status is
its worst level.
"""

import hashlib
import json
import re
from collections import defaultdict

import numpy as np

from .chunking import split_documents
from .embedding import EMBEDDING_DIMENSION
from .ocr import junk_token_share  # One junk rule for OCR cleaning and health checks.
from .vector_store import get_collection

OCR_MARKER = '[Additional OCR text]'
CHUNK_SIZE = split_documents.__defaults__[0]
NOISY_OCR_TOKEN_SHARE = 0.35  # An OCR part this full of junk tokens counts as noise.
WARN_JUNK_SHARE = 0.40        # Share of a document's characters that is noisy OCR.
REQUIRED_METADATA = ('document_id', 'filename', 'page', 'chunk_index')
LEVELS = {'ok': 0, 'info': 1, 'warning': 2, 'fail': 3}


def _issue(issues, stage, level, code, message):
    issues.append({'stage': stage, 'level': level, 'code': code, 'message': message})


def check_records(ids, texts, metadatas, embeddings):
    """Light checks on one document's stored records: extraction, chunks, vectors, store."""
    issues = []
    total = len(ids)
    if not total:
        _issue(issues, 'store', 'fail', 'no_records', 'No stored chunks for this document.')
        return _summary(issues, {'chunks': 0})
    filename = (metadatas[0] or {}).get('filename', '')

    # 1. Extraction: is there text, and how much of it is OCR junk?
    pages = sorted({m.get('page') for m in metadatas if isinstance(m.get('page'), int)})
    empty = sum(1 for t in texts if not (t or '').strip())
    chars = sum(len(t or '') for t in texts)
    junk_chars = 0
    for text in texts:
        ocr = (text or '').partition(OCR_MARKER)[2]
        if ocr.strip() and junk_token_share(ocr) >= NOISY_OCR_TOKEN_SHARE:
            junk_chars += len(ocr)
    junk_share = junk_chars / chars if chars else 0.0
    if not chars:
        _issue(issues, 'extraction', 'fail', 'no_text', 'No readable text was stored.')
    elif junk_share >= WARN_JUNK_SHARE:
        _issue(issues, 'extraction', 'warning', 'ocr_junk',
               f'{junk_share:.0%} of the stored text is OCR junk (screenshots or scans); '
               'answers from this file may be incomplete.')
    if empty:
        _issue(issues, 'extraction', 'warning', 'empty_chunks', f'{empty} chunk(s) contain no text.')

    # 2. Chunks: size, continuous numbering, complete metadata.
    too_long = sum(1 for t in texts if len(t or '') > CHUNK_SIZE)
    if too_long:
        _issue(issues, 'chunks', 'fail', 'chunk_too_long', f'{too_long} chunk(s) exceed {CHUNK_SIZE} characters.')
    indices = sorted(m.get('chunk_index') for m in metadatas if isinstance(m.get('chunk_index'), int))
    if indices != list(range(total)):
        _issue(issues, 'chunks', 'fail', 'chunk_numbering',
               f'Chunk numbers are not 0..{total - 1} without gaps or repeats.')
    missing = sorted({key for m in metadatas for key in REQUIRED_METADATA if m.get(key) in (None, '')})
    if missing:
        _issue(issues, 'chunks', 'fail', 'metadata_missing', 'Missing metadata: ' + ', '.join(missing) + '.')
    if len({m.get('filename') for m in metadatas}) > 1:
        _issue(issues, 'chunks', 'fail', 'metadata_conflict', 'Chunks disagree on the file name.')
    if not any(m.get('file_sha256') for m in metadatas):
        _issue(issues, 'chunks', 'info', 'no_fingerprint',
               'Uploaded before fingerprints were stored; duplicate detection reads the saved PDF instead.')

    # 3. Embeddings: right size, real numbers, unit length.
    vectors = np.asarray(embeddings, dtype=float) if embeddings is not None and len(embeddings) else np.empty((0, 0))
    if vectors.shape != (total, EMBEDDING_DIMENSION):
        _issue(issues, 'embeddings', 'fail', 'vector_shape',
               f'Expected {total} vectors of {EMBEDDING_DIMENSION} numbers, found shape {tuple(vectors.shape)}.')
    else:
        bad = ~np.isfinite(vectors).all(axis=1)
        norms = np.linalg.norm(np.where(np.isfinite(vectors), vectors, 0), axis=1)
        if bad.any():
            _issue(issues, 'embeddings', 'fail', 'vector_not_finite', f'{int(bad.sum())} vector(s) contain NaN or infinity.')
        if (norms < 1e-6).any():
            _issue(issues, 'embeddings', 'fail', 'vector_zero', f'{int((norms < 1e-6).sum())} vector(s) are all zeros.')
        off = (np.abs(norms - 1) > 1e-3) & (norms >= 1e-6)
        if off.any():
            _issue(issues, 'embeddings', 'fail', 'vector_not_normalized', f'{int(off.sum())} vector(s) are not unit length.')

    # 4. Store: unique IDs that still match their content.
    if len(set(ids)) != total:
        _issue(issues, 'store', 'fail', 'duplicate_ids', 'Record IDs are not unique.')
    stale = sum(1 for i, t, m in zip(ids, texts, metadatas)
                if i != hashlib.sha256(json.dumps([t, m], sort_keys=True).encode('utf-8')).hexdigest())
    if stale:
        _issue(issues, 'store', 'warning', 'id_content_mismatch',
               f'{stale} record ID(s) do not match their text and metadata (changed after storing).')

    return _summary(issues, {'filename': filename, 'chunks': total, 'pages_with_text': len(pages),
                             'ocr_junk_share': round(junk_share, 3)})


def _summary(issues, stats):
    status = max((i['level'] for i in issues), key=LEVELS.get, default='ok')
    return {'status': status, **stats, 'issues': issues}


def load_documents(document_ids=None, collection=None):
    """Stored records grouped by document: {document_id: (ids, texts, metadatas, embeddings)}."""
    collection = collection or get_collection()
    where = {'document_id': {'$in': list(document_ids)}} if document_ids else None
    records = collection.get(include=['documents', 'metadatas', 'embeddings'], **({'where': where} if where else {}))
    grouped = defaultdict(lambda: ([], [], [], []))
    vectors = records['embeddings'] if records['embeddings'] is not None else []
    for i, text, metadata, vector in zip(records['ids'], records['documents'], records['metadatas'], vectors):
        group = grouped[(metadata or {}).get('document_id') or '(no document id)']
        group[0].append(i)
        group[1].append(text)
        group[2].append(metadata or {})
        group[3].append(vector)
    return dict(grouped)


def check_uploaded_document(document_id):
    """Option B: light checks on one freshly indexed document (about a second, no GPU)."""
    records = load_documents([document_id]).get(document_id, ([], [], [], []))
    return check_records(*records)
