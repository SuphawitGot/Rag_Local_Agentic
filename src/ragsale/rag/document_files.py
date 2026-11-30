"""Identify uploaded PDFs by content so a re-upload never duplicates a project.

A PDF's identity is the SHA-256 of its bytes. New uploads store it on every
chunk (`file_sha256`); documents indexed before that are fingerprinted once
from their saved copy in uploads/, so existing records are never rewritten.
"""

import hashlib
import unicodedata
from functools import lru_cache
from pathlib import Path

from .vector_store import get_collection


def file_sha256(content):
    return hashlib.sha256(content).hexdigest()


@lru_cache(maxsize=4096)
def _saved_pdf_sha256(path, modified_ns, size):
    # The path, modification time and size key the cache, so a changed file is hashed again.
    return file_sha256(Path(path).read_bytes())


def same_filename(first, second):
    """Uploads named "Tray Checker.pdf" and "tray checker.PDF" are the same document."""
    def key(name):
        return unicodedata.normalize('NFKC', name).strip().casefold()
    return key(first) == key(second)


def stored_documents(upload_dir):
    """Indexed documents with their content fingerprint (None if no saved copy)."""
    documents, hashes = {}, {}
    for metadata in get_collection().get(include=['metadatas'])['metadatas'] or []:
        metadata = metadata or {}
        document_id = metadata.get('document_id')
        if not isinstance(document_id, str) or not document_id.strip():
            continue
        documents.setdefault(document_id, metadata.get('filename') or '')
        if isinstance(metadata.get('file_sha256'), str):
            hashes[document_id] = metadata['file_sha256']
    for document_id in documents.keys() - hashes.keys():
        path = Path(upload_dir) / f'{document_id}.pdf'
        if path.is_file():
            stat = path.stat()
            hashes[document_id] = _saved_pdf_sha256(str(path), stat.st_mtime_ns, stat.st_size)
    return [{'document_id': document_id, 'filename': filename, 'sha256': hashes.get(document_id)}
            for document_id, filename in sorted(documents.items())]


def delete_document(document_id, upload_dir):
    """Remove a document's chunks and its saved PDF."""
    get_collection().delete(where={'document_id': document_id})
    from .exact_search import forget_pages
    forget_pages()
    (Path(upload_dir) / f'{document_id}.pdf').unlink(missing_ok=True)
