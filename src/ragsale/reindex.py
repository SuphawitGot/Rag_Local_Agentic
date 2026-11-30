"""Re-read indexed PDFs with the current OCR, keeping their IDs, names and projects.

    uv run python -m ragsale.backup                 # first: a backup to go back to
    uv run python -m ragsale.reindex --dry-run      # documents read with an older OCR
    uv run python -m ragsale.reindex                # re-read those (stop the backend first)
    uv run python -m ragsale.reindex --all          # re-read every document
    uv run python -m ragsale.reindex --document-id ID [--document-id ID ...]

A document keeps its document ID, file name, fingerprint, cover title and project; only
its chunks and vectors are replaced. If saving the new chunks fails, the old ones are put
back. The backend must be stopped: it keeps the search index in memory and would not see
chunks rewritten by another process until it restarts.
"""
import argparse
import sys
import time
from pathlib import Path

from .backup import _backend_running
from .rag import ingest_queue
from .rag.ocr import OCR_VERSION


def outdated(collection):
    """Document IDs with a chunk read by OCR other than the current OCR_VERSION."""
    metadatas = collection.get(include=['metadatas'])['metadatas'] or []
    return sorted({m['document_id'] for m in metadatas
                   if m and m.get('document_id') and m.get('ocr_attempted') and m.get('ocr_version') != OCR_VERSION})


def reindex_document(document_id, collection, upload_dir=None):
    """Replace one document's chunks with a fresh read; returns (old chunk count, new chunk count)."""
    from .rag.chunking import split_documents
    from .rag.embedding import embed_chunks
    from .rag.loader import load_pdf_documents
    from .rag.vector_store import save_chunks
    old = collection.get(where={'document_id': document_id}, include=['documents', 'metadatas', 'embeddings'])
    if not old['ids']:
        raise ValueError(f'{document_id} is not indexed.')
    path = Path(upload_dir or ingest_queue.UPLOAD_DIR) / f'{document_id}.pdf'
    if not path.is_file():
        raise ValueError(f'The saved PDF for {old["metadatas"][0].get("filename")} is missing.')
    first = old['metadatas'][0]
    pages = load_pdf_documents(path, document_id, first['filename'])
    chunks = split_documents(pages)
    for index, chunk in enumerate(chunks):
        chunk.metadata['chunk_index'] = index
        if first.get('file_sha256'):
            chunk.metadata['file_sha256'] = first['file_sha256']
    embeddings = embed_chunks(chunks)  # Before deleting anything: a failure here changes nothing.
    collection.delete(where={'document_id': document_id})
    try:
        save_chunks(chunks, embeddings)
    except Exception:
        collection.delete(where={'document_id': document_id})
        collection.upsert(ids=old['ids'], documents=old['documents'], metadatas=old['metadatas'],
                          embeddings=[list(map(float, v)) for v in old['embeddings']])
        raise
    return len(old['ids']), len(chunks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--all', action='store_true', help='Re-read every document, not only outdated ones')
    parser.add_argument('--document-id', action='append', help='Only these documents (repeatable)')
    parser.add_argument('--dry-run', action='store_true', help='Only list what would be re-read')
    parser.add_argument('--port', type=int, default=8000, help='Backend port checked before writing')
    args = parser.parse_args(argv)
    from .rag.vector_store import get_collection
    collection = get_collection()
    metadatas = collection.get(include=['metadatas'])['metadatas'] or []
    names = {m['document_id']: m.get('filename') for m in metadatas if m and m.get('document_id')}
    wanted = args.document_id or (sorted(names) if args.all else outdated(collection))
    print(f'{len(wanted)} document(s) to re-read with OCR "{OCR_VERSION}":')
    for document_id in wanted:
        print(f'  {names.get(document_id, document_id)}')
    if args.dry_run or not wanted:
        return 0
    if _backend_running(args.port):
        print(f'Error: the backend is running on port {args.port}. Stop it first (Ctrl+C), then re-index.',
              file=sys.stderr)
        return 1
    failed = 0
    for document_id in wanted:
        start = time.monotonic()
        try:
            before, after = reindex_document(document_id, collection)
            print(f'done    {names.get(document_id)}: {before} -> {after} chunks ({time.monotonic() - start:.0f} s)', flush=True)
        except Exception as error:  # One bad file must not stop the rest; its old chunks stay.
            failed += 1
            print(f'failed  {names.get(document_id)}: {error}', flush=True)
    print(f'Re-read {len(wanted) - failed} of {len(wanted)}. Start the backend again; run '
          '`uv run python -m evaluation.index_health --skip-gpu` to see the new OCR junk levels.')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
