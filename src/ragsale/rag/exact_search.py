"""Exact text lookup over every stored page: find_text, like Ctrl+F.

The meaning search returns the closest few excerpts of each project, so a model code on
page 3 of a long report ("IV2-G30F") is found only if that page ranks high. For codes,
standards and part numbers the question is simpler: which pages contain this exact text?
This reads every chunk of the given projects from ChromaDB (no embedding, no model call)
and keeps the chunks that contain it.
"""
import re
from pathlib import PurePath
from threading import Lock

from .vector_store import get_collection

THAI = re.compile(r'[\u0E00-\u0E7F]')

MAX_HITS_PER_PROJECT = 3  # The first pages that contain the text; enough to show and judge it.


def _pattern(text):
    """Latin/number terms match whole words with any separators between their parts
    ("IV2-G30F" = "IV2 G30F" = "iv2g30f"; "ACME" does not match OCR "TACME"). Thai is
    written without spaces, so a Thai term only needs to be contained."""
    parts = re.findall(r'[^\W_]+', text)
    if not parts or len(''.join(parts)) < 3:
        return None
    body = r'[\W_]*'.join(re.escape(part) for part in parts)
    if THAI.search(text):
        return re.compile(body, re.IGNORECASE)
    return re.compile(r'(?<![^\W_])' + body + r'(?![^\W_])', re.IGNORECASE)


_PAGES = {'key': None, 'rows': []}
_PAGES_LOCK = Lock()


def forget_pages():
    """Drop the in-memory pages; the next find_text reads them again (after an upload or a delete)."""
    with _PAGES_LOCK:
        _PAGES['key'] = None


def _sorted(stored):
    return sorted(zip(stored['ids'], stored['documents'], stored['metadatas']),
                  key=lambda r: (r[2]['filename'], r[2].get('page') or 0, r[2].get('chunk_index') or 0))


def _all_pages():
    """Every stored page, sorted, kept in memory while the page count stays the same. A question calls
    find_text 10-30 times, and reading 11,698 pages from ChromaDB took 1.2 s each time (2026-11-24): with
    hundreds of projects that was half a minute per question. Uploads and deletes also call forget_pages."""
    collection = get_collection()
    key = collection.count()
    with _PAGES_LOCK:
        if _PAGES['key'] != key:
            _PAGES['rows'] = _sorted(collection.get(include=['documents', 'metadatas']))
            _PAGES['key'] = key
        return _PAGES['rows']


def find_text(text, projects, collection=None):
    """{project_id: {'project_id', 'project_name', 'evidence': [...]}} for the projects whose
    stored pages contain `text`; evidence records have the search tools' shape, in page order."""
    return find_pattern(_pattern(text), projects, collection)


def find_pattern(pattern, projects, collection=None, max_hits=MAX_HITS_PER_PROJECT):
    """find_text for a compiled regex: the pages of each project that match it, in page order."""
    owners = {d['document_id']: p for p in projects for d in p['documents']}
    if pattern is None or not owners:
        return {}
    if collection is None:
        rows = [r for r in _all_pages() if r[2].get('document_id') in owners]
    else:
        rows = _sorted(collection.get(where={'document_id': {'$in': list(owners)}}, include=['documents', 'metadatas']))
    found = {}
    for record_id, chunk, meta in rows:
        project = owners.get(meta.get('document_id'))
        if project is None or not pattern.search(chunk):
            continue
        group = found.setdefault(project['project_id'], {
            'project_id': project['project_id'], 'project_name': project['project_name'],
            'status': 'exact_text_found', 'evidence': []})
        if len(group['evidence']) < max_hits:
            group['evidence'].append(_evidence(record_id, chunk, meta))
    return found


def _evidence(record_id, chunk, meta):
    return {'source_id': record_id, 'chunk_id': record_id, 'document_id': meta['document_id'],
            'filename': meta['filename'], 'page': meta.get('page'), 'chunk_index': meta.get('chunk_index'),
            'text': chunk, 'distance': None}


def term_line(text, term):
    """The line of `text` that holds `term` (as find_text matches it), shortened; else its first line."""
    pattern = _pattern(term)
    lines = [' '.join(line.split()) for line in text.splitlines() if line.strip()]
    line = next((l for l in lines if pattern and pattern.search(l)),
                next((l for l in lines if term.casefold() in l.casefold()), lines[0] if lines else ''))
    if len(line) > 200 and pattern and (m := pattern.search(line)):
        start = max(0, m.start() - 80)
        line = ('…' if start else '') + line[start:start + 200].strip() + '…'
    return line


def name_has(text, project):
    """True when the project's name or one of its file names contains `text`, matched as find_text
    matches pages ("PCB" in "D151ET-3D_Example-Inspecting_a_PCB"; "ACME" not in "TACME")."""
    pattern = _pattern(text)
    names = [project['project_name'], *(PurePath(d['filename']).stem for d in project['documents'])]
    return pattern is not None and any(pattern.search(name) for name in names)


def first_page(project, collection=None, min_characters=30):
    """The project's first page after its cover with at least `min_characters` of text, as
    find_text evidence: what a document found by its file name cites. None when nothing is stored."""
    ids = [d['document_id'] for d in project['documents']]
    stored = (collection or get_collection()).get(where={'document_id': {'$in': ids}},
                                                  include=['documents', 'metadatas'])
    rows = sorted(zip(stored['ids'], stored['documents'], stored['metadatas']),
                  key=lambda r: (r[2].get('page') or 0, r[2].get('chunk_index') or 0))
    if not rows:
        return None
    pick = next((r for r in rows if (r[2].get('page') or 0) > 1 and len(r[1].strip()) >= min_characters), rows[0])
    return _evidence(*pick)
