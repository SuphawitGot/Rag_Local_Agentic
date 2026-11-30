"""Local project assignments, separate from immutable indexed chunk metadata."""

import re
import sqlite3
import unicodedata
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from .vector_store import list_documents

PROJECT_DB = Path(__file__).resolve().parents[3] / 'data' / 'projects.sqlite3'


# Reference documents (manuals, datasheets, release notes) answer questions asked about them by
# name, but they are not customer projects: "which projects read barcodes?" listed two Open
# eVision manuals (2026-10-26). Known from the file name; an admin can correct one (set_kind).
REFERENCE_WORDS = {'manual', 'manuals', 'datasheet', 'datasheets', 'brochure', 'catalog', 'catalogue',
                   'tutorial', 'tutorials', 'handbook'}
REFERENCE_PHRASES = ('release notes', 'getting started', 'user guide', 'installation guide', 'quick start',
                     'data sheet', 'instruction manual')
SOFTWARE_VERSION = re.compile(r'\d+\.\d+\.\d+\.\d+')  # "26.6.0.1236": software documentation.
KINDS = 'CREATE TABLE IF NOT EXISTS document_kinds (document_id TEXT PRIMARY KEY, kind TEXT)'


def guess_kind(filename):
    """'reference' for manuals and datasheets by their file name, else 'project'."""
    stem = Path(filename).stem
    words = re.findall(r'[a-z]+', stem.casefold().replace('_', ' '))
    flat = ' '.join(words)
    if REFERENCE_WORDS & set(words) or any(p in flat for p in REFERENCE_PHRASES) or SOFTWARE_VERSION.search(stem):
        return 'reference'
    return 'project'


def kind_overrides():
    if not PROJECT_DB.exists():
        return {}
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(KINDS)
        return dict(db.execute('SELECT document_id, kind FROM document_kinds'))


def set_kind(document_id, kind):
    """Admin correction: 'reference', 'project', or 'auto' (back to the file-name rule)."""
    if kind not in ('reference', 'project', 'auto'):
        raise ValueError('The kind must be reference, project or auto.')
    if document_id not in {d['document_id'] for d in list_documents()}:
        raise ValueError('This document is no longer available. Refresh the document list.')
    PROJECT_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(KINDS)
        if kind == 'auto':
            db.execute('DELETE FROM document_kinds WHERE document_id = ?', (document_id,))
        else:
            db.execute('INSERT OR REPLACE INTO document_kinds VALUES (?, ?)', (document_id, kind))


def list_projects():
    assignments = {}
    if PROJECT_DB.exists():
        with sqlite3.connect(PROJECT_DB) as db:
            db.execute(ASSIGNMENTS)
            assignments = {row[0]: row[1:] for row in db.execute('SELECT * FROM assignments')}
    covers = cover_titles()
    overrides = kind_overrides()
    projects = {}
    for doc in list_documents():
        project_id, name = assignments.get(doc['document_id'],
            ('document:' + doc['document_id'], Path(doc['filename']).stem))
        project = projects.setdefault(project_id, {
            'project_id': project_id, 'project_name': name, 'documents': [],
        })
        # The cover title is an extra name to match questions by; the display name is unchanged.
        project['documents'].append({**doc, 'cover_title': (covers.get(doc['document_id']) or {}).get('title'),
                                     'kind': overrides.get(doc['document_id']) or guess_kind(doc['filename'])})
    for project in projects.values():
        # A project is reference material only when all of its files are.
        project['kind'] = 'reference' if all(d['kind'] == 'reference' for d in project['documents']) else 'project'
    return sorted(projects.values(), key=lambda p: (p['project_name'].casefold(), p['project_id']))


COVER_TABLE = 'CREATE TABLE IF NOT EXISTS cover_titles (document_id TEXT PRIMARY KEY, title TEXT, rule TEXT, source TEXT)'


def save_cover_title(document_id, found):
    """Store what cover_title() found. "No title" is stored too, so the cover is not read again."""
    PROJECT_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(COVER_TABLE)
        db.execute('INSERT OR REPLACE INTO cover_titles VALUES (?, ?, ?, ?)',
                   (document_id, found.get('title'), found.get('rule'), found.get('source')))


def cover_titles():
    """{document_id: {'title', 'rule', 'source'}} for every document whose cover was read."""
    if not PROJECT_DB.exists():
        return {}
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(COVER_TABLE)
        return {row[0]: {'title': row[1], 'rule': row[2], 'source': row[3]}
                for row in db.execute('SELECT * FROM cover_titles')}


def remember_cover_title(document_id, path):
    """Read a document's cover title and store it; returns what was found."""
    from .cover_title import cover_title
    found = cover_title(path)
    save_cover_title(document_id, found)
    return found


ASSIGNMENTS = 'CREATE TABLE IF NOT EXISTS assignments (document_id TEXT PRIMARY KEY, project_id TEXT, project_name TEXT)'


def _clean_name(project_name):
    name = ' '.join(unicodedata.normalize('NFKC', project_name or '').split())
    if not name or len(name) > 120:
        raise ValueError('Project name must contain 1–120 characters.')
    return name


def _project_id(name):
    # Same name (any case) = same project: grouping files is giving them one name.
    return 'project:' + uuid5(NAMESPACE_URL, 'ragsale:' + name.casefold()).hex


def _documents():
    return {d['document_id']: d for d in list_documents()}


def group_documents(document_ids, project_name):
    """Put these files in one project named `project_name`. If a project already has that
    name, the files join it (keeping its spelling). Search, scope and answers treat a
    project's files together; the indexed chunks are not changed."""
    document_ids = list(dict.fromkeys(document_ids))
    if not document_ids:
        raise ValueError('Choose at least one file.')
    known = _documents()
    if any(d not in known for d in document_ids):
        raise ValueError('Document is no longer available. Refresh the document list.')
    name = _clean_name(project_name)
    project_id = _project_id(name)
    PROJECT_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(ASSIGNMENTS)
        existing = db.execute('SELECT project_name FROM assignments WHERE project_id=? LIMIT 1', (project_id,)).fetchone()
        name = existing[0] if existing else name
        db.executemany('INSERT OR REPLACE INTO assignments VALUES (?, ?, ?)',
                       [(d, project_id, name) for d in document_ids])
    return {'project_id': project_id, 'project_name': name, 'document_ids': document_ids}


def assign_project(document_id, project_name):
    grouped = group_documents([document_id], project_name)
    return {'document_id': document_id, 'project_id': grouped['project_id'], 'project_name': grouped['project_name']}


def ungroup_document(document_id):
    """Take a file out of its project: it becomes its own project, named after the file."""
    document = _documents().get(document_id)
    if document is None:
        raise ValueError('Document is no longer available. Refresh the document list.')
    if PROJECT_DB.exists():
        with sqlite3.connect(PROJECT_DB) as db:
            db.execute(ASSIGNMENTS)
            db.execute('DELETE FROM assignments WHERE document_id=?', (document_id,))
    return {'document_id': document_id, 'project_id': 'document:' + document_id,
            'project_name': Path(document['filename']).stem}


def rename_project(project_id, project_name):
    """Rename every file of a project. Renaming to another project's name merges the two."""
    projects = {p['project_id']: p for p in list_projects()}
    if project_id not in projects:
        raise ValueError('Project is no longer available. Refresh the project list.')
    name = _clean_name(project_name)
    new_id = _project_id(name)
    PROJECT_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(PROJECT_DB) as db:
        db.execute(ASSIGNMENTS)
        db.executemany('INSERT OR REPLACE INTO assignments VALUES (?, ?, ?)',
                       [(d['document_id'], new_id, name) for d in projects[project_id]['documents']])
        # The new spelling applies to files already in a project with that name too.
        db.execute('UPDATE assignments SET project_name=? WHERE project_id=?', (name, new_id))
    return {'project_id': new_id, 'project_name': name,
            'merged': new_id != project_id and new_id in projects}
