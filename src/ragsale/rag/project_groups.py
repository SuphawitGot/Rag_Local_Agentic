"""Group revisions of one project automatically, with no screen and nothing for users to do.

When a file is indexed it joins an existing project whose file name differs from its own
only by version or document-type words: "ACME AUTO LABEL INSPECTION-REVISE2" joins
"ACME AUTO LABEL INSPECTION-REVISE1", "Tray Checker test report v2" joins
"Tray Checker". The rule is strict on purpose: a wrong group would mix two customers'
facts into one answer, so every other word must match ("ACME label inspection" and
"ACME refrigerator inspection" stay apart). Identical file names stay separate too:
two customers' "Test Report.pdf" are kept apart and a question asks which one is meant.
Folder imports with --group-by-folder use the folder instead.
"""
import logging
import re
from pathlib import PurePath

from .agent_discovery import THAI, name_tokens
from .document_files import same_filename
from .projects import group_documents, list_projects

logger = logging.getLogger(__name__)

# Words that mark a version or the kind of document, not which project it is.
VERSION_WORDS = {
    'rev', 'revise', 'revised', 'revision', 'ver', 'version', 'v', 'draft', 'final', 'update', 'updated',
    'copy', 'new', 'old', 'test', 'report', 'proposal', 'quotation', 'quote', 'presentation', 'document',
    'spec', 'specification', 'pdf', 'the', 'of', 'and'}


def core_name(filename):
    """A file name without version/document words, numbers and single letters: what names
    the project. "ACME AUTO LABEL INSPECTION-REVISE1.pdf" -> ('auto', 'inspection', 'label',
    'acme'); "Nexo snackpack V1a" and "Nexo snackpack V1b" -> ('snackpack', 'nexo')."""
    words = [w for w in name_tokens(PurePath(filename).stem)
             if not w.isdigit() and w not in VERSION_WORDS and len(w) >= 2]
    return tuple(sorted(set(words)))


def _project_name(filename):
    """The shared name as first written, without version words: "ACME AUTO LABEL INSPECTION"."""
    kept = core_name(filename)
    words = [w for w in re.findall(r'[^\W\d_]+', PurePath(filename).stem) if w.casefold() in kept]
    return ' '.join(dict.fromkeys(words))


def auto_group(document_id, projects=None):
    """Join `document_id` to the project of an earlier revision; returns the project name or None."""
    projects = projects if projects is not None else list_projects()
    mine = next(((p, d) for p in projects for d in p['documents'] if d['document_id'] == document_id), None)
    if mine is None or len(mine[0]['documents']) > 1:
        return None  # Unknown, or already in a group (e.g. its folder's project).
    filename = mine[1]['filename']
    core = core_name(filename)
    if not any(len(w) >= 3 or THAI.search(w) for w in core):
        return None  # "Test Report v2" names no project; Thai names may be short ("ยา").
    for project in projects:
        if project is mine[0]:
            continue
        for doc in project['documents']:
            if core_name(doc['filename']) == core and not same_filename(doc['filename'], filename):
                name = project['project_name'] if len(project['documents']) > 1 else _project_name(doc['filename'])
                ids = [d['document_id'] for d in project['documents']] + [document_id]
                return group_documents(ids, name or project['project_name'])['project_name']
    return None
