"""Evidence-only tools for the bounded Qwen controller.

Tool results are candidate evidence, never verified findings. Search is bounded
and paginated by project so a large collection is not silently treated as top-3.
"""
import hashlib
import json
import logging
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

logger = logging.getLogger(__name__)
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class Arguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class SearchAllArguments(Arguments):
    query: Query
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=20)
    top_k: int = Field(default=3, ge=1, le=5)
    catalog_version: str | None = Field(default=None, max_length=64)


class SearchProjectArguments(Arguments):
    project_id: Identifier
    query: Query
    top_k: int = Field(default=3, ge=1, le=5)


class CompareArguments(Arguments):
    project_ids: list[Identifier] = Field(min_length=2, max_length=6)
    question: Query
    top_k: int = Field(default=3, ge=1, le=5)


class ToolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _catalog():
    from .projects import list_projects
    projects = sorted(list_projects(), key=lambda p: p['project_id'])
    # This detects changed project membership between pages, not changed PDF text.
    membership = [(p['project_id'], p['project_name'], sorted(
        d['document_id'] for d in p['documents'])) for p in projects]
    version = hashlib.sha256(json.dumps(membership, ensure_ascii=False).encode()).hexdigest()
    return projects, version


def _select(projects, ids):
    if len(set(ids)) != len(ids):
        raise ToolError('duplicate_project_ids', 'Choose distinct project IDs.')
    by_id = {p['project_id']: p for p in projects}
    if any(i not in by_id for i in ids):
        raise ToolError('unknown_project', 'A project ID is unknown. Refresh project discovery.')
    return [by_id[i] for i in ids]


def _search(tool, query, projects, total, version, top_k, next_offset=None):
    from .retrieval import retrieve_projects
    # No nested Qwen calls: the future controller evaluates the returned evidence.
    retrieved = retrieve_projects(query, projects, top_k, use_reranker=False) if projects else []
    if [p['project_id'] for p in retrieved] != [p['project_id'] for p in projects]:
        raise ToolError('invalid_evidence', 'Retrieval returned an unexpected project scope.')
    groups = []
    for project, found in zip(projects, retrieved):
        documents = {d['document_id']: d for d in project['documents']}
        evidence, seen = [], set()
        for match in found['matches']:
            meta = match['metadata']
            document = documents.get(meta.get('document_id'))
            if document is None or not match.get('id') or not isinstance(match.get('text'), str):
                raise ToolError('invalid_evidence', 'Retrieved evidence has missing or mismatched provenance.')
            if match['id'] in seen:
                continue
            seen.add(match['id'])
            evidence.append({
                'source_id': match['id'], 'chunk_id': match['id'],
                'document_id': meta['document_id'], 'filename': document['filename'],
                'page': meta.get('page'), 'chunk_index': meta.get('chunk_index'),
                'text': match['text'], 'distance': match.get('distance'),
            })
        groups.append({
            'project_id': project['project_id'], 'project_name': project['project_name'],
            'status': 'candidates_found' if evidence else 'no_candidates',
            'evidence': evidence,
        })
    return {
        'ok': True, 'tool': tool, 'query': query, 'projects': groups,
        'coverage': {
            'catalog_version': version, 'total_available_projects': total,
            'searched_project_ids': [p['project_id'] for p in projects],
            'searched_projects': len(projects), 'next_offset': next_offset,
            'scope': 'catalog_page' if tool == 'search_all_projects' else 'selected_projects',
            'all_catalog_projects_searched_this_call': len(projects) == total,
            'top_k_per_project': top_k, 'exhaustive_chunk_search': False,
        },
        'evidence_status': 'unverified_candidates',
        'limitations': [
            'Top-k evidence may omit relevant pages; no candidates does not prove absence.',
            'A retrieved mention does not prove usage or support a particular claim.',
            'Project catalog pagination is not a snapshot of document contents.',
        ],
    }


def search_all_projects(query, offset=0, limit=10, top_k=3, catalog_version=None):
    """Search one catalog page; follow next_offset with catalog_version for more."""
    args = SearchAllArguments(query=query, offset=offset, limit=limit, top_k=top_k,
                              catalog_version=catalog_version)
    projects, version = _catalog()
    if args.offset and not args.catalog_version:
        raise ToolError('catalog_version_required', 'Use catalog_version from the first search page.')
    if args.catalog_version is not None and args.catalog_version != version:
        raise ToolError('catalog_changed', 'Project catalog changed. Restart discovery at offset 0.')
    if args.offset > len(projects):
        raise ToolError('invalid_offset', 'Offset exceeds the project catalog.')
    selected = projects[args.offset:args.offset + args.limit]
    following = args.offset + len(selected)
    return _search('search_all_projects', args.query, selected, len(projects), version,
                   args.top_k, following if following < len(projects) else None)


def search_project(project_id, query, top_k=3):
    args = SearchProjectArguments(project_id=project_id, query=query, top_k=top_k)
    projects, version = _catalog()
    selected = _select(projects, [args.project_id])
    return _search('search_project', args.query, selected, len(projects), version, args.top_k)


def compare_projects(project_ids, question, top_k=3):
    """Collect balanced evidence; this function does not invent comparison values."""
    args = CompareArguments(project_ids=project_ids, question=question, top_k=top_k)
    projects, version = _catalog()
    selected = _select(projects, args.project_ids)
    return _search('compare_projects', args.question, selected, len(projects), version, args.top_k)


_TOOLS = {
    'search_all_projects': (SearchAllArguments, search_all_projects,
        'Find candidate evidence across a page of projects. Follow next_offset with catalog_version. '
        'Results are not confirmed matches or an exhaustive list.'),
    'search_project': (SearchProjectArguments, search_project,
        'Retrieve evidence within one known project ID. Never guess a project ID.'),
    'compare_projects': (CompareArguments, compare_projects,
        'Retrieve evidence for the same question from 2–6 known projects. '
        'Keep project measurements separate; results may be missing or irrelevant.'),
}


def tool_definitions():
    """JSON-compatible function definitions for a future Ollama tools request."""
    return [{'type': 'function', 'function': {'name': name, 'description': description,
             'parameters': schema.model_json_schema()}}
            for name, (schema, _, description) in _TOOLS.items()]


def execute_tool(name, arguments):
    """Allowlisted dispatcher; takes a decoded argument object, returns JSON data."""
    if not isinstance(name, str) or name not in _TOOLS:
        return {'ok': False, 'error': {'code': 'unknown_tool', 'message': 'Tool is not available.'}}
    schema, function, _ = _TOOLS[name]
    try:
        args = schema.model_validate(arguments)
        return function(**args.model_dump())
    except ValidationError as exc:
        return {'ok': False, 'tool': name, 'error': {'code': 'invalid_arguments',
                'message': 'Tool arguments do not match the schema.',
                'issues': [{'field': '.'.join(map(str, e['loc'])), 'message': e['msg']}
                           for e in exc.errors(include_input=False)]}}
    except ToolError as exc:
        return {'ok': False, 'tool': name, 'error': {'code': exc.code, 'message': str(exc)}}
    except Exception:
        logger.exception('Evidence tool failed: %s', name)
        return {'ok': False, 'tool': name, 'error': {'code': 'retrieval_failed',
                'message': 'Evidence retrieval failed. Do not treat this as no matching projects.'}}
