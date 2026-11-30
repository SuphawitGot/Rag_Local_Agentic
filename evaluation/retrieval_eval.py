"""Retrieval test, step 1 of 2: run only RagSale's search for every case with evidence pages.

    uv run python -m evaluation.retrieval_eval                 # both case files, question as the query
    uv run python -m evaluation.retrieval_eval --classify      # with Qwen's search words, like the agent
    uv run python -m evaluation.retrieval_eval --ids H8 D6
    uv run python -m evaluation.retrieval_eval --rescore output/retrieval-eval/<run>

No answer is written and no AI judges anything: it runs the agent's own search
(retrieve_projects: meaning search + keyword search per project) and saves each project's
ranked excerpts to output/retrieval-eval/<time>/retrieved.json. Step 2,
evaluation/retrieval_score.py, then scores the ranks with Ragas in its own environment.

Scope, as the agent searches: the case's projects; for a "which projects" case every customer
project (manuals and datasheets left out, as in the agent). Query: the question, with the
project's name removed when one project is searched (the agent removes it too), or with
--classify Qwen's search words added the way the agent adds them. A report searches six fixed
sections in the agent; here its question is used, so report rows are approximate.
Read-only: nothing is written to the database. Needs the GPU for the embedding model (seconds);
--classify also needs Ollama.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE_FILES = [ROOT / 'evaluation' / 'cases' / 'agent_cases.json', ROOT / 'evaluation' / 'cases' / 'agent_cases_hard.json']
SCORER = ROOT / 'evaluation' / 'retrieval_score.py'
K_MAX = 10


def scope_for(case, projects):
    """The projects the agent would search for this case."""
    by_name = {p['project_name']: p for p in projects}
    if case['kind'] == 'discovery':
        evidence = {p for p, _ in case.get('evidence') or []}
        return [p for p in projects if p.get('kind') != 'reference' or p['project_name'] in evidence]
    names = case.get('projects') or sorted({p for p, _ in case.get('evidence') or []})
    return [by_name[n] for n in names if n in by_name]


def query_for(case, scope, intent=None):
    from ragsale.rag.agent_controller import _without_project_name
    question = case['question']
    if intent is not None:
        words = intent.search_query.strip()
        if case['kind'] == 'discovery' or len(scope) != 1:
            query = question if not words or words == question.strip() else question + '\n' + words
        else:
            query = ' '.join([words or question, *intent.answer_words])
    else:
        query = question
    return _without_project_name(query, scope[0]) if len(scope) == 1 else query


def retrieve_case(case, projects, intent=None):
    from ragsale.rag.retrieval import retrieve_projects
    scope = scope_for(case, projects)
    query = query_for(case, scope, intent)
    started = time.monotonic()
    found = retrieve_projects(query, scope, K_MAX)
    lists = {g['project_name']: [{'page': m['metadata'].get('page'), 'chunk_index': m['metadata'].get('chunk_index'),
                                  'distance': round(m['distance'], 4) if m.get('distance') is not None else None}
                                 for m in g['matches']] for g in found}
    return {'id': case['id'], 'kind': case['kind'], 'question': case['question'], 'query': query,
            'projects_searched': len(scope), 'seconds': round(time.monotonic() - started, 2), 'lists': lists}


def score_command(run_dir):
    return ['uv', 'run', '--script', str(SCORER), str(run_dir)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', type=Path, nargs='+', default=CASE_FILES)
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--classify', action='store_true', help="Add Qwen's search words to the query, like the agent")
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rescore', type=Path, help='Score the searches already saved in this folder')
    args = parser.parse_args()
    if args.rescore:
        run_dir = args.rescore
    else:
        from ragsale.rag.agent_discovery import classify_question
        from ragsale.rag.projects import list_projects
        projects = list_projects()
        names = {p['project_name'] for p in projects}
        cases = [c for path in args.cases for c in json.loads(path.read_text(encoding='utf-8'))['cases']
                 if c.get('evidence') and (not args.ids or c['id'] in args.ids)]
        missing = {p for c in cases for p, _ in c['evidence'] if p not in names}
        if missing:
            parser.error('Cases name projects that are not indexed: ' + ', '.join(sorted(missing)))
        run_dir = args.output or ROOT / 'output' / 'retrieval-eval' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        run_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for case in cases:
            intent = (classify_question(case['question'], [p['project_name'] for p in projects], 120)
                      if args.classify else None)
            row = retrieve_case(case, projects, intent)
            rows.append(row)
            print(f"{case['id']:4} {row['projects_searched']:3} projects {row['seconds']:5.2f}s  {row['query'][:70]!r}",
                  flush=True)
        data = {'created': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'classify': args.classify,
                'k_max': K_MAX, 'cases': cases, 'searches': rows}
        (run_dir / 'retrieved.json').write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    sys.exit(subprocess.run(score_command(run_dir), cwd=ROOT).returncode)


if __name__ == '__main__':
    main()
