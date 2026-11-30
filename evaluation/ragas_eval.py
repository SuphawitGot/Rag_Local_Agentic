"""Agent evaluation with Ragas, step 1 of 2: RagSale answers the labeled test questions.

    uv run python -m evaluation.ragas_eval                                  # normal cases: answer, then Ragas
    uv run python -m evaluation.ragas_eval --cases evaluation/cases/agent_cases_hard.json
    uv run python -m evaluation.ragas_eval --ids D1 S3                      # only these cases
    uv run python -m evaluation.ragas_eval --no-judge                       # skip the AI judge (fast)
    uv run python -m evaluation.ragas_eval --rescore output/ragas-eval/<run>  # score saved answers again
    uv run python -m evaluation.ragas_eval --cases evaluation/cases/conversation_cases.json  # follow-ups
    uv run python -m evaluation.ragas_eval --cases evaluation/cases/conversation_cases.json --without-history

A case with "turns" is a conversation: the earlier questions are asked first, in order, and only
the answer to the last "question" is scored. Each question gets what the website sends with it.

Read-only: it calls the same chat functions as /api/chat over the live Chroma collection and
local Ollama, saves output/ragas-eval/<time>/answers.json, then starts step 2,
evaluation/ragas_score.py, in its own Ragas environment (`uv run --script`).
"""
import argparse
import functools
import inspect
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / 'evaluation' / 'cases' / 'agent_cases.json'
SCORER = ROOT / 'evaluation' / 'ragas_score.py'


def previous_project_ids(history):
    """What the website sends with a question: the projects of the last answer that cited sources."""
    last = next((t['result'] for t in reversed(history) if (t['result'] or {}).get('sources')), None)
    ids = [s['metadata'].get('project_id') for s in (last or {}).get('sources', [])]
    return list(dict.fromkeys(i for i in ids if i))[:60]


def run_case(mode, question, history=(), use_history=True):
    from ragsale.rag.agent_controller import agent_chat
    from ragsale.rag.project_chat import project_chat
    started = time.monotonic()
    try:
        if mode == 'agent':
            options = {'previous_project_ids': previous_project_ids(history)}
            if use_history and 'history' in inspect.signature(agent_chat).parameters:
                # Once the agent reads earlier turns, it gets them as the website sends them.
                options['history'] = [{'question': t['question'], 'answer': (t['result'] or {}).get('answer', ''),
                                        'asked_back': (t['result'] or {}).get('reason') == 'ask_back',
                                        'projects': list(dict.fromkeys(
                                            s['metadata'].get('project_name') for s in (t['result'] or {}).get('sources', [])
                                            if s['metadata'].get('project_name')))}
                                       for t in history]
            result = agent_chat(question, 3, [], False, **options)
        else:
            result = project_chat(question, 3, [], False)
    except Exception as exc:  # Errors are scored as failures, not hidden.
        result = {'error': f'{type(exc).__name__}: {exc}'}
    return result, time.monotonic() - started


def warm_up():
    """Load F2LLM and Qwen before the first case, as scripts/start-ragsale.sh does. A cold Qwen made the
    first case fail with "Cannot reach Qwen" twice (2026-11-19, 2026-11-20); it passed when re-asked."""
    import os
    from urllib import request
    from ragsale.rag.ollama_runtime import CONTEXT_LENGTH, qwen_model
    from ragsale.rag.retrieval import retrieve
    started = time.monotonic()
    try:
        retrieve('warm up', 1)
        body = {'model': qwen_model(), 'keep_alive': os.getenv('OLLAMA_KEEP_ALIVE', '30m'),
                'options': {'num_ctx': CONTEXT_LENGTH}}
        url = os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434').rstrip('/') + '/api/generate'
        request.urlopen(request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'}),
                        timeout=600).read()
        print(f'warm-up {time.monotonic() - started:.1f}s', flush=True)
    except Exception as exc:  # The cases still run; the first one may then be slow.
        print(f'warm-up failed: {type(exc).__name__}: {exc}', flush=True)


def answer(cases, modes, catalog, output, meta, run=run_case):
    """Ask every case in every mode; answers.json is rewritten after each one, so a stopped run keeps its answers."""
    data = {**meta, 'catalog': catalog, 'cases': cases, 'answers': []}
    for mode in modes:
        for case in cases:
            history = []
            for turn in case.get('turns', []):
                result, seconds = run(mode, turn, history)
                history.append({'question': turn, 'seconds': round(seconds, 2), 'result': result})
                print(f"{mode:6} {case['id']:4} {seconds:6.1f}s {result.get('type', 'error')} (earlier turn)", flush=True)
            result, seconds = run(mode, case['question'], history)
            record = {'id': case['id'], 'mode': mode, 'question': case['question'],
                      'seconds': round(seconds, 2), 'result': result}
            if history:
                record['turns'] = history
            data['answers'].append(record)
            kind = result.get('type', 'error') if isinstance(result, dict) else 'error'
            print(f"{mode:6} {case['id']:4} {seconds:6.1f}s {kind}", flush=True)
            (output / 'answers.json').write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str),
                                                 encoding='utf-8')
    return data


def score_command(run_dir, judge, no_judge):
    command = ['uv', 'run', '--script', str(SCORER), str(run_dir), '--judge', judge]
    return command + ['--no-judge'] if no_judge else command


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--modes', nargs='+', choices=['agent', 'legacy'], default=['agent'])
    parser.add_argument('--ids', nargs='*', help='Only these case IDs')
    parser.add_argument('--cases', type=Path, default=CASES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--judge', default='gemma4-judge', help='Ollama model used as the AI judge')
    parser.add_argument('--no-judge', action='store_true', help='Rule and page metrics only')
    parser.add_argument('--rescore', type=Path, help='Score the answers already saved in this folder')
    parser.add_argument('--without-history', action='store_true',
                        help='Send only the last answer\'s projects, not the earlier turns (as v1.19.0 did)')
    args = parser.parse_args()

    if args.rescore:
        run_dir = args.rescore
    else:
        data = json.loads(args.cases.read_text(encoding='utf-8'))
        cases = [c for c in data['cases'] if not args.ids or c['id'] in args.ids]
        from ragsale.rag.ollama_runtime import qwen_model
        from ragsale.rag.projects import list_projects
        catalog = [p['project_name'] for p in list_projects()]
        missing = {p for c in cases for p in c.get('projects', []) + c.get('expected_projects', []) if p not in catalog}
        if missing:
            parser.error('Cases name projects that are not indexed: ' + ', '.join(sorted(missing)))
        run_dir = args.output or ROOT / 'output' / 'ragas-eval' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {'cases_file': str(args.cases), 'status': data.get('status', ''), 'qwen_model': qwen_model(),
                'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'history': not args.without_history}
        warm_up()
        answer(cases, args.modes, catalog, run_dir, meta,
               run=functools.partial(run_case, use_history=not args.without_history))
    sys.exit(subprocess.run(score_command(run_dir, args.judge, args.no_judge), cwd=ROOT).returncode)


if __name__ == '__main__':
    main()
