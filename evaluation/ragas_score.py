# /// script
# requires-python = ">=3.11"
# dependencies = ["ragas==0.4.3", "openai>=1.0", "langchain-community<0.4"]
# ///
"""Agent evaluation with Ragas, step 2 of 2: score saved answers with Ragas metrics.

Started by `python -m evaluation.ragas_eval` after the answers are saved, or directly:

    uv run --script evaluation/ragas_score.py output/ragas-eval/<run>             # + AI judge
    uv run --script evaluation/ragas_score.py output/ragas-eval/<run> --no-judge  # rules + pages only

It runs in its own environment (the block at the top of this file): Ragas 0.4.3 needs
langchain-community < 0.4, which cannot be installed next to RagSale's LangChain 1.x.
It does not import RagSale and never touches the database; it reads <run>/answers.json
and writes <run>/results.json, summary.json and report.md.

Metrics, all run through Ragas:
  Rule metrics (Ragas custom `discrete_metric`, pass/fail, no model) wrap evaluation/eval_rules.py:
    routing, project_list, required_facts, forbidden_text, report_facts, not_stated, asks_back,
    citations_in_scope, evidence_cited, no_error. They decide PASS, as before.
  Page metrics (Ragas IDBasedContextPrecision / IDBasedContextRecall, no model): the pages an
    answer cites against the case's evidence pages.
  AI-judge metrics (local Ollama judge, default gemma4-judge, not a Qwen model):
    faithfulness    Ragas Faithfulness: share of the answer's statements the cited excerpts support.
    answer_accuracy Ragas AnswerAccuracy: how well the answer matches the case's reference answer
                    (0, 0.5 or 1). Reported next to PASS, never deciding it.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore', category=DeprecationWarning)

from evaluation import eval_rules as rules  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall, discrete_metric  # noqa: E402
from ragas.metrics.result import MetricResult  # noqa: E402

OLLAMA = 'http://127.0.0.1:11434'
VERDICT = {True: 'pass', False: 'fail', None: 'n/a'}


def rule_metric(name):
    """One RagSale rule as a Ragas custom metric: value pass / fail / n/a, with the reason."""
    check = rules.RULES[name]

    @discrete_metric(name=name, allowed_values=list(VERDICT.values()))
    def metric(case: dict, result: dict, catalog: list) -> MetricResult:
        verdict, reason = check(case, result, catalog)
        return MetricResult(value=VERDICT[verdict], reason=reason)
    return metric


RULE_METRICS = {name: rule_metric(name) for name in rules.RULES}


def page_id(project, page):
    return f'{project}#{page}'


def contexts(result):
    # Ragas sees only text: without the source line, "Camera: 5MP" from the valve PDF was judged
    # unsupported for "the valve inspection uses a 5MP camera" (Ragas trial, 2026-11-12).
    return [f"Source: {s['metadata'].get('project_name')} (file {s['metadata'].get('filename')}, "
            f"page {s['metadata'].get('page')})\n{s.get('text', '')}" for s in result.get('sources') or []]


async def score_answer(item, case, catalog, judge):
    result = item['result'] if isinstance(item['result'], dict) else {'error': str(item['result'])}
    row = {'id': item['id'], 'mode': item['mode'], 'kind': case['kind'], 'lang': case.get('lang'),
           'seconds': item['seconds'], 'type': result.get('type', 'error'), 'error': result.get('error'),
           'intent': rules.intent(case, result), 'rules': {}}
    for name, metric in RULE_METRICS.items():
        if name == 'routing' and item['mode'] != 'agent':
            row['rules'][name] = {'value': 'n/a', 'reason': 'only the agent routes'}
            continue
        outcome = metric.score(case=case, result=result, catalog=catalog)
        row['rules'][name] = {'value': outcome.value, 'reason': outcome.reason}
    verdicts = {name: {'pass': True, 'fail': False, 'n/a': None}[r['value']] for name, r in row['rules'].items()}
    row['passed'] = rules.passed(case, verdicts)
    if case['kind'] == 'discovery':
        row['discovery'] = rules.discovery_lists(case, result, catalog)

    counts = rules.page_counts(case, result)
    if counts is not None:
        cited = sorted(page_id(p, page) for p, page in rules.cited_pages(result))
        expected = sorted({page_id(p, page) for p, page in case['evidence']})
        sample = SingleTurnSample(retrieved_context_ids=cited, reference_context_ids=expected)
        row['pages'] = counts
        row['page_precision'] = round(await IDBasedContextPrecision().single_turn_ascore(sample), 3) if cited else None
        row['page_recall'] = round(await IDBasedContextRecall().single_turn_ascore(sample), 3)

    if judge and not row['error']:
        # A follow-up ("and the lead time?") means nothing alone: the judge reads what it stands for.
        answer, question = rules.answer_for_judge(result.get('answer', '')), case.get('standalone') or item['question']
        calls = []
        if result.get('type') == 'answer' and result.get('sources') and not result.get('insufficient_evidence'):
            calls.append(('faithfulness', lambda: judge['faithfulness'].ascore(
                user_input=question, response=answer, retrieved_contexts=contexts(result))))
        if case.get('reference'):
            calls.append(('answer_accuracy', lambda: judge['answer_accuracy'].ascore(
                user_input=question, response=answer, reference=case['reference'])))
        for name, call in calls:
            started = time.monotonic()
            try:
                row[name] = round(float((await call()).value), 3)
            except Exception as exc:  # A judge failure is recorded, not fatal.
                row[name + '_error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
            row[name + '_seconds'] = round(time.monotonic() - started, 1)
    return row


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.mean(values), 3) if values else None


def fraction(rows, test):
    checked = [r for r in rows if test(r) is not None]
    return [sum(bool(test(r)) for r in checked), len(checked)]


def rule_rate(rows, name):
    return fraction(rows, lambda r: {'pass': True, 'fail': False}.get(r['rules'][name]['value']))


def page_scores(rows):
    """Pooled over every case with evidence pages, plus Ragas' per-case means."""
    counted = [r['pages'] for r in rows if r.get('pages')]
    tp, fp, fn = (sum(p[k] for p in counted) for k in ('tp', 'fp', 'fn'))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    rnd = lambda v: round(v, 3) if v is not None else None  # noqa: E731
    return {'cases': len(counted), 'tp': tp, 'fp': fp, 'fn': fn, 'precision': rnd(precision),
            'recall': rnd(recall), 'f1': rnd(f1), 'mean_precision': mean(r.get('page_precision') for r in rows),
            'mean_recall': mean(r.get('page_recall') for r in rows)}


def summarize(rows):
    summary = {}
    for mode in sorted({r['mode'] for r in rows}):
        mine = [r for r in rows if r['mode'] == mode]
        seconds = [r['seconds'] for r in mine]
        discovery = [r['discovery'] for r in mine if r.get('discovery')]
        judged = [r for r in mine if isinstance(r.get('answer_accuracy'), (int, float))]
        summary[mode] = {
            'passed': fraction(mine, lambda r: r['passed']),
            'by_kind': {k: fraction([r for r in mine if r['kind'] == k], lambda r: r['passed'])
                        for k in sorted({r['kind'] for r in mine})},
            'rules': {name: rule_rate(mine, name) for name in rules.RULES},
            'errors': sum(bool(r['error']) for r in mine),
            'pages': page_scores(mine),
            'discovery_recall': mean(d['recall'] for d in discovery),
            'discovery_precision': mean(d['precision'] for d in discovery),
            'faithfulness': mean(r.get('faithfulness') for r in mine),
            'faithfulness_cases': sum(isinstance(r.get('faithfulness'), (int, float)) for r in mine),
            'answer_accuracy': mean(r.get('answer_accuracy') for r in mine),
            'answer_accuracy_cases': len(judged),
            'judge_errors': sum(any(k.endswith('_error') for k in r) for r in mine),
            # AnswerAccuracy averages two 0/0.5/1 ratings. A clear verdict is >= 0.75 (right) or <= 0.25
            # (wrong); 0.5 means partly right (e.g. half of a project list) and is counted apart.
            'judge_agrees_with_pass': [sum((r['answer_accuracy'] >= .75) == r['passed'] for r in judged
                                           if not .25 < r['answer_accuracy'] < .75),
                                       sum(not .25 < r['answer_accuracy'] < .75 for r in judged)],
            'judge_partial': sum(.25 < r['answer_accuracy'] < .75 for r in judged),
            'judge_seconds': round(sum(r.get('faithfulness_seconds', 0) + r.get('answer_accuracy_seconds', 0)
                                       for r in mine), 1),
            'median_seconds': round(statistics.median(seconds), 2) if seconds else None,
            'max_seconds': round(max(seconds), 2) if seconds else None,
        }
    return summary


def markdown(summary, rows, meta):
    frac = lambda pair: f'{pair[0]}/{pair[1]}' if pair[1] else '—'  # noqa: E731
    show = lambda v: '—' if v is None else str(v)  # noqa: E731
    modes = list(summary)
    head = ['| Metric | Ragas metric | ' + ' | '.join(modes) + ' |', '|---|---|' + '---:|' * len(modes)]
    lines = ['# Agent evaluation with Ragas', '',
             f"Cases: {meta.get('status', '')}", '',
             f"Answer model: {meta.get('qwen_model', '?')} · judge: {meta.get('judge') or 'none (--no-judge)'} · "
             f"Ragas {meta.get('ragas', '?')} · answered {meta.get('created', '?')}", ''] + head

    def add(label, metric, values):
        lines.append(f'| {label} | {metric} | ' + ' | '.join(values) + ' |')
    add('**Passed**', 'rule metrics (custom)', [f"**{frac(s['passed'])}**" for s in summary.values()])
    for name in rules.RULES:
        add(f'Rule: {name}', 'discrete_metric', [frac(s['rules'][name]) for s in summary.values()])
    add('Page precision (mean per case)', 'IDBasedContextPrecision', [show(s['pages']['mean_precision']) for s in summary.values()])
    add('Page recall (mean per case)', 'IDBasedContextRecall', [show(s['pages']['mean_recall']) for s in summary.values()])
    add('Pages: expected cited / extra / missed', 'pooled counts',
        [f"{s['pages']['tp']} / {s['pages']['fp']} / {s['pages']['fn']}" for s in summary.values()])
    add('Page precision / recall / F1 (pooled)', 'pooled counts',
        [f"{show(s['pages']['precision'])} / {show(s['pages']['recall'])} / {show(s['pages']['f1'])}" for s in summary.values()])
    add('Discovery recall (mean)', 'project_list detail', [show(s['discovery_recall']) for s in summary.values()])
    add('Discovery precision (mean)', 'project_list detail', [show(s['discovery_precision']) for s in summary.values()])
    add('Faithfulness (mean)', 'Faithfulness · AI judge',
        [f"{show(s['faithfulness'])} ({s['faithfulness_cases']})" for s in summary.values()])
    add('Answer accuracy (mean)', 'AnswerAccuracy · AI judge',
        [f"{show(s['answer_accuracy'])} ({s['answer_accuracy_cases']})" for s in summary.values()])
    add('Judge agrees with PASS (clear verdicts)', 'accuracy ≥ 0.75 or ≤ 0.25',
        [frac(s['judge_agrees_with_pass']) for s in summary.values()])
    add('Judge says partly right', 'accuracy 0.5', [str(s['judge_partial']) for s in summary.values()])
    add('Judge errors', '—', [str(s['judge_errors']) for s in summary.values()])
    add('Errors', 'no_error', [str(s['errors']) for s in summary.values()])
    add('Median / max seconds (answering)', '—',
        [f"{show(s['median_seconds'])} / {show(s['max_seconds'])}" for s in summary.values()])
    for kind in sorted({k for s in summary.values() for k in s['by_kind']}):
        add(f'Passed: {kind}', '—', [frac(s['by_kind'].get(kind, [0, 0])) for s in summary.values()])

    lines += ['', '## Per case', '',
              '| Case | Mode | Pass | Route | Pages | Faithful | Accuracy | Seconds | Why |',
              '|---|---|---|---|---|---:|---:|---:|---|']
    for r in rows:
        failing = [f"{name}: {v['reason']}" for name, v in r['rules'].items()
                   if v['value'] == 'fail' and name in rules.PASS_RULES[r['kind']]]
        detail = '; '.join(failing) or (r['rules']['project_list']['reason'] if r['kind'] == 'discovery' else '')
        judge_errors = [k[:-6] for k in r if k.endswith('_error') and k != 'error']
        if judge_errors:
            detail += ' (judge failed: ' + ', '.join(judge_errors) + ')'
        p = r.get('pages')
        pages = '—' if not p else f"{p['tp']}/{p['tp'] + p['fn']}" + (f", {p['fp']} extra" if p['fp'] else '')
        lines.append(f"| {r['id']} | {r['mode']} | {'✅' if r['passed'] else '❌'} | {r.get('intent') or r['type']} | "
                     f"{pages} | {show(r.get('faithfulness'))} | {show(r.get('answer_accuracy'))} | {r['seconds']} | "
                     f"{detail.replace('|', '/')} |")
    lines += ['', 'PASS comes from the rule metrics only, so the same answers always get the same PASS. '
              'The AI-judge scores are a second opinion and can vary between runs. '
              'Read the saved answers (answers.json) before drawing conclusions; one run per case is not a statistical benchmark.']
    return '\n'.join(lines) + '\n'


def judge_metrics(name):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerAccuracy, Faithfulness
    try:
        with urllib.request.urlopen(f'{OLLAMA}/api/tags', timeout=5) as response:
            installed = {m['name'] for m in json.load(response)['models']}
    except OSError as exc:
        raise SystemExit(f'Ollama is not reachable at {OLLAMA} ({exc}). Start it, or use --no-judge.')
    if name not in installed and f'{name}:latest' not in installed:
        raise SystemExit(f'Judge model {name!r} is not in Ollama. See evaluation/README.md, or use --no-judge.')
    client = AsyncOpenAI(base_url=f'{OLLAMA}/v1', api_key='ollama', timeout=300)
    # No hidden reasoning (much faster; the reply is only the JSON Ragas asks for) and room for long answers.
    llm = llm_factory(name, client=client, reasoning_effort='none', temperature=0, max_tokens=4096)
    return {'faithfulness': Faithfulness(llm=llm), 'answer_accuracy': AnswerAccuracy(llm=llm)}


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='Folder with answers.json from evaluation.ragas_eval')
    parser.add_argument('--judge', default='gemma4-judge', help='Ollama model used as the AI judge')
    parser.add_argument('--no-judge', action='store_true', help='Rule and page metrics only (seconds, no GPU)')
    args = parser.parse_args()
    import ragas
    data = json.loads((args.run / 'answers.json').read_text(encoding='utf-8'))
    cases = {c['id']: c for c in data['cases']}
    judge = None if args.no_judge else judge_metrics(args.judge)
    rows = []
    for item in data['answers']:
        row = await score_answer(item, cases[item['id']], data['catalog'], judge)
        rows.append(row)
        extra = ''.join(f" {k}={row[k]}" for k in ('faithfulness', 'answer_accuracy') if k in row)
        print(f"{row['mode']:6} {row['id']:4} {'PASS' if row['passed'] else 'FAIL'}{extra}", flush=True)
    meta = {k: data.get(k) for k in ('status', 'qwen_model', 'created', 'cases_file')}
    meta.update(judge=None if args.no_judge else args.judge, ragas=ragas.__version__)
    summary = summarize(rows)
    (args.run / 'results.json').write_text(json.dumps({'meta': meta, 'rows': rows}, ensure_ascii=False, indent=1),
                                           encoding='utf-8')
    (args.run / 'summary.json').write_text(json.dumps({'meta': meta, 'summary': summary}, ensure_ascii=False, indent=1),
                                           encoding='utf-8')
    (args.run / 'report.md').write_text(markdown(summary, rows, meta), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('Report:', args.run / 'report.md')


if __name__ == '__main__':
    asyncio.run(main())
