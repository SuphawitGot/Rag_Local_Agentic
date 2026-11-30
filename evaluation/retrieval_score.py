# /// script
# requires-python = ">=3.11"
# dependencies = ["ragas==0.4.3", "openai>=1.0", "langchain-community<0.4"]
# ///
"""Retrieval test, step 2 of 2: score the saved searches with Ragas.

Started by `python -m evaluation.retrieval_eval`, or directly:
    uv run --script evaluation/retrieval_score.py output/retrieval-eval/<run>

Reads <run>/retrieved.json, writes results.json, summary.json and report.md next to it.
No model is used. Metrics, per case:
  recall@k     Ragas IDBasedContextRecall: share of the evidence pages among the first k
               excerpts of their project (k = 1, 3, 5, 10 and the agent's own k).
  precision@k  Ragas IDBasedContextPrecision: share of the pages in those excerpts that are
               evidence pages.
  rank, hit@k, MRR, and for "which projects" cases how many expected projects have an
  evidence page among the 3 excerpts the agent reads (evaluation/retrieval_metrics.py).
"""
import asyncio
import json
import statistics
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

from evaluation import retrieval_metrics as rm  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall  # noqa: E402

PRECISION, RECALL = IDBasedContextPrecision(), IDBasedContextRecall()


async def ragas_at(case, lists, k):
    retrieved = rm.top_page_ids(case, lists, k)
    expected = [rm.page_id(p, page) for p, page in rm.evidence_pages(case)]
    sample = SingleTurnSample(retrieved_context_ids=retrieved, reference_context_ids=expected)
    precision = round(await PRECISION.single_turn_ascore(sample), 3) if retrieved else None
    return precision, round(await RECALL.single_turn_ascore(sample), 3)


async def score(search, case):
    row = {'id': search['id'], 'kind': search['kind'], 'query': search['query'],
           'projects_searched': search['projects_searched'], **rm.case_metrics(case, search['lists'])}
    row['ragas'] = {}
    for k in sorted({*rm.K_VALUES, row['agent_k']}):
        precision, recall = await ragas_at(case, search['lists'], k)
        row['ragas'][str(k)] = {'precision': precision, 'recall': recall}
    return row


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def summarize(rows):
    groups = {'all': rows, **{k: [r for r in rows if r['kind'] == k] for k in sorted({r['kind'] for r in rows})}}
    out = {}
    for name, group in groups.items():
        s = rm.summarize(group)
        s['ragas'] = {str(k): {'precision': mean(r['ragas'][str(k)]['precision'] for r in group),
                               'recall': mean(r['ragas'][str(k)]['recall'] for r in group)} for k in rm.K_VALUES}
        s['ragas']['agent'] = {'precision': mean(r['ragas'][str(r['agent_k'])]['precision'] for r in group),
                               'recall': mean(r['ragas'][str(r['agent_k'])]['recall'] for r in group)}
        out[name] = s
    return out


def markdown(summary, rows, meta):
    frac = lambda pair: f'{pair[0]}/{pair[1]}'  # noqa: E731
    show = lambda v: '—' if v is None else str(v)  # noqa: E731
    groups = list(summary)
    lines = ['# Retrieval test', '',
             f"Query: {'question + Qwen search words (--classify)' if meta.get('classify') else 'the question'}"
             f" · searched {meta.get('created', '?')} · Ragas {meta.get('ragas', '?')} · no model scores anything", '',
             'Ranks count excerpts in each project\'s own list. The agent reads 5 excerpts for a question about '
             'one project and 3 per project otherwise ("agent k").', '',
             '| Metric | Ragas metric | ' + ' | '.join(groups) + ' |', '|---|---|' + '---:|' * len(groups)]

    def add(label, metric, values):
        lines.append(f'| {label} | {metric} | ' + ' | '.join(values) + ' |')
    add('Cases', '—', [str(summary[g]['cases']) for g in groups])
    add('**Recall at agent k**', 'IDBasedContextRecall', [f"**{show(summary[g]['ragas']['agent']['recall'])}**" for g in groups])
    add('Precision at agent k', 'IDBasedContextPrecision', [show(summary[g]['ragas']['agent']['precision']) for g in groups])
    for k in rm.K_VALUES:
        add(f'Recall@{k}', 'IDBasedContextRecall', [show(summary[g]['ragas'][str(k)]['recall']) for g in groups])
    for k in rm.K_VALUES:
        add(f'Hit@{k} (any evidence page)', '—', [frac(summary[g]['hit'][str(k)]) for g in groups])
    add('MRR (1 / rank of first hit)', '—', [show(summary[g]['mrr']) for g in groups])
    add('Evidence pages the agent would see', '—', [frac(summary[g]['pages_seen_by_agent']) for g in groups])
    if 'discovery_projects_seen' in summary.get('discovery', {}):
        add('"Which projects": expected projects seen', '—',
            [frac(summary[g]['discovery_projects_seen']) if 'discovery_projects_seen' in summary[g] else '—'
             for g in groups])

    lines += ['', '## Per case', '', '| Case | Kind | Agent k | Recall at k | First rank | Evidence pages (rank; — = not in top 10) |',
              '|---|---|---:|---:|---:|---|']
    for r in rows:
        pages = ', '.join(f"{pid.split('#')[0][:28]} p{pid.split('#')[1]}: {show(rank)}" for pid, rank in r['ranks'].items())
        if r.get('projects'):
            unseen = [p for p, rank in r['projects'].items() if rank is None or rank > r['agent_k']]
            if unseen:
                pages += ' · **not seen by the agent: ' + ', '.join(unseen) + '**'
        lines.append(f"| {r['id']} | {r['kind']} | {r['agent_k']} | {show(r['ragas'][str(r['agent_k'])]['recall'])} | "
                     f"{show(r['first_rank'])} | {pages.replace('|', '/')} |")
    lines += ['', 'A low recall means the search did not bring the page to the agent: fix the search (embedding, '
              'keywords, OCR, chunking). A high recall with a failing answer means the agent saw the page but did '
              'not use it: fix the prompt or rules. Report cases are approximate (the agent searches six fixed '
              'sections, this test uses the question).']
    return '\n'.join(lines) + '\n'


async def main():
    import ragas
    run = Path(sys.argv[1])
    data = json.loads((run / 'retrieved.json').read_text(encoding='utf-8'))
    cases = {c['id']: c for c in data['cases']}
    rows = [await score(s, cases[s['id']]) for s in data['searches']]
    meta = {'created': data.get('created'), 'classify': data.get('classify'), 'ragas': ragas.__version__}
    summary = summarize(rows)
    (run / 'results.json').write_text(json.dumps({'meta': meta, 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8')
    (run / 'summary.json').write_text(json.dumps({'meta': meta, 'summary': summary}, ensure_ascii=False, indent=1),
                                      encoding='utf-8')
    (run / 'report.md').write_text(markdown(summary, rows, meta), encoding='utf-8')
    print(json.dumps(summary['all'], ensure_ascii=False))
    print('Report:', run / 'report.md')


if __name__ == '__main__':
    asyncio.run(main())
