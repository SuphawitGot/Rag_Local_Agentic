"""Retrieval metrics: did the search put the pages that hold the answer among the excerpts
the agent reads? Plain Python, no model, no Ragas; evaluation/retrieval_score.py adds Ragas'
ID-based precision and recall on top, and tests/test_retrieval_metrics.py checks these.

The search gives every project its own ranked list of excerpts (chunks). An evidence page
(project, page) is found at rank r when the r-th excerpt of that project's list comes from
that page. Ranks count excerpts, because the agent reads a fixed number of excerpts per
project, not pages: 5 for a question about one project, 3 otherwise.
"""
import statistics

K_VALUES = (1, 3, 5, 10)
K_MAX = max(K_VALUES)


def agent_k(case):
    """How many excerpts per project the agent reads for this kind of question."""
    one_project = len(case.get('projects') or []) == 1
    return 5 if case['kind'] in ('scoped', 'not_found') and one_project else 3


def page_id(project, page):
    return f'{project}#{page}'


def evidence_pages(case):
    return sorted({(p, page) for p, page in case.get('evidence') or []})


def evidence_ranks(case, lists):
    """{(project, page): rank of the first excerpt from that page, or None if not in the list}.
    `lists` maps a project name to its ranked excerpts ({'page': …}, best first)."""
    ranks = {}
    for project, page in evidence_pages(case):
        found = [i for i, excerpt in enumerate(lists.get(project) or [], 1) if excerpt.get('page') == page]
        ranks[(project, page)] = found[0] if found else None
    return ranks


def top_page_ids(case, lists, k):
    """Distinct page IDs among the first k excerpts of every project that has evidence pages."""
    projects = sorted({p for p, _ in evidence_pages(case)})
    return sorted({page_id(p, e.get('page')) for p in projects for e in (lists.get(p) or [])[:k]})


def case_metrics(case, lists):
    """Ranks, first hit, reciprocal rank, hit@k and recall@k for one case."""
    ranks = evidence_ranks(case, lists)
    hits = [r for r in ranks.values() if r is not None]
    first = min(hits) if hits else None
    k = agent_k(case)
    row = {'agent_k': k, 'ranks': {page_id(p, page): r for (p, page), r in ranks.items()},
           'first_rank': first, 'reciprocal_rank': round(1 / first, 3) if first else 0.0,
           'hit': {str(n): any(r <= n for r in hits) for n in K_VALUES},
           'recall': {str(n): round(sum(r <= n for r in hits) / len(ranks), 3) for n in K_VALUES},
           'seen_by_agent': sum(r <= k for r in hits), 'evidence_pages': len(ranks)}
    if case['kind'] == 'discovery':
        # A "which projects" answer needs one page per expected project among its 3 excerpts.
        best = {}
        for (project, _), r in ranks.items():
            if project in case['expected_projects'] and r is not None:
                best[project] = min(r, best.get(project, r))
        row['projects'] = {p: best.get(p) for p in case['expected_projects']
                           if any(q == p for q, _ in ranks)}
        row['projects_seen'] = sum(r is not None and r <= k for r in row['projects'].values())
    return row


def summarize(rows):
    """Rates over cases: hit@k, mean recall@k, MRR, pages the agent would see."""
    if not rows:
        return {}
    out = {'cases': len(rows),
           'hit': {str(n): [sum(r['hit'][str(n)] for r in rows), len(rows)] for n in K_VALUES},
           'mean_recall': {str(n): round(statistics.mean(r['recall'][str(n)] for r in rows), 3) for n in K_VALUES},
           'mrr': round(statistics.mean(r['reciprocal_rank'] for r in rows), 3),
           'pages_seen_by_agent': [sum(r['seen_by_agent'] for r in rows), sum(r['evidence_pages'] for r in rows)],
           'cases_with_a_page_seen': [sum(r['seen_by_agent'] > 0 for r in rows), len(rows)]}
    discovery = [r for r in rows if 'projects' in r]
    if discovery:
        out['discovery_projects_seen'] = [sum(r['projects_seen'] for r in discovery),
                                          sum(len(r['projects']) for r in discovery)]
    return out
