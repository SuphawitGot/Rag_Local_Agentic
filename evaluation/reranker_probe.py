"""Reranker probe (plan step 6b): would a reranker put the right projects at the top?

    uv run python -m evaluation.reranker_probe --output output/reranker-probe

No change to RagSale and no Qwen chat calls. For every "which projects" case of the normal and hard
sets, every chunk of the 42 customer projects is scored against the question:
  - f2llm: the embedding model RagSale searches with (cosine similarity of the stored vectors),
  - bge:   BAAI/bge-reranker-v2-m3 (cross-encoder),
  - qwen3: Qwen/Qwen3-Reranker-0.6B (yes/no probability).
A project's score is its best chunk. Reported per case: the rank of each expected project (1 = top),
and whether all expected projects are in the top 5 / 10 / 15. Discovery reviews the closest projects
with Qwen, so "all expected in the top 10" means a reranker could replace the word filter there.
Modes bge-content (page text alone) and bge-split (page text, plus the project name scored alone)
avoid a name like "Nexo snackpack" lifting every page of that project for "food".

Result 2026-11-23 (output/reranker-probe, -probe2): all expected projects in the top 10 for f2llm 13,
bge 22, bge-split 22, qwen3 23 of 25 questions (qwen3 6x slower). In discovery the ranking did not
help: reviewing only the top 15 with reranked pages scored 68/88 and adding 2 reranked pages per
project 73/88, against 80/88 for v1.22.14 (qwen3:14b judged worse with changed input). Not released.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SETS = {'normal': 'agent_cases.json', 'hard': 'agent_cases_hard.json'}
QWEN_INSTRUCTION = ('Given a question asking which past projects match, judge whether this page of a project '
                    'document shows that the project matches')
CUTS = (5, 10, 15)


def chunks():
    from ragsale.rag.projects import list_projects
    from ragsale.rag.vector_store import get_collection
    projects = [p for p in list_projects() if p.get('kind') != 'reference']
    owner = {d['document_id']: p['project_name'] for p in projects for d in p['documents']}
    stored = get_collection().get(where={'document_id': {'$in': list(owner)}},
                                  include=['documents', 'metadatas', 'embeddings'])
    rows = [{'project': owner[m['document_id']], 'page': m.get('page'), 'text': t}
            for t, m in zip(stored['documents'], stored['metadatas'])]
    return rows, np.asarray(stored['embeddings'], dtype=np.float32)


def passage(row):
    return f"Project: {row['project']}\n{row['text']}"


def free():
    gc.collect()
    torch.cuda.empty_cache()


def f2llm_scores(questions, vectors):
    from ragsale.rag.embedding import load_embedding_model
    model = load_embedding_model()
    query = model.encode_query(questions, normalize_embeddings=True, convert_to_numpy=True)
    scores = query @ vectors.T
    load_embedding_model.cache_clear()
    del model
    free()
    return scores


def bge_scores(questions, rows, mode='title'):
    """mode 'title': "Project: <name>" + page; 'content': the page alone; 'split': the page alone, and a
    project's name scored alone counts as one more page (the name lifts the project, never a page)."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512, device='cuda',
                         model_kwargs={'torch_dtype': torch.float16})
    texts = [passage(r) if mode == 'title' else r['text'] for r in rows]
    out = [model.predict([(q, t) for t in texts], batch_size=32, show_progress_bar=False) for q in questions]
    if mode == 'split':
        names = sorted({r['project'] for r in rows})
        for i, q in enumerate(questions):
            title = dict(zip(names, model.predict([(q, f'Project: {n}') for n in names], show_progress_bar=False)))
            out[i] = np.maximum(out[i], [title[r['project']] for r in rows])
    del model
    free()
    return np.asarray(out)


def qwen3_scores(questions, rows):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = 'Qwen/Qwen3-Reranker-0.6B'
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    yes, no = tokenizer.convert_tokens_to_ids('yes'), tokenizer.convert_tokens_to_ids('no')
    prefix = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
              'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    out = []
    for q in questions:
        scores = []
        texts = [f'{prefix}<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {q}\n<Document>: {passage(r)}{suffix}' for r in rows]
        for i in range(0, len(texts), 8):
            batch = tokenizer(texts[i:i + 8], padding=True, truncation=True, max_length=1024, return_tensors='pt').to('cuda')
            with torch.no_grad():  # Only the last position's word scores: all positions run out of GPU memory.
                logits = model(**batch, logits_to_keep=1).logits[:, -1, :]
            pair = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
            scores += torch.log_softmax(pair, dim=1)[:, 1].exp().tolist()
        out.append(scores)
    del model
    free()
    return np.asarray(out)


def project_ranking(scores, rows):
    """Projects best first by their best chunk, with that chunk's page."""
    best = {}
    for score, row in zip(scores, rows):
        if row['project'] not in best or score > best[row['project']][0]:
            best[row['project']] = (float(score), row['page'])
    return sorted(best.items(), key=lambda kv: -kv[1][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'reranker-probe')
    parser.add_argument('--models', nargs='*', default=['f2llm', 'bge', 'qwen3'])
    args = parser.parse_args()
    cases = [dict(c, set=name) for name, f in SETS.items()
             for c in json.loads((ROOT / 'evaluation' / 'cases' / f).read_text())['cases'] if c['kind'] == 'discovery']
    rows, vectors = chunks()
    questions = [c['question'] for c in cases]
    seconds, rankings = {}, {}
    for name in args.models:
        started = time.monotonic()
        scores = {'f2llm': lambda: f2llm_scores(questions, vectors), 'bge': lambda: bge_scores(questions, rows),
                  'bge-content': lambda: bge_scores(questions, rows, 'content'),
                  'bge-split': lambda: bge_scores(questions, rows, 'split'),
                  'qwen3': lambda: qwen3_scores(questions, rows)}[name]()
        seconds[name] = round((time.monotonic() - started) / len(questions), 2)
        rankings[name] = [project_ranking(s, rows) for s in scores]
        print(f'{name}: {seconds[name]} s per question ({len(rows)} chunks)', flush=True)
    report, lines = [], ['# Reranker probe', '', f'{len(rows)} chunks of 42 projects; seconds per question: '
                         + ', '.join(f'{m} {s}' for m, s in seconds.items()), '',
                         '| Question | Expected project | ' + ' | '.join(args.models) + ' |',
                         '|---|---|' + '---|' * len(args.models)]
    totals = {m: {k: 0 for k in CUTS} for m in args.models}
    for i, case in enumerate(cases):
        entry = {'id': case['id'], 'set': case['set'], 'question': case['question'], 'models': {}}
        for m in args.models:
            order = [p for p, _ in rankings[m][i]]
            ranks = {p: order.index(p) + 1 for p in case['expected_projects']}
            worst = max(ranks.values())
            for k in CUTS:
                totals[m][k] += worst <= k
            entry['models'][m] = {'ranks': ranks, 'top10': [(p, round(s, 3), page) for p, (s, page) in rankings[m][i][:10]]}
        report.append(entry)
        for p in case['expected_projects']:
            lines.append(f"| {case['question']} | {p} | " + ' | '.join(str(entry['models'][m]['ranks'][p]) for m in args.models) + ' |')
    lines += ['', f'All expected projects within the top k ({len(cases)} questions):', '',
              '| Model | ' + ' | '.join(f'top {k}' for k in CUTS) + ' |', '|---|' + '---|' * len(CUTS)]
    lines += [f'| {m} | ' + ' | '.join(str(totals[m][k]) for k in CUTS) + ' |' for m in args.models]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (args.output / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-(len(args.models) + 3):]))


if __name__ == '__main__':
    main()
