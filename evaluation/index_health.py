"""Check every indexed document (option A): read-only, Python decides pass/fail.

    uv run python -m evaluation.index_health              # all checks, ~1 min of GPU
    uv run python -m evaluation.index_health --skip-gpu   # stored data only, seconds

Stages per document: extraction (text, OCR junk), chunks (size, numbering,
metadata), embeddings (1024 numbers, finite, unit length), store (unique IDs that
match their content, counts read back from disk) and, unless --skip-gpu,
re-embedding a sample (must match the stored vector) and a retrieval smoke test
(a chunk's own text must find it). Reports go to output/index-health/<time>/.
Exit code 1 if any document fails; warnings alone exit 0.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ragsale.rag.index_health import LEVELS, OCR_MARKER, check_records, junk_token_share, load_documents
from ragsale.rag.vector_store import get_collection

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_PER_DOCUMENT = 2
REEMBED_MIN_COSINE = 0.999
SMOKE_TOP_K = 5


def _samples(ids, texts, embeddings):
    """The longest clean chunks: re-embedding and search are meaningful on real text."""
    clean = [(len(t), i) for i, t in enumerate(texts)
             if t and t.strip() and junk_token_share(t.partition(OCR_MARKER)[2]) < 0.35]
    return [i for _, i in sorted(clean, reverse=True)[:SAMPLES_PER_DOCUMENT]]


def gpu_checks(groups, collection):
    """Re-embed samples and run a retrieval smoke test; returns {document_id: [issues]}."""
    from ragsale.rag.embedding import load_embedding_model
    model = load_embedding_model()
    found = {}
    for document_id, (ids, texts, metadatas, embeddings) in groups.items():
        issues = found.setdefault(document_id, [])
        picks = _samples(ids, texts, embeddings)
        if not picks:
            continue
        fresh = model.encode_document([texts[i] for i in picks], normalize_embeddings=True, convert_to_numpy=True)
        for i, vector in zip(picks, fresh):
            stored = np.asarray(embeddings[i], dtype=float)
            cosine = float(np.dot(stored, vector) / (np.linalg.norm(stored) * np.linalg.norm(vector)))
            if cosine < REEMBED_MIN_COSINE:
                issues.append({'stage': 'embeddings', 'level': 'fail', 'code': 'reembed_mismatch',
                               'message': f'Chunk {metadatas[i].get("chunk_index")} re-embeds to a different vector '
                                          f'(cosine {cosine:.4f}); the model or the text changed after storing.'})
            query = model.encode_query(texts[i][:500], normalize_embeddings=True)
            hits = collection.query(query_embeddings=[query.tolist()], n_results=SMOKE_TOP_K, include=['metadatas'])
            hit_ids, hit_meta = hits['ids'][0], hits['metadatas'][0]
            if ids[i] not in hit_ids and document_id not in {m.get('document_id') for m in hit_meta}:
                issues.append({'stage': 'retrieval', 'level': 'warning', 'code': 'retrieval_miss',
                               'message': f'Searching with chunk {metadatas[i].get("chunk_index")}\'s own text did not '
                                          f'return this document in the top {SMOKE_TOP_K}.'})
    return found


def run(skip_gpu=False, document_ids=None):
    collection = get_collection()
    groups = load_documents(document_ids, collection)
    results = {doc: check_records(*records) for doc, records in groups.items()}
    stored = sum(len(r[0]) for r in groups.values())
    if not document_ids and stored != collection.count():
        results.setdefault('(collection)', {'status': 'fail', 'filename': '(whole collection)', 'chunks': stored,
                                            'issues': []})['issues'].append(
            {'stage': 'store', 'level': 'fail', 'code': 'count_mismatch',
             'message': f'Read back {stored} records but the collection reports {collection.count()}.'})
    if not skip_gpu:
        for doc, issues in gpu_checks(groups, collection).items():
            results[doc]['issues'] += issues
    for result in results.values():
        result['status'] = max((i['level'] for i in result['issues']), key=LEVELS.get, default='ok')
    return results


def markdown(results, skip_gpu, when):
    counts = {level: sum(r['status'] == level for r in results.values()) for level in ('ok', 'info', 'warning', 'fail')}
    lines = ['# Index health check', '', f'Run {when} · {len(results)} documents · '
             + ', '.join(f'{n} {level}' for level, n in counts.items() if n)
             + (' · GPU checks skipped' if skip_gpu else ''), '',
             '| Status | Document | Chunks | Pages | OCR junk | Issues |', '|---|---|---:|---:|---:|---|']
    order = sorted(results.items(), key=lambda kv: (-LEVELS[kv[1]['status']], kv[1].get('filename', '')))
    for _, r in order:
        issues = '; '.join(f"{i['level']}: {i['message']}" for i in r['issues'] if i['level'] != 'info') or '—'
        lines.append(f"| {r['status']} | {r.get('filename', '')} | {r.get('chunks', 0)} | {r.get('pages_with_text', '')} | "
                     f"{r.get('ocr_junk_share', 0):.0%} | {issues} |")
    lines += ['', 'Pass/fail is decided by Python rules, not a model. "info" = expected for older uploads.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skip-gpu', action='store_true', help='Skip re-embedding and the retrieval smoke test')
    parser.add_argument('--document-id', action='append', help='Only these document IDs (repeatable)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    when = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    results = run(args.skip_gpu, args.document_id)
    output = args.output or ROOT / 'output' / 'index-health' / when
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
    report = markdown(results, args.skip_gpu, when)
    (output / 'report.md').write_text(report)
    print(report)
    print('Report:', output / 'report.md')
    sys.exit(1 if any(r['status'] == 'fail' for r in results.values()) else 0)


if __name__ == '__main__':
    main()
