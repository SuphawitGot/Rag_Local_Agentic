"""Answer feedback (👍/👎) from the chat, kept in data/feedback.sqlite3 (included in backups).

    uv run python -m ragsale.feedback                    # counts and the latest 👎 with comments
    uv run python -m ragsale.feedback --export FILE.csv  # every rating (.csv or .json)

Each rating keeps the question, the answer, its sources (file, page) and the workflow that
answered, so a 👎 can be checked against the PDF and turned into an evaluation case.
"""
import argparse
import csv
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from .rag.ollama_runtime import qwen_model

FEEDBACK_DB = Path(__file__).resolve().parents[2] / 'data' / 'feedback.sqlite3'
SCHEMA = '''CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, rating TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '', question TEXT NOT NULL, answer TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]', intent TEXT, model TEXT, seconds REAL)'''
COLUMNS = ('id', 'created', 'rating', 'comment', 'question', 'answer', 'sources', 'intent', 'model', 'seconds')


def _db():
    FEEDBACK_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(FEEDBACK_DB, timeout=30)
    db.execute(SCHEMA)
    return db


def save_feedback(rating, question, answer, sources=(), intent=None, seconds=None, comment=''):
    """Store one rating ('up' or 'down'); returns its id."""
    if rating not in ('up', 'down'):
        raise ValueError('The rating must be up or down.')
    with _db() as db:
        cursor = db.execute(
            'INSERT INTO feedback (created, rating, comment, question, answer, sources, intent, model, seconds) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (time.time(), rating, comment.strip(), question, answer, json.dumps(list(sources), ensure_ascii=False),
             intent, qwen_model(), seconds))
        return cursor.lastrowid


def add_comment(feedback_id, comment):
    """Add what was wrong to a rating already given (the box shown after 👎)."""
    with _db() as db:
        if not db.execute('UPDATE feedback SET comment = ? WHERE id = ?', (comment.strip(), feedback_id)).rowcount:
            raise ValueError('This rating no longer exists.')


def list_feedback(limit=None, rating=None):
    """Newest first, sources decoded."""
    query = f'SELECT {", ".join(COLUMNS)} FROM feedback'
    params = []
    if rating:
        query += ' WHERE rating = ?'
        params.append(rating)
    query += ' ORDER BY id DESC'
    if limit:
        query += ' LIMIT ?'
        params.append(limit)
    with _db() as db:
        rows = [dict(zip(COLUMNS, row)) for row in db.execute(query, params)]
    for row in rows:
        row['sources'] = json.loads(row['sources'] or '[]')
    return rows


def _export(path, rows):
    path = Path(path)
    if path.suffix.lower() == '.json':
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    with path.open('w', newline='', encoding='utf-8-sig') as file:  # utf-8-sig: Excel shows Thai correctly.
        writer = csv.writer(file)
        writer.writerow(['time', 'rating', 'comment', 'question', 'answer', 'sources', 'workflow', 'model', 'seconds'])
        for row in reversed(rows):
            writer.writerow([time.strftime('%Y-%m-%d %H:%M', time.localtime(row['created'])), row['rating'],
                             row['comment'], row['question'], row['answer'],
                             '; '.join(f"{s.get('filename')} p{s.get('page')}" for s in row['sources']),
                             row['intent'] or '', row['model'] or '', row['seconds'] or ''])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--export', metavar='FILE', help='Write every rating to FILE (.csv or .json)')
    args = parser.parse_args(argv)
    rows = list_feedback()
    if args.export:
        _export(args.export, rows)
        print(f'Exported {len(rows)} ratings to {args.export}')
        return 0
    up = sum(r['rating'] == 'up' for r in rows)
    print(f'{len(rows)} ratings: {up} 👍, {len(rows) - up} 👎')
    for row in [r for r in rows if r['rating'] == 'down'][:10]:
        print(f"\n👎 {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['created']))}  [{row['intent'] or '-'}]")
        print(f"   Q: {row['question']}")
        print(f"   A: {' '.join(row['answer'].split())[:200]}")
        if row['comment']:
            print(f"   Comment: {row['comment']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
