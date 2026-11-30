"""A printable report of agent evaluation runs: one A4 page set, questions by sentence, no case IDs.

    uv run python -m evaluation.print_report output/unclear-input/normal output/unclear-input/hard output/unclear-input/conv
    uv run python -m evaluation.print_report <run folders...> --output output/eval-print/today --no-pdf

Each folder is one finished `ragas_eval` run (answers.json + results.json). Writes <output>.html and,
with Microsoft Edge or Chromium installed, <output>.pdf. Read-only: nothing is asked again.
"""
import argparse
import html
import json
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SET_NAMES = {'agent_cases.json': 'Normal questions', 'agent_cases_hard.json': 'Hard questions',
             'conversation_cases.json': 'Conversations (follow-up questions)'}
KIND_NAMES = {'discovery': 'Which projects…', 'scoped': 'About one project', 'comparison': 'Comparison',
              'report': 'Project report', 'not_found': 'Not in the documents', 'ambiguous': 'Must ask which project'}
CHECK_NAMES = {'no_error': 'Answered without an error', 'routing': 'Chose the right kind of answer',
               'project_list': 'Listed the right projects', 'required_facts': 'Contains the expected facts',
               'forbidden_text': 'Avoided wrong statements', 'report_facts': 'Report has the expected facts',
               'not_stated': 'Said the documents do not state it', 'asks_back': 'Asked which project',
               'citations_in_scope': 'Cited only the right projects', 'evidence_cited': 'Cited the expected pages'}
ANSWER_LIMIT = 1400  # Characters of each answer printed; the full text stays in answers.json.

CSS = """
@page { size: A4; margin: 14mm 13mm 16mm; }
:root { --ink: #1d1b16; --muted: #5c574b; --line: #d9d1bf; --pass: #1f6b3a; --fail: #a3261b; --soft: #f4efe3; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: #fff; font: 10pt/1.45 "Noto Sans Thai", "IBM Plex Sans Thai", sans-serif; }
h1 { font-size: 19pt; margin: 0 0 2mm; }
h2 { font-size: 14pt; margin: 0 0 3mm; padding-bottom: 1.5mm; border-bottom: 2px solid var(--ink); }
h3 { font-size: 11pt; margin: 5mm 0 2mm; }
.meta { color: var(--muted); margin: 0 0 5mm; }
table { width: 100%; border-collapse: collapse; margin: 0 0 4mm; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 1.4mm 2mm; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-size: 8.5pt; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
td.num, th.num { text-align: right; }
.set { break-before: page; }
.pass { color: var(--pass); font-weight: 700; }
.fail { color: var(--fail); font-weight: 700; }
.bar { display: inline-block; width: 30mm; height: 2.4mm; background: var(--line); vertical-align: middle; margin-right: 2mm; }
.bar span { display: block; height: 100%; background: var(--ink); }
ol.failed { margin: 0 0 4mm; padding-left: 6mm; }
ol.failed li { margin-bottom: 1.5mm; }
.case { break-inside: avoid; border: 1px solid var(--line); border-left: 4px solid var(--pass); padding: 2.5mm 3mm; margin: 0 0 3mm; }
.case.is-fail { border-left-color: var(--fail); }
.case .top { display: flex; gap: 3mm; align-items: baseline; justify-content: space-between; }
.case .q { font-weight: 700; font-size: 10.5pt; }
.case .tag { font-size: 8.5pt; color: var(--muted); white-space: nowrap; }
.label { font-size: 8pt; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 2mm 0 .5mm; }
.turns { margin: 1mm 0 0; padding-left: 5mm; color: var(--muted); }
.answer { white-space: pre-wrap; background: var(--soft); padding: 1.5mm 2mm; font-size: 9pt; }
.checks { margin: 1mm 0 0; padding-left: 5mm; font-size: 9pt; }
.sources { font-size: 8.5pt; color: var(--muted); }
"""


def esc(text):
    return html.escape(str(text if text is not None else ''))


def load_run(folder):
    answers = json.loads((folder / 'answers.json').read_text())
    results = json.loads((folder / 'results.json').read_text())
    cases = {c['id']: c for c in answers['cases']}
    replies = {(a['id'], a['mode']): a for a in answers['answers']}
    name = Path(results['meta'].get('cases_file', folder.name)).name
    return {'title': SET_NAMES.get(name, name), 'meta': results['meta'], 'rows': results['rows'],
            'cases': cases, 'replies': replies}


def failed_checks(row):
    return [(CHECK_NAMES.get(n, n), v.get('reason', '')) for n, v in row['rules'].items() if v.get('value') == 'fail']


def sources(result):
    seen = []
    for s in (result or {}).get('sources') or []:
        m = s.get('metadata', {})
        label = f"{m.get('project_name', '?')} page {m.get('page', '?')}"
        if label not in seen:
            seen.append(label)
    return seen


def short(text):
    text = (text or '').strip()
    return text if len(text) <= ANSWER_LIMIT else text[:ANSWER_LIMIT].rstrip() + ' … (cut for printing)'


def bar(passed, total):
    width = round(100 * passed / total) if total else 0
    return f'<span class="bar"><span style="width:{width}%"></span></span>'


def case_card(run, row):
    case = run['cases'].get(row['id'], {})
    reply = run['replies'].get((row['id'], row['mode']), {})
    result = reply.get('result') or {}
    ok = row['passed']
    parts = [f'<div class="case{"" if ok else " is-fail"}"><div class="top">'
             f'<span class="q">{esc(case.get("question", reply.get("question")))}</span>'
             f'<span class="tag"><span class="{"pass" if ok else "fail"}">{"PASS" if ok else "FAIL"}</span>'
             f' · {esc(KIND_NAMES.get(row["kind"], row["kind"]))} · {row["seconds"]:.1f} s</span></div>']
    if case.get('turns'):
        parts.append('<div class="label">Asked before it</div><ol class="turns">'
                     + ''.join(f'<li>{esc(t)}</li>' for t in case['turns']) + '</ol>')
    if result.get('understood_as'):
        parts.append(f'<div class="label">Understood as</div><div>{esc(result["understood_as"])}</div>')
    if case.get('reference'):
        parts.append(f'<div class="label">Expected</div><div>{esc(case["reference"])}</div>')
    reply_text = row.get('error') or result.get('error') or result.get('answer')
    parts.append(f'<div class="label">RagSale answered</div><div class="answer">{esc(short(reply_text))}</div>')
    if not ok:
        parts.append('<div class="label">Why it failed</div><ul class="checks">'
                     + ''.join(f'<li><b>{esc(n)}:</b> {esc(r)}</li>' for n, r in failed_checks(row)) + '</ul>')
    found = sources(result)
    if found:
        parts.append(f'<div class="label">Sources</div><div class="sources">{esc(" · ".join(found))}</div>')
    return ''.join(parts) + '</div>'


def run_section(run):
    rows = run['rows']
    passed = sum(r['passed'] for r in rows)
    kinds = {}
    for r in rows:
        kinds.setdefault(r['kind'], []).append(r['passed'])
    out = [f'<section class="set"><h2>{esc(run["title"])} — {passed}/{len(rows)} passed</h2>',
           '<table><tr><th>Kind of question</th><th class="num">Passed</th><th></th></tr>']
    for kind, marks in kinds.items():
        out.append(f'<tr><td>{esc(KIND_NAMES.get(kind, kind))}</td><td class="num">{sum(marks)}/{len(marks)}</td>'
                   f'<td>{bar(sum(marks), len(marks))}</td></tr>')
    out.append('</table>')
    failed = [r for r in rows if not r['passed']]
    if failed:
        out.append('<h3>Failed questions</h3><ol class="failed">')
        for r in failed:
            question = run['cases'].get(r['id'], {}).get('question', r['id'])
            why = '; '.join(n for n, _ in failed_checks(r))
            out.append(f'<li><b>{esc(question)}</b> — {esc(why)}</li>')
        out.append('</ol>')
    out.append('<h3>Every question</h3>')
    out += [case_card(run, r) for r in rows]
    return ''.join(out) + '</section>'


def build(runs):
    first = runs[0]['meta']
    when = datetime.fromisoformat(first['created']).astimezone().strftime('%d %B %Y, %H:%M')
    total = sum(len(r['rows']) for r in runs)
    passed = sum(sum(x['passed'] for x in r['rows']) for r in runs)
    summary = ''.join(
        f'<tr><td>{esc(r["title"])}</td><td class="num">{sum(x["passed"] for x in r["rows"])}/{len(r["rows"])}</td>'
        f'<td class="num">{100 * sum(x["passed"] for x in r["rows"]) / len(r["rows"]):.0f}%</td>'
        f'<td>{bar(sum(x["passed"] for x in r["rows"]), len(r["rows"]))}</td></tr>' for r in runs)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>RagSale evaluation</title><style>{CSS}</style></head><body>
<h1>RagSale agent evaluation</h1>
<p class="meta">Answered {esc(when)} · answer model {esc(first.get('qwen_model'))} ·
judge {esc(first.get('judge') or 'none (rule checks only)')}</p>
<table><tr><th>Test set</th><th class="num">Passed</th><th class="num">%</th><th></th></tr>{summary}
<tr><td><b>All</b></td><td class="num"><b>{passed}/{total}</b></td><td class="num"><b>{100 * passed / total:.0f}%</b></td><td></td></tr></table>
<p class="meta">A question passes when every check for its kind passes. The expected answers are a draft:
{esc(first.get('status', ''))}</p>
{''.join(run_section(r) for r in runs)}
</body></html>"""


def to_pdf(page, pdf):
    browser = next((shutil.which(b) for b in ('microsoft-edge', 'chromium', 'chromium-browser', 'google-chrome')
                    if shutil.which(b)), None)
    if not browser:
        return False
    with tempfile.TemporaryDirectory() as profile:  # Its own profile, so an open browser window is not touched.
        subprocess.run([browser, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={profile}',
                        f'--print-to-pdf={pdf}', page.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    return pdf.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path, help='ragas_eval output folders')
    parser.add_argument('--output', type=Path, help='File name without extension (default output/eval-print/<date>)')
    parser.add_argument('--no-pdf', action='store_true')
    args = parser.parse_args()
    runs = [load_run(folder) for folder in args.runs]
    output = args.output or ROOT / 'output' / 'eval-print' / datetime.now().strftime('%Y-%m-%d_%H%M')
    output.parent.mkdir(parents=True, exist_ok=True)
    page = output.with_suffix('.html')
    page.write_text(build(runs))
    print(page)
    if not args.no_pdf and to_pdf(page, output.with_suffix('.pdf')):
        print(output.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
