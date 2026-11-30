"""Rule audit: switch each rule off and re-ask only the questions it fired on.

    uv run python -m evaluation.rule_audit output/audit-record --output output/audit-off
    uv run python -m evaluation.rule_audit output/audit-record --rules word_rule item_word

`output/audit-record/{normal,hard,conv}` is a full ragas_eval run with every rule on: each answer lists
`agent_coverage.rules_fired`. A rule can only change the questions it fired on (also in an earlier
turn of a conversation), so for each rule only those cases are asked again with RAGSALE_RULES_OFF=<rule>,
and their pass/fail is compared with the recording. Prints and saves `summary.md`:
  - worse: a case passing with the rule fails without it -> the rule protects something; keep it.
  - same:  nothing changes without it -> a candidate for deletion (check the answers first).
  - never fired: no eval case exercises the rule; write one before deciding.
One rule at a time, one heavy job at a time.
"""
import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = {'normal': 'agent_cases.json', 'hard': 'agent_cases_hard.json', 'conv': 'conversation_cases.json'}


def fired_cases(record):
    """{rule: {set: [case ids]}} from a recording run."""
    found = defaultdict(lambda: defaultdict(list))
    for name in SETS:
        answers = json.loads((record / name / 'answers.json').read_text())['answers']
        for answer in answers:
            results = [t.get('result') for t in answer.get('turns', [])] + [answer.get('result')]
            for result in results:
                for rule in ((result or {}).get('agent_coverage') or {}).get('rules_fired', []):
                    if answer['id'] not in found[rule][name]:
                        found[rule][name].append(answer['id'])
    return found


def passed(folder):
    return {r['id']: r['passed'] for r in json.loads((folder / 'results.json').read_text())['rows']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('record', type=Path, help='Full run with every rule on (normal/, hard/, conv/)')
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'audit-off')
    parser.add_argument('--rules', nargs='*', help='Only these rules (default: every rule that fired)')
    args = parser.parse_args()
    found = fired_cases(args.record)
    questions = {name: {c['id']: c for c in json.loads((ROOT / 'evaluation' / 'cases' / f).read_text())['cases']}
                 for name, f in SETS.items()}
    lines = ['# Rule audit', '', f'Recording: `{args.record}`. Each rule switched off alone; only the cases it '
             'fired on are asked again.', '', '| Rule | Cases | Worse without it | Better without it |', '|---|---|---|---|']
    for rule in args.rules or sorted(found, key=lambda r: -sum(len(v) for v in found[r].values())):
        worse, better, total = [], [], 0
        for name, ids in found.get(rule, {}).items():
            if not ids:
                continue
            total += len(ids)
            out = args.output / rule / name
            env = {**os.environ, 'RAGSALE_RULES_OFF': rule}
            subprocess.run(['uv', 'run', 'python', '-m', 'evaluation.ragas_eval', '--no-judge',
                            '--cases', str(ROOT / 'evaluation' / 'cases' / SETS[name]), '--ids', *ids,
                            '--output', str(out)], cwd=ROOT, env=env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            before, after = passed(args.record / name), passed(out)
            for case_id in ids:
                question = questions[name][case_id]['question']
                if before.get(case_id) and not after.get(case_id):
                    worse.append(question)
                elif not before.get(case_id) and after.get(case_id):
                    better.append(question)
        line = f"| {rule} | {total} | {'; '.join(worse) or '—'} | {'; '.join(better) or '—'} |"
        print(line, flush=True)
        lines.append(line)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
