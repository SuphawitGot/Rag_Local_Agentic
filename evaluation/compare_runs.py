"""Compare two finished evaluation runs question by question, by sentence (no case IDs).

    uv run python -m evaluation.compare_runs output/<before>/normal output/<after>/normal evaluation/cases/agent_cases.json

Prints every case that fails in the second run or changed between runs, with the checks that
failed, then the pass counts and median seconds of both runs. Read-only.
"""
import argparse
import json
import statistics
from pathlib import Path


def rows(folder):
    return {r['id']: r for r in json.loads((Path(folder) / 'results.json').read_text())['rows']}


def question(case):
    return ' → '.join(case.get('turns', []) + [case.get('question', case['id'])])


def failed_checks(row):
    return ' | '.join(f"{name}: {v['reason']}" for name, v in row['rules'].items() if v.get('value') == 'fail')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('cases', type=Path)
    args = parser.parse_args()
    before, after = rows(args.before), rows(args.after)
    cases = {c['id']: c for c in json.loads(args.cases.read_text())['cases']}
    for case_id, now in after.items():
        was = before.get(case_id)
        old = '-' if was is None else ('PASS' if was['passed'] else 'fail')
        new = 'PASS' if now['passed'] else 'fail'
        tag = ('  <-- new case' if was is None else '  <-- better' if (old, new) == ('fail', 'PASS')
               else '  <-- WORSE' if (old, new) == ('PASS', 'fail') else '')
        if new == 'fail' or tag:
            print(f'{old} -> {new}  {question(cases.get(case_id, {"id": case_id}))}{tag}')
            if new == 'fail':
                print('      ' + failed_checks(now))
    for name, run in (('before', before), ('after', after)):
        values = list(run.values())
        print(f"{name}: {sum(r['passed'] for r in values)}/{len(values)} passed, "
              f"median {statistics.median(r['seconds'] for r in values):.1f}s")


if __name__ == '__main__':
    main()
