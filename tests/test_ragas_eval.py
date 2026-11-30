import json
import tempfile
import unittest
from pathlib import Path

from evaluation import ragas_eval


class RagasEvalAnswerTests(unittest.TestCase):
    def test_answers_are_saved_after_each_case_with_the_catalog_and_cases(self):
        cases = [{'id': 'S1', 'question': 'What camera?'}, {'id': 'S2', 'question': 'What lens?'}]
        asked = []

        def fake_run(mode, question, history):
            asked.append((mode, question))
            if question == 'What lens?':
                return {'error': 'Timeout'}, 2.0
            return {'type': 'answer', 'answer': '5MP', 'sources': []}, 1.234

        with tempfile.TemporaryDirectory() as folder:
            data = ragas_eval.answer(cases, ['agent'], ['QVX_Valve Inspection'], Path(folder),
                                     {'qwen_model': 'qwen3:14b'}, run=fake_run)
            saved = json.loads((Path(folder) / 'answers.json').read_text(encoding='utf-8'))
        self.assertEqual(saved, data)
        self.assertEqual(asked, [('agent', 'What camera?'), ('agent', 'What lens?')])
        self.assertEqual(saved['catalog'], ['QVX_Valve Inspection'])
        self.assertEqual(saved['cases'], cases)
        self.assertEqual(saved['qwen_model'], 'qwen3:14b')
        self.assertEqual([(a['id'], a['seconds']) for a in saved['answers']], [('S1', 1.23), ('S2', 2.0)])
        self.assertEqual(saved['answers'][1]['result'], {'error': 'Timeout'})

    def test_a_conversation_asks_earlier_turns_first_and_scores_the_last(self):
        cases = [{'id': 'M1', 'turns': ['ACME cycle time?'], 'question': 'and the lead time?'}]
        seen = []

        def fake_run(mode, question, history):
            seen.append((question, [t['question'] for t in history]))
            return {'type': 'answer', 'answer': question, 'sources': []}, 1.0

        with tempfile.TemporaryDirectory() as folder:
            data = ragas_eval.answer(cases, ['agent'], [], Path(folder), {}, run=fake_run)
        self.assertEqual(seen, [('ACME cycle time?', []), ('and the lead time?', ['ACME cycle time?'])])
        self.assertEqual(len(data['answers']), 1)
        self.assertEqual(data['answers'][0]['result']['answer'], 'and the lead time?')
        self.assertEqual(data['answers'][0]['turns'][0]['question'], 'ACME cycle time?')

    def test_the_last_answer_with_sources_gives_the_projects_sent_along(self):
        def turn(*ids):
            return {'question': 'q', 'result': {'type': 'answer', 'sources': [{'metadata': {'project_id': i}} for i in ids]}}
        clarification = {'question': 'q', 'result': {'type': 'clarification', 'sources': []}}
        self.assertEqual(ragas_eval.previous_project_ids([turn('a', 'b', 'a'), clarification]), ['a', 'b'])
        self.assertEqual(ragas_eval.previous_project_ids([turn('a'), turn('c')]), ['c'])
        self.assertEqual(ragas_eval.previous_project_ids([]), [])

    def test_scoring_runs_in_its_own_ragas_environment(self):
        command = ragas_eval.score_command(Path('output/ragas-eval/run'), 'gemma4-judge', no_judge=False)
        self.assertEqual(command[:3], ['uv', 'run', '--script'])
        self.assertEqual(command[3], str(ragas_eval.SCORER))
        self.assertEqual(command[4:], ['output/ragas-eval/run', '--judge', 'gemma4-judge'])
        self.assertEqual(ragas_eval.score_command(Path('r'), 'j', no_judge=True)[-1], '--no-judge')
        header = ragas_eval.SCORER.read_text(encoding='utf-8').split('# ///')[1]
        self.assertIn('ragas==0.4.3', header)
        self.assertIn('langchain-community<0.4', header)


class CaseFileTests(unittest.TestCase):
    def test_every_case_has_a_reference_answer_for_the_ai_judge(self):
        for name in ('agent_cases.json', 'agent_cases_hard.json', 'conversation_cases.json'):
            data = json.loads((ragas_eval.ROOT / 'evaluation' / 'cases' / name).read_text(encoding='utf-8'))
            for case in data['cases']:
                self.assertTrue(case.get('reference', '').strip(), f"{name} {case['id']}")

    def test_every_conversation_says_what_its_follow_up_means(self):
        data = json.loads((ragas_eval.ROOT / 'evaluation' / 'cases' / 'conversation_cases.json').read_text(encoding='utf-8'))
        for case in data['cases']:
            self.assertTrue(case['turns'] and all(t.strip() for t in case['turns']), case['id'])
            self.assertTrue(case.get('standalone', '').strip(), case['id'])


if __name__ == '__main__':
    unittest.main()
