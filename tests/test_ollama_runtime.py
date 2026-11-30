import io
import json
import unittest
from unittest.mock import patch

from ragsale.rag.answering import generate_answer
from ragsale.rag.project_chat import assess_projects
from ragsale.rag.reranking import rerank


class SharedRunnerTests(unittest.TestCase):
    def test_scope_preparation_rerank_and_answer_use_one_runner_configuration(self):
        evidence = [dict(id=str(i), text=f'Original camera evidence {i}',
                         metadata={'document_id': 'doc', 'filename': 'report.pdf', 'page': i + 1})
                    for i in range(4)]
        project = dict(project_id='project', project_name='Test project',
                       documents=[{'filename': 'report.pdf'}], matches=evidence[:2])
        messages = [
            {'message': {'content': json.dumps({'relevant_project_ids': ['project'],
              'explicit_project_ids': ['project'], 'comparison_requested': False, 'decision': 'answer'})}},
            {'done': True},
            {'message': {'content': '{"ranked_ids":[1,2]}'}},
            {'message': {'content': '{"answer":"Camera [1]","citations":[1],"insufficient_evidence":false}'}},
        ]
        with patch('urllib.request.urlopen', side_effect=[io.BytesIO(json.dumps(m).encode()) for m in messages]) as call:
            assess_projects('Which camera?', [project])
            selected = rerank('Which camera?', evidence, 2, evidence[:2])
            generate_answer('Which camera?', selected)
        payloads = [json.loads(c.args[0].data) for c in call.call_args_list]
        self.assertEqual(len(payloads), 4)
        configurations = {(p['model'], p['keep_alive'], p['options']['num_ctx']) for p in payloads}
        self.assertEqual(len(configurations), 1)
        # Keep the original scope capacity and all evidence; don't gain speed by truncation.
        self.assertGreaterEqual(payloads[0]['options']['num_ctx'], 16384)
        for item in evidence:
            self.assertIn(item['text'], payloads[2]['messages'][1]['content'])
        self.assertFalse(payloads[0]['think'])
        self.assertFalse(payloads[2]['think'])
        self.assertFalse(payloads[3]['think'])
