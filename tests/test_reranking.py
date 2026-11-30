import io
import json
import unittest
from unittest.mock import patch

from ragsale.rag.reranking import rerank


class RerankingTests(unittest.TestCase):
    def setUp(self):
        preload = patch('ragsale.rag.reranking._preload_model')
        self.preload = preload.start()
        self.addCleanup(preload.stop)
        self.matches = [dict(id=str(i), text=f'Evidence {i}',
                             metadata={'page': i, 'document_id': 'chosen'}, distance=.1*i)
                        for i in range(1, 5)]

    def response(self, ids):
        return io.BytesIO(json.dumps({'message': {'content': json.dumps({'ranked_ids': ids})}}).encode())

    def test_semantic_selection_preserves_one_hybrid_result(self):
        with patch('ragsale.rag.reranking.request.urlopen', return_value=self.response([4, 2])) as call:
            result = rerank('คำถาม', self.matches, 2, self.matches[:2])
        self.assertIs(result[0], self.matches[3])
        self.assertIs(result[1], self.matches[0])
        payload = json.loads(call.call_args.args[0].data)
        self.assertIn('Evidence 4', payload['messages'][1]['content'])
        self.assertNotIn('expected_pages', payload['messages'][1]['content'])

    def test_bad_ids_or_missing_results_fall_back_without_losing_evidence(self):
        for ids in [[1, 1], [1, 99], [1], [True, 2], ['1', 2]]:
            with self.subTest(ids=ids), patch('ragsale.rag.reranking.request.urlopen', return_value=self.response(ids)):
                self.assertEqual(rerank('q', self.matches, 2, self.matches[:2]), self.matches[:2])

    def test_timeout_falls_back(self):
        with patch('ragsale.rag.reranking.request.urlopen', side_effect=TimeoutError) as call, self.assertLogs('ragsale.rag.reranking', level='WARNING') as logs:
            self.assertEqual(rerank('q', self.matches, 2, self.matches[:2]), self.matches[:2])
        call.assert_called_once()
        self.assertIn('phase=ranking error=TimeoutError', logs.output[0])
        self.assertIn('candidates=4', logs.output[0])

    def test_preparation_timeout_does_not_submit_ranking_request(self):
        self.preload.side_effect = TimeoutError('timed out')
        with patch('ragsale.rag.reranking.request.urlopen') as call, self.assertLogs('ragsale.rag.reranking', level='WARNING') as logs:
            self.assertEqual(rerank('q', self.matches, 2, self.matches[:2]), self.matches[:2])
        call.assert_not_called()
        self.assertIn('phase=model preparation', logs.output[0])

    def test_configuration_controls_separate_waits_and_retention(self):
        with patch.dict('os.environ', {'OLLAMA_LOAD_TIMEOUT_SECONDS': '150', 'RERANK_TIMEOUT_SECONDS': '45', 'OLLAMA_KEEP_ALIVE': '20m'}), patch('ragsale.rag.reranking.request.urlopen', return_value=self.response([4, 2])) as call:
            rerank('q', self.matches, 2, self.matches[:2])
        self.assertEqual(self.preload.call_args.args[2], 150)
        self.assertEqual(call.call_args.kwargs['timeout'], 45)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['keep_alive'], '20m')
        supplied = json.loads(payload['messages'][1]['content'])['candidates']
        self.assertEqual([c['text'] for c in supplied], [m['text'] for m in self.matches])

    def test_invalid_timeout_does_not_send_request(self):
        for value in ('nan', 'inf', '0', '-1', '601', 'bad'):
            with self.subTest(value=value), patch.dict('os.environ', {'RERANK_TIMEOUT_SECONDS': value}), patch('ragsale.rag.reranking.request.urlopen') as call, self.assertLogs('ragsale.rag.reranking', level='WARNING'):
                self.assertEqual(rerank('q', self.matches, 2, self.matches[:2]), self.matches[:2])
                call.assert_not_called()
        self.preload.assert_not_called()

    def test_small_pool_does_not_call_model(self):
        with patch('ragsale.rag.reranking.request.urlopen') as call:
            self.assertEqual(rerank('q', self.matches, 4, self.matches), self.matches)
        call.assert_not_called()
        self.preload.assert_not_called()


class PreparationTests(unittest.TestCase):
    def test_preparation_precedes_ranking_with_matching_model_and_context(self):
        matches = [dict(id=str(i), text=f'Original evidence {i}', metadata={}) for i in range(4)]
        responses = [io.BytesIO(b'{"done":true,"done_reason":"load"}'),
                     io.BytesIO(b'{"message":{"content":"{\\"ranked_ids\\":[4,2]}"}}')]
        with patch.dict('os.environ', {'OLLAMA_LOAD_TIMEOUT_SECONDS': '180', 'RERANK_TIMEOUT_SECONDS': '90'}), patch('ragsale.rag.reranking.request.urlopen', side_effect=responses) as call:
            result = rerank('q', matches, 2, matches[:2])
        self.assertEqual(result, [matches[3], matches[0]])
        self.assertEqual(call.call_count, 2)
        warm, rank = [json.loads(c.args[0].data) for c in call.call_args_list]
        self.assertEqual(warm['messages'], [])
        self.assertEqual(warm['model'], rank['model'])
        self.assertEqual(warm['keep_alive'], rank['keep_alive'])
        self.assertEqual(warm['options']['num_ctx'], rank['options']['num_ctx'])
        self.assertEqual([c.kwargs['timeout'] for c in call.call_args_list], [180, 90])

    def test_bad_preparation_response_preserves_fallback(self):
        matches = [dict(id=str(i), text='evidence', metadata={}) for i in range(3)]
        for body in (b'{}', b'{"done":false}', b'{"error":"load failed"}', b'[]'):
            with self.subTest(body=body), patch('ragsale.rag.reranking.request.urlopen', return_value=io.BytesIO(body)) as call, self.assertLogs('ragsale.rag.reranking', level='WARNING'):
                self.assertEqual(rerank('q', matches, 1, matches[:1]), matches[:1])
                call.assert_called_once()


class CandidatePoolTests(unittest.TestCase):
    def test_late_dense_hit_is_available_before_final_selection(self):
        import numpy as np
        from unittest.mock import Mock
        from ragsale.rag.retrieval import retrieve
        records = [dict(id=str(i), text=f'Evidence {i}', metadata={'document_id': 'chosen', 'page': i}) for i in range(12)]
        c = Mock()
        c.get.return_value = {'ids': [r['id'] for r in records], 'documents': [r['text'] for r in records], 'metadatas': [r['metadata'] for r in records]}
        c.query.return_value = {key: [value] for key, value in {**c.get.return_value, 'distances': [.1]*12}.items()}
        def select(question, pool, top_k, fallback):
            self.assertEqual(len(pool), 12)
            self.assertEqual([r['id'] for r in fallback], ['0', '1', '2'])
            return [pool[10], pool[0], pool[1]]
        with patch('ragsale.rag.retrieval.get_collection', return_value=c), patch('ragsale.rag.retrieval.keyword_rank', return_value=[]), patch('ragsale.rag.retrieval.rerank', side_effect=select):
            result = retrieve('q', 3, ['chosen'], query_vector=np.array([1., 0.]), use_reranker=True)
        self.assertEqual(result[0]['id'], '10')
        self.assertEqual(c.query.call_args.kwargs['where'], {'document_id': {'$in': ['chosen']}})
