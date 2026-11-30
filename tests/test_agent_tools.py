import json
import tempfile
import unittest
from unittest.mock import patch

import chromadb
import numpy as np

from ragsale.rag.agent_tools import execute_tool, tool_definitions

PROJECTS = [
    {'project_id': 'p1', 'project_name': 'Cars',
     'documents': [{'document_id': 'd1', 'filename': 'cars.pdf'}]},
    {'project_id': 'p2', 'project_name': 'People',
     'documents': [{'document_id': 'd2', 'filename': 'people.pdf'}]},
]


def candidates(query, projects, top_k, use_reranker=False):
    return [{**p, 'matches': [{'id': 'chunk-' + p['project_id'], 'text': 'Camera A evidence',
            'metadata': {'document_id': p['documents'][0]['document_id'], 'page': 9}}]}
            for p in projects]


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        self.catalog = patch('ragsale.rag.projects.list_projects', return_value=PROJECTS).start()
        self.retrieval = patch('ragsale.rag.retrieval.retrieve_projects', side_effect=candidates).start()
        self.addCleanup(patch.stopall)

    def test_definitions_are_serializable_and_expose_only_implemented_tools(self):
        tools = json.loads(json.dumps(tool_definitions()))
        self.assertEqual({t['function']['name'] for t in tools},
                         {'search_all_projects', 'search_project', 'compare_projects'})
        for tool in tools:
            self.assertFalse(tool['function']['parameters']['additionalProperties'])

    def test_unknown_and_invalid_arguments_do_not_search(self):
        for name, args in [('generate_report', {}), ('search_project', {'query': 'camera'}),
                           ('search_all_projects', {'query': ' '}),
                           ('search_all_projects', {'query': 'camera', 'limit': 21}),
                           ('search_all_projects', {'query': 'camera', 'top_k': True}),
                           ('search_all_projects', {'query': 'camera', 'delete': True}),
                           ('search_all_projects', '{"query":"camera"}')]:
            with self.subTest(name=name, args=args):
                self.assertFalse(execute_tool(name, args)['ok'])
        self.retrieval.assert_not_called()
        self.catalog.assert_not_called()

    def test_paginated_catalog_has_honest_coverage_and_stable_sources(self):
        one = execute_tool('search_all_projects', {'query': 'กล้อง BASLER', 'limit': 1})
        self.assertEqual(one['coverage']['next_offset'], 1)
        self.assertFalse(one['coverage']['all_catalog_projects_searched_this_call'])
        self.assertFalse(one['coverage']['exhaustive_chunk_search'])
        self.assertEqual(one['evidence_status'], 'unverified_candidates')
        evidence = one['projects'][0]['evidence'][0]
        self.assertEqual((evidence['source_id'], evidence['filename'], evidence['page']),
                         ('chunk-p1', 'cars.pdf', 9))
        two = execute_tool('search_all_projects', {'query': 'กล้อง BASLER', 'offset': 1,
            'limit': 1, 'catalog_version': one['coverage']['catalog_version']})
        self.assertEqual(two['coverage']['searched_project_ids'], ['p2'])
        self.assertIsNone(two['coverage']['next_offset'])
        self.assertFalse(two['coverage']['all_catalog_projects_searched_this_call'])
        self.retrieval.assert_called_with('กล้อง BASLER', [PROJECTS[1]], 3, use_reranker=False)
        json.dumps(two, allow_nan=False)

    def test_pagination_blocks_changed_or_missing_catalog_version(self):
        first = execute_tool('search_all_projects', {'query': 'camera'})
        missing = execute_tool('search_all_projects', {'query': 'camera', 'offset': 1})
        self.assertEqual(missing['error']['code'], 'catalog_version_required')
        self.catalog.return_value = PROJECTS[:1]
        changed = execute_tool('search_all_projects', {'query': 'camera', 'offset': 1,
            'catalog_version': first['coverage']['catalog_version']})
        self.assertEqual(changed['error']['code'], 'catalog_changed')

    def test_large_catalog_can_be_covered_without_skipping_or_repeating_projects(self):
        self.catalog.return_value = [
            {'project_id': f'p{i:03}', 'project_name': f'Project {i}',
             'documents': [{'document_id': f'd{i}', 'filename': f'{i}.pdf'}]}
            for i in range(205)]
        offset, version, visited = 0, None, []
        while offset is not None:
            result = execute_tool('search_all_projects', {'query': 'camera', 'offset': offset,
                'limit': 20, 'catalog_version': version})
            self.assertTrue(result['ok'])
            coverage = result['coverage']
            self.assertLessEqual(coverage['searched_projects'], 20)
            visited.extend(coverage['searched_project_ids'])
            offset, version = coverage['next_offset'], coverage['catalog_version']
        self.assertEqual(visited, [p['project_id'] for p in self.catalog.return_value])

    def test_unknown_project_and_duplicate_comparison_never_widen_scope(self):
        for args in [{'project_ids': ['p1', 'missing'], 'question': 'accuracy'},
                     {'project_ids': ['p1', 'p1'], 'question': 'accuracy'}]:
            self.assertFalse(execute_tool('compare_projects', args)['ok'])
        self.assertFalse(execute_tool('search_project', {'project_id': 'missing', 'query': 'camera'})['ok'])
        self.retrieval.assert_not_called()

    def test_empty_catalog_does_not_load_embedding_model(self):
        self.catalog.return_value = []
        result = execute_tool('search_all_projects', {'query': 'camera'})
        self.assertTrue(result['ok'])
        self.assertEqual(result['projects'], [])
        self.assertIsNone(result['coverage']['next_offset'])
        self.retrieval.assert_not_called()

    def test_comparison_retains_project_with_no_candidates(self):
        rows = candidates('accuracy', PROJECTS, 3)
        rows[1]['matches'] = []
        self.retrieval.side_effect = None
        self.retrieval.return_value = rows
        result = execute_tool('compare_projects', {'project_ids': ['p1', 'p2'], 'question': 'accuracy'})
        self.assertEqual(result['projects'][1]['status'], 'no_candidates')
        self.assertEqual(result['projects'][1]['evidence'], [])
        self.assertEqual(result['projects'][0]['evidence'][0]['document_id'], 'd1')

    def test_retrieval_failure_is_not_reported_as_absence(self):
        self.retrieval.side_effect = RuntimeError('database unavailable')
        with self.assertLogs('ragsale.rag.agent_tools', level='ERROR'):
            result = execute_tool('search_all_projects', {'query': 'camera'})
        self.assertEqual(result['error']['code'], 'retrieval_failed')
        self.assertNotIn('projects', result)

    def test_rejects_evidence_from_another_project(self):
        rows = candidates('camera', PROJECTS[:1], 3)
        rows[0]['matches'][0]['metadata']['document_id'] = 'd2'
        self.retrieval.side_effect = None
        self.retrieval.return_value = rows
        result = execute_tool('search_project', {'project_id': 'p1', 'query': 'camera'})
        self.assertEqual(result['error']['code'], 'invalid_evidence')


class ChromaToolIntegrationTests(unittest.TestCase):
    def test_real_scoped_search_preserves_collection_and_does_not_call_qwen(self):
        with tempfile.TemporaryDirectory() as tmp:
            collection = chromadb.PersistentClient(path=tmp).create_collection(
                'agent_tool_test', embedding_function=None)
            collection.add(ids=['c1', 'c2'], documents=['BASLER camera inspects cars', 'Camera B inspects people'],
                embeddings=[[1., 0.], [0., 1.]], metadatas=[
                    {'document_id': 'd1', 'page': 9}, {'document_id': 'd2', 'page': 3}])
            before = collection.get(include=['documents', 'metadatas', 'embeddings'])
            with patch('ragsale.rag.projects.list_projects', return_value=PROJECTS), \
                 patch('ragsale.rag.retrieval.get_collection', return_value=collection), \
                 patch('ragsale.rag.retrieval.load_embedding_model') as model, \
                 patch('ragsale.rag.retrieval.rerank') as rerank:
                model.return_value.encode_query.return_value = np.array([1., 0.])
                result = execute_tool('search_project', {'project_id': 'p1', 'query': 'BASLER camera'})
                self.assertTrue(result['ok'])
                self.assertEqual([e['chunk_id'] for e in result['projects'][0]['evidence']], ['c1'])
                model.return_value.encode_query.assert_called_once()
                rerank.assert_not_called()
            after = collection.get(include=['documents', 'metadatas', 'embeddings'])
            for key in ('ids', 'documents', 'metadatas'):
                self.assertEqual(before[key], after[key])
            np.testing.assert_array_equal(before['embeddings'], after['embeddings'])
