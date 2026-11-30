import hashlib
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from ragsale.rag.index_health import check_records


def record(index, text='Camera 5 MP reads the barcode on the label.', **meta):
    metadata = {'document_id': 'd1', 'filename': 'a.pdf', 'page': index + 1, 'chunk_index': index,
                'file_sha256': 'abc', **meta}
    rid = hashlib.sha256(json.dumps([text, metadata], sort_keys=True).encode('utf-8')).hexdigest()
    vector = np.zeros(1024)
    vector[index] = 1.0
    return rid, text, metadata, vector


def records(*rows):
    return tuple(list(column) for column in zip(*rows))


def codes(result):
    return {(i['code'], i['level']) for i in result['issues']}


class CheckRecordsTests(unittest.TestCase):
    def test_clean_document_is_ok(self):
        result = check_records(*records(record(0), record(1)))
        self.assertEqual((result['status'], result['chunks'], result['pages_with_text']), ('ok', 2, 2))

    def test_mostly_ocr_junk_is_a_warning_not_a_failure(self):
        junk = 'Title\n\n[Additional OCR text]\n' + ' '.join(['ร', '«', '—', 'ด', '๒', 'a'] * 20)
        result = check_records(*records(record(0, junk), record(1)))
        self.assertEqual(result['status'], 'warning')
        self.assertIn(('ocr_junk', 'warning'), codes(result))

    def test_broken_chunks_fail(self):
        long_text = 'x' * 1001
        result = check_records(*records(record(0, long_text), record(2), record(3, page=None)))
        self.assertEqual(result['status'], 'fail')
        self.assertTrue({('chunk_too_long', 'fail'), ('chunk_numbering', 'fail'), ('metadata_missing', 'fail')}
                        <= codes(result))

    def test_bad_vectors_fail(self):
        a, b, c, d = record(0), record(1), record(2), record(3)
        b = (*b[:3], np.full(1024, np.nan))
        c = (*c[:3], np.full(1024, 0.5))      # length 16, not 1
        d = (*d[:3], np.zeros(1024))
        result = check_records(*records(a, b, c, d))
        self.assertTrue({('vector_not_finite', 'fail'), ('vector_not_normalized', 'fail'), ('vector_zero', 'fail')}
                        <= codes(result))
        short = check_records(['i'], ['text'], [record(0)[2]], [np.ones(384) / np.sqrt(384)])
        self.assertIn(('vector_shape', 'fail'), codes(short))

    def test_store_problems_and_older_uploads(self):
        a, b = record(0), record(1)
        changed = (a[0], 'edited after storing', a[2], a[3])
        result = check_records(*records(changed, (a[0], *b[1:])))
        self.assertTrue({('duplicate_ids', 'fail'), ('id_content_mismatch', 'warning')} <= codes(result))
        legacy = record(0, file_sha256=None)
        legacy = (hashlib.sha256(json.dumps([legacy[1], {k: v for k, v in legacy[2].items() if v is not None}],
                  sort_keys=True).encode('utf-8')).hexdigest(), legacy[1],
                  {k: v for k, v in legacy[2].items() if v is not None}, legacy[3])
        self.assertEqual(check_records(*records(legacy))['status'], 'info')

    def test_no_records_fail(self):
        self.assertEqual(check_records([], [], [], [])['status'], 'fail')


class HealthCommandTests(unittest.TestCase):
    def collection(self, rows):
        ids, texts, metas, vectors = records(*rows)
        fake = MagicMock()
        fake.get.return_value = {'ids': ids, 'documents': texts, 'metadatas': metas, 'embeddings': vectors}
        fake.count.return_value = len(ids)
        return fake

    def test_read_only_run_reports_each_document(self):
        from evaluation import index_health
        fake = self.collection([record(0), record(1)])
        with patch.object(index_health, 'get_collection', return_value=fake):
            results = index_health.run(skip_gpu=True)
        self.assertEqual(results['d1']['status'], 'ok')
        fake.upsert.assert_not_called()
        fake.delete.assert_not_called()
        self.assertIn('| ok | a.pdf | 2 | 2 |', index_health.markdown(results, True, 'now'))

    def test_count_mismatch_fails(self):
        from evaluation import index_health
        fake = self.collection([record(0)])
        fake.count.return_value = 5
        with patch.object(index_health, 'get_collection', return_value=fake):
            results = index_health.run(skip_gpu=True)
        self.assertEqual(results['(collection)']['status'], 'fail')

    def test_gpu_checks_compare_reembedding_and_search(self):
        from evaluation import index_health
        rows = [record(0), record(1)]
        groups = {'d1': records(*rows)}
        model = MagicMock()
        drifted = np.zeros(1024)
        drifted[5] = 1.0                      # Re-embeds somewhere else entirely.
        model.encode_document.return_value = np.stack([rows[0][3], drifted])
        model.encode_query.return_value = np.ones(1024)
        fake = MagicMock()
        fake.query.return_value = {'ids': [['other']], 'metadatas': [[{'document_id': 'd9'}]]}
        with patch('ragsale.rag.embedding.load_embedding_model', return_value=model):
            found = index_health.gpu_checks(groups, fake)
        got = {(i['code'], i['level']) for i in found['d1']}
        self.assertIn(('reembed_mismatch', 'fail'), got)
        self.assertIn(('retrieval_miss', 'warning'), got)


if __name__ == '__main__':
    unittest.main()
