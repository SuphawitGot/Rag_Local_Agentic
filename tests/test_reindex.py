import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from ragsale import reindex
from ragsale.rag import vector_store
from ragsale.rag.ocr import OCR_VERSION


class ReindexTests(unittest.TestCase):
    """A small real Chroma DB in a temporary folder; reading and embedding are faked."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        patch.object(vector_store, 'DB_PATH', root / 'chroma').start()
        self.addCleanup(patch.stopall)
        (root / 'uploads').mkdir()
        (root / 'uploads' / 'scan.pdf').write_bytes(b'%PDF')
        self.uploads = root / 'uploads'
        self.collection = vector_store.get_collection()
        old = {'document_id': 'scan', 'filename': 'Scan.pdf', 'file_sha256': 'abc', 'page': 1, 'chunk_index': 0,
               'ocr_attempted': True, 'ocr_version': 'layout-images-v2'}
        self.collection.upsert(ids=['old-1', 'old-2'], documents=['ryvyy น เ Se', 'ร ณะ 9'], embeddings=[[1.0, 0, 0], [0, 1.0, 0]],
                               metadatas=[old, {**old, 'chunk_index': 1}])
        self.collection.upsert(ids=['text-1'], documents=['plain'], embeddings=[[0, 0, 1.0]],
                               metadatas=[{'document_id': 'text', 'filename': 'Text.pdf', 'ocr_attempted': False, 'ocr_version': 'none'}])
        page = Document(page_content='System is ONLINE', metadata={'document_id': 'scan', 'filename': 'Scan.pdf', 'page': 1,
                                                                    'ocr_attempted': True, 'ocr_version': OCR_VERSION})
        patch('ragsale.rag.loader.load_pdf_documents', return_value=[page]).start()
        patch('ragsale.rag.embedding.embed_chunks', side_effect=lambda chunks: [[0.6, 0.8, 0]] * len(chunks)).start()

    def test_only_documents_read_with_an_older_ocr_are_outdated(self):
        self.assertEqual(reindex.outdated(self.collection), ['scan'])

    def test_reindex_replaces_chunks_and_keeps_id_name_and_fingerprint(self):
        self.assertEqual(reindex.reindex_document('scan', self.collection, self.uploads), (2, 1))
        new = self.collection.get(where={'document_id': 'scan'}, include=['documents', 'metadatas'])
        self.assertEqual(new['documents'], ['System is ONLINE'])
        self.assertEqual({k: new['metadatas'][0][k] for k in ('filename', 'file_sha256', 'chunk_index', 'ocr_version')},
                         {'filename': 'Scan.pdf', 'file_sha256': 'abc', 'chunk_index': 0, 'ocr_version': OCR_VERSION})
        self.assertEqual(reindex.outdated(self.collection), [])
        self.assertEqual(self.collection.count(), 2)  # The other document is untouched.

    def test_a_failed_save_puts_the_old_chunks_back(self):
        with patch('ragsale.rag.vector_store.save_chunks', side_effect=RuntimeError('disk full')):
            with self.assertRaisesRegex(RuntimeError, 'disk full'):
                reindex.reindex_document('scan', self.collection, self.uploads)
        self.assertEqual(sorted(self.collection.get(where={'document_id': 'scan'})['ids']), ['old-1', 'old-2'])

    def test_missing_pdf_changes_nothing(self):
        (self.uploads / 'scan.pdf').unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            reindex.reindex_document('scan', self.collection, self.uploads)
        self.assertEqual(self.collection.count(), 3)

    def test_refuses_while_the_backend_runs_and_dry_run_writes_nothing(self):
        with patch.object(reindex, '_backend_running', return_value=True):
            self.assertEqual(reindex.main([]), 1)
        self.assertEqual(reindex.main(['--dry-run']), 0)
        self.assertEqual(sorted(self.collection.get(where={'document_id': 'scan'})['ids']), ['old-1', 'old-2'])
