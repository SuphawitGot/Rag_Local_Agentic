import unittest
from unittest.mock import AsyncMock, patch

import httpx

from ragsale.api.main import app
from ragsale.rag.vector_store import list_documents


class DocumentListTests(unittest.TestCase):
    def test_groups_by_id_and_skips_legacy_metadata(self):
        with patch('ragsale.rag.vector_store.get_collection') as get_collection:
            collection = get_collection.return_value
            collection.get.return_value = {'metadatas': [
                {'document_id': 'b', 'filename': 'valve.pdf', 'page': 1},
                {'document_id': 'b', 'filename': 'valve.pdf', 'page': 2},
                {'document_id': 'a', 'filename': 'valve.pdf'},
                {'document_id': 'c', 'filename': 'Nexo.pdf'},
                {'source': 'legacy dataset'}, None,
                {'document_id': ' ', 'filename': 'bad.pdf'},
            ]}
            self.assertEqual(list_documents(), [
                {'document_id': 'c', 'filename': 'Nexo.pdf'},
                {'document_id': 'a', 'filename': 'valve.pdf'},
                {'document_id': 'b', 'filename': 'valve.pdf'},
            ])
            collection.get.assert_called_once_with(include=['metadatas'])

    def test_empty_and_conflicting_metadata(self):
        with patch('ragsale.rag.vector_store.get_collection') as get_collection:
            collection = get_collection.return_value
            collection.get.return_value = {'metadatas': []}
            self.assertEqual(list_documents(), [])
            collection.get.return_value = {'metadatas': [
                {'document_id': 'a', 'filename': 'one.pdf'},
                {'document_id': 'a', 'filename': 'two.pdf'},
            ]}
            with self.assertRaises(ValueError):
                list_documents()


class DocumentListAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_endpoint_and_database_failure(self):
        documents = [{'document_id': 'a', 'filename': 'valve.pdf'}]
        with patch('ragsale.api.documents.run_in_threadpool',
                   new=AsyncMock(return_value=documents)) as worker:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://test'
            ) as client:
                response = await client.get('/api/documents')
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), documents)
                worker.return_value = []
                self.assertEqual((await client.get('/api/documents')).json(), [])
                worker.side_effect = RuntimeError('private database path')
                with self.assertLogs('ragsale.api.documents', level='ERROR'):
                    response = await client.get('/api/documents')
                self.assertEqual(response.status_code, 503)
                self.assertNotIn('private database path', response.text)


class DocumentFileAPITests(unittest.IsolatedAsyncioTestCase):
    """A source link opens the original PDF (GET /api/documents/{id}/file)."""

    async def asyncSetUp(self):
        import tempfile
        from pathlib import Path
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.upload_dir = Path(folder.name)
        self.document_id = 'a' * 32
        (self.upload_dir / f'{self.document_id}.pdf').write_bytes(b'%PDF-1.4 test')
        patch('ragsale.api.documents.UPLOAD_DIR', self.upload_dir).start()
        self.filename = patch('ragsale.api.documents._indexed_filename', return_value='ใบเสนอราคา ACME.pdf').start()
        self.addCleanup(patch.stopall)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test')
        self.addAsyncCleanup(self.client.aclose)

    async def test_opens_the_saved_pdf_in_the_browser(self):
        response = await self.client.get(f'/api/documents/{self.document_id}/file')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b'%PDF-1.4 test')
        self.assertEqual(response.headers['content-type'], 'application/pdf')
        self.assertTrue(response.headers['content-disposition'].startswith('inline;'))  # Shown, not downloaded.
        self.assertIn("filename*=utf-8''", response.headers['content-disposition'])  # Thai name kept.

    async def test_unknown_or_unsafe_ids_are_not_found(self):
        for document_id in ['b' * 32, 'A' * 32, '..%2F..%2Fpyproject.toml', 'abc']:
            response = await self.client.get(f'/api/documents/{document_id}/file')
            self.assertEqual(response.status_code, 404, document_id)
        self.filename.return_value = None  # The file is saved but no longer indexed (deleted).
        response = await self.client.get(f'/api/documents/{self.document_id}/file')
        self.assertEqual(response.status_code, 404)
