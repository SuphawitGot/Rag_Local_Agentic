import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ragsale.api.main import app
from ragsale.api import documents
from ragsale.rag import ingest_queue
from ragsale.rag.document_files import file_sha256

PDF = b'%PDF-1.4 tray checker'
SHA = file_sha256(PDF)


class UploadHelper(unittest.IsolatedAsyncioTestCase):
    """Uploads go to a temporary folder and job database; no worker runs during tests."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        patch.object(documents, 'UPLOAD_DIR', self.root).start()
        patch.object(ingest_queue, 'JOB_DB', self.root / 'jobs.sqlite3').start()
        patch.object(documents, 'free_gb', return_value=100.0).start()
        self.addCleanup(patch.stopall)

    async def upload(self, existing=(), name='Tray Checker.pdf', content=PDF):
        with patch.object(documents, 'stored_documents', return_value=list(existing)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                return await client.post('/api/documents/upload', files={'file': (name, content, 'application/pdf')})

    async def get(self, url):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            return await client.get(url)

    def saved(self):
        return sorted(p.name for p in self.root.iterdir() if p.suffix == '.pdf')


class UploadTests(UploadHelper):
    async def test_upload_saves_queues_and_returns_at_once(self):
        response = await self.upload(name='../../sales.pdf', content=b'%PDF-1.4\nfixture')
        self.assertEqual(response.status_code, 202, response.text)
        data = response.json()
        self.assertEqual((data['filename'], data['status']), ('sales.pdf', 'queued'))
        self.assertEqual((self.root / (data['document_id'] + '.pdf')).read_bytes(), b'%PDF-1.4\nfixture')
        job, = ingest_queue.jobs()
        self.assertEqual((job['document_id'], job['status'], job['queue_position']), (data['document_id'], 'queued', 1))

    async def test_validation(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            for name, body, expected in [('x.txt', b'hello', 415), ('x.pdf', b'hello', 415), ('x.pdf', b'', 400)]:
                response = await client.post('/api/documents/upload', files={'file': (name, body)})
                self.assertEqual(response.status_code, expected)
            with patch.object(documents, 'MAX_UPLOAD_BYTES', 5):
                response = await client.post('/api/documents/upload', files={'file': ('x.pdf', PDF)})
                self.assertEqual(response.status_code, 413)
            self.assertEqual((await client.post('/api/documents/upload')).status_code, 422)
        self.assertEqual(self.saved(), [])
        self.assertEqual(ingest_queue.jobs(), [])


class RepeatedUploadTests(UploadHelper):
    async def test_identical_file_is_skipped_even_under_another_name(self):
        existing = [{'document_id': 'old', 'filename': 'Tray Checker.pdf', 'sha256': SHA}]
        response = await self.upload(existing, name='copy of tray checker.pdf')
        self.assertEqual(response.status_code, 200)
        self.assertEqual((response.json()['status'], response.json()['document_id']), ('duplicate', 'old'))
        self.assertEqual(self.saved(), [])  # Nothing saved or queued.
        self.assertEqual(ingest_queue.jobs(), [])

    async def test_a_second_copy_while_the_first_is_still_queued_is_a_duplicate(self):
        first = (await self.upload()).json()
        second = await self.upload(name='again.pdf')
        self.assertEqual((second.status_code, second.json()['status']), (200, 'duplicate'))
        self.assertEqual(second.json()['document_id'], first['document_id'])
        self.assertEqual(len(self.saved()), 1)

    async def test_same_name_new_content_keeps_both_files(self):
        # Two customers' "Test Report.pdf" can be unrelated: nothing is replaced or deleted.
        existing = [{'document_id': 'old', 'filename': 'tray checker.PDF', 'sha256': 'different'},
                    {'document_id': 'other', 'filename': 'brass rod.pdf', 'sha256': 'x'}]
        data = (await self.upload(existing)).json()
        self.assertEqual((data['status'], data['same_name_document_ids']), ('queued', ['old']))
        self.assertEqual(ingest_queue.jobs()[0]['sha256'], SHA)  # Fingerprint goes to indexing.


class JobsEndpointTests(UploadHelper):
    async def test_progress_by_id(self):
        first = (await self.upload()).json()['document_id']
        second = (await self.upload(name='b.pdf', content=b'%PDF-1.4 other')).json()['document_id']
        jobs = (await self.get(f'/api/documents/jobs?ids={second},{first}')).json()
        self.assertEqual({j['document_id']: j['queue_position'] for j in jobs}, {first: 1, second: 2})
        self.assertEqual(len((await self.get('/api/documents/jobs')).json()), 2)
        self.assertEqual((await self.get('/api/documents/jobs?ids=unknown')).json(), [])

class FullDiskTests(UploadHelper):
    async def test_a_full_disk_refuses_the_upload_and_says_why(self):
        with patch.object(documents, 'free_gb', return_value=3.0):
            response = await self.upload()
        self.assertEqual(response.status_code, 507)
        self.assertIn('disk is almost full', response.json()['detail'])
        self.assertEqual((self.saved(), ingest_queue.jobs()), ([], []))


class LimitTests(UploadHelper):
    async def test_limits_endpoint_and_size_message(self):
        limits = (await self.get('/api/documents/limits')).json()
        self.assertEqual(limits, {'max_bytes': 200 * 1024 * 1024, 'max_pages': 1000})
        with patch.object(documents, 'MAX_UPLOAD_BYTES', 2 * 1024 * 1024):
            response = await self.upload(content=b'%PDF-' + b'x' * (2 * 1024 * 1024))
        self.assertEqual((response.status_code, response.json()['detail']), (413, 'PDF must be 2 MiB or smaller.'))
