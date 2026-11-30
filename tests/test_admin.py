import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ragsale import admin
from ragsale.api import documents
from ragsale.api.main import app
from ragsale.rag import exact_search, ingest_queue, projects, trash, vector_store


class TempData(unittest.IsolatedAsyncioTestCase):
    """data/, uploads/ and a small real Chroma database, all in a temporary folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.uploads = root / 'uploads'
        self.uploads.mkdir()
        for target, name, value in [(projects, 'PROJECT_DB', root / 'data' / 'projects.sqlite3'),
                                    (vector_store, 'DB_PATH', root / 'chroma_db'),
                                    (ingest_queue, 'JOB_DB', root / 'data' / 'jobs.sqlite3'),
                                    (documents, 'UPLOAD_DIR', self.uploads)]:
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        (root / 'data').mkdir()
        self.addCleanup(admin._sessions.clear)
        self.addCleanup(admin._failures.clear)
        exact_search.forget_pages()
        self.addCleanup(exact_search.forget_pages)

    def add_file(self, document_id, filename, content=b'%PDF-1.4 one'):
        from ragsale.rag.document_files import file_sha256
        (self.uploads / f'{document_id}.pdf').write_bytes(content)
        vector_store.get_collection().upsert(
            ids=[f'{document_id}-0', f'{document_id}-1'], embeddings=[[1.0, 0, 0], [0, 1.0, 0]],
            documents=['Price 560,000 B', 'Camera: BASLER'],
            metadatas=[{'document_id': document_id, 'filename': filename, 'page': p, 'chunk_index': 0,
                        'file_sha256': file_sha256(content)} for p in (1, 2)])

    async def call(self, method, url, **kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            if getattr(self, 'cookie', None):
                client.cookies.set('ragsale_admin', self.cookie, path='/api')
            return await client.request(method, url, **kwargs)

    async def log_in(self, password='correct horse'):
        response = await self.call('POST', '/api/admin/login', json={'password': password})
        self.cookie = response.cookies.get('ragsale_admin')
        return response


class LoginTests(TempData):
    async def test_no_password_yet_says_how_to_set_one(self):
        response = await self.log_in()
        self.assertEqual(response.status_code, 409)
        self.assertIn('--set-password', response.json()['detail'])

    async def test_login_session_and_logout(self):
        admin.set_password('correct horse')
        self.assertEqual((await self.log_in('wrong')).status_code, 401)
        self.assertEqual((await self.log_in()).status_code, 200)
        self.assertEqual((await self.call('GET', '/api/admin/session')).json(), {'logged_in': True, 'password_set': True})
        self.assertEqual((await self.call('GET', '/api/admin/files')).status_code, 200)
        await self.call('POST', '/api/admin/logout')
        self.assertEqual((await self.call('GET', '/api/admin/files')).status_code, 401)

    async def test_the_password_is_stored_hashed_and_has_a_minimum_length(self):
        with self.assertRaises(ValueError):
            admin.set_password('x' * (admin.MIN_LENGTH - 1))
        admin.set_password('correct horse')
        self.assertNotIn('correct horse', admin.password_file().read_text())

    async def test_repeated_wrong_passwords_lock_that_address(self):
        admin.set_password('correct horse')
        for _ in range(admin.MAX_FAILURES):
            self.assertEqual((await self.log_in('wrong')).status_code, 401)
        self.assertEqual((await self.log_in()).status_code, 429)  # Even the right one, for a while.

    async def test_changes_for_everybody_need_the_login(self):
        for method, url, body in [('GET', '/api/admin/files', None), ('DELETE', '/api/admin/files/d1', None),
                                  ('GET', '/api/admin/removed', None), ('POST', '/api/admin/removed/d1/restore', None),
                                  ('GET', '/api/admin/status', None), ('GET', '/api/feedback', None),
                                  ('PUT', '/api/documents/d1/kind', {'kind': 'reference'}),
                                  ('POST', '/api/projects/group', {'document_ids': ['d1'], 'project_name': 'X'}),
                                  ('PUT', '/api/projects/p1/name', {'project_name': 'X'}),
                                  ('DELETE', '/api/documents/d1/project', None)]:
            response = await self.call(method, url, json=body)
            self.assertEqual(response.status_code, 401, f'{method} {url}')


class TrashTests(TempData):
    async def asyncSetUp(self):
        admin.set_password('correct horse')
        await self.log_in()
        self.add_file('d1', 'Tray Checker.pdf')
        self.add_file('d2', 'ACME.pdf', b'%PDF-1.4 two')

    async def test_remove_takes_the_file_out_and_restore_brings_it_back_exactly(self):
        before = vector_store.get_collection().get(where={'document_id': 'd1'}, include=['documents', 'embeddings'])
        removed = await self.call('DELETE', '/api/admin/files/d1')
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertEqual([d['document_id'] for d in vector_store.list_documents()], ['d2'])
        self.assertFalse((self.uploads / 'd1.pdf').exists())
        self.assertEqual(exact_search.find_text('BASLER', projects.list_projects()).keys(),
                         {p['project_id'] for p in projects.list_projects()})  # Only d2 now.
        listed = (await self.call('GET', '/api/admin/removed')).json()
        self.assertEqual([(r['filename'], r['days_left']) for r in listed], [('Tray Checker.pdf', 30)])
        self.assertEqual((await self.call('POST', '/api/admin/removed/d1/restore')).status_code, 200)
        after = vector_store.get_collection().get(where={'document_id': 'd1'}, include=['documents', 'embeddings'])
        self.assertEqual(sorted(after['documents']), sorted(before['documents']))
        self.assertEqual(sorted(map(tuple, after['embeddings'].tolist())), sorted(map(tuple, before['embeddings'].tolist())))
        self.assertTrue((self.uploads / 'd1.pdf').exists())
        self.assertEqual((await self.call('GET', '/api/admin/removed')).json(), [])

    async def test_restore_refuses_a_file_uploaded_again_meanwhile(self):
        await self.call('DELETE', '/api/admin/files/d1')
        self.add_file('d3', 'Tray Checker (again).pdf')  # The same bytes as d1.
        response = await self.call('POST', '/api/admin/removed/d1/restore')
        self.assertEqual(response.status_code, 409)
        self.assertIn('uploaded again as Tray Checker (again).pdf', response.json()['detail'])

    async def test_a_file_still_being_read_is_not_removed(self):
        with patch.object(trash.ingest_queue, 'jobs', return_value=[{'document_id': 'd1', 'status': 'processing'}]):
            response = await self.call('DELETE', '/api/admin/files/d1')
        self.assertEqual(response.status_code, 409)
        self.assertEqual(len(vector_store.list_documents()), 2)

    async def test_after_30_days_a_removed_file_is_deleted_for_good(self):
        await self.call('DELETE', '/api/admin/files/d1')
        self.assertEqual(trash.purge(time.time() + 29 * 86400), [])
        self.assertEqual(trash.purge(time.time() + 31 * 86400), ['Tray Checker.pdf'])
        self.assertEqual(trash.removed_files(), [])
        self.assertEqual((await self.call('POST', '/api/admin/removed/d1/restore')).status_code, 404)

    async def test_status_and_files_for_the_admin_page(self):
        with patch('ragsale.api.admin.deploy_check.check', return_value=[]):
            status = (await self.call('GET', '/api/admin/status')).json()
        self.assertEqual((status['projects'], status['files'], status['removed_files']), (2, 2, 0))
        files = (await self.call('GET', '/api/admin/files')).json()
        self.assertEqual({(f['filename'], f['chunks'], f['kind']) for f in files},
                         {('Tray Checker.pdf', 2, 'project'), ('ACME.pdf', 2, 'project')})


if __name__ == '__main__':
    unittest.main()
