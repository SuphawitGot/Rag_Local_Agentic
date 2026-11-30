import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ragsale.api.main import app
from ragsale.rag import projects
from ragsale.rag.agent_reports import resolve_projects
from ragsale.rag.project_groups import auto_group, core_name

DOCS = [{'document_id': d, 'filename': f} for d, f in [
    ('acme-1', 'ACME AUTO LABEL INSPECTION-REVISE1.pdf'), ('acme-2', 'ACME proposal rev2.pdf'),
    ('coco', 'Cocopure_Riverside rev1.pdf'), ('nexo', 'Nexo snackpack V1a 2.pdf')]]



def as_admin(test):
    """The admin login (api/admin.py) for a test that calls admin routes."""
    from ragsale.api.admin import require_admin
    app.dependency_overrides[require_admin] = lambda: None
    test.addCleanup(app.dependency_overrides.pop, require_admin, None)

class GroupingTests(unittest.TestCase):
    """A temporary project database over four indexed files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patch.object(projects, 'PROJECT_DB', Path(self.tmp.name) / 'projects.sqlite3').start()
        self.docs = patch.object(projects, 'list_documents', return_value=list(DOCS)).start()
        self.addCleanup(patch.stopall)

    def names(self):
        return {p['project_name']: sorted(d['document_id'] for d in p['documents']) for p in projects.list_projects()}

    def test_group_puts_files_in_one_project_and_a_name_in_any_case_joins_it(self):
        projects.group_documents(['acme-1'], ' ACME  label ')
        joined = projects.group_documents(['acme-2'], 'acme LABEL')
        self.assertEqual(joined['project_name'], 'ACME label')  # The first spelling is kept.
        self.assertEqual(self.names()['ACME label'], ['acme-1', 'acme-2'])

    def test_admin_corrections_ungroup_and_rename(self):
        grouped = projects.group_documents(['acme-1', 'acme-2'], 'ACME')
        renamed = projects.rename_project(grouped['project_id'], 'ACME line')
        self.assertEqual(self.names()['ACME line'], ['acme-1', 'acme-2'])
        self.assertTrue(projects.rename_project('document:coco', 'acme LINE')['merged'])
        back = projects.ungroup_document('acme-2')
        self.assertEqual((back['project_id'], back['project_name']), ('document:acme-2', 'ACME proposal rev2'))
        self.assertEqual(renamed['project_name'], 'ACME line')

    def test_bad_requests_are_refused(self):
        for call, message in [(lambda: projects.group_documents([], 'X'), 'at least one'),
                              (lambda: projects.group_documents(['gone'], 'X'), 'no longer available'),
                              (lambda: projects.group_documents(['coco'], '   '), '1–120'),
                              (lambda: projects.rename_project('project:gone', 'X'), 'no longer available'),
                              (lambda: projects.ungroup_document('gone'), 'no longer available')]:
            with self.assertRaisesRegex(ValueError, message):
                call()

    def test_a_grouped_project_answers_to_any_of_its_file_names(self):
        projects.group_documents(['acme-1', 'acme-2'], 'ACME')
        found, similar = resolve_projects(['ACME proposal'], projects.list_projects())
        self.assertEqual(([p['project_name'] for p in found], similar), (['ACME'], []))  # One project, no "which file?".

    def add(self, document_id, filename):
        self.docs.return_value = self.docs.return_value + [{'document_id': document_id, 'filename': filename}]
        return auto_group(document_id)

    def test_a_new_revision_joins_its_project_automatically(self):
        self.assertEqual(self.add('acme-3', 'ACME AUTO LABEL INSPECTION-REVISE2.pdf'), 'ACME AUTO LABEL INSPECTION')
        self.assertEqual(self.names()['ACME AUTO LABEL INSPECTION'], ['acme-1', 'acme-3'])
        self.assertEqual(self.add('acme-4', 'ACME AUTO LABEL INSPECTION final v3.pdf'), 'ACME AUTO LABEL INSPECTION')
        self.assertEqual(self.add('nexo-2', 'Nexo snackpack V1b.pdf'), 'Nexo snackpack')

    def test_other_projects_identical_names_and_generic_names_stay_apart(self):
        self.assertIsNone(self.add('fridge', 'ACME refrigerator inspection.pdf'))  # Another ACME project.
        self.assertIsNone(self.add('generic', 'Test Report v2.pdf'))                 # Names no project.
        self.docs.return_value = self.docs.return_value + [{'document_id': 'tr-a', 'filename': 'Test Report ยา.pdf'}]
        self.assertIsNone(self.add('tr-b', 'Test Report ยา.pdf'))                    # Same name: ask which one.
        self.assertEqual(self.add('tr-c', 'Test Report ยา rev2.pdf'), 'ยา')          # Short Thai name still counts.

    def test_a_file_already_in_a_group_is_left_alone(self):
        projects.group_documents(['coco', 'nexo'], 'Folder project')
        self.assertIsNone(auto_group('nexo'))

    def test_core_names(self):
        self.assertEqual(core_name('Tray Checker test report v2.pdf'), core_name('Tray Checker.pdf'))
        self.assertNotEqual(core_name('ACME label inspection.pdf'), core_name('ACME refrigerator inspection.pdf'))


class AdminAPITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patch.object(projects, 'PROJECT_DB', Path(self.tmp.name) / 'projects.sqlite3').start()
        patch.object(projects, 'list_documents', return_value=DOCS).start()
        as_admin(self)

    async def asyncTearDown(self):
        patch.stopall()
        self.tmp.cleanup()

    async def test_group_rename_ungroup(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            grouped = (await client.post('/api/projects/group', json={'document_ids': ['acme-1', 'acme-2'],
                                                                      'project_name': 'ACME'})).json()
            acme = next(p for p in (await client.get('/api/projects')).json() if p['project_id'] == grouped['project_id'])
            self.assertEqual(len(acme['documents']), 2)
            renamed = await client.put(f"/api/projects/{grouped['project_id']}/name", json={'project_name': 'ACME line'})
            self.assertEqual(renamed.json()['project_name'], 'ACME line')
            self.assertEqual((await client.delete('/api/documents/acme-2/project')).json()['project_id'], 'document:acme-2')
            bad = await client.post('/api/projects/group', json={'document_ids': ['gone'], 'project_name': 'X'})
            self.assertEqual(bad.status_code, 422)
            self.assertEqual((await client.get('/api/projects/suggestions')).status_code, 404)  # No suggestion screen.
