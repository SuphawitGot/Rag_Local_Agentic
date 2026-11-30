import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ragsale.api.main import app
from ragsale.rag import projects
from ragsale.rag.projects import guess_kind

DOCS = [{'document_id': d, 'filename': f} for d, f in [
    ('manual', 'Hitachi_UX_Instruction_Manual.pdf'), ('notes', 'D101EN-Release_Notes-Open_eVision-26.6.0.1234.pdf'),
    ('using', 'D120ET-Using_Open_eVision_Studio-Open_eVision-26.6.0.1236.pdf'), ('acme', 'ACME AUTO LABEL INSPECTION-REVISE1.pdf')]]



def as_admin(test):
    """The admin login (api/admin.py) for a test that calls admin routes."""
    from ragsale.api.admin import require_admin
    app.dependency_overrides[require_admin] = lambda: None
    test.addCleanup(app.dependency_overrides.pop, require_admin, None)

class DocumentKindTests(unittest.IsolatedAsyncioTestCase):
    """Manuals and datasheets are reference documents, known from the file name (2026-10-26)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for target, value in ((projects, 'PROJECT_DB'), (projects, 'list_documents')):
            patcher = patch.object(target, value, Path(self.tmp.name) / 'p.sqlite3' if value == 'PROJECT_DB'
                                   else (lambda: list(DOCS)))
            patcher.start()
            self.addCleanup(patcher.stop)
        as_admin(self)

    def test_file_names_of_manuals_and_datasheets_mark_reference_documents(self):
        for name in ('Hitachi_UX_Series_Brochure_and_Datasheet.pdf', 'D102ET-Getting_Started-Open_eVision-26.6.0.1236.pdf',
                     'D104EN-Tutorials-Open_eVision_Studio-26.6.0.1236.pdf', 'Hitachi_UX_Technical_Manual.pdf'):
            self.assertEqual(guess_kind(name), 'reference', name)
        for name in ('Test Report Decal.pdf', 'Concept Design - BlueLeaf Engineering - DataBridge.pdf',
                     'ORION ELECTRIC - Welding machine monitoring - Concept Design.pdf', 'Auto Load In-Out Ver.3.pdf',
                     'Bolt Inspection Report.pdf', 'Bright Circuit Test Report PCB.pdf'):
            self.assertEqual(guess_kind(name), 'project', name)

    def test_an_admin_can_correct_a_kind_and_return_it_to_the_rule(self):
        kinds = lambda: {p['documents'][0]['document_id']: p['kind'] for p in projects.list_projects()}
        self.assertEqual(kinds(), {'manual': 'reference', 'notes': 'reference', 'using': 'reference', 'acme': 'project'})
        projects.set_kind('acme', 'reference')
        projects.set_kind('manual', 'project')
        self.assertEqual((kinds()['acme'], kinds()['manual']), ('reference', 'project'))
        projects.set_kind('acme', 'auto')
        self.assertEqual(kinds()['acme'], 'project')
        with self.assertRaisesRegex(ValueError, 'no longer available'):
            projects.set_kind('gone', 'reference')

    def test_a_project_is_reference_only_when_all_its_files_are(self):
        projects.group_documents(['manual', 'acme'], 'ACME with its manual')
        grouped = next(p for p in projects.list_projects() if p['project_name'] == 'ACME with its manual')
        self.assertEqual(grouped['kind'], 'project')

    async def test_admin_endpoint_and_projects_list(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            self.assertEqual((await client.put('/api/documents/acme/kind', json={'kind': 'reference'})).status_code, 200)
            self.assertEqual((await client.put('/api/documents/acme/kind', json={'kind': 'nonsense'})).status_code, 422)
            listed = {p['project_name']: p['kind'] for p in (await client.get('/api/projects')).json()}
        self.assertEqual(listed['ACME AUTO LABEL INSPECTION-REVISE1'], 'reference')
