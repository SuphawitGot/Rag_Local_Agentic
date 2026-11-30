import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragsale import ingest_folder
from ragsale.rag import ingest_queue


class FolderImportTests(unittest.TestCase):
    """A temporary reports folder, upload folder and job database; nothing is indexed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.reports, self.uploads = root / 'reports', root / 'uploads'
        (self.reports / 'old').mkdir(parents=True)
        patch.object(ingest_queue, 'JOB_DB', root / 'jobs.sqlite3').start()
        patch.object(ingest_queue, 'UPLOAD_DIR', self.uploads).start()
        self.indexed = patch.object(ingest_folder, 'stored_documents', return_value=[]).start()
        self.addCleanup(patch.stopall)
        (self.reports / 'A.pdf').write_bytes(b'%PDF-1.4 a')
        (self.reports / 'copy of A.PDF').write_bytes(b'%PDF-1.4 a')    # Same bytes as A.pdf.
        (self.reports / 'notes.pdf').write_bytes(b'not a pdf')
        (self.reports / 'readme.txt').write_bytes(b'%PDF-1.4 ignored')  # Not a .pdf name.
        (self.reports / 'old' / 'A.pdf').write_bytes(b'%PDF-1.4 old a')  # Same name, other file.

    def run_import(self, **kwargs):
        lines = []
        return ingest_folder.queue_folder(self.reports, report=lines.append, **kwargs), lines

    def test_queues_new_pdfs_and_skips_duplicates_and_non_pdfs(self):
        summary, lines = self.run_import()
        self.assertEqual((len(summary['queued']), summary['duplicate'], summary['skipped']), (1, 1, 1))
        self.assertIn('duplicate  copy of A.PDF (same file as A.pdf)', lines)
        (self.reports / 'B (copy).pdf').write_bytes(b'%PDF-1.4 b')
        (self.reports / 'B.pdf').write_bytes(b'%PDF-1.4 b')
        _, lines = self.run_import()
        self.assertIn('duplicate  B (copy).pdf (same file as B.pdf)', lines)  # The original name is kept.
        self.assertIn('skipped    notes.pdf: The file does not have a PDF header.', lines)
        self.assertEqual(len(list(self.uploads.glob('*.pdf'))), 2)  # A.pdf and B.pdf.
        again, _ = self.run_import()  # Running the import twice adds nothing.
        self.assertEqual((again['queued'], again['duplicate']), ([], 4))

    def test_subfolders_and_same_name_files(self):
        summary, lines = self.run_import(recursive=True)
        self.assertEqual(len(summary['queued']), 2)
        self.assertTrue(any(line.startswith('queued     A.pdf (another file has this name') for line in lines))

    def test_already_indexed_files_and_dry_run(self):
        self.indexed.return_value = [{'document_id': 'x', 'filename': 'A.pdf',
                                      'sha256': ingest_queue.file_sha256(b'%PDF-1.4 a')}]
        summary, lines = self.run_import(dry_run=True, recursive=True)
        self.assertEqual((summary['queued'], summary['duplicate']), (['A.pdf'], 2))
        self.assertIn('would add  A.pdf', lines)
        self.assertFalse(self.uploads.exists())  # A dry run saves and queues nothing.
        self.assertEqual(ingest_queue.jobs(), [])

    def test_watch_reports_progress_and_failures(self):
        summary, _ = self.run_import(recursive=True)
        first, second = summary['queued']
        ingest_queue._set(first, 'ready', result={})
        ingest_queue._set(second, 'failed', error='PDF OCR timed out.')
        lines = []
        counts = ingest_folder.watch(summary['queued'], report=lines.append, sleep=lambda s: None)
        self.assertEqual((counts['ready'], counts['failed']), (1, 1))
        self.assertTrue(lines[0].endswith('ready 1/2 · failed 1 · processing 0 · waiting 0'))
        self.assertTrue(lines[-1].startswith('failed     ') and lines[-1].endswith('PDF OCR timed out.'))


class GroupByFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.reports = root / 'reports'
        for rel, body in [('ACME/proposal.pdf', b'%PDF-1 p'), ('ACME/2024/test rev2.pdf', b'%PDF-1 t'),
                          ('Tray Checker/tray.pdf', b'%PDF-1 w'), ('misc.pdf', b'%PDF-1 m')]:
            (self.reports / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.reports / rel).write_bytes(body)
        patch.object(ingest_queue, 'JOB_DB', root / 'jobs.sqlite3').start()
        patch.object(ingest_queue, 'UPLOAD_DIR', root / 'uploads').start()
        self.indexed = patch.object(ingest_folder, 'stored_documents', return_value=[]).start()
        self.group = patch.object(ingest_folder, 'group_documents').start()
        self.addCleanup(patch.stopall)

    def test_each_first_level_folder_is_one_project(self):
        lines = []
        summary = ingest_folder.queue_folder(self.reports, report=lines.append, group_by_folder=True)
        projects = {j['filename']: j['project'] for j in ingest_queue.jobs()}
        self.assertEqual(projects, {'proposal.pdf': 'ACME', 'test rev2.pdf': 'ACME',
                                    'tray.pdf': 'Tray Checker', 'misc.pdf': None})
        self.assertEqual(len(summary['queued']), 4)
        self.assertIn('queued     proposal.pdf -> project "ACME"', lines)

    def test_files_already_uploaded_still_join_their_folder_project(self):
        ingest_folder.queue_folder(self.reports, recursive=True, report=lambda line: None)  # Uploaded, ungrouped.
        first = {j['filename']: j['document_id'] for j in ingest_queue.jobs()}
        self.indexed.return_value = [{'document_id': 'old-w', 'filename': 'tray.pdf',
                                      'sha256': ingest_queue.file_sha256(b'%PDF-1 w')}]
        summary = ingest_folder.queue_folder(self.reports, report=lambda line: None, group_by_folder=True)
        self.assertEqual((summary['queued'], summary['duplicate'], summary['grouped']), ([], 4, 3))
        self.assertEqual(ingest_queue.jobs([first['proposal.pdf']])[0]['project'], 'ACME')  # Still queued.
        self.group.assert_called_once_with(['old-w'], 'Tray Checker')  # Already indexed.
