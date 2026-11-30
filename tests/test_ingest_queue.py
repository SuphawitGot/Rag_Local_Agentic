import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ragsale.rag import ingest_queue
from ragsale.rag.ocr import OCRUnavailableError


class QueueTests(unittest.TestCase):
    """The worker's steps on a temporary job database and upload folder (no OCR or GPU)."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        patch.object(ingest_queue, 'JOB_DB', self.root / 'jobs.sqlite3').start()
        patch.object(ingest_queue, '_wake', MagicMock()).start()
        self.collection = MagicMock()
        patch('ragsale.rag.vector_store.get_collection', return_value=self.collection).start()
        self.index = patch('ragsale.rag.pdf_ingestion.index_pdf',
                           return_value={'text_pages': 2, 'chunks': 3, 'ocr_pages': 1}).start()
        self.health = patch('ragsale.rag.index_health.check_uploaded_document',
                            return_value={'status': 'ok', 'issues': []}).start()
        self.cover = patch('ragsale.rag.projects.remember_cover_title', return_value={'title': 'Apple'}).start()
        self.card = patch('ragsale.rag.project_cards.remember_card', return_value={'product': 'apple'}).start()
        self.auto = patch('ragsale.rag.project_groups.auto_group', return_value=None).start()  # No real catalog.
        self.addCleanup(patch.stopall)

    def add(self, name, saved=True):
        """Queue a small PDF named `name`; returns its job."""
        accepted = ingest_queue.submit(b'%PDF-1.4 ' + name.encode(), f'{name}.pdf', [], self.root)
        if not saved:
            (self.root / f'{accepted["document_id"]}.pdf').unlink()
        return ingest_queue.jobs([accepted['document_id']])[0]

    def test_jobs_run_in_upload_order_and_report_their_place(self):
        ids = [self.add(name)['document_id'] for name in ('a', 'b', 'c')]
        self.assertEqual([ingest_queue.jobs([i])[0]['queue_position'] for i in ids], [1, 2, 3])
        self.assertEqual(len(ingest_queue.pending_fingerprints()), 3)
        # Two workers (backend and a folder import's --run) never take the same job.
        first, second = ingest_queue.claim_next(), ingest_queue.claim_next()
        self.assertEqual([first['document_id'], second['document_id']], ids[:2])
        self.assertEqual(ingest_queue.jobs([ids[0]])[0]['status'], 'processing')

    def test_submit_skips_identical_bytes_and_keeps_same_name(self):
        first = ingest_queue.submit(b'%PDF-1 one', 'Report.pdf', [], self.root)
        again = ingest_queue.submit(b'%PDF-1 one', 'copy.pdf', [], self.root)
        self.assertEqual((again['status'], again['document_id'], again['filename']), ('duplicate', first['document_id'], 'Report.pdf'))
        other = ingest_queue.submit(b'%PDF-1 two', 'report.PDF', [], self.root)
        self.assertEqual((other['status'], other['same_name_document_ids']), ('queued', [first['document_id']]))
        indexed = [{'document_id': 'old', 'filename': 'x.pdf', 'sha256': ingest_queue.file_sha256(b'%PDF-1 three')}]
        self.assertEqual(ingest_queue.submit(b'%PDF-1 three', 'y.pdf', indexed, self.root)['status'], 'duplicate')
        self.assertEqual(len(list(self.root.glob('*.pdf'))), 2)

    def test_pdf_checks(self):
        self.assertEqual(ingest_queue.check_pdf(b''), 'The file is empty.')
        self.assertEqual(ingest_queue.check_pdf(b'hello'), 'The file does not have a PDF header.')
        with patch.object(ingest_queue, 'MAX_PDF_BYTES', 4):
            self.assertIn('MiB or smaller', ingest_queue.check_pdf(b'%PDF-1'))
        self.assertIsNone(ingest_queue.check_pdf(b'%PDF-1.4'))

    def test_run_until_empty_processes_every_queued_job(self):
        ids = [self.add(name)['document_id'] for name in ('a', 'b')]
        seen = []
        ingest_queue.run_until_empty(self.root, on_job=lambda job: seen.append(job['document_id']))
        self.assertEqual(seen, ids)
        self.assertEqual({j['status'] for j in ingest_queue.jobs(ids)}, {'ready'})

    def test_a_processed_job_stores_counts_health_and_cover_title(self):
        job = self.add('a')
        ingest_queue.process(job, self.root)
        done = ingest_queue.jobs([job['document_id']])[0]
        self.assertEqual(done['status'], 'ready')
        self.assertEqual(done['result'], {'text_pages': 2, 'chunks': 3, 'ocr_pages': 1,
                                          'health': {'status': 'ok', 'issues': []}, 'cover_title': 'Apple', 'project_card': True,
                                          'project_name': None})
        self.index.assert_called_once_with(self.root / f"{job['document_id']}.pdf", job['document_id'], 'a.pdf', job['sha256'])
        self.assertEqual(ingest_queue.pending_fingerprints(), {})

    def test_failed_indexing_removes_the_file_and_partial_chunks(self):
        self.index.side_effect = ValueError('Password-protected PDFs are not supported.')
        job = self.add('a')
        ingest_queue.process(job, self.root)
        failed = ingest_queue.jobs([job['document_id']])[0]
        self.assertEqual((failed['status'], failed['error']), ('failed', 'Password-protected PDFs are not supported.'))
        self.assertFalse((self.root / f"{job['document_id']}.pdf").exists())
        self.collection.delete.assert_called_once_with(where={'document_id': job['document_id']})
        for error, message in [(RuntimeError('internal detail'), 'PDF indexing failed. Please try again.'),
                               (OCRUnavailableError('Install OCR language packs'), 'Install OCR language packs')]:
            self.index.side_effect = error
            job = self.add(message[:5])
            ingest_queue.process(job, self.root)
            self.assertEqual(ingest_queue.jobs([job['document_id']])[0]['error'], message)

    def test_a_job_with_a_project_joins_it_after_indexing(self):
        grouped = patch('ragsale.rag.projects.group_documents', return_value={'project_name': 'ACME'}).start()
        accepted = ingest_queue.submit(b'%PDF-1.4 p', 'proposal.pdf', [], self.root, project='ACME')
        job = ingest_queue.jobs([accepted['document_id']])[0]
        ingest_queue.process(job, self.root)
        grouped.assert_called_once_with([accepted['document_id']], 'ACME')
        self.assertEqual(ingest_queue.jobs([accepted['document_id']])[0]['result']['project_name'], 'ACME')

    def test_a_job_without_a_folder_project_tries_revision_grouping(self):
        self.auto.return_value = 'Tray Checker'
        job = self.add('tray checker v2')
        ingest_queue.process(job, self.root)
        self.auto.assert_called_once_with(job['document_id'])
        self.assertEqual(ingest_queue.jobs([job['document_id']])[0]['result']['project_name'], 'Tray Checker')

    def test_an_old_job_database_gains_the_project_column(self):
        import sqlite3
        ingest_queue.JOB_DB.unlink(missing_ok=True)
        with sqlite3.connect(ingest_queue.JOB_DB) as db:
            db.execute('''CREATE TABLE jobs (document_id TEXT PRIMARY KEY, filename TEXT, size_bytes INTEGER,
                sha256 TEXT, same_name TEXT, status TEXT, error TEXT, result TEXT, created REAL, updated REAL)''')
            db.execute("INSERT INTO jobs VALUES ('old', 'a.pdf', 1, 'x', '[]', 'ready', NULL, NULL, 1, 1)")
        db.close()
        self.assertIsNone(ingest_queue.jobs(['old'])[0]['project'])

    def test_failing_checks_never_fail_the_file(self):
        self.health.side_effect = RuntimeError('check crashed')
        self.cover.side_effect = RuntimeError('OCR crashed')
        job = self.add('a')
        ingest_queue.process(job, self.root)
        done = ingest_queue.jobs([job['document_id']])[0]
        self.assertEqual(done['status'], 'ready')
        self.assertIsNone(done['result']['health'])
        self.assertIsNone(done['result']['cover_title'])

    def test_restart_requeues_a_job_cut_off_while_processing(self):
        cut = self.add('a')['document_id']
        gone = self.add('gone', saved=False)['document_id']
        ingest_queue._set(cut, 'processing')
        ingest_queue._set(gone, 'processing')
        self.assertEqual(sorted(ingest_queue.recover(self.root)), sorted([cut, gone]))
        self.assertEqual(ingest_queue.jobs([cut])[0]['status'], 'queued')
        self.assertEqual(ingest_queue.jobs([gone])[0]['status'], 'failed')
        self.collection.delete.assert_any_call(where={'document_id': cut})  # Partial chunks dropped.
