import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ragsale import backup
from ragsale.rag import ingest_queue, vector_store


class BackupTests(unittest.TestCase):
    """A small real Chroma DB, uploads and job database, all in a temporary folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patch.object(backup, 'ROOT', self.root).start()
        patch.object(vector_store, 'DB_PATH', self.root / 'chroma_db').start()
        patch.object(ingest_queue, 'UPLOAD_DIR', self.root / 'uploads').start()
        patch.object(ingest_queue, 'JOB_DB', self.root / 'data' / 'ingest_jobs.sqlite3').start()
        self.addCleanup(patch.stopall)
        vector_store.get_collection().upsert(
            ids=['c1', 'c2', 'c3'], embeddings=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], documents=['a', 'b', 'c'],
            metadatas=[{'document_id': 'd1'}, {'document_id': 'd1'}, {'document_id': 'd2'}])
        for name in ('one', 'two'):
            ingest_queue.submit(b'%PDF-1.4 ' + name.encode(), f'{name}.pdf', [], self.root / 'uploads')
        self.backups = self.root / 'backups'

    def test_backup_holds_everything_and_verifies(self):
        archive, manifest = backup.create_backup(self.backups, report=lambda line: None)
        self.assertEqual({k: manifest[k] for k in ('chunks', 'documents', 'pdfs', 'jobs')},
                         {'chunks': 3, 'documents': 2, 'pdfs': 2, 'jobs': 2})
        self.assertEqual(backup.verify_backup(archive), {'chunks': 3, 'documents': 2, 'pdfs': 2, 'jobs': 2})
        self.assertFalse(ingest_queue.paused())  # The queue runs again afterwards.

    def test_a_full_disk_removes_older_backups_down_to_two(self):
        made = [backup.create_backup(self.backups, report=lambda line: None)[0] for _ in range(3)]
        full = type('Usage', (), {'free': 0})()
        with patch.object(backup.shutil, 'disk_usage', return_value=full):
            newest = backup.create_backup(self.backups, report=lambda line: None)[0]
        self.assertEqual(sorted(self.backups.glob('*.tar.gz')), sorted([made[-1], newest]))

    def test_only_the_newest_backups_are_kept(self):
        made = [backup.create_backup(self.backups, keep=2, report=lambda line: None)[0] for _ in range(3)]
        self.assertEqual(len(set(made)), 3)  # Same second: no overwrite.
        self.assertEqual(sorted(self.backups.glob('*.tar.gz')), sorted(made[1:]))  # The oldest went.

    def test_restore_brings_data_back_and_keeps_the_current_data_aside(self):
        archive, _ = backup.create_backup(self.backups, report=lambda line: None)
        vector_store.get_collection().delete(ids=['c1', 'c2', 'c3'])  # Simulate a bad bulk run.
        for pdf in (self.root / 'uploads').glob('*.pdf'):
            pdf.unlink()
        safety = backup.restore_backup(archive, report=lambda line: None, check_backend=False)
        self.assertEqual(backup._counts(self.root)['pdfs'], 2)
        self.assertEqual(backup._counts(self.root)['chunks'], 3)
        self.assertEqual(backup._counts(safety)['chunks'], 0)  # The damaged data was moved aside, not deleted.

    def test_restore_refuses_while_the_backend_runs(self):
        archive, _ = backup.create_backup(self.backups, report=lambda line: None)
        with patch.object(backup, '_backend_running', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Stop it first'):
                backup.restore_backup(archive, report=lambda line: None)

    def test_backup_waits_for_the_file_being_indexed(self):
        job = ingest_queue.jobs()[0]
        ingest_queue._set(job['document_id'], 'processing')
        with self.assertRaisesRegex(RuntimeError, 'still being indexed'):
            backup.create_backup(self.backups, report=lambda line: None, wait_seconds=0)
        self.assertFalse(ingest_queue.paused())  # The pause is released after giving up.


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patch.object(ingest_queue, 'JOB_DB', Path(self.tmp.name) / 'jobs.sqlite3').start()
        self.addCleanup(patch.stopall)
        ingest_queue.submit(b'%PDF-1.4 x', 'x.pdf', [], Path(self.tmp.name))

    def test_worker_takes_no_new_file_while_paused(self):
        ingest_queue.pause_file().write_text(str(os.getpid()))
        self.assertIsNone(ingest_queue.claim_next())
        self.assertEqual(ingest_queue.jobs()[0]['status'], 'queued')
        dead = subprocess.Popen(['true'])
        dead.wait()
        ingest_queue.pause_file().write_text(str(dead.pid))  # A crashed backup's lock is ignored.
        self.assertIsNotNone(ingest_queue.claim_next())
