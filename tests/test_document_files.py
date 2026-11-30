import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ragsale.rag.document_files import delete_document, file_sha256, same_filename, stored_documents


class DocumentFileTests(unittest.TestCase):
    def test_fingerprint_from_metadata_or_saved_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'legacy.pdf').write_bytes(b'%PDF legacy')
            collection = MagicMock()
            collection.get.return_value = {'metadatas': [
                {'document_id': 'new', 'filename': 'a.pdf', 'file_sha256': 'abc'},
                {'document_id': 'new', 'filename': 'a.pdf', 'file_sha256': 'abc'},
                {'document_id': 'legacy', 'filename': 'b.pdf'},
                {'document_id': 'missing', 'filename': 'c.pdf'},
                {'filename': 'no id.pdf'}]}
            with patch('ragsale.rag.document_files.get_collection', return_value=collection):
                rows = stored_documents(folder)
        self.assertEqual(rows, [
            {'document_id': 'legacy', 'filename': 'b.pdf', 'sha256': file_sha256(b'%PDF legacy')},
            {'document_id': 'missing', 'filename': 'c.pdf', 'sha256': None},
            {'document_id': 'new', 'filename': 'a.pdf', 'sha256': 'abc'}])

    def test_same_filename_ignores_case_width_and_spaces(self):
        self.assertTrue(same_filename('Tray Checker.pdf', ' tray checker.PDF'))
        self.assertTrue(same_filename('Test Report ยา.pdf', 'test report ยา.pdf'))
        self.assertFalse(same_filename('Tray Checker.pdf', 'Tray Checker v2.pdf'))

    def test_delete_removes_chunks_and_saved_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'doc.pdf').write_bytes(b'%PDF')
            collection = MagicMock()
            with patch('ragsale.rag.document_files.get_collection', return_value=collection):
                delete_document('doc', folder)
            collection.delete.assert_called_once_with(where={'document_id': 'doc'})
            self.assertFalse((Path(folder) / 'doc.pdf').exists())


if __name__ == '__main__':
    unittest.main()
