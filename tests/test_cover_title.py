import unittest
from unittest.mock import MagicMock, patch

from ragsale.rag.cover_title import Line, cover_title, ocr_lines, pick_title, readable


def native(*rows):
    """(text, font size) rows, top to bottom."""
    return [Line(text, size, top) for top, (text, size) in enumerate(rows)]


class PickTitleTests(unittest.TestCase):
    # Lines below are what pdfplumber or the page OCR read from the indexed covers.
    def test_labelled_line_wins_and_runs_on(self):
        self.assertEqual(pick_title(native(('K.L.SYSTEMS', 75.2), ('PC - Based Automation Solution', 45.2),
                                           ('Topic : Collect data from temperature controller and', 36.7),
                                           ('logging', 36.7))),
                         ('Collect data from temperature controller and logging', 'label'))
        self.assertEqual(pick_title(native(('VisionProposalReport', 24), ('Project Bolt Inspection', 18))),
                         ('Bolt Inspection', 'label'))

    def test_bare_label_titles_the_next_line(self):
        lines = ocr_lines('Revise\nNORTHWIND\nMOTORS\nPROJECT\nInspection Final Engine by vision system')
        self.assertEqual(pick_title(lines), ('Inspection Final Engine by vision system', 'label'))

    def test_largest_font_skips_document_types_and_companies(self):
        self.assertEqual(pick_title(native(('Vision Proposal Report', 40), ('Valve inspection Report', 30))),
                         ('Valve inspection Report', 'largest_font'))
        self.assertEqual(pick_title(native(('Quantum Vision Experts Co., Ltd.', 21.9))), (None, None))

    def test_ocr_takes_the_first_title_like_line(self):
        lines = ocr_lines('QUANTUM\nVISION\n& EXPERTS\nBottle label completeness Inspection\ntest report')
        self.assertEqual(pick_title(lines), ('Bottle label completeness Inspection', 'first_ocr_line'))
        # An OCR misread of the company line is still a company line.
        self.assertEqual(pick_title(ocr_lines('Quautum (Vision and Experls Co., Led.')), (None, None))

    def test_junk_is_not_a_title(self):
        self.assertFalse(readable('ซึ ง ร ว ก ‘ เก 4 y'))
        self.assertFalse(readable('LINSPECTIOWN'))  # One word only.
        self.assertTrue(readable('Pharmaceutical Surface Contaminant Inspection System'))
        self.assertEqual(pick_title(ocr_lines('ENS บ ae WW น 5:\n=e 3 ป ”')), (None, None))


class CoverTitleTests(unittest.TestCase):
    def pdf(self, rows):
        page = MagicMock()
        page.extract_text_lines.return_value = [
            {'text': text, 'top': top, 'chars': [{'text': 'x', 'size': size}]} for top, (text, size) in enumerate(rows)]
        opened = MagicMock()
        opened.__enter__.return_value.pages = [page]
        return patch('pdfplumber.open', return_value=opened)

    def test_native_title_does_not_run_ocr(self):
        ocr = MagicMock()
        with self.pdf([('Auto Decal Inspection', 32)]):
            self.assertEqual(cover_title('x.pdf', ocr=ocr),
                             {'title': 'Auto Decal Inspection', 'rule': 'largest_font', 'source': 'text'})
        ocr.assert_not_called()

    def test_image_only_cover_uses_page_ocr(self):
        ocr = MagicMock(return_value='QUANTUM\nVISION\nACME LABEL AUTO INSPECTION')
        with self.pdf([]):
            self.assertEqual(cover_title('x.pdf', ocr=ocr)['title'], 'ACME LABEL AUTO INSPECTION')
        ocr.assert_called_once_with('x.pdf', 1)
        with self.pdf([]):
            self.assertEqual(cover_title('x.pdf', ocr=MagicMock(return_value='')),
                             {'title': None, 'rule': None, 'source': None})


class StoredCoverTitleTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        patch('ragsale.rag.projects.PROJECT_DB', self.root / 'projects.sqlite3').start()
        self.addCleanup(patch.stopall)

    def test_found_and_not_found_results_are_stored(self):
        from ragsale.rag.projects import cover_titles, save_cover_title
        self.assertEqual(cover_titles(), {})
        save_cover_title('d1', {'title': 'Bottle label completeness Inspection', 'rule': 'first_ocr_line', 'source': 'ocr'})
        save_cover_title('d2', {'title': None, 'rule': None, 'source': None})
        save_cover_title('d1', {'title': 'Edited', 'rule': 'label', 'source': 'text'})  # Re-read replaces.
        self.assertEqual(cover_titles(), {'d1': {'title': 'Edited', 'rule': 'label', 'source': 'text'},
                                          'd2': {'title': None, 'rule': None, 'source': None}})

    def test_fill_reads_only_documents_without_a_result_and_with_a_saved_pdf(self):
        from ragsale.rag.cover_title import fill_missing
        from ragsale.rag.projects import save_cover_title
        docs = [{'document_id': d, 'filename': f'{d}.pdf'} for d in ('done', 'new', 'no_pdf')]
        for d in ('done', 'new'):
            (self.root / f'{d}.pdf').write_bytes(b'%PDF')
        save_cover_title('done', {'title': 'Old title'})
        read = MagicMock(return_value={'title': 'New title', 'rule': 'label', 'source': 'text'})
        with patch('ragsale.rag.vector_store.list_documents', return_value=docs):
            self.assertEqual([name for name, _ in fill_missing(self.root, read=read)], ['new.pdf'])
            read.assert_called_once_with('new', self.root / 'new.pdf')
            self.assertEqual(len(fill_missing(self.root, read_all=True, read=read)), 2)

    def test_project_list_carries_each_documents_cover_title(self):
        from ragsale.rag.projects import list_projects, save_cover_title
        save_cover_title('d1', {'title': 'Bottle label completeness Inspection'})
        docs = [{'document_id': 'd1', 'filename': 'Cocopure_Riverside rev1.pdf'}, {'document_id': 'd2', 'filename': 'b.pdf'}]
        with patch('ragsale.rag.projects.list_documents', return_value=docs):
            projects = list_projects()
        self.assertEqual([p['project_name'] for p in projects], ['b', 'Cocopure_Riverside rev1'])  # Names unchanged.
        self.assertEqual([p['documents'][0]['cover_title'] for p in projects],
                         [None, 'Bottle label completeness Inspection'])
