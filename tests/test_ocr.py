import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ragsale.rag import loader, ocr
from ragsale.rag.chunking import split_documents


class OCRTests(unittest.TestCase):
    def test_compact_metrics_keep_block_mode_wide_diagrams_use_sparse(self):
        from PIL import Image
        for size, expected in [((439, 414), "6"), ((1257, 584), "11")]:
            with Image.new("RGB", size) as image:
                self.assertEqual(ocr._image_psm(image), expected)

    def test_compact_screenshot_is_not_upscaled(self):
        from PIL import Image
        with Image.new("RGB", (439, 414)) as image:
            with ocr._prepare_image(image, upscale=False) as prepared:
                self.assertEqual(prepared.size, image.size)

    def test_image_preparation_bounds_size_and_preserves_original(self):
        from PIL import Image
        for size, expected in [((1257, 584), (2514, 1168)),
                               ((5000, 1000), (4000, 800)),
                               ((1, 1), (2, 2))]:
            with Image.new("L", size) as original:
                with ocr._prepare_image(original) as prepared:
                    self.assertEqual(prepared.size, expected)
                    self.assertEqual(prepared.mode, "RGB")
                self.assertEqual(original.size, size)
                original.getpixel((0, 0))

    def test_image_ocr_uses_sparse_mode_and_keeps_numbers_and_thai(self):
        from PIL import Image
        with Image.new("RGB", (100, 50)) as image, \
             patch.object(ocr, "_runtime", return_value=("tesseract", "pdftoppm", {})), \
             patch.object(ocr, "_run", return_value="Camera 5 MP\n\nภาษาไทย 0.05") as run:
            result = ocr.ocr_images([SimpleNamespace(image=image)])
        self.assertEqual(result, "Camera 5 MP\n\nภาษาไทย 0.05")
        self.assertEqual(run.call_args.args[0][-2:], ["--psm", "11"])

    def test_page_ocr_reads_the_whole_rendered_page_in_sparse_mode_plus_table_rows(self):
        # Skyguard p7 (2026-10-20): sparse mode splits the results table into lone words.
        sparse = "TEST\n15\n17.05\nCORRECT\n28\n31.24"
        block = "COUNT %\nTEST 15 17.05\nCORRECT 28 31.24 46.18\nซ่ Pages Soe oe ale ew as <2 53) ce | eho - y"
        with patch.object(ocr, "_runtime", return_value=("tesseract", "pdftoppm", {})), \
             patch.object(ocr, "_run", side_effect=["", sparse, block]) as run:
            self.assertEqual(ocr.ocr_page("scan.pdf", 3), sparse + "\nTEST 15 17.05\nCORRECT 28 31.24 46.18")
        render, read, rows = (call.args[0] for call in run.call_args_list)
        self.assertEqual((render[0], render[render.index("-f") + 1], render[render.index("-r") + 1]), ("pdftoppm", "3", "300"))
        self.assertEqual((read[-2:], rows[-2:], rows[1]), (["--psm", "11"], ["--psm", "6"], read[1]))  # One render.
        # Cover titles keep the sparse reading only.
        with patch.object(ocr, "_runtime", return_value=("tesseract", "pdftoppm", {})), \
             patch.object(ocr, "_run", side_effect=["", sparse]) as run:
            self.assertEqual(ocr.ocr_page("scan.pdf", 1, rows=False), sparse)
        self.assertEqual(run.call_count, 2)

    def test_table_rows_keep_label_and_number_lines_and_drop_picture_noise(self):
        lines = ["CORRECT 28 31.24 46.18", "acA2500-14gm 2592 x 1944 120[mm] / 1944 [pix] =0.06[mm/pix]",
                 "3. Check label missing - Camera = 12MP and 5 MP", "Demo/Test Result Summary",  # no number
                 "@ aes RON re 96 6 7, 6 9 9.9. 92591919150 9.9 9", "mh 41 » Sf = FB ae ๒ @ งู Py ศั ซี Be eae"]
        self.assertEqual(ocr.table_rows("\n".join(lines)).splitlines(), lines[:3])

    def test_noisy_ocr_lines_are_dropped_and_real_lines_kept(self):
        # Lines from the Bright Circuit PCB screenshot page (2026-10-19).
        noisy = "System is ONLINE\nCogJob2: ACCEPT\nryvyy น เ Se ซะ ร ง 002 ว mt |\n” ” ” เล © ๒ «\n| ก ล co |\nตรวจสอบสิ่งแปลกปลอม 75%"
        self.assertEqual(ocr.clean_ocr_lines(noisy), "System is ONLINE\nCogJob2: ACCEPT\nตรวจสอบสิ่งแปลกปลอม 75%")
        # Table cells with a real number stay on their own; digit scraps do not.
        self.assertEqual(ocr.clean_ocr_lines("95.417 %\n560,000\n0.4 sec\n9 2\n@ 7"), "95.417 %\n560,000\n0.4 sec")
        self.assertEqual(ocr.junk_token_share("ร ณะ 9 2 —"), 0.4)  # "ร" and "—" are junk; "ณะ" and digits are not.
        # Live (PCB p20 screenshot): lone Thai digits are picture noise, not numbers.
        self.assertEqual(ocr.clean_ocr_lines("fe ๒ อ @@ ๑ ๑ อ ๒ อ @ ๑ ๑ ๑ ซอ ๒ ิ + เห ห cont\nSystem is ONLINE"), "System is ONLINE")

    def setUp(self):
        # These tests isolate OCR routing; real layout behavior has separate tests.
        self.pdf = patch('pdfplumber.open')
        self.layout = patch.object(loader, 'extract_layout', side_effect=lambda page, text: (text, {}))
        self.pdf.start()
        self.layout.start()
        self.addCleanup(self.pdf.stop)
        self.addCleanup(self.layout.stop)
        # These tests cover the Tesseract engine; PaddleEngineTests cover the GPU engine.
        for module in (ocr, loader):
            engine = patch.object(module, 'OCR_ENGINE', 'tesseract')
            engine.start()
            self.addCleanup(engine.stop)

    def test_merge_preserves_native_and_adds_screenshot_text(self):
        text, method = ocr.merge_page_text(
            "Inspection report\nLead time: 3 months",
            "INSPECTION REPORT\nLead time: 3 months\nAccuracy: 95.417%",
        )
        self.assertEqual(text.count("3 months"), 1)
        self.assertIn("Accuracy: 95.417%", text)
        self.assertEqual(method, "native_text+ocr")

    def test_misread_copies_of_kept_lines_are_skipped(self):
        # Live (Bright Circuit PCB p3, brass rod p8): the whole-page OCR re-read lines garbled.
        text, _ = ocr.merge_page_text(
            "Customer: Bright Circuit Technology\nInspect all components by following IPC-A-610 class 2",
            "Customer: Bright Cirruit Cechnology\nInspect all compoueut by following ISP°C-CA-C1O casa 2\nCogJob2: ACCEPT")
        self.assertEqual(text.partition("[Additional OCR text]")[2].strip(), "CogJob2: ACCEPT")
        text, method = ocr.merge_page_text("", "image detection accuracy: 95.417 % @\nimage detection accu Facy:\nMetrics")
        self.assertEqual((text, method), ("image detection accuracy: 95.417 % @\nMetrics", "ocr"))  # First reading wins.
        # Same wording, other numbers: another fact (live ACME p9 lost its second camera).
        text, _ = ocr.merge_page_text("Vision concept", "Camera 5 MP (Front)\nCamera 12 MP (Front)\nCamera 12 MP (Back)")
        self.assertEqual(text.partition("[Additional OCR text]")[2].split("\n")[1:],
                         ["Camera 5 MP (Front)", "Camera 12 MP (Front)", "Camera 12 MP (Back)"])

    def test_short_numeric_cell_is_not_matched_inside_another_number(self):
        text, _ = ocr.merge_page_text("Invoice 1599", "59")
        self.assertTrue(text.endswith("\n59"))

    def test_scanned_and_mixed_pages_get_ocr_but_text_only_does_not(self):
        pages = [
            SimpleNamespace(extract_text=lambda: "Plain native text", images=[]),
            SimpleNamespace(extract_text=lambda: "", images=[SimpleNamespace(image="scan")]),
            SimpleNamespace(extract_text=lambda: "Metrics", images=[SimpleNamespace(image="screenshot")]),
            SimpleNamespace(extract_text=lambda: "", images=[]),
        ]
        reader = SimpleNamespace(is_encrypted=False, pages=pages)
        with patch("pypdf.PdfReader", return_value=reader), \
             patch.object(loader, "check_ocr_available") as check, \
             patch.object(loader, "ocr_images", side_effect=lambda pictures: {  # Pages run in parallel.
                 "scan": "ภาษาไทย 123", "screenshot": "image detection accuracy: 95.417 %\n” ” «"}[pictures[0].image]) as cut_out, \
             patch.object(loader, "ocr_page", side_effect=lambda path, number: {
                 2: "Defected Bottle Inspection", 3: "Metrics", 4: ""}[number]) as render:
            docs = loader.load_pdf_documents("sample.pdf", "doc-1", "report.pdf")
        self.assertEqual([doc.metadata["page"] for doc in docs], [1, 2, 3])
        self.assertEqual(sorted(call.args[1] for call in render.call_args_list), [2, 3, 4])  # Text-only page 1: no OCR.
        self.assertEqual(cut_out.call_count, 2)  # Pages with images are also read as cut-out images.
        self.assertIn("ภาษาไทย 123\nDefected Bottle Inspection", docs[1].page_content)  # Both readings kept.
        self.assertIn("image detection accuracy: 95.417 %", docs[2].page_content)  # The screenshot's number.
        self.assertNotIn("” ” «", docs[2].page_content)  # Junk line dropped.
        self.assertEqual(docs[1].metadata["ocr_version"], ocr.OCR_VERSION)
        check.assert_called_once()
        self.assertEqual(docs[1].metadata["extraction_method"], "ocr")
        self.assertEqual(docs[2].metadata["extraction_method"], "native_text+ocr")
        for chunk in split_documents(docs, chunk_size=30, chunk_overlap=5):
            self.assertEqual(chunk.metadata["document_id"], "doc-1")
            self.assertIn("extraction_method", chunk.metadata)

    def test_pages_are_read_side_by_side_and_kept_in_page_order(self):
        import threading
        import time
        pages = [SimpleNamespace(extract_text=lambda: "", images=[]) for _ in range(6)]
        active, peak, lock = [0], [0], threading.Lock()

        def slow_ocr(path, number):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05 * (7 - number))  # Later pages finish first.
            with lock:
                active[0] -= 1
            return f"page {number} text"
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=pages)), \
             patch.object(loader, "check_ocr_available"), \
             patch.object(loader, "ocr_page", side_effect=slow_ocr):
            docs = loader.load_pdf_documents("scan.pdf", "doc", "scan.pdf")
        self.assertEqual([d.page_content for d in docs], [f"page {n} text" for n in range(1, 7)])
        self.assertEqual(peak[0], ocr.OCR_WORKERS)  # Never more than the worker limit at once.

    def test_a_failing_page_fails_the_pdf(self):
        pages = [SimpleNamespace(extract_text=lambda: "", images=[]) for _ in range(3)]
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=pages)), \
             patch.object(loader, "check_ocr_available"), \
             patch.object(loader, "ocr_page", side_effect=ValueError("PDF OCR timed out. Try a smaller PDF or fewer pages.")):
            with self.assertRaisesRegex(ValueError, "timed out"):
                loader.load_pdf_documents("scan.pdf", "doc", "scan.pdf")

    def test_page_limit_names_both_numbers(self):
        pages = [SimpleNamespace(extract_text=lambda: "x", images=[]) for _ in range(4)]
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=pages)), \
             patch.object(loader, "MAX_PDF_PAGES", 3):
            with self.assertRaisesRegex(ValueError, "3 pages or fewer \\(this one has 4\\)"):
                loader.load_pdf_documents("long.pdf", "doc", "long.pdf")

    def test_missing_thai_pack_is_an_explicit_setup_error(self):
        with patch.object(ocr, "_runtime", return_value=("tesseract", "pdftoppm", {})), \
             patch.object(ocr, "_run", return_value="List of available languages:\neng\n"):
            with self.assertRaisesRegex(ocr.OCRUnavailableError, "tha"):
                ocr.check_ocr_available()

    def test_timeout_is_actionable(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("tesseract", 120)):
            with self.assertRaisesRegex(ValueError, "timed out"):
                ocr._run(["tesseract"], environment={}, timeout=120)

    def test_no_text_after_ocr_does_not_produce_empty_documents(self):
        page = SimpleNamespace(extract_text=lambda: "", images=[])
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=[page])), \
             patch.object(loader, "check_ocr_available"), \
             patch.object(loader, "ocr_page", return_value=""):
            with self.assertRaisesRegex(ValueError, "No readable text"):
                loader.load_pdf_documents("photo.pdf", "doc", "photo.pdf")

    def test_text_only_pdf_does_not_require_ocr_installation(self):
        page = SimpleNamespace(extract_text=lambda: "Text only", images=[])
        with patch("pypdf.PdfReader", return_value=SimpleNamespace(is_encrypted=False, pages=[page])), \
             patch.object(loader, "check_ocr_available") as check:
            loader.load_pdf_documents("text.pdf", "doc", "text.pdf")
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class PaddleEngineTests(unittest.TestCase):
    """PaddleOCR on the GPU, with the reader faked: no GPU or model download needed."""

    def setUp(self):
        for module in (ocr, loader):
            engine = patch.object(module, 'OCR_ENGINE', 'paddle')
            engine.start()
            self.addCleanup(engine.stop)

    def fake_reader(self, boxes):
        # Boxes as PaddleOCR returns them: corner points, text and a confidence score.
        polys = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, y0, x1, y1, _, _ in boxes]
        result = {'rec_polys': polys, 'rec_texts': [b[4] for b in boxes], 'rec_scores': [b[5] for b in boxes]}
        return SimpleNamespace(predict=lambda path: [result])

    def test_boxes_become_lines_and_a_table_row_stays_one_line(self):
        # Skyguard p7: label and numbers are separate boxes at the same height.
        reader = self.fake_reader([(400, 100, 500, 130, '28', .99), (100, 102, 300, 128, 'CORRECT', .99),
                                   (600, 101, 700, 129, '31.24', .98), (100, 10, 600, 40, 'Demo/Test Result Summary', .97),
                                   (100, 200, 300, 230, 'ruined', .2)])  # Low confidence: dropped.
        with patch.object(ocr, '_paddle', return_value=reader):
            self.assertEqual(ocr._paddle_read('page.png'), 'Demo/Test Result Summary\nCORRECT 28 31.24')

    def test_two_columns_at_the_same_height_are_not_fused(self):
        # Tray Checker p4 (copy proof 2026-10-20): fused columns made answers drop "2 sec".
        reader = self.fake_reader([(0, 0, 300, 20, 'Facility inspection tim', .99), (320, 0, 400, 20, '100 ms', .99),
                                   (900, 0, 1300, 20, '2. ตรวจสอบได้เฉพาะจุด', .99), (0, 40, 200, 60, 'Process T/Time', .99),
                                   (320, 40, 420, 60, '2 sec/ea', .99)])
        with patch.object(ocr, '_paddle', return_value=reader):
            self.assertEqual(ocr._paddle_read('page.png').splitlines(),
                             ['Facility inspection tim', '100 ms', '2. ตรวจสอบได้เฉพาะจุด', 'Process T/Time 2 sec/ea'])

    def test_page_ocr_renders_once_and_needs_no_tesseract(self):
        reader = self.fake_reader([(0, 0, 100, 20, 'Camera 12 MP (Front)', .99)])
        with patch.object(ocr, '_paddle', return_value=reader), \
             patch.object(ocr.shutil, 'which', side_effect=lambda name: None if name == 'tesseract' else '/usr/bin/' + name), \
             patch.object(ocr, '_run', return_value='') as run:
            self.assertEqual(ocr.ocr_page('scan.pdf', 9), 'Camera 12 MP (Front)')
        self.assertEqual(run.call_count, 1)  # The render only; no Tesseract call.
        self.assertEqual(run.call_args.args[0][0], '/usr/bin/pdftoppm')

    def test_a_reader_that_cannot_start_is_a_clear_setup_error(self):
        with patch.object(ocr, '_PADDLE', None), patch.dict('sys.modules', {'paddleocr': None}):
            with self.assertRaisesRegex(ocr.OCRUnavailableError, 'RAG_OCR_ENGINE=tesseract'):
                ocr._paddle()

    def test_pages_with_pictures_are_read_once(self):
        image = SimpleNamespace(image=object())
        page = SimpleNamespace(extract_text=lambda: '', images=[image])
        reader = SimpleNamespace(is_encrypted=False, pages=[page])
        with patch('pypdf.PdfReader', return_value=reader), patch('pdfplumber.open'), \
             patch.object(loader, 'extract_layout', side_effect=lambda page, text: (text, {})), \
             patch.object(loader, 'check_ocr_available'), \
             patch.object(loader, 'ocr_page', return_value='Vision concept') as page_ocr, \
             patch.object(loader, 'ocr_images') as image_ocr:
            documents = loader.load_pdf_documents('scan.pdf', 'doc', 'scan.pdf')
        page_ocr.assert_called_once_with('scan.pdf', 1)
        image_ocr.assert_not_called()
        self.assertEqual((documents[0].page_content, documents[0].metadata['ocr_version']),
                         ('Vision concept', ocr.OCR_VERSION))
