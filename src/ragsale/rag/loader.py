"""Load PDF pages (including local OCR) as documents."""

from langchain_core.documents import Document
from .layout import extract_layout
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from types import SimpleNamespace

from .limits import MAX_PDF_PAGES
from .ocr import (OCR_ENGINE, OCR_VERSION, OCR_WORKERS, check_ocr_available, clean_ocr_lines, merge_page_text,
                  ocr_images, ocr_page)


def load_pdf_documents(path, document_id, filename):
    """Preserve native text and supplement scanned/mixed pages with OCR."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"Please upload PDFs with {MAX_PDF_PAGES} pages or fewer "
                             f"(this one has {len(reader.pages)}).")
        import pdfplumber

        documents, pages = [], []
        ocr_checked = False
        # Native text is read page by page here; OCR (about 95% of the time) runs on
        # OCR_WORKERS pages at once. Results are merged back in page order.
        with ThreadPoolExecutor(max_workers=OCR_WORKERS) as pool, pdfplumber.open(path) as layout_pdf:
            try:
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    text, layout_metadata = extract_layout(layout_pdf.pages[page_number - 1], text)
                    # A heading does not mean screenshot/diagram text was extracted.
                    images = page.images
                    needs_ocr = not text.strip() or bool(images)
                    futures = []
                    if needs_ocr:
                        if not ocr_checked:
                            check_ocr_available()
                            ocr_checked = True
                        # Bound the pages waiting for OCR: their decoded images use memory.
                        while sum(not f.done() for p in pages for f in p[4]) >= 2 * OCR_WORKERS:
                            wait([f for p in pages for f in p[4] if not f.done()], return_when=FIRST_COMPLETED)
                        # Two readings (2026-10-19): the whole rendered page reads titles and
                        # diagram labels that cut-out images garble; cut-out images (block mode
                        # for screenshots) keep table numbers the whole page loses.
                        futures = [pool.submit(ocr_page, path, page_number)]
                        # PaddleOCR reads the pictures within the rendered page; Tesseract
                        # also reads each cut-out picture (block mode keeps screenshot tables).
                        if images and OCR_ENGINE != "paddle":
                            # Decode here: the PDF reader is not shared with the OCR threads.
                            pictures = [SimpleNamespace(image=embedded.image) for embedded in images]
                            futures.insert(0, pool.submit(ocr_images, pictures))
                    pages.append((page_number, text, layout_metadata, needs_ocr, futures))
                for page_number, text, layout_metadata, needs_ocr, futures in pages:
                    method = "native_text"
                    if futures:
                        read = "\n".join(f.result() for f in futures)
                        text, method = merge_page_text(text, clean_ocr_lines(read))
                    if not text.strip():
                        continue
                    documents.append(Document(page_content=text, metadata={
                        **layout_metadata,
                        "document_id": document_id,
                        "source": filename,
                        "filename": filename,
                        "page": page_number,
                        "extraction_method": method,
                        "ocr_attempted": needs_ocr,
                        "ocr_version": OCR_VERSION if needs_ocr else "none",
                    }))
            except BaseException:
                for page in pages:  # One failed page fails the PDF; do not OCR the rest.
                    for f in page[4]:
                        f.cancel()
                raise
    except PyPdfError as error:
        raise ValueError("Could not read this PDF. Please upload a valid PDF.") from error
    if not documents:
        raise ValueError("No readable text found, even after OCR. Photos without text need vision descriptions.")
    return documents
