"""Upload limits, shared by the website upload, the folder import and the PDF loader.

Change them with environment variables when starting the backend, e.g.
RAG_MAX_PDF_MB=100 RAG_MAX_PDF_PAGES=500. Large files are safe to accept since indexing
runs in the background queue with OCR on several pages at once; time grows with OCR
pages (about 0.5-1 s each), and memory is bounded by the pages waiting for OCR.
"""
import os

MAX_PDF_MB = max(1, int(os.getenv('RAG_MAX_PDF_MB', '200')))
MAX_PDF_BYTES = MAX_PDF_MB * 1024 * 1024
MAX_PDF_PAGES = max(1, int(os.getenv('RAG_MAX_PDF_PAGES', '1000')))
