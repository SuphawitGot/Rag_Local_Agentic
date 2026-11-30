"""Find a project title on a PDF's cover (page 1), decided by Python rules, not a model.

File names are whatever the uploader typed; the cover usually states the project.
Covers are often slides whose title is drawn as an image, and OCR of the cut-out
images garbles it ("Boutledlabekcompletenessrinsyecuion"), while OCR of the whole
rendered page reads it ("Bottle label completeness Inspection"). So: native text
lines with their font size first, the rendered page's OCR lines when that finds
nothing. The title becomes a second, automatic name that questions can use; it never
replaces the file name and the user does not pick it.
"""
import re
import unicodedata
from dataclasses import dataclass

from .index_health import junk_token_share

# "Topic : X", "Project X", "หัวข้อ: X". A label alone on its line titles the next line.
LABEL = re.compile(r'^\s*(?:topic|project\s+name|project|title|subject|หัวข้อ|ชื่อโครงการ|โครงการ|โปรเจค)'
                   r'(?![A-Za-z])\s*[:：\-–]?\s*(?P<rest>.*)$', re.IGNORECASE)
# Words that name the kind of document, not the project ("Vision Proposal Report").
DOC_TYPE_WORDS = {'vision', 'proposal', 'report', 'test', 'document', 'presentation', 'concept', 'design',
                  'revise', 'revision', 'rev', 'draft', 'final', 'version', 'ver', 'v', 'and'}
# Company lines, including OCR misreads of "Co., Ltd." such as "Co., Led.".
COMPANY = re.compile(r'\b(?:co\.?\s*,?\s*l\w{1,2}d\b|company|limited|inc\.|corp\.?|www\.|https?:|tel\b|e-?mail\b|mail:)|@',
                     re.IGNORECASE)
CONTINUES = re.compile(r'(?:\b(?:and|or|of|for|the|with|by|to)|[&,\-–/])\s*$', re.IGNORECASE)
MAX_TITLE = 120


@dataclass(frozen=True)
class Line:
    text: str
    size: float | None  # Font size for native text; None for OCR lines.
    top: float


def _words(text):
    return re.findall(r'[^\W\d_]{2,}', unicodedata.normalize('NFKC', text))


def readable(text):
    """Real words, not OCR junk: at least two words of 2+ letters and few junk tokens."""
    return (len(_words(text)) >= 2 and junk_token_share(text) < 0.25
            and sum(ch.isalpha() for ch in text) >= 0.6 * len(text.replace(' ', '')))


def _title_like(text):
    return (readable(text) and not COMPANY.search(text)
            and not all(w.casefold() in DOC_TYPE_WORDS for w in _words(text)))


def _clean(text):
    text = ' '.join(unicodedata.normalize('NFKC', text).split()).strip(' :-–|[]')
    return text[:MAX_TITLE].rstrip()


def native_lines(page):
    """pdfplumber text lines with their median character size."""
    lines = []
    for row in page.extract_text_lines(return_chars=True):
        sizes = sorted(ch['size'] for ch in row['chars'] if ch['text'].strip())
        if sizes and row['text'].strip():
            lines.append(Line(row['text'], round(sizes[len(sizes) // 2], 1), row['top']))
    return lines


def ocr_lines(text):
    return [Line(t, None, i) for i, t in enumerate(text.splitlines()) if t.strip()]


def _with_continuation(lines, i, text):
    """Join the next line when the title runs on: "... controller and" + "logging"."""
    following = lines[i + 1] if i + 1 < len(lines) else None
    if following and CONTINUES.search(text) and (lines[i].size is None or following.size == lines[i].size):
        return text + ' ' + following.text
    return text


def pick_title(lines):
    """(title, rule) or (None, None). Rules, in order:
    1. a labelled line ("Topic : X", "Project X"), or the line after a bare label;
    2. native text: the largest-font title-like line; OCR: the first title-like line."""
    ordered = sorted(lines, key=lambda line: line.top)
    for i, line in enumerate(ordered):
        match = LABEL.match(line.text)
        if not match:
            continue
        rest = match['rest'].strip()
        if not rest and i + 1 < len(ordered):  # "PROJECT" on its own line, title below.
            rest, i = ordered[i + 1].text, i + 1
        title = _clean(_with_continuation(ordered, i, rest))
        if _title_like(title):
            return title, 'label'
    if ordered and ordered[0].size is not None:
        for line in sorted(ordered, key=lambda line: -line.size):
            i = ordered.index(line)
            title = _clean(_with_continuation(ordered, i, line.text))
            if _title_like(title):
                return title, 'largest_font'
        return None, None
    for i, line in enumerate(ordered):
        title = _clean(_with_continuation(ordered, i, line.text))
        if _title_like(title):
            return title, 'first_ocr_line'
    return None, None


def cover_title(path, ocr=None):
    """Suggested project title from page 1: {'title', 'rule', 'source'}; title None if unsure.
    `ocr(path, page_number)` renders and reads the page (default: the app's local OCR)."""
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        if not pdf.pages:
            return {'title': None, 'rule': None, 'source': None}
        title, rule = pick_title(native_lines(pdf.pages[0]))
    if title:
        return {'title': title, 'rule': rule, 'source': 'text'}
    if ocr is None:
        from .ocr import ocr_page
        def ocr(pdf, page):  # The cover title reads the sparse lines only, as before.
            return ocr_page(pdf, page, rows=False)
    title, rule = pick_title(ocr_lines(ocr(str(path), 1)))
    return {'title': title, 'rule': rule, 'source': 'ocr' if title else None}


def fill_missing(upload_dir, read_all=False, read=None):
    """Read covers of indexed documents that have no stored cover result (or all of them).
    Returns rows of (filename, found); documents without a saved PDF are skipped."""
    from pathlib import Path
    from .projects import cover_titles, remember_cover_title
    from .vector_store import list_documents
    read = read or remember_cover_title
    known = {} if read_all else cover_titles()
    rows = []
    for doc in list_documents():
        path = Path(upload_dir) / f"{doc['document_id']}.pdf"
        if doc['document_id'] in known or not path.is_file():
            continue
        rows.append((doc['filename'], read(doc['document_id'], path)))
    return rows


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Store cover titles for indexed documents that have none yet.')
    parser.add_argument('--all', action='store_true', help='Read every cover again')
    args = parser.parse_args()
    for filename, found in fill_missing(Path(__file__).resolve().parents[3] / 'uploads', args.all):
        print(f"{filename} -> {found['title'] or '(no title found)'}  [{found['rule'] or '-'}, {found['source'] or '-'}]")


if __name__ == '__main__':
    main()
