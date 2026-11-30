"""Local English/Thai OCR. No document content is sent to an external service."""

import argparse
import importlib.util
import json
import logging
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock, Semaphore
import unicodedata
from difflib import SequenceMatcher


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_OCR = PROJECT_ROOT / ".tools" / "ocr"
# Tesseract runs single-threaded (OMP_THREAD_LIMIT=1 below), so pages OCR'd side by side
# use the other cores: on a 4-core PC, 4 pages at once read 3.3x faster than one at a time
# (2026-10-16, Nexo pages). The default leaves one core for chat; RAG_OCR_WORKERS overrides.
OCR_WORKERS = max(1, int(os.getenv("RAG_OCR_WORKERS", "3")))
_OCR_SLOT = Semaphore(OCR_WORKERS)
# PaddleOCR (PP-OCRv5 Thai model: Thai, English, numbers) on the GPU reads the rendered page
# once. In a bake-off on 10 hard pages (2026-10-20) it found 21/22 known facts in 0.77 s per
# page; Tesseract on the CPU found 20/22 in 4.1 s and needs three readings per page.
# On a re-indexed copy of all data (32 documents): 8.2 min instead of 23.6, OCR junk 2.3%
# instead of 13.6%, evaluation 24/29 + 12/15 (Tesseract 25/29 + 12/15). Default when installed;
# RAG_OCR_ENGINE=tesseract keeps the CPU engine, e.g. on a PC without an NVIDIA GPU.
OCR_ENGINE = os.getenv("RAG_OCR_ENGINE") or ("paddle" if importlib.util.find_spec("paddleocr") else "tesseract")
OCR_VERSION = "paddle-ppocrv5-th-v2" if OCR_ENGINE == "paddle" else "images+page-rows-v5"
PADDLE_MIN_SCORE = 0.5
_PADDLE, _PADDLE_LOCK = None, Lock()
logger = logging.getLogger(__name__)


def _image_psm(image):
    """Wide diagram-like images benefit from sparse labels; compact screenshots
    retain block mode to keep metric/table rows together. This geometry heuristic
    is not a semantic diagram classifier and must be evaluated on new layouts.
    """
    return "11" if image.width / image.height >= 1.8 else "6"


def _prepare_image(image, *, upscale=True):
    """Enlarge small labels, while bounding the longest side and memory use."""
    from PIL import Image

    rgb = image.convert("RGB")
    scale = min(2.0 if upscale else 1.0, 4000 / max(rgb.size))
    size = tuple(max(1, round(dimension * scale)) for dimension in rgb.size)
    if size == rgb.size:
        return rgb
    resized = rgb.resize(size, Image.Resampling.LANCZOS)
    rgb.close()
    return resized



class OCRUnavailableError(RuntimeError):
    """The server needs an OCR executable or language pack installed."""


def _runtime(tesseract=True):
    executable = shutil.which("tesseract")
    environment = os.environ.copy()
    if not executable and (LOCAL_OCR / "usr/bin/tesseract").is_file():
        executable = str(LOCAL_OCR / "usr/bin/tesseract")
        environment["LD_LIBRARY_PATH"] = ":".join(filter(None, [
            str(LOCAL_OCR / "usr/lib/x86_64-linux-gnu"),
            environment.get("LD_LIBRARY_PATH"),
        ]))
        environment["TESSDATA_PREFIX"] = str(LOCAL_OCR / "usr/share/tesseract-ocr/5/tessdata")
    environment["OMP_THREAD_LIMIT"] = "1"
    renderer = shutil.which("pdftoppm")
    if not renderer or (tesseract and not executable):
        raise OCRUnavailableError(
            "OCR is unavailable. Install tesseract-ocr, tesseract-ocr-eng, "
            "tesseract-ocr-tha and poppler-utils on the backend (see README)."
        )
    return executable, renderer, environment


def _run(command, *, environment, timeout):
    try:
        return subprocess.run(command, env=environment, capture_output=True,
                              text=True, check=True, timeout=timeout).stdout
    except FileNotFoundError as error:
        raise OCRUnavailableError("An OCR dependency is missing. See the OCR setup in README.") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("PDF OCR timed out. Try a smaller PDF or fewer pages.") from error
    except subprocess.CalledProcessError as error:
        # Keep detailed executable output in the server exception, not the API response.
        raise ValueError("PDF OCR failed. Check the PDF and backend OCR installation.") from error


def _paddle():
    """The PaddleOCR reader, loaded once (about 2-3 GB of GPU memory)."""
    global _PADDLE
    if _PADDLE is None:
        try:
            from paddleocr import PaddleOCR
            # Without a size limit the detector found nothing on a 4000 px cover page.
            _PADDLE = PaddleOCR(lang="th", use_doc_orientation_classify=False, use_doc_unwarping=False,
                                use_textline_orientation=False, text_det_limit_type="max",
                                text_det_limit_side_len=2560)
        except Exception as error:
            logger.exception("PaddleOCR could not start")
            raise OCRUnavailableError("The GPU OCR engine could not start. Check the NVIDIA driver, or "
                                      "start the backend with RAG_OCR_ENGINE=tesseract (see README).") from error
    return _PADDLE


# A table value: a number with an optional short unit ("28", "31.24", "2 sec/ea", "99.87%").
_VALUE = re.compile(r'^[-+(]?\d[\d.,:/%]*\s*[^\W\d_]{0,6}[/%)\w]{0,4}$')


def lines_from_boxes(boxes):
    """Text boxes (x0, y0, x1, y1, text) to lines. Boxes at the same height (vertical spans
    overlap by more than half) form a table row only when a label is followed by values alone
    ("CORRECT 28 31.24 46.18"); otherwise each box is its own line, so two columns of a slide
    are never fused ("Facility inspection 100 ms 2. ตรวจสอบได้…" made answers drop facts)."""
    rows = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        for row in rows:
            top, bottom = row["y"]
            if min(box[3], bottom) - max(box[1], top) > 0.5 * min(box[3] - box[1], bottom - top):
                row["boxes"].append(box)
                row["y"] = (min(box[1], top), max(box[3], bottom))
                break
        else:
            rows.append({"y": (box[1], box[3]), "boxes": [box]})
    lines = []
    for row in rows:
        texts = [b[4].strip() for b in sorted(row["boxes"], key=lambda b: b[0])]
        if len(texts) > 1 and all(_VALUE.match(t) for t in texts[1:]):
            lines.append(" ".join(texts))
        else:
            lines.extend(texts)
    return "\n".join(lines)


def _paddle_read(image_path):
    with _PADDLE_LOCK:  # One page at a time on the GPU, so chat keeps its share.
        result = _paddle().predict(image_path)[0]
    boxes = [(float(min(x for x, _ in poly)), float(min(y for _, y in poly)),
              float(max(x for x, _ in poly)), float(max(y for _, y in poly)), text)
             for poly, text, score in zip(result["rec_polys"], result["rec_texts"], result["rec_scores"])
             if text.strip() and score >= PADDLE_MIN_SCORE]
    return lines_from_boxes(boxes)


def check_ocr_available():
    if OCR_ENGINE == "paddle":
        _runtime(tesseract=False)
        _paddle()
        return
    executable, _, environment = _runtime()
    try:
        output = _run([executable, "--list-langs"], environment=environment, timeout=10)
    except ValueError as error:
        raise OCRUnavailableError("The OCR engine could not start. See the OCR setup in README.") from error
    missing = {"eng", "tha"} - set(output.splitlines())
    if missing:
        raise OCRUnavailableError(
            "OCR language packs are missing: " + ", ".join(sorted(missing))
            + ". Install tesseract-ocr-eng and tesseract-ocr-tha."
        )


def ocr_page(path, page_number, rows=True):
    """Render one page at 300 DPI and read it whole ("sparse text" mode). It reads titles
    and diagram labels that cut-out images garble, but misses numbers in screenshot
    tables, so pages with images are read both ways.

    Sparse mode puts every word on its own line, so a table drawn as separate shapes
    ("CORRECT" beside "28 31.24") loses which number is whose. With `rows`, the same image
    is also read in block mode and only its clean table rows are added (table_rows)."""
    executable, renderer, environment = _runtime(tesseract=OCR_ENGINE != "paddle")
    # One page at a time, bounded raster size, bounded subprocess duration.
    with _OCR_SLOT, tempfile.TemporaryDirectory(prefix="ragsale-ocr-") as directory:
        prefix = str(Path(directory) / "page")
        # PaddleOCR reads at most 2560 px, so a larger page is only slower to render (rendering
        # was 75% of PaddleOCR's page time at 4000 px, 2026-10-20).
        _run([renderer, "-f", str(page_number), "-l", str(page_number),
              "-singlefile", "-r", "300", "-scale-to", "2560" if OCR_ENGINE == "paddle" else "4000", "-png",
              str(Path(path).resolve()), prefix], environment=environment, timeout=60)
        if OCR_ENGINE == "paddle":
            return _paddle_read(prefix + ".png")  # Pictures are part of the rendered page.
        read = [_run([executable, prefix + ".png", "stdout", "-l", "eng+tha",
                      "--psm", psm], environment=environment, timeout=120).strip()
                for psm in (("11", "6") if rows else ("11",))]
    return "\n".join(filter(None, [read[0], *(table_rows(text) for text in read[1:])]))


def ocr_images(images):
    """Read diagram/screenshot labels using a bounded layout heuristic.

    Upscaling helps recognition of small raster labels, but cannot restore details
    missing from the original. Sparse text mode does not infer diagram connections.
    """
    executable, _, environment = _runtime()
    if len(images) > 100:
        raise ValueError("This PDF page has too many images for synchronous OCR (maximum 100).")
    texts = []
    with _OCR_SLOT, tempfile.TemporaryDirectory(prefix="ragsale-ocr-") as directory:
        image_path = str(Path(directory) / "image.png")
        for embedded in images:
            # pypdf uses Pillow to decode PDF images, including their masks.
            segmentation = _image_psm(embedded.image)
            # Preserve the established compact screenshot path; interpolation
            # can damage small UI fonts even when sparse diagrams benefit.
            with _prepare_image(embedded.image, upscale=segmentation == "11") as image:
                image.save(image_path)
            text = _run([executable, image_path, "stdout", "-l", "eng+tha",
                         "--psm", segmentation], environment=environment, timeout=120).strip()
            if text:
                texts.append(text)
    return "\n\n".join(texts)



def _normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def junk_token(token):
    """A lone character other than 0-9, or a token without letters/digits ("ร", "๑", "«6",
    "—"). A lone Thai digit in OCR output is almost always noise from a picture."""
    return (len(token) == 1 and token not in '0123456789') or not re.search(r'[^\W_]', token)


def junk_token_share(text):
    tokens = text.split()
    return sum(junk_token(t) for t in tokens) / len(tokens) if tokens else 0.0


# A table cell such as "95.417 %", "560,000" or "0.4 sec" is worth keeping on its own line.
_NUMBER = re.compile(r'^[(\[]?\d[\d,]*(\.\d+)?\s*(%|mm|cm|mp|ms|s|sec|min|b\.?|thb|baht|pcs|ea|°c?)?[)\]:;,.]*$', re.I)


def _useful(token):
    """A real word (3+ letters, Thai too) or a real number (2+ digits)."""
    return (len(re.findall(r'[A-Za-z]', token)) >= 3 or len(re.findall(r'[\u0e00-\u0e7f]', token)) >= 3
            or (_NUMBER.match(token) is not None and len(re.sub(r'\D', '', token)) >= 2))


def clean_ocr_lines(text):
    """Keep OCR lines that hold a real word or number and are not mostly junk tokens
    ("CogJob2: ACCEPT" and "95.417 %" stay, "ryvyy น เ Se ซะ" goes). With both readings
    (cut-out images + whole page) on the six noisiest reports (2026-10-19), junk in the
    added OCR text fell from 48% to 20% while new real words rose 68% and numbers 45%."""
    kept = []
    for line in text.splitlines():
        # "95.417 %": a symbol unit after a number belongs to it, it is not junk.
        scored = re.sub(r'(\d)\s+(%|°C?)(?=\s|$)', r'\1\2', line)
        tokens = scored.split()
        if tokens and any(_useful(t) for t in tokens) and junk_token_share(scored) < 0.5:
            kept.append(line.strip())
    return "\n".join(kept)


def table_rows(text):
    """Lines that are table rows: a real word and a real number together ("CORRECT 28 31.24
    46.18"), under 25% junk, and at least half real words/numbers. Block mode keeps table
    rows but packs picture noise into long lines; these rules keep the first and drop the
    second. On all 494 OCR pages (2026-10-20) adding them to the sparse reading kept 24% more
    label+number lines and 9% more numbers with the junk share unchanged (12.5%)."""
    kept = []
    for line in text.splitlines():
        scored = re.sub(r'(\d)\s+(%|°C?)(?=\s|$)', r'\1\2', line)
        tokens = scored.split()
        words = [t for t in tokens if _useful(t) and not _NUMBER.match(t)]
        numbers = [t for t in tokens if _NUMBER.match(t) and len(re.sub(r'\D', '', t)) >= 2]
        if (words and numbers and junk_token_share(scored) < 0.25
                and sum(_useful(t) for t in tokens) >= len(tokens) / 2):
            kept.append(line.strip())
    return "\n".join(kept)


def _near_duplicate(key, known_keys):
    """An OCR line that misreads a line already kept: "Customer: Bright Cirruit
    Cechnology" for "Customer: Bright Circuit Technology" (decorative fonts re-read by
    the whole-page OCR). 80% alike by difflib, compared on normalized text. The same
    wording with other numbers is another fact, not a misread: "Camera 12 MP (Front)" is
    91% like "Camera 5 MP (Front)" (live 2026-10-20: ACME lost a camera). A garbled copy
    changes the wording too ("ISP°C-CA-C1O casa 2" for "IPC-A-610 class 2")."""
    numbers, wording = re.findall(r'\d+', key), re.sub(r'\d+', '', key)
    for other in known_keys:
        if (re.findall(r'\d+', other) != numbers
                and SequenceMatcher(None, wording, re.sub(r'\d+', '', other)).ratio() >= 0.9):
            continue
        matcher = SequenceMatcher(None, key, other)
        if matcher.real_quick_ratio() >= 0.8 and matcher.quick_ratio() >= 0.8 and matcher.ratio() >= 0.8:
            return True
    return False


def merge_page_text(native_text, ocr_text):
    """Keep native text; add OCR lines not already present. Exact and near duplicates of a
    kept line are skipped, so native text wins over OCR, and the first OCR reading (cut-out
    images, which keeps table numbers) wins over the whole-page reading."""
    native_text = native_text.strip()
    native_normalized = _normalized(native_text)
    known_lines = [_normalized(line) for line in native_text.splitlines() if line.strip()]
    additions = []
    for line in ocr_text.splitlines():
        key = _normalized(line)
        # Short numeric cells must not disappear just because their digits
        # happen to occur somewhere else in the native page text.
        already_present = key in known_lines or (len(key) >= 20 and key in native_normalized)
        if key and not already_present and not (len(key) >= 8 and _near_duplicate(key, known_lines)):
            additions.append(line.strip())
            known_lines.append(key)
    if not native_text:
        return "\n".join(additions), "ocr"
    if not additions:
        return native_text, "native_text"
    return native_text + "\n\n[Additional OCR text]\n" + "\n".join(additions), "native_text+ocr"


def main():
    parser = argparse.ArgumentParser(description="Preview PDF extraction without embedding or writing to Chroma.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .loader import load_pdf_documents

    documents = load_pdf_documents(args.pdf, "preview", args.pdf.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([
        {"text": document.page_content, "metadata": document.metadata}
        for document in documents
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(documents)} pages with text to {args.output}")


if __name__ == "__main__":
    main()
