"""Thai word splitting with PyThaiNLP (plan step 7, 2026-11-23).

Thai is written without spaces between words. Until now RagSale cut Thai text at every vowel or
tone mark (words("กระดุม") gave "กระด", "ม"), stripped job/verb/particle words as string prefixes
and suffixes (THAI_LEADING, THAI_TRAILING), and split questions into the longest pieces some page
contains (keyword_search.thai_terms). PyThaiNLP's dictionary splitter (newmm, offline) gives whole
words instead: "มีโปรเจคไหนบ้างที่ตรวจสิ่งแปลกปลอม" -> มี | โปรเจค | ไหน | บ้าง | ที่ | ตรวจ | สิ่งแปลกปลอม.
Grammar words come from PyThaiNLP's Thai stop-word list (1,030 words); FILLER adds the words of
the question template itself, which that list does not hold (job, project, inspect, check, and the
common typo "ใหม" for "ไหม").
"""
import re
from functools import lru_cache

THAI_RUN = re.compile(r'([฀-๿]+)')
# The question template: "งานตรวจกระดุม" (button inspection job), "โปรเจ็คไหนใช้ PLC" (which project uses
# a PLC), "อาหารใหม" (food? with a typo). Not content: what is asked about comes after them.
FILLER = frozenset({'งาน', 'โปรเจค', 'โปรเจ็ค', 'โปรเจก', 'โปรเจ็กต์', 'โครงการ', 'ตรวจ', 'ตรวจสอบ', 'ตรวจจับ',
                    'ตรวจเช็ค', 'เช็ค', 'ใช้', 'สรุป', 'ไหม', 'ใหม', 'มั้ย', 'ล่ะ', 'หรือเปล่า', 'หรือไม่', 'บ้าง'})


@lru_cache(maxsize=8192)
def split(run):
    """The words of one Thai run (no spaces), in order."""
    from pythainlp.tokenize import word_tokenize
    return tuple(w for w in word_tokenize(run, engine='newmm', keep_whitespace=False) if w.strip())


@lru_cache(maxsize=1)
def _stop_words():
    from pythainlp.corpus import thai_stopwords
    return frozenset(thai_stopwords()) | FILLER


def is_filler(word):
    """A Thai grammar word or a word of the question template."""
    return word in _stop_words()


def tokens(text):
    """Thai runs split into words; other text left as it is, in order."""
    out = []
    for i, part in enumerate(THAI_RUN.split(text)):
        if i % 2:
            out.extend(split(part))
        elif part:
            out.append(part)
    return out


def core(term):
    """A Thai term without the filler words before and after it: "งานตรวจกระดุม" -> "กระดุม",
    "อาหารใหม" -> "อาหาร", "เส้นผม" stays "เส้นผม" (two words, both content)."""
    words = split(term.strip()) if THAI_RUN.fullmatch(term.strip()) else ()
    start, end = 0, len(words)
    while start < end and is_filler(words[start]):
        start += 1
    while end > start and is_filler(words[end - 1]):
        end -= 1
    return ''.join(words[start:end]) or term.strip()


def content_words(term):
    """The Thai words of a term that are not filler, in order: "ฉลากสินค้า" -> ["ฉลาก", "สินค้า"]."""
    return [w for w in split(term.strip()) if not is_filler(w)] if THAI_RUN.fullmatch(term.strip()) else []
