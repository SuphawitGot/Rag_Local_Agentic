"""Small lexical companion to dense retrieval within the selected document scope."""

from .timing import timed

import math
import re
import unicodedata

from .thai_words import is_filler, split

STOP_WORDS = set('a an the is are was were what which how can you me please tell summarize summary of in on for to and or use uses used test report document project ใช้ หรือ อะไร อะไรบ้าง บ้าง สรุป'.split())


THAI = re.compile(r'[\u0e00-\u0e7f]')


def normalize(text):
    return unicodedata.normalize('NFKC', text).casefold()


def thai_terms(run, corpus):
    """The words of an unspaced Thai run that some page contains, without grammar and question words.

    Thai is written without spaces, so "มีโปรเจคไหนบ้างที่ตรวจสิ่งแปลกปลอม" was one search word that no
    page contains, and Preform's "ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน" got no keyword score (D6, 2026-11-16).
    Since step 7 (2026-11-23) PyThaiNLP splits it into words (... | ตรวจ | สิ่งแปลกปลอม); until then the
    pages served as the dictionary, longest piece first, and left tails such as "งที่" of "บ้างที่".
    """
    return [w for w in split(run) if len(w) >= 2 and not is_filler(w) and w in corpus]


@timed('Keyword search')
def keyword_rank(question, records):
    """Return IDs with positive lexical evidence, ranked with length-normalized TF/IDF."""
    q = normalize(question)
    tokens = re.findall(r'[a-z0-9]+(?:[-.][a-z0-9]+)*|[\u0e00-\u0e7f]+', q)
    if not tokens or not records:
        return []
    texts = [normalize(r['text']) for r in records]
    ranked = _rank(set(tokens), records, texts)
    runs = [t for t in tokens if THAI.match(t)]
    if ranked or not runs:
        return ranked
    # The question's own words are on no page. Thai is written without spaces, so a Thai run
    # is split into the pieces the pages contain. Only then: pieces are common words ("ใช้ไฟ",
    # "use light") and outranked H8's "backlight" pages when added to words that already match.
    corpus = '\n'.join(texts)
    return _rank({piece for run in runs for piece in thai_terms(run, corpus)}, records, texts)


def _rank(terms, records, texts):
    terms = {t for t in terms if t not in STOP_WORDS and len(t) > 1}
    if not terms:
        return []
    lengths = [max(1, len(text)) for text in texts]
    average = sum(lengths) / len(lengths)
    scores = [0.0] * len(records)
    for term in sorted(terms):
        # Match query terms literally; do not translate or expand vocabulary.
        frequencies = [text.count(term) if THAI.search(term)
                       else len(re.findall(r'(?<![a-z0-9])' + re.escape(term) + r'(?![a-z0-9])', text))
                       for text in texts]
        found = sum(freq > 0 for freq in frequencies)
        idf = math.log(1 + (len(records) - found + 0.5) / (found + 0.5))
        for i, freq in enumerate(frequencies):
            scores[i] += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths[i] / average))
    return [records[i]['id'] for i in sorted(range(len(records)), key=lambda i: (-scores[i], records[i]['id'])) if scores[i] > 0]
