"""Number conditions in "which projects" questions, decided by Python, not the model.

"match rate below 99%" or "cycle time faster than 1 second per piece" become a
Condition (operator, value in a base unit, kind). Qwen only quotes each project's
stated value; Python reads the numbers in that quote, converts units and compares:
"0.2 sec/ea", "160ms" and "375 pieces/min" are all seconds per piece.
Counts of things ("more than 1 camera", "ใช้กล้อง 2 ตัว") are conditions too: kind "count", read
from the page by count_values.
"""
import re
import unicodedata
from dataclasses import dataclass

from . import rules
from .measures import COUNTED

NUMBER = r'\d+(?:,\d{3})*(?:\.\d+)?'

# (pattern, kind, factor to the kind's base unit). Rates are pieces per time and are
# turned into seconds per piece. Longer spellings come first so "ms" never reads as "m".
_PIECES = r'(?:pcs|pieces?|pc|ea|units?|bottles?|ชิ้น|ขวด)'
RATE_UNITS = [
    (_PIECES + r'\s*(?:/|per\s+)\s*(?:min(?:ute)?s?|นาที)', 60.0),
    (_PIECES + r'\s*(?:/|per\s+)\s*(?:hours?|hrs?|h|ชั่วโมง|ชม\.?)', 3600.0),
    (_PIECES + r'\s*(?:/|per\s+)\s*(?:s|secs?|seconds?|วินาที)', 1.0),
]
UNITS = [
    (r'ms|msec|millisec(?:ond)?s?|มิลลิวินาที', 'time', 0.001),
    (r'secs?|seconds?|s|วินาที', 'time', 1.0),
    (r'min(?:ute)?s?|นาที', 'time', 60.0),
    (r'days?|วัน', 'duration', 1.0),
    (r'weeks?|wks?|สัปดาห์|อาทิตย์', 'duration', 7.0),
    (r'months?|เดือน', 'duration', 30.0),
    (r'years?|yrs?|ปี', 'duration', 365.0),
    (r'%|percent|เปอร์เซ็นต์', 'percent', 1.0),
    (r'mm|millimet(?:er|re)s?|มม\.?|มิลลิเมตร|มิล', 'length', 1.0),
    (r'cm|centimet(?:er|re)s?|ซม\.?|เซนติเมตร', 'length', 10.0),
    (r'mp|megapixels?|ล้านพิกเซล', 'resolution', 1.0),
    (r'baht|thb|บาท|b\.', 'money', 1.0),
]
# Words that compare amounts. Speed words compare time: faster = less time per piece.
COMPARATORS = [
    (r'no more than|not more than|at most|up to|not exceeding|ไม่เกิน|<=|≤', '<=', 'amount'),
    (r'no less than|not less than|at least|minimum of|ไม่ต่ำกว่า|ไม่น้อยกว่า|อย่างน้อย|>=|≥', '>=', 'amount'),
    (r'faster than|quicker than|เร็วกว่า', '<', 'speed'),
    (r'slower than|ช้ากว่า', '>', 'speed'),
    (r'below|under|less than|lower than|fewer than|smaller than|shorter than|cheaper than'
     r'|ต่ำกว่า|น้อยกว่า|ไม่ถึง|สั้นกว่า|ถูกกว่า|เล็กกว่า|<', '<', 'amount'),
    (r'above|over|more than|higher than|greater than|larger than|longer than|bigger than'
     r'|more expensive than|exceeding|มากกว่า|สูงกว่า|ยาวกว่า|แพงกว่า|ใหญ่กว่า|เกิน|>', '>', 'amount'),
]
_END = r'(?![A-Za-z])'  # "s" must not be the start of "sensor"; Thai units need no boundary.
_UNIT_ALTERNATIVES = '|'.join(f'(?:{p})' for p, _ in RATE_UNITS) + '|' + '|'.join(f'(?:{p})' for p, _, _ in UNITS)
# "XX0,000 B." is a price the report hides on purpose: no value, not 0 (👎 2026-11-19).
_VALUE = re.compile(rf'(?<![Xx][Xx])(?<![\d.,])(?P<a>{NUMBER})(?:\s*(?:-|–|to|ถึง)\s*(?P<b>{NUMBER}))?\s*(?P<unit>{_UNIT_ALTERNATIVES}){_END}',
                    re.IGNORECASE)
_CONDITION = re.compile(rf'(?<![A-Za-z])(?P<cmp>{"|".join(p for p, _, _ in COMPARATORS)})\s*'
                        rf'(?P<a>{NUMBER})\s*(?P<unit>{_UNIT_ALTERNATIVES})?{_END}', re.IGNORECASE)
FLIP = {'<': '>', '>': '<', '<=': '>=', '>=': '<='}


@dataclass(frozen=True)
class Condition:
    op: str        # <, <=, >, >=, = on the base unit
    value: float   # in the base unit of `kind`
    kind: str      # time (seconds per piece), duration (days), percent, length (mm), resolution, money, count
    text: str      # the condition as the user wrote it, e.g. "below 99%"
    subject: str   # the criterion without the condition, e.g. "inspection match rate"
    things: tuple = ()  # count only: the counted thing's spellings, e.g. ('camera', 'cameras', 'กล้อง')


def _number(text):
    return float(text.replace(',', ''))


def _unit(unit):
    """(kind, factor, is_rate) for a unit as written."""
    unit = unit.strip().casefold()
    for pattern, factor in RATE_UNITS:
        if re.fullmatch(pattern, unit, re.IGNORECASE):
            return 'time', factor, True
    for pattern, kind, factor in UNITS:
        if re.fullmatch(pattern, unit, re.IGNORECASE):
            return kind, factor, False
    return None, None, False


# A unit the question leaves out, when the quantity it names has only one: a price is in baht
# and an accuracy in %. "Which project price more than 500,000" found nothing (👎 2026-11-19).
# Within a plausible range only: "price ... more than 2 cameras" is not 2 baht.
UNITLESS = {'money': (1000, float('inf')), 'percent': (0, 100)}


def parse_condition(text, unitless_kind=None):
    """The first "comparator number unit" in the text, or None. A unit is required:
    "below 99" alone does not say what is measured, unless `unitless_kind` (from the quantity
    the question names) is one of UNITLESS."""
    text = unicodedata.normalize('NFKC', text or '')
    # Questions write baht as a bare "B" ("more than 500,000 B", 👎 2026-11-19); reports write "B.".
    # Only here: in a report a bare "B" can be "Grade B".
    if rules.on('bare_b'):
        with_b = re.sub(r'(?<=\d)(\s*)B(?![A-Za-z.])', r'\1B.', text)
        if with_b != text:
            rules.fired('bare_b')
        text = with_b
    for match in _CONDITION.finditer(text):
        if not match['unit']:
            low, high = UNITLESS.get(unitless_kind, (None, None))
            if low is None or not low <= _number(match['a']) <= high:
                continue
            kind, factor, is_rate = unitless_kind, 1.0, False
        else:
            kind, factor, is_rate = _unit(match['unit'])
        if kind is None:
            continue
        op = next(op for pattern, op, _ in COMPARATORS if re.fullmatch(pattern, match['cmp'], re.IGNORECASE))
        style = next(s for pattern, _, s in COMPARATORS if re.fullmatch(pattern, match['cmp'], re.IGNORECASE))
        if style == 'speed' and kind not in {'time', 'duration'}:
            continue
        value = _number(match['a'])
        if is_rate:
            if value == 0:
                continue
            value = factor / value
            if style == 'amount':
                op = FLIP[op]  # "more than 100 pcs/min" means less time per piece.
        else:
            value *= factor
        subject = ' '.join((text[:match.start()] + ' ' + text[match.end():]).split()).strip(' ,.?:;')
        return Condition(op, value, kind, match.group(0).strip(), subject)
    return None


def fits_kind(value, kind):
    """A measured value needs a number, and any unit it names must be of `kind`:
    "label completeness inspection" is not an accuracy, nor is "0.2 sec/ea"; a bare
    "720,000-880,000" can be a price whose "B." is on the next line of the report."""
    if not re.search(r'\d', value or ''):
        return False
    if stated_matches(value, kind):
        return True
    return not any(stated_matches(value, other) for other in {k for _, k, _ in UNITS} | {'time'} if other != kind)


def stated_values(text, kind):
    """Every (low, high) value of `kind` in the text, in the base unit."""
    return [(low, high) for low, high, _ in stated_matches(text, kind)]


def stated_matches(text, kind):
    """Every (low, high, written text) value of `kind`: (99.87, 99.87, "99.87%")."""
    found = []
    for match in _VALUE.finditer(unicodedata.normalize('NFKC', text or '')):
        unit_kind, factor, is_rate = _unit(match['unit'])
        if unit_kind != kind:
            continue
        low = _number(match['a'])
        high = _number(match['b']) if match['b'] else low
        if is_rate:
            if not low or not high:
                continue
            low, high = factor / high, factor / low
        else:
            low, high = low * factor, high * factor
        found.append((min(low, high), max(low, high), match.group(0).strip()))
    return found


def meets(condition, low, high):
    """A range must meet the condition as a whole: "8-12 weeks" is not "under 10 weeks"."""
    tolerance = 1e-9 * max(1.0, abs(condition.value))
    return {'<': high < condition.value - tolerance, '<=': high <= condition.value + tolerance,
            '>': low > condition.value + tolerance, '>=': low >= condition.value - tolerance,
            '=': abs(low - condition.value) <= tolerance and abs(high - condition.value) <= tolerance}[condition.op]


def check_quote(condition, quote):
    """(True/False, values) when the quote states a comparable value; (None, []) otherwise.
    Any stated value meeting the condition counts: "160ms = 375 pieces/min" states one speed twice."""
    values = (count_values(quote, condition.things) if condition.kind == 'count'
              else stated_values(quote, condition.kind))
    if not values:
        return None, []
    return any(meets(condition, low, high) for low, high in values), values


# ---- Counts of things ---------------------------------------------------------------------------------
# "ใช้กล้อง 2 ตัว": in Thai a number after the counted thing is its count only with a counting word;
# "Camera 1,2,3" or "CAMERA 4 & 5" are camera numbers, not counts.
CLASSIFIERS = r'(?:ตัว|ชุด|อัน|เครื่อง|ดวง|หัว)'
_THAI = re.compile(r'[\u0E00-\u0E7F]')
_WORD_NUMBERS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
                 'nine': 9, 'ten': 10, 'หนึ่ง': 1, 'สอง': 2, 'สาม': 3, 'สี่': 4, 'ห้า': 5, 'หก': 6, 'เจ็ด': 7,
                 'แปด': 8, 'เก้า': 9, 'สิบ': 10}
# Up to two words between the number and the thing ("1 Line Scan Camera"), but not a joining word:
# in "1 for top view 1 for side view" or "2 cameras / 1 machine" the second number counts something else.
_BETWEEN = r'(?!(?:for|and|or|with|per|of|at|in|on|to|x)\b)[A-Za-z][\w-]*\s+'
# "At least 3 cameras", "กล้องมากกว่า 1 ตัว": a requirement, so an open range.
_AT_LEAST = r'at least|minimum(?: of)?|อย่างน้อย|ไม่ต่ำกว่า|ไม่น้อยกว่า'
_MORE_THAN = r'more than|over|มากกว่า|เกิน'
# A number with a unit is a measure, not a count: Bottle's "Installation of Camera & Lighting System 320 mm
# กล้อง" (a distance in a drawing) was read as 320 cameras (eval H39, 2026-11-27).
_NOT_A_MEASURE = rf'(?!\s*(?:%|(?:{_UNIT_ALTERNATIVES}){_END}))'
_COUNT = r'(?<![A-Za-z\d.,])(?P<n>\d+)(?![\d.,]?\d)(?!\s*\.(?!\d))'  # Not "1.5", "1,2" or the list item "2."


def _noun(things):
    """The spellings as one regex; Latin spellings are whole words ("camera" is not in "cameraman")."""
    spellings = sorted(things, key=len, reverse=True)
    return '(?:' + '|'.join(re.escape(t) if _THAI.search(t) else r'(?<![A-Za-z])' + re.escape(t) + r'(?![A-Za-z])'
                            for t in spellings) + ')'


def _doc_patterns(things):
    noun = _noun(things)
    before = rf'(?:(?P<pre>{_AT_LEAST}|{_MORE_THAN})\s*)?{_COUNT}{_NOT_A_MEASURE}\s*(?:{_BETWEEN}){{0,2}}{noun}(?P<up>\s*(?:or more|ขึ้นไป))?'
    after = rf'{noun}\s*(?:(?P<pre>{_AT_LEAST}|{_MORE_THAN})\s*)?(?P<n>\d+)\s*{CLASSIFIERS}(?P<up>\s*ขึ้นไป)?'
    return [re.compile(before, re.IGNORECASE), re.compile(after, re.IGNORECASE)]


def _field(things):
    """The report form's own field: "Number of cameras: 1 for top view 1 for side view"."""
    return re.compile(rf'(?:number of|no\.? of|จำนวน)\s*{_noun(things)}\s*:?(?P<rest>[^\n]*)', re.IGNORECASE)


def count_pattern(things):
    """A regex for a page that states a count of the thing, to find those pages on every project."""
    unnamed = [re.sub(r'\(\?P<\w+>', '(?:', p.pattern) for p in _doc_patterns(things)]
    unnamed.append(rf'(?:number of|no\.? of|จำนวน)\s*{_noun(things)}')
    return re.compile('|'.join(f'(?:{p})' for p in unnamed), re.IGNORECASE)


def count_values(text, things):
    """[(low, high)]: the total count of the thing the text states, or [] if it states none.
    Counts in one text add up: "1 camera for 1 production line (Top View). 3 Cameras for side view" is 4.
    "At least 3 cameras" is (3, inf); "more than 1" is (2, inf). Other counted things are not added:
    "1 camera and 2 Barcode scanners" is 1 camera."""
    if not things:
        return []
    text = unicodedata.normalize('NFKC', text or '')
    taken, low, open_range = [], 0, False
    for pattern in _doc_patterns(things):
        for match in pattern.finditer(text):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            taken.append(match.span())
            n = int(match['n'])
            pre = (match['pre'] or '').casefold()
            if pre:
                open_range = True
                if re.fullmatch(_MORE_THAN, pre, re.IGNORECASE):
                    n += 1
            if match['up']:
                open_range = True
            low += n
    if not taken:
        # The form's field with bare numbers: "Number of cameras: 1 for top view 1 for side view".
        others = _noun(tuple(t for group in COUNTED for t in group if t not in things))
        for field in _field(things).finditer(text):
            rest = field['rest']
            for match in re.finditer(_COUNT, rest):
                after = rest[match.end():]
                if re.match(rf'\s*(?:%|(?:{_UNIT_ALTERNATIVES}){_END}|{others})', after, re.IGNORECASE):
                    continue  # "2 Barcode scanners", "5 MP": another thing or a measure.
                taken.append(match.span())
                low += int(match['n'])
    if not taken:
        return []
    return [(float(low), float('inf') if open_range else float(low))]


def parse_count(text):
    """A count condition ("more than 1 camera", "กล้องมากกว่า 1 ตัว", "ใช้กล้อง 2 ตัว", "multiple cameras")
    for a thing of COUNTED, or None. No comparator means exactly that many."""
    text = unicodedata.normalize('NFKC', text or '').casefold()
    for word, number in _WORD_NUMBERS.items():
        text = re.sub(rf'(?<![a-z]){word}(?![a-z])' if word.isascii() else word, str(number), text)
    comparators = '|'.join(p for p, _, style in COMPARATORS if style == 'amount')
    best = None
    for group in COUNTED:
        noun = _noun(group)
        patterns = [
            rf'(?:(?P<cmp>{comparators})\s*)?{_COUNT}{_NOT_A_MEASURE}\s*(?:{_BETWEEN}){{0,2}}{noun}(?P<up>\s*(?:or more|ขึ้นไป))?',
            rf'{noun}\s*(?:(?P<cmp>{comparators})\s*)?(?P<n>\d+)\s*{CLASSIFIERS}(?P<up>\s*ขึ้นไป)?',
            rf'(?:multiple|several)\s+{noun}|{noun}\s*หลาย\s*{CLASSIFIERS}|หลาย\s*{noun}',
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match and (best is None or match.start() < best[0].start()):
                best = (match, group)
    if best is None:
        return None
    match, group = best
    groups = match.groupdict()
    if groups.get('n') is None:
        op, value = '>', 1.0  # "multiple cameras", "หลายตัว"
    else:
        value = float(groups['n'])
        cmp = groups.get('cmp')
        op = next(op for p, op, _ in COMPARATORS if re.fullmatch(p, cmp, re.IGNORECASE)) if cmp else '='
        if groups.get('up'):
            op = '>='
    return Condition(op, value, 'count', ' '.join(match.group(0).split()), group[0], group)
