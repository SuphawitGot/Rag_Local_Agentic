"""Words documents use for the same measured quantity, for number questions.

"Which projects have accuracy above 90%?" must also find "Inspection Match rate(%):
99.87%": the reports name one quantity several ways. Edit these groups when reports
use a new wording. A term only counts when it appears in a line that also states a
number with a fitting unit, so a group may hold several wordings safely.

Deliberately left out: "facility inspection time" (a part of the cycle, not the
cycle time) and "inspection rate that the customer need" (a requirement, not a result).
"""
MEASURES = (
    ('accuracy', 'inspection match rate', 'match rate', 'detection accuracy', 'detection rate',
     'recognition rate', 'ความแม่นยำ', 'ความถูกต้อง', 'อัตราการตรวจจับ'),
    ('cycle time', 't/time', 'tact time', 'takt time', 'process time', 'รอบเวลา'),
    ('lead time', 'delivery time', 'ระยะเวลาส่งมอบ'),
    ('price', 'cost', 'budget', 'ราคา', 'งบประมาณ'),
)


# Wordings of a different quantity that reports put next to the asked one. A quote naming
# one of these and none of the group's own wordings states the other quantity: qwen3:14b
# quoted "Facility inspection time: 0.3 sec" as Suace dispenser's cycle time, whose
# "Process T/Time" has no value, and "inspection time: 0.8 sec" for Test Report ยา, whose
# cycle time is 25 pcs/min (H14, 2026-11-16).
OTHER_QUANTITIES = {'cycle time': ('inspection time',)}


# Things a question counts ("more than 1 camera", "ใช้กล้อง 2 ตัว"), each with its spellings in both
# languages; the first is its name. A count question names one of these, and Python reads the count
# on each page ("Number of cameras: 2 cameras", "ใช้กล้อง 3 ตัว", "1 for top view 1 for side view")
# instead of trusting the model's quote (👎 2026-11-27: "2." of a numbered list was taken as 2 cameras).
# Edit these groups when people count something else. Not "pc"/"pcs": reports write pieces that way.
COUNTED = (
    ('camera', 'cameras', 'กล้อง'),
    ('lens', 'lenses', 'เลนส์'),
    ('light', 'lights', 'lighting', 'ไฟ'),
    ('robot', 'robots', 'หุ่นยนต์'),
    ('computer', 'computers', 'คอมพิวเตอร์'),
    ('sensor', 'sensors', 'เซนเซอร์', 'เซ็นเซอร์'),
    ('scanner', 'scanners', 'เครื่องสแกน'),
)


def names_other_quantity(line, group):
    others = OTHER_QUANTITIES.get(group[0], ()) if group else ()
    return names_measure(line, others) and not names_measure(line, group)


# The kind of number each group states (numeric_condition kinds), so a comparison only
# accepts e.g. a percentage as an accuracy.
KINDS = {'accuracy': 'percent', 'cycle time': 'time', 'lead time': 'duration', 'price': 'money'}


def measure_kind(group):
    return KINDS.get(group[0]) if group else None


def _flat(text):
    return ' '.join((text or '').casefold().split())


def measure_terms(*texts):
    """The wordings of the quantity a question asks about, or () if none is known."""
    asked = ' '.join(_flat(t) for t in texts)
    return next((group for group in MEASURES if any(term in asked for term in group)), ())


def asked_terms(group, *texts):
    """The group's wordings the user wrote: these are read before the other wordings, so
    "match rate below 99%" uses Nexo's "Inspection Match rate: 99.87%", not its
    "Image detection accuracy: 96%"."""
    asked = ' '.join(_flat(t) for t in texts)
    return tuple(term for term in group if term in asked)


def names_measure(line, terms):
    return any(term in _flat(line) for term in terms)


def first_term(line, terms):
    """The first of `terms` (in order) that the line uses, or None."""
    flat = _flat(line)
    return next((term for term in terms if term in flat), None)
