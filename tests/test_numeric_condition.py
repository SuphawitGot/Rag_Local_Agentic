import unittest

from ragsale.rag.numeric_condition import check_quote, count_values, parse_condition, parse_count


class ParseConditionTests(unittest.TestCase):
    def test_comparators_units_and_subject(self):
        rate = parse_condition('inspection match rate below 99%')
        self.assertEqual((rate.op, rate.value, rate.kind, rate.subject), ('<', 99.0, 'percent', 'inspection match rate'))
        speed = parse_condition('process cycle time faster than 1 second per piece')
        self.assertEqual((speed.op, speed.value, speed.kind), ('<', 1.0, 'time'))
        self.assertEqual(speed.text, 'faster than 1 second')
        price = parse_condition('ราคาไม่เกิน 600,000 บาท')
        self.assertEqual((price.op, price.value, price.kind, price.subject), ('<=', 600000.0, 'money', 'ราคา'))
        self.assertEqual(parse_condition('lead time shorter than 3 months').value, 90.0)
        self.assertEqual(parse_condition('camera at least 5MP').op, '>=')
        self.assertEqual(parse_condition('รอบเวลาน้อยกว่า 1 วินาที').kind, 'time')

    def test_more_pieces_per_minute_means_less_time_per_piece(self):
        condition = parse_condition('Which projects inspect more than 100 pcs/min?')
        self.assertEqual((condition.op, condition.kind), ('<', 'time'))
        self.assertAlmostEqual(condition.value, 0.6)

    def test_no_condition_without_comparator_number_and_unit(self):
        self.assertIsNone(parse_condition('Which projects use a PLC?'))
        self.assertIsNone(parse_condition('light cover 5mm'))   # "over" inside "cover" is not a comparator
        self.assertIsNone(parse_condition('match rate below 99'))  # No unit: what is measured?


class FitsKindTests(unittest.TestCase):
    def test_measured_values_need_a_number_and_no_other_unit(self):
        from ragsale.rag.numeric_condition import fits_kind
        self.assertFalse(fits_kind('label completeness inspection', 'percent'))  # Live Cocopure "accuracy".
        self.assertFalse(fits_kind('0.2 sec/ea', 'percent'))
        self.assertTrue(fits_kind('99.87%', 'percent'))
        self.assertTrue(fits_kind('720,000-880,000', 'money'))  # Unit on the report's next line.
        self.assertTrue(fits_kind('Price 560,000 B. (Exclude VAT)', 'money'))


class CheckQuoteTests(unittest.TestCase):
    # Quotes copied from the stored chunks of the indexed projects.
    def test_cycle_time_in_mixed_units(self):
        faster = parse_condition('faster than 1 second per piece')
        self.assertTrue(check_quote(faster, 'Process T/Time: 0.2 sec/ea')[0])          # Flange
        self.assertTrue(check_quote(faster, 'Total cycle time 500ml: Program + Sensor & PLC = '
                                            '110 + 50 = 160ms = 375 pieces/min')[0])  # Cocopure
        self.assertFalse(check_quote(faster, 'Process T/Time: 6sec, 600ea/h')[0])     # ACME
        self.assertFalse(check_quote(faster, 'Process T/Time: 25 pcs/min')[0])        # 2.4 s each
        self.assertFalse(check_quote(faster, 'Process T/Time: 2 sec/ea')[0])          # Tray Checker

    def test_percent_and_missing_value(self):
        below = parse_condition('below 99%')
        self.assertEqual(check_quote(below, 'Inspection Match rate(%): 98%'), (True, [(98.0, 98.0)]))
        self.assertFalse(check_quote(below, 'Inspection Match rate(%): 99.87%')[0])
        self.assertEqual(check_quote(below, 'Inspection Match rate(%): -'), (None, []))
        self.assertEqual(check_quote(below, 'Process T/Time: 2 sec/ea'), (None, []))  # Wrong kind of number.

    def test_a_range_must_meet_the_condition_as_a_whole(self):
        under = parse_condition('lead time shorter than 10 weeks')
        self.assertFalse(check_quote(under, 'Lead time about 7-11 WKs after PO')[0])
        self.assertTrue(check_quote(parse_condition('shorter than 13 weeks'), 'Lead time about 7-11 WKs after PO')[0])
        self.assertTrue(check_quote(parse_condition('price below 600,000 baht'), 'Price 560,000 B. (Exclude VAT)')[0])


class PriceQuestionTests(unittest.TestCase):
    # 👎 2026-11-19: "Which project price more than 500,000" and "... 500,000 B" found nothing,
    # though Tray Checker states "Price 560,000 B." on page 13.
    def test_a_bare_b_after_a_number_is_baht_in_a_question(self):
        price = parse_condition('Which project price more than 500,000 B')
        self.assertEqual((price.op, price.value, price.kind), ('>', 500000.0, 'money'))
        self.assertTrue(check_quote(price, 'Price 560,000 B. (Exclude VAT)')[0])

    def test_a_price_or_accuracy_without_a_unit_takes_the_quantitys_unit(self):
        self.assertIsNone(parse_condition('Which project price more than 500,000'))
        price = parse_condition('Which project price more than 500,000', unitless_kind='money')
        self.assertEqual((price.value, price.kind), (500000.0, 'money'))
        self.assertEqual(parse_condition('accuracy below 99', unitless_kind='percent').kind, 'percent')
        # Only a plausible amount: "more than 2 cameras" is not a price; other quantities need a unit.
        self.assertIsNone(parse_condition('price of projects with more than 2 cameras', unitless_kind='money'))
        self.assertIsNone(parse_condition('cycle time below 2', unitless_kind='time'))

    def test_a_hidden_price_states_no_value(self):
        price = parse_condition('price more than 500,000 baht')
        self.assertEqual(check_quote(price, 'Price XX0,000 B. (Exclude VAT)'), (None, []))
        self.assertEqual(check_quote(price, 'Estimate Price xx0,000 B.'), (None, []))
        self.assertTrue(check_quote(price, '720,000-880,000 B. (Exclude VAT)')[0])


CAMERA = ('camera', 'cameras', 'กล้อง')


class CountTests(unittest.TestCase):
    """Counts of things (👎 2026-11-27, "โปรเจคไหนใช้กล้องมากกว่า 1 ตัวบ้าง" / "ใช้กล้อง 2 ตัว")."""
    def test_count_questions(self):
        cases = {'โปรเจคไหนใช้กล้องมากกว่า 1 ตัวบ้าง': ('>', 1.0, 'กล้องมากกว่า 1 ตัว'),
                 'โปรเจคไหนใช้กล้อง 2 ตัวบ้าง': ('=', 2.0, 'กล้อง 2 ตัว'),
                 'Which projects use more than one camera?': ('>', 1.0, 'more than 1 camera'),
                 'uses 2 cameras': ('=', 2.0, '2 cameras'),
                 'กล้อง 3 ตัวขึ้นไป': ('>=', 3.0, 'กล้อง 3 ตัวขึ้นไป'),
                 'at least 3 cameras': ('>=', 3.0, 'at least 3 cameras'),
                 'projects with multiple cameras': ('>', 1.0, 'multiple cameras'),
                 'ใช้กล้องสองตัว': ('=', 2.0, 'กล้อง2ตัว')}
        for question, (op, value, text) in cases.items():
            condition = parse_count(question)
            self.assertEqual((condition.op, condition.value, condition.kind, condition.text), (op, value, 'count', text),
                             question)
            self.assertEqual(condition.things, CAMERA)
        for question in ('Which projects use a PLC?', 'How many cameras does ACME use?',
                         'Test Report ยา ใช้กล้องกี่ตัว', 'CAMERA 4 & 5'):
            self.assertIsNone(parse_count(question), question)

    def test_counts_on_report_lines(self):
        # Lines from the stored pages.
        cases = {'Number of cameras: 1 camera for 1 production line (Top View). 3 Cameras for side view.': 4,  # Cocopure
                 'Number of cameras 2Camera': 2,                                  # Brass Clad, OCR copy
                 'Number of camera: 1 for top view 1 for side view': 2,           # Suace dispenser
                 'ใช้กล้อง 2 ชุด ต่อ 1 เครื่องจักร': 2,                             # Test Report กระดุม
                 'Number of cameras: 1 camera and 2 Barcode scanners': 1,         # Logo & barcode
                 'Number of cameras: 2 cameras / 1 machine': 2,
                 'Number of cameras: 1 Line Scan Camera': 1,
                 'Number of cameras: 1': 1}
        for line, count in cases.items():
            self.assertEqual(count_values(line, CAMERA), [(count, count)], line)
        self.assertEqual(count_values('Number of cameras: At least 3 cameras for 360 degrees at 1 position', CAMERA),
                         [(3, float('inf'))])
        self.assertEqual(count_values('จึงต้องใช้กล้องมากกว่า 1 ตัว', CAMERA), [(2, float('inf'))])
        for line in ('Item: Details Cable Tie 1. ตรวจสอบความสมบูรณ์ 2. ตรวจสอบความสมบูรณ์ของขวดกะทิ',
                     '- Camera 1,2,3 (mono)', '12MP, 1.1" CMOS, GigE Camera', 'Camera 12 MP (Front)',
                     'Location Camera :1,2', 'CAMERA 4 & 5(TOP)',
                     'Installation of Camera & Lighting System 320 mm กล้อง'):  # Test Report - Bottle: a distance
            self.assertEqual(count_values(line, CAMERA), [], line)

    def test_check_quote_compares_counts(self):
        two, more = parse_count('ใช้กล้อง 2 ตัว'), parse_count('กล้องมากกว่า 1 ตัว')
        cocopure = 'Number of cameras: 1 camera for 1 production line (Top View). 3 Cameras for side view.'
        self.assertFalse(check_quote(two, cocopure)[0])
        self.assertTrue(check_quote(more, cocopure)[0])
        self.assertTrue(check_quote(two, 'Number of cameras: 2 Camera')[0])
        self.assertFalse(check_quote(more, 'Number of cameras: 1 camera and 2 Barcode scanners')[0])
        self.assertFalse(check_quote(two, 'At least 3 cameras')[0])  # Not exactly 2.
        self.assertTrue(check_quote(more, 'At least 3 cameras')[0])
        self.assertEqual(check_quote(two, '1. Dent 2. Wrinkle'), (None, []))
