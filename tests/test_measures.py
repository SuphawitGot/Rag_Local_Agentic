import unittest

from ragsale.rag.measures import asked_terms, measure_terms, names_measure


class MeasureTests(unittest.TestCase):
    def test_question_wording_selects_its_group(self):
        self.assertIn('inspection match rate', measure_terms('accuracy more than 90 %'))
        self.assertIn('accuracy', measure_terms('ความแม่นยำมากกว่า 95%'))
        self.assertIn('t/time', measure_terms('process cycle time faster than 1 second'))
        self.assertIn('ราคา', measure_terms('price below 600,000 baht'))
        self.assertEqual(measure_terms('number of cameras above 2'), ())

    def test_lines_from_the_reports(self):
        accuracy = measure_terms('accuracy')
        self.assertTrue(names_measure('Inspection Match rate (%): 99.87%', accuracy))
        self.assertTrue(names_measure('Best achievable image detection accuracy: 95.417 % *@', accuracy))
        self.assertFalse(names_measure('Inspection rate that the cu stomer need (%): 100%', accuracy))
        cycle = measure_terms('cycle time')
        self.assertTrue(names_measure('Process T/Time: 0.2 sec/ea', cycle))
        self.assertFalse(names_measure('Facility inspection time: 100 ms', cycle))

    def test_the_users_own_wording_is_read_first(self):
        group = measure_terms('match rate below 99%')
        self.assertEqual(asked_terms(group, 'Which projects have an inspection match rate below 99%?'),
                         ('inspection match rate', 'match rate'))
        self.assertEqual(asked_terms(group, 'accuracy more than 90 %'), ('accuracy',))
