import os
import unittest
from unittest.mock import patch

from ragsale.rag import rules
from ragsale.rag.numeric_condition import parse_condition


class RuleSwitchTests(unittest.TestCase):
    def test_rules_are_on_unless_switched_off_and_record_when_they_fire(self):
        token = rules.start()
        self.assertTrue(rules.apply('bare_b', True))
        self.assertFalse(rules.apply('word_rule', False))  # On, but its condition does not hold.
        with patch.dict(os.environ, {'RAGSALE_RULES_OFF': 'other_projects, item_word'}):
            self.assertFalse(rules.apply('other_projects', True))
            self.assertTrue(rules.on('bare_b'))
        self.assertEqual(rules.finish(token), ['bare_b'])
        rules.fired('bare_b')  # Outside a chat turn nothing is recorded.

    def test_a_switched_off_rule_no_longer_changes_the_answer(self):
        # The bare "B" rule (2026-11-19): with it off, "500,000 B" has no unit again.
        self.assertIsNotNone(parse_condition('Which project price more than 500,000 B'))
        with patch.dict(os.environ, {'RAGSALE_RULES_OFF': 'bare_b'}):
            self.assertIsNone(parse_condition('Which project price more than 500,000 B'))


if __name__ == '__main__':
    unittest.main()
