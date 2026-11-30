import unittest

from evaluation import eval_rules as rules

CATALOG = ['Test Report Decal', 'Test Report ยา', 'brass rod', 'Tray Checker']


def source(project, page):
    return {'metadata': {'project_name': project, 'page': page}}


def verdicts(case, result):
    return {name: check(case, result, CATALOG)[0] for name, check in rules.RULES.items()}


def passed(case, result):
    return rules.passed(case, verdicts(case, result))


class EvalRuleTests(unittest.TestCase):
    def test_text_matching_ignores_case_spaces_and_commas(self):
        self.assertTrue(rules.has_any('Price 720000 - 880,000 B.', ['720,000']))
        self.assertTrue(rules.has_any('Process T/Time: 6sec', ['6 sec']))
        self.assertFalse(rules.has_any('16 sec', ['6 secx']))

    def test_listed_projects_prefers_longest_name(self):
        self.assertEqual(rules.listed_projects('- Test Report ยา [1]\n- brass rod [2]', CATALOG),
                         {'Test Report ยา', 'brass rod'})

    def test_discovery_needs_every_expected_project_and_allows_acceptable_extras(self):
        case = {'id': 'D', 'kind': 'discovery', 'expected_projects': ['brass rod'],
                'acceptable_projects': ['Tray Checker'], 'evidence': [['brass rod', 16]]}
        ok = {'type': 'answer', 'answer': 'brass rod, Tray Checker', 'sources': [source('brass rod', 16)],
              'agent_coverage': {'intent': 'discovery'}}
        self.assertTrue(passed(case, ok))
        self.assertEqual(rules.routing(case, ok, CATALOG)[0], True)
        self.assertEqual(rules.evidence_cited(case, ok, CATALOG)[0], True)
        wrong = {'type': 'answer', 'answer': 'brass rod, Test Report Decal', 'sources': []}
        self.assertFalse(passed(case, wrong))
        self.assertEqual(rules.discovery_lists(case, wrong, CATALOG)['precision'], .5)
        verdict, reason = rules.project_list(case, wrong, CATALOG)
        self.assertEqual((verdict, reason), (False, 'listed: Test Report Decal, brass rod; not expected: Test Report Decal'))
        missed = rules.project_list({**case, 'expected_projects': ['brass rod', 'Test Report ยา']}, ok, CATALOG)
        self.assertEqual(missed, (False, 'listed: Tray Checker, brass rod; missed: Test Report ยา'))

    def test_projects_that_do_not_meet_a_number_condition_are_not_listed(self):
        case = {'id': 'D', 'kind': 'discovery', 'expected_projects': ['brass rod']}
        answer = ('Projects with supporting excerpts: match rate below 99%\n- brass rod [1] — “98%”\n\n'
                  'Python compared the stated numbers: below 99%\nStated values that do not meet it:\n'
                  '- Tray Checker — “99.87%”')
        self.assertTrue(passed(case, {'type': 'answer', 'answer': answer, 'sources': []}))

    def test_scoped_missing_forbidden_scope_and_errors(self):
        case = {'id': 'S', 'kind': 'scoped', 'projects': ['Tray Checker'],
                'must_contain': [['560,000']], 'must_not_contain': ['720,000']}
        self.assertTrue(passed(case, {'type': 'answer', 'answer': 'Price 560,000 B. [1]',
                                      'sources': [source('Tray Checker', 13)]}))
        bad = {'type': 'answer', 'answer': '720,000', 'sources': [source('brass rod', 1)]}
        self.assertFalse(passed(case, bad))
        self.assertEqual(rules.required_facts(case, bad, CATALOG), (False, 'missing: 560,000'))
        self.assertEqual(rules.forbidden_text(case, bad, CATALOG), (False, 'contains: 720,000'))
        self.assertEqual(rules.citations_in_scope(case, bad, CATALOG), (False, 'also cited: brass rod'))
        self.assertFalse(passed(case, {'error': 'GenerationError'}))
        clarified = {'type': 'clarification', 'answer': 'Which project? 560,000', 'sources': []}
        self.assertFalse(passed(case, clarified))  # Asking back is not an answer to a scoped question.

    def test_not_found_ambiguous_and_report_rules(self):
        not_found = {'id': 'N', 'kind': 'not_found', 'projects': ['Tray Checker'], 'must_not_contain': ['1 year']}
        self.assertTrue(passed(not_found, {'type': 'answer', 'answer': 'Not stated.', 'insufficient_evidence': True}))
        self.assertFalse(passed(not_found, {'type': 'answer', 'answer': 'Warranty 1 year', 'insufficient_evidence': True}))
        self.assertFalse(passed(not_found, {'type': 'answer', 'answer': 'see brass rod',
                                            'sources': [source('brass rod', 2)]}))
        # H10, 2026-11-16: lines from the asked project that never say the fact is missing.
        unrelated = {'type': 'answer', 'answer': '- Price (Include Mechanical Structure) [2]',
                     'sources': [source('Tray Checker', 13)]}
        self.assertFalse(passed(not_found, unrelated))
        self.assertEqual(rules.not_stated(not_found, unrelated, CATALOG),
                         (False, 'answered instead of saying it is not stated'))
        self.assertTrue(passed(not_found, {'type': 'clarification', 'answer': 'Which project?'}))
        ambiguous = {'id': 'A', 'kind': 'ambiguous'}
        self.assertTrue(passed(ambiguous, {'type': 'clarification', 'answer': 'Which project do you mean?'}))
        self.assertEqual(rules.intent(ambiguous, {'type': 'clarification'}), 'ambiguous_question')
        self.assertFalse(passed(ambiguous, {'type': 'answer', 'answer': '99.87%'}))
        report = {'id': 'R', 'kind': 'report', 'min_facts': 2, 'facts': [['6sec', '6 sec'], ['99.87'], ['barcode']]}
        self.assertTrue(passed(report, {'type': 'answer', 'answer': '6 sec, reads the barcode'}))
        self.assertEqual(rules.report_facts(report, {'type': 'answer', 'answer': '6 sec'}, CATALOG),
                         (False, '1 of 2 needed facts: 6sec'))

    def test_rules_that_do_not_apply_are_not_checked(self):
        case = {'id': 'S', 'kind': 'scoped', 'projects': ['Tray Checker'], 'must_contain': [['560,000']]}
        result = {'type': 'answer', 'answer': '560,000', 'sources': []}
        found = verdicts(case, result)
        for name in ('project_list', 'report_facts', 'not_stated', 'asks_back', 'forbidden_text',
                     'citations_in_scope', 'evidence_cited'):
            self.assertIsNone(found[name], name)

    def test_page_counts_count_distinct_cited_pages_against_evidence_pages(self):
        # S1 2026-11-13: expected p4 and p5, cited p5 (twice) and another project's p2.
        case = {'id': 'S', 'kind': 'scoped', 'evidence': [['brass rod', 4], ['brass rod', 5]]}
        result = {'sources': [source('brass rod', 5), source('brass rod', 5), source('Tray Checker', 2)]}
        self.assertEqual(rules.page_counts(case, result), {'tp': 1, 'fp': 1, 'fn': 1})
        self.assertEqual(rules.page_counts(case, {'sources': []}), {'tp': 0, 'fp': 0, 'fn': 2})
        self.assertIsNone(rules.page_counts({**case, 'evidence': []}, result))

    def test_the_judge_reads_the_answer_without_search_notes(self):
        # H8, 2026-11-13: the judge scored this correct answer 0.11 because of the notes.
        thai = ('โครงการที่มีข้อความสนับสนุน: ใช้ไฟ backlight\n- Report [37] — “LED light : Back light”\n\n'
                'ค้นหาแล้ว 32/32 โครงการ และตรวจหลักฐานแล้ว 32 โครงการ\n'
                'ตัดออก 1 รายการที่ข้อความอ้างอิงไม่พบในเอกสาร\n'
                'ไม่ได้รวมเอกสารอ้างอิง 7 ฉบับ (คู่มือ ดาต้าชีท)')
        self.assertEqual(rules.answer_for_judge(thai),
                         'โครงการที่มีข้อความสนับสนุน: ใช้ไฟ backlight\n- Report [37] — “LED light : Back light”')
        english = ('- Tray Checker [1] — “99.87%”\n\nSearch coverage: 32/32 projects searched, 32 reviewed.\n'
                   '2 claims were dropped because the quote was not found.\n'
                   '7 reference documents (manuals, datasheets) were not included; ask about them by name.\n'
                   '1 statement was removed because the cited text did not contain it.')
        self.assertEqual(rules.answer_for_judge(english), '- Tray Checker [1] — “99.87%”')
        plain = 'The price is 560,000 B. [1]\n\nWarranty: 1 year [1]'
        self.assertEqual(rules.answer_for_judge(plain), plain)

    def test_every_kind_has_pass_rules_that_exist(self):
        self.assertEqual(set(rules.PASS_RULES), set(rules.EXPECTED_INTENT))
        for names in rules.PASS_RULES.values():
            self.assertTrue(set(names) <= set(rules.RULES))


if __name__ == '__main__':
    unittest.main()
