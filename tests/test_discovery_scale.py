"""Discovery over 100 projects, with fake search and a fake Qwen (no GPU).

Before 2026-10-15 a fixed 6 review calls covered 24 of 100 projects and found 3 of 8
BASLER projects. Named items are now checked by Python first and excerpts shortened
around them; review calls are bounded by the time budget only (the 20-call cap went on 2026-11-24).
"""
import re
import time
import unittest
from unittest.mock import patch

from ragsale.rag.agent_discovery import Judgement, QuestionIntent, discover_projects

N = 100
BASLER = {7, 15, 23, 41, 56, 68, 82, 97}
FILLER = ('The inspection station checks each part on the conveyor. Lighting is a white ring light. '
          'The PLC sends OK/NG to the reject cylinder. Cycle time is measured per piece. ') * 7
PROJECTS = [{'project_id': f'document:{i:032x}', 'project_name': f'Project {i}',
             'documents': [{'document_id': f'd{i}', 'filename': f'Project {i}.pdf'}]} for i in range(N)]


def excerpt_text(i, k):
    if i in BASLER and k == 1:
        return 'Camera: BASLER acA2500-14gm. Line for food packaging trays. ' + FILLER[:900]
    return FILLER[:950]


def search(name, args):
    start, limit = args['offset'], args['limit']
    return {'ok': True, 'coverage': {'catalog_version': 'v', 'next_offset': start + limit if start + limit < N else None},
            'projects': [{'project_id': p['project_id'], 'project_name': p['project_name'], 'status': 'candidates_found',
                          'evidence': [{'source_id': f'{p["project_id"]}-{k}', 'chunk_id': f'{p["project_id"]}-{k}',
                                        'document_id': p['documents'][0]['document_id'],
                                        'filename': p['documents'][0]['filename'], 'page': k, 'chunk_index': k,
                                        'text': excerpt_text(int(p['project_name'].split()[1]), k),
                                        'distance': .2 + int(p['project_name'].split()[1]) / 1000}
                                       for k in range(3)]}
                         for p in PROJECTS[start:start + limit]]}



# Discovery also reads every stored page for exact codes (find_text); tests never touch the
# live database, so it finds nothing unless a test sets hits itself.
_NO_EXACT_TEXT = patch('ragsale.rag.agent_discovery.find_text', return_value={})
# The other-language spelling lookup asks Qwen; tests never call Ollama.
_NO_SPELLINGS = patch('ragsale.rag.agent_discovery._english_spellings', return_value=[])
# Project cards live in data/projects.sqlite3; tests read none.
_NO_CARDS = patch('ragsale.rag.agent_discovery.card_evidence', return_value=[])


def setUpModule():
    _NO_EXACT_TEXT.start()
    _NO_SPELLINGS.start()
    _NO_CARDS.start()


def tearDownModule():
    _NO_EXACT_TEXT.stop()
    _NO_SPELLINGS.stop()
    _NO_CARDS.stop()

class DiscoveryScaleTests(unittest.TestCase):
    def run_question(self, question, intent, needle, quote):
        calls = []

        def judge(criterion, q, batch, remaining, terms=()):
            calls.append(len(batch))
            return Judgement.model_validate({'verdicts': [
                {'project_id': e['project_id'], 'quote': quote if hit else '',
                 'verdict': 'supported' if hit else 'not_supported'}
                for e in batch for hit in [any(needle in x['text'] for x in e['excerpts'])]]})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge):
            response = discover_projects(question, intent, PROJECTS, [], 3, time.monotonic() + 180, None)
        found = {int(n) for n in re.findall(r'- Project (\d+)', response['answer'])}
        return response['agent_coverage'], calls, found

    def test_named_item_reviews_all_100_projects_in_a_few_calls(self):
        coverage, calls, found = self.run_question(
            'Which projects use BASLER cameras?',
            QuestionIntent(intent='discovery', criterion='uses BASLER cameras', required_terms=['BASLER']),
            'BASLER', 'Camera: BASLER acA2500-14gm')
        self.assertEqual(found, BASLER)
        self.assertEqual((coverage['reviewed_projects'], coverage['unreviewed_projects']), (N, 0))
        self.assertEqual(coverage['ruled_out_by_python'], N - len(BASLER))
        self.assertLessEqual(len(calls), 3)

    def test_general_topic_reviews_closest_first_and_reports_the_rest(self):
        coverage, calls, found = self.run_question(
            'Which projects inspect food packaging?',
            QuestionIntent(intent='discovery', criterion='inspects food packaging'),
            'food packaging', 'Line for food packaging trays')
        self.assertGreater(len(calls), 20)  # Was capped at 20 calls (80 of 100 projects).
        self.assertEqual((coverage['reviewed_projects'], coverage['unreviewed_projects']), (N, 0))
        self.assertEqual(found, BASLER)

    def test_the_time_budget_stops_a_large_review_and_says_how_many_are_left(self):
        clock = [1000.0]

        def judge(criterion, q, batch, remaining, terms=()):
            clock[0] += 30  # Each review call takes 30 s on this clock.
            return Judgement.model_validate({'verdicts': []})
        fake_time = type('T', (), {'monotonic': staticmethod(lambda: clock[0])})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge), \
             patch('ragsale.rag.agent_discovery.time', fake_time):
            response = discover_projects('Which projects inspect food packaging?',
                                         QuestionIntent(intent='discovery', criterion='inspects food packaging'),
                                         PROJECTS, [], 3, clock[0] + 100, None)
        coverage = response['agent_coverage']
        self.assertEqual(coverage['model_calls'], 4)  # 0, 30, 60, 90 s: the fifth would start past 100 s.
        self.assertGreater(coverage['unreviewed_projects'], 0)
        self.assertIn('not reviewed', response['answer'])

    def test_a_review_call_cut_off_by_the_deadline_still_answers_and_names_the_rest(self):
        # 2026-11-26, 453 projects: the last review call timed out at the deadline and the whole
        # answer failed with "Cannot reach Qwen".
        from ragsale.rag.answering import GenerationError
        clock = [1000.0]

        def judge(criterion, q, batch, remaining, terms=()):
            clock[0] += 60
            if clock[0] > 1100:
                raise GenerationError('Cannot reach Qwen or the agent request timed out. Check Ollama.')
            first = batch[0]
            return Judgement.model_validate({'verdicts': [{'project_id': first['project_id'], 'verdict': 'supported',
                                                           'quote': first['excerpts'][0]['text'][:60]}]})
        fake_time = type('T', (), {'monotonic': staticmethod(lambda: clock[0])})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge), \
             patch('ragsale.rag.agent_discovery.time', fake_time):
            response = discover_projects('Which projects use a BASLER camera?',
                                         QuestionIntent(intent='discovery', criterion='uses a BASLER camera',
                                                        required_terms=['BASLER']),
                                         PROJECTS, [], 3, clock[0] + 100, None)
        coverage = response['agent_coverage']
        self.assertEqual(coverage['supported_projects'], 1)
        self.assertGreater(coverage['unreviewed_projects'], 0)
        self.assertEqual(len(coverage['unreviewed_names']), coverage['unreviewed_projects'])
        self.assertIn('ask about them by name: Project', response['answer'])

    def test_projects_whose_pages_hold_the_word_are_reviewed_first(self):
        # 2026-11-26, 420 projects: exact-text pages have no distance, so the projects whose pages say
        # "PLC" sorted last and were the ones left unreviewed.
        far = PROJECTS[95]
        hit = {far['project_id']: {'project_id': far['project_id'], 'project_name': far['project_name'],
                                   'status': 'exact_text_found', 'evidence': [{
                                       'source_id': 'x', 'chunk_id': 'x', 'document_id': 'd95', 'filename': 'Project 95.pdf',
                                       'page': 9, 'chunk_index': 9, 'text': 'Controller: Mitsubishi PLC FX5U', 'distance': None}]}}
        first = []

        def judge(criterion, q, batch, remaining, terms=()):
            first.append(batch[0]['project_name'])
            return Judgement.model_validate({'verdicts': []})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery.find_text', side_effect=lambda t, p: hit if t == 'PLC' else {}), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge):
            discover_projects('Which projects use a PLC?',
                              QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC']),
                              PROJECTS, [], 3, time.monotonic() + 100, None)
        self.assertEqual(first[0], 'Project 95')

    def test_the_extra_time_of_a_large_catalog_goes_to_projects_whose_pages_hold_the_word(self):
        # 2026-11-26, 420 projects: "price more than 500,000 B" spent 8 minutes on projects naming no price.
        far = PROJECTS[95]
        hit = {far['project_id']: {'project_id': far['project_id'], 'project_name': far['project_name'],
                                   'status': 'exact_text_found', 'evidence': [{
                                       'source_id': 'x', 'chunk_id': 'x', 'document_id': 'd95', 'filename': 'Project 95.pdf',
                                       'page': 9, 'chunk_index': 9, 'text': 'Controller: Mitsubishi PLC FX5U', 'distance': None}]}}

        def run(tail):
            clock = [1000.0]

            def judge(criterion, q, batch, remaining, terms=()):
                clock[0] += 30
                return Judgement.model_validate({'verdicts': [{'project_id': e['project_id'], 'verdict': 'not_supported',
                                                               'quote': ''} for e in batch]})
            fake_time = type('T', (), {'monotonic': staticmethod(lambda: clock[0])})
            with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
                 patch('ragsale.rag.agent_discovery.find_text', side_effect=lambda t, p: hit if t == 'PLC' else {}), \
                 patch('ragsale.rag.agent_discovery._judge', side_effect=judge), \
                 patch('ragsale.rag.agent_discovery.time', fake_time):
                return discover_projects('Which projects use a PLC?',
                                         QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC']),
                                         PROJECTS, [], 3, clock[0] + 300, None,
                                         tail_deadline=None if tail is None else clock[0] + tail)['agent_coverage']
        everything, capped = run(None), run(40)
        self.assertEqual(capped['model_calls'], 2)  # At 0 s (with Project 95) and 30 s; then the 40 s budget is over.
        self.assertTrue(capped['tail_stopped'])
        self.assertGreater(everything['model_calls'], capped['model_calls'])
        self.assertGreater(capped['unreviewed_projects'], everything['unreviewed_projects'])

    def test_a_number_question_keeps_the_usual_budget_in_a_large_catalog(self):
        clock = [1000.0]

        def judge(criterion, q, batch, remaining, terms=()):
            clock[0] += 30
            return Judgement.model_validate({'verdicts': [{'project_id': e['project_id'], 'verdict': 'not_supported',
                                                           'quote': ''} for e in batch]})
        fake_time = type('T', (), {'monotonic': staticmethod(lambda: clock[0])})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge), \
             patch('ragsale.rag.agent_discovery.time', fake_time):
            coverage = discover_projects('Which project price more than 500,000 B',
                                         QuestionIntent(intent='discovery', criterion='price more than 500,000 B'),
                                         PROJECTS, [], 3, clock[0] + 600, None, tail_deadline=clock[0] + 100)['agent_coverage']
        self.assertEqual(coverage['model_calls'], 4)  # 0, 30, 60, 90 s: the usual 100 s, not 600.

    def test_cards_get_their_turn_before_the_time_runs_out(self):
        # 2026-11-26, 420 projects: cards come after the page batches, and "food related" lost Cocopure,
        # Sauce and Cake because the time ran out first.
        from ragsale.rag.project_cards import card_text
        clock, judged = [1000.0], []
        card = (PROJECTS[3], {'source_id': 'card:d3', 'chunk_id': 'card:d3', 'document_id': 'd3', 'filename': 'Project 3.pdf',
                              'page': None, 'chunk_index': -1, 'distance': None, 'card': True,
                              'text': card_text({'pages': [1, 2], 'product': 'food packaging trays', 'inspects': '',
                                                 'industry': 'food', 'card_en': 'Food packaging.', 'card_th': ''})})

        def judge(criterion, q, batch, remaining, terms=()):
            clock[0] += 35
            judged.extend(e['project_name'] for e in batch if any(x['page'] is None for x in e['excerpts']))
            return Judgement.model_validate({'verdicts': []})
        fake_time = type('T', (), {'monotonic': staticmethod(lambda: clock[0])})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery.card_evidence', return_value=[card]), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge), \
             patch('ragsale.rag.agent_discovery.time', fake_time):
            response = discover_projects('Which projects inspect food packaging?',
                                         QuestionIntent(intent='discovery', criterion='inspects food packaging',
                                                        required_terms=['food packaging']),
                                         PROJECTS, [], 3, clock[0] + 100, None)
        self.assertIn('Project 3', judged)
        self.assertEqual(response['agent_coverage']['project_cards'], 1)

    def test_a_failure_before_any_review_is_still_an_error(self):
        from ragsale.rag.answering import GenerationError
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=GenerationError('down')):
            with self.assertRaises(GenerationError):
                discover_projects('Which projects use a BASLER camera?',
                                  QuestionIntent(intent='discovery', criterion='uses a BASLER camera',
                                                 required_terms=['BASLER']),
                                  PROJECTS, [], 3, time.monotonic() + 100, None)

    def test_a_catalog_over_200_projects_is_searched_to_the_end(self):
        many = [{'project_id': f'document:{i:032x}', 'project_name': f'Project {i}',
                 'documents': [{'document_id': f'd{i}', 'filename': f'Project {i}.pdf'}]} for i in range(450)]

        def search_many(name, args):
            start, limit = args['offset'], args['limit']
            return {'ok': True, 'coverage': {'catalog_version': 'v',
                                             'next_offset': start + limit if start + limit < len(many) else None},
                    'projects': [{'project_id': p['project_id'], 'project_name': p['project_name'],
                                  'status': 'candidates_found', 'evidence': [{
                                      'source_id': p['project_id'], 'chunk_id': p['project_id'],
                                      'document_id': p['documents'][0]['document_id'],
                                      'filename': p['documents'][0]['filename'], 'page': 1, 'chunk_index': 0,
                                      'text': 'BASLER camera' if p['project_name'] == 'Project 449' else 'A ring light.',
                                      'distance': .3}]} for p in many[start:start + limit]]}

        def judge(criterion, q, batch, remaining, terms=()):
            return Judgement.model_validate({'verdicts': [
                {'project_id': e['project_id'], 'verdict': 'supported', 'quote': 'BASLER camera'}
                for e in batch if 'BASLER' in e['excerpts'][0]['text']]})
        with patch('ragsale.rag.agent_discovery.execute_tool', side_effect=search_many), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=judge):
            response = discover_projects('Which projects use BASLER cameras?',
                                         QuestionIntent(intent='discovery', criterion='uses BASLER cameras',
                                                        required_terms=['BASLER']),
                                         many, [], 3, time.monotonic() + 180, None)
        self.assertEqual(response['agent_coverage']['searched_projects'], 450)  # Was cut at 200.
        self.assertIn('- Project 449 [', response['answer'])
