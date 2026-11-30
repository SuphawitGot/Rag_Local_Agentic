import time
import unittest
from unittest.mock import patch

import httpx

from ragsale.api.main import app
from ragsale.rag.agent_discovery import QuestionIntent
from ragsale.rag.agent_reports import (Findings, SectionPoints, SECTIONS, rank_projects, resolve_projects,
                                       run_comparison, run_report)

PROJECTS = [
    {'project_id': 'p1', 'project_name': 'QVX_Valve Inspection',
     'documents': [{'document_id': 'd1', 'filename': 'QVX_Valve Inspection.pdf'}]},
    {'project_id': 'p2', 'project_name': 'brass rod', 'documents': [{'document_id': 'd2', 'filename': 'brass rod.pdf'}]},
    {'project_id': 'p3', 'project_name': 'Test Report Decal',
     'documents': [{'document_id': 'd3', 'filename': 'Test Report Decal.pdf'}]},
    {'project_id': 'p4', 'project_name': 'Test Report ยา', 'documents': [{'document_id': 'd4', 'filename': 'Test Report ยา.pdf'}]},
]
TEXT = {'p1': 'Process T/Time: 0.4 sec/ea. Camera: QVX 5MP.', 'p2': 'Cycle time 1.2 sec per rod. Accuracy 99.5%.',
        'p3': 'Decal position check, tact time 0.8 s.', 'p4': 'Deep Learning-Based Image Processing (Ai)'}


def groups(project_ids, query=''):
    return {'ok': True, 'coverage': {}, 'projects': [{
        'project_id': p['project_id'], 'project_name': p['project_name'], 'status': 'candidates_found',
        'evidence': [{'source_id': 's' + p['project_id'], 'chunk_id': 's' + p['project_id'],
                      'document_id': p['documents'][0]['document_id'], 'filename': p['documents'][0]['filename'],
                      'page': 3, 'chunk_index': 0, 'text': TEXT[p['project_id']], 'distance': .2}]}
        for p in PROJECTS if p['project_id'] in project_ids]}


def tool(name, args):
    return groups(args.get('project_ids') or [args['project_id']])


def intent(kind, **kwargs):
    return QuestionIntent(intent=kind, **kwargs)


class ResolveProjectsTests(unittest.TestCase):
    def test_partial_exact_ambiguous_and_generic_names(self):
        found, candidates = resolve_projects(['valve', 'brass rod'], PROJECTS)
        self.assertEqual([p['project_id'] for p in found], ['p1', 'p2'])
        found, candidates = resolve_projects(['test report'], PROJECTS)
        self.assertEqual(found, [])  # Generic words alone identify nothing.
        found, candidates = resolve_projects(['ยา'], PROJECTS)
        self.assertEqual([p['project_id'] for p in found], ['p4'])
        extra = PROJECTS + [{'project_id': 'p5', 'project_name': 'brass rod v2',
                             'documents': [{'document_id': 'd5', 'filename': 'brass rod v2.pdf'}]}]
        found, candidates = resolve_projects(['brass rod'], extra)
        # Similar names are offered together; the user picks, the system never guesses.
        self.assertEqual((found, {p['project_id'] for p in candidates}), ([], {'p2', 'p5'}))
        found, candidates = resolve_projects(['brass'], extra)
        self.assertEqual((found, {p['project_id'] for p in candidates}), ([], {'p2', 'p5'}))


class NameOrderTests(unittest.TestCase):
    CATALOG = PROJECTS + [{'project_id': 'p9', 'project_name': 'Concept Design - BlueLeaf Engineering - DataBridge',
                           'documents': [{'document_id': 'd9', 'filename': 'Concept Design - BlueLeaf Engineering - DataBridge.pdf'}]}]

    def test_words_in_order_with_skipped_and_glued_words(self):
        for name in ['BlueLeaf Data Bridge', 'the BlueLeaf Data Bridge project', 'Data Bridge', 'BlueLeaf DataBridge']:
            found, candidates = resolve_projects([name], self.CATALOG)
            self.assertEqual([p['project_id'] for p in found], ['p9'], name)
            self.assertEqual(candidates, [])

    def test_order_filler_and_generic_words_do_not_match(self):
        self.assertEqual(resolve_projects(['Data Bridge BlueLeaf'], self.CATALOG), ([], []))  # Wrong order.
        self.assertEqual(resolve_projects(['the project'], self.CATALOG), ([], []))
        self.assertEqual(resolve_projects(['test report'], self.CATALOG), ([], []))


class SimilarNameTests(unittest.TestCase):
    def test_almost_identical_names_match_together_but_unrelated_do_not(self):
        catalog = [{'project_id': f'x{i}', 'project_name': name, 'documents': [{'document_id': f'd{i}', 'filename': name + '.pdf'}]}
                   for i, name in enumerate(['Test Camera', 'Test_Camera2', 'TestCamera v2', 'Camera Calibration', 'Test Report Decal'])]
        found, candidates = resolve_projects(['test camera'], catalog)
        self.assertEqual(found, [])
        self.assertEqual({p['project_name'] for p in candidates}, {'Test Camera', 'Test_Camera2', 'TestCamera v2'})
        barcode = [{'project_id': 'b', 'project_name': 'Logo & barcode_SQT',
                    'documents': [{'document_id': 'db', 'filename': 'Logo & barcode_SQT.pdf'}]}]
        self.assertEqual(resolve_projects(['barcodes'], barcode), ([], []))  # Not barcode + s(BD).
        found, candidates = resolve_projects(['camera calibration'], catalog)

        self.assertEqual(([p['project_name'] for p in found], candidates), (['Camera Calibration'], []))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tool = patch('ragsale.rag.agent_reports.execute_tool', side_effect=tool).start()
        self.extract = patch('ragsale.rag.agent_reports._extract').start()
        self.addCleanup(patch.stopall)

    def compare(self, question='Compare processing speed of valve and brass rod', selected=(), calls=6, **kwargs):
        # "processing speed" is not a measure Python reads itself, so these tests exercise
        # Qwen's extraction rules; measured aspects are tested in MeasuredComparisonTests.
        kwargs.setdefault('project_names', ['valve', 'brass rod'])
        kwargs.setdefault('aspects', ['processing speed'])
        return run_comparison(question, intent('comparison', **kwargs), PROJECTS, list(selected), 3,
                              time.monotonic() + 60, calls)

    def test_values_come_from_each_projects_own_quoted_excerpt(self):
        seen = []
        def extract(name, aspects, excerpts, language, remaining):
            seen.append((name, [x['text'] for x in excerpts]))
            return Findings.model_validate({'findings': [
                {'aspect_number': 1, 'value': '0.4 sec/ea', 'quote': 'Process T/Time: 0.4 sec/ea'}
                if name.startswith('QVX') else
                {'aspect_number': 1, 'value': '1.2 sec per rod', 'quote': 'Cycle time 1.2 sec per rod'}]})
        self.extract.side_effect = extract
        response = self.compare()
        self.assertEqual(seen, [('QVX_Valve Inspection', [TEXT['p1']]), ('brass rod', [TEXT['p2']])])
        self.assertIn('- QVX_Valve Inspection: 0.4 sec/ea [1]', response['answer'])
        self.assertIn('- brass rod: 1.2 sec per rod [2]', response['answer'])
        self.assertEqual(self.tool.call_args.args[0], 'compare_projects')
        self.assertFalse(response['insufficient_evidence'])

    def test_value_repeating_the_aspect_name_is_dropped(self):
        self.extract.return_value = Findings.model_validate({'findings': [
            {'aspect_number': 1, 'value': 'processing speed', 'quote': 'Cycle time 1.2 sec per rod'}]})
        response = self.compare()
        self.assertNotIn('processing speed [', response['answer'])
        self.assertEqual(response['agent_coverage']['values_found'], 0)

    def test_changed_numbers_and_unquoted_values_are_dropped(self):
        self.extract.side_effect = lambda name, *a: Findings.model_validate({'findings': [
            {'aspect_number': 1, 'value': '0.5 sec/ea', 'quote': 'Process T/Time: 0.4 sec/ea'}
            if name.startswith('QVX') else
            {'aspect_number': 1, 'value': '1.2 sec', 'quote': 'Cycle time 1.2 seconds measured'}]})
        response = self.compare()
        self.assertIn('- QVX_Valve Inspection: not found in the retrieved excerpts', response['answer'])
        self.assertIn('- brass rod: not found', response['answer'])
        self.assertEqual(response['agent_coverage']['unverified_values'], 2)
        self.assertTrue(response['insufficient_evidence'])

    def test_each_aspect_searches_its_own_query_without_project_names(self):
        self.extract.return_value = Findings()
        self.compare(aspects=['จำนวนกล้อง', 'ราคา'], aspect_queries=['จำนวนกล้อง number of cameras', 'ราคา price'])
        # "ราคา" is a measure: its search adds the other wordings once each.
        self.assertEqual([c.args[1]['question'] for c in self.tool.call_args_list],
                         ['จำนวนกล้อง number of cameras', 'ราคา price cost budget งบประมาณ'])

    def test_default_aspects_and_one_search_per_aspect(self):
        self.extract.return_value = Findings()
        response = self.compare(aspects=[])
        self.assertEqual(self.tool.call_count, 4)
        self.assertIn('Hardware and equipment', response['answer'])

    def test_unresolved_names_fall_back_and_ambiguous_names_clarify(self):
        self.assertIsNone(self.compare(project_names=[]))
        extra = PROJECTS + [{'project_id': 'p5', 'project_name': 'brass rod v2',
                             'documents': [{'document_id': 'd5', 'filename': 'brass rod v2.pdf'}]}]
        response = run_comparison('Compare brass and valve', intent('comparison', project_names=['brass', 'valve']),
                                  extra, [], 3, time.monotonic() + 60, 6)
        self.assertEqual(response['type'], 'clarification')
        self.assertEqual({p['project_id'] for p in response['project_options']}, {'p1', 'p2', 'p5'})

    def test_selected_projects_and_limits(self):
        self.extract.return_value = Findings()
        response = self.compare(selected=['p3', 'p4'], project_names=[])
        self.assertIn('Test Report Decal', response['answer'])
        self.assertIsNone(self.compare(selected=['p3'], project_names=[]))
        many = [{**PROJECTS[0], 'project_id': f'x{i}'} for i in range(7)]
        response = run_comparison('Compare', intent('comparison'), many, [p['project_id'] for p in many], 3,
                                  time.monotonic() + 60, 6)
        self.assertEqual(response['reason'], 'too_many_projects')

    def test_thai_comparison_text(self):
        self.extract.return_value = Findings()
        response = self.compare('เปรียบเทียบความเร็ว valve กับ brass rod', aspects=['ความเร็ว'])
        self.assertIn('เปรียบเทียบ:', response['answer'])
        self.assertIn('ไม่พบในข้อความที่ค้นพบ', response['answer'])


class MeasuredComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tool = patch('ragsale.rag.agent_reports.execute_tool', side_effect=tool).start()
        self.extract = patch('ragsale.rag.agent_reports._extract', return_value=Findings()).start()
        self.addCleanup(patch.stopall)

    def compare(self, texts, question, aspect):
        with patch.dict(TEXT, texts):
            return run_comparison(question, intent('comparison', project_names=['valve', 'brass rod'], aspects=[aspect]),
                                  PROJECTS, [], 3, time.monotonic() + 60, 6)

    def test_accuracy_is_read_by_python_with_a_shared_wording_and_ranked(self):
        # Live 2026-10-16: Cocopure "accuracy" came back as "label completeness inspection".
        response = self.compare({'p1': 'Bottle label completeness inspection\nInspection Match rate(%): 99.87%',
                                 'p2': 'Inspection Match rate(%): 98%\nimage detection accuracy: 95.417 % @'},
                                'Which project has more accuracy? valve or brass rod', 'accuracy')
        self.assertIn('- QVX_Valve Inspection: Inspection Match rate(%): 99.87% [1]', response['answer'])
        self.assertIn('- brass rod: Inspection Match rate(%): 98% [2]', response['answer'])  # Not 95.417 %.
        self.assertIn('→ Highest to lowest: QVX_Valve Inspection (99.87%) > brass rod (98%)', response['answer'])
        self.extract.assert_not_called()  # Python read every value.
        self.assertIn('inspection match rate', self.tool.call_args.args[1]['question'])
        self.assertEqual(response['agent_coverage']['read_by_python'], 2)

    def test_qwen_value_without_a_number_is_dropped_for_a_measure(self):
        self.extract.return_value = Findings.model_validate({'findings': [
            {'aspect_number': 1, 'value': 'label completeness inspection', 'quote': 'Bottle label completeness inspection'}]})
        response = self.compare({'p1': 'Bottle label completeness inspection', 'p2': 'Accuracy is checked daily'},
                                'Which project has more accuracy? valve or brass rod', 'accuracy')
        self.assertIn('- QVX_Valve Inspection: not found in the retrieved excerpts', response['answer'])
        self.assertNotIn('→', response['answer'])
        self.assertGreaterEqual(response['agent_coverage']['unverified_values'], 1)

    def test_ranges_and_different_wordings(self):
        response = self.compare({'p1': 'Lead time about 7-11 WKs after PO', 'p2': 'Lead time about 3 months after PO'},
                                'Compare the lead time of valve and brass rod', 'lead time')
        # A range is ordered as a whole: 8-12 weeks (56-84 days) is shorter than 3 months (90 days).
        self.assertIn('→ Longest to shortest: brass rod (3 months) > QVX_Valve Inspection (7-11 WKs)', response['answer'])
        response = self.compare({'p1': 'Lead time about 7-11 WKs after PO', 'p2': 'Lead time about 2-3 months after PO'},
                                'Compare the lead time of valve and brass rod', 'lead time')
        self.assertIn('7-11 WKs', response['answer'])
        self.assertNotIn('→', response['answer'])  # Overlapping ranges (56-84 vs 60-90 days): no order.
        response = self.compare({'p1': 'Process T/Time: 0.4 sec/ea', 'p2': 'Cycle time 1.2 sec per rod'},
                                'Compare cycle time of valve and brass rod', 'cycle time')
        self.assertIn('→ Longest to shortest time per piece: brass rod (1.2 sec) > QVX_Valve Inspection (0.4 sec)'
                      ' (stated with different wordings: t/time, cycle time)', response['answer'])


class GroupedProjectComparisonTests(unittest.TestCase):
    def test_each_file_of_a_grouped_project_keeps_its_value_and_nothing_is_ranked(self):
        # Live 2026-10-19: "Packing line QA" (Decal 0.4 sec/ea + Tray Checker 2 sec/ea) showed 0.4 only.
        packing = {'project_id': 'g', 'project_name': 'Packing line QA', 'documents': [
            {'document_id': 'd3', 'filename': 'Test Report Decal.pdf'}, {'document_id': 'dw', 'filename': 'Tray Checker.pdf'}]}
        texts = {'d3': 'Process T/Time: 0.4 sec/ea', 'dw': 'Process T/Time: 2 sec/ea', 'd1': 'Process T/Time: 6sec, 600ea/h'}

        def search(name, args, deadline=None):
            groups = []
            for p in [packing, PROJECTS[0]]:
                if p['project_id'] in args['project_ids']:
                    groups.append({'project_id': p['project_id'], 'project_name': p['project_name'], 'status': 'candidates_found',
                                   'evidence': [{'source_id': 's' + d['document_id'], 'chunk_id': 's' + d['document_id'],
                                                 'document_id': d['document_id'], 'filename': d['filename'], 'page': 4,
                                                 'chunk_index': 0, 'text': texts[d['document_id']], 'distance': .2}
                                                for d in p['documents']]})
            return {'ok': True, 'coverage': {}, 'projects': groups}
        with patch('ragsale.rag.agent_reports.execute_tool', side_effect=search), \
             patch('ragsale.rag.agent_reports._extract', return_value=Findings()) as extract:
            response = run_comparison('Compare the cycle time of Packing line QA and valve',
                                      intent('comparison', project_names=['Packing line QA', 'valve'], aspects=['cycle time']),
                                      [packing, PROJECTS[0]], [], 3, time.monotonic() + 60, 6)
        self.assertIn('- Packing line QA: Process T/Time: 0.4 sec/ea (Test Report Decal.pdf); '
                      'Process T/Time: 2 sec/ea (Tray Checker.pdf)', response['answer'])
        self.assertNotIn('→', response['answer'])  # Two different values: no single order.
        extract.assert_not_called()


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tool = patch('ragsale.rag.agent_reports.execute_tool', side_effect=tool).start()
        self.section = patch('ragsale.rag.agent_reports._section', return_value=SectionPoints()).start()
        self.addCleanup(patch.stopall)

    def report(self, question='Generate a report for valve inspection', selected=(), names=('valve',), calls=6,
               seconds=60):
        return run_report(question, intent('report', project_names=list(names)), PROJECTS, list(selected),
                          time.monotonic() + seconds, calls)

    def test_report_sections_cite_quotes_and_markdown_lists_sources(self):
        def section(name, title, excerpts, language, remaining, description=''):
            if title == 'Specifications and performance':
                return SectionPoints.model_validate({'points': [
                    {'text': 'Cycle time is 0.4 seconds per piece.', 'quote': 'Process T/Time: 0.4 sec/ea'},
                    {'text': 'Accuracy is 99%.', 'quote': 'Process T/Time: 0.4 sec/ea'},  # number not in quote
                    {'text': 'Uses a BASLER camera.', 'quote': 'Camera: BASLER'}]})  # quote not in text
            if title == 'Hardware and equipment':
                return SectionPoints.model_validate({'points': [
                    {'text': '• Camera: QVX 5MP.', 'quote': 'Camera: QVX 5MP'},
                    {'text': 'x' * 400, 'quote': 'Camera: QVX 5MP'}]})  # Over-long: dropped alone.
            return SectionPoints()
        self.section.side_effect = section
        response = self.report()
        self.assertEqual(self.tool.call_count, len(SECTIONS))
        self.assertTrue(all(c.args[0] == 'search_project' for c in self.tool.call_args_list))
        self.assertIn('Project report: QVX_Valve Inspection', response['answer'])
        self.assertIn('- Cycle time is 0.4 seconds per piece. [1]', response['answer'])
        self.assertNotIn('99%', response['answer'])
        self.assertNotIn('BASLER', response['answer'])
        self.assertIn('3 points were dropped', response['answer'])
        self.assertIn('- Camera: QVX 5MP. [1]', response['answer'])
        self.assertIn('- Not found in the retrieved excerpts.', response['answer'])
        report = response['report']
        self.assertEqual(report['filename'], 'QVX_Valve-Inspection-report.md')
        self.assertIn('## Specifications and performance', report['markdown'])
        self.assertIn('- [1] QVX_Valve Inspection.pdf, page 3', report['markdown'])
        self.assertEqual(response['agent_coverage']['points'], 2)

    def test_repeated_point_across_sections_is_listed_once(self):
        self.section.return_value = SectionPoints.model_validate({'points': [
            {'text': 'Camera: QVX 5MP.', 'quote': 'Camera: QVX 5MP'}]})
        self.assertEqual(self.report()['answer'].count('Camera: QVX 5MP.'), 1)

    def test_model_call_budget_leaves_later_sections_unreviewed(self):
        response = self.report(calls=2)
        self.assertEqual(self.section.call_count, 2)
        self.assertIn('Not reviewed (time/step limit).', response['answer'])
        self.assertTrue(response['insufficient_evidence'])

    def test_unknown_project_asks_and_several_selected_ask_for_one(self):
        response = self.report('Generate a project report', names=())
        self.assertEqual(response['type'], 'clarification')
        self.assertEqual(len(response['project_options']), 4)
        self.tool.assert_not_called()
        response = self.report(selected=['p1', 'p2'], names=())
        self.assertEqual(response['type'], 'clarification')
        self.assertEqual([p['project_id'] for p in response['project_options']], ['p1', 'p2'])
        response = self.report('Report', selected=['p2'], names=())
        self.assertIn('brass rod', response['answer'])

    def test_thai_report(self):
        response = self.report('สรุปรายงานโปรเจค brass rod', names=['brass rod'])
        self.assertIn('รายงานโครงการ: brass rod', response['answer'])
        self.assertIn('ภาพรวมและวัตถุประสงค์', response['report']['markdown'])
        self.assertEqual(self.section.call_args.args[3], 'Thai')

    def test_retrieval_failure_generates_no_report(self):
        self.tool.side_effect = None
        self.tool.return_value = {'ok': False, 'error': {'code': 'retrieval_failed', 'message': 'x'}}
        response = self.report()
        self.assertEqual(response['reason'], 'retrieval_failed')
        self.assertNotIn('report', response)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        patch('ragsale.rag.agent_controller.list_projects', return_value=PROJECTS).start()
        self.intent = patch('ragsale.rag.agent_controller.classify_question').start()
        self.report = patch('ragsale.rag.agent_controller.run_report', return_value={'answer': 'report'}).start()
        self.compare = patch('ragsale.rag.agent_controller.run_comparison', return_value={'answer': 'compared'}).start()
        self.loop = patch('ragsale.rag.agent_controller._decide').start()
        self.addCleanup(patch.stopall)

    def test_report_and_comparison_intents_use_their_pipelines(self):
        from ragsale.rag.agent_controller import agent_chat
        self.intent.return_value = intent('report')
        self.assertEqual(agent_chat('Report valve')['answer'], 'report')
        self.intent.return_value = intent('comparison')
        self.assertEqual(agent_chat('Compare A and B')['answer'], 'compared')
        self.loop.assert_not_called()

    def test_ranking_questions_find_then_rank(self):
        from ragsale.rag.agent_controller import agent_chat
        rank = patch('ragsale.rag.agent_controller.rank_projects', return_value={'answer': 'ranked'}).start()
        found = {'answer': 'found', 'sources': []}
        discover = patch('ragsale.rag.agent_controller.discover_projects', return_value=found).start()
        self.intent.return_value = intent('discovery', criterion='uses BASLER', rank_by='accuracy')
        self.assertEqual(agent_chat('Which project using BASLER has the highest accuracy?')['answer'], 'ranked')
        self.assertIs(rank.call_args.args[3], found)
        self.assertEqual(discover.call_args.args[0], 'uses BASLER')  # The condition alone is judged.
        self.intent.return_value = intent('discovery', criterion='', rank_by='accuracy')
        agent_chat('Which project has the highest accuracy?')
        self.assertIsNone(rank.call_args.args[3])
        self.assertEqual(discover.call_count, 1)  # Nothing to find first: every project is ranked.
        self.assertEqual((len(rank.call_args.args[2]), rank.call_args.kwargs['named']), (len(PROJECTS), False))
        # Two named projects: only those are ranked (2026-10-26: all projects were).
        self.intent.return_value = intent('discovery', criterion='', rank_by='accuracy',
                                          project_names=['brass rod', 'Valve Inspection'])
        agent_chat('Which has the highest accuracy, brass rod or Valve Inspection?')
        self.assertEqual(sorted(p['project_id'] for p in rank.call_args.args[2]), ['p1', 'p2'])
        self.assertTrue(rank.call_args.kwargs['named'])

    def test_follow_up_questions_use_the_previous_answers_projects(self):
        from ragsale.rag.agent_controller import agent_chat
        # "what project use Tower Light" answered brass rod; then "summarize that project".
        self.intent.return_value = intent('report')
        agent_chat('summarize that project', previous_project_ids=['p2'])
        self.assertEqual(self.report.call_args.args[3], ['p2'])
        agent_chat('สรุปโปรเจคนั้นหน่อย', previous_project_ids=['p2'])
        self.assertEqual(self.report.call_args.args[3], ['p2'])
        # Several earlier projects: "that project" asks which; "compare them" compares them all.
        response = agent_chat('summarize that project', previous_project_ids=['p1', 'p2'])
        self.assertEqual((response['type'], response['reason']), ('clarification', 'follow_up_choice'))
        self.assertEqual(sorted(p['project_id'] for p in response['project_options']), ['p1', 'p2'])
        self.intent.return_value = intent('comparison')
        agent_chat('compare them', previous_project_ids=['p1', 'p2'])
        self.assertEqual(sorted(self.compare.call_args.args[3]), ['p1', 'p2'])

    def test_comparing_more_than_six_earlier_projects_on_a_measure_ranks_them(self):
        from ragsale.rag.agent_controller import agent_chat
        rank = patch('ragsale.rag.agent_controller.rank_projects', return_value={'answer': 'ranked'}).start()
        many = [{'project_id': f'q{i}', 'project_name': f'Project {i}', 'documents': [{'document_id': f'e{i}',
                 'filename': f'Project {i}.pdf'}]} for i in range(7)]
        with patch('ragsale.rag.agent_controller.list_projects', return_value=PROJECTS + many):
            self.intent.return_value = intent('comparison', aspects=['cycle time'])
            self.assertEqual(agent_chat('compare their cycle time', previous_project_ids=[p['project_id'] for p in many])['answer'], 'ranked')
        self.assertEqual((rank.call_args.args[1].rank_by, len(rank.call_args.args[2])), ('cycle time', 7))

    def test_a_written_name_or_a_new_question_ignores_the_memory(self):
        from ragsale.rag.agent_controller import agent_chat
        self.intent.return_value = intent('report', project_names=['brass rod'])
        agent_chat('summarize brass rod', previous_project_ids=['p1'])   # The name wins.
        self.assertNotIn('p1', self.report.call_args.args[3])
        self.intent.return_value = intent('report', project_names=['Test Report Decal'])
        agent_chat('Generate a report for Test Report Decal', previous_project_ids=['p1'])
        self.assertNotIn('p1', self.report.call_args.args[3])
        self.intent.return_value = intent('comparison')
        agent_chat('Compare the price of all projects', previous_project_ids=['p1', 'p2'])  # No reference.
        self.assertNotEqual(sorted(self.compare.call_args.args[3] or []), ['p1', 'p2'])

    def test_unresolved_comparison_falls_back_and_compare_button_compares(self):
        from ragsale.rag.agent_controller import agent_chat
        from ragsale.rag.agent_controller import Decision
        self.compare.return_value = None
        self.intent.return_value = intent('comparison')
        self.loop.return_value = Decision(action='insufficient')
        self.assertTrue(agent_chat('Compare them')['insufficient_evidence'])
        self.loop.assert_called()
        self.compare.return_value = {'answer': 'compared'}
        self.intent.return_value = intent('ambiguous_question')
        agent_chat('Accuracy?', selected_project_ids=['p1', 'p2'])
        self.assertEqual(self.compare.call_args.args[1].intent, 'comparison')

    def test_a_report_of_several_projects_compares_them_without_asking(self):
        from ragsale.rag.agent_controller import agent_chat
        # Named in the question: those projects, on the default aspects.
        self.intent.return_value = intent('report', project_names=['brass rod', 'Valve Inspection'],
                                          aspects=['summary'])
        self.assertEqual(agent_chat('summarize brass rod, Valve Inspection')['answer'], 'compared')
        asked, selected = self.compare.call_args.args[1], self.compare.call_args.args[3]
        self.assertEqual((asked.intent, asked.aspects, sorted(selected)), ('comparison', [], ['p1', 'p2']))
        # The "Compare these projects" button resends the question with the projects selected.
        agent_chat('summarize brass rod, Valve Inspection', selected_project_ids=['p1', 'p2'])
        self.assertEqual(self.compare.call_args.args[1].intent, 'comparison')
        # One project is still a full report.
        self.intent.return_value = intent('report', project_names=['brass rod'])
        self.assertEqual(agent_chat('summarize brass rod')['answer'], 'report')
        self.report.assert_called_once()


class RankTests(unittest.TestCase):
    """Find, then rank: Python reads and orders the values; no model call."""

    def setUp(self):
        patch.dict(TEXT, {'p1': 'Inspection Match rate(%): 99.87%', 'p2': 'Inspection Match rate(%): 98%',
                          'p3': 'Decal position check', 'p4': 'Inspection Match rate(%): 99.87%'}).start()
        patch('ragsale.rag.agent_reports._search', side_effect=lambda name, args, deadline: tool(name, args)).start()
        self.addCleanup(patch.stopall)
        # Discovery found p1-p3 for "uses BASLER", citing its own sources 1-3.
        names = {p['project_id']: p['project_name'] for p in PROJECTS}
        self.found = {'answer': 'Projects with supporting excerpts: uses BASLER',
                      'agent_coverage': {'searched_projects': 4, 'total_projects': 4},
                      'sources': [{'citation': n, 'metadata': {'project_id': f'p{n}', 'project_name': names[f'p{n}']}}
                                  for n in (1, 2, 3)]}

    def rank(self, question, found):
        return rank_projects(question, intent('discovery', criterion='uses BASLER', rank_by='accuracy'),
                             PROJECTS, found, 3, time.monotonic() + 60)

    def test_found_projects_are_grouped_by_value_and_cited_after_discoverys_sources(self):
        response = self.rank('Which project using BASLER has the highest accuracy?', self.found)
        self.assertEqual(response['answer'].splitlines()[:6], [
            'Highest accuracy among projects that match "uses BASLER": 99.87% (QVX_Valve Inspection)', '',
            '99.87%', '  • QVX_Valve Inspection [4]', '98%', '  • brass rod [5]'])
        lines = response['answer'].splitlines()
        self.assertIn('No accuracy found: Test Report Decal', lines)
        self.assertIn('Measured as "Inspection match rate" in every report.', lines)
        self.assertIn('Match "uses BASLER": brass rod [2], QVX_Valve Inspection [1], Test Report Decal [3]', lines)
        self.assertNotIn('Test Report ยา', response['answer'])  # Not among discovery's projects.
        self.assertEqual([s['citation'] for s in response['sources']], [1, 2, 3, 4, 5])
        self.assertEqual(response['agent_coverage']['intent'], 'ranking')

    def test_lowest_and_ties_and_every_project_without_a_condition(self):
        self.assertTrue(self.rank('Which BASLER project has the lowest accuracy?', self.found)['answer'].startswith(
            'Lowest accuracy among projects that match "uses BASLER": 98% (brass rod)'))
        response = self.rank('Which project has the highest accuracy?', None)
        self.assertTrue(response['answer'].startswith('Highest accuracy of all projects: 99.87% (2 projects, tied)'))
        self.assertIn('  • Test Report ยา [4]', response['answer'].splitlines())

    def test_named_projects_are_named_in_the_headline(self):
        response = rank_projects('Which has the highest accuracy, brass rod or Valve?',
                                 intent('discovery', criterion='', rank_by='accuracy'), PROJECTS[:2], None, 3,
                                 time.monotonic() + 60, named=True)
        self.assertTrue(response['answer'].startswith(
            'Highest accuracy among QVX_Valve Inspection, brass rod: 99.87% (QVX_Valve Inspection)'))

    def test_nothing_found_returns_discoverys_answer(self):
        empty = {'answer': 'No reviewed project excerpt clearly shows: uses BASLER', 'sources': []}
        self.assertIs(self.rank('Which project using BASLER has the highest accuracy?', empty), empty)


class FollowUpAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_the_previous_answers_projects_reach_the_agent(self):
        with patch('ragsale.api.chat.agent_chat', return_value={'type': 'answer', 'answer': 'ok', 'sources': [],
                                                               'insufficient_evidence': False}) as chat:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                response = await client.post('/api/chat', json={'question': 'summarize that project',
                                                                'previous_project_ids': ['p2']})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(chat.call_args.args[4], ['p2'])


class ReportAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_report_file_is_returned_by_chat_api(self):
        report = {'title': 'Project report: X', 'filename': 'X-report.md', 'markdown': '# X\n'}
        with patch.dict('os.environ', {'RAG_CHAT_MODE': 'agent'}), patch('ragsale.api.chat.agent_chat', return_value={
                'type': 'answer', 'answer': 'X', 'sources': [], 'insufficient_evidence': False, 'report': report}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                response = await client.post('/api/chat', json={'question': 'Report X'})
        self.assertEqual(response.json()['report'], report)


if __name__ == '__main__':
    unittest.main()
