import time
import io
import json
import os
import re
import unittest
from unittest.mock import patch

import httpx

from ragsale.api.main import app
from ragsale.rag.agent_controller import (agent_chat, AskBack, Decision, _checked_ask_back, _decide, _context,
                                         MAX_INPUT_BYTES, _size, _decision_schema)
from ragsale.rag.agent_discovery import QuestionIntent
from pydantic import ValidationError
from ragsale.rag.answering import GenerationError
from test_agent_tools import PROJECTS


def action(kind, **kwargs):
    # Older tests wrote answers as text + citations; give each cited source a claim that
    # quotes the fixture evidence, so they keep testing routing rather than claim format.
    if kind == 'answer' and 'claims' not in kwargs and kwargs.get('citations'):
        text = re.sub(r'\s*\[\d+\]', '', kwargs['answer']).strip(' .') or 'Fact'
        kwargs['claims'] = [{'text': text, 'quote': 'BASLER cameras are used', 'citation': n}
                            for n in kwargs['citations']]
    return Decision(action=kind, **kwargs)


def result(projects=PROJECTS):
    return {'ok': True, 'coverage': {'catalog_version': 'v1', 'next_offset': None},
            'projects': [{**p, 'status': 'candidates_found', 'evidence': [
                {'source_id': 'c' + p['project_id'], 'chunk_id': 'c' + p['project_id'],
                 'document_id': p['documents'][0]['document_id'], 'filename': p['documents'][0]['filename'],
                 'page': 9, 'chunk_index': 0, 'text': 'BASLER cameras are used for inspection.', 'distance': .2}
            ]} for p in projects]}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = patch('ragsale.rag.agent_controller.list_projects', return_value=PROJECTS).start()
        self.model = patch('ragsale.rag.agent_controller._decide').start()
        self.tool = patch('ragsale.rag.agent_controller.execute_tool', return_value=result()).start()
        self.intent = patch('ragsale.rag.agent_controller.classify_question',
                            return_value=QuestionIntent(intent='scoped_question')).start()
        self.discover = patch('ragsale.rag.agent_controller.discover_projects').start()
        self.gather = patch('ragsale.rag.agent_controller._gather', return_value=(
            [{**p, 'evidence': [{'distance': d}]} for p, d in zip(PROJECTS, (.4, .2))], True, None)).start()
        # The name checks read stored pages (find_text); tests never touch the live database.
        self.find_text = patch('ragsale.rag.agent_controller.find_text', return_value={}).start()
        # The ask-back is Qwen's own question; tests never call Ollama.
        self.ask = patch('ragsale.rag.agent_controller.call_qwen',
                         return_value=AskBack(question='Which project do you mean?')).start()
        self.addCleanup(patch.stopall)

    def test_a_bare_name_asks_what_to_look_up_before_any_model_call(self):
        # 2026-11-17: "hitachi" searched the manuals for nothing in particular and Qwen's reply ran
        # past its output limit ("Please retry").
        hitachi = [{'project_id': f'h{i}', 'project_name': f'Hitachi_UX_{kind}', 'kind': 'reference',
                    'documents': [{'document_id': f'dh{i}', 'filename': f'Hitachi_UX_{kind}.pdf'}]}
                   for i, kind in enumerate(('Instruction_Manual', 'Technical_Manual'))]
        self.catalog.return_value = PROJECTS + hitachi
        for question in ('hitachi', 'Hitachi UX', 'the hitachi manual'):
            response = agent_chat(question)
            self.assertEqual((response['type'], response['reason']), ('clarification', 'bare_name'), question)
            self.assertIn('Hitachi UX', response['answer'])
            self.assertIn('What communication interfaces does Hitachi UX have?',
                          [s['question'] for s in response['suggested_questions']])
            self.assertEqual(response['project_options'], [])
        self.assertEqual(agent_chat('โครงการ hitachi')['suggested_questions'][0]['question'], 'สเปคของ Hitachi UX')
        self.intent.assert_not_called()
        self.model.assert_not_called()
        # A question about the name, or a click on a project button, is answered as before.
        self.model.return_value = action('answer', answer='RS-232C [1]', citations=[1])
        self.assertEqual(agent_chat('hitachi RS-232C baud rate')['type'], 'answer')
        self.assertEqual(agent_chat('hitachi', 3, ['h0'])['type'], 'answer')

    def test_a_named_product_labelled_discovery_without_which_is_answered_from_its_files(self):
        # 👎 2026-11-18: "การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi" came back as discovery; discovery
        # leaves manuals out, so the Hitachi UX manuals were never searched and all 42 projects were ruled out.
        hitachi = [{'project_id': f'h{i}', 'project_name': f'Hitachi_UX_{kind}', 'kind': 'reference',
                    'documents': [{'document_id': f'dh{i}', 'filename': f'Hitachi_UX_{kind}.pdf'}]}
                   for i, kind in enumerate(('Instruction_Manual', 'Technical_Manual'))]
        self.catalog.return_value = PROJECTS + hitachi
        self.find_text.side_effect = lambda word, projects: {p['project_id']: {} for p in projects
                                                            if word in p['project_name'].lower()}
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='connections',
                                                  required_terms=['Hitachi', 'ink jet'])
        self.model.return_value = action('answer', answer='RS-232C [1]', citations=[1])
        agent_chat('การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi')
        self.discover.assert_not_called()
        name, args = self.tool.call_args_list[0].args
        self.assertEqual((name, sorted(args['project_ids'])), ('compare_projects', ['h0', 'h1']))
        # A real "which projects" question stays a search of every project.
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        self.assertEqual(agent_chat('Which projects use a Hitachi ink jet printer?')['answer'], 'listed')

    def test_input_with_nothing_to_search_for_gets_example_questions(self):
        # 👎 2026-11-18: "l" was labelled ambiguous and answered "Which project do you mean?" with buttons.
        for question in ('l', '?', ' 1 ', 'asdfgh', 'thanks'):
            response = agent_chat(question)
            self.assertEqual((response['type'], response['reason']), ('clarification', 'unclear_input'), question)
            self.assertEqual(response['project_options'], [])
            self.assertTrue(response['suggested_questions'])
        self.assertIn('No document contains \u201casdfgh\u201d', agent_chat('asdfgh')['answer'])
        self.assertNotIn('No document contains', agent_chat('thanks')['answer'])
        self.assertEqual(agent_chat('ก')['answer'], 'กรุณาพิมพ์คำถามเกี่ยวกับโครงการที่ผ่านมา เช่น')
        self.intent.assert_not_called()
        self.model.assert_not_called()
        # Words the documents use, Thai questions and greetings are answered as before.
        self.find_text.side_effect = lambda word, projects: {'p1': {}} if word.casefold() == 'plc' else {}
        self.model.return_value = action('answer', answer='PLC [1]', citations=[1])
        for question in ('PLC', 'ราคาเท่าไหร่'):
            self.assertNotEqual(agent_chat(question).get('reason'), 'unclear_input', question)
        self.assertEqual(self.intent.call_count, 2)

    def test_a_vague_question_is_asked_back_by_qwen_in_words(self):
        self.intent.return_value = QuestionIntent(intent='ambiguous_question')
        # Rule audit 2026-11-23: input naming nothing ("asdfgh zxcvbn") is asked back by Qwen too;
        # the example-questions safety net only replaced Qwen's question and was deleted.
        self.ask.return_value = AskBack(question='Could you clarify what you are asking about?')
        self.assertEqual(agent_chat('asdfgh zxcvbn')['reason'], 'ask_back')
        self.assertEqual(agent_chat('Which camera?')['reason'], 'ask_back')
        self.ask.return_value = AskBack(question='ต้องการทราบราคาของโครงการไหน?')
        self.assertEqual(agent_chat('ราคาเท่าไหร่')['answer'], 'ต้องการทราบราคาของโครงการไหน?')

    def test_other_projects_about_a_named_one_search_the_rest_for_its_name(self):
        # 👎 2026-11-19: "มีโปรเจ็คเกี่ยวกับ Acme อันอื่นอีกไหม" was answered from ACME's own files.
        self.intent.return_value = QuestionIntent(intent='scoped_question', project_names=['Cars'], criterion='about cars')
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        agent_chat('Are there other projects about cars?')
        intent, scope = self.discover.call_args.args[1], self.discover.call_args.args[2]
        self.assertEqual((intent.intent, intent.required_terms), ('discovery', ['Cars']))
        self.assertEqual([p['project_id'] for p in scope], ['p2'])  # Cars itself is left out.
        # Without "other", a named project is still the subject.
        self.model.return_value = action('answer', answer='Uses a camera [1]', citations=[1])
        self.discover.reset_mock()
        agent_chat('What camera does the cars project use?')
        self.discover.assert_not_called()

    def test_a_project_name_matching_no_project_is_searched_as_a_topic(self):
        # 👎 2026-11-19: "Hair Inspection project" -> Qwen named a project "Hair Inspection"; the decision
        # loop paged through the catalog and hit its step limit.
        self.intent.return_value = QuestionIntent(intent='scoped_question', project_names=['Hair Inspection'])
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        self.assertEqual(agent_chat('Hair Inspection project')['answer'], 'listed')
        intent = self.discover.call_args.args[1]
        self.assertEqual((intent.intent, intent.required_terms, intent.criterion),
                         ('discovery', ['Hair Inspection'], 'Hair Inspection'))
        self.model.assert_not_called()

    def test_projects_python_recognises_are_shown_to_qwen_first(self):
        # 2026-11-20: with 75 documents Qwen saw only the first 40 names, mostly Open eVision manuals.
        manuals = [{'project_id': f'm{i}', 'project_name': f'D1{i:02d}ET-Manual', 'kind': 'reference',
                    'documents': [{'document_id': f'dm{i}', 'filename': f'D1{i:02d}ET-Manual.pdf'}]} for i in range(45)]
        self.catalog.return_value = manuals + PROJECTS
        self.model.return_value = action('answer', answer='Uses a camera [1]', citations=[1])
        agent_chat('What camera does the People project use?')
        self.assertEqual(self.intent.call_args.args[1][0], 'People')
        # A question naming no project: the catalog order, unchanged.
        agent_chat('Which camera is best?')
        self.assertEqual(self.intent.call_args.args[1][:2], ['D100ET-Manual', 'D101ET-Manual'])

    def test_the_rules_that_fired_are_returned_with_the_answer(self):
        self.assertEqual(agent_chat('l')['agent_coverage']['rules_fired'], ['unclear_input'])
        with patch.dict(os.environ, {'RAGSALE_RULES_OFF': 'unclear_input'}):
            self.intent.return_value = QuestionIntent(intent='ambiguous_question')
            response = agent_chat('l')
        self.assertNotIn('unclear_input', response['agent_coverage']['rules_fired'])

    def test_discovery_questions_use_discovery_pipeline_not_decision_loop(self):
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='uses BASLER')
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        self.assertEqual(agent_chat('กล้อง BASLER ใช้ใน project ไหนบ้าง')['answer'], 'listed')
        self.model.assert_not_called()
        self.tool.assert_not_called()
        args = self.discover.call_args.args
        self.assertEqual([p['project_id'] for p in args[2]], ['p1', 'p2'])
        self.assertIsNone(args[6])  # Review calls are bounded by the time budget only, not the 7-call loop.
        self.assertLess(args[5] - time.monotonic(), 181)  # 2 projects: the usual 180 s.

    def test_a_large_catalog_gives_which_projects_questions_more_time(self):
        from ragsale.rag.agent_controller import discovery_seconds
        self.assertEqual([discovery_seconds(n) for n in (42, 100, 420, 2000)], [180, 180, 500, 600])
        many = [{'project_id': f'q{i}', 'project_name': f'Project {i}', 'kind': 'project',
                 'documents': [{'document_id': f'dq{i}', 'filename': f'Project {i}.pdf'}]} for i in range(420)]
        self.catalog.return_value = many
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='uses BASLER')
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        agent_chat('Which projects use BASLER cameras?')
        self.assertGreater(self.discover.call_args.args[5] - time.monotonic(), 490)

    def test_unscoped_value_question_is_asked_back_in_words_without_project_buttons(self):
        # 👎 2026-11-19: "another" after "Acme" got buttons for the catalog's first six projects.
        self.intent.return_value = QuestionIntent(intent='ambiguous_question')
        response = agent_chat('What is the inspection accuracy of the BASLER camera?')
        self.assertEqual((response['type'], response['reason']), ('clarification', 'ask_back'))
        self.assertEqual(response['answer'], 'Which project do you mean?')
        self.assertEqual(response['project_options'], [])
        self.assertEqual(response['question'], 'What is the inspection accuracy of the BASLER camera?')
        self.assertEqual(response['agent_coverage']['asked_by'], 'qwen')
        self.discover.assert_not_called()
        self.model.assert_not_called()
        self.gather.assert_not_called()

    def test_python_checks_the_question_qwen_asks_back(self):
        tray = [{'project_id': 'w', 'project_name': 'Tray Checker', 'documents': []},
                  {'project_id': 'r', 'project_name': 'Report', 'documents': []}]
        def check(text, question='How much is it?', allowed=()):
            return _checked_ask_back(text, question, list(allowed), tray)
        self.assertEqual(check('Which report do you mean?'), 'Which report do you mean?')  # An ordinary word.
        self.assertIsNone(check('Do you mean Tray Checker?'))  # Not from the conversation.
        self.assertEqual(check('Do you mean Tray Checker?', allowed=tray[:1]), 'Do you mean Tray Checker?')
        self.assertIsNone(check('Do you mean the 560,000 baht project?'))  # A number the user did not write.
        self.assertIsNone(check('Which project?', question='ราคาเท่าไหร่'))  # A Thai question is asked back in Thai.
        self.assertIsNone(check('x' * 301))

    def test_an_unacceptable_question_back_becomes_python_s_plain_one(self):
        self.intent.return_value = QuestionIntent(intent='ambiguous_question')
        self.ask.return_value = AskBack(question='The price is 560,000 baht. Anything else?')
        response = agent_chat('How much does it cost?')
        self.assertEqual(response['answer'], 'Which project do you mean? Type its name.')
        self.assertEqual(response['agent_coverage']['asked_by'], 'python')
        self.ask.side_effect = GenerationError('Ollama is down')
        self.assertEqual(agent_chat('ราคาเท่าไหร่')['answer'], 'หมายถึงโครงการไหน? พิมพ์ชื่อโครงการได้เลย')

    def test_a_reply_to_an_ask_back_completes_the_question_that_was_asked(self):
        # "ราคาเท่าไหร่" -> "หมายถึงโครงการไหน?" -> "Cars": the price of Cars, not "what about Cars?".
        history = [{'question': 'ราคาเท่าไหร่', 'answer': 'หมายถึงโครงการไหน?', 'projects': [], 'asked_back': True}]
        with patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': 'x'}) as inner:
            response = agent_chat('Cars', 3, [], False, [], history)
        self.assertEqual(inner.call_args.args[0], 'ราคาเท่าไหร่ Cars')
        self.assertEqual(response['understood_as'], 'ราคาเท่าไหร่ Cars')
        # A reply that names no project is not joined to it: a follow-up or a new question.
        for reply in ('and for 350ml bottles?', 'Which projects use a PLC camera for label inspection?'):
            with patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': 'x'}) as inner, \
                 patch('ragsale.rag.agent_controller.understand', return_value=None):
                agent_chat(reply, 3, [], False, [], history)
            self.assertNotIn('ราคาเท่าไหร่', inner.call_args.args[0], reply)

    def test_named_project_is_a_hard_scope(self):
        self.intent.return_value = QuestionIntent(intent='ambiguous_question', project_names=['Cars'])
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('tool', tool_name='search_all_projects', arguments={'query': 'price'}),
                                  action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'price'}),
                                  action('answer', answer='Cars price [1].', citations=[1])]
        response = agent_chat('Cars price?')
        self.assertEqual(self.model.call_args.args[0]['selected_project_ids'], ['p1'])
        self.assertEqual(response['agent_coverage']['intent'], 'scoped_question')
        # Python's first search (question minus the project name), then Qwen's own query.
        self.assertEqual([c.args for c in self.tool.call_args_list],
                         [('search_project', {'project_id': 'p1', 'query': 'price?', 'top_k': 5}),
                          ('search_project', {'project_id': 'p1', 'query': 'price', 'top_k': 5})])

    def test_discovery_label_with_one_single_word_project_name_is_scoped(self):
        # Live 2026-10-08: "What equipment did Acme project use?" was labelled discovery.
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='use', project_names=['Cars'])
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'equipment'}),
                                  action('answer', answer='Camera [1].', citations=[1])]
        response = agent_chat('What equipment did Cars project use?')
        self.discover.assert_not_called()
        self.assertEqual(self.model.call_args.args[0]['selected_project_ids'], ['p1'])
        self.assertEqual(response['agent_coverage']['intent'], 'scoped_question')

    def test_cover_name_scopes_a_question_but_not_a_which_projects_question(self):
        catalog = [{**PROJECTS[0], 'documents': [{**PROJECTS[0]['documents'][0], 'cover_title': 'Electric vehicle battery check'}]},
                   PROJECTS[1]]
        self.catalog.return_value = catalog
        self.tool.return_value = result(catalog[:1])
        self.model.side_effect = [action('answer', answer='Camera [1].', citations=[1])]
        self.intent.return_value = QuestionIntent(intent='scoped_question', project_names=['electric vehicle battery'])
        response = agent_chat('What camera does the electric vehicle battery project use?')
        self.assertEqual(response['agent_coverage']['total_projects'], 1)  # Scoped to Cars.
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='checks batteries',
                                                  project_names=['electric vehicle battery'])
        agent_chat('Which projects check electric vehicle battery?')
        self.assertEqual(len(self.discover.call_args.args[2]), 2)  # All projects, not narrowed.

    def test_single_project_search_drops_its_name_and_takes_five_excerpts(self):
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('tool', tool_name='search_project',
                                         arguments={'project_id': 'p1', 'query': 'Cars project camera lighting'}),
                                  action('answer', answer='Camera [1].', citations=[1])]
        self.intent.return_value = QuestionIntent(intent='scoped_question', search_query='Cars equipment',
                                                  answer_words=['camera', 'lens'])
        agent_chat('Equipment?', selected_project_ids=['p1'])
        self.assertEqual([c.args for c in self.tool.call_args_list],
                         [('search_project', {'project_id': 'p1', 'query': 'equipment camera lens', 'top_k': 5}),
                          ('search_project', {'project_id': 'p1', 'query': 'camera lighting', 'top_k': 5})])

    def test_project_name_removal_keeps_generic_words_and_thai_compounds(self):
        from ragsale.rag.agent_controller import _without_project_name
        acme = {'project_name': 'ACME AUTO LABEL INSPECTION-REVISE1',
                 'documents': [{'filename': 'ACME AUTO LABEL INSPECTION-REVISE1.pdf'}]}
        medicine = {'project_name': 'Test Report ยา', 'documents': [{'filename': 'Test Report ยา.pdf'}]}
        self.assertEqual(_without_project_name('label inspection camera of Acme', acme), 'label inspection camera of')
        self.assertEqual(_without_project_name('ACME', acme), 'ACME')
        self.assertEqual(_without_project_name('ราคายา', medicine), 'ราคายา')
        neon = {'project_name': '01062026_SKYGUARD_01a 1 (1)', 'documents': [{'filename': '01062026_SKYGUARD_01a 1 (1).pdf'}]}
        self.assertEqual(_without_project_name('01062026_SKYGUARD_01a 1 (1) inspection accuracy', neon),
                         'inspection accuracy')  # Not "_ _ ( ) inspection accuracy".

    def test_answers_without_claims_become_not_found_instead_of_hitting_the_limit(self):
        # Live 2026-10-20: "How much accuracy of Skyguard project?" got "accuracy is not
        # stated" with no claims six times, then "reached its time or step limit" after 90 s.
        self.tool.return_value = result(PROJECTS[:1])
        self.model.return_value = action('answer', answer='The accuracy is not explicitly stated.')
        response = agent_chat('Accuracy?', selected_project_ids=['p1'])
        self.assertEqual(self.model.call_count, 2)  # One retry, then the verdict stands.
        self.assertEqual(response['reason'], 'insufficient_evidence')
        self.assertIn('documents of Cars', response['answer'])
        self.assertIn('ไม่พบคำตอบ', agent_chat('ความแม่นยำเท่าไหร่', selected_project_ids=['p1'])['answer'])
        # A retry that does quote a fact is still answered normally.
        self.model.reset_mock(return_value=True)
        self.model.side_effect = [action('answer', answer='Not stated.'), action('answer', answer='Cars [1]', citations=[1])]
        self.assertFalse(agent_chat('Camera?', selected_project_ids=['p1'])['insufficient_evidence'])

    def test_comparison_label_with_one_named_project_is_scoped(self):
        # Live 2026-10-09: ACME cycle time labelled comparison, answered from another project.
        self.intent.return_value = QuestionIntent(intent='comparison', project_names=['Cars'])
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('answer', answer='Cycle time [1]', citations=[1])]
        response = agent_chat('What is the process cycle time of the Cars inspection?')
        self.assertEqual(response['agent_coverage']['intent'], 'scoped_question')
        self.assertEqual(self.tool.call_args.args[1]['project_id'], 'p1')

    def test_unscoped_answers_name_each_claims_project(self):
        self.model.side_effect = [action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
                                  action('answer', answer='Uses BASLER [2]', citations=[2])]
        self.assertEqual(agent_chat('Which camera?')['answer'], 'People: Uses BASLER [2]')

    def test_similar_file_names_ask_only_among_those_files(self):
        catalog = PROJECTS + [{'project_id': 'p3', 'project_name': 'Cars 2',
                               'documents': [{'document_id': 'd3', 'filename': 'Cars 2.pdf'}]}]
        self.catalog.return_value = catalog
        for kind in ['scoped_question', 'ambiguous_question', 'discovery']:
            self.intent.return_value = QuestionIntent(intent=kind, project_names=['Cars'])
            response = agent_chat('What is the price of Cars?')
            self.assertEqual(response['type'], 'clarification')
            self.assertEqual(response['reason'], 'similar_names')
            self.assertEqual([p['project_id'] for p in response['project_options']], ['p1', 'p3'])
        self.model.assert_not_called()
        self.tool.assert_not_called()
        self.gather.assert_not_called()  # Never the closest projects of the whole catalog.

    def test_picking_one_similar_file_answers_inside_it(self):
        self.catalog.return_value = PROJECTS + [{'project_id': 'p3', 'project_name': 'Cars 2',
                                                 'documents': [{'document_id': 'd3', 'filename': 'Cars 2.pdf'}]}]
        self.intent.return_value = QuestionIntent(intent='scoped_question', project_names=['Cars'])
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('answer', answer='Price [1]', citations=[1])]
        response = agent_chat('What is the price of Cars?', selected_project_ids=['p1'])
        self.assertEqual(response['type'], 'answer')
        self.assertEqual(self.tool.call_args.args[1]['project_id'], 'p1')

    def test_project_named_as_reference_point_stays_discovery(self):
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='uses cameras', project_names=['Cars'])
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        for question in ['Which projects other than Cars use cameras?', 'โปรเจคไหนนอกจาก Cars ที่ใช้กล้อง']:
            agent_chat(question)
            self.assertEqual(self.discover.call_args.args[0], question)
        self.assertEqual(self.discover.call_count, 2)

    def test_which_question_about_one_named_project_is_scoped(self):
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='standard')
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'standard'}),
                                  action('answer', answer='IPC [1].', citations=[1])]
        agent_chat('Which standard does the Cars project follow?')
        self.discover.assert_not_called()
        self.assertEqual(self.model.call_args.args[0]['selected_project_ids'], ['p1'])

    def test_selected_projects_turn_ambiguous_into_scoped(self):
        self.intent.return_value = QuestionIntent(intent='ambiguous_question')
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'accuracy'}),
                                 action('answer', answer='Cars [1].', citations=[1])]
        response = agent_chat('Accuracy?', selected_project_ids=['p1'])
        self.assertEqual(response['agent_coverage']['intent'], 'scoped_question')

    def test_clarification_preserves_real_choices_and_question(self):
        self.model.return_value = action('clarify',
                                        answer='Which project’s accuracy?', project_ids=['p1', 'p2'])
        response = agent_chat('What accuracy does the camera have?')
        self.assertEqual((response['type'], response['reason']), ('clarification', 'ask_back'))
        self.assertEqual(response['answer'], 'Which project’s accuracy?')
        self.assertEqual(response['project_options'], [])
        self.tool.assert_not_called()

    def test_selected_scope_cannot_be_bypassed_and_cannot_be_reclarified(self):
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [
            action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
            action('tool', tool_name='search_project', arguments={'project_id': 'p2', 'query': 'camera'}),
            action('clarify', answer='Which?', project_ids=['p1']),
            action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'camera'}),
            action('answer', answer='BASLER [1].', citations=[1])]
        response = agent_chat('Camera?', selected_project_ids=['p1'])
        self.assertFalse(response['insufficient_evidence'])
        self.assertEqual([c.args for c in self.tool.call_args_list],
                         [('search_project', {'project_id': 'p1', 'query': 'Camera?', 'top_k': 5}),
                          ('search_project', {'project_id': 'p1', 'query': 'camera', 'top_k': 5})])

    def test_unknown_selected_id_fails_before_model_or_search(self):
        with self.assertRaises(ValueError):
            agent_chat('Camera?', selected_project_ids=['missing'])
        self.model.assert_not_called()
        self.tool.assert_not_called()

    def bolt_page(self):
        found = result(PROJECTS[:1])
        found['projects'][0]['evidence'][0]['text'] = 'Tower Light\nHMI\nControl Box\nIV2-G500MA + OP-10001\nIV2-G30F'
        self.tool.return_value = found

    def test_a_plain_list_answer_keeps_the_items_an_excerpt_states(self):
        # Live 2026-10-20 (Bolt Inspection): twice a correct list with no claims, then "not found".
        self.bolt_page()
        self.model.return_value = action('answer', answer='The project used: Tower Light, HMI, a Control Box and a laser')
        response = agent_chat('What equipment did use on Bolt Inspection project?', selected_project_ids=['p1'])
        self.assertEqual(response['answer'], '- Tower Light [1]\n- HMI [1]\n- Control Box [1]\n'
                                             '- IV2-G500MA + OP-10001 [1]\n- IV2-G30F [1]')  # No "laser".
        self.assertEqual(self.model.call_count, 1)
        # "Not stated" is never rescued, even when some of its words are in the excerpt.
        self.model.reset_mock(return_value=True)
        self.model.return_value = action('answer', answer='The Control Box and HMI do not state the accuracy.')
        self.assertEqual(agent_chat('Accuracy?', selected_project_ids=['p1'])['reason'], 'insufficient_evidence')

    def test_claims_written_as_json_inside_the_answer_are_verified(self):
        # qwen3:14b 2026-11-11: claims as JSON text in "answer", "claims" left empty.
        self.bolt_page()
        embedded = json.dumps({'claims': [{'claim': 'Tower Light', 'excerpt': 'Tower Light', 'source': 1},
                                          {'claim': 'A laser', 'excerpt': 'laser', 'source': 1}]})
        self.model.return_value = action('answer', answer=embedded)
        response = agent_chat('Which lighting is used?', selected_project_ids=['p1'])
        self.assertEqual(response['answer'], 'Tower Light [1]\n\n1 statement was removed because the cited '
                                             'text did not contain it.')
        self.assertEqual(self.model.call_count, 2)  # One retry for the rejected claim, as for any answer.

    def test_a_claim_whose_own_words_are_on_the_page_is_kept(self):
        # qwen3:14b S14 2026-11-11: "Tower Light" with a reworded quote was removed.
        self.bolt_page()
        self.model.return_value = action('answer', claims=[
            {'text': 'Tower Light', 'quote': 'tower lights on top', 'citation': 1},
            {'text': 'Laser marker', 'quote': 'laser', 'citation': 1}])
        response = agent_chat('Which lighting does the project use?', selected_project_ids=['p1'])
        self.assertTrue(response['answer'].startswith('Tower Light [1]'))
        self.assertNotIn('Laser', response['answer'])

    def test_the_question_repeated_as_a_claim_is_rejected(self):
        # qwen3:14b H15 2026-11-11: the question as the claim, with a real quote.
        self.bolt_page()
        self.model.return_value = action('answer', claims=[
            {'text': 'Which lighting does the project use?', 'quote': 'Tower Light', 'citation': 1}])
        response = agent_chat('Which lighting does the project use?', selected_project_ids=['p1'])
        self.assertNotIn('Which lighting', response['answer'])

    def test_equipment_answers_add_the_bare_model_codes_of_cited_pages(self):
        # Live 2026-10-20: the Hardware Setup page lists IV2-G30F with no word around it.
        self.bolt_page()
        self.model.return_value = action('answer', claims=[{'text': 'Tower Light', 'quote': 'Tower Light', 'citation': 1}])
        response = agent_chat('What equipment did the Bolt project use?', selected_project_ids=['p1'])
        self.assertEqual(response['answer'], '- Tower Light [1]\n- IV2-G500MA + OP-10001 [1]\n- IV2-G30F [1]')
        self.assertEqual(agent_chat('What lighting is used?', selected_project_ids=['p1'])['answer'], 'Tower Light [1]')

    def test_short_codes_are_quotes_only_as_whole_words(self):
        from ragsale.rag.agent_controller import _quoted
        self.bolt_page()
        self.model.return_value = action('answer', claims=[{'text': 'HMI', 'quote': 'HMI', 'citation': 1},
                                                           {'text': 'PC', 'quote': 'PC', 'citation': 1}])
        response = agent_chat('Which display is used?', selected_project_ids=['p1'])
        self.assertTrue(response['answer'].startswith('HMI [1]'))  # Kept, though only 3 characters.
        self.assertIn('1 statement was removed', response['answer'])  # "PC" is not on the page.
        self.assertFalse(_quoted('HMI', 'HMIX panel'))
        self.assertFalse(_quoted('12', 'Camera 12 MP'))  # A bare number is not a code.

    def test_a_retry_adds_to_the_verified_claims_instead_of_replacing_them(self):
        # Live 2026-10-20 (ACME equipment): 3 verified + 2 failed claims, then the retry sent
        # only the 2 cameras and the verified "RS485" claim was lost.
        claim = lambda text, quote: {'text': text, 'quote': quote, 'citation': 1}
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [
            action('answer', claims=[claim('BASLER cameras', 'BASLER cameras'), claim('Inspection', 'used for inspection'),
                                     claim('Lumen lens', 'Lumen lens')]),
            action('answer', claims=[claim('BASLER cameras', 'BASLER cameras')])]
        response = agent_chat('Equipment?', selected_project_ids=['p1'])
        self.assertIn('BASLER cameras [1]', response['answer'])
        self.assertIn('Inspection [1]', response['answer'])
        self.assertIn('1 statement was removed', response['answer'])  # The Lumen claim stayed unsupported.
        self.assertNotIn('Lumen', response['answer'])

    def test_invalid_citations_are_not_returned_as_facts(self):
        self.model.side_effect = [action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
                                 action('answer', answer='Unsupported [999]', citations=[999]),
                                 action('answer', answer='Cars [1]', citations=[1])]
        response = agent_chat('Which projects?')
        self.assertNotIn('999', response['answer'])
        self.assertEqual([s['citation'] for s in response['sources']], [1])

    def test_cannot_answer_without_retrieval(self):
        self.model.return_value = action('answer', answer='Invented [1]', citations=[1])
        response = agent_chat('Which camera?')
        self.assertTrue(response['insufficient_evidence'])
        # The same rejected claim twice ends the loop (it used to run to the step limit).
        self.assertEqual(response['reason'], 'insufficient_evidence')
        self.assertEqual(self.model.call_count, 2)

    def test_a_name_matching_several_documents_searches_exactly_those(self):
        # Live 2026-10-26 👎 "tell me about Hitachi UX": three Hitachi UX files matched, so nothing
        # was scoped, and searching everything read only the first catalog page.
        with patch('ragsale.rag.agent_controller.named_projects', return_value=PROJECTS[:2]):
            self.model.return_value = action('answer', answer='Cars [1]', citations=[1])
            response = agent_chat('tell me about Hitachi UX')
        name, args = self.tool.call_args_list[0].args
        self.assertEqual((name, sorted(args['project_ids'])), ('compare_projects', ['p1', 'p2']))
        self.assertFalse(response['insufficient_evidence'])

    def test_several_named_files_are_searched_without_their_names(self):
        # 2026-11-17: "hitachi" in the query only matched the covers and trademark pages of the
        # three Hitachi UX manuals, crowding out the RS-232C page.
        hitachi = [{'project_id': f'h{i}', 'project_name': f'Hitachi_UX_{kind}',
                    'documents': [{'document_id': f'dh{i}', 'filename': f'Hitachi_UX_{kind}.pdf'}]}
                   for i, kind in enumerate(('Instruction_Manual', 'Technical_Manual'))]
        self.catalog.return_value = PROJECTS + hitachi
        with patch('ragsale.rag.agent_controller.named_projects', return_value=hitachi):
            self.model.return_value = action('answer', answer='RS-232C [1]', citations=[1])
            agent_chat('hitachi ux communication RS-232C')
        name, args = self.tool.call_args_list[0].args
        self.assertEqual(name, 'compare_projects')
        self.assertNotIn('hitachi', args['question'].lower())
        self.assertIn('RS-232C', args['question'])

    def test_which_projects_questions_leave_out_reference_documents(self):
        # 2026-10-26: "which projects read barcodes?" listed two Open eVision manuals.
        manual = {'project_id': 'm1', 'project_name': 'Hitachi_UX_Technical_Manual', 'kind': 'reference',
                  'documents': [{'document_id': 'dm', 'filename': 'Hitachi_UX_Technical_Manual.pdf'}]}
        self.catalog.return_value = PROJECTS + [manual]
        self.intent.return_value = QuestionIntent(intent='discovery', criterion='reads barcodes')
        self.discover.return_value = {'type': 'answer', 'answer': 'listed'}
        agent_chat('Which projects read barcodes?')
        scope, left_out = self.discover.call_args.args[2], self.discover.call_args.args[7]
        self.assertEqual(([p['project_id'] for p in scope], left_out), (['p1', 'p2'], 1))
        agent_chat('Which manuals mention barcodes?')                    # Asked about documents: kept.
        self.assertEqual((len(self.discover.call_args.args[2]), self.discover.call_args.args[7]), (3, 0))

    def test_the_same_rejected_claims_twice_stop_the_loop(self):
        # Live 2026-10-21 (ORION): a file name as the quote, rejected five times, step limit.
        self.tool.return_value = result(PROJECTS[:1])
        self.model.return_value = action('answer', claims=[{'text': 'ORION ELECTRIC', 'quote': 'ORION ELECTRIC - Concept',
                                                            'citation': 1}])
        response = agent_chat('Details?', selected_project_ids=['p1'])
        self.assertEqual((response['reason'], self.model.call_count), ('insufficient_evidence', 2))
        # A different claim on the retry is still checked normally.
        self.model.reset_mock(return_value=True)
        self.model.side_effect = [action('answer', claims=[{'text': 'Lumen', 'quote': 'Lumen lens', 'citation': 1}]),
                                  action('answer', claims=[{'text': 'BASLER', 'quote': 'BASLER cameras', 'citation': 1}])]
        self.assertEqual(agent_chat('Camera?', selected_project_ids=['p1'])['answer'], 'BASLER [1]')

    def test_identical_tool_calls_execute_only_once(self):
        self.model.return_value = action('tool', tool_name='search_all_projects', arguments={'query': 'camera'})
        response = agent_chat('Which projects?')
        self.tool.assert_called_once()
        self.assertEqual(response['reason'], 'agent_limit')

    def test_tool_budget_limits_distinct_searches(self):
        self.model.side_effect = [action('tool', tool_name='search_all_projects', arguments={'query': f'camera {i}'})
                                 for i in range(7)]
        response = agent_chat('Which projects?')
        self.assertEqual(self.tool.call_count, 4)
        self.assertEqual(response['agent_coverage']['tool_calls'], 4)

    def test_duplicate_arguments_with_different_key_order_are_blocked(self):
        self.tool.return_value = result(PROJECTS[:1])
        self.model.side_effect = [
            action('tool', tool_name='search_project', arguments={'query': 'camera', 'project_id': 'p1'}),
            action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'camera'}),
            action('answer', answer='Cars [1]', citations=[1])]
        agent_chat('Which camera?')
        self.tool.assert_called_once()

    def test_duplicates_with_explicit_defaults_case_or_spacing_are_blocked(self):
        self.model.side_effect = [
            action('tool', tool_name='search_all_projects', arguments={'query': 'BASLER camera'}),
            action('tool', tool_name='search_all_projects',
                   arguments={'query': '  basler   Camera ', 'offset': 0, 'limit': 10, 'top_k': 3}),
            action('answer', answer='Cars [1]', citations=[1])]
        agent_chat('Which projects?')
        self.tool.assert_called_once()

    def test_comparison_with_reordered_projects_is_blocked(self):
        self.model.side_effect = [
            action('tool', tool_name='compare_projects',
                   arguments={'project_ids': ['p1', 'p2'], 'question': 'accuracy'}),
            action('tool', tool_name='compare_projects',
                   arguments={'project_ids': ['p2', 'p1'], 'question': 'accuracy'}),
            action('answer', answer='Cars [1] People [2]', citations=[1, 2])]
        agent_chat('Compare accuracy')
        self.tool.assert_called_once()

    def test_different_page_is_not_a_duplicate(self):
        self.model.side_effect = [
            action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
            action('tool', tool_name='search_all_projects',
                   arguments={'query': 'camera', 'offset': 10, 'catalog_version': 'v1'}),
            action('answer', answer='Cars [1]', citations=[1])]
        agent_chat('Which projects?')
        self.assertEqual(self.tool.call_count, 2)

    def test_each_list_item_needs_its_own_supporting_quote(self):
        # Live 2026-10-09: "camera, lighting, and BASLER Camera [3]" cited a page without lighting.
        rows = result(PROJECTS[:1])
        rows['projects'][0]['evidence'][0]['text'] = 'Cognex Vision Pro Software\nBASLER Camera'
        self.tool.return_value = rows
        self.model.side_effect = [
            action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'equipment'}),
            action('answer', claims=[{'text': 'BASLER camera', 'quote': 'BASLER Camera', 'citation': 1},
                                     {'text': 'Lighting', 'quote': 'Lighting', 'citation': 1}]),
            action('answer', claims=[{'text': 'BASLER camera', 'quote': 'BASLER Camera', 'citation': 1},
                                     {'text': 'Cognex VisionPro software', 'quote': 'Cognex Vision Pro Software', 'citation': 1}])]
        response = agent_chat('What equipment?', selected_project_ids=['p1'])
        self.assertEqual(response['answer'], '- BASLER camera [1]\n- Cognex VisionPro software [1]')
        retry_state = self.model.call_args.args[0]
        self.assertEqual(retry_state['recent_results'][-1]['unsupported_claims'], ['Lighting'])

    def test_unfixed_claims_are_removed_and_counted(self):
        self.tool.return_value = result(PROJECTS[:1])
        bad = action('answer', claims=[{'text': 'BASLER camera', 'quote': 'BASLER cameras', 'citation': 1},
                                       {'text': 'Price 950,000 B', 'quote': 'BASLER cameras', 'citation': 1}])
        self.model.side_effect = [action('tool', tool_name='search_project', arguments={'project_id': 'p1', 'query': 'x'}),
                                  bad, bad]
        response = agent_chat('Equipment and price?', selected_project_ids=['p1'])
        self.assertTrue(response['answer'].startswith('BASLER camera [1]'))
        self.assertIn('1 statement was removed', response['answer'])
        self.assertNotIn('950,000', response['answer'])

    def test_claim_numbers_must_appear_in_the_quote(self):
        from ragsale.rag.agent_controller import Claim, _verify_claims
        records = {1: {'text': 'Price 560,000 B. (Exclude VAT)'}}
        kept, failed = _verify_claims([Claim(text='560000 baht', quote='Price 560,000 B.', citation=1),
                                       Claim(text='950,000 baht', quote='Price 560,000 B.', citation=1),
                                       Claim(text='Hidden source', quote='Price 560,000', citation=2)], records, {1})
        self.assertEqual(kept, [('560000 baht', 1)])
        self.assertEqual(failed, ['950,000 baht', 'Hidden source'])

    def test_focused_search_refreshes_source_without_renumbering(self):
        self.tool.side_effect = [result(), result(PROJECTS[:1])]
        self.model.side_effect = [
            action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
            action('tool', tool_name='search_project', arguments={'query': 'camera', 'project_id': 'p1'}),
            action('answer', answer='Cars [1]', citations=[1])]
        response = agent_chat('Which camera?')
        self.assertEqual(response['sources'][0]['id'], 'cp1')
        final_context = self.model.call_args.args[0]
        self.assertEqual(final_context['evidence'][0]['number'], 1)

    def test_failure_is_not_turned_into_claim_of_absence(self):
        self.tool.return_value = {'ok': False, 'error': {'code': 'retrieval_failed'}}
        self.model.side_effect = [action('tool', tool_name='search_all_projects', arguments={'query': 'camera'}),
                                 action('insufficient')]
        response = agent_chat('Which projects?')
        self.assertIn('does not mean no matching project', response['answer'])
        self.assertEqual(response['agent_coverage']['searched_projects'], 0)

    def test_deadline_stops_before_further_calls(self):
        with patch('ragsale.rag.agent_controller.time.monotonic', side_effect=[0, 1, 181]):
            response = agent_chat('Which camera?')
        self.assertEqual(response['reason'], 'agent_limit')
        self.model.assert_not_called()

    def test_context_omits_whole_sources_not_provenance_or_hidden_citations(self):
        records = {i: {'text': 'x' * 4000, 'metadata': {'project_id': 'p1', 'project_name': 'Cars', 'page': 9}}
                   for i in range(1, 20)}
        state, visible = _context('Camera?', PROJECTS, [], False, records, [], 4)
        self.assertLessEqual(_size(state), MAX_INPUT_BYTES)
        self.assertTrue(state['evidence_omitted'])
        self.assertEqual(visible, {e['number'] for e in state['evidence']})
        self.assertTrue(all(len(e['text']) == 4000 for e in state['evidence']))


class OllamaDecisionTests(unittest.TestCase):
    def test_an_answer_cut_off_at_the_output_limit_keeps_its_complete_claims(self):
        # "Hitachi UX specifications", 2026-11-17: the claim list ran past num_predict mid-claim.
        content = json.dumps({'action': 'answer', 'answer': '', 'claims': [
            {'text': 'RS-232C up to 115,200bps', 'quote': 'RS-232C at baud rates "selectable"', 'citation': 1},
            {'text': 'Ethernet {100BASE-T}', 'quote': 'IEEE802.3, 100BASE-T', 'citation': 2}]})
        cut = content[:content.rindex('Ethernet') + 30]
        def reply(content, reason):
            return io.BytesIO(json.dumps({'message': {'content': content}, 'done_reason': reason}).encode())
        with patch('urllib.request.urlopen', return_value=reply(cut, 'length')) as call:
            decision = _decide({'original_question': 'Hitachi UX specifications'}, 60)
        self.assertEqual([c.text for c in decision.claims], ['RS-232C up to 115,200bps'])
        self.assertEqual(call.call_count, 1)  # An identical retry would be cut off again.
        with patch('urllib.request.urlopen', side_effect=lambda *a, **k: reply(cut, 'stop')) as call, \
                self.assertRaises(GenerationError):
            _decide({'original_question': 'x'}, 60)   # Not cut off by the limit: invalid as before.
        self.assertEqual(call.call_count, 2)
        # A Thai answer written as text (no claims) cut inside that text: the text so far is kept.
        prose = json.dumps({'action': 'answer', 'answer': 'การเชื่อมต่อ: "RS-232C at baud rates" [1] และ Ether'})[:-3]
        with patch('urllib.request.urlopen', return_value=reply(prose, 'length')):
            decision = _decide({'original_question': 'การเชื่อมต่อ'}, 60)
        self.assertTrue(decision.answer.startswith('การเชื่อมต่อ: "RS-232C at baud rates" [1]'))

    def test_first_decision_requires_tool_and_exhausted_budget_disables_tools(self):
        first = _decision_schema({'tool_calls_remaining': 4, 'evidence': [], 'recent_results': []})
        self.assertEqual(first['properties']['action']['enum'], ['tool'])
        self.assertIn('arguments', first['required'])
        last = _decision_schema({'tool_calls_remaining': 0})
        self.assertNotIn('tool', last['properties']['action']['enum'])

    def test_compatible_wire_schema_does_not_disable_python_validation(self):
        schema = json.dumps(_decision_schema())
        self.assertNotIn('maxLength', schema)
        self.assertIn('enum', schema)
        with self.assertRaises(ValidationError):
            Decision(action='tool', tool_name='search_all_projects',
                     arguments={'query': 'camera', 'limit': 1000})
        with self.assertRaises(ValidationError):
            Decision(action='answer', answer='x' * 6001)

    def test_schema_context_and_timeout_are_sent(self):
        response = io.BytesIO(json.dumps({'message': {'content': json.dumps({
            'action': 'insufficient'})}}).encode())
        with patch('urllib.request.urlopen', return_value=response) as call:
            decision = _decide({'original_question': 'Camera?'}, 12)
        self.assertEqual(decision.action, 'insufficient')
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['options']['num_ctx'], 16384)
        self.assertFalse(payload['think'])
        self.assertIn('properties', payload['format'])
        self.assertEqual(call.call_args.kwargs['timeout'], 12)

    def test_malformed_response_and_unavailable_model_are_errors(self):
        with patch('urllib.request.urlopen', return_value=io.BytesIO(b'{"message":{"content":"bad"}}')):
            with self.assertRaises(GenerationError):
                _decide({}, 10)
        with patch('urllib.request.urlopen', side_effect=TimeoutError):
            with self.assertRaises(GenerationError):
                _decide({}, 10)


class AgentAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_enabled_agent_route_and_selected_followup(self):
        clarification = {'type': 'clarification', 'answer': 'Which project?', 'sources': [],
                         'insufficient_evidence': False, 'project_options': PROJECTS, 'question': 'Accuracy?'}
        with patch.dict('os.environ', {'RAG_CHAT_MODE': 'agent'}), \
             patch('ragsale.api.chat.agent_chat', side_effect=[clarification, {
                 'type': 'answer', 'answer': 'Unavailable', 'sources': [], 'insufficient_evidence': True}]) as run:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                first = await client.post('/api/chat', json={'question': 'Accuracy?'})
                self.assertEqual(first.status_code, 200)
                self.assertEqual(first.json()['type'], 'clarification')
                second = await client.post('/api/chat', json={'question': 'Accuracy?', 'selected_project_ids': ['p1']})
                self.assertEqual(second.status_code, 200)
                self.assertIn('timings', second.json())
                self.assertEqual(run.call_args.args, ('Accuracy?', 3, ['p1'], False, [], [], None))

    async def test_agent_is_default_and_legacy_remains_available(self):
        from ragsale.rag.agent_controller import agent_chat
        from ragsale.rag.project_chat import project_chat
        from unittest.mock import AsyncMock
        for mode, expected in [(None, agent_chat), ('', agent_chat), ('agent', agent_chat), ('legacy', project_chat)]:
            env = {} if mode is None else {'RAG_CHAT_MODE': mode}
            with self.subTest(mode=mode), patch.dict('os.environ', env), \
                 patch('ragsale.api.chat.run_in_threadpool', new=AsyncMock(return_value={
                     'answer': 'No evidence', 'sources': [], 'insufficient_evidence': True})) as worker:
                if mode is None:
                    os.environ.pop('RAG_CHAT_MODE', None)  # patch.dict restores it afterwards.
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                    response = await client.post('/api/chat', json={'question': 'Camera?'})
                self.assertEqual(response.status_code, 200)
                self.assertIs(worker.call_args.args[0], expected)
