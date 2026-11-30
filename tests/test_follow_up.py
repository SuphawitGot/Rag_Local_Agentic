import unittest
from unittest.mock import patch

from ragsale.rag.answering import GenerationError
from ragsale.rag.agent_controller import agent_chat
from ragsale.rag.follow_up import Rewrite, checked, looks_like_follow_up, recent_turns, understand

ACME = [{'question': 'What is the process cycle time of the ACME auto label inspection?',
          'answer': 'The ACME auto label inspection has a process cycle time of 6 sec (600 ea/h).'}]


class LooksLikeFollowUpTests(unittest.TestCase):
    def test_follow_ups_are_recognised(self):
        for question in ('and the lead time?', 'What about the Tray Checker?', 'How much does it cost?',
                         'the second one, what is its process cycle time?', 'which one is cheaper?',
                         'แล้วใช้เลนส์อะไร', 'แล้วระยะเวลาส่งมอบล่ะ', 'price?', 'ราคาเท่าไหร่'):
            self.assertTrue(looks_like_follow_up(question), question)

    def test_questions_that_stand_alone_cost_no_qwen_call(self):
        for question in ('How many 1000ml bottles per minute can the Cocopure line inspect?',
                         'กล้อง BASLER ใช้ใน project ไหนบ้าง', 'Which projects use a PLC?',
                         'What is the price of the Tray Checker system?'):
            self.assertFalse(looks_like_follow_up(question), question)


class CheckedTests(unittest.TestCase):
    def test_a_rewrite_is_kept(self):
        self.assertEqual(checked('What is the lead time of the  ACME auto label project?', 'and the lead time?', ACME),
                         'What is the lead time of the ACME auto label project?')

    def test_no_change_empty_or_too_long_is_not_a_rewrite(self):
        self.assertIsNone(checked('and the lead time?', 'and the lead time?', ACME))
        self.assertIsNone(checked('  ', 'and the lead time?', ACME))
        self.assertIsNone(checked('x' * 401, 'and the lead time?', ACME))

    def test_numbers_from_an_earlier_answer_are_refused(self):
        # "600" is in the answer, not in anything the user wrote.
        self.assertIsNone(checked('Is the ACME cycle time of 600 ea/h fast?', 'is that fast?', ACME))
        turns = [{'question': 'How many 1000ml bottles per minute can the Cocopure line inspect?', 'answer': '230'}]
        self.assertEqual(checked('How many 350ml bottles per minute can the Cocopure line inspect?',
                                 'and for 350ml bottles?', turns),
                         'How many 350ml bottles per minute can the Cocopure line inspect?')

    def test_digits_in_a_project_name_are_not_values(self):
        turns = [{'question': 'ACME lead time?', 'answer': '7-11 WKs', 'projects': ['ACME AUTO LABEL INSPECTION-REVISE1']}]
        self.assertEqual(checked('How much does the ACME AUTO LABEL INSPECTION-REVISE1 project cost?',
                                 'How much does it cost?', turns),
                         'How much does the ACME AUTO LABEL INSPECTION-REVISE1 project cost?')
        self.assertIsNone(checked('Is 8 weeks the ACME lead time?', 'is that long?', turns))

    def test_a_rewrite_in_another_language_is_accepted(self):
        # 👎 2026-11-19: "ใช้ software อะไร" -> "What software does Tray Checker use?" was refused for
        # being English, and the conversation's project was lost. The answer's language now comes
        # from the question as typed (agent_chat), not from the rewrite.
        self.assertEqual(checked('What lens does the QVX valve inspection use?', 'แล้วใช้เลนส์อะไร', ACME),
                         'What lens does the QVX valve inspection use?')
        self.assertEqual(checked('Test Report ยา ใช้กล้องกี่ตัว', 'แล้วใช้กล้องกี่ตัว', ACME), 'Test Report ยา ใช้กล้องกี่ตัว')
        self.assertEqual(checked('ระบบตรวจ valve ของ QVX ใช้เลนส์อะไร', 'แล้วใช้เลนส์อะไร', ACME),
                         'ระบบตรวจ valve ของ QVX ใช้เลนส์อะไร')

    def test_a_rewrite_keeps_the_names_the_user_wrote(self):
        # 2026-11-18: "hitachi" after a ACME answer became a ACME question.
        self.assertIsNone(checked('What equipment did the ACME AUTO LABEL INSPECTION-REVISE1 project use?',
                                  'hitachi', ACME, {'hitachi'}))
        self.assertEqual(checked('What is the process cycle time of the Tray Checker?',
                                 'What about the Tray Checker?', ACME, {'tray', 'checker'}),
                         'What is the process cycle time of the Tray Checker?')
        # Thai writes no spaces, so a name joined to the next word still counts as kept.
        self.assertEqual(checked('Test Report ยาใช้กล้องกี่ตัว', 'แล้ว Test Report ยา ใช้กล้องกี่ตัว', ACME, {'ยา'}),
                         'Test Report ยาใช้กล้องกี่ตัว')


class UnderstandTests(unittest.TestCase):
    def test_only_the_last_three_turns_are_sent_and_answers_are_shortened(self):
        history = [{'question': f'q{i}', 'answer': 'a' * 2000} for i in range(5)]
        turns = recent_turns(history)
        self.assertEqual([t['question'] for t in turns], ['q2', 'q3', 'q4'])
        self.assertTrue(all(len(t['answer']) == 700 for t in turns))
        turns = recent_turns([{'question': 'ACME lead time?', 'answer': '7-11 WKs', 'projects': ['ACME AUTO LABEL']}])
        self.assertEqual(turns[0]['projects'], ['ACME AUTO LABEL'])

    @patch('ragsale.rag.follow_up.call_qwen')
    def test_a_follow_up_is_rewritten(self, qwen):
        qwen.return_value = Rewrite(question='What is the lead time of the ACME auto label project?')
        self.assertEqual(understand('and the lead time?', ACME), 'What is the lead time of the ACME auto label project?')
        self.assertIn('ACME auto label inspection', qwen.call_args.args[2])
        self.assertIn('"write_in": "English"', qwen.call_args.args[2])
        understand('แล้วใช้เลนส์อะไร', ACME)
        self.assertIn('"write_in": "Thai"', qwen.call_args.args[2])

    @patch('ragsale.rag.follow_up.call_qwen')
    def test_no_history_or_a_standalone_question_skips_qwen(self, qwen):
        self.assertIsNone(understand('and the lead time?', []))
        self.assertIsNone(understand('Which projects use a PLC?', ACME))
        qwen.assert_not_called()

    @patch('ragsale.rag.follow_up.call_qwen', side_effect=GenerationError('down'))
    def test_a_failed_rewrite_answers_the_question_as_written(self, qwen):
        self.assertIsNone(understand('and the lead time?', ACME))


ACME_PROJECT = {'project_id': 'acme', 'project_name': 'ACME AUTO LABEL INSPECTION-REVISE1',
                 'documents': [{'document_id': 'ds', 'filename': 'ACME AUTO LABEL INSPECTION-REVISE1.pdf'}]}
TRAY_CHECKER = {'project_id': 'wc', 'project_name': 'Tray Checker',
                  'documents': [{'document_id': 'dw', 'filename': 'Tray Checker.pdf'}]}
HITACHI = [{'project_id': f'h{i}', 'project_name': f'Hitachi_UX_{kind}', 'kind': 'reference',
            'documents': [{'document_id': f'dh{i}', 'filename': f'Hitachi_UX_{kind}.pdf'}]}
           for i, kind in enumerate(('Instruction_Manual', 'Technical_Manual'))]
CATALOG = [ACME_PROJECT, TRAY_CHECKER] + HITACHI


@patch('ragsale.rag.agent_controller.find_text', return_value={})  # never the live database
@patch('ragsale.rag.agent_controller.list_projects', return_value=CATALOG)
class AgentChatTests(unittest.TestCase):
    @patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': '8-12 weeks'})
    @patch('ragsale.rag.agent_controller.understand', return_value='What is the lead time of the ACME auto label project?')
    def test_the_rewritten_question_is_answered_and_shown(self, understand_, inner, catalog, find_text):
        result = agent_chat('and the lead time?', 3, [], False, ['acme'], ACME)
        self.assertEqual(inner.call_args.args[0], 'What is the lead time of the ACME auto label project?')
        self.assertEqual(result['understood_as'], 'What is the lead time of the ACME auto label project?')

    @patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': 'x'})
    @patch('ragsale.rag.agent_controller.understand')
    def test_no_rewrite_for_a_chosen_project_a_greeting_or_no_history(self, understand_, inner, catalog, find_text):
        agent_chat('and the lead time?', 3, ['acme'], False, [], ACME)   # a project button was clicked
        agent_chat('hello', 3, [], False, [], ACME)
        result = agent_chat('and the lead time?', 3, [], False, [], None)
        understand_.assert_not_called()
        self.assertNotIn('understood_as', result)

    @patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'clarification', 'answer': 'Which?'})
    @patch('ragsale.rag.agent_controller.understand', return_value='rewritten')
    def test_that_project_after_several_is_asked_not_guessed(self, understand_, inner, catalog, find_text):
        agent_chat("what's the warranty for that project?", 3, [], False, ['p1', 'p2'], ACME)   # M10
        understand_.assert_not_called()
        agent_chat('the second one, what is its process cycle time?', 3, [], False, ['p1', 'p2', 'p3'], ACME)  # M15
        agent_chat('and the lead time?', 3, [], False, ['p1', 'p2'], ACME)
        self.assertEqual(understand_.call_count, 2)

    @patch('ragsale.rag.agent_controller.understand', return_value='What software does Tray Checker use?')
    def test_the_answer_language_is_the_typed_questions_not_the_rewrites(self, understand_, catalog, find_text):
        # 👎 2026-11-19: "ใช้ software อะไร" after a Tray Checker answer. The rewrite is English;
        # the answer, and every Thai/English choice inside it, stays Thai.
        from ragsale.rag.agent_discovery import answer_thai
        seen = []
        with patch('ragsale.rag.agent_controller._agent_chat',
                   side_effect=lambda q, *a, **k: seen.append((q, answer_thai(q))) or {'type': 'answer', 'answer': 'x'}):
            result = agent_chat('ใช้ software อะไร', 3, [], False, ['acme'], ACME)
            self.assertEqual(seen[-1], ('What software does Tray Checker use?', True))
            self.assertEqual(result['answer_language'], 'th')
            # A project button resends the question as understood, with the language it came in.
            result = agent_chat('What software does Tray Checker use?', 3, ['acme'], False, [], [], 'th')
            self.assertEqual((seen[-1][1], result['answer_language']), (True, 'th'))
            self.assertEqual(agent_chat('Which camera?', 3, ['acme'])['answer_language'], 'en')
        self.assertIsNone(__import__('ragsale.rag.agent_discovery', fromlist=['x']).ANSWER_THAI.get())

    @patch('ragsale.rag.agent_controller._agent_chat')
    @patch('ragsale.rag.agent_controller.understand', return_value='What equipment did the ACME project use?')
    def test_a_bare_name_after_an_answer_asks_back_about_that_name(self, understand_, inner, catalog, find_text):
        # 2026-11-18: "hitachi" after a ACME answer was rewritten to a ACME question and
        # answered about ACME; it gets the same question back as without a conversation.
        for question in ('hitachi', 'Hitachi UX', 'the hitachi manual'):
            result = agent_chat(question, 3, [], False, ['acme'], ACME)
            self.assertEqual((result['type'], result['reason']), ('clarification', 'bare_name'), question)
            self.assertIn('What would you like to know about Hitachi UX?', result['answer'])
            self.assertIn('What communication interfaces does Hitachi UX have?',
                          [s['question'] for s in result['suggested_questions']])
            self.assertNotIn('understood_as', result)
        understand_.assert_not_called()
        inner.assert_not_called()

    @patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': 'x'})
    @patch('ragsale.rag.agent_controller.understand', return_value=None)
    def test_a_follow_up_naming_a_project_is_rewritten_keeping_the_name(self, understand_, inner, catalog, find_text):
        # M8: "What about the Tray Checker?" still needs the earlier question's topic.
        agent_chat('What about the Tray Checker?', 3, [], False, ['acme'], ACME)
        self.assertEqual(understand_.call_args.args[2], {'tray', 'checker'})
        agent_chat('and the lead time?', 3, [], False, ['acme'], ACME)
        self.assertEqual(understand_.call_args.args[2], set())

    @patch('ragsale.rag.agent_controller._agent_chat', return_value={'type': 'answer', 'answer': 'x'})
    @patch('ragsale.rag.agent_controller.understand', return_value=None)
    def test_the_catalog_is_loaded_once(self, understand_, inner, catalog, find_text):
        agent_chat('and the lead time?', 3, [], False, ['acme'], ACME)
        catalog.assert_called_once()
        self.assertEqual(inner.call_args.args[6], CATALOG)   # handed on, not loaded again
        catalog.reset_mock()
        agent_chat('and the lead time?', 3, [], False, [], None)   # no conversation: _agent_chat loads it
        catalog.assert_not_called()
        self.assertIsNone(inner.call_args.args[6])

    @patch('ragsale.rag.agent_controller.classify_question', side_effect=AssertionError('no Qwen call'))
    @patch('ragsale.rag.agent_controller.understand')
    def test_the_bare_name_check_uses_the_catalog_it_was_given(self, understand_, classify, catalog, find_text):
        from ragsale.rag.agent_controller import _agent_chat
        result = _agent_chat('hitachi', 3, [], False, [], 0, HITACHI)
        self.assertEqual(result['reason'], 'bare_name')
        catalog.assert_not_called()


if __name__ == '__main__':
    unittest.main()
